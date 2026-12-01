"""Demo: does LoRA fine-tuning make a small LLM follow the content of Arabic multiple-choice questions?

Runs the core pipeline of the project end to end on a small sample, with a small model, and prints and
plots the result. It needs no benchmark download and no GPU (a GPU is used when there is one):

    python demo.py                    # base model vs. two shipped LoRA adapters, 24 questions (about 3 min on a GPU)
    python demo.py --n 48             # all 48 bundled questions
    python demo.py --train            # first also fine-tune a new adapter for 64 steps on 1,024 bundled MCQ pairs (GPU: about 1 minute)

What it does
  1. Loads Qwen2.5-1.5B-Instruct (downloaded from the Hugging Face Hub on the first run, 3 GB).
  2. Optionally (--train) trains a LoRA adapter on a tiny sample of the MCQ training data
     (same recipe as finetune/train_lora.py, loss on the answer letter only). This is only a few
     steps, so it shows the training path, not the gain of the full runs (1,800 steps).
  3. Loads the adapters in demo/adapters/ that were trained with finetune/train_lora.py
        CIDAR = LoRA on 10k Arabic instruction pairs,  MCQ = LoRA on 14.6k Arabic multiple-choice questions.
  4. Scores every question with the base model and each adapter by the probability of the option letters
     (inference/logprob.py), in all four rotations of the options (prompts.rotate, the "circular" evaluation).
  5. Prints accuracy, circular accuracy, how often the model answers the same letter whatever the content,
     the answer-letter distribution, and one worked example; saves demo_output/demo.png and results.json
     (summary and the answer of each model to every question in every rotation).

The 48 questions are a seeded random sample (seed 42) of ArabicMMLU test questions with four options, and the
training pairs are a seeded sample of the MCQ data, so none of the questions is in the training data. With so
few questions the accuracies have a standard error of about 7 points: only the large effects are visible.
The full results of the report are in outputs/ (see README.md).
"""
import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed  # noqa: E402

from logprob import letter_ids, score  # noqa: E402  (next-token log-probability of the letters A-E)
from prompts import LETTERS, encode, rotate  # noqa: E402  (ArabicMMLU chat prompt; rotation of the options)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SHIPPED = {"CIDAR": ROOT / "demo" / "adapters" / "qwen1.5b_cidar_r16_a32",
           "MCQ": ROOT / "demo" / "adapters" / "qwen1.5b_mcqar_r16_a32"}
COLORS = {"Base": "#52514e", "CIDAR": "#eb6834", "MCQ": "#2a78d6", "MCQ (demo-trained)": "#1baf7a"}
N_OPTIONS = 4


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL, help="Hugging Face model id or local folder")
    p.add_argument("--adapter", action="append", metavar="NAME=PATH",
                   help="LoRA adapter folder to compare (repeatable; default: the two shipped in demo/adapters/)")
    p.add_argument("--questions", type=Path, default=ROOT / "demo" / "sample_questions.json")
    p.add_argument("--n", type=int, default=24, help="number of questions (at most 48)")
    p.add_argument("--train", action="store_true", help="also fine-tune a small adapter first (slow without a GPU)")
    p.add_argument("--train_data", type=Path, default=ROOT / "demo" / "train_sample.json")
    p.add_argument("--train_steps", type=int, default=64, help="optimizer steps, 16 pairs each (64 = one epoch of the sample)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--out", type=Path, default=ROOT / "demo_output")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_base(name: str, device: str):
    """Tokenizer and model; bf16 on a GPU, float32 on a CPU."""
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    return tok, model


# --------------------------------------------------------------------------------------------------- training
def train_adapter(model, tok, pairs: list[dict], steps: int, lr: float, device: str):
    """LoRA (attention projections, r=16, alpha=32, dropout 0.05) with the loss on the answer tokens only."""
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, cfg, adapter_name="MCQ (demo-trained)")
    model.print_trainable_parameters()

    examples = []
    for p in pairs:
        prompt = tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=False,
                                         add_generation_prompt=True)
        full = tok.apply_chat_template([{"role": "user", "content": p["prompt"]},
                                        {"role": "assistant", "content": p["answer"]}], tokenize=False)
        p_ids = tok.encode(prompt, add_special_tokens=False)
        f_ids = tok.encode(full, add_special_tokens=False)
        examples.append((f_ids, [-100] * len(p_ids) + f_ids[len(p_ids):]))  # loss on the answer (and end token)

    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    # 2 warm-up steps, then cosine decay to zero (the main runs use 20 warm-up steps and cosine decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / 2) * 0.5 * (1 + math.cos(math.pi * k / max(1, steps))))
    micro, accum = 4, 4  # effective batch 16, as in the main runs
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    model.train()
    for step in range(steps):
        total = 0.0
        for a in range(accum):
            batch = [examples[(step * 16 + a * micro + i) % len(examples)] for i in range(micro)]
            width = max(len(x) for x, _ in batch)
            ids = torch.tensor([x + [pad] * (width - len(x)) for x, _ in batch]).to(device)
            labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in batch]).to(device)
            mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in batch]).to(device)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        print(f"  step {step + 1}/{steps}  loss {total:.3f}", flush=True)
    model.eval()
    return model


# ------------------------------------------------------------------------------------------------ evaluation
def evaluate(model, tok, ids, rows: list[dict], batch_tokens: int) -> list[list[dict]]:
    """For every question and rotation: renormalised probabilities of the four letters, answer, correctness."""
    out = [[None] * N_OPTIONS for _ in rows]
    for j in range(N_OPTIONS):
        rotated = [rotate(r, j) for r in rows]
        prompts = [encode(tok, "arabicmmlu", r, []) for r in rotated]
        for i, (r, lp) in enumerate(zip(rotated, score(tok, model, prompts, ids, batch_tokens))):
            lp = lp[:N_OPTIONS]
            z = math.log(sum(math.exp(x) for x in lp))
            probs = [math.exp(x - z) for x in lp]
            pred = LETTERS[max(range(N_OPTIONS), key=lambda k: probs[k])]
            out[i][j] = {"gold": r["gold"], "pred": pred, "correct": pred == r["gold"], "probs": probs}
    return out


def summarize(res: list[list[dict]]) -> dict:
    """The demo's numbers for one model. res[i][j] is question i in rotation j."""
    n = len(res)
    pooled = [sum(res[i][j]["pred"] == l for i in range(n) for j in range(N_OPTIONS)) / (n * N_OPTIONS)
              for l in LETTERS[:N_OPTIONS]]
    return {
        "accuracy_original_order": sum(res[i][0]["correct"] for i in range(n)) / n,
        "accuracy_circular": sum(res[i][j]["correct"] for i in range(n) for j in range(N_OPTIONS)) / (n * N_OPTIONS),
        "accuracy_all_rotations": sum(all(res[i][j]["correct"] for j in range(N_OPTIONS)) for i in range(n)) / n,
        "same_letter_in_all_rotations": sum(len({res[i][j]["pred"] for j in range(N_OPTIONS)}) == 1 for i in range(n)) / n,
        "answer_letter_share_all_rotations": dict(zip(LETTERS[:N_OPTIONS], pooled)),
    }


def print_table(summary: dict, n: int):
    print(f"\n=== {n} ArabicMMLU questions x {N_OPTIONS} rotations of the options ===")
    print(f"{'':22s} {'accuracy':>9s} {'circular':>9s} {'all rot.':>9s} {'same letter':>12s}   share of answers A / B / C / D")
    for name, s in summary.items():
        d = s["answer_letter_share_all_rotations"]
        print(f"{name:22s} {100 * s['accuracy_original_order']:8.1f}% {100 * s['accuracy_circular']:8.1f}% "
              f"{100 * s['accuracy_all_rotations']:8.1f}% {100 * s['same_letter_in_all_rotations']:11.1f}%   "
              + " / ".join(f"{100 * d[l]:4.0f}%" for l in LETTERS[:N_OPTIONS]))
    print("accuracy: original option order;  circular: mean over the 4 rotations;  all rot.: right in every rotation;")
    print("same letter: the model gives the same letter in all 4 rotations (near 0% for a model that follows the content);")
    print("the correct answer is each letter exactly 25% of the time over the 4 rotations.")


def pick_example(rows, results, conditions):
    """An illustrative question (not a typical one): the last adapter is right in every rotation, and the base
    model is not. Preferably the base model also gives one letter in all rotations."""
    base, last = results["Base"], results[conditions[-1]]
    all_right = [i for i in range(len(rows)) if all(last[i][j]["correct"] for j in range(N_OPTIONS))]
    for i in all_right:
        if len({base[i][j]["pred"] for j in range(N_OPTIONS)}) == 1:
            return i, f"{conditions[-1]} is right in all rotations while Base always gives the same letter"
    for i in all_right:
        if not all(base[i][j]["correct"] for j in range(N_OPTIONS)):
            return i, f"{conditions[-1]} is right in all rotations, Base is not (illustrative, not typical)"
    return 0, "first question of the sample (no question fits the illustrative rule)"


def print_example(rows, results, i: int, why: str):
    r = rows[i]
    print(f"\n=== Worked example: {r['id']} ({r['task']}) -- {why} ===")
    print(r["question"])
    for l, o in zip(LETTERS, r["options"]):
        print(f"  {l}. {o}{'   <- correct' if l == r['gold'] else ''}")
    print("\nThe options are rotated; the correct option moves to another letter each time. Answer (probability):")
    names = list(results)
    print(f"{'rotation':>9s} {'correct':>8s}  " + "  ".join(f"{n:>22s}" for n in names))
    for j in range(N_OPTIONS):
        cells = []
        for n in names:
            c = results[n][i][j]
            cells.append(f"{c['pred']} ({max(c['probs']):.2f}) {'ok ' if c['correct'] else 'wrong'}".rjust(22))
        print(f"{j:>9d} {results['Base'][i][j]['gold']:>8s}  " + "  ".join(cells))


def plot(summary: dict, n: int, path: Path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the figure")
        return
    names = list(summary)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
    w = 0.8 / len(names)
    for k, name in enumerate(names):
        d = summary[name]["answer_letter_share_all_rotations"]
        xs = [x + (k - (len(names) - 1) / 2) * w for x in range(N_OPTIONS)]
        a.bar(xs, [100 * d[l] for l in LETTERS[:N_OPTIONS]], w, color=COLORS.get(name, "#8d8c86"), label=name)
    a.axhline(25, color="#0b0b0b", lw=0.8, ls="--", label="correct answer (25% each letter)")
    a.set_xticks(range(N_OPTIONS), LETTERS[:N_OPTIONS])
    a.set_ylabel("% of answers (all rotations)")
    a.set_title("Which letter does the model answer?", loc="left", fontsize=10)
    top = max(100 * summary[n]["answer_letter_share_all_rotations"][l] for n in names for l in LETTERS[:N_OPTIONS])
    a.set_ylim(0, max(top, 25) * 1.35)  # room for the legend above the bars
    a.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    metrics = [("accuracy_original_order", "Accuracy\n(original order)"), ("accuracy_circular", "Circular\naccuracy"),
               ("same_letter_in_all_rotations", "Same letter in\nall 4 rotations")]
    for k, name in enumerate(names):
        xs = [x + (k - (len(names) - 1) / 2) * w for x in range(len(metrics))]
        vals = [100 * summary[name][m] for m, _ in metrics]
        b.bar(xs, vals, w, color=COLORS.get(name, "#8d8c86"))
        for x, v in zip(xs, vals):
            b.text(x, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    b.set_xticks(range(len(metrics)), [t for _, t in metrics], fontsize=8)
    b.set_ylabel("%")
    b.set_title(f"{n} questions, 4 rotations each", loc="left", fontsize=10)
    for ax in (a, b):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    print(f"figure: {path}")


def main():
    args = parse_args()
    set_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    rows = json.loads(args.questions.read_text(encoding="utf-8"))[: args.n]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"model {args.model} on {device}; {len(rows)} questions from {args.questions.name}", flush=True)

    t0 = time.time()
    print("[1/4] loading the model", flush=True)
    tok, model = load_base(args.model, device)
    ids = letter_ids(tok)

    adapters = dict(a.split("=", 1) for a in args.adapter) if args.adapter else dict(SHIPPED)
    adapters = {k: Path(v) for k, v in adapters.items() if (Path(v) / "adapter_model.safetensors").exists()}
    if not adapters and not args.train:
        print("no adapter found (demo/adapters/ is missing): only the base model is evaluated")

    from peft import PeftModel

    if args.train:
        print(f"[2/4] fine-tuning a LoRA adapter for {args.train_steps} steps on {args.train_data.name}", flush=True)
        pairs = json.loads(args.train_data.read_text(encoding="utf-8"))
        model = train_adapter(model, tok, pairs, args.train_steps, args.lr, device)
    else:
        print("[2/4] training skipped (use --train to fine-tune a small adapter first)")

    print("[3/4] loading the adapters: " + (", ".join(adapters) or "none"), flush=True)
    for name, path in adapters.items():
        if isinstance(model, PeftModel):
            model.load_adapter(str(path), adapter_name=name)
        else:
            model = PeftModel.from_pretrained(model, str(path), adapter_name=name)
    if isinstance(model, PeftModel):
        model.eval()

    print("[4/4] scoring (probability of each option letter, 4 rotations of the options)", flush=True)
    batch_tokens = 16384 if device == "cuda" else 2048
    conditions = ["Base"] + (["MCQ (demo-trained)"] if args.train else []) + list(adapters)
    results = {}
    for name in conditions:
        # one set of base weights; "Base" switches every adapter off, otherwise one adapter is switched on
        if name == "Base":
            active = model.disable_adapter() if isinstance(model, PeftModel) else nullcontext()
        else:
            model.set_adapter(name)
            active = nullcontext()
        with active:
            results[name] = evaluate(model, tok, ids, rows, batch_tokens)
        print(f"  {name}: done ({time.time() - t0:.0f}s)", flush=True)

    summary = {name: summarize(res) for name, res in results.items()}
    print_table(summary, len(rows))
    i, why = pick_example(rows, results, conditions)
    print_example(rows, results, i, why)
    plot(summary, len(rows), args.out / "demo.png")
    save_results(args.out / "results.json", args.model, rows, results, summary)
    print(f"results: {args.out / 'results.json'}   total time {time.time() - t0:.0f}s")


def save_results(path: Path, model_name: str, rows, results, summary):
    """The summary, and per question and rotation the answer of each model (for plots of single questions)."""
    questions = [{"id": r["id"], "task": r["task"],
                  "rotations": [{"gold": results["Base"][i][j]["gold"],
                                 **{name: {"pred": results[name][i][j]["pred"], "correct": results[name][i][j]["correct"],
                                           "prob": round(max(results[name][i][j]["probs"]), 3)} for name in results}}
                                for j in range(N_OPTIONS)]} for i, r in enumerate(rows)]
    path.write_text(json.dumps({"model": model_name, "n_questions": len(rows),
                                "summary": summary, "questions": questions}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
