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
     the answer-letter distribution, and one worked example; saves demo_output/demo.png (answer letters and the
     metrics with 95% confidence intervals), demo_output/demo_questions.png (every question x rotation: right or
     wrong, and the letter answered) and results.json (summary and the answer of each model to every question in
     every rotation). `python demo.py --replot` redraws both figures from results.json without running a model.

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
    p.add_argument("--replot", action="store_true", help="only redraw the figures from <out>/results.json")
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


TEXT, TEXT2, GRID, MISS = "#191919", "#666666", "#e3e2de", "#f1f0ee"
METRICS = [("accuracy_original_order", "Accuracy\n(original order)"), ("accuracy_circular", "Circular\naccuracy"),
           ("accuracy_all_rotations", "Right in all\n4 rotations"), ("same_letter_in_all_rotations", "Same letter in\nall 4 rotations")]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a proportion k/n (well behaved at 0 and 1, unlike p +- 1.96 SE)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def metric_intervals(questions: list[dict], name: str) -> dict:
    """95% intervals of the metrics over questions. The 4 rotations of a question are not independent, so circular
    accuracy uses the spread of the per-question means (normal approximation); the others are proportions of
    questions (Wilson)."""
    n = len(questions)
    rot = [[q["rotations"][j][name] for j in range(N_OPTIONS)] for q in questions]
    out = {}
    for key, k in (("accuracy_original_order", sum(r[0]["correct"] for r in rot)),
                   ("accuracy_all_rotations", sum(all(c["correct"] for c in r) for r in rot)),
                   ("same_letter_in_all_rotations", sum(len({c["pred"] for c in r}) == 1 for r in rot))):
        out[key] = wilson(k, n)
    per_q = [sum(c["correct"] for c in r) / N_OPTIONS for r in rot]
    mean = sum(per_q) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in per_q) / (n - 1) / n) if n > 1 else 0.0
    out["accuracy_circular"] = (max(0.0, mean - 1.96 * se), min(1.0, mean + 1.96 * se))
    return out


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot(summary: dict, questions: list[dict], out_dir: Path):
    """demo.png: answer-letter shares and the metrics with 95% intervals; demo_questions.png: every question."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the figures")
        return
    names, n = list(summary), len(questions)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    w = 0.8 / len(names)
    for k, name in enumerate(names):
        d = summary[name]["answer_letter_share_all_rotations"]
        xs = [x + (k - (len(names) - 1) / 2) * w for x in range(N_OPTIONS)]
        a.bar(xs, [100 * d[l] for l in LETTERS[:N_OPTIONS]], w * 0.92, color=COLORS.get(name, "#8d8c86"), label=name)
    a.axhline(25, color=TEXT, lw=0.8, label="correct answer (25% each letter)")
    a.set_xticks(range(N_OPTIONS), LETTERS[:N_OPTIONS])
    a.set_ylabel("% of answers (all rotations)", color=TEXT2)
    a.set_title("Which letter does the model answer?", loc="left", fontsize=10, color=TEXT)
    top = max(100 * summary[m]["answer_letter_share_all_rotations"][l] for m in names for l in LETTERS[:N_OPTIONS])
    a.set_ylim(0, max(top, 25) * 1.35)  # room for the legend above the bars
    a.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    for k, name in enumerate(names):
        ci = metric_intervals(questions, name)
        xs = [x + (k - (len(names) - 1) / 2) * w for x in range(len(METRICS))]
        vals = [100 * summary[name][m] for m, _ in METRICS]
        lo = [v - 100 * ci[m][0] for v, (m, _) in zip(vals, METRICS)]
        hi = [100 * ci[m][1] - v for v, (m, _) in zip(vals, METRICS)]
        b.bar(xs, vals, w * 0.92, color=COLORS.get(name, "#8d8c86"), label=name)
        b.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor=TEXT, elinewidth=0.9, capsize=2.5, capthick=0.9)
        for x, v, h in zip(xs, vals, hi):
            b.text(x, v + h + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    b.set_xticks(range(len(METRICS)), [t for _, t in METRICS], fontsize=8)
    b.set_ylabel("% of questions", color=TEXT2)
    b.set_ylim(0, 105)
    b.set_title(f"{n} questions, 4 rotations each (bars: 95% confidence intervals)", loc="left", fontsize=10, color=TEXT)
    b.legend(frameon=False, fontsize=8, ncol=len(names), loc="upper right")
    for ax in (a, b):
        _style(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "demo.png", dpi=160)
    plt.close(fig)
    print(f"figure: {out_dir / 'demo.png'}")
    plot_questions(questions, names, out_dir / "demo_questions.png", plt)


def plot_questions(questions: list[dict], names: list[str], path: Path, plt):
    """One row per question, one block of 4 cells (rotations) per model. A filled cell is a right answer, a gray
    cell a wrong one; the letter is the model's answer. "=" marks a model that gave the same letter in all four
    rotations, i.e. ignored the content. Rows are sorted by the total number of right answers."""
    from matplotlib.patches import Rectangle

    def n_right(q):
        return sum(q["rotations"][j][m]["correct"] for m in names for j in range(N_OPTIONS))

    qs = sorted(questions, key=n_right, reverse=True)
    n, gap = len(qs), 1.6
    block = N_OPTIONS + 0.9 + gap          # 4 cells, the "=" column, the gap to the next model
    width = len(names) * block
    fig, ax = plt.subplots(figsize=(1.9 + 0.36 * width, 1.3 + 0.24 * n))
    for k, m in enumerate(names):
        x0 = k * block
        color = COLORS.get(m, "#8d8c86")
        ink = "#ffffff" if m == "Base" else TEXT   # contrast of the letter on the filled cell
        ax.text(x0 + N_OPTIONS / 2, -1.45, m, ha="center", va="bottom", fontsize=9, color=TEXT, weight="bold")
        for j in range(N_OPTIONS):
            ax.text(x0 + j + 0.5, -0.35, f"rot {j}", ha="center", va="bottom", fontsize=6.5, color=TEXT2)
        for i, q in enumerate(qs):
            cells = [q["rotations"][j][m] for j in range(N_OPTIONS)]
            for j, c in enumerate(cells):
                ax.add_patch(Rectangle((x0 + j + 0.06, i + 0.06), 0.88, 0.88, facecolor=color if c["correct"] else MISS,
                                       edgecolor="none"))
                ax.text(x0 + j + 0.5, i + 0.52, c["pred"], ha="center", va="center", fontsize=7,
                        color=ink if c["correct"] else TEXT2)
            if len({c["pred"] for c in cells}) == 1:
                ax.text(x0 + N_OPTIONS + 0.45, i + 0.52, "=", ha="center", va="center", fontsize=9, color=TEXT)
        right = sum(q["rotations"][j][m]["correct"] for q in qs for j in range(N_OPTIONS))
        ax.text(x0 + N_OPTIONS / 2, n + 0.25, f"{100 * right / (n * N_OPTIONS):.0f}% right", ha="center", va="top",
                fontsize=8, color=TEXT)
    for i, q in enumerate(qs):
        task = q["task"] if len(q["task"]) <= 30 else q["task"][:29] + "."
        ax.text(-0.25, i + 0.52, f"{task}  {q['id']}", ha="right", va="center", fontsize=7, color=TEXT2)
    ax.set_xlim(-0.2, width - gap + 0.2)
    ax.set_ylim(n + 1.2, -1.9)
    ax.axis("off")
    fig.text(0.01, 0.005, "Filled: right answer, gray: wrong; the letter is the answer given. '=': same letter in all 4 "
             "rotations (the content is ignored). Rows sorted by total right answers.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {path}")


def main():
    args = parse_args()
    if args.replot:
        saved = json.loads((args.out / "results.json").read_text(encoding="utf-8"))
        plot(saved["summary"], saved["questions"], args.out)
        return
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
    saved = save_results(args.out / "results.json", args.model, rows, results, summary)
    plot(summary, saved["questions"], args.out)
    print(f"results: {args.out / 'results.json'}   total time {time.time() - t0:.0f}s")


def save_results(path: Path, model_name: str, rows, results, summary):
    """The summary, and per question and rotation the answer of each model (for plots of single questions)."""
    questions = [{"id": r["id"], "task": r["task"],
                  "rotations": [{"gold": results["Base"][i][j]["gold"],
                                 **{name: {"pred": results[name][i][j]["pred"], "correct": results[name][i][j]["correct"],
                                           "prob": round(max(results[name][i][j]["probs"]), 3)} for name in results}}
                                for j in range(N_OPTIONS)]} for i, r in enumerate(rows)]
    saved = {"model": model_name, "n_questions": len(rows), "summary": summary, "questions": questions}
    path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    return saved


if __name__ == "__main__":
    main()
