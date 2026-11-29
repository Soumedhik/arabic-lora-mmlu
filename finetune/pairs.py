"""Fine-tuning data. Every dataset becomes a list of (prompt, response) chat pairs.

Instruction data (the CIDAR study):
  cidar          Arabic instructions (arbml/CIDAR, ~10k pairs)
  alpagasus      English control: the English dataset CIDAR was adapted from (~9k pairs)
Multiple-choice data (the MCQ study), all from the translated MMLU of alexandrainst/m_mmlu:
  mcq_ar         Arabic questions in the ArabicMMLU prompt format; the response is one letter
  mcq_ar_random  control: the same prompts, but the answer letter is random (carries no knowledge)
  mcq_en         control: the same questions in English with the MMLU prompt (is the effect Arabic-specific?)
"""
import glob
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

# the MCQ prompts are built with the evaluation code (inference/prompts.py), so training and test match
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))

DATASETS = {
    "cidar": "arbml/CIDAR",
    "alpagasus": "mlabonne/alpagasus",
    "mcq_ar": "alexandrainst/m_mmlu",
    "mcq_ar_random": "alexandrainst/m_mmlu",
    "mcq_en": "alexandrainst/m_mmlu",
}


def normalise(text: str) -> str:
    return " ".join(text.split())


def load_mcq(folder: str, seed: int, random_labels: bool = False, lang: str = "ar") -> list[tuple[str, str]]:
    """(prompt, letter) pairs from the translated MMLU (train + val + test files, ~14.6k questions, 4 options).

    lang="ar": the prompt is exactly the ArabicMMLU evaluation prompt. Questions with an empty or repeated
        option, and questions whose text also appears in the ArabicMMLU test set, are dropped.
    lang="en": the English originals of the same questions (same ids as the kept Arabic ones), MMLU prompt.
    random_labels=True: the same prompts, but the response is a uniformly random letter (a control: the
        format and the letter distribution are unchanged, the answers carry no knowledge).
    The options are shuffled with the seed, so each letter is the answer for about 25% of the questions.
    """
    from data import load_arabicmmlu
    from prompts import LETTERS, user_message

    shuffle_rng = random.Random(seed)
    label_rng = random.Random(seed + 1)  # separate stream, so the option shuffling is identical with and without it
    test_questions = {normalise(r["question"]) for r in load_arabicmmlu("test")}

    def read(language):
        for split in ("train", "val", "test"):
            for line in open(f"{folder}/data/{language}/{split}.jsonl", encoding="utf-8"):
                yield json.loads(line)

    def options_of(r):
        return [r[f"option_{k}"].strip() for k in "abcd"]

    def usable(r):  # the Arabic filters: a question, four non-empty and different options
        options = options_of(r)
        return bool(r["instruction"].strip()) and all(options) and len(set(options)) == 4

    arabic_ids = {r["id"] for r in read("ar") if usable(r) and normalise(r["instruction"]) not in test_questions}
    bench = "arabicmmlu" if lang == "ar" else "mmlu"

    pairs = {}   # (prompt, letter) -> None: a set that keeps the file order and drops exact duplicates
    random_letter = {}  # random_labels only: prompt -> its random letter (one example per prompt)
    dropped = 0
    for r in read(lang):
        options = options_of(r)
        if lang == "ar":
            if not usable(r):
                continue
            if normalise(r["instruction"]) in test_questions:
                dropped += 1
                continue
        elif r["id"] not in arabic_ids or not all(options):
            continue

        gold = options[ord(r["answer"].strip().upper()) - ord("A")]  # answer letter -> the correct option text
        shuffle_rng.shuffle(options)
        prompt = user_message(bench, {"question": r["instruction"].strip(), "context": "", "options": options})
        if random_labels:
            # a letter is drawn for every row, also for a repeated prompt, as in the trained run
            random_letter.setdefault(prompt, label_rng.choice(LETTERS[:4]))
        else:
            pairs.setdefault((prompt, LETTERS[options.index(gold)]), None)

    if random_labels:
        pairs = {(prompt, letter): None for prompt, letter in random_letter.items()}
    name = "mcq_ar_random" if random_labels else "mcq_ar" if lang == "ar" else "mcq_en"
    print(f"{name}: {len(pairs)} questions, {dropped} dropped (in the ArabicMMLU test set)", flush=True)
    return list(pairs)


def load_instructions(folder: str) -> list[tuple[str, str]]:
    """(prompt, response) pairs of CIDAR or AlpaGasus in file order, exact duplicates removed.
    An optional 'input' field is appended to the instruction after a blank line."""
    pairs = {}
    for r in pq.read_table(glob.glob(f"{folder}/data/*.parquet")[0]).to_pylist():
        prompt = r["instruction"].strip()
        if (r.get("input") or "").strip():
            prompt += "\n\n" + r["input"].strip()
        pairs.setdefault((prompt, r["output"].strip()), None)
    return list(pairs)


def as_chat(pairs: list[tuple[str, str]]) -> list[dict]:
    """The format of trl's SFTTrainer: the loss is computed on the 'completion' (the response) only."""
    return [{"prompt": [{"role": "user", "content": p}], "completion": [{"role": "assistant", "content": c}]}
            for p, c in pairs]


def load_pairs(name: str, size: int | None, seed: int) -> list[dict]:
    """Unique (prompt, response) pairs in a seeded random order, the first `size` of them (all if None)."""
    if name.startswith("mcq_"):
        # only the Arabic and English files of the multilingual repo are downloaded
        folder = snapshot_download(DATASETS[name], repo_type="dataset", local_files_only=True,
                                   allow_patterns=["data/ar/*", "data/en/*"])
        pairs = load_mcq(folder, seed, random_labels=name == "mcq_ar_random", lang="en" if name == "mcq_en" else "ar")
        random.Random(seed).shuffle(pairs)
        return as_chat(pairs[:size])

    folder = snapshot_download(DATASETS[name], repo_type="dataset", local_files_only=True)
    pairs = load_instructions(folder)
    random.Random(seed).shuffle(pairs)
    if size is not None and size > len(pairs):
        raise SystemExit(f"--train_size {size} > {len(pairs)} unique pairs in {name}")
    return as_chat(pairs[:size])
