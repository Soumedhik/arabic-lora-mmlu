"""Near-duplicate check between the mcq_ar training questions and the test sets (no GPU needed).

    python check_overlap.py ../outputs

Normalises Arabic text (diacritics, alef/ya variants, punctuation), turns each question into a set of
word 4-grams and flags a test question when its Jaccard similarity with some training question is
at least 0.5 (also reported at 0.7 and 0.9). Questions with fewer than 4 words are compared as a whole.
Tests: ArabicMMLU test and Arabic EXAMS test. Writes <outputs>/overlap_check.csv with the flagged pairs.
Report: the near-duplicate check of the MCQ training data (section 3.3).
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from huggingface_hub import snapshot_download

from data import load_arabicmmlu, load_exams_ar

THRESHOLDS = (0.5, 0.7, 0.9)
DIACRITICS = re.compile("[ً-ٰٟـ]")
NON_WORD = re.compile(r"[^\w\s]|_")


def normalise(text: str) -> list[str]:
    """Words of a question with Arabic spelling variants unified, so trivial differences do not hide a duplicate."""
    text = DIACRITICS.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    return NON_WORD.sub(" ", text.lower()).split()


def shingles(words: list[str], n: int = 4) -> frozenset:
    """The set of word n-grams. Jaccard(a, b) = |a & b| / |a | b| measures how much two questions share."""
    if len(words) < n:
        return frozenset([" ".join(words)])
    return frozenset(" ".join(words[i: i + n]) for i in range(len(words) - n + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("outputs", type=Path)
    args = p.parse_args()

    folder = snapshot_download("alexandrainst/m_mmlu", repo_type="dataset", local_files_only=True,
                               allow_patterns=["data/ar/*"])
    train = []
    for split in ("train", "val", "test"):
        for line in open(f"{folder}/data/ar/{split}.jsonl", encoding="utf-8"):
            train.append(json.loads(line)["instruction"])
    train_sh = [shingles(normalise(q)) for q in train]
    index = defaultdict(list)  # shingle -> training questions that contain it, so we compare only candidates
    for i, sh in enumerate(train_sh):
        for g in sh:
            index[g].append(i)
    print(f"{len(train)} training questions, {len(index)} distinct shingles", flush=True)

    flagged = []
    for name, loader in (("arabicmmlu_test", load_arabicmmlu), ("exams_ar_test", load_exams_ar)):
        test = loader("test")
        counts = {t: 0 for t in THRESHOLDS}
        for r in test:
            sh = shingles(normalise(r["question"]))
            shared = defaultdict(int)
            for g in sh:
                for i in index.get(g, ()):
                    shared[i] += 1
            best, best_i = 0.0, -1
            for i, c in shared.items():
                jac = c / (len(sh) + len(train_sh[i]) - c)
                if jac > best:
                    best, best_i = jac, i
            for t in THRESHOLDS:
                counts[t] += best >= t
            if best >= THRESHOLDS[0]:
                flagged.append((name, r["id"], round(best, 3), r["question"][:120].replace("\n", " "),
                                train[best_i][:120].replace("\n", " ")))
        print(f"{name}: {len(test)} questions; with a training question at Jaccard >= "
              + ", ".join(f">={t}: {counts[t]} ({100 * counts[t] / len(test):.2f}%)" for t in THRESHOLDS), flush=True)

    flagged.sort(key=lambda x: -x[2])
    out = args.outputs / "overlap_check.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_set", "test_id", "jaccard", "test_question", "closest_training_question"])
        w.writerows(flagged)
    print(f"{len(flagged)} flagged pairs -> {out}")
    for row in flagged[:5]:
        print(row[:3], "\n  test :", row[3], "\n  train:", row[4])


if __name__ == "__main__":
    main()
