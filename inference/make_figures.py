"""Figures for the MCQ results (no GPU needed).

    python make_figures.py ../outputs ../report/figures [--png]    # --png also writes a preview next to each pdf

Reads <outputs>/logprob/baseline and <outputs>/logprob/lora/<run> (circular ArabicMMLU, 0-shot answers)
and writes fig_letters.pdf, fig_mcq_gain.pdf, fig_mcq_controls.pdf, fig_mcq_bias.pdf and fig_cidar_lr.pdf
(report: fig:letters, fig:mcq-gain, fig:mcq-controls, fig:mcq-bias, fig:lr).
Use --letters-only or --lr-only to draw just one of those figures.
Self-contained (json + matplotlib), so it also runs in the older plotting environment.
"""
import glob
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(sys.argv[1]) / "logprob"
FIG = Path(sys.argv[2])
FIG.mkdir(parents=True, exist_ok=True)

# validated categorical slots 1-3 (light surface), text in ink tokens, never in the series colour
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8d8c86"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42})

NAMES = {"mistral": "Mistral-7B", "llama8b": "Llama-3.1-8B", "qwen1.5b": "Qwen2.5-1.5B", "qwen7b": "Qwen2.5-7B",
         "gemma2": "Gemma-2-9B"}


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def folder(run):
    return OUT / ("baseline" if run == "base" else "lora/" + run)


def circular(run, model):
    per_q = defaultdict(list)
    for f in sorted(glob.glob(str(folder(run) / ("arabicmmlu_rot*/%s.jsonl" % model)))):
        for r in read(f):
            per_q[r["id"]].append(r["correct"])
    return {i: statistics.mean(v) for i, v in per_q.items()}


def share_a(run, model):
    recs = read(folder(run) / ("arabicmmlu_0shot/%s.jsonl" % model))
    return 100 * statistics.mean(r["pred"] == "A" for r in recs)


def result(run, model):
    """Circular accuracy of a run, its change from the base model and the 95% interval of that change."""
    base, cur = circular("base", model), circular(run, model)
    assert len(base) == len(cur) > 14000, (run, len(cur))
    diff = [cur[i] - base[i] for i in base]
    return {"acc": 100 * statistics.mean(cur.values()), "gain": 100 * statistics.mean(diff),
            "ci": 196 * statistics.pstdev(diff) / math.sqrt(len(diff)), "A": share_a(run, model),
            "base_acc": 100 * statistics.mean(base.values()), "base_A": share_a("base", model)}


def signed(x):
    """+4.3 / −3.1 with a real minus sign."""
    return ("%+.1f" % x).replace("-", "\u2212")


def clean(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.5)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    if "--png" in sys.argv:
        fig.savefig(FIG / name.replace(".pdf", ".png"), bbox_inches="tight", dpi=170)
    print("wrote", FIG / name)


# ---------------------------------------------------------------- figures
def letter_share(run, model, key):
    recs = read(folder(run) / ("arabicmmlu_0shot/%s.jsonl" % model))
    return [100 * sum(r[key] == l for r in recs) / len(recs) for l in "ABCDE"]


def letters_figure():
    """fig:letters: which letter each model answers (0-shot, original order) next to the gold letters."""
    gold = letter_share("base", "llama8b", "gold")
    runs = {"llama8b": ["llama8b_cidar_r16_a32", "llama8b_mcqar_r16_a32"], "mistral": ["mistral_mcqar_r16_a32_lr1e-4"],
            "gemma2": ["gemma2_mcqar_r16_a32"], "qwen7b": ["qwen7b_cidar_r16_a32", "qwen7b_mcqar_r16_a32"],
            "qwen1.5b": ["qwen1.5b_mcqar_r16_a32"]}
    style = {"gold": ("Gold answers", "#c9c8c2"), "base": ("Base model", "#52514e"),
             "cidar": ("+ CIDAR", ORANGE), "mcq": ("+ Arabic MCQ", BLUE)}
    fig, axes = plt.subplots(2, 3, figsize=(5.6, 4.0), sharey=True)
    for ax, model in zip(axes.flat, ["llama8b", "mistral", "gemma2", "qwen7b", "qwen1.5b"]):
        series = [("gold", gold), ("base", letter_share("base", model, "pred"))]
        for run in runs[model]:
            series.append(("cidar" if "cidar" in run else "mcq", letter_share(run, model, "pred")))
        width = 0.8 / len(series)
        for k, (name, vals) in enumerate(series):
            xs = [i - 0.4 + width * (k + 0.5) for i in range(5)]
            ax.bar(xs, vals, width=width * 0.92, color=style[name][1], zorder=3)
            if vals[0] >= 45:  # label only the outliers; the other values are read from the axis
                ax.text(xs[0], vals[0] + 1.2, "%.0f" % vals[0], ha="center", va="bottom", fontsize=6.5, color=INK2, zorder=6)
        ax.set_xticks(range(5))
        ax.set_xticklabels(list("ABCDE"))
        ax.set_title(NAMES[model], fontsize=8, loc="left", color=INK)
        ax.set_ylim(0, 72)
        clean(ax, "y")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of answers (%)")
    axes[1, 2].axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for l, c in style.values()]
    axes[1, 2].legend(handles=handles, loc="center left", frameon=False, fontsize=7.5)
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    save(fig, "fig_letters.pdf")
    plt.close(fig)


def lr_figure():
    """fig:lr: CIDAR learning rate on Llama. All runs have 2 epochs, so only the learning rate changes."""
    runs = [("$2\\times10^{-4}$", "llama8b_cidar_r16_a32"), ("$10^{-4}$", "llama8b_cidar_r16_a32_lr1e-4"),
            ("$2\\times10^{-5}$", "llama8b_cidar_r16_a32_lr2e-5")]
    res = [result(r, "llama8b") for _, r in runs]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for i, r in enumerate(res):
        ax.bar(i, r["gain"], width=0.5, color=ORANGE, zorder=3)
        ax.errorbar(i, r["gain"], yerr=r["ci"], color=INK2, linewidth=0.8, capsize=2, zorder=4)
        ax.text(i, r["gain"] - r["ci"] - 0.7, "%s\nanswers A: %.0f%%" % (signed(r["gain"]), r["A"]), ha="center",
                va="top", fontsize=7, color=INK)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for n, _ in runs])
    ax.set_xlabel("Learning rate (2 epochs)")
    ax.set_ylabel("Change in circular\nArabicMMLU (points)")
    ax.set_ylim(-12.2, 1)
    ax.set_xlim(-0.75, 2.75)
    clean(ax, "y")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    save(fig, "fig_cidar_lr.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- the MCQ runs of the report
MCQ = {"mistral": ["mistral_mcqar_r16_a32_lr1e-4", "mistral_mcqar_r16_a32_lr5e-5"],
       "llama8b": ["llama8b_mcqar_r16_a32", "llama8b_mcqar_r16_a32_s43", "llama8b_mcqar_r16_a32_s44"],
       "qwen1.5b": ["qwen1.5b_mcqar_r16_a32"], "qwen7b": ["qwen7b_mcqar_r16_a32"], "gemma2": ["gemma2_mcqar_r16_a32"]}
CIDAR = {"llama8b": ["llama8b_cidar_r16_a32"], "qwen7b": ["qwen7b_cidar_r16_a32"]}
ALPA = {"llama8b": ["llama8b_alpagasus_r16_a32"]}


def mean(rs, k):
    return statistics.mean(r[k] for r in rs)


def gain_figure(mcq):
    """fig:mcq-gain: change in circular accuracy per model and run, MCQ next to CIDAR and AlpaGasus."""
    order = sorted(MCQ, key=lambda m: -mean(mcq[m], "gain"))  # largest MCQ gain on top
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    series = [("Arabic MCQ (ours)", BLUE, "o", mcq),
              ("CIDAR", ORANGE, "s", {m: [result(r, m) for r in v] for m, v in CIDAR.items()}),
              ("AlpaGasus", AQUA, "D", {m: [result(r, m) for r in v] for m, v in ALPA.items()})]
    offsets = {"Arabic MCQ (ours)": -0.24, "CIDAR": 0.0, "AlpaGasus": 0.24}
    for row, model in enumerate(order):
        for label, colour, marker, data in series:
            if model not in data:
                continue
            runs = data[model]
            for k, r in enumerate(runs):
                y = row + offsets[label] + (k - (len(runs) - 1) / 2) * 0.07
                ax.errorbar(r["gain"], y, xerr=r["ci"], fmt=marker, color=colour, ecolor=colour, elinewidth=1.0,
                            capsize=0, markersize=5.5, markeredgecolor="#fcfcfb", markeredgewidth=0.8, zorder=3)
            ax.text(max(r["gain"] + r["ci"] for r in runs) + 0.25, row + offsets[label],
                    signed(mean(runs, "gain")) + (" (%d runs)" % len(runs) if len(runs) > 1 else ""),
                    va="center", ha="left", fontsize=7, color=INK2)
    ax.axvline(0, color=INK, linewidth=0.8, zorder=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAMES[m] for m in order])
    ax.set_ylim(len(order) - 0.45, -0.55)
    ax.set_xlim(-9, 10.5)
    ax.set_xlabel("Change in circular ArabicMMLU accuracy vs. base model (points, 95% CI)")
    clean(ax)
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="none", markersize=5.5, label=l) for l, c, m, _ in series]
    ax.legend(handles=handles, loc="lower left", frameon=False, ncol=1, fontsize=7.5, handletextpad=0.3)
    save(fig, "fig_mcq_gain.pdf")
    plt.close(fig)


def controls_figure():
    """fig:mcq-controls: Llama, circular accuracy for each kind of training data (with the two MCQ controls)."""
    base_acc = result("llama8b_mcqar_r16_a32", "llama8b")["base_acc"]
    ar_runs = [result(r, "llama8b") for r in MCQ["llama8b"]]
    bars = [("Base model", base_acc, GRAY),
            ("CIDAR (Arabic instructions)", result("llama8b_cidar_r16_a32", "llama8b")["acc"], ORANGE),
            ("AlpaGasus (English instructions)", result("llama8b_alpagasus_r16_a32", "llama8b")["acc"], AQUA),
            ("MCQ, random answers", result("llama8b_mcqrandom_r16_a32", "llama8b")["acc"], BLUE),
            ("MCQ, Arabic (mean of 3 seeds)", mean(ar_runs, "acc"), BLUE),
            ("MCQ, English (same questions)", result("llama8b_mcqen_r16_a32", "llama8b")["acc"], BLUE)]
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    for i, (name, acc, colour) in enumerate(bars):
        ax.barh(i, acc, height=0.5, color=colour, zorder=3)
        delta = "" if i == 0 else " (%s)" % signed(acc - base_acc)
        ax.text(acc + 0.8, i, "%.1f%s" % (acc, delta), va="center", ha="left", fontsize=7.5, color=INK)
    chance = 29.4  # mean of 1 / (number of options) over the ArabicMMLU test questions
    ax.axvline(chance, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=4)
    ax.text(chance - 0.6, len(bars) - 0.45, "chance 29.4", ha="right", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels([b[0] for b in bars])
    ax.set_ylim(len(bars) - 0.35, -0.55)
    ax.set_xlim(0, 72)
    ax.set_xlabel("Circular ArabicMMLU accuracy, Llama-3.1-8B (%)")
    clean(ax)
    save(fig, "fig_mcq_controls.pdf")
    plt.close(fig)


def bias_figure(mcq):
    """fig:mcq-bias: the MCQ gain against the base model's bias toward A and its circular accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.7), sharey=True)
    pts = {m: (mean(mcq[m], "base_A"), mean(mcq[m], "base_acc"), mean(mcq[m], "gain")) for m in MCQ}
    nudge = {"qwen7b": (0.5, 0.42), "gemma2": (0.5, -0.38), "qwen1.5b": (0.5, 0.0), "mistral": (0.5, 0.0),
             "llama8b": (0.5, 0.0)}
    for ax, k, xlabel in ((axes[0], 0, "Base model answers A (%), 0-shot"),
                          (axes[1], 1, "Base model circular accuracy (%)")):
        for m, p in pts.items():
            ax.plot(p[k], p[2], "o", color=BLUE, markersize=6, markeredgecolor="#fcfcfb", markeredgewidth=0.8, zorder=3)
            dx, dy = nudge[m]
            ax.text(p[k] + dx * (1 if k == 0 else 0.9), p[2] + dy, NAMES[m], fontsize=7, color=INK2,
                    ha="left", va="center")
        ax.set_xlabel(xlabel)
        clean(ax, "both")
    axes[0].axvline(31.2, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
    axes[0].text(31.7, 7.6, "gold: A for 31.2%", fontsize=6.5, color=INK2, va="center")
    axes[0].set_ylabel("Gain from Arabic MCQ (points)")
    axes[0].set_xlim(28, 66)
    axes[1].set_xlim(34, 68)
    axes[0].set_ylim(0, 8)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_mcq_bias.pdf")
    plt.close(fig)


def main():
    if "--letters-only" in sys.argv:
        letters_figure()
        return
    if "--lr-only" in sys.argv:
        lr_figure()
        return
    mcq = {m: [result(r, m) for r in runs] for m, runs in MCQ.items()}
    letters_figure()
    gain_figure(mcq)
    controls_figure()
    bias_figure(mcq)
    lr_figure()


if __name__ == "__main__":
    main()
