# Can LoRA close the Arabic-English gap?

We fine-tune five instruction-tuned LLMs (Llama-3.1-8B, Mistral-7B-v0.3, Gemma-2-9B, Qwen2.5-7B,
Qwen2.5-1.5B) with LoRA and test them on ArabicMMLU and English MMLU.

- **CIDAR** (Arabic instructions) lowers Arabic accuracy for all five models. **AlpaGasus**, the English
  dataset CIDAR was made from, is the control.
- **MCQ**: LoRA on 14.6k Arabic multiple-choice questions (translated MMLU) raises circular ArabicMMLU
  accuracy for all five models. Two controls (random answer letters, the same questions in English) show
  that the gain needs correct answers but not Arabic.
- **Circular evaluation** asks every question in all rotations of its options, so a preference for one
  letter cannot change the score. **Arabic EXAMS** (537 questions) is a held-out second test set.

## Quick start: the demo

```
pip install -r requirements.txt     # python 3.11
python demo.py                      # 24 questions: base model vs. the two included LoRA adapters
python demo.py --n 48               # all 48 included questions
python demo.py --train              # also fine-tune a small adapter first (64 steps)
python demo.py --replot             # redraw the figures from demo_output/results.json, no model
```

No GPU, Slurm or dataset download is needed. A GPU is used if there is one. The demo:

1. loads Qwen2.5-1.5B-Instruct (3 GB, downloaded from the Hugging Face Hub on the first run);
2. loads the two adapters in `demo/adapters/`: CIDAR and MCQ;
3. scores each question with the base model and each adapter, using the probability of the option
   letters, in all four rotations of the options;
4. prints the accuracies and a worked example, and writes to `demo_output/`:
   - `demo.png`: answer letters, and the metrics with 95% intervals
   - `demo_questions.png`: every question in every rotation, right or wrong
   - `results.json`

**Run time:** about 6 minutes on 8 CPU threads, under a minute on a GPU.

**Expected result:** the MCQ adapter has the highest accuracy and almost never gives the same letter in
all four rotations. With 24 questions an accuracy has a standard error of about 7 points, so the order of
Base and CIDAR can flip. On the full test set, CIDAR lowers this model's circular accuracy by 1.8 points and
MCQ raises it by 2.4. `--train` runs only 64 of the 1,800 training steps, so it shows the training code but
not the gain.

## Repository structure

```
demo.py                  the demo (above)
demo/                    48 sample test questions, 1,024 MCQ training pairs, two small LoRA adapters
requirements.txt         dependencies (demo, training, log-probability evaluation, analysis)
requirements-vllm.txt    dependencies of the generation-based evaluation (separate environment, vLLM)
setup/                   build the conda environment, download models and datasets (Slurm)
finetune/
  pairs.py               training data: cidar, alpagasus, mcq_ar, and the controls mcq_ar_random, mcq_en
  train_lora.py          LoRA training (q/k/v/o attention projections, loss on the response only)
  run_*.sbatch           Slurm jobs: train, then evaluate
inference/
  data.py                benchmark loaders (ArabicMMLU, MMLU, Arabic EXAMS) and the few-shot pool
  prompts.py             prompt format (same for training and test) and option rotation
  models.py              model names and run groups
  inference.py           evaluation by generation + answer parsing (CIDAR study, vLLM)
  debiased.py            the same, in all option rotations (circular)
  logprob.py             evaluation by letter log-probability (MCQ study; --circular, --adapter)
  results.py             answer parsing and result files
  report.py              results.csv and table tab:main                      (no GPU)
  debiased_report.py     table tab:circular                                  (no GPU)
  compare_runs.py        base vs. fine-tuned, McNemar test, 95% intervals    (no GPU)
  make_figures.py        the MCQ figures of the report                       (no GPU)
  error_analysis.py      accuracy by subject group, table tab:groups         (no GPU)
  subject_analysis.py    per-task analysis of the base models                (no GPU)
  fertility.py           tokens per word, table tab:models                   (no GPU)
  check_overlap.py       near-duplicates between MCQ training and test       (no GPU)
  run_*.sbatch           Slurm jobs for the scripts above
outputs/                 every evaluation result: per-question answers (zipped) and summaries
```

Adapter runs are named `<model>_<data>_r<rank>_a<alpha>`, plus `_s<seed>`, `_n<train size>` or
`_lr<learning rate>` for variants. Runs without `_s` use seed 42.

## Setup

**Dependencies.** Two conda environments, both python 3.11; `sbatch setup/env.sbatch` builds both:

| Environment | Packages | Runs |
|---|---|---|
| `$STORE/envs/nlp` | `requirements.txt` | the demo, LoRA training, log-probability evaluation, all analysis scripts |
| `$STORE/envs/vllm` | `requirements-vllm.txt` | the generation-based evaluation (`inference.py`, `debiased.py`) |

vLLM pins its own torch and transformers, so it needs its own environment. Each `.sbatch` file activates the
right one. Only the `nlp` environment is needed for the demo and for every table and figure from `outputs/`.

**Datasets.** All are public on the Hugging Face Hub:

| Dataset | Used for |
|---|---|
| `MBZUAI/ArabicMMLU`, `cais/mmlu` | test sets |
| `OALL/Arabic_EXAMS` | held-out Arabic test set |
| `arbml/CIDAR`, `mlabonne/alpagasus` | instruction fine-tuning |
| `alexandrainst/m_mmlu` | MCQ fine-tuning (Arabic and English files) |

The scripts read models and datasets from the local cache only (`HF_HUB_OFFLINE=1`), so download them first:

```
cd setup
sbatch env.sbatch          # conda envs $STORE/envs/nlp and $STORE/envs/vllm (or pip install -r each requirements file)
hf auth login              # Llama-3.1 is gated: accept its license on the Hub first
sbatch download.sbatch     # datasets + Llama-3.1-8B; ALL_MODELS=1 adds the other four models
```

The job scripts use `STORE=/nfs-stor/$USER/arabic-lora` for the environment, the Hugging Face cache
(`hf_cache`) and the adapters (`checkpoints/dllora`); set `STORE` to change it. On a machine without Slurm,
run the `python` lines of the `.sbatch` files directly.

## Reproducing the results

**Train and evaluate** (GPU, 1 to 3 hours per adapter on one A100):

```
cd finetune
# CIDAR study: train, then evaluate by generation
sbatch -J llama8b_cidar_r16_a32 run_lora.sbatch llama8b llama8b_cidar_r16_a32 --data cidar --r 16 --alpha 32
# MCQ study: train, then evaluate by log-probability (0/3-shot, circular, EXAMS)
sbatch -J llama8b_mcqar_r16_a32 run_lora_logprob.sbatch llama8b llama8b_mcqar_r16_a32 --data mcq_ar --r 16 --alpha 32

cd ../inference
sbatch run_eval.sbatch llama8b mistral gemma2 qwen7b qwen1.5b    # base models, generation
sbatch -J debiased_llama8b run_debiased.sbatch llama8b           # circular, generation
sbatch run_exams.sbatch llama8b:base qwen7b:base                 # base models on Arabic EXAMS
```

**Tables and figures** (no GPU). Every evaluation result is already in `outputs/`, so these run without
training anything:

```
cd inference
python report.py ../outputs                       # tab:main
python debiased_report.py ../outputs/debiased     # tab:circular
python compare_runs.py ../outputs --model llama8b --runs llama8b_cidar_r16_a32 llama8b_mcqar_r16_a32   # tab:mcq
python make_figures.py ../outputs ../figures       # the MCQ figures of the report, written to figures/
python error_analysis.py ../outputs --shots 0
python fertility.py
```

The per-question answers are stored zipped in `outputs/raw_outputs*.zip` and unzipped automatically.

**Seeds.** Training uses seed 42 (43 and 44 for the seed runs). The MCQ option shuffling and the demo samples
use fixed seeds, and decoding is greedy. Re-running the baselines on another GPU type agreed within 0.6 points.
The full adapters are too large for the repository; only the two demo adapters are included (Qwen2.5-1.5B,
r=16, alpha=32, 2 epochs, trained with `finetune/run_train.sbatch`).

## Credits and AI assistance

- **Code:** written by the two authors for this project. It does not build on an existing codebase. It uses,
  without modification, PyTorch, Hugging Face Transformers, PEFT (LoRA), TRL (`SFTTrainer`) and vLLM.
- **Methods:** the prompt format and log-probability scoring follow the ArabicMMLU paper (Koto et al., 2024),
  and the circular evaluation follows MMBench (Liu et al., 2024).
- **Data:** ArabicMMLU (Koto et al., 2024), MMLU (Hendrycks et al., 2021), Arabic EXAMS (OALL),
  CIDAR (Alyafeai et al., 2024), AlpaGasus (Chen et al., 2024), `alexandrainst/m_mmlu`.
- **AI assistance:** Claude Code (Anthropic) was used to write, debug and run parts of the code (the training,
  evaluation, analysis and figure scripts, `demo.py`, the Slurm scripts) and to help draft the report and this
  README. The authors reviewed the code and the results.
