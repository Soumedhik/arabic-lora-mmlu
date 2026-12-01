# LoRA fine-tuning on Arabic instructions: ArabicMMLU vs MMLU

Five instruction-tuned models (Llama-3.1-8B, Mistral-7B-v0.3, Gemma-2-9B, Qwen2.5-7B, Qwen2.5-1.5B)
are fine-tuned with LoRA on CIDAR (Arabic) and on AlpaGasus (its English source, as a control), then
evaluated on ArabicMMLU and English MMLU, 0- and 3-shot, with greedy decoding.

A second line of experiments scores answers by the log-probability of the option letter (as in the
ArabicMMLU paper) and adds a third training set, `mcq_ar`: 14.6k Arabic multiple-choice questions
(the Arabic translation of MMLU) in the ArabicMMLU prompt format with shuffled options and a
one-letter answer. Held-out Arabic EXAMS questions are used as an extra test set. The English MMLU
score of `mcq_ar` runs is contaminated (same questions), so only ArabicMMLU and EXAMS count.

## Demo (start here)

`demo.py` runs the core pipeline end to end on a small sample and prints and plots the result. It needs no
dataset download, no Slurm and no GPU (it uses one if there is one):

```
pip install -r requirements.txt        # python 3.11; torch, transformers, peft, matplotlib are enough for the demo
python demo.py                         # 24 questions, base model vs. the two shipped LoRA adapters
python demo.py --n 48                  # all 48 bundled questions
python demo.py --train                 # first fine-tune a new adapter for 64 steps on 1,024 bundled MCQ pairs (about 1 min on a GPU)
```

What it does: loads Qwen2.5-1.5B-Instruct (downloaded from the Hugging Face Hub on the first run, 3 GB), loads
the two LoRA adapters in `demo/adapters/` (trained with `finetune/train_lora.py`: `cidar` on the Arabic
instruction dataset, `mcqar` on 14.6k Arabic multiple-choice questions), and scores every question with the
base model and each adapter by the probability of the option letters, in all four rotations of the options
(the circular evaluation of the report). It prints the accuracy, the circular accuracy, how often a model gives
the same letter whatever the content, the distribution of the answer letters, and one worked example, and it
saves `demo_output/demo.png` (answer letters, and the metrics with 95% confidence intervals),
`demo_output/demo_questions.png` (every question in every rotation: right or wrong, and the letter answered;
`=` marks a model that gave the same letter in all four rotations) and `demo_output/results.json`.
`python demo.py --replot` redraws both figures from `results.json` in a second, without loading a model.

Expected result: the MCQ adapter follows the content of the options (it gives the same letter in all four
rotations for almost no question) and has the highest accuracy; with 24 questions the standard error of an
accuracy is about 7 points, so only large effects are visible and the base-vs-CIDAR order can flip (on the
full ArabicMMLU test set CIDAR lowers the circular accuracy of this model by 1.8 points and MCQ raises it by 2.4;
see `outputs/`). Qwen2.5-1.5B has almost no preference for a letter, so the letter bars are close to 25% for every
condition; the strong bias towards A in the report belongs to Llama and Mistral. To see it, run the demo with
the Llama adapters on a GPU (`--model meta-llama/Llama-3.1-8B-Instruct --adapter CIDAR=<dir> --adapter MCQ=<dir>`;
the adapters come from `finetune/train_lora.py`).
Run time with the default 24 questions: about 6 minutes on 8 CPU threads, under a minute on a GPU.
The 48 questions (`demo/sample_questions.json`) are a seeded random sample of ArabicMMLU test questions with
four options; the training pairs (`demo/train_sample.json`) come from the MCQ data, which contains none of
the ArabicMMLU test questions. `--train` shows the training path (loss on the answer letter, LoRA r=16);
64 steps are far fewer than the 1,800 of the real runs, so the new adapter ends close to the base model and
does not reproduce the gain of the shipped `mcqar` adapter.

## Layout

```
demo.py                 end-to-end demo on a small sample (see above)
demo/                   bundled demo data: sample_questions.json, train_sample.json, adapters/ (two small LoRA adapters)
setup/
  env.sbatch  download.sbatch   build the conda environment and download the models and datasets
finetune/
  train_lora.py         LoRA training (attention layers, loss on responses only)
  pairs.py              training data: CIDAR, AlpaGasus, mcq_ar and its controls mcq_ar_random, mcq_en
  run_lora.sbatch       train one adapter, then evaluate it (vLLM, generation)
  run_lora_logprob.sbatch   train one adapter, then log-probability evaluation incl. circular and EXAMS
  run_train.sbatch      train one adapter only (used for the adapters shipped in demo/adapters/)
inference/
  inference.py          main evaluation (0/3-shot, optional --adapter)
  debiased.py           circular evaluation: every rotation of the options
  logprob.py            log-probability evaluation (0/3-shot, --circular, --adapter, merged weights)
  run_logprob.sbatch    baselines with logprob.py;  run_exams.sbatch: held-out Arabic EXAMS
  compare_runs.py       base vs fine-tuned runs with paired tests (no GPU)
  check_overlap.py      word 4-gram overlap of the MCQ training questions with the test questions
  make_figures.py       the figures of the report (report/figures/), from outputs/ (no GPU)
  subject_analysis.py   per-task / level / consensus / position-bias tables (no GPU)
  data.py prompts.py    benchmark loading, few-shot pool, prompt format, option rotation (exams_ar only with --benchmarks)
  models.py             model names, run groups, vLLM loading
  results.py            answer parsing and result files
  report.py             results.csv + main tables
  debiased_report.py error_analysis.py fertility.py   analyses
outputs/
  baseline/  lora/<model>_<run>/  debiased/<run>/   _summary.json per run
  logprob/baseline/  logprob/lora/<run>/            same for the log-probability evaluation
  raw_outputs.zip       per-question .jsonl answers (generation runs), unzipped automatically on run
  raw_outputs_logprob.zip   the same for the log-probability runs (logprob/)
  results.csv  debiased_results.csv  error_analysis_{0,3}shot.csv  fertility.csv
```

Adapter runs are named `<model>_<data>_r<rank>_a<alpha>[_n<train size>][_s<seed>]`.
Runs without `_s` use seed 42. The `mcq_ar` runs are called `<model>_mcqar_r16_a32`; learning-rate
variants add `_lr<value>`. `mcq_ar` needs `alexandrainst/m_mmlu` (Arabic files) in the cache, and
the EXAMS test needs `OALL/Arabic_EXAMS`.

## Setup

One conda environment (python 3.11, versions in `requirements.txt`) is used for training and evaluation; the
generation-based scripts (`inference.py`, `debiased.py`) also need vLLM in their own environment.

```
cd setup
sbatch env.sbatch                 # conda env in $STORE/envs/nlp (or: pip install -r ../requirements.txt)
hf auth login                     # Llama-3.1 is gated: accept its license on the Hub first
sbatch download.sbatch            # datasets + Llama-3.1-8B into $STORE/hf_cache; ALL_MODELS=1 adds the other four models
```

Datasets (all public on the Hugging Face Hub): `MBZUAI/ArabicMMLU` and `cais/mmlu` (test sets), `OALL/Arabic_EXAMS`
(extra Arabic test set), `arbml/CIDAR` and `mlabonne/alpagasus` (fine-tuning), `alexandrainst/m_mmlu` (Arabic and
English multiple-choice questions for the MCQ runs). Models and datasets are read from the local Hugging Face cache
only (`HF_HUB_OFFLINE=1` in the job scripts), so download them first. The scripts assume the Slurm cluster of the
project; on another machine run the `python` commands inside the `sbatch` files directly.

| Variable | Default | Used for |
|---|---|---|
| `HF_HOME` | `$STORE/hf_cache` in the job scripts | Hugging Face cache |
| `STORE` | `/nfs-stor/$USER/arabic-lora` | conda env (`envs/nlp`), Hugging Face cache (`hf_cache`), adapters (`checkpoints`) |
| `CKPT_DIR` | `$STORE/checkpoints/dllora` | LoRA adapters |
| `OUT_DIR` | `outputs/baseline` (`outputs/` for fertility) | evaluation output |
| `GPU_MEM_UTIL` | `0.80` | vLLM GPU memory share |

## Running

From `finetune/`:

```
sbatch -J llama8b_cidar_r16_a32 run_lora.sbatch llama8b llama8b_cidar_r16_a32 --data cidar --r 16 --alpha 32
```

From `inference/`:

```
sbatch run_eval.sbatch llama8b mistral gemma2 qwen7b qwen1.5b      # baselines
sbatch -J debiased_llama8b run_debiased.sbatch llama8b             # circular evaluation

# log-probability evaluation (one environment: torch, transformers, peft, trl)
sbatch -J llama8b_mcqar_r16_a32 ../finetune/run_lora_logprob.sbatch llama8b llama8b_mcqar_r16_a32 --data mcq_ar --r 16 --alpha 32
sbatch run_exams.sbatch llama8b:base qwen7b:base
python compare_runs.py ../outputs --model llama8b --runs llama8b_cidar_r16_a32 llama8b_mcqar_r16_a32
python subject_analysis.py ../outputs --shots 0

python report.py ../outputs
python debiased_report.py ../outputs/debiased
python error_analysis.py ../outputs --shots 0
python fertility.py
```

The analysis scripts only read the saved outputs and do not need a GPU. The per-question `.jsonl`
files are stored in `outputs/raw_outputs.zip`. `inference.py`, `debiased.py`, `debiased_report.py`
and `error_analysis.py` unzip any missing ones when they start.

## Reproducibility

- Seeds: training uses seed 42 (and 43, 44 for the seed runs; `--seed`), the MCQ option shuffling and the
  demo samples use fixed seeds, and decoding is greedy. Log-probability scoring is deterministic up to GPU
  numerics (a re-run of the baselines on another GPU agreed within 0.6 points).
- Every number in the report is computed from the per-question outputs in `outputs/` by the analysis scripts
  (no GPU): `python report.py ../outputs`, `python compare_runs.py ...`, `python make_figures.py ../outputs ../report/figures`.
  The 60 CIDAR/AlpaGasus adapters and the MCQ adapters are large and not in the repository; they are re-trained
  by the commands above (1 to 3 hours each on one A100). The two small adapters of the demo are included
  (`demo/adapters/`) and were trained with `finetune/run_train.sbatch` (Qwen2.5-1.5B, r=16, alpha=32, 2 epochs, seed 42).
- The report is in `report/` (NeurIPS template, `FinalReport_mcq.tex`).

## Credits and AI assistance

- Libraries used, not modified: PyTorch, Hugging Face Transformers, PEFT (LoRA), TRL (`SFTTrainer`), vLLM.
- Benchmarks and datasets: ArabicMMLU (Koto et al., 2024), MMLU (Hendrycks et al., 2021), Arabic EXAMS (OALL),
  CIDAR (Alyafeai et al., 2024), AlpaGasus (Chen et al., 2024), the multilingual MMLU translation `alexandrainst/m_mmlu`.
  The prompt format and the log-probability scoring follow the ArabicMMLU paper; the circular evaluation follows
  MMBench (Liu et al., 2024). The code of the training, evaluation and analysis scripts was written by the two
  authors for this project on top of the libraries above.
- AI assistance: Claude Code (Anthropic) was used to write, debug and run parts of the code in this repository
  (the training and evaluation scripts, the analysis and figure scripts, `demo.py`, the Slurm scripts) and to help draft
  the report and this README. The authors reviewed the code and the results.
