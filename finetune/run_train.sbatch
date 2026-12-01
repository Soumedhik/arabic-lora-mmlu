#!/bin/bash
#SBATCH --job-name=dllora-train-only
#SBATCH --partition=cscc-gpu-p
#SBATCH -N1
#SBATCH -n12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=../logs/train_%x_%j.log
# Train LoRA adapters only (no evaluation); these are the small adapters shipped for demo.py.
# Usage (from finetune/): sbatch run_train.sbatch <model> <run> [train_lora.py args]  (one adapter per call)
#   e.g. sbatch run_train.sbatch qwen1.5b qwen1.5b_mcqar_r16_a32 --data mcq_ar --r 16 --alpha 32
set -euo pipefail
STORE=${STORE:-/nfs-stor/$USER/arabic-lora}
model=$1; run=$2; shift 2
ckpt=${CKPT_DIR:-$STORE/checkpoints/dllora}/$run

source /apps/local/anaconda3/conda_init.sh
conda activate $STORE/envs/nlp
export HF_HOME=$STORE/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "host $(hostname)  job $SLURM_JOB_ID  model $model  run $run  args $*"
python train_lora.py --model "$model" --out "$ckpt" "$@"
