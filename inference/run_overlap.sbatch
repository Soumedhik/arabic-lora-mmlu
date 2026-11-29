#!/bin/bash
#SBATCH --job-name=overlap
#SBATCH --partition=cscc-cpu-p
#SBATCH -n2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=../logs/overlap_%j.log
# Near-duplicate check of the mcq_ar training questions against ArabicMMLU and EXAMS (CPU only).
# Usage (from inference/): sbatch run_overlap.sbatch
set -euo pipefail
STORE=${STORE:-/nfs-stor/$USER/arabic-lora}   # env, model cache and adapters live here
source /apps/local/anaconda3/conda_init.sh
conda activate $STORE/envs/nlp
export HF_HOME=$STORE/hf_cache HF_HUB_OFFLINE=1
python check_overlap.py ../outputs
