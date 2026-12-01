#!/bin/bash
#SBATCH --job-name=demo
#SBATCH --partition=cscc-gpu-p
#SBATCH -N1
#SBATCH -n8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/demo_%j.log
# Run demo.py on one GPU of the cluster (all 48 questions): sbatch demo.sbatch
set -euo pipefail
STORE=${STORE:-/nfs-stor/$USER/arabic-lora}
source /apps/local/anaconda3/conda_init.sh
conda activate $STORE/envs/nlp
export HF_HOME=$STORE/hf_cache HF_HUB_OFFLINE=1
python demo.py --n 48 --out demo_output
