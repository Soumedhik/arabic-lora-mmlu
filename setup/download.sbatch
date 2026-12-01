#!/bin/bash
#SBATCH --job-name=hf-download
#SBATCH --partition=cscc-cpu-p
#SBATCH -n2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=../logs/hf_download_%j.log
# Download the data and model into $STORE/hf_cache. Llama (and the other models) are gated, so run
# `hf auth login` once on the login node first: the token in ~/.cache/huggingface/token is used here.
# Usage (from setup/): sbatch download.sbatch               # datasets + Llama-3.1-8B-Instruct
#                      ALL_MODELS=1 sbatch download.sbatch   # also the other four models
set -uo pipefail
STORE=${STORE:-/nfs-stor/$USER/arabic-lora}
source /apps/local/anaconda3/conda_init.sh
conda activate "$STORE/envs/nlp"
export HF_HOME=$STORE/hf_cache HF_HUB_DISABLE_XET=1
[[ -s $HOME/.cache/huggingface/token ]] && export HF_TOKEN=$(cat "$HOME/.cache/huggingface/token")
hostname; echo "HF_HOME=$HF_HOME  token: $([[ -n ${HF_TOKEN:-} ]] && echo present || echo MISSING)"

fail=0
dl() {  # dl <repo> [hf download options...]
  for attempt in 1 2 3 4 5; do
    echo "=== $* attempt $attempt $(date -Is)"
    hf download "$@" && return 0
    sleep 15
  done
  echo "FAILED: $*"; fail=1
}
dl MBZUAI/ArabicMMLU --repo-type dataset
dl cais/mmlu --repo-type dataset
dl arbml/CIDAR --repo-type dataset
dl mlabonne/alpagasus --repo-type dataset
dl OALL/Arabic_EXAMS --repo-type dataset
dl alexandrainst/m_mmlu --repo-type dataset --include "data/ar/*" --include "data/en/*"
dl meta-llama/Llama-3.1-8B-Instruct --exclude "original/*"
if [[ ${ALL_MODELS:-0} == 1 ]]; then
  dl Qwen/Qwen2.5-1.5B-Instruct
  dl Qwen/Qwen2.5-7B-Instruct
  dl mistralai/Mistral-7B-Instruct-v0.3 --exclude "consolidated.safetensors"
  dl google/gemma-2-9b-it
fi
du -sh "$HF_HOME"
echo "DOWNLOAD DONE fail=$fail $(date -Is)"
exit $fail
