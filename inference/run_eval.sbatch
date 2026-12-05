#!/bin/bash
#SBATCH --job-name=dllora-eval
#SBATCH --partition=ws-ia
#SBATCH -N1
#SBATCH -n12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=../logs/eval_%j.log
# Usage (from inference/): sbatch run_eval.sbatch <model> [<model> ...] [-- extra inference.py args]
set -uo pipefail
STORE=${STORE:-/nfs-stor/$USER/arabic-lora}   # env, model cache and adapters live here
models=(); extra=()
while (($#)); do [[ $1 == -- ]] && { shift; extra=("$@"); break; }; models+=("$1"); shift; done

source /apps/local/anaconda3/conda_init.sh
conda activate $STORE/envs/vllm     # vLLM environment (requirements-vllm.txt)
export HF_HOME=$STORE/hf_cache HF_HUB_OFFLINE=1
echo "host $(hostname)  job $SLURM_JOB_ID  models ${models[*]}  extra ${extra[*]}"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv

status=0
for m in "${models[@]}"; do
  echo "=== START $m $(date -Is)"
  python inference.py --model "$m" "${extra[@]}"
  rc=$?; echo "=== END $m rc=$rc $(date -Is)"; ((rc)) && status=1
done
exit $status
