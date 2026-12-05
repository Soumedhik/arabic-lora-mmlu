#!/bin/bash
#SBATCH --job-name=env-setup
#SBATCH --partition=cscc-cpu-p
#SBATCH -n4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=../logs/env_setup_%j.log
# Build the two conda environments of the project:
#   $STORE/envs/nlp   demo, LoRA training, log-probability evaluation, analysis   (../requirements.txt)
#   $STORE/envs/vllm  generation-based evaluation: inference.py, debiased.py        (../requirements-vllm.txt)
# Usage (from setup/): sbatch env.sbatch
set -uo pipefail
STORE=${STORE:-/nfs-stor/$USER/arabic-lora}
source /apps/local/anaconda3/conda_init.sh
mkdir -p "$STORE/envs" "$STORE/hf_cache" "$STORE/checkpoints/dllora"
hostname; echo "STORE=$STORE"; df -h "$STORE" | tail -1

if [[ ! -x $STORE/envs/nlp/bin/python ]]; then
  conda create -y -p "$STORE/envs/nlp" python=3.11 pip || { echo "conda create FAILED"; exit 1; }
fi
conda activate "$STORE/envs/nlp"
export HF_HUB_DISABLE_XET=1

retry() {  # retry <command...>: up to 6 attempts (the file systems have failed intermittently before)
  for attempt in 1 2 3 4 5 6; do
    echo "=== attempt $attempt: $* ($(date -Is))"
    "$@" && return 0
    sleep 10
  done
  echo "FAILED: $*"; return 1
}
retry pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128 || exit 1
retry pip install --no-cache-dir transformers==5.5.4 pyarrow==26.0.0 huggingface_hub==1.33.0 \
    peft==0.21.2 trl==1.16.0 accelerate==1.15.0 datasets==5.1.0 || exit 1
python -c "import torch, transformers, pyarrow, huggingface_hub as h, peft, trl, accelerate, datasets; \
print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, \
'| pyarrow', pyarrow.__version__, '| hub', h.__version__, '| peft', peft.__version__, '| trl', trl.__version__, \
'| accelerate', accelerate.__version__, '| datasets', datasets.__version__)"
echo "ENV nlp READY $(date -Is)"

# second environment for vLLM (it pins its own torch and transformers)
conda deactivate
if [[ ! -x $STORE/envs/vllm/bin/python ]]; then
  conda create -y -p "$STORE/envs/vllm" python=3.11 pip || { echo "conda create (vllm) FAILED"; exit 1; }
fi
conda activate "$STORE/envs/vllm"
retry pip install --no-cache-dir -r ../requirements-vllm.txt || exit 1
python -c "import vllm, torch, pyarrow; print('vllm', vllm.__version__, '| torch', torch.__version__, \
'cuda', torch.version.cuda, '| pyarrow', pyarrow.__version__)"
echo "ENV vllm READY $(date -Is)"
