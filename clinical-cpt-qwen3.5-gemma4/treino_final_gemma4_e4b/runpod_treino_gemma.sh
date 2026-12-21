#!/usr/bin/env bash
# Inicia o treino do Gemma 4 E4B em segundo plano (continua se o SSH cair). Log em /workspace/saida/treino_gemma.log
set -euo pipefail
export DISABLE_VERSION_CHECK=1 HF_HUB_ENABLE_HF_TRANSFER=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=${HF_HOME:-/workspace/hf_cache}
export $(tr "\0" "\n" < /proc/1/environ | grep -E "^HF_TOKEN=")   # token vem do secret do RunPod (SSH não herda)
mkdir -p /workspace/saida
cd /workspace/LlamaFactory
nohup llamafactory-cli train /workspace/treino/treino_final_gemma4_e4b/gemma4_e4b_lora_cpt.yaml \
  > /workspace/saida/treino_gemma.log 2>&1 &
echo "treino iniciado (PID $!). Acompanhar: tail -f /workspace/saida/treino_gemma.log"
