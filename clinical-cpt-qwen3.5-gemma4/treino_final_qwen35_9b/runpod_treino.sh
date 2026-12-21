#!/usr/bin/env bash
# Inicia o treino do Qwen3.5-9B em segundo plano (continua mesmo se o SSH cair). Log em /workspace/saida/treino_qwen.log
# Uso (dentro do pod): bash /workspace/treino/treino_final_qwen35_9b/runpod_treino.sh
set -euo pipefail
export DISABLE_VERSION_CHECK=1 HF_HUB_ENABLE_HF_TRANSFER=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=${HF_HOME:-/workspace/hf_cache}
mkdir -p /workspace/saida
cd /workspace/LlamaFactory
nohup llamafactory-cli train /workspace/treino/treino_final_qwen35_9b/qwen35_9b_lora_cpt.yaml \
  > /workspace/saida/treino_qwen.log 2>&1 &
echo "treino iniciado (PID $!). Acompanhar: tail -f /workspace/saida/treino_qwen.log"
