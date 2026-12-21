#!/usr/bin/env bash
# Prepara o pod do RunPod (imagem runpod/pytorch 2.12.1, CUDA 12.8) para o treino do Qwen3.5-9B.
# Uso (dentro do pod): bash /workspace/treino/treino_final_qwen35_9b/runpod_setup.sh
# Pré-requisito: /workspace/pacote_runpod.tar.gz e /workspace/sha256_dados.txt enviados do PC.
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1  # Python do Ubuntu 24.04 da imagem bloqueia pip no sistema (PEP 668); no container é seguro
export PATH=/usr/local/cuda/bin:$PATH
cd /workspace

echo "== 1. dados"
[ -d dados ] || tar -xzf pacote_runpod.tar.gz
(cd dados && sha256sum -c ../sha256_dados.txt)

echo "== 2. GPU, torch e nvcc"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch, sys; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.version.cuda, '| gpu ok:', torch.cuda.is_available())"
if ! command -v nvcc >/dev/null; then
  export PATH=/usr/local/cuda/bin:$PATH
  command -v nvcc >/dev/null || { echo "SEM nvcc: instalar o compilador CUDA 12.8 (apt) antes de continuar"; exit 1; }
fi
nvcc --version | tail -2

echo "== 3. pacotes (o torch da imagem fica: constraint impede troca)"
python -c "import torch; print('torch==' + torch.__version__.split('+')[0])" > /tmp/constraints.txt
grep -vE '^(torch|torchvision|torchaudio)([=<> ]|$)' /workspace/treino/treino_final_qwen35_9b/requirements.txt > /tmp/req.txt
pip install -q -r /tmp/req.txt -c /tmp/constraints.txt

echo "== 4. causal-conv1d (caminho rápido do Qwen3.5, ~10 min)"
CC=gcc CXX=g++ CAUSAL_CONV1D_FORCE_BUILD=TRUE TORCH_CUDA_ARCH_LIST='9.0' MAX_JOBS=16 \
  pip install --no-build-isolation causal-conv1d==1.7.0 -c /tmp/constraints.txt
python -c "import causal_conv1d, fla; print('causal_conv1d + fla ok')"

echo "== 5. LlamaFactory (mesmo commit do teste) + patch do collator"
[ -d /workspace/LlamaFactory ] || git clone -q https://github.com/hiyouga/LlamaFactory.git /workspace/LlamaFactory
cd /workspace/LlamaFactory && git checkout -q 1fded918ac47 && pip install -q -e . --no-deps
python /workspace/treino/treino_final_qwen35_9b/patch_lf_collator.py /workspace/LlamaFactory
grep -q _PackedCollator /workspace/LlamaFactory/src/llamafactory/train/pt/workflow.py && echo "patch do collator ok"

echo "== pronto. Próximo: bash /workspace/treino/treino_final_qwen35_9b/runpod_treino.sh"
