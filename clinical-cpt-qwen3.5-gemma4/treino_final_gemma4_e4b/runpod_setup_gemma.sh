#!/usr/bin/env bash
# Prepara o pod do RunPod (imagem runpod/pytorch 2.12.1) para o treino do Gemma 4 E4B.
# Uso (dentro do pod): bash /workspace/treino/treino_final_gemma4_e4b/runpod_setup_gemma.sh
# Pré-requisito: /workspace/dados (pacote_runpod.tar.gz já extraído) e /workspace/treino.
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1
cd /workspace
G=/workspace/treino/treino_final_gemma4_e4b

echo "== 1. dados do Gemma (<bos> em cada nota)"
(cd dados && sha256sum -c ../sha256_dados.txt)
python3 $G/preparar_dados_gemma.py /workspace/dados /workspace/dados_gemma

echo "== 2. pacotes (o torch da imagem fica: constraint impede troca; sem causal-conv1d: o Gemma não usa)"
python -c "import torch; print('torch==' + torch.__version__.split('+')[0])" > /tmp/constraints.txt
grep -vE '^(torch|torchvision|torchaudio)([=<> ]|$)' /workspace/treino/treino_final_qwen35_9b/requirements.txt > /tmp/req.txt
pip install -q -r /tmp/req.txt -c /tmp/constraints.txt

echo "== 3. LlamaFactory (mesmo commit do teste) + patch do collator (inofensivo no Gemma: pad = <pad>)"
[ -d /workspace/LlamaFactory ] || git clone -q https://github.com/hiyouga/LlamaFactory.git /workspace/LlamaFactory
cd /workspace/LlamaFactory && git checkout -q 1fded918ac47 && pip install -q -e . --no-deps
python /workspace/treino/treino_final_qwen35_9b/patch_lf_collator.py /workspace/LlamaFactory || true
python -c "import transformers, peft, llamafactory; print('transformers', transformers.__version__, '| peft', peft.__version__, '| llamafactory ok')"
echo "== pronto. Próximo: bash $G/runpod_treino_gemma.sh"
