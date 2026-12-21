"""Gera as continuações dos contextos da avaliação humana (AV1 + AV2) com 4 modelos, para a planilha cega.

Uso (desta pasta):  modal run gerar_aval_modal.py --entrada contextos.json --saida geracoes.json [--familias medgemma]
2 contêineres H100 em paralelo: [Qwen base, Qwen fine-tunado] e [Gemma base, Gemma fine-tunado].
Fine-tunados = modelos fundidos privados no Hugging Face (segredo Modal "huggingface").
Mesma amostragem do benchmark (T=0,7, top-p 0,9, até 200 tokens novos, semente 0); para no EOS nativo.
Gemma recebe <bos> no início (como no treino); Qwen não tem BOS.
"""
import json, os
import modal

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu22.04", add_python="3.11")  # nvcc p/ compilar o causal-conv1d
    .apt_install("git", "build-essential")
    .pip_install("torch==2.12.1", "torchvision", "ninja", "packaging", "wheel", "setuptools")  # torchvision junto: escolhe a versão do torch 2.12.1
    # caminho rápido do Qwen3.5 (atenção linear): sem ele a geração cai em PyTorch puro (lenta)
    .run_commands("CC=gcc CXX=g++ CAUSAL_CONV1D_FORCE_BUILD=TRUE TORCH_CUDA_ARCH_LIST='9.0' MAX_JOBS=16 "
                  "pip install --no-build-isolation causal-conv1d==1.7.0")
    .pip_install("transformers==5.12.0", "peft==0.21.2", "accelerate==1.15.0", "flash-linear-attention==0.5.2",
                 "sentencepiece", "safetensors", "hf-transfer", "einops", "numpy", "pillow", "torch==2.12.1")  # torch travado: o causal-conv1d foi compilado contra ele
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/tmp/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .run_commands("python -c \"import torch, causal_conv1d_cuda, fla, transformers; print('torch', torch.__version__, '| causal_conv1d ok | transformers', transformers.__version__)\"")
)
app = modal.App("cpt-clinico-aval-humana", image=image)
PARES = {"qwen": [("qwen_base", "Qwen/Qwen3.5-9B-Base"), ("qwen_ft", "Gabs1346/qwen3.5-9b-cpt-clinico-ptbr")],
         "gemma": [("gemma_base", "google/gemma-4-E4B"), ("gemma_ft", "Gabs1346/gemma-4-e4b-cpt-clinico-ptbr")],
         "medgemma": [("medgemma_base", "google/medgemma-4b-pt")],  # Gemma 3 4B médico, pré-treinado (gated)
         "tucano_base": [("tucano_base", "Polygl0t/Tucano3-4B-Base")],    # Tucano 3, só pré-treino
         # modelos antigos do MED-LLM-BR (BRACIS 2024) e os bases de verdade (conferido pelos pesos: antigos/checar_bases_modal.py)
         "llama2": [("llama2_base", "meta-llama/Llama-2-7b-hf"), ("llama2_clinicalbr", "pucpr-br/Clinical-BR-LlaMA-2-7B")],
         "mistral": [("mistral_base", "mistralai/Mistral-7B-v0.1"), ("mistral_clinicalbr", "pucpr-br/Clinical-BR-Mistral-7B-v0.2")]}


@app.function(cpu=1, timeout=300, secrets=[modal.Secret.from_name("huggingface")])
def checar_acesso(repos: list):
    """Confere, sem GPU, se o token do segredo consegue baixar cada repositório (gated / privado)."""
    from huggingface_hub import hf_hub_download
    r = {}
    for repo in repos:
        try: hf_hub_download(repo, "config.json"); r[repo] = "ok"
        except Exception as e: r[repo] = f"{type(e).__name__}: {str(e)[:200]}"
    return r


@app.function(gpu="H100", timeout=1500, memory=65536, cpu=8, secrets=[modal.Secret.from_name("huggingface")])
def gerar(familia: str, textos: list, max_new: int = 200, seed: int = 0):
    import torch, transformers
    out = {}
    for nome, repo in PARES[familia]:
        tok = transformers.AutoTokenizer.from_pretrained(repo)
        try: m = transformers.AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda").eval()
        except ValueError: m = transformers.AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda").eval()
        print(f"{nome}: {repo} carregado ({type(m).__name__})", flush=True)
        bos = [tok.bos_token_id] if (familia != "qwen" and tok.bos_token_id is not None) else []
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = [bos + tok(t, add_special_tokens=False).input_ids for t in textos]
        L = max(map(len, ids))
        x = torch.tensor([[pad] * (L - len(i)) + i for i in ids], device="cuda")
        att = torch.tensor([[0] * (L - len(i)) + [1] * len(i) for i in ids], device="cuda")
        torch.manual_seed(seed)
        with torch.no_grad():
            g = m.generate(input_ids=x, attention_mask=att, max_new_tokens=max_new, do_sample=True, temperature=0.7,
                           top_p=0.9, pad_token_id=pad, eos_token_id=tok.eos_token_id)
        res = []
        for row in g[:, L:].tolist():
            fim = tok.eos_token_id in row
            row = row[:row.index(tok.eos_token_id)] if fim else row
            res.append({"texto": tok.decode(row, skip_special_tokens=True), "terminou_eos": fim, "tokens": len(row)})
        out[nome] = res
        print(f"{nome}: {sum(r['terminou_eos'] for r in res)}/{len(res)} terminaram com EOS", flush=True)
        del m; torch.cuda.empty_cache()
    return out


@app.local_entrypoint()
def main(entrada: str, saida: str, familias: str = "qwen,gemma"):
    fams = familias.split(",")
    acesso = checar_acesso.remote([r for f in fams for _, r in PARES[f]])
    print("acesso:", acesso)
    if any(v != "ok" for v in acesso.values()): raise SystemExit("sem acesso a algum repositório: nada foi gerado")
    ctx = json.load(open(entrada, encoding="utf-8"))
    textos = [c["entrada_modelo"] for c in ctx]
    calls = {f: gerar.spawn(f, textos) for f in fams}
    r = {}
    for f, c in calls.items(): r.update(c.get())
    json.dump(r, open(saida, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("salvo em", saida, {k: len(v) for k, v in r.items()})
