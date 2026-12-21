"""Funde o adaptador LoRA no modelo base e envia o modelo completo para um repositório PRIVADO no Hugging Face.

Uso (desta pasta), com o segredo Modal "huggingface" (HF_TOKEN com permissão de escrita) já criado:
  modal run --detach merge_hf_modal.py --modelo qwen  --repo qwen3.5-9b-cpt-clinico-ptbr
  modal run --detach merge_hf_modal.py --modelo gemma --repo gemma-4-e4b-cpt-clinico-ptbr

A fusão usa a mesma lógica do eval_base.py (a usada nos benchmarks): classe de texto + chaves do adaptador sem
".language_model.". Antes de enviar: recarrega o modelo salvo do disco e confere que a perda num texto sintético
bate com a do modelo fundido em memória e que é bem menor que a do modelo base. Recusa enviar para repositório público.
"""
import os, json, shutil, tempfile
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
app = modal.App("cpt-clinico-merge-hf", image=image)
adapt = modal.Volume.from_name("cpt-adaptadores")
MODELOS = {"qwen": ("Qwen/Qwen3.5-9B-Base", "/adapt/qwen35_9b_2ep"),
           "gemma": ("google/gemma-4-E4B", "/adapt/gemma4_e4b_2ep"),
           "gemma_ep1": ("google/gemma-4-E4B", "/adapt/gemma4_e4b_ep1_ckpt3360")}
DT_NAME = "bfloat16"

# texto 100% sintético (sem paciente real), só para conferir a fusão
TEXTO = ("Especialidade: Cardiologia\nPaciente refere dispneia aos médios esforços há 2 semanas, nega dor torácica. "
         "HAS em uso de losartana 50 mg 12/12h. Ao exame: BEG, corado, hidratado, eupneico. ACV: RCR 2T, BNF, sem sopros. "
         "AP: MV+ bilateralmente, sem RA. MMII sem edema. Conduta: solicito ecocardiograma e ECG, retorno com exames.")


def load_text_model(name, dt):
    import transformers
    last = None
    for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        if not hasattr(transformers, cls): continue
        try:
            m = getattr(transformers, cls).from_pretrained(name, dtype=dt, device_map="cuda")
            print(f"carregado com {cls}: {type(m).__name__}", flush=True); return m
        except Exception as e: last = e; print(f"{cls} falhou: {str(e)[:200]}", flush=True)
    raise last


def adapter_for(model, path):  # cópia do eval_base.py
    from safetensors.torch import load_file, save_file
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    names = {n for n, _ in model.named_modules()}
    def module_of(k): return k.replace("base_model.model.", "", 1).rsplit(".lora_", 1)[0]
    if all(module_of(k) in names for k in sd): return path, len(sd), 0
    new, skipped = {}, 0
    for k, v in sd.items():
        k2 = k.replace(".language_model.", ".")
        if module_of(k2) in names: new[k2] = v
        elif any(x in k2 for x in (".visual.", ".vision", ".audio", "mtp", "embed_vision", "embed_audio")): skipped += 1
        else: raise RuntimeError(f"chave do adaptador sem módulo correspondente: {k}")
    tmp = tempfile.mkdtemp(prefix="adapter_")
    for f in os.listdir(path):
        if f.endswith(".json"): shutil.copy(os.path.join(path, f), tmp)
    cp = os.path.join(tmp, "adapter_config.json"); cfg = json.load(open(cp))
    if isinstance(cfg.get("target_modules"), list):
        cfg["target_modules"] = sorted({t.replace("language_model.", "", 1) if t.startswith("language_model.") else t
                                        for t in cfg["target_modules"]})
        json.dump(cfg, open(cp, "w"), indent=1)
    save_file(new, os.path.join(tmp, "adapter_model.safetensors"))
    return tmp, len(new), skipped


def perda(m, tok, texto):
    import torch
    ids = tok(texto, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    with torch.no_grad(): return m(ids, labels=ids).loss.item()


CARD = """---
base_model: {base}
library_name: transformers
pipeline_tag: text-generation
language: [pt]
tags: [clinical, portuguese, continued-pretraining, lora-merged]
---
# {repo}

**Repositório privado. Não tornar público.**

`{base}` com pré-treino continuado (CPT) em notas clínicas em português do Brasil anonimizadas (LoRA r128/α256,
2 épocas, ~{tokens}M tokens vistos), com o adaptador LoRA já fundido nos pesos (bf16). Só a parte de texto do modelo.

Modelo base (não instruído): continua texto, não segue instruções. Pode reproduzir nomes substitutos da anonimização e
trechos memorizados do treino. Não usar para decisão clínica.

Uso: `AutoModelForCausalLM.from_pretrained("{repo_id}", dtype="bfloat16")` com o tokenizador deste repositório;
termina a nota no EOS nativo do base (`{eos}`).
"""


@app.function(gpu="H100", timeout=3 * 3600, volumes={"/adapt": adapt}, memory=65536, cpu=8,
              secrets=[modal.Secret.from_name("huggingface")])
def fundir_e_enviar(modelo: str, repo: str):
    import torch, transformers
    from peft import PeftModel
    from huggingface_hub import HfApi
    base, adapter = MODELOS[modelo]
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = repo if "/" in repo else f"{api.whoami()['name']}/{repo}"
    if api.repo_exists(repo_id) and not api.repo_info(repo_id).private:
        raise RuntimeError(f"{repo_id} já existe e é PÚBLICO: não envio nada")

    tok = transformers.AutoTokenizer.from_pretrained(base)
    m = load_text_model(base, torch.bfloat16).eval()
    p_base = perda(m, tok, TEXTO)
    apath, n_ok, n_skip = adapter_for(m, adapter)
    m = PeftModel.from_pretrained(m, apath)
    n_lora = sum(1 for _, mod in m.named_modules() if hasattr(mod, "lora_A") and len(mod.lora_A) > 0)
    if n_lora * 2 != n_ok: raise RuntimeError(f"LoRA em {n_lora} módulos, mas o adaptador tem {n_ok // 2}")
    p_peft = perda(m, tok, TEXTO)
    m = m.merge_and_unload().eval()
    p_fund = perda(m, tok, TEXTO)
    print(f"{n_ok} tensores LoRA aplicados ({n_skip} de visão/MTP ignorados) | perda base {p_base:.4f} | "
          f"LoRA {p_peft:.4f} | fundido {p_fund:.4f}", flush=True)

    out = "/tmp/fundido"
    m.save_pretrained(out, max_shard_size="5GB"); tok.save_pretrained(out)
    del m; torch.cuda.empty_cache()
    m2 = load_text_model(out, torch.bfloat16).eval()
    p_disco = perda(m2, tok, TEXTO)
    print(f"recarregado do disco: perda {p_disco:.4f}", flush=True)
    if abs(p_disco - p_fund) > 0.02 or abs(p_fund - p_peft) > 0.05 or p_fund > p_base - 0.1:
        raise RuntimeError("fusão não confere (perdas acima): não envio nada")
    e = tok("Especialidade: Clínica Médica\n", return_tensors="pt", add_special_tokens=False).to("cuda")
    torch.manual_seed(0)
    g = m2.generate(**e, max_new_tokens=120, do_sample=True, temperature=0.7, top_p=0.9, eos_token_id=tok.eos_token_id)
    amostra = tok.decode(g[0, e.input_ids.shape[1]:], skip_special_tokens=True)
    del m2

    tokens = {"qwen": 421, "gemma": 418}.get(modelo, "?")
    open(f"{out}/README.md", "w").write(CARD.format(base=base, repo=repo_id.split("/")[1], repo_id=repo_id,
                                                    tokens=tokens, eos=tok.eos_token))
    arquivos = {f: round(os.path.getsize(f"{out}/{f}") / 1e9, 2) for f in sorted(os.listdir(out))}
    print(json.dumps(arquivos, indent=1), flush=True)
    api.create_repo(repo_id, private=True, exist_ok=True, repo_type="model")
    if not api.repo_info(repo_id).private: raise RuntimeError(f"{repo_id} não está privado: não envio nada")
    api.upload_folder(repo_id=repo_id, folder_path=out, commit_message=f"{base} + LoRA CPT clínico (fundido)")
    remoto = sorted(api.list_repo_files(repo_id))
    return {"repo": repo_id, "privado": api.repo_info(repo_id).private, "arquivos_locais": arquivos, "arquivos_remotos": remoto,
            "perdas": {"base": p_base, "lora": p_peft, "fundido": p_fund, "recarregado": p_disco},
            "tensores_lora": n_ok, "amostra_tokens": len(tok(amostra).input_ids)}


@app.local_entrypoint()
def main(modelo: str = "qwen", repo: str = "qwen3.5-9b-cpt-clinico-ptbr"):
    print(json.dumps(fundir_e_enviar.remote(modelo, repo), ensure_ascii=False, indent=1))
