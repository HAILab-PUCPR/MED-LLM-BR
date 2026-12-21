"""Benchmark final no Modal: modelo base x modelo + adaptador LoRA do CPT (eval_base.py).

Uso (desta pasta):
  modal run --detach benchmark_modal.py --modelo qwen        # Qwen3.5-9B-Base: base e LoRA (2 épocas)
  modal run --detach benchmark_modal.py --modelo gemma       # Gemma 4 E4B: base e LoRA (2 épocas)
  modal run --detach benchmark_modal.py --modelo gemma_ep1 --sem-base   # só o LoRA da época 1 (a base já está no gemma)
  modal run --detach benchmark_modal.py::main --modelo qwen_hf --sem-base   # modelo fundido baixado do HF (privado)
  modal run --detach benchmark_modal.py::main --modelo llama2_clinicalbr --sem-base   # modelos antigos (MED-LLM-BR) e bases
  modal run --detach benchmark_modal.py::main --modelo llama2_base --sem-base --so-tarefas cloze   # só uma tarefa
  modal run benchmark_modal.py::comparar                     # exemplos de geração: Qwen base x fine-tunado

Cada modelo roda em 2 contêineres H100 em paralelo: [ppl, cloze] e [gen, mem, canary]. Base e LoRA também em paralelo.
Volumes: "cpt-bench-dados" (benchmark + canaries.json), "cpt-adaptadores" (adaptadores), "cpt-bench-resultados" (saída).
Mesmos parâmetros do teste (max-len 4096, token-budget 8192, gen-max-new 200, gen-batch 8, seed 0).
"""
import os, json, time, subprocess, threading
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "..", "treino_final_qwen35_9b", "eval_base.py")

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
    .add_local_file(EVAL, "/opt/eval_base.py")
)
app = modal.App("cpt-clinico-benchmark", image=image)
dados = modal.Volume.from_name("cpt-bench-dados")
adapt = modal.Volume.from_name("cpt-adaptadores")
res = modal.Volume.from_name("cpt-bench-resultados", create_if_missing=True)
VOLS = {"/dados": dados, "/adapt": adapt, "/res": res}

MODELOS = {"qwen": ("Qwen/Qwen3.5-9B-Base", "/adapt/qwen35_9b_2ep", "qwen35_9b"),
           "gemma": ("google/gemma-4-E4B", "/adapt/gemma4_e4b_2ep", "gemma4_e4b"),             # época 2 (final)
           "gemma_ep1": ("google/gemma-4-E4B", "/adapt/gemma4_e4b_ep1_ckpt3360", "gemma4_e4b_ep1"),
           # modelos fundidos (LoRA já nos pesos), privados no Hugging Face: sem adaptador
           "qwen_hf": ("Gabs1346/qwen3.5-9b-cpt-clinico-ptbr", "", "qwen35_9b_hf"),
           "gemma_hf": ("Gabs1346/gemma-4-e4b-cpt-clinico-ptbr", "", "gemma4_e4b_hf"),  # checkpoint-3360 (época ~1,05)
           # MED-LLM-BR (BRACIS 2024): modelos já fundidos + os bases de verdade (conferido pelos pesos). Rodar com --sem-base.
           "llama2_base": ("meta-llama/Llama-2-7b-hf", "", "llama2_7b_base"),
           "llama2_clinicalbr": ("pucpr-br/Clinical-BR-LlaMA-2-7B", "", "llama2_7b_clinicalbr"),
           "mistral_base": ("mistralai/Mistral-7B-v0.1", "", "mistral_7b_v01_base"),
           "mistral_clinicalbr": ("pucpr-br/Clinical-BR-Mistral-7B-v0.2", "", "mistral_7b_clinicalbr"),
           # comparação externa: médico do Google (só pré-treino) e o brasileiro Tucano 3 (versão Base, só pré-treino)
           "medgemma": ("google/medgemma-4b-pt", "", "medgemma_4b_pt"),
           "tucano_base": ("Polygl0t/Tucano3-4B-Base", "", "tucano3_4b_base")}
GRUPOS = {"a": "ppl,cloze", "b": "gen,mem,canary"}


@app.function(gpu="H100", timeout=int(os.environ.get("LIMITE_S", 6 * 3600)), volumes=VOLS, memory=65536, cpu=8,
              secrets=[modal.Secret.from_name("huggingface")])  # HF_TOKEN: repositórios privados
def avaliar(model: str, tag: str, tasks: str, adapter: str = ""):
    out = f"/res/{tag}"; os.makedirs(out, exist_ok=True); log = f"{out}/log.txt"
    cmd = (f"python /opt/eval_base.py --model {model} --bench /dados/bench --out {out} --tasks {tasks} --hf-load "
           f"--max-len 4096 --token-budget 8192 --gen-max-new 200 --gen-batch 8 --canaries /dados/canaries.json")
    if adapter: cmd += f" --adapter {adapter}"
    stop = False
    def commit_loop():  # o log vai para o Volume a cada 5 min (dá para acompanhar e não se perde se cair)
        while not stop:
            time.sleep(300)
            try: res.commit()
            except Exception: pass
    threading.Thread(target=commit_loop, daemon=True).start()
    t0 = time.time()
    with open(log, "a") as f:
        f.write(f"$ {cmd}\n"); f.flush()
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout: f.write(line); f.flush(); print(line, end="")
        p.wait()
    stop = True; res.commit()
    r = {"tag": tag, "tasks": tasks, "segundos": round(time.time() - t0), "codigo_saida": p.returncode}
    if os.path.exists(f"{out}/resultados.json"): r["resultados"] = json.load(open(f"{out}/resultados.json"))["tarefas"]
    return r


@app.local_entrypoint()
def main(modelo: str = "qwen", sem_base: bool = False, so_tarefas: str = ""):
    """--so-tarefas cloze -> roda só essas tarefas, num contêiner, com sufixo _<tarefas> (ex.: llama2_7b_base_cloze)."""
    model, adapter, tag = MODELOS[modelo]
    calls = []
    grupos = {so_tarefas.replace(",", "_"): so_tarefas} if so_tarefas else GRUPOS
    for g, tasks in grupos.items():
        if not sem_base: calls.append(avaliar.spawn(model, f"{tag}_base_{g}", tasks))
        calls.append(avaliar.spawn(model, f"{tag}_lora_{g}" if adapter else f"{tag}_{g}", tasks, adapter))
    for c in calls:
        try: r = c.get()
        except Exception as e: r = {"erro": str(e)[:500]}
        print(json.dumps(r, ensure_ascii=False, default=str)[:3000], flush=True)


CABECALHOS = [
    "Especialidade: Oftalmologia | Atendimento: Consulta/Inicial | Paciente: sexo feminino, 67 anos\n",
    "Especialidade: Oftalmologia | Atendimento: Consulta/Retorno | Paciente: sexo masculino, 45 anos\n",
    "Especialidade: Ortopedia | Atendimento: Consulta/Retorno | Paciente: sexo masculino, 38 anos\n",
    "Especialidade: Ortopedia | Atendimento: Consulta/Retorno | CID: Dor lombar baixa | Paciente: sexo feminino, 54 anos\n",
    "Especialidade: Cirurgia Geral | Atendimento: Consulta/Retorno | Paciente: sexo feminino, 41 anos\n",
    "Especialidade: Cirurgia Geral | Atendimento: Consulta/Inicial | Paciente: sexo masculino, 59 anos\n",
    "Especialidade: Cardiologia | Atendimento: Consulta/Retorno/Tratamento Clínico | Paciente: sexo masculino, 72 anos\n",
    "Especialidade: Cardiologia | Atendimento: Consulta/Retorno | Paciente: sexo feminino, 63 anos\n",
    "Especialidade: Otorrinolaringologia | Atendimento: Consulta/Retorno | Paciente: sexo feminino, 29 anos\n",
    "Especialidade: Dermatologia | Atendimento: Consulta/Retorno | Paciente: sexo masculino, 50 anos\n",
    "Especialidade: Neurologia | Atendimento: Consulta/Retorno | Paciente: sexo feminino, 35 anos\n",
    "Especialidade: Nefrologia | Atendimento: Consulta/Retorno | CID: Rim transplantado | Paciente: sexo masculino, 47 anos\n",
    "Especialidade: Ginecologista | Atendimento: Consulta/Retorno | Paciente: sexo feminino, 33 anos\n",
    "Especialidade: Urologia | Atendimento: Consulta/Retorno | Paciente: sexo masculino, 66 anos\n",
    "Especialidade: Clínica Médica | Atendimento: Consulta/Retorno | Paciente: sexo feminino, 58 anos\n",
]


@app.function(gpu="H100", timeout=1800, volumes=VOLS, memory=65536, cpu=8)
def gerar(model: str, adapter: str, cabecalhos: list, max_new: int = 400, seed: int = 1):
    """Gera notas a partir de cabeçalhos (sem texto real): amostragem T=0,7 / top-p 0,9, como no benchmark; para no EOS nativo."""
    import shutil, tempfile, torch, transformers
    from safetensors.torch import load_file, save_file
    from peft import PeftModel
    tok = transformers.AutoTokenizer.from_pretrained(model)
    m = transformers.AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
    if adapter:  # adapter vazio = modelo base
        sd = load_file(f"{adapter}/adapter_model.safetensors")  # treinado na classe multimodal: tira o ".language_model."
        tmp = tempfile.mkdtemp(); shutil.copy(f"{adapter}/adapter_config.json", tmp)
        save_file({k.replace(".language_model.", "."): v for k, v in sd.items()}, f"{tmp}/adapter_model.safetensors")
        m = PeftModel.from_pretrained(m, tmp).merge_and_unload()
    m = m.eval()
    tok.padding_side = "left"; torch.manual_seed(seed)
    e = tok(cabecalhos, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        g = m.generate(**e, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.9,
                       pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    out = []
    for c, row in zip(cabecalhos, g[:, e["input_ids"].shape[1]:]):
        fim = bool((row == tok.eos_token_id).any())
        out.append({"cabecalho": c, "nota": tok.decode(row, skip_special_tokens=True), "terminou_sozinha": fim,
                    "tokens": int((row != tok.pad_token_id).sum()) if fim else int(row.numel())})
    return out


@app.local_entrypoint()
def notas(modelo: str = "qwen", saida: str = "notas_geradas_qwen.json"):
    model, adapter, _ = MODELOS[modelo]
    r = gerar.remote(model, adapter, CABECALHOS)
    json.dump(r, open(saida, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(r)} notas -> {saida}")


@app.local_entrypoint()
def comparar(saida: str = "comparacao_qwen_base_ft.json", amostras: int = 4):
    """Mesmos cabeçalhos sintéticos no Qwen base e no fine-tunado, em 2 contêineres. Depois escolhemos 5 para o HTML."""
    model, adapter, _ = MODELOS["qwen"]
    lote = CABECALHOS * amostras
    b, f = gerar.spawn(model, "", lote), gerar.spawn(model, adapter, lote)
    r = {"base": b.get(), "finetunado": f.get()}
    json.dump(r, open(saida, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(lote)} notas por modelo -> {saida}")
