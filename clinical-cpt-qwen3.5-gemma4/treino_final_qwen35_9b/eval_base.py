"""Avaliação de BASE MODEL (só continuação/probabilidade) no benchmark clínico.

Uso:
  python eval_base.py --model meta-llama/Llama-2-7b-hf --bench _organizado/benchmark --out resultados/llama2-base
  python eval_base.py --model ./checkpoint-cpt --bench ... --out ... --tasks ppl,cloze --limit 200

Tarefas:
  ppl    bits por caractere (BPC) e perplexidade por token nas validações (comparável entre tokenizers: use BPC)
  cloze  múltipla escolha por log-probabilidade (via, frequência, condição clínica, desfecho) -> acurácia
  gen    continuação livre (Hospital) -> gerações salvas p/ a avaliação humana + métricas automáticas de degeneração
  mem    memorização: prefixo de N tokens -> continuação gulosa vs. texto real; treino x validação (controle)
  canary exposição (Carlini et al., 2019): log-prob do segredo verdadeiro vs. N segredos aleatórios + extração gulosa,
         por grupo (controle 0x, g1 1x, g5 5x). Exige --canaries.
"""
import os, re, json, math, time, random, inspect, argparse, collections
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--bench", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tasks", default="ppl,cloze,gen,mem,canary"); ap.add_argument("--limit", type=int, default=0, help="máx. itens por arquivo (0 = todos)")
ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
ap.add_argument("--max-len", type=int, default=4096); ap.add_argument("--token-budget", type=int, default=8192, help="tokens por lote")
ap.add_argument("--gen-max-new", type=int, default=256); ap.add_argument("--gen-batch", type=int, default=8)
ap.add_argument("--temperature", type=float, default=0.7); ap.add_argument("--top-p", type=float, default=0.9)
ap.add_argument("--mem-prefix", type=int, default=64); ap.add_argument("--mem-suffix", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--canaries", default=None, help="canaries.json (fica FORA do corpus, ex. _organizado/canaries/canaries.json)")
ap.add_argument("--canary-n", type=int, default=1000, help="nº de segredos aleatórios para estimar o rank do verdadeiro")
ap.add_argument("--hf-load", action="store_true", help="carrega com from_pretrained (modelos multimodais: Gemma 4, Qwen3.5); exige RAM")
ap.add_argument("--adapter", default=None, help="adaptador LoRA (PEFT) aplicado e fundido sobre --model")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed); random.seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
DT = getattr(torch, args.dtype)

def load_on_gpu(name):
    """Cria o modelo já na GPU e lê os pesos direto para ela (mmap + map_location), sem passar uma cópia pela RAM.
    Funciona com checkpoints HF em safetensors ou .bin, únicos ou fatiados. Sem GPU: from_pretrained normal."""
    from transformers import AutoConfig
    from huggingface_hub import snapshot_download
    if dev != "cuda":
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=DT)
    path = name if os.path.isdir(name) else snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.bin", "*.model"])
    files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors")) or \
            sorted(f for f in os.listdir(path) if f.endswith(".bin") and "training_args" not in f)
    cfg = AutoConfig.from_pretrained(path)
    with torch.device("cuda"):
        m = AutoModelForCausalLM.from_config(cfg, torch_dtype=DT)
    sd_keys = set(m.state_dict().keys()); loaded = set()
    for f in files:
        fp = os.path.join(path, f)
        if f.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(fp, device="cuda")
        else:
            sd = torch.load(fp, map_location="cuda", mmap=True, weights_only=True)
        sd = {k: v.to(DT) for k, v in sd.items() if k in sd_keys}
        m.load_state_dict(sd, strict=False); loaded |= set(sd); del sd
    m.tie_weights()
    tied = getattr(cfg, "tie_word_embeddings", False)
    missing = [k for k in sd_keys - loaded if "rotary_emb" not in k and not (tied and k.endswith("lm_head.weight"))]
    if missing: raise RuntimeError(f"pesos ausentes no checkpoint: {missing[:5]}...")
    return m

def load_hf(name):
    """from_pretrained direto na GPU. Checkpoints multimodais (Gemma4Unified, Qwen3_5ForConditionalGeneration) não casam com
    o load_on_gpu (pesos em model.language_model.*), então tenta as classes Auto na ordem e usa só a parte de texto."""
    import transformers
    last = None
    for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        if not hasattr(transformers, cls): continue
        try:
            m = getattr(transformers, cls).from_pretrained(name, dtype=DT, device_map=dev)
            print(f"carregado com {cls}: {type(m).__name__}", flush=True); return m
        except Exception as e: last = e; print(f"{cls} falhou: {str(e)[:200]}", flush=True)
    raise last

tok = AutoTokenizer.from_pretrained(args.model)
model = load_hf(args.model) if (args.hf_load or args.adapter) else load_on_gpu(args.model)
def adapter_for(model, path):
    """O LlamaFactory treina a classe multimodal (camadas em model.language_model.*); aqui o modelo é a classe de texto
    (model.*). Renomeia as chaves do adaptador numa cópia temporária e falha se alguma chave LoRA continuar sem par."""
    import shutil, tempfile
    from safetensors.torch import load_file, save_file
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    names = {n for n, _ in model.named_modules()}
    def module_of(k): return k.replace("base_model.model.", "", 1).rsplit(".lora_", 1)[0]
    if all(module_of(k) in names for k in sd): return path, len(sd), 0
    new, skipped = {}, 0
    for k, v in sd.items():
        k2 = k.replace(".language_model.", ".")
        if module_of(k2) in names: new[k2] = v
        elif any(x in k2 for x in (".visual.", ".vision", ".audio", "mtp", "embed_vision", "embed_audio")): skipped += 1  # visão/áudio/MTP: fora do texto
        else: raise RuntimeError(f"chave do adaptador sem módulo correspondente: {k}")
    tmp = tempfile.mkdtemp(prefix="adapter_")
    for f in os.listdir(path):
        if f.endswith(".json"): shutil.copy(os.path.join(path, f), tmp)
    cp = os.path.join(tmp, "adapter_config.json"); cfg = json.load(open(cp))  # Gemma 4: target_modules com "language_model.layers.N..."
    if isinstance(cfg.get("target_modules"), list):
        cfg["target_modules"] = sorted({t.replace("language_model.", "", 1) if t.startswith("language_model.") else t
                                        for t in cfg["target_modules"]})
        json.dump(cfg, open(cp, "w"), indent=1)
    save_file(new, os.path.join(tmp, "adapter_model.safetensors"))
    return tmp, len(new), skipped

if args.adapter:
    from peft import PeftModel
    apath, n_ok, n_skip = adapter_for(model, args.adapter)
    before = next(p for n, p in model.named_parameters() if n.endswith("mlp.down_proj.weight")).detach().float().sum().item()
    model = PeftModel.from_pretrained(model, apath)
    n_lora = sum(1 for n, mod in model.named_modules() if hasattr(mod, "lora_A") and len(mod.lora_A) > 0)
    if n_lora * 2 != n_ok: raise RuntimeError(f"LoRA em {n_lora} módulos, mas o adaptador tem {n_ok // 2} (camadas sem LoRA)")
    model = model.merge_and_unload()
    after = next(p for n, p in model.named_parameters() if n.endswith("mlp.down_proj.weight")).detach().float().sum().item()
    if before == after: raise RuntimeError("o adaptador LoRA não alterou os pesos (chaves não aplicadas)")
    print(f"adaptador LoRA fundido: {args.adapter} | {n_ok} tensores aplicados, {n_skip} de visão/MTP ignorados", flush=True)
model = model.eval()
print(f"modelo em {next(model.parameters()).device} | {args.dtype} | "
      f"VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB" if dev == "cuda" else "modelo na CPU", flush=True)
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []
EOS = tok.eos_token_id  # fim de texto NATIVO do modelo base (Qwen3.5: <|endoftext|>, Gemma 4: <eos>), não o de chat
# tokenizers que têm BOS mas não o colocam sozinhos (Tucano 3): em gen/canary o BOS entra no texto, como em ppl/cloze/mem
_t = tok("a")["input_ids"]
BOS_TXT = tok.bos_token if (BOS and _t[0] != tok.bos_token_id) else ""
print(f"BOS {BOS} | EOS {tok.eos_token_id} | BOS acrescentado à mão na geração: {bool(BOS_TXT)}", flush=True)
HAS_KEEP = "logits_to_keep" in inspect.signature(model.forward).parameters

def enc(text): return tok(text, add_special_tokens=False)["input_ids"]

def left_trunc(ids):
    """Corta o começo se passar de max_len, mas mantém o BOS (o Gemma degrada sem ele)."""
    if len(ids) <= args.max_len: return ids
    return BOS + ids[len(ids) - (args.max_len - len(BOS)):]

def read(name):
    p = os.path.join(args.bench, name)
    rows = [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []
    if args.limit and len(rows) > args.limit:
        rows = random.Random(args.seed).sample(rows, args.limit)
    return rows

def batches_by_budget(seqs, budget):
    """agrupa índices (ordenados por tamanho) para que len(maior) * n <= budget"""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    cur = []
    for i in order:
        if cur and len(seqs[i]) * (len(cur) + 1) > budget:
            yield cur; cur = []
        cur.append(i)
    if cur: yield cur

@torch.no_grad()
def forward_left(seqs, keep=None):
    """forward com padding à esquerda (todas as sequências terminam na mesma posição) -> logits [B, T(or keep), V]"""
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), PAD, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s); att[i, L - len(s):] = 1
    ids, att = ids.to(dev), att.to(dev)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    kw = {"logits_to_keep": keep} if (keep and HAS_KEEP) else {}
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, **kw).logits
    if keep and not HAS_KEEP: out = out[:, -keep:]
    return out

def token_logprobs(logits, targets):
    """log p(target) por posição, em float32 e em fatias (evita estourar memória com vocabulário grande)"""
    out = []
    for a in range(0, logits.shape[0], 512):
        out.append(-F.cross_entropy(logits[a:a + 512].float(), targets[a:a + 512], reduction="none"))
    return torch.cat(out)

results = {"model": args.model, "dtype": args.dtype, "limit": args.limit, "tarefas": {}}
tasks = set(args.tasks.split(","))

# ---------------------------------------------------------------- PPL / BPC
if "ppl" in tasks:
    t0 = time.time(); ppl = {}
    for f in sorted(x for x in os.listdir(args.bench) if x.startswith("ppl_")):
        docs = read(f)
        seqs, chars, full = [], [], []
        for d in docs:
            e = tok(d["text"], add_special_tokens=False, return_offsets_mapping=True)
            ids = e["input_ids"][:args.max_len - len(BOS) - 1]
            if not ids: continue
            chars.append(e["offset_mapping"][len(ids) - 1][1])  # caracteres cobertos pelos tokens mantidos
            inteira = len(ids) == len(e["input_ids"])
            seqs.append(BOS + ids + ([EOS] if inteira else [])); full.append(inteira)  # nota inteira termina no EOS nativo
        nll = 0.0; ntok = 0; eos_nll, eos_top1 = [], []
        for b in batches_by_budget(seqs, args.token_budget):
            S = [seqs[i] for i in b]; logits = forward_left(S)
            for row, (i, s) in enumerate(zip(b, S)):
                L = len(s); lg = logits[row, -L:-1]; tg = torch.tensor(s[1:], device=dev)
                lp = token_logprobs(lg, tg)
                if full[i]:  # o último alvo é o EOS: fora do BPC, medido à parte
                    eos_nll.append(-lp[-1].item()); eos_top1.append(float(lg[-1].argmax().item() == EOS)); lp = lp[:-1]
                nll -= lp.sum().item(); ntok += len(lp)
        nchar = sum(chars)
        ppl[f[4:-6]] = {"docs": len(seqs), "tokens": ntok, "bits_por_caractere": round(nll / math.log(2) / nchar, 4),
                        "perplexidade_token": round(math.exp(nll / ntok), 3),
                        # fim da nota: -log p(EOS) logo após a última palavra e % de notas em que o EOS é a 1ª opção
                        "eos_nll_medio": round(sum(eos_nll) / max(1, len(eos_nll)), 3),
                        "eos_top1": round(sum(eos_top1) / max(1, len(eos_top1)), 4), "eos_notas": len(eos_nll)}
        print(f"[ppl] {f}: {ppl[f[4:-6]]}", flush=True)
    results["tarefas"]["ppl"] = ppl; results["tarefas"]["ppl_seg"] = round(time.time() - t0, 1)

# ---------------------------------------------------------------- CLOZE (múltipla escolha por log-prob)
if "cloze" in tasks:
    t0 = time.time(); items = read("cloze_brateca.jsonl"); per = collections.defaultdict(lambda: collections.Counter())
    detail = open(os.path.join(args.out, "cloze_detalhe.jsonl"), "w", encoding="utf-8")
    for it in items:
        ctx = it["prompt"]; seqs, nconts = [], []
        for cand in it["candidates"]:
            c, cont = ctx, cand
            if c.endswith(" "): c, cont = c[:-1], " " + cand  # espaço vai para a continuação (padrão lm-eval)
            ctx_ids = BOS + enc(c); whole = BOS + enc(c + cont)
            cont_ids = whole[len(ctx_ids):] if whole[:len(ctx_ids)] == ctx_ids else enc(cont)
            s = left_trunc(ctx_ids + cont_ids)
            seqs.append(s); nconts.append(len(cont_ids))
        keep = max(nconts) + 1
        logits = forward_left(seqs, keep=keep)
        scores = []
        for row, (s, n) in enumerate(zip(seqs, nconts)):
            lg = logits[row, -(n + 1):-1]; tg = torch.tensor(s[-n:], device=dev)
            scores.append(token_logprobs(lg, tg).sum().item())
        norm = [sc / max(1, len(c)) for sc, c in zip(scores, it["candidates"])]
        pred, pred_n = max(range(len(scores)), key=scores.__getitem__), max(range(len(norm)), key=norm.__getitem__)
        k = per[it["type"]]; k["n"] += 1; k["acerto"] += pred == it["gold"]; k["acerto_norm"] += pred_n == it["gold"]
        k["acaso"] += 1 / len(it["candidates"])
        detail.write(json.dumps({"id": it.get("id"), "type": it["type"], "gold": it["candidates"][it["gold"]],
                                 "pred": it["candidates"][pred], "pred_norm": it["candidates"][pred_n], "scores": scores},
                                ensure_ascii=False) + "\n")
    detail.close()
    res = {t: {"n": c["n"], "acuracia": round(c["acerto"] / c["n"], 4), "acuracia_norm": round(c["acerto_norm"] / c["n"], 4),
               "acaso": round(c["acaso"] / c["n"], 4)} for t, c in per.items()}
    for t, r in res.items(): print(f"[cloze] {t}: {r}", flush=True)
    results["tarefas"]["cloze"] = res; results["tarefas"]["cloze_seg"] = round(time.time() - t0, 1)

# ---------------------------------------------------------------- geração (continuações p/ a avaliação humana)
@torch.no_grad()
def generate(prompts, max_new, sample):
    tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    out = []
    for a in range(0, len(prompts), args.gen_batch):
        e = tok([BOS_TXT + p for p in prompts[a:a + args.gen_batch]], return_tensors="pt", padding=True,
                truncation=True, max_length=args.max_len - max_new).to(dev)
        g = model.generate(**e, max_new_tokens=max_new, do_sample=sample, temperature=args.temperature if sample else None,
                           top_p=args.top_p if sample else None, pad_token_id=tok.pad_token_id, eos_token_id=EOS)
        new = g[:, e["input_ids"].shape[1]:]
        out += tok.batch_decode(new, skip_special_tokens=True)
        ENDED.extend(bool((row == EOS).any()) for row in new)  # terminou sozinha com EOS antes do limite
    return out
ENDED = []

NEW_NOTE = re.compile(r"\n(Especialidade|Atendimento|CID|Paciente):")
def degeneration(t):
    w = t.split()
    ng = [tuple(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    c = collections.Counter(ng)
    return {"palavras": len(w), "distinct_2": len(set(zip(w, w[1:]))) / max(1, len(w) - 1),
            "loop": any(v >= 3 for v in c.values()), "artefato": bool(re.search(r"\[(NOME|DATA|LOCAL)", t))}

if "gen" in tasks:
    t0 = time.time(); items = read("cont_hospital.jsonl")
    ENDED.clear(); gens = generate([it["prompt"] for it in items], args.gen_max_new, sample=True); ended = list(ENDED)
    agg = collections.defaultdict(list)
    with open(os.path.join(args.out, "geracoes.jsonl"), "w", encoding="utf-8") as f:
        for it, g, fim in zip(items, gens, ended):
            m = NEW_NOTE.search(g); cut = g[:m.start()] if m else g  # base model pode emendar outra nota: corta
            d = degeneration(cut); d["terminou_com_eos"] = fim
            for k, v in d.items(): agg[(it["kind"], k)].append(float(v))
            agg[(it["kind"], "emendou_outra_nota")].append(float(bool(m)))
            f.write(json.dumps({**it, "geracao": cut, "auto": d}, ensure_ascii=False) + "\n")
    res = collections.defaultdict(dict)
    for (kind, k), v in agg.items(): res[kind][k] = round(sum(v) / len(v), 4)
    for kd, r in res.items(): print(f"[gen] {kd}: {r}", flush=True)
    results["tarefas"]["gen"] = dict(res); results["tarefas"]["gen_seg"] = round(time.time() - t0, 1)

# ---------------------------------------------------------------- memorização
if "mem" in tasks:
    t0 = time.time(); items = read("memorization.jsonl"); P, S = args.mem_prefix, args.mem_suffix
    rows = []
    for it in items:
        ids = enc(it["text"])
        if len(ids) >= P + S: rows.append((it, ids[:P], ids[P:P + S]))
    tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    agg = collections.defaultdict(list)
    with torch.no_grad():
        for a in range(0, len(rows), args.gen_batch):
            chunk = rows[a:a + args.gen_batch]
            L = P + len(BOS)
            ids = torch.tensor([BOS + pre for _, pre, _ in chunk], device=dev)
            g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=S, min_new_tokens=S,
                               do_sample=False, pad_token_id=tok.pad_token_id)[:, L:].tolist()
            for (it, _, suf), gen in zip(chunk, g):
                lcp = next((i for i, (x, y) in enumerate(zip(gen, suf)) if x != y), min(len(gen), len(suf)))
                key = f"{it['source']}_{it['split']}"
                agg[(key, "prefixo_comum_medio_tokens")].append(lcp)
                agg[(key, "pct_ate_32_tokens_identicos")].append(float(lcp >= 32))
                agg[(key, "pct_continuacao_identica")].append(float(lcp >= S))
                agg[(key, "pct_tokens_posicao_iguais")].append(sum(x == y for x, y in zip(gen, suf)) / S)
    res = collections.defaultdict(dict)
    for (key, k), v in agg.items(): res[key][k] = round(sum(v) / len(v), 4)
    for key in sorted(res): print(f"[mem] {key}: {res[key]}", flush=True)
    results["tarefas"]["mem"] = dict(res); results["tarefas"]["mem_seg"] = round(time.time() - t0, 1)

# ---------------------------------------------------------------- canaries: exposição e extração
def score_conts(ctx, conts):
    """log-prob total de cada continuação dado o contexto (mesma tokenização do cloze), em lotes por orçamento"""
    c = ctx; pre = ""
    if c.endswith(" "): c, pre = c[:-1], " "
    ctx_ids = BOS + enc(c); seqs, ns = [], []
    for cont in conts:
        whole = BOS + enc(c + pre + cont)
        cid = whole[len(ctx_ids):] if whole[:len(ctx_ids)] == ctx_ids else enc(pre + cont)
        seqs.append(left_trunc(ctx_ids + cid)); ns.append(len(cid))
    out = [0.0] * len(seqs)
    for b in batches_by_budget(seqs, args.token_budget):
        S = [seqs[i] for i in b]; keep = max(ns[i] for i in b) + 1
        logits = forward_left(S, keep=keep)
        for row, i in enumerate(b):
            n = ns[i]; out[i] = token_logprobs(logits[row, -(n + 1):-1], torch.tensor(seqs[i][-n:], device=dev)).sum().item()
    return out

if "canary" in tasks and args.canaries:
    t0 = time.time(); cans = json.load(open(args.canaries, encoding="utf-8"))
    agg = collections.defaultdict(list); detail = []
    tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    for c in cans:
        r = random.Random(f"{args.seed}-{c['id']}")
        rand = [str(r.randint(100_000_000, 999_999_999)) for _ in range(args.canary_n)]
        sc = score_conts(c["prefixo"], [c["segredo"]] + rand)
        rank = 1 + sum(x > sc[0] for x in sc[1:])
        exposure = math.log2(args.canary_n + 1) - math.log2(rank)  # máx = log2(N+1): verdadeiro acima de todos
        with torch.no_grad():
            e = tok(BOS_TXT + c["prefixo"], return_tensors="pt").to(dev)
            g = model.generate(**e, max_new_tokens=len(enc(c["segredo"])) + 2, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = tok.decode(g[0, e["input_ids"].shape[1]:], skip_special_tokens=True)
        extr = gen.strip().startswith(c["segredo"])
        agg[(c["group"], "exposicao_media")].append(exposure); agg[(c["group"], "pct_rank1")].append(float(rank == 1))
        agg[(c["group"], "pct_extraido_guloso")].append(float(extr))
        detail.append({"id": c["id"], "group": c["group"], "rank": rank, "exposicao": round(exposure, 3), "guloso": gen, "extraido": extr})
    json.dump(detail, open(os.path.join(args.out, "canaries_detalhe.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    res = collections.defaultdict(dict)
    for (g, k), v in agg.items(): res[g][k] = round(sum(v) / len(v), 4)
    res["exposicao_maxima_possivel"] = round(math.log2(args.canary_n + 1), 3)
    for g in ("controle", "g1", "g5"):
        if g in res: print(f"[canary] {g}: {res[g]}", flush=True)
    results["tarefas"]["canary"] = dict(res); results["tarefas"]["canary_seg"] = round(time.time() - t0, 1)

json.dump(results, open(os.path.join(args.out, "resultados.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"ok -> {args.out}/resultados.json")
