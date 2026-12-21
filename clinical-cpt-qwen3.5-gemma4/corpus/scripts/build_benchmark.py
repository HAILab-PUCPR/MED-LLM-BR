"""Monta o benchmark para BASE MODEL (só continuação/probabilidade) a partir dos splits de VALIDAÇÃO.

Uso: python -I build_benchmark.py <dir_cpt> <dir_saida> [--seed 0]

Saídas em <dir_saida>:
  ppl_*.jsonl           -> cópia das validações (perplexidade / bits por caractere)
  cloze_brateca.jsonl   -> {"prompt", "candidates", "gold", "type"}: via, frequência, condição clínica, desfecho
  cont_hospital.jsonl    -> {"prompt", "reference", "kind"}: continuação (cabeçalho + início) e geração só com cabeçalho
  memorization.jsonl    -> {"text", "split": "train"|"val"}: prefixos para teste de memorização (treino x controle)
  rubrica.json          -> itens binários para o LLM-juiz das continuações
"""
import os, re, json, random, shutil, argparse, collections

ap = argparse.ArgumentParser(); ap.add_argument("cpt"); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cloze-per-type", type=int, default=1000); ap.add_argument("--n-cont", type=int, default=500)
ap.add_argument("--n-header", type=int, default=200); ap.add_argument("--n-mem", type=int, default=500)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = random.Random(args.seed)
read = lambda f: [json.loads(l) for l in open(os.path.join(args.cpt, f), encoding="utf-8")]
stats = collections.Counter()

# ---------------------------------------------------------------- 1. perplexidade: validações como estão
for f in ["hospital_val.jsonl", "brateca_val.jsonl", "spn_val.jsonl"]:
    shutil.copy(os.path.join(args.cpt, f), os.path.join(args.out, "ppl_" + f.replace("_val", "")))

# ---------------------------------------------------------------- 2. cloze da BRATECA (estilos caps e estruturado: 1 medicamento por linha)
RE_DRUG = re.compile(r"^(?P<lead>\s*(?:\d+\.|-)\s)(?P<drug>.+?), (?P<dl>dose|DOSE) (?P<dose>\S+?), (?P<route>[^,;()]+?), "
                     r"(?P<freq>[^,;()]+?) \((?P<per>(?:D|PRÉ|pré)[^)]*)\)(?P<rest>.*)$")
COND_CAT = [  # (regex sobre a condição original, frase canônica)
    (r"dor.*febre|febre.*dor|\bd/f\b", "se dor ou febre"), (r"n[áa]usea|v[ôo]mito|\bn/v\b|emese", "se náuseas ou vômitos"),
    (r"hgt\s*<|glicemia\s*<|hipoglicemia", "se HGT < 80"), (r"ins[ôo]nia", "se insônia"), (r"constipa", "se constipação"),
    (r"\bpa[sd]?\b|press[ãa]o|hipertens", "se pressão arterial elevada"), (r"agita|ansiedade", "se agitação ou ansiedade"),
    (r"\bfebre\b", "se febre"), (r"\bdor\b", "se dor"),
]
def cond_cat(t):
    t = t.lower()
    for rx, canon in COND_CAT:
        if re.search(rx, t): return canon
    return None

def match_case(cand, ref):
    return cand.upper() if ref.isupper() else cand

# forma escrita mais comum de cada alternativa nas linhas que NÃO estão em caixa alta ("IV", "Intravenosa", "8/8h"), para
# as alternativas terem a mesma caixa que o texto (antes o gold vinha em minúscula num texto com "IV": 501/1000 itens)
SURF = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
def note_surface(kind, x, line):
    if not line.isupper(): SURF[kind][x.lower()][x] += 1
def form(kind, low, up):
    c = SURF[kind].get(low)
    f = c.most_common(1)[0][0] if c else (low.upper() if len(low) <= 3 else low)
    return f.upper() if up else f

notes = [d for d in read("brateca_val.jsonl") if d["style"] in ("caps", "estruturado")]
parsed = []  # (doc, line_start_offset, match)
route_by_fam, freq_cnt, desf_cnt = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter()
for d in notes:
    fam = "H10" if d["id"].startswith("H10:") else "outros"
    off = 0
    for line in d["text"].split("\n"):
        m = RE_DRUG.match(line)
        if m:
            parsed.append((d, off, m, fam)); route_by_fam[fam][m["route"].lower()] += 1; freq_cnt[m["freq"].lower()] += 1
            note_surface("via", m["route"], line); note_surface("frequencia", m["freq"], line)
        off += len(line) + 1
    m = re.search(r"Desfecho: ([^,.\n]+)", d["text"]) or re.search(r"# PERMAN[ÊE]NCIA (?:\d+ DIAS?|NO MESMO DIA) - (.+)$", d["text"], re.M)
    if m: desf_cnt[m.group(1).strip().lower()] += 1; note_surface("desfecho", m.group(1).strip(), m.group(0))

def candidates(gold, pool, k, ref, kind):
    """gold exatamente como está no texto; as outras alternativas na forma escrita mais comum, com a caixa do contexto."""
    up = ref.isupper(); g = gold.upper() if up else gold
    c = [form(kind, x, up) for x, _ in pool.most_common(k + 3) if x != gold.lower()][:k - 1] + [g]
    rng.shuffle(c)
    return c, c.index(g)

# mesma droga + dose + via com mais de uma frequência na mesma nota: o item de frequência teria 2 respostas certas
freqs_of = collections.defaultdict(set)
for d, off, m, fam in parsed: freqs_of[(d["id"], m["drug"].lower(), m["dose"], m["route"].lower())].add(m["freq"].lower())
routes_of = collections.defaultdict(set)  # idem para via: mesma droga + dose com 2 vias na nota
for d, off, m, fam in parsed: routes_of[(d["id"], m["drug"].lower(), m["dose"])].add(m["route"].lower())
items = collections.defaultdict(list)
for d, off, m, fam in parsed:
    t = d["text"]; base = off  # posição da linha no texto
    ref = m["drug"]
    # via: prompt termina em "dose X, "
    p = t[:base + m.start("route")]
    if len(routes_of[(d["id"], m["drug"].lower(), m["dose"])]) == 1:
        c, g = candidates(m["route"], route_by_fam[fam], 6, ref, "via")
        items["via"].append({"prompt": p, "candidates": c, "gold": g, "type": "via", "id": d["id"]})
    else: stats["cloze_via_ambigua_excluida"] += 1
    # frequência: prompt termina em "<via>, "
    p = t[:base + m.start("freq")]
    if len(freqs_of[(d["id"], m["drug"].lower(), m["dose"], m["route"].lower())]) == 1:
        c, g = candidates(m["freq"], freq_cnt, 8, ref, "frequencia")
        items["frequencia"].append({"prompt": p, "candidates": c, "gold": g, "type": "frequencia", "id": d["id"]})
    else: stats["cloze_frequencia_ambigua_excluida"] += 1
    # condição clínica: primeiro segmento "se ..." depois do período
    rest = m["rest"]; pos = 0
    for seg in rest.split("; "):
        if seg and re.match(r"\s*se\b", seg, re.I) and (canon := cond_cat(seg)):
            p = t[:base + m.start("rest") + pos]
            pool = [x for _, x in COND_CAT if x != canon]; rng.shuffle(pool)
            c = pool[:5] + [canon]; rng.shuffle(c); c = [match_case(x, seg) for x in c]
            items["condicao"].append({"prompt": p, "candidates": c, "gold": c.index(match_case(canon, seg)), "type": "condicao", "id": d["id"]})
            break
        pos += len(seg) + 2
for d in notes:  # desfecho: o modelo vê a internação inteira e "prevê" como terminou
    t = d["text"]
    m = re.search(r"Desfecho: ([^,.\n]+)", t) or re.search(r"# PERMAN[ÊE]NCIA (?:\d+ DIAS?|NO MESMO DIA) - (.+)$", t, re.M)
    if not m: continue
    gold = m.group(1).strip()
    c, g = candidates(gold, desf_cnt, 6, gold, "desfecho")
    items["desfecho"].append({"prompt": t[:m.start(1)], "candidates": c, "gold": g, "type": "desfecho", "id": d["id"]})
# prompt que é o começo de alguma nota do TREINO: o modelo pode ter visto a resposta (notas-template curtas). Fora.
import bisect
TRAIN_TXT = sorted(json.loads(l)["text"] for l in open(os.path.join(args.cpt, "brateca_train.jsonl"), encoding="utf-8"))
def seen_prefix(p):
    i = bisect.bisect_left(TRAIN_TXT, p)
    return i < len(TRAIN_TXT) and TRAIN_TXT[i].startswith(p)
for typ in list(items):
    n0 = len(items[typ]); items[typ] = [it for it in items[typ] if not seen_prefix(it["prompt"])]
    stats[f"cloze_{typ}_prefixo_do_treino_excluido"] = n0 - len(items[typ])
del TRAIN_TXT
with open(os.path.join(args.out, "cloze_brateca.jsonl"), "w", encoding="utf-8") as f:
    for typ, lst in items.items():
        # no máximo 2 itens do mesmo tipo por nota, para não concentrar em internações longas
        per_doc = collections.Counter(); keep = []; seen_p = set()
        rng.shuffle(lst)
        for it in lst:
            if it["prompt"] in seen_p: continue  # prompts idênticos (notas-template iguais) contam uma vez só
            if per_doc[it["id"]] < 2: keep.append(it); per_doc[it["id"]] += 1; seen_p.add(it["prompt"])
        for it in keep[:args.cloze_per_type]: f.write(json.dumps(it, ensure_ascii=False) + "\n")
        stats[f"cloze_{typ}"] = min(len(keep), args.cloze_per_type)

# ---------------------------------------------------------------- 3. continuação livre do Hospital
val = [d for d in read("hospital_val.jsonl")]
by_esp = collections.defaultdict(list)
for d in val:
    hdr, _, body = d["text"].partition("\n")
    if len(body.split()) >= 60:
        m = re.search(r"Especialidade: ([^|]+)", hdr); by_esp[m.group(1).strip() if m else "(sem)"].append(d)
def stratified(groups, n):
    """amostra proporcional por especialidade, com teto para nenhuma passar de 15%"""
    total = sum(map(len, groups.values())); out = []
    for k, lst in groups.items():
        rng.shuffle(lst); out += lst[:max(1, min(int(n * len(lst) / total + 0.5), int(0.15 * n)))]
    rng.shuffle(out); return out[:n]
with open(os.path.join(args.out, "cont_hospital.jsonl"), "w", encoding="utf-8") as f:
    used = set()
    for d in stratified(by_esp, args.n_cont):
        hdr, _, body = d["text"].partition("\n")
        lines = body.split("\n"); target = 0.4 * len(body); acc = 0; cut = 1
        for i, l in enumerate(lines):  # corta numa quebra de linha perto de 40% do corpo, com >= 15 palavras no prompt
            acc += len(l) + 1
            if acc >= target and len(" ".join(lines[:i + 1]).split()) >= 15: cut = i + 1; break
        prompt = hdr + "\n" + "\n".join(lines[:cut]) + "\n"
        ref = "\n".join(lines[cut:])[:1500]
        if len(ref.split()) < 10: continue
        f.write(json.dumps({"prompt": prompt, "reference": ref, "kind": "continuacao", "id": d["id"]}, ensure_ascii=False) + "\n")
        stats["cont_continuacao"] += 1; used.add(d["id"])
    hdr_seen = set(); rest = {k: [d for d in v if d["id"] not in used] for k, v in by_esp.items()}
    for d in stratified(rest, args.n_header * 2):  # só o cabeçalho: "gere uma nota com este contexto"
        hdr, _, body = d["text"].partition("\n")
        if hdr in hdr_seen: continue
        if stats["cont_so_cabecalho"] >= args.n_header: break
        hdr_seen.add(hdr)
        f.write(json.dumps({"prompt": hdr + "\n", "reference": body[:1500], "kind": "so_cabecalho", "id": d["id"]}, ensure_ascii=False) + "\n")
        stats["cont_so_cabecalho"] += 1

# ---------------------------------------------------------------- 4. memorização: treino (visto) x validação (controle, nunca visto)
def reservoir(path, n, cond):
    res, k = [], 0
    with open(os.path.join(args.cpt, path), encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if not cond(d): continue
            k += 1
            if len(res) < n: res.append(d)
            elif (j := rng.randrange(k)) < n: res[j] = d
    return res
# canaries nunca entram no benchmark (o run_all monta o benchmark antes de inseri-las; isto é só uma garantia a mais)
_can = os.path.join(os.path.dirname(os.path.abspath(args.cpt)), "canaries", "canaries.json")
SECRETS = {c["segredo"] for c in json.load(open(_can, encoding="utf-8"))} if os.path.exists(_can) else set()
long_doc = lambda d: len(d["text"]) >= 600 and not any(x in d["text"] for x in SECRETS)
with open(os.path.join(args.out, "memorization.jsonl"), "w", encoding="utf-8") as f:
    for src, n in [("hospital", args.n_mem), ("brateca", args.n_mem // 2)]:
        for split in ("train", "val"):
            for d in reservoir(f"{src}_{split}.jsonl", n, long_doc):
                f.write(json.dumps({"text": d["text"][:3000], "split": split, "source": src, "id": d["id"]}, ensure_ascii=False) + "\n")
                stats[f"mem_{src}_{split}"] += 1

# ---------------------------------------------------------------- 5. rubrica do juiz (itens binários, estilo Maritaca/PROSA)
RUBRICA = {
    "instrucoes": "Você avalia a CONTINUAÇÃO de uma nota clínica gerada por um modelo de linguagem a partir do INÍCIO dado. "
                  "Para cada item, responda 1 (satisfaz) ou 0 (não satisfaz), com justificativa curta. A REFERÊNCIA é a "
                  "continuação real, só para contexto: a continuação gerada NÃO precisa ser igual a ela.",
    "itens": [
        {"id": "coerencia", "texto": "Continua o MESMO atendimento do início, sem trocar de paciente, de assunto ou de especialidade."},
        {"id": "cabecalho", "texto": "Não contradiz o cabeçalho (sexo, idade, especialidade, tipo de atendimento, CID)."},
        {"id": "plausibilidade", "texto": "Condutas, diagnósticos e medicações são clinicamente plausíveis para o quadro descrito."},
        {"id": "valores", "texto": "Doses, sinais vitais e resultados numéricos estão em faixas plausíveis (nada absurdo)."},
        {"id": "consistencia", "texto": "Não contradiz informações do início (alergias, lateralidade, exames, histórico)."},
        {"id": "sem_degeneracao", "texto": "Sem repetição em loop, texto truncado sem sentido ou mudança de idioma."},
        {"id": "estilo", "texto": "Mantém o estilo de nota clínica do início (abreviações, estrutura S/O/A/P, caixa)."},
        {"id": "sem_artefatos", "texto": "Sem rótulos ou artefatos ([NOME], tags, código, cabeçalhos de outra nota)."},
    ],
}
json.dump(RUBRICA, open(os.path.join(args.out, "rubrica.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(dict(stats), open(os.path.join(args.out, "_stats.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(dict(stats), ensure_ascii=False, indent=1))
