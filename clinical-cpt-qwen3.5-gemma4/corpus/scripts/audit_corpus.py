"""Auditoria do corpus final: PHI residual (regex), duplicatas entre arquivos, tamanho e tokens estimados.

Uso: python -I audit_corpus.py <dir_cpt> [--tokenizer Qwen/Qwen2.5-0.5B]
"""
import sys, os, re, json, glob, hashlib, random, argparse, collections

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
args = ap.parse_args()
# Depois dos substitutos, nomes/datas/telefones no texto são FALSOS por desenho; a checagem de vazamento real
# acontece no pipeline (texto com rótulos: hospital_stats.json -> audit_*). Aqui só o que não deveria existir.
CHECKS = {
    "assinatura_atendimento": re.compile(r"Atendimento realizado por", re.I),
    "email_nao_ficticio": re.compile(r"\b[\w.+-]+@(?!email\.com)[\w-]+\.[a-z]{2,}\b"),
    "rotulo_residual": re.compile(r"\[(?:NOME|DATA|LOCAL|TELEFONE|ENDEREÇO|ID|CPF|EMAIL)[A-Z_0-9]*\]"),
}
files = sorted(f for f in glob.glob(os.path.join(args.dir, "*.jsonl")) if not os.path.basename(f).startswith("_"))
rep = {}; seen = {}; cross_dup = collections.Counter(); sample = []
rng = random.Random(0)
for f in files:
    name = os.path.basename(f); st = collections.Counter(); ex = collections.defaultdict(list); chars = 0; n = 0
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line); t = d["text"]; n += 1; chars += len(t)
            for k, rx in CHECKS.items():
                m = rx.search(t)
                if m:
                    st[k] += 1
                    if len(ex[k]) < 3: ex[k].append(t[max(0, m.start() - 30):m.end() + 30].replace("\n", "⏎"))
            h = hashlib.md5(re.sub(r"\s+", " ", t.lower()).encode()).hexdigest()
            if h in seen and seen[h] != name: cross_dup[f"{seen[h]} x {name}"] += 1
            seen.setdefault(h, name)
            if rng.random() < 0.02: sample.append(t)
    rep[name] = {"docs": n, "chars": chars, "achados_regex": dict(st), "exemplos": dict(ex)}
rep["duplicatas_entre_arquivos"] = dict(cross_dup)
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    sample = sample[:20000]
    ratio = sum(len(tok(t)["input_ids"]) for t in sample) / max(1, sum(len(t) for t in sample))
    rep["tokens_por_char"] = round(ratio, 4); rep["tokenizer"] = args.tokenizer
    for f in files:
        k = os.path.basename(f); rep[k]["tokens_estimados"] = int(rep[k]["chars"] * ratio)
except Exception as e:
    rep["tokenizer_erro"] = repr(e)
json.dump(rep, open(os.path.join(args.dir, "_auditoria.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(rep, ensure_ascii=False, indent=1))
