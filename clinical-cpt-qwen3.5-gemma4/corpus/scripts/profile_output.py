"""Perfil de qualidade do corpus de saída (_organizado/cpt/*_train.jsonl). Só agregados + linhas com >=200 repetições."""
import sys, os, re, json, glob, hashlib, collections
from array import array
import numpy as np

DIR = sys.argv[1]; TPC = 0.406  # tokens por char (Qwen2.5)
def h(s): return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
def norm(l): return re.sub(r"\d", "9", re.sub(r"\s+", " ", l.strip().lower()))
SENT = re.compile(r"(?<=[.;!?])\s+|\n+")
res = {}
for f in sorted(glob.glob(os.path.join(DIR, "*_train.jsonl"))):
    src = os.path.basename(f).replace("_train.jsonl", "")
    lens = array("I"); lh = array("Q"); sh = array("Q"); body_tok = array("I")
    caps = 0; n = 0; ph = collections.Counter(); hdr = collections.Counter(); esp = collections.Counter()
    style = collections.Counter(); first_lines = collections.Counter()
    for line in open(f, encoding="utf-8"):
        d = json.loads(line); t = d["text"]; n += 1
        lens.append(len(t))
        if src == "hospital":
            head, _, body = t.partition("\n") if t.startswith(("Especialidade:", "Atendimento:", "CID:", "Paciente:")) else ("", "", t)
            for k in ("Especialidade", "Atendimento", "CID", "Paciente"): hdr[k] += f"{k}:" in head
            m = re.search(r"Especialidade: ([^|]+)", head); esp[m.group(1).strip() if m else "(sem)"] += 1
        else:
            body = t
        style[d.get("style", "-")] += 1
        body_tok.append(int(len(body) * TPC))
        letters = [c for c in body if c.isalpha()]
        if letters and sum(c.isupper() for c in letters) / len(letters) > 0.8: caps += 1
        for k in ("[NOME]", "[DATA]", "[LOCAL]", "[TELEFONE]", "[ID]", "[ENDEREÇO]"): ph[k] += body.count(k)
        for l in body.split("\n"):
            k = norm(l)
            if len(k) >= 3: lh.append(h(k))
        for s in SENT.split(body):
            k = norm(s)
            if len(k) >= 20: sh.append(h(k))
    def rep(a):
        a = np.frombuffer(a, dtype=np.uint64); u, c = np.unique(a, return_counts=True)
        return a, u, c, {"ocorrencias": int(len(a)), "pct_repeticao": round(100 * (len(a) - len(u)) / len(a), 1),
                         "pct_em_itens_>=100x": round(100 * c[c >= 100].sum() / len(a), 1),
                         "pct_em_itens_>=1000x": round(100 * c[c >= 1000].sum() / len(a), 1)}
    _, lu, lc, lst = rep(lh); _, su, sc, sst = rep(sh)
    top = {int(x): int(c) for x, c in zip(lu[np.argsort(-lc)[:40]], np.sort(lc)[::-1][:40]) if c >= 200}
    found = {}
    for line in open(f, encoding="utf-8"):
        for l in json.loads(line)["text"].split("\n"):
            k = norm(l); x = h(k)
            if x in top and x not in found: found[x] = k[:110]
        if len(found) == len(top): break
    L = np.frombuffer(body_tok, dtype=np.uint32)
    res[src] = {"docs": n, "tokens_corpo_p10_p50_p90_p99_max": np.percentile(L, [10, 50, 90, 99, 100]).astype(int).tolist(),
                "pct_docs_<64_tokens": round(100 * (L < 64).mean(), 1), "pct_tokens_em_docs_<64": round(100 * L[L < 64].sum() / L.sum(), 1),
                "pct_docs_caixa_alta": round(100 * caps / n, 1), "placeholders_por_1000_docs": {k: round(1000 * v / n, 1) for k, v in ph.items()},
                "linhas": lst, "frases": sst, "top_linhas_repetidas": [[found.get(x, "?"), c] for x, c in top.items()],
                "estilos": dict(style)}
    if src == "hospital":
        res[src]["cabecalho_pct"] = {k: round(100 * v / n, 1) for k, v in hdr.items()}
        res[src]["especialidades_top"] = esp.most_common(20)
print(json.dumps(res, ensure_ascii=False, indent=1))
