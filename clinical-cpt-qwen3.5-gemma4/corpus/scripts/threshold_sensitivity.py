"""Sensibilidade dos thresholds do pipeline do Hospital: quanto cada valor alternativo removeria.

Uso: python -I threshold_sensitivity.py <hospital_raw.parquet> <out.json> [--sample 120000]
Trabalha no texto "pré-filtro" (campos narrativos, sem assinatura, espaços normalizados), igual ao pipeline antes dos filtros.
"""
import sys, re, json, hashlib, argparse, collections
from array import array
import numpy as np
import pyarrow.parquet as pq

ap = argparse.ArgumentParser(); ap.add_argument("parquet"); ap.add_argument("out"); ap.add_argument("--sample", type=int, default=120_000)
args = ap.parse_args()
TEXT = ["queixaprincipal", "historiadoenca", "historiapassada", "historiafamiliar", "examefisico", "hipotesediagnosticoprincipal", "planoinicial"]
SIG = re.compile(r"Atendimento realizado por:?.*", re.I)
WORD = re.compile(r"\w+")
def h64(s): return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")

words = array("I"); chars = array("I"); alpha = array("f"); caps = array("f")
ex_raw, ex_norm, ex_digit = array("Q"), array("Q"), array("Q")
rng = np.random.default_rng(0); keep_p = args.sample / 800_000
sample_docs, sample_rup = [], []
for b in pq.ParquetFile(args.parquet).iter_batches(batch_size=50_000, columns=TEXT + ["rup"]):
    d = b.to_pydict()
    for i in range(len(d["rup"])):
        t = "\n".join(v.strip() for v in (d[c][i] for c in TEXT) if v and v.strip())
        t = SIG.sub("", t); t = re.sub(r"[ \t]+", " ", t).strip()
        if not t: continue
        w = len(t.split()); words.append(w); chars.append(len(t))
        L = [c for c in t if c.isalpha()]
        alpha.append(len(L) / len(t)); caps.append(sum(c.isupper() for c in L) / len(L) if L else 0)
        ex_raw.append(h64(t)); n = re.sub(r"\s+", " ", t.lower()); ex_norm.append(h64(n)); ex_digit.append(h64(re.sub(r"\d+", "0", n)))
        if w >= 8 and rng.random() < keep_p: sample_docs.append(n); sample_rup.append(d["rup"][i])

W = np.frombuffer(words, dtype=np.uint32); C = np.frombuffer(chars, dtype=np.uint32)
A = np.frombuffer(alpha, dtype=np.float32); K = np.frombuffer(caps, dtype=np.float32)
N = len(W); totc = C.sum()
res = {"docs_nao_vazios": int(N)}
res["min_palavras"] = {str(t): {"docs_removidos_pct": round(100 * (W < t).mean(), 2), "chars_removidos_pct": round(100 * C[W < t].sum() / totc, 2)}
                       for t in [3, 5, 8, 12, 16, 24, 32, 50]}
res["min_chars"] = {str(t): {"docs_removidos_pct": round(100 * (C < t).mean(), 2), "chars_removidos_pct": round(100 * C[C < t].sum() / totc, 2)}
                    for t in [20, 40, 80, 120, 200]}
ok = W >= 8
res["fracao_letras_min (entre docs >=8 palavras)"] = {str(t): {"docs_removidos_pct": round(100 * (A[ok] < t).mean(), 2)} for t in [0.3, 0.4, 0.45, 0.5, 0.55, 0.6]}
res["fracao_maiusculas_hist"] = dict(zip(["<0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-0.95", ">=0.95"],
                                         np.histogram(K[ok], bins=[0, .2, .4, .6, .8, .95, 1.01])[0].tolist()))
def dup(a):
    x = np.frombuffer(a, dtype=np.uint64); return round(100 * (len(x) - len(np.unique(x))) / len(x), 2)
res["dup_exata_pct"] = {"texto_cru": dup(ex_raw), "minusculo+espacos (USADO)": dup(ex_norm), "minusculo+espacos+numeros->0": dup(ex_digit)}

# MinHash: LSH frouxo (32x4, ~0,42) para enxergar pares de J 0,5..1 e medir o efeito de cada threshold
NP, BANDS, ROWS = 128, 32, 4
r2 = np.random.default_rng(1); P = np.uint64((1 << 61) - 1)
Aa = r2.integers(1, (1 << 61) - 1, NP, dtype=np.uint64); Bb = r2.integers(0, (1 << 61) - 1, NP, dtype=np.uint64)
def sig(doc, k):
    w = WORD.findall(doc)
    if len(w) < k: return None
    sh = np.unique(np.array([h64(" ".join(w[j:j + k])) for j in range(len(w) - k + 1)], dtype=np.uint64))
    return ((np.outer(sh, Aa) + Bb) % P).min(axis=0)
out_mh = {}
for k in (3, 5):
    sigs, rups = [], []
    for doc, r in zip(sample_docs, sample_rup):
        s = sig(doc, k)
        if s is not None: sigs.append(s); rups.append(r)
    S = np.vstack(sigs); n = len(S)
    pairs = {}
    for bnd in range(BANDS):
        kh = np.array([hash(x.tobytes()) for x in S[:, bnd * ROWS:(bnd + 1) * ROWS]])
        order = np.argsort(kh); ks = kh[order]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); ends = np.r_[starts[1:], len(ks)]
        for s0, e0 in zip(starts, ends):
            if e0 - s0 < 2 or e0 - s0 > 200: continue
            g = order[s0:e0]
            for a in range(len(g)):
                for b2 in range(a + 1, len(g)):
                    key = (min(g[a], g[b2]), max(g[a], g[b2]))
                    if key not in pairs: pairs[key] = (S[key[0]] == S[key[1]]).mean()
    rep = {}
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        parent = list(range(n))
        def find(x):
            while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
            return x
        same = diff = 0
        for (a, b2), j in pairs.items():
            if j >= thr:
                ra, rb = find(a), find(b2)
                if ra != rb:
                    parent[rb] = ra
                    if rups[a] == rups[b2]: same += 1
                    else: diff += 1
        removable = n - len({find(i) for i in range(n)})
        rep[str(thr)] = {"docs_removiveis_pct": round(100 * removable / n, 2), "unioes_mesmo_paciente": same, "unioes_pacientes_diferentes": diff}
    out_mh[f"{k}-gramas"] = {"amostra": n, "por_threshold_J": rep}
res["minhash_quase_dup (amostra, inclui exatas)"] = out_mh
json.dump(res, open(args.out, "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
