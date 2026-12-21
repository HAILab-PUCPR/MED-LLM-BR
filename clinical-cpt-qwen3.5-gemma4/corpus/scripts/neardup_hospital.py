"""Estimativa de quase-duplicatas (MinHash-LSH, numpy) numa amostra de narrativas Hospital não vazias."""
import sys, re, json, hashlib, collections
import numpy as np
import pyarrow.parquet as pq

SRC, OUT, SAMPLE = sys.argv[1], sys.argv[2], int(sys.argv[3])
TEXT = ["queixaprincipal", "historiadoenca", "historiapassada", "historiafamiliar", "examefisico",
        "hipotesediagnosticoprincipal", "planoinicial", "observacoes"]
NP, BANDS, ROWS = 128, 16, 8
rng = np.random.default_rng(0)
P = np.uint64((1 << 61) - 1)
A = rng.integers(1, (1 << 61) - 1, NP, dtype=np.uint64); B = rng.integers(0, (1 << 61) - 1, NP, dtype=np.uint64)
pf = pq.ParquetFile(SRC)
keep = rng.random(pf.metadata.num_rows) < SAMPLE / 900_000  # ~900k docs não vazios esperados
sigs, meta = [], []
row = 0
for b in pf.iter_batches(batch_size=50_000, columns=TEXT + ["rup", "especialidade"]):
    d = b.to_pydict()
    for i in range(len(d["rup"])):
        k = keep[row]; row += 1
        if not k: continue
        doc = " ".join(v for v in (d[c][i] for c in TEXT) if v and v.strip())
        w = re.findall(r"\w+", doc.lower())
        if len(w) < 30: continue
        sh = np.array([int.from_bytes(hashlib.blake2b(" ".join(w[j:j + 5]).encode(), digest_size=7).digest(), "little")
                       for j in range(len(w) - 4)], dtype=np.uint64)
        sh = np.unique(sh)
        sig = ((np.outer(sh, A) + B) % P).min(axis=0)  # overflow intencional mod 2^64; ok p/ estimativa
        sigs.append(sig); meta.append((d["rup"][i], d["especialidade"][i]))
S = np.vstack(sigs); n = len(S)
parent = np.arange(n)
def find(x):
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
pairs_checked = 0; same_patient = 0; diff_patient = 0
for bnd in range(BANDS):
    keys = S[:, bnd * ROWS:(bnd + 1) * ROWS]
    kh = np.array([hash(r.tobytes()) for r in keys])
    order = np.argsort(kh); ks = kh[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[starts[1:], len(ks)]
    for s, e in zip(starts, ends):
        if e - s < 2: continue
        grp = order[s:e]; r0 = grp[0]
        for r in grp[1:]:
            if (S[r0] == S[r]).mean() >= 0.8:
                pairs_checked += 1
                a, bb = find(r0), find(r)
                if a != bb:
                    parent[bb] = a
                    if meta[r0][0] == meta[r][0]: same_patient += 1
                    else: diff_patient += 1
roots = collections.Counter(find(i) for i in range(n))
in_clusters = sum(c for c in roots.values() if c > 1)
res = {"amostra_docs_>=30_palavras": n, "docs_em_clusters_quase_dup_J>=0.8": in_clusters,
       "pct_docs_em_clusters": round(100 * in_clusters / n, 2),
       "docs_redundantes_removiveis": int(n - len(roots)), "pct_removivel": round(100 * (n - len(roots)) / n, 2),
       "maior_cluster": max(roots.values()), "uniões_mesmo_paciente": same_patient, "uniões_pacientes_diferentes": diff_patient}
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1); print(res)
