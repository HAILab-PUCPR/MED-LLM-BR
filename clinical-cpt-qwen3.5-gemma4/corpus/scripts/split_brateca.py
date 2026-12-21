"""BRATECA: dedup exata + split treino/val por paciente + validação sem quase-duplicatas do treino.

Uso: python -I split_brateca.py <brateca_all.jsonl> <out_dir> [--val-pct 3]

As notas da BRATECA são geradas por template, então internações parecidas (mesmos medicamentos, mesmos exames) saem quase
iguais mesmo sendo de pacientes diferentes. Só separar por paciente deixava 33% da validação com uma nota J >= 0,8 no treino,
o que infla a perplexidade e contamina o cloze. Aqui:
  1. dedup exata (texto normalizado), mantendo a primeira ocorrência;
  2. split por paciente (val-pct maior que o alvo, porque parte da validação sai no passo 3);
  3. MinHash (5-gramas de palavras, 128 permutações, LSH 16x8): nota da validação com vizinho J >= 0,8 no treino sai.
     A comparação ignora números e a 1ª linha (identificação): duas internações com os mesmos medicamentos e exames, só
     com valores diferentes, são o mesmo template (a verificação A3 achou 21% da validação nessa situação contando dígitos).
  4. Clones no TREINO: notas com J >= 0,9 (mesma medida) formam grupos (passagens curtas pela emergência com os mesmos
     medicamentos e desfecho, mudando só idade/sexo/valores; até 88 cópias). Ficam no máximo --cap notas por grupo,
     escolhidas para variar estilo (prosa/caps/estruturado) e linha de identificação; internações únicas ficam todas.
"""
import os, re, json, hashlib, argparse, collections
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--val-pct", type=float, default=3.0)
ap.add_argument("--clone-j", type=float, default=0.9); ap.add_argument("--cap", type=int, default=3)
args = ap.parse_args()
WORD = re.compile(r"[^\W\d_]+")  # só letras: números não diferenciam notas-template
def h64(s): return int.from_bytes(hashlib.blake2b(s if isinstance(s, bytes) else s.encode(), digest_size=8).digest(), "little")
is_val = lambda d: int(hashlib.md5(d["patient"].encode()).hexdigest(), 16) % 10000 < args.val_pct * 100

NP, BANDS, ROWS = 128, 16, 8
rng = np.random.default_rng(0)
A = rng.integers(1, 2**61 - 1, NP, dtype=np.uint64); Bc = rng.integers(0, 2**61 - 1, NP, dtype=np.uint64)
P61 = np.uint64(2**61 - 1)
def sig(text):
    w = WORD.findall(text.split("\n", 1)[-1].lower())  # sem a linha de identificação
    sh = np.unique(np.fromiter((h64(" ".join(w[j:j + 5])) for j in range(max(1, len(w) - 4))), dtype=np.uint64))
    return ((np.outer(sh, A) + Bc) % P61).min(axis=0).astype(np.uint32)

stats = collections.Counter(); rows = []; seen = set(); sigs = []; val = []; style = []; idline = []
for line in open(args.src, encoding="utf-8"):
    d = json.loads(line); k = h64(re.sub(r"\s+", " ", d["text"].lower()))
    if k in seen: stats["dup_exata_removida"] += 1; continue
    seen.add(k); rows.append(line); sigs.append(sig(d["text"])); val.append(is_val(d))
    style.append(d.get("style", "")); idline.append(h64(d["text"].split("\n", 1)[0]))
S = np.vstack(sigs); val = np.array(val); del sigs
bad = np.zeros(len(rows), dtype=bool)
for b in range(BANDS):
    kh = np.array([h64(r.tobytes()) for r in S[:, b * ROWS:(b + 1) * ROWS]], dtype=np.uint64)
    order = np.argsort(kh, kind="stable"); ks = kh[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); ends = np.r_[starts[1:], len(ks)]
    for s, e in zip(starts, ends):
        if e - s < 2: continue
        mem = order[s:e]; vm = val[mem]
        if not vm.any() or vm.all(): continue
        tr = S[mem[~vm]]
        for r in mem[vm]:
            if not bad[r] and ((tr == S[r]).mean(axis=1) >= 0.8).any(): bad[r] = True
# 4. clones no treino: union-find dos pares J >= clone-j (mesmas bandas LSH), no máximo `cap` por grupo
parent = np.arange(len(rows))
def find(x):
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
tr_idx = np.flatnonzero(~val)
for b in range(BANDS):
    kh = np.array([h64(r.tobytes()) for r in S[tr_idx, b * ROWS:(b + 1) * ROWS]], dtype=np.uint64)
    order = np.argsort(kh, kind="stable"); ks = kh[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); ends = np.r_[starts[1:], len(ks)]
    for s0, e0 in zip(starts, ends):
        if e0 - s0 < 2: continue
        mem = tr_idx[order[s0:e0]]; r0 = mem[0]
        for r in mem[1:]:
            if (S[r0] == S[r]).mean() >= args.clone_j:
                a, c = find(r0), find(r)
                if a != c: parent[c] = a
groups = collections.defaultdict(list)
for i in tr_idx: groups[find(i)].append(i)
drop = set()
for g in groups.values():
    if len(g) <= args.cap: continue
    g = sorted(g)  # determinístico; escolhe primeiro um de cada estilo, depois linhas de identificação ainda não vistas
    keep, seen_style, seen_id = [], set(), set()
    for i in g:
        if len(keep) < args.cap and style[i] not in seen_style: keep.append(i); seen_style.add(style[i]); seen_id.add(idline[i])
    for i in g:
        if len(keep) < args.cap and i not in keep and idline[i] not in seen_id: keep.append(i); seen_id.add(idline[i])
    for i in g:
        if len(keep) < args.cap and i not in keep: keep.append(i)
    drop.update(set(g) - set(keep)); stats["grupos_de_clones"] += 1
stats["clones_treino_removidos"] = len(drop)
with open(os.path.join(args.out, "brateca_train.jsonl"), "w", encoding="utf-8") as ft, \
     open(os.path.join(args.out, "brateca_val.jsonl"), "w", encoding="utf-8") as fv:
    for i, line in enumerate(rows):
        if val[i] and bad[i]: stats["val_quase_dup_do_treino_removida"] += 1; continue
        if i in drop: continue
        (fv if val[i] else ft).write(line); stats["docs_val" if val[i] else "docs_train"] += 1
print(json.dumps(dict(stats), ensure_ascii=False, indent=1))
