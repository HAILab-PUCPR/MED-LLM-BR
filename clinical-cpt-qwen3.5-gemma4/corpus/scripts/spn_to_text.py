"""Texts SPN (xlsx token/POS/lemma/BIO) -> texto corrido (PT-PT) para CPT, um documento por caso.

Uso: python -I spn_to_text.py "<dir Dados Clinicos>" <out_dir>
- Recontrai preposição+artigo/determinante usando a coluna POS ("de o" -> "do", "a o" -> "ao").
- Junta partes do mesmo caso ("CO15 1", "CO15 2" ...).
- Também exporta o NER em formato CoNLL (útil como benchmark).
"""
import sys, os, re, glob, json, hashlib, collections
import openpyxl

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
C = {("de", "o"): "do", ("de", "a"): "da", ("de", "os"): "dos", ("de", "as"): "das",
     ("em", "o"): "no", ("em", "a"): "na", ("em", "os"): "nos", ("em", "as"): "nas",
     ("a", "o"): "ao", ("a", "os"): "aos", ("a", "a"): "à", ("a", "as"): "às",
     ("por", "o"): "pelo", ("por", "a"): "pela", ("por", "os"): "pelos", ("por", "as"): "pelas"}
for p, pre in [("de", "d"), ("em", "n")]:
    for d in ["este", "esta", "estes", "estas", "esse", "essa", "esses", "essas", "aquele", "aquela", "aqueles", "aquelas",
              "isto", "isso", "aquilo", "ele", "ela", "eles", "elas"]:
        C[(p, d)] = pre + d
for d in ["aquele", "aquela", "aqueles", "aquelas", "aquilo"]: C[("a", d)] = "à" + d[1:]
JOIN_DET = {"art", "pron-det", "pron-pers", "pron-indp"}

def recontract(rows):
    out = []; i = 0
    while i < len(rows):
        t, pos = str(rows[i][0]), rows[i][1]
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        # "A O exame" / "A A entrada": artigo+artigo é impossível -> é preposição "a" contraída
        if nxt and t.lower() == "a" and str(nxt[0]).lower() in ("o", "os", "a", "as") and nxt[1] == "art" and pos in ("art", "prp"):
            w = C[("a", str(nxt[0]).lower())]
            out.append(w[0].upper() + w[1:] if t[0].isupper() else w); i += 2; continue
        # ênclise: "trata se" -> "trata-se"
        if out and t.lower() in ("se", "lhe", "lhes") and pos == "pron-pers" and rows[i - 1][1] in ("v-fin", "v-inf", "v-ger"):
            out[-1] += "-" + t; i += 1; continue
        if pos == "prp" and i + 1 < len(rows) and rows[i + 1][1] in JOIN_DET:
            key = (t.lower(), str(rows[i + 1][0]).lower())
            if key in C:
                w = C[key]
                if t[0].isupper(): w = w[0].upper() + w[1:]
                out.append(w); i += 2; continue
        out.append(t); i += 1
    return out

def detok(toks):
    s = ""
    for t in toks:
        if not s: s = t; continue
        if re.fullmatch(r"[,.;:)\]!?%]|\.\.\.", t) or t.startswith("-") or s.endswith(("(", "[", "-", "/")) or t == "/":
            s += t
        else:
            s += " " + t
    s = re.sub(r"\s+/\s*|/\s+", "/", s)
    return s

files = sorted(glob.glob(os.path.join(SRC, "Texts SPN */*.xlsx")))
groups = collections.defaultdict(list)
for f in files:
    stem = os.path.basename(f)[:-5]
    m = re.match(r"^(.*?)\s+(\d)$", stem)
    base, part = (m.group(1), int(m.group(2))) if m else (stem, 0)
    groups[(os.path.basename(os.path.dirname(f)), base)].append((part, f))

n_tok = 0; docs = []
conll = open(os.path.join(OUT, "spn_ner.conll"), "w", encoding="utf-8")
for (folder, base), parts in sorted(groups.items()):
    paras = []
    for part, f in sorted(parts):
        rows = [r for r in openpyxl.load_workbook(f, read_only=True).worksheets[0].iter_rows(values_only=True) if r and r[0] is not None]
        n_tok += len(rows)
        paras.append(detok(recontract(rows)))
        conll.write(f"# doc = {folder}/{os.path.basename(f)}\n")
        for r in rows: conll.write(f"{r[0]}\t{r[1]}\t{r[3] or 'O'}\n")
        conll.write("\n")
    docs.append({"text": "\n\n".join(paras), "source": "spn_ptpt", "id": f"{folder}/{base}", "n_parts": len(parts)})
conll.close()
ntr = nva = 0
with open(os.path.join(OUT, "spn_train.jsonl"), "w", encoding="utf-8") as ftr, open(os.path.join(OUT, "spn_val.jsonl"), "w", encoding="utf-8") as fva:
    for d in docs:
        val = int(hashlib.md5(d["id"].encode()).hexdigest(), 16) % 100 < 5
        (fva if val else ftr).write(json.dumps(d, ensure_ascii=False) + "\n"); nva += val; ntr += not val
print(json.dumps({"arquivos": len(files), "casos": len(docs), "tokens_originais": n_tok, "train": ntr, "val": nva,
                  "chars": sum(len(d["text"]) for d in docs)}, ensure_ascii=False))
print("\nEXEMPLO:\n" + docs[0]["text"][:900])
