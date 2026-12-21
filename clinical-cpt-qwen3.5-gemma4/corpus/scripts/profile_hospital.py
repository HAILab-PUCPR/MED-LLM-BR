"""Perfil agregado das narrativas Hospital (Parquet), em batches. Linhas/frases impressas passam por máscara de PHI."""
import sys, re, json, collections, hashlib
from array import array
import numpy as np
import pyarrow.parquet as pq

SRC, OUT = sys.argv[1], sys.argv[2]
TEXT = ["queixaprincipal", "historiadoenca", "historiapassada", "historiafamiliar", "examefisico",
        "hipotesediagnosticoprincipal", "planoinicial", "observacoes"]
CAT = ["sexo", "tipoalta", "motivoalta", "cid", "especialidade", "motivoatendimento", "versao"]
DATES = ["datanascimento", "datacadastro", "dataalta"]
RE_DATE_STR = re.compile(r"^[a-z]{3} \d{2}, \d{4} \d{2}:\d{2}:\d{2} [AP]M$")
RE_DATE_XL = re.compile(r"^\d{4,5}(,\d+)?$")
MON = {m: i + 1 for i, m in enumerate("jan fev mar abr mai jun jul ago set out nov dez".split())}
PHI = {
    "assinatura_atendimento_realizado_por": re.compile(r"Atendimento realizado por", re.I),
    "crm_ou_registro_entre_parenteses": re.compile(r"\(\d{6,9}\)"),
    "cpf": re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b"),
    "telefone": re.compile(r"\(?\b\d{2}\)?\s?9?\d{4}[- ]\d{4}\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    "nome_idade_inicio_doc": re.compile(r"^\W*[A-ZÀ-Ú][A-Za-zÀ-ú]+(?: [A-Za-zÀ-ú]+){0,5},? \d{1,3} ANOS", re.I),
    "natural_de_reside_em": re.compile(r"\b(natural de|reside em|mora em|procedente de)\b", re.I),
    "data_dd_mm_aa": re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    "rg_prontuario": re.compile(r"\b(RG|prontu[aá]rio|registro)\s*[:nº°]*\s*\d{4,}", re.I),
    "endereco_rua": re.compile(r"\b(rua|avenida|av\.)\s+[A-ZÀ-Ú]", re.I),
    "dr_nome": re.compile(r"\b(Dr|Dra)\.?\s+[A-ZÀ-Ú][a-zà-ú]+"),
}
MOJIBAKE = re.compile(r"Ã[§£©¡³ºª¢µ]|Ã\x83|Â[º°ª]")


def mask(s):
    s = re.sub(r"(realizado por:?).*", r"\1 <NOME>(<ID>)", s, flags=re.I)
    s = re.sub(r"\b(Dr|Dra)\.?\s+\S+(\s+\S+)?", r"\1 <NOME>", s)
    s = PHI["nome_idade_inicio_doc"].sub("<NOME>, NN ANOS", s)
    return re.sub(r"\d", "9", s)[:160]


def h(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def norm_line(l):
    return re.sub(r"\s+", " ", l.strip().lower())


SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+|\n+")

pf = pq.ParquetFile(SRC)
N = pf.metadata.num_rows
nulls = collections.Counter(); blanks = collections.Counter()
cat = {c: collections.Counter() for c in CAT}
datefmt = {c: collections.Counter() for c in DATES}
minute_eq_month = 0; date_str_total = 0
lens = {c: array("I") for c in TEXT + ["DOC"]}
doc_hash, field_hash = array("Q"), {c: array("Q") for c in TEXT}
line_h, sent_h = array("Q"), array("Q")
phi_docs = collections.Counter(); moj_docs = 0; upper_docs = 0
occ, occ_ver = array("q"), array("b")
empty_doc = 0; short_doc = 0; nonempty_docs = 0
words_total = 0; chars_total = 0
rup_set = set()
doc_by_ver = collections.Counter(); emptydoc_by_ver = collections.Counter()

for b in pf.iter_batches(batch_size=50_000):
    d = b.to_pydict(); n = len(d["ocorrencia"])
    occ.extend(int(x) for x in d["ocorrencia"]); occ_ver.extend(int(x) for x in d["versao"])
    rup_set.update(x for x in d["rup"] if x)
    for c in d:
        col = d[c]
        nulls[c] += sum(v is None for v in col)
        blanks[c] += sum(v is not None and v.strip() == "" for v in col)
    for c in CAT: cat[c].update(v if v is None else v.strip() for v in d[c])
    for c in DATES:
        for v in d[c]:
            if v is None: datefmt[c]["NULL"] += 1
            elif RE_DATE_STR.match(v):
                datefmt[c]["texto 'mmm dd, aaaa hh:mm:ss AM'"] += 1; date_str_total += 1
                if int(v[16:18]) == MON.get(v[:3], -1): minute_eq_month += 1
            elif RE_DATE_XL.match(v): datefmt[c]["serial Excel (ex. 42598,317)"] += 1
            else: datefmt[c]["outro"] += 1
    for i in range(n):
        parts = []
        for c in TEXT:
            v = d[c][i]
            if v is not None and v.strip():
                v = v.strip(); parts.append(v); lens[c].append(len(v)); field_hash[c].append(h(v))
        doc = "\n".join(parts)
        ver = d["versao"][i]; doc_by_ver[ver] += 1
        if not doc:
            empty_doc += 1; emptydoc_by_ver[ver] += 1; continue
        nonempty_docs += 1
        lens["DOC"].append(len(doc)); chars_total += len(doc); words_total += len(doc.split())
        if len(doc) < 50: short_doc += 1
        doc_hash.append(h(norm_line(doc)))
        for k, rx in PHI.items():
            if rx.search(doc): phi_docs[k] += 1
        if MOJIBAKE.search(doc): moj_docs += 1
        letters = [ch for ch in doc if ch.isalpha()]
        if letters and sum(ch.isupper() for ch in letters) / len(letters) > 0.8: upper_docs += 1
        for l in doc.split("\n"):
            l = norm_line(l)
            if len(l) >= 3: line_h.append(h(l))
        for s in SENT_SPLIT.split(doc):
            s = norm_line(s)
            if len(s) >= 20: sent_h.append(h(s))


def dup_stats(arr):
    a = np.frombuffer(arr, dtype=np.uint64)
    u, cnt = np.unique(a, return_counts=True)
    return a, u, cnt, {"total": int(len(a)), "unicos": int(len(u)),
                       "pct_ocorrencias_que_sao_repeticao": round(100 * (len(a) - len(u)) / max(len(a), 1), 2)}


res = {"rows": N, "pacientes_distintos_rup": len(rup_set), "docs_vazios": empty_doc, "docs_nao_vazios": nonempty_docs,
       "docs_curtos_<50_chars": short_doc, "chars_total": chars_total, "palavras_total": words_total,
       "docs_por_versao": dict(doc_by_ver), "docs_vazios_por_versao": dict(emptydoc_by_ver)}
o = np.frombuffer(occ, dtype=np.int64); uo, co = np.unique(o, return_counts=True)
res["ocorrencia"] = {"unicas": int(len(uo)), "ocorrencias_repetidas": int((co > 1).sum()), "max_rep": int(co.max())}
ov = np.frombuffer(occ_ver, dtype=np.int8); ver2 = set(o[ov == 2].tolist()); ver1 = set(o[ov == 1].tolist())
res["ocorrencia"]["presentes_em_v1_e_v2"] = len(ver1 & ver2)
res["per_column"] = {c: {"null_pct": round(100 * nulls[c] / N, 2), "blank_pct": round(100 * blanks[c] / N, 2)} for c in nulls}
res["categoricas"] = {c: {"n_distintos": len(v), "top": v.most_common(25)} for c, v in cat.items()}
res["formatos_data"] = {c: dict(v) for c, v in datefmt.items()}
res["datas_texto_com_minuto==mes_pct"] = round(100 * minute_eq_month / max(date_str_total, 1), 2)
res["text_len"] = {c: dict(n=len(v), **dict(zip(["p10", "p50", "p90", "p99", "max"],
                   np.percentile(v, [10, 50, 90, 99, 100]).round().tolist()))) for c, v in lens.items() if v}
_, _, _, res["dup_doc_exato_normalizado"] = dup_stats(doc_hash)
res["dup_por_campo"] = {c: dup_stats(v)[3] for c, v in field_hash.items() if v}
res["phi_docs_com_padrao"] = {k: [v, round(100 * v / nonempty_docs, 2)] for k, v in phi_docs.most_common()}
res["mojibake_docs"] = moj_docs; res["docs_quase_todo_maiusculo"] = upper_docs

# linhas/frases repetidas: estatística + top-K com texto mascarado (2ª passada)
out_top = {}
for name, arr, mode in [("linhas", line_h, "line"), ("frases", sent_h, "sent")]:
    a, u, cnt, st = dup_stats(arr)
    st["pct_ocorrencias_em_itens_com_>=100_reps"] = round(100 * cnt[cnt >= 100].sum() / len(a), 2)
    st["pct_ocorrencias_em_itens_com_>=10_reps"] = round(100 * cnt[cnt >= 10].sum() / len(a), 2)
    res["repeticao_" + name] = st
    top = u[np.argsort(-cnt)[:40]]; out_top[name] = {int(x): int(c) for x, c in zip(top, np.sort(cnt)[::-1][:40])}
del line_h, sent_h
found = {k: {} for k in out_top}
for b in pf.iter_batches(batch_size=50_000, columns=TEXT):
    d = b.to_pydict()
    for i in range(len(d[TEXT[0]])):
        doc = "\n".join(v.strip() for v in (d[c][i] for c in TEXT) if v and v.strip())
        for l in doc.split("\n"):
            l = norm_line(l); x = h(l)
            if x in out_top["linhas"] and x not in found["linhas"]: found["linhas"][x] = l
        for s in SENT_SPLIT.split(doc):
            s = norm_line(s); x = h(s)
            if x in out_top["frases"] and x not in found["frases"]: found["frases"][x] = s
    if all(len(found[k]) == len(out_top[k]) for k in out_top): break
res["top_repetidos"] = {k: [[mask(found[k].get(x, "?")), c] for x, c in out_top[k].items()] for k in out_top}
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print("ok")
