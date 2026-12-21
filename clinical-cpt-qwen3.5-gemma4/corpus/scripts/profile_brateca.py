"""Perfil agregado (streaming) das tabelas BRATECA. Imprime apenas estatísticas, nunca linhas cruas."""
import sys, os, json, collections
import numpy as np
import pandas as pd

BASE = sys.argv[1]
OUT = sys.argv[2]
CHUNK = 200_000
EXPECTED_SIZES = {  # do index.html da PhysioNet
    "B1_Admission.csv": 7508575, "B1_Exam.csv": 150323226,
    "B1_Prescription.csv": 87412432, "B1_PrescriptionItem.csv": 1518121181,
    "B1_ClinicalNote_demo.csv": 2431,
}
ID_COLS = {"Hospital_ID", "Patient_ID", "Admission_ID", "Prescription_ID"}
TOPK_COLS = {  # colunas categóricas/texto onde vale contar valores
    "B1_Admission.csv": ["Hospital_ID", "Skin_Color", "Sex", "Discharge_Motive"],
    "B1_Exam.csv": ["Hospital_ID", "Exam_Name", "Unit"],
    "B1_Prescription.csv": ["Hospital_ID", "Pharmacy_Assessment"],
    "B1_PrescriptionItem.csv": ["Hospital_ID", "Drug_Name", "Administration_Route", "Note",
                                "Source", "(Intervention)_Note", "(Intervention)_Motive"],
}
DATE_COLS = ["Birth_Date", "Admission_Date", "Discharge_Date", "Exam_Date", "Prescription_Date"]


class _Limited(__import__("io").RawIOBase):
    def __init__(self, path, limit):
        self.f = open(path, "rb"); self.left = limit
    def readable(self): return True
    def readinto(self, b):
        n = self.f.readinto(memoryview(b)[:min(len(b), self.left)]); self.left -= n; return n


def h64(series):
    return pd.util.hash_pandas_object(series.fillna("\x00NA"), index=False).to_numpy()


def profile(fname):
    path = os.path.join(BASE, fname)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(max(0, size - 1)); last_byte = f.read(1)
    res = {"file": fname, "bytes": size, "expected_bytes": EXPECTED_SIZES.get(fname),
           "ends_with_newline": last_byte == b"\n"}
    nulls = collections.Counter(); col_hashes = collections.defaultdict(list)
    row_hashes, row_hashes_noid = [], []
    topk = collections.defaultdict(collections.Counter)
    dmin, dmax = {}, {}
    text_len = collections.defaultdict(list)
    adm_ids = []
    nrows = 0; cols = None
    bad = []
    src = path
    if not res["ends_with_newline"]:  # arquivo truncado: corta antes do último registro incompleto
        import re, io
        with open(path, "rb") as f:
            f.seek(max(0, size - 2_000_000)); tail = f.read()
        cut = size - len(tail) + [m.start() for m in re.finditer(rb"\nH\d+,", tail)][-1] + 1
        res["truncated_cut_at_byte"] = cut
        src = io.TextIOWrapper(io.BufferedReader(_Limited(path, cut)), encoding="utf-8")
    reader = pd.read_csv(src, dtype=str, chunksize=CHUNK, keep_default_na=False,
                         na_values=[""], on_bad_lines=lambda l: bad.append(len(l)) or None,
                         engine="python")
    for ch in reader:
        cols = list(ch.columns); nrows += len(ch)
        nulls.update(ch.isna().sum().to_dict())
        for c in cols:
            col_hashes[c].append(np.unique(h64(ch[c])))
        row_hashes.append(pd.util.hash_pandas_object(ch, index=False).to_numpy())
        noid = [c for c in cols if c not in ID_COLS]
        row_hashes_noid.append(pd.util.hash_pandas_object(ch[noid + ["Patient_ID"]], index=False).to_numpy())
        for c in TOPK_COLS.get(fname, []):
            if c in ch: topk[c].update(ch[c].dropna().str.strip().tolist())
        for c in DATE_COLS:
            if c in ch:
                s = ch[c].dropna()
                if len(s):
                    dmin[c] = min(dmin.get(c, "9999"), s.min()); dmax[c] = max(dmax.get(c, "0000"), s.max())
        for c in ("Note", "(Intervention)_Note", "Note_Text"):
            if c in ch: text_len[c].append(ch[c].dropna().str.len().to_numpy())
        if "Admission_ID" in ch: adm_ids.append(np.unique(ch["Hospital_ID"].fillna("NA") + ":" + ch["Admission_ID"].fillna("")))
    rh = np.concatenate(row_hashes); rhn = np.concatenate(row_hashes_noid)
    res.update(rows=nrows, columns=cols, bad_lines=len(bad),
               exact_duplicate_rows=int(len(rh) - len(np.unique(rh))),
               duplicate_rows_ignoring_ids=int(len(rhn) - len(np.unique(rhn))))
    res["per_column"] = {c: {"null_pct": round(100 * nulls[c] / max(nrows, 1), 2),
                             "n_unique": int(len(np.unique(np.concatenate(col_hashes[c]))))} for c in cols}
    res["top_values"] = {c: {"n_distinct": len(cnt), "top": cnt.most_common(15),
                             "pct_rows_in_top15": round(100 * sum(v for _, v in cnt.most_common(15)) / max(sum(cnt.values()), 1), 1)}
                         for c, cnt in topk.items()}
    # textos livres: quantos valores aparecem repetidos
    for c, cnt in topk.items():
        if c in ("Note", "(Intervention)_Note"):
            tot = sum(cnt.values()); rep = sum(v for v in cnt.values() if v > 1)
            res["top_values"][c]["pct_rows_with_repeated_text"] = round(100 * rep / max(tot, 1), 1)
    res["date_range"] = {c: [dmin[c], dmax[c]] for c in dmin}
    res["text_len"] = {c: dict(zip(["p50", "p90", "p99", "max"], np.percentile(np.concatenate(v), [50, 90, 99, 100]).round().tolist()))
                       for c, v in text_len.items() if sum(map(len, v))}
    return res, (np.unique(np.concatenate(adm_ids)) if adm_ids else None)


if __name__ == "__main__":
    allres = {}; admsets = {}
    for f in ["B1_Admission.csv", "B1_ClinicalNote_demo.csv", "B1_Exam.csv", "B1_Prescription.csv", "B1_PrescriptionItem.csv"]:
        r, a = profile(f); allres[f] = r; admsets[f] = a
        print(f, "rows", r["rows"], "dup", r["exact_duplicate_rows"], flush=True)
    base = set(admsets["B1_Admission.csv"].tolist())
    allres["referential"] = {f: {"admissions": int(len(a)), "orphans_not_in_Admission": int(sum(1 for x in a if x not in base))}
                             for f, a in admsets.items() if a is not None and f != "B1_Admission.csv"}
    json.dump(allres, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
