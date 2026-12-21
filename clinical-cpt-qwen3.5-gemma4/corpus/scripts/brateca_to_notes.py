"""BRATECA -> notas clínicas em texto (uma por internação), usando só dados das tabelas.

Uso: python -I brateca_to_notes.py <dir_brateca_1.1> <saida.jsonl> [--seed 0]
Memória: PrescriptionItem é lido em chunks e agregado; os demais cabem em RAM com dtypes compactos.
"""
import sys, os, io, re, csv, json, random, argparse, collections
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-drugs", type=int, default=40); ap.add_argument("--max-interv", type=int, default=6)
ap.add_argument("--nomes", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nomes_ibge_brasilio.csv.gz"))
ap.add_argument("--guide", default=None, help="jsonl de saída do guia de preparo (padrão de cada medicamento)")
args = ap.parse_args()
rng = random.Random(args.seed)
B = args.src

# ---------------------------------------------------------------- utilidades
def fmt_num(x, dec=None):
    """Número no padrão pt-BR (1.234,5)."""
    if pd.isna(x): return ""
    if dec is None:
        dec = 0 if abs(x) >= 100 or float(x).is_integer() else (1 if abs(x) >= 10 else 2)
    s = f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.rstrip("0").rstrip(",") if "," in s and dec > 0 else s

RE_PROF = re.compile(r"\b((?i:m[ée]dic[oa]|dr\.?|dra\.?|doutor[a]?|residente|preceptor[a]?|enfermeir[oa]|farmac[êe]utic[oa]|acad[êe]mic[oa]|plantonista|colega|t[ée]cnic[oa]))\s+([A-ZÀ-Ú][a-zà-ú]+(?:\s+[A-ZÀ-Ú][a-zà-ú]+)?)")
RE_PROF_LOW = re.compile(r"\b((?i:dr\.?|dra\.?|doutor[a]?|m[ée]dic[oa]|enfermeir[oa]|farmac[êe]utic[oa]))\s+([a-zà-ú]{3,})\b")
RE_PHONE = re.compile(r"(?<![\d/.,])(?:\(?\d{2}\)?\s?)?9?\d{4}[-.\s]\d{4}(?![\d/.,])")
RE_LONGNUM = re.compile(r"(?<![\d.,])\d{9,}(?![\d.,])")
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_STRIP = str.maketrans("ÁÂÃÀÉÊÍÓÔÕÚÇáâãàéêíóôõúç", "AAAAEEIOOOUCaaaaeeiooouc")
IBGE = set()  # primeiros nomes (sem acento, >= 200 registros) que não são palavra do dicionário
with __import__("gzip").open(args.nomes, "rt", encoding="utf-8") as _f:
    IBGE = {r["first_name"] for r in csv.DictReader(_f) if int(r["frequency_total"] or 0) >= 200 and len(r["first_name"]) >= 3}
with open(os.path.join(os.path.dirname(args.nomes), "pt_BR.dic"), encoding="utf-8", errors="ignore") as _f:
    IBGE -= {l.split("/")[0].strip().translate(_STRIP).upper() for l in _f if l[:1].islower()}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from surrogates import Surrogates
SUR = Surrogates(args.nomes)

def deid(s):
    """Nomes de profissionais e datas no texto livre -> substitutos realistas (mesma regra do Hospital)."""
    s2 = RE_PROF.sub(lambda m: f"{m.group(1)} [NOME_PROF]", s)
    s2 = RE_PROF_LOW.sub(lambda m: f"{m.group(1)} [NOME_PROF]" if m.group(2).translate(_STRIP).upper() in IBGE else m.group(0), s2)
    s2 = RE_PHONE.sub("[TELEFONE]", s2); s2 = RE_LONGNUM.sub("[ID]", s2)
    s2 = re.sub(r"\b\d{2}/\d{2}/\d{2,4}\b", "[DATA]", s2)
    return SUR.apply(s2, doc_key=s, shift_dates=False) if s2 != s else s

def clean_txt(s):
    if not isinstance(s, str): return ""
    s = re.sub(r"\s*[\r\n]+\s*", " / ", s.strip())
    s = re.sub(r"[^\s/]*(_{3,}|-{3,})[^\s/]*", "", s)  # campos de formulário em branco (DIA:____, -----)
    s = re.sub(r"Justificativa:\s*(Padr[ãa]o\.?|\.|-)?\s*(?=/|$)", "", s, flags=re.I)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"(\s*/\s*)+$", "", s).strip(" /;.,")
    return deid(s)

def file_reader(path):
    """Abre CSV; se truncado (sem \\n final), corta antes do último registro incompleto."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(size - 1); complete = f.read(1) == b"\n"
        if complete: return open(path, "rb"), False
        f.seek(max(0, size - 2_000_000)); tail = f.read()
    cut = size - len(tail) + [m.start() for m in re.finditer(rb"\nH\d+,", tail)][-1] + 1
    class Lim(io.RawIOBase):
        def __init__(s): s.f = open(path, "rb"); s.left = cut
        def readable(s): return True
        def readinto(s, b):
            n = s.f.readinto(memoryview(b)[:min(len(b), s.left)]); s.left -= n; return n
    return io.BufferedReader(Lim()), True

stats = collections.Counter()

# ---------------------------------------------------------------- Admission (com conserto das 4 linhas com vírgula no motivo)
rows = []
with open(f"{B}/B1_Admission.csv", encoding="utf-8", newline="") as f:
    rd = csv.reader(f); header = next(rd)
    for r in rd:
        if len(r) > 11: r = r[:10] + [",".join(r[10:])]; stats["admission_linhas_consertadas"] += 1
        rows.append(r)
adm = pd.DataFrame(rows, columns=header)
for c in ["Birth_Date", "Admission_Date", "Discharge_Date"]: adm[c] = pd.to_datetime(adm[c], errors="coerce")
adm["key"] = adm.Hospital_ID + ":" + adm.Admission_ID
adm = adm.set_index("key")
adm_date = adm.Admission_Date.dt.normalize()

# ---------------------------------------------------------------- Prescription (cabeçalhos)
FLAGS = {"IC": "UTI", "Surgical": "unidade cirúrgica", "Obstetrics": "obstetrícia", "Emergency": "emergência",
         "Ambulatory": "ambulatório", "COVID-19": "unidade COVID-19"}
pr = pd.read_csv(f"{B}/B1_Prescription.csv", dtype=str,
                 usecols=["Hospital_ID", "Admission_ID", "Prescription_ID", "Prescription_Date", "Public", "Pharmacy_Assessment", "Allergy"] + list(FLAGS))
pr["key"] = pr.Hospital_ID + ":" + pr.Admission_ID
pr["Prescription_Date"] = pd.to_datetime(pr.Prescription_Date, errors="coerce")
stats["prescricoes_orfas_sem_admission"] = int((~pr.key.isin(adm.index)).sum())
pr = pr[pr.key.isin(adm.index)]
pr["day"] = (pr.Prescription_Date.dt.normalize() - adm_date.reindex(pr.key).to_numpy()).dt.days + 1
presc_day = dict(zip(pr.Prescription_ID, pr.day))
for c in list(FLAGS) + ["Public"]: pr[c] = pr[c].eq("TRUE")
pr["assess"] = pr.Pharmacy_Assessment.eq("s"); pr["allergy"] = pd.to_numeric(pr.Allergy, errors="coerce").fillna(0) > 0
pagg = pr.groupby("key").agg(n_presc=("Prescription_ID", "size"), n_assess=("assess", "sum"), allergy=("allergy", "any"),
                             public=("Public", "any"), **{c: (c, "any") for c in FLAGS})

# ---------------------------------------------------------------- Exam
EXAM_CANON = {
    "Eritócitos": None,  # duplicata exata (typo) de Eritrócitos
    "Leucócitos (Hemograma)": "Leucócitos", "Fósforo Inorgânico": "Fósforo", "Proteína C Reativa": "Proteína C-reativa",
    "Bilirrubinas Totais": "Bilirrubina Total", "Bilirrubina indireta": "Bilirrubina Indireta",
    "COAGULOGRAMA - INR": "RNI", "Razão de Normatização Internacional": "RNI", "DDímero": "D-dímero",
    "Tempo de Tromboplatina Parcial": "TTPA", "Transaminase Glutâmico-Oxalacética": "TGO",
    "Transaminase Glutâmico-Pirúvica": "TGP", "LACTATO (Plasma Fluoretado)": None,  # duplica "Lactato" (mesma coleta, em mg/dL)
    "LACTATO (Sangue Arterial c/ Heparina)": "Lactato (arterial)", "Lactato": "Lactato", "Creatinina 2": None,
    "Proteínas": None, "Proteínas Totais": "Proteínas Totais", "Vancomicina NS": "Vancomicina (nível sérico)",
    "Vancomicina": "Vancomicina (nível sérico)", "Gama GT": "Gama-GT",
}
CULTURES = {"Hemocultura", "Hemocultura - oneg1", "Hemocultura - germe 1", "Hemocultura - germe 2", "Urocultura (germe1)"}
UNIT_FIX = {"Lactato": "mmol/L", "Plaquetas": "/µL"}  # valores ~1,1: unidade declarada mg/dL é incompatível
PANELS = [("Hemograma", ["Hemoglobina", "Hematócrito", "Leucócitos", "Neutrófilos", "Linfócitos", "Monócitos", "Eosinófilos",
                         "Basófilos", "Plaquetas", "Eritrócitos", "V.C.M.", "H.C.M.", "C.H.C.M.", "R.D.W."]),
          ("Função renal e eletrólitos", ["Creatinina", "Ureia", "Sódio", "Potássio", "Magnésio", "Cálcio", "Cálcio Iônico", "Fósforo"]),
          ("Hepático", ["TGO", "TGP", "Bilirrubina Total", "Bilirrubina Direta", "Bilirrubina Indireta", "Gama-GT",
                        "Fosfatase Alcalina", "Albumina", "Proteínas Totais", "Amilase"]),
          ("Inflamatório e perfusão", ["Proteína C-reativa", "Procalcitonina", "Lactato", "Lactato (arterial)"]),
          ("Coagulação", ["RNI", "TTPA", "D-dímero"]),
          ("Outros", None)]
ABBR = {"Hemoglobina": "Hb", "Hematócrito": "Ht", "Leucócitos": "Leuco", "Plaquetas": "Plaq", "Creatinina": "Cr", "Ureia": "Ur",
        "Sódio": "Na", "Potássio": "K", "Magnésio": "Mg", "Proteína C-reativa": "PCR", "Bilirrubina Total": "BT",
        "Bilirrubina Direta": "BD", "Neutrófilos": "Neut", "Linfócitos": "Linf", "Fósforo": "P", "Cálcio Iônico": "Ca ion"}

ex = pd.read_csv(f"{B}/B1_Exam.csv", dtype={"Hospital_ID": "category", "Admission_ID": "int32", "Exam_Name": "category",
                                            "Value": "float32", "Unit": "category"}, usecols=[0, 2, 3, 4, 5, 6])
ex["key"] = ex.Hospital_ID.astype(str) + ":" + ex.Admission_ID.astype(str)
ex = ex[ex.key.isin(adm.index)]
name = ex.Exam_Name.astype(str).str.strip()
ex["culture"] = name.isin(CULTURES)
canon = name.map(lambda n: EXAM_CANON.get(n, n))
ex["canon"] = np.where(ex.culture, "Cultura", canon)
ex = ex[ex.canon.notna() & (ex.canon != "None")]
# urina de 24 h / volume sob o mesmo nome do exame sérico (Creatinina em g/24h, Cálcio em mg/24h): fora
URINE_UNITS = {"g/L", "g/24h", "mL", "mg/24h", "mEq/24h", "mg/L"}
SERUM = {"Creatinina", "Ureia", "Cálcio", "Sódio", "Potássio", "Glicose", "Magnésio", "Fósforo", "Ácido Úrico", "Cloro"}  # mg/L é normal na PCR
_u = ex.Unit.astype(str).str.strip(); _urine = _u.isin(URINE_UNITS) & ex.canon.isin(SERUM)
stats["exames_urina_24h_removidos"] = int(_urine.sum()); ex = ex[~_urine]
# plaquetas em mil/µL -> /µL
pl = (ex.canon == "Plaquetas") & (ex.Value < 2000); ex.loc[pl, "Value"] *= 1000; stats["plaquetas_reescaladas"] = int(pl.sum())
ex["day"] = (pd.to_datetime(ex.Exam_Date).dt.normalize() - adm_date.reindex(ex.key).to_numpy()).dt.days + 1
before = len(ex)
ex = ex.sort_values(["key", "canon", "Exam_Date"]).drop_duplicates(["key", "canon", "day", "Value"])
stats["exames_duplicados_removidos"] = before - len(ex)
unit_mode = ex[ex.Unit.notna()].groupby("canon", observed=True).Unit.agg(lambda s: s.mode().iat[0]).astype(str).to_dict()
unit_mode.update(UNIT_FIX)
AMBIG_UNIT = {"Neutrófilos", "Linfócitos", "Monócitos", "Eosinófilos", "Basófilos", "Plaquetas", "R.D.W."}
for n in AMBIG_UNIT: unit_mode.pop(n, None)
ex = ex.sort_values(["key", "canon", "Exam_Date"])
exam_groups = {k: g for k, g in ex.groupby("key", sort=False)}
del ex

# ---------------------------------------------------------------- PrescriptionItem (streaming + agregação)
FREQ = {1: "1x/dia", 2: "12/12h", 3: "8/8h", 4: "6/6h", 6: "4/4h", 8: "3/3h", 12: "2/2h", 24: "de hora em hora",
        0.5: "a cada 48h", 0.33: "a cada 72h", 0.25: "a cada 96h", 0.14: "1x/semana", 5: "5x/dia", 7: "7x/dia",
        33: "se necessário", 44: "a critério médico", 55: "contínuo", 66: "agora", 99: "conforme esquema"}  # 55/66 inferidos dos itens (BIC vs. dose imediata)
# ---------------------------------------------------------------- notas de item: segmentação e classificação
# Cada nota vira segmentos (rótulo, frase). Classes: genérico (mesma frase em >= GENERIC_MIN_DRUGS medicamentos e
# >= 4 palavras), padrão do medicamento (>= DEFAULT_MIN_SHARE das prescrições daquele medicamento e >= 3 palavras),
# condição clínica ("se ..."), lixo ("padrão", ".", "sim") e variável. Ficam só condição + variável.
LABEL = re.compile(r"(Protocolo|Recomendaç(?:ão|ões)|Reconstituição/diluição|Diluição|Observaç(?:ão|ões)|Justificativa)\s*:", re.I)
COND = re.compile(r"^(se|caso|em caso de|quando)\b", re.I)
JUNK = re.compile(r"^(padr[ãa]o|sim|n[ãa]o|s/?n|acm|se necess[áa]rio|o|a|x|ok|pac|\W*|\d{1,2})$", re.I)
GENERIC_MIN_DRUGS, DEFAULT_MIN_SHARE, DEFAULT_MIN_PRESC = 20, 0.30, 100
PREP_LABELS = {"Diluição", "Reconstituição/diluição"}  # preparo farmacêutico: só fica se for condição clínica
VALID_H = r"H\d{1,2}"

def segments(note):
    if not isinstance(note, str): return []
    note = re.sub(r"[^\s]*(_{3,}|-{3,})[^\s]*", " ", note)  # campos de formulário em branco
    parts = LABEL.split(re.sub(r"[\r\n]+", " \n ", note))
    out = [("", parts[0])] if parts[0].strip() else []
    out += [(parts[i].capitalize(), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
    segs = []
    for lab, body in out:
        for x in re.split(r"(?<=[.!;])\s+|\s*\n\s*", body):
            x = re.sub(r"\s+", " ", x).strip(" .;-")
            if x: segs.append((lab, x))
    return segs

def nwords(x): return len(x.split())

print("[notas] pré-passada: estatística de segmentos", file=sys.stderr, flush=True)
seg_n = collections.Counter(); seg_drugs = collections.defaultdict(set)
drug_n = collections.Counter(); drug_seg = collections.defaultdict(collections.Counter)
fh, _ = file_reader(f"{B}/B1_PrescriptionItem.csv")
for ch in pd.read_csv(fh, dtype=str, usecols=["Hospital_ID", "Drug_Name", "Note"], chunksize=500_000):
    ch = ch[ch.Hospital_ID.fillna("").str.fullmatch(VALID_H) & ch.Drug_Name.notna()]
    for d, n in zip(ch.Drug_Name.str.strip().str.upper(), ch.Note):
        drug_n[d] += 1
        for _, x in segments(n):
            k = x.lower(); seg_n[k] += 1; drug_seg[d][k] += 1
            if len(seg_drugs[k]) < GENERIC_MIN_DRUGS: seg_drugs[k].add(d)
GENERIC = {k for k in seg_n if len(seg_drugs[k]) >= GENERIC_MIN_DRUGS and nwords(k) >= 4 and not COND.match(k)}
DEFAULT = {d: {k for k, c in segs.items() if c / drug_n[d] >= DEFAULT_MIN_SHARE and nwords(k) >= 3
               and not COND.match(k) and k not in GENERIC}
           for d, segs in drug_seg.items() if drug_n[d] >= DEFAULT_MIN_PRESC}
DEFAULT = {d: v for d, v in DEFAULT.items() if v}
# frases genéricas mais frequentes também são removidas como TRECHO (texto original vem "grudado": "vômitosnão é necessário diluir")
top_generic = sorted((k for k in GENERIC if seg_n[k] >= 500), key=lambda k: (-len(k), k))
GEN_RX = re.compile("|".join(re.escape(k) for k in top_generic), re.I) if top_generic else None
_def_rx = {}
def default_rx(d):
    if d not in _def_rx:
        v = sorted(DEFAULT.get(d, ()), key=lambda k: (-len(k), k))
        _def_rx[d] = re.compile("|".join(re.escape(k) for k in v), re.I) if v else None
    return _def_rx[d]
stats["notas_segmentos_genericos"] = len(GENERIC); stats["notas_medicamentos_com_padrao"] = len(DEFAULT)
seg_class = collections.Counter()

_note_cache = {}
def clean_note(drug, note):
    """Com cache: as notas se repetem muito (99,5%); contadores de classe somados a cada ocorrência."""
    key = (drug, note)
    if key not in _note_cache:
        before = seg_class.copy(); res = _clean_note(drug, note)
        _note_cache[key] = (res, seg_class - before)
        return res
    res, cnt = _note_cache[key]; seg_class.update(cnt)
    return res

def _clean_note(drug, note):
    du = drug.upper(); keep = []
    for lab, x in segments(note):
        k = x.lower()
        if lab == "Protocolo" and JUNK.match(k): seg_class["protocolo"] += 1; continue
        if k in GENERIC: seg_class["generico"] += 1; continue
        if lab in PREP_LABELS and not COND.match(k): seg_class["preparo"] += 1; continue
        if k in DEFAULT.get(du, ()): seg_class["padrao_medicamento"] += 1; continue
        y = GEN_RX.sub(" ", x) if GEN_RX else x
        rx = default_rx(du)
        if rx: y = rx.sub(" ", y)
        y = re.sub(r"\s+", " ", y).strip(" .;,-/:")
        if not y or JUNK.match(y): seg_class["lixo_ou_vazio_apos_remocao"] += 1; continue
        if COND.match(y): seg_class["condicao_clinica"] += 1; keep.append(y)
        else:
            seg_class["variavel"] += 1
            keep.append(f"justificativa: {y}" if lab == "Justificativa" else y)
    out = []
    for y in keep:
        if y.lower() not in (o.lower() for o in out): out.append(y)
    return deid("; ".join(out)[:250])

if args.guide:  # guia de preparo: o padrão de cada medicamento aparece UMA vez no corpus
    with open(args.guide, "w", encoding="utf-8") as fg:
        for d, v in sorted(DEFAULT.items()):
            segs = sorted(v, key=lambda k: (-drug_seg[d][k], k))[:8]  # desempate fixo: saída igual entre execuções
            txt = f"{d.capitalize()}\nPreparo e administração (padrão da prescrição hospitalar):\n" + "\n".join(f"- {deid(x)}" for x in segs)
            fg.write(json.dumps({"text": txt, "source": "brateca_guia", "id": d}, ensure_ascii=False) + "\n")
            stats["guia_preparo_docs"] += 1
del seg_drugs, drug_seg

def norm_route(r):
    r = r.strip() if isinstance(r, str) else ""
    if len(r) <= 3: return r.upper()
    r = r.replace("infusao", "infusão").replace("Infusao", "infusão")
    return r[0].upper() + r[1:].lower()

fh, truncated = file_reader(f"{B}/B1_PrescriptionItem.csv")
stats["prescriptionitem_truncado"] = truncated
cols = ["Hospital_ID", "Admission_ID", "Prescription_ID", "Drug_Name", "Dosage", "Daily_Frequency", "Administration_Route",
        "Note", "Time", "Suspension_Date", "Allergy", "Tube", "(Intervention)_Note", "(Intervention)_Motive", "(Intervention)_Status"]
parts, interv = [], []
for ch in pd.read_csv(fh, dtype=str, usecols=cols, chunksize=500_000):
    stats["itens_lidos"] += len(ch)
    ok_h = ch.Hospital_ID.fillna("").str.fullmatch(VALID_H); stats["itens_linha_desalinhada"] += int((~ok_h).sum())
    ch = ch[ok_h & ch.Drug_Name.notna()].copy()  # itens sem nome: Note herdada da linha anterior (artefato) -> descartados
    stats["itens_com_nome"] += len(ch)
    ch["key"] = ch.Hospital_ID + ":" + ch.Admission_ID
    ch["day"] = ch.Prescription_ID.map(presc_day)
    ch = ch[ch.day.notna()]
    t = ch.Time.fillna("").str.strip().str.upper()
    f = pd.to_numeric(ch.Daily_Frequency, errors="coerce").round(2)
    lab = f.map(lambda x: FREQ.get(x, f"{fmt_num(x)}x/dia" if pd.notna(x) and float(x).is_integer() and 1 <= x <= 24 else ""))
    stats["frequencia_codigo_omitido"] += int(((lab == "") & f.notna()).sum())
    lab = pd.Series(np.where(t.str.startswith("SN") & ~f.isin([33]), lab + " se necessário", lab), index=ch.index)
    lab = pd.Series(np.where(t.str.startswith("ACM") & ~f.isin([44]), lab + " a critério médico", lab), index=ch.index)
    ch["freq"] = lab.str.strip()
    ch["drug"] = ch.Drug_Name.str.replace(r"\s+", " ", regex=True).str.strip()
    ch["note"] = [clean_note(d, n) for d, n in zip(ch.drug, ch.Note)]
    ch["susp"] = ch.Suspension_Date.notna()
    ch["dose"] = pd.to_numeric(ch.Dosage, errors="coerce")
    ch["route"] = ch.Administration_Route.map(norm_route)
    g = ch.groupby(["key", "drug", "route", "dose", "freq"], dropna=False).agg(
        d0=("day", "min"), d1=("day", "max"), n=("day", "size"), note=("note", lambda s: list(dict.fromkeys(x for x in s if x))[:3]),
        susp=("susp", "any"))
    parts.append(g.reset_index())
    iv = ch[ch["(Intervention)_Note"].notna() | ch["(Intervention)_Motive"].notna()]
    if len(iv):
        interv.append(pd.DataFrame({"key": iv.key, "drug": iv.drug, "day": iv.day,
                                    "motive": iv["(Intervention)_Motive"].fillna(""),
                                    "note": iv["(Intervention)_Note"].map(clean_txt)}))
items = pd.concat(parts).groupby(["key", "drug", "route", "dose", "freq"], dropna=False).agg(
    d0=("d0", "min"), d1=("d1", "max"), n=("n", "sum"),
    note=("note", lambda s: "; ".join(list(dict.fromkeys(x for l in s for x in l))[:3])),
    susp=("susp", "any")).reset_index().sort_values(["key", "d0", "drug"])
stats.update({f"segmentos_{k}": v for k, v in seg_class.items()})
item_groups = {k: g for k, g in items.groupby("key", sort=False)}
iv_groups = {k: g.drop_duplicates(["drug", "motive", "note"]) for k, g in pd.concat(interv).groupby("key", sort=False)} if interv else {}
del items, parts, interv

# ---------------------------------------------------------------- normalizações de admissão
def discharge(m):
    u = (m or "").upper()
    if not u or "SEM INFORMA" in u: return None
    if "OBITO" in u or "ÓBITO" in u: return "óbito"
    if "EVAS" in u: return "evasão"
    if "PEDIDO" in u: return "alta a pedido"
    if "MELHORAD" in u: return "alta com melhora"
    if "CURAD" in u: return "alta por cura"
    if "PUERPERA" in u: return "alta da puérpera" + (" e do recém-nascido" if "E DO RECEM" in u else " com permanência do recém-nascido")
    if "PARA INTERNA" in u: return "encaminhamento para internação"
    if "TRANSF" in u: return "transferência"
    if "DOA" in u and "ORG" in u: return "processo de doação de órgãos"
    if u == "ALTA": return "alta"
    return m.strip().lower()

def demo(a):
    sexo = {"F": "feminino", "M": "masculino"}.get(a.Sex)
    age = None
    if pd.notna(a.Birth_Date) and pd.notna(a.Admission_Date):
        y = (a.Admission_Date - a.Birth_Date).days / 365.25
        if 1 <= y <= 110: age = f"{int(y)} anos"
        elif 0 <= y < 1:
            mo = int(y * 12); age = "recém-nascido" if mo < 1 else f"{mo} {'mês' if mo == 1 else 'meses'}"
    cor = a.Skin_Color.lower() if a.Skin_Color and "Sem Inf" not in a.Skin_Color else None
    w = pd.to_numeric(a.Weight, errors="coerce"); w = w if pd.notna(w) and 30 <= w <= 250 else None
    h = pd.to_numeric(a.Height, errors="coerce")
    if pd.notna(h) and h < 3: h *= 100
    h = h if pd.notna(h) and 120 <= h <= 220 else None
    los = (a.Discharge_Date.normalize() - a.Admission_Date.normalize()).days if pd.notna(a.Discharge_Date) and pd.notna(a.Admission_Date) else None
    return sexo, age, cor, w, h, (los if los is not None and los >= 0 else None), discharge(a.Discharge_Motive)

def dlabel(d):
    d = int(d)
    return f"D{d}" if d >= 1 else "pré-admissão"

def exam_lines(g, style):
    out = []
    by = {c: s for c, s in g[g.canon != "Cultura"].groupby("canon", sort=False)}
    used = set()
    for panel, names in PANELS:
        names = names or sorted(set(by) - used)
        segs = []
        for n in names:
            if n not in by: continue
            used.add(n); s = by[n]; v = s.Value.to_numpy(); d = s.day.to_numpy()
            own = s.Unit.dropna().astype(str)
            unit = (UNIT_FIX.get(n) or (own.mode().iat[0] if len(own) else unit_mode.get(n, "")) or "").strip(); lab = ABBR.get(n, n) if style == "caps" else n
            if len(v) == 1:
                txt = f"{lab} {fmt_num(v[0])}" + (f" {unit}" if unit else "") + f" ({dlabel(d[0])})"
            else:
                txt = f"{lab} {fmt_num(v[0])} ({dlabel(d[0])}) → {fmt_num(v[-1])} ({dlabel(d[-1])})"
                if len(v) > 2: txt += f", mín {fmt_num(v.min())} / máx {fmt_num(v.max())}"
                txt += (f" {unit}" if unit else "") + f" [{len(v)} medidas]"
            segs.append(txt)
        if segs: out.append((panel, segs))
    cult = g[g.canon == "Cultura"]
    if len(cult):
        kinds = sorted(set(cult.Exam_Name.astype(str).str.extract(r"^(\w+)")[0]))
        out.append(("Culturas", [f"{k.lower()} colhida ({', '.join(sorted({dlabel(x) for x in cult[cult.Exam_Name.astype(str).str.startswith(k)].day}, key=lambda z: (len(z), z)))})" for k in kinds]))
    return out

def drug_line(r, style):
    dose = fmt_num(r.dose) if pd.notna(r.dose) else "?"
    per = dlabel(r.d0) if r.d0 == r.d1 else f"{dlabel(r.d0)}–{dlabel(r.d1)}"
    parts = [r.drug if style == "caps" else r.drug.capitalize(), f"dose {dose}"]
    if r.route: parts.append(r.route)
    if r.freq: parts.append(r.freq)
    s = ", ".join(parts) + f" ({per})"
    if r.susp: s += "; suspenso"
    if r.note: s += f"; {r.note[:200].rstrip(' .;,')}"
    return s.upper() if style == "caps" else s

# ---------------------------------------------------------------- composição da nota (3 estilos para diversidade)
def build(key, a):
    sexo, age, cor, w, h, los, desf = demo(a)
    p = pagg.loc[key] if key in pagg.index else None
    setores = [lbl for c, lbl in FLAGS.items() if p is not None and p[c]]
    eg = exam_groups.get(key); ig = item_groups.get(key); vg = iv_groups.get(key)
    if eg is None and ig is None: return None
    style = rng.choice(["prosa", "caps", "estruturado"])
    exl = exam_lines(eg, style) if eg is not None else []
    drugs = [drug_line(r, style) for r in ig.head(args.max_drugs).itertuples()] if ig is not None else []
    extra = (len(ig) - args.max_drugs) if ig is not None and len(ig) > args.max_drugs else 0
    ivs = [(r.drug, r.motive, r.note) for r in vg.head(args.max_interv).itertuples()] if vg is not None else []
    idade = age if age is not None else "idade não informada"
    L = []
    if style == "prosa":
        s = "Paciente" + (f" do sexo {sexo}" if sexo else "") + f", {idade}" + (f", cor {cor}" if cor else "")
        if w: s += f", peso {fmt_num(w)} kg"
        if h: s += f", altura {fmt_num(h)} cm"
        s += "."
        if setores: s += f" Internação com passagem por {', '.join(setores)}."
        if p is not None and p.public: s += " Atendimento pelo SUS."
        if los is not None: s += (" Permanência no mesmo dia da admissão" if los == 0 else f" Permanência de {los} dia{'s' if los != 1 else ''}") + (f", com desfecho de {desf}." if desf else ".")
        elif desf: s += f" Desfecho: {desf}."
        if p is not None and p.allergy: s += " Alergia registrada na prescrição."
        L.append(s)
        if drugs:
            L.append("Medicações prescritas durante a internação: " + "; ".join(drugs) + (f"; e mais {extra} itens." if extra else "."))
        if exl:
            L.append("Exames laboratoriais: " + " ".join(f"{pn}: " + "; ".join(sg) + "." for pn, sg in exl))
        for d, m, n in ivs:
            L.append(f"Intervenção farmacêutica em {d.capitalize()}" + (f" (motivo: {m})" if m else "") + (f": {n}" if n else "."))
    elif style == "caps":
        hdr = " | ".join(x for x in [f"# {(sexo or 'SEXO N/I').upper()}", idade.upper(), (cor or "").upper()] if x)
        L.append(hdr)
        if setores: L.append("# SETOR: " + " / ".join(setores).upper())
        if p is not None and p.public: L.append("# SUS")
        if w or h: L.append("# " + " ".join(x for x in [f"PESO {fmt_num(w)} KG" if w else "", f"ALT {fmt_num(h)} CM" if h else ""] if x))
        if p is not None and p.allergy: L.append("# ALERGIA REGISTRADA")
        if drugs:
            L.append("# PRESCRIÇÃO:"); L += [f"- {d}" for d in drugs]
            if extra: L.append(f"- (+{extra} ITENS)")
        if exl:
            L.append("# LABORATORIAL:")
            for pn, sg in exl: L.append(f"{pn.upper()}: " + " | ".join(sg))
        for d, m, n in ivs: L.append(f"# INTERV FARMÁCIA ({(m or 'S/ MOTIVO').upper()}) {d}: {n.upper()}")
        if los is not None or desf:
            L.append("# " + " - ".join(x for x in [("PERMANÊNCIA NO MESMO DIA" if los == 0 else f"PERMANÊNCIA {los} DIA{'S' if los != 1 else ''}") if los is not None else "", (desf or "").upper()] if x))
    else:
        L.append("Identificação: " + ", ".join(x for x in [f"sexo {sexo}" if sexo else "", idade, f"cor {cor}" if cor else "",
                                                           f"{fmt_num(w)} kg" if w else "", f"{fmt_num(h)} cm" if h else ""] if x) + ".")
        info = []
        if setores: info.append("setores: " + ", ".join(setores))
        if p is not None: info.append(f"{int(p.n_presc)} prescriç{'ão' if int(p.n_presc) == 1 else 'ões'}" + (f", {int(p.n_assess)} avaliada{'' if int(p.n_assess) == 1 else 's'} pela farmácia" if p.n_assess else ""))
        if p is not None and p.public: info.append("SUS")
        if info: L.append("Internação: " + "; ".join(info) + ".")
        if p is not None and p.allergy: L.append("Alergias: registrada na prescrição.")
        if drugs:
            L.append("Medicações:"); L += [f"  {i + 1}. {d}" for i, d in enumerate(drugs)]
            if extra: L.append(f"  (+ {extra} itens)")
        if exl:
            L.append("Exames:"); L += [f"  {pn}: " + "; ".join(sg) for pn, sg in exl]
        if ivs:
            L.append("Intervenções farmacêuticas:"); L += [f"  - {d.capitalize()}" + (f" [{m}]" if m else "") + (f": {n}" if n else "") for d, m, n in ivs]
        if los is not None or desf:
            L.append("Desfecho: " + ", ".join(x for x in [desf or "", ("no mesmo dia da admissão" if los == 0 else f"após {los} dia{'s' if los != 1 else ''} de internação") if los is not None else ""] if x) + ".")
    stats[f"estilo_{style}"] += 1
    return "\n".join(L), style

n_out = 0
with open(args.out, "w", encoding="utf-8") as fo:
    for key, a in adm.iterrows():
        r = build(key, a)
        if r is None: stats["admissoes_sem_exame_nem_prescricao"] += 1; continue
        text, style = r
        text = RE_CTRL.sub("", text)
        fo.write(json.dumps({"text": text, "source": "brateca", "id": key, "patient": f"{a.Hospital_ID}:{a.Patient_ID}",
                             "style": style, "has_items": key in item_groups, "has_exams": key in exam_groups},
                            ensure_ascii=False) + "\n")
        n_out += 1
stats["notas_geradas"] = n_out
stats["admissoes_com_itens"] = len(item_groups); stats["admissoes_com_exames"] = len(exam_groups)
print(json.dumps(stats, ensure_ascii=False, indent=1, default=int))
