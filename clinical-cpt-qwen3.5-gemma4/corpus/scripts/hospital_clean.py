"""Hospital (Parquet) -> corpus de CPT limpo, de-identificado e deduplicado (JSONL).

Uso: python -I hospital_clean.py <hospital_raw.parquet> <nomes.csv.gz> <sql_dump> <out_dir> [--workers 6]

Etapas:
  1. Varredura: nomes de profissionais (assinaturas), estatística de caixa de tokens, frequência de linhas.
  2. Limpeza por documento (paralela): monta texto + cabeçalho, de-identifica, remove assinaturas/linhas
     repetidas internas, filtros de qualidade.
  3. Dedup exata (normalizada) + quase-dup MinHash-LSH (J>=0,8), mantendo o documento mais longo do cluster.
  4. Split treino/val por paciente (rup).
"""
import sys, os, re, json, gzip, csv, hashlib, argparse, collections, datetime as dt
from array import array
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from surrogates import Surrogates, BAIRROS_CTBA, CITIES, SURNAMES

ap = argparse.ArgumentParser()
ap.add_argument("parquet"); ap.add_argument("nomes"); ap.add_argument("sql"); ap.add_argument("out")
ap.add_argument("--dic", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pt_BR.dic"))
ap.add_argument("--workers", type=int, default=6); ap.add_argument("--val-pct", type=float, default=2.0)
ap.add_argument("--no-header", action="store_true"); ap.add_argument("--sample", type=int, default=0)
ap.add_argument("--rg-sample", type=int, default=0, help="processa só N row groups sorteados (teste rápido)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

TEXT = [("queixaprincipal", "QP"), ("historiadoenca", None), ("historiapassada", "HPP"), ("historiafamiliar", "HF"),
        ("examefisico", "EF"), ("hipotesediagnosticoprincipal", "HD"), ("planoinicial", "Plano")]
META = ["rup", "sexo", "datanascimento", "datacadastro", "cid", "especialidade", "motivoatendimento", "ocorrencia"]
WORD = re.compile(r"[A-Za-zÀ-ÿ]+")
_STRIP = str.maketrans("ÁÂÃÀÄÉÊÈËÍÎÌÏÓÔÕÒÖÚÛÙÜÇÑáâãàäéêèëíîìïóôõòöúûùüçñ", "AAAAAEEEEIIIIOOOOOUUUUCNaaaaaeeeeiiiiooooouuuucn")
def KEY(t): return t.translate(_STRIP).upper()  # chave sem acento: a lista do IBGE não tem acentos (ANTONIA, CONCEICAO)

# ---------------------------------------------------------------- especialidades (tabela do dump)
ESPEC = {}
with open(args.sql, encoding="utf-8") as f:
    for line in f:
        if line.startswith("INSERT INTO `especialidades`"):
            ESPEC = {k: v for k, v in re.findall(r"\((\d+),'([^']*)'\)", line)}; break

# ---------------------------------------------------------------- 1. varredura
def iter_rows(cols):
    for b in pq.ParquetFile(args.parquet).iter_batches(batch_size=50_000, columns=cols):
        d = b.to_pydict(); n = len(d[cols[0]])
        for i in range(n): yield {c: d[c][i] for c in cols}

print("[1] varredura", flush=True)
prof_tokens = collections.Counter(); tok_freq = collections.Counter()
case_lower = collections.Counter(); case_cap = collections.Counter()
for r in iter_rows([c for c, _ in TEXT] + ["observacoes"]):
    o = r["observacoes"]
    if o:
        for m in re.finditer(r"realizado por:\s*([^(\n]+)\(", o, re.I):
            for t in WORD.findall(m.group(1)):
                if len(t) >= 3: prof_tokens[KEY(t)] += 1
    for c, _ in TEXT:
        if r[c]:
            for t in WORD.findall(r[c]):
                if len(t) >= 3: tok_freq[KEY(t)] += 1
    h = r["historiadoenca"]
    if h and not h.isupper():  # caixa só é informativa em textos com minúsculas
        toks = WORD.findall(h)
        for j, t in enumerate(toks):
            if len(t) < 3: continue
            if t.islower(): case_lower[KEY(t)] += 1
            elif t[0].isupper() and t[1:].islower() and j > 0: case_cap[KEY(t)] += 1

# dicionário pt_BR (hunspell): só entradas em minúscula = palavras comuns
with open(args.dic, encoding="utf-8", errors="ignore") as f:
    DICT = {l.split("/")[0].strip() for l in f if l[:1].islower()}
name_freq = {}
with gzip.open(args.nomes, "rt", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if len(row["first_name"]) >= 3: name_freq[row["first_name"]] = int(row["frequency_total"] or 0)
FIRST_ALL = {n for n, c in name_freq.items() if c >= 200}

def is_common_word(u):
    # nomes também aparecem em minúscula em notas informais, por isso a caixa só decide quando é quase unânime
    k = KEY(u); lo, ca = case_lower[k], case_cap[k]
    in_dict = u.lower() in DICT and name_freq.get(k, 0) < 20000  # dicionário com acento exato: "graça" é comum, "GRACA" (IBGE) não
    return in_dict or (lo >= 50 and lo >= 0.9 * (lo + ca))

first_names = set(FIRST_ALL)
SUR = Surrogates(args.nomes)
NAME_STOP = {"PACIENTE", "PCTE", "SRA", "SENHORA", "SENHOR", "DONA", "FEMININO", "MASCULINO", "MULHER", "HOMEM", "IDOSA", "IDOSO",
             "CRIANCA", "CRIANÇA", "MENINO", "MENINA", "GESTANTE", "ADOLESCENTE", "LACTENTE", "PRIMIGESTA", "SECUNDIGESTA",
             "MULTIGESTA", "PRIMEIRA", "FEMININA", "MASCULINA", "PACIENTES", "PCT", "PAC", "SR", "SEXO", "RN", "BEBE", "BEBÊ", "CONSULTA", "RETORNO", "ANOS", "MESES", "DIAS", "IDADE", "SEXO", "NATURAL", "CASADA",
             "CASADO", "SOLTEIRA", "SOLTEIRO", "VIUVA", "VIÚVA", "VIUVO", "VIÚVO", "PROCEDENTE", "ENCAMINHADA", "ENCAMINHADO"}
# nomes do IBGE que no corpus são sobretudo palavra comum ("nao", "alta", "filha", "julho"): maioria em minúscula, muito
# frequentes e no dicionário (sem acento). Só a frequência não basta: Camila, Jorge e Douglas também aparecem em minúscula.
DICT_K = {KEY(w) for w in DICT}
WORD_NAMES = {k for k in FIRST_ALL if case_lower[k] >= 300 and case_lower[k] >= 0.5 * (case_lower[k] + case_cap[k]) and k in DICT_K}
WORD_NAMES |= {"NAO", "SIM", "DOS", "ALTA", "FILHA", "FILHO", "IRMA", "JULHO", "JUNHO", "BRANCA", "BENIGNA", "BENIGNO", "LISA",
               "CLARA", "SOCORRO", "DOMINGO", "PEDRA", "SEVERO", "MAXIMO", "AURA", "LUZ", "IRA", "IDA", "VITAL", "MAGNA"}
# palavras que nunca são nome, nem na linha "nome, idade" (as demais de WORD_NAMES, como CLARA e LUZ, valem lá)
HARD_WORDS = {"NAO", "SIM", "DOS", "ALTA", "FILHA", "FILHO", "IRMA", "JULHO", "JUNHO", "BRANCA", "DOMINGO", "PEDRA", "SEVERO",
              "MAXIMO", "VITAL", "BENIGNO", "BENIGNA"} | {KEY(x) for x in NAME_STOP}
NAME_STOP = {KEY(x) for x in NAME_STOP} | WORD_NAMES
first_names = {n for n in first_names if not is_common_word(n) and n not in NAME_STOP}
prof_names = {t for t, c in prof_tokens.items() if not is_common_word(t) and t not in NAME_STOP}
NAMES = first_names | prof_names
# tokens frequentes no corpus (>= 150 ocorrências) não são nome de pessoa; nomes raros (fora do IBGE) ficam abaixo disso
FREQ_TOKS = {k for k, c in tok_freq.items() if c >= 150}; del tok_freq
def rare_name(t):
    k = KEY(t)
    return len(k) >= 3 and t.isalpha() and k not in NAME_STOP and k not in FREQ_TOKS and k not in DICT_K and not is_common_word(t.upper())
json.dump({"first_names": len(first_names), "prof_tokens": len(prof_names)}, open(f"{args.out}/_gazetteer_stats.json", "w"))
print(f"    gazetteer: {len(first_names)} primeiros nomes, {len(prof_names)} tokens de profissionais, {len(WORD_NAMES)} nomes-palavra fora", flush=True)

# ---------------------------------------------------------------- 2. limpeza por documento
MON = {m: i + 1 for i, m in enumerate("jan fev mar abr mai jun jul ago set out nov dez".split())}
def parse_date(v, birth=False, ref_year=None):
    if not v: return None
    v = v.strip()
    try:
        m = re.match(r"^([a-z]{3}) (\d{2}), (\d{4})", v)
        if m: return dt.date(int(m.group(3)), MON[m.group(1)], int(m.group(2)))
        m = re.match(r"^(\d{4,5})(?:,\d+)?$", v)
        if m: return dt.date(1899, 12, 30) + dt.timedelta(days=int(m.group(1)))
        m = re.match(r"^(\d{2})/(\d{2})/(\d{4})", v)
        if m: return dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        m = re.match(r"^(\d{2})/(\d{2})/(\d{2})$", v)
        if m:
            yy = int(m.group(3)); y = 2000 + yy
            if birth and ref_year and y > ref_year: y -= 100
            return dt.date(y, int(m.group(2)), int(m.group(1)))
    except (ValueError, KeyError):
        return None
    return None

NM = r"[A-ZÀ-Ý][a-zà-ÿ]+|[A-ZÀ-Ý]{2,}"
RE_TRIG_PROF = re.compile(r"\b(dr|dra|doutor|doutora|prof|profa|professor|professora)\b\.?[ \t]*((?:(?:" + NM + r"|[a-zà-ÿ]{3,})\b[ \t]*){1,3})", re.I)
RE_SIG_LINE = re.compile(r"^\s*(?:R\s?[1-6][A-Za-z]{0,6}|R(?=\s+[A-ZÀ-Ý][A-Za-zÀ-ÿ]+\s*$)|R\+|residente|acad\.?|acadêmic[oa]|academic[oa]|int\.?|intern[oa]|preceptor[a]?|staff|"
                         r"dr\.?|dra\.?|prof\.?|enf\.?|fisio\.?|ft\.?|nutri\.?|psic\.?)\b[\s\w./-]{0,40}$", re.I)
RE_REL = re.compile(r"\b((?i:filh[oa]|espos[oa]|marido|m[ãa]e|pai|irm[ãa]o?|net[oa]|acompanhante|cuidador[a]?|genro|nora|sobrinh[oa]|"
                    r"tia|tio|av[óô]|sra|sr|dona|seu|paciente|pcte|pct|enfermeir[oa]|enf|t[ée]cnic[oa]|fisioterapeuta|nutricionista|"
                    r"psic[óo]log[oa]|residente|colega|plantonista|preceptor[a]?|staff))\.?[ \t]+(?:d[aeo][ \t]+)?((?:" + NM + r")(?:[ \t]+(?:d[aeo]s?[ \t]+)?(?:" + NM + r")){0,3})")
RE_START = re.compile(r"^\W*((?:" + NM + r")(?:[ \t]+(?:(?:d[aeo]s?|e|D[AEO]S?|E)[ \t]+)?(?:" + NM + r")){0,6})[ \t]*[,;-]?[ \t]*\(?(\d{1,3})[ \t]*(?i:anos|a\b|ano\b|a\.)")
RE_START_NOANOS = re.compile(r"^\W*((?:" + NM + r")(?:[ \t]+(?:(?:d[aeo]s?|e|D[AEO]S?|E)[ \t]+)?(?:" + NM + r")){0,6})[ \t]*[,;-][ \t]*(\d{1,3})[ \t]*(?=[,.;)]|$)")
RE_FULLNAME = re.compile(r"\b(" + NM + r")((?:[ \t]+(?:d[aeo]s?[ \t]+)?(?:" + NM + r")){1,4})\b")
# nome em minúscula no início da linha ("fulana de tal, 54 anos"): só com "anos", e o 1º token precisa ser nome do IBGE
RE_START_LOW = re.compile(r"^\W*([a-zà-ÿ]{3,}(?:[ \t]+[a-zà-ÿ]{2,}){0,5})[ \t]*[,;-]?[ \t]*\(?(\d{1,3})[ \t]*(?:anos|ano\b|a\b|a\.)")
RE_SECTION = re.compile(r"^(?:QP|HPP|HF|EF|HD|Plano)[ \t]*:[ \t]*")
RE_REL_LOW = re.compile(r"\b((?i:filh[oa]|espos[oa]|marido|m[ãa]e|pai|irm[ãa]o?|net[oa]|acompanhante|cuidador[a]?|genro|nora|sobrinh[oa]|"
                        r"tia|tio|av[óô]|sra|sr|dona|seu|paciente|pcte|pct))\.?[ \t]+(?:d[aeo][ \t]+)?([a-zà-ÿ]{3,}(?:[ \t]+[a-zà-ÿ]{3,})?)\b")
RE_CONS = re.compile(r"\b((?i:crm|coren|crn|crp|crf|crefito|cro))\b([ \t]*[-:/]?[ \t]*(?:(?i:pr|sc|sp|rs|rj|mg)\b[ \t]*[-:/]?[ \t]*)?"
                     r"(?:(?i:n[º°o])\.?[ \t]*)?)(\d(?:[\d.]*\d)?)")
RE_PHONE = re.compile(r"(?<![\d/.,])(?:\(?\d{2}\)?\s?)?9?\d{4}[-.\s]\d{4}(?![\d/.,])")
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
RE_CPF = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
RE_RG = re.compile(r"(?<![\d.])\d{1,2}\.\d{3}\.\d{3}-?[\dXx](?![\d.])")
RE_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
RE_LONGNUM = re.compile(r"(?<![\d.,])\d{8,}(?![\d.,])")
RE_IDLABEL = re.compile(r"\b(RG|CPF|CNS|SUS|prontu[aá]rio|registro|rup|matr[ií]cula|atendimento|carteirinha)\s*(n[º°o]\.?|:|#)?\s*[\d./-]{5,}", re.I)
RE_IDLABEL_SHORT = re.compile(r"\b(prontu[aá]rio|registro|rup|matr[ií]cula|carteirinha)\s*(n[º°o]\.?|:|#)?\s*\d[\d./-]*", re.I)
RE_FULLDATE = re.compile(r"(?<![\d/])\d{1,2}[/.-]\d{1,2}[/.-](?:19|20)?\d{2}(?![\d/])")
RE_ADDR = re.compile(r"\b(rua|r\.|avenida|av\.|travessa|tv\.|alameda|rodovia|estrada)[ \t]+([^\n;]{3,80})", re.I)
RE_PLACE = re.compile(r"\b(natural de|reside em|residente em|mora em|morador[a]? d[eoa]|procedente de|proveniente de)[ \t]+([^\n;.]{2,80})", re.I)
RE_LOCAL_ABBR = re.compile(r"\b(CTBA|CWB|SJP|RMC|Ctba|Cwb)\b")
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_PHONECTX = re.compile(r"(tel|fone|cel|contato|whats|zap|recado|ligar|n[úu]mero|ramal|fixo)", re.I)
# medidas clínicas escritas como números longos/agrupados: nunca são documento ("perfil glicêmico 120130110", "diurese 1500 1200")
CLIN_MEASURE = {"GLICEMICO", "GLICEMICA", "GLICEMIA", "GLICEMIAS", "HGT", "HGTS", "DEXTRO", "DIURESE", "DIURESES", "PA", "FC", "FR",
                "SAT", "SATO", "TEMP", "PESO", "BALANCO", "GLICOSE", "PERFIL", "DX", "GJ", "INSULINA", "UI", "ML", "MG", "ALVO"}
CONNECT = {"da", "de", "do", "das", "dos", "e", "d'"}
RE_AUDIT_NOME_IDADE = re.compile(r"(?m)^\W*(?!\[NOME)[A-ZÀ-Ý][a-zà-ÿ]+ (?:d[aeo]s? )?[A-ZÀ-Ý][a-zà-ÿ]+(?: [A-ZÀ-Ý][a-zà-ÿ]+)*,? \d{1,3} ?anos")
RE_AUDIT_DR = re.compile(r"\b(?:Dr|Dra|DR|DRA)\.?\s+(?!\[NOME)[A-ZÀ-Ý][a-zà-ÿ]{2,}")
def _noacc(x): return x.lower().translate(str.maketrans("áâãàéêíóôõúüç", "aaaaeeiooouuc"))
_PLACES = sorted({_noacc(x) for x in BAIRROS_CTBA + CITIES[:12] + ["Guabirutuba", "CIC", "Sitio Cercado", "Ctba", "Cwb", "SJP",
                  "RMC", "Faz Rio Grande", "Faz. Rio Grande", "Alm Tamandare", "Alm. Tamandaré"]}, key=len, reverse=True)
RE_PLACE_GAZ = re.compile(r"(?<![\w])(" + "|".join(re.escape(x).replace(r"\ ", r"\s+") for x in _PLACES) + r")(?![\w])")
_BAIRRO_SET = {_noacc(x) for x in BAIRROS_CTBA + ["Guabirutuba", "CIC", "Sitio Cercado"]}
RE_BAIRRO = re.compile(r"\b(bairro)\s*:?\s+([A-Za-zÀ-ÿ][\w À-ÿ]{2,30}?)(?=[,.;\n)]|$)", re.I)
def mask_places_line(line):
    """Na linha de identificação: bairros de Curitiba e cidades da RMC -> [BAIRRO]/[LOCAL] (comparação sem acento/caixa)."""
    na = _noacc(line); out = []; last = 0
    for m in RE_PLACE_GAZ.finditer(na):
        out.append(line[last:m.start()])
        out.append("[BAIRRO]" if m.group(1) in _BAIRRO_SET else "[LOCAL]")
        last = m.end()
    return "".join(out) + line[last:]

RE_CID_ADMIN = re.compile(r"^(?:OUTR[OA]S?\s+)?(EXAME|CONTATO|OBSERVACAO|SEGUIMENTO|PESSOA|SERVICOS|ATENCAO|CONSULTA|CUIDADO MEDICO NAO ESPECIFICADO|PROCEDIMENTO NAO REALIZADO)")
RE_SIGN_FIELD = re.compile(r"Atendimento realizado por:?.*", re.I)

def is_name_tok(t, strict=False):
    u = KEY(t)
    if u in NAME_STOP or len(u) < 3: return False
    return u in (first_names if strict else NAMES)

def mask_seq(seq, require_first=True):
    toks = seq.split()
    if not toks: return seq, False
    if require_first and not is_name_tok(toks[0]): return seq, False
    return "[NOME]", True

NAME_WORD_OK = {"CLARA", "LUZ", "SOCORRO", "ROSA", "GLORIA", "GRACA", "VITORIA", "AURORA", "IRIS", "LIA", "FLOR", "ESTRELA",
                "ROSARIO", "PAZ", "CRUZ", "NEVES", "AMPARO", "CONCEICAO", "LOURDES", "PIEDADE", "LUA", "MARINA", "IDA", "AURA", "LISA"}
def id_name(k):
    """Na linha "nome, idade": nome do IBGE que também é palavra só vale se estiver em NAME_WORD_OK (Clara, Luz...);
    palavras do dicionário frequentes no corpus (DOR, ALTA, DIREITO) nunca viram nome."""
    if k not in FIRST_ALL or k in HARD_WORDS: return False
    return k in NAME_WORD_OK or not (k in DICT_K and k in FREQ_TOKS)

def name_run(toks, strong=False):
    """Tokens iniciais que formam um nome: o 1º precisa estar no gazetteer; para no 1º token comum."""
    run = []
    for t in toks:
        lo, u = t.lower(), KEY(t)
        if lo in CONNECT:
            if not run: break
            run.append(t); continue
        if not run:
            if u in first_names or (strong and id_name(u)): run.append(t); continue
            break
        if is_name_tok(t) or (len(u) >= 3 and u not in NAME_STOP and not is_common_word(u)): run.append(t); continue
        break
    while run and run[-1].lower() in CONNECT: run.pop()
    return run

def name_prefix(toks):
    """Prefixo de toks com cara de nome (gazetteer, nome raro ou palavra não comum); para na 1ª palavra comum ("COM", "DOR")."""
    run = []
    for t in toks:
        if t.lower() in CONNECT:
            if not run: break
            run.append(t); continue
        if is_name_tok(t) or KEY(t) in SURNAME_K or (len(t) >= 3 and KEY(t) not in NAME_STOP and not is_common_word(t.upper()) and not wordish(t) and not dict_word(t)):
            run.append(t); continue
        break
    while run and run[-1].lower() in CONNECT: run.pop()
    return run

SURNAME_K = {KEY(x) for x in SURNAMES}  # sobrenomes comuns (Campos, Pires) também são palavras: contam como nome

def clinical_word(t):
    """Palavra do dicionário usada como palavra no corpus (HA, DOR, TOTAL, TEMPORAL): nunca entra numa máscara de nome.
    Sobrenomes comuns (SURNAMES) e nomes do gazetteer ficam de fora, mesmo sendo palavras (Campos, Rosa)."""
    k = KEY(t)
    # palavras de 1-2 letras (há, em, no, pó) não entram na estatística de caixa (só >= 3 letras): basta estar no dicionário
    return k in DICT_K and k not in first_names and k not in SURNAME_K and k not in NAME_WORD_OK and (len(k) <= 2 or wordish(t))

def name_like(t):
    """Token que pode ser parte de nome de pessoa (para a máscara e para a troca das reocorrências)."""
    k = KEY(t)
    return len(k) >= 3 and k not in NAME_STOP and (k in first_names or k in SURNAME_K or k in NAMES or rare_name(t)
                                                    or (k not in DICT_K and not wordish(t)))

def dict_word(t):
    """Palavra do dicionário pt_BR (com ou sem acento) que não é nome conhecido: conteúdo, nunca entra numa máscara."""
    k = KEY(t)
    return k in DICT_K and k not in first_names and k not in SURNAME_K and k not in NAMES and k not in NAME_WORD_OK

SIG_TRIG = {"R", "DR", "DRA", "PROF", "PROFA", "ENF", "FISIO", "FT", "NUTRI", "PSIC", "ACAD", "ACADEMICO", "ACADEMICA", "INT",
            "INTERNO", "INTERNA", "RESIDENTE", "PRECEPTOR", "PRECEPTORA", "STAFF"}
def signature_line(s):
    """Linha curta que casou RE_SIG_LINE só sai se tiver nome (ou só o gatilho). "Fisio domiciliar", "Interna para
    pulsoterapia", "Cx geral" são conduta clínica e ficam."""
    rest = [t for t in WORD.findall(s) if KEY(t) not in SIG_TRIG and not re.fullmatch(r"R\d\w*", t, re.I)]  # sem os gatilhos
    if any(len(t) >= 3 and name_like(t) and not dict_word(t) for t in rest): return True
    return not any(dict_word(t) for t in rest)

def wordish(t):
    """Aparece em minúscula em >= 30% das vezes no corpus (OBESIDADE, REFERE): palavra, não sobrenome (MACHADO, BUENO)."""
    k = KEY(t); lo, ca = case_lower[k], case_cap[k]
    return lo >= 50 and lo >= 0.3 * (lo + ca)

_PLACE_TOKS = {_noacc(t) for x in BAIRROS_CTBA + CITIES for t in x.split() if t.lower() not in CONNECT}
def _upper_seg(s):
    a = [c for c in s if c.isalpha()]
    return len(a) >= 3 and sum(c.isupper() for c in a) / len(a) > 0.7

def _placeish(core, up):
    if _noacc(core) in _PLACE_TOKS: return True
    if KEY(core) in NAME_STOP or KEY(core) in DICT_K: return False  # palavra do dicionário, com ou sem acento ("HA" = "há"), não é lugar
    return (not up and core[0].isupper()) or not is_common_word(core.upper())

def place_cut(seg):
    """Quantos caracteres do início de seg formam o nome do lugar (0 = não parece lugar). O resto da frase fica."""
    up = _upper_seg(seg); end = 0; n = 0
    for w in re.finditer(r"\S+", seg):
        t = w.group(0); core = t.strip(",:()")
        if not core or any(ch.isdigit() for ch in core): break
        if core.lower() in CONNECT or core in ("-", "/"):
            if n == 0: break
            continue
        if not _placeish(core, up): break
        n += 1; end = w.start() + len(t.rstrip(",:)"))
        if t.endswith(",") or n >= 5: break
    return end

RE_COMPL = re.compile(r"(?i)(ap|apto|apartamento|casa|bloco|bl|sala|cj|conj|fundos)\.?,?$")
def addr_cut(seg):
    """Nome da via + número (+ complemento curto). 0 = não parece endereço (ex.: "av. cardiológica")."""
    toks = list(re.finditer(r"\S+", seg))
    if not toks: return 0
    up = _upper_seg(seg); named = False
    for j, w in enumerate(toks[:10]):
        t = w.group(0); core = t.strip(",.:")
        if any(ch.isdigit() for ch in core):
            prev = toks[j - 1].group(0) if j else ""
            if not named or not (prev.endswith(",") or prev.lower().strip(".,") in ("n", "nº", "no", "n°", "numero", "número")
                                 or _placeish(prev.strip(",.:"), up)):
                break
            end = w.end()
            if j + 2 < len(toks) and RE_COMPL.match(toks[j + 1].group(0)): end = toks[j + 2].end()
            return end
        if not core or core.lower() in CONNECT: continue
        if _placeish(core, up): named = True
        elif not named: return 0
    end = 0  # sem número: só o nome da via
    for w in toks[:6]:
        t = w.group(0); core = t.strip(",.:")
        if not core or core.lower() in CONNECT: continue
        if not _placeish(core, up): break
        end = w.start() + len(t.rstrip(",.:"))
        if t.endswith(","): break
    return end

def deid(text, st):
    # profissionais: "Dr. Fulano", "dra cicrana"
    def prof(m):
        toks = m.group(2).split(); keep = []; masked = 0
        # "prof. temporal", "dr total": palavra do DICIONÁRIO depois do gatilho fica; nome de médico em minúscula ("dr fulano")
        # parece "comum" pela estatística de caixa, mas não está no dicionário, então continua sendo mascarado
        if not toks: return m.group(0)
        k0 = KEY(toks[0])  # o dicionário também tem nomes em minúscula ("maria"): nome do IBGE/assinaturas tem prioridade
        if k0 not in FIRST_ALL and k0 not in prof_names and (clinical_word(toks[0]) or dict_word(toks[0])):
            return m.group(0)
        for i, t in enumerate(toks):
            if i == 0 or (is_name_tok(t) or (t[0].isupper() and KEY(t) not in NAME_STOP and not is_common_word(t.upper()) and not clinical_word(t) and not dict_word(t))):
                masked += 1
            else:
                keep = toks[i:]; break
        st["nome_profissional"] += 1
        return f"{m.group(1)} [NOME_PROF]" + ((" " + " ".join(keep)) if keep else "") + (" " if m.group(2)[-1:] in " \t" else "")
    text = RE_TRIG_PROF.sub(prof, text)
    # parentes/contatos/paciente + nome
    def rel(m):
        seq = m.group(2); toks = seq.split()
        new, ok = mask_seq(seq)
        if not ok and toks and rare_name(toks[0]): ok = True  # nome raro, fora do IBGE
        if not ok: return m.group(0)
        run = name_prefix(toks) or (toks[:1] if name_like(toks[0]) and not dict_word(toks[0]) else [])
        if not run: return m.group(0)  # "paciente hemiparético": palavra do dicionário fica
        rest = " ".join(toks[len(run):])  # "PACIENTE MARIA COM DOR": só MARIA
        st["nome_contexto"] += 1
        return m.group(0)[:m.start(2) - m.start(0)] + "[NOME_REL]" + (" " + rest if rest else "")
    text = RE_REL.sub(rel, text)
    # o mesmo com o nome em minúscula ("filha maria", "dona cida")
    def rel_low(m):
        toks = m.group(2).split(); run = name_run(toks)
        if not run: return m.group(0)
        st["nome_contexto_minusculo"] += 1; rest = " ".join(toks[len(run):])
        return m.group(0)[:m.start(2) - m.start(0)] + "[NOME_REL]" + (" " + rest if rest else "")
    text = RE_REL_LOW.sub(rel_low, text)
    # sequências Nome Sobrenome com primeiro nome no gazetteer + sobrenome capitalizado
    def full(m):
        if any(clinical_word(t) or dict_word(t) for t in m.group(2).split()): return m.group(0)
        if is_name_tok(m.group(1), strict=True) and any(is_name_tok(t) or (t[0].isupper() and not is_common_word(t.upper())) for t in m.group(2).split() if len(t) > 2):
            if m.group(0).isupper() and not all(is_name_tok(t) for t in m.group(0).split() if len(t) > 3):
                return m.group(0)  # em CAIXA ALTA só mascara se todos os tokens forem nomes conhecidos
            st["nome_completo"] += 1; return "[NOME_FULL]"
        return m.group(0)
    text = RE_FULLNAME.sub(full, text)
    text, n = RE_URL.subn("", text); st["url"] += n
    text, n = RE_CONS.subn(lambda m: m.group(1) + m.group(2) + "[CONSELHO]", text); st["numero_conselho"] += n
    def numsub(tag, k, phone=False):
        def f(m):
            before = m.string[max(0, m.start() - 30):m.start()]
            pw = re.search(r"([A-Za-zÀ-ÿ]+)\W*$", before)
            if pw and KEY(pw.group(1)) in CLIN_MEASURE and not RE_PHONECTX.search(before): return m.group(0)  # "glicêmico 120130"
            if phone and not RE_PHONECTX.search(before) and not re.search(r"[-()]", m.group(0)): return m.group(0)  # "diurese 1500 1200"
            st[k] += 1; return tag
        return f
    for rx, tag, k in [(RE_EMAIL, "[EMAIL]", "email"), (RE_IDLABEL, "[ID]", "id_rotulado")]:
        text, n = rx.subn(tag, text); st[k] += n
    text = RE_CPF.sub(numsub("[CPF]", "cpf"), text); text = RE_RG.sub(numsub("[ID]", "rg"), text)
    text = RE_PHONE.sub(numsub("[TELEFONE]", "telefone", phone=True), text); text = RE_LONGNUM.sub(numsub("[ID]", "numero_longo"), text)
    text, n = RE_IDLABEL_SHORT.subn(lambda m: m.group(0)[:m.end(2) - m.start(0) if m.group(2) else len(m.group(1))] + " [ID]", text)
    st["id_rotulado_curto"] += n
    # endereço e local: mascara só o nome (e o número), o resto da frase fica no lugar
    def addr(m):
        seg = m.group(2); k = addr_cut(seg)
        if not k or any(dict_word(w) and _noacc(w) not in _PLACE_TOKS for w in WORD.findall(seg[:k])): return m.group(0)
        st["endereco"] += 1; return "[ENDEREÇO]" + seg[k:]
    text = RE_ADDR.sub(addr, text)
    def place(m):
        # o resto da frase passa de novo pela regex: "natural de X, procedente de Y" tem dois lugares
        seg = m.group(2); k = place_cut(seg)
        if not k: return m.group(0)[:m.start(2) - m.start(0)] + RE_PLACE.sub(place, seg)
        st["local"] += 1; return f"{m.group(1)} [LOCAL]" + RE_PLACE.sub(place, seg[k:])
    text = RE_PLACE.sub(place, text)
    def bairro(m):
        w = m.group(2).split()
        if not w or not _placeish(w[0].strip(",."), _upper_seg(m.group(2))): return m.group(0)
        if any(dict_word(x) and _noacc(x) not in _PLACE_TOKS for x in WORD.findall(m.group(2))): return m.group(0)
        st["bairro"] += 1; return m.group(1) + " [BAIRRO]"
    text = RE_BAIRRO.sub(bairro, text)
    return text

def normalize_ws(t):
    t = RE_CTRL.sub("", t.replace("\r", "\n").replace("\t", "    "))
    t = re.sub(r"[  ]{2,}", " ", t)
    t = "\n".join(l.rstrip() for l in t.split("\n"))
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def clean_doc(r):
    st = collections.Counter()
    parts = []
    for c, lab in TEXT:
        v = r[c]
        if v and v.strip():
            v = normalize_ws(v)
            parts.append(f"{lab}: {v}" if lab and len([1 for cc, _ in TEXT if r[cc] and r[cc].strip()]) > 1 else v)
    if not parts: st["descartado_vazio"] += 1; return None, st
    text = "\n".join(parts)
    text = RE_SIGN_FIELD.sub("", text)
    # nome do paciente no início da linha ("FULANA DA SILVA, 41 ANOS", "fulana, 41 anos"). Nas 4 primeiras linhas (linha de
    # identificação) a regra é a original; nas demais só com "anos" e com todos os tokens com cara de nome.
    lines = text.split("\n"); doc_names = set()
    seen_nonempty = 0
    for i, l in enumerate(lines):
        if not l.strip(): continue
        seen_nonempty += 1; early = seen_nonempty <= 4
        sm = RE_SECTION.match(l); pre = sm.end() if sm else 0; s = l[pre:]  # "QP: Fulana, 41 anos"
        m = RE_START.match(s); weak = False
        if not m and early:
            m = RE_START_NOANOS.match(s); weak = True
        done = False
        if m:
            orig = m.group(1).split(); k = 0
            while k < len(orig) and KEY(orig[k]) in NAME_STOP: k += 1
            toks = orig[k:]
            cand = [t for t in toks if t.lower() not in ("da", "de", "do", "das", "dos", "e")]
            common = [(is_common_word(t.upper()) or (wordish(t) and KEY(t) not in first_names and KEY(t) not in SURNAME_K))
                      and not (early and id_name(KEY(t))) for t in cand]
            has_first = any(KEY(t) in FIRST_ALL for t in cand)
            title = all(t[0].isupper() and (t[1:].islower() or t.isupper()) for t in cand)
            strict = has_first and not any(common)
            rare = bool(cand) and all(rare_name(t) or KEY(t) in first_names for t in cand)
            if (weak or not early) and not strict: pass  # sem "anos" ou fora da identificação: só com nome do IBGE e nada comum
            elif cand and ((has_first and not all(common)) or (len(cand) >= 2 and title and not any(common)) or (early and rare)):
                # na linha "nome, idade" a sequência sai inteira (sobrenomes que também são palavras, como "Campos", não podem
                # ficar), MENOS palavras clínicas nas pontas: "MARIA HA 2 ANOS" -> "[NOME] HA 2 ANOS"
                # palavras do dicionário ficam no lugar ("MARIA COM DOR HA 2 ANOS" -> "[NOME] COM DOR HA 2 ANOS"); só os
                # trechos com cara de nome viram máscara
                seq = orig[k:]; out_t, run, core = [], [], []
                def flush():
                    trail = []  # conectores no fim do trecho ficam fora da máscara ("[NOME] das Dores")
                    while run and run[-1].lower() in CONNECT: trail.insert(0, run.pop())
                    names = [t for t in run if t.lower() not in CONNECT]
                    if names: out_t.append(f"[NOME_PAC{min(len(names), 3)}]"); core.extend(names)
                    else: out_t.extend(run)
                    out_t.extend(trail); run.clear()
                for t in seq:
                    if dict_word(t) or clinical_word(t): flush(); out_t.append(t)
                    elif t.lower() in CONNECT and not run: out_t.append(t)
                    else: run.append(t)
                flush()
                if not core: continue
                doc_names.update(t.upper() for t in core if name_like(t))
                lines[i] = l[:pre + m.start(1)] + " ".join(orig[:k] + out_t) + mask_places_line(s[m.end(1):])
                st["nome_paciente_inicio" if early else "nome_paciente_meio"] += 1; done = True
        if not done and (m := RE_START_LOW.match(s)):
            orig = m.group(1).split(); k = 0
            while k < len(orig) and KEY(orig[k]) in NAME_STOP: k += 1
            run = name_run(orig[k:], strong=early)
            if run and (early or len(run) == len(orig) - k):
                names = [t for t in run if t.lower() not in CONNECT]
                doc_names.update(t.upper() for t in names if name_like(t))
                lines[i] = l[:pre + m.start(1)] + " ".join(orig[:k] + [f"[NOME_PAC{min(len(names), 3)}]"] + orig[k + len(run):]) \
                           + mask_places_line(s[m.end(1):])
                st["nome_paciente_minusculo"] += 1
        if early: lines[i] = RE_LOCAL_ABBR.sub("[LOCAL]", lines[i])
    # linhas de assinatura (R2 FULANO, dr. moura, acad. x)
    out = []
    for l in lines:
        s = l.strip()
        if s and RE_SIG_LINE.match(s) and len(s.split()) <= 5 and not re.search(r"\d{2,}|:", s[3:]) and signature_line(s):
            st["linha_assinatura_removida"] += 1; continue
        out.append(l)
    text = "\n".join(out)
    if doc_names:  # reocorrências do nome do paciente no mesmo documento
        rx = re.compile(r"\b(" + "|".join(map(re.escape, sorted(doc_names, key=len, reverse=True))) + r")\b", re.I)
        text, n = rx.subn("[NOME_PAC1]", text); st["nome_paciente_reocorrencia"] += n
    text = deid(text, st)
    text = re.sub(r"(\[NOME(?:_[A-Z]+\d?)?\])(?:\s+\[NOME(?:_[A-Z]+\d?)?\])+", r"\1", text)
    # linhas repetidas dentro do documento (copiar-e-colar) -> mantém a primeira
    seen = set(); out = []
    for l in text.split("\n"):
        k = re.sub(r"\s+", " ", l.strip().lower())
        if len(k) >= 20 and k in seen: st["linha_repetida_interna"] += 1; continue
        seen.add(k); out.append(l)
    text = normalize_ws("\n".join(out))
    # filtros de qualidade
    words = text.split()
    if len(text) < 40 or len(words) < 8: st["descartado_curto"] += 1; return None, st
    alpha = sum(ch.isalpha() for ch in text) / len(text)
    if alpha < 0.45: st["descartado_pouco_texto"] += 1; return None, st
    if text.count("[NOME") > max(3, len(words) / 15): st["descartado_muitos_nomes"] += 1; return None, st
    # cabeçalho
    hdr = []
    if not args.no_header:
        e = ESPEC.get(r["especialidade"] or "")
        if e and e != "Não informada" and r["especialidade"] != "1": hdr.append(f"Especialidade: {e}")  # id 1 = default (23%)
        if r["motivoatendimento"]: hdr.append(f"Atendimento: {r['motivoatendimento'].strip()}")
        cid = (r["cid"] or "").strip()
        if cid and not RE_CID_ADMIN.match(cid): hdr.append(f"CID: {cid.capitalize()}")
        vis = parse_date(r["datacadastro"]); bd = parse_date(r["datanascimento"], birth=True, ref_year=vis.year if vis else None)
        sexo = {"F": "feminino", "M": "masculino"}.get(r["sexo"])
        demo = []
        if sexo: demo.append(f"sexo {sexo}")
        if vis and bd:
            age = (vis - bd).days / 365.25
            if 1 <= age <= 110: demo.append(f"{int(age)} anos")
            elif 0 <= age < 1: demo.append("menos de 1 ano")
        if demo: hdr.append("Paciente: " + ", ".join(demo))
    st["mantido"] += 1
    full_text = (" | ".join(hdr) + "\n" + text) if hdr else text
    st["datas_deslocadas"] += len(RE_FULLDATE.findall(text))
    # auditoria de vazamento no texto COM rótulos (depois dos substitutos não dá para separar nome real de falso)
    if RE_AUDIT_NOME_IDADE.search(text): st["audit_nome_idade_sem_mascara"] += 1
    if RE_AUDIT_DR.search(text): st["audit_dr_nome_sem_mascara"] += 1
    for l in text.split("\n"):
        m = RE_START_LOW.match(RE_SECTION.sub("", l))
        if m and any(KEY(t) in first_names for t in m.group(1).split()[:3]):
            st["audit_nome_minusculo_idade_sem_mascara"] += 1; break
    if RE_REL_LOW.search(text) and any(name_run(m.group(2).split()) for m in RE_REL_LOW.finditer(text)):
        st["audit_parente_minusculo_sem_mascara"] += 1
    out_text = SUR.apply(full_text, doc_key=r["ocorrencia"], patient_key=r["rup"], sex=r["sexo"])
    # filtros de novo no texto final (os substitutos mudam o tamanho: "[NOME_PAC1]" -> "Ana")
    body_out = out_text.split("\n", 1)[1] if hdr else out_text
    if len(body_out) < 40 or sum(ch.isalpha() for ch in body_out) / max(1, len(body_out)) < 0.45:
        st["mantido"] -= 1; st["descartado_apos_substitutos"] += 1; return None, st
    # dedup exata: contexto + corpo (com rótulos). Quase-dup: MinHash do corpo, mas só entre notas de MESMO contexto
    return {"text": out_text, "body_norm": re.sub(r"\s+", " ", full_text.lower()), "body_only": re.sub(r"\s+", " ", text.lower()),
            "hdr": " | ".join(hdr).lower(), "rup": r["rup"], "id": r["ocorrencia"]}, st

def work(rg):
    pf = pq.ParquetFile(args.parquet)
    t = pf.read_row_group(rg, columns=[c for c, _ in TEXT] + META).to_pydict()
    st = collections.Counter(); res = []
    for i in range(len(t["rup"])):
        doc, s = clean_doc({k: t[k][i] for k in t}); st.update(s)
        if doc: res.append(doc)
    path = f"{args.out}/_part_{rg:05d}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for d in res: f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return path, st

if args.sample:
    import random
    pf = pq.ParquetFile(args.parquet); random.seed(7); shown = 0
    while shown < args.sample:
        t = pf.read_row_group(random.randrange(pf.num_row_groups), columns=[c for c, _ in TEXT] + META + ["observacoes"]).to_pydict()
        i = random.randrange(len(t["rup"])); r = {k: t[k][i] for k in t}
        if not (r["historiadoenca"] or "").strip(): continue
        doc, st = clean_doc(r); shown += 1
        print("=" * 90); print("ANTES:", (r["historiadoenca"] or "")[:700]); print("-" * 40)
        print("DEPOIS:", doc["text"][:800] if doc else "<descartado>", dict(st))
    sys.exit()

print("[2] limpeza paralela", flush=True)
n_rg = pq.ParquetFile(args.parquet).num_row_groups
rgs = sorted(__import__("random").Random(1).sample(range(n_rg), args.rg_sample)) if args.rg_sample else range(n_rg)
stats = collections.Counter(); parts = []
with Pool(args.workers) as pool:
    for k, (p, s) in enumerate(pool.imap(work, rgs, chunksize=4)):
        parts.append(p); stats.update(s)
        if k % 100 == 0: print(f"    {k}/{n_rg} row groups", flush=True)

json.dump(dict(stats), open(f"{args.out}/_stage2_stats.json", "w"), ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- 3. dedup
print("[3] dedup exata + MinHash", flush=True)
def h64(s): return int.from_bytes(hashlib.blake2b(s if isinstance(s, bytes) else s.encode(), digest_size=8).digest(), "little")
NP, BANDS, ROWS = 128, 16, 8
rng = np.random.default_rng(0)
A = rng.integers(1, 2**61 - 1, NP, dtype=np.uint64); Bc = rng.integers(0, 2**61 - 1, NP, dtype=np.uint64)
P61 = np.uint64(2**61 - 1)
seen = set(); keep_ref = []  # (part, line_no, length)
sigs = []; HH = array("Q")  # hash do contexto (cabeçalho) de cada doc
SPL = array("b")  # 1 = paciente da validação
is_val = lambda rup: (h64(str(rup)) % 10000) < args.val_pct * 100
for p in parts:
    with open(p, encoding="utf-8") as f:
        for ln, line in enumerate(f):
            d = json.loads(line); b = d["body_norm"]
            hb = h64(b)
            if hb in seen: stats["dup_exata_removida"] += 1; continue
            seen.add(hb); HH.append(h64(d["hdr"])); SPL.append(1 if is_val(d["rup"]) else 0)
            w = WORD.findall(d["body_only"])
            if len(w) >= 5:
                sh = np.unique(np.fromiter((h64(" ".join(w[j:j + 5])) for j in range(len(w) - 4)), dtype=np.uint64))
            else:
                sh = np.array([hb], dtype=np.uint64)
            sigs.append(((np.outer(sh, A) + Bc) % P61).min(axis=0).astype(np.uint32))
            keep_ref.append((p, ln, len(b)))
del seen
S = np.vstack(sigs); del sigs
HH = np.frombuffer(HH, dtype=np.uint64); SPL = np.frombuffer(SPL, dtype=np.int8).astype(bool)
n = len(S); parent = np.arange(n)
bad_val = np.zeros(n, dtype=bool)  # nota da validação com quase-duplicata no treino (qualquer contexto): sai da validação
def find(x):
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
for bnd in range(BANDS):
    kh = np.array([h64(r.tobytes()) for r in S[:, bnd * ROWS:(bnd + 1) * ROWS]], dtype=np.uint64)
    order = np.argsort(kh, kind="stable"); ks = kh[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); ends = np.r_[starts[1:], len(ks)]
    for s, e in zip(starts, ends):
        if e - s < 2: continue
        mem = order[s:e]
        by_ctx = collections.defaultdict(list)
        for r in mem: by_ctx[HH[r]].append(r)
        for grp in by_ctx.values():
            r0 = grp[0]
            for r in grp[1:]:
                if (S[r0] == S[r]).mean() >= 0.8:
                    a, b = find(r0), find(r)
                    if a != b: parent[b] = a
        vm = SPL[mem]
        if vm.any() and not vm.all():
            tr = S[mem[~vm]]
            for r in mem[vm]:
                if not bad_val[r] and ((tr == S[r]).mean(axis=1) >= 0.8).any(): bad_val[r] = True
best = {}
for i in range(n):
    root = find(i)
    if root not in best or keep_ref[i][2] > keep_ref[best[root]][2]: best[root] = i
keep = set(best.values())
stats["quase_dup_removida"] = n - len(keep)
by_part = collections.defaultdict(dict)
for i in keep: by_part[keep_ref[i][0]][keep_ref[i][1]] = i

# ---------------------------------------------------------------- 4. split por paciente e escrita
print("[4] escrita", flush=True)
ftr = open(f"{args.out}/hospital_train.jsonl", "w", encoding="utf-8"); fva = open(f"{args.out}/hospital_val.jsonl", "w", encoding="utf-8")
chars = collections.Counter(); seen_id = collections.Counter()
for p in parts:
    lines_keep = by_part.get(p, {})
    with open(p, encoding="utf-8") as f:
        for ln, line in enumerate(f):
            if ln not in lines_keep: continue
            d = json.loads(line)
            split = "val" if is_val(d["rup"]) else "train"
            if split == "val" and bad_val[lines_keep[ln]]: stats["val_quase_dup_do_treino_removida"] += 1; continue
            # "ocorrencia" se repete na origem (mesmo atendimento, notas diferentes): id único = ocorrencia-k
            seen_id[d["id"]] += 1; k = seen_id[d["id"]]
            rec = {"text": d["text"], "source": "hospital", "id": d["id"] if k == 1 else f"{d['id']}-{k}", "patient": f"hospital:{d['rup']}"}
            (fva if split == "val" else ftr).write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats[f"docs_{split}"] += 1; chars[split] += len(d["text"])
    os.remove(p)
ftr.close(); fva.close()
stats["chars_train"] = chars["train"]; stats["chars_val"] = chars["val"]
json.dump(dict(stats), open(f"{args.out}/hospital_stats.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(dict(stats), ensure_ascii=False, indent=1))
