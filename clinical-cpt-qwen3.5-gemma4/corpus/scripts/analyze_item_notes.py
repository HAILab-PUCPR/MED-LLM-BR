"""Estrutura das notas de item de prescrição (BRATECA): segmenta por rótulo e frase, mede o que é
boilerplate genérico (igual para muitos medicamentos), padrão do medicamento (igual na maioria das vezes
para aquele medicamento) e o que varia (específico do paciente/prescrição).

Uso: python -I analyze_item_notes.py <dir_brateca> <out.json>
"""
import sys, re, json, collections
import pandas as pd

B, OUT = sys.argv[1], sys.argv[2]
LABEL = re.compile(r"(Protocolo|Recomendaç(?:ão|ões)|Reconstituição/diluição|Diluição|Observaç(?:ão|ões)|Justificativa)\s*:", re.I)
COND = re.compile(r"^(se|caso|em caso de|quando|s/n|sn)\b", re.I)

def segments(note):
    """'Protocolo: Sim\\r\\rRecomendação: Se dor/febre. Não é necessário diluir.' ->
       [('Protocolo','sim'), ('Recomendação','se dor/febre'), ('Recomendação','não é necessário diluir')]"""
    note = re.sub(r"[\r\n]+", " \n ", note)
    parts = LABEL.split(note)
    out = []
    lead = parts[0].strip()
    if lead: out.append(("(sem rótulo)", lead))
    for i in range(1, len(parts) - 1, 2):
        lab = parts[i].capitalize(); body = parts[i + 1]
        for s in re.split(r"(?<=[.!;])\s+|\s*\n\s*", body):
            s = re.sub(r"\s+", " ", s).strip(" .;-")
            if s: out.append((lab, s.lower()))
    return out

seg_n = collections.Counter()                 # (rótulo, texto) -> ocorrências
seg_drugs = collections.defaultdict(set)      # (rótulo, texto) -> medicamentos distintos (limitado)
drug_seg = collections.defaultdict(collections.Counter)  # medicamento -> (rótulo, texto) -> n
drug_n = collections.Counter(); lab_n = collections.Counter(); cond_n = collections.Counter()
hosp_lab = collections.defaultdict(collections.Counter)
rows = 0
for ch in pd.read_csv(f"{B}/B1_PrescriptionItem.csv", dtype=str, chunksize=500_000,
                      usecols=["Hospital_ID", "Drug_Name", "Note"]):
    ch = ch[ch.Hospital_ID.fillna("").str.fullmatch(r"H\d{1,2}") & ch.Drug_Name.notna() & ch.Note.notna()]
    rows += len(ch)
    for h, d, n in zip(ch.Hospital_ID, ch.Drug_Name.str.strip().str.upper(), ch.Note):
        drug_n[d] += 1
        for lab, s in segments(n):
            k = (lab, s); seg_n[k] += 1; lab_n[lab] += 1; hosp_lab[h][lab] += 1
            if len(seg_drugs[k]) < 1000: seg_drugs[k].add(d)
            drug_seg[d][k] += 1
            if COND.match(s): cond_n[s] += 1

# classificação de cada ocorrência de segmento
GENERIC_MIN_DRUGS = 20       # aparece em >= 20 medicamentos diferentes -> boilerplate genérico
DEFAULT_MIN_SHARE = 0.30     # aparece em >= 30% das prescrições DAQUELE medicamento -> padrão do medicamento
cls = collections.Counter(); cls_lab = collections.defaultdict(collections.Counter); examples = collections.defaultdict(list)
for d, segs in drug_seg.items():
    for k, n in segs.items():
        lab, s = k
        if lab == "Protocolo": c = "protocolo"
        elif COND.match(s): c = "condicao_clinica"
        elif len(seg_drugs[k]) >= GENERIC_MIN_DRUGS: c = "generico"
        elif n / drug_n[d] >= DEFAULT_MIN_SHARE: c = "padrao_do_medicamento"
        else: c = "variavel"
        cls[c] += n; cls_lab[lab][c] += n
        if len(examples[c]) < 15 and n >= 3: examples[c].append([lab, s[:120], d[:50], n])
res = {"itens_com_nome_e_nota": rows,
       "segmentos_por_rotulo": lab_n.most_common(),
       "rotulos_por_hospital": {h: c.most_common(6) for h, c in sorted(hosp_lab.items(), key=lambda x: int(x[0][1:]))},
       "classes_de_segmento (ocorrencias)": dict(cls),
       "classes_por_rotulo": {l: dict(c) for l, c in cls_lab.items()},
       "top_genericos": [[l, s[:110], n, len(seg_drugs[(l, s)])] for (l, s), n in seg_n.most_common(400)
                         if len(seg_drugs[(l, s)]) >= GENERIC_MIN_DRUGS and l != "Protocolo" and not COND.match(s)][:25],
       "top_condicoes": [[s[:90], n] for s, n in cond_n.most_common(40)],
       "n_condicoes_distintas": len(cond_n),
       "exemplos": dict(examples)}
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
