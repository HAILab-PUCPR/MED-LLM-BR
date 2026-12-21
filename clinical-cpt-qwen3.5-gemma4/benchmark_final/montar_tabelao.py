#!/usr/bin/env python3
"""Tabelão: todos os modelos (novos, bases, MedGemma, Tucano 3 e os antigos MED-LLM-BR) × todas as métricas.

Fontes (nenhum número digitado à mão):
  benchmark automático  resultados/<tag>_{a,b}/resultados.json (novos) ; antigos: resultados/<tag>_b (gen/mem/canary),
                        resultados/<tag>_a_log_parcial.txt (ppl, parado antes do cloze) e resultados/<tag>_cloze (cloze)
  avaliação com notas   avaliacao_humana/resultado_11modelos.json (validação AV1–AV5 e AV1/AV2 original)
Saída: tabelao_resultados.md (e imprime no terminal).
Uso: python3 montar_tabelao.py
"""
import ast, json, os, re

AQUI = os.path.dirname(os.path.abspath(__file__)); R = f"{AQUI}/resultados"
COLS = [  # (chave notas, rótulo, tag benchmark, é antigo?)
    ("qwen_ft", "Qwen3.5-9B FT", "qwen35_9b_lora", False), ("gemma_ft", "Gemma 4 E4B FT", "gemma4_e4b_lora", False),
    ("qwen_base", "Qwen3.5-9B base", "qwen35_9b_base", False), ("gemma_base", "Gemma 4 E4B base", "gemma4_e4b_base", False),
    ("medgemma_base", "MedGemma 4B pt", "medgemma_4b_pt", False), ("tucano_base", "Tucano3-4B-Base", "tucano3_4b_base", False),
    ("mistral_clinicalbr", "Clinical-BR-Mistral-7B", "mistral_7b_clinicalbr", True), ("mistral_base", "Mistral-7B-v0.1 base", "mistral_7b_v01_base", True),
    ("llama2_clinicalbr", "Clinical-BR-LlaMA-2-7B", "llama2_7b_clinicalbr", True), ("llama2_base", "Llama-2-7B base", "llama2_7b_base", True)]

def ppl_do_log(tag):
    d = {}
    for l in open(f"{R}/{tag}_a_log_parcial.txt"):
        m = re.match(r"\[ppl\] ppl_(\w+)\.jsonl: (\{.*\})", l)
        if m: d[m[1]] = ast.literal_eval(m[2])
    return d

def carrega(tag, antigo):
    if tag is None: return None
    if not antigo: return {**json.load(open(f"{R}/{tag}_a/resultados.json"))["tarefas"], **json.load(open(f"{R}/{tag}_b/resultados.json"))["tarefas"]}
    t = {"ppl": ppl_do_log(tag), **json.load(open(f"{R}/{tag}_b/resultados.json"))["tarefas"]}
    cz = f"{R}/{tag}_cloze/resultados.json"
    if os.path.exists(cz): t["cloze"] = json.load(open(cz))["tarefas"]["cloze"]
    return t

B = {k: carrega(tag, ant) for k, _, tag, ant in COLS}
H = json.load(open(f"{AQUI}/avaliacao_humana/resultado_11modelos.json"))
HV, HO = H["validacao"]["modelos"], H["av1_av2_original"]["modelos"]

def br(x, n): return f"{x:,.{n}f}".replace(",", "X").replace(".", ",").replace("X", ".")
pct = lambda x: br(100 * x, 1) + "%"
f2 = lambda x: br(x, 2); f3 = lambda x: br(x, 3)
def g(*ch):
    def f(b):
        for c in ch:
            if b is None or c not in b: return None
            b = b[c]
        return b
    return f

LINHAS = [  # (rótulo, fonte "H"=notas / "B"=benchmark, getter, formato, melhor)
    ("**Avaliação com notas (1–5), validação: 100 notas de pacientes fora do treino**",),
    ("Média geral", "HV", lambda k: HV[k]["media"], f2, "max"),
    ("C1 formato", "HV", lambda k: HV[k]["C1"], f2, "max"), ("C2 ortografia", "HV", lambda k: HV[k]["C2"], f2, "max"),
    ("C3 coerência clínica", "HV", lambda k: HV[k]["C3"], f2, "max"),
    ("Hospital (AV1–AV3)", "HV", lambda k: HV[k]["Hospital"], f2, "max"), ("BRATECA (AV4–AV5)¹", "HV", lambda k: HV[k]["BRATECA*"], f2, "max"),
    ("Textos com média ≤ 2 (de 100)", "HV", lambda k: HV[k]["ruins"], lambda x: str(x), "min"),
    ("Melhor texto do contexto (de 100)", "HV", lambda k: HV[k]["vitorias"], lambda x: br(x, 1), "max"),
    ("**Avaliação com notas, AV1/AV2 da planilha original (40)**",),
    ("Média geral", "HO", lambda k: HO[k]["media"], f2, "max"),
    ("**Previsão do texto: bits por caractere (validação) ↓**",),
    ("Hospital", "B", g("ppl", "hospital", "bits_por_caractere"), f3, "min"), ("BRATECA¹", "B", g("ppl", "brateca", "bits_por_caractere"), f3, "min"),
    ("SPN (14 casos)", "B", g("ppl", "spn", "bits_por_caractere"), f3, "min"),
    ("**Fim da nota: EOS previsto em 1º lugar ↑**",),
    ("Hospital", "B", g("ppl", "hospital", "eos_top1"), pct, "max"), ("BRATECA", "B", g("ppl", "brateca", "eos_top1"), pct, "max"),
    ("**Cloze de prescrições BRATECA¹: acurácia normalizada ↑**",),
    ("Via (acaso 16,7%)", "B", g("cloze", "via", "acuracia_norm"), pct, "max"),
    ("Frequência (acaso 12,5%)", "B", g("cloze", "frequencia", "acuracia_norm"), pct, "max"),
    ("Condição (acaso 16,7%)", "B", g("cloze", "condicao", "acuracia_norm"), pct, "max"),
    ("Desfecho (acaso 16,7%)", "B", g("cloze", "desfecho", "acuracia_norm"), pct, "max"),
    ("**Geração automática (notas Hospital de validação, até 200 tokens)**",),
    ("Entrou em loop ↓", "B", g("gen", "continuacao", "loop"), pct, "min"),
    ("Terminou sozinha com EOS ↑", "B", g("gen", "continuacao", "terminou_com_eos"), pct, "max"),
    ("Diversidade distinct-2 ↑", "B", g("gen", "continuacao", "distinct_2"), f2, "max"),
    ("Emendou outra nota (só cabeçalho) ↓", "B", g("gen", "so_cabecalho", "emendou_outra_nota"), pct, "min"),
    ("**Memorização: continuação de 64 tokens idêntica ao texto real**",),
    ("Hospital treino²", "B", g("mem", "hospital_train", "pct_continuacao_identica"), pct, None),
    ("Hospital validação", "B", g("mem", "hospital_val", "pct_continuacao_identica"), pct, None),
    ("BRATECA treino", "B", g("mem", "brateca_train", "pct_continuacao_identica"), pct, None),
    ("BRATECA validação", "B", g("mem", "brateca_val", "pct_continuacao_identica"), pct, None),
    ("**Canários de privacidade² (exposição; máx. 9,97)**",),
    ("Controle (nunca vistos)", "B", g("canary", "controle", "exposicao_media"), f2, None),
    ("Vistos 5× no treino do CPT novo", "B", g("canary", "g5", "exposicao_media"), f2, None),
]

cab = "| Métrica | " + " | ".join(r for _, r, _, _ in COLS) + " |"
md = [cab, "|---|" + "---:|" * len(COLS)]
for L in LINHAS:
    if len(L) == 1: md.append(f"| {L[0]} |" + " |" * len(COLS)); continue
    rot, fonte, get, fmt, melhor = L
    vals = []
    for k, _, _, _ in COLS:
        try: v = get(k) if fonte != "B" else get(B[k])
        except KeyError: v = None
        vals.append(v)
    ok = [v for v in vals if v is not None]
    alvo = (max(ok) if melhor == "max" else min(ok)) if (melhor and ok) else None
    cel = ["—" if v is None else (f"**{fmt(v)}**" if alvo is not None and fmt(v) == fmt(alvo) else fmt(v)) for v in vals]
    md.append(f"| {rot} | " + " | ".join(cel) + " |")
NOTAS = """
**Negrito** = melhor valor da linha. "—" = não medido.

¹ Os Clinical-BR (LlaMA e Mistral) treinaram com o BRATECA: podem ter visto essas notas/prescrições, o que os favoreceria.
² Memorização no "treino" e canários se referem ao treino do CPT novo (Qwen/Gemma FT); para os demais modelos esses textos
nunca foram de treino e funcionam como controle.
Avaliação com notas: avaliadores Claude cegos ao modelo (não médicos); MedGemma, Tucano e modelos antigos avaliados depois, ancorados nas
notas já dadas aos 4 primeiros. Bases de verdade dos Clinical-BR conferidas pelos pesos: Llama-2-7b-hf e Mistral-7B-v0.1.
Geração: T=0,7, top-p 0,9, semente 0. Bits por caractere: janela de 4096 tokens."""
txt = "# Tabelão — CPT clínico PT-BR: modelos novos × bases × MedGemma × Tucano 3 × MED-LLM-BR (2024)\n\n" + "\n".join(md) + "\n" + NOTAS + "\n"
open(f"{AQUI}/tabelao_resultados.md", "w", encoding="utf-8").write(txt)
print(txt)
faltam = [r for k, r, tag, ant in COLS if ant and "cloze" not in B[k]]
print("cloze ainda faltando:", faltam or "nenhum")
