"""Gera as versões dos .jsonl de treino para o Gemma: cada nota com "<bos>" no início.

O Gemma usa <bos> no começo de cada documento. Com packing, o LlamaFactory só põe BOS no início de cada bloco de 4.096 tokens;
colocando "<bos>" no texto, cada nota fica `<bos> nota <eos>` (o <eos> o LlamaFactory acrescenta com `template: empty`).
No teste (Gemma 4 E4B) o 1º bloco teve 17 <bos>, 16 <eos> e 0 <turn|>, e o modelo aprendeu a terminar a nota (61–83%).

Uso: python preparar_dados_gemma.py <pasta_cpt> <pasta_saida>
Lê: hospital_train, brateca_train, spn_train, brateca_guia_preparo_train (.jsonl) e grava *_gemma.jsonl + dataset_info.json.
"""
import os, sys, json, shutil

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for name in ["hospital_train", "brateca_train", "spn_train", "brateca_guia_preparo_train"]:
    n = 0
    with open(os.path.join(src, name + ".jsonl"), encoding="utf-8") as fi, \
         open(os.path.join(out, name + "_gemma.jsonl"), "w", encoding="utf-8") as fo:
        for line in fi:
            t = json.loads(line)["text"]
            if t.startswith("<bos>"): t = t[len("<bos>"):]
            fo.write(json.dumps({"text": "<bos>" + t}, ensure_ascii=False) + "\n"); n += 1
    print(f"{name}_gemma.jsonl: {n} notas")
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_info.json"), out)
print("dataset_info.json copiado para", out)
