"""LLM-juiz por rubrica para as continuações geradas (geracoes.jsonl do eval_base.py).

Usa qualquer endpoint compatível com a API da OpenAI (/v1/chat/completions):
  - local (recomendado p/ dados clínicos): vLLM  ->  --base-url http://localhost:8000/v1 --judge Qwen/Qwen2.5-72B-Instruct
  - externo: --base-url https://api.openai.com/v1 --judge gpt-4.1   (chave em OPENAI_API_KEY)

Uso: python judge_rubric.py --gens resultados/x/geracoes.jsonl --rubrica _organizado/benchmark/rubrica.json --out resultados/x/juiz.jsonl
"""
import os, re, json, time, argparse, collections, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--gens", required=True); ap.add_argument("--rubrica", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--base-url", default=os.environ.get("JUDGE_BASE_URL", "http://localhost:8000/v1"))
ap.add_argument("--judge", default=os.environ.get("JUDGE_MODEL", "Qwen/Qwen2.5-72B-Instruct"))
ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY")); ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
rub = json.load(open(args.rubrica, encoding="utf-8"))
ids = [i["id"] for i in rub["itens"]]

def prompt(it):
    itens = "\n".join(f'- "{i["id"]}": {i["texto"]}' for i in rub["itens"])
    return (f"{rub['instrucoes']}\n\nITENS DA RUBRICA:\n{itens}\n\n"
            f"=== INÍCIO (dado ao modelo) ===\n{it['prompt']}\n=== CONTINUAÇÃO GERADA ===\n{it['geracao']}\n"
            f"=== REFERÊNCIA (continuação real) ===\n{it['reference']}\n\n"
            'Responda SOMENTE com JSON: {"<id>": {"nota": 0 ou 1, "motivo": "..."}, ...} cobrindo todos os itens.')

def call(msg):
    body = json.dumps({"model": args.judge, "temperature": 0, "messages": [{"role": "user", "content": msg}]}).encode()
    req = urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.api_key}"})
    for tent in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except Exception as e:
            if tent == 3: raise
            time.sleep(2 ** tent)

gens = [json.loads(l) for l in open(args.gens, encoding="utf-8")]
if args.limit: gens = gens[:args.limit]
agg = collections.defaultdict(lambda: collections.defaultdict(list)); falhas = 0
with open(args.out, "w", encoding="utf-8") as f:
    for it in gens:
        raw = call(prompt(it))
        try:
            js = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            notas = {k: int(js[k]["nota"]) for k in ids}
        except Exception:
            falhas += 1; continue
        for k, v in notas.items(): agg[it["kind"]][k].append(v)
        agg[it["kind"]]["_total"].append(sum(notas.values()) / len(notas))
        f.write(json.dumps({"id": it.get("id"), "kind": it["kind"], "notas": notas, "juiz": js}, ensure_ascii=False) + "\n")
res = {kind: {k: round(sum(v) / len(v), 4) for k, v in d.items()} for kind, d in agg.items()}
res["respostas_invalidas"] = falhas
print(json.dumps(res, ensure_ascii=False, indent=1))
json.dump(res, open(args.out.replace(".jsonl", "_resumo.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
