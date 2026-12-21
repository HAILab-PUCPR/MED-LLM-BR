"""Patch no LlamaFactory (stage pt): o DataCollatorForLanguageModeling do transformers tira da perda todo token igual ao
pad_token_id. No Qwen3.5 o pad é o próprio EOS (<|endoftext|>, id 248044), então os fins de nota eram ignorados e o modelo
não aprendia a terminar a nota (teste: 0% de fim de nota; com o patch, 54-81% em 60 passos no Qwen3.5-0.8B).
Com packing os blocos são cheios (sem padding): a máscara passa a ser só a attention_mask.

Uso: python patch_lf_collator.py [/caminho/para/LlamaFactory]   (padrão: /opt/LlamaFactory)
"""
import os, sys

root = sys.argv[1] if len(sys.argv) > 1 else "/opt/LlamaFactory"
p = os.path.join(root, "src/llamafactory/train/pt/workflow.py")
s = open(p).read()
old = "data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)"
if "_PackedCollator" in s:
    sys.exit("patch já aplicado")
assert s.count(old) == 1, "trecho do collator não encontrado (versão diferente do LlamaFactory?)"
new = '''class _PackedCollator:
        """labels = input_ids, ignorando só posições de padding (attention_mask == 0); o EOS continua sendo alvo."""
        def __init__(self, tok): self.tok = tok
        def __call__(self, features):
            import torch
            feats = [{"input_ids": f["input_ids"], "attention_mask": f.get("attention_mask", [1] * len(f["input_ids"]))} for f in features]
            batch = self.tok.pad(feats, return_tensors="pt")
            labels = batch["input_ids"].clone(); labels[batch["attention_mask"] == 0] = -100
            batch["labels"] = labels
            return batch
    data_collator = _PackedCollator(tokenizer)'''
open(p, "w").write(s.replace(old, new))
print("collator do pt corrigido:", p)
