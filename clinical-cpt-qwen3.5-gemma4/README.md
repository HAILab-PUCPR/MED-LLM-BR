# Clinical continued pre-training of Qwen3.5-9B and Gemma 4 E4B for Brazilian Portuguese

Code for the extended journal version of the BRACIS 2024 paper *Developing Resource-Efficient Clinical LLMs for
Brazilian Portuguese* (Pinto et al., 2024). The extension applies continued pre-training (CPT) with LoRA to two open base
models, **Qwen3.5-9B-Base** and **Gemma 4 E4B**, on de-identified Brazilian Portuguese clinical notes and BRATECA. It
covers the whole pipeline: building and de-identifying the corpus, training, and the benchmark used in the paper.
Comments and log messages in the code are in Portuguese.

> Status: the extended journal version is in preparation. Until it is available, please cite the BRACIS 2024 paper
> (see [How to cite](#how-to-cite)).

## Models

The adapted models are released as open weights under the Apache 2.0 license on Hugging Face:

| Model | Base model |
|---|---|
| [pucpr-br/Clinical-BR-Qwen3.5-9B](https://huggingface.co/pucpr-br/Clinical-BR-Qwen3.5-9B) | Qwen3.5-9B-Base |
| [pucpr-br/Clinical-BR-Gemma-4-E4B](https://huggingface.co/pucpr-br/Clinical-BR-Gemma-4-E4B) | Gemma 4 E4B |

Both are base (non-instruction-tuned) models: they continue clinical text and are meant for research, not for clinical
decision making. To download them, accept the terms of use on the model page (in particular, not attempting to
re-identify any person) and log in with `hf auth login`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "pucpr-br/Clinical-BR-Qwen3.5-9B"  # or "pucpr-br/Clinical-BR-Gemma-4-E4B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto")

prompt = ("Especialidade: Cardiologia | Paciente: sexo feminino, 62 anos\n"
          "Paciente refere dispneia aos médios esforços há 2 semanas, nega dor torácica. HAS em uso de")
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.9,
                     eos_token_id=tok.eos_token_id)
print(tok.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

The prompt is synthetic. Gemma needs `<bos>` at the start of the input (the tokenizer adds it by default); Qwen does not
use a BOS token. Both models end a note by emitting the end-of-sequence token, so keep `eos_token_id`. See the model
cards for the results and the intended use.

## Contents

| Folder | What it does |
|---|---|
| `corpus/` | Builds the training corpus from the raw sources (`run_all.sh` runs every step in order) |
| `treino_final_qwen35_9b/` | LlamaFactory config, collator patch, requirements and RunPod scripts for Qwen3.5-9B-Base |
| `treino_final_gemma4_e4b/` | Same for Gemma 4 E4B, plus the script that adds `<bos>` to every note |
| `benchmark_final/` | Benchmark on Modal (base vs. adapted model, and the comparison models), merge of the adapter, results table, and the generations used in the physician review |

### Corpus (`corpus/scripts/`)

| Script | Step |
|---|---|
| `sql_to_parquet.py` | Reads the hospital SQL dump into Parquet (streamed, to limit RAM) |
| `profile_hospital.py`, `profile_brateca.py`, `threshold_sensitivity.py` | Profiling and sensitivity of the length filters |
| `hospital_clean.py` | Hospital notes: header, de-identification, filters, exact and near-duplicate removal (MinHash-LSH, J ≥ 0.8), patient-level split |
| `surrogates.py` | Realistic surrogates for the de-identification tags; date shift per patient |
| `neardup_hospital.py` | Near-duplicate analysis |
| `brateca_to_notes.py` | BRATECA 1.1 tables → one text note per admission (three styles); classification of prescription-item notes |
| `analyze_item_notes.py` | Analysis of the prescription-item notes |
| `split_brateca.py` | Exact dedup, patient-level split, removal of validation notes that are near-duplicates of training notes |
| `spn_to_text.py` | SPN corpus (token/POS/BIO spreadsheets) → running text, one document per case |
| `build_benchmark.py` | Benchmark from the validation split only (BPC, end of note, cloze, continuation prompts, memorization prefixes) |
| `insert_canaries.py` | Canary notes for the memorization test (Carlini et al., 2019) |
| `audit_corpus.py`, `profile_output.py` | Audit of the final files (tags, duplicates across files, PHI patterns) |

## Data

This repository contains no patient data, no model weights and no canary secrets.

- **Hospital notes** (a hospital group in Curitiba, 2013–2018): private, used under ethics approval. Not available.
- **BRATECA 1.1**: available on [PhysioNet](https://physionet.org/content/brateca/) to credentialed users who sign its
  data use agreement.
- **SPN**: the corpus used in the conference version of MED-LLM-BR.
- Public resources expected in `corpus/`: `nomes_ibge_brasilio.csv.gz` (first names with frequencies, from the IBGE
  census as published by Brasil.IO) and `pt_BR.dic` (Hunspell Portuguese dictionary).

The canary seed is secret: `insert_canaries.py` requires `--seed`, and whoever knows it can rebuild the canary secrets.
The canary list (`canaries.json`) must stay outside the training data.

## Running

### 1. Corpus

```bash
export HOSPITAL_SQL=/path/to/hospital_dump.sql BRATECA_DIR=/path/to/brateca-1.1 CANARY_SEED=<secret>
cd /path/to/data && bash /path/to/clinical-cpt-qwen3.5-gemma4/corpus/run_all.sh
```

Each step runs on its own to keep memory use low (`ulimit -v` of about 6 GB per process). The output goes to
`_organizado/cpt/` (training and validation JSONL) and `_organizado/benchmark/`.

### 2. Training (one H100 80 GB)

Both models use [LlamaFactory](https://github.com/hiyouga/LlamaFactory) at commit `1fded918ac47`, LoRA rank 128
(alpha 256) on all linear layers, learning rate 2e-4, 2 epochs, sequences of 4,096 tokens packed into batches of
65,536 tokens.

```bash
# Qwen3.5-9B-Base
bash treino_final_qwen35_9b/runpod_setup.sh      # packages, causal-conv1d, LlamaFactory + collator patch
bash treino_final_qwen35_9b/runpod_treino.sh

# Gemma 4 E4B (the setup also runs preparar_dados_gemma.py, which adds <bos> to every note)
bash treino_final_gemma4_e4b/runpod_setup_gemma.sh
bash treino_final_gemma4_e4b/runpod_treino_gemma.sh
```

The scripts expect this folder at `/workspace/treino` and the data at `/workspace/dados`. Edit `dataset_dir`,
`tokenized_path` and `output_dir` in the YAML files for other layouts.

**Qwen needs the collator patch** (`patch_lf_collator.py`). Without it the padding token equals EOS and the model never
learns to end a note. Gemma uses a separate `<pad>` and does not need it.

### 3. Benchmark

```bash
cd benchmark_final
modal run --detach benchmark_modal.py --modelo qwen     # base and adapted, in parallel
modal run --detach benchmark_modal.py --modelo gemma
python montar_tabelao.py                                # results table
```

`treino_final_qwen35_9b/eval_base.py` holds the metrics (bits per character, end-of-note accuracy, cloze, generation,
memorization, canaries) and can also run locally. Generation uses temperature 0.7, top-p 0.9 and seed 0.

## How to cite

Until the extended journal version is available, please cite the BRACIS 2024 paper:

```bibtex
@inproceedings{pinto2024clinicalLLMs,
  title     = {Developing Resource-Efficient Clinical LLMs for Brazilian Portuguese},
  author    = {de Souza Pinto, Jo{\~a}o Gabriel and Rodrigues de Freitas, Andrey and Martins, Anderson Carlos Gomes
               and Sawazaki, Caroline Midori Rozza and Vidal, Caroline and Silva e Oliveira, Lucas Emanuel},
  booktitle = {Intelligent Systems -- BRACIS 2024},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2024},
  pages     = {46--60},
  doi       = {10.1007/978-3-031-79038-6_4}
}
```

The extended journal version (Qwen3.5-9B and Gemma 4 E4B) is in preparation; its citation will be added here.

## License

The code in this repository is released under the [MIT License](../LICENSE). The model weights on Hugging Face are
released under the Apache 2.0 license. The data sources keep their own terms (BRATECA: PhysioNet credentialed data use
agreement).
