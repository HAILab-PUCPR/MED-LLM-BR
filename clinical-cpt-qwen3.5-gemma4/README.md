# Clinical continued pre-training of Qwen3.5-9B and Gemma 4 E4B for Brazilian Portuguese

Code for the second contribution of MED-LLM-BR: continued pre-training (CPT) with LoRA of two open base models,
**Qwen3.5-9B-Base** and **Gemma 4 E4B**, on Brazilian Portuguese clinical text. It covers the whole pipeline: building
and de-identifying the corpus, training, and the benchmark used in the paper. Comments and log messages in the code are
in Portuguese.

> Paper under review. The citation will be added here once it is available.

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
| `judge_rubric.py` | Rubric scoring of generations with an LLM judge (OpenAI-compatible API) |

## Data

No data is distributed here.

- **Hospital notes** (a hospital group in Curitiba, 2013–2018): private, used under ethics approval. Not available.
- **BRATECA 1.1**: available on [PhysioNet](https://physionet.org/content/brateca/) to credentialed users who sign its
  data use agreement.
- **SPN**: the corpus used in the conference version of MED-LLM-BR.
- Public resources expected in `corpus/`: `nomes_ibge_brasilio.csv.gz` (first names with frequencies, from the IBGE
  census as published by Brasil.IO) and `pt_BR.dic` (Hunspell Portuguese dictionary).

The canary seed is secret: `insert_canaries.py` requires `--seed`, and whoever knows it can rebuild the canary secrets.
The canary list (`canaries.json`) must stay outside the training data.

The adapted model weights are not released, because a small number of identifiers remained in the training notes after
de-identification (see the Limitations section of the paper).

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
