#!/usr/bin/env bash
# Regera todo o corpus de CPT em _organizado/cpt a partir dos dados brutos. Etapas em sequência para limitar RAM.
set -euo pipefail
# Rodar a partir da pasta de dados: bash <repo>/corpus/run_all.sh (com HOSPITAL_SQL, BRATECA_DIR e CANARY_SEED definidos)
S="$(cd "$(dirname "$0")" && pwd)/scripts"
OUT=_organizado/cpt
SQL=${HOSPITAL_SQL:?caminho do dump SQL das notas do hospital (dados privados, não distribuídos)}
BRA=${BRATECA_DIR:?pasta da BRATECA 1.1 (PhysioNet, acesso credenciado)}  # ZIP oficial, SHA256 conferido
mkdir -p "$OUT"
ulimit -v 6000000  # ~6 GB por processo

[ -f _organizado/hospital_narrativas_raw.parquet ] || python3 -I $S/sql_to_parquet.py "$SQL" _organizado/hospital_narrativas_raw.parquet

echo "== BRATECA"
python3 -I $S/brateca_to_notes.py "$BRA" $OUT/_brateca_all.jsonl --guide $OUT/brateca_guia_preparo_train.jsonl > $OUT/brateca_stats.json
# dedup exata + split por paciente + validação sem quase-duplicatas (J >= 0,8) do treino
python3 -I $S/split_brateca.py $OUT/_brateca_all.jsonl $OUT > $OUT/brateca_split_stats.json
rm $OUT/_brateca_all.jsonl

echo "== SPN"
python3 -I $S/spn_to_text.py . $OUT > /dev/null

echo "== Hospital"
python3 -I $S/hospital_clean.py _organizado/hospital_narrativas_raw.parquet "$S/../nomes_ibge_brasilio.csv.gz" "$SQL" $OUT --workers 6

echo "== Benchmark (só validação; antes das canaries, para nenhuma cair no benchmark)"
python3 -I $S/build_benchmark.py $OUT _organizado/benchmark > /dev/null

echo "== Canaries (depois da dedup; lista fica fora do corpus, em _organizado/canaries)"
python3 -I $S/insert_canaries.py $OUT/hospital_train.jsonl _organizado/canaries --seed "${CANARY_SEED:?semente secreta das canaries}"

echo "== Auditoria"
python3 -I $S/audit_corpus.py $OUT > /dev/null
echo "ok -> $OUT/_auditoria.json"
