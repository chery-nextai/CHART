#!/usr/bin/env bash
# Prepare 4 chunk settings x 3 text backends, plus 3 shared image indexes.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi
DATASET="${DATASET:-techslides}"
PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda}"
BACKENDS="${BACKENDS:-jina_nano,jina_small,qwen3_vl_2b}"
CORPUS_ROOT="${CHART_AO_CORPUS_ROOT:-$ROOT/datasets/ao_ready_v1}"
case "$DATASET" in
 techslides)
  CORPUS_DIR="${CHART_AO_CORPUS_DIR_TECHSLIDES:-$CORPUS_ROOT/techslides/data}"
  INDEX_PREFIX="${CHART_INDEX_PREFIX_TECHSLIDES:-chart_ao_techslides_b86435175991_handoff_v1}"
  ES_URL="${AO_EXPLORE_ES_URL:-http://127.0.0.1:29200}";;
 finance_en)
  CORPUS_DIR="${CHART_AO_CORPUS_DIR_FINANCE_EN:-$CORPUS_ROOT/finance_en/data}"
  INDEX_PREFIX="${CHART_INDEX_PREFIX_FINANCE_EN:-chart_ao_finance_en_b36d2b08b6fc_handoff_v1}"
  ES_URL="${AO_EXPLORE_ES_URL:-http://127.0.0.1:29200}";;
 pharmaceuticals)
  CORPUS_DIR="${CHART_AO_CORPUS_DIR_PHARMACEUTICALS:-$CORPUS_ROOT/pharmaceuticals}"
  INDEX_PREFIX="${CHART_INDEX_PREFIX_PHARMACEUTICALS:-aoexplore_pharmaceuticals_p2313}"
  ES_URL="${AO_EXPLORE_ES_URL:-http://127.0.0.1:19200}";;
 *) echo 'DATASET must be techslides, finance_en, or pharmaceuticals.' >&2;exit 2;;
esac
PLAN_ONLY=0
if [[ "${1:-}" == '--plan-only' ]]; then PLAN_ONLY=1;shift;fi
[[ $# -eq 0 ]] || { echo 'Only --plan-only is accepted.' >&2;exit 2; }
if [[ "$PLAN_ONLY" == 0 && ! -f "$CORPUS_DIR/corpus.json" ]]; then
 echo 'Missing corpus.json; set the dataset-specific corpus directory as documented.' >&2;exit 2
fi
for CHUNK in 64 128 256 512; do
 cmd=("$PYTHON" scripts/build_ao_dataset_index.py --dataset-dir "$CORPUS_DIR" --index-prefix "$INDEX_PREFIX" --es-url "$ES_URL" --device "$DEVICE" --backends "$BACKENDS" --chunk-size "$CHUNK" --text-only)
 if [[ "$PLAN_ONLY" == 1 ]]; then printf '%q ' "${cmd[@]}";printf '\n';else "${cmd[@]}";fi
done
cmd=("$PYTHON" scripts/build_ao_dataset_index.py --dataset-dir "$CORPUS_DIR" --index-prefix "$INDEX_PREFIX" --es-url "$ES_URL" --device "$DEVICE" --backends "$BACKENDS" --image-only)
if [[ "$PLAN_ONLY" == 1 ]]; then printf '%q ' "${cmd[@]}";printf '\n';else "${cmd[@]}";fi
