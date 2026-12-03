#!/usr/bin/env bash
# Fixed-length concurrency sweep with `vllm bench serve`, run inside the serving container against
# localhost (so no network in the measurement). Resumable: existing result files are skipped.
# Run on the GPU host (the server must be up, see serve.sh):
#   ./scripts/bench.sh                       # ISL=8192 OSL=1024, default concurrencies
#   ISL=1024 OSL=1024 CONC="1 16 64" ./scripts/bench.sh
# Knobs: ISL OSL CONC="1 4 16 32 64 128" TAG=ep-nospec NP_MULT=4 NAME=vllm-k31 OUT=/mnt/nvme/bench
set -euo pipefail

ISL=${ISL:-8192}; OSL=${OSL:-1024}; CONC=${CONC:-"1 4 16 32 64 128"}
TAG=${TAG:-run}; NP_MULT=${NP_MULT:-4}; NAME=${NAME:-vllm-k31}; OUT=${OUT:-/mnt/nvme/bench}
KEYFILE=${KEYFILE:-$HOME/.vllm_api_key}
DIR="$OUT/$TAG/${ISL}-${OSL}"
mkdir -p "$DIR"

for c in $CONC; do
  f="c${c}.json"
  if [ -s "$DIR/$f" ]; then echo "skip c=$c (exists)"; continue; fi
  np=$(( c * NP_MULT )); [ "$np" -lt 16 ] && np=16
  echo "=== $TAG ISL=$ISL OSL=$OSL c=$c prompts=$np $(date +%T)"
  docker exec -e OPENAI_API_KEY="$(cat "$KEYFILE")" "$NAME" vllm bench serve \
    --backend openai --endpoint /v1/completions --base-url http://localhost:8000 \
    --model moonshotai/Kimi-K3.1-Pro --tokenizer /models/Kimi-K3.1-Pro --trust-remote-code \
    --dataset-name random --random-input-len "$ISL" --random-output-len "$OSL" \
    --num-prompts "$np" --max-concurrency "$c" --num-warmups 8 --ignore-eos --seed 1 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
    --save-result --result-dir /tmp/bench --result-filename "$f" --disable-tqdm \
    --metadata "tag=$TAG" "isl=$ISL" "osl=$OSL" "conc=$c" 2>&1 | grep -E "Successful|Failed|Benchmark duration|Output token throughput|Total token throughput|Median TTFT|Median TPOT|P99 TPOT|Error|Traceback" || true
  docker cp "$NAME:/tmp/bench/$f" "$DIR/$f" 2>/dev/null || echo "WARN: no result for c=$c"
done
