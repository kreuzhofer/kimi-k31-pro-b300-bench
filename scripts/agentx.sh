#!/usr/bin/env bash
# InferenceX "AgentX" multi-turn agentic-coding workload via NVIDIA AIPerf, against the local server.
# Concurrency = number of live sessions (not in-flight requests). Run on the GPU host with the server up
# (start it at the model's full 1M context, MAX_MODEL_LEN=1048576, with prefix caching on).
#   ./scripts/agentx.sh TAG CONC [DURATION_S]      e.g. ./scripts/agentx.sh ep-nospec 16 900
# Results: /mnt/nvme/bench/agentx/TAG/cCONC/ (full artifacts) and a key-free summary in
# /mnt/nvme/bench-export/agentx/TAG/cCONC/ (safe to copy off the host).
# UNSAFE=1 adds --unsafe-override (needed for runs shorter than the scenario's 900 s minimum; the run is then
# marked submission_valid=false: use it only for smoke tests, never for reported numbers).
# NOTE: AIPerf takes the API key only as a CLI argument, so artifacts are NOT copied wholesale: the export
# step copies the summary files and refuses to continue if the key appears in them.
set -euo pipefail

TAG=$1; CONC=$2; DUR=${3:-900}
KEYFILE=${KEYFILE:-$HOME/.vllm_api_key}
AIPERF=${AIPERF:-$HOME/venv-aiperf/bin/aiperf}
DATASET=${DATASET:-semianalysis_cc_traces_weka_062126}
OUT=/mnt/nvme/bench/agentx/$TAG/c$CONC
EXP=/mnt/nvme/bench-export/agentx/$TAG/c$CONC

if [ -s "$EXP/profile_export_aiperf.json" ]; then echo "skip $TAG c=$CONC (exported)"; exit 0; fi
mkdir -p "$OUT" "$EXP"

"$AIPERF" profile --scenario agentx \
  --url http://127.0.0.1:${PORT:-8000} --model moonshotai/Kimi-K3.1-Pro \
  --tokenizer moonshotai/Kimi-K3.1-Pro --tokenizer-trust-remote-code \
  --api-key "$(cat "$KEYFILE")" \
  --public-dataset "$DATASET" --concurrency "$CONC" --benchmark-duration "$DUR" \
  --output-artifact-dir "$OUT" --ui simple ${UNSAFE:+--unsafe-override}

# Export only summary files; fail closed if the key is present.
KEY=$(cat "$KEYFILE")
for f in profile_export_aiperf.json profile_export_aiperf.csv; do
  [ -f "$OUT/$f" ] || { echo "missing $f"; continue; }
  if grep -qF -- "$KEY" "$OUT/$f"; then echo "REFUSING: API key found in $f"; exit 1; fi
  cp "$OUT/$f" "$EXP/$f"
done
ls -la "$EXP"
