#!/usr/bin/env bash
# Run one server configuration end to end: (re)launch vLLM, wait until ready, record the server's
# own startup facts, then run fixed-length sweeps. Resumable: skips the whole experiment (including
# the relaunch) if every result file already exists.
#   ./scripts/experiment.sh TAG 'MODE=ep DCP=1 MAX_NUM_SEQS=256' 8192:1024:64,128,256 [1024:1024:64,256 ...]
# Run on the GPU host. Results: /mnt/nvme/bench/TAG/ISL-OSL/cN.json, server facts: .../server.txt
set -euo pipefail
cd "$(dirname "$0")/.."

TAG=$1; ENVS=$2; shift 2
OUT=${OUT:-/mnt/nvme/bench}; KEYFILE=${KEYFILE:-$HOME/.vllm_api_key}; NAME=${NAME:-vllm-k31}; PORT=${PORT:-8000}

all_done=1
for spec in "$@"; do
  IFS=: read -r isl osl concs <<<"$spec"
  for c in ${concs//,/ }; do [ -s "$OUT/$TAG/$isl-$osl/c$c.json" ] || all_done=0; done
done
[ "$all_done" = 1 ] && { echo "[$TAG] all results exist, skipping"; exit 0; }

echo "[$TAG] launching: $ENVS $(date +%T)"
mkdir -p "$OUT/$TAG"
# shellcheck disable=SC2086
env $ENVS VLLM_API_KEY="$(cat "$KEYFILE")" DETACH=1 PORT="$PORT" ./scripts/serve.sh >/dev/null

# Wait for the API to answer (container may exit on a config error: fail fast with its log).
for i in $(seq 1 480); do
  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != true ]; then
    echo "[$TAG] container exited:"; docker logs --tail 30 "$NAME" 2>&1 | cut -c1-220; exit 1
  fi
  code=$(curl -s -o /dev/null -m 5 -w '%{http_code}' -H "Authorization: Bearer $(cat "$KEYFILE")" localhost:$PORT/v1/models || true)
  [ "$code" = 200 ] && break
  sleep 5
done
[ "$code" = 200 ] || { echo "[$TAG] not ready after 40 minutes"; exit 1; }
echo "[$TAG] ready $(date +%T)"

{
  echo "# $TAG: $ENVS"
  # The container args include the API key: never write it to a file that gets copied into the repo.
  docker inspect -f '{{json .Args}}' "$NAME" | python3 -c "
import sys, json
a = json.load(sys.stdin)
print(' '.join('<redacted>' if i and a[i-1] == '--api-key' else x for i, x in enumerate(a)))"
  docker logs "$NAME" 2>&1 | grep -iE "Loading weights took|Graph capturing finished|KV cache size|Maximum concurrency|Available KV cache" | cut -c1-240
} > "$OUT/$TAG/server.txt"

for spec in "$@"; do
  IFS=: read -r isl osl concs <<<"$spec"
  TAG=$TAG ISL=$isl OSL=$osl CONC="${concs//,/ }" ./scripts/bench.sh
done
echo "[$TAG] done $(date +%T)"
