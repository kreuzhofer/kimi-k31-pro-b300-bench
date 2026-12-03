#!/usr/bin/env bash
# Run several AgentX points back to back, logging to a file so a dropped SSH session cannot lose the run.
#   ./scripts/agentx-sweep.sh TAG "16 32 64" [DURATION_S]      (server must already be up at 1M context)
# Follow progress with short polls:  tail -f /mnt/nvme/logs/agentx-TAG.log
# agentx.sh skips points that already have an exported summary, so re-running resumes.
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=$1; CONCS=$2; DUR=${3:-900}
LOG=/mnt/nvme/logs/agentx-$TAG.log
mkdir -p /mnt/nvme/logs
{
  for c in $CONCS; do
    echo "=== AGENTX $TAG c=$c start $(date +%T)"
    ./scripts/agentx.sh "$TAG" "$c" "$DUR" 2>&1 | LC_ALL=C tr -cd '\11\12\40-\176' | grep -E "Time to First Token|Inter Token Latency \(ms\)|Output Token Throughput \(tokens|Input Token Throughput|Request Error|Request Count|Prompt Cache|Theoretical|REFUSING|ERROR|skip|profile_export" | cut -c1-170
    echo "=== AGENTX $TAG c=$c end $(date +%T)"
  done
  echo "AGENTX-SWEEP-DONE $TAG $(date +%T)"
} >> "$LOG" 2>&1
