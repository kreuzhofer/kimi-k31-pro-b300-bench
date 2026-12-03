#!/usr/bin/env bash
# Launch vLLM serving Kimi K3.1 Pro on one 8xB300 node.
# Based on the vLLM recipe preset `b300_agentx_ep`, with knobs for throughput experiments. Run on the GPU host:  VLLM_API_KEY=... ./scripts/serve.sh
#
# Knobs (env):
#   MODE=ep|tp         ep = TP8+EP8 MegaMoE + DCP8 (default); tp = TP8 (+DCP), default (auto) MoE backend
#   MAX_NUM_SEQS=128   max concurrent sequences (preset used 48)
#   MAX_MODEL_LEN=131072
#   SPEC=0|1           DSpark speculative decoding (default 0)
#   SPEC_AL=           with SPEC=1: force the acceptance length (benchmark-only synthetic mode, e.g. 3.19)
#   DCP=8              decode-context-parallel size (set 1 to disable)
#   MNBT=16384         --max-num-batched-tokens (prefill chunk budget per step)
#   PSI=8              --prefill-schedule-interval (MODE=ep only)
#   PREFIX=1|0         prefix caching (0 = off, for no-reuse workloads)
#   GMU=0.95           --gpu-memory-utilization (the recipe's EP preset uses 0.97)
#   SHARD_SE=0|1      1 = shard the shared expert across ranks (frees GPU memory for the sequence cache)
#   SSM=float32        --mamba-ssm-cache-dtype for the KDA recurrent state (bfloat16 halves it; check accuracy before using)
#   OFFLOAD_GB=0       CPU KV offload per rank in GB (8*N must fit in host RAM)
#   PORT=8000          host port; NAME=vllm-k31
set -euo pipefail

: "${VLLM_API_KEY:?set VLLM_API_KEY (never serve without a key)}"
MODE=${MODE:-ep}; MAX_NUM_SEQS=${MAX_NUM_SEQS:-128}; MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
SPEC=${SPEC:-0}; DCP=${DCP:-8}; MNBT=${MNBT:-16384}; PSI=${PSI:-8}; PREFIX=${PREFIX:-1}; GMU=${GMU:-0.95}; SHARD_SE=${SHARD_SE:-0}; SSM=${SSM:-float32}; OFFLOAD_GB=${OFFLOAD_GB:-0}; PORT=${PORT:-8000}; NAME=${NAME:-vllm-k31}
IMAGE=${IMAGE:-vllm/vllm-openai:kimi-k31-mc@sha256:f81998764e8594d71b40788c5285ae112acf9230129d5d0d238b5df83da5acf6}
MODELS=${MODELS:-/mnt/nvme/models}
EXTRA=("$@")

# CUDA graph capture sizes: rows per request = 1 (+4 draft tokens with SPEC=1).
ROWS=1; [ "$SPEC" = 1 ] && ROWS=5
CAP=$(python3 - "$MAX_NUM_SEQS" "$ROWS" <<'PY'
import sys
n, r = int(sys.argv[1]), int(sys.argv[2])
s = sorted({r * k for k in (list(range(1, 9)) + list(range(8, n + 1, 8)) + [n]) if k <= n})
print(",".join(map(str, s)))
PY
)

ARGS=(
  --trust-remote-code --served-model-name moonshotai/Kimi-K3.1-Pro
  --override-generation-config '{"temperature":1.0,"top_p":0.95}'
  --tensor-parallel-size 8 --load-format fastsafetensors
  --kv-cache-dtype fp8
  --mamba-ssm-cache-dtype "$SSM" --no-enable-flashinfer-autotune
  --attention-config '{"indexer_kv_dtype":"mxfp4"}'
  --additional-config '{"decode_backend":"latency_specialized"}'
  --max-num-batched-tokens "$MNBT" --max-num-seqs "$MAX_NUM_SEQS" --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GMU" --stream-interval 10 --disable-uvicorn-access-log
  --enable-auto-tool-choice --tool-call-parser kimi_k3 --reasoning-parser kimi_k3
  --enable-prompt-tokens-details --language-model-only --api-key "$VLLM_API_KEY"
  --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$CAP]}"
)
if [ "$PREFIX" = 1 ]; then ARGS+=(--enable-prefix-caching); else ARGS+=(--no-enable-prefix-caching); fi
if [ "$DCP" -gt 1 ]; then
  ARGS+=(--decode-context-parallel-size "$DCP" --dcp-comm-backend a2a --cp-kv-cache-interleave-size 1)
fi
if [ "$MODE" = ep ]; then
  ARGS+=(--enable-expert-parallel --moe-backend deep_gemm_mega_moe --prefill-schedule-interval "$PSI")
else
  # MODE=tp: leave --moe-backend on auto, as the recipe's b300_agentx preset does. Forcing flashinfer_trtllm fails on
  # B300 at startup: "No kernel found for the given options: mDtypeA: MxE2m1, mDtypeB: Bfloat16" (seen with this image).
  :
fi
if [ "$SPEC" = 1 ]; then
  # ReplaySSM (KDA state replay on rejected drafts) is only valid with speculative decoding on the V2 runner.
  # SPEC_AL=3.19 forces the acceptance length (the recipe's benchmark-only "synthetic" mode, for replayed traces whose
  # token content is synthetic so real acceptance cannot be measured). NEVER use it to serve or to measure accuracy.
  REJ='"rejection_sample_method":"block"'
  [ -n "${SPEC_AL:-}" ] && REJ="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":$SPEC_AL"
  ARGS+=(--use-replayssm --speculative-config "{\"model\":\"/models/Kimi-K3.1-Pro-DSpark\",\"num_speculative_tokens\":4,\"method\":\"dspark\",\"draft_sample_method\":\"probabilistic\",$REJ}")
fi
if [ "$OFFLOAD_GB" -gt 0 ]; then
  ARGS+=(--kv-transfer-config "{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use_per_rank\":$((OFFLOAD_GB*1000000000)),\"lazy_offload\":false}}")
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
# DETACH=1: run in the background (container survives the SSH session); follow with `docker logs -f $NAME`.
D=(); [ "${DETACH:-0}" = 1 ] && D=(-d)
# Persist JIT-compiled kernels (FlashInfer / CuTe-DSL, vLLM compile cache) across relaunches: the first launch
# of a layout compiles for several minutes, later launches reuse the cache. Lives on local NVMe.
CACHE=${CACHE:-/mnt/nvme/cache}; mkdir -p "$CACHE/flashinfer" "$CACHE/vllm"
exec docker run "${D[@]}" --name "$NAME" --gpus all --privileged --ipc=host -p "$PORT":8000 \
  -v "$MODELS":/models:ro -v "$CACHE/flashinfer":/root/.cache/flashinfer -v "$CACHE/vllm":/root/.cache/vllm \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 -e VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900 -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_USE_DIRECT_DCP_A2A=1 -e VLLM_USE_DIRECT_DCP_Q_GATHER=1 -e VLLM_USE_DIRECT_DCP_KV_GATHER=1 \
  -e VLLM_ALLREDUCE_USE_FLASHINFER=1 -e VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT="$SHARD_SE" \
  -e VLLM_USE_NCCL_SYMM_MEM=0 -e VLLM_ENABLE_GEMM_RS=0 -e TOKENSPEED_MLA_FP16_PARTIALS=0 \
  "$IMAGE" /models/Kimi-K3.1-Pro "${ARGS[@]}" "${EXTRA[@]}"
