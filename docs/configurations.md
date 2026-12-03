# Server configurations

`scripts/serve.sh` wraps one `docker run` of the vLLM image and exposes these environment variables. Read the script for the
exact flags. Defaults are shown first.

| Variable | Values | What it changes |
|---|---|---|
| `MODE` | `ep` / `tp` | `ep`: tensor-parallel attention with expert-parallel MoE (`--enable-expert-parallel`, MegaMoE backend). `tp`: tensor-parallel for everything; the MoE backend is left on automatic. |
| `DCP` | `8` / `1` | Decode context parallelism. With 8, each GPU holds a slice of every sequence's attention cache, which makes the attention cache pool much larger. `1` disables it. |
| `MAX_NUM_SEQS` | `128` | Upper bound on sequences scheduled at once. Also sizes the CUDA-graph capture list. |
| `MAX_MODEL_LEN` | `131072` | Context limit. Use `1048576` for the full 1M context (needed for AgentX). |
| `MNBT` | `16384` | `--max-num-batched-tokens`: tokens processed per scheduler step, i.e. the prefill chunk budget. |
| `PSI` | `8` | `--prefill-schedule-interval` (only with `MODE=ep`). |
| `PREFIX` | `1` / `0` | Prefix caching. Leave on for workloads that repeat prompt prefixes. |
| `GMU` | `0.95` | `--gpu-memory-utilization`: fraction of each GPU's memory vLLM may use. |
| `SHARD_SE` | `0` / `1` | `VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT`: shard the shared-expert weights across GPUs instead of replicating them, freeing memory per GPU. |
| `SSM` | `float32` | Data type of the linear-attention recurrent state. Lower precision shrinks it, but check output quality before using it. |
| `SPEC` | `0` / `1` | Speculative decoding with the DSpark drafter (4 draft tokens). |
| `SPEC_AL` | unset | With `SPEC=1`: force the acceptance length. Benchmark-only synthetic mode; never use for serving or accuracy work. |
| `OFFLOAD_GB` | `0` | Host-RAM KV-cache offload per GPU rank, in GB. `8 × N` must fit in host memory. |
| `PORT`, `NAME` | `8000`, `vllm-k31` | Host port and container name. |

Notes:

- **Sequence capacity.** This model keeps a fixed-size recurrent state per sequence in addition to the attention cache, so
  the maximum number of concurrently running sequences depends on memory left after weights, not only on context length.
  The server log reports the memory budget and cache size at startup; `experiment.sh` saves those lines in `server.txt`.
  Check them whenever you change `GMU`, `SHARD_SE` or `SSM`.
- **Memory headroom.** Raising `GMU` leaves less slack for activations and kernels. Raise it in small steps and watch for
  out-of-memory errors under load.
- **Pinned image.** `serve.sh` pins the vLLM image by digest. Newer builds may behave differently; re-validate after changing it.
- **Startup warning.** A `CUDA_ERROR_NOT_PERMITTED` message may appear once per GPU rank at startup on some virtualised nodes.
  In our runs the server worked normally.
