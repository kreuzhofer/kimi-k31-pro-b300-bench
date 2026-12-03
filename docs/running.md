# Running the benchmarks

All commands run on the GPU host unless noted. The scripts assume local NVMe is mounted at `/mnt/nvme`.
Override paths and ports with the environment variables documented at the top of each script.

## 1. Prepare the node

1. **Local storage (optional but recommended).** Weights are about 1.56 TB, so a striped NVMe volume loads far faster
   than a network disk. From your workstation:

   ```bash
   ssh USER@HOST 'sudo bash -s' < scripts/01-storage.sh
   ```

   The script uses only **blank** NVMe drives (no signatures, not mounted, not in an array) and skips anything else.
   RAID0 has no redundancy: keep only re-creatable data on it. Local NVMe may be wiped when a cloud instance is
   stopped and started; the script is safe to re-run afterwards.
2. **Copy this repository to the host** (for example with `rsync -a ./ USER@HOST:~/bench/`) and work from its root.
3. **Create an API key file.** The server refuses to start without a key, and the scripts read it from a file so it never
   appears in shell history:

   ```bash
   umask 077; openssl rand -hex 32 > ~/.vllm_api_key
   ```

   Never commit this file or publish the server's command line: container arguments contain the key.

## 2. Get the weights

```bash
python3 -m venv ~/venv-hf && ~/venv-hf/bin/pip install -U "huggingface_hub[cli]" hf_xet
./scripts/02-weights.sh fetch
```

This downloads the model and the speculative-decoding drafter into `/mnt/nvme/models`. If you have a persistent shared
filesystem, `02-weights.sh backup` and `restore` copy the weights to and from it with parallel streams (single-stream
writes to network filesystems are often slow).

## 3. Start the server

```bash
VLLM_API_KEY=$(cat ~/.vllm_api_key) DETACH=1 ./scripts/serve.sh
docker logs -f vllm-k31        # wait for "Application startup complete"
curl -s -H "Authorization: Bearer $(cat ~/.vllm_api_key)" localhost:8000/v1/models
```

The first start compiles kernels and can take many minutes. Compiled kernels are cached under `/mnt/nvme/cache`, so later
starts are faster. See [configurations.md](configurations.md) for the knobs (`MODE`, `DCP`, `MAX_NUM_SEQS`, `SPEC`, ...).

Do not expose the port to the internet without the API key, and prefer a firewall or tunnel as well.

## 4. Fixed-length sweeps

`bench.sh` runs `vllm bench serve` inside the container against localhost (no network in the measurement) with random prompts
of exact lengths and a forced output length:

```bash
ISL=1024 OSL=1024 CONC="1 16 64 256" TAG=my-config ./scripts/bench.sh
ISL=8192 OSL=1024 CONC="1 16 64 256" TAG=my-config ./scripts/bench.sh
python3 scripts/summarize.py /mnt/nvme/bench
```

Each point sends `NP_MULT` (default 4) requests per concurrency slot, at least 16, after 8 warm-up requests. Results are
JSON files under `/mnt/nvme/bench/TAG/ISL-OSL/cN.json`, and finished points are skipped, so an interrupted sweep resumes.
Repeat a point to see your run-to-run noise before you draw conclusions from small differences.

To compare server configurations, let `experiment.sh` relaunch the server, record its startup facts and sweep in one go:

```bash
./scripts/experiment.sh ep-dcp8 'MODE=ep DCP=8 MAX_NUM_SEQS=256' 1024:1024:16,64,256 8192:1024:16,64,256
./scripts/experiment.sh tp-dcp8 'MODE=tp DCP=8 MAX_NUM_SEQS=256' 1024:1024:16,64,256 8192:1024:16,64,256
```

`server.txt` in each result folder holds the server arguments (with the key redacted) and selected startup log lines,
such as the memory budget and the cache size.

## 5. Agentic workload (AgentX)

This replays recorded multi-turn coding-agent sessions with NVIDIA AIPerf. Concurrency means live sessions. Start the server at
the model's full context with prefix caching on, install AIPerf, then run:

```bash
python3 -m venv ~/venv-aiperf && ~/venv-aiperf/bin/pip install aiperf     # we used the 0.14 series
VLLM_API_KEY=$(cat ~/.vllm_api_key) DETACH=1 MAX_NUM_SEQS=64 MAX_MODEL_LEN=1048576 ./scripts/serve.sh
./scripts/agentx-sweep.sh my-config "4 16 32 64" 900
```

The scenario requires at least 900 seconds per point; shorter runs need `UNSAFE=1` and are only for smoke tests. The runner
exports just the summary files and refuses to copy them if they contain the API key, because AIPerf records its command line.
Check the exported files yourself before you share them.

## 6. Reading results

- **Output tokens per second** is node-wide throughput. Divide by 8 for per-GPU.
- **TTFT** is time to first token; **TPOT** is time per output token after the first. `1000 / TPOT` is the speed one request sees.
- Compare configurations at equal concurrency and equal prompt shape, and say which workload a number came from.
- Fixed-length random prompts are not production traffic. Treat results as a property of that workload, not of the node in general.
- With `SPEC=1` and `SPEC_AL` set, the drafter's acceptance rate is forced. That mode exists only for replayed traces and says
  nothing about real acceptance or output quality. Never serve with it.
