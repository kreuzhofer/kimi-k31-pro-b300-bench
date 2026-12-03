# Kimi K3.1 Pro on one 8×B300 node: benchmark harness

Scripts and notes for serving Moonshot AI's **Kimi K3.1 Pro** with **vLLM** on a single node with eight
NVIDIA B300 GPUs, and for running throughput and latency benchmarks against it.

This repository contains **tooling only**. It does not contain benchmark results, and it makes no
performance claims. Run the scripts on your own hardware to get your own numbers.

## What is here

| Path | What |
|---|---|
| `docs/running.md` | Step-by-step: prepare the node, fetch the weights, start the server, run the benchmarks |
| `docs/configurations.md` | The server settings the scripts expose and what each one changes |
| `scripts/01-storage.sh` | Stripe blank local NVMe drives into one RAID0/XFS volume and move Docker onto it |
| `scripts/02-weights.sh` | Fetch weights from Hugging Face; optionally back them up to and restore them from a shared filesystem |
| `scripts/serve.sh` | Start the vLLM server in Docker with selectable layouts and memory settings |
| `scripts/bench.sh` | Fixed-length concurrency sweep with `vllm bench serve` |
| `scripts/experiment.sh` | Relaunch the server with one configuration, wait until ready, then sweep |
| `scripts/summarize.py` | Turn the sweep's JSON files into a Markdown table |
| `scripts/agentx.sh`, `scripts/agentx-sweep.sh` | Multi-turn agentic-coding workload using NVIDIA AIPerf and the public InferenceX AgentX dataset |

## Requirements

- A node with 8× NVIDIA B300 GPUs, NVIDIA driver 580 or newer, Docker and the NVIDIA Container Toolkit.
- About 1.6 TB of fast local storage for the model weights (the checkpoint is about 1.56 TB), more for the container image and caches.
- Python 3, `jq`, `mdadm`, `rsync` and `curl` on the host.
- Network access to Hugging Face and Docker Hub.

## Notice

- This project is independent. It is not affiliated with or endorsed by Moonshot AI, vLLM, NVIDIA or the
  InferenceX project. Product names are used only to describe what the scripts run.
- The model, the vLLM image, AIPerf and the benchmark dataset are third-party works under their own
  licences and terms. Read and follow them before use.
- The scripts change system state (RAID, filesystems, Docker configuration) and start a network service.
  Read them first and run them only on machines you own or administer. They are provided as is, without warranty.
- The scripts and docs in this repository are released under the MIT License (see `LICENSE`). That licence does
  not cover the third-party works listed above.
