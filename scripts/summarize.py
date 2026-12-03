#!/usr/bin/env python3
"""Summarise `vllm bench serve` JSON results into a Markdown table.
Usage: summarize.py RESULTS_DIR [--gpus 8]   (walks RESULTS_DIR/<tag>/<ISL>-<OSL>/c<N>.json)"""
import argparse, glob, json, os, re

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--gpus", type=int, default=8)
a = ap.parse_args()

rows = []
for p in glob.glob(os.path.join(a.root, "*", "*", "c*.json")):
    d = json.load(open(p))
    parts = p.split(os.sep)
    tag, shape, c = parts[-3], parts[-2], int(re.search(r"c(\d+)", parts[-1]).group(1))
    out = d.get("output_throughput", 0.0)
    tpot = d.get("median_tpot_ms") or 0.0
    rows.append((tag, shape, c, d.get("completed", 0), d.get("failed", d.get("num_failed", 0)), out,
                 out / a.gpus, d.get("total_token_throughput", 0.0),
                 d.get("median_ttft_ms", 0.0), d.get("p99_ttft_ms", 0.0), tpot,
                 d.get("p99_tpot_ms", 0.0), (1000.0 / tpot) if tpot else 0.0))
rows.sort()
print("| tag | ISL-OSL | conc | ok | fail | out tok/s | out tok/s/GPU | total tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | tok/s/user |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| {} | {} | {} | {} | {} | {:.0f} | {:.0f} | {:.0f} | {:.0f} | {:.0f} | {:.1f} | {:.1f} | {:.1f} |".format(*r))
