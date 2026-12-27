#!/usr/bin/env python3
"""Native parser regressions for numeric, alias and unsupported vLLM flags, with no model and no GPU.

usage: vram_budget_flag_test.py <moengine engine binary>

Bad values and unsupported canonical options name the flag on stderr and exit 2 while parsing. Good cases parse and
then --help ends the run with 0 before any model or GPU is touched.
"""
import os
import subprocess
import sys

BAD = [
    (["--expert-cache-min-gib", "-1"], "--expert-cache-min-gib"),
    (["--expert-cache-min-gib", "abc"], "--expert-cache-min-gib"),
    (["--expert-cache-min-gib", "nan"], "--expert-cache-min-gib"),
    (["--expert-cache-min-gib", "inf"], "--expert-cache-min-gib"),
    (["--expert-cache-min-gib", "2000"], "--expert-cache-min-gib"),
    (["--kv-vram-max-gib", "-0.5"], "--kv-vram-max-gib"),
    (["--kv-vram-max-gib", "abc"], "--kv-vram-max-gib"),
    (["--kv-vram-max-gib", "2000"], "--kv-vram-max-gib"),
    (["--max-model-len", "12junk"], "--max-model-len"),
    (["--max-context", "0"], "--max-context"),
    (["--max-num-seqs", "-1"], "--max-num-seqs"),
    (["--max-running", "1.5"], "--max-running"),
    (["--tensor-parallel-size", "2"], "--tensor-parallel-size"),
    (["--tool-call-parser", "hermes"], "--tool-call-parser"),
    (["--reasoning-parser", "default"], "--reasoning-parser"),
    (["--kv-cache-memory-bytes", "1024"], "--kv-cache-memory-bytes"),
    (["--max-num-batched-tokens", "8192"], "--max-num-batched-tokens"),
    (["--kv-offloading-backend", "native"], "--kv-offloading-backend"),
    (["--kv-offloading-backend", "/tmp/disk"], "--conversation-cache-dir"),
    (["--kv-offloading-size", "4096"], "--conversation-cache-disk-mib"),
    (["--ram-utilization", "0.05"], "--ram-utilization"),
    (["--ram-utilization", "0.96"], "--ram-utilization"),
    (["--ram-utilization", "abc"], "--ram-utilization"),
    (["--ram-utilization", "nan"], "--ram-utilization"),
    (["--ram-utilization", "inf"], "--ram-utilization"),
    (["--ram-utilization", "0.80", "--ram-reserve-mib", "4096"], "--ram-utilization"),
]
GOOD = [
    ["--expert-cache-min-gib", "8", "--help"],
    ["--expert-cache-min-gib", "0", "--help"],
    ["--kv-vram-max-gib", "4.5", "--help"],
    ["--kv-vram-max-gib", "0", "--help"],
    ["--max-model-len", "8192", "--max-context", "16384", "--help"],
    ["--max-num-seqs", "0", "--help"],
    ["--kv-max-mib", "1024", "--kv-vram-max-gib", "0", "--help"],
    ["--kv-pool-cap-mib", "1024", "--help"],
    ["--disable-prefix-caching", "--help"],
    ["--no-greedy", "--help"],
    ["--ram-utilization", "0.80", "--help"],
    ["--ram-utilization", "0.80", "--conversation-cache-mib", "0", "--help"],
]


def run(engine, words):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}   # behave as a box with no GPU: parsing must decide
    return subprocess.run([engine, *words], capture_output=True, text=True, timeout=30, env=env)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    engine = sys.argv[1]
    fails = []
    for words, flag in BAD:
        r = run(engine, words)
        if r.returncode != 2 or flag not in r.stderr:
            fails.append(f"{' '.join(words)}: exit={r.returncode} stderr={r.stderr[:200]!r}")
    for words in GOOD:
        r = run(engine, words)
        if r.returncode != 0:
            fails.append(f"{' '.join(words)}: exit={r.returncode} stderr={r.stderr[:200]!r}")
    if fails:
        for f in fails:
            print(f"FAIL {f}")
        return 1
    print("vram_budget_flag_test: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
