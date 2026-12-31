#!/usr/bin/env python3
"""Removed flags must fail as unknown arguments before a model or GPU is needed."""
import os
import subprocess
import sys

CASES = [
    (["--route-tail-skip", "7", "--help"], "--route-tail-skip"),
    (["--route-prior", "1.5", "--help"], "--route-prior"),
    (["--relaxed-drafting", "--help"], "--relaxed-drafting"),
    (["--dump-final-r", "/tmp/final.r", "--help"], "--dump-final-r"),
    (["--expert-profile-save-every", "10", "--help"], "--expert-profile-save-every"),
    (["--embed-host", "--help"], "--embed-host"),
    (["--experts-mxfp8", "0", "--help"], "--experts-mxfp8"),
    (["--lm-head-fp8", "--help"], "--lm-head-fp8"),
    (["--mlp-nvfp4", "--help"], "--mlp-nvfp4"),
    (["--swizzle-cache-dir", "/tmp/swizzle", "--help"], "--swizzle-cache-dir"),
]


def run(engine, words):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    return subprocess.run([engine, *words], capture_output=True, text=True, timeout=30, env=env)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    engine = sys.argv[1]
    failures = []
    for words, flag in CASES:
        result = run(engine, words)
        expected = f"unknown argument: {flag}"
        if result.returncode != 2 or expected not in result.stderr:
            failures.append(f"{' '.join(words)}: exit={result.returncode} stderr={result.stderr[:240]!r}")
    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
        return 1
    print("removed_flags_test: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
