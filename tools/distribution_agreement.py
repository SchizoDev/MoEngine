#!/usr/bin/env python3
"""Do two engine builds agree on the next-token DISTRIBUTION, not just the argmax?

Two placements can pick different tokens and still be
the same model: the card's dp4a dot and the CPU's Q8_0 dot differ in the last bits, so a greedy pick near a
tie flips.  What settles it is the DISTRIBUTION.  If the two builds' next-token distributions agree closely
(a small KLD, the same top-1, a small gap between the top two), the answers are equally good and the token
difference is a tie-break, not a defect.

The engine's own stdin protocol takes the prompt as token ids and can report each generated token's logprob
and the row's likeliest tokens (logprobs=K), so both builds are asked the same question the same way and the
distributions are compared token by token.

Usage:
  python3 tools/distribution_agreement.py REF_BIN NEW_BIN --model FILE.pack --tokens-file F [--tokens N]
      [-- --engine args]
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path


def read_ids(path: Path) -> list[int]:
    text = path.read_text().strip()
    if "," in text:
        return [int(t) for t in text.replace("\n", ",").split(",") if t.strip()]
    return [int(t) for t in text.split()]


def run_one(binary: str, args: list[str], ids: list[int], tokens: int, top: int, log_path: Path) -> list[dict]:
    """One engine session: the prompt's token ids in, each generated token's logprob and top-N out."""
    err = open(log_path, "w")
    proc = subprocess.Popen([binary, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=err, text=True, bufsize=1)
    rows: list[dict] = []
    try:
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            return []
        proc.stdin.write(f"GEN {tokens} temperature=0 logprobs={top} {','.join(str(i) for i in ids)}\n")
        proc.stdin.flush()
        # the engine prints the logprobs on a P line and the token on a T line, one pair per generated token
        pending: dict | None = None
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("P "):
                # the fields are "<tok> <lp>" then the row's top-K as "<id>:<lp>"
                fields = line.split()[1:]
                alts = {}
                if fields:
                    alts[int(fields[0])] = float(fields[1])
                for f in fields[2:]:
                    if ":" in f:
                        tid, _, val = f.partition(":")
                        alts[int(tid)] = float(val)
                pending = {"alts": alts}
            elif line.startswith("T "):
                parts = line.split()
                tok = int(parts[1])
                alts = dict(pending["alts"]) if pending else {}
                lp = alts.get(tok, float("nan"))
                rows.append({"token": tok, "logprob": lp, "alts": alts})
                pending = None
            elif line.startswith("DONE"):
                break
            elif line.startswith("ERR"):
                print(f"the engine said: {line}", file=sys.stderr)
                return []
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=120)
    except (BrokenPipeError, subprocess.TimeoutExpired):
        return rows
    finally:
        if proc.poll() is None:
            proc.kill()
        err.close()
    return rows


def compare_distributions(ref: list[dict], new: list[dict]) -> dict:
    """Compare two engine runs' top-K logprob rows and return KL / top-1 / |dlogprob| summary."""
    kl, same_tok, gaps, max_dp = [], 0, [], 0.0
    shared_counts = []
    first_diff = None
    for r, n in zip(ref, new):
        pd = dict(r["alts"])
        pd.setdefault(r["token"], r["logprob"])
        qd = dict(n["alts"])
        qd.setdefault(n["token"], n["logprob"])
        if r["token"] == n["token"]:
            same_tok += 1
        elif first_diff is None:
            rs = sorted(pd.items(), key=lambda kv: -kv[1])
            ns = sorted(qd.items(), key=lambda kv: -kv[1])
            rgap = rs[0][1] - rs[1][1] if len(rs) > 1 else float("nan")
            ngap = ns[0][1] - ns[1][1] if len(ns) > 1 else float("nan")
            first_diff = (len(kl), r["token"], n["token"], rgap, ngap,
                          abs(pd.get(r["token"], 0.0) - pd.get(n["token"], 0.0)))
        rp = sorted(pd.values(), reverse=True)
        if len(rp) > 1:
            gaps.append(rp[0] - rp[1])
        shared = set(pd) & set(qd)
        shared_counts.append(len(shared))
        # P lines carry log-probabilities (<= 0). Exponentiate over ref's top-K plus a tail bucket
        # for probability mass outside top-K; if ref and new share zero tokens, KL is +inf.
        eps = 1e-12
        raw_p = {tok: math.exp(lp) for tok, lp in pd.items() if math.isfinite(lp)}
        raw_q = {tok: math.exp(lp) for tok, lp in qd.items() if math.isfinite(lp)}
        sum_p = sum(raw_p.values())
        sum_q = sum(raw_q.values())
        if not shared or sum_p <= 0.0 or sum_q <= 0.0:
            kl.append(float("inf"))
            continue
        tail_p = max(0.0, 1.0 - sum_p)
        tail_q = max(0.0, 1.0 - sum_q)
        norm_p = sum_p + tail_p
        norm_q = sum_q + tail_q
        k = 0.0
        mx = 0.0
        for tok, pk in raw_p.items():
            p_i = pk / norm_p
            q_i = max(raw_q.get(tok, 0.0) / norm_q, eps)
            if p_i > 0.0:
                k += p_i * math.log(p_i / q_i)
            if tok in qd and math.isfinite(pd[tok]) and math.isfinite(qd[tok]):
                mx = max(mx, abs(pd[tok] - qd[tok]))
        if tail_p > 0.0:
            p_t = tail_p / norm_p
            q_t = max(tail_q / norm_q, eps)
            k += p_t * math.log(p_t / q_t)
        kl.append(max(0.0, k))
        max_dp = max(max_dp, mx)
    n = len(kl)
    return {
        "steps": n,
        "shared_mean": sum(shared_counts) / n if n else 0.0,
        "shared_min": min(shared_counts) if shared_counts else 0,
        "first_diff": first_diff,
        "mean_kl": sum(kl) / n if n else float("inf"),
        "max_kl": max(kl) if kl else float("inf"),
        "max_dlogprob": max_dp,
        "same_tok": same_tok,
        "top1_rate": same_tok / n if n else 0.0,
        "gap_mean": sum(gaps) / len(gaps) if gaps else float("nan"),
        "gap_max": max(gaps) if gaps else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens-file", required=True)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--max-mean-kl", type=float, default=1e-3,
                    help="Fail (exit 1) when mean KL exceeds this threshold (<=0 disables)")
    ap.add_argument("--max-token-kl", type=float, default=5e-2,
                    help="Fail (exit 1) when max single-step KL exceeds this threshold (<=0 disables)")
    ap.add_argument("--min-top1", type=float, default=0.98,
                    help="Fail (exit 1) when argmax agreement falls below this fraction (<=0 disables)")
    a, extra = ap.parse_known_args()
    engine_args = [x for x in extra if x != "--"]
    args = ["--model", a.model, *engine_args]

    ids = read_ids(Path(a.tokens_file))
    import tempfile
    with tempfile.TemporaryDirectory(prefix="moengine-distagr") as tmp:
        scratch = Path(tmp)
        ref = run_one(a.ref, args, ids, a.tokens, a.top, scratch / "distagr-ref.err")
        if not ref:
            print("the reference engine gave nothing")
            return 2
        new = run_one(a.new, args, ids, a.tokens, a.top, scratch / "distagr-new.err")
        if not new:
            print("the new engine gave nothing")
            return 2
    if len(ref) != len(new):
        print(f"the two runs gave different lengths: {len(ref)} and {len(new)}")
        return 2

    res = compare_distributions(ref, new)
    n = res["steps"]
    print(f"the steps compared: {n}")
    print(f"the tokens each step's two distributions share: mean {res['shared_mean']:.1f}, min {res['shared_min']}")
    if res["first_diff"] is not None:
        step, rt, nt, rgap, ngap, dlp = res["first_diff"]
        print(f"the first step whose argmax differs: step {step} (ref token {rt}, new token {nt})")
        print(f"  the tie's margin there: ref {rgap:.4g}, new {ngap:.4g}")
        print(f"  the winner's logprob in the two builds: {dlp:.4g} apart")
    print(f"  the KLD: mean {res['mean_kl']:.4g}, max {res['max_kl']:.4g}")
    print(f"  the largest |dlogprob| over a shared token: {res['max_dlogprob']:.4g}")
    print(f"  the same argmax: {res['same_tok']}/{n} ({100.0*res['top1_rate']:.1f}%)")
    print(f"  the top-2 gap (how close the tie was): mean {res['gap_mean']:.4g}, max {res['gap_max']:.4g}")

    failures = []
    if a.max_mean_kl > 0 and res["mean_kl"] > a.max_mean_kl:
        failures.append(f"mean_kl={res['mean_kl']:.4g} > {a.max_mean_kl:.4g}")
    if a.max_token_kl > 0 and res["max_kl"] > a.max_token_kl:
        failures.append(f"max_kl={res['max_kl']:.4g} > {a.max_token_kl:.4g}")
    if a.min_top1 > 0 and res["top1_rate"] < a.min_top1:
        failures.append(f"top1_rate={res['top1_rate']:.4f} < {a.min_top1:.4f}")
    if failures:
        print(f"FAIL: {'; '.join(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
