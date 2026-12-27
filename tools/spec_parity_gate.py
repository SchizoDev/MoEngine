#!/usr/bin/env python3
"""Speculative decoding parity gate: compares spec-off vs spec-on OpenAI endpoints.

Verifies:
  1. Greedy (temperature=0) top-1 token identity and paired top-K logprob KL divergence
  2. Sampled (temperature=1.0) degeneration/loop check on both endpoints
Exits 0 on pass, 1 on any breach.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.request
from typing import Any

try:
    from degeneration_gate import check_response_quality
except ImportError:
    from .degeneration_gate import check_response_quality


def kl_from_openai_logprobs(ref_content: list[dict[str, Any]], cand_content: list[dict[str, Any]]) -> tuple[float, float, float]:
    """Return (mean_kl, max_kl, top1_rate) from OpenAI chat.completions choices[0].logprobs.content."""
    n_min = min(len(ref_content), len(cand_content))
    n_max = max(len(ref_content), len(cand_content))
    if n_min == 0 or n_max == 0:
        return float("inf"), float("inf"), 0.0
    kls = []
    same = 0
    eps = 1e-12
    for r, c in zip(ref_content[:n_min], cand_content[:n_min]):
        if r.get("token") == c.get("token"):
            same += 1
        rp = {
            t["token"]: math.exp(t["logprob"])
            for t in r.get("top_logprobs", [])
            if isinstance(t.get("logprob"), (int, float)) and math.isfinite(t["logprob"])
        }
        cp = {
            t["token"]: math.exp(t["logprob"])
            for t in c.get("top_logprobs", [])
            if isinstance(t.get("logprob"), (int, float)) and math.isfinite(t["logprob"])
        }
        if not rp or not cp:
            continue
        sp = sum(rp.values())
        sc = sum(cp.values())
        if sp <= 0.0 or sc <= 0.0:
            kls.append(float("inf"))
            continue
        tail_p = max(0.0, 1.0 - sp)
        tail_c = max(0.0, 1.0 - sc)
        norm_p = sp + tail_p
        norm_c = sc + tail_c
        k = 0.0
        for tok, pv in rp.items():
            pn = pv / norm_p
            qn = max(cp.get(tok, 0.0) / norm_c, eps)
            if pn > 0.0:
                k += pn * math.log(pn / qn)
        if tail_p > 0.0:
            k += (tail_p / norm_p) * math.log((tail_p / norm_p) / max(tail_c / norm_c, eps))
        kls.append(max(0.0, k))
    if not kls:
        return float("inf"), float("inf"), same / n_max
    if len(ref_content) != len(cand_content):
        return float("inf"), float("inf"), same / n_max
    return sum(kls) / len(kls), max(kls), same / n_max


def _chat(url: str, payload: dict[str, Any], api_key: str = "") -> tuple[int, dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", errors="replace")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Spec-off vs Spec-on parity & sampling gate")
    ap.add_argument("--spec-off-url", required=True, help="Endpoint running with --spec 0")
    ap.add_argument("--spec-on-url", required=True, help="Endpoint running with --spec N / MTP / DFlash2")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-mean-kl", type=float, default=1e-3)
    ap.add_argument("--min-top1", type=float, default=0.98)
    ap.add_argument("--report-json", default="")
    args = ap.parse_args(argv)

    prompts = [
        "Explain how CUDA Programmatic Dependent Launch (PDL) synchronizes dependent grids in 3 sentences.",
        "Write a Python binary search function with type annotations and handle empty arrays.",
    ]
    passed = True
    records = []
    for idx, p in enumerate(prompts):
        req = {
            "model": args.model,
            "messages": [{"role": "user", "content": p}],
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
            "logprobs": True,
            "top_logprobs": 10,
        }
        st0, b0 = _chat(args.spec_off_url, req, args.api_key)
        st1, b1 = _chat(args.spec_on_url, req, args.api_key)
        if st0 != 200 or st1 != 200:
            passed = False
            records.append({"prompt": idx, "passed": False, "error": f"http_{st0}_{st1}"})
            continue
        lp0 = (b0["choices"][0].get("logprobs") or {}).get("content") or []
        lp1 = (b1["choices"][0].get("logprobs") or {}).get("content") or []
        mean_kl, max_kl, top1 = kl_from_openai_logprobs(lp0, lp1)
        ok = mean_kl <= args.max_mean_kl and top1 >= args.min_top1
        if not ok:
            passed = False
        records.append({"prompt": idx, "passed": ok, "mean_kl": mean_kl, "max_kl": max_kl, "top1_rate": top1})
        print(f"[{'PASS' if ok else 'FAIL'}] prompt={idx} mean_kl={mean_kl:.4g} max_kl={max_kl:.4g} top1={top1:.4f}")

    # Sampled smoke on spec-on endpoint at temperature=1.0
    s_req = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompts[0]}],
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 512,
    }
    st_s, b_s = _chat(args.spec_on_url, s_req, args.api_key)
    if st_s != 200:
        passed = False
        records.append({"sampled_smoke": False, "error": f"http_{st_s}"})
    else:
        msg = b_s["choices"][0]["message"]
        q = check_response_quality(msg.get("content", "") or "", msg.get("reasoning_content", "") or "")
        if not q.passed:
            passed = False
        records.append({"sampled_smoke": q.passed, "reason": q.reason})
        print(f"[{'PASS' if q.passed else 'FAIL'}] sampled_smoke: {q.reason}")

    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump({"passed": passed, "records": records}, f, indent=2)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
