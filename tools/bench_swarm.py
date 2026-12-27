#!/usr/bin/env python3
"""Realistic concurrent multi-user / agent-swarm benchmark for MoEngine (Issue #68).

Simulates:
  1. Mixed context depths (short 512-2K tool turns, mid 8K-16K coding sessions,
     and long 32K-64K+ reads) with shared system prompt prefixes.
  2. Staggered, randomized arrival & inter-turn client think/tool pauses.
  3. A KV-saturation concurrency ramp that monitors `/metrics` KV occupancy,
     reports aggregate tok/s, per-stream decode tok/s, TTFT p50/p95, ITL p95/p99,
     clean backpressure (429/503), and verifies zero unexpected SSD cache writes.

Standard library only (no external pip dependencies).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


SHARED_SYSTEM_PREFIX = (
    "You are a concise, deterministic systems engineering assistant. "
    "Follow repository invariants, verify every claim against source code, "
    "and produce minimal, accurate answers. "
) * 12


@dataclass
class TurnResult:
    agent_id: int
    turn: int
    profile: str
    prompt_chars: int
    ok: bool
    status: int
    ttft_s: float | None = None
    total_s: float = 0.0
    output_tokens: int = 0
    itl_s: list[float] = field(default_factory=list)
    error: str = ""


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (idx - lo)


def build_prompt_text(target_tokens: int, agent_id: int, turn: int) -> str:
    # Approximate ~4 chars per token with deterministic unique tail so prefix sharing
    # applies to the system prompt while per-agent context stays distinct.
    body_words = max(8, target_tokens // 2)
    filler = f"agent{agent_id} turn{turn} context block "
    repeats = max(1, (body_words * 4) // len(filler))
    return (filler * repeats)[: max(32, target_tokens * 4)]


def scrape_kv_utilization(base_url: str, api_key: str = "") -> float | None:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/metrics?format=prometheus")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    for name in ("moengine_kv_pool_utilization_ratio", "moengine_kv_utilization_ratio"):
        m = re.search(rf"^{name}\{{[^}}]*\}}\s+([0-9eE.+_-]+)", text, re.MULTILINE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return None


def run_streaming_turn(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    agent_id: int,
    turn: int,
    profile: str,
    api_key: str = "",
    timeout_s: float = 120.0,
) -> TurnResult:
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    itl: list[float] = []
    out_chunks = 0
    prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and obj.get("error"):
                    err_obj = obj["error"]
                    err_msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
                    return TurnResult(
                        agent_id=agent_id,
                        turn=turn,
                        profile=profile,
                        prompt_chars=prompt_chars,
                        ok=False,
                        status=status,
                        error=err_msg,
                    )
                choices = obj.get("choices") or []
                if not choices:
                    continue
                if choices[0].get("finish_reason") == "error":
                    return TurnResult(
                        agent_id=agent_id,
                        turn=turn,
                        profile=profile,
                        prompt_chars=prompt_chars,
                        ok=False,
                        status=status,
                        error="stream finished with finish_reason=error",
                    )
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    elif prev_tok_t is not None:
                        itl.append(now - prev_tok_t)
                    prev_tok_t = now
                    out_chunks += 1
        t1 = time.perf_counter()
        return TurnResult(
            agent_id=agent_id,
            turn=turn,
            profile=profile,
            prompt_chars=prompt_chars,
            ok=True,
            status=status,
            ttft_s=(first_tok_t - t0) if first_tok_t is not None else (t1 - t0),
            total_s=t1 - t0,
            output_tokens=max(out_chunks, 1),
            itl_s=itl,
        )
    except urllib.error.HTTPError as e:
        t1 = time.perf_counter()
        return TurnResult(
            agent_id=agent_id,
            turn=turn,
            profile=profile,
            prompt_chars=prompt_chars,
            ok=False,
            status=e.code,
            total_s=t1 - t0,
            error=str(e),
        )
    except Exception as e:
        t1 = time.perf_counter()
        return TurnResult(
            agent_id=agent_id,
            turn=turn,
            profile=profile,
            prompt_chars=prompt_chars,
            ok=False,
            status=0,
            total_s=t1 - t0,
            error=str(e),
        )


def run_agent_session(
    base_url: str,
    model: str,
    agent_id: int,
    profile_name: str,
    target_tokens: int,
    turns: int,
    max_tokens: int,
    stagger_s: float,
    think_ms: tuple[int, int],
    seed: int,
    api_key: str,
    timeout_s: float,
) -> list[TurnResult]:
    rng = random.Random(seed + agent_id * 1009)
    if stagger_s > 0:
        time.sleep(rng.uniform(0.0, stagger_s))
    messages = [{"role": "system", "content": SHARED_SYSTEM_PREFIX}]
    results: list[TurnResult] = []
    for turn in range(turns):
        if turn > 0 and think_ms[1] > 0:
            time.sleep(rng.uniform(think_ms[0], think_ms[1]) / 1000.0)
        turn_tokens = target_tokens if turn == 0 else max(64, target_tokens // 4)
        messages.append({"role": "user", "content": build_prompt_text(turn_tokens, agent_id, turn)})
        res = run_streaming_turn(
            base_url=base_url,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            agent_id=agent_id,
            turn=turn,
            profile=profile_name,
            api_key=api_key,
            timeout_s=timeout_s,
        )
        results.append(res)
        if not res.ok:
            break
        messages.append({"role": "assistant", "content": "Acknowledged."})
    return results


def snapshot_bcs_files(directory: Path | None) -> set[str]:
    if directory is None or not directory.exists():
        return set()
    return {str(p) for p in directory.rglob("*.bcs")}


def run_stage(
    base_url: str,
    model: str,
    concurrency: int,
    profiles: list[tuple[str, int]],
    turns: int,
    max_tokens: int,
    stagger_s: float,
    think_ms: tuple[int, int],
    seed: int,
    api_key: str,
    timeout_s: float,
) -> dict:
    t0 = time.perf_counter()
    all_results: list[TurnResult] = []
    peak_kv = scrape_kv_utilization(base_url, api_key) or 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = []
        for idx in range(concurrency):
            pname, ptoks = profiles[idx % len(profiles)]
            futs.append(
                pool.submit(
                    run_agent_session,
                    base_url,
                    model,
                    idx,
                    pname,
                    ptoks,
                    turns,
                    max_tokens,
                    stagger_s,
                    think_ms,
                    seed,
                    api_key,
                    timeout_s,
                )
            )
        for fut in concurrent.futures.as_completed(futs):
            all_results.extend(fut.result())
            kv = scrape_kv_utilization(base_url, api_key)
            if kv is not None and kv > peak_kv:
                peak_kv = kv

    wall_s = max(time.perf_counter() - t0, 1e-6)
    ok_res = [r for r in all_results if r.ok]
    backpressure = [r for r in all_results if r.status in (429, 503)]
    hard_errors = [r for r in all_results if not r.ok and r.status not in (429, 503)]
    ttfts = [r.ttft_s for r in ok_res if r.ttft_s is not None]
    itls = [x for r in ok_res for x in r.itl_s]
    total_out = sum(r.output_tokens for r in ok_res)
    per_stream_tps = [r.output_tokens / max(r.total_s, 1e-6) for r in ok_res]

    return {
        "concurrency": concurrency,
        "wall_s": round(wall_s, 4),
        "turns_ok": len(ok_res),
        "turns_backpressure": len(backpressure),
        "turns_error": len(hard_errors),
        "output_tokens": total_out,
        "aggregate_tok_s": round(total_out / wall_s, 2),
        "stream_tok_s_p50": round(percentile(per_stream_tps, 50), 2),
        "ttft_p50_ms": round(percentile(ttfts, 50) * 1000.0, 2),
        "ttft_p95_ms": round(percentile(ttfts, 95) * 1000.0, 2),
        "itl_p95_ms": round(percentile(itls, 95) * 1000.0, 2),
        "itl_p99_ms": round(percentile(itls, 99) * 1000.0, 2),
        "peak_kv_utilization_ratio": round(peak_kv, 4),
    }


def parse_profiles(spec: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, toks = item.partition(":")
        if not sep:
            raise ValueError(f"invalid profile {item!r}; expected NAME:TOKENS")
        out.append((name.strip(), int(toks.strip())))
    if not out:
        raise ValueError("at least one profile is required")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="MoEngine server base URL")
    ap.add_argument("--model", default="moengine", help="model name/alias")
    ap.add_argument("--api-key", default="", help="optional Bearer API key")
    ap.add_argument("--ramp", default="1,2,4,8", help="comma-separated concurrency ramp stages")
    ap.add_argument(
        "--profiles",
        default="short:1024,mid:8192,long:32768",
        help="comma-separated NAME:TOKENS context depth profiles (default: short:1024,mid:8192,long:32768)",
    )
    ap.add_argument("--turns", type=int, default=2, help="turns per agent session")
    ap.add_argument("--max-tokens", type=int, default=128, help="max_tokens per turn")
    ap.add_argument("--stagger-s", type=float, default=0.5, help="max randomized arrival stagger in seconds")
    ap.add_argument("--think-min-ms", type=int, default=50, help="min inter-turn client think/tool pause (ms)")
    ap.add_argument("--think-max-ms", type=int, default=250, help="max inter-turn client think/tool pause (ms)")
    ap.add_argument("--seed", type=int, default=42, help="PRNG seed for reproducible arrival/think jitter")
    ap.add_argument("--timeout-s", type=float, default=120.0, help="per-turn HTTP timeout in seconds")
    ap.add_argument("--check-no-ssd-dir", default="", help="optional directory to assert 0 new .bcs files written")
    ap.add_argument("--json-out", default="", help="optional path to write JSON report")
    args = ap.parse_args(argv)

    profiles = parse_profiles(args.profiles)
    stages = [int(x.strip()) for x in args.ramp.split(",") if x.strip()]
    ssd_dir = Path(args.check_no_ssd_dir) if args.check_no_ssd_dir else None
    before_bcs = snapshot_bcs_files(ssd_dir)

    report = {
        "url": args.url,
        "model": args.model,
        "profiles": profiles,
        "turns": args.turns,
        "max_tokens": args.max_tokens,
        "stages": [],
        "new_ssd_bcs_files": 0,
    }
    hard_err_total = 0
    for c in stages:
        st = run_stage(
            base_url=args.url,
            model=args.model,
            concurrency=c,
            profiles=profiles,
            turns=args.turns,
            max_tokens=args.max_tokens,
            stagger_s=args.stagger_s,
            think_ms=(args.think_min_ms, args.think_max_ms),
            seed=args.seed,
            api_key=args.api_key,
            timeout_s=args.timeout_s,
        )
        report["stages"].append(st)
        hard_err_total += st["turns_error"]

    after_bcs = snapshot_bcs_files(ssd_dir)
    new_bcs = sorted(after_bcs - before_bcs)
    report["new_ssd_bcs_files"] = len(new_bcs)

    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")

    if hard_err_total > 0 or len(new_bcs) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
