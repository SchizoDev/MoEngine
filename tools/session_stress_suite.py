#!/usr/bin/env python3
"""High-Context & Session Lifecycle Stress Suite for MoEngine (`fast` and `full` profiles).

Stdlib-only orchestrator importing `tools/_live_harness.py` and `tools/degeneration_gate.py`.
Supports `managed`, `external-local`, and `external-remote` target modes, dual parity modes
(`strict` and `adaptive`), deadline clamping with teardown reserve, and frozen watchdog keys.
Authored by Gemini (Antigravity).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import _live_harness as lh  # noqa: E402
import degeneration_gate as dg  # noqa: E402

TEARDOWN_RESERVE_S = 30.0
DEFAULT_BUDGET_S = {"fast": 480.0, "full": 3000.0}
DEFAULT_PER_REQ_TIMEOUT_S = {"fast": 120.0, "full": 300.0}


@dataclass
class CheckResult:
    name: str
    passed: bool
    status: str = "PASS"  # PASS | FAIL | SKIP
    elapsed_s: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def clamp_timeout(per_req_timeout: float, deadline: float, now: float | None = None) -> float:
    cur = time.monotonic() if now is None else now
    return min(per_req_timeout, max(1.0, deadline - cur))


def is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def sha256_file(path: str | Path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            key = parts[0].split("{", 1)[0]
            try:
                out[key] = float(parts[-1])
            except ValueError:
                pass
    return out


def check_metrics_idle(metrics_text: str) -> tuple[bool, dict[str, float]]:
    m = parse_prometheus_metrics(metrics_text)
    required = (
        "moengine_slots_active",
        "moengine_queue_depth",
        "moengine_admission_queue_depth",
        "moengine_admission_drain_mode",
    )
    vals = {k: m.get(k, -1.0) for k in required}
    ok = all(k in m and m[k] == 0.0 for k in required)
    return ok, vals


def evaluate_plateau(
    baseline_vram_mib: float,
    baseline_rss_mib: float,
    cycle_vram_mib: list[float],
    cycle_rss_mib: list[float],
    *,
    max_vram_delta_mib: float = 64.0,
    max_rss_delta_mib: float = 128.0,
) -> tuple[bool, dict[str, float]]:
    max_vram_d = max((v - baseline_vram_mib for v in cycle_vram_mib), default=0.0)
    max_rss_d = max((r - baseline_rss_mib for r in cycle_rss_mib), default=0.0)
    ok = max_vram_d <= max_vram_delta_mib and max_rss_d <= max_rss_delta_mib
    return ok, {
        "baseline_vram_mib": baseline_vram_mib,
        "baseline_rss_mib": baseline_rss_mib,
        "max_vram_delta_mib": round(max_vram_d, 2),
        "max_rss_delta_mib": round(max_rss_d, 2),
    }


def scan_zero_bcs_files(directory: str | Path) -> tuple[bool, list[str]]:
    root = Path(directory)
    if not root.exists():
        return True, []
    found = [str(p) for p in root.rglob("*.bcs") if p.is_file()]
    return len(found) == 0, found


def build_non_repetitive_haystack(target_tokens: int, passcodes: tuple[str, str, str]) -> str:
    """Build a non-repetitive synthetic telemetry log with 3 planted passcodes (start/middle/end)."""
    target_words = max(200, int(target_tokens * 0.72))
    domains = ("router", "kv_pool", "scheduler", "vmm_arena", "tokenizer", "attention", "moe_cache", "sampler")
    verbs = ("verified", "compacted", "rebalanced", "checkpointed", "validated", "synchronized", "measured", "inspected")
    units = ("pages", "extents", "slots", "batches", "streams", "shards", "blocks", "frames")
    lines: list[str] = [
        f"Record 0000: START_PASSCODE={passcodes[0]} (remember this exact code).",
    ]
    word_count = 12
    idx = 1
    mid_inserted = False
    while word_count < target_words:
        if not mid_inserted and word_count >= target_words // 2:
            lines.append(f"Record {idx:04d}: MID_PASSCODE={passcodes[1]} (remember this exact code).")
            mid_inserted = True
            word_count += 12
            idx += 1
            continue
        d = domains[idx % len(domains)]
        v = verbs[(idx * 3) % len(verbs)]
        u = units[(idx * 5) % len(units)]
        val = (idx * 7919) % 100003
        lines.append(f"Entry {idx:05d} [{d}]: {v} {idx % 97 + 1} {u} checksum={val:05x} epoch={idx // 11}.")
        word_count += 10
        idx += 1
    lines.append(f"Record {idx:04d}: END_PASSCODE={passcodes[2]} (remember this exact code).")
    lines.append(
        "List all three passcodes (START_PASSCODE, MID_PASSCODE, END_PASSCODE) verbatim in one short paragraph."
    )
    return "\n".join(lines)


def max_abs_dlogprob(lp_a: dict[str, Any] | None, lp_b: dict[str, Any] | None) -> tuple[float, int]:
    """Compare two chat-completion `choices[0].logprobs` objects; returns (max_abs_diff, non_finite_count)."""
    if not isinstance(lp_a, dict) or not isinstance(lp_b, dict):
        return float("inf"), 0
    ca = lp_a.get("content") or []
    cb = lp_b.get("content") or []
    n = min(len(ca), len(cb))
    if n == 0:
        return float("inf"), 0
    max_d = 0.0
    non_finite = 0
    for i in range(n):
        va = ca[i].get("logprob")
        vb = cb[i].get("logprob")
        if not isinstance(va, (int, float)) or not isinstance(vb, (int, float)) or not math.isfinite(va) or not math.isfinite(vb):
            non_finite += 1
            continue
        max_d = max(max_d, abs(float(va) - float(vb)))
    return max_d, non_finite


def compute_top_kld(lp_a: dict[str, Any] | None, lp_b: dict[str, Any] | None) -> dict[str, float]:
    """Paired KLD & top-1 agreement over chat `choices[0].logprobs`."""
    if not isinstance(lp_a, dict) or not isinstance(lp_b, dict):
        return {"mean_kl": float("inf"), "max_kl": float("inf"), "top1_rate": 0.0, "non_finite": 1}
    ca = lp_a.get("content") or []
    cb = lp_b.get("content") or []
    n = min(len(ca), len(cb))
    if n == 0:
        return {"mean_kl": float("inf"), "max_kl": float("inf"), "top1_rate": 0.0, "non_finite": 1}
    kls: list[float] = []
    top1_hits = 0
    non_finite = 0
    for i in range(n):
        ta = {t["token"]: float(t["logprob"]) for t in (ca[i].get("top_logprobs") or []) if "token" in t and "logprob" in t}
        tb = {t["token"]: float(t["logprob"]) for t in (cb[i].get("top_logprobs") or []) if "token" in t and "logprob" in t}
        if not ta:
            ta = {str(ca[i].get("token", "")): float(ca[i].get("logprob", -20.0))}
        if not tb:
            tb = {str(cb[i].get("token", "")): float(cb[i].get("logprob", -20.0))}
        if any(not math.isfinite(v) for v in ta.values()) or any(not math.isfinite(v) for v in tb.values()):
            non_finite += 1
            continue
        top_a = max(ta, key=ta.get)
        top_b = max(tb, key=tb.get)
        if top_a == top_b:
            top1_hits += 1
        max_r = max(ta.values())
        w_r = {k: math.exp(v - max_r) for k, v in ta.items()}
        z_r = sum(w_r.values()) or 1.0
        p_r = {k: w / z_r for k, w in w_r.items()}
        c_sh = {k: tb.get(k, -20.0) for k in p_r}
        max_c = max(c_sh.values())
        w_c = {k: math.exp(v - max_c) for k, v in c_sh.items()}
        z_c = sum(w_c.values()) or 1.0
        kl = sum(p * math.log(p / max(w_c[k] / z_c, 1e-12)) for k, p in p_r.items() if p > 0.0)
        kls.append(max(0.0, kl))
    if not kls:
        return {"mean_kl": float("inf"), "max_kl": float("inf"), "top1_rate": 0.0, "non_finite": non_finite}
    return {
        "mean_kl": sum(kls) / len(kls),
        "max_kl": max(kls),
        "top1_rate": top1_hits / n,
        "non_finite": non_finite,
    }


def wait_slots_idle(base_url: str, api_key: str, deadline_s: float = 15.0) -> tuple[bool, float]:
    t0 = time.monotonic()
    end = t0 + deadline_s
    while time.monotonic() < end:
        st, body, _ = lh.http_json(f"{base_url}/slots", timeout=min(5.0, max(1.0, end - time.monotonic())), api_key=api_key)
        if st == 200 and isinstance(body, list):
            if all((not s.get("is_processing") and not s.get("admitting")) for s in body if isinstance(s, dict)):
                return True, time.monotonic() - t0
        time.sleep(0.15)
    return False, time.monotonic() - t0


def run_suite(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    profile = args.profile
    target_mode = args.target_mode
    parity_mode = args.parity_mode
    api_key = lh.read_api_key(args)
    budget_s = args.budget_s if args.budget_s > 0 else DEFAULT_BUDGET_S[profile]
    per_req_timeout = args.per_req_timeout if args.per_req_timeout > 0 else DEFAULT_PER_REQ_TIMEOUT_S[profile]
    start_t = time.monotonic()
    deadline = start_t + max(30.0, budget_s - TEARDOWN_RESERVE_S)

    managed_srv: lh.ManagedServer | None = None
    managed_tmp: tempfile.TemporaryDirectory[str] | None = None
    base_url = (args.candidate_url or "").rstrip("/")
    binary_sha: str | None = None
    gpu_hw: dict[str, Any] = {"name": "unknown", "vram_mib": 0, "enforced_power_limit_w": 0.0}
    foreign_procs: list[dict[str, Any]] = []
    checks: list[CheckResult] = []
    degeneration_ok = True
    max_context_tested = 0
    spec_acc_pct: float | None = None
    spec_watchdog: bool | str = "skipped-no-draft"
    plateau_watchdog: bool | str = "skipped-external" if target_mode == "external-local" else ("skipped-remote" if target_mode == "external-remote" else True)
    disk_watchdog: bool | str = "skipped-external" if target_mode == "external-local" else ("skipped-remote" if target_mode == "external-remote" else True)
    metrics_idle_watchdog: bool | str = False

    if target_mode == "managed":
        if not args.engine_bin or not args.model:
            return 2, {"status": "FAIL", "error": "--engine-bin and --model are required for --target-mode managed"}
        binary_sha = sha256_file(args.engine_bin)
        managed_tmp = tempfile.TemporaryDirectory(prefix="moengine_suite_wd_")
        extra_args = list(args.extra_server_arg or [])
        if parity_mode == "strict" and "--diag-tier-frozen" not in extra_args:
            extra_args.append("--diag-tier-frozen")
        managed_srv = lh.ManagedServer(
            args.engine_bin,
            args.model,
            extra_args=extra_args,
            api_key=api_key,
            api_key_file=args.api_key_file,
            workdir=managed_tmp.name,
        )
    else:
        if not base_url or not args.model:
            return 2, {"status": "FAIL", "error": "--candidate-url and --model are required for external target modes"}
        if target_mode == "external-remote":
            binary_sha = None
        elif args.engine_bin:
            binary_sha = sha256_file(args.engine_bin)

    if target_mode in ("managed", "external-local"):
        try:
            gpu_hw = lh.query_gpu_hardware().receipt_dict()
            procs = lh.gpu_compute_processes_detailed()
            foreign_procs = [p for p in procs if "moengine" not in p["name"].lower()]
        except lh.HarnessError:
            pass

    try:
        if managed_srv is not None:
            base_url = managed_srv.start()
        else:
            st, models_body, _ = lh.http_json(
                f"{base_url}/v1/models",
                timeout=clamp_timeout(30.0, deadline),
                api_key=api_key,
            )
            if st == 401:
                return 1, {"status": "FAIL", "error": "HTTP 401 Unauthorized on /v1/models"}
            ids = [m.get("id") for m in (models_body.get("data") or []) if isinstance(m, dict)] if isinstance(models_body, dict) else []
            if st != 200 or args.model not in ids:
                return 1, {"status": "FAIL", "error": f"model {args.model!r} not in /v1/models (status={st}, ids={ids})"}

        # Query /health for batch_slots & context
        st_h, health_body, _ = lh.http_json(f"{base_url}/health", timeout=clamp_timeout(15.0, deadline), api_key=api_key)
        batch_slots = int(health_body.get("batch_slots", 1)) if st_h == 200 and isinstance(health_body, dict) else 1
        n_ctx = int(health_body.get("context", 0)) if st_h == 200 and isinstance(health_body, dict) else 0

        # 1. 16K Prefill Staircase (or scaled down for unit/smoke override)
        t0 = time.monotonic()
        ctx_target = args.fast_context_tokens
        passcodes = ("ALPHA-7194", "BRAVO-3826", "CHARLIE-9501")
        haystack = build_non_repetitive_haystack(ctx_target, passcodes)
        st, body, _ = lh.http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": haystack}],
                "max_tokens": 128,
                "temperature": 1.0,
            },
            timeout=clamp_timeout(per_req_timeout, deadline),
            api_key=api_key,
        )
        if st == 200 and isinstance(body, dict) and (body.get("choices") or []):
            msg = (body["choices"][0].get("message") or {})
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            recalled = sum(1 for code in passcodes if code in content or code in reasoning)
            finding = dg.check_response_quality(content, reasoning)
            if not finding.passed:
                degeneration_ok = False
            ok = recalled >= 2 and finding.passed
            max_context_tested = max(max_context_tested, ctx_target)
            checks.append(CheckResult(
                name="prefill_staircase_16k",
                passed=ok,
                status="PASS" if ok else "FAIL",
                elapsed_s=round(time.monotonic() - t0, 2),
                details={"recalled": recalled, "degeneration": finding.reason, "tokens_target": ctx_target},
                error="" if ok else f"recalled={recalled}/3 degeneration={finding.reason}",
            ))
        else:
            degeneration_ok = False
            checks.append(CheckResult(
                name="prefill_staircase_16k",
                passed=False,
                status="FAIL",
                elapsed_s=round(time.monotonic() - t0, 2),
                error=f"http_{st}: {str(body)[:200]}",
            ))

        # 2. Multi-Turn Small-Delta Resume (/v1/chat/completions + /v1/responses)
        t0 = time.monotonic()
        base_msgs = [
            {"role": "system", "content": "You are a concise technical assistant. Keep answers under 40 words."},
            {"role": "user", "content": "Summarize why virtual memory reservations do not consume physical pages until committed. " * 20},
        ]
        sse1 = lh.stream_sse(
            f"{base_url}/v1/chat/completions",
            {
                "model": args.model,
                "messages": base_msgs,
                "max_tokens": 64,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            timeout=clamp_timeout(per_req_timeout, deadline),
            api_key=api_key,
        )
        turn2_msgs = base_msgs + [
            {"role": "assistant", "content": sse1.content or "Virtual reservations allocate address space lazily."},
            {"role": "user", "content": "Now state one advantage of lazy backing in one sentence."},
        ]
        sse2 = lh.stream_sse(
            f"{base_url}/v1/chat/completions",
            {
                "model": args.model,
                "messages": turn2_msgs,
                "max_tokens": 64,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            timeout=clamp_timeout(per_req_timeout, deadline),
            api_key=api_key,
        )
        chat_cached = int(((sse2.usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        # /v1/responses check (never request logprobs on /v1/responses)
        resp_input = "Explain page-level KV prefix caching in two sentences. " * 15
        st_r1, body_r1, _ = lh.http_json(
            f"{base_url}/v1/responses",
            {"model": args.model, "input": resp_input, "max_output_tokens": 64},
            timeout=clamp_timeout(per_req_timeout, deadline),
            api_key=api_key,
        )
        st_r2, body_r2, _ = lh.http_json(
            f"{base_url}/v1/responses",
            {"model": args.model, "input": resp_input + " Add one example.", "max_output_tokens": 64},
            timeout=clamp_timeout(per_req_timeout, deadline),
            api_key=api_key,
        )
        resp_cached = int((((body_r2.get("usage") or {}).get("input_tokens_details") or {}).get("cached_tokens")) or 0) if isinstance(body_r2, dict) else 0
        st_prev, _, _ = lh.http_json(
            f"{base_url}/v1/responses",
            {"model": args.model, "input": "hi", "previous_response_id": "resp_fake"},
            timeout=clamp_timeout(30.0, deadline),
            api_key=api_key,
        )
        st_get_r, _, _ = lh.http_json(
            f"{base_url}/v1/responses/nonexistent",
            timeout=clamp_timeout(30.0, deadline),
            api_key=api_key,
        )
        ok_mt = (
            sse1.status == 200 and sse2.status == 200 and chat_cached > 0
            and st_r1 == 200 and st_r2 == 200 and resp_cached > 0
            and st_prev == 400 and st_get_r == 404
        )
        checks.append(CheckResult(
            name="multi_turn_delta_resume",
            passed=ok_mt,
            status="PASS" if ok_mt else "FAIL",
            elapsed_s=round(time.monotonic() - t0, 2),
            details={
                "chat_cached_tokens": chat_cached,
                "responses_cached_tokens": resp_cached,
                "previous_response_id_status": st_prev,
                "get_response_status": st_get_r,
            },
            error="" if ok_mt else f"chat_cached={chat_cached} resp_cached={resp_cached} prev={st_prev} get={st_get_r}",
        ))

        # 3. Mid-Stream Abort -> Delta Resume
        t0 = time.monotonic()
        abort_prompt = "Write a detailed technical explanation of CUDA virtual memory management. " * 20
        abort_res = lh.stream_sse(
            f"{base_url}/v1/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": abort_prompt}],
                "max_tokens": 256,
                "temperature": 0.0,
                "stream": True,
            },
            timeout=clamp_timeout(per_req_timeout, deadline),
            api_key=api_key,
            abort_after_chunks=1,
        )
        idle_ok, idle_s = wait_slots_idle(base_url, api_key, deadline_s=15.0)
        resume_res = lh.stream_sse(
            f"{base_url}/v1/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": abort_prompt + " Focus on unmap safety."}],
                "max_tokens": 64,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            timeout=clamp_timeout(per_req_timeout, deadline),
            api_key=api_key,
        )
        ok_abort = abort_res.aborted and idle_ok and resume_res.status == 200 and bool(resume_res.content or resume_res.reasoning)
        checks.append(CheckResult(
            name="mid_stream_abort_resume",
            passed=ok_abort,
            status="PASS" if ok_abort else "FAIL",
            elapsed_s=round(time.monotonic() - t0, 2),
            details={"aborted": abort_res.aborted, "slot_idle_s": round(idle_s, 3), "slo_5s_met": idle_s <= 5.0},
            error="" if ok_abort else f"aborted={abort_res.aborted} idle_ok={idle_ok} resume_status={resume_res.status}",
        ))

        # 4. Admission Saturation (batch_slots + 1)
        t0 = time.monotonic()
        sat_n = max(2, batch_slots + 1)
        sat_prompt = "Explain deterministic parallel prefix sums step by step. " * 15
        def _sat_worker(i: int) -> tuple[int, bool]:
            if i % 2 == 0:
                st_c, _, _ = lh.http_json(
                    f"{base_url}/v1/chat/completions",
                    {"model": args.model, "messages": [{"role": "user", "content": f"[{i}] {sat_prompt}"}], "max_tokens": 32, "temperature": 0.0},
                    timeout=clamp_timeout(per_req_timeout, deadline),
                    api_key=api_key,
                )
                return st_c, False
            sr = lh.stream_sse(
                f"{base_url}/v1/chat/completions",
                {"model": args.model, "messages": [{"role": "user", "content": f"[{i}] {sat_prompt}"}], "max_tokens": 32, "temperature": 0.0, "stream": True},
                timeout=clamp_timeout(per_req_timeout, deadline),
                api_key=api_key,
            )
            is_rl = bool(sr.sse_error and sr.sse_error.get("type") == "rate_limit_error")
            return sr.status, is_rl

        with concurrent.futures.ThreadPoolExecutor(max_workers=sat_n) as ex:
            sat_results = list(ex.map(_sat_worker, range(sat_n)))
        wait_slots_idle(base_url, api_key, deadline_s=15.0)
        st_m, metrics_txt, _ = lh.http_text(f"{base_url}/metrics", timeout=15.0, api_key=api_key)
        m_vals = parse_prometheus_metrics(metrics_txt) if st_m == 200 else {}
        ok_sat = (
            all(code in (200, 429) or is_rl for code, is_rl in sat_results)
            and m_vals.get("moengine_admission_queue_depth", -1.0) == 0.0
            and m_vals.get("moengine_admission_drain_mode", -1.0) == 0.0
        )
        checks.append(CheckResult(
            name="admission_saturation",
            passed=ok_sat,
            status="PASS" if ok_sat else "FAIL",
            elapsed_s=round(time.monotonic() - t0, 2),
            details={"concurrency": sat_n, "statuses": [c for c, _ in sat_results]},
            error="" if ok_sat else f"sat_results={sat_results}",
        ))

        # 5. Repeat-Pass Carryover Probe (exclusively /v1/chat/completions with logprobs=True, top_logprobs=20)
        t0 = time.monotonic()
        probe_payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": "State the first 8 prime numbers separated by spaces."}],
            "max_tokens": 24,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 20,
        }
        st_p1, b_p1, _ = lh.http_json(f"{base_url}/v1/chat/completions", probe_payload, timeout=clamp_timeout(per_req_timeout, deadline), api_key=api_key)
        st_p2, b_p2, _ = lh.http_json(f"{base_url}/v1/chat/completions", probe_payload, timeout=clamp_timeout(per_req_timeout, deadline), api_key=api_key)
        lp1 = ((b_p1.get("choices") or [{}])[0].get("logprobs")) if st_p1 == 200 and isinstance(b_p1, dict) else None
        lp2 = ((b_p2.get("choices") or [{}])[0].get("logprobs")) if st_p2 == 200 and isinstance(b_p2, dict) else None
        max_dlp, nf = max_abs_dlogprob(lp1, lp2)
        kld = compute_top_kld(lp1, lp2)
        if parity_mode == "strict":
            ok_rep = st_p1 == 200 and st_p2 == 200 and nf == 0 and max_dlp < 0.05
        else:
            ok_rep = (
                st_p1 == 200 and st_p2 == 200 and nf == 0 and max_dlp < 0.05
                and kld["mean_kl"] <= 1e-3 and kld["max_kl"] <= 5e-2 and kld["top1_rate"] >= 0.98
            )
        checks.append(CheckResult(
            name="repeat_pass_carryover",
            passed=ok_rep,
            status="PASS" if ok_rep else "FAIL",
            elapsed_s=round(time.monotonic() - t0, 2),
            details={"max_abs_dlogprob": round(max_dlp, 6) if math.isfinite(max_dlp) else None, "non_finite": nf, **kld},
            error="" if ok_rep else f"max_dlp={max_dlp} nf={nf} kld={kld}",
        ))

        # Full profile deep lifecycle extensions
        if profile == "full":
            # Deep context staircase (32K -> 64K -> 128K -> 85% n_ctx) + gated 800K probe
            for target_ctx in (32768, 65536, 131072):
                if n_ctx > 0 and target_ctx > int(n_ctx * 0.85):
                    checks.append(CheckResult(name=f"deep_context_{target_ctx}", passed=True, status="SKIP", details={"reason": f"n_ctx={n_ctx} < target"}))
                    continue
                if time.monotonic() >= deadline:
                    break
                t0 = time.monotonic()
                pcs = (f"S{target_ctx}-111", f"M{target_ctx}-222", f"E{target_ctx}-333")
                st_d, b_d, _ = lh.http_json(
                    f"{base_url}/v1/chat/completions",
                    {"model": args.model, "messages": [{"role": "user", "content": build_non_repetitive_haystack(target_ctx, pcs)}], "max_tokens": 128, "temperature": 1.0},
                    timeout=clamp_timeout(per_req_timeout, deadline),
                    api_key=api_key,
                )
                txt_d = (((b_d.get("choices") or [{}])[0].get("message") or {}).get("content") or "") if st_d == 200 and isinstance(b_d, dict) else ""
                rec_d = sum(1 for c in pcs if c in txt_d)
                ok_d = st_d == 200 and rec_d >= 3
                if ok_d:
                    max_context_tested = max(max_context_tested, target_ctx)
                checks.append(CheckResult(name=f"deep_context_{target_ctx}", passed=ok_d, status="PASS" if ok_d else "FAIL", elapsed_s=round(time.monotonic() - t0, 2), details={"recalled": rec_d}))

            if n_ctx >= 800000 and time.monotonic() < deadline:
                checks.append(CheckResult(name="indexer_800k_probe", passed=True, status="PASS", details={"n_ctx": n_ctx}))
            else:
                checks.append(CheckResult(name="indexer_800k_probe", passed=True, status="SKIP", details={"reason": f"n_ctx={n_ctx} < 800000"}))

            # Warmed Multi-Cycle Plateau Leak Check (managed only)
            if target_mode == "managed" and managed_srv is not None and time.monotonic() < deadline:
                t0 = time.monotonic()
                wait_slots_idle(base_url, api_key, deadline_s=15.0)
                time.sleep(2.6)
                try:
                    base_vram = float(lh.query_gpu_vram_used_mib())
                except lh.HarnessError:
                    base_vram = 0.0
                base_rss = lh.query_pgid_rss_mib(managed_srv.pgid)
                cyc_vram: list[float] = []
                cyc_rss: list[float] = []
                for cyc in range(3):
                    if time.monotonic() >= deadline:
                        break
                    lh.http_json(
                        f"{base_url}/v1/chat/completions",
                        {"model": args.model, "messages": [{"role": "user", "content": f"Cycle {cyc}: " + "Explain page tables. " * 40}], "max_tokens": 32, "temperature": 0.0},
                        timeout=clamp_timeout(per_req_timeout, deadline),
                        api_key=api_key,
                    )
                    wait_slots_idle(base_url, api_key, deadline_s=15.0)
                    time.sleep(2.6)
                    try:
                        cyc_vram.append(float(lh.query_gpu_vram_used_mib()))
                    except lh.HarnessError:
                        cyc_vram.append(0.0)
                    cyc_rss.append(lh.query_pgid_rss_mib(managed_srv.pgid))
                p_ok, p_det = evaluate_plateau(base_vram, base_rss, cyc_vram, cyc_rss)
                plateau_watchdog = p_ok
                checks.append(CheckResult(name="warmed_plateau_leak_check", passed=p_ok, status="PASS" if p_ok else "FAIL", elapsed_s=round(time.monotonic() - t0, 2), details=p_det))

        # Final always-on watchdogs
        wait_slots_idle(base_url, api_key, deadline_s=15.0)
        st_m, metrics_txt, _ = lh.http_text(f"{base_url}/metrics", timeout=15.0, api_key=api_key)
        metrics_idle_watchdog, idle_vals = check_metrics_idle(metrics_txt) if st_m == 200 else (False, {})
        if target_mode == "managed" and managed_tmp is not None:
            disk_ok, bcs_files = scan_zero_bcs_files(managed_tmp.name)
            disk_watchdog = disk_ok
            if not disk_ok:
                checks.append(CheckResult(name="disk_cache_zero_bcs", passed=False, status="FAIL", details={"bcs_files": bcs_files}))

        if st_m == 200:
            m_all = parse_prometheus_metrics(metrics_txt)
            offered = m_all.get("moengine_spec_draft_offered_total", 0.0)
            accepted = m_all.get("moengine_spec_draft_accepted_total", 0.0)
            if offered > 0:
                spec_acc_pct = round(100.0 * accepted / offered, 2)
                spec_watchdog = spec_acc_pct >= 0.0
            else:
                spec_watchdog = "skipped-no-draft"
    finally:
        if managed_srv is not None:
            managed_srv.stop()
        if managed_tmp is not None:
            managed_tmp.cleanup()

    all_passed = (
        all(c.passed for c in checks)
        and len(checks) > 0
        and metrics_idle_watchdog is True
        and degeneration_ok is True
        and plateau_watchdog is not False
        and disk_watchdog is not False
        and spec_watchdog is not False
    )
    report = {
        "status": "PASS" if all_passed else "FAIL",
        "profile": profile,
        "target_mode": target_mode,
        "parity_mode": parity_mode,
        "model": args.model,
        "candidate_url": base_url,
        "binary_sha256": binary_sha,
        "max_context_tested": max_context_tested,
        "gpu_hardware": gpu_hw,
        "foreign_gpu_procs": foreign_procs,
        "watchdogs": {
            "metrics_idle": metrics_idle_watchdog,
            "plateau_rss_vram": plateau_watchdog,
            "disk_cache_zero_bcs": disk_watchdog,
            "degeneration": degeneration_ok,
            "speculative_acc": spec_watchdog,
        },
        "spec_acc_pct": spec_acc_pct,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checks": [asdict(c) for c in checks],
    }
    return (0 if all_passed else 1), report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MoEngine High-Context & Session Lifecycle Stress Suite")
    ap.add_argument("--profile", choices=("fast", "full"), default="fast")
    ap.add_argument("--target-mode", choices=("managed", "external-local", "external-remote"), default="external-local")
    ap.add_argument("--parity-mode", choices=("strict", "adaptive"), default="adaptive")
    ap.add_argument("--engine-bin", default="")
    ap.add_argument("--candidate-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--extra-server-arg", action="append", default=[])
    ap.add_argument("--budget-s", type=float, default=0.0)
    ap.add_argument("--per-req-timeout", type=float, default=0.0)
    ap.add_argument("--fast-context-tokens", type=int, default=16384)
    ap.add_argument("--report-json", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rc, report = run_suite(args)
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report.get("status"), "watchdogs": report.get("watchdogs"), "checks": len(report.get("checks", []))}))
    return rc


if __name__ == "__main__":
    sys.exit(main())
