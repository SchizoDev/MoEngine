#!/usr/bin/env python3
"""3-Tier vLLM Parity CI Gate for MoEngine ("vLLM-lite").

Zero external dependencies (Python 3.10+ stdlib only) so local hardware agents
can execute directly on local Blackwell hosts, Vast.ai, or RunPod nodes.

Tiers:
  Tier 1 (Kernel/Offload Correctness): Greedy top-1 match + KL < 1e-3 vs. vLLM
         + DeltaNet / linear-attention mid-stream abort rollback equivalence.
  Tier 2 (Long-Context NVFP4 KV Quality): 128K+ multi-turn needle retention +
         zero degenerate looping with host-RAM session parking triggered.
  Tier 3 (Serving & Protocol Parity, c16-c24): Concurrent streaming SSE tool-call
         JSON assembly, reasoning tags, Prometheus /metrics, and 429/503 backpressure.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class GateResult:
    name: str
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def kl_divergence_from_top_logprobs(
    ref_top: dict[str, float], cand_top: dict[str, float], floor_logp: float = -20.0
) -> float:
    """Computes D_KL(P_ref || P_cand) over the reference top-k token distribution."""
    if not ref_top:
        return 0.0
    max_r = max(ref_top.values())
    weights = {tok: math.exp(lp - max_r) for tok, lp in ref_top.items()}
    z_ref = sum(weights.values())
    if z_ref <= 0.0:
        return 0.0
    probs_ref = {tok: w / z_ref for tok, w in weights.items()}

    # Normalize candidate over union of support with floor for missing tokens
    cand_shifted = {tok: cand_top.get(tok, floor_logp) for tok in probs_ref}
    max_c = max(cand_shifted.values())
    c_weights = {tok: math.exp(lp - max_c) for tok, lp in cand_shifted.items()}
    z_cand = sum(c_weights.values())
    kl = 0.0
    for tok, p in probs_ref.items():
        if p <= 0.0:
            continue
        q = max(c_weights[tok] / z_cand, 1e-12)
        kl += p * math.log(p / q)
    return max(0.0, kl)


def detect_repetition_loop(text: str, ngram_words: int = 8, max_repeats: int = 4) -> tuple[bool, str]:
    """Detects degenerate n-gram looping in generated text."""
    words = text.split()
    if len(words) < ngram_words * max_repeats:
        return False, ""
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram_words + 1):
        gram = tuple(words[i : i + ngram_words])
        c = counts.get(gram, 0) + 1
        counts[gram] = c
        if c >= max_repeats:
            return True, " ".join(gram)
    return False, ""


def _http_json(url: str, payload: dict[str, Any], timeout: float = 120.0, api_key: str = "") -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return e.code, parsed


def _stream_sse_chat_core(
    url: str,
    payload: dict[str, Any],
    timeout: float = 120.0,
    api_key: str = "",
    abort_after_chunks: int = 0,
) -> tuple[int, str, str, list[dict[str, Any]], float, float]:
    """Streams an OpenAI SSE /v1/chat/completions response with real TTFT and TPOT timing.

    Returns (http_status, content, reasoning, assembled_tool_calls, ttft_ms, tpot_ms).
    If abort_after_chunks > 0, forcibly closes the TCP socket mid-stream to test rollback.
    """
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/chat/completions"
    if parsed.query:
        path += "?" + parsed.query

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    t0 = time.monotonic()
    t_first: float | None = None
    t_last: float | None = None
    token_chunks = 0
    completion_tokens: int | None = None

    try:
        conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            _ = resp.read()
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return status, "", "", [], elapsed_ms, 0.0

        chunks_seen = 0
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            chunks_seen += 1
            usage = chunk.get("usage")
            ct = usage.get("completion_tokens") if isinstance(usage, dict) else None
            if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
                completion_tokens = ct
            choices = chunk.get("choices") or []
            emitted_token = False
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    content_parts.append(delta["content"])
                    emitted_token = True
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                    emitted_token = True
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    slot = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                        emitted_token = True
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
                        emitted_token = True
            if emitted_token:
                now = time.monotonic()
                if t_first is None:
                    t_first = now
                t_last = now
                token_chunks += 1
            if abort_after_chunks > 0 and chunks_seen >= abort_after_chunks:
                # Hard TCP abort simulating mid-generation client disconnect
                if conn.sock is not None:
                    try:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                conn.close()
                t_end = time.monotonic()
                ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else (t_end - t0) * 1000.0
                return 499, "".join(content_parts), "".join(reasoning_parts), [tool_acc[k] for k in sorted(tool_acc)], ttft_ms, 0.0
        t_end = time.monotonic()
        ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else (t_end - t0) * 1000.0
        n_tok = completion_tokens if (completion_tokens is not None and completion_tokens > 0) else token_chunks
        tpot_ms = (
            ((t_last - t_first) * 1000.0) / (n_tok - 1)
            if (n_tok > 1 and t_first is not None and t_last is not None and t_last >= t_first)
            else 0.0
        )
        return status, "".join(content_parts), "".join(reasoning_parts), [tool_acc[k] for k in sorted(tool_acc)], ttft_ms, tpot_ms
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _stream_sse_chat(
    url: str,
    payload: dict[str, Any],
    timeout: float = 120.0,
    api_key: str = "",
    abort_after_chunks: int = 0,
) -> tuple[int, str, str, list[dict[str, Any]]]:
    """Streams an OpenAI SSE /v1/chat/completions response.

    Returns (http_status, content, reasoning, assembled_tool_calls).
    If abort_after_chunks > 0, forcibly closes the TCP socket mid-stream to test rollback.
    """
    st, content, reasoning, tool_calls, _, _ = _stream_sse_chat_core(
        url, payload, timeout=timeout, api_key=api_key, abort_after_chunks=abort_after_chunks
    )
    return st, content, reasoning, tool_calls


def run_tier1(
    candidate_url: str,
    reference_url: str,
    model: str,
    api_key: str = "",
    kl_threshold: float = 1e-3,
    max_tokens: int = 32,
) -> list[GateResult]:
    results: list[GateResult] = []
    prompts = [
        "Explain in one sentence why PCIe 4.0 x16 has higher bandwidth than PCIe 4.0 x4.",
        "Write a Python function fib(n) returning the nth Fibonacci number.",
    ]

    # 1A: Greedy top-1 match & KL divergence vs reference vLLM
    if reference_url:
        total_steps = 0
        top1_matches = 0
        max_kl = 0.0
        mean_kl_sum = 0.0
        err = ""
        for p in prompts:
            req = {
                "model": model,
                "messages": [{"role": "user", "content": p}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "logprobs": True,
                "top_logprobs": 5,
            }
            st_r, body_r = _http_json(f"{reference_url.rstrip('/')}/v1/chat/completions", req, api_key=api_key)
            st_c, body_c = _http_json(f"{candidate_url.rstrip('/')}/v1/chat/completions", req, api_key=api_key)
            if st_r != 200 or st_c != 200:
                err = f"HTTP error ref={st_r} cand={st_c}"
                break
            lp_r = ((body_r["choices"][0].get("logprobs") or {}).get("content")) or []
            lp_c = ((body_c["choices"][0].get("logprobs") or {}).get("content")) or []
            steps = min(len(lp_r), len(lp_c))
            for i in range(steps):
                total_steps += 1
                if lp_r[i].get("token") == lp_c[i].get("token"):
                    top1_matches += 1
                ref_map = {x["token"]: float(x["logprob"]) for x in (lp_r[i].get("top_logprobs") or [])}
                cand_map = {x["token"]: float(x["logprob"]) for x in (lp_c[i].get("top_logprobs") or [])}
                kl = kl_divergence_from_top_logprobs(ref_map, cand_map)
                max_kl = max(max_kl, kl)
                mean_kl_sum += kl
        mean_kl = mean_kl_sum / max(1, total_steps)
        top1_rate = top1_matches / max(1, total_steps)
        passed = (not err) and total_steps > 0 and top1_rate == 1.0 and mean_kl < kl_threshold
        results.append(
            GateResult(
                name="tier1_greedy_kl_parity",
                passed=passed,
                details={
                    "steps": total_steps,
                    "top1_match_rate": round(top1_rate, 6),
                    "mean_kl": round(mean_kl, 8),
                    "max_kl": round(max_kl, 8),
                    "kl_threshold": kl_threshold,
                },
                error=err,
            )
        )

    # 1B: DeltaNet / Linear-Attention mid-stream abort rollback equivalence
    base_messages = [
        {"role": "system", "content": "You are a concise, deterministic assistant."},
        {"role": "user", "content": "List the first 5 prime numbers separated by commas."},
    ]
    clean_req = {
        "model": model,
        "messages": base_messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    st_clean, body_clean = _http_json(f"{candidate_url.rstrip('/')}/v1/chat/completions", clean_req, api_key=api_key)
    clean_text = body_clean["choices"][0]["message"]["content"] if st_clean == 200 else ""

    # Trigger mid-stream abort on the same prefix
    abort_req = {
        "model": model,
        "messages": base_messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    _stream_sse_chat(
        f"{candidate_url.rstrip('/')}/v1/chat/completions",
        abort_req,
        api_key=api_key,
        abort_after_chunks=2,
    )
    time.sleep(0.2)

    # Re-issue deterministic request on the exact same prefix: must match clean output byte-for-byte
    st_after, body_after = _http_json(f"{candidate_url.rstrip('/')}/v1/chat/completions", clean_req, api_key=api_key)
    after_text = body_after["choices"][0]["message"]["content"] if st_after == 200 else ""
    rollback_ok = st_clean == 200 and st_after == 200 and clean_text == after_text and len(clean_text) > 0
    results.append(
        GateResult(
            name="tier1_deltanet_abort_rollback",
            passed=rollback_ok,
            details={"clean_len": len(clean_text), "after_abort_len": len(after_text), "exact_match": clean_text == after_text},
            error="" if rollback_ok else f"Rollback mismatch: st_clean={st_clean} st_after={st_after}",
        )
    )
    return results


def run_tier2(
    candidate_url: str,
    model: str,
    api_key: str = "",
    haystack_words: int = 12000,
    parking_decoys: int = 4,
) -> list[GateResult]:
    needle = "MOENGINE-NEEDLE-7492-BLACKWELL"
    filler_block = (
        "The telemetry subsystem records periodic thermal, PCIe throughput, and KV-pool utilization "
        "counters across heterogeneous consumer GPU nodes for fleet scheduling stability. "
    )
    reps = max(1, haystack_words // len(filler_block.split()))
    half = reps // 2
    haystack = (filler_block * half) + f" CRITICAL_PASSCODE={needle}. " + (filler_block * (reps - half))

    turn1_msgs = [
        {"role": "system", "content": "Remember exact passcodes provided in earlier turns."},
        {"role": "user", "content": haystack + "\nAcknowledge receipt with OK."},
    ]
    st1, body1 = _http_json(
        f"{candidate_url.rstrip('/')}/v1/chat/completions",
        {"model": model, "messages": turn1_msgs, "temperature": 0.0, "max_tokens": 16},
        api_key=api_key,
    )
    if st1 != 200:
        return [GateResult(name="tier2_long_context_nvfp4_parking", passed=False, error=f"Turn 1 HTTP {st1}")]

    reply1 = body1["choices"][0]["message"].get("content") or "OK"

    # Trigger host-RAM session parking with concurrent decoy sessions
    def _decoy(i: int) -> int:
        st, _ = _http_json(
            f"{candidate_url.rstrip('/')}/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"Decoy session {i}: say ready."}],
                "temperature": 0.0,
                "max_tokens": 8,
            },
            api_key=api_key,
        )
        return st

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, parking_decoys)) as ex:
        decoy_statuses = list(ex.map(_decoy, range(parking_decoys)))

    turn2_msgs = turn1_msgs + [
        {"role": "assistant", "content": reply1},
        {"role": "user", "content": "What was the exact CRITICAL_PASSCODE from the previous message?"},
    ]
    st2, body2 = _http_json(
        f"{candidate_url.rstrip('/')}/v1/chat/completions",
        {"model": model, "messages": turn2_msgs, "temperature": 0.0, "max_tokens": 256},
        api_key=api_key,
    )
    choices2 = body2.get("choices") or [] if st2 == 200 else []
    msg2 = choices2[0].get("message", {}) if choices2 else {}
    reply2 = msg2.get("content", "") or ""
    reasoning2 = msg2.get("reasoning_content", "") or ""
    recalled = needle in reply2
    looped_c, gram_c = detect_repetition_loop(reply2)
    looped_r, gram_r = detect_repetition_loop(reasoning2)
    looped = looped_c or looped_r
    loop_gram = gram_c if looped_c else gram_r
    passed = st2 == 200 and recalled and (not looped)
    return [
        GateResult(
            name="tier2_long_context_nvfp4_parking",
            passed=passed,
            details={
                "haystack_words": haystack_words,
                "decoy_statuses": decoy_statuses,
                "needle_recalled": recalled,
                "repetition_loop_detected": looped,
                "loop_gram": loop_gram,
                "reply_preview": reply2[:160],
            },
            error="" if passed else f"st2={st2} recalled={recalled} looped={looped}",
        )
    ]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return round(ordered[idx], 2)


def _stream_sse_chat_timed(
    url: str,
    payload: dict[str, Any],
    timeout: float = 120.0,
    api_key: str = "",
) -> tuple[int, str, str, list[dict[str, Any]], float, float]:
    """Like _stream_sse_chat, plus real first-token TTFT and inter-token TPOT (ms) for Tier 3 latency tracking."""
    req_payload = dict(payload)
    if req_payload.get("stream") and "stream_options" not in req_payload:
        req_payload["stream_options"] = {"include_usage": True}
    return _stream_sse_chat_core(url, req_payload, timeout=timeout, api_key=api_key)


def run_tier3(
    candidate_url: str,
    model: str,
    api_key: str = "",
    concurrency: int = 16,
    max_ttft_p95_ms: float = 0.0,
    max_tpot_p95_ms: float = 0.0,
) -> list[GateResult]:
    results: list[GateResult] = []
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_gpu_telemetry",
                "description": "Fetch live GPU temperature and H2D bandwidth.",
                "parameters": {
                    "type": "object",
                    "properties": {"node": {"type": "string"}},
                    "required": ["node"],
                },
            },
        }
    ]

    def _worker(idx: int) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": f"Check GPU telemetry for node worker-{idx} using the tool."}],
            "tools": tools,
            "temperature": 0.0,
            "max_tokens": 96,
            "stream": True,
        }
        st, content, reasoning, tool_calls, ttft_ms, tpot_ms = _stream_sse_chat_timed(
            f"{candidate_url.rstrip('/')}/v1/chat/completions", payload, api_key=api_key
        )
        valid_tool_json = len(tool_calls) > 0
        for tc in tool_calls:
            try:
                json.loads(tc["arguments"])
            except Exception:
                valid_tool_json = False
        return {
            "status": st,
            "has_output": bool(content or reasoning or tool_calls),
            "tool_calls": len(tool_calls),
            "valid_tool_json": valid_tool_json,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        outcomes = list(ex.map(_worker, range(concurrency)))

    ok_200 = sum(1 for o in outcomes if o["status"] == 200)
    backpressure = sum(1 for o in outcomes if o["status"] in (429, 503))
    errors_5xx = sum(1 for o in outcomes if o["status"] >= 500 and o["status"] != 503)
    bad_json = sum(1 for o in outcomes if o["status"] == 200 and not o["valid_tool_json"])
    ttfts = [o["ttft_ms"] for o in outcomes if o["status"] == 200]
    tpots = [o["tpot_ms"] for o in outcomes if o["status"] == 200]
    ttft_p95 = _percentile(ttfts, 95)
    tpot_p95 = _percentile(tpots, 95)
    latency_ok = (max_ttft_p95_ms <= 0.0 or ttft_p95 <= max_ttft_p95_ms) and (
        max_tpot_p95_ms <= 0.0 or tpot_p95 <= max_tpot_p95_ms
    )
    passed_sse = ok_200 > 0 and errors_5xx == 0 and bad_json == 0 and (ok_200 + backpressure == concurrency) and latency_ok
    results.append(
        GateResult(
            name="tier3_concurrent_sse_tools_backpressure",
            passed=passed_sse,
            details={
                "concurrency": concurrency,
                "ok_200": ok_200,
                "backpressure_429_503": backpressure,
                "unexpected_5xx": errors_5xx,
                "invalid_tool_json": bad_json,
                "ttft_p50_ms": _percentile(ttfts, 50),
                "ttft_p95_ms": ttft_p95,
                "ttft_p99_ms": _percentile(ttfts, 99),
                "tpot_p50_ms": _percentile(tpots, 50),
                "tpot_p95_ms": tpot_p95,
                "tpot_p99_ms": _percentile(tpots, 99),
            },
            error="" if passed_sse else (
                "Latency threshold exceeded" if not latency_ok
                else "Unexpected HTTP errors or malformed streamed tool JSON"
            ),
        )
    )

    # Check Prometheus /metrics endpoint (request text/plain exposition format)
    metrics_url = f"{candidate_url.rstrip('/')}/metrics"
    metrics_ok = False
    metrics_err = ""
    metric_lines = 0
    try:
        m_headers = {"Accept": "text/plain"}
        if api_key:
            m_headers["Authorization"] = f"Bearer {api_key}"
        m_req = urllib.request.Request(metrics_url, headers=m_headers, method="GET")
        with urllib.request.urlopen(m_req, timeout=15.0) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            metric_lines = sum(1 for ln in body.splitlines() if ln and not ln.startswith("#"))
            metrics_ok = resp.status == 200 and metric_lines > 0
    except Exception as e:
        metrics_err = str(e)
    results.append(
        GateResult(
            name="tier3_prometheus_metrics",
            passed=metrics_ok,
            details={"metric_lines": metric_lines},
            error=metrics_err,
        )
    )
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="3-Tier vLLM Parity CI Gate for MoEngine")
    ap.add_argument("--candidate-url", required=True, help="Candidate MoEngine OpenAI base URL (e.g. http://127.0.0.1:8000)")
    ap.add_argument("--reference-url", default="", help="Reference stock vLLM OpenAI base URL (optional for standalone smoke)")
    ap.add_argument("--require-reference", action="store_true", help="Fail instead of skipping Tier 1A if --reference-url is omitted")
    ap.add_argument("--model", required=True, help="Model ID exposed by the API")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key")
    ap.add_argument("--tiers", default="1,2,3", help="Comma-separated tiers to run (default: 1,2,3)")
    ap.add_argument("--kl-threshold", type=float, default=1e-3, help="Max mean KL divergence for Tier 1")
    ap.add_argument("--haystack-words", type=int, default=12000, help="Tier 2 haystack word count (~16K-128K tokens)")
    ap.add_argument("--concurrency", type=int, default=16, help="Tier 3 concurrent SSE requests (16-32)")
    ap.add_argument("--max-ttft-p95-ms", type=float, default=0.0, help="Optional Tier 3 p95 TTFT ceiling in ms (0 disables)")
    ap.add_argument("--max-tpot-p95-ms", type=float, default=0.0, help="Optional Tier 3 p95 TPOT ceiling in ms (0 disables)")
    ap.add_argument("--report-json", default="", help="Optional path to write JSON gate report")
    args = ap.parse_args(argv)

    tiers = {t.strip() for t in args.tiers.split(",") if t.strip()}
    all_results: list[GateResult] = []
    if "1" in tiers:
        if args.require_reference and not args.reference_url:
            all_results.append(GateResult(name="tier1_greedy_kl_parity", passed=False, details={}, error="--require-reference set without --reference-url"))
        else:
            all_results.extend(run_tier1(args.candidate_url, args.reference_url, args.model, args.api_key, args.kl_threshold))
    if "2" in tiers:
        all_results.extend(run_tier2(args.candidate_url, args.model, args.api_key, haystack_words=args.haystack_words))
    if "3" in tiers:
        all_results.extend(run_tier3(args.candidate_url, args.model, args.api_key, concurrency=args.concurrency, max_ttft_p95_ms=args.max_ttft_p95_ms, max_tpot_p95_ms=args.max_tpot_p95_ms))

    passed_all = all(r.passed for r in all_results) and len(all_results) > 0
    report = {"passed": passed_all, "results": [asdict(r) for r in all_results]}
    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    for r in all_results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"[{tag}] {r.name}: {json.dumps(r.details)}" + (f" ({r.error})" if r.error else ""))
    return 0 if passed_all else 1


if __name__ == "__main__":
    sys.exit(main())
