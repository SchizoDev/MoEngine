#!/usr/bin/env python3
"""Guard a live NemoChonk throughput check against GPU contention and silent degeneration.

Background build/ctest jobs sharing a live GPU can distort throughput measurements.  This guard refuses
to benchmark while another CUDA process shares the card, sends one deterministic single-stream request,
and fails if the reply is empty or its measured rate falls below the configured floor.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import _live_harness as _lh  # noqa: E402

DEFAULT_PROMPT = "Count from 1 to 30, separated by commas. Output only the numbers."


class GuardError(RuntimeError):
    pass


parse_gpu_rows = _lh.parse_gpu_rows
foreign_gpu_processes = _lh.foreign_gpu_processes


def gpu_compute_processes(nvidia_smi: str = "nvidia-smi") -> list[tuple[int, str]]:
    try:
        return _lh.gpu_compute_processes(nvidia_smi=nvidia_smi)
    except _lh.HarnessError as e:
        raise GuardError(str(e)) from None


def chat(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int, temperature: float,
         timeout: float) -> tuple[dict, float]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        raise GuardError(f"chat request failed: {e}") from None
    return payload, time.monotonic() - t0


def checked_rate(payload: dict, elapsed: float, min_tps: float) -> tuple[str, float]:
    choices = payload.get("choices") or []
    if not choices:
        raise GuardError("response has no choices")
    message = choices[0].get("message") or {}
    text = (message.get("content") or "").strip()
    if not text:
        raise GuardError("response content is empty (thinking may have consumed max_tokens)")
    if "assistant" in text and "assistant" * 2 in text.replace(" ", ""):
        raise GuardError("response repeats the assistant marker")
    tokens = int((payload.get("usage") or {}).get("completion_tokens") or 0)
    if tokens <= 0:
        raise GuardError("response reports no completion tokens")
    timings = payload.get("timings")
    reported = timings.get("predicted_per_second") if isinstance(timings, dict) else None
    rate = float(reported) if isinstance(reported, (int, float)) and reported > 0 else (tokens / elapsed if elapsed > 0 else 0.0)
    if min_tps > 0 and rate < min_tps:
        raise GuardError(f"{rate:.1f} tps is below the guard floor {min_tps:.1f} tps ({tokens} tokens in {elapsed:.2f}s)")
    return text, rate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--model", default="nemochonk-nano-95b")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--min-tps", type=float, default=100.0)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--allow-gpu-process", action="append", default=["moengine"])
    ap.add_argument("--skip-gpu-check", action="store_true")
    a = ap.parse_args(argv)
    api_key = _lh.read_api_key(a)
    if not api_key:
        print("live guard: --api-key, --api-key-file, or MOENGINE_API_KEY is required", file=sys.stderr)
        return 2
    try:
        if not a.skip_gpu_check:
            rows = gpu_compute_processes()
            foreign = foreign_gpu_processes(rows, tuple(a.allow_gpu_process))
            if foreign:
                names = ", ".join(f"{pid}:{name}" for pid, name in foreign)
                raise GuardError(f"foreign GPU compute process active ({names}); stop build/ctest jobs before measuring")
        payload, elapsed = chat(a.base_url, api_key, a.model, a.prompt, a.max_tokens, a.temperature, a.timeout)
        text, rate = checked_rate(payload, elapsed, a.min_tps)
    except GuardError as e:
        print(f"live guard FAIL: {e}", file=sys.stderr)
        return 1
    print(f"live guard ok: {a.model} {rate:.1f} tps ({a.max_tokens} tokens, {elapsed:.2f}s): {text[:60]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
