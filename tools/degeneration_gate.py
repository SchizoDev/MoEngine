#!/usr/bin/env python3
"""Automated long-context & reasoning_effort=max degeneration/loop quality gate.

Detects:
  1. N-gram repetition loops in both `reasoning_content` and `content`
  2. Unclosed thinking tags (`<think>` without `</think>` or `[THINK]` without `[/THINK]`)
  3. Empty final `content` when reasoning ran to token exhaustion
  4. Leaked special/role control tokens (`[INST]`, `[/INST]`, `<|im_start|>`, repeated `assistant`)

Exits 0 on pass, 1 on any degeneration failure.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import _live_harness as _lh  # noqa: E402

LEAKED_TOKENS = ("[INST]", "[/INST]", "<|im_start|>", "<|im_end|>", "[MODEL_SETTINGS]")


@dataclass
class DegenerationFinding:
    passed: bool
    reason: str
    loop_in_reasoning: bool = False
    loop_in_content: bool = False
    loop_gram: str = ""
    unclosed_think: bool = False
    empty_content: bool = False
    leaked_tokens: list[str] | None = None


def detect_ngram_loop(text: str, ngram_words: int = 8, max_repeats: int = 4) -> tuple[bool, str]:
    """Return (True, repeated_gram) if any word n-gram repeats >= max_repeats times."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(words) < ngram_words * max_repeats:
        return False, ""
    counts: dict[str, int] = {}
    for i in range(len(words) - ngram_words + 1):
        gram = " ".join(words[i : i + ngram_words])
        c = counts.get(gram, 0) + 1
        counts[gram] = c
        if c >= max_repeats:
            return True, gram
    return False, ""


def detect_char_shingle_loop(text: str, shingle_len: int = 48, min_repeats: int = 6) -> tuple[bool, str]:
    """Catch punctuation/code/tool-call loops (e.g. repeated `git remote -v`) via character shingles."""
    s = re.sub(r"\s+", " ", (text or "").strip())
    if len(s) < shingle_len * min_repeats:
        return False, ""
    counts: dict[str, int] = {}
    step = max(4, shingle_len // 4)
    for i in range(0, len(s) - shingle_len + 1, step):
        sh = s[i : i + shingle_len]
        c = counts.get(sh, 0) + 1
        counts[sh] = c
        if c >= min_repeats:
            return True, sh
    return False, ""


def detect_low_diversity_window(
    text: str,
    window_words: int = 200,
    ngram_words: int = 3,
    min_unique_ratio: float = 0.50,
) -> tuple[bool, str]:
    """Catch paraphrased or alternating loops (e.g. toggling `git remote` vs `git remote -v`)
    where exact 8-word n-grams repeat rarely, by checking rolling unique 3-gram ratio."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(words) < window_words:
        return False, ""
    step = max(16, window_words // 4)
    n_grams_per_win = window_words - ngram_words + 1
    for i in range(0, len(words) - window_words + 1, step):
        win = words[i : i + window_words]
        grams = [" ".join(win[j : j + ngram_words]) for j in range(n_grams_per_win)]
        unique_ratio = len(set(grams)) / n_grams_per_win
        if unique_ratio < min_unique_ratio:
            top = max(set(grams), key=grams.count)
            return True, f"low_diversity({unique_ratio:.2f}<{min_unique_ratio:.2f}): {top}"
    return False, ""


def check_response_quality(
    content: str,
    reasoning_content: str = "",
    *,
    require_non_empty_content: bool = True,
    ngram_words: int = 8,
    max_repeats: int = 4,
) -> DegenerationFinding:
    content = content or ""
    reasoning_content = reasoning_content or ""

    lr_w, gr_w = detect_ngram_loop(reasoning_content, ngram_words=ngram_words, max_repeats=max_repeats)
    lr_c, gr_c = detect_char_shingle_loop(reasoning_content)
    lr_d, gr_d = detect_low_diversity_window(reasoning_content)
    lc_w, gc_w = detect_ngram_loop(content, ngram_words=ngram_words, max_repeats=max_repeats)
    lc_c, gc_c = detect_char_shingle_loop(content)
    lc_d, gc_d = detect_low_diversity_window(content)

    loop_r = lr_w or lr_c or lr_d
    loop_c = lc_w or lc_c or lc_d
    reason_gram = gr_w or gr_c or gr_d
    content_gram = gc_w or gc_c or gc_d
    loop_gram = reason_gram or content_gram

    combined = f"{reasoning_content}\n{content}"
    unclosed_think = (
        (combined.count("<think>") > combined.count("</think>"))
        or (combined.count("[THINK]") > combined.count("[/THINK]"))
    )
    empty_content = require_non_empty_content and (len(content.strip()) == 0)
    leaked = [tok for tok in LEAKED_TOKENS if tok in combined]

    reasons = []
    if loop_r:
        reasons.append(f"reasoning_loop({reason_gram[:60]!r})")
    if loop_c:
        reasons.append(f"content_loop({content_gram[:60]!r})")
    if unclosed_think:
        reasons.append("unclosed_think_tag")
    if empty_content:
        reasons.append("empty_final_content")
    if leaked:
        reasons.append(f"leaked_tokens={leaked}")

    return DegenerationFinding(
        passed=len(reasons) == 0,
        reason="; ".join(reasons) if reasons else "ok",
        loop_in_reasoning=loop_r,
        loop_in_content=loop_c,
        loop_gram=loop_gram,
        unclosed_think=unclosed_think,
        empty_content=empty_content,
        leaked_tokens=leaked,
    )


def _post_chat(url: str, payload: dict[str, Any], api_key: str = "", timeout: float = 300.0) -> tuple[int, dict[str, Any]]:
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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", errors="replace")}


def build_long_agent_prompt(target_words: int) -> str:
    chunk = (
        "Module audit log: verified tensor alignment, KV page reservation, and stream event handoff "
        "across worker pool slices without disk writes or silent fallback. "
    )
    reps = max(1, target_words // len(chunk.split()))
    return (
        "You are auditing a repository. Read the following context and answer with a concise 3-bullet "
        "summary plus the exact audit tag `GATE_OK_9417` at the end.\n\n"
        + (chunk * reps)
        + "\nAudit marker: GATE_OK_9417\n"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Long-context & reasoning_effort=max degeneration gate")
    ap.add_argument("--url", required=True, help="MoEngine OpenAI base URL")
    ap.add_argument("--model", required=True, help="Served model name")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--efforts", default="high,max", help="Comma-separated reasoning_effort values to test")
    ap.add_argument("--prompt-words", type=int, default=12000, help="Approx prompt word count (~16K+ tokens)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--trials", type=int, default=2, help="Trials per reasoning_effort level")
    ap.add_argument("--report-json", default="")
    args = ap.parse_args(argv)
    api_key = _lh.read_api_key(args)

    results = []
    all_passed = True
    prompt = build_long_agent_prompt(args.prompt_words)
    for effort in [e.strip() for e in args.efforts.split(",") if e.strip()]:
        for t in range(args.trials):
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "reasoning_effort": effort,
            }
            st, body, _ = _lh.http_json(f"{args.url.rstrip('/')}/v1/chat/completions", payload, timeout=300.0, api_key=api_key)
            if st != 200:
                finding = DegenerationFinding(passed=False, reason=f"http_{st}")
            else:
                msg = body["choices"][0]["message"]
                finding = check_response_quality(
                    msg.get("content", "") or "",
                    msg.get("reasoning_content", "") or "",
                )
            if not finding.passed:
                all_passed = False
            rec = {"effort": effort, "trial": t, **asdict(finding)}
            results.append(rec)
            tag = "PASS" if finding.passed else "FAIL"
            print(f"[{tag}] effort={effort} trial={t}: {finding.reason}")

    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump({"passed": all_passed, "results": results}, f, indent=2)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
