#!/usr/bin/env python3
"""Unified paired ABBA (A1 -> B -> A2) and Pillar 7 roofline benchmark harness for MoEngine.

Drives `--base-bin` (A1), `--new-bin` (B), and `--base-bin` (A2) in one session over `moengine --serve`
stdin/stdout (`GEN`/`GENT`/`T`/`DONE`/`QUIT`) with identical warm-ups and fixture order, captures
`nvidia-smi` hardware metadata (GPU name, enforced power limit, PCIe link gen/width, VRAM), refuses to run
when a foreign CUDA compute process shares the card, verifies exact greedy token identity, and prints a
copy-pasteable Markdown Pillar 7 comparison table.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_TEXT_PROMPTS = (
    "Explain the difference between virtual memory reservations and physical page commitment in four concise bullet points.",
    "Write a short Python function that merges two sorted lists without using sorted() or heapq.",
)


class BenchError(RuntimeError):
    pass


@dataclass(frozen=True)
class GpuHardwareInfo:
    name: str = "unknown"
    enforced_power_limit: str = "unknown"
    pcie_gen: str = "?"
    pcie_width: str = "?"
    memory_total: str = "unknown"

    def summary(self) -> str:
        return (
            f"{self.name} | VRAM {self.memory_total} | "
            f"enforced power limit {self.enforced_power_limit} | "
            f"PCIe Gen{self.pcie_gen} x{self.pcie_width}"
        )


@dataclass(frozen=True)
class DoneStats:
    produced_n: int
    prompt_n: int
    prompt_ms: float
    decode_ms: float
    finish: str
    draft_accepted: int
    draft_offered: int
    resume: int
    ec_hits: int
    ec_lookups: int
    ram_blobs: int
    file_blobs: int
    file_mb: float
    read_n: int
    offloaded: int
    windows: int

    @property
    def prefill_tps(self) -> float:
        return (1000.0 * self.read_n / self.prompt_ms) if self.prompt_ms > 0 and self.read_n > 0 else 0.0

    @property
    def decode_tps(self) -> float:
        return (1000.0 * self.produced_n / self.decode_ms) if self.decode_ms > 0 and self.produced_n > 0 else 0.0

    @property
    def ms_per_window(self) -> float:
        return (self.decode_ms / self.windows) if self.windows > 0 and self.decode_ms > 0 else 0.0

    @property
    def passes_per_s(self) -> float:
        return (1000.0 * self.windows / self.decode_ms) if self.windows > 0 and self.decode_ms > 0 else 0.0

    @property
    def acc_pct(self) -> float | None:
        return (100.0 * self.draft_accepted / self.draft_offered) if self.draft_offered > 0 else None

    @property
    def hit_pct(self) -> float | None:
        return (100.0 * self.ec_hits / self.ec_lookups) if self.ec_lookups > 0 else None


@dataclass
class PromptResult:
    label: str
    tokens: list[int]
    done: DoneStats


@dataclass
class ArmResult:
    arm: str
    binary: str
    load_s: float
    prompts: list[PromptResult] = field(default_factory=list)

    @property
    def total_read_tokens(self) -> int:
        return sum(p.done.read_n for p in self.prompts)

    @property
    def total_prompt_ms(self) -> float:
        return sum(p.done.prompt_ms for p in self.prompts)

    @property
    def total_produced_tokens(self) -> int:
        return sum(p.done.produced_n for p in self.prompts)

    @property
    def total_decode_ms(self) -> float:
        return sum(p.done.decode_ms for p in self.prompts)

    @property
    def total_windows(self) -> int:
        return sum(p.done.windows for p in self.prompts)

    @property
    def prefill_tps(self) -> float:
        return (1000.0 * self.total_read_tokens / self.total_prompt_ms) if self.total_prompt_ms > 0 else 0.0

    @property
    def ttft_ms(self) -> float:
        return (self.total_prompt_ms / len(self.prompts)) if self.prompts else 0.0

    @property
    def decode_tps(self) -> float:
        return (1000.0 * self.total_produced_tokens / self.total_decode_ms) if self.total_decode_ms > 0 else 0.0

    @property
    def ms_per_window(self) -> float:
        return (self.total_decode_ms / self.total_windows) if self.total_windows > 0 else 0.0

    @property
    def passes_per_s(self) -> float:
        return (1000.0 * self.total_windows / self.total_decode_ms) if self.total_decode_ms > 0 else 0.0

    @property
    def acc_pct(self) -> float | None:
        offered = sum(p.done.draft_offered for p in self.prompts)
        if offered <= 0:
            return None
        accepted = sum(p.done.draft_accepted for p in self.prompts)
        return 100.0 * accepted / offered

    @property
    def hit_pct(self) -> float | None:
        lookups = sum(p.done.ec_lookups for p in self.prompts)
        if lookups <= 0:
            return None
        hits = sum(p.done.ec_hits for p in self.prompts)
        return 100.0 * hits / lookups


def parse_done_line(line: str) -> DoneStats:
    parts = line.strip().split()
    if len(parts) < 17 or parts[0] != "DONE":
        raise BenchError(f"malformed DONE line ({len(parts)} fields): {line!r}")
    return DoneStats(
        produced_n=int(parts[1]),
        prompt_n=int(parts[2]),
        prompt_ms=float(parts[3]),
        decode_ms=float(parts[4]),
        finish=parts[5],
        draft_accepted=int(parts[6]),
        draft_offered=int(parts[7]),
        resume=int(parts[8]),
        ec_hits=int(parts[9]),
        ec_lookups=int(parts[10]),
        ram_blobs=int(parts[11]),
        file_blobs=int(parts[12]),
        file_mb=float(parts[13]),
        read_n=int(parts[14]),
        offloaded=int(parts[15]),
        windows=int(parts[16]),
    )


def parse_gpu_compute_rows(text: str) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1]))
    return rows


def foreign_gpu_processes(rows: list[tuple[int, str]], allowed: tuple[str, ...] = ()) -> list[tuple[int, str]]:
    lower = tuple(a.lower() for a in allowed if a)
    return [(pid, name) for pid, name in rows if not any(a in name.lower() for a in lower)]


def query_gpu_hardware(gpu_index: int = 0, nvidia_smi: str = "nvidia-smi") -> GpuHardwareInfo:
    try:
        out = subprocess.run(
            [
                nvidia_smi,
                f"--id={gpu_index}",
                "--query-gpu=name,enforced.power.limit,pcie.link.gen.current,pcie.link.width.current,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise BenchError(f"cannot query GPU metadata via {nvidia_smi}: {e}") from None
    if out.returncode != 0 or not out.stdout.strip():
        raise BenchError(f"GPU metadata query failed: {out.stderr.strip()[:200]}")
    cols = [c.strip() for c in out.stdout.strip().splitlines()[0].split(",")]
    if len(cols) < 5:
        raise BenchError(f"unexpected nvidia-smi output: {out.stdout.strip()!r}")
    return GpuHardwareInfo(
        name=cols[0],
        enforced_power_limit=cols[1],
        pcie_gen=cols[2],
        pcie_width=cols[3],
        memory_total=cols[4],
    )


def check_gpu_idle(gpu_index: int = 0, allowed: tuple[str, ...] = (), nvidia_smi: str = "nvidia-smi") -> None:
    try:
        out = subprocess.run(
            [
                nvidia_smi,
                f"--id={gpu_index}",
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader",
            ],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise BenchError(f"cannot query GPU compute processes: {e}") from None
    if out.returncode != 0:
        raise BenchError(f"GPU compute-app query failed: {out.stderr.strip()[:200]}")
    foreign = foreign_gpu_processes(parse_gpu_compute_rows(out.stdout), allowed)
    if foreign:
        names = ", ".join(f"{pid}:{name}" for pid, name in foreign)
        raise BenchError(
            f"foreign GPU compute process active on GPU {gpu_index} ({names}); "
            "stop other GPU workloads or pass --skip-gpu-check explicitly"
        )


def build_engine_cmd(binary: str, model: str, pin_tiers: int | None, extra_args: list[str]) -> list[str]:
    cmd = [binary, "--model", model, "--serve", "--greedy"]
    if pin_tiers is not None:
        cmd += ["--diag-tier-vram", str(pin_tiers)]
    cmd += extra_args
    return cmd


def _format_request(kind: str, max_new: int, payload: str) -> bytes:
    if kind == "ids":
        return f"GEN {max_new} {payload}\n".encode("utf-8")
    raw = payload.encode("utf-8")
    return f"GENT {max_new} {len(raw)}\n".encode("utf-8") + raw


def run_arm(
    arm_name: str,
    binary: str,
    model: str,
    prompts: list[tuple[str, str, str]],
    max_new: int,
    warmup: int,
    pin_tiers: int | None,
    extra_args: list[str],
    timeout_s: float,
) -> ArmResult:
    cmd = build_engine_cmd(binary, model, pin_tiers, extra_args)
    with tempfile.NamedTemporaryFile(mode="w+", prefix=f"bench_abba_{arm_name}_", suffix=".log", delete=False) as logf:
        log_path = Path(logf.name)
    t_start = time.monotonic()
    stderr_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr_f,
        bufsize=0,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        while True:
            if time.monotonic() - t_start > timeout_s:
                raise BenchError(f"{arm_name}: timed out waiting for READY (see {log_path})")
            raw_line = proc.stdout.readline()
            if not raw_line:
                stderr_f.flush()
                err_tail = log_path.read_text(encoding="utf-8", errors="replace")[-600:]
                raise BenchError(f"{arm_name}: exited before READY (rc={proc.poll()}): {err_tail}")
            line = raw_line.decode("utf-8", errors="replace")
            if line.startswith("READY"):
                break
        load_s = time.monotonic() - t_start

        def run_one(label: str, kind: str, payload: str) -> PromptResult:
            proc.stdin.write(_format_request(kind, max_new, payload))
            proc.stdin.flush()
            toks: list[int] = []
            while True:
                raw_line = proc.stdout.readline()
                if not raw_line:
                    stderr_f.flush()
                    err_tail = log_path.read_text(encoding="utf-8", errors="replace")[-600:]
                    raise BenchError(f"{arm_name} ({label}): engine exited mid-request: {err_tail}")
                s = raw_line.decode("utf-8", errors="replace").strip()
                if s.startswith("T "):
                    toks.append(int(s.split()[1]))
                elif s.startswith("ERR "):
                    raise BenchError(f"{arm_name} ({label}): engine error: {s[4:]}")
                elif s.startswith("DONE "):
                    return PromptResult(label=label, tokens=toks, done=parse_done_line(s))

        for w in range(warmup):
            w_label, w_kind, w_payload = prompts[w % len(prompts)]
            run_one(f"warmup-{w}:{w_label}", w_kind, w_payload)

        results = [run_one(label, kind, payload) for label, kind, payload in prompts]
        return ArmResult(arm=arm_name, binary=binary, load_s=load_s, prompts=results)
    finally:
        try:
            proc.stdin.write(b"QUIT\n")
            proc.stdin.flush()
        except Exception:
            pass
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()
            except Exception:
                pass
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
            proc.wait(timeout=10)
        try:
            stderr_f.close()
        except Exception:
            pass
        try:
            log_path.unlink(missing_ok=True)
        except OSError:
            pass


def check_greedy_identity(a1: ArmResult, b: ArmResult, a2: ArmResult) -> tuple[bool, str]:
    for idx, (pa1, pb, pa2) in enumerate(zip(a1.prompts, b.prompts, a2.prompts)):
        if pa1.tokens != pa2.tokens:
            pos = next((i for i, (x, y) in enumerate(zip(pa1.tokens, pa2.tokens)) if x != y), min(len(pa1.tokens), len(pa2.tokens)))
            return False, f"MISMATCH (A1 vs A2 on {pa1.label} at token {pos})"
        if pa1.tokens != pb.tokens:
            pos = next((i for i, (x, y) in enumerate(zip(pa1.tokens, pb.tokens)) if x != y), min(len(pa1.tokens), len(pb.tokens)))
            return False, f"MISMATCH (A1 vs B on {pa1.label} at token {pos})"
    total_toks = sum(len(p.tokens) for p in a1.prompts)
    return True, f"IDENTICAL ({total_toks}/{total_toks} tokens across {len(a1.prompts)} prompt(s))"


def _pct_delta(val: float, base: float) -> str:
    if base == 0.0:
        return "n/a"
    return f"{((val - base) / base) * 100.0:+.2f}%"


def _fmt_opt(val: float | None, suffix: str = "%") -> str:
    return f"{val:.1f}{suffix}" if val is not None else "n/a"


def format_markdown_report(hw: GpuHardwareInfo, a1: ArmResult, b: ArmResult, a2: ArmResult,
                           parity_ok: bool, parity_msg: str) -> str:
    a_decode = 0.5 * (a1.decode_tps + a2.decode_tps)
    a_prefill = 0.5 * (a1.prefill_tps + a2.prefill_tps)
    a_ttft = 0.5 * (a1.ttft_ms + a2.ttft_ms)
    a_ms_win = 0.5 * (a1.ms_per_window + a2.ms_per_window)
    a_passes = 0.5 * (a1.passes_per_s + a2.passes_per_s)
    a_load = 0.5 * (a1.load_s + a2.load_s)
    drift = _pct_delta(a2.decode_tps, a1.decode_tps)

    lines = [
        "### Paired ABBA Benchmark Report (Pillar 7)",
        f"- **Hardware:** {hw.summary()}",
        f"- **Base (`A`):** `{a1.binary}`",
        f"- **Candidate (`B`):** `{b.binary}`",
        f"- **Greedy Token Identity:** **{'PASS' if parity_ok else 'FAIL'}** — {parity_msg}",
        f"- **Session Drift (`A2` vs `A1` decode):** `{drift}`",
        "",
        "| Arm | Load (s) | Prefill (tok/s) | TTFT (ms) | Decode c1 (tok/s) | ms/window | passes/s | Draft acc% | Cache hit% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in (a1, b, a2):
        lines.append(
            f"| {arm.arm} | {arm.load_s:.2f} | {arm.prefill_tps:.1f} | {arm.ttft_ms:.1f} | "
            f"{arm.decode_tps:.2f} | {arm.ms_per_window:.2f} | {arm.passes_per_s:.2f} | "
            f"{_fmt_opt(arm.acc_pct)} | {_fmt_opt(arm.hit_pct)} |"
        )
    lines.append(
        f"| **A mean** | {a_load:.2f} | {a_prefill:.1f} | {a_ttft:.1f} | "
        f"{a_decode:.2f} | {a_ms_win:.2f} | {a_passes:.2f} | "
        f"{_fmt_opt(a1.acc_pct)} | {_fmt_opt(a1.hit_pct)} |"
    )
    lines.append(
        f"| **B vs A mean** | {_pct_delta(b.load_s, a_load)} | {_pct_delta(b.prefill_tps, a_prefill)} | "
        f"{_pct_delta(b.ttft_ms, a_ttft)} | **{_pct_delta(b.decode_tps, a_decode)}** | "
        f"{_pct_delta(b.ms_per_window, a_ms_win)} | {_pct_delta(b.passes_per_s, a_passes)} | — | — |"
    )
    return "\n".join(lines)


def load_prompts(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    if args.tokens:
        for idx, tok_spec in enumerate(args.tokens):
            ids = ",".join(t.strip() for t in tok_spec.split(",") if t.strip())
            if not ids:
                raise BenchError(f"empty --tokens specification at index {idx}")
            out.append((f"tokens-{idx}", "ids", ids))
    if args.fixtures:
        fdir = Path(args.fixtures)
        ids_files = sorted(fdir.glob("*.ids"))
        if not ids_files:
            raise BenchError(f"no *.ids fixtures found under {fdir}")
        for fp in ids_files:
            first = fp.read_text(encoding="utf-8").splitlines()[0].strip()
            ids = ",".join(t.strip() for t in first.split(",") if t.strip())
            if ids:
                out.append((fp.stem, "ids", ids))
    if args.prompt:
        for idx, txt in enumerate(args.prompt):
            out.append((f"prompt-{idx}", "text", txt))
    if not out:
        for idx, txt in enumerate(DEFAULT_TEXT_PROMPTS):
            out.append((f"default-{idx}", "text", txt))
    return out


def parse_cli(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    raw = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in raw:
        split = raw.index("--")
        extra = raw[split + 1:]
        raw = raw[:split]
    ap = argparse.ArgumentParser(description="MoEngine paired ABBA (A1 -> B -> A2) benchmark harness")
    ap.add_argument("--base-bin", required=True, help="Baseline moengine binary (A1 / A2)")
    ap.add_argument("--new-bin", required=True, help="Candidate moengine binary (B)")
    ap.add_argument("--model", required=True, help="Checkpoint directory or model file")
    ap.add_argument("--max-new", type=int, default=128, help="Output tokens per prompt (default: 128)")
    ap.add_argument("--warmup", type=int, default=1, help="Warm-up requests per arm (default: 1)")
    ap.add_argument("--pin-tiers", type=int, default=None, help="Pin VRAM expert tier (--diag-tier-vram N)")
    ap.add_argument("--tokens", action="append", default=[], help="Comma-separated prompt token IDs (repeatable)")
    ap.add_argument("--fixtures", default="", help="Directory of *.ids prompt fixtures")
    ap.add_argument("--prompt", action="append", default=[], help="Text prompt sent via GENT (repeatable)")
    ap.add_argument("--engine-arg", action="append", default=[], help="Extra flag forwarded to both arms (repeatable)")
    ap.add_argument("--gpu-index", type=int, default=0, help="CUDA GPU index for nvidia-smi checks (default: 0)")
    ap.add_argument("--allow-gpu-process", action="append", default=[], help="Allowed GPU process substring")
    ap.add_argument("--skip-gpu-check", action="store_true", help="Skip foreign GPU compute process guard")
    ap.add_argument("--no-check-greedy", action="store_true", help="Do not fail exit code on greedy token mismatch")
    ap.add_argument("--timeout", type=float, default=600.0, help="Startup timeout per arm in seconds (default: 600)")
    ap.add_argument("--out-json", default="", help="Optional JSON report path")
    args = ap.parse_args(raw)
    return args, list(args.engine_arg) + extra


def main(argv: list[str] | None = None) -> int:
    args, extra_args = parse_cli(argv)
    try:
        prompts = load_prompts(args)
        if not args.skip_gpu_check:
            check_gpu_idle(gpu_index=args.gpu_index, allowed=tuple(args.allow_gpu_process))
        try:
            hw = query_gpu_hardware(gpu_index=args.gpu_index)
        except BenchError:
            if not args.skip_gpu_check:
                raise
            hw = GpuHardwareInfo()

        a1 = run_arm("A1", args.base_bin, args.model, prompts, args.max_new, args.warmup, args.pin_tiers, extra_args, args.timeout)
        b = run_arm("B", args.new_bin, args.model, prompts, args.max_new, args.warmup, args.pin_tiers, extra_args, args.timeout)
        a2 = run_arm("A2", args.base_bin, args.model, prompts, args.max_new, args.warmup, args.pin_tiers, extra_args, args.timeout)

        parity_ok, parity_msg = check_greedy_identity(a1, b, a2)
        report = format_markdown_report(hw, a1, b, a2, parity_ok, parity_msg)
        print(report)

        if args.out_json:
            payload = {
                "hardware": asdict(hw),
                "parity_ok": parity_ok,
                "parity_message": parity_msg,
                "arms": {
                    "A1": asdict(a1),
                    "B": asdict(b),
                    "A2": asdict(a2),
                },
            }
            Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        if not parity_ok and not args.no_check_greedy:
            return 1
        return 0
    except BenchError as e:
        print(f"bench_abba ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
