#!/usr/bin/env python3
"""Real-hardware Phase 1/2 smoke & admission gate runner for local agents (agy / pi).

Runs on 16-32 GB Blackwell GPUs (RTX 5090 Mobile 24 GB reference configuration):
  1. Builds moengine + safetensors_schema_test and runs CPU ctest suite.
  2. Verifies --ple-row-cache strict validation (Issue #54) rejects garbage/oversized values (exit 2).
  3. Verifies --min-h2d-gbps admission gate passes at --min-h2d-gbps and quarantines (exit 3) at 999 GB/s.
  4. Optional VRAM peak check is reserved for external nvidia-smi harness (not invoked here).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str], cwd: Path | None = None, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, capture_output=True, timeout=timeout)


def main() -> int:
    ap = argparse.ArgumentParser(description="Real-hardware Phase 1/2 smoke gate for MoEngine")
    ap.add_argument("--repo", default=".", help="Path to MoEngine checkout")
    ap.add_argument("--build-dir", default="build", help="CMake build directory")
    ap.add_argument("--model", required=True, help="Path to model file on host")
    ap.add_argument("--min-h2d-gbps", type=float, default=20.0, help="Expected passing H2D threshold in GB/s")
    ap.add_argument("--skip-build", action="store_true", help="Skip cmake --build step")
    ap.add_argument("--report-json", default="", help="Optional JSON output path")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    build_dir = (repo / args.build_dir).resolve()
    moengine_bin = repo / "bin" / "moengine"
    if not moengine_bin.exists():
        moengine_bin = build_dir / "moengine"
    checks: list[dict[str, object]] = []

    if not args.skip_build:
        p = run_cmd(
            ["cmake", "--build", str(build_dir), "--target", "moengine", "safetensors_schema_test", "slot_modifiers_test", "-j"],
            cwd=repo,
        )
        checks.append({"name": "build_targets", "passed": p.returncode == 0, "rc": p.returncode})
        if p.returncode != 0:
            print(p.stderr, file=sys.stderr)
            return 1

    # 1. CPU unit tests for Phase 1/3 seams (.safetensors + SlotModifier)
    p = run_cmd(
        ["ctest", "--test-dir", str(build_dir), "-R", "^(safetensors_schema_test|slot_modifiers_test)$", "--output-on-failure"],
        cwd=repo,
    )
    checks.append({"name": "phase1_unit_tests", "passed": p.returncode == 0, "rc": p.returncode})

    # 2. Issue #54: --ple-row-cache rejects garbage and oversized values with exit code 2
    p_bad = run_cmd([str(moengine_bin), "--model", args.model, "--ple-row-cache", "bogus", "--tokens", "1"], cwd=repo)
    p_big = run_cmd([str(moengine_bin), "--model", args.model, "--ple-row-cache", "999999999", "--tokens", "1"], cwd=repo)
    checks.append({
        "name": "ple_row_cache_validation",
        "passed": p_bad.returncode == 2 and p_big.returncode == 2,
        "rc_bogus": p_bad.returncode,
        "rc_oversized": p_big.returncode,
    })

    # 3. PCIe H2D admission gate: pass at --min-h2d-gbps, quarantine (exit 3) at 999 GB/s
    p_pass = run_cmd([
        str(moengine_bin), "--model", args.model,
        "--min-h2d-gbps", str(args.min_h2d_gbps), "--tokens", "1", "--max-new", "1",
    ], cwd=repo)
    p_quar = run_cmd([
        str(moengine_bin), "--model", args.model,
        "--min-h2d-gbps", "999", "--tokens", "1", "--max-new", "1",
    ], cwd=repo)
    checks.append({
        "name": "pcie_h2d_admission_gate",
        "passed": p_pass.returncode == 0 and p_quar.returncode == 3,
        "rc_pass": p_pass.returncode,
        "rc_quarantine": p_quar.returncode,
    })

    passed_all = all(bool(c["passed"]) for c in checks)
    if args.report_json:
        Path(args.report_json).write_text(json.dumps({"passed": passed_all, "checks": checks}, indent=2), encoding="utf-8")

    for c in checks:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']}: {json.dumps(c)}")
    return 0 if passed_all else 1


if __name__ == "__main__":
    sys.exit(main())
