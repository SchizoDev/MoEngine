#!/usr/bin/env python3
"""Single-command MoEngine Quality Gate orchestrator.

Runs Tier 0 (static 7-Pillar check + offline unit tests) and optional Tier 1 (GPU ctest + live parity/degeneration),
emitting a machine-readable `.moengine-gate-receipt.json` bound to the current git HEAD SHA.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _redact_cmd(cmd: list[str]) -> list[str]:
    out: list[str] = []
    redact_next = False
    for tok in cmd:
        if redact_next:
            out.append("***")
            redact_next = False
        elif tok == "--api-key":
            out.append(tok)
            redact_next = True
        elif tok.startswith("--api-key="):
            out.append("--api-key=***")
        else:
            out.append(tok)
    return out


def _run(name: str, cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    ok = proc.returncode == 0
    tag = "PASS" if ok else "FAIL"
    safe_cmd = _redact_cmd(cmd)
    print(f"[{tag}] {name}: {' '.join(safe_cmd)}")
    if not ok:
        if proc.stdout.strip():
            print(proc.stdout.strip()[:1500])
        if proc.stderr.strip():
            print(proc.stderr.strip()[:1500], file=sys.stderr)
    return {
        "name": name,
        "cmd": safe_cmd,
        "returncode": proc.returncode,
        "passed": ok,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MoEngine Quality Gate Orchestrator")
    ap.add_argument("--diff-base", default="", help="Optional git range for check_pillars.mjs (default: working tree)")
    ap.add_argument("--build-dir", default="", help="If set, run ctest in this build directory")
    ap.add_argument("--candidate-url", default="", help="Optional live MoEngine URL for degeneration/vLLM parity gates")
    ap.add_argument("--reference-url", default="", help="Optional reference vLLM URL for Tier 1A KL parity")
    ap.add_argument("--model", default="", help="Model name for live endpoint gates")
    ap.add_argument("--api-key", default=os.environ.get("MOENGINE_API_KEY", ""), help="Optional Bearer API key for live gates (or MOENGINE_API_KEY env)")
    ap.add_argument("--tiers", default="1,2", help="Comma-separated vLLM parity tiers to run (default: 1,2)")
    ap.add_argument("--receipt", default=".moengine-gate-receipt.json", help="Output receipt JSON path")
    args = ap.parse_args(argv)

    checks = []
    skipped = []

    def _require(name: str, req_file: str, cmd: list[str]) -> None:
        if not Path(req_file).exists():
            print(f"[FAIL] {name}: missing required check file '{req_file}'", file=sys.stderr)
            checks.append({
                "name": name,
                "cmd": _redact_cmd(cmd),
                "returncode": 127,
                "passed": False,
                "error": f"missing required check file: {req_file}",
            })
            return
        checks.append(_run(name, cmd))

    pillar_cmd = ["node", "tools/check_pillars.mjs"]
    if args.diff_base:
        pillar_cmd += ["--diff", args.diff_base]
    _require("pillars", "tools/check_pillars.mjs", pillar_cmd)
    _require("pillars_full_tree", "tools/check_pillars.mjs", ["node", "tools/check_pillars.mjs", "--full-tree"])
    for script in (
        "tools/check_platform_boundary.sh",
        "tools/check_stderr_logging.sh",
        "tools/check_model_layering.sh",
        "tools/check_cu_includes.sh",
        "tools/check_plugin_layering.sh",
    ):
        _require(Path(script).stem, script, ["bash", script])
    _require("web_logs_tests", "tests/web/test_web_logs.cjs", ["node", "tests/web/test_web_logs.cjs"])
    _require("webui_contract_tests", "tests/web/test_webui_contract.mjs", ["node", "tests/web/test_webui_contract.mjs"])
    _require("quality_gate_unit_tests", "tools/test_quality_gates.py", [sys.executable, "-m", "unittest", "tools/test_quality_gates.py"])
    _require("model_metadata_tests", "tools/test_model_metadata.py", [
        sys.executable, "-c",
        "import tools.test_model_metadata as m; "
        "m.test_moengine_models_defaults_to_all(); "
        "m.test_one_entry_per_official_engine_model(); "
        "m.test_entries(); "
        "print('model_metadata: ok')",
    ])
    _require("tools_fixes_unit_tests", "tools/test_tools_fixes.py", [sys.executable, "-m", "unittest", "tools/test_tools_fixes.py"])
    _require("architecture_contract_tests", "tools/test_architecture_contracts.py", [sys.executable, "-m", "unittest", "tools/test_architecture_contracts.py"])
    _require("bench_abba_unit_tests", "tools/test_bench_abba.py", [
        sys.executable, "-c",
        "import sys, unittest; sys.path.insert(0, 'tools'); "
        "suite = unittest.defaultTestLoader.loadTestsFromName('test_bench_abba'); "
        "res = unittest.TextTestRunner(verbosity=1).run(suite); "
        "sys.exit(0 if res.wasSuccessful() else 1)",
    ])
    engine_bin = Path(os.environ.get("MOENGINE_BIN") or "bin/moengine")
    if engine_bin.is_file():
        checks.append(_run("serve_launcher_tests", [sys.executable, "-m", "unittest", "tools/test_serve_launcher.py"]))
    else:
        skipped.append({"name": "serve_launcher_tests", "status": "SKIP", "reason": f"{engine_bin} not built"})
    if args.build_dir:
        checks.append(_run("ctest", ["ctest", "--test-dir", args.build_dir, "--output-on-failure"]))
        cache_path = Path(args.build_dir) / "CMakeCache.txt"
        plugins_val = ""
        if cache_path.is_file():
            for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MOENGINE_PLUGINS:"):
                    plugins_val = line.split("=", 1)[1].strip().strip('"').strip()
                    break
        if not plugins_val:
            _require("check_core_symbols", "tools/check_core_symbols.sh", ["bash", "tools/check_core_symbols.sh", args.build_dir])
        else:
            skipped.append({"name": "check_core_symbols", "status": "SKIP", "reason": f"plugins build (MOENGINE_PLUGINS={plugins_val})"})
    else:
        skipped.append({"name": "ctest", "status": "SKIP", "reason": "--build-dir not specified"})
        skipped.append({"name": "check_core_symbols", "status": "SKIP", "reason": "--build-dir not specified"})
    if args.candidate_url and args.model:
        deg_cmd = [
            sys.executable, "tools/degeneration_gate.py",
            "--url", args.candidate_url, "--model", args.model,
        ]
        if args.api_key:
            deg_cmd += [f"--api-key={args.api_key}"]
        checks.append(_run("degeneration_gate", deg_cmd))
        vp_cmd = [
            sys.executable, "tools/ci/vllm_parity_gate.py",
            "--candidate-url", args.candidate_url, "--model", args.model, "--tiers", args.tiers,
        ]
        if args.api_key:
            vp_cmd += [f"--api-key={args.api_key}"]
        if args.reference_url:
            vp_cmd += ["--reference-url", args.reference_url, "--require-reference"]
        checks.append(_run("vllm_parity_gate", vp_cmd))
    else:
        skipped.append({"name": "live_endpoint_gates", "status": "SKIP", "reason": "--candidate-url/--model not specified"})

    passed = all(c["passed"] for c in checks) and len(checks) > 0
    receipt = {
        "status": "PASS" if passed else "FAIL",
        "coverage": "full-tree",
        "head_sha": _git_head(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "checks": checks,
        "skipped": skipped,
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Quality gate receipt written to {args.receipt} (status={receipt['status']})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
