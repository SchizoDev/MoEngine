#!/usr/bin/env python3
"""Single-command MoEngine Quality Gate orchestrator.

Runs Tier 0 (static 7-Pillar check + offline unit tests) and optional Tier 1 (GPU ctest + live
session stress suite / degeneration / vLLM parity), emitting a provenance-rich `.moengine-gate-receipt.json`
bound to the current git HEAD SHA.
Authored by Gemini (Antigravity).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import _live_harness as lh  # noqa: E402
import session_stress_suite as sss  # noqa: E402


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _git_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], text=True)
        return bool(out.strip())
    except Exception:
        return True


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


def _run(name: str, cmd: list[str], *, timeout: int = 300, env: dict[str, str] | None = None) -> dict[str, Any]:
    safe_cmd = _redact_cmd(cmd)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
        shell=False,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        pgid = proc.pid
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
        rc = 124

    ok = (rc == 0) and not timed_out
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}: {' '.join(safe_cmd)}")
    if not ok:
        if timed_out:
            print(f"[TIMEOUT] {name} exceeded {timeout}s (process group terminated)", file=sys.stderr)
        if stdout and stdout.strip():
            print(stdout.strip()[:1500])
        if stderr and stderr.strip():
            print(stderr.strip()[:1500], file=sys.stderr)
    rec: dict[str, Any] = {
        "name": name,
        "cmd": safe_cmd,
        "returncode": rc,
        "passed": ok,
    }
    if timed_out:
        rec["error"] = f"timeout after {timeout}s"
    return rec


def _verify_real_server(candidate_url: str, model: str, api_key: str) -> tuple[bool, str]:
    base = candidate_url.rstrip("/")
    st_m, body_m, _ = lh.http_json(f"{base}/v1/models", timeout=20.0, api_key=api_key)
    if st_m != 200 or not isinstance(body_m, dict):
        return False, f"/v1/models returned HTTP {st_m}"
    ids = [m.get("id") for m in body_m.get("data", []) if isinstance(m, dict)]
    if model not in ids:
        return False, f"model {model!r} not in /v1/models ({ids})"
    st_met, txt_met, _ = lh.http_text(f"{base}/metrics", timeout=20.0, api_key=api_key)
    if st_met != 200 or "moengine_slots_active" not in txt_met:
        return False, f"/metrics missing moengine_slots_active (HTTP {st_met})"
    return True, "ok"


def _write_receipt(path: str, receipt: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Quality gate receipt written to {path} (status={receipt['status']})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MoEngine Quality Gate Orchestrator")
    ap.add_argument("--diff-base", default="", help="Optional git range for check_pillars.mjs (default: working tree)")
    ap.add_argument("--build-dir", default="", help="If set, run ctest in this build directory")
    ap.add_argument("--engine-bin", default="", help="Path to built moengine binary")
    ap.add_argument("--session-suite", choices=("off", "fast", "full"), default="off")
    ap.add_argument("--target-mode", choices=("", "managed", "external-local", "external-remote"), default="")
    ap.add_argument("--parity-mode", choices=("strict", "adaptive"), default="adaptive")
    ap.add_argument("--require-real-server", action="store_true", help="Fail closed unless a real MoEngine server is verified")
    ap.add_argument("--candidate-url", default="", help="Optional live MoEngine URL for degeneration/vLLM parity/session gates")
    ap.add_argument("--reference-url", default="", help="Optional reference vLLM URL for Tier 1A KL parity")
    ap.add_argument("--model", default="", help="Model name for live endpoint gates")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key for live gates (or MOENGINE_API_KEY env)")
    ap.add_argument("--api-key-file", default="", help="Optional file containing Bearer API key")
    ap.add_argument("--extra-server-arg", action="append", default=[], help="Extra arg passed to managed moengine serve")
    ap.add_argument("--tiers", default="1,2", help="Comma-separated vLLM parity tiers to run (default: 1,2)")
    ap.add_argument("--receipt", default=".moengine-gate-receipt.json", help="Output receipt JSON path")
    args = ap.parse_args(argv)

    api_key = lh.read_api_key(args)
    session_mode = args.session_suite
    require_real = args.require_real_server or (session_mode != "off")

    target_mode = args.target_mode
    if not target_mode:
        if session_mode != "off":
            target_mode = "managed" if (args.engine_bin and not args.candidate_url) else (
                "external-local" if (args.candidate_url and sss.is_loopback_url(args.candidate_url)) else "external-remote"
            )
        elif args.candidate_url:
            target_mode = "external-local" if sss.is_loopback_url(args.candidate_url) else "external-remote"
        else:
            target_mode = "static-only"

    coverage = "static-only" if session_mode == "off" else f"session-{session_mode}"

    # Scoped fail-closed live gate validation
    config_err = ""
    if target_mode == "managed" and session_mode != "off":
        if not args.engine_bin or not args.model:
            config_err = "--target-mode managed with --session-suite requires both --engine-bin and --model"
    elif target_mode in ("external-local", "external-remote") or (require_real and target_mode != "managed"):
        if not args.candidate_url or not args.model:
            config_err = f"--target-mode {target_mode} / --require-real-server requires both --candidate-url and --model"

    if config_err:
        print(f"[FAIL] configuration: {config_err}", file=sys.stderr)
        receipt = {
            "status": "FAIL",
            "coverage": coverage,
            "target_mode": target_mode,
            "head_sha": _git_head(),
            "dirty": _git_dirty(),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "binary_sha256": None,
            "session_suite_mode": session_mode,
            "model": args.model or None,
            "candidate_url": args.candidate_url or None,
            "max_context_tested": 0,
            "gpu_hardware": {"name": "unknown", "vram_mib": 0, "enforced_power_limit_w": 0.0},
            "foreign_gpu_procs": [],
            "watchdogs": {
                "metrics_idle": False,
                "plateau_rss_vram": False,
                "disk_cache_zero_bcs": False,
                "degeneration": False,
                "speculative_acc": "skipped-no-draft",
            },
            "spec_acc_pct": None,
            "checks": [{"name": "configuration", "cmd": [], "returncode": 2, "passed": False, "error": config_err}],
            "skipped": [],
        }
        _write_receipt(args.receipt, receipt)
        return 2

    checks: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    def _require(name: str, req_file: str, cmd: list[str], *, timeout: int = 300, env: dict[str, str] | None = None) -> None:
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
        checks.append(_run(name, cmd, timeout=timeout, env=env))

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
    _require("session_stress_suite_unit_tests", "tools/test_session_stress_suite.py", [sys.executable, "-m", "unittest", "tools/test_session_stress_suite.py"])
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

    engine_bin_str = args.engine_bin or os.environ.get("MOENGINE_BIN") or "bin/moengine"
    engine_bin = Path(engine_bin_str)
    if engine_bin.is_file():
        launcher_env = {**os.environ, "MOENGINE_BIN": str(engine_bin)}
        checks.append(_run("serve_launcher_tests", [sys.executable, "-m", "unittest", "tools/test_serve_launcher.py"], env=launcher_env))
    else:
        skipped.append({"name": "serve_launcher_tests", "status": "SKIP", "reason": f"{engine_bin} not built"})

    if args.build_dir:
        checks.append(_run("ctest", ["ctest", "--test-dir", args.build_dir, "--output-on-failure"], timeout=600))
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

    # Prepare child env for auth (never pass --api-key=<secret> on child argv)
    child_env = dict(os.environ)
    if api_key and not args.api_key_file:
        child_env["MOENGINE_API_KEY"] = api_key

    binary_sha: str | None = None
    if target_mode != "external-remote" and engine_bin.is_file():
        binary_sha = sss.sha256_file(engine_bin)

    resolved_candidate_url: str | None = args.candidate_url or None
    max_context_tested = 0
    gpu_hw: dict[str, Any] = {"name": "unknown", "vram_mib": 0, "enforced_power_limit_w": 0.0}
    foreign_procs: list[dict[str, Any]] = []
    watchdogs: dict[str, Any] = {
        "metrics_idle": "skipped-external" if target_mode == "external-local" else ("skipped-remote" if target_mode == "external-remote" else False),
        "plateau_rss_vram": "skipped-external" if target_mode == "external-local" else ("skipped-remote" if target_mode == "external-remote" else False),
        "disk_cache_zero_bcs": "skipped-external" if target_mode == "external-local" else ("skipped-remote" if target_mode == "external-remote" else False),
        "degeneration": True,
        "speculative_acc": "skipped-no-draft",
    }
    if target_mode == "static-only":
        watchdogs = {
            "metrics_idle": "skipped-external",
            "plateau_rss_vram": "skipped-external",
            "disk_cache_zero_bcs": "skipped-external",
            "degeneration": True,
            "speculative_acc": "skipped-no-draft",
        }
    spec_acc_pct: float | None = None

    if require_real and target_mode in ("external-local", "external-remote") and args.candidate_url and args.model:
        ok_srv, msg_srv = _verify_real_server(args.candidate_url, args.model, api_key)
        checks.append({
            "name": "verify_real_server",
            "cmd": ["GET", f"{args.candidate_url.rstrip('/')}/v1/models", f"{args.candidate_url.rstrip('/')}/metrics"],
            "returncode": 0 if ok_srv else 1,
            "passed": ok_srv,
            **({} if ok_srv else {"error": msg_srv}),
        })

    if session_mode != "off":
        with tempfile.NamedTemporaryFile(prefix="moengine_suite_rep_", suffix=".json", delete=False) as tf:
            rep_path = tf.name
        try:
            suite_cmd = [
                sys.executable, "tools/session_stress_suite.py",
                "--profile", session_mode,
                "--target-mode", target_mode,
                "--parity-mode", args.parity_mode,
                "--model", args.model,
                "--report-json", rep_path,
            ]
            if target_mode == "managed":
                suite_cmd += ["--engine-bin", str(engine_bin)]
                for ea in args.extra_server_arg:
                    suite_cmd += ["--extra-server-arg", ea]
            else:
                suite_cmd += ["--candidate-url", args.candidate_url]
            if args.api_key_file:
                suite_cmd += ["--api-key-file", args.api_key_file]
            suite_timeout = 600 if session_mode == "fast" else 3600
            checks.append(_run(f"session_stress_suite_{session_mode}", suite_cmd, timeout=suite_timeout, env=child_env))
            if Path(rep_path).is_file() and Path(rep_path).stat().st_size > 0:
                srep = json.loads(Path(rep_path).read_text(encoding="utf-8"))
                resolved_candidate_url = srep.get("candidate_url") or resolved_candidate_url
                binary_sha = srep.get("binary_sha256") if target_mode == "external-remote" else (srep.get("binary_sha256") or binary_sha)
                max_context_tested = int(srep.get("max_context_tested") or 0)
                if isinstance(srep.get("gpu_hardware"), dict):
                    gpu_hw = srep["gpu_hardware"]
                if isinstance(srep.get("foreign_gpu_procs"), list):
                    foreign_procs = srep["foreign_gpu_procs"]
                if isinstance(srep.get("watchdogs"), dict):
                    watchdogs = srep["watchdogs"]
                spec_acc_pct = srep.get("spec_acc_pct")
        finally:
            try:
                Path(rep_path).unlink(missing_ok=True)
            except OSError:
                pass

    if args.candidate_url and args.model:
        if session_mode != "fast":
            deg_cmd = [
                sys.executable, "tools/degeneration_gate.py",
                "--url", args.candidate_url, "--model", args.model,
            ]
            if args.api_key_file:
                deg_cmd += ["--api-key-file", args.api_key_file]
            checks.append(_run("degeneration_gate", deg_cmd, timeout=1200, env=child_env))
        else:
            skipped.append({"name": "degeneration_gate", "status": "SKIP", "reason": "covered by --session-suite fast"})
        vp_cmd = [
            sys.executable, "tools/ci/vllm_parity_gate.py",
            "--candidate-url", args.candidate_url, "--model", args.model, "--tiers", args.tiers,
        ]
        if args.reference_url:
            vp_cmd += ["--reference-url", args.reference_url, "--require-reference"]
        checks.append(_run("vllm_parity_gate", vp_cmd, timeout=600, env=child_env))
    elif session_mode == "off":
        skipped.append({"name": "live_endpoint_gates", "status": "SKIP", "reason": "--candidate-url/--model not specified"})

    passed = all(c["passed"] for c in checks) and len(checks) > 0
    receipt = {
        "status": "PASS" if passed else "FAIL",
        "coverage": coverage,
        "target_mode": target_mode,
        "head_sha": _git_head(),
        "dirty": _git_dirty(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "binary_sha256": binary_sha,
        "session_suite_mode": session_mode,
        "model": args.model or None,
        "candidate_url": resolved_candidate_url,
        "max_context_tested": max_context_tested,
        "gpu_hardware": gpu_hw,
        "foreign_gpu_procs": foreign_procs,
        "watchdogs": watchdogs,
        "spec_acc_pct": spec_acc_pct,
        "checks": checks,
        "skipped": skipped,
    }
    _write_receipt(args.receipt, receipt)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
