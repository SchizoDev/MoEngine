"""Offline unit tests for MoEngine quality gate scripts (KL math, loop detection, static pillars)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import degeneration_gate
import distribution_agreement
import spec_parity_gate


class TestDistributionAgreementKL(unittest.TestCase):
    def test_identical_negative_logprobs_zero_kl(self):
        rows = [
            {"token": 10, "logprob": math.log(0.7), "alts": {10: math.log(0.7), 20: math.log(0.3)}},
            {"token": 30, "logprob": math.log(0.9), "alts": {30: math.log(0.9), 40: math.log(0.1)}},
        ]
        res = distribution_agreement.compare_distributions(rows, rows)
        self.assertAlmostEqual(res["mean_kl"], 0.0, places=9)
        self.assertEqual(res["top1_rate"], 1.0)

    def test_divergent_negative_logprobs_positive_kl(self):
        ref = [{"token": 10, "logprob": math.log(0.9), "alts": {10: math.log(0.9), 20: math.log(0.1)}}]
        new = [{"token": 20, "logprob": math.log(0.9), "alts": {10: math.log(0.1), 20: math.log(0.9)}}]
        res = distribution_agreement.compare_distributions(ref, new)
        self.assertGreater(res["mean_kl"], 1.0)
        self.assertEqual(res["top1_rate"], 0.0)

    def test_disjoint_and_empty_return_inf_kl(self):
        ref = [{"token": 10, "logprob": math.log(0.9), "alts": {10: math.log(0.9)}}]
        new = [{"token": 99, "logprob": math.log(0.9), "alts": {99: math.log(0.9)}}]
        res = distribution_agreement.compare_distributions(ref, new)
        self.assertTrue(math.isinf(res["mean_kl"]))
        res_empty = distribution_agreement.compare_distributions([], [])
        self.assertTrue(math.isinf(res_empty["mean_kl"]))


class TestDegenerationGate(unittest.TestCase):
    def test_catches_reasoning_repetition_loop(self):
        loop = "I'll use git remote -v? Stop. I need actual git remote -v? " * 10
        f = degeneration_gate.check_response_quality("Done.", reasoning_content=loop)
        self.assertFalse(f.passed)
        self.assertTrue(f.loop_in_reasoning)

    def test_catches_paraphrased_self_doubt_loop(self):
        # Captured live alternating phrasing where 8-word exact n-grams vary across cycles.
        loop = (
            "I can run `git status`? No, run `git status`? I need decide. Use `git status`? "
            "I think actual expected is `git status` and `git remote -v`, but remote also invalid; "
            "actual `git remote -v` is not valid either. Should have `git remote -v`? "
            "Git supports `git remote`? No. Should use `git remote -v`? "
            "The proper is `git remote -v`? Actually `git remote` isn't a command; "
            "`git remote -v` could be `git remote -v`? I'll run `git status`? Enough. "
            "I'll use `git status`? No, I can run `git status`? Stop overthinking. "
            "I'll just run `git remote`? Hmm. Better use `git remote -v`? No, run `git remote -v`? "
        ) * 2
        f = degeneration_gate.check_response_quality("Done.", reasoning_content=loop)
        self.assertFalse(f.passed)
        self.assertTrue(f.loop_in_reasoning)
        self.assertIn("low_diversity", f.loop_gram)

    def test_catches_unclosed_think_and_empty_content(self):
        f = degeneration_gate.check_response_quality("", reasoning_content="thinking...")
        self.assertFalse(f.passed)
        self.assertTrue(f.empty_content)

        f2 = degeneration_gate.check_response_quality("<think>stuck forever")
        self.assertFalse(f2.passed)
        self.assertTrue(f2.unclosed_think)

    def test_catches_leaked_special_tokens(self):
        f = degeneration_gate.check_response_quality("Answer [/INST] leaked")
        self.assertFalse(f.passed)
        self.assertIn("[/INST]", f.leaked_tokens)

    def test_clean_response_passes(self):
        f = degeneration_gate.check_response_quality(
            "Here is the verified summary with GATE_OK_9417.",
            reasoning_content="Checked the three sections and confirmed the tag.",
        )
        self.assertTrue(f.passed)


class TestSpecParityKL(unittest.TestCase):
    def test_openai_logprobs_kl_and_top1(self):
        ref = [{"token": "a", "top_logprobs": [{"token": "a", "logprob": math.log(0.8)}, {"token": "b", "logprob": math.log(0.2)}]}]
        same = [{"token": "a", "top_logprobs": [{"token": "a", "logprob": math.log(0.8)}, {"token": "b", "logprob": math.log(0.2)}]}]
        drift = [{"token": "b", "top_logprobs": [{"token": "a", "logprob": math.log(0.2)}, {"token": "b", "logprob": math.log(0.8)}]}]
        m0, _, t0 = spec_parity_gate.kl_from_openai_logprobs(ref, same)
        m1, _, t1 = spec_parity_gate.kl_from_openai_logprobs(ref, drift)
        self.assertAlmostEqual(m0, 0.0, places=9)
        self.assertEqual(t0, 1.0)
        self.assertGreater(m1, 0.5)
        self.assertEqual(t1, 0.0)
        # Missing top_logprobs or length mismatch must fail (inf KL), never silently pass as 0.0
        m_missing, _, _ = spec_parity_gate.kl_from_openai_logprobs([{"token": "a"}], [{"token": "a"}])
        self.assertTrue(math.isinf(m_missing))
        m_len, _, t_len = spec_parity_gate.kl_from_openai_logprobs(ref + ref, same)
        self.assertTrue(math.isinf(m_len))
        self.assertAlmostEqual(t_len, 0.5, places=6)


class TestCheckPillarsCLI(unittest.TestCase):
    def test_blocks_fast_math_and_passes_clean_file(self):
        repo_root = Path(__file__).resolve().parent.parent
        script = repo_root / "tools/check_pillars.mjs"
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.cu"
            bad.write_text("float y = __expf(x);\n", encoding="utf-8")
            p_bad = subprocess.run(["node", str(script), "--files", str(bad)], capture_output=True, text=True)
            self.assertNotEqual(p_bad.returncode, 0)

            good = Path(td) / "good.cu"
            good.write_text("float y = expf(x);\n", encoding="utf-8")
            p_good = subprocess.run(["node", str(script), "--files", str(good)], capture_output=True, text=True)
            self.assertEqual(p_good.returncode, 0)

    def test_blocks_shell_true_and_engine_env_knob(self):
        repo_root = Path(__file__).resolve().parent.parent
        script = repo_root / "tools/check_pillars.mjs"
        bad_py = "+++ b/tools/offline_tool.py\n@@ -1,0 +2,1 @@\n+subprocess.run(cmd, shell=True)\n"
        env_cpp = '+++ b/src/models/hy4flash/session.cpp\n@@ -1,0 +2,1 @@\n+const char* v = std::getenv("MOENGINE_FOO");\n'
        ok_env = (
            '+++ b/src/program/server/cli.cpp\n@@ -1,0 +2,2 @@\n'
            '+const char* k = std::getenv("MOENGINE_API_KEY");\n'
            '+const char* d = std::getenv("CUDA_VISIBLE_DEVICES");\n'
        )
        node_code = (
            f"import {{ parseUnifiedDiff, scanAddedLines }} from {json.dumps(script.as_uri())};"
            f"const f1 = scanAddedLines(parseUnifiedDiff({json.dumps(bad_py)}));"
            f"const f2 = scanAddedLines(parseUnifiedDiff({json.dumps(env_cpp)}));"
            f"const f3 = scanAddedLines(parseUnifiedDiff({json.dumps(ok_env)}));"
            "console.log(JSON.stringify({f1, f2, f3}));"
        )
        proc = subprocess.run(["node", "--input-type=module", "-e", node_code], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)
        self.assertTrue(any(x["rule"] == "no-shell-true-subprocess" and x["severity"] == "BLOCK" for x in out["f1"]))
        self.assertTrue(any(x["rule"] == "no-engine-env-knobs" and x["severity"] == "BLOCK" for x in out["f2"]))
        self.assertEqual(out["f3"], [])

    def test_blocks_stream_swap_race_and_cub_radix_sort_and_warns_inline_ptx(self):
        repo_root = Path(__file__).resolve().parent.parent
        script = repo_root / "tools/check_pillars.mjs"
        bad_diff = "\n".join([
            "+++ b/src/models/nemochonk/session.cpp",
            "@@ -1,0 +2,1 @@",
            "+if (stream_ == side_stream_) run();",
            "+++ b/src/kernels/cuda/sampler.cu",
            "@@ -1,0 +2,2 @@",
            "+#include <cub/cub.cuh>",
            '+asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));',
        ]) + "\n"
        node_code = (
            f"import {{ parseUnifiedDiff, scanAddedLines }} from {json.dumps(script.as_uri())};"
            f"console.log(JSON.stringify(scanAddedLines(parseUnifiedDiff({json.dumps(bad_diff)}))));"
        )
        proc = subprocess.run(["node", "--input-type=module", "-e", node_code], capture_output=True, text=True, check=True)
        findings = json.loads(proc.stdout)
        by_rule = {x["rule"]: x["severity"] for x in findings}
        self.assertEqual(by_rule.get("no-stream-swap-pointer-eq"), "BLOCK")
        self.assertEqual(by_rule.get("no-cub-device-radix-sort"), "BLOCK")
        self.assertEqual(by_rule.get("no-inline-fast-math-ptx"), "WARN")

    def test_catches_tanh_approx_and_full_tree_mode(self):
        repo_root = Path(__file__).resolve().parent.parent
        script = repo_root / "tools/check_pillars.mjs"
        tanh_diff = "\n".join([
            "+++ b/src/prefill/moe_mxfp8.cu",
            "@@ -1,0 +2,1 @@",
            '+asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));',
        ]) + "\n"
        node_code = (
            f"import {{ parseUnifiedDiff, scanAddedLines }} from {json.dumps(script.as_uri())};"
            f"console.log(JSON.stringify(scanAddedLines(parseUnifiedDiff({json.dumps(tanh_diff)}))));"
        )
        proc = subprocess.run(["node", "--input-type=module", "-e", node_code], capture_output=True, text=True, check=True)
        findings = json.loads(proc.stdout)
        self.assertTrue(any(x["rule"] == "no-inline-fast-math-ptx" for x in findings))
        ft = subprocess.run(["node", str(script), "--full-tree"], cwd=str(repo_root), capture_output=True, text=True)
        self.assertEqual(ft.returncode, 0, ft.stderr)

    def test_quality_gate_fails_when_required_checks_missing(self):
        repo_root = Path(__file__).resolve().parent.parent
        gate = repo_root / "tools/run_quality_gate.py"
        with tempfile.TemporaryDirectory() as td:
            receipt = Path(td) / "receipt.json"
            proc = subprocess.run(
                [sys.executable, str(gate), "--receipt", str(receipt)],
                cwd=td,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            data = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "FAIL")
            self.assertTrue(any(not c["passed"] for c in data["checks"]))
            # Verify frozen receipt schema keys
            for key in (
                "status", "coverage", "target_mode", "head_sha", "dirty", "timestamp_utc",
                "binary_sha256", "session_suite_mode", "model", "candidate_url",
                "max_context_tested", "gpu_hardware", "foreign_gpu_procs", "watchdogs",
                "spec_acc_pct", "checks", "skipped",
            ):
                self.assertIn(key, data, f"missing frozen receipt key: {key}")
            self.assertIsInstance(data["foreign_gpu_procs"], list)
            self.assertTrue(data["timestamp_utc"].endswith("Z"))

    def test_quality_gate_fail_closed_for_managed_and_external_missing_args(self):
        repo_root = Path(__file__).resolve().parent.parent
        gate = repo_root / "tools/run_quality_gate.py"
        with tempfile.TemporaryDirectory() as td:
            r1 = Path(td) / "r1.json"
            p1 = subprocess.run(
                [sys.executable, str(gate), "--session-suite", "fast", "--target-mode", "managed", "--receipt", str(r1)],
                cwd=str(repo_root), capture_output=True, text=True,
            )
            self.assertEqual(p1.returncode, 2)
            d1 = json.loads(r1.read_text(encoding="utf-8"))
            self.assertEqual(d1["status"], "FAIL")
            self.assertEqual(d1["coverage"], "session-fast")

            r2 = Path(td) / "r2.json"
            p2 = subprocess.run(
                [sys.executable, str(gate), "--target-mode", "external-remote", "--receipt", str(r2)],
                cwd=str(repo_root), capture_output=True, text=True,
            )
            self.assertEqual(p2.returncode, 2)
            d2 = json.loads(r2.read_text(encoding="utf-8"))
            self.assertEqual(d2["status"], "FAIL")
            self.assertIsNone(d2["binary_sha256"])

    def test_run_timeout_terminates_process_group(self):
        import run_quality_gate as rqg
        rec = rqg._run(
            "sleep_timeout",
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout=1,
        )
        self.assertFalse(rec["passed"])
        self.assertEqual(rec["returncode"], 124)
        self.assertIn("timeout", rec.get("error", ""))


if __name__ == "__main__":
    unittest.main()
