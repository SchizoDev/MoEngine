"""Offline unit tests for tools/bench_abba.py (paired A1 -> B -> A2 benchmark & roofline harness)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import bench_abba


def _make_mock_engine(path: Path, tag: str, token_offset: int, decode_ms: float, trace_file: Path) -> Path:
    script = f"""#!{sys.executable}
import sys
from pathlib import Path

trace = Path({str(trace_file)!r})
with trace.open("a", encoding="utf-8") as f:
    f.write("{tag}:" + " ".join(sys.argv[1:]) + "\\n")

print("READY", flush=True)
inp = sys.stdin.buffer
while True:
    raw = inp.readline()
    if not raw:
        break
    line = raw.decode("utf-8").strip()
    if line == "QUIT":
        break
    if line.startswith("GEN "):
        parts = line.split(" ", 2)
        max_new = int(parts[1])
    elif line.startswith("GENT "):
        parts = line.split()
        max_new = int(parts[1])
        nbytes = int(parts[2])
        payload = inp.read(nbytes)
        assert len(payload) == nbytes
    else:
        continue
    for t in range(max_new):
        print(f"T {{100 + t + {token_offset}}}", flush=True)
    # produced_n prompt_n prompt_ms decode_ms finish draft_acc draft_off resume hits lookups ram file file_mb read_n offloaded windows
    print(f"DONE {{max_new}} 64 20.0 {decode_ms:.1f} length 6 8 0 90 100 10 0 0.0 64 0 4", flush=True)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class BenchAbbaTests(unittest.TestCase):
    def test_parse_done_line_and_metrics(self):
        d = bench_abba.parse_done_line("DONE 16 128 32.0 200.0 length 9 12 0 80 100 20 0 0.0 128 0 8")
        self.assertEqual(d.produced_n, 16)
        self.assertEqual(d.windows, 8)
        self.assertAlmostEqual(d.prefill_tps, 4000.0)
        self.assertAlmostEqual(d.decode_tps, 80.0)
        self.assertAlmostEqual(d.ms_per_window, 25.0)
        self.assertAlmostEqual(d.passes_per_s, 40.0)
        self.assertAlmostEqual(d.acc_pct, 75.0)
        self.assertAlmostEqual(d.hit_pct, 80.0)

    def test_abba_order_pin_tiers_and_markdown_table(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            trace = d / "trace.log"
            out_json = d / "report.json"
            base_bin = _make_mock_engine(d / "base_engine.py", "BASE", 0, 200.0, trace)
            new_bin = _make_mock_engine(d / "new_engine.py", "NEW", 0, 160.0, trace)

            hw = bench_abba.GpuHardwareInfo(
                name="NVIDIA GeForce RTX 5090 Laptop GPU",
                enforced_power_limit="175.00 W",
                pcie_gen="5",
                pcie_width="8",
                memory_total="24463 MiB",
            )
            buf = io.StringIO()
            with (
                mock.patch.object(bench_abba, "check_gpu_idle", return_value=None),
                mock.patch.object(bench_abba, "query_gpu_hardware", return_value=hw),
                contextlib.redirect_stdout(buf),
            ):
                rc = bench_abba.main([
                    "--base-bin", str(base_bin),
                    "--new-bin", str(new_bin),
                    "--model", "/tmp/fake-model",
                    "--tokens", "1,2,3,4",
                    "--max-new", "8",
                    "--warmup", "1",
                    "--pin-tiers", "4",
                    "--out-json", str(out_json),
                ])
            self.assertEqual(rc, 0)
            lines = trace.read_text(encoding="utf-8").splitlines()
            self.assertEqual([l.split(":", 1)[0] for l in lines], ["BASE", "NEW", "BASE"])
            for l in lines:
                self.assertIn("--diag-tier-vram 4", l)
                self.assertIn("--serve", l)
                self.assertIn("--greedy", l)

            md = buf.getvalue()
            self.assertIn("NVIDIA GeForce RTX 5090 Laptop GPU", md)
            self.assertIn("175.00 W", md)
            self.assertIn("PCIe Gen5 x8", md)
            self.assertIn("IDENTICAL (8/8 tokens", md)
            self.assertIn("ms/window", md)
            self.assertIn("passes/s", md)
            self.assertIn("+25.00%", md)  # 160 ms vs 200 ms -> +25% tok/s

            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(payload["parity_ok"])
            self.assertEqual(payload["arms"]["B"]["arm"], "B")

    def test_greedy_mismatch_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            trace = d / "trace.log"
            base_bin = _make_mock_engine(d / "base_engine.py", "BASE", 0, 200.0, trace)
            new_bin = _make_mock_engine(d / "new_engine.py", "NEW", 1, 200.0, trace)

            buf = io.StringIO()
            with (
                mock.patch.object(bench_abba, "check_gpu_idle", return_value=None),
                mock.patch.object(bench_abba, "query_gpu_hardware", return_value=bench_abba.GpuHardwareInfo()),
                contextlib.redirect_stdout(buf),
            ):
                rc = bench_abba.main([
                    "--base-bin", str(base_bin),
                    "--new-bin", str(new_bin),
                    "--model", "/tmp/fake-model",
                    "--tokens", "1,2,3",
                    "--max-new", "4",
                    "--warmup", "0",
                ])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL", buf.getvalue())
            self.assertIn("MISMATCH (A1 vs B", buf.getvalue())

    def test_gent_wire_format_and_text_prompts(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            trace = d / "trace.log"
            base_bin = _make_mock_engine(d / "base_engine.py", "BASE", 0, 100.0, trace)
            new_bin = _make_mock_engine(d / "new_engine.py", "NEW", 0, 100.0, trace)
            buf = io.StringIO()
            with (
                mock.patch.object(bench_abba, "check_gpu_idle", return_value=None),
                mock.patch.object(bench_abba, "query_gpu_hardware", return_value=bench_abba.GpuHardwareInfo()),
                contextlib.redirect_stdout(buf),
            ):
                rc = bench_abba.main([
                    "--base-bin", str(base_bin),
                    "--new-bin", str(new_bin),
                    "--model", "/tmp/fake-model",
                    "--prompt", "Hello Blackwell — test UTF-8 bytes!",
                    "--max-new", "4",
                    "--warmup", "1",
                ])
            self.assertEqual(rc, 0)
            self.assertIn("IDENTICAL (4/4 tokens", buf.getvalue())

    def test_foreign_gpu_process_refused(self):
        fake_proc = mock.Mock(returncode=0, stdout="4242, /usr/bin/python3\n", stderr="")
        with mock.patch.object(bench_abba.subprocess, "run", return_value=fake_proc):
            with self.assertRaisesRegex(bench_abba.BenchError, "foreign GPU compute process active"):
                bench_abba.check_gpu_idle(gpu_index=0)
        # Allowed process substring passes
        with mock.patch.object(bench_abba.subprocess, "run", return_value=fake_proc):
            bench_abba.check_gpu_idle(gpu_index=0, allowed=("python3",))


if __name__ == "__main__":
    unittest.main()
