"""Unit tests for serve_soak, ppl_gate, check_isa_isolation, and CMake invariants."""
import argparse
import contextlib
import io
import json
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import check_isa_isolation as isa  # noqa: E402
import ppl_gate as ppl  # noqa: E402
import serve_soak as soak  # noqa: E402


class TestServeSoak(unittest.TestCase):
    def _start_server(self, hang_chat=False):
        unblock = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "test-model"}]}).encode()
                elif self.path == "/slots":
                    body = json.dumps([{"n_ctx": 8192, "is_processing": False}]).encode()
                else:
                    body = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                if self.path == "/tokenize":
                    body = json.dumps({"tokens": list(range(100))}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if hang_chat:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    unblock.wait(5)
                    return
                payload = (
                    'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                    'data: {"usage":{"completion_tokens":1},"choices":[]}\n\n'
                    'data: [DONE]\n\n'
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, unblock, f"http://127.0.0.1:{srv.server_port}"

    def test_is_bad_flags_hung_and_unsuccessful_requests(self):
        q = soak.Req("openai", "chat")
        self.assertTrue(soak.is_bad(q))  # not done -> bad
        q.done = True
        self.assertTrue(soak.is_bad(q))  # status None != 200 -> bad
        q.status = 200
        self.assertFalse(soak.is_bad(q))
        q.err = "stream error"
        self.assertTrue(soak.is_bad(q))
        q.cancelled = True
        self.assertTrue(soak.is_bad(q))  # cancelled with error -> still bad
        q.err = None
        self.assertFalse(soak.is_bad(q))  # cleanly cancelled -> ok
        q400 = soak.Req("openai", "over")
        q400.expect = 400
        q400.status = 400
        q400.err = "too long"
        q400.done = True
        self.assertFalse(soak.is_bad(q400))

    def test_run_topics_returns_nonzero_on_hang_and_zero_on_ok(self):
        srv_ok, _, base_ok = self._start_server(hang_chat=False)
        try:
            a = argparse.Namespace(base=base_ok, secs=0.2, streams=1, max_tokens=16, bin=10)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(soak.run_topics(a, join_timeout=2), 0)
        finally:
            soak._SERVED.pop(base_ok, None)
            srv_ok.shutdown()
            srv_ok.server_close()

        srv_hang, unblock, base_hang = self._start_server(hang_chat=True)
        try:
            a = argparse.Namespace(base=base_hang, secs=0.1, streams=1, max_tokens=16, bin=10)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(soak.run_topics(a, join_timeout=0.2), 1)
        finally:
            unblock.set()
            soak._SERVED.pop(base_hang, None)
            srv_hang.shutdown()
            srv_hang.server_close()

    def test_run_soak_returns_nonzero_on_hang_and_closes_log(self):
        srv_hang, unblock, base_hang = self._start_server(hang_chat=True)
        try:
            with tempfile.TemporaryDirectory() as d:
                out_log = Path(d) / "soak.jsonl"
                a = argparse.Namespace(base=base_hang, secs=0.25, pgid=0, out=str(out_log),
                                       images=False, seed=1, sample_s=1, stuck_s=90)
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = soak.run_soak(a, grace_s=0.1, post_stop_s=0.05, final_sleep_s=0)
                self.assertEqual(rc, 1)
                self.assertTrue(out_log.is_file())
                out_log.unlink()  # fails if log handle leaked
        finally:
            unblock.set()
            soak._SERVED.pop(base_hang, None)
            srv_hang.shutdown()
            srv_hang.server_close()


class TestPplGate(unittest.TestCase):
    @staticmethod
    def _row(chunk, pos, nll, nllb, kld, same=1, top="10", dlp=0.01):
        return f"{chunk}\t{pos}\t1\t{nll}\t{nllb}\t{kld}\t{same}\t{top}\t{top}\t{dlp}\n"

    def test_summary_and_diff_do_not_mask_nan(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = Path(d) / "a.tsv"
            p2 = Path(d) / "b.tsv"
            p1.write_text(self._row(0, 0, 1.0, 1.0, 0.01) + self._row(0, 1, 1.2, 1.2, "nan") + self._row(0, 2, 1.1, 1.1, 0.02))
            p2.write_text(self._row(0, 0, 1.0, 1.0, 0.01) + self._row(0, 1, 1.2, 1.2, 0.02) + self._row(0, 2, 1.1, 1.1, 0.02))
            rep = ppl.summary(str(p1))
            self.assertIn("KLD mean nan  median nan  p99 nan  max nan", rep)
            self.assertIn("WARNING: 1 row(s) contain non-finite values", rep)

            # Row 0 is finite and identical (0.0); row 1 has NaN so max |dKLD| must be nan, not 0.000000.
            df = ppl.diff(str(p1), str(p2))
            self.assertIn("max |dKLD| nan", df)
            self.assertIn("first difference chunk 0 pos 1", df)

            # Two matching NaN rows must not be counted as identical either.
            df_both = ppl.diff(str(p1), str(p1))
            self.assertIn("identical 2 (66.67%)", df_both)
            self.assertIn("max |dKLD| nan", df_both)

            # NaN in NLL must propagate to se (never masked to 0.0 by max(0.0, nan)).
            p3 = Path(d) / "nll_nan.tsv"
            p3.write_text(self._row(0, 0, 1.0, 1.0, 0.01) + self._row(0, 1, "nan", 1.0, 0.01))
            rep3 = ppl.summary(str(p3))
            self.assertIn("PPL nan +/- nan", rep3)

    def test_run_early_err_exits_promptly_and_closes_log(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            base = tmp / "base.kld"
            # _logits_ + (n_ctx=4, n_vocab=16, n_chunk=1) + 4 int32 tokens
            base.write_bytes(b"_logits_" + struct.pack("<Iii4i", 4, 16, 1, 1, 2, 3, 4))
            fake_engine = tmp / "fake_engine.py"
            fake_engine.write_text(
                "import sys\n"
                "print('READY', flush=True)\n"
                "for line in sys.stdin:\n"
                "    if line.startswith('GEN '):\n"
                "        print('ERR synthetic failure', flush=True)\n"
                "    elif line.startswith('QUIT'):\n"
                "        break\n",
                encoding="utf-8",
            )
            out_dir = tmp / "out"
            a = argparse.Namespace(
                model=str(tmp / "m.pack"),
                architecture="other",
                engine_bin=sys.executable,
                base=str(base),
                out=str(out_dir),
                chunks=1,
                t=2,
                progress=0,
                engine_args=[],
            )
            real_popen = subprocess.Popen

            def wrap_popen(cmd, **kw):
                return real_popen([sys.executable, str(fake_engine)], **kw)

            t0 = time.monotonic()
            with mock.patch.object(ppl, "gpu_count", return_value=1), \
                    mock.patch.object(subprocess, "Popen", side_effect=wrap_popen), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = ppl.run(a)
            elapsed = time.monotonic() - t0
            self.assertEqual(rc, 1)
            self.assertLess(elapsed, 5.0)
            (out_dir / "engine.log").unlink()  # fails if log handle leaked


class TestCheckIsaIsolation(unittest.TestCase):
    def test_dedicated_avx512_matches_ninja_paths(self):
        for ok in (
            Path("build/CMakeFiles/kernels_cpu.dir/src/kernels/cpu/expert.cpp.o"),
            Path("build/CMakeFiles/kernels_cpu.dir/src/kernels/cpu/iq_avx512.cpp.o"),
            Path("build/CMakeFiles/ggml_dots_avx512.dir/src/kernels/cpu/ggml/ggml_cpu_dots_avx512.cpp.o"),
            Path("build/CMakeFiles/vision_core.dir/src/vision/gemm_cpu_avx512.cpp.o"),
        ):
            self.assertTrue(isa.is_dedicated_avx512(ok), str(ok))
        for bad in (
            Path("build/CMakeFiles/kernels_cpu.dir/src/kernels/cpu/native_expert.cpp.o"),
            Path("build/CMakeFiles/kernels_cpu.dir/src/kernels/cpu/pool.cpp.o"),
        ):
            self.assertFalse(isa.is_dedicated_avx512(bad), str(bad))

    def test_empty_dir_and_objdump_failure_return_nonzero(self):
        with tempfile.TemporaryDirectory() as d:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(isa.main(["check_isa_isolation.py", d]), 1)
            self.assertIn("no object files", err.getvalue())

            obj = Path(d) / "CMakeFiles/kernels_cpu.dir/src/kernels/cpu/expert.cpp.o"
            obj.parent.mkdir(parents=True)
            obj.write_bytes(b"fake")

            fake_fail = subprocess.CompletedProcess([], 1, stdout="", stderr="invalid object")
            err = io.StringIO()
            with mock.patch.object(isa, "disassembler", return_value="fake-objdump"), \
                    mock.patch.object(subprocess, "run", return_value=fake_fail), \
                    contextlib.redirect_stderr(err):
                self.assertEqual(isa.main(["check_isa_isolation.py", d]), 1)
            self.assertIn("invalid object", err.getvalue())

            # EVEX in a dedicated object passes; EVEX in a non-dedicated object fails.
            disasm = "0000000000000000 <my_avx512_kernel>:\n  10:\t62 f1 7d 48 6f 00 \tvmovdqa64 (%rax),%zmm0\n"
            fake_ok = subprocess.CompletedProcess([], 0, stdout=disasm, stderr="")
            with mock.patch.object(isa, "disassembler", return_value="fake-objdump"), \
                    mock.patch.object(subprocess, "run", return_value=fake_ok), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(isa.main(["check_isa_isolation.py", d]), 0)

            bad_obj = Path(d) / "CMakeFiles/kernels_cpu.dir/src/kernels/cpu/native_expert.cpp.o"
            bad_obj.write_bytes(b"fake")
            with mock.patch.object(isa, "disassembler", return_value="fake-objdump"), \
                    mock.patch.object(subprocess, "run", return_value=fake_ok), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(isa.main(["check_isa_isolation.py", d]), 1)


class TestCMakeInvariants(unittest.TestCase):
    def test_cmake_ordering(self):
        cmake = "\n".join(
            (ROOT / rel).read_text(encoding="utf-8")
            for rel in (
                "CMakeLists.txt",
                "cmake/core_targets.cmake",
                "cmake/kernel_targets.cmake",
                "cmake/program_targets.cmake",
                "cmake/tests.cmake",
            )
        )
        self.assertLess(cmake.index("add_subdirectory(tools/vision)"),
                        cmake.index("moengine_gpu_test(NAME cls_encoder_parity COMMAND cls_encoder_parity)"))
        self.assertLess(cmake.index("find_package(Python3 3.12 COMPONENTS Interpreter QUIET)"),
                        cmake.index("if(MOENGINE_STDIN_STOP_MODEL AND Python3_Interpreter_FOUND)"))
        # Every standalone add_test outside _moengine_labelled_test must carry a cpu/gpu label.
        raw_add_tests = re.findall(r"^\s*add_test\((.*)\)$", cmake, re.M)
        self.assertEqual(len(raw_add_tests), 2)  # _moengine_labelled_test(${ARGN}) and model_layering (labelled cpu)
        self.assertIn("NAME model_layering", raw_add_tests[1])


class TestPackageReleaseSkipDirs(unittest.TestCase):
    def test_skip_img_and_assets_only_under_docs(self):
        import package_release as pr
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in (
                "bin/moengine", "bin/moengine-vision",
                "LICENSE", "THIRD_PARTY_LICENSES", "README.md",
                "tools/migrations/config_v1_to_v2.py",
                "web/index.html", "web/img/logo.svg", "web/assets/app.js",
                "docs/index.md", "docs/img/shot.png", "docs/assets/banner.png",
                "data/profiles/p.txt", "data/draft-vocab/d.txt", "data/bench/b.txt",
            ):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("ok", encoding="utf-8")
            rels = {arc for _, arc, _ in pr.members(root)}
            self.assertIn("web/img/logo.svg", rels)
            self.assertIn("web/assets/app.js", rels)
            self.assertNotIn("docs/img/shot.png", rels)
            self.assertNotIn("docs/assets/banner.png", rels)

    def test_release_allowlist_excludes_internal_live_harness(self):
        import package_release as pr
        for entry in pr.TOOLS:
            self.assertNotIn("_live_harness.py", entry)
            self.assertNotIn("session_stress_suite.py", entry)
            text = (ROOT / entry).read_text(encoding="utf-8")
            self.assertNotIn("_live_harness", text, f"packaged tool {entry} must not import _live_harness")
        for tree in pr.TREES:
            self.assertNotEqual(tree.strip("/"), "tools")


class TestLiveHarness(unittest.TestCase):
    def test_read_api_key_precedence_and_fail_closed(self):
        import _live_harness as lh
        with tempfile.TemporaryDirectory() as td:
            kf = Path(td) / "key.txt"
            kf.write_text("  from-file-key \n", encoding="utf-8")
            args = argparse.Namespace(api_key_file=str(kf), api_key="from-cli")
            with mock.patch.dict("os.environ", {"MOENGINE_API_KEY": "from-env"}):
                self.assertEqual(lh.read_api_key(args), "from-file-key")
            args_cli = argparse.Namespace(api_key_file="", api_key="from-cli")
            with mock.patch.dict("os.environ", {"MOENGINE_API_KEY": "from-env"}):
                self.assertEqual(lh.read_api_key(args_cli), "from-cli")
            args_env = argparse.Namespace(api_key_file="", api_key="")
            with mock.patch.dict("os.environ", {"MOENGINE_API_KEY": "from-env"}):
                self.assertEqual(lh.read_api_key(args_env), "from-env")
            with mock.patch.dict("os.environ", {}, clear=True):
                self.assertEqual(lh.read_api_key(args_env), "")
            empty_kf = Path(td) / "empty.txt"
            empty_kf.write_text("   \n", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                lh.read_api_key(argparse.Namespace(api_key_file=str(empty_kf), api_key=""))
            self.assertEqual(cm.exception.code, 2)
            with self.assertRaises(SystemExit) as cm2:
                lh.read_api_key(argparse.Namespace(api_key_file=str(Path(td) / "missing.txt"), api_key=""))
            self.assertEqual(cm2.exception.code, 2)

    def test_mutually_exclusive_flags_rejected(self):
        import _live_harness as lh
        with self.assertRaises(lh.HarnessError):
            lh.validate_no_mutually_exclusive_flags(["--gpu-memory-utilization", "0.9", "--vram-reserve-mib", "1024"])
        with self.assertRaises(lh.HarnessError):
            lh.validate_no_mutually_exclusive_flags(["--ram-utilization", "0.9", "--ram-reserve-mib", "2048"])
        lh.validate_no_mutually_exclusive_flags(["--gpu-memory-utilization", "0.9", "--ram-utilization", "0.9"])


if __name__ == "__main__":
    unittest.main()
