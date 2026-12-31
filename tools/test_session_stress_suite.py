#!/usr/bin/env python3
"""Offline Tier 0 unit tests for tools/session_stress_suite.py (zero GPU required).

Authored by Gemini (Antigravity).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import _live_harness as lh  # noqa: E402
import session_stress_suite as suite  # noqa: E402


class _MockServer:
    def __init__(self, *, require_auth: str = "", hang_chat: bool = False, emit_429_on_multi: bool = False):
        self.require_auth = require_auth
        self.hang_chat = hang_chat
        self.emit_429_on_multi = emit_429_on_multi
        self.unblock = threading.Event()
        self.req_count = 0
        self.lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _auth_ok(self) -> bool:
                if not outer.require_auth:
                    return True
                return self.headers.get("Authorization") == f"Bearer {outer.require_auth}"

            def _send_json(self, code: int, obj: object) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if not self._auth_ok():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                if self.path == "/v1/models":
                    self._send_json(200, {"data": [{"id": "mock-model"}]})
                elif self.path == "/health":
                    self._send_json(200, {"status": "ok", "batch_slots": 2, "context": 32768})
                elif self.path == "/slots":
                    self._send_json(200, [{"id": 0, "is_processing": False, "admitting": False}])
                elif self.path == "/metrics":
                    body = (
                        "moengine_slots_active 0\n"
                        "moengine_queue_depth 0\n"
                        "moengine_admission_queue_depth 0\n"
                        "moengine_admission_drain_mode 0\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/v1/responses/"):
                    self._send_json(404, {"error": {"type": "not_found_error"}})
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if not self._auth_ok():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n).decode("utf-8", errors="replace")
                body = json.loads(raw) if raw else {}

                if self.path == "/v1/responses":
                    if "previous_response_id" in body:
                        self._send_json(400, {"error": {"type": "unsupported_parameter"}})
                        return
                    self._send_json(200, {
                        "id": "resp_1",
                        "status": "completed",
                        "usage": {"input_tokens": 100, "output_tokens": 10, "input_tokens_details": {"cached_tokens": 64}},
                    })
                    return

                if self.path == "/v1/chat/completions":
                    with outer.lock:
                        outer.req_count += 1
                        cur = outer.req_count
                    if outer.hang_chat:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        outer.unblock.wait(5.0)
                        return
                    msgs = body.get("messages") or []
                    is_sat = bool(msgs and isinstance(msgs[0].get("content"), str) and msgs[0]["content"].startswith("["))
                    if body.get("stream"):
                        if outer.emit_429_on_multi and is_sat and cur % 2 == 0:
                            payload = (
                                'data: {"error":{"type":"rate_limit_error","message":"busy"}}\n\n'
                                'data: [DONE]\n\n'
                            ).encode("utf-8")
                        else:
                            payload = (
                                'data: {"choices":[{"delta":{"content":"ALPHA-7194 BRAVO-3826 "}}]}\n\n'
                                'data: {"choices":[{"delta":{"content":"CHARLIE-9501"},"finish_reason":"stop",'
                                '"logprobs":{"content":[{"token":"ok","logprob":-0.1,"top_logprobs":[{"token":"ok","logprob":-0.1}]}]}}],'
                                '"usage":{"prompt_tokens":100,"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":80}}}\n\n'
                                'data: [DONE]\n\n'
                            ).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        try:
                            self.wfile.write(payload)
                        except OSError:
                            pass
                        return
                    if outer.emit_429_on_multi and is_sat and cur % 2 == 1:
                        self._send_json(429, {"error": {"type": "rate_limit_error"}})
                        return
                    self._send_json(200, {
                        "choices": [{
                            "message": {"content": "ALPHA-7194 BRAVO-3826 CHARLIE-9501"},
                            "logprobs": {"content": [{"token": "2", "logprob": -0.05, "top_logprobs": [{"token": "2", "logprob": -0.05}]}]},
                        }],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 64}},
                    })
                    return
                self._send_json(404, {"error": "unknown"})

            def log_message(self, *_: object) -> None:
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}"

    def close(self) -> None:
        self.unblock.set()
        self.srv.shutdown()
        self.srv.server_close()


class SessionStressSuiteTest(unittest.TestCase):
    def test_fast_profile_passes_against_mock_server_and_skips_remote_watchdogs(self) -> None:
        mock_srv = _MockServer(emit_429_on_multi=True)
        try:
            with mock.patch("os.killpg") as mock_killpg:
                args = suite.build_arg_parser().parse_args([
                    "--profile", "fast",
                    "--target-mode", "external-remote",
                    "--candidate-url", mock_srv.url,
                    "--model", "mock-model",
                    "--fast-context-tokens", "256",
                ])
                rc, rep = suite.run_suite(args)
                self.assertEqual(rc, 0, f"expected PASS, got: {rep}")
                self.assertEqual(rep["status"], "PASS")
                self.assertIsNone(rep["binary_sha256"])
                self.assertEqual(rep["watchdogs"]["plateau_rss_vram"], "skipped-remote")
                self.assertEqual(rep["watchdogs"]["disk_cache_zero_bcs"], "skipped-remote")
                self.assertEqual(rep["watchdogs"]["metrics_idle"], True)
                self.assertEqual(rep["watchdogs"]["speculative_acc"], "skipped-no-draft")
                mock_killpg.assert_not_called()
        finally:
            mock_srv.close()

    def test_missing_model_and_auth_enforcement(self) -> None:
        mock_srv = _MockServer(require_auth="secret-token")
        try:
            args_unauth = suite.build_arg_parser().parse_args([
                "--target-mode", "external-remote",
                "--candidate-url", mock_srv.url,
                "--model", "mock-model",
            ])
            rc, rep = suite.run_suite(args_unauth)
            self.assertEqual(rc, 1)
            self.assertIn("401", rep.get("error", ""))

            args_wrong_model = suite.build_arg_parser().parse_args([
                "--target-mode", "external-remote",
                "--candidate-url", mock_srv.url,
                "--model", "does-not-exist",
                "--api-key", "secret-token",
            ])
            rc2, rep2 = suite.run_suite(args_wrong_model)
            self.assertEqual(rc2, 1)
            self.assertIn("not in /v1/models", rep2.get("error", ""))
        finally:
            mock_srv.close()

    def test_deadline_clamping_and_plateau_and_bcs_watchdogs(self) -> None:
        now = 1000.0
        self.assertEqual(suite.clamp_timeout(120.0, now + 50.0, now=now), 50.0)
        self.assertEqual(suite.clamp_timeout(120.0, now + 500.0, now=now), 120.0)
        self.assertEqual(suite.clamp_timeout(120.0, now - 10.0, now=now), 1.0)

        ok, det = suite.evaluate_plateau(1000.0, 2000.0, [1030.0, 1050.0, 1060.0], [2050.0, 2100.0, 2120.0])
        self.assertTrue(ok)
        self.assertEqual(det["max_vram_delta_mib"], 60.0)
        bad, _ = suite.evaluate_plateau(1000.0, 2000.0, [1100.0], [2050.0])
        self.assertFalse(bad)

        with tempfile.TemporaryDirectory() as td:
            ok0, found0 = suite.scan_zero_bcs_files(td)
            self.assertTrue(ok0)
            self.assertEqual(found0, [])
            (Path(td) / "leak.bcs").write_bytes(b"x")
            ok1, found1 = suite.scan_zero_bcs_files(td)
            self.assertFalse(ok1)
            self.assertEqual(len(found1), 1)

    def test_final_chunk_logprobs_extraction_and_hang_timeout(self) -> None:
        mock_srv = _MockServer()
        try:
            sr = lh.stream_sse(
                f"{mock_srv.url}/v1/chat/completions",
                {"model": "mock-model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                timeout=10.0,
            )
            self.assertEqual(sr.status, 200)
            self.assertIsNotNone(sr.logprobs)
            self.assertEqual(sr.logprobs["content"][0]["token"], "ok")
        finally:
            mock_srv.close()

        hang_srv = _MockServer(hang_chat=True)
        try:
            t0 = time.monotonic()
            with self.assertRaises(Exception):
                lh.stream_sse(
                    f"{hang_srv.url}/v1/chat/completions",
                    {"model": "mock-model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                    timeout=0.3,
                )
            self.assertLess(time.monotonic() - t0, 3.0)
        finally:
            hang_srv.close()

    def test_parent_grandchild_killpg_teardown(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"],
            start_new_session=True,
            shell=False,
        )
        pgid = os.getpgid(proc.pid)
        time.sleep(0.2)
        lh.terminate_process_group(pgid, proc, term_timeout=2.0, kill_timeout=2.0)
        self.assertIsNotNone(proc.poll())


if __name__ == "__main__":
    unittest.main()
