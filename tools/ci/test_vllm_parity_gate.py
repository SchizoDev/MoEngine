#!/usr/bin/env python3
"""Offline unit tests for vllm_parity_gate.py using an in-process mock OpenAI SSE server."""

from __future__ import annotations

import http.server
import json
import socketserver
import threading
import unittest

import vllm_parity_gate as gate


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/metrics":
            body = b"# TYPE moengine_kv_pool_used_bytes gauge\nmoengine_kv_pool_used_bytes 1048576\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        stream = bool(req.get("stream", False))
        msgs = req.get("messages") or []
        full_text = " ".join(m.get("content", "") for m in msgs)

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if req.get("tools"):
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "Checking node..."}}]},
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "get_gpu_telemetry", "arguments": '{"node":'}}]}}]},
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"worker-0"}'}}]}}]},
                ]
            else:
                chunks = [
                    {"choices": [{"delta": {"content": "2, "}}]},
                    {"choices": [{"delta": {"content": "3, "}}]},
                    {"choices": [{"delta": {"content": "5, 7, 11"}}]},
                ]
            try:
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass
            return

        if "CRITICAL_PASSCODE=" in full_text and "previous message" in full_text:
            reply = "The passcode is MOENGINE-NEEDLE-7492-BLACKWELL."
        elif "first 5 prime" in full_text:
            reply = "2, 3, 5, 7, 11"
        else:
            reply = "OK"

        resp = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": reply},
                    "logprobs": {
                        "content": [
                            {
                                "token": "OK",
                                "logprob": -0.01,
                                "top_logprobs": [
                                    {"token": "OK", "logprob": -0.01},
                                    {"token": "Yes", "logprob": -5.0},
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class ParityGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = _ThreadedHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_kl_divergence_math(self) -> None:
        ref = {"a": -0.1, "b": -2.3}
        self.assertAlmostEqual(gate.kl_divergence_from_top_logprobs(ref, ref), 0.0, places=9)
        div = gate.kl_divergence_from_top_logprobs(ref, {"a": -2.3, "b": -0.1})
        self.assertGreater(div, 1.0)

    def test_repetition_loop_detector(self) -> None:
        clean = "The quick brown fox jumps over the lazy dog near the river."
        self.assertFalse(gate.detect_repetition_loop(clean)[0])
        looped = ("the system failed to recover from the stall " * 6).strip()
        self.assertTrue(gate.detect_repetition_loop(looped)[0])

    def test_all_three_tiers_end_to_end(self) -> None:
        t1 = gate.run_tier1(self.base_url, self.base_url, "qwen4-35b-nvfp4")
        self.assertTrue(all(r.passed for r in t1), t1)

        t2 = gate.run_tier2(self.base_url, "qwen4-35b-nvfp4", haystack_words=400, parking_decoys=2)
        self.assertTrue(all(r.passed for r in t2), t2)

        t3 = gate.run_tier3(self.base_url, "qwen4-35b-nvfp4", concurrency=16)
        self.assertTrue(all(r.passed for r in t3), t3)
        sse_res = next(r for r in t3 if r.name == "tier3_concurrent_sse_tools_backpressure")
        self.assertEqual(sse_res.details["concurrency"], 16)
        self.assertIn("ttft_p95_ms", sse_res.details)
        self.assertIn("tpot_p95_ms", sse_res.details)
        self.assertGreaterEqual(sse_res.details["ttft_p95_ms"], 0.0)

    def test_percentile_helper(self) -> None:
        self.assertEqual(gate._percentile([], 95), 0.0)
        self.assertEqual(gate._percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50), 30.0)
        self.assertEqual(gate._percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95), 50.0)


if __name__ == "__main__":
    unittest.main()
