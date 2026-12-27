"""Unit checks for the live NemoChonk contention/throughput guard (no network or GPU)."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location("live_nemochonk_guard", Path(__file__).with_name("live_nemochonk_guard.py"))
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)


class GuardTest(unittest.TestCase):
    def test_parse_gpu_rows(self):
        rows = g.parse_gpu_rows("123, /opt/moengine/bin/moengine\n456, /usr/bin/python\nbad row\n")
        self.assertEqual(rows, [(123, "/opt/moengine/bin/moengine"), (456, "/usr/bin/python")])

    def test_foreign_gpu_processes(self):
        rows = [(1, "/opt/moengine/bin/moengine"), (2, "/tmp/gpu_burn")]
        self.assertEqual(g.foreign_gpu_processes(rows, ("moengine",)), [(2, "/tmp/gpu_burn")])
        self.assertEqual(g.foreign_gpu_processes(rows[:1], ("moengine",)), [])

    def test_checked_rate(self):
        payload = {"choices": [{"message": {"content": "1, 2, 3"}}], "usage": {"completion_tokens": 128}}
        text, rate = g.checked_rate(payload, 1.0, 100.0)
        self.assertEqual(text, "1, 2, 3")
        self.assertAlmostEqual(rate, 128.0)
        with self.assertRaises(g.GuardError):
            g.checked_rate(payload, 2.0, 100.0)
        with self.assertRaises(g.GuardError):
            g.checked_rate({"choices": [{"message": {"content": ""}}], "usage": {"completion_tokens": 4}}, 0.1, 1.0)
        # server-reported decode rate takes precedence over the wall time (which includes prompt read/queue)
        payload_t = {**payload, "timings": {"predicted_per_second": 175.0}}
        self.assertEqual(g.checked_rate(payload_t, 4.0, 100.0)[1], 175.0)


if __name__ == "__main__":
    unittest.main()
