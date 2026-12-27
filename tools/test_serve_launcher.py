"""Native `moengine serve` configuration validation tests.

    MOENGINE_BIN=bin/moengine python3 -m unittest tools.test_serve_launcher
"""
import json
import os
import selectors
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = Path(os.environ.get("MOENGINE_BIN") or ROOT / "bin" / "moengine").resolve()


@unittest.skipUnless(ENGINE.is_file(), "build bin/moengine first")
class ServeLauncher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name).resolve()
        (self.dir / "model.safetensors").write_bytes(b"fixture")
        (self.dir / "key.txt").write_text("file-secret\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_serve(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(ENGINE), "serve", *args], capture_output=True, text=True, cwd=self.dir)

    def test_validate_config_accepts_native_server_options(self):
        config = {
            "version": 2,
            "models": [{"model": "model.safetensors"}],
            "server": {
                "host": "127.0.0.1",
                "port": 0,
                "api-key": "config-secret",
                "api-key-file": "key.txt",
                "download-dir": "cache",
            },
        }
        (self.dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        result = self.run_serve("--config", "config.json", "--validate-config")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("serve config valid:", result.stdout)
        self.assertIn("auth=api-key", result.stdout)

    def test_validate_config_accepts_a_bare_model(self):
        result = self.run_serve("--model", "model.safetensors", "--validate-config")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("serve config valid:", result.stdout)

    def test_cli_download_dir_uses_cached_remote_model(self):
        cached = self.dir / "cache" / "owner" / "repository"
        cached.mkdir(parents=True)
        (cached / "config.json").write_text("{}", encoding="utf-8")
        (cached / "model.safetensors").write_bytes(b"fixture")
        mock = self.dir / "mock_engine.py"
        mock.write_text(
            "#!/usr/bin/python3\n"
            "import sys\n"
            "sys.stdout.write('INFO context=4096 batch_slots=1 text_prompt=1 eos_ids=0\\n')\n"
            "sys.stdout.write('READY 4096\\n')\n"
            "sys.stdout.flush()\n"
            "for line in sys.stdin:\n"
            "    if line.strip() == 'QUIT':\n"
            "        break\n",
            encoding="utf-8",
        )
        mock.chmod(0o755)
        proc = subprocess.Popen(
            [str(ENGINE), "serve", "owner/repository", "--download-dir", "cache",
             "--engine-bin", str(mock), "--port", "0"],
            cwd=self.dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        lines = []
        ready = False
        try:
            selector = selectors.DefaultSelector()
            selector.register(proc.stdout, selectors.EVENT_READ)
            selector.register(proc.stderr, selectors.EVENT_READ)
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and not ready and proc.poll() is None:
                for key, _ in selector.select(timeout=0.2):
                    line = key.fileobj.readline()
                    if line:
                        lines.append(line)
                        if "listening on" in line:
                            ready = True
            self.assertTrue(ready, "".join(lines))
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()

    def test_help_has_no_python_launcher_option(self):
        result = self.run_serve("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("--python", result.stdout)
        self.assertIn("moengine serve", result.stdout)


if __name__ == "__main__":
    unittest.main()
