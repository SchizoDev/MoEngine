#!/usr/bin/env python3
"""Shared stdlib-only live HTTP/SSE, auth, GPU contention, and managed server harness for MoEngine tools.

Strictly Python stdlib (zero external dependencies). Internal helper — not packaged in release archives.
Authored by Gemini (Antigravity).
"""
from __future__ import annotations

import http.client
import json
import os
import re
import selectors
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class HarnessError(RuntimeError):
    pass


def read_api_key(args: Any) -> str:
    """Resolve API key with strict precedence: --api-key-file > --api-key > MOENGINE_API_KEY.

    Fails closed (SystemExit(2)) if --api-key-file is set but missing, unreadable, or empty.
    Returns "" when no auth is configured (unauthenticated).
    """
    key_file = getattr(args, "api_key_file", "") or ""
    if key_file:
        p = Path(key_file)
        if not p.is_file():
            print(f"error: --api-key-file not found: {key_file}", file=sys.stderr)
            raise SystemExit(2)
        try:
            content = p.read_text(encoding="utf-8").strip()
        except OSError as e:
            print(f"error: cannot read --api-key-file {key_file}: {e}", file=sys.stderr)
            raise SystemExit(2)
        if not content:
            print(f"error: --api-key-file is empty: {key_file}", file=sys.stderr)
            raise SystemExit(2)
        return content

    cli_key = getattr(args, "api_key", None)
    if cli_key:
        return str(cli_key).strip()
    env_key = os.environ.get("MOENGINE_API_KEY", "")
    return env_key.strip()


def auth_headers(api_key: str | None = None, *, content_type: str | None = "application/json") -> dict[str, str]:
    headers: dict[str, str] = {}
    if content_type:
        headers["Content-Type"] = content_type
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["x-api-key"] = api_key
    return headers


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    method: str | None = None,
    timeout: float = 120.0,
    api_key: str = "",
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, Any, dict[str, str]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    meth = method or ("POST" if payload is not None else "GET")
    headers = auth_headers(api_key, content_type="application/json" if data is not None else None)
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method=meth)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            try:
                return resp.status, json.loads(raw), hdrs
            except ValueError:
                return resp.status, {"raw": raw}, hdrs
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        hdrs = {k.lower(): v for k, v in e.headers.items()} if e.headers else {}
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {"raw": raw}
        return e.code, parsed, hdrs


def http_text(
    url: str,
    *,
    timeout: float = 30.0,
    api_key: str = "",
) -> tuple[int, str, dict[str, str]]:
    headers = auth_headers(api_key, content_type=None)
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, raw, hdrs
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        hdrs = {k.lower(): v for k, v in e.headers.items()} if e.headers else {}
        return e.code, raw, hdrs


@dataclass
class SseResult:
    status: int
    headers: dict[str, str] = field(default_factory=dict)
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    logprobs: dict[str, Any] | None = None
    finish_reason: str = ""
    sse_error: dict[str, Any] | None = None
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    chunks: int = 0
    aborted: bool = False
    raw_error: str = ""


def stream_sse(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 120.0,
    api_key: str = "",
    abort_after_chunks: int = 0,
) -> SseResult:
    """Stream an OpenAI SSE response (/v1/chat/completions, /v1/completions, /v1/responses).

    Supports hard TCP socket abort via `abort_after_chunks > 0`, final-chunk `logprobs` extraction,
    `stream_options: {"include_usage": true}`, and in-band SSE `error` / `finish_reason == "error"`.
    """
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/chat/completions"
    if parsed.query:
        path += "?" + parsed.query

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    t0 = time.monotonic()
    first_tok_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_map: dict[int, dict[str, Any]] = {}
    res = SseResult(status=0)
    try:
        conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=auth_headers(api_key))
        resp = conn.getresponse()
        res.status = resp.status
        res.headers = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status != 200:
            res.raw_error = resp.read().decode("utf-8", errors="replace")[:500]
            return res

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except ValueError:
                continue

            if isinstance(ev, dict) and ev.get("error"):
                err_obj = ev["error"]
                res.sse_error = err_obj if isinstance(err_obj, dict) else {"message": str(err_obj)}
                res.finish_reason = res.finish_reason or "error"
                continue

            if isinstance(ev, dict) and isinstance(ev.get("usage"), dict):
                res.usage = ev["usage"]

            # /v1/responses SSE events
            ev_type = ev.get("type") if isinstance(ev, dict) else None
            if ev_type == "response.output_text.delta":
                delta_text = ev.get("delta") or ""
                if delta_text:
                    if first_tok_t is None:
                        first_tok_t = time.monotonic()
                    content_parts.append(delta_text)
                    res.chunks += 1
            elif ev_type == "response.completed":
                resp_obj = ev.get("response") or {}
                if isinstance(resp_obj.get("usage"), dict):
                    res.usage = resp_obj["usage"]
                res.finish_reason = res.finish_reason or str(resp_obj.get("status") or "completed")

            choices = ev.get("choices") if isinstance(ev, dict) else None
            if isinstance(choices, list) and choices:
                c0 = choices[0]
                if isinstance(c0.get("logprobs"), dict):
                    res.logprobs = c0["logprobs"]
                if c0.get("finish_reason"):
                    res.finish_reason = str(c0["finish_reason"])
                    if res.finish_reason == "error" and res.sse_error is None:
                        res.sse_error = {"message": "finish_reason=error"}
                delta = c0.get("delta") or {}
                if isinstance(delta, dict):
                    c_piece = delta.get("content")
                    r_piece = delta.get("reasoning_content")
                    if c_piece:
                        if first_tok_t is None:
                            first_tok_t = time.monotonic()
                        content_parts.append(c_piece)
                        res.chunks += 1
                    if r_piece:
                        if first_tok_t is None:
                            first_tok_t = time.monotonic()
                        reasoning_parts.append(r_piece)
                        res.chunks += 1
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        entry = tc_map.setdefault(
                            idx,
                            {"id": tc.get("id", ""), "type": tc.get("type", "function"), "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]
                elif c0.get("text"):
                    if first_tok_t is None:
                        first_tok_t = time.monotonic()
                    content_parts.append(c0["text"])
                    res.chunks += 1

            if abort_after_chunks > 0 and res.chunks >= abort_after_chunks:
                res.aborted = True
                if conn.sock is not None:
                    try:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                break
    finally:
        conn.close()

    t1 = time.monotonic()
    res.content = "".join(content_parts)
    res.reasoning = "".join(reasoning_parts)
    res.tool_calls = [tc_map[k] for k in sorted(tc_map)]
    if first_tok_t is not None:
        res.ttft_ms = (first_tok_t - t0) * 1000.0
        if res.chunks > 1:
            res.tpot_ms = ((t1 - first_tok_t) * 1000.0) / (res.chunks - 1)
    return res


@dataclass(frozen=True)
class GpuHardwareInfo:
    name: str = "unknown"
    enforced_power_limit: str = "unknown"
    pcie_gen: str = "?"
    pcie_width: str = "?"
    memory_total: str = "unknown"

    def summary(self) -> str:
        return (
            f"{self.name} | VRAM {self.memory_total} | "
            f"enforced power limit {self.enforced_power_limit} | "
            f"PCIe Gen{self.pcie_gen} x{self.pcie_width}"
        )

    def receipt_dict(self) -> dict[str, Any]:
        vram_m = re.search(r"(\d+)", self.memory_total)
        pwr_m = re.search(r"(\d+(?:\.\d+)?)", self.enforced_power_limit)
        return {
            "name": self.name,
            "vram_mib": int(vram_m.group(1)) if vram_m else 0,
            "enforced_power_limit_w": float(pwr_m.group(1)) if pwr_m else 0.0,
        }


def parse_gpu_rows(text: str) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1]))
    return rows


def parse_gpu_rows_detailed(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            used_mib = 0
            if len(parts) >= 3:
                m = re.search(r"(\d+)", parts[2])
                if m:
                    used_mib = int(m.group(1))
            rows.append({"pid": int(parts[0]), "name": parts[1], "used_mib": used_mib})
    return rows


def gpu_compute_processes(nvidia_smi: str = "nvidia-smi") -> list[tuple[int, str]]:
    try:
        out = subprocess.run(
            [nvidia_smi, "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=False, shell=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise HarnessError(f"cannot query GPU compute processes: {e}") from None
    if out.returncode != 0:
        raise HarnessError(f"GPU query failed: {out.stderr.strip()[:200]}")
    return parse_gpu_rows(out.stdout)


def gpu_compute_processes_detailed(nvidia_smi: str = "nvidia-smi") -> list[dict[str, Any]]:
    try:
        out = subprocess.run(
            [nvidia_smi, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=False, shell=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise HarnessError(f"cannot query GPU compute processes: {e}") from None
    if out.returncode != 0:
        raise HarnessError(f"GPU query failed: {out.stderr.strip()[:200]}")
    return parse_gpu_rows_detailed(out.stdout)


def foreign_gpu_processes(
    rows: list[tuple[int, str]],
    allowed: tuple[str, ...] = (),
) -> list[tuple[int, str]]:
    lower = tuple(a.lower() for a in allowed if a)
    return [(pid, name) for pid, name in rows if not any(a in name.lower() for a in lower)]


def query_gpu_hardware(gpu_index: int = 0, nvidia_smi: str = "nvidia-smi") -> GpuHardwareInfo:
    try:
        out = subprocess.run(
            [
                nvidia_smi,
                f"--id={gpu_index}",
                "--query-gpu=name,enforced.power.limit,pcie.link.gen.current,pcie.link.width.current,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True, text=True, timeout=15, check=False, shell=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise HarnessError(f"cannot query GPU metadata via {nvidia_smi}: {e}") from None
    if out.returncode != 0 or not out.stdout.strip():
        raise HarnessError(f"GPU metadata query failed: {out.stderr.strip()[:200]}")
    cols = [c.strip() for c in out.stdout.strip().splitlines()[0].split(",")]
    if len(cols) < 5:
        raise HarnessError(f"unexpected nvidia-smi output: {out.stdout.strip()!r}")
    return GpuHardwareInfo(
        name=cols[0],
        enforced_power_limit=cols[1],
        pcie_gen=cols[2],
        pcie_width=cols[3],
        memory_total=cols[4],
    )


def query_gpu_vram_used_mib(gpu_index: int = 0, nvidia_smi: str = "nvidia-smi") -> int:
    out = subprocess.run(
        [nvidia_smi, f"--id={gpu_index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15, check=False, shell=False,
    )
    if out.returncode != 0 or not out.stdout.strip():
        raise HarnessError(f"VRAM query failed: {out.stderr.strip()[:200]}")
    return int(out.stdout.strip().splitlines()[0].strip())


def query_pgid_rss_mib(pgid: int) -> float:
    out = subprocess.run(
        ["ps", "-o", "rss=", "-g", str(pgid)],
        capture_output=True, text=True, timeout=10, check=False, shell=False,
    )
    if out.returncode != 0:
        return 0.0
    total_kb = sum(int(tok) for tok in out.stdout.split() if tok.isdigit())
    return total_kb / 1024.0


def validate_no_mutually_exclusive_flags(extra_args: list[str]) -> None:
    flags = {a.split("=", 1)[0] for a in extra_args if a.startswith("--")}
    if "--gpu-memory-utilization" in flags and "--vram-reserve-mib" in flags:
        raise HarnessError("mutually exclusive flags: --gpu-memory-utilization and --vram-reserve-mib")
    if "--ram-utilization" in flags and "--ram-reserve-mib" in flags:
        raise HarnessError("mutually exclusive flags: --ram-utilization and --ram-reserve-mib")


def terminate_process_group(pgid: int, proc: subprocess.Popen[Any] | None = None,
                            term_timeout: float = 15.0, kill_timeout: float = 10.0) -> None:
    """Zombie-free process-group teardown: SIGTERM -> wait(15) -> SIGKILL -> wait(10)."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        pass

    if proc is not None:
        try:
            proc.wait(timeout=term_timeout)
            return
        except subprocess.TimeoutExpired:
            pass
    else:
        deadline = time.monotonic() + term_timeout
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.2)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except PermissionError:
        pass

    if proc is not None:
        try:
            proc.wait(timeout=kill_timeout)
        except subprocess.TimeoutExpired:
            pass


class ManagedServer:
    """Spawns `moengine serve` on 127.0.0.1:0 in its own session, waits for 'listening on', and tears down cleanly."""

    _LISTEN_RE = re.compile(r"listening on\s+(?:https?://)?([0-9a-zA-Z._:\[\]-]+):(\d+)", re.IGNORECASE)

    def __init__(
        self,
        engine_bin: str,
        model: str,
        *,
        extra_args: list[str] | None = None,
        api_key: str = "",
        api_key_file: str = "",
        startup_timeout: float = 240.0,
        verify_gpu_post_check: bool = True,
        workdir: str | None = None,
    ) -> None:
        self.engine_bin = engine_bin
        self.model = model
        self.extra_args = list(extra_args or [])
        self.api_key = api_key
        self.api_key_file = api_key_file
        self.startup_timeout = startup_timeout
        self.verify_gpu_post_check = verify_gpu_post_check
        self.workdir = workdir
        self.proc: subprocess.Popen[bytes] | None = None
        self.pgid: int = 0
        self.base_url: str = ""
        self.log_lines: list[str] = []
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None

    def start(self) -> str:
        validate_no_mutually_exclusive_flags(self.extra_args)
        cmd = [self.engine_bin, "serve", "--host", "127.0.0.1", "--port", "0"] + self.extra_args
        env = dict(os.environ)
        if self.api_key_file:
            cmd += ["--api-key-file", self.api_key_file]
        elif self.api_key:
            env["MOENGINE_API_KEY"] = self.api_key

        if self.workdir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="moengine_managed_")
            cwd = self._tmp_dir.name
        else:
            cwd = self.workdir

        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            env=env,
            start_new_session=True,
            shell=False,
        )
        self.pgid = os.getpgid(self.proc.pid)

        assert self.proc.stdout is not None
        sel = selectors.DefaultSelector()
        sel.register(self.proc.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + self.startup_timeout
        bound_port: int | None = None
        buf = b""
        try:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    rem = self.proc.stdout.read() or b""
                    for ln in (buf + rem).decode("utf-8", errors="replace").splitlines():
                        self.log_lines.append(ln)
                    raise HarnessError(
                        f"managed server exited early (rc={self.proc.returncode}): "
                        + "\n".join(self.log_lines[-20:])
                    )
                rem_t = max(0.05, min(0.5, deadline - time.monotonic()))
                events = sel.select(timeout=rem_t)
                if not events:
                    continue
                chunk = os.read(self.proc.stdout.fileno(), 4096)
                if not chunk:
                    continue
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace")
                    self.log_lines.append(line)
                    m = self._LISTEN_RE.search(line)
                    if m:
                        bound_port = int(m.group(2))
                        break
                if bound_port is not None:
                    break
        finally:
            sel.close()

        if bound_port is None:
            self.stop()
            raise HarnessError(
                f"managed server did not print 'listening on' within {self.startup_timeout:.0f}s"
            )

        self.base_url = f"http://127.0.0.1:{bound_port}"
        st, body, _ = http_json(f"{self.base_url}/v1/models", timeout=30.0, api_key=self.api_key)
        if st != 200 or not isinstance(body, dict):
            self.stop()
            raise HarnessError(f"/v1/models check failed: status={st} body={body}")
        ids = [m.get("id") for m in body.get("data", []) if isinstance(m, dict)]
        if self.model not in ids:
            self.stop()
            raise HarnessError(f"requested model {self.model!r} not in /v1/models: {ids}")
        return self.base_url

    def drain_logs(self) -> list[str]:
        if self.proc is None or self.proc.stdout is None:
            return list(self.log_lines)
        sel = selectors.DefaultSelector()
        sel.register(self.proc.stdout, selectors.EVENT_READ)
        try:
            while sel.select(timeout=0.0):
                chunk = os.read(self.proc.stdout.fileno(), 8192)
                if not chunk:
                    break
                for ln in chunk.decode("utf-8", errors="replace").splitlines():
                    self.log_lines.append(ln)
        except OSError:
            pass
        finally:
            sel.close()
        return list(self.log_lines)

    def stop(self) -> None:
        if self.proc is not None:
            self.drain_logs()
            terminate_process_group(self.pgid or self.proc.pid, self.proc)
            if self.proc.stdout is not None:
                try:
                    self.proc.stdout.close()
                except OSError:
                    pass
            self.proc = None
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __enter__(self) -> ManagedServer:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()
