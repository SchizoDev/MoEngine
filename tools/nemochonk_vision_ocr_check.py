#!/usr/bin/env python3
"""Deterministic transparent-background RGBA PNG OCR check for NemoChonk Pixtral vision (Issue #72).

Generates an RGBA PNG with crisp black "MoEngine" glyph strokes on a fully transparent background
(alpha=0 background, alpha=255 foreground) using only the Python standard library, and optionally
sends it to a live OpenAI-compatible `/v1/chat/completions` server to verify exact "MoEngine" OCR.
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import urllib.request
import zlib


# 5x7 uppercase/lowercase bitmap glyphs for "MoEngine"
FONT_5X7 = {
    "M": ["10001", "11011", "10101", "10001", "10001", "10001", "10001"],
    "o": ["00000", "00000", "01110", "10001", "10001", "10001", "01110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "n": ["00000", "00000", "10110", "11001", "10001", "10001", "10001"],
    "g": ["00000", "00000", "01111", "10001", "01111", "00001", "01110"],
    "i": ["00100", "00000", "01100", "00100", "00100", "00100", "01110"],
    "e": ["00000", "00000", "01110", "10001", "11111", "10000", "01110"],
}


def make_rgba_text_png(text: str = "MoEngine", scale: int = 8, pad: int = 24) -> bytes:
    """Build a transparent-background RGBA PNG containing black bitmap text `text`."""
    char_w, char_h, gap = 5, 7, 1
    grid_w = len(text) * (char_w + gap) - gap
    width = grid_w * scale + 2 * pad
    height = char_h * scale + 2 * pad

    # Transparent background (0, 0, 0, 0); opaque black strokes (0, 0, 0, 255)
    rows = [bytearray(width * 4) for _ in range(height)]
    for ci, ch in enumerate(text):
        glyph = FONT_5X7.get(ch)
        if glyph is None:
            continue
        gx0 = pad + ci * (char_w + gap) * scale
        for gy, row_bits in enumerate(glyph):
            for gx, bit in enumerate(row_bits):
                if bit != "1":
                    continue
                for dy in range(scale):
                    buf = rows[pad + gy * scale + dy]
                    for dx in range(scale):
                        px = (gx0 + gx * scale + dx) * 4
                        buf[px : px + 4] = b"\x00\x00\x00\xff"

    raw = b"".join(b"\x00" + bytes(r) for r in rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)  # 8-bit RGBA
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def run_ocr_check(base_url: str, model: str, expected: str = "MoEngine", api_key: str = "") -> tuple[bool, str]:
    png = make_rgba_text_png(expected)
    data_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    payload = json.dumps({
        "model": model,
        "temperature": 0,
        "max_tokens": 64,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Read the exact text shown in this image and reply with only that word."},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    return (expected.lower() in content.lower()), content


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True, help="MoEngine server base URL")
    ap.add_argument("--model", default="nemochonk", help="Model name/alias")
    ap.add_argument("--expected", default="MoEngine", help="Expected OCR string")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key")
    args = ap.parse_args(argv)
    ok, content = run_ocr_check(args.url, args.model, args.expected, args.api_key)
    print(json.dumps({"ok": ok, "expected": args.expected, "reply": content}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
