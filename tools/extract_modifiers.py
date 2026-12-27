#!/usr/bin/env python3
"""Offline .safetensors extractor for MoEngine runtime modifiers (steering vectors + LoRA adapters).

Diffs a base checkpoint against an abliterated / thinking-steered / finetuned one shard-by-shard
(numpy + stdlib only, no PyTorch and no `safetensors` pip dependency) and emits:

  1. An energy audit across attention, shared MLP / PLE projections, routed MoE experts and raw N-gram
     tables (`per_layer_token_embd`), so a pack tells you before serving whether the change lives in
     v1-supported dense projections or inside the frozen tables a shared slot cannot steer.
  2. A refusal / thinking steering vector bank (`steering.safetensors`, the `SteeringBank` layout) from
     the residual-writing layers (`o_proj`, `shared_expert.down_proj`), with per-layer spectral-gap
     diagnostics (sigma_1 / sigma_2) so a rank-1 projector is only claimed where the delta really is
     rank-1.
  3. A truncated-SVD LoRA adapter over v1-supported dense attention / shared-expert / PLE projections,
     as PEFT (`lora_adapter.safetensors` + `adapter_config.json`) and as MoEngine's `LoraPool` container
     (`lora_adapter.moenglor`, see include/moengine/core/slot_modifiers.hpp).

Every read is a row range of one tensor: the checkpoint is never held whole.  BF16, FP16, FP32, FP8
(`float8_e4m3fn`, per-tensor, per-row, 128-block and elementwise scales) and NVFP4 (`uint8` packed
E2M1 with E4M3 16-block scales, ModelOpt/compressed-tensors naming) are decoded on the fly, so a
35B checkpoint can be extracted from a machine that cannot hold it.

The truncated SVD is randomized (Halko-Martinsson-Tropp): `delta @ Omega` and `Q^T delta` are
accumulated in row blocks, so neither `W_finetuned - W_base` nor a full SVD of it is ever resident.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np


# --------------------------------------------------------------------------------------------------
# dtype decode
# --------------------------------------------------------------------------------------------------

# E2M1 (NVFP4) value of each 4-bit code, in code order: subnormals, then the normal range to +-6.
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def fp8_e4m3_decode(raw: bytes | np.ndarray) -> np.ndarray:
    """`float8_e4m3fn` bytes as float32: e4m3fn has no infinity and one NaN (0x7f/0xff), bias 7."""
    u = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw)
    u = u.astype(np.int32)
    sign = np.where(u & 0x80, -1.0, 1.0)
    exp = (u >> 3) & 0xF
    man = u & 0x7
    val = np.where(exp == 0, (man / 8.0) * 2.0 ** -6, (1.0 + man / 8.0) * 2.0 ** (exp - 7))
    return np.where((exp == 15) & (man == 7), np.nan, sign * val).astype(np.float32)


def nvfp4_decode(packed: bytes | np.ndarray, scale: np.ndarray, rows: int, in_dim: int,
                 global_scale: np.ndarray | None = None, block: int | None = None) -> np.ndarray:
    """ModelOpt NVFP4: `packed` holds two E2M1 codes per byte (low nibble first), `scale` one
    `float8_e4m3fn` value per `block` input elements, `global_scale` an optional second level."""
    raw = np.frombuffer(packed, dtype=np.uint8) if isinstance(packed, (bytes, bytearray, memoryview)) else np.asarray(packed)
    codes = np.empty(raw.size * 2, dtype=np.uint8)
    codes[0::2] = raw & 0x0F
    codes[1::2] = (raw >> 4) & 0x0F
    n = rows * in_dim
    vals = _E2M1[codes[:n].astype(np.intp)]
    sc = np.asarray(scale, dtype=np.float32).reshape(rows, -1)
    block = block if block is not None else (in_dim // sc.shape[1] if sc.shape[1] else 0)
    if block <= 0 or sc.shape[1] * block != in_dim:
        raise ValueError(f"NVFP4 scale of {sc.shape[1]} blocks does not fit {rows}x{in_dim} at {block}")
    out = vals * np.repeat(sc, block, axis=1).reshape(-1)
    if global_scale is not None:
        g = np.asarray(global_scale, dtype=np.float32).reshape(-1)
        out = out * (np.repeat(g, in_dim) if g.size == rows else g[0])
    return out.reshape(rows, in_dim)


def bf16_to_f32(raw: bytes | np.ndarray, shape: list[int] | tuple[int, ...] | None = None) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw)
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return f32.reshape(shape) if shape is not None else f32


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding = 0x7FFF + ((u32 >> 16) & 1)   # round to nearest even
    return ((u32 + rounding) >> 16).astype(np.uint16).tobytes()


# --------------------------------------------------------------------------------------------------
# safetensors (streaming)
# --------------------------------------------------------------------------------------------------

_ST_DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "U8": 1, "I8": 1, "U16": 2, "I32": 4, "I64": 8,
                   "BOOL": 1, "F64": 8}
_FP8_NAMES = ("F8_E4M3", "F8_E4M3FN", "FP8_E4M3", "FLOAT8_E4M3FN")
_FP4_NAMES = ("U8", "F4_E2M1", "FP4")   # packed E2M1: two codes per byte
_SCALE_NAMES = ("weight_scale", "weight_scale_inv", "weight_scale_2", "scale", "weight_global_scale")


@dataclass(frozen=True)
class TensorRef:
    """Where one tensor lives: its shard, dtype, shape and byte range inside that shard."""
    shard: Path
    dtype: str
    shape: tuple[int, ...]
    lo: int
    hi: int
    base: int   # header bytes + 8

    @property
    def nbytes(self) -> int:
        return self.hi - self.lo


class SafetensorsStore:
    """Read-only multi-shard .safetensors store: headers are indexed once, tensors read by rows."""

    def __init__(self, path: str | Path) -> None:
        self.root = Path(path)
        self.tensors: dict[str, TensorRef] = {}
        self.shards: list[Path] = []
        self.metadata: dict[str, str] = {}
        self._load_index()

    def _load_index(self) -> None:
        if self.root.is_file():
            shards = [self.root]
        else:
            idx = self.root / "model.safetensors.index.json"
            if idx.is_file():
                wmap = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
                shards = sorted({self.root / fname for fname in wmap.values()})
            else:
                shards = sorted(self.root.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors shards found in {self.root}")
        self.shards = shards
        for sp in shards:
            with sp.open("rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(hlen).decode("utf-8"))
            base = 8 + hlen
            for name, meta in header.items():
                if name == "__metadata__":
                    self.metadata.update(meta)
                    continue
                lo, hi = meta["data_offsets"]
                self.tensors[name] = TensorRef(sp, meta["dtype"], tuple(meta["shape"]), lo, hi, base)

    # -- introspection ---------------------------------------------------------------------------
    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def shape(self, name: str) -> tuple[int, ...]:
        """The tensor's logical shape: a packed E2M1 tensor holds two codes per stored byte."""
        ref = self.tensors[name]
        if ref.dtype in _FP4_NAMES and len(ref.shape) == 2:
            return (ref.shape[0], ref.shape[1] * 2)
        return ref.shape

    def dtype(self, name: str) -> str:
        return self.tensors[name].dtype

    def weight_names(self) -> list[str]:
        return [n for n in self.tensors if n.endswith(".weight") and not _is_scale(n)]

    def scale_name(self, weight: str) -> str | None:
        """The quantizer's scale companion of `weight`, by the naming conventions in the wild."""
        stem = weight[: -len(".weight")]
        for suffix in _SCALE_NAMES:
            cand = f"{stem}.{suffix}"
            if cand in self.tensors and cand != weight:
                return cand
        return None

    # -- reads -----------------------------------------------------------------------------------
    def _raw(self, ref: TensorRef, lo: int, hi: int) -> bytes:
        with ref.shard.open("rb") as f:
            f.seek(ref.base + ref.lo + lo)
            return f.read(hi - lo)

    def read_rows(self, name: str, lo: int, hi: int) -> np.ndarray:
        """Rows [lo, hi) of a 2-D tensor as float32 — the only shape a bounded pass ever needs."""
        ref = self.tensors[name]
        if len(ref.shape) != 2:
            raise ValueError(f"'{name}' is not 2-D")
        out_dim, in_dim = self.shape(name)
        if not 0 <= lo <= hi <= out_dim:
            raise ValueError(f"rows [{lo}, {hi}) out of range for '{name}' {ref.shape}")
        n = hi - lo
        if n == 0:
            return np.zeros((0, in_dim), dtype=np.float32)
        row = _row_bytes(ref.dtype, in_dim)
        return self._decode_block(name, ref, self._raw(ref, lo * row, hi * row), n, in_dim)

    def read_all(self, name: str) -> np.ndarray:
        """The whole tensor as float32 (callers keep one tensor, or one row block of it, resident)."""
        ref = self.tensors[name]
        if len(ref.shape) == 2:
            return self.read_rows(name, 0, ref.shape[0])
        raw = self._raw(ref, 0, ref.nbytes)
        return self._decode(name, ref, raw).reshape(ref.shape)

    def read_f32(self, name: str) -> np.ndarray:
        """The whole tensor as float32 shaped as stored (any rank, any supported dtype)."""
        return self.read_all(name)

    def _decode(self, name: str, ref: TensorRef, raw: bytes) -> np.ndarray:
        if len(ref.shape) == 2:
            return self._decode_block(name, ref, raw, ref.shape[0], ref.shape[1])
        return self._decode_block(name, ref, raw, int(np.prod(ref.shape)), 1).reshape(-1)

    def _decode_block(self, name: str, ref: TensorRef, raw: bytes, rows: int, in_dim: int) -> np.ndarray:
        """Rows of one tensor, dequantized: BF16/FP16/FP32 direct, FP8/E2M1 through their scale."""
        dt = ref.dtype
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(rows, in_dim).copy()
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(rows, in_dim).astype(np.float32)
        if dt == "BF16":
            return bf16_to_f32(raw, (rows, in_dim)).copy()
        if dt in _FP8_NAMES:
            vals = fp8_e4m3_decode(raw).reshape(rows, in_dim)
            return self._scaled(name, vals, rows, in_dim)
        if dt in _FP4_NAMES:
            return self._nvfp4(name, raw, rows, in_dim)
        raise ValueError(f"Unsupported dtype '{dt}' for tensor '{name}'")

    def _scale_of(self, weight: str) -> tuple[np.ndarray, np.ndarray | None]:
        """(block/row/tensor scale, second-level scale) of `weight`; ones when it carries none."""
        sname = self.scale_name(weight)
        if sname is None:
            return np.ones(1, dtype=np.float32), None
        ref = self.tensors[sname]
        raw = self._raw(ref, 0, ref.nbytes)
        if ref.dtype in _FP8_NAMES:
            scale = fp8_e4m3_decode(raw).astype(np.float32)
        elif ref.dtype == "F32":
            scale = np.frombuffer(raw, dtype=np.float32).copy()
        elif ref.dtype == "F16":
            scale = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif ref.dtype == "BF16":
            scale = bf16_to_f32(raw)
        else:
            raise ValueError(f"Unsupported scale dtype '{ref.dtype}' for '{sname}'")
        second = None
        stem = weight[: -len(".weight")]
        for sfx in ("weight_scale_2", "weight_global_scale", "scale_2"):
            cand = f"{stem}.{sfx}"
            if cand in self.tensors and cand != sname:
                r2 = self.tensors[cand]
                raw2 = self._raw(r2, 0, r2.nbytes)
                second = (fp8_e4m3_decode(raw2).astype(np.float32) if r2.dtype in _FP8_NAMES else
                          np.frombuffer(raw2, dtype=np.float32).copy() if r2.dtype == "F32" else
                          bf16_to_f32(raw2))
                break
        return scale, second

    def _scaled(self, name: str, vals: np.ndarray, rows: int, in_dim: int) -> np.ndarray:
        scale, second = self._scale_of(name)
        if scale.size == 1:
            out = vals * scale[0]
        elif scale.ndim == 1 and scale.size == rows:
            out = vals * scale.reshape(rows, 1)          # a per-row (per-output-channel) tensor scale
        elif scale.ndim == 1 and scale.size == rows * in_dim:
            out = vals * scale.reshape(rows, in_dim)     # elementwise
        else:
            block = in_dim // (scale.size // rows) if rows and scale.size % rows == 0 else 0
            if block <= 0 or scale.size != rows * (in_dim // block):
                raise ValueError(f"'{name}': scale of {scale.size} values does not fit {rows}x{in_dim}")
            out = vals * np.repeat(scale.reshape(rows, -1), block, axis=1)
        if second is not None:
            out = out * (second.reshape(-1, 1) if second.size == rows else second.reshape(-1)[0])
        return out.astype(np.float32)

    def _nvfp4(self, name: str, raw: bytes, rows: int, in_dim: int) -> np.ndarray:
        scale, second = self._scale_of(name)
        if scale.size == 1:
            raise ValueError(f"'{name}' is packed E2M1 without block scales: its dequantization is unknown")
        return nvfp4_decode(raw, scale, rows, in_dim, second)


def _is_scale(name: str) -> bool:
    return any(name.endswith("." + s) for s in _SCALE_NAMES)


def _row_bytes(dtype: str, in_dim: int) -> int:
    if dtype in _FP4_NAMES:
        return (in_dim + 1) // 2
    size = _ST_DTYPE_BYTES.get(dtype)
    if size is None:
        raise ValueError(f"Unsupported dtype '{dtype}'")
    return in_dim * size


# --------------------------------------------------------------------------------------------------
# safetensors (writes) and MoEngine containers
# --------------------------------------------------------------------------------------------------

def write_safetensors(path: Path, tensors: dict[str, tuple[np.ndarray, str]],
                      metadata: dict[str, str] | None = None) -> None:
    """One .safetensors file from (array, dtype) pairs; dtype BF16/F32/F16/FP8_E4M3."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    payloads: list[bytes] = []
    offset = 0
    for name, (arr, dtype) in sorted(tensors.items()):
        if dtype == "BF16":
            raw = f32_to_bf16_bytes(arr)
        elif dtype == "F32":
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif dtype == "F16":
            raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        elif dtype in _FP8_NAMES:
            raw = fp8_e4m3_encode(arr)
        else:
            raise ValueError(f"Unsupported output dtype: {dtype}")
        header[name] = {"dtype": "F8_E4M3" if dtype in _FP8_NAMES else dtype,
                        "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        payloads.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for p in payloads:
            f.write(p)


MOENGLOR_MAGIC = b"MOENGLOR"
MOENGLOR_VERSION = 1


def write_moengine_lora(path: Path, adapters: list[dict[str, Any]]) -> None:
    """MoEngine's `LoraPool` container: magic, version, then the adapter and module tables and one
    float32 A/B blob (see include/moengine/core/slot_modifiers.hpp, `lora_pool_load`)."""
    chunks: list[bytes] = [MOENGLOR_MAGIC, struct.pack("<IIQ", MOENGLOR_VERSION, len(adapters), 0)]
    blob = bytearray()
    for ad in adapters:
        name = ad["name"].encode("utf-8")
        mods = ad["modules"]
        chunks.append(struct.pack("<H", len(name)) + name)
        chunks.append(struct.pack("<IfI", int(ad["rank"]), float(ad["alpha"]), len(mods)))
        for mod in mods:
            mname = mod["module"].encode("utf-8")
            a = np.ascontiguousarray(mod["a"], dtype=np.float32)
            b = np.ascontiguousarray(mod["b"], dtype=np.float32)
            while len(blob) % 16:
                blob.append(0)
            a_off = len(blob)
            blob += a.tobytes()
            b_off = len(blob)
            blob += b.tobytes()
            chunks.append(struct.pack("<H", len(mname)) + mname)
            chunks.append(struct.pack("<IIIIQQ", int(a.shape[1]), int(b.shape[0]), int(a.shape[0]), 0, a_off, b_off))
    out = bytearray(b"".join(chunks))
    struct.pack_into("<Q", out, 16, len(blob))   # magic 8 | version 4 | n_adapters 4 | blob_bytes 8
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out) + bytes(blob))


def read_moengine_lora(path: Path) -> dict[str, Any]:
    """A MoEngine `LoraPool` container back as adapters with numpy A/B (the reader's other half)."""
    data = path.read_bytes()
    if data[:8] != MOENGLOR_MAGIC:
        raise ValueError("not a MoEngine LoRA container")
    version, n_adapters, blob_bytes = struct.unpack_from("<IIQ", data, 8)
    if version != MOENGLOR_VERSION:
        raise ValueError(f"unsupported MoEngine LoRA version {version}")
    blob_at = len(data) - blob_bytes
    at = 24
    adapters = []
    for _ in range(n_adapters):
        (nlen,) = struct.unpack_from("<H", data, at)
        at += 2
        name = data[at:at + nlen].decode("utf-8")
        at += nlen
        rank, alpha, n_mods = struct.unpack_from("<IfI", data, at)
        at += 12
        mods = []
        for _ in range(n_mods):
            (mlen,) = struct.unpack_from("<H", data, at)
            at += 2
            mname = data[at:at + mlen].decode("utf-8")
            at += mlen
            in_dim, out_dim, mrank, _flags, a_off, b_off = struct.unpack_from("<IIIIQQ", data, at)
            at += 32
            a = np.frombuffer(data, dtype=np.float32, count=mrank * in_dim, offset=blob_at + a_off)
            b = np.frombuffer(data, dtype=np.float32, count=out_dim * mrank, offset=blob_at + b_off)
            mods.append({"module": mname, "a": a.reshape(mrank, in_dim), "b": b.reshape(out_dim, mrank)})
        adapters.append({"name": name, "rank": rank, "alpha": alpha, "modules": mods})
    if at != blob_at:   # the table must end exactly where the blob starts
        raise ValueError("the container's table and blob do not line up")
    return {"version": version, "adapters": adapters}


# --------------------------------------------------------------------------------------------------
# module classes and the bounded low-rank machinery
# --------------------------------------------------------------------------------------------------

_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj", "q_a_proj", "q_b_proj", "kv_a_proj", "kv_b_proj", "linear_attn",
         "in_proj", "out_proj")
_SHARED = ("shared_expert", "ple_proj", "engram_proj")
_NGRAM = ("per_layer_token_embd", "ngram_table", "engram_table")
# modules whose output is added straight to the residual stream: a rank-1 delta there is a steering vector
_RESIDUAL_WRITERS = ("o_proj", "shared_expert.down_proj", "down_proj", "out_proj")


def classify_module(name: str) -> str:
    """The audit bucket of a tensor name (the same classes `is_v1_supported_lora_target` uses)."""
    if any(k in name for k in _NGRAM):
        return "ngram_table"
    if ".experts." in name and "shared_expert" not in name:
        return "routed_expert"
    if any(k in name for k in _ATTN):
        return "attention"
    if any(k in name for k in _SHARED):
        return "shared_or_ple"
    return "other"


def is_v1_lora_target(name: str) -> bool:
    """Mirror of `moengine::core::is_v1_supported_lora_target` for a full tensor name."""
    return classify_module(name) in ("attention", "shared_or_ple")


def writes_residual(name: str) -> bool:
    """A dense projection whose output goes straight into the residual stream (a routed expert's does not)."""
    if not name.endswith(".weight") or ".experts." in name:
        return False
    return any(name[: -len(".weight")].endswith(k) for k in _RESIDUAL_WRITERS)


def _layer_index(name: str) -> int | None:
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


class Delta:
    """`W_finetuned - W_base` for one module, readable in row blocks and never held whole."""

    def __init__(self, ft: SafetensorsStore, base: SafetensorsStore, name: str, block_rows: int = 256,
                 base_shift: Callable[[int, int], np.ndarray] | None = None) -> None:
        self.ft, self.base, self.name = ft, base, name
        self.out_dim, self.in_dim = ft.shape(name)
        self.block_rows = max(1, block_rows)
        self.base_shift = base_shift    # optional: row block -> the part already subtracted from W_base

    def rows(self, lo: int, hi: int) -> np.ndarray:
        d = self.ft.read_rows(self.name, lo, hi) - self.base.read_rows(self.name, lo, hi)
        if self.base_shift is not None:
            d = d + self.base_shift(lo, hi)
        return d

    def blocks(self) -> Iterator[tuple[int, int, np.ndarray]]:
        for lo in range(0, self.out_dim, self.block_rows):
            hi = min(self.out_dim, lo + self.block_rows)
            yield lo, hi, self.rows(lo, hi)

    def frobenius_sq(self) -> float:
        return float(sum(float(np.sum(b * b, dtype=np.float64)) for _, _, b in self.blocks()))

    def matmul(self, x: np.ndarray) -> np.ndarray:
        """delta @ x, x [in_dim, k]."""
        out = np.empty((self.out_dim, x.shape[1]), dtype=np.float32)
        for lo, hi, b in self.blocks():
            out[lo:hi] = b @ x
        return out

    def rmatmul(self, y: np.ndarray) -> np.ndarray:
        """y @ delta, y [k, out_dim] -> [k, in_dim]."""
        out = np.zeros((y.shape[0], self.in_dim), dtype=np.float32)
        for lo, hi, b in self.blocks():
            out += y[:, lo:hi] @ b
        return out

    # -- rank-1 (steering) -----------------------------------------------------------------------
    def rank1(self, iters: int = 24, seed: int = 0) -> tuple[np.ndarray, float, float]:
        """(left unit vector, sigma_1, sigma_2): power iteration on delta^T delta, then on the
        deflated operator.  `left` is the residual-space direction a rank-1 write moves."""
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self.in_dim).astype(np.float32)
        v /= np.linalg.norm(v) or 1.0
        u = np.zeros(self.out_dim, dtype=np.float32)
        s1 = 0.0
        for _ in range(max(1, iters)):
            u = self.matmul(v.reshape(-1, 1))[:, 0]
            s1 = float(np.linalg.norm(u))
            if s1 <= 0.0:
                return u, 0.0, 0.0
            u /= s1
            v = self.rmatmul(u.reshape(1, -1))[0]
            nv = float(np.linalg.norm(v))
            if nv <= 0.0:
                return u, s1, 0.0
            v /= nv
        s1 = float(np.linalg.norm(self.matmul(v.reshape(-1, 1))[:, 0]))
        # deflate and find the next one: a second power iteration on delta - s1 u v^T
        w = rng.standard_normal(self.in_dim).astype(np.float32)
        w -= v * float(w @ v)
        nw = float(np.linalg.norm(w))
        if nw <= 0.0:
            return u, s1, 0.0
        w /= nw
        s2 = 0.0
        for _ in range(max(1, iters)):
            y = self.matmul(w.reshape(-1, 1))[:, 0] - u * (s1 * float(v @ w))
            s2 = float(np.linalg.norm(y))
            if s2 <= 0.0:
                break
            y /= s2
            w = self.rmatmul(y.reshape(1, -1))[0] - v * (s1 * float(u @ y))
            w -= v * float(w @ v)
            nw = float(np.linalg.norm(w))
            if nw <= 0.0:
                break
            w /= nw
        return u, s1, s2

    # -- rank-r (LoRA) ---------------------------------------------------------------------------
    def truncated_svd(self, rank: int, oversample: int = 10, iters: int = 2,
                      seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Randomized SVD of the delta: (U [out, r], S [r], Vt [r, in]), U S Vt ~= delta."""
        r = max(1, min(rank, min(self.out_dim, self.in_dim)))
        k = max(r, min(r + oversample, min(self.out_dim, self.in_dim)))
        rng = np.random.default_rng(seed)
        omega = rng.standard_normal((self.in_dim, k)).astype(np.float32)
        # `iters` power steps: Y <- delta (delta^T Y), which decays everything outside the top k
        y = self.matmul(omega)
        for _ in range(max(0, iters)):
            y = self.matmul(self.rmatmul(y.T).T)
        q, _ = np.linalg.qr(y)
        b = np.zeros((k, self.in_dim), dtype=np.float32)    # Q^T delta, a row block at a time
        for lo, hi, blk in self.blocks():
            b += q[lo:hi].T @ blk
        ub, s, vt = np.linalg.svd(b, full_matrices=False)
        u = q @ ub
        return u[:, :r].astype(np.float32), s[:r].astype(np.float32), vt[:r].astype(np.float32)


def _lora_from_svd(u: np.ndarray, s: np.ndarray, vt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PEFT's A/B for `W + B A`, splitting sqrt(S) between the two factors."""
    sqrt_s = np.sqrt(np.maximum(s, 0.0))
    a = (sqrt_s[:, None] * vt).astype(np.float32)          # [r, in]
    b = (u * sqrt_s[None, :]).astype(np.float32)           # [out, r]
    return a, b


# --------------------------------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------------------------------

def extract_modifiers(
    base_dir: Path,
    ft_dir: Path,
    out_dir: Path,
    rank: int = 16,
    extract_steering: bool = True,
    extract_lora: bool = True,
    subtract_projector: bool = True,
    min_spectral_gap: float = 5.0,
    steer_mode: str = "project",
    adapter_name: str = "modifier",
    write_moenglor: bool = True,
    block_rows: int = 256,
    svd_oversample: int = 10,
    svd_iters: int = 2,
) -> dict[str, Any]:
    """Extract steering vectors and a truncated-SVD LoRA adapter from a base/finetuned checkpoint pair."""
    base = SafetensorsStore(base_dir)
    ft = SafetensorsStore(ft_dir)
    common = sorted(set(base.tensors) & set(ft.tensors))
    if not common:
        raise ValueError(f"the checkpoints share no tensors: {base_dir} vs {ft_dir}")

    energy_by_bucket: dict[str, float] = {"attention": 0.0, "shared_or_ple": 0.0, "routed_expert": 0.0,
                                          "ngram_table": 0.0, "other": 0.0}
    count_by_bucket: dict[str, int] = {k: 0 for k in energy_by_bucket}
    layer_projectors: dict[int, np.ndarray] = {}
    spectral_gaps: dict[int, float] = {}
    warnings: list[str] = []
    dtype_pairs: dict[str, int] = {}
    shape_mismatch: list[str] = []
    missing_scales: set[str] = set()

    for name in common:
        if not name.endswith(".weight") or _is_scale(name):
            continue
        ref_b, ref_f = base.tensors[name], ft.tensors[name]
        shape_b, shape_f = base.shape(name), ft.shape(name)
        if len(shape_b) != 2 or shape_b != shape_f:
            if len(shape_b) == 2:
                shape_mismatch.append(name)
            continue
        bucket = classify_module(name)
        count_by_bucket[bucket] += 1
        pair = f"{ref_b.dtype}->{ref_f.dtype}"
        dtype_pairs[pair] = dtype_pairs.get(pair, 0) + 1
        if ref_b.dtype in _FP8_NAMES and base.scale_name(name) is None:
            missing_scales.add(name)
        delta = Delta(ft, base, name, block_rows=block_rows)
        energy_by_bucket[bucket] += delta.frobenius_sq()

        if extract_steering and _is_steering_layer(name, shape_b):
            lidx = _layer_index(name)
            if lidx is not None:
                u, s1, s2 = delta.rank1()
                gap = float(s1 / max(s2, 1e-12))
                if lidx not in spectral_gaps or gap > spectral_gaps[lidx]:
                    spectral_gaps[lidx] = gap
                    if s1 > 0.0:
                        layer_projectors[lidx] = (u if steer_mode == "project" else u * s1).astype(np.float32)

    if missing_scales:
        warnings.append(f"{len(missing_scales)} FP8 tensor(s) carry no scale companion (e.g. "
                        f"{sorted(missing_scales)[0]}): they were read at scale 1 and the delta includes that error.")
    if shape_mismatch:
        warnings.append(f"{len(shape_mismatch)} tensor(s) changed shape between the checkpoints (e.g. "
                        f"{shape_mismatch[0]}): skipped.")
    if dtype_pairs and any(k.startswith(("F8", "U8")) for k in dtype_pairs):
        warnings.append("a checkpoint is quantized (FP8/NVFP4): its dequantization error is part of the extracted "
                        "delta, so a small LoRA norm may be quantization noise rather than the finetune.")

    total_energy = sum(energy_by_bucket.values())
    energy_share = {k: (v / total_energy if total_energy > 0 else 0.0) for k, v in energy_by_bucket.items()}
    if energy_share["ngram_table"] > 0.05:
        warnings.append(
            f"Raw N-gram table holds {energy_share['ngram_table']*100:.1f}% of delta energy; "
            "frozen N-gram sharing will NOT capture those table edits.")
    if energy_share["routed_expert"] > 0.25:
        warnings.append(
            f"Routed MoE experts hold {energy_share['routed_expert']*100:.1f}% of delta energy; "
            "v1 attention/shared-only LoRA will miss routed-expert adaptation.")

    out_dir.mkdir(parents=True, exist_ok=True)
    steering_written = ""
    if extract_steering and layer_projectors:
        n_layers = max(layer_projectors) + 1
        hidden = next(iter(layer_projectors.values())).shape[0]
        mat = np.zeros((n_layers, hidden), dtype=np.float32)
        for lidx, vec in layer_projectors.items():
            if vec.shape[0] == hidden:
                mat[lidx] = vec
        steer_path = out_dir / "steering.safetensors"
        # the SteeringBank layout: one [n_layers, hidden] tensor of the bank's named set
        write_safetensors(
            steer_path,
            {f"steer.{adapter_name}.vectors": (mat, "BF16")},
            metadata={"name": adapter_name, "mode": "project_out" if steer_mode == "project" else "additive",
                      "n_layers": str(n_layers), "hidden_size": str(hidden), "format": "moengine-steering-bank"},
        )
        steering_written = str(steer_path)

    lora_modules: list[dict[str, Any]] = []
    explained_ratios: list[float] = []
    module_energy: dict[str, float] = {}
    if extract_lora:
        for name in common:
            if not name.endswith(".weight") or _is_scale(name) or not is_v1_lora_target(name):
                continue
            shape_b = base.shape(name)
            if len(shape_b) != 2 or shape_b != ft.shape(name):
                continue
            lidx = _layer_index(name)
            shift = None
            if (subtract_projector and lidx in layer_projectors and _is_steering_layer(name, shape_b)
                    and spectral_gaps.get(lidx, 0.0) >= min_spectral_gap):
                r = layer_projectors[lidx] / max(float(np.linalg.norm(layer_projectors[lidx])), 1e-12)
                col = np.zeros(shape_b[1], dtype=np.float32)    # r^T W_base, a row block at a time
                for lo2 in range(0, shape_b[0], block_rows):
                    hi2 = min(shape_b[0], lo2 + block_rows)
                    col += r[lo2:hi2] @ base.read_rows(name, lo2, hi2)

                def shift(lo: int, hi: int, r=r, col=col) -> np.ndarray:
                    """r r^T W_base over these rows: added back to the delta so the projector is not
                    re-encoded into the LoRA."""
                    return np.outer(r[lo:hi], col)

            delta = Delta(ft, base, name, block_rows=block_rows, base_shift=shift)
            energy = delta.frobenius_sq()
            if energy <= 1e-10:
                continue
            u, s, vt = delta.truncated_svd(rank, oversample=svd_oversample, iters=svd_iters)
            captured = float(np.sum(s.astype(np.float64) ** 2) / energy)
            explained_ratios.append(captured)
            a, b = _lora_from_svd(u, s, vt)
            prefix = name[: -len(".weight")]
            lora_modules.append({"module": prefix, "a": a, "b": b, "rank": int(a.shape[0])})
            module_energy[prefix] = round(captured, 6)

    lora_written = ""
    moenglor_written = ""
    if lora_modules:
        tensors: dict[str, tuple[np.ndarray, str]] = {}
        for m in lora_modules:
            tensors[f"{m['module']}.lora_A.weight"] = (m["a"], "BF16")
            tensors[f"{m['module']}.lora_B.weight"] = (m["b"], "BF16")
        lora_path = out_dir / "lora_adapter.safetensors"
        write_safetensors(lora_path, tensors,
                          metadata={"rank": str(rank), "alpha": str(rank), "name": adapter_name})
        (out_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": rank, "lora_alpha": rank,
                        "target_modules": sorted(m["module"] for m in lora_modules)}, indent=2),
            encoding="utf-8")
        lora_written = str(lora_path)
        if write_moenglor:
            moenglor_path = out_dir / "lora_adapter.moenglor"
            write_moengine_lora(moenglor_path, [{"name": adapter_name, "rank": rank, "alpha": float(rank),
                                                 "modules": lora_modules}])
            moenglor_written = str(moenglor_path)

    return {
        "energy_share": {k: round(v, 4) for k, v in energy_share.items()},
        "module_counts": count_by_bucket,
        "dtype_pairs": dtype_pairs,
        "spectral_gaps": {str(k): round(v, 2) for k, v in sorted(spectral_gaps.items())},
        "mean_lora_explained_variance": round(sum(explained_ratios) / len(explained_ratios), 6)
        if explained_ratios else 0.0,
        "lora_module_count": len(lora_modules),
        "lora_explained_variance": module_energy,
        "steering_file": steering_written,
        "lora_file": lora_written,
        "moengine_lora_file": moenglor_written,
        "warnings": warnings,
    }


def _is_steering_layer(name: str, shape: tuple[int, ...]) -> bool:
    """A residual-writing projection: its output extent is the residual stream (hidden size)."""
    return len(shape) == 2 and writes_residual(name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract steering vectors and a truncated-SVD LoRA adapter from "
                                             "base vs. abliterated/finetuned .safetensors")
    ap.add_argument("--base-dir", required=True, help="Base BF16/FP16/FP8/NVFP4 .safetensors directory or file")
    ap.add_argument("--finetuned-dir", required=True, help="Abliterated/finetuned checkpoint directory or file")
    ap.add_argument("--out-dir", required=True,
                    help="Output directory for steering.safetensors, lora_adapter.safetensors and lora_adapter.moenglor")
    ap.add_argument("--rank", type=int, default=16, help="Truncated SVD LoRA rank (default: 16)")
    ap.add_argument("--name", default="modifier", help="Adapter / steering set name in the outputs (default: modifier)")
    ap.add_argument("--steer-mode", choices=("project", "add"), default="project",
                    help="project: abliteration-style orthogonalization; add: an additive thinking-level vector")
    ap.add_argument("--no-steering", action="store_true", help="Skip the steering vector bank")
    ap.add_argument("--no-lora", action="store_true", help="Skip the SVD LoRA extraction")
    ap.add_argument("--no-subtract-projector", action="store_true",
                    help="Do not project the steering vector out of W_base before the SVD")
    ap.add_argument("--no-moengine-lora", action="store_true", help="Write only the PEFT files, not lora_adapter.moenglor")
    ap.add_argument("--min-spectral-gap", type=float, default=5.0,
                    help="sigma_1 / sigma_2 a layer needs to be treated as a rank-1 projector (default: 5)")
    ap.add_argument("--block-rows", type=int, default=256, help="Output rows held at once (default: 256)")
    ap.add_argument("--svd-oversample", type=int, default=10, help="Randomized SVD oversampling (default: 10)")
    ap.add_argument("--svd-iters", type=int, default=2, help="Randomized SVD power iterations (default: 2)")
    ap.add_argument("--report-json", default="", help="Optional JSON report path")
    args = ap.parse_args(argv)

    report = extract_modifiers(
        Path(args.base_dir),
        Path(args.finetuned_dir),
        Path(args.out_dir),
        rank=args.rank,
        extract_steering=not args.no_steering,
        extract_lora=not args.no_lora,
        subtract_projector=not args.no_subtract_projector,
        min_spectral_gap=args.min_spectral_gap,
        steer_mode=args.steer_mode,
        adapter_name=args.name,
        write_moenglor=not args.no_moengine_lora,
        block_rows=args.block_rows,
        svd_oversample=args.svd_oversample,
        svd_iters=args.svd_iters,
    )
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
