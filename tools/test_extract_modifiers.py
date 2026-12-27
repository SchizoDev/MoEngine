#!/usr/bin/env python3
"""Offline unit tests for tools/extract_modifiers.py on synthetic BF16 / FP8 / NVFP4 .safetensors shards."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_modifiers as em  # noqa: E402


# --------------------------------------------------------------------------------------------------
# quantizer fixtures: the shards a real FP8 / NVFP4 pack ships
# --------------------------------------------------------------------------------------------------

def fp8_lut() -> np.ndarray:
    """Every `float8_e4m3fn` code as float32, in code order."""
    return em.fp8_e4m3_decode(np.arange(256, dtype=np.uint8))


def global_scale_for(w: np.ndarray) -> np.float32:
    """The second-level scale that keeps block scales in E4M3's normal range (what a pack stores)."""
    return np.float32(max(float(np.abs(w).max()) / 448.0, 1e-6))


def quantize_fp8(w: np.ndarray, block: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(float8 bytes, E4M3 scales, global F32 scale): one scale per `block` inputs, or one for the tensor."""
    finite = fp8_lut()
    finite = finite[np.isfinite(finite)]
    out, cols = w.shape
    global_scale = global_scale_for(w)
    if block is None:
        scaled = w / global_scale
        codes = _nearest(scaled.ravel(), finite).reshape(w.shape)
        return codes.astype(np.uint8).tobytes(), np.ones((out, 1), dtype=np.float32), np.array([global_scale])
    scales = np.empty((out, cols // block), dtype=np.float32)
    codes = np.empty(w.shape, dtype=np.uint8)
    for c0 in range(0, cols, block):
        blk = w[:, c0:c0 + block]
        scales[:, c0 // block] = np.abs(blk).max(axis=1) / (448.0 * global_scale)
        codes[:, c0:c0 + block] = _nearest((blk / (scales[:, c0 // block:c0 // block + 1] * global_scale)).ravel(),
                                           finite).reshape(out, block)
    return codes.tobytes(), scales, np.array([global_scale], dtype=np.float32)


def quantize_nvfp4(w: np.ndarray, block: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(packed E2M1 bytes, E4M3 block scales, E4M3 global scale) as ModelOpt writes them."""
    out, cols = w.shape
    glob = global_scale_for(w)
    scales = np.empty((out, cols // block), dtype=np.float32)
    codes = np.zeros(w.shape, dtype=np.uint8)
    for c0 in range(0, cols, block):
        blk = w[:, c0:c0 + block]
        # the E4M3 block scale is relative to the global one, as a pack stores it
        scales[:, c0 // block] = np.abs(blk).max(axis=1) / (6.0 * glob)
        norm = blk / np.maximum(scales[:, c0 // block:c0 // block + 1] * glob, 1e-12)
        codes[:, c0:c0 + block] = _nearest_e2m1(norm.ravel()).reshape(out, block)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return packed.tobytes(), scales, glob


def _nearest(values: np.ndarray, table: np.ndarray) -> np.ndarray:
    order = np.argsort(table)
    sorted_table = table[order]
    idx = np.clip(np.searchsorted(sorted_table, values), 0, len(sorted_table) - 1)
    lo = np.clip(idx - 1, 0, len(sorted_table) - 1)
    take_lo = np.abs(sorted_table[lo] - values) < np.abs(sorted_table[idx] - values)
    pick = np.where(take_lo, order[lo], order[idx])
    return pick.astype(np.uint8)


def _nearest_e2m1(values: np.ndarray) -> np.ndarray:
    codes = np.arange(16)
    d = np.abs(em._E2M1[None, :] - values[:, None])
    return d.argmin(axis=1).astype(np.uint8) + codes[0]


def e4m3_bytes(values: np.ndarray) -> bytes:
    """The E4M3 bytes nearest `values` (scale tensors)."""
    lut = fp8_lut()
    finite = lut[np.isfinite(lut)]
    return _nearest(np.asarray(values, dtype=np.float32).ravel(), finite).astype(np.uint8).tobytes()


# --------------------------------------------------------------------------------------------------
# dtype decode
# --------------------------------------------------------------------------------------------------

class DecodeTest(unittest.TestCase):
    def test_fp8_e4m3_known_values(self) -> None:
        cases = {
            0x00: 0.0, 0x80: -0.0, 0x38: 1.0, 0xB8: -1.0, 0x3C: 1.5, 0x40: 2.0,
            0x7E: 448.0, 0x01: 2.0 ** -9, 0x08: 2.0 ** -6, 0x04: 2.0 ** -7, 0x02: 2.0 ** -8,
        }
        got = em.fp8_e4m3_decode(np.array(list(cases), dtype=np.uint8))
        for (code, want), have in zip(cases.items(), got):
            self.assertAlmostEqual(float(have), want, places=7, msg=f"code 0x{code:02x}")
        self.assertTrue(np.isnan(em.fp8_e4m3_decode(np.array([0x7F, 0xFF], dtype=np.uint8))).all())

    def test_e2m1_table_and_packing(self) -> None:
        np.testing.assert_allclose(em._E2M1[[0, 2, 3, 6, 9, 11, 14]],
                                   [0.0, 1.0, 1.5, 4.0, -0.5, -1.5, -4.0])
        packed = bytes([0x21, 0xF3])          # low nibble first: 1,2 then 3,15
        got = em.nvfp4_decode(packed, np.ones((1, 1), dtype=np.float32), 1, 4)
        np.testing.assert_allclose(got[0], [0.5, 1.0, 1.5, -6.0])

    def test_nvfp4_block_scaling(self) -> None:
        packed = bytes([0x22] * 16)                     # sixteen 1.0 codes (one byte per two)
        scales = np.array([[2.0, 0.25]], dtype=np.float32)
        got = em.nvfp4_decode(packed, scales, 1, 32)
        np.testing.assert_allclose(got[0, :16], 2.0)
        np.testing.assert_allclose(got[0, 16:], 0.25)
        with self.assertRaises(ValueError):
            em.nvfp4_decode(packed, np.ones((1, 3), dtype=np.float32), 1, 32)

    def test_bf16_round_trip(self) -> None:
        rng = np.random.default_rng(3)
        w = rng.standard_normal((8, 4)).astype(np.float32)
        np.testing.assert_allclose(em.bf16_to_f32(em.f32_to_bf16_bytes(w), (8, 4)), w, rtol=0, atol=1e-2 * np.abs(w).max())

    def test_store_reads_quantized_shards(self) -> None:
        rng = np.random.default_rng(11)
        w = rng.standard_normal((32, 64)).astype(np.float32) * 0.1
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            codes, scales, gscale = quantize_fp8(w, block=32)
            (root / "fp8.safetensors").write_bytes(_shard({
                "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [32, 64], codes),
                "model.layers.0.self_attn.q_proj.weight_scale": ("F8_E4M3", [32, 2], e4m3_bytes(scales)),
                "model.layers.0.self_attn.q_proj.weight_scale_2": ("F32", [], gscale.tobytes()),
            }))
            got = em.SafetensorsStore(root / "fp8.safetensors").read_rows("model.layers.0.self_attn.q_proj.weight", 0, 32)
            # e4m3 keeps 3 mantissa bits, and its block scale is itself e4m3: up to ~1/8 of a block's peak
            np.testing.assert_allclose(got, w, atol=0.12 * np.abs(w).max())

            packed, bscales, gscale = quantize_nvfp4(w, block=16)
            (root / "nvfp4.safetensors").write_bytes(_shard({
                "model.layers.0.self_attn.q_proj.weight": ("U8", [32, 32], packed),
                "model.layers.0.self_attn.q_proj.weight_scale": ("F8_E4M3", [32, 4], e4m3_bytes(bscales)),
                "model.layers.0.self_attn.q_proj.weight_scale_2": ("F32", [], gscale.tobytes()),
            }))
            got = em.SafetensorsStore(root / "nvfp4.safetensors").read_rows("model.layers.0.self_attn.q_proj.weight", 0, 32)
            np.testing.assert_allclose(got, w, atol=0.35 * np.abs(w).max())

    def test_unscaled_packed_e2m1_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "packed.safetensors"
            p.write_bytes(_shard({"model.layers.0.self_attn.q_proj.weight": ("U8", [2, 8], bytes(16))}))
            with self.assertRaisesRegex(ValueError, "block scales"):
                em.SafetensorsStore(p).read_rows("model.layers.0.self_attn.q_proj.weight", 0, 2)


def _shard(tensors: dict[str, tuple[str, list[int], bytes]]) -> bytes:
    """One .safetensors file from (dtype, shape, payload) records, written the way the loaders write them."""
    header, payload, at = {}, [], 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(raw)]}
        payload.append(raw)
        at += len(raw)
    hdr = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(hdr)) + hdr + b"".join(payload)


# --------------------------------------------------------------------------------------------------
# SVD machinery
# --------------------------------------------------------------------------------------------------

class LoraSvdTest(unittest.TestCase):
    def test_truncated_svd_reconstructs_a_planted_subspace(self) -> None:
        rng = np.random.default_rng(5)
        out_dim, in_dim, rank = 48, 40, 4
        a_true = rng.standard_normal((rank, in_dim)).astype(np.float32) * 0.2
        b_true = rng.standard_normal((out_dim, rank)).astype(np.float32) * 0.2
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = rng.standard_normal((out_dim, in_dim)).astype(np.float32) * 0.1
            ft = base + b_true @ a_true
            em.write_safetensors(root / "b" / "model.safetensors", {"model.layers.0.self_attn.q_proj.weight": (base, "F32")})
            em.write_safetensors(root / "f" / "model.safetensors", {"model.layers.0.self_attn.q_proj.weight": (ft, "F32")})
            report = em.extract_modifiers(root / "b", root / "f", root / "out", rank=rank)
            self.assertGreater(report["mean_lora_explained_variance"], 0.999)

            store = em.SafetensorsStore(root / "out" / "lora_adapter.safetensors")
            a = store.read_f32("model.layers.0.self_attn.q_proj.lora_A.weight")
            b = store.read_f32("model.layers.0.self_attn.q_proj.lora_B.weight")
            self.assertEqual(a.shape, (rank, in_dim))
            self.assertEqual(b.shape, (out_dim, rank))
            delta = ft - base
            np.testing.assert_allclose(b @ a, delta, atol=2e-2 * np.abs(delta).max())   # A/B ship as BF16

            # the MoEngine container carries the same factors
            moenglor = em.read_moengine_lora(root / "out" / "lora_adapter.moenglor")
            self.assertEqual(moenglor["version"], em.MOENGLOR_VERSION)
            self.assertEqual(len(moenglor["adapters"]), 1)
            ad = moenglor["adapters"][0]
            self.assertEqual(ad["name"], "modifier")
            self.assertEqual(ad["rank"], rank)
            a32, b32 = ad["modules"][0]["a"], ad["modules"][0]["b"]
            self.assertEqual(a32.shape, a.shape)
            self.assertEqual(b32.shape, b.shape)
            np.testing.assert_allclose(a32, a, atol=2e-2 * np.abs(a).max())   # the PEFT copy is BF16
            np.testing.assert_allclose(b32, b, atol=2e-2 * np.abs(b).max())
            self.assertEqual(json.loads((root / "out" / "adapter_config.json").read_text())["r"], rank)

    def test_rank1_direction_matches_an_exact_svd(self) -> None:
        rng = np.random.default_rng(9)
        d = 32
        r = rng.standard_normal(d).astype(np.float32)
        r /= np.linalg.norm(r)
        w = rng.standard_normal((d, d)).astype(np.float32) * 0.1
        delta = np.outer(r, r @ w) * 3.0 + rng.standard_normal((d, d)).astype(np.float32) * 1e-3
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            em.write_safetensors(root / "b" / "model.safetensors", {"model.layers.3.self_attn.o_proj.weight": (w, "F32")})
            em.write_safetensors(root / "f" / "model.safetensors",
                                 {"model.layers.3.self_attn.o_proj.weight": (w + delta, "F32")})
            base, ft = em.SafetensorsStore(root / "b"), em.SafetensorsStore(root / "f")
            got_u, s1, s2 = em.Delta(ft, base, "model.layers.3.self_attn.o_proj.weight").rank1()
            want_u, want_s, _ = np.linalg.svd(delta, full_matrices=False)
            cos = abs(float(got_u @ want_u[:, 0]))
            self.assertGreater(cos, 0.9999)
            self.assertAlmostEqual(s1 / float(want_s[0]), 1.0, places=3)
            self.assertGreater(s1 / s2, 100.0)


# --------------------------------------------------------------------------------------------------
# extraction end to end
# --------------------------------------------------------------------------------------------------

class ExtractModifiersTest(unittest.TestCase):
    def test_pure_abliteration_and_lora_separation(self) -> None:
        rng = np.random.default_rng(42)
        d = 64
        w_q_base = rng.standard_normal((d, d)).astype(np.float32) * 0.1
        w_o_base = rng.standard_normal((d, d)).astype(np.float32) * 0.1
        w_ngram = rng.standard_normal((32, d)).astype(np.float32) * 0.1

        # ground-truth unit refusal direction r (rank-1 orthogonalization on o_proj)
        r_true = rng.standard_normal(d).astype(np.float32)
        r_true /= np.linalg.norm(r_true)
        w_o_abl = w_o_base - np.outer(r_true, r_true @ w_o_base)

        # ground-truth rank-4 LoRA on q_proj
        a_true = rng.standard_normal((4, d)).astype(np.float32) * 0.05
        b_true = rng.standard_normal((d, 4)).astype(np.float32) * 0.05
        w_q_ft = w_q_base + b_true @ a_true

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            em.write_safetensors(
                root / "base" / "model.safetensors",
                {
                    "model.layers.0.self_attn.q_proj.weight": (w_q_base, "F32"),
                    "model.layers.0.self_attn.o_proj.weight": (w_o_base, "F32"),
                    "model.per_layer_token_embd.weight": (w_ngram, "F32"),
                },
            )
            em.write_safetensors(
                root / "ft" / "model.safetensors",
                {
                    "model.layers.0.self_attn.q_proj.weight": (w_q_ft, "F32"),
                    "model.layers.0.self_attn.o_proj.weight": (w_o_abl, "F32"),
                    "model.per_layer_token_embd.weight": (w_ngram, "F32"),
                },
            )
            report = em.extract_modifiers(root / "base", root / "ft", root / "out", rank=4)
            self.assertGreater(report["spectral_gaps"]["0"], 100.0)
            self.assertEqual(report["warnings"], [])
            self.assertGreater(report["mean_lora_explained_variance"], 0.999)

            # the recovered refusal vector matches the ground truth up to sign
            steer_store = em.SafetensorsStore(root / "out" / "steering.safetensors")
            r_got = steer_store.read_f32("steer.modifier.vectors")[0]
            cos_sim = abs(float(np.dot(r_got, r_true) / (np.linalg.norm(r_got) * np.linalg.norm(r_true))))
            self.assertGreater(cos_sim, 0.999)

            # with the projector subtracted from o_proj, only q_proj stays in the LoRA
            self.assertEqual(report["lora_module_count"], 1)

    def test_ngram_mutation_emits_warning(self) -> None:
        rng = np.random.default_rng(7)
        d = 32
        w_ngram_base = rng.standard_normal((16, d)).astype(np.float32) * 0.1
        w_ngram_ft = w_ngram_base + rng.standard_normal((16, d)).astype(np.float32) * 0.5
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            em.write_safetensors(root / "base" / "model.safetensors", {"model.per_layer_token_embd.weight": (w_ngram_base, "F32")})
            em.write_safetensors(root / "ft" / "model.safetensors", {"model.per_layer_token_embd.weight": (w_ngram_ft, "F32")})
            report = em.extract_modifiers(root / "base", root / "ft", root / "out", rank=4)
            self.assertTrue(any("Raw N-gram table" in w for w in report["warnings"]), report["warnings"])

    def test_routed_expert_mutation_emits_warning(self) -> None:
        rng = np.random.default_rng(8)
        name = "model.layers.2.mlp.experts.7.down_proj.weight"
        w = rng.standard_normal((16, 16)).astype(np.float32) * 0.1
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            em.write_safetensors(root / "b" / "model.safetensors", {name: (w, "F32")})
            em.write_safetensors(root / "f" / "model.safetensors", {name: (w + 0.2, "F32")})
            report = em.extract_modifiers(root / "b", root / "f", root / "out", rank=2)
            self.assertTrue(any("Routed MoE experts" in w for w in report["warnings"]), report["warnings"])
            self.assertEqual(report["lora_module_count"], 0)   # routed experts are out of v1 scope

    def test_fp8_base_shards_stream(self) -> None:
        self._extract_with_quantized_base("fp8")

    def test_nvfp4_base_shards_stream(self) -> None:
        self._extract_with_quantized_base("nvfp4")

    def _extract_with_quantized_base(self, kind: str) -> None:
        """A BF16 finetune over an FP8 / NVFP4 base: the LoRA comes back against the dequantized base."""
        rng = np.random.default_rng(21)
        out_dim, in_dim, rank = 48, 64, 4
        w_base = (rng.standard_normal((out_dim, in_dim)).astype(np.float32) * 0.1)
        a_true = rng.standard_normal((rank, in_dim)).astype(np.float32) * 0.25
        b_true = rng.standard_normal((out_dim, rank)).astype(np.float32) * 0.25
        w_ft = w_base + b_true @ a_true
        name = "model.layers.1.mlp.shared_expert.up_proj.weight"

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_tensors: dict[str, tuple[str, list[int], bytes]] = {}
            if kind == "fp8":
                codes, scales, gscale = quantize_fp8(w_base, block=32)
                base_tensors[name] = ("F8_E4M3", [out_dim, in_dim], codes)
                base_tensors[name[: -len("weight")] + "weight_scale"] = ("F8_E4M3", [out_dim, in_dim // 32],
                                                                        e4m3_bytes(scales))
                base_tensors[name[: -len("weight")] + "weight_scale_2"] = ("F32", [], gscale.tobytes())
            else:
                packed, bscales, gscale = quantize_nvfp4(w_base, block=16)
                base_tensors[name] = ("U8", [out_dim, in_dim // 2], packed)
                base_tensors[name[: -len("weight")] + "weight_scale"] = ("F8_E4M3", [out_dim, in_dim // 16],
                                                                        e4m3_bytes(bscales))
                base_tensors[name[: -len("weight")] + "weight_scale_2"] = ("F32", [], gscale.tobytes())
            (root / "base").mkdir()
            (root / "base" / "model-00001.safetensors").write_bytes(_shard(base_tensors))
            em.write_safetensors(root / "ft" / "model.safetensors", {name: (w_ft, "BF16")})

            report = em.extract_modifiers(root / "base", root / "ft", root / "out", rank=rank)
            self.assertEqual(report["module_counts"]["shared_or_ple"], 1)
            self.assertGreater(report["mean_lora_explained_variance"], 0.95, report)

            effective_base = em.SafetensorsStore(root / "base").read_rows(name, 0, out_dim)
            true_delta = w_ft - effective_base
            store = em.SafetensorsStore(root / "out" / "lora_adapter.safetensors")
            a = store.read_f32(name[: -len("weight")] + "lora_A.weight").astype(np.float32)
            b = store.read_f32(name[: -len("weight")] + "lora_B.weight").astype(np.float32)
            rel = float(np.linalg.norm(b @ a - true_delta) / np.linalg.norm(true_delta))
            # the recovered delta explains the planted finetune through the quantization floor
            self.assertLess(rel, 0.08 if kind == "fp8" else 0.12, (kind, rel))
            planted = b_true @ a_true
            rel_planted = float(np.linalg.norm(b @ a - planted) / np.linalg.norm(planted))
            self.assertLess(rel_planted, 0.15 if kind == "fp8" else 0.25, (kind, rel_planted))

    def test_reads_stay_in_row_blocks(self) -> None:
        """A 4096-row tensor is read in blocks: no single read asks for more than one block of rows."""
        rng = np.random.default_rng(4)
        name = "model.layers.0.self_attn.q_proj.weight"
        w = rng.standard_normal((512, 64)).astype(np.float32) * 0.05
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            em.write_safetensors(root / "b" / "model.safetensors", {name: (w, "BF16")})
            em.write_safetensors(root / "f" / "model.safetensors", {name: (w + rng.standard_normal(w.shape).astype(np.float32) * 1e-4, "BF16")})
            store = em.SafetensorsStore(root / "b")
            seen: list[int] = []
            real = store._raw

            def spy(ref, lo, hi):
                seen.append(hi - lo)
                return real(ref, lo, hi)

            store._raw = spy
            em.Delta(store, store, name, block_rows=128).matmul(np.zeros((64, 3), dtype=np.float32))
            self.assertTrue(seen)
            self.assertLessEqual(max(seen), 128 * 64 * 2)

    def test_steer_add_mode_scales_by_sigma(self) -> None:
        rng = np.random.default_rng(6)
        d = 24
        w = rng.standard_normal((d, d)).astype(np.float32) * 0.1
        r = rng.standard_normal(d).astype(np.float32)
        r /= np.linalg.norm(r)
        delta = np.outer(r, r @ w) * 2.5
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            em.write_safetensors(root / "b" / "model.safetensors", {"model.layers.4.mlp.down_proj.weight": (w, "BF16")})
            em.write_safetensors(root / "f" / "model.safetensors", {"model.layers.4.mlp.down_proj.weight": (w + delta, "BF16")})
            report = em.extract_modifiers(root / "b", root / "f", root / "out", rank=2, steer_mode="add")
            vec = em.SafetensorsStore(root / "out" / "steering.safetensors").read_f32("steer.modifier.vectors")[4]
            # additive mode keeps the vector's magnitude: the delta's one non-zero singular value
            self.assertAlmostEqual(float(np.linalg.norm(vec)), float(np.linalg.norm(delta)), delta=0.05)
            self.assertEqual(report["steering_file"].endswith("steering.safetensors"), True)

    def test_metadata_and_mode_in_the_steering_bank(self) -> None:
        rng = np.random.default_rng(12)
        d = 16
        w = rng.standard_normal((d, d)).astype(np.float32) * 0.1
        r = rng.standard_normal(d).astype(np.float32)
        r /= np.linalg.norm(r)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            em.write_safetensors(root / "b" / "model.safetensors", {"model.layers.0.self_attn.o_proj.weight": (w, "F32")})
            em.write_safetensors(root / "f" / "model.safetensors",
                                 {"model.layers.0.self_attn.o_proj.weight": (w - np.outer(r, r @ w), "F32")})
            em.extract_modifiers(root / "b", root / "f", root / "out", rank=2, adapter_name="refusal_v1")
            store = em.SafetensorsStore(root / "out" / "steering.safetensors")
            self.assertEqual(store.metadata["name"], "refusal_v1")
            self.assertEqual(store.metadata["mode"], "project_out")
            self.assertEqual(store.metadata["format"], "moengine-steering-bank")
            self.assertEqual(store.shape("steer.refusal_v1.vectors"), (1, d))

    def test_moenglor_container_rejects_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.moenglor"
            p.write_bytes(em.MOENGLOR_MAGIC + struct.pack("<IIQ", 1, 0, 0))
            self.assertEqual(em.read_moengine_lora(p)["adapters"], [])
            p.write_bytes(b"NOTALORA" + bytes(16))
            with self.assertRaisesRegex(ValueError, "not a MoEngine"):
                em.read_moengine_lora(p)
            p.write_bytes(em.MOENGLOR_MAGIC + struct.pack("<IIQ", 9, 0, 0))
            with self.assertRaisesRegex(ValueError, "unsupported"):
                em.read_moengine_lora(p)

    def test_no_shared_tensors_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            em.write_safetensors(root / "b" / "model.safetensors",
                                 {"model.layers.0.self_attn.q_proj.weight": (np.zeros((4, 4), np.float32), "F32")})
            em.write_safetensors(root / "f" / "model.safetensors",
                                 {"model.layers.0.self_attn.k_proj.weight": (np.zeros((4, 4), np.float32), "F32")})
            with self.assertRaisesRegex(ValueError, "share no tensors"):
                em.extract_modifiers(root / "b", root / "f", root / "out")


if __name__ == "__main__":
    unittest.main()
