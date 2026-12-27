# Qwen4-35B-A3B Precision & Transform Classification

> **Built-in model:** This page documents the direct `.safetensors` path for Qwen4-35B-A3B (`qwen4exp`).

Direct `.safetensors` loading preserves official checkpoint dtypes verbatim with zero on-load weight PTQ (`Q6_K`,
`Q8_0`, `hc8`, or `Q2_0` synthesis has been retired from core), native `bf16` KV cache by default, zero INT8
(`q8_1`/`Q8_0`) decode activation rounding on NVFP4 and FP8 block-128 experts, and native Blackwell `sm_120`
`FP8_B128` tensor-core MoE prefill.

## Transform Classification (Direct `.safetensors` Load)

Every stage is classified under MoEngine's 3-tier rubric (`Bit-exact repack`, `Speculative-only`, or `Lossy / approximate`):

| Stage | Storage / Runtime Format | Transform Tier | Notes |
| --- | --- | --- | --- |
| Dense projections (BF16 checkpoint) | Resident BF16 as stored | `Bit-exact repack` | Zero `Q6_K`/`Q8_0` on-load quantization |
| Dense projections (FP8 block-128 / MXFP8 checkpoint) | Resident `FP8_B128` (`WeightKind::Fp8B128`) or `MXFP8` (`WeightKind::Mxfp8`) | `Bit-exact repack` | Checkpoint E4M3 codes + scales repacked verbatim; width-invariant FP32-activation decode/verify GEMV and BF16 tensor-core prefill |
| Router, GDN alpha/beta, indexer, PLE key/value, PLE conv1d | Resident BF16 / F32 norms | `Bit-exact repack` | `ple_conv1d.weight` preserved as native BF16 (no F16 narrowing) |
| Hyper-connections (`hc_*`) | Resident BF16 | `Bit-exact repack` | Zero `hc8` int8 synthesis |
| Output head & token embedding | Resident BF16 | `Bit-exact repack` | Zero `Q8_0` synthesis |
| Per-layer n-gram table (PLE) | Native checkpoint shards (`BF16`/`F16`/`F32`/`FP8`/`NVFP4`) | `Bit-exact repack` | Streamed directly from `.safetensors` shards |
| Routed experts — decode & verify (NVFP4 / FP8 block-128) | NVFP4 (`type 40`) / `FP8_B128` (`type 47`) with **FP32 activations** (`kNativeActF32`) | `Bit-exact repack` | Zero `q8_1`/`Q8_0` activation rounding on both GPU and CPU (AVX-512/AVX2/scalar); bitwise width-invariant (`T=1 == T=window`) |
| Routed experts — prefill (FP8 block-128) | Native Blackwell `sm_120` `FP8_B128` tensor-core grouped GEMM (`mma.sync.aligned.m16n8k32...e4m3`) | `Bit-exact repack` (weights) / FP8 block-128 dynamic activations | Native E4M3 weight codes + FP32 per-128 block scales directly on tensor cores (replaces BF16 dequant fallback) |
| Vision tower (`--vision dynamic`) | Native BF16 (round-to-nearest-even `f32_to_bf16`) + F32 norms | `Bit-exact repack` | Zero truncation bias when widening/repacking non-BF16 tensors |
| KV cache (`--kv-cache-dtype auto` / `bf16`) | Native **BF16** across decode, batch, and Blackwell tensor-core prefill (`mma...bf16`) | `Bit-exact repack` | Preserves full FP32 exponent range (`> 65504`); `fp16` and quantized KV (`int8`, `q4_0`, `nvfp4`, `k8v4`, `k8v5`, `--kv-hybrid`) are strictly opt-in (quantized KV registers in `o.lossy`) |
| DFlash 2 drafter (`--dflash2-dir`) | Resident BF16 (default); `--dflash2-weights nvfp4` opt-in | `Speculative-only` | Target verifies every draft token; BF16 is default |
