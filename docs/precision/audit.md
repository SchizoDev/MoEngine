# MoEngine Precision Audit

This document is the verifiable precision audit for MoEngine's default direct Hugging Face `.safetensors` serving path (`-DMOENGINE_PLUGINS=""`). Every file path, flag, allowlist entry, and verification command below maps directly to the repository.

---

## 1. 3-Tier Transform Contract

MoEngine classifies every weight, activation, KV-cache, and drafting transform into one of three explicit tiers (enforced by `tools/check_pillars.mjs`):

| Tier | Definition | Policy & Telemetry |
| --- | --- | --- |
| **Bit-exact repack** | Memory layout permutation, swizzling, scale-factor packing, or zero-copy slicing that preserves every checkpoint weight bit exactly (e.g., NVFP4/MXFP4/MXFP8/BF16 tensor-core layout repacking, GDN head-order permutation). | Permitted on default `.safetensors` serving. Zero requantization; `CommonOptions::lossy` remains empty. |
| **Speculative-only** | Approximations confined strictly to a speculative drafter (e.g., DFlash2 `score_topk` activation quantization, `--dflash2-weights nvfp4`, DSpark `--draft-experts`). Every drafted token is verified against the exact target model logits before acceptance. | Preserves the exact target output distribution. Does not degrade served KLD; may only affect acceptance rate. |
| **Lossy / approximate** | Any transform that rounds weights, activations, KV cache, or logits relative to the provider's official checkpoint baseline (e.g., opt-in quantized KV modes, runtime LoRA overlays, GGUF/EXL3/Basalt format plugins, `TransformPluginVTable` plugins). | Strictly **OFF by default**. Never silently aliased. Must register in `CommonOptions::lossy`, print `moengine::log::warn` at startup (`src/program/cli/arguments.cpp`), and emit `INFO lossy=...` over `--serve` (`src/program/cli/gpu.cpp`). |

New lossy or accuracy-trading modes belong behind the opt-in plugin C ABI (`include/moengine/plugins/transform_plugin.hpp`). Legacy opt-in quantized KV flags that remain in Core (`qwen4exp`, `muse_glimmer`, `inkling2`) are strictly off by default and enforce the same fail-fast and telemetry rules. Removed lossy routing/drafting flags (`--route-tail-skip`, `--route-prior`, `--relaxed-drafting`) are rejected as unknown arguments before model load.

---

## 2. Per-Model Default Precision Matrix

All five built-in models start with `CommonOptions::lossy` empty on default direct `.safetensors` serving:

| Model | Direct Loader Paths & Weight Handling | Decode vs. Prefill Activation Precision | Default KV Dtype & Checkpoint Rationale | Speculative Verification Rule | CPU / GPU Expert Parity |
| --- | --- | --- | --- | --- | --- |
| **`qwen4exp`** (`Qwen4-35B-A3B` / `Qwen3.8-Flash-Next`) | `src/models/qwen4exp/load/direct_checkpoint.cpp`, `direct_meta.cpp`, `direct_dense.cpp`, `direct_experts.cpp`, `direct_ple.cpp`, `direct_vision.cpp`. Preserves provider BF16/FP8/MXFP8/NVFP4 checkpoint dtypes via bit-exact repack; dead `encode_q6_k` removed. | FP32 residual & attention decode with standard IEEE math (`expf`, `exp2f`, `/`); hardware BF16/FP8/MXFP8/NVFP4 tensor-core GEMMs on batched prefill (`src/models/qwen4exp/prefill/`). | `bf16` (`auto` -> `bf16`). Opt-in `int8`, `q4_0`, `nvfp4`, `k8v4`, `k8v5`, and `--kv-hybrid` are off by default and register in `o.lossy`. | Exact target verification over MTP (`--spec`) or DFlash2 (`--dflash2-dir`); `--dflash2-weights` defaults to `bf16`. | Shared CPU/GPU expert formats (`src/kernels/cpu/`, `src/models/qwen4exp/decode/expert_dispatch.cpp`); parity verified by `dec_gdn_parity`, `mid_chain_parity`, `dec_commit_parity`, and `nvfp4_cpu_rows_test`. |
| **`nemochonk`** (`NemoChonk-Nano-95B-A7B-Preview`) | `src/models/nemochonk/load/direct_checkpoint.cpp`, `direct_meta.cpp`, `direct_experts.cpp`. Bit-exact repack of provider BF16 dense + MXFP4 routed experts; unused `prefill_q8` and `mmq` unlinked from `src/models/nemochonk/model.cmake`. | Decode routed MXFP4 experts use provider-faithful MXFP8 dynamic activations (`mxfp4_expert_w1/w2_grouped_mxfp8`); prefill uses `prefill::mxfp8` tensor cores and refuses silent `q8_1` MMQ fallback (`session_dense_moe.cpp`). Dense BF16 projections use FP32 decode / cuBLAS BF16 tensor-core prefill. | `auto` (follows checkpoint `params.json` `dsa_fp8_kv_cache`, i.e., checkpoint-native `fp8_ds_mla`, with explicit `bf16` full-precision override). Unknown dtypes fail fast. | Exact target verification for bundled MTP (`--spec 4`) and optional DFlash2 (`--dflash2-dir`, `--spec 16`). DFlash2 `score_topk` is Speculative-only. | Verified by `nemochonk_expert_parity_test`, `dsa_kernels_parity`, and `gdp_kernels_parity`. |
| **`muse_glimmer`** (`Muse-Glimmer-1.5-30B-NVFP4`) | `src/models/muse_glimmer/model.cpp`, `adapter.cpp`, `vision.cpp`. Direct `.safetensors` NVFP4 + BF16 weights with bit-exact repack; format plugins (`gguf`, `exl3`, `basalt`) only load when explicitly provided and register in `o.lossy`. | FP32 residual/attention decode with standard IEEE math; Blackwell NVFP4/BF16 tensor-core prefill (`src/dense/`). | `bf16` (`auto` -> `bf16`, matching Meta's BF16 KV baseline). Opt-in `int8`, `nvfp4`, `hybrid` register in `o.lossy`; `fp8` and `k8v5` fail fast with no silent aliasing. | Exact target verification for optional DFlash2 (`--dflash2-dir`, `--spec 16`). | Dense/NVFP4 CPU & GPU paths verified by `nvfp4_cpu_rows_test` and dense kernel parity tests. |
| **`hy4flash`** (`RadixArk/Hy4.1-flash-NVFP4`) | `src/models/hy4flash/direct_checkpoint.cpp`, `meta.cpp`, `model.cpp`, `engram.cpp`, `vision.cpp`. Bit-exact repack of provider NVFP4 experts (host-RAM `PinnedArena`) and BF16 dense/vision/Engram weights. | FP32 decode activations with Blackwell NVFP4/BF16 GEMV/GEMM (`src/models/hy4flash/kernels/hy4_kernels.cu`). | `bf16` only (`auto`/`bfloat16` -> `bf16`). Enforces checkpoint `kv_scale_policy: forbidden`; all quantized KV flags fail fast with exit code 2. | Exact target verification for bundled DFly2.1 (`--spec 8` default when present). | Verified by `hy4flash` CPU/GPU parity tests (`tests/models/hy4flash/`). |
| **`inkling2`** (`Inkling 2`) | `src/models/inkling2/direct_checkpoint.cpp`, `meta.cpp`, `model.cpp`, `vision.cpp`, `dspark.cpp`. Bit-exact repack of provider NVFP4/MXFP8/BF16 checkpoint tensors into `PinnedArena` slices. | FP32 decode with standard IEEE math; Blackwell NVFP4/MXFP8/BF16 tensor-core prefill (`src/models/inkling2/kernels/`). | `bf16` (`auto`/`bfloat16` -> `bf16`, matching official vLLM default). Opt-in `fp8`/`fp8_e4m3` (unit-scale E4M3) is off by default and registers in `o.lossy`; all other values fail fast. | Exact target verification for bundled DSpark (`mtp.safetensors`, default block size 8 when present). | Verified by `inkling2` CPU/GPU parity tests (`tests/models/inkling2/`). |

---

## 3. Allowlist & Deleted-Shortcuts Accounting

### Deleted Shortcuts & Hardened Rules (Phase 1)

- Removed blanket `* src/models/qwen4exp/` wildcard from `tools/pillar_baseline.allow` (replaced with `no-library-exit-abort src/models/qwen4exp/` only, so fast-math, inline `*.approx.ftz` PTX, and silent on-load PTQ rules actively enforce `qwen4exp`).
- Deleted dead `encode_q6_k` and `q6_k_block` from `src/models/qwen4exp/load/direct_dense.cpp` and `include/moengine/models/qwen4exp/load/direct_dense.hpp`.
- Unlinked unused `prefill_q8` and `mmq` from `src/models/nemochonk/model.cmake` and removed dead `mmq_ctx_` / `d_mmq_iota_` allocations from `src/models/nemochonk/session_init.cpp`.
- Replaced default-path `__expf`, `__fdividef`, and inline `div/ex2/rcp.approx.ftz` PTX with standard IEEE math (`expf`, `exp2f`, `/`) across `include/moengine/kernels/gdn_commit.cuh`, `src/kernels/cuda/dense_ops.cu`, `gdn_prompt.cu`, `gdn_window.cu`, and `src/models/qwen4exp/{kernels,prefill}/`, removing `gdn_commit.cuh`, `dense_ops.cu`, `gdn_prompt.cu`, and `gdn_window.cu` from `tools/fast_math.allow`.

### Remaining Entries in `tools/fast_math.allow` (4 files — zero default-path reachability)

| File | Exact Call-Path Proof of Default-Path Unreachability |
| --- | --- |
| `src/kernels/cuda/gu2.cuh` | Included only by `iq_kernels.cu` for GGML i-quant / `Q2_0` / `IQ4_XS` expert blobs (plugin-only GGUF packs; unreachable on direct `.safetensors` BF16/FP8/MXFP8/MXFP4/NVFP4). |
| `src/kernels/cuda/iq_kernels.cu` | Plugin-only GGUF i-quant / legacy `dp4a` MoE kernels; unreachable on direct `.safetensors` serving. |
| `src/kernels/cuda/native_mmvq.cu` | Plugin-only GGUF / `q8_1` `dp4a` MMVQ; unreachable on direct `.safetensors` serving. |
| `src/models/qwen4exp/prefill/moe_fused_iq.cu` | Dispatched only for GGML i-quant expert blobs in plugin packs; unreachable on direct `.safetensors` serving. |

### Remaining Entries in `tools/pillar_baseline.allow` (zero precision shortcuts)

| Rule | Target | Justification / Call-Path Proof |
| --- | --- | --- |
| `no-library-exit-abort` | `src/models/qwen4exp/` | Fatal kernel-shape/CUDA launch error guards only; fast-math, `*.approx.ftz`, and on-load PTQ are actively enforced. |
| `no-library-exit-abort` | `src/platform/process.cpp` | `std::set_terminate` crash handler (`install_crash_handler`) must terminate via `std::abort()`. |
| `no-library-exit-abort` | `src/kernels/cpu/{native_expert,exl3_cpu,exl3_avx512,exl3_avx2,x86_absent,pool}.cpp` | Fatal unsupported-ISA / thread-pool invariant unreachable abort guards. |
| `no-hardcoded-concurrency-cap-extended` | `src/dense/stage.cpp` | `PeerStage::init_session`: secondary peer-stage GPU owns its own KV cells; primary card sessions use the KV pool. |
| `no-silent-onload-ptq` | `src/safetensors/quant_pack.cpp` | `q8_0_encode` / `nvfp4_quantize` are offline pack/plugin/unit-test helpers; never called on default `.safetensors` load. |
| `no-silent-onload-ptq` | `src/safetensors/mmproj_builder.cpp` | `MmprojBuilder::add_tensor_q8_0` is called only by `tests/vision/mmproj_memory_test.cpp`; `direct_vision.cpp` emits `F32`/`BF16` only. |
| `no-kernel-device-sync` | `src/kernels/cuda/{quantize_act,elementwise,bf16_gemv,sampler}.cu` | Legacy standalone synchronous test/benchmark wrappers; never called on async decode hot paths. |

### Copy-Paste Verification Commands

```bash
node tools/check_pillars.mjs --full-tree
python3 tests/program/removed_flags_test.py bin/moengine
bash tools/check_core_symbols.sh
```

---

## 4. Honest Boundaries

- **~0 KLD parity, not cross-engine bitwise identity:** MoEngine targets ~0 KLD parity against official Hugging Face checkpoints (measured via full-vocabulary log-softmax KLD and top-1 agreement). Different GEMM tile shapes, reduction trees, and tensor-core accumulation orderings mean outputs are not guaranteed to be bitwise identical to vLLM, SGLang, or PyTorch across arbitrary batch shapes.
- **Not BF16 restoration of provider-quantized checkpoints:** Serving an official NVFP4, MXFP4, or FP8 checkpoint (such as `Muse-Glimmer-1.5-30B-NVFP4`, `RadixArk/Hy4.1-flash-NVFP4`, or `NemoChonk-Nano-95B-A7B-Preview`) faithfully executes the provider's checkpoint quantization without adding further silent requantization; it does not restore an unquantized BF16 checkpoint that was never shipped.
- **Reproducing quality measurements:** Use the shared quality suite in [`tools/quality_suite/`](../../tools/quality_suite/) (documented in [Quality suite](quality-suite.md) and [How quality is measured](quality.md)):
  - Extract a reference: `python3 tools/quality_suite/extract.py --help`
  - Score MoEngine against a stored BF16 reference: `python3 tools/quality_suite/score.py --help` (via `tools/quality_suite/moengine_score.py`)
  - Analyze / compare paired builds: `python3 tools/quality_suite/analysis.py --help`
- **Verification scope note:** Static pillar checks, CPU unit tests, `removed_flags_test.py`, `check_core_symbols.sh`, and Blackwell `sm_120` GPU kernel parity tests verify the code contracts above. End-to-end multi-billion-parameter checkpoint KLD runs require the corresponding official Hugging Face checkpoint weights on a Blackwell host and are run separately via `tools/quality_suite/`.
