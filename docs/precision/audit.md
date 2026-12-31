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
| **`qwen4exp`** (`Qwen4-35B-A3B` / `Qwen3.8-Flash-Next`) | `src/models/qwen4exp/load/direct_checkpoint.cpp`, `direct_meta.cpp`, `direct_dense.cpp`, `direct_experts.cpp`, `direct_ple.cpp`, `direct_vision.cpp`. Preserves provider BF16/FP8/MXFP8/NVFP4 checkpoint dtypes via bit-exact repack; dead `DirectForm::Q8_0`/`Q6_K`, `encode_q6_k`, and `q8_0_encode` deleted (`libmodel_qwen4exp.a` gated by `check_core_symbols.sh`). | FP32 residual & attention decode with standard IEEE math (`expf`, `exp2f`, `/`); hardware BF16/FP8/MXFP8/NVFP4 tensor-core GEMMs on batched prefill (`src/models/qwen4exp/prefill/`). | `bf16` (`auto` -> `bf16`, matching `hf_quant_config.json` `kv_cache_quant_algo: null` & SGLang default, with `fp8_e4m3` QSA indexer). Opt-in QAT-trained `nvfp4` (uniform E2M1 + per-16 E4M3 on all 10 QSA layers, vLLM recommended) is distinguished from non-native PTQ (`int8`, `q4_0`, `k8v4`, `k8v5`) and MoEngine heuristic `--kv-hybrid` (no silent `q4_0` -> `nvfp4` alias); all non-BF16 modes register in `o.lossy`. | Exact target verification over MTP (`--spec`) or DFlash2 (`--dflash2-dir`); `--dflash2-weights` defaults to `bf16`. | Shared CPU/GPU expert formats (`kernels_cpu_native` pure-native FP32 AVX2/AVX-512 + GPU `SplitF32<46>`, `src/models/qwen4exp/decode/expert_dispatch.cpp`); parity verified by `native_expert_parity --gemma4` (0 racecheck hazards), `dec_gdn_parity`, `mid_chain_parity`, `dec_commit_parity`, and `nvfp4_cpu_rows_test`. |
| **`nemochonk`** (`NemoChonk-Nano-95B-A7B-Preview`) | `src/models/nemochonk/load/direct_checkpoint.cpp`, `direct_meta.cpp`, `direct_experts.cpp`. Bit-exact repack of provider BF16 dense + MXFP4 routed experts (`dim % 128 == 0` enforced); zero `q8_1`/`dp4a`/`mmq` symbols (`libmodel_nemochonk.a` gated by `check_core_symbols.sh`). | Decode routed MXFP4 experts use provider-faithful MXFP8 dynamic activations (`mxfp4_expert_w1/w2_grouped_mxfp8`); prefill uses `prefill::mxfp8` tensor cores and refuses legacy fallback (`session_dense_moe.cpp`). Dense BF16 projections use FP32 decode / cuBLAS BF16 tensor-core prefill. | `auto` (follows checkpoint `params.json` `dsa_fp8_kv_cache`, i.e., checkpoint-native `fp8_ds_mla`, with explicit `bf16` full-precision override). Unknown dtypes fail fast. | Exact target verification for bundled MTP (`--spec 4`) and optional DFlash2 (`--dflash2-dir`, `--spec 16`, MXFP8 `score_topk`). MTP `mtp_screen_head` (`mx_screen_top1_bf16`/`mx_screen_top1`) runs directly on FP32 activations (Speculative-only, zero `q8_1`). | Verified by `nemochonk_expert_parity_test`, `mx_screen_bf16_parity`, `dsa_kernels_parity`, and `gdp_kernels_parity`. |
| **`muse_glimmer`** (`Muse-Glimmer-1.5-30B-NVFP4`) | `src/models/muse_glimmer/model.cpp`, `adapter.cpp`, `vision.cpp`. Direct `.safetensors` NVFP4 + BF16 weights with bit-exact repack (`W4A16_NVFP4` for attention projections, embeddings & `lm_head`; `NVFP4` W4A4 for MLP only per `qat_quantization_spec.json`); format plugins (`gguf`, `exl3`, `basalt`) only load when explicitly provided and register in `o.lossy`. | FP32 residual/attention decode with standard IEEE math; W4A16 BF16-activation attention/`lm_head` and W4A4 NVFP4 MLP tensor-core prefill (`src/dense/`). | `bf16` (`auto` -> `bf16`, matching `hf_quant_config.json` `kv_cache_quant_algo: null` & vLLM/SGLang serving default). Opt-in card-trained `hybrid` (13 Global NoPE = unit-scale `1x16` NVFP4, 39 Local SWA-2048 = BF16) is distinguished from non-native PTQ (`int8`, uniform `nvfp4`); all register in `o.lossy`; `fp8` and `k8v5` fail fast. | Exact target verification for optional DFlash2 (`--dflash2-dir`, `--spec 16`). | Dense/NVFP4 CPU & GPU paths verified by `nvfp4_cpu_rows_test` and dense kernel parity tests. |
| **`hy4flash`** (`RadixArk/Hy4.1-flash-NVFP4`) | `src/models/hy4flash/direct_checkpoint.cpp`, `meta.cpp`, `model.cpp`, `engram.cpp`, `vision.cpp`. Bit-exact repack of provider NVFP4 experts (host-RAM `PinnedArena`) and BF16 dense/vision/Engram weights. | FP32 decode activations with Blackwell NVFP4/BF16 GEMV/GEMM (`src/models/hy4flash/kernels/hy4_kernels.cu`). | `bf16` only (`auto`/`bfloat16` -> `bf16`). Enforces checkpoint `kv_scale_policy: forbidden`; all quantized KV flags fail fast with exit code 2. | Exact target verification for bundled DFly2.1 (`--spec 8` default when present). | Verified by `hy4flash` CPU/GPU parity tests (`tests/models/hy4flash/`). |
| **`inkling2`** (`Inkling 2`) | `src/models/inkling2/direct_checkpoint.cpp`, `meta.cpp`, `model.cpp`, `vision.cpp`, `dspark.cpp`. Bit-exact repack of provider NVFP4/MXFP8/BF16 checkpoint tensors into `PinnedArena` slices; zero `q8_1`/`dp4a`/`mmq` symbols (`libmodel_inkling2.a` gated by `check_core_symbols.sh`). | FP32 decode with standard IEEE math; native width-invariant MXFP8 x MXFP8 grouped decode on L20-23 (`mxfp8_expert_grouped`) matching `hf_quant_config.json`; Blackwell NVFP4/MXFP8/BF16 tensor-core prefill (`src/models/inkling2/kernels/`). | `bf16` (`auto`/`bfloat16` -> `bf16`, matching official vLLM default). Opt-in `fp8`/`fp8_e4m3` (unit-scale E4M3) is off by default and registers in `o.lossy`; all other values fail fast. | Exact target verification for bundled DSpark (`mtp.safetensors`, default block size 8 when present). | Verified by `inkling2_kernels_parity` (incl. `mxfp8_expert_grouped` FP64 + T=1..16 bit-identity), `inkling2_direct_test`, `inkling2_dspark_parity`, `inkling2_vision_parity`. |

---

## 3. Allowlist & Deleted-Shortcuts Accounting

### Deleted Shortcuts & Hardened Rules (Phases 1–4)

- Removed blanket `* src/models/qwen4exp/` wildcard from `tools/pillar_baseline.allow` so fast-math, inline `*.approx.ftz` PTX, and silent on-load PTQ rules actively enforce `qwen4exp`.
- Deleted dead `DirectForm::Q8_0`/`Q6_K`, `encode_q6_k`, `q6_k_block`, `quantize_bf16_q8_0`, `quantize_bf16_q4_0`, `q8_0_encode`, and `nvfp4_quantize` across `core/loader`, `qwen4exp/load/direct_dense`, and `safetensors/quant_pack`, reducing `no-silent-onload-ptq` in `tools/pillar_baseline.allow` to **zero entries**.
- Ported `nemochonk` `mx_screen` to native FP32 activations (4.54× faster, 0 racecheck hazards), implemented native width-invariant MXFP8×MXFP8 grouped decode for `inkling2` L20–23, unlinked `mmq` from `dense_core` and `nemochonk`, migrated `core/peer_experts` to `native_expert_grouped.hpp` + FP32 activations (including native FP32 MXFP8 CPU AVX2/AVX-512 & GPU `SplitF32<46>` kernels), and split `kernels_cpu_native` from `kernels_cpu_ggml` so **18 Core archives** (including `libkernels_cpu_native.a` and `libmodel_qwen4exp.a`) pass `tools/check_core_symbols.sh` with zero legacy `q8_1`/`dp4a`/`mmq`/`ggml_quants`/`exl3` symbols.
- Replaced all remaining `__expf`, `__fdividef`, and inline `div/ex2/rcp.approx.ftz` PTX with standard IEEE math (`expf`, `exp2f`, `/`) across `include/moengine/kernels/gdn_commit.cuh`, `src/kernels/cuda/{dense_ops,gdn_prompt,gdn_window,iq_kernels,native_mmvq}.cu`, `src/kernels/cuda/gu2.cuh`, and `src/models/qwen4exp/{kernels,prefill}/`, reducing `tools/fast_math.allow` to **zero entries**.

### Remaining Entries in `tools/fast_math.allow` (0 files)

`tools/fast_math.allow` is **empty**: every CUDA kernel in the tree passes `no-unconditional-fast-math-extended` with standard IEEE math.

### Remaining Entries in `tools/pillar_baseline.allow` (0 `no-silent-onload-ptq` entries)

| Rule | Target | Justification / Tracked Status |
| --- | --- | --- |
| `no-library-exit-abort` | `src/models/qwen4exp/` | Fatal kernel-shape/CUDA launch error guards only; fast-math, `*.approx.ftz`, and silent on-load PTQ are actively enforced. |
| `no-library-exit-abort` | `src/platform/process.cpp` | `std::set_terminate` crash handler (`install_crash_handler`) must terminate via `std::abort()`. |
| `no-library-exit-abort` | `src/kernels/cpu/{exl3_cpu,exl3_avx512,exl3_avx2,x86_absent,pool}.cpp` | Fatal unsupported-ISA / thread-pool invariant unreachable abort guards (`native_expert.cpp`, `expert_layout.cpp`, and `legacy_cpu_hooks.cpp` throw `std::runtime_error`). |
| `no-kernel-device-sync` | `src/kernels/cuda/{quantize_act,elementwise,bf16_gemv,sampler}.cu` | Legacy standalone null-stream synchronous test/benchmark wrappers; never called with `stream == nullptr` on async decode hot paths (`src/models/qwen4exp/kernels/` removed from allowlist after auditing and annotating init/teardown/null-stream guards). |
| `no-legacy-qquant-in-models` | `src/models/qwen4exp/`, `include/moengine/models/qwen4exp/` | Pre-existing legacy `q8_1`/`dp4a`/`mmq` plugin-gated helpers in `qwen4exp` (all Core builds link `libmodel_qwen4exp.a` with **0 forbidden symbols** verified by `tools/check_core_symbols.sh`); all other models, `dense_core`, `spec_dflash2`, `tiers`, `expert_tier`, and `kernels_cpu_native` are 100% clean. |

### Copy-Paste Verification Commands

```bash
node tools/check_pillars.mjs --full-tree
python3 tests/program/removed_flags_test.py bin/moengine
bash tools/check_core_symbols.sh build
```

---

## 4. Blackwell `sm_120` End-to-End Parity, Concurrency & Roofline Verification

Measured on a single-GPU Blackwell host (**RTX 5090 Laptop GPU `sm_120`**, 24 GiB VRAM, 175 W power cap, PCIe Gen 5 ×16, 24 CPU cores, 93 GiB RAM) using the pure-Core build (`-DMOENGINE_PLUGINS=""`, 18/18 Core archives clean in `tools/check_core_symbols.sh`) against official upstream `vllm-ref` (`v0.1.dev1+g16916ca8d`, `enforce_eager=True`, teacher-forced top-20 prompt logprobs).

### Per-Model Upstream Faithfulness & Speculative Verification

| Model | MoEngine Config | Upstream `vllm-ref` Baseline | Positions | Top-1 Agree | Mean KLD | Median (p50) KLD | Spec Decode Greedy Parity (`T=1` vs `T=W`) | Measured Speed |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`Muse-Glimmer-1.5-30B-NVFP4`** | Core `bf16` KV (default) | Official `Muse-Glimmer-1.5-30B-BF16` (`cpu_offload_gb=48`) | 153 | 146/153 (95.42%) | 0.024391 | 0.016973 | DFlash2 `--spec 16`: **64/64 exact** (2/2 prompts) | 40.0 tok/s (`s0`) -> **73.7–151.1 tok/s** (`s16`, up to 3.80×) |
| **`Muse-Glimmer-1.5-30B-NVFP4`** | Core `hybrid` KV (opt-in `o.lossy`) | Official `Muse-Glimmer-1.5-30B-BF16` | 153 | 145/153 (94.77%) | 0.027097 | 0.016649 | Fail-fast `fp8` & `k8v5`: exit 2 | 40.0 tok/s (`s0`) |
| **`Inkling-2-Mini`** | Core `bf16` KV (default, native L20–23 MXFP8 grouped decode) | Official `Inkling-2-Mini` (`quantization=inkling2`, `cpu_offload_gb=4`) | 83 | 81/83 (97.59%) | 0.008920 | 0.003099 | DSpark `--spec 8`: **64/64 exact** (2/2 prompts); fail-fast `int8`: exit 2 | **87.1 tok/s** e2e (**93.5 tok/s** decode) |
| **`radixark-qwen4-35b-a3b-nvfp4`** | Core `bf16` KV (default) | Official `radixark-qwen4-35b-a3b-nvfp4` (`moe_backend=cutlass`, `cpu_offload_gb=14`) | 81 | 71/81 (87.65%) | 0.071061 | 0.014446 | DFlash2 `--spec 16`: **64/64 exact** (2/2 prompts); `q4_0` anti-alias verified (`kv=q4_0`, not `nvfp4`) | 83.9 tok/s (**102.5 tok/s** decode) -> **111.8 tok/s** (`s16`) |
| **`radixark-qwen4-35b-a3b-nvfp4`** | Core `nvfp4` KV (opt-in QAT `o.lossy`) | Official `radixark-qwen4-35b-a3b-nvfp4` (`moe_backend=cutlass`) | 81 | 73/81 (90.12%) | 0.056476 | 0.016835 | `INFO lossy=--kv-cache-dtype nvfp4` emitted | — |
| **`NemoChonk-Nano-95B-A7B-Preview`** | Core `fp8_ds_mla` KV (checkpoint default) | Official `NemoChonk-Nano-95B-A7B-Preview` (`moe_backend=humming`, `cpu_offload_gb=42`) | 79 | 75/79 (94.94%) | 0.006281 | 0.002842 | MTP `--spec 3` (`--diag-tier-vram 0`): **64/64 exact** (2/2 prompts); greedy math 64/64 bit-exact vs `vllm-ref`; fail-fast `q4_0`: exit 2 | 65.4 tok/s (`s0`) -> **74.0 tok/s** e2e (**90.6 tok/s** decode, 11× vs `vllm-ref` CPU offload) |
| **`NemoChonk-Nano-95B-A7B-Preview`** | Core `bf16` KV override | Official `NemoChonk-Nano-95B-A7B-Preview` (`moe_backend=humming`) | 79 | 76/79 (96.20%) | 0.006500 | 0.003039 | — | — |
| **`Hy4.1-flash-NVFP4`** | Core `bf16` KV (enforced `kv_scale_policy: forbidden`) | *Not run in `vllm-ref`* (212 GiB checkpoint exceeds 93 GiB host RAM for CPU offload) | — | — | — | — | DFly2.1 `--spec 8` (`--diag-tier-vram 0`): **64/64 exact** (2/2 prompts); fail-fast `int8`/`nvfp4`/`fp8`: exit 2 | **16.3–17.9 tok/s** streaming 212 GiB on 24 GiB VRAM + 93 GiB RAM (coherent greedy & `temp=0.9, top_p=1.0`) |

### Concurrency (`moengine serve` HTTP) & `nsys` Decode-Loop Profile

- **Multi-slot HTTP concurrency (`Muse-Glimmer-1.5-30B-NVFP4`, `bf16` KV, 8 distinct prompts, `max_tokens=64`, `temp=0`):**
  - `N = 1`: **38.5 tok/s** solo baseline.
  - `N = 4`: **135.2 agg tok/s** (33.8 tok/s/slot, 3.51× scaling) | **4/4 exact match vs solo** (zero cross-slot contamination) | GPU **133.0 W avg / 135.5 W peak / 100% util**.
  - `N = 8`: **214.5 agg tok/s** (26.8 tok/s/slot, **5.57× scaling**) | **8/8 exact match vs solo** (zero cross-slot contamination) | GPU **127.4 W avg / 136.9 W peak (175 W cap) / 100% util**.
- **`nsys` steady-state decode profile (`Muse-Glimmer-1.5-30B-NVFP4`, `bf16` KV):**
  - Strictly inside the inference kernel window (`7.585s .. 8.079s`, warmup + steady-state decode): **`cudaDeviceSynchronize = 0 calls (0.000 ms)`**, zero synchronous `cudaMemcpy`, and CUDA Graph replay (`cudaGraphLaunch` × 16 = 0.859 ms total, **53.7 µs/tok** host launch overhead).
- **Compute-sanitizer (`--tool racecheck`) on new/modified CUDA kernels:**
  - `mx_screen_bf16_parity`, `inkling2_kernels_parity`, `nvfp4_planes_test`, and `native_expert_parity --gemma4`: **0 racecheck hazards (0 errors, 0 warnings)** across all suites.

---

## 5. Honest Boundaries

- **~0 KLD parity, not cross-engine bitwise identity:** MoEngine targets ~0 KLD parity against official Hugging Face checkpoints (measured via full-vocabulary log-softmax KLD and top-1 agreement). Different GEMM tile shapes, reduction trees, and tensor-core accumulation orderings mean outputs are not guaranteed to be bitwise identical to vLLM, SGLang, or PyTorch across arbitrary batch shapes.
- **Not BF16 restoration of provider-quantized checkpoints:** Serving an official NVFP4, MXFP4, or FP8 checkpoint (such as `Muse-Glimmer-1.5-30B-NVFP4`, `RadixArk/Hy4.1-flash-NVFP4`, or `NemoChonk-Nano-95B-A7B-Preview`) faithfully executes the provider's checkpoint quantization without adding further silent requantization; it does not restore an unquantized BF16 checkpoint that was never shipped.
- **Reproducing quality measurements:** Use the shared quality suite in [`tools/quality_suite/`](../../tools/quality_suite/) (documented in [Quality suite](quality-suite.md) and [How quality is measured](quality.md)):
  - Extract a reference: `python3 tools/quality_suite/extract.py --help`
  - Score MoEngine against a stored BF16 reference: `python3 tools/quality_suite/score.py --help` (via `tools/quality_suite/moengine_score.py`)
  - Analyze / compare paired builds: `python3 tools/quality_suite/analysis.py --help`
- **Verification scope note:** Static pillar checks, CPU unit tests, `removed_flags_test.py`, `check_core_symbols.sh`, and Blackwell `sm_120` GPU kernel parity tests verify the code contracts above. End-to-end multi-billion-parameter checkpoint KLD runs require the corresponding official Hugging Face checkpoint weights on a Blackwell host and are run separately via `tools/quality_suite/`.
