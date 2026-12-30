# Inkling 2 Mini (`inkling2`)

> *Authored by Gemini (Antigravity).*

MoEngine serves Thinking Machines Lab's official Hugging Face `.safetensors` checkpoint (`thinkingmachines/Inkling-2-Mini`) directly — zero container conversion, zero on-load PTQ, and verbatim BF16 dense/KV defaults targeting **~0 KLD**.

## Architecture

- **Looped MoE decoder (24 physical layers → 48 logical visits):**
  - Prelude: layers `0..5` (1 pass)
  - Looped core: layers `6..17` × `3` passes (`gate_rank = 64`, low-rank tanh-gated message blending between passes; even local layers on passes 1 & 2 blend Q, K, and V streams independently)
  - Coda: layers `18..23` (1 pass)
  - 8 full-context global attention visits (physical layers `{5, 11×3, 17×3, 23}`) and 40 sliding-window local attention visits (`sliding_window = 1024`)
- **Attention:** 24 query heads, 8 KV heads (`head_dim = 128`), no RoPE in the text backbone; relative position bias (`d_rel = 16`, `rel_extent = 1024`, L2-clipped at `8.0`), Q/K L2 clipping (`22.627416997969522`), unweighted V RMSNorm, per-head output gate (`sigmoid`) and per-head attention sink (`sigmoid(lse - sink)`), causal depthwise short conv (`W = 4`, static `1/sqrt(5)` on local layers and post-sublayers, dynamic `1/sqrt(9)` on full layers), and log length scaling (`n_floor = 8192`, `alpha = 0.1`).
- **Block Attention Residuals (AttnRes):** `6` layers per block, BF16 block stack, FP32 softmax mixing (`eps = 1e-6`, `normalize_values = true`, queries pre-scaled by `hidden_size^(-0.5)`).
- **Routed MoE (`128` experts, top-8, `route_scale = 8.0`, SiTU activation `gate_softcap = 4.0`, `up_softcap = 25.0`):**
  - Layers `0..19`: **NVFP4** (bit-exact repack from `w13_weight` / `w13_weight_scale` / `amax / denom`, even/odd `w13` row de-interleaving)
  - Layers `20..23`: **MXFP8** (bit-exact repack to type-46 blocks)
- **Context length:** Trained up to `1,048,576` tokens (`--max-model-len 1048576`).
- **Chat dialect (`MessageBlock`):** Native `<|message_user|>` / `<|message_model|>` / `<|content_thinking|>` / `<|content_text|>` / `<|content_invoke_tool_json|>` / `<|end_message|>` / `<|content_model_end_sampling|>` rendering and 1-byte-safe streaming parser, with `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or numeric `[0.0, 0.99]`).
- **DSpark speculative drafter (`mtp.safetensors`, default `--spec 8`):** Direct-`.safetensors` 3-layer block-attention drafter (`block_size = 8` -> anchor + 7 drafts) with 4 target hidden taps (`[5, 23, 41, 48]`), rank-256 `MarkovHead` (`hidden_out` folded into `lm_head` in FP64), CUDA-graphed drafting, cuBLAS BF16 Tensor Core GEMMs, and exact calibrated top-1 softmax confidence (`--spec 0` disables).
- **Vision tower (`inkling2v`, `--vision` / `"vision": "dynamic"`):** Direct-`.safetensors` 23-layer PE-Lang ViT (`model.visual.*`, `patch = 20`, `2×2` merge = 40px cells, `posemb_grid = 32` bilinear `align_corners=False`, 2D interleaved RoPE `theta = 10000`, LayerScale, erf-GELU, 2-layer projector bypassing `embed_norm`). Preprocesses RGBA images onto an exact `8×8` `(204, 153)` checkerboard with `-1` BF16 cell padding. Weights stage in host RAM (`~607.0 MiB`) and upload to GPU only during `encode_image()`, releasing completely on `images_done()` (**`0.00 GiB` idle VRAM**).

## Faithful Defaults & KV Cache

- **Default KV cache dtype:** `bf16` (`auto` resolves to `bf16`, matching official vLLM `bfloat16`).
- **Opt-in lossy KV:** `--kv-cache-dtype fp8` (`fp8_e4m3`, unit-scale) is strictly opt-in and registered in `o.lossy` (`INFO lossy=`). Unsupported dtypes fail fast with zero silent aliasing.
- **Zero default SSD writes:** `--conversation-cache-disk-mib` defaults to `0` (OFF).

## Memory Footprint (24 GiB Blackwell GPU)

| Component | Precision / Transform | Size | Placement |
| --- | --- | --- | --- |
| Dense trunk + norms + AttnRes + `lm_head` | BF16 / FP32 (verbatim) | ~2.15 GiB | GPU VRAM |
| Token embedding table (`200,058 × 2,304`) | BF16 (verbatim) | ~0.86 GiB | Mapped pinned host RAM |
| Routed experts L0–19 (2,560 experts) | NVFP4 (Bit-exact repack) | ~10.68 GiB | GPU VRAM (`ElasticExpertCache`) |
| Routed experts L20–23 (512 experts) | MXFP8 (Bit-exact repack) | ~3.92 GiB | GPU VRAM (`ElasticExpertCache`) |
| DSpark drafter (`mtp.safetensors`, `--spec 8`) | BF16 / FP32 (direct) | ~0.59 GiB VRAM + 97.7 MiB RAM | GPU VRAM + mapped pinned RAM (`markov_w1`) |
| Vision tower (`inkling2v`, `--vision`) | BF16 (direct, dynamic) | **0.00 GiB idle VRAM** (`607.0 MiB` host RAM) | Uploaded on demand during `ENC`, released on `images_done()` |
| **Total resident GPU weights** | — | **~17.34 GiB** (`~16.75 GiB` with `--spec 0`) | **All 3,072 experts fit in 24 GiB VRAM** |

When context grows toward `1,048,576`, the dual `core::ElasticExpertCache` sheds 32 MiB expert extents to pinned host RAM on demand so pooled BF16 KV pages can grow without static KV over-allocation.

## Verified Performance (RTX 5090 Laptop 24 GiB, `sm_120`, 175 W, BF16 KV)

| Workload | Initial Baseline | Optimized (PR 1) | Pillar 7 Target | Notes |
| --- | --- | --- | --- | --- |
| `c=1` decode (`conv.ids`, 200 tok) | `64.7 tok/s` | **`93.76 tok/s`** (`95.1 tok/s` live HTTP) | `≥ 90–100 tok/s` | **+44.9%**; 48-visit CUDA graph + fused QKV + 128-bit BF16 warp GEMV |
| `c=4` batch (`batch_identity.py`, 128 tok/slot) | `117.5 tok/s` | **`184.4 tok/s`** end-to-end | — | All 4 slots `BATCH IDENTICAL`, `0` experts in RAM |
| `c=8` batch (`batch_identity.py`, 128 tok/slot) | — | **`252.3 tok/s`** steady-state (`223.0` incl. 8 prefills) | `≥ 250–450+ tok/s` | All 8 slots `BATCH IDENTICAL`, `0` experts in RAM |
| `c=16` batch (`batch_identity.py`, 128 tok/slot) | OOM | **`287.1 tok/s`** steady-state (`244.1` incl. 16 prefills) | `≥ 250–450+ tok/s` | All 16 slots `BATCH IDENTICAL`, `0` experts in RAM |
| `2K` prefill (`2,047` tokens) | `3,270 tok/s` | **`4,794–4,816 tok/s`** | `≥ 4,500–6,000 tok/s` | **+47.3%**; `kSubChunk=2048` + register-`P` TC FlashAttention |
| `8K` prefill (`8,191` tokens) | `3,046 tok/s` | **`5,148–5,221 tok/s`** | `≥ 4,500–6,000 tok/s` | **+71.4%** |
| `41K` needle (`40,850` tokens live HTTP) | — | **`4,122.6 tok/s`** prefill, `64.2 tok/s` decode | — | Exact needle retrieved, `0` `.bcs` SSD files |
| `c=1` DSpark structured JSON (`--spec 8`, CLI) | `93.8 tok/s` (`--spec 0`) | **`211.3 tok/s`** (`7.50 tok/window`, `92.9%` accept) | Hardware BW floor (~22–24 ms/win @ 14.8 GB/win) | **Bit-identical greedy** vs `--spec 0`; `42/42` draft tokens bit-identical to vLLM `dspark.py` |
| `c=1` DSpark live HTTP (`--spec 8`, BF16 KV) | `95.1 tok/s` (`--spec 0`) | **`105.1–138.5 tok/s`** (`conv 105.1`, `code 103.6`, `gsm8k 120.2`, `json 138.5`) | — | Calibrated softmax top-1 confidence + CUDA-graphed `draft_begin` |
| `c=4` DSpark batch (`--spec 8`, `batch_identity.py`) | — | **`147.9 tok/s`** (`80 tok/slot`) | — | All 4 slots `BATCH IDENTICAL`, `0` experts in RAM |
| `inkling2v` vision encode (`290×90` RGBA PNG) | — | **`150.2 ms`** (`8×3 = 24` tokens, **`0.00 GiB` idle VRAM**) | — | Exact `"MoEngine"` OCR; `0.999494` cosine sim vs PyTorch `Inkling2VisionEncoder` |

## Example Serving Configuration

```json
{
  "served-model-name": "inkling-2-mini",
  "model": "/var/moengine/models/Inkling-2-Mini",
  "kv-cache-dtype": "bf16",
  "max-model-len": 1048576,
  "spec": 8,
  "vision": "dynamic",
  "gpu-memory-utilization": 0.98
}
```
