# Hy4.1-flash (`hy4flash`)

MoEngine serves [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4)
(`revision 1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9`, 211.37 GiB across 28 shards) directly from its unmodified
Hugging Face `.safetensors` checkpoint on NVIDIA Blackwell (`sm_120` / `sm_121`). No GGUF/Basalt conversion and no
on-load PTQ.

## Architecture & Spec Fidelity

- **42 layers** (`hidden_size = 3072`, `vocab_size = 120832`): 12 Sparse Compressed-Indexer MLA layers
  (`32` heads, `rope_theta = 1e7`) + 30 SWA MLA layers (`64` heads, `sliding_window = 512`, `rope_theta = 1e4`),
  41 LatentMoE layers (512 routed experts, top-16, latent width 1536, + shared expert), dense MLP on layer 0
  (`13824`), 4-stream iHC (`hc_mult = 4`) with sandwich norms, 4 Engram layers (SSD tables), config max context
  `1048576`.
- **Weights (Bit-exact repack):** ModelOpt `NVFP4` routed experts (20,992 × 3 projections, `77.84 GiB`) are repacked
  bit-exact into a pinned host RAM arena at load (~16 s from NVMe); the BF16 backbone (`13.05 GiB`) is loaded into VRAM
  unchanged. Zero requantization. Startup expert placement uses the shipped routing profile
  `data/profiles/hy4flash-42x512.prof` (from upstream Basalt, MIT) with weighted per-layer slots (early layers get
  more slots), falling back to expert-ID order. The VRAM expert cache uses a second-chance clock with lookup counts
  that halve every 256 tokens and reset at each prompt, plus a 2-lookup admission margin.
- **Engram (Bit-exact repack):** 4 native BF16 tables (`118.28 GiB`, `192 B/row`) read read-only with `O_DIRECT` +
  `io_uring`; row hashes use the exact NumPy SeedSequence/PCG64/Lemire multipliers. `--ple-io direct` (default) or
  `ram`.
- **KV cache:** native BF16 compressed MLA (`14.25 KiB/token` across the 12 Sparse layers + `33.75 MiB` SWA ring per
  slot). `kv_scale_policy: forbidden` in the checkpoint — any non-BF16 `--kv-cache-dtype` is refused fail-fast
  (no silent aliasing).
- **Zero default SSD writes:** `--conversation-cache-disk-mib 0` (default); the only SSD reads are the read-only
  Engram tables.
- **Direct `.safetensors` SigLIP2 vision (`--vision dynamic`):** the checkpoint's 441 `vit.*` tensors
  ([`vision.cpp`](../../src/models/hy4flash/vision.cpp)) are assembled at load into an in-memory `hy_v4_flash` clip
  projector (`0.97 GiB` host RAM, zero GGUF/mmproj sidecar, zero disk writes) read by the shared CPU vision encoder:
  27 layers, hidden 1152, FF 4304, 16 heads, patch 16, 2x2 spatial merge (`RMSNorm` -> 2x2 conv -> erf-GELU ->
  1x1 conv -> 3072-wide output plus one `image_newline` row per merged line), learned 128x128 position grid (row 0
  skipped) resampled bilinearly with scale `(size + 0.1) / grid`. Preprocessing matches `HYV4VLImageProcessor`:
  smart-resize factor 32 (min 4096 pixels, max 4096 merged cells / 2048 edge), stretch bicubic, mean/std 0.5, patches
  in 2x2 merge order. Images enter as `image_start` (120118) + expanded `image_pad` (120120) rows + `image_end`
  (120119) with interleaved M-RoPE (`mrope_section = [12, 10, 10]`) block positions `(t, y, x)`; the following text
  token advances by `max(rows, cols)`, and Engram masks image-pad rows in the hash lookup while keeping them in the
  history context. The checkpoint's `chat_template.jinja` image rendering (`<｜hy_image▁start:opensource｜>` +
  `<｜hy_image▁pad:opensource｜>` + `<｜hy_image▁end:opensource｜>`) is expanded by the serving dialect. Video is
  not supported by this tower path.
- **Serving dialect (`src/program/server/dialect_templates.cpp` and `jinja_engine.cpp`):** official `chat_template.jinja` verbatim, `:opensource` `<think>` and
  `<tool_calls>` parsing, `reasoning_effort` mapped to the model's strict `no_think` / `high` enum, and
  `generation_config.json` defaults (`temperature 0.9`, `top_p 1.0`, `top_k -1`). Tool-call replies are held to the
  exact `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource></tool_calls:opensource>` grammar.
- **DFly2.1 speculative decoding (`--spec 8`, on by default when the checkpoint bundles the draft):** 5 BF16 draft
  layers (`1.59 GiB` VRAM), `dfly_block_size = 8` (anchor + 7 drafts, matching SGLang's
  `speculative_num_draft_tokens`), causal MLA over the target sparse KV layers `[25, 29, 33, 37, 41]` (zero extra KV),
  `fuse012` fusion, rank-128 7-slot `logit_correction`, `confidence_head`, draft sparse width `2176`
  (`align128(2048 + 8)`). `--spec 0`/`1` disables drafting and skips loading the draft weights; `--spec 2..7` narrows
  the verify window. Verified greedy token-identical to `--spec 0` on the real checkpoint, including >2048-token
  context (sparse IndexPool + rollback path).

## Memory Budget (reference host: 24 GiB VRAM, 96 GiB RAM, NVMe)

| Tier | Contents | Size |
| --- | --- | --- |
| VRAM | BF16 backbone + runtime scratch | `13.05 GiB` backbone + ~1.5 GiB scratch |
| VRAM (elastic) | FP4 expert cache (`--expert-cache-min-gib`) or KV or dynamic prompt scratch | ~8 GiB shared |
| Pinned RAM | NVFP4 routed experts arena | `77.84 GiB` |
| Host RAM (vision, `--vision dynamic`) | in-memory `hy_v4_flash` projector + CPU encoder | `~1.0 GiB` |
| SSD (read-only) | Engram tables | `118.28 GiB` |

One slot's BF16 KV costs `14.25 KiB/token` over the 12 Sparse layers (plus `33.75 MiB` SWA rings): the ~500K-token
practical cap leaves ~7 GiB of VRAM for KV with the elastic expert cache lent to KV (`--expert-cache-min-gib` trades
decode speed for context). The full 1M tokens (14.28 GiB KV) do not fit alongside the model on a 24 GiB card.
The expert cache is mapped in 32 MiB VMM extents so KV/staging lends can unmap tail extents to the driver; shed slot
keys are restored by H2D on regrow. For larger prompt chunks the shared scratch grows dynamically up to `kMaxChunk`
(borrowing VRAM from the elastic expert cache), and shrinks back to the 512-token baseline with a cache restore
before decode; the real 2,734-token prompt runs in a single 2,731-token chunk.

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DMOENGINE_MODELS="nemochonk;muse_glimmer;hy4flash"
cmake --build build -j 6 --target moengine
```

## Serving Configuration Example

```json
{
  "version": 2,
  "server": { "host": "127.0.0.1", "port": 8080 },
  "engine": { "vision": "dynamic" },
  "models": [
    {
      "served-model-name": "hy4.1-flash-nvfp4",
      "model": "/path/to/Hy4.1-flash-NVFP4",
      "max-num-seqs": 1,
      "vision": "dynamic",
      "expert-cache-min-gib": 4.5,
      "spec": 8
    }
  ]
}
```

Hy4.1-flash cannot co-reside with another model on a 24 GiB card (it pins ~78 GiB of RAM for the expert arena). Use
the router's model swap/park behavior, or give it its own server. Manual runs need unlocked memory for the pinned
arena: `sudo prlimit --memlock=unlimited --nofile=65536 -- ...`.

## Performance Targets (reference host, RTX 5090 Laptop, 175 W, 150–175 W enforced)

The earlier 30.4 tok/s planning roof and ≥ 21.3 tok/s target are historical and superseded. The current target is **≥ 25.0 tok/s no spec**; the current nsys-verified layer-dependent roof is **~27.5 tok/s** at a 55.6% expert-cache hit rate.

Paired ABBA on the real checkpoint (`--expert-cache-min-gib 0.5`, greedy):

- **`c1` decode, no spec:** measured **24.5 → 25.5 → 26.88 tok/s** (128 tok, **+8.0%** over prior baseline) and **27.01–27.46 tok/s** (256 tok steady state, **~98% of the `nsys`-verified 27.5 tok/s layer-dependent GDDR7+DDR5 roof**); long-context (`>2048` IndexPool) decode moved **17.46 → 19.03 tok/s (+9.0%)**.
  - Changes: zero-barrier 32-thread `uint4` warp-per-head `mla_attend_single_warp512` / `mla_attend_splitk_warp512` + split-K threshold lowered `127 → 31`, vectorized `float4`/`uint2` `rms_norm_bf16w` (`1.28 → 0.52 ms/tok`), `sincos` interleaved MRoPE, parallel 4-layer Engram SSD prefetch at segment start, and a 42-layer CUDA Graph + mapped-memory doorbell path (`hy4_doorbell_*` + `_dpos` kernels, `0` racecheck hazards) auto-enabled when all routed experts fit in VRAM (`--diag-hy4-decode-graph on` to force on partial-cache offload).
  - 40 tok/s exceeds the 24 GiB host-DDR5/GDDR7 hybrid ceiling without moving substantially more routed expert bytes off DDR5, which 24 GiB of VRAM cannot hold.
- **DFly2.1 `--spec 8`:** measured **21.8 → 25.0 → 25.0–25.6 tok/s** (cache hit 29.9% → 41.0%, accepted 69–71/157), with faithful width-invariant verification (`max |Δlogp| = 0.000000` vs `--spec 0`). The multi-row PCIe fetch scratch offloads shared verify-window misses over PCIe beside the CPU pool; wider windows remain CPU-miss bound.
- **Prompt prefill:** **199.7 → 486.3 → 962.2 → 965.6 tok/s (4.84× total, 1.99× over prior baseline), TTFT 13.74 s → 5.78 s → 2.89 s** on a 2,734-token prompt (`--spec 0`, 175 W; `--spec 8`: **954.4 tok/s**, TTFT 3.02 s; 4,096 tokens: **874.1 tok/s**).
  - `mla_attend_tc_kernel` (`sm_120` BF16→FP32 Tensor Core FlashAttention with exact FP32 online softmax and learnable sinks, exploiting MLA's shared K/V latent across all 32/64 heads) cut 42-layer prompt attention from **2,570 ms → 232.3 ms (11.1×)**.
  - Zero-copy VRAM-resident prefill experts (`Hy4ExpertVramCache::peek_raw`) run resident experts directly from VRAM without staging copies, cutting prompt H2D from **63.3 GB → 52.4 GB** (`1,315 ms` @ 39.8 GB/s) while overlapping batch-0 H2D with resident FP4 compute.
  - Single-shot VRAM scratch lending + persistent pinned host scratch eliminated ~525 ms of `cudaHostAlloc`/`cudaFreeHost`/`cudaFree` retry churn.
  - Parity & safety: `hy4_mla_attend` TC vs FP64 CPU reference `max_abs = 0.00041` (64-head SWA with ring wrap) and `0.00126` (32-head Sparse with `-1` holes and 0-key row), `non_finite = 0`; `compute-sanitizer --tool racecheck`: **0 hazards / 0 errors / 0 warnings**; real checkpoint (`--diag-tier-vram 0`, 2,734-token prompt): **100% greedy match** across all 8 generated tokens, step-0 top-20 KLD = **0.000739**, and `--spec 0` vs `--spec 8` **max |Δlogp| = 0.000000**. Target revised to **≥ 900 tok/s** (measured 962 tok/s, ~83% of the ~1,160 tok/s PCIe+Tensor Core ceiling).
- **Vision (`--vision` / `--vision dynamic`):** SigLIP2 tower (27 layers, 441 `vit.*` tensors, 0.97 GiB host RAM,
  **0 GiB persistent VRAM**) runs on Blackwell via `vision::CudaEncoder` using temporary VRAM borrowed from the
  elastic expert cache (`lend_vram_for_kv` / `reclaim_vram_from_kv`, automatic CPU fallback if VRAM cannot be lent,
  or `--diag-hy4-vision-cpu` for A/B). Measured on the reference host (RTX 5090 Laptop):
  - `64×64` (6 rows, cold first call): **2,961 ms → 172 ms (17.2×)**, cosine **0.999993** vs CPU.
  - `320×256` (88 rows): **5,245 ms → 72 ms (72.8×)**, cosine **0.999980** vs CPU.
  - `640×480` (315 rows): **6,190 ms → 83 ms (74.6×)**, cosine **0.999974** vs CPU.
  Images remain cached by content hash for repeat/follow-up turns.

## Verification

- `ctest -R "hy4flash|ple_sharded|safetensors_schema|adapter_builtin"` and `build/hy4flash_direct_test`
- Synthetic 4-layer PyTorch parity harness (`T=8`, `T=24`, CPU vs VRAM expert cache, `c=1` vs `c=4` identity)
- `compute-sanitizer` racecheck/memcheck
- Live HTTP E2E: `/v1/models`, chat completions (stream + non-stream), `reasoning_effort` none/high, tool-call round
  trip, multi-turn prefix caching
- Direct vision parity (real `Hy4.1-flash-NVFP4` `vit.*`, 441 tensors) against the NeMo `HYV4FlashVisionTower`
  reference (`ref/nemo/vision.py`) with identical preprocessing: 224x224 (56 rows, 8x7 grid) cosine **0.99998** vs
  F32 reference / **0.99988** vs BF16, max relative error 0.73% / 1.57%; 320x256 (88 rows, 11x8) cosine 0.99998 /
  0.99978; 64x64 (6 rows, 3x2) cosine 0.99997 / 0.99994; `image_newline` rows bit-exact (`v.image_newline`, diff 0).
- Live vision HTTP E2E (`--vision dynamic`): solid red 64x64 -> "Red", solid blue 64x64 -> "Blue", two-image
  ordering -> "second", cached-prefix follow-up after an image turn -> "Blue", streamed image reply, and greedy
  `--spec 0` vs `--spec 8` identical 60-token image-prompt output (fresh and cached prefix) under equal expert
  placement (`--diag-tier-vram 0`).
- `hy4flash_vision_test` (CPU): synthetic direct `.safetensors` `vit.*` -> in-memory `hy_v4_flash` projector opens
  from `FileRange::of_memory`, maps patch/position (row 0 skipped)/BF16 block/projection tensors, checks smart-resize
  geometry, and encodes a 64x64 picture with newline rows equal to the projector newline.
- `hy4flash_kernels_parity`: includes the `T >= 256` warp prompt-attention kernel against an FP64 CPU reference for
  both SWA sliding-window and sparse top-k selections (max err < 1e-4), plus the scatter kernel, DFly kernels,
  RMSNorm, MLA sinks and compressed indexer.
- `shipped_profiles_test`: validates the shipped `hy4flash-42x512.prof` ranks every expert once per layer.
