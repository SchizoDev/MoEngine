# Blackwell Performance Targets & Roofline Guide (Pillar 7)

MoEngine does not accept "it compiles and passes parity" at poor speeds. Before implementing or changing any model path, loader, or CUDA/CPU hot-path kernel, compute a hardware roofline estimate, set a numeric target, and iterate until measured speed hits the target or a profile proves the hardware limit.

## Reference Hardware

- **GPU:** NVIDIA RTX 5090 Laptop (`sm_120`, 24 GiB GDDR7, 150–175 W enforced power limit — measured at 175 W, ~500–550 GB/s practical decode memory bandwidth)
- **Host:** 24 CPU threads, 96 GiB DDR5-5600 RAM, PCIe H2D transfer for cold MoE experts

Adjust the bandwidth and VRAM numbers proportionally when benchmarking on other Blackwell (`sm_120` / `sm_121`) hosts, and always record `nvidia-smi --query-gpu=name,enforced.power.limit,memory.total`.

## Roofline Formulas (Compute Before Coding)

1. **VRAM-resident decode ceiling (`c1`):**
   $$\text{tok/s}_{\text{roof}} \approx \frac{\text{BW}_{\text{vram}}}{\text{active\_weight\_bytes\_per\_tok} + \text{kv\_read\_bytes\_per\_tok}}$$
2. **Hybrid VRAM + RAM MoE decode ceiling:**
   $$\text{ms/tok}_{\text{roof}} \approx \max(\text{gpu\_dense\_and\_resident\_ms},\; \text{cpu\_miss\_experts\_ms} + \text{pcie\_dma\_ms})$$
3. **Efficiency bar:**
   - **Single-stream decode (`c1`):** Target **≥ 70%** of the realistic roofline (accounting for speculative decode multiplier when enabled).
   - **Concurrent swarm (`c8–c24`):** Target **≥ 65%** scaling efficiency across active slots (or the model's table target below) with no serialization collapse.
   - **Prefill:** Use native Blackwell Tensor Core paths (`NVFP4` / `MXFP4` / `MXFP8` / `BF16` MMA); never leave scalar fallback loops on hot prefill paths.

## Per-Model Speed Targets (reference host, Faithful ~0 KLD Defaults)

| Model Family | Status / Priority | Checkpoint / Quant | `c1` Decode Target | Concurrent Swarm Target | Prefill Target | Key Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `nemochonk` | **Active Priority (Demo)** | `NemoChonk-Nano-95B-A7B-Preview` (6.7B active MXFP4/MXFP8, FP8 KV, `--spec 4`) | **≥ 90–110 tok/s** | **≥ 250–300 tok/s** (`c8–c12` @ 100K+) · **≥ 450–500+ tok/s** (`c16` engine cap / `c24` queued burst) | **≥ 1,500–3,000 tok/s** | Single engine caps at 16 slots (`--max-num-seqs 16`); watch `SerialPolicy` collapse, MXFP8 Tensor Core MMVQ, AVX2/VNNI CPU misses, CUDA graph hits |
| `muse_glimmer` | **Active Priority (Demo)** | `Muse-Glimmer-1.5-30B-NVFP4` (30B dense NVFP4, ~16–18 GiB, BF16 KV) | **≥ 25–35 tok/s** (no spec; higher w/ DFlash2) | **≥ 80–150+ tok/s** (`c4–c8`) | **≥ 2,000+ tok/s** | Pool only global layers (keep SWA-2048 fixed); use Tensor Core prompt attention |
| `qwen4exp` | **Backseat (Implemented / Unoptimized)** | `Qwen4-35B-A3B` (~3B active NVFP4/FP8) | *Deferred* (roofline ~110–150+ tok/s) | *Deferred* | *Deferred* | Implemented & kept compiling; do not spend optimization cycles here while `nemochonk` and `muse_glimmer` are the active demo focus |
| `hy4flash` | **Active Priority (Demo)** | `RadixArk/Hy4.1-flash-NVFP4` (42 layers: 12 Sparse MLA + 30 SWA MLA, 41 LatentMoE, 4 SSD Engram; 13.05 GiB BF16 backbone in VRAM + 77.84 GiB NVFP4 experts in RAM + 118.28 GiB SSD Engram) | **≥ 25.0 tok/s** (no spec; current measured **26.88–27.46 tok/s** `c1` @ 128–256 tok, **~98% of the current nsys-verified 27.5 tok/s layer-dependent GDDR7+DDR5 roof**; **25.0–25.6 tok/s** with DFly2.1 `--spec 8`) | *1-slot focus* (24 GiB VRAM + ~80 GiB pinned RAM, cannot co-reside) | **≥ 900 tok/s** prompt read (≥2,048-token prompt; measured **965.6 tok/s**, ~83% of the ~1,160 tok/s PCIe+Tensor Core ceiling — see Hy4.1-flash prefill roofline below) | Native BF16 KV only (`kv_scale_policy: forbidden`; 14.25 KiB/tok sparse + 33.75 MiB/slot SWA rings); `sm_120` BF16→FP32 Tensor Core FlashAttention prefill + zero-copy VRAM expert hits + single-shot scratch lend; zero-barrier warp512 `uint4` MLA decode + split-K @ `pos ≥ 31`, vectorized `float4` RMSNorm, parallel 4-layer Engram prefetch, CUDA Graph + mapped doorbell auto-gated for all-resident GPUs; 1-slot max-context deploy caps ~500K tokens with the elastic expert cache lent to KV |
| `inkling2` | **Active Priority (Demo)** | `thinkingmachines/Inkling-2-Mini` (24 physical → 48-visit looped MoE; 16.75 GiB trunk+experts + 0.59 GiB DSpark VRAM; `inkling2v` dynamic 0.00 GiB idle VRAM; BF16 KV default) | **≥ 90–100 tok/s** no-spec (**93.8–95.1 tok/s** measured, **+45%** vs initial 64.7); **≥ 105–210 tok/s** w/ DSpark `--spec 8` (**211.3 tok/s** struct @ `7.50 tok/win`, **105–138.5 tok/s** live HTTP conv/code/gsm8k/json; `W=8` verify reads ~14.8 GB/win → ~22–24 ms GDDR7 floor) | **≥ 250–450+ tok/s** (`c4–c16`; measured steady-state **252.3 tok/s** `c8` / **287.1 tok/s** `c16` no-spec, **147.9 tok/s** `c4` w/ `--spec 8`, `0` experts in RAM, all slots bit-identical) | **≥ 4,500–6,000 tok/s** (`2K–16K`; measured **4,816 tok/s** `2K`, **5,221 tok/s** `8K`, **4,123 tok/s** `41K`) | All 3,072 routed experts fit in 24 GiB VRAM (0 CPU misses); dual `ElasticExpertCache` sheds 32 MiB extents to RAM as context approaches 1M; direct-`.safetensors` DSpark (`mtp.safetensors`, CUDA-graphed draft + calibrated softmax confidence, bit-identical greedy) + direct-`.safetensors` `inkling2v` (`--vision`, `0.00 GiB` idle VRAM, RGBA checkerboard + 40px `-1` pad); default BF16 KV (`fp8` opt-in lossy) |
| *New model* | Standard | Official `.safetensors` | **≥ 70% of computed roofline** | **≥ 65% scaling efficiency** | **Native Tensor Core** | Write roofline math in the issue/PR before writing code |

## Hy4.1-flash (`hy4flash`) `c1` Roofline — reference host, No Spec

### Historical planning estimate (superseded)

The figures in this subsection are the earlier planning estimate, retained for history. They are not the current release target. The current target and measured placement are in the per-model table and the current measurement below.

Historical planning inputs from the real `RadixArk/Hy4.1-flash-NVFP4` checkpoint (28 shards, 42 layers):

- **GPU-side dense/resident reads:** `13.08 GB/token` — `lm_head` 0.74 GB, 12 Sparse MLA layers 1.70 GB, 30 SWA MLA layers 8.22 GB, compressed indexer 0.06 GB, 41 MoE layers' router + latent/shared projections 2.06 GB, layer-0 dense MLP 0.25 GB, 4-stream iHC + norms 0.03 GB.
- **CPU-side routed NVFP4 expert reads:** `41 layers × 16 experts × 3.981 MB = 2.61 GB/token` from DDR5 at 79.5 GB/s.
- **GPU:** `13.08 GB / 525 GB/s = 24.9 ms/tok` (40.1 tok/s ceiling). **CPU:** `2.61 GB / 79.5 GB/s = 32.9 ms/tok` (30.4 tok/s ceiling, the bottleneck).
- **Historical overlapped roof:** `max(24.9, 32.9) = 32.9 ms/tok` → **30.4 tok/s**; serialized worst case `24.9 + 32.9 = 57.8 ms/tok` → **17.3 tok/s**. Historical target (≥ 70%) **≥ 21.3 tok/s**; historical measured no-spec `c1` decode **21.7–25.4 tok/s** (71–84% of that planning roof).
- The short-context roofline omits KV reads: at long context add up to `12 × 2048 × 1152 B = 28.3 MB/tok` sparse + `30 × 512 × 1152 B = 17.7 MB/tok` SWA. The earlier "97% of a 26.1 tok/s roofline" figure was also a planning estimate and is superseded by the measured investigation below.
- **Historical placement/policy result (reference host, 175 W, paired A1→B→A2, `--expert-cache-min-gib 0.5`):** routing-profile prewarm + weighted layer placement + decaying usage counts (half-life 256 tokens, prompt reset) + admission margin + elastic cache mapping (32 MiB extents, shed-slot restore) + bounded multi-row PCIe fetch moved `c=1` no-spec decode from **24.5 → 25.5 tok/s** (+4.2%, cache hit 49.6% → 53.3%); `--spec 8` DFly2.1 moved **21.8 → 25.0 tok/s** (+14.7%, cache hit 29.9% → 41.0%) and is now within 2% of no-spec.

### Current reference measurement (175 W)

The current release target is **≥ 25.0 tok/s no spec** at the reference placement. The 30.4 tok/s planning roof and ≥ 21.3 tok/s historical target above are superseded by the nsys-verified layer-dependent roof below.

- **Measured decode kernel + graph/doorbell investigation (reference host, 175 W, paired A1→B→A2):**
  - `nsys` per-kernel profiling of `c1` decode proved the true layer-dependent hybrid ceiling on 24 GiB VRAM (55.6% cache hit rate): non-overlapped GPU dense/attention (`18.7 ms/tok`, with `bf16_f32_mmvf_kernel` already at **864 GB/s** GDDR7 peak) + CPU DDR5 misses (`~291` experts × `3.90 MiB` = `1.135 GB` @ ~64 GB/s = `17.7 ms/tok`, overlapping `5.5 ms/tok` of GPU `shared_experts` + FP4 hits) = **`36.4 ms/tok` (~27.5 tok/s)**.
  - Replacing 256-thread barrier-heavy `mla_attend_single` / `mla_attend_splitk` with 32-thread zero-barrier `uint4` warp-per-head kernels, lowering the split-K threshold `127 → 31`, vectorizing `rms_norm_bf16w` (`float4`/`uint2`, **1.28 → 0.52 ms/tok, 2.5×**), using `sincos` in interleaved MRoPE, and issuing all 4 Engram SSD reads in parallel moved `c1` decode to **26.88 tok/s** (128 tok, vs 24.25/25.52 baseline, **+8.0%**), **27.01–27.46 tok/s** (256 tok steady state, **~98% of the layer-dependent roof**), **19.03 tok/s** at long context `>2048` IndexPool (vs 17.46, **+9.0%**), and **965.6 tok/s** on 2,734-token prefill.
  - A full 42-layer CUDA Graph + mapped-memory doorbell path (`hy4_doorbell_plan_and_ring`, `hy4_doorbell_combine_hits_f32`, `hy4_doorbell_wait_add_f32`, and `_dpos` attention/indexer kernels) was also implemented and verified (`0` racecheck hazards, `max |Δlogp| = 0.000000` vs eager). Because eager launch gaps on Linux CUDA 13.2 are only `1.45 ms/tok` while GPU doorbell spin-waiting during `12 ms/tok` of CPU DDR5 misses trails eager on 24 GiB offload (`25.72` vs `27.46 tok/s`), the decode graph auto-enables when all routed experts fit in VRAM (`0` CPU misses / `0` spin-wait on 96+ GiB GPUs) or via `--diag-hy4-decode-graph on`. 40 tok/s still exceeds the 24 GiB hybrid GDDR7+DDR5 ceiling without moving substantially more routed experts into VRAM.

## Hy4.1-flash (`hy4flash`) Prompt Read Roofline — reference host

A 2,734-token prompt routed to ~63.3 GB of unique NVFP4 expert blobs across the 41 LatentMoE layers on this
checkpoint (512 experts/layer ceiling: 77.84 GiB = 83.58 GB if every expert is active). Measured hardware limits:

- **Pure pinned H2D:** **52.5 GB/s** (1 GiB copies, RTX 5090 Laptop PCIe Gen5 x16 at 175 W; `cudaHostRegister` memory; 3.98 MB blobs 51.8 GB/s). A full one-pass all-active expert stream
  (83.58 GB) therefore takes **≥ 1.59 s** with zero compute.
- **In-engine single-chunk prompt (2,734 tokens, `--spec 0`, `--expert-cache-min-gib 0.5`, 175 W):**
  - `mla_attend_tc_kernel` (`sm_120` BF16→FP32 Tensor Core FlashAttention, FP32 online softmax + exact sinks, zero FP16 clamping): **232.3 ms** GPU time across all 42 layers (**11.1×** faster than the 2.57 s scalar warp kernel; FP64 ref `max_abs = 0.00041` SWA / `0.00126` Sparse, `non_finite = 0`, `compute-sanitizer --tool racecheck`: 0 hazards).
  - Zero-copy VRAM-resident prefill experts (`Hy4ExpertVramCache::peek_raw`) cut prompt expert H2D from **63.3 GB → 52.4 GB** (`1,315 ms` @ 39.8 GB/s, overlapped with FP4 Tensor Core compute).
  - Single-shot VRAM scratch lend + persistent pinned host scratch eliminated ~525 ms of `cudaHostAlloc`/`cudaFreeHost`/`cudaFree` retry churn.
  - Paired A1→B→A2 vs baseline (`485.8 / 486.9 tok/s`, TTFT `5.78 s`): **962.2 tok/s** (`--spec 0`, TTFT **2.90 s**, **1.98×** over previous baseline, **4.82×** over initial baseline), **954.4 tok/s** (`--spec 8`, TTFT **3.02 s**), and **874.1 tok/s** on 4,096 tokens (2 chunks).
- **Ceiling with Blackwell Tensor Core attention:** ~1.32 s expert H2D + ~1.04 s non-MoE dense/attention kernels ≈ **2.35 s** → **~1,160 tok/s** on 2,734 tokens (measured **962 tok/s = ~83% of ceiling**; target **≥ 900 tok/s**). Reaching 2,000 tok/s on 2,734 tokens remains below the measured one-pass all-active PCIe H2D floor (≥ 1.59 s) plus dense/attention compute (~1.04 s).

## Mandatory Profile-Before-Giving-Up Loop

If measured speed is below target (or regresses decode/swarm throughput):

1. **Break down `ms/tok` by phase:** dense GEMV/GEMM, routed MoE (VRAM vs. CPU misses), PCIe DMA, attention/KV, CUDA graph capture/replay, and host syncs.
2. **Check the top lazy-speed traps first:**
   - Scalar unpack + FMA loops instead of `mma` Tensor Cores or AVX2/VNNI.
   - `cudaDeviceSynchronize()` or synchronous `cudaMemcpy()` inside per-layer/per-token loops.
   - Serialized `for (int t = 0; t < T; ++t)` GEMV loops on batched/speculative rows.
   - CUDA graph capture failures silently falling back to eager every step, or `SerialPolicy` collapsing batches to 1 slot.
   - Static KV over-allocation starving `ExpertVramCache` and triggering a PCIe cliff.
3. **Fix the #1 `ms/tok` offender and re-run paired ABBA.** Do not open a PR claiming "done" below target unless an `nsys` / timing breakdown proves the remaining gap is a hard hardware limit (and document the exact bottleneck in the PR).

## Opt-In `basalt_speed` Transform Plugin Targets (`Lossy / approximate`)

When explicitly enabled via `--transform basalt_speed` (never on by default; paired ABBA + KLD delta reported in `effect_summary`):

- **NemoChonk Nano 95B-A7B (RTX 5090 Laptop 24 GiB @ 150–175 W, hybrid GDDR7 + DDR5-5600 offload):**
  - `c1` decode (`--spec 3..4` + `route_prior` / `relaxed_drafting`): **≥ 90–110 tok/s** (cutting DDR5 CPU expert misses)
  - `c8–c12` concurrent swarm: **≥ 250–300 tok/s**
  - `c16` concurrent short: **≥ 450–500+ tok/s**
- **Muse Glimmer 1.5 30B NVFP4 (`T > 16` compute-bound W4A4 prefill override):** target ~1.5× 16K prefill speedup vs faithful BF16 activation path.
