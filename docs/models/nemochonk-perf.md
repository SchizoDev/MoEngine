# NemoChonk (Mistral 5 Nano) Performance & Optimization Guide

> **Historical / optimization notes.** The measurements below are historical optimization provenance; they are not open-work items. Some held-back experiments and numbers below pre-date the consolidated
> Blackwell decode path; the graph and mapped doorbell path now covers 10 context buckets from a causal ≤2,048-key
> bucket through power-of-two buckets up to 1M, with the top bucket covering the configured maximum context.

Reference for profiling, benchmarking, and optimizing `NemoChonk-Nano-95B-A7B-Preview` (`src/models/nemochonk/`) on NVIDIA Blackwell (`sm_120`).

## 1. Architecture Summary

- **40 blocks / 72 sublayers**: 32 Gated Delta Product (GDP, `num_householder=3`, 24 heads, `qk_dim=128`, `v_dim=64`, `conv_k=4`) + 8 sparse attention (DSA, 16 Q heads, 1 KV head, `head_dim=256`, `topk=2048`, 4-head 128-dim FP8 indexer).
- **28 MoE layers + 4 dense FFN layers in the 72 decoder sublayers, plus one separate MTP layer**: 512 routed MXFP4 experts/layer (`top-10`, `exp_hidden=4096`, `latent=768`, 1 shared expert), `14,848` total experts (`46.22 GiB` host arena).
- **Dense weights**: 369 matrices; BF16 is preserved unless the checkpoint explicitly supplies MXFP8 scales (sensitive projections remain BF16).

## 2. Verified Optimizations (RTX 5090 Laptop 24 GiB, 175 W enforced)

Measured via same-session ABBA (`--max-model-len 65536 --vram-reserve-mib 512 --spec 4`, greedy):

| Optimization | Key Impact | Parity |
| :--- | :--- | :--- |
| **KV/Conversation Prefix Reuse + Prefill Overlap** | Working multi-turn `cached_tokens` reuse, 8192 chunking, MoE/mixer stream overlap, removes CPU prefill miss stall | Greedy identical |
| **Long-Context DSA Kernels** | `+47.3%` 24K prefill (`1,172 → 1,726 t/s`), `+34.5%–38.1%` 8K–24K decode | `dsa_kernels_parity` PASS, 100% bit-exact greedy |
| **GDP Recurrence, Conv1d & Coalesced Embeddings** | `+4.8%` >2K decode, eliminates per-token 6 KiB embedding H2D loop | `gdp_kernels_parity` PASS (`max_abs=0.000e+00`), 100% bit-exact |

### Earlier Holdbacks (superseded)
- **Doorbell >2K alone**: Passed `dsa_dpos_parity` (including CUDA graph replay after removing a `__restrict__` shared-memory race), but regressed `over2k_3k` decode by `-15.8%` due to bucketed scalar scoring and doorbell CPU misses. Superseded by the current 10-bucket graph/doorbell path covering up to 1M and the configured maximum context.
- **Non-evicting MTP alone**: Improved 8K decode (`+9.8%`) but regressed short decode (`-6.4%`) when CPU offload replaced VRAM fetches. Needs a bounded dedicated MTP VRAM slice rather than pure CPU fallback.

## 3. Historical bottleneck notes

> These fixed-allocation notes are historical. Current sessions use elastic KV backing where VMM is available; re-measure before treating the numbers as current.

1. **Low GPU utilization during prefill**:
   - At 24 GiB VRAM, `46.22 GiB` of MXFP4 routed experts must stream over PCIe per 8K chunk (`~1.0–1.5 s/chunk` bus-bound) while routed MoE prefill still uses legacy INT8-MMA `mmq` instead of Blackwell native `sm_120` FP4 Tensor Cores.
   - Static `4 × 512K` FP8 KV allocation permanently reserves `~10.12 GiB` of VRAM even when 1 slot is active, shrinking the VRAM expert cache and forcing more experts over PCIe.
2. **Slow live decode (`24–50 t/s` at `4 × 512K` vs `71 t/s` at `64K`)**:
   - Live `4 × 512K` static KV leaves only `~24–30%` VRAM expert cache hit rate (70%+ misses hit CPU/PCIe), versus `82%+` hit rate at `64K`.
   - **Implemented fix:** **elastic KV paging** now backs KV ranges on demand and lends the `ExpertVramCache` tail as needed (`include/moengine/core/elastic_array.hpp`, `src/models/nemochonk/session.cpp`).
3. **MTP speculative decode (`~57%` acceptance, `dl ~2.0`)**:
   - `mtp_layers.0` DSA K/V/indexer caches are not populated during prompt prefill (`prefill_chunk`) and start empty/zeroed on generation, limiting cross-prompt context visibility for drafts.
   - `run_mtp_step()` performs per-step router and token D2H synchronizations across the depth-3 loop and shares `ExpertVramCache` with main decode.

## 4. External References

- **Official Mistral 5 / NemoChonk reference**: `mistral/Mistral5-NemoChonk-Preview` (hybrid GDP `P=3` Householder + DSA sparse MQA + 3-token MTP with `enorm`/`hnorm`/`eh_proj` + native MXFP4 MoE).
- **`ggml-org/llama.cpp`**: PR `#35025` (GDP recurrent replay) and PR `#35028` (NemoChonk Nano/Flash support, `ggml_gated_delta_net_ext`, `gated_delta_net.cu`, DSA Lightning Indexer, latent shortcut MoE).

## 5. Verification Gates

Before opening any NemoChonk optimization PR:
- Static checks: `tools/check_platform_boundary.sh`, `tools/check_stderr_logging.sh`, `tools/check_model_layering.sh`, `tools/check_cu_includes.sh`.
- Unit & GPU parity: `nemochonk_direct_test`, `dsa_kernels_parity`, `gdp_kernels_parity` (plus `compute-sanitizer --tool racecheck` on any new/edited CUDA kernel).
- Same-session ABBA benchmark on real code/math prompts at `<2K`, `>2K`, `8K`, and `24K+`, recording GPU power limit, dense VRAM, VRAM expert cache count, and greedy token parity.
