# NemoChonk

Mistral 5 Nano Preview (`NemoChonk-Nano-95B-A7B`) and its wider sibling (`NemoChonk-Flash-422B-A24B`) are served
directly from official Hugging Face `.safetensors` checkpoints: `moengine serve DIR` reads `params.json`, `tekken.json` (Tekken
v15), and the checkpoint shards directly. One card, experts in system RAM, with optional Pixtral vision.

## Architecture

The checkpoint has 72 decoder sublayers in 40 blocks with wide residual (`num_residuals = 3`), plus a separate MTP layer:

- 32 GDP linear-attention layers: rank-3 Householder delta rule, conv1d kernel 4, Mamba2 output gate.
- 8 DSA sparse MQA layers: 16 Q heads, 1 KV head, head dim 256, NoPE, FP8 indexer selecting top-2048 keys.
- 28 Shortcut Latent MoE layers: 512 routed MXFP4 experts per layer, top-10, latent 3072 to 768, clamped ReLU², plus one
  shared expert, and 4 dense FFN layers.
- One separate MTP layer with its own MoE and DSA attention (29 routed-expert layers including MTP, 14,848 experts).

Routed experts keep their native MXFP4 storage: the loader repacks the checkpoint's nibble and E8M0 scale layout into
GGML `block_mxfp4` blobs in a page-locked host arena. Dense, attention, GDP and shared weights are loaded without heuristic
quantization: BF16 is preserved, and MXFP8 is used only when the checkpoint provides companion scales. Token embeddings stay
BF16 in pinned host RAM. The DSA K/V and indexer K caches, main and MTP, are FP8 E4M3.

## Serving

- **Context:** `--max-model-len` defaults to the checkpoint context length capped by single-sequence capacity, up to
  1,048,576. It accepts binary `K`/`M`/`G` suffixes; `auto` and `-1` are refused. Each slot has elastic DSA/indexer KV ranges
  sized for that context; physical backing grows as the conversation uses them, with whole-array allocation as the fallback
  when virtual memory management is unavailable.
- **KV cache:** `--kv-cache-dtype` defaults to `auto` (FP8 `fp8_ds_mla`, checkpoint-driven); `bf16` (`bfloat16`) overrides
  both main and MTP DSA K/V caches to BF16 while indexer keys remain governed by checkpoint metadata
  (`dsa_fp8_indexer` / `mtp_fp8_indexer`).
- **Slots:** up to 16 (`--max-num-seqs`). The default KV pool holds 16 slots without DFlash2 and 4 with DFlash2 attached;
  slots share the forward scratch, MMQ context, CPU expert pool, PCIe stream ring and doorbell.
- **Drafting:** defaults to `--spec 4` with MTP (anchor plus up to 3 drafts). Attaching DFlash2 with `--dflash2-dir`
  makes `--spec 16` the default unless `--spec` is given explicitly. `--spec 0` or `--spec 1` turns drafting off.
- **Chat and tools:** `src/program/server/dialect_templates.cpp` renders `[SYSTEM_PROMPT]`, `[INST]`, `[THINK]`, `[TOOL_CALLS]` and
  `[TOOL_RESULTS]` turns and parses `[TOOL_CALLS]` tool calls. Reasoning effort accepts `low`, `high` and `max`; the API maps
  `none`/`minimal` to `low`, `medium`/`high` to `high`, and `xhigh`/`max` to `max`.
- **Vision:** for `moengine serve`, set `"vision": "dynamic"` or `"vision": "dynamic-ssd"` in the model config (default off) on a checkpoint whose
  `params.json` carries a `vision_encoder` block: the Pixtral image encoder and `vision_language_adapter` weights are staged
  directly from the checkpoint shards into page-locked RAM and run in-engine. Direct engine invocation uses the bare
  `--vision` and `--vision-ssd` switches; they do not take `dynamic` or `dynamic-ssd` values. A text-only checkpoint refuses vision.

## Memory

The VRAM expert cache is sized from the VRAM left after the dense weights, every slot's FP8 KV caches and the shared
scratch. Both numbers below were measured with `--max-num-seqs 4 --spec 4` on a 24 GiB card at a 150 W power limit:

| `--max-model-len` | per-slot KV and MTP caches | expert cache | decode hit rate |
| --- | --- | --- | --- |
| 8,192 | ~0.04 GiB | 16.42 GiB (5,276 of 14,848 experts) | 81 to 92% |
| 524,288 | ~2.8 GiB | 5.32 GiB (1,709 of 14,848 experts) | 53 to 64% |

The 524,288 setting reserves about 11.1 GiB of KV and indexer caches across four slots before any request runs, which
is why the expert cache shrinks. Decode streams missed experts over PCIe when they are not in the VRAM cache.

## Performance

Measured on the 24 GiB card at 150 W:

- **Prefill:** 1.4k to 1.8k tok/s on 4k to 5k token prompts, falling to about 0.9k tok/s at 44k tokens. Up to a
  16K-token prefill chunk (bounded by VRAM) touches most of the 512 experts in every MoE layer (46.2 GiB arena), far
  beyond what the VRAM cache holds, so most of each chunk streams from host RAM through the 32-slot PCIe ring while a
  capped share runs on the CPU pool. Past 2,048 tokens the DSA indexer also scores every prior position and runs its
  top-k selection per token, and that cost grows with context length.
- **Decode:** 40 to 65 tok/s on interactive prompts, depending on the expert cache hit rate and context length. The CUDA
  graph and mapped doorbell path uses 10 context buckets: a causal bucket up to 2,048 keys, then power-of-two buckets
  from 4K through 1M (`kDecodeCtxBuckets = 10`). The top bucket covers the configured maximum context. MTP draft steps also
  run their own indexer selection over the same buckets. Bursts of 109 to 115 tok/s occur inside the graph path with short
  context and high draft acceptance.
- **Metrics:** the server's `pcie=` figure reads 0.0% because this model reports no offloaded expert lookups.

## Known limitations

- **KV backing and memory pressure:** elastic backing grows with the conversation where VMM is available; without VMM, the
  whole array is allocated at once. Large contexts can therefore reduce the VRAM expert cache and decode hit rate.
- **Prefill throughput** is bounded by re-reading the expert arena each chunk and by the scalar DSA indexer scoring and
  32-pass top-k selection.
