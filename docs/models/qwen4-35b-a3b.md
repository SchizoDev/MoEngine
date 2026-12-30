# Qwen4-35B-A3B (`qwen4exp`)

> **Built-in model:** Qwen4-35B-A3B (`qwen4exp`) is served directly from official Hugging Face `.safetensors` checkpoint
> directories with native BF16 KV cache, native BF16/FP8/NVFP4 kernels, and zero on-load weight PTQ. See
> [precision](../precision/qwen4-35b-a3b.md) for full 3-tier transform classifications.

## Checkpoint

MoEngine serves official Hugging Face `.safetensors` checkpoint directories directly without conversion:

```sh
moengine serve /path/to/Qwen4-35B-A3B-NVFP4
```

## Architecture

40 layers (30 Gated DeltaNet + 10 QSA sparse attention with an indexer), hidden size 2,048, 16 attention heads (2 KV heads
of dim 256), 4 hyper-connection streams of rank 256, a per-layer n-gram embedding (PLE) on layer 1, and 256 routed experts
per layer (top-8) plus 1 shared expert. Partial rotary (1/4 head) with interleaved M-RoPE, native context 1,048,576.

## Chat

The checkpoint specifies `tokenizer.chat_protocol = qwen4` and renders tool schemas, tool results, and reasoning effort
(`xhigh`, `high`, `low`, `off`) natively. Generation stops on `<|im_end|>` and `<|endoftext|>`. Sampling defaults come
from `generation_config.json` (temperature 1.0, top-p 0.95, top-k 20); per-request fields override them.

## Images and Video

Vision is **off by default**. Enable it in the model config with `"vision": "dynamic"` or `"vision": "dynamic-ssd"` so the
encoder borrows VRAM from the expert cache only while encoding and holds zero persistent VRAM between images. Direct engine
invocation uses bare `--vision` or `--vision-ssd`. Images accept 64 to 16,384 merged tokens. The native HTTP server does not
accept video parts.

## Context, KV Cache, and Concurrency

- **Context:** `--max-model-len` defaults to the checkpoint context length capped by single-sequence capacity (up to
  1,048,576), accepting `K`/`M`/`G` suffixes.
- **KV cache:** `--kv-cache-dtype` defaults to `auto` (**`bf16`**, native BF16 across decode, batch, and tensor-core
  prefill). `fp16` and quantized KV modes (`int8`, `q4_0`, `nvfp4`, `k8v4`, `k8v5`, `--kv-hybrid`) are strictly opt-in;
  quantized modes register in `o.lossy` and are never recommended as defaults.
- **Zero default disk writes:** `--conversation-cache-disk-mib` defaults to `0` (RAM-only).
- **Concurrency:** Up to 64 concurrent slots backed by the dynamic KV pool (`--max-num-seqs` caps active slots).

## Speculative Drafting (DFlash 2)

Load RadixArk's DFlash 2 block drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2))
alongside the checkpoint via `--dflash2-dir`:

```sh
moengine serve /path/to/Qwen4-35B-A3B-NVFP4 --dflash2-dir /path/to/Qwen4-35B-A3B-Dflash2
```

- `--dflash2-weights` defaults to **`bf16`** (faithful, zero silent drafter quantization; ~0.8 GiB VRAM). Users on tight
  VRAM may explicitly opt into `--dflash2-weights nvfp4` (`Speculative-only`; target verifies every draft token).
- Without `--dflash2-dir`, direct `.safetensors` checkpoints skip legacy `Q2_0`/`Q8_0` MTP synthesis under default zero-PTQ
  loading and serve with plain target decoding (`--spec 0` / `--spec 1`).
