# Muse Glimmer 1.5 30B NVFP4 (`muse_glimmer`)

MoEngine serves Meta's official ModelOpt NVFP4 checkpoint (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) and its official DFlash 2 drafter (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`) directly from unmodified Hugging Face `.safetensors` directories on NVIDIA Blackwell (`sm_120` / `sm_121`).

## Architecture & Spec Fidelity

- **Dense hybrid attention:** 52 layers (`hidden_size = 6656`, `intermediate_size = 19968`, `vocab_size = 202048`), mixing sliding-window RoPE attention (`sliding_window = 2048`) and global NoPE attention.
- **Weights (Bit-exact repack):** ModelOpt `NVFP4` / `W4A16_NVFP4` (group size 16) weights, `embed_tokens`, and `lm_head` are repacked bit-for-bit into `nvfp4_planes` with zero on-load PTQ.
- **KV cache default:** `--kv-cache-dtype bf16` (`kv_cache_quant_algo: null` in `hf_quant_config.json`), dynamically pooled via `kv_pool` with sliding-window ring sizing (`window + chunk`). Zero SSD writes by default (`--conversation-cache-disk-mib 0`).
- **Speculative decoding (Speculative-only):** Pass `--dflash2-dir` pointing to
  `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`. When that drafter is attached and `--spec` is not explicitly set,
  the default is `--spec 16` (5-layer `DFlash2DraftModel`, `W4A16_NVFP4` weights, BF16 KV). Exact target verification
  preserves the target distribution (bit-exact greedy parity vs `--spec 0`). Without `--dflash2-dir`, leaving `--spec`
  unset uses 0; the only accepted explicit values are `--spec 0` or `--spec 1`.
- **Vision:** for `moengine serve`, set `"vision": "dynamic"` or `"vision": "dynamic-ssd"` in the model config
  (~1.61 GiB host RAM staged, RGBA alpha composited over white). Direct engine invocation uses the bare `--vision` and
  `--vision-ssd` switches.
- **Serving dialect:** Native `reasoning_effort` (`enable_thinking=False` maps to low effort) and `<atem:function_calls>` tool-call parsing in `src/program/server/dialect_templates.cpp`.

## Build

Include `muse_glimmer` in `MOENGINE_MODELS`:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DMOENGINE_MODELS="qwen4exp;nemochonk;muse_glimmer"
cmake --build build -j 6 --target moengine
```

## Serving Configuration Example

```json
{
  "version": 2,
  "server": { "host": "127.0.0.1", "port": 8080 },
  "models": [
    {
      "served-model-name": "muse-glimmer-1.5-30b-nvfp4",
      "model": "/path/to/Muse-Glimmer-1.5-30B-NVFP4",
      "dflash2-dir": "/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant",
      "gpu": "0",
      "max-model-len": 32768,
      "max-num-seqs": 4,
      "kv-cache-dtype": "bf16",
      "spec": 16,
      "vision": "dynamic"
    }
  ]
}
```

## Optional Format Plugins (GGUF, Unsloth Dynamic 3.0/3.1, EXL3) & LoRA Adapters

When built with `-DMOENGINE_PLUGINS="gguf;exl3"`, `muse_glimmer` also serves GGUF checkpoints, Unsloth Dynamic 3.0/3.1
load-time derived recipes (`.gguf_recipe` / `.gguf_hdrs`), ExLlamaV3 `.safetensors` directories, and PEFT/GGUF LoRA
adapters (`--lora`, `--lora-scale`). All plugin quantizations and LoRA overlays are opt-in **`Lossy / approximate`**
modes; default NVFP4 `.safetensors` serving is unchanged. See [model formats](../model-file.md) for full CLI usage.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DMOENGINE_PLUGINS="gguf;exl3"
cmake --build build -j --target moengine moengine-gguf-pack
```

### Verified Blackwell Results (reference host: RTX 5090 Laptop 24 GiB `sm_120`, CUDA 13.2)

| Checkpoint / Mode | `c1` Decode | Cold 1023-tok Prefill | Paired KLD / Top-1 |
|---|---:|---:|---|
| EXL3 `Muse-Glimmer-1.5-30B-exl3-4.0bpw` (`15.52 GiB` weights, `4.36 GiB` KV) | **36.10 tok/s** *(38.4 tok/s HTTP)* | **1,339 tok/s** | `0.003549` vs GGUF `UD-Q5_K_XL` (`4/4` top-1) |
| EXL3 + PEFT / GGUF `Amuse-Glummer-30B-v1-LoRA` (`r=64`, 364 adapters) | **30.87 / 30.83 tok/s** | — | `0.000217` PEFT vs GGUF (`4/4` top-1) |
| GGUF `UD-Q5_K_XL.gguf` direct | **25.87 tok/s** | **1,360 tok/s** | **`0.000665`** vs `llama-server` (`4/4` top-1) |
| GGUF Derived Option A (`51 KB` `.gguf_recipe` + `13 MB` imatrix, 0 SSD writes) | **25.87 tok/s** | — | `0.004155` vs official 21.8 GB GGUF (`4/4` top-1) |
| GGUF Derived Option B (`1.7 GB` `.gguf_hdrs` sidecar, 0 SSD writes) | **25.87 tok/s** | — | `0.005664` vs official GGUF (`3/4` top-1) |
| Standalone exported `.gguf` (`moengine-gguf-pack`) | **25.87 tok/s** | — | `0.000616` MoEngine vs `llama-server` (`4/4` top-1) |
| GGUF + PEFT / GGUF `Amuse-Glummer-30B-v1-LoRA` runtime overlay | **21.43 / 21.40 tok/s** | — | **`0.000266` / `0.000647`** vs `llama-server --lora` (`4/4` top-1) |
| GGUF + Mode 1 merge-before-quant LoRA (`0%` decode overhead) | **24.53 tok/s** | — | `0.004893` vs `llama-server --lora` (`4/4` top-1) |
