# Model Formats

MoEngine serves official Hugging Face `.safetensors` checkpoint directories directly in Core — no conversion or
repackaging step is required (`-DMOENGINE_PLUGINS=""`).

## Optional format plugins (`-DMOENGINE_PLUGINS`)

Legacy and alternative quantized formats stay quarantined under `plugins/` behind the fixed-layout C ABI
([plugin architecture](architecture/plugins.md)) and are disabled by default. Enable them explicitly at configure time:

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DMOENGINE_PLUGINS="gguf;exl3"
cmake --build build -j --target moengine moengine-gguf-pack
```

All quantized plugin formats and LoRA overlays are classified under the 3-tier transform rubric as
**`Lossy / approximate`** (strictly opt-in; default Core `.safetensors` serving is unaffected).

### 1. Direct GGUF serving (`plugins/gguf/`)

Point `moengine` or `moengine serve` directly at a `.gguf` file:

```sh
bin/moengine serve /path/to/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf --max-model-len 8192
```

- Supports K-quants (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), `Q8_0`, IQ-quants (`IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`,
  `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`), and `BF16` / `F16` / `F32` tensors.
- Uses vectorized Blackwell `sm_120` decode GEMV (`T <= 8`, width-invariant) and tiled BF16 Tensor Core prefill (`T > 8`).
- Large `token_embd` slabs automatically host-map in pinned UVA RAM on 24 GiB cards so KV pool headroom is preserved.

### 2. Unsloth Dynamic 3.0 / 3.1 load-time derivation & standalone GGUF exporter (`plugins/gguf/`)

Instead of storing full multi-gigabyte GGUF duplicates alongside a BF16 `.safetensors` checkpoint, `plugins/gguf/`
supports two compact derivation modes at load time (**non-concurrent load-time derivation**, zero SSD writes during
serving) plus an offline standalone `.gguf` exporter (`bin/moengine-gguf-pack`):

- **Option A — Recipe + importance matrix (`.gguf_recipe` + `imatrix`):**
  Extracts a tiny JSON per-tensor quant recipe (~50 KB) from a reference Unsloth Dynamic 3.0/3.1 GGUF and pairs it with
  the provider's `imatrix` file (~13 MB) and your local BF16 `.safetensors` base directory. Quantizes on GPU directly
  into the VRAM weight slab during load.
- **Option B — Exact superblock scale headers (`.gguf_hdrs` sidecar):**
  For providers that do not publish an `imatrix`, extracts only the GGUF block scale/min headers (~7–8% of GGUF size,
  e.g. `1.7 GB` vs `21.8 GB` for `UD-Q5_K_XL`) and re-encodes the quantized payload on GPU at load time.

```sh
# Extract Option A recipe (~51 KB) from a reference Dynamic 3.0/3.1 GGUF
bin/moengine-gguf-pack extract-recipe \
  --gguf /path/to/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf \
  --base-dir /path/to/Muse-Glimmer-1.5-30B-BF16 \
  --imatrix /path/to/imatrix_unsloth.gguf_file \
  --out /path/to/muse-ud-q5_k_xl.gguf_recipe

# Extract Option B header sidecar (~7.8% of GGUF size; no imatrix needed)
bin/moengine-gguf-pack extract-headers \
  --gguf /path/to/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf \
  --base-dir /path/to/Muse-Glimmer-1.5-30B-BF16 \
  --out /path/to/muse-ud-q5_k_xl.gguf_hdrs

# Serve directly with zero SSD writes at load or serve time
bin/moengine serve /path/to/muse-ud-q5_k_xl.gguf_recipe --max-model-len 8192
bin/moengine serve /path/to/muse-ud-q5_k_xl.gguf_hdrs --max-model-len 8192

# Or export a standalone .gguf file compatible with both MoEngine and llama.cpp
bin/moengine-gguf-pack export \
  --recipe /path/to/muse-ud-q5_k_xl.gguf_recipe \
  --out /path/to/Muse-Glimmer-1.5-30B-exported.gguf
```

### 3. Direct ExLlamaV3 serving (`plugins/exl3/`)

Point `moengine` or `moengine serve` directly at an unmodified ExLlamaV3 `.safetensors` directory (identified by
`"quant_method": "exl3"` in `config.json`):

```sh
bin/moengine serve /path/to/Muse-Glimmer-1.5-30B-exl3-4.0bpw --max-model-len 8192
```

- Supports all integer bitrates (`1.0`–`8.0` bpw) and half-integer bitrates (`1.5`, `2.5`, `3.5` bpw), all three
  ExLlamaV3 codebooks (`3inst`, `mcg`, and Blackwell `__dp4a` `mul1`), and padded output matrices such as `lm_head`
  (`N_pad > N_out` automatic column trimming).
- Uses a 2-stage ping-pong `K_STEP=2` register-prefetched decode GEMV (`T <= 8`, width-invariant) with 1-warp Sylvester
  `H_128` pre/post transforms and tiled FP16 Tensor Core prefill (`T > 8`).

### 4. LoRA adapters (PEFT `.safetensors` & GGUF)

Dense models (`dense::Model`, including `muse_glimmer` across native NVFP4, GGUF, and EXL3) support LoRA adapters in
two modes:

- **Mode 1 — Merge-before-quant (0% decode overhead, GGUF derivation/export):**
  Pass `--lora /path/to/adapter` (and optional `--lora-scale 1.0`) to `moengine-gguf-pack extract-recipe` / `export`
  (or embed `"lora"` in a `.gguf_recipe`). The LoRA delta `s * B @ A` is merged in FP32 into the BF16 base weights on
  GPU **before** GGUF quantization — zero runtime LoRA overhead and zero SSD writes during load-time derivation.
- **Mode 2 — Runtime LoRA overlay (works on native NVFP4, GGUF, and EXL3):**
  Pass `--lora PATH` (either a PEFT directory containing `adapter_config.json` + `adapter_model.safetensors` or a
  llama.cpp LoRA `.gguf` file) and optional `--lora-scale F` (`1.0` default) to `moengine` or `moengine serve`.
  - Automatically un-permutes interleaved GGUF RoPE Q/K `lora_b` rows to NeoX layout for parity with PEFT.
  - Registers in `o.lossy` (strictly opt-in; off by default).

```sh
# Runtime PEFT or GGUF LoRA overlay on EXL3 or GGUF
bin/moengine serve /path/to/Muse-Glimmer-1.5-30B-exl3-4.0bpw \
  --lora /path/to/Amuse-Glummer-30B-v1-LoRA --lora-scale 1.0
```
