# Muse Glimmer 1.5 NVFP4 checkpoint audit (issue #39)

Audit date: 2026-12-19. Sources: public Hugging Face API/model metadata and range-read
safetensors headers only. No full weights were downloaded for this audit, and no
cloud plan file was consulted. The implementation plan/constants below were audited
strictly against the published checkpoint files.

## Official repositories and pinned revisions

All three repositories are public and ungated.

- Target: `meta-models/Muse-Glimmer-1.5-30B-NVFP4`
  - Revision: `10be8b0abc62ea899ac715f7d9ad29517b203604`
  - Files: `.gitattributes`, `LICENSE`, `README.md`, `USAGE_POLICY.md`,
    `chat_template.jinja`, `config.json`, `generation_config.json`,
    `hf_quant_config.json`, `model-00001-of-00005.safetensors` (4,453,729,620 B),
    `model-00002-of-00005.safetensors` (4,486,716,256 B),
    `model-00003-of-00005.safetensors` (4,486,716,240 B),
    `model-00004-of-00005.safetensors` (2,243,357,852 B),
    `model-00005-of-00005.safetensors` (1,730,909,928 B),
    `model.safetensors.index.json`, `processor_config.json`,
    `qat_quantization_spec.json`, `tokenizer.json` (28,129,897 B),
    `tokenizer_config.json`.
  - Total safetensors bytes: 17,401,429,896 (matches index `total_size`).
  - Size by region: language text 14,913,848,564 B (embedding 756,467,716 B;
    attention 2,492,007,440 B; MLP 11,662,591,200 B; norms 2,782,208 B),
    `lm_head` 756,467,716 B, vision 1,730,770,120 B.
- Official DFlash2 assistant: `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`
  - Revision: `29586efd3008f8df8f0c6fd573ec283e3cd85e43`
  - Files: `.gitattributes`, `LICENSE`, `README.md`, `USAGE_POLICY.md`,
    `config.json`, `hf_quant_config.json`, `model.safetensors` (1,870,223,840 B),
    `model.safetensors.index.json`.
  - No tokenizer/processor files; the assistant reuses the target's.
- BF16 reference base: `meta-models/Muse-Glimmer-1.5-30B`
  - Revision: `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`
  - Model card calls it the full-precision reference weights; its
    `GETTING_STARTED.md` is the source of the official reference commands.

## Target config (`config.json`)

Outer fields: `architectures=["MuseGlimmerForConditionalGeneration"]`,
`model_type="muse_glimmer"`, `dtype="bfloat16"`,
`transformers_version="5.15.0.dev0"`, `image_token_id=200092`,
`video_token_id=200091`, `out_hidden_size=6144`, `projector_hidden_size=4096`,
`projector_hidden_act="gelu"`.

Text tower (`text_config`, `model_type="muse_glimmer_text"`):

- 52 layers, hidden size 6656, intermediate size 19968, vocab 202048,
  max positions 1048576.
- Attention: 32 query heads, 2 KV heads, head_dim 128; `attention_bias=false`,
  `attention_dropout=0.0`; per-layer `self_attn.gate_proj` gated attention;
  `qk_scale_factor=3.87`; `final_logit_softcapping=20.0`;
  `output_multiplier=0.19611613513818404` (1/sqrt(26));
  `tie_word_embeddings=false`; `use_cache=true`.
- Layer pattern: 39 `sliding_attention` layers with `sliding_window=2048`,
  repeating `[Local, Local, Local, Global]`; 13 `full_attention` layers at
  indices 3, 7, 11, ..., 51.
- RoPE: `rope_parameters={"rope_theta":500000.0,"rope_type":"default"}`.
  `layer_rope_theta` is 500000.0 on local layers and 0 on all 13 global layers
  (global layers are NoPE); per-layer values take precedence.
- Norms: `rms_norm_eps=1e-5`, `post_norm_eps=1e-8`; tensors per layer:
  `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`,
  `post_feedforward_layernorm`, plus final `model.language_model.norm` (BF16).
  Conversion applies `weight + 1` to the four per-layer layernorms; the final
  norm uses the stored weight without an offset.
- `hidden_activation="silu"`, `initializer_range=0.02`.
- Tokens: `bos_token_id=200000`, `eos_token_id=200001`, `pad_token_id=200018`;
  `generation_config.json` has `eos_token_id=[200001, 200008]`,
  `do_sample=true`, `temperature=1.0`, `top_p=0.95`, `top_k=64`.
- No `q_norm`/`k_norm` tensors exist in the target checkpoint. The reference
  conversion synthesizes per-head scaleless RMSNorm weights absorbing
  `qk_scale_factor` on Q and identity on K.

Vision tower (`vision_config`): `model_type="muse_glimmer_vision"`, 50 layers,
hidden 1536, intermediate 8960, 16 heads, patch_size 14, patch_temporal 2,
merge_size 2, video_compression_ratio 4, max_position_embeddings 1024,
pos_emb_height/width 32, RoPE theta 10000 default, `use_ij_pos_encoding=true`,
hidden_act gelu, layer_norm_eps 1e-5, layer pattern 3 window + 1 full ending in
full at index 49. Processor: image patch 14, merge_size 2, temporal_patch_size 2,
max_image_tokens 4096, mean/std [0.5,0.5,0.5], video fps 2.0, num_frames 600,
max_video_frame_tokens 256.

## Quantization contract

`hf_quant_config.json` (and `config.json.quantization_config`): producer
`modelopt` 0.39.0, `quant_algo="MIXED_PRECISION"`, `kv_cache_quant_algo=null`,
718 `quantized_layers` entries.

- Excluded/unquantized BF16: vision patch embedding, vision adapter `fc1`/`fc2`,
  `model.vision_projection`, all RMSNorm weights, vision biases/norms/patch/pos
  embeddings.
- Text assignments:
  - 156 `NVFP4` group 16 entries: all 52 x 3 language MLP projections
    (`mlp.gate_proj/up_proj/down_proj`), W4A4 with activated-scale metadata
    (`input_scale`).
  - 312 `W4A16_NVFP4` group 16 entries: 52 x 5 attention projections
    (`q/k/v/gate/o_proj`), `model.language_model.embed_tokens` and `lm_head`,
    plus 50 vision `mlp.fc1`.
  - 250 `MXFP8` group 32 entries: 50 x 5 vision projections (`attn.q/k/v/proj`,
    `mlp.fc2`).
- Tensor storage:
  - NVFP4 / W4A16_NVFP4: packed U8 `weight` with input dimension halved;
    F8_E4M3 `weight_scale` with input/16 columns; F32 `weight_scale_2` (scalar
    `[]` for MLP lines and vision fc1, shape `[1]` for embed/lm_head/attention);
    MLP lines also have scalar F32 `input_scale`.
  - MXFP8: F8_E4M3 `weight` [out,in], U8 `weight_scale_inv` [out,in/32], no
    `input_scale`.
- QAT spec (`qat_quantization_spec.json`): schema
  `muse_glimmer_1_5_qat_spec_v1`; fp4_e2m1 blocks of 16 with fp8_e4m3fn block
  scales; per-tensor F32 serving scale `weight_scale_2 = amax/2688.0`; block
  scale clamped [2^-9, 448]; RTNE. Attention and lm_head activations are BF16;
  MLP activations are NVFP4 with dynamic per-token global scale
  (`2688/clamp(row_amax,min=1e-12)`). Vision fc1 W4A16, vision attention and
  fc2 MXFP8.
- KV contract: default `kv_cache_quant_algo=null` (BF16 KV). Optional NVFP4 KV
  applies only to the 13 global layers (block 16, head_dim axis, unit global
  scale 1.0, post QK-norm K / post V-proj V); the 39 local sliding-window
  layers stay BF16. This is the runtime hybrid KV option audited for #40/#41.

## Assistant config and quantization

`config.json`: `architectures=["DFlash2DraftModel"]`, `model_type="qwen3"`,
5 layers, hidden 6656, intermediate 19968, 32 Q / 8 KV heads, head_dim 128,
`is_causal=false`, `use_cache=false`, `tie_word_embeddings=false`,
`attention_bias=false`, `hidden_act="silu"`, `sliding_window=2048`,
`use_sliding_window=true`, `max_window_layers=5`, all 5 layer_types
`sliding_attention`, RoPE theta 500000, `rms_norm_eps=1e-5`, vocab 202048,
max positions 1048576, bos 200000, eos [200001, 200008], pad 200018.

`dflash_config`: `block_size=16`, `mask_token_id=201818`,
`target_layer_ids=[1, 13, 25, 37, 49]`, `conv_kernel_size=2`,
`conv_group_size=16`, `selector_rank=256`, `selector_top_k=16`.

Quantization: ModelOpt `MIXED_PRECISION` / W4A16_NVFP4 group 16 on attention
and MLP linears; BF16 codebooks/selector/conv modules/norms; no activation or
KV quantization (`kv_cache_quant_algo=null`). Tensor inventory: 153 tensors.

- Per-layer: `self_attn.{q,k,v,o}_proj` + `q_norm`/`k_norm` [128],
  `mlp.{gate,up,down}_proj`,
  `attention_conv.{base_kernel,kernel_projection}`,
  `mlp_conv.{base_kernel,kernel_projection}`, layer norms.
- Global: `fc` (packed U8 [6656,16640]), `hidden_norm`, `norm`,
  `candidate_selector.hidden_projection` [256,6656],
  `candidate_selector.predecessor_codebook` and `successor_codebook`
  [202048,256] BF16.

HF tags use `dflash`, but the architecture is `DFlash2DraftModel` and the model
card plus official getting-started identify this repository as the official
NVFP4 DFlash2 assistant.

## Safetensors header/probe facts

Headers were read via HTTP Range only and checked against the index weight maps.

- Target: 2778 tensors across 5 shards (820, 320, 320, 159, 1159).
  Dtype counts: BF16 718, F8_E4M3 718, U8 718, F32 624.
- Assistant: 153 tensors in one shard. Dtype counts: BF16 45, F32 36,
  F8_E4M3 36, U8 36.
- All target/assistant tensor names and shapes match their index files.

## Official reference/inference commands and evaluation configuration

No official reference-logit files, golden-logit dataset, or logit-parity
instructions were published in the target, assistant, or BF16 base repositories
or in Hugging Face dataset search. The BF16 repository is identified as the
full-precision reference. Official reference commands from the base
`GETTING_STARTED.md`:

```bash
# SGLang NVFP4 + official DFlash2 assistant
python -m sglang.launch_server \
  --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --kv-cache-dtype bf16 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --speculative-draft-model-quantization modelopt_fp4 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-num-draft-tokens 16

# Optional hybrid NVFP4 global KV
# (replace --kv-cache-dtype bf16 with nvfp4; Blackwell + flashinfer-cubin)

# vLLM baseline
vllm serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 --kv-cache-dtype auto
```

Recommended sampling: temperature 1.0, top_p 0.95, top_k 64. Reasoning
effort tiers: low, medium, high, xhigh (default xhigh). No reference-logit
numbers were supplied by the checkpoint repositories; parity work must record
the reference command/configuration and any local comparisons explicitly.

## Unresolved notes

1. `qat_quantization_spec.json` describes KV placement "post qk_norm for K" but
   the target checkpoint has no q_norm/k_norm tensors; the reference conversion
   synthesizes scaleless QK RMSNorm weights and `qk_scale_factor=3.87`.
2. Target `text_config.eos_token_id` is 200001 while `generation_config.json`
   and assistant config list `[200001, 200008]`.
3. Per-tensor `weight_scale_2` is scalar `[]` on MLP/vision fc1 and `[1]` on
   attention/embed/lm_head; the QAT spec says fused groups share the scale even
   though separate tensors are stored.
4. Global layers have `layer_rope_theta=0`; per-layer values must override the
   global `rope_parameters` theta.
5. Vision full-attention pattern ends in a full layer at index 49.
