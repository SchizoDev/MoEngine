# Models

MoEngine serves official Hugging Face `.safetensors` checkpoints directly, targeting **~0 KLD** faithful defaults out of the box:

| Family | Architecture | Context | Features | Guides |
| --- | --- | --- | --- | --- |
| Qwen4 Exp | `qwen4exp` | Up to 1M | Direct `.safetensors` NVFP4/FP8/MXFP8 checkpoints, MTP / DFlash2 drafting, vision through config `"vision": "dynamic"` | [Qwen4-35B-A3B](qwen4-35b-a3b.md), [Qwen4-MoE widths](qwen4-moe.md) |
| NemoChonk | `nemochonk` | Up to 1M | Direct `.safetensors`, MTP drafting (`--spec 4`) / DFlash2 with `--dflash2-dir` (`--spec 16`), Pixtral vision through config `"vision": "dynamic"` or `"dynamic-ssd"` | [NemoChonk Nano](nemochonk.md), [performance](nemochonk-perf.md) |
| Muse Glimmer | `muse_glimmer` | Up to 1M | Direct `.safetensors` NVFP4, DFlash2 drafting with `--dflash2-dir`, vision through config `"vision": "dynamic"` | [Muse Glimmer 1.5 30B NVFP4](muse-glimmer.md) |
| Hy4.1-flash | `hy4flash` | Up to 1M (config; ~500K practical on 24 GiB) | Direct `.safetensors` NVFP4 experts, 4-layer SSD Engram, BF16-only KV, direct SigLIP2 vision through config `"vision": "dynamic"`, DFly2.1 `--spec 8`, `:opensource` reasoning + tool-call dialect | [Hy4.1-flash NVFP4](hy4-flash.md) |
| Inkling 2 Mini | `inkling2` | Up to 1M | Direct `.safetensors` 24L→48-visit looped MoE (NVFP4 L0–19 + MXFP8 L20–23, AttnRes, SConv, rel-bias + sinks), BF16 KV default (opt-in FP8), native `MessageBlock` dialect | [Inkling 2 Mini](inkling2.md) |

These are the built-in architectures in `cmake/models.cmake`. [catalog.json](catalog.json) catalogs the public model names
reported by their adapters. See the model guides for checkpoint layout, context sizing, memory budgets, and serving flags.

## Serving a hub model

Pass `owner/repo` directly to `moengine serve` with an explicit `--download-dir` (or the config's `download-dir`); the
native libcurl downloader fetches the checkpoint before the engine loads it. Use `--hub modelscope` for ModelScope, or
pass a local checkpoint path to skip downloading. No Python provider SDK is used. See [the quick start](../../README.md#serve-a-model).

Legacy `.basalt`, `.gguf` model packs, and `exl3` containers are available only through optional plugins under `plugins/`,
enabled explicitly with `-DMOENGINE_PLUGINS=basalt`, `gguf`, or `exl3` (default `-DMOENGINE_PLUGINS=""`). See
[model formats](../model-file.md).
