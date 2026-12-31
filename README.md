<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/moengine-lockup-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/moengine-lockup-light.svg" />
    <img src="assets/moengine-lockup-light.svg" alt="MoEngine" width="420" />
  </picture>
</p>

<p align="center">
  <strong>Quality-first local inference engine for NVIDIA Blackwell GPUs — ~0 KLD baseline, direct Hugging Face <code>.safetensors</code> serving.</strong>
</p>

**MixtureOfEngines** (**MoEngine**, CLI: `moengine`) is a local C++20/CUDA inference engine built for **NVIDIA Blackwell (`sm_120` / `sm_121`)**. It serves official Hugging Face `.safetensors` checkpoints directly with no conversion step, prioritizing **quality over speed**: default serving matches provider-recommended dtypes, KV precision, and thinking levels (~0 KLD against the reference). Core does not promise bitwise-identical output; new lossy or accuracy-trading modes belong in plugins (`include/moengine/plugins/transform_plugin.hpp`), and any opt-in quantized KV flags or format plugins (`gguf`, `exl3`, `basalt`) are strictly off by default, never silently alias, and emit startup warnings plus `INFO lossy=` telemetry.

<p align="center">
  <img src="docs/img/moengine-preview.gif" alt="MoEngine Web Console" width="840" />
</p>

## Why MoEngine

- **Quality over speed (~0 KLD baseline):** Faithful by default, without a bitwise-identity guarantee. No silent requantization or degraded KV defaults; new accuracy-trading modes belong in plugins, and any opt-in quantized KV flags or format plugins are strictly off by default and loudly surfaced via startup warnings and `INFO lossy=`. See the [precision audit](docs/precision/audit.md).
- **Direct `.safetensors` serving:** Point `moengine serve` straight at an official Hugging Face checkpoint directory with no conversion or repackaging step.
- **Blackwell-native execution (`sm_120` / `sm_121`):** Built on CUDA 13+ with CUDA graphs, mapped doorbell dispatch, and native MXFP4/FP8 paths.
- **Hybrid VRAM + RAM MoE offloading:** Hot routed experts stay cached in VRAM while cold experts stream over PCIe from page-locked system RAM.
- **RAM-only KV & conversation cache:** Multi-slot concurrent serving with prefix caching, session affinity, and zero KV or conversation-state SSD/disk writes by default (disk spillover is strictly opt-in).
- **vLLM-native CLI & drop-in APIs:** OpenAI Chat Completions and Responses APIs alongside a built-in web console and Prometheus `/metrics`.

## Quick start

### Requirements

- NVIDIA Blackwell `sm_120` or `sm_121` GPU (see [platforms](docs/platforms.md) for Linux x64 and Linux Arm64 support).
- CUDA 13+, CMake 3.24+, GCC 13+ on Linux, `libcurl4-openssl-dev` (and optional `libwebp-dev`). Zero Python runtime required.
- Sufficient system RAM for routed MoE experts that do not fit in VRAM.

### Build and run

```sh
cmake -B build -G Ninja
cmake --build build -j
```

`MOENGINE_MODELS` defaults to `all`. Optional overrides are small and familiar:

```sh
cmake -B build -DMOENGINE_MODELS=nemochonk  # one model family
cmake -B build -DBUILD_TESTING=ON           # tests and benchmarks
cmake -B build -G Ninja                     # optional generator
```

### Serve a model

Use a local checkpoint or a hub repository ID. Hub models are downloaded when you serve them with an explicit `--download-dir` (or the config's `download-dir`). The
native downloader uses libcurl; no Python provider SDK is used. Use `--revision` to pin a branch, tag, or commit.

```sh
bin/moengine serve /path/to/checkpoint
bin/moengine serve owner/repository --download-dir /path/to/cache
bin/moengine serve owner/repository --hub modelscope --download-dir /path/to/cache
```

Install only the native downloader's requirements: `libcurl` for remote references and an explicit download directory.
No Python provider SDK is used. Use `--download-dir` to select the cache and `--revision` to pin a branch, tag, or commit.

For several models, use `moengine_config.json`:

```json
{
  "version": 2,
  "models": [
    { "model": "owner/repository", "gpu": "0" }
  ],
  "server": { "port": 8080, "hub": "hf", "download-dir": "models/cache" }
}
```

```sh
bin/moengine serve --config moengine_config.json
```

The server listens on `127.0.0.1:8080` by default. See [configuration](docs/configuration/index.md) and [examples](docs/configuration/examples.md).

## Supported models

| Family | Checkpoint | Context | Features |
| --- | --- | --- | --- |
| NemoChonk | [NemoChonk Nano](docs/models/nemochonk.md) (`NemoChonk-Nano-95B-A7B-Preview`) | Up to 1M | Direct `.safetensors`, MTP drafting (`--spec 4`) / DFlash2 with `--dflash2-dir` (`--spec 16`), Pixtral vision through config `"vision": "dynamic"` or `"dynamic-ssd"` |
| Qwen4 Exp | [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) (`Qwen4-35B-A3B`) | Up to 1M | Direct `.safetensors` NVFP4/FP8/MXFP8 checkpoints, MTP / DFlash2 drafting, vision through config `"vision": "dynamic"` |
| Muse Glimmer | [Muse Glimmer 1.5 30B NVFP4](docs/models/muse-glimmer.md) (`Muse-Glimmer-1.5-30B-NVFP4`) | Up to 1M | Direct `.safetensors` NVFP4, DFlash2 drafting with `--dflash2-dir`, vision through config `"vision": "dynamic"` |
| Hy4.1-flash | [Hy4.1-flash NVFP4](docs/models/hy4-flash.md) (`RadixArk/Hy4.1-flash-NVFP4`) | Up to 1M (config; ~500K practical on 24 GiB) | Direct `.safetensors` NVFP4 experts in host RAM, 4-layer SSD Engram, BF16-only KV, direct SigLIP2 vision through config `"vision": "dynamic"`, DFly2.1 `--spec 8`, `:opensource` reasoning + tool-call dialect |

See [models](docs/models/index.md) for architecture details, memory sizing, and tuning.

## Model formats

- **Primary format:** Official Hugging Face `.safetensors` checkpoint directories.
- **Optional format plugins & LoRA:** `.gguf` (direct serving, Unsloth Dynamic 3.0/3.1 load-time derivation, and `moengine-gguf-pack`), `exl3` (direct ExLlamaV3 `.safetensors` trellis + `H_128`), and `.basalt` live quarantined under `plugins/` when explicitly enabled with `-DMOENGINE_PLUGINS="gguf;exl3"` (disabled by default: `-DMOENGINE_PLUGINS=""`). PEFT and GGUF LoRA adapters (`--lora` / `--lora-scale`) are supported as opt-in overlays. See [model formats](docs/model-file.md) and [plugin architecture](docs/architecture/plugins.md).

## Documentation

- [Running](docs/running.md), [configuration](docs/configuration/index.md), and [sampling](docs/configuration/sampling.md)
- [Models](docs/models/index.md), [building](docs/building.md), and [platforms](docs/platforms.md)
- [Precision and quality (~0 KLD methodology)](docs/precision/index.md), [precision audit](docs/precision/audit.md), and [contributing](CONTRIBUTING.md)

## Credits and inspiration

MoEngine builds upon ideas and heritage from upstream local inference engines and takes inspiration from the serving, scheduling, and kernel work of:

- [Basalt](https://github.com/jesdga95/basalt) & [Strata](https://github.com/Niko1221/Strata) (upstream engine heritage)
- [vLLM](https://github.com/vllm-project/vllm)
- [SGLang](https://github.com/sgl-project/sglang)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) & [ggml](https://github.com/ggml-org/ggml)

Third-party component licenses and notices are listed in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Model weights remain under the licenses on their respective model cards.

## License

MoEngine is licensed under MITNC-1.0; see [LICENSE](LICENSE). Third-party components remain under their respective licenses; see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
