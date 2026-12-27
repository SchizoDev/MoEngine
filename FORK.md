# Project Charter: MixtureOfEngines / MoEngine

MixtureOfEngines is a quality-first local inference engine for NVIDIA Blackwell GPUs. **MoEngine** is the engine and CLI
name. The project serves official Hugging Face `.safetensors` checkpoints directly and owns its C++/CUDA engine, native
C++ HTTP/SSE server (`src/program/server/`), and web UI (`web/`), with zero Python runtime dependency.

## Core principles

- **Quality over speed (~0 KLD baseline):** Default serving matches official checkpoint dtypes, KV precision, and thinking
  levels (~0 KLD against the reference). Core does not promise bitwise-identical output; any lossy or accuracy-trading mode
  must be strictly opt-in (off by default; new accuracy-trading modes belong in plugins, and any existing opt-in core mode
  must register in `o.lossy` without silent aliasing).
- **Direct `.safetensors` first:** Official Hugging Face `.safetensors` checkpoint directories are the primary format.
  Legacy `.basalt`, `.gguf` model packs, and `exl3` containers are available only through optional plugins under `plugins/`,
  enabled explicitly with `-DMOENGINE_PLUGINS=basalt`, `gguf`, or `exl3` (default `-DMOENGINE_PLUGINS=""`). See
  [plugin architecture](docs/architecture/plugins.md).
- **Blackwell focus:** NVIDIA Blackwell `sm_120` and `sm_121` are the supported acceleration targets.
- **RAM-only KV and conversation cache by default:** Default serving writes zero bytes of KV cache or conversation state
  to SSD/disk. Disk-backed caching (`--conversation-cache-disk-mib > 0`) is strictly opt-in and requires an explicit
  `--conversation-cache-dir`, with no `~/.cache` auto-provisioning and no conflation with RAM/tmpfs flags.
- **Hardware-roofline speed (Pillar 7):** Faithful defaults are not an excuse for slow code. Every model path and kernel
  must target Blackwell hardware roofline efficiency (see [performance targets](docs/performance/targets.md)).
- **Model scope:** See [the model documentation](docs/models/index.md) for supported architectures and serving guides.

## Naming and CLI surface

- Project: **MixtureOfEngines**. Engine and CLI: **MoEngine** (`moengine`).
- Primary configuration and metrics: `moengine_config.json` and `moengine_*`.
- Canonical serving and engine flags across `src/program/cli/` and `src/program/server/` adopt vLLM's supported core vocabulary natively:
  `--max-model-len`, `--max-num-seqs`, `--kv-cache-dtype`, `--gpu-memory-utilization`,
  `--enable-prefix-caching` / `--disable-prefix-caching`, and `--served-model-name` (server-side `moengine serve` option,
  alias of `--alias`; not a bare `bin/moengine` engine flag).
- Keep MoEngine-specific `--ram-utilization`, `--kv-max-tokens`, `--kv-max-mib`, `--expert-cache-min-gib`, and explicit opt-in disk cache flags
  `--conversation-cache-disk-mib` + `--conversation-cache-dir` as additive flags. Server-side RAM parking also exposes
  `--model-cache-mib` and `--park-ram-mib`; neither enables disk-backed model, KV, or conversation caching.
- Fail fast on unsupported vLLM flags (`--tensor-parallel-size`, `--tool-call-parser`, `--reasoning-parser`,
  `--kv-cache-memory-bytes`, `--max-num-batched-tokens`, `--kv-offloading-backend`, `--kv-offloading-size`).
- `moengine serve` accepts a local checkpoint/pack or `owner/repo` and downloads hub models automatically. The
  server-side `--hub`, `--download-dir`, and `--revision` options select the provider, cache, and revision; they are not
  engine flags. Config entries use the same names without dashes.

## Measurement and quality

- Estimate hardware roofline and target tok/s before implementing performance-sensitive code ([docs/performance/targets.md](docs/performance/targets.md)).
- Use paired same-session ABBA benchmarks with the GPU power limit and expert placement recorded.
- Kernel and precision changes require parity tests and the applicable quality checks.
- A prefill improvement must not regress decode throughput or accuracy.

## Licensing and attribution

MoEngine is licensed under MITNC-1.0; see [LICENSE](LICENSE). Upstream engine heritage includes [Basalt](https://github.com/jesdga95/basalt) and [Strata](https://github.com/Niko1221/Strata); third-party components remain under their respective licenses in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
