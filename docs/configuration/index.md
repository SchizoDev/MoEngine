# Configuration reference

MoEngine's native C++ server is configured by `moengine serve`. It has no Python server or Python runtime.

> **Current model scope:** MoEngine serves four built-in Hugging Face `.safetensors` model families directly: `nemochonk`
> (NemoChonk Nano), `muse_glimmer` (Muse Glimmer 1.5 30B NVFP4), `hy4flash` (Hy4.1-flash NVFP4), and `qwen4exp`
> (Qwen4-35B-A3B). See [models](../models/index.md) for architecture details and supported models.

- [How settings are given](#how-settings-are-given) · [Server](#server) · [Model and GPUs](#model-and-gpus)
- [Context and KV](#context-and-kv-cache) · [Expert cache and memory](#expert-cache-and-memory) · [Drafting](#drafting)
- [Slots](#slots) · [Conversation cache](#conversation-cache) · [Vision and attachments](#vision-and-attachments)
- Pages: [models and the router](models.md), [sampling](sampling.md), [examples](examples.md), [diagnostics](diagnostics.md)

## How settings are given

```sh
bin/moengine serve --config moengine_config.json [options]
bin/moengine serve MODEL_OR_REPO [options] [engine args...]
bin/moengine serve --model PATH [options] [engine args...]
```

- **Model references:** a local checkpoint directory or `.safetensors` file, or `owner/repo`. Local paths need no network.
- **Native Hub downloads:** remote references use libcurl and require `--download-dir` (or the config's `download-dir`).
  Use `--hub hf` or `--hub modelscope`, and `--revision` to pin a branch, tag, or commit. No Python provider SDK is used.
- **Server options:** `--config`, `--model`, `--host`, `--port`, `--api-key`, `--api-key-file`, `--allowed-host`,
  `--cors-origin`, `--web-dir`, `--image-dir`, `--dashboard-insecure`, `--max-queued`, `--ram-utilization`,
  `--model-cache-mib`, `--hub`, `--download-dir`, `--revision`, `--served-model-name`, `--engine-bin`, `--engine-log`,
  and `--validate-config`. Run `bin/moengine serve --help` for the complete list.
- **Engine flags:** context, KV, expert cache, prefill, speculation, GPU placement, and model-specific options. They are
  passed to the engine in order. Use `bin/moengine --help` and the model guides for their values.

A config file is one JSON object. `models` lists the models; `engine` applies shared engine defaults; `server` contains
native server settings. Server settings can also be written at the top level for compatibility with the parser.

```json
{
  "version": 2,
  "models": [
    { "model": "models/NemoChonk-Nano-95B-A7B-Preview", "served-model-name": "nemochonk", "gpu": "0" }
  ],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

- Keys are flag names without dashes. Switches are `true`; repeatable `allowed-host` and `cors-origin` values are lists.
- Relative `model`, `download-dir`, `web-dir`, `image-dir`, and `api-key-file` paths are resolved relative to the config file.
- `engine` values are shared defaults. A model entry's own engine value wins. `args` is an array of raw engine arguments.
- Command-line server values override corresponding config values. If an API key file is active, it is read after the
  merge and supplies the final key; use one authentication method where possible.
- `--model` and `--config` select the model source. `--validate-config` parses and validates without starting engines,
  binding ports, downloading models, or touching the GPU.
- Unknown engine flags and the unsupported canonical vLLM flags listed below are refused. Legacy Python-server options
  are not native `ServeConfig` options and are not supported; see the note in [Server](#server).

## Server

The native `ServeConfig` fields are:

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `model` | model entry or `--model` | path or `owner/repo` | required | Local checkpoint or hub repository. |
| `served-model-name` | model entry or `--served-model-name` | string | checkpoint basename | Public model id. `name` and a string `alias` are accepted aliases. |
| `alias` | model entry | string or list | none | Additional model names accepted by the router. |
| `host` | server or top level | address | `127.0.0.1` | Listen address. A non-loopback bind requires an API key. |
| `port` | server or top level | integer `0..65535` | `8080` | TCP port. Port `0` asks the OS for an ephemeral port. |
| `api-key` | server, top level, or CLI | string | none | Require `Authorization: Bearer` or `x-api-key` on `/v1/*`. |
| `api-key-file` | server, top level, or CLI | path | none | Read the key from the first line of this file. It takes precedence if both key forms are present. |
| `allowed-host` | server or top level | string or list, repeatable | none | Additional allowed `Host` names. `"*"` disables the host check. |
| `cors-origin` | server or top level | string or list, repeatable | none | Additional allowed CORS origins. |
| `dashboard-insecure` | server or top level or CLI | boolean | `false` | Allow remote dashboard inspection over plain HTTP. Use only on a trusted network. |
| `web-dir` | server or top level or CLI | directory | auto-detected `web/` | WebUI static asset directory. |
| `image-dir` | server or top level or CLI | directory | none | Root for local image files. Paths must remain inside this directory. |
| `max-queued` / `max-queue` | server, top level, model entry, or CLI | integer >= 1 | `64`, or `max(64, max-num-seqs * 8)` when auto-scaled | Bounded admission queue depth. |
| `startup-timeout-ms` | server or top level | integer >= 1000 | `300000` | Engine startup timeout used by the router. |
| `ram-utilization` | server, top level, or CLI | fraction in `(0, 1]` | off | Compute the router's host RAM floor and parking budget. The engine flag itself uses `[0.10, 0.95]`. |
| `ram-reserve-mib` | server or top level | MiB >= 0 | automatic | Minimum free host RAM for the router. |
| `model-cache-mib` | server or top level or CLI | MiB >= 0 | `0` (off) | RAM parking budget for models switched away from. |
| `hub` | server or top level or CLI | `hf`, `modelscope` | `hf` | Provider for bare `owner/repo` references. |
| `download-dir` | server or top level or CLI | directory | required for remote downloads | Native Hub cache/download directory. |
| `revision` | server or top level or CLI | string | `main` | Hub branch, tag, or commit. |
| `engine-bin` | CLI only | path | this `moengine` binary | Engine executable to spawn. |
| `engine-log` | CLI only | path or `-` | `-` | Child engine log destination; `-` inherits stderr. |
| `config` | CLI only | path | none | Config file to read. |
| `validate-config` | CLI only | switch | off | Validate without starting the server or engines. |

`MOENGINE_API_KEY` is also read as an authentication default. A non-loopback listener without a key is refused.

The old Python-server options `open`, `lazy`, `idle-sleep`, `idle-unload`, `debug`, `request-lines`, `max-payload-mib`,
`image-url-host`, `image-remote-only`, `min-free-vram-mib`, and server-side sampling defaults are not implemented by the
native `ServeConfig`. The native HTTP body limit is 32 MiB. Do not use those options in a native config file.

## Model and GPUs

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `gpu` | model entry or engine | `"0"`, `"0,1"`, `"all"` | GPU 0 | Cards, numbered as `nvidia-smi`. The first is the main card. |
| `gpu-mode` | model entry or engine | `peer`, `split`, `tensor` | none | Required with multiple cards. `tensor` is reserved and no built-in model runs it. |
| `gpu-share` | model entry or engine | positive numbers per card | by mode | Relative shares in the order of `gpu`. |
| `peer-reserve-mib` | engine | MiB | `600` | VRAM kept free on a peer card. |
| `max-num-seqs` | model entry or engine | integer >= 0 | model-specific | Maximum concurrent requests; `0` is dynamic within the model's pool. `max-running` is a deprecated alias. |
| `fit-max-tokens` | model entry or engine | boolean | `false` | Clamp `max_tokens` to remaining context instead of refusing an overlong request. |
| `park` | model entry or engine | boolean | `true` | Allow this model to be parked during a router swap when parking is enabled. |
| `park-ram-mib` | model entry or engine | MiB | automatic | RAM experts retained when the model is parked; `0` sheds them. |
| `priority` | model entry | number > 0 | `50` | Router arbitration priority. |
| `decay-tau-s` / `decay_tau_s` | model entry | seconds >= 1 | `3600` | Priority decay time constant. |
| `steering-alias` | model entry | `ALIAS=PROFILE[@SCALE]`, repeatable or list | none | Expose a steering profile as a model alias. |
| `lora-alias` | model entry | `ALIAS=ADAPTER[@SCALE]`, repeatable or list | none | Expose a LoRA adapter as a model alias. |

The native server does not implement the old `gpu-mode pool` replica router. Multi-card placement is an engine feature;
see [GPUs](gpus.md) and [several GPUs](../architecture/multi-gpu.md).

## Context and KV cache

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `max-model-len` | engine | positive token count; accepts `K`/`M`/`G` suffixes | checkpoint context, capped by capacity | Longest context per request. `max-context` is a deprecated alias. |
| `kv-cache-dtype` | engine | model-specific | each model's faithful default | KV cache dtype. NemoChonk: `auto` = FP8, or `bf16`; Qwen4: `auto`/`bf16` (default), with `fp16` and quantized modes opt-in; Muse Glimmer: `bf16` (default); Hy4.1-flash: `bf16` only. |
| `gpu-memory-utilization` | engine | fraction `0.10..0.98` | off (auto) | Fill leftover VRAM up to this fraction with the KV pool. Conflicts with `vram-reserve-mib`. |
| `kv-max-tokens` | engine | integer >= 0 | `0` (auto) | Explicit total pooled KV token budget. |
| `kv-max-mib` | engine | MiB >= 0 | `0` (auto) | Hard cap on VRAM KV pool allocation. |
| `expert-cache-min-gib` | engine | finite number >= 0 | `0` | VRAM floor for routed experts during elastic KV growth. |
| `resident-budget-gib` | engine | GiB > 0 | automatic | At most this much expert data in host RAM, hottest first. |
| `expert-cache` | engine | `auto` or count | `auto` with a profile | Expert blobs kept in VRAM. |
| `expert-profile` | engine | file | model profile | Initial expert placement. |
| `vram-reserve-mib` | engine | MiB | model-specific | VRAM kept free for graphs, scratch, and the head. |
| `ram-reserve-mib` | engine | MiB | `2048` | RAM left free for the rest of the system. Conflicts with engine `ram-utilization`. |
| `ram-utilization` | engine | fraction `[0.10, 0.95]` | off | Auto-size engine RAM budgets. Disk caching remains separately controlled. |

Quantized KV modes are opt-in and registered as `Lossy / approximate`; they are not the faithful default. See the
[model guides](../models/index.md) and [precision](../precision/index.md).

## Expert cache and memory

The engine sizes elastic VRAM and host-RAM tiers from the checkpoint, context, slots, and available memory. Use
`--expert-cache`, `--expert-profile`, `--expert-cache-min-gib`, `--resident-budget-gib`, `--vram-reserve-mib`, and the
RAM flags above to constrain that sizing. Disk-backed conversation spillover is separate and off by default.

## Drafting

Drafting defaults are model- and drafter-specific. NemoChonk uses MTP or DFlash2; Muse Glimmer and Qwen4 use DFlash2 when
attached; Hy4.1-flash uses DFly2.1. See each [model guide](../models/index.md).

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `spec` | engine | integer | model/drafter-specific | Verify window size; `0` or `1` disables speculation. |
| `dflash2-dir` | engine | checkpoint directory | none | Attach a DFlash2 drafter. |
| `dflash2-weights` | engine | `bf16`, `nvfp4` | model-specific | Drafter weight precision; `nvfp4` is opt-in and speculative-only. |

## Slots

`max-num-seqs` caps active requests. A model with a KV pool grows each slot's conversation up to `max-model-len` while the
pool has room. `kv-pool` defaults to on; `kv-pool off` requires at least two slots and gives each slot fixed KV storage.
The exact slot limit is model-specific; NemoChonk Nano supports up to 16.

## Conversation cache

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `enable-prefix-caching` | engine | switch | on | Enable prompt/prefix caching. `disable-prefix-caching` turns it off. |
| `prompt-cache` | engine | integer | `6` | Conversation checkpoints retained per conversation. |
| `checkpoint-pool-mib` | engine | MiB | `4096` | Shared page-locked RAM for checkpoints. |
| `prompt-cache-root` | engine | tokens | `2048` | Checkpoint a system prompt at this minimum length; `0` disables it. |
| `turn-token` | engine | token id | model-specific | Token that opens a chat turn; checkpoints go at the last one. |
| `tail-role-token` | engine | token id | `-1` (off) | A trailing turn of this role is left out of the conversation checkpoint. |
| `conversation-cache-mib` | engine | MiB | `0` (off) | RAM budget for parked conversations only. |
| `conversation-cache-slots` | engine | integer | `max(16, 4 * max-num-seqs)` | Maximum parked conversations. |
| `conversation-cache-min-free-mib` | engine | MiB | `2560` | Physical RAM kept free when parking conversations. |
| `conversation-cache-min-tokens` | engine | tokens | `0` | Park only conversations at least this long. |
| `conversation-cache-disk-mib` | engine | MiB | `0` (off) | Explicit opt-in disk spillover budget. Requires `conversation-cache-dir`. |
| `conversation-cache-dir` | engine | directory | none | Explicit disk tier directory; required when the disk budget is nonzero. |
| `conversation-cache-tmpfs-mib` | engine | MiB | `0` (off) | RAM-only Linux `tmpfs` budget for parked conversations. |
| `conversation-cache-tmpfs-dir` | engine | directory | none | Explicit verified `tmpfs`/`ramfs` directory; required when the tmpfs budget is nonzero. |

**Disk policy:** default serving writes zero KV or conversation state to SSD. Disk spillover requires both a nonzero
`conversation-cache-disk-mib` and an explicit `conversation-cache-dir`; no directory is auto-provisioned under `~/.cache`.
The tmpfs tier is RAM-only and cannot be combined with the disk tier. vLLM's `kv-offloading-backend` and
`kv-offloading-size` are not implemented and fail with migration errors.

## Vision and attachments

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vision` | model entry or engine | `off`, `dynamic`, `dynamic-ssd`, `external`, `gpu`, `cpu` | `off` | Config-mode vision selection. `dynamic` maps to bare `--vision`; `dynamic-ssd` to `--vision-ssd`; `external`, `gpu`, and `cpu` map to `--vision-external`. |
| `image-dir` | server or top level or CLI | directory | none | Allowed root for local image files. |

Direct engine invocation uses bare `--vision`, `--vision-ssd`, or `--vision-external`; it does not accept `dynamic` as a
value. The native HTTP attachment parser supports PNG, JPEG, WebP, and GIF images, plus inline text documents. Remote
images use SSRF-safe public HTTP(S) fetching; local images must be under `image-dir`. PDF, Office files, page ranges,
`file_url`, and video parts are not supported by this native HTTP parser. See [documents](documents.md) and
[image sources](image-sources.md).

## Canonical vLLM flags and MoEngine extensions

The native server accepts the core vLLM vocabulary where implemented: `--max-model-len`, `--max-num-seqs`,
`--kv-cache-dtype`, `--gpu-memory-utilization`, `--enable-prefix-caching` / `--disable-prefix-caching`, and the
server-side `--served-model-name`. MoEngine extensions include `--ram-utilization`, `--kv-max-tokens`, `--kv-max-mib`,
`--expert-cache-min-gib`, `--conversation-cache-disk-mib`, `--conversation-cache-dir`, and the server hub options
`--hub`, `--download-dir`, and `--revision`.

The native config rejects `--tensor-parallel-size`, `--tool-call-parser`, `--reasoning-parser`,
`--kv-cache-memory-bytes`, `--max-num-batched-tokens`, `--kv-offloading-backend`, and `--kv-offloading-size` with an
unsupported-option error. Use the MoEngine conversation-cache flags above instead of the offload flags.

## Steering profiles and LoRA

A model entry can register `steering-profile` / `lora-adapter` engine flags and expose them with `steering-alias` or
`lora-alias`. Requests can select a registered profile or adapter with `steering_profile`, `steering_alpha`,
`lora_adapter`, and `lora_scale` on the completions API. See [sampling](sampling.md) and the model guides for the
supported model hooks.
