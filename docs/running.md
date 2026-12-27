# Running the native server

Settings: [configuration](configuration/index.md). Diagnostic flags: `bin/moengine --help`. The engine version:
`bin/moengine --version`. Several models: [models and the router](configuration/models.md).

## Model sources

`moengine serve` accepts a local checkpoint directory or `.safetensors` file, or `owner/repo`. Remote references use the
native libcurl downloader and require `--download-dir` (or the config's `download-dir`). Use `--hub modelscope` for
ModelScope and `--revision` to pin a revision. No Python provider SDK is required. Local paths need no network.

## Start-up and model loading

The native server starts the first configured model before it binds the HTTP listener. Other models are loaded or woken
when a request names them. `--validate-config` parses the configuration without starting engines, binding ports,
downloading models, or touching the GPU.

A request with an empty `model` field uses the active model. An unknown nonblank name returns `404`. When a swap is
needed, the outgoing model must be idle; a busy swap returns `503` and can be retried. The native router does not have the
old Python cross-model background queue.

## Concurrent requests

The engine provides continuous batching. `--max-num-seqs` caps active requests, and a model with a KV pool grows each
slot's conversation up to `--max-model-len` while the pool has room. `kv-pool off` requires at least two slots and gives
each slot fixed KV storage. Exact limits are model-specific; see the [model guides](models/index.md).

## HTTP and control routes

| Route | Purpose |
| --- | --- |
| `GET /health`, `/api/health` | Server and active-engine health |
| `GET /v1/models`, `/v1/models/NAME` | Configured models and aliases |
| `POST /v1/chat/completions`, `/v1/completions` | OpenAI-compatible generation and SSE |
| `POST /v1/responses` | Stateless Responses API |
| `GET /props`, `/slots`, `/v1/status`, `/metrics` | Native capabilities, slots, status, and metrics |
| `POST /tokenize`, `/detokenize`, `/apply-template` | Tokenizer and template helpers |
| `POST /load`, `/unload`, `/v1/load`, `/v1/unload` | Model lifecycle |
| `POST /sleep`, `/wake` | SLEEP/WAKE a model |
| `POST /v1/cache/clear` | Clear idle conversation cache state |
| `POST /v1/vram` | Request a VRAM reserve with `reserve_mib` |
| `POST /v1/trace` | Request a trace dump when tracing is enabled |
| `GET /api/state/stream`, `/api/logs/stream` | WebUI state and log SSE |

The WebUI is served from `web/` when it is present or when `--web-dir` names it. `/metrics` provides the native
`moengine_*` metrics and Prometheus exposition when requested.

## Logs

By default the child engine inherits the server's stderr (`--engine-log -`). Use the CLI's `--engine-log PATH` to write
child diagnostics to a file. MoEngine does not auto-provision an engine log or model cache under `~/.cache`. WebUI log
and state streams are available at `/api/logs/stream` and `/api/state/stream`.

## Conversation cache policy

Conversation and KV caches remain in RAM by default, with zero SSD writes. `--conversation-cache-mib` controls parked
conversation RAM only. Disk spillover is strictly opt-in: `--conversation-cache-disk-mib N` requires an explicit
`--conversation-cache-dir DIR`, and no directory is auto-provisioned under `~/.cache`. The RAM-only tmpfs tier likewise
requires an explicit verified directory and cannot be combined with the disk tier. vLLM's `--kv-offloading-backend` and
`--kv-offloading-size` are not implemented and emit migration errors.

## Sleep, wake, and RAM parking

`POST /sleep` and `/wake` use the native SLEEP/WAKE path. An optional `{"model": NAME}` selects a model; sleep also
accepts `ram_keep_mib`. With several models, `model-cache-mib` enables parking during swaps, while `ram-utilization` and
`ram-reserve-mib` set the router's host RAM floor and budget. See [models and the router](configuration/models.md).

## VRAM, cache, and trace controls

`POST /v1/vram` accepts `{"reserve_mib": N}`; `null` uses the start reserve. The route asks the active engine directly;
it does not implement the old Python queued `202` workflow. Support depends on the model and elastic-cache configuration.

`POST /v1/cache/clear` clears idle conversation state without stopping the engine. `POST /v1/trace` requests a dump when
the engine's `--trace-ring` option is enabled; `--trace-dir` and `--trace-gap-ms` are engine options.

## Vision and attachments

In config, use `"vision": "dynamic"`, `"dynamic-ssd"`, `"external"`, `"gpu"`, `"cpu"`, or `"off"` in a model entry or
shared `engine` block. Direct engine invocation uses bare `--vision`, `--vision-ssd`, or `--vision-external`; it does not
accept `dynamic` as a value. The native HTTP attachment parser supports images and inline text documents. PDF, Office
files, page ranges, `file_url`, and video parts are not supported. See [documents](configuration/documents.md) and
[image sources](configuration/image-sources.md).

## Memory and disk policy

Default serving writes no KV or conversation state to SSD. Disk-backed conversation spillover requires both a nonzero
budget and an explicit directory. RAM parking, tmpfs, and engine memory floors are configured through the flags in
[configuration](configuration/index.md); use `bin/moengine --help` for the complete engine option list.
