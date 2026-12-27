# Models and the native router

Several models can share one `moengine serve` process. A request's `model` field selects one; the router starts the first
configured model and loads or wakes another model when a request names it.

```json
{
  "version": 2,
  "engine": { "vram-reserve-mib": 500 },
  "models": [
    {
      "served-model-name": "Qwen4",
      "model": "models/Qwen4-35B-A3B-NVFP4",
      "gpu": "0,1",
      "gpu-mode": "peer",
      "kv-cache-dtype": "bf16",
      "max-model-len": 262144,
      "max-num-seqs": 4,
      "vision": "dynamic"
    },
    {
      "served-model-name": "NemoChonk",
      "model": "models/NemoChonk-Nano-95B-A7B-Preview",
      "gpu": "0",
      "max-model-len": 1048576,
      "vision": "dynamic"
    }
  ],
  "server": {
    "host": "127.0.0.1",
    "port": 8080,
    "download-dir": "models/cache"
  }
}
```

- `models`: each entry requires `model` (relative to the config file) and may set `served-model-name`, `alias`, engine
  flags, `args`, parking, priority, and queue settings.
- `engine`: shared engine defaults. A model entry's own value wins; `args` appends raw engine arguments.
- `server`: native HTTP, authentication, Hub, and RAM-parking settings. `hub`, `download-dir`, and `revision` belong here
  or at the top level, not in an individual model entry.
- `version`: `2` is the current shape. Version `1` single-model files are accepted for migration; use
  `tools/migrations/config_v1_to_v2.py` to convert them.

## Model names and selection

`served-model-name` is the canonical public id. `name` and a string `alias` are accepted as aliases; an `alias` list adds
more names. Steering and LoRA aliases can also select a model with a registered modifier.

An empty `model` field selects the active model. An unknown nonblank name returns `404`; there is no fallback to an
arbitrary configured model. `/v1/models` lists configured ids and aliases with `status.value`, `asleep`, and `parked_mib`
fields; the single-model route also includes a top-level `loaded` boolean. The native router does not report the old Python
`starting`/`failed` startup table.

## Loading and swapping

The first model is started at server startup. Other models are loaded on demand. When a request selects another model,
the router parks or unloads the outgoing model when it is idle, then wakes or loads the incoming one. If the outgoing
model still has active requests, the swap is refused with `503` and the client can retry; the native router does not have
the old Python background cross-model swap queue.

Lifecycle routes are available with an optional `{"model": NAME}` body:

- `POST /load`, `/unload`, `/v1/load`, and `/v1/unload` load or unload a model.
- `POST /sleep` and `/wake` sleep or wake a model through the engine's SLEEP/WAKE path.
- `GET /health`, `/v1/status`, and `/metrics` report server and model state.

## RAM parking

`model-cache-mib` (server section, top level, or CLI; `0` by default) enables RAM parking during model swaps. `park`
controls whether an individual model may be parked, and `park-ram-mib` controls how many of its hottest RAM experts stay
resident. `ram-utilization` and `ram-reserve-mib` set the router's host RAM floor and budget.

Parking uses the engine's SLEEP/WAKE checkpoint path. If SLEEP fails, the router unloads the model instead. Under memory
pressure it trims idle conversation state first and evicts least-recently-used parked models as a final resort. Default
serving writes no KV or conversation state to SSD; disk spillover requires the explicit opt-in flags documented in
[configuration](index.md#conversation-cache).

## Engine and model options

Model entries accept the engine's GPU, context, KV, vision, drafting, and concurrency flags. Shared `engine` values are
inherited and per-model values override them. `max-queued` / `max-queue` bounds each engine's admission queue. `priority`
and `decay-tau-s` control router arbitration. `fit-max-tokens` clamps a request's output limit to remaining context.

The native server does not implement the old Python `gpu-mode pool` replica router. Multi-card `peer` and `split` placement
is handled by the engine; see [GPUs](gpus.md).

## Verification

`tests/server/server_test.cpp` covers config parsing, aliases, model swaps, SLEEP/WAKE parking, and the RAM guard. Run:

```sh
ctest --test-dir build --output-on-failure -R server
```
