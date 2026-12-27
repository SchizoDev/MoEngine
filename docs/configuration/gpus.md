# GPUs

The engine selects cards with `gpu`, `gpu-mode`, and `gpu-share`. The native server passes these as model-entry or shared
`engine` settings. The engine, not the HTTP router, decides whether a model supports a mode and how work is placed.

| Setting | Values | Default |
| --- | --- | --- |
| `gpu` | `"0"`, `"0,1"`, `"1,0,2"`, or `"all"` | GPU 0; a warning names other visible cards when unset |
| `gpu-mode` | `peer`, `split`, `tensor` | none; required with multiple cards |
| `gpu-share` | positive numbers, one per card, such as `"3,1"` | by mode; invalid with one card |

Cards are numbered as `nvidia-smi` numbers them, within `CUDA_VISIBLE_DEVICES` when it is set. The first card listed is the
main card. Every selected card must support the build's Blackwell target (`sm_120` or `sm_121`). Duplicate cards, unknown
cards, invalid modes, and unsupported model/mode combinations are refused before loading.

Use the direct engine's `--gpu-plan` to print the selected cards, mode, and shares as JSON without loading a model:

```sh
bin/moengine --model /path/to/checkpoint --gpu 0,1 --gpu-mode peer --gpu-plan
```

## Modes

- **peer:** the main card runs every layer and decodes; peer cards hold and compute experts and may read prompt layers.
- **split:** layers are divided between cards in order. Each card holds its layers' weights, KV, and recurrent state; a
  window or prompt chunk crosses between cards.
- **tensor:** reserved. No built-in model currently runs it.

| Model | peer | split | tensor |
| --- | --- | --- | --- |
| [Qwen4-MoE](../models/qwen4-moe.md) | up to 4 cards: experts and prompt layers | up to 8 cards | refused |
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md#context-kv-cache-and-concurrency) | up to 4 cards: experts and prompt layers | up to 8 cards | refused |
| [NemoChonk Nano](../models/nemochonk.md#memory) | refused | refused | refused |
| [Muse Glimmer](../models/muse-glimmer.md) | refused | refused | refused |
| [Hy4.1-flash](../models/hy4-flash.md) | refused | refused | refused |

More cards than a mode takes are refused with the maximum. One mode is selected per run. The native server does not
implement the old `gpu-mode pool` replica router.

## Shares

Shares are normalized to sum to 1 and remain fixed for the run. What they divide depends on the mode:

| Mode, part | What the share divides | Default without `gpu-share` |
| --- | --- | --- |
| split | each card's layers, weights, KV, state, and fixed allocations | free VRAM at start |
| peer, experts | experts outside the main card, dealt hottest first | free VRAM of the peers |
| peer, prompt layers | layers of a long prompt chunk | measured memory bandwidth |

A part that does not fit is refused with the required and available bytes. Without an explicit share, the split cut can
move to a card with room; with an explicit share, an over-budget part is refused. A peer that would hold nothing is also
refused. Lower `gpu-share`, `max-model-len`, or `max-num-seqs` to make the plan fit.

## Peer mode

Qwen4 peers hold experts the main card does not and compute their rows in each decode window. Long fresh prompt chunks
can also be read as a pipeline over the cards. Decode does not use the prompt pipeline. The cuts come from the shares;
without `gpu-share`, the engine can adjust the cut using measured prompt-read bandwidth. A given `gpu-share` is kept
exactly.

`peer-reserve-mib` (default `600`) leaves VRAM free on a peer for its buffers. `peer-exclusive` keeps peer experts out of
host RAM when memory is short. These are engine options, not separate HTTP router settings.

## Split mode

Each card runs a contiguous block of layers. The cut is chosen at start from the shares and each card's bytes. Without an
explicit share, a cut that does not fit can move layers to a card with room. A saved checkpoint does not record the layer
placement; restoring after a cut changes requires the model's state to be compatible with the new placement.

## VRAM lending and router controls

The engine exposes VRAM and cache controls through its line protocol. The native HTTP server exposes the corresponding
routes:

- `POST /v1/vram` with `{"reserve_mib": N}` asks the active engine to keep `N` MiB free; `null` uses the start reserve.
  Support depends on the model and its elastic-cache configuration.
- `POST /v1/cache/clear` clears idle conversation cache state without stopping the engine.
- `POST /v1/trace` requests a trace dump when tracing is enabled.
- `POST /sleep` and `/wake` use the native SLEEP/WAKE path; `POST /load` and `/unload` control model lifecycle.

The native router's `GlobalMemoryArbitrator` handles parked-model eviction and priority. It does not use the removed
Python `ElasticClusterPlanner` or `ResidencyTracker` implementation. Priority and decay are set per model in the config;
see [models and the router](models.md).

## Two 16 GB cards

With `gpu "0,1"` and `gpu-mode "peer"`, each card holds the experts that fit after its weights, prompt buffers, and
`peer-reserve-mib`. The engine reports the resulting placement before loading. Three or more cards are community-tested;
the conformance path is checked on two cards.
