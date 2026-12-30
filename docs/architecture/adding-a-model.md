# Adding a model

> **Current scope:** The built-in architectures are `qwen4exp`, `nemochonk`, `muse_glimmer`, `hy4flash`, and `inkling2`.

A model lives in `src/models/<arch>/` and `include/moengine/models/<arch>/`. Shared code never names it
(`tools/check_model_layering.sh` checks this).

## What a model writes

- An adapter (`include/moengine/model/adapter.hpp`): validate the file, describe it, make its `LoadedModel`, name its tokens,
  pre-tokenizer and tool-call form. It is `moengine::models::<arch>::make_adapter()`, in the library `model_<arch>`.
- A `ModelSession` with `decode_window`, `prefill_chunk` and the state calls it supports.
  A model whose conversations resume from checkpoints lists its running state in `running_state` (device regions, in a fixed
  order, and a host head) and takes the head back in `running_restored`; the shared engine copies it through page-locked blocks
  (`core/checkpoint_transfer.hpp`) and never reads the model's memory itself.
  A model whose caches hold state that only moves forward - a recurrent state, a conv history - has to restart that state when a read
  starts at `pos == 0`: the engine keeps one session per slot across conversations, and a model that keeps no checkpoints gets no other
  signal that a conversation begins (there is no reset hook on `ModelSession`, and the two calls that could bring a parked conversation
  back - `running_state` and `save_cells` - are the ones such a model declines; serve reads a declined restore as its cue to drop the
  resume and read the prompt from the start, `restore_image` in `src/program/serve/session_engine.cpp`, so `pos == 0` really is where a fresh
  conversation arrives). Skipping it does not corrupt one conversation, only every later one in that slot, so it is a
  perplexity number and not a crash.
  Not every forward-only buffer needs it, only the ones a read takes before it writes, so ask that of each in turn: a cache written at
  every position a window reaches cannot serve a stale row, and neither can a handoff keyed by absolute position that every window
  rewrites.
- A native dialect in `src/program/server/dialect.hpp`, `dialect_templates.cpp`, and `stream_parser.cpp`: prompt rendering,
  output parsing, stop texts, and checkpoint-template detection. Exact Jinja2 and Qwen4 rendering lives in
  `src/program/server/jinja_engine.cpp`; there is no Python dialect registry.

Registering it is two steps: add the id to `MOENGINE_BUILTIN_MODELS` (`cmake/models.cmake`), which adds it to `-DMOENGINE_MODELS`
([building](../building.md#building-only-some-models)) and to the registration in `src/models/builtin.cpp`, and define its
libraries, kernels, and tests in `src/models/<arch>/model.cmake` (auto-included by `moengine_add_enabled_models()`). A build
without `<arch>` compiles none of it.

- **Elastic MoE expert VRAM caches:** Use the shared `core::ElasticExpertCache` (`include/moengine/core/elastic_expert_cache.hpp`)
  and `core::ensure_chunked_vram()` instead of hand-rolling per-model VMM caches.

The router then needs one config entry. Nothing in the server names a model.

Its entry in [catalog.json](../models/catalog.json) states what it supports, under the name its adapter's `model_name` returns:
`type` (`moe` or `dense`), `maxContext` (the trained length), `input` (`text`, `image`, `video`, `audio`), `maxGpus` (the most
cards any `gpu-mode` takes), `expertsInRam`, `pack` (a Hugging Face URL, or `null`) and `guide`.

## Fixtures, flags and loading

- Benchmark token ids go in `data/bench/<arch>`. Quality is measured against a BF16 reference with the [quality suite](../precision/quality-suite.md) (`tools/quality_suite/`; `tools/ppl_gate.py` runs the wikitext KLD gate).
- Flags: `parse_flag` and `finish_flags`. A flag a model lacks is the normal unknown-argument error. Token id flags default to the pack's tokens.
- The start (`ModelAdapter::start`) runs in three steps. The model's `plan` decides and allocates everything, in the order its
  sizing depends on (weights, then what is sized from the memory left: caches, tiers, a peer's prompt stages), and queues every
  range of the file it reads in one `LoadPlan` (`moengine/core/loader.hpp`), with copies of bytes the plan itself places (a second
  home, a stage's image) as memory sources; nothing is placed yet. The start announces the plan's bytes as the one total, places
  them in one unbuffered pass on a thread pool (the ranges bound for a card first, the main card then the others, each streamed
  through small pinned staging; then the ranges bound for RAM; the one bar names the stage and its own part: `loading model
  weights: cuda0 3.1/12.5`, ..., `ram`; each destination's share is summed from the plan and the result line splits the
  total by it: `loaded 76.8GiB 30.1s  cuda0=12.5GiB ram=64.3GiB`), then calls the model's `attach`: what needs the bytes landed (packed forms,
  checks, timing a peer's cards) and the sessions, when nothing was sized after them. A model makes its sessions in
  `plan` instead when a cache or tier sizes itself from the memory they leave. `core/ram_load` allocates and pins the RAM tier:
  `plan` allocates it, the pass gives it its pages as it reads into it, and it is pinned once its reads have landed (in
  `attach`, or as a step of the plan, `LoadPlan::after_reads`, when the pass copies from it), so a start holds no RAM before
  its bytes arrive; a tier sized before that pin leaves the VRAM the pin maps on its card free (`pin_mapping_bytes`);
  a peer's prompt stages take the shared `core::PromptStage` and its start lines (`moengine/core/prompt_stage.hpp`).
- Conversations: `save_cells` and `restore_cells` give the RAM cache tiers what they need.
- Several GPUs: `ModelAdapter::gpu_modes()` states the most cards each `gpu-mode` takes (0: not run; the shared code refuses it before
  the load, listing the modes the model runs). A mode is a hook class the loaded model derives from, like batching:
  `model::PeerHooks` (what a peer holds, its room, what the model does with the shared deal) and `model::SplitHooks` (what each layer
  needs and what each card has; the shared driver cuts by the shares). The model receives `GpuCards` in its `LoadRequest` and writes
  each card's part of the start line; it never prices a mode or picks a cut. Check it with `--diag-gpu-check` against one card ([several GPUs](multi-gpu.md)).
- Slots in one pass through the weights: derive the session from `model::BatchSession`, write its hooks and run the batch
  check, see [batched decoding](batching.md#adding-batching-to-a-model); then back the caches from a KV pool and return the
  slots from `ModelAdapter::pool_slots`, see [continuous batching](continuous.md#porting-a-model).
- A model with its own fast path derives from `serve::Runtime` and `serve::Request`; see `src/models/qwen4exp/`.
- **Dense-stack example:** Muse Glimmer uses `dense::Geometry` and `dense::Weights`
  (`include/moengine/dense/model.hpp`) in `src/models/muse_glimmer/`.
- **Session decorators:** When wrapping an inner `ModelSession` (for example to attach a vision encoder or extra state),
  derive from `model::ForwardingSession` (`include/moengine/model/forwarding_session.hpp`) instead of overriding `ModelSession`
  directly. It forwards every virtual batch, paged-KV, checkpoint, and VMM hook and unwraps nested wrappers in batch calls.
- A Qwen chat model takes the shared pre-tokenizer, tool form and token names (`moengine/program/qwen_forms.hpp`) and the
  native Qwen4 protocol renderer (`src/program/server/jinja_engine.cpp`).
- **Contract checks:** Run `python3 tools/run_quality_gate.py` (which executes `tools/test_architecture_contracts.py`,
  `tools/check_pillars.mjs`, and the layering scripts) and `ctest --test-dir build --output-on-failure -R "server|serve_validate"` before committing.
- Kernels: shared kernels stay in `src/kernels/`. Every new kernel gets a parity test and a microbench line.
