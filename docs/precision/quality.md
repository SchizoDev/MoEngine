# How quality is measured

> **Current model inputs:** Hugging Face `.safetensors` checkpoint directories.
> **Policy:** Core quality checks measure parity (~0 KLD vs official checkpoints); they do not promise bitwise-identical output.
> New lossy or accuracy-trading modes belong in plugins (`include/moengine/plugins/transform_plugin.hpp`), and any existing opt-in
> quantized KV flags or format plugins are strictly off by default and loudly surfaced via startup warnings and `INFO lossy=`.

MoEngine scores a model against a stored full-precision reference, through the decode path that generates tokens.

## The quality suite

Quality is measured with the [quality suite](quality-suite.md): stored BF16 top-K log-probabilities on chat conversations the BF16
model wrote itself, scored through the engine's teacher-forced serve path (or llama.cpp for a GGUF). It reports mean KLD with
percentiles, top-1 agreement, the change in the top token's probability and the PPL ratio, each with a conversation-bootstrap
error bar, and compares two builds on the same rows in a paired mode.

Numerics changes: report these next to the previous build's, with the paired error bar. Bitwise-neutral changes: show
[greedy identity](#greedy-identity).

## Greedy identity

Pin the model's expert placement before comparing runs. Use a fixed `--expert-cache N` and disable model-specific adaptive
placement where the model supports it. For the routed-experts VRAM floor during elastic KV growth, see
`--expert-cache-min-gib` in [configuration](../configuration/index.md#expert-cache-and-memory).

Forced-window identity (the same window width must give the same rows):

```sh
python3 tools/ppl_gate.py --model CHECKPOINT_DIR --architecture other --base BASE.kld --out DIR1 --chunks 20 --t 1 --gpu 0
python3 tools/ppl_gate.py --model CHECKPOINT_DIR --architecture other --base BASE.kld --out DIR7 --chunks 20 --t 7 --gpu 0
python3 tools/ppl_gate.py --diff DIR1/rows.tsv DIR7/rows.tsv
```

MTP on and off, token by token: one engine session per configuration over `--serve`:

```sh
bin/moengine --serve --model MODEL --expert-cache N --max-model-len 8192 --gpu 0 {--spec 0 | --spec 4}
```

After `READY`, `GEN 256 temperature=0 ID,ID,...` on stdin returns `T ID` lines and ends with `DONE`; `QUIT` ends the session. `LH` hash lines on stderr. Compare per position, matching rows by position.

Batch slots against solo requests, one build: each fixture prompt solo, alone in every slot, and all prompts together
with the prompt-to-slot order rotated, token by token against the solo run (drafting off):

```sh
python3 tools/batch_identity.py bin/moengine --model CHECKPOINT_DIR --slots 2,4,8 -- --expert-cache N --gpu 0
```

These examples use the selected model's default KV dtype. If you override it, use a value accepted by that model (`auto` for
NemoChonk, `bf16` for Qwen4, or `bf16` for Muse Glimmer).

A row's bits do not depend on its slot, its place in the window or the window's width, solo or batched. What can differ
is the prompt read: a solo request and a slot may use different prompt paths, so the check uses the same prompt and settings
in both runs.

## Wikitext KLD

The KLD and PPL numbers in the model precision pages come from wikitext KLD: wikitext-2 against a llama.cpp KL-divergence base.
The [quality suite](quality-suite.md) is the preferred method for measuring a model's quality, while wikitext KLD remains valid
for quick checks and reproducing those numbers.

### The gate

`tools/ppl_gate.py` runs the gate offline against a built engine ([commands](#reproduce-the-reference)).

- **Text:** wikitext-2 in 512-token chunks. The first 256 tokens of each chunk are prefilled.
- **Scored rows:** 256 to 510, through the decode path in verify windows of `--t` tokens (default 3). The window tokens are the
  reference text, so the drafter's output is not used.
- **Reference:** a llama.cpp KL-divergence base file (`--base`).
- **KLD** is KL(base || test) over the full vocabulary, from the fp32 log-softmax, summed in double. Base terms at log-probability -16 or
  below are skipped, a tiny underestimate.
- **Reported:** PPL, mean KLD (the tables also give median and p99) and top-1 agreement.
- **Length:** 20 chunks for a quick check. A change to numerics needs 100.
- **Coverage:** the 256-token prefill halves run each model's prompt path for that length; model-specific prompt paths are
  measured separately.
- **Determinism:** two runs of one build match row for row, with the tiers pinned (see [greedy identity](#greedy-identity)).

### The BF16 reference

Every score is against the original model in BF16. Use the model's own BF16 KL-divergence base; a quantized base is not a
reference. The [quality suite](quality-suite.md) is preferred for new paired measurements.

### Reproduce the reference

Create the BF16 base with the model's own llama.cpp settings and pass it to `tools/ppl_gate.py --base FILE`.
