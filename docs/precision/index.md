# Precision and Quality

MoEngine prioritizes **quality over speed** with a **~0 KLD baseline**: default serving matches official Hugging Face checkpoint
dtypes, KV precision, and thinking levels. Core does not promise bitwise-identical output; new lossy or accuracy-trading modes
belong in plugins (`include/moengine/plugins/transform_plugin.hpp`), and any existing opt-in quantized KV flags or format plugins
are strictly off by default, never silently alias, and emit startup warnings plus `INFO lossy=` telemetry.

Accuracy and runtime parity are verified against full-precision reference checkpoints using the shared
[quality suite](quality-suite.md):

- [Precision Audit](audit.md): verifiable 3-tier transform contract, per-model default precision matrix, allowlist accounting, and honest boundaries.
- [NemoChonk Phase 3 Vision](nemochonk-phase3-vision.md): vision encoder precision and parity notes.
- [How quality is measured](quality.md): the suite in brief, greedy identity, and wikitext KLD.
- [Quality suite](quality-suite.md): stored BF16 reference scoring by KLD, top-1, and PPL ratio with conversation-bootstrap error bars, paired A/B, and a smoke slice.
