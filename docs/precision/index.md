# Precision and Quality

MoEngine prioritizes **quality over speed** with a **~0 KLD baseline**: default serving matches official Hugging Face checkpoint
dtypes, KV precision, and thinking levels. Core does not promise bitwise-identical output; any lossy or accuracy-trading mode
belongs in a plugin, not in core flags.

Accuracy and runtime parity are verified against full-precision reference checkpoints using the shared
[quality suite](quality-suite.md):

- [NemoChonk Phase 3 Vision](nemochonk-phase3-vision.md): vision encoder precision and parity notes.
- [How quality is measured](quality.md): the suite in brief, greedy identity, and wikitext KLD.
- [Quality suite](quality-suite.md): stored BF16 reference scoring by KLD, top-1, and PPL ratio with conversation-bootstrap error bars, paired A/B, and a smoke slice.
