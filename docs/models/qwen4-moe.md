# Qwen4-MoE

> **Architecture compatibility:** This page documents other Qwen4-MoE widths on the built-in `qwen4exp` architecture; the
> released Qwen4-35B-A3B has its own [page](qwen4-35b-a3b.md).

Qwen4-MoE is Hugging Face transformers' `qwen4_moe`: the Qwen4-Exp architecture (Gated DeltaNet and QSA layers, hyper-connections,
per-layer n-gram embeddings, routed experts and a shared one) with the QSA indexer on and widths of its own. A Qwen4-MoE
checkpoint uses the `qwen4exp` architecture and builds with `-DMOENGINE_MODELS=qwen4exp`. The released checkpoint, Qwen4-35B-A3B, has its own [page](qwen4-35b-a3b.md) with its
quality and speed; the other widths below were checked against transformers on small randomly initialized models.

## Checkpoint

MoEngine reads an official Hugging Face `.safetensors` checkpoint directory directly:

```sh
moengine serve /path/to/QWEN4_MOE_DIR
```

## What the engine takes

One binary runs every built shape. The widths that make a shape (hidden size, attention heads, GDN value heads, indexer head width,
expert width, hyper-connection rank) must be one row of the table below together; the load picks the shape from the pack's metadata
and refuses any other, naming the built ones. The kernels that hold those widths as compile-time constants are built once per shape and called through
the active one, so each shape runs the code built for it. The layer count, the expert count and the indexer's budget come from the
pack, as do the top-k (1 to 10) and the hash constants of the n-gram embedding.

| | Qwen4-MoE (transformers defaults) | [Qwen4-35B-A3B](qwen4-35b-a3b.md) |
| --- | --- | --- |
| Width, heads | 2048, 16 | 2048, 16 |
| GDN value heads | 32 | 32 |
| Indexer head width | 256 | 128 |
| Expert width | 512 | 512 |
| Hyper-connection rank | 320 | 256 |
| Experts, top-k | from the pack | 256, 8 (from the pack) |
| GDN output gate | `output_gate_type`, else `hidden_act` (silu) | sigmoid; read from the pack |
| Router top-k normalization | `norm_topk_prob` | yes; read from the pack |
| PLE | none by default; 128-wide rows on the second layer | the second layer, 128-wide rows |

The Qwen4-35B-A3B row is the released checkpoint's config; its indexer kernels are 128-wide and its attention
kernels Qwen4-MoE's 16-head ones. The routers have warp kernels for 512 or 256 experts and 10 or 8 picks, a generic kernel for any other.
The 2048-wide shapes read their hyper-connections with the `hc8` kernels (int8 copies, two launches a read); the fused read, the mid
chain and the other model-specific fast paths stay off for them. The drafter runs at their widths.

## Parity

Parity is measured with the [quality suite](../precision/quality-suite.md): a reference file of top-K log-probabilities from
transformers over random token streams, scored through the serving score path. The reference model is built from the pack's own
dequantized weights, so what is left is the engine's arithmetic. The tiny models have a few layers and experts, at each shape's widths.
