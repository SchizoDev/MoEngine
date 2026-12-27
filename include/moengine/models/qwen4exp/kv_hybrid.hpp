// include/moengine/models/qwen4exp/kv_hybrid.hpp - per-attention-layer KV precision (`--kv-hybrid`).
//
// `--kv` gives every QSA layer one format.  At 256K that is the wrong trade: the first and last attention layers carry
// most of the fidelity a long context needs (the attention sink, and the layers whose output the head reads), while the
// middle ones hold the bulk of the cells.  `--kv-hybrid` names a format per attention layer, so the sensitive layers
// stay INT8 (unrotated codes - the scores are exact - 1,056 B/cell) while the bulk runs NVFP4 (rotated 4-bit codes,
// 576 B/cell), and the byte budget follows the plan instead of assuming one format.
//
// THE SPEC (`--kv-hybrid <spec>`).  Ordinals count ATTENTION layers, not model layers: 0 is the model's first
// full-attention layer (model layer `qsa_interval - 1`), and `-1` is the last.
//
//   off                    every layer `--kv`'s format (the default; the old behaviour byte for byte)
//   auto                   the first two and the last two attention layers INT8, the bulk NVFP4
//   RULES                  `;`-separated `RANGE[:FORMAT]`, a rule naming several ranges with commas
//     RANGE                a layer (`3`), a range (`0-1`, `-2--1`, `3..5`, `0-1,-2--1`), or `*`
//     FORMAT               fp16 | int8 | nvfp4 (short forms f16, i8, fp4)
//
// An explicit rule fills the layers it names, in the order written (a later rule wins an overlap).  A `*` rule is the
// DEFAULT for the layers no explicit rule names, wherever it stands - so `0-1,-2--1:int8;*:nvfp4` is `auto` spelled
// out.  A layer no rule names at all keeps `--kv`'s format, which makes a partial spec (`3-8:int8` beside `--kv
// nvfp4`) a refinement of the existing flag rather than a replacement, and `off` (the default) a no-op.
#pragma once

#include "moengine/models/qwen4exp/kernels/kv_q4.hpp"
#include "moengine/models/qwen4exp/kernels/kv_q8.hpp"
#include "moengine/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::models::qwen4exp {

/// One attention layer's K/V storage format: what `--kv fp16`, `--kv int8` and `--kv nvfp4` select for every layer.
enum class KvPrecision : uint8_t {
    Fp16 = 0,   ///< fp16 pools: 2,048 B/cell (2 KV heads x 256 dims x K and V x 2)
    Int8 = 1,   ///< INT8 codes + one FP16 scale per 64: 1,056 B/cell
    Nvfp4 = 2,  ///< NVFP4 (E2M1 + E4M3/16) after the Hadamard rotation: 576 B/cell
    Bf16 = 3,   ///< bf16 pools: 2,048 B/cell (full FP32 dynamic range, faithful Qwen4 default)
};

/// The format `--kv` names.  `k8v4`/`k8v5` split K and V, so they have no single-format equivalent and report `Fp16`
/// (they refuse `--kv-hybrid`; see cli::validate_kv_streaming).
/// Strict parser for `--kv-cache-dtype` / `--kv` base precision under `--kv-hybrid`: rejects unknown/unsupported values
/// (including `fp8`, `k8v4`, `k8v5`) instead of silently mapping to `Fp16`.
bool parse_kv_precision_flag(const std::string& kv, KvPrecision& out, std::string& err);
KvPrecision kv_precision_of_flag(const std::string& kv);
/// `bf16`, `fp16`, `int8` or `nvfp4`.
const char* kv_precision_name(KvPrecision p);

/// A resolved plan: one precision per attention layer, in attention-layer order.
struct KvHybridPolicy {
    std::string spec = "off";          ///< the spec as given, for the log
    std::vector<KvPrecision> layers;   ///< one entry per attention layer; empty: off (`--kv` everywhere)

    bool off() const { return layers.empty(); }
    /// The format of attention layer `ordinal`; `fallback` when the plan is off or the ordinal is out of range.
    KvPrecision at(int64_t ordinal, KvPrecision fallback = KvPrecision::Fp16) const {
        return ordinal >= 0 && ordinal < (int64_t) layers.size() ? layers[(size_t) ordinal] : fallback;
    }
    /// How many layers the plan gives `p`.
    int64_t count(KvPrecision p) const;
    /// How many distinct formats the plan holds (0 when off, 1 for a uniform spec).
    int64_t distinct() const;
};

/// Parse and resolve `spec` for a model of `n_qsa_layers` attention layers.  `base` is `--kv`'s format: what a layer no
/// rule names keeps.  False with `err` (one line, no trailing period) for a malformed or out-of-range spec, so a bad
/// spec is a start-time refusal and never a silently different plan.
bool parse_kv_hybrid(const std::string& spec, int64_t n_qsa_layers, KvPrecision base, KvHybridPolicy& out,
                     std::string& err);

/// The K/V pool bytes one position of one attention layer takes in `p`: K codes and scales plus V codes and scales.
/// Exact, and the indexer's pooled key (format-independent) is deliberately not counted here.
uint64_t kv_precision_bytes_per_cell(const moengine::kernels::QsaShapes& s, KvPrecision p);
/// The same summed over every attention layer: the per-position K/V footprint of the whole main model.
uint64_t kv_hybrid_bytes_per_cell(const moengine::kernels::QsaShapes& s, const KvHybridPolicy& policy);
/// `n_qsa_layers` layers all at `p`, per position: the `--kv`-only baseline the summary compares a plan against.
uint64_t kv_uniform_bytes_per_cell(const moengine::kernels::QsaShapes& s, int64_t n_qsa_layers, KvPrecision p);
/// The pool bytes `cells` positions take over every layer: whole pages of `page_size` cells (as the pools are paged)
/// plus the 64-byte header `kv_pool_bytes` adds per layer.  This is the number a VRAM plan must use for a hybrid run.
uint64_t kv_hybrid_pool_bytes_for(const moengine::kernels::QsaShapes& s, const KvHybridPolicy& policy, int64_t cells);
/// One line for the startup log: `auto: 12 attention layers (4 int8, 8 nvfp4), 8832 B/cell vs fp16 24576`.
std::string kv_hybrid_summary(const moengine::kernels::QsaShapes& s, const KvHybridPolicy& policy);

}  // namespace moengine::models::qwen4exp
