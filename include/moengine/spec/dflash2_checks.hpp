// include/moengine/spec/dflash2_checks.hpp - host-only validation for DFlash 2 drafter metadata, shapes, and tagged
// weight formats (shared across models).
#pragma once

#include "moengine/core/model_file.hpp"
#include "moengine/kernels/nvfp4_planes.hpp"

#include <cstdint>
#include <initializer_list>
#include <string>

namespace moengine::spec {

/// Tagged device weight format for DFlash 2 projections.
/// - Bf16: checkpoint BF16 loaded verbatim (the default; weights are never silently quantized).
/// - W4A16Nvfp4: explicit opt-in W4A16 NVFP4 projection planes (with Q8 fc/conv), used only when requested.
enum class Dflash2WeightFormat {
    Bf16,
    W4A16Nvfp4,
};

/// Parses `--dflash2-weights` ("bf16" default, or explicit "nvfp4" / "w4a16_nvfp4").
inline Dflash2WeightFormat dflash2_weight_format_of(const std::string& v) {
    if (v == "nvfp4" || v == "w4a16_nvfp4") return Dflash2WeightFormat::W4A16Nvfp4;
    return Dflash2WeightFormat::Bf16;
}

/// Human-readable tag name for logging and diagnostics.
inline const char* dflash2_weight_format_name(Dflash2WeightFormat wf) {
    return wf == Dflash2WeightFormat::W4A16Nvfp4 ? "w4a16_nvfp4" : "bf16";
}

/// A tensor entry of meta.dflash2.tensors holding `bytes` of BF16: its offset when offset and bytes are non-negative
/// integers, bytes matches, the offset is even and the span ends inside the section (no wrap).
inline bool dflash2_span(const core::Json* t, uint64_t bytes, uint64_t section_bytes, uint64_t& off) {
    const core::Json* o = t ? t->get("offset") : nullptr;
    const core::Json* b = t ? t->get("bytes") : nullptr;
    const auto whole = [](const core::Json* v) { return v != nullptr && v->type == core::Json::Type::Int && !v->neg; };
    if (!whole(o) || !whole(b) || b->u64() != bytes || o->u64() % 2 != 0 || o->u64() > section_bytes ||
        b->u64() > section_bytes - o->u64())
        return false;
    off = o->u64();
    return true;
}

/// Whether a rows x K projection can be rounded for the window gemm: K a multiple of the format's chunk `chunk` (itself
/// a multiple of Q8_0's 32), and for NVFP4 rows in whole 128-row tiles.
inline bool dflash2_roundable(int64_t rows, int64_t K, int chunk, bool nvfp4) {
    return rows > 0 && K > 0 && chunk > 0 && K % chunk == 0 && (!nvfp4 || kernels::nvfp4p::fits(rows, K));
}

/// Whether a target layer index from metadata is a valid non-negative integer in a model of `n_layers`, checked on the
/// parsed magnitude before narrowing. When `allow_last` is true (default, e.g. post-block readout taps), valid indices
/// are `[0, n_layers - 1]`. When `allow_last` is false (next-layer-input taps), valid indices are `[0, n_layers - 2]`.
inline bool dflash2_target_ok(const core::Json& x, int64_t n_layers, bool allow_last = true) {
    if (x.type != core::Json::Type::Int || x.neg) return false;
    if (allow_last) return n_layers >= 1 && x.u < (uint64_t) n_layers;
    return n_layers > 1 && x.u < (uint64_t) (n_layers - 1);
}

/// The most rows a drafter projection, a convolution or the selector may have, and the most positions its window may
/// hold: far past any drafter, and small enough that every call's tile and chunk counts (summed over a call's matrices)
/// stay inside the window gemm's int arithmetic.
constexpr int64_t kDflash2MaxRows = int64_t(1) << 20;
/// The most values a drafter product's K (fc's: the width times the taps) may have.
constexpr int64_t kDflash2MaxK = int64_t(1) << 24;
/// Maximum supported grouped dynamic convolution kernel size.
constexpr int64_t kDflash2MaxConvKernel = 16;

/// Whether the drafter's shapes are inside the planner's and the window gemm's limits, whatever its section holds: every
/// dimension positive, q's, k's and v's rows, ff, the convolutions' rows (`2 * conv_kernel * (n_embd / conv_group)`),
/// the selector's rank and the window at most kDflash2MaxRows, and fc's K at most kDflash2MaxK.
inline bool dflash2_shapes_bounded(int64_t n_embd, int64_t n_head, int64_t n_kv, int64_t head_dim, int64_t ff,
                                   int64_t conv_group, int64_t n_targets, int64_t rank, int64_t window,
                                   int64_t conv_kernel = 2) {
    for (int64_t v : {n_embd, n_head, n_kv, head_dim, ff, conv_group, n_targets, rank, window, conv_kernel})
        if (v < 1 || v > kDflash2MaxK) return false;
    if (conv_kernel > kDflash2MaxConvKernel) return false;
    if (n_embd % conv_group != 0) return false;
    const int64_t m = kDflash2MaxRows;
    const int64_t conv_rows = 2 * conv_kernel * (n_embd / conv_group);
    return n_head <= m / head_dim && n_kv <= m / head_dim && ff <= m && conv_rows <= m && rank <= m &&
           window <= m && n_embd <= m && n_targets <= kDflash2MaxK / n_embd;
}

/// Whether the drafter's projections, in BF16 as stored, fit in its section of `section_bytes`: every dimension positive
/// and the bytes of the layers' q, k, v, o, gate, up, down and both convolutions plus fc no more than `section_bytes`.
inline bool dflash2_shapes_fit(int64_t n_embd, int64_t layers, int64_t n_head, int64_t n_kv, int64_t head_dim, int64_t ff,
                               int64_t conv_group, int64_t n_targets, uint64_t section_bytes, int64_t conv_kernel = 2) {
    for (int64_t v : {n_embd, layers, n_head, n_kv, head_dim, ff, conv_group, n_targets, conv_kernel})
        if (v < 1) return false;
    if (conv_kernel > kDflash2MaxConvKernel) return false;
    if (n_embd % conv_group != 0) return false;
    const auto mul = [](uint64_t a, uint64_t b) { return a != 0 && b > UINT64_MAX / a ? UINT64_MAX : a * b; };
    const auto add = [](uint64_t a, uint64_t b) { return b > UINT64_MAX - a ? UINT64_MAX : a + b; };
    const uint64_t N = (uint64_t) n_embd;
    const uint64_t aq = mul((uint64_t) n_head, (uint64_t) head_dim);
    const uint64_t kv = mul((uint64_t) n_kv, (uint64_t) head_dim);
    const uint64_t conv = mul(2ull * (uint64_t) conv_kernel, N / (uint64_t) conv_group);
    // rows of one layer's projections, each of K = n_embd but o's (K = aq) and down's (K = ff): as rows x n_embd, the same
    const uint64_t rows = add(add(mul(aq, 2), mul(kv, 2)), add(mul((uint64_t) ff, 3), mul(conv, 2)));
    const uint64_t bytes =
        add(mul(mul(mul(rows, N), 2), (uint64_t) layers), mul(mul(mul(N, N), (uint64_t) n_targets), 2));
    return bytes <= section_bytes;
}

}  // namespace moengine::spec
