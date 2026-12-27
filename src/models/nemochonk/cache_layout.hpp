#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::models::nemochonk {

// Versioned header stored in RunningState::head so a checkpoint from another layout is refused before its device
// regions are restored (the engine checks the total size too, but the layout can change without changing the size).
struct CacheStateHead {
    uint32_t magic = 0x4e4d434bu;  // 'NMCK'
    uint32_t version = 2;
    int64_t pos = 0;
    uint64_t conv_bytes = 0;
    uint64_t ssm_bytes = 0;
    uint64_t h_last_bytes = 0;
};
static_assert(sizeof(CacheStateHead) == 40, "CacheStateHead layout");

// 2: per-128-element pow2-scaled FP8 E4M3 KV (528 B/row) and indexer K (132 B/row) for both main DSA and MTP layers
// by default (matching upstream vLLM global cache_config); BF16 KV (1024 B/row) when --kv-cache-dtype bf16 is set.
constexpr int kCacheCellFormat = 2;

struct RunningStateLayout {
    size_t conv_bytes = 0;
    size_t ssm_bytes = 0;
    size_t h_last_bytes = 0;
};

inline RunningStateLayout running_state_layout(int n_gdp, int conv_channels, int conv_kernel, int n_v_heads,
                                               int v_head_dim, int qk_head_dim, int dim = 0) {
    RunningStateLayout l;
    const int hist = conv_kernel > 0 ? conv_kernel - 1 : 0;
    l.conv_bytes = static_cast<size_t>(n_gdp) * static_cast<size_t>(conv_channels) * static_cast<size_t>(hist) *
                   sizeof(float);
    l.ssm_bytes = static_cast<size_t>(n_gdp) * static_cast<size_t>(n_v_heads) * static_cast<size_t>(v_head_dim) *
                  static_cast<size_t>(qk_head_dim) * sizeof(float);
    l.h_last_bytes = dim > 0 ? static_cast<size_t>(dim) * sizeof(float) : 0;
    return l;
}

inline constexpr int kDsaFp8ScaleGroup = 128;

#ifdef __CUDACC__
#define NEMOCHONK_HOST_DEVICE __host__ __device__
#else
#define NEMOCHONK_HOST_DEVICE
#endif

/// Bytes of one unified DSA KV row. FP8: K codes [head_dim], V codes [head_dim], then one fp32 pow2 scale per
/// 128-element group of K followed by one per group of V (256 + 256 + 16 = 528 for head_dim 256). BF16: K then V,
/// two bytes each (512 + 512 = 1024 for head_dim 256), with no scales.
NEMOCHONK_HOST_DEVICE inline constexpr size_t dsa_kv_row_bytes(int head_dim, bool bf16_kv) {
    if (head_dim <= 0) return 0;
    if (bf16_kv) return static_cast<size_t>(head_dim) * 4;
    const int groups = (head_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
    return static_cast<size_t>(2 * head_dim) + static_cast<size_t>(2 * groups) * sizeof(float);
}

/// Bytes of one indexer key row. FP8: E4M3 codes [idx_dim], then one fp32 pow2 scale per 128-element group (128 + 4 = 132
/// for idx_dim 128). BF16: raw BF16 [idx_dim] (256 for idx_dim 128), with no scales.
NEMOCHONK_HOST_DEVICE inline constexpr size_t dsa_idx_row_bytes(int idx_dim, bool bf16_idx = false) {
    if (idx_dim <= 0) return 0;
    if (bf16_idx) return static_cast<size_t>(idx_dim) * 2;
    const int groups = (idx_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
    return static_cast<size_t>(idx_dim) + static_cast<size_t>(groups) * sizeof(float);
}

inline constexpr size_t kDsaFp8KvRowBytes = dsa_kv_row_bytes(256, false);    // 528
inline constexpr size_t kDsaBf16KvRowBytes = dsa_kv_row_bytes(256, true);    // 1024
inline constexpr size_t kDsaIdxRowBytes = dsa_idx_row_bytes(128, false);     // 132
inline constexpr size_t kDsaBf16IdxRowBytes = dsa_idx_row_bytes(128, true);  // 256

/// One cell of a DSA layer holds its KV row and its indexer key row.
NEMOCHONK_HOST_DEVICE inline constexpr size_t dsa_cell_bytes(int head_dim, int idx_dim, bool bf16_kv = false,
                                                             bool bf16_idx = false) {
    return dsa_kv_row_bytes(head_dim, bf16_kv) + dsa_idx_row_bytes(idx_dim, bf16_idx);
}

#ifdef __CUDACC__
#undef NEMOCHONK_HOST_DEVICE
#endif

inline size_t cells_bytes_for(int n_dsa, int n_mtp_layers, int64_t positions, int head_dim, int idx_dim,
                              bool main_bf16_kv = false, bool mtp_bf16_kv = false, bool main_bf16_idx = false,
                              bool mtp_bf16_idx = false) {
    if (positions <= 0) return 0;
    const size_t main_cell = dsa_cell_bytes(head_dim, idx_dim, main_bf16_kv, main_bf16_idx);
    const size_t mtp_cell = dsa_cell_bytes(head_dim, idx_dim, mtp_bf16_kv, mtp_bf16_idx);
    return static_cast<size_t>(positions) *
           (static_cast<size_t>(n_dsa) * main_cell + static_cast<size_t>(n_mtp_layers) * mtp_cell);
}

}  // namespace moengine::models::nemochonk
