// src/models/inkling2/direct_checkpoint.cpp - Direct .safetensors loader and bit-exact NVFP4/MXFP8 expert repacker
// for Inkling 2 Mini (thinkingmachines/Inkling-2-Mini). Authored by Gemini (Antigravity).
#include "moengine/models/inkling2/direct_checkpoint.hpp"

#include "moengine/safetensors/quant_pack.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>

namespace moengine::models::inkling2 {
namespace {

namespace st = moengine::safetensors;

std::shared_ptr<const std::vector<uint8_t>> bytes_of(const std::string& s) {
    return std::make_shared<const std::vector<uint8_t>>(s.begin(), s.end());
}

inline uint64_t round_up_u64(uint64_t v, uint64_t align) {
    return (v + align - 1ull) / align * align;
}

bool read_tensor_slice(const std::string& path, uint64_t base_off, uint64_t rel_off, uint64_t nbytes,
                       void* dst, std::string& err) {
    return st::stream_tensor_dontneed(path, base_off + rel_off, static_cast<size_t>(nbytes), dst, err);
}

bool repack_nvfp4_layer_expert(const st::ShardIndex& index, int layer, int expert_id, const Inkling2Meta& meta,
                               uint8_t* dst_blob, std::vector<uint8_t>& c13_buf, std::vector<uint8_t>& s13_buf,
                               std::vector<uint8_t>& c2_buf, std::vector<uint8_t>& s2_buf, std::string& err) {
    const int E = meta.n_routed_experts;
    const int H = meta.hidden_size;
    const int F = meta.intermediate_size;
    const std::string p = "model.llm.layers." + std::to_string(layer) + ".mlp.experts.";

    std::string p_w13, p_s13, p_a13, p_d13, p_w2, p_s2, p_a2, p_d2;
    const st::TensorEntry* ew13 = index.find(p + "w13_weight", &p_w13);
    const st::TensorEntry* es13 = index.find(p + "w13_weight_scale", &p_s13);
    const st::TensorEntry* ea13 = index.find(p + "w13_weight_amax", &p_a13);
    const st::TensorEntry* ed13 = index.find(p + "w13_weight_outer_scale_denominator", &p_d13);
    const st::TensorEntry* ew2 = index.find(p + "w2_weight", &p_w2);
    const st::TensorEntry* es2 = index.find(p + "w2_weight_scale", &p_s2);
    const st::TensorEntry* ea2 = index.find(p + "w2_weight_amax", &p_a2);
    const st::TensorEntry* ed2 = index.find(p + "w2_weight_outer_scale_denominator", &p_d2);

    if (!ew13 || !es13 || !ea13 || !ed13 || !ew2 || !es2 || !ea2 || !ed2) {
        err = "inkling2: missing NVFP4 expert tensors on layer " + std::to_string(layer);
        return false;
    }
    if (ew13->dtype != st::Dtype::U8 || es13->dtype != st::Dtype::F8_E4M3 ||
        ew2->dtype != st::Dtype::U8 || es2->dtype != st::Dtype::F8_E4M3 ||
        ea13->dtype != st::Dtype::F32 || ed13->dtype != st::Dtype::F32 ||
        ea2->dtype != st::Dtype::F32 || ed2->dtype != st::Dtype::F32) {
        err = "inkling2: unexpected NVFP4 expert dtype on layer " + std::to_string(layer) + " (zero on-load PTQ)";
        return false;
    }

    const uint64_t w13_exp_bytes = static_cast<uint64_t>(2 * F) * static_cast<uint64_t>(H / 2);
    const uint64_t s13_exp_bytes = static_cast<uint64_t>(2 * F) * static_cast<uint64_t>(H / st::kNvfp4Sub);
    const uint64_t w2_exp_bytes = static_cast<uint64_t>(H) * static_cast<uint64_t>(F / 2);
    const uint64_t s2_exp_bytes = static_cast<uint64_t>(H) * static_cast<uint64_t>(F / st::kNvfp4Sub);
    if (ew13->nbytes() != static_cast<uint64_t>(E) * w13_exp_bytes ||
        es13->nbytes() != static_cast<uint64_t>(E) * s13_exp_bytes ||
        ew2->nbytes() != static_cast<uint64_t>(E) * w2_exp_bytes ||
        es2->nbytes() != static_cast<uint64_t>(E) * s2_exp_bytes ||
        ea13->nbytes() != static_cast<uint64_t>(E) * 4ull || ed13->nbytes() != 4ull ||
        ea2->nbytes() != static_cast<uint64_t>(E) * 4ull || ed2->nbytes() != 4ull) {
        err = "inkling2: NVFP4 expert tensor byte-size mismatch on layer " + std::to_string(layer);
        return false;
    }

    c13_buf.resize(static_cast<size_t>(w13_exp_bytes));
    s13_buf.resize(static_cast<size_t>(s13_exp_bytes));
    c2_buf.resize(static_cast<size_t>(w2_exp_bytes));
    s2_buf.resize(static_cast<size_t>(s2_exp_bytes));

    const uint64_t eid = static_cast<uint64_t>(expert_id);
    float amax13 = 0.0f, denom13 = 0.0f, amax2 = 0.0f, denom2 = 0.0f;
    if (!read_tensor_slice(p_w13, ew13->file_offset, eid * w13_exp_bytes, w13_exp_bytes, c13_buf.data(), err) ||
        !read_tensor_slice(p_s13, es13->file_offset, eid * s13_exp_bytes, s13_exp_bytes, s13_buf.data(), err) ||
        !read_tensor_slice(p_a13, ea13->file_offset, eid * 4ull, 4ull, &amax13, err) ||
        !read_tensor_slice(p_d13, ed13->file_offset, 0ull, 4ull, &denom13, err) ||
        !read_tensor_slice(p_w2, ew2->file_offset, eid * w2_exp_bytes, w2_exp_bytes, c2_buf.data(), err) ||
        !read_tensor_slice(p_s2, es2->file_offset, eid * s2_exp_bytes, s2_exp_bytes, s2_buf.data(), err) ||
        !read_tensor_slice(p_a2, ea2->file_offset, eid * 4ull, 4ull, &amax2, err) ||
        !read_tensor_slice(p_d2, ed2->file_offset, 0ull, 4ull, &denom2, err)) {
        return false;
    }

    for (uint8_t sc : s13_buf) {
        if ((sc & 0x80u) != 0u || sc == 0x7Fu) {
            err = "inkling2: invalid NVFP4 E4M3 scale byte in w13 layer " + std::to_string(layer);
            return false;
        }
    }
    for (uint8_t sc : s2_buf) {
        if ((sc & 0x80u) != 0u || sc == 0x7Fu) {
            err = "inkling2: invalid NVFP4 E4M3 scale byte in w2 layer " + std::to_string(layer);
            return false;
        }
    }

    const float s_gu = amax13 / denom13;
    const float s_d = amax2 / denom2;
    if (!std::isfinite(s_gu) || s_gu <= 0.0f || !std::isfinite(s_d) || s_d <= 0.0f) {
        err = "inkling2: non-finite or non-positive NVFP4 outer scale on layer " + std::to_string(layer) +
              " expert " + std::to_string(expert_id);
        return false;
    }

    const uint64_t rb_h = st::nvfp4_row_bytes(H);
    const uint64_t rb_f = st::nvfp4_row_bytes(F);
    const uint64_t gu_bytes = static_cast<uint64_t>(F) * rb_h;
    const uint64_t down_bytes = static_cast<uint64_t>(H) * rb_f;

    uint8_t* dst_gate = dst_blob;
    uint8_t* dst_up = dst_blob + gu_bytes;
    uint8_t* dst_down = dst_blob + 2ull * gu_bytes;

    // Official checkpoint interleaves w13 rows: even rows = gate, odd rows = up.
    const size_t c13_row = static_cast<size_t>(H / 2);
    const size_t s13_row = static_cast<size_t>(H / st::kNvfp4Sub);
    for (int r = 0; r < F; ++r) {
        const size_t g_row = static_cast<size_t>(2 * r);
        const size_t u_row = static_cast<size_t>(2 * r + 1);
        st::nvfp4_repack_row(c13_buf.data() + g_row * c13_row, s13_buf.data() + g_row * s13_row, H,
                             dst_gate + static_cast<uint64_t>(r) * rb_h);
        st::nvfp4_repack_row(c13_buf.data() + u_row * c13_row, s13_buf.data() + u_row * s13_row, H,
                             dst_up + static_cast<uint64_t>(r) * rb_h);
    }

    const size_t c2_row = static_cast<size_t>(F / 2);
    const size_t s2_row = static_cast<size_t>(F / st::kNvfp4Sub);
    for (int r = 0; r < H; ++r) {
        st::nvfp4_repack_row(c2_buf.data() + static_cast<size_t>(r) * c2_row,
                             s2_buf.data() + static_cast<size_t>(r) * s2_row, F,
                             dst_down + static_cast<uint64_t>(r) * rb_f);
    }

    const uint64_t tail_off = direct_nvfp4_tail_offset(meta);
    const uint64_t blob_b = direct_nvfp4_blob_bytes(meta);
    const uint64_t payload_end = 2ull * gu_bytes + down_bytes;
    if (tail_off > payload_end) {
        std::memset(dst_blob + payload_end, 0, static_cast<size_t>(tail_off - payload_end));
    }
    const float tail[4] = {s_gu, s_gu, s_d, 0.0f};
    std::memcpy(dst_blob + tail_off, tail, sizeof(tail));
    if (blob_b > tail_off + sizeof(tail)) {
        std::memset(dst_blob + tail_off + sizeof(tail), 0, static_cast<size_t>(blob_b - (tail_off + sizeof(tail))));
    }
    return true;
}

bool repack_mxfp8_layer_expert(const st::ShardIndex& index, int layer, int expert_id, const Inkling2Meta& meta,
                               uint8_t* dst_blob, std::vector<uint8_t>& c13_buf, std::vector<uint8_t>& s13_buf,
                               std::vector<uint8_t>& c2_buf, std::vector<uint8_t>& s2_buf, std::string& err) {
    const int E = meta.n_routed_experts;
    const int H = meta.hidden_size;
    const int F = meta.intermediate_size;
    const std::string p = "model.llm.layers." + std::to_string(layer) + ".mlp.experts.";

    std::string p_w13, p_s13, p_w2, p_s2;
    const st::TensorEntry* ew13 = index.find(p + "w13_weight", &p_w13);
    const st::TensorEntry* es13 = index.find(p + "w13_weight_scale", &p_s13);
    const st::TensorEntry* ew2 = index.find(p + "w2_weight", &p_w2);
    const st::TensorEntry* es2 = index.find(p + "w2_weight_scale", &p_s2);

    if (!ew13 || !es13 || !ew2 || !es2) {
        err = "inkling2: missing MXFP8 expert tensors on layer " + std::to_string(layer);
        return false;
    }
    if (ew13->dtype != st::Dtype::F8_E4M3 || es13->dtype != st::Dtype::U8 ||
        ew2->dtype != st::Dtype::F8_E4M3 || es2->dtype != st::Dtype::U8) {
        err = "inkling2: unexpected MXFP8 expert dtype on layer " + std::to_string(layer) + " (zero on-load PTQ)";
        return false;
    }

    const uint64_t w13_exp_bytes = static_cast<uint64_t>(2 * F) * static_cast<uint64_t>(H);
    const uint64_t s13_exp_bytes = static_cast<uint64_t>(2 * F) * static_cast<uint64_t>(H / st::kMxfp8Sub);
    const uint64_t w2_exp_bytes = static_cast<uint64_t>(H) * static_cast<uint64_t>(F);
    const uint64_t s2_exp_bytes = static_cast<uint64_t>(H) * static_cast<uint64_t>(F / st::kMxfp8Sub);
    if (ew13->nbytes() != static_cast<uint64_t>(E) * w13_exp_bytes ||
        es13->nbytes() != static_cast<uint64_t>(E) * s13_exp_bytes ||
        ew2->nbytes() != static_cast<uint64_t>(E) * w2_exp_bytes ||
        es2->nbytes() != static_cast<uint64_t>(E) * s2_exp_bytes) {
        err = "inkling2: MXFP8 expert tensor byte-size mismatch on layer " + std::to_string(layer);
        return false;
    }

    c13_buf.resize(static_cast<size_t>(w13_exp_bytes));
    s13_buf.resize(static_cast<size_t>(s13_exp_bytes));
    c2_buf.resize(static_cast<size_t>(w2_exp_bytes));
    s2_buf.resize(static_cast<size_t>(s2_exp_bytes));

    const uint64_t eid = static_cast<uint64_t>(expert_id);
    if (!read_tensor_slice(p_w13, ew13->file_offset, eid * w13_exp_bytes, w13_exp_bytes, c13_buf.data(), err) ||
        !read_tensor_slice(p_s13, es13->file_offset, eid * s13_exp_bytes, s13_exp_bytes, s13_buf.data(), err) ||
        !read_tensor_slice(p_w2, ew2->file_offset, eid * w2_exp_bytes, w2_exp_bytes, c2_buf.data(), err) ||
        !read_tensor_slice(p_s2, es2->file_offset, eid * s2_exp_bytes, s2_exp_bytes, s2_buf.data(), err)) {
        return false;
    }

    for (uint8_t sc : s13_buf) {
        if (sc == 255u) {
            err = "inkling2: NaN UE8M0 scale (255) in MXFP8 w13 layer " + std::to_string(layer);
            return false;
        }
    }
    for (uint8_t sc : s2_buf) {
        if (sc == 255u) {
            err = "inkling2: NaN UE8M0 scale (255) in MXFP8 w2 layer " + std::to_string(layer);
            return false;
        }
    }
    for (uint8_t c : c13_buf) {
        if ((c & 0x7Fu) == 0x7Fu) {
            err = "inkling2: NaN E4M3 code in MXFP8 w13 layer " + std::to_string(layer);
            return false;
        }
    }
    for (uint8_t c : c2_buf) {
        if ((c & 0x7Fu) == 0x7Fu) {
            err = "inkling2: NaN E4M3 code in MXFP8 w2 layer " + std::to_string(layer);
            return false;
        }
    }

    const uint64_t rb_h = st::mxfp8_row_bytes(H);
    const uint64_t rb_f = st::mxfp8_row_bytes(F);
    const uint64_t gu_bytes = static_cast<uint64_t>(F) * rb_h;
    const uint64_t down_bytes = static_cast<uint64_t>(H) * rb_f;

    uint8_t* dst_gate = dst_blob;
    uint8_t* dst_up = dst_blob + gu_bytes;
    uint8_t* dst_down = dst_blob + 2ull * gu_bytes;

    const size_t c13_row = static_cast<size_t>(H);
    const size_t s13_row = static_cast<size_t>(H / st::kMxfp8Sub);
    for (int r = 0; r < F; ++r) {
        const size_t g_row = static_cast<size_t>(2 * r);
        const size_t u_row = static_cast<size_t>(2 * r + 1);
        st::mxfp8_repack_row(c13_buf.data() + g_row * c13_row, s13_buf.data() + g_row * s13_row, H,
                             dst_gate + static_cast<uint64_t>(r) * rb_h);
        st::mxfp8_repack_row(c13_buf.data() + u_row * c13_row, s13_buf.data() + u_row * s13_row, H,
                             dst_up + static_cast<uint64_t>(r) * rb_h);
    }

    const size_t c2_row = static_cast<size_t>(F);
    const size_t s2_row = static_cast<size_t>(F / st::kMxfp8Sub);
    for (int r = 0; r < H; ++r) {
        st::mxfp8_repack_row(c2_buf.data() + static_cast<size_t>(r) * c2_row,
                             s2_buf.data() + static_cast<size_t>(r) * s2_row, F,
                             dst_down + static_cast<uint64_t>(r) * rb_f);
    }

    const uint64_t blob_b = direct_mxfp8_blob_bytes(meta);
    const uint64_t payload_end = 2ull * gu_bytes + down_bytes;
    if (blob_b > payload_end) {
        std::memset(dst_blob + payload_end, 0, static_cast<size_t>(blob_b - payload_end));
    }
    return true;
}

// Blackwell TMA (`cp.async.bulk` in native_gu_stream_kernel / native_down_stream_kernel) cannot span
// two distinct `cuMemMap` physical VMM allocations. Choose a 128-byte-aligned slot stride that divides
// a 2 MiB-granular VMM extent step (32..80 MiB) evenly with minimal padding (~2%) so no expert blob
// ever straddles an extent boundary even under elastic shrink/regrow.
void tma_safe_slot_and_extent(uint64_t raw_bytes, uint64_t& out_slot, uint64_t& out_extent) {
    constexpr uint64_t kGran = 2ull << 20;
    if (raw_bytes < (1ull << 20)) {
        out_slot = round_up_u64(raw_bytes, 128ull);
        out_extent = 32ull << 20;
        return;
    }
    uint64_t best_slot = 0;
    uint64_t best_ext = 0;
    uint64_t best_waste = UINT64_MAX;
    for (uint64_t m = 16; m <= 40; ++m) {
        const uint64_t ext = m * kGran;
        const uint64_t max_k = ext / raw_bytes;
        for (uint64_t k = max_k; k >= 1; --k) {
            if ((ext % k) != 0) continue;
            const uint64_t slot = ext / k;
            if (slot < raw_bytes || (slot % 128ull) != 0) continue;
            const uint64_t waste = slot - raw_bytes;
            if (waste < best_waste || (waste == best_waste && ext < best_ext)) {
                best_waste = waste;
                best_slot = slot;
                best_ext = ext;
            }
            break;
        }
    }
    if (best_slot == 0) {
        best_slot = round_up_u64(raw_bytes, kGran);
        best_ext = std::max<uint64_t>(32ull << 20, best_slot);
    }
    out_slot = best_slot;
    out_extent = best_ext;
}

}  // namespace

uint64_t direct_nvfp4_tail_offset(const Inkling2Meta& meta) {
    const uint64_t gu = static_cast<uint64_t>(meta.intermediate_size) * st::nvfp4_row_bytes(meta.hidden_size);
    const uint64_t dn = static_cast<uint64_t>(meta.hidden_size) * st::nvfp4_row_bytes(meta.intermediate_size);
    return 2ull * gu + dn;
}

uint64_t direct_nvfp4_blob_bytes(const Inkling2Meta& meta) {
    const uint64_t raw = round_up_u64(direct_nvfp4_tail_offset(meta) + 16ull, 144ull);
    uint64_t slot = 0, ext = 0;
    tma_safe_slot_and_extent(raw, slot, ext);
    return slot;
}

uint64_t direct_nvfp4_extent_step(const Inkling2Meta& meta) {
    const uint64_t raw = round_up_u64(direct_nvfp4_tail_offset(meta) + 16ull, 144ull);
    uint64_t slot = 0, ext = 0;
    tma_safe_slot_and_extent(raw, slot, ext);
    return ext;
}

uint64_t direct_nvfp4_layer_bytes(const Inkling2Meta& meta) {
    return static_cast<uint64_t>(meta.n_routed_experts) * direct_nvfp4_blob_bytes(meta);
}

uint64_t direct_nvfp4_arena_bytes(const Inkling2Meta& meta) {
    return static_cast<uint64_t>(meta.n_nvfp4_layers) * direct_nvfp4_layer_bytes(meta);
}

std::vector<uint64_t> direct_nvfp4_layer_bounds(const Inkling2Meta& meta) {
    std::vector<uint64_t> bounds;
    bounds.reserve(static_cast<size_t>(meta.n_nvfp4_layers) + 1);
    const uint64_t lb = direct_nvfp4_layer_bytes(meta);
    for (int i = 0; i <= meta.n_nvfp4_layers; ++i) bounds.push_back(static_cast<uint64_t>(i) * lb);
    return bounds;
}

uint64_t direct_mxfp8_blob_bytes(const Inkling2Meta& meta) {
    const uint64_t gu = static_cast<uint64_t>(meta.intermediate_size) * st::mxfp8_row_bytes(meta.hidden_size);
    const uint64_t dn = static_cast<uint64_t>(meta.hidden_size) * st::mxfp8_row_bytes(meta.intermediate_size);
    const uint64_t raw = round_up_u64(2ull * gu + dn, 528ull);
    uint64_t slot = 0, ext = 0;
    tma_safe_slot_and_extent(raw, slot, ext);
    return slot;
}

uint64_t direct_mxfp8_extent_step(const Inkling2Meta& meta) {
    const uint64_t gu = static_cast<uint64_t>(meta.intermediate_size) * st::mxfp8_row_bytes(meta.hidden_size);
    const uint64_t dn = static_cast<uint64_t>(meta.hidden_size) * st::mxfp8_row_bytes(meta.intermediate_size);
    const uint64_t raw = round_up_u64(2ull * gu + dn, 528ull);
    uint64_t slot = 0, ext = 0;
    tma_safe_slot_and_extent(raw, slot, ext);
    return ext;
}

uint64_t direct_mxfp8_layer_bytes(const Inkling2Meta& meta) {
    return static_cast<uint64_t>(meta.n_routed_experts) * direct_mxfp8_blob_bytes(meta);
}

uint64_t direct_mxfp8_arena_bytes(const Inkling2Meta& meta) {
    return static_cast<uint64_t>(meta.n_mxfp8_layers) * direct_mxfp8_layer_bytes(meta);
}

std::vector<uint64_t> direct_mxfp8_layer_bounds(const Inkling2Meta& meta) {
    std::vector<uint64_t> bounds;
    bounds.reserve(static_cast<size_t>(meta.n_mxfp8_layers) + 1);
    const uint64_t lb = direct_mxfp8_layer_bytes(meta);
    for (int i = 0; i <= meta.n_mxfp8_layers; ++i) bounds.push_back(static_cast<uint64_t>(i) * lb);
    return bounds;
}

bool build_direct_experts(const st::ShardIndex& index, const Inkling2Meta& meta,
                          uint8_t* nvfp4_arena, uint64_t nvfp4_arena_bytes,
                          uint8_t* mxfp8_arena, uint64_t mxfp8_arena_bytes,
                          int threads, DirectExpertsReport& report, std::string& err) {
    report = {};
    const uint64_t need_fp4 = direct_nvfp4_arena_bytes(meta);
    const uint64_t need_mx8 = direct_mxfp8_arena_bytes(meta);
    if (need_fp4 > 0 && (!nvfp4_arena || nvfp4_arena_bytes < need_fp4)) {
        err = "inkling2: NVFP4 expert arena too small";
        return false;
    }
    if (need_mx8 > 0 && (!mxfp8_arena || mxfp8_arena_bytes < need_mx8)) {
        err = "inkling2: MXFP8 expert arena too small";
        return false;
    }

    struct Task {
        int layer = 0;
        int expert = 0;
        int sub_idx = 0;
        bool is_mxfp8 = false;
        uint64_t off_hint = 0;
    };
    std::vector<Task> tasks;
    tasks.reserve(static_cast<size_t>(meta.num_hidden_layers) * static_cast<size_t>(meta.n_routed_experts));

    for (int l = 0; l < meta.num_hidden_layers; ++l) {
        const bool is_mx = meta.is_mxfp8_layer[static_cast<size_t>(l)] != 0;
        const int sub = is_mx ? meta.layer_to_mxfp8_idx[static_cast<size_t>(l)]
                              : meta.layer_to_nvfp4_idx[static_cast<size_t>(l)];
        const st::TensorEntry* w13 = index.find("model.llm.layers." + std::to_string(l) + ".mlp.experts.w13_weight");
        const uint64_t base_off = w13 ? w13->file_offset : 0ull;
        for (int e = 0; e < meta.n_routed_experts; ++e) {
            tasks.push_back(Task{l, e, sub, is_mx, base_off + static_cast<uint64_t>(e)});
        }
    }
    std::sort(tasks.begin(), tasks.end(), [](const Task& a, const Task& b) {
        if (a.off_hint != b.off_hint) return a.off_hint < b.off_hint;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });

    const uint64_t fp4_blob = direct_nvfp4_blob_bytes(meta);
    const uint64_t fp4_layer = direct_nvfp4_layer_bytes(meta);
    const uint64_t mx8_blob = direct_mxfp8_blob_bytes(meta);
    const uint64_t mx8_layer = direct_mxfp8_layer_bytes(meta);

    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;

    const int n_threads = std::max(1, std::min<int>(threads > 0 ? threads : 12, static_cast<int>(tasks.size())));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));
    for (int w = 0; w < n_threads; ++w) {
        workers.emplace_back([&]() {
            std::vector<uint8_t> c13, s13, c2, s2;
            std::string lerr;
            for (;;) {
                if (failed.load(std::memory_order_acquire)) break;
                const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= tasks.size()) break;
                const Task& t = tasks[i];
                bool ok = false;
                if (t.is_mxfp8) {
                    uint8_t* dst = mxfp8_arena + static_cast<uint64_t>(t.sub_idx) * mx8_layer +
                                   static_cast<uint64_t>(t.expert) * mx8_blob;
                    ok = repack_mxfp8_layer_expert(index, t.layer, t.expert, meta, dst, c13, s13, c2, s2, lerr);
                } else {
                    uint8_t* dst = nvfp4_arena + static_cast<uint64_t>(t.sub_idx) * fp4_layer +
                                   static_cast<uint64_t>(t.expert) * fp4_blob;
                    ok = repack_nvfp4_layer_expert(index, t.layer, t.expert, meta, dst, c13, s13, c2, s2, lerr);
                }
                if (!ok) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_err.empty()) first_err = lerr;
                    failed.store(true, std::memory_order_release);
                    break;
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    if (failed.load(std::memory_order_acquire)) {
        err = first_err.empty() ? "inkling2: expert repacking failed" : first_err;
        return false;
    }

    const auto t1 = std::chrono::steady_clock::now();
    report.nvfp4_experts = static_cast<int64_t>(meta.n_nvfp4_layers) * meta.n_routed_experts;
    report.mxfp8_experts = static_cast<int64_t>(meta.n_mxfp8_layers) * meta.n_routed_experts;
    report.nvfp4_bytes = need_fp4;
    report.mxfp8_bytes = need_mx8;
    report.seconds = std::chrono::duration<double>(t1 - t0).count();
    return true;
}

bool DirectCheckpoint::open(const std::string& dir, const DirectOptions& opts, std::string& err) {
    dir_ = dir;
    if (!meta_.load(dir, err)) return false;
    if (std::string bad = meta_.validate(); !bad.empty()) {
        err = "inkling2: config.json: " + bad;
        return false;
    }
    if (!index_.open(dir, err)) return false;

    // Load tokenizer metadata from tokenizer.json / tokenizer_config.json / chat_template.jinja.
    st::TokenizerSpec tspec;
    tspec.vocab_size = meta_.unpadded_vocab_size;
    tspec.eos_hint = meta_.eos_token_id;
    tspec.pre = "inkling2";
    tspec.pre_ignore_merges = "inkling2";
    tspec.byte_fallback = false;
    std::string tok_err;
    const bool have_tok = tok_.load(dir, tspec, tok_err);

    if ((opts.nvfp4_arena != nullptr || opts.mxfp8_arena != nullptr)) {
        if (!build_direct_experts(index_, meta_, opts.nvfp4_arena, opts.nvfp4_arena_bytes,
                                  opts.mxfp8_arena, opts.mxfp8_arena_bytes,
                                  opts.threads, experts_report_, err)) {
            return false;
        }
    }

    // Build minimal virtual ModelFile metadata (zero weight GGUF synthesis).
    std::map<std::string, MetaValue> kv;
    kv["general.architecture"] = st::meta_string(kArch);
    kv["general.name"] = st::meta_string(std::filesystem::path(dir).filename().string());
    kv["inkling2.block_count"] = st::meta_i32(meta_.num_hidden_layers);
    kv["inkling2.embedding_length"] = st::meta_i32(meta_.hidden_size);
    kv["inkling2.context_length"] = st::meta_i32(meta_.max_position_embeddings);
    kv["inkling2.vocab_size"] = st::meta_i32(meta_.unpadded_vocab_size);
    kv["inkling2.expert_count"] = st::meta_i32(meta_.n_routed_experts);
    kv["inkling2.expert_used_count"] = st::meta_i32(meta_.num_experts_per_tok);
    kv["inkling2.expert_feed_forward_length"] = st::meta_i32(meta_.intermediate_size);
    if (meta_.has_default_temp) {
        kv["general.sampling.temp"] = st::meta_f64(meta_.default_temp);
    }
    if (have_tok) {
        tok_.metadata(kv);
        sections_["tokenizer/vocab.json"] = bytes_of(tok_.vocab_json);
        sections_["tokenizer/merges.txt"] = bytes_of(tok_.merges_txt);
        sections_["tokenizer/token_type.json"] = bytes_of(tok_.token_type_json);
        sections_["tokenizer/tokenizer.json"] = bytes_of(tok_.tokenizer_config_json);
        if (!tok_.chat_template.empty()) {
            sections_["tokenizer/chat_template.jinja"] = bytes_of(tok_.chat_template);
        }
    }
    sections_["gguf"] = std::make_shared<const std::vector<uint8_t>>(64, 0);
    std::vector<st::VirtualTensor> anchor = {{"_direct_anchor", 0, {1}, 0, 4}};
    std::string name = std::filesystem::path(dir).filename().string();
    if (name.empty()) name = kArch;
    meta_json_ = st::virtual_meta_json(name, kv, anchor);

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "direct safetensors (%d layers -> %d visits: %d full, %d SWA; %lld NVFP4 %.2f GiB + %lld MXFP8 %.2f GiB in %.1fs)",
                  meta_.num_hidden_layers, meta_.num_visits(), meta_.n_full_visits, meta_.n_swa_visits,
                  static_cast<long long>(experts_report_.nvfp4_experts),
                  static_cast<double>(experts_report_.nvfp4_bytes) / static_cast<double>(1ull << 30),
                  static_cast<long long>(experts_report_.mxfp8_experts),
                  static_cast<double>(experts_report_.mxfp8_bytes) / static_cast<double>(1ull << 30),
                  experts_report_.seconds);
    summary_ = buf;
    return true;
}

}  // namespace moengine::models::inkling2
