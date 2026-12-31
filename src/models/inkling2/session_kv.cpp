// src/models/inkling2/session_kv.cpp - InklingSession demand-paged VMM KV management (up to 1M max-model-len)
// and RAM-only conversation caching (zero default SSD writes). Authored by Gemini (Antigravity).
#include "core/kv_rollback.hpp"
#include "models/inkling2/session_internal.hpp"

namespace moengine::models::inkling2 {

model::Result InklingSession::ensure_kv_capacity(int64_t need_tokens) {
    if (need_tokens <= 0) return {};
    if (need_tokens > max_ctx_) {
        return {model::Status::Refused, "inkling2: sequence exceeds max_ctx (" + std::to_string(need_tokens) +
                                        " > " + std::to_string(max_ctx_) + ")"};
    }
    const Inkling2Meta& m = model_.meta();
    const uint64_t elem_b = model_.fp8_kv() ? 1ull : 2ull;
    const uint64_t row_b = static_cast<uint64_t>(m.num_key_value_heads * m.head_dim) * elem_b;
    const uint64_t need_b = static_cast<uint64_t>(need_tokens) * row_b;

    // Always inspect ElasticArray::backed() directly (never trust stale counters after kv_trim).
    uint64_t grow = 0;
    bool need_any = false;
    for (int i = 0; i < m.n_full_visits; ++i) {
        if (full_k_[static_cast<size_t>(i)]->backed() < need_b ||
            full_v_[static_cast<size_t>(i)]->backed() < need_b) {
            need_any = true;
        }
        grow += full_k_[static_cast<size_t>(i)]->growth(need_b);
        grow += full_v_[static_cast<size_t>(i)]->growth(need_b);
    }

    if (model_.dspark_enabled()) {
        const DsparkWeights& ds = model_.dspark();
        const uint64_t ds_need_b =
            static_cast<uint64_t>(need_tokens) * static_cast<uint64_t>(ds.num_kv_heads * ds.head_dim) * 2ull;
        for (int i = 0; i < ds.n_full_layers; ++i) {
            if (dspark_full_k_[static_cast<size_t>(i)]->backed() < ds_need_b ||
                dspark_full_v_[static_cast<size_t>(i)]->backed() < ds_need_b) {
                need_any = true;
            }
            grow += dspark_full_k_[static_cast<size_t>(i)]->growth(ds_need_b);
            grow += dspark_full_v_[static_cast<size_t>(i)]->growth(ds_need_b);
        }
    }

    if (need_any || grow > 0) {
        const uint64_t reserve = model_.vram_reserve();
        size_t free_b = 0, total_b = 0;
        if (grow > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < grow + reserve) {
            model_.lend_vram_for_kv(grow + reserve - free_b, /*allow_below_min=*/false);
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < grow + reserve) {
                model_.lend_vram_for_kv(grow + reserve - free_b, /*allow_below_min=*/true);
            }
        }
        std::vector<core::KvGrowItem<core::ElasticArray>> items;
        items.reserve(static_cast<size_t>(m.n_full_visits) * 2u +
                      (model_.dspark_enabled() ? static_cast<size_t>(model_.dspark().n_full_layers) * 2u : 0u));
        for (int i = 0; i < m.n_full_visits; ++i) {
            items.push_back(core::make_kv_grow_item(full_k_[static_cast<size_t>(i)], need_b));
            items.push_back(core::make_kv_grow_item(full_v_[static_cast<size_t>(i)], need_b));
        }
        if (model_.dspark_enabled()) {
            const DsparkWeights& ds = model_.dspark();
            const uint64_t ds_need_b =
                static_cast<uint64_t>(need_tokens) * static_cast<uint64_t>(ds.num_kv_heads * ds.head_dim) * 2ull;
            for (int i = 0; i < ds.n_full_layers; ++i) {
                items.push_back(core::make_kv_grow_item(dspark_full_k_[static_cast<size_t>(i)], ds_need_b));
                items.push_back(core::make_kv_grow_item(dspark_full_v_[static_cast<size_t>(i)], ds_need_b));
            }
        }
        std::string err;
        auto ensure_with_lend = [&](core::ElasticArray& arr, uint64_t target_b, std::string& e) -> bool {
            if (arr.ensure(target_b, reserve, e, stream_)) return true;
            if (model_.lend_vram_for_kv(arr.growth(target_b) + (32ull << 20), /*allow_below_min=*/true)) {
                e.clear();
                return arr.ensure(target_b, reserve, e, stream_);
            }
            return false;
        };
        auto before_trim = [&]() {
            drain_stream();
            model_.invalidate_graphs();
        };
        auto after_trim = [&](bool any_unusable) {
            if (any_unusable) {
                moengine::log::warn("moengine inkling2",
                                    "KV grow rollback encountered an unusable VMM array; regrowing expert caches");
            }
            model_.regrow_expert_caches();
        };
        if (!core::ensure_all_or_rollback(items, ensure_with_lend, before_trim, after_trim, err)) {
            return {model::Status::Refused, "inkling2: KV grow failed: " + err};
        }
    }
    kv_backed_tokens_ = std::max(kv_backed_tokens_, need_tokens);
    return {};
}

void InklingSession::kv_trim(int64_t positions) {
    const Inkling2Meta& m = model_.meta();
    const uint64_t elem_b = model_.fp8_kv() ? 1ull : 2ull;
    const uint64_t row_b = static_cast<uint64_t>(m.num_key_value_heads * m.head_dim) * elem_b;
    const uint64_t keep_b = static_cast<uint64_t>(std::max<int64_t>(0, positions)) * row_b;
    drain_stream();
    model_.invalidate_graphs();
    for (int i = 0; i < m.n_full_visits; ++i) {
        full_k_[static_cast<size_t>(i)]->trim(keep_b);
        full_v_[static_cast<size_t>(i)]->trim(keep_b);
    }
    if (model_.dspark_enabled()) {
        const DsparkWeights& ds = model_.dspark();
        const uint64_t ds_keep_b =
            static_cast<uint64_t>(std::max<int64_t>(0, positions)) * static_cast<uint64_t>(ds.num_kv_heads * ds.head_dim) * 2ull;
        for (int i = 0; i < ds.n_full_layers; ++i) {
            dspark_full_k_[static_cast<size_t>(i)]->trim(ds_keep_b);
            dspark_full_v_[static_cast<size_t>(i)]->trim(ds_keep_b);
        }
        dspark_ctx_len_ = std::min(dspark_ctx_len_, std::max<int64_t>(0, positions));
        dspark_have_frnn_ = false;
        win_taps_valid_ = false;
    }
    const int64_t new_pos = std::max<int64_t>(0, positions);
    const bool trimmed = new_pos < kv_backed_tokens_;
    kv_backed_tokens_ = new_pos;
    if (positions == 0 || trimmed) reset_conv_rings();
    model_.regrow_expert_caches();
}

int64_t InklingSession::kv_bytes() const {
    int64_t total = static_cast<int64_t>(swa_kv_bytes_ + conv_ring_bytes_ + dspark_swa_bytes_);
    for (const auto& a : full_k_) total += static_cast<int64_t>(a->backed());
    for (const auto& a : full_v_) total += static_cast<int64_t>(a->backed());
    for (const auto& a : dspark_full_k_) total += static_cast<int64_t>(a->backed());
    for (const auto& a : dspark_full_v_) total += static_cast<int64_t>(a->backed());
    return total;
}

model::ModelSession::KvAdmissionInfo InklingSession::kv_admission_info() const {
    const Inkling2Meta& m = model_.meta();
    const uint64_t elem_b = model_.fp8_kv() ? 1ull : 2ull;
    const uint64_t per_tok = static_cast<uint64_t>(m.n_full_visits) * 2ull *
                             static_cast<uint64_t>(m.num_key_value_heads * m.head_dim) * elem_b;
    KvAdmissionInfo info;
    info.vram_bytes_per_token = per_tok;
    info.vram_used_tokens = kv_backed_tokens_;
    info.slot_vram_backed_tokens = kv_backed_tokens_;
    info.vram_total_tokens = max_ctx_;
    info.vram_free_tokens = std::max<int64_t>(0, max_ctx_ - kv_backed_tokens_);
    return info;
}

int64_t InklingSession::kv_ceiling() {
    const Inkling2Meta& m = model_.meta();
    const uint64_t elem_b = model_.fp8_kv() ? 1ull : 2ull;
    const uint64_t per_tok = static_cast<uint64_t>(m.n_full_visits) * 2ull *
                             static_cast<uint64_t>(m.num_key_value_heads * m.head_dim) * elem_b;
    if (per_tok == 0) return max_ctx_;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return max_ctx_;
    const uint64_t lendable = model_.expert_vram_bytes();
    const uint64_t avail = (free_b + lendable > model_.vram_reserve()) ? (free_b + lendable - model_.vram_reserve()) : 0ull;
    const int64_t extra = static_cast<int64_t>(avail / per_tok);
    return std::min<int64_t>(max_ctx_, kv_backed_tokens_ + extra);
}

// ---- RAM-only conversation caching (running state = SWA KV rings + SConv rings; cells = full KV) ----

size_t InklingSession::running_bytes() const {
    return swa_kv_bytes_ + conv_ring_bytes_;
}

model::Result InklingSession::running_state(int64_t /*pos*/, bool /*save*/, core::RunningState& st) {
    st.regions.clear();
    if (swa_kv_arena_ && swa_kv_bytes_ > 0) {
        st.regions.push_back(core::DeviceRegion{swa_kv_arena_, swa_kv_bytes_});
    }
    if (conv_ring_arena_ && conv_ring_bytes_ > 0) {
        st.regions.push_back(core::DeviceRegion{conv_ring_arena_, conv_ring_bytes_});
    }
    st.head.clear();
    return {};
}

model::Result InklingSession::running_restored(int64_t /*pos*/, const uint8_t* /*head*/) {
    // DSpark full/SWA KV caches are not part of conversation checkpoints; reset to avoid attending over stale slots.
    dspark_ctx_len_ = 0;
    dspark_have_frnn_ = false;
    win_taps_valid_ = false;
    return {};
}

size_t InklingSession::cells_bytes(int64_t positions) const {
    const Inkling2Meta& m = model_.meta();
    const size_t elem_b = model_.fp8_kv() ? 1u : 2u;
    const size_t row_b = static_cast<size_t>(m.num_key_value_heads * m.head_dim) * elem_b;
    return static_cast<size_t>(std::max<int64_t>(0, positions)) * static_cast<size_t>(m.n_full_visits) * 2u * row_b;
}

model::Result InklingSession::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    const Inkling2Meta& m = model_.meta();
    if (positions < 0 || positions > max_ctx_) return {model::Status::Error, "inkling2: save_cells past context"};
    kv.clear();
    if (positions == 0) return {};
    const size_t elem_b = model_.fp8_kv() ? 1u : 2u;
    const size_t row_b = static_cast<size_t>(m.num_key_value_heads * m.head_dim) * elem_b;
    const size_t bytes = static_cast<size_t>(positions) * row_b;
    kv.reserve(static_cast<size_t>(m.n_full_visits));
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    for (int i = 0; i < m.n_full_visits; ++i) {
        if (bytes > full_k_[static_cast<size_t>(i)]->backed() || bytes > full_v_[static_cast<size_t>(i)]->backed()) {
            return {model::Status::Error, "inkling2: save_cells exceeds backed full KV"};
        }
        core::ConversationKv c;
        c.format = model_.fp8_kv() ? 1 : 0;
        c.cells = positions;
        c.heads = m.num_key_value_heads;
        c.head_dim = m.head_dim;
        c.page_size = 1;
        c.k.resize(bytes);
        if (!c.k.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
                return cudaMemcpyAsync(p, full_k_[static_cast<size_t>(i)]->data() + at, n, cudaMemcpyDeviceToHost, cu) ==
                       cudaSuccess;
            })) {
            return {model::Status::Error, "inkling2: save_cells K D2H failed"};
        }
        c.v.resize(bytes);
        if (!c.v.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
                return cudaMemcpyAsync(p, full_v_[static_cast<size_t>(i)]->data() + at, n, cudaMemcpyDeviceToHost, cu) ==
                       cudaSuccess;
            })) {
            return {model::Status::Error, "inkling2: save_cells V D2H failed"};
        }
        kv.push_back(std::move(c));
    }
    if (cudaStreamSynchronize(cu) != cudaSuccess) {  // sync-ok: checkpoint save completion
        return {model::Status::Error, "inkling2: save_cells stream sync failed"};
    }
    return {};
}

model::Result InklingSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    const Inkling2Meta& m = model_.meta();
    if (positions == 0) return {};
    if (static_cast<int>(kv.size()) != m.n_full_visits) {
        return {model::Status::Refused, "inkling2: conversation KV entry count mismatch"};
    }
    const int want_fmt = model_.fp8_kv() ? 1 : 0;
    for (const auto& c : kv) {
        if (c.format != want_fmt) {
            return {model::Status::Refused, "inkling2: conversation KV format mismatch"};
        }
    }
    if (model::Result r = ensure_kv_capacity(positions); !r.ok()) return r;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    for (int i = 0; i < m.n_full_visits; ++i) {
        const auto& c = kv[static_cast<size_t>(i)];
        const size_t kb = c.k.bytes();
        const size_t vb = c.v.bytes();
        if (kb > full_k_[static_cast<size_t>(i)]->backed() || vb > full_v_[static_cast<size_t>(i)]->backed()) {
            return {model::Status::Error, "inkling2: restore_cells exceeds backed full KV"};
        }
        if (kb > 0 && !c.k.visit(0, kb, [&](const uint8_t* p, size_t n, size_t at) {
                return cudaMemcpyAsync(full_k_[static_cast<size_t>(i)]->data() + at, p, n, cudaMemcpyHostToDevice, cu) ==
                       cudaSuccess;
            })) {
            return {model::Status::Error, "inkling2: restore_cells K H2D failed"};
        }
        if (vb > 0 && !c.v.visit(0, vb, [&](const uint8_t* p, size_t n, size_t at) {
                return cudaMemcpyAsync(full_v_[static_cast<size_t>(i)]->data() + at, p, n, cudaMemcpyHostToDevice, cu) ==
                       cudaSuccess;
            })) {
            return {model::Status::Error, "inkling2: restore_cells V H2D failed"};
        }
    }
    if (cudaStreamSynchronize(cu) != cudaSuccess) {  // sync-ok: checkpoint restore completion
        return {model::Status::Error, "inkling2: restore_cells stream sync failed"};
    }
    return {};
}

}  // namespace moengine::models::inkling2
