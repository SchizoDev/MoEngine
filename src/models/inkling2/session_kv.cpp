// src/models/inkling2/session_kv.cpp - InklingSession demand-paged VMM KV management (up to 1M max-model-len)
// and RAM-only conversation caching (zero default SSD writes). Authored by Gemini (Antigravity).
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
        if (full_k_[static_cast<size_t>(i)].backed() < need_b ||
            full_v_[static_cast<size_t>(i)].backed() < need_b) {
            need_any = true;
        }
        grow += full_k_[static_cast<size_t>(i)].growth(need_b);
        grow += full_v_[static_cast<size_t>(i)].growth(need_b);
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
        std::string err;
        for (int i = 0; i < m.n_full_visits; ++i) {
            for (core::ElasticArray* arr : {&full_k_[static_cast<size_t>(i)], &full_v_[static_cast<size_t>(i)]}) {
                if (!arr->ensure(need_b, reserve, err, stream_)) {
                    if (model_.lend_vram_for_kv(arr->growth(need_b) + (32ull << 20), /*allow_below_min=*/true)) {
                        err.clear();
                        if (!arr->ensure(need_b, reserve, err, stream_)) {
                            return {model::Status::Refused, "inkling2: KV grow failed: " + err};
                        }
                    } else {
                        return {model::Status::Refused, "inkling2: KV grow failed: " + err};
                    }
                }
            }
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
    for (int i = 0; i < m.n_full_visits; ++i) {
        full_k_[static_cast<size_t>(i)].trim(keep_b);
        full_v_[static_cast<size_t>(i)].trim(keep_b);
    }
    kv_backed_tokens_ = std::max<int64_t>(0, positions);
    if (positions == 0) reset_conv_rings();
    model_.regrow_expert_caches();
}

int64_t InklingSession::kv_bytes() const {
    int64_t total = static_cast<int64_t>(swa_kv_bytes_ + conv_ring_bytes_);
    for (const auto& a : full_k_) total += static_cast<int64_t>(a.backed());
    for (const auto& a : full_v_) total += static_cast<int64_t>(a.backed());
    return total;
}

model::ModelSession::KvAdmissionInfo InklingSession::kv_admission_info() const {
    const Inkling2Meta& m = model_.meta();
    const uint64_t elem_b = model_.fp8_kv() ? 1ull : 2ull;
    const uint64_t per_tok = static_cast<uint64_t>(m.n_full_visits) * 2ull *
                             static_cast<uint64_t>(m.num_key_value_heads * m.head_dim) * elem_b;
    KvAdmissionInfo info;
    info.bytes_per_token = static_cast<int64_t>(per_tok);
    info.backed_tokens = kv_backed_tokens_;
    info.max_tokens = max_ctx_;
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
    const size_t elem_b = model_.fp8_kv() ? 1u : 2u;
    const size_t row_b = static_cast<size_t>(m.num_key_value_heads * m.head_dim) * elem_b;
    const size_t bytes = static_cast<size_t>(std::max<int64_t>(0, positions)) * row_b;
    kv.clear();
    kv.reserve(static_cast<size_t>(m.n_full_visits) * 2u);
    for (int i = 0; i < m.n_full_visits; ++i) {
        core::ConversationKv ck;
        ck.dev = full_k_[static_cast<size_t>(i)].data();
        ck.bytes = bytes;
        ck.format = model_.fp8_kv() ? 1 : 0;
        kv.push_back(ck);

        core::ConversationKv cv;
        cv.dev = full_v_[static_cast<size_t>(i)].data();
        cv.bytes = bytes;
        cv.format = model_.fp8_kv() ? 1 : 0;
        kv.push_back(cv);
    }
    return {};
}

model::Result InklingSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    const Inkling2Meta& m = model_.meta();
    if (static_cast<int>(kv.size()) != m.n_full_visits * 2) {
        return {model::Status::Refused, "inkling2: conversation KV entry count mismatch"};
    }
    const int want_fmt = model_.fp8_kv() ? 1 : 0;
    for (const auto& c : kv) {
        if (c.format != want_fmt) {
            return {model::Status::Refused, "inkling2: conversation KV format mismatch"};
        }
    }
    return ensure_kv_capacity(positions);
}

}  // namespace moengine::models::inkling2
