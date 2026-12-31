// src/models/hy4flash/session_kv.cpp - Hy4Session KV arena sizing, trim, residency, and conversation snapshots.
#include "core/kv_rollback.hpp"
#include "models/hy4flash/session_internal.hpp"

namespace moengine::models::hy4flash {

model::Result Hy4Session::ensure_kv_capacity(int64_t need_tokens) {
    if (need_tokens <= 0) return {};
    if (need_tokens > max_ctx_) {
        return {model::Status::Refused, "hy4flash: sequence exceeds max_ctx (" + std::to_string(need_tokens) +
                                        " > " + std::to_string(max_ctx_) + ")"};
    }
    const Hy4Meta& m = model_.meta();
    const uint64_t kv_row_bytes = static_cast<uint64_t>(m.kv_latent_dim()) * 2ull;
    const uint64_t idx_row_bytes = static_cast<uint64_t>(m.index_head_dim) * 2ull;
    const uint64_t need_kv_b = static_cast<uint64_t>(need_tokens) * kv_row_bytes;
    const uint64_t need_grp = static_cast<uint64_t>((need_tokens + 3) / 4);
    const uint64_t need_idx_b = std::max<uint64_t>(1, need_grp) * idx_row_bytes;

    // Calculate total growth; shrink transient workspaces and elastic ExpertVramCache first if VRAM is tight.
    uint64_t grow = 0;
    bool need_any = false;
    for (int si = 0; si < m.n_sparse_layers; ++si) {
        if (sparse_kv_[static_cast<size_t>(si)].backed() < need_kv_b ||
            sparse_idx_k_[static_cast<size_t>(si)].backed() < need_idx_b) {
            need_any = true;
        }
        grow += sparse_kv_[static_cast<size_t>(si)].growth(need_kv_b);
        grow += sparse_idx_k_[static_cast<size_t>(si)].growth(need_idx_b);
    }
    if (need_any || grow > 0) {
        const uint64_t reserve = model_.vram_reserve();
        size_t free_b = 0, total_b = 0;
        if (grow > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < grow + reserve) {
            if (chunk_cap() > kBaseScratch) {
                shrink_shared_scratch_to_base(/*reclaim_cache=*/false, kBaseScratch);
            } else {
                release_prefill_stage(/*reclaim_kv=*/false);
            }
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < grow + reserve) {
                model_.lend_vram_for_kv(grow + reserve - free_b, /*allow_below_min=*/false);
            }
            // High-context fallback: shrink shared scratch to decode-minimum (16 rows) and release optional decode
            // PCIe fetch scratch before borrowing below --expert-cache-min-gib.
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < grow + reserve) {
                if (chunk_cap() > kTightScratch) {
                    shrink_shared_scratch_to_base(/*reclaim_cache=*/false, kTightScratch);
                }
                release_fetch_scratch();
            }
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < grow + reserve) {
                model_.lend_vram_for_kv(grow + reserve - free_b, /*allow_below_min=*/false);
            }
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < grow + reserve) {
                const int before_slots = model_.expert_cache().active_slots();
                model_.lend_vram_for_kv(grow + reserve - free_b, /*allow_below_min=*/true);
                const int after_slots = model_.expert_cache().active_slots();
                if (after_slots < before_slots && after_slots < model_.expert_cache().min_slots()) {
                    moengine::log::info("moengine hy4flash",
                                        "high-context KV (%lld tokens): borrowed expert cache below min_slots (%d -> %d)",
                                        static_cast<long long>(need_tokens), before_slots, after_slots);
                }
            }
        }
        std::vector<core::KvGrowItem<core::ElasticArray>> items;
        items.reserve(static_cast<size_t>(m.n_sparse_layers) * 2u);
        for (int si = 0; si < m.n_sparse_layers; ++si) {
            items.push_back(core::make_kv_grow_item(sparse_kv_[static_cast<size_t>(si)], need_kv_b));
            items.push_back(core::make_kv_grow_item(sparse_idx_k_[static_cast<size_t>(si)], need_idx_b));
        }
        // Note: pre-loop workspace trims (shared_scratch shrunk to kBaseScratch/kTightScratch, fetch_scratch_,
        // prefill_stage_) remain at their safe low-water state until the next kv_trim(0); kv_backed_tokens_
        // is updated only after every layer's KV and index arrays succeed.
        std::string err;
        auto ensure_with_lend = [&](core::ElasticArray& arr, uint64_t target_b, std::string& e) -> bool {
            if (arr.ensure(target_b, reserve, e, stream_)) return true;
            if (model_.lend_vram_for_kv(arr.growth(target_b) + (32ull << 20), /*allow_below_min=*/true)) {
                e.clear();
                return arr.ensure(target_b, reserve, e, stream_);
            }
            return false;
        };
        auto before_trim = []() {};
        auto after_trim = [&](bool any_unusable) {
            if (any_unusable) {
                moengine::log::warn("moengine hy4flash",
                                    "KV grow rollback encountered an unusable VMM array; expert cache reclaim proceeding");
            }
            model_.reclaim_vram_from_kv();
        };
        if (!core::ensure_all_or_rollback(items, ensure_with_lend, before_trim, after_trim, err)) {
            return {model::Status::Refused, "hy4flash: KV grow failed: " + err};
        }
    }
    kv_backed_tokens_ = std::max(kv_backed_tokens_, need_tokens);
    return {};
}


void Hy4Session::kv_trim(int64_t positions) {
    if (stream_) {
        // sync-ok: drain in-flight compute kernels before trimming/unmapping VMM KV extents
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    }
    const Hy4Meta& m = model_.meta();
    const uint64_t kv_row_bytes = static_cast<uint64_t>(m.kv_latent_dim()) * 2ull;
    const uint64_t idx_row_bytes = static_cast<uint64_t>(m.index_head_dim) * 2ull;
    const uint64_t keep_kv = static_cast<uint64_t>(std::max<int64_t>(0, positions)) * kv_row_bytes;
    const uint64_t keep_idx = static_cast<uint64_t>((std::max<int64_t>(0, positions) + 3) / 4) * idx_row_bytes;
    for (int si = 0; si < m.n_sparse_layers; ++si) {
        sparse_kv_[static_cast<size_t>(si)].trim(keep_kv);
        sparse_idx_k_[static_cast<size_t>(si)].trim(keep_idx);
    }
    kv_backed_tokens_ = std::min(kv_backed_tokens_, std::max<int64_t>(0, positions));
    if (positions <= 0) {
        reset_state();
        free_idx_scores_scratch();
        shrink_swa_ring_to_base(0, /*preserve_live=*/false);
        shrink_shared_scratch_to_base(/*reclaim_cache=*/false, kBaseScratch);
        model_.reclaim_vram_from_kv();
    }
}

int64_t Hy4Session::kv_bytes() const {
    uint64_t total = swa_kv_ring_bytes_;
    for (const auto& a : sparse_kv_) total += a.backed();
    for (const auto& a : sparse_idx_k_) total += a.backed();
    return static_cast<int64_t>(total);
}

model::ModelSession::KvAdmissionInfo Hy4Session::kv_admission_info() const {
    KvAdmissionInfo info{};
    const Hy4Meta& m = model_.meta();
    if (m.n_sparse_layers <= 0) return info;
    const uint64_t bytes_per_tok =
        static_cast<uint64_t>(m.n_sparse_layers) *
        (static_cast<uint64_t>(m.kv_latent_dim()) * 2ull + static_cast<uint64_t>(m.index_head_dim) * 2ull / 4ull);
    if (bytes_per_tok == 0) return info;
    uint64_t used_b = 0;
    for (const auto& a : sparse_kv_) used_b += a.backed();
    for (const auto& a : sparse_idx_k_) used_b += a.backed();
    const uint64_t spare_b = model_.kv_spare_bytes();
    const uint64_t total_b = used_b + spare_b;
    info.pooled = true;
    info.vram_bytes_per_token = bytes_per_tok;
    info.vram_total_tokens = static_cast<int64_t>(total_b / bytes_per_tok);
    info.vram_free_tokens = static_cast<int64_t>(spare_b / bytes_per_tok);
    info.vram_used_tokens = std::max<int64_t>(0, info.vram_total_tokens - info.vram_free_tokens);
    info.slot_vram_backed_tokens = kv_backed_tokens_;
    return info;
}

int64_t Hy4Session::kv_ceiling() {
    const Hy4Meta& m = model_.meta();
    if (m.n_sparse_layers <= 0) return max_ctx_;
    const uint64_t bytes_per_tok =
        static_cast<uint64_t>(m.n_sparse_layers) *
        (static_cast<uint64_t>(m.kv_latent_dim()) * 2ull + static_cast<uint64_t>(m.index_head_dim) * 2ull / 4ull);
    if (bytes_per_tok == 0) return max_ctx_;
    const uint64_t spare = model_.kv_spare_bytes();
    const int64_t extra = static_cast<int64_t>(spare / bytes_per_tok);
    return std::min<int64_t>(max_ctx_, kv_backed_tokens_ + extra);
}

std::vector<model::ModelSession::CardExperts> Hy4Session::experts_by_card() const {
    const auto& ec = model_.expert_cache();
    return {{model_.device_id(), static_cast<int64_t>(ec.active_slots()), model_.expert_cache_vram_bytes()}};
}

bool Hy4Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return model_.expert_cache().sample_expert_map(total, homes, routed);
}

std::string Hy4Session::info_words() const {
    char buf[512];
    const auto& ec = model_.expert_cache();
    const int64_t spill_total = ec.total_experts();
    std::snprintf(buf, sizeof(buf),
                  "kv=bf16 spill_total=%lld expert_slots=%d expert_cache_mib=%lld gpu_weight_mib=%lld "
                  "ram_experts_mib=%lld host_embedding_mib=%lld host_vision_mib=%lld ram_pinned=%d pool_workers=%d "
                  "sparse=%d swa=%d engram=%d experts_vram=%d/%lld kv_mib=%.1f",
                  static_cast<long long>(spill_total),
                  ec.active_slots(),
                  static_cast<long long>(model_.expert_cache_vram_bytes() >> 20),
                  static_cast<long long>(model_.weight_bytes() >> 20),
                  static_cast<long long>(model_.host_expert_arena_bytes() >> 20),
                  static_cast<long long>(model_.engram_host_bytes() >> 20),
                  static_cast<long long>(model_.vision_host_bytes() >> 20),
                  model_.host_expert_arena_pinned() ? 1 : 0,
                  model_.pool_workers(),
                  model_.meta().n_sparse_layers, model_.meta().n_swa_layers,
                  model_.engram_tables().num_layers(), ec.active_slots(),
                  static_cast<long long>(spill_total),
                  static_cast<double>(kv_bytes()) / double(1ull << 20));
    return buf;
}

model::Result Hy4Session::set_low_memory(bool low, int64_t& expert_slots) {
    if (low) release_prefill_stage(/*reclaim_kv=*/false);
    std::string err;
    if (!model_.sleep_expert_cache(low, expert_slots, err)) return {model::Status::Error, err};
    return {};
}

model::Result Hy4Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    release_prefill_stage(/*reclaim_kv=*/false);
    std::string err;
    if (!model_.set_vram_reserve_mib(mib, expert_slots, err)) return {model::Status::Error, err};
    return {};
}

// ---- Running state & cell checkpointing (RAM parking) ----

struct Hy4HostHead {
    EngramSessionState engram;
    int64_t mrope_pos;
};

size_t Hy4Session::running_bytes() const {
    const Hy4Meta& m = model_.meta();
    const uint64_t base_slots = static_cast<uint64_t>(m.sliding_window + kBaseScratch);
    const uint64_t base_swa_bytes =
        static_cast<uint64_t>(m.n_swa_layers) * base_slots * static_cast<uint64_t>(m.kv_latent_dim()) * 2ull;
    return sizeof(Hy4HostHead) + base_swa_bytes +
           static_cast<size_t>(m.n_sparse_layers) * (4 * 128 * sizeof(uint16_t) + 4 * 3 * sizeof(int32_t));
}

model::Result Hy4Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0 || pos > max_ctx_) return {model::Status::Error, "hy4flash: running_state pos out of range"};
    // Always normalize SWA rings to canonical base_slots before saving or restoring so ring size and wrap modulus match.
    shrink_swa_ring_to_base(pos, /*preserve_live=*/save);
    st.head.resize(sizeof(Hy4HostHead));
    Hy4HostHead head{engram_state_, mrope_pos_};
    std::memcpy(st.head.data(), &head, sizeof(Hy4HostHead));
    st.regions.clear();
    if (swa_kv_rings_ && swa_kv_ring_bytes_ > 0) {
        st.regions.push_back({swa_kv_rings_, static_cast<size_t>(swa_kv_ring_bytes_)});
    }
    for (size_t si = 0; si < sparse_raw_k_tail_.size(); ++si) {
        st.regions.push_back({sparse_raw_k_tail_[si], 4 * 128 * sizeof(uint16_t)});
        st.regions.push_back({sparse_tail_pos3_[si], 4 * 3 * sizeof(int32_t)});
    }
    st.stream = stream_;
    st.peer_regions.clear();
    st.further.clear();
    return {};
}

model::Result Hy4Session::running_restored(int64_t pos, const uint8_t* head) {
    if (!head) return {model::Status::Error, "hy4flash: running_restored missing head"};
    if (pos < 0 || pos > max_ctx_) return {model::Status::Error, "hy4flash: running_restored pos out of range"};
    Hy4HostHead hst{};
    std::memcpy(&hst, head, sizeof(Hy4HostHead));
    engram_state_ = hst.engram;
    engram_state_.pos = pos;
    mrope_pos_ = hst.mrope_pos;
    have_anchor_ = false;
    cap_valid_ = false;
    win_snap_valid_ = false;
    n_drafts_ = 0;
    return {};
}

size_t Hy4Session::cells_bytes(int64_t positions) const {
    const Hy4Meta& m = model_.meta();
    const size_t kv_b = static_cast<size_t>(std::max<int64_t>(0, positions)) * m.kv_latent_dim() * 2u;
    const size_t idx_b = static_cast<size_t>((std::max<int64_t>(0, positions) + 3) / 4) * m.index_head_dim * 2u;
    return static_cast<size_t>(m.n_sparse_layers) * (kv_b + idx_b);
}

model::Result Hy4Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    const Hy4Meta& m = model_.meta();
    if (positions < 0 || positions > max_ctx_) return {model::Status::Error, "hy4flash: save_cells past context"};
    kv.clear();
    if (positions == 0) return {};
    const size_t kv_b = static_cast<size_t>(positions) * m.kv_latent_dim() * 2u;
    const size_t idx_b = static_cast<size_t>((positions + 3) / 4) * m.index_head_dim * 2u;
    kv.reserve(static_cast<size_t>(m.n_sparse_layers));
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    for (int si = 0; si < m.n_sparse_layers; ++si) {
        core::ConversationKv c;
        c.format = 1;
        c.page_size = 1;
        c.cells = positions;
        c.heads = 1;
        c.head_dim = m.kv_latent_dim();
        c.pooled_rows = (positions + 3) / 4;
        c.idx_dim = m.index_head_dim;
        if (kv_b > 0) {
            if (kv_b > sparse_kv_[static_cast<size_t>(si)].backed()) {
                return {model::Status::Error, "hy4flash: save_cells kv_b exceeds sparse_kv capacity"};
            }
            c.k.resize(kv_b);
            if (!c.k.visit(0, kv_b, [&](uint8_t* p, size_t n, size_t at) {
                    return cudaMemcpyAsync(p, sparse_kv_[static_cast<size_t>(si)].data() + at, n,
                                           cudaMemcpyDeviceToHost, cu) == cudaSuccess;
                })) {
                return {model::Status::Error, "hy4flash: save_cells kv D2H copy failed"};
            }
        }
        if (idx_b > 0) {
            if (idx_b > sparse_idx_k_[static_cast<size_t>(si)].backed()) {
                return {model::Status::Error, "hy4flash: save_cells idx_b exceeds sparse_idx_k capacity"};
            }
            c.pooled.resize(idx_b);
            if (!c.pooled.visit(0, idx_b, [&](uint8_t* p, size_t n, size_t at) {
                    return cudaMemcpyAsync(p, sparse_idx_k_[static_cast<size_t>(si)].data() + at, n,
                                           cudaMemcpyDeviceToHost, cu) == cudaSuccess;
                })) {
                return {model::Status::Error, "hy4flash: save_cells idx D2H copy failed"};
            }
        }
        kv.push_back(std::move(c));
    }
    if (cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: save_cells stream synchronize failed"};
    }
    return {};
}

model::Result Hy4Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    const Hy4Meta& m = model_.meta();
    if (positions == 0) return {};
    if (static_cast<int>(kv.size()) != m.n_sparse_layers) {
        return {model::Status::Error, "hy4flash: restore_cells layer count mismatch"};
    }
    if (model::Result r = ensure_kv_capacity(positions); !r.ok()) return r;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    for (int si = 0; si < m.n_sparse_layers; ++si) {
        const auto& c = kv[static_cast<size_t>(si)];
        const size_t kv_b = c.k.bytes();
        if (kv_b > 0) {
            if (kv_b > sparse_kv_[static_cast<size_t>(si)].backed()) {
                return {model::Status::Error, "hy4flash: restore_cells kv_b exceeds sparse_kv capacity"};
            }
            if (!c.k.visit(0, kv_b, [&](const uint8_t* p, size_t n, size_t at) {
                    return cudaMemcpyAsync(sparse_kv_[static_cast<size_t>(si)].data() + at, p, n,
                                           cudaMemcpyHostToDevice, cu) == cudaSuccess;
                })) {
                return {model::Status::Error, "hy4flash: restore_cells kv H2D copy failed"};
            }
        }
        const size_t idx_b = c.pooled.bytes();
        if (idx_b > 0) {
            if (idx_b > sparse_idx_k_[static_cast<size_t>(si)].backed()) {
                return {model::Status::Error, "hy4flash: restore_cells idx_b exceeds sparse_idx_k capacity"};
            }
            if (!c.pooled.visit(0, idx_b, [&](const uint8_t* p, size_t n, size_t at) {
                    return cudaMemcpyAsync(sparse_idx_k_[static_cast<size_t>(si)].data() + at, p, n,
                                           cudaMemcpyHostToDevice, cu) == cudaSuccess;
                })) {
                return {model::Status::Error, "hy4flash: restore_cells idx H2D copy failed"};
            }
        }
    }
    if (cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: restore_cells stream synchronize failed"};
    }
    return {};
}

// ---- BatchSession hooks (true batched decode across up to 16 concurrent slots!) ----


}  // namespace moengine::models::hy4flash
