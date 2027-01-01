// src/models/nemochonk/session_kv.cpp - NemochonkSession elastic KV pool, host-KV budget, and conversation/paged-KV snapshots.
#include "models/nemochonk/session_internal.hpp"

namespace moengine::models::nemochonk {

void NemochonkSession::kv_trim(int64_t positions) {
    const bool trim_to_idle = (positions <= 0);
    if (trim_to_idle) {
        // Keep one base KV granule warm between requests when the expert cache has no active VRAM loan and KV is
        // VRAM-resident, avoiding VMM unmap/remap churn on every turn. Under VRAM loan or host offload, trim to 0.
        const auto& ec = model_.expert_cache();
        if (kv_on_host_ || ec.active_slots() < ec.max_slots() ||
            (gdp_elastic_ && (gdp_conv_array_.backed() > 0 || gdp_ssm_array_.backed() > 0))) {
            reset();
            return;
        }
        positions = 1;
    }
    if (stream_ && cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    const auto& m = model_.meta();
    const int64_t target = elastic_kv_target_tokens(std::min<int64_t>(positions, max_ctx_), max_ctx_);
    const uint64_t kv_bytes = elastic_kv_layer_bytes(target, m.head_dim, model_.main_kv_bf16());
    const uint64_t idx_bytes = elastic_kv_idx_bytes(target, m.dsa_head_dim, model_.main_idx_bf16());
    if (kv_on_host_) {
        for (auto& a : dsa_kv_host_arrays_) {
            if (a) a->trim(kv_bytes);
        }
    } else {
        for (auto& a : dsa_kv_arrays_) a.trim(kv_bytes);
    }
    for (auto& a : dsa_idx_k_arrays_) a.trim(idx_bytes);
    if (model_.mtp_enabled()) {
        const uint64_t mtp_kv_bytes = elastic_kv_layer_bytes(target, m.head_dim, model_.mtp_kv_bf16());
        const uint64_t mtp_idx_bytes = elastic_kv_idx_bytes(target, m.dsa_head_dim, model_.mtp_idx_bf16());
        if (kv_on_host_) {
            mtp_kv_host_array_.trim(mtp_kv_bytes);
        } else {
            mtp_kv_array_.trim(mtp_kv_bytes);
        }
        mtp_idx_k_array_.trim(mtp_idx_bytes);
        // Extents unmapped by trim() are zeroed upon re-mapping by ElasticArray/ElasticHostArray::ensure(), so clamp
        // mtp_dirty_from_ to the largest still-backed MTP row count across both arrays. When trim_to_idle keeps one
        // base granule mapped, those rows remain non-zero from the prior turn and MUST stay covered by mtp_dirty_from_
        // so draft_begin()/draft_batch() zeroes stale trailing MTP entries (only reset() trims to 0).
        const size_t mtp_kv_row = dsa_kv_row_bytes(m.head_dim, model_.mtp_kv_bf16());
        const size_t mtp_idx_row = dsa_idx_row_bytes(m.dsa_head_dim, model_.mtp_idx_bf16());
        const int64_t kv_backed = mtp_kv_row > 0 ? static_cast<int64_t>(mtp_kv_backed() / mtp_kv_row) : 0;
        const int64_t idx_backed = mtp_idx_row > 0 ? static_cast<int64_t>(mtp_idx_k_array_.backed() / mtp_idx_row) : 0;
        mtp_dirty_from_ = std::min(mtp_dirty_from_, std::max(kv_backed, idx_backed));
    }
    dflash2_pending_T_ = 0;
    draft_n_ = 0;
    dflash2_stored_ = false;
    model_.reclaim_vram_from_kv();
}

int64_t NemochonkSession::kv_backed_tokens() const {
    const auto& m = model_.meta();
    if (dsa_kv_arrays_.empty() || m.head_dim <= 0 || m.dsa_head_dim <= 0) return 0;
    const uint64_t kv_row = static_cast<uint64_t>(dsa_kv_row_bytes(m.head_dim, model_.main_kv_bf16()));
    const uint64_t idx_row = static_cast<uint64_t>(dsa_idx_row_bytes(m.dsa_head_dim, model_.main_idx_bf16()));
    int64_t cap = max_ctx_;
    for (size_t i = 0; i < dsa_kv_arrays_.size(); ++i) {
        cap = std::min(cap, static_cast<int64_t>(dsa_kv_backed(static_cast<int>(i)) / kv_row));
    }
    for (const auto& a : dsa_idx_k_arrays_) cap = std::min(cap, static_cast<int64_t>(a.backed() / idx_row));
    if (model_.mtp_enabled()) {
        const uint64_t mtp_row = static_cast<uint64_t>(dsa_kv_row_bytes(m.head_dim, model_.mtp_kv_bf16()));
        const uint64_t mtp_idx_row = static_cast<uint64_t>(dsa_idx_row_bytes(m.dsa_head_dim, model_.mtp_idx_bf16()));
        cap = std::min(cap, static_cast<int64_t>(mtp_kv_backed() / mtp_row));
        cap = std::min(cap, static_cast<int64_t>(mtp_idx_k_array_.backed() / mtp_idx_row));
    }
    return std::max<int64_t>(0, cap);
}

model::Result NemochonkSession::ensure_gdp_state_res() {
    if (!gdp_elastic_) return {};
    const uint64_t gdp_growth = gdp_conv_array_.growth(gdp_conv_bytes_) + gdp_ssm_array_.growth(gdp_ssm_bytes_);
    if (gdp_growth == 0) return {};
    const uint64_t keep_vram = model_.vram_reserve();
    const uint64_t spare = model_.kv_spare_bytes();
    if (gdp_growth > spare) {
        return {model::Status::Refused,
                "nemochonk: elastic GDP state needs +" + std::to_string((gdp_growth + 1048575ull) >> 20) +
                    " MiB (" + std::to_string(spare >> 20) + " MiB free/lendable)"};
    }
    if (!model_.lend_vram_for_kv(gdp_growth)) {
        model_.reclaim_vram_from_kv();
        return {model::Status::Refused, "nemochonk: expert cache cannot lend VRAM for GDP recurrent state"};
    }
    const uint64_t prev_conv = gdp_conv_array_.backed();
    const uint64_t prev_ssm = gdp_ssm_array_.backed();
    std::string err;
    bool oom = false;
    bool ok = gdp_conv_array_.ensure(gdp_conv_bytes_, keep_vram, err, stream_);
    if (!ok && gdp_conv_array_.out_of_memory()) oom = true;
    if (ok) {
        ok = gdp_ssm_array_.ensure(gdp_ssm_bytes_, keep_vram, err, stream_);
        if (!ok && gdp_ssm_array_.out_of_memory()) oom = true;
    }
    if (!ok) {
        if (gdp_conv_array_.backed() > prev_conv) gdp_conv_array_.trim(prev_conv);
        if (gdp_ssm_array_.backed() > prev_ssm) gdp_ssm_array_.trim(prev_ssm);
        model_.reclaim_vram_from_kv();
        model_.expert_cache().sync_device_table(stream_);
        return {oom ? model::Status::Refused : model::Status::Error,
                err.empty() ? "nemochonk: elastic GDP state grow failed" : "nemochonk: elastic GDP state grow failed: " + err};
    }
    model_.expert_cache().sync_device_table(stream_);
    return {};
}

model::Result NemochonkSession::ensure_kv_capacity_res(int64_t need_tokens) {
    if (need_tokens <= 0) return {};
    if (need_tokens > max_ctx_) {
        return {model::Status::Refused, "nemochonk: positions past max_context"};
    }
    if (gdp_elastic_) {
        model::Result gr = ensure_gdp_state_res();
        if (!gr.ok()) return gr;
    }
    const int64_t target = elastic_kv_target_tokens(need_tokens, max_ctx_);
    if (target <= 0) return {};
    const auto& m = model_.meta();
    const uint64_t kv_bytes = elastic_kv_layer_bytes(target, m.head_dim, model_.main_kv_bf16());
    const uint64_t mtp_kv_bytes = model_.mtp_enabled() ? elastic_kv_layer_bytes(target, m.head_dim, model_.mtp_kv_bf16()) : 0;
    const uint64_t idx_bytes = elastic_kv_idx_bytes(target, m.dsa_head_dim, model_.main_idx_bf16());
    const uint64_t mtp_idx_bytes = model_.mtp_enabled() ? elastic_kv_idx_bytes(target, m.dsa_head_dim, model_.mtp_idx_bf16()) : 0;

    uint64_t idx_growth = 0;
    for (const auto& a : dsa_idx_k_arrays_) idx_growth += a.growth(idx_bytes);
    if (model_.mtp_enabled()) idx_growth += mtp_idx_k_array_.growth(mtp_idx_bytes);

    uint64_t kv_growth = 0;
    if (kv_on_host_) {
        for (const auto& a : dsa_kv_host_arrays_) kv_growth += a->growth(kv_bytes);
        if (model_.mtp_enabled()) kv_growth += mtp_kv_host_array_.growth(mtp_kv_bytes);
    } else {
        for (const auto& a : dsa_kv_arrays_) kv_growth += a.growth(kv_bytes);
        if (model_.mtp_enabled()) kv_growth += mtp_kv_array_.growth(mtp_kv_bytes);
    }
    if (idx_growth == 0 && kv_growth == 0) return {};

    // Decide whether to spill this session's DSA KV (+ MTP KV) to pinned UVA host RAM to protect ExpertVramCache
    // from shrinking below its protection floor (or explicit --expert-cache-min-gib).
    bool spill_to_host = false;
    if (!kv_on_host_ && host_kv_opened_) {
        const uint64_t vram_total_growth = idx_growth + kv_growth;
        const uint64_t spare_above_floor = model_.vram_kv_spare_above_floor();
        if (vram_total_growth > spare_above_floor) {
            uint64_t host_need = 0;
            for (const auto& a : dsa_kv_host_arrays_) host_need += a->growth(kv_bytes);
            if (model_.mtp_enabled()) host_need += mtp_kv_host_array_.growth(mtp_kv_bytes);
            if (host_need <= model_.host_kv_spare_bytes() && idx_growth <= model_.kv_spare_bytes()) {
                spill_to_host = true;
            }
        }
    }

    const uint64_t keep_vram = model_.vram_reserve();
    const uint64_t keep_ram = moengine::platform::ram_reserve();

    // ---- Path A: Host-backed DSA KV (either already spilled or spilling now) + VRAM-backed indexer K ----
    if (kv_on_host_ || spill_to_host) {
        uint64_t host_growth = 0;
        for (const auto& a : dsa_kv_host_arrays_) host_growth += a->growth(kv_bytes);
        if (model_.mtp_enabled()) host_growth += mtp_kv_host_array_.growth(mtp_kv_bytes);

        const uint64_t host_spare = model_.host_kv_spare_bytes();
        if (host_growth > host_spare) {
            return {model::Status::Refused,
                    "nemochonk: hybrid host KV needs +" + std::to_string((host_growth + 1048575ull) >> 20) +
                        " MiB host RAM (" + std::to_string(host_spare >> 20) + " MiB free/budgeted)"};
        }
        const uint64_t vram_spare = model_.kv_spare_bytes();
        if (idx_growth > vram_spare) {
            return {model::Status::Refused,
                    "nemochonk: elastic indexer KV needs +" + std::to_string((idx_growth + 1048575ull) >> 20) +
                        " MiB VRAM (" + std::to_string(vram_spare >> 20) + " MiB free/lendable)"};
        }
        if (idx_growth > 0 && !model_.lend_vram_for_kv(idx_growth)) {
            model_.reclaim_vram_from_kv();
            return {model::Status::Refused, "nemochonk: expert cache cannot lend VRAM for indexer KV"};
        }

        std::vector<uint64_t> prev_host_kv(dsa_kv_host_arrays_.size()), prev_idx(dsa_idx_k_arrays_.size());
        for (size_t i = 0; i < dsa_kv_host_arrays_.size(); ++i) prev_host_kv[i] = dsa_kv_host_arrays_[i]->backed();
        for (size_t i = 0; i < dsa_idx_k_arrays_.size(); ++i) prev_idx[i] = dsa_idx_k_arrays_[i].backed();
        const uint64_t prev_mtp_host_kv = mtp_kv_host_array_.backed();
        const uint64_t prev_mtp_idx = mtp_idx_k_array_.backed();

        std::string err;
        bool oom = false;
        bool grew = true;
        for (auto& a : dsa_kv_host_arrays_) {
            if (!a->ensure(kv_bytes, keep_ram, err)) {
                if (a->out_of_memory()) oom = true;
                grew = false;
                break;
            }
        }
        if (grew && model_.mtp_enabled()) {
            if (!mtp_kv_host_array_.ensure(mtp_kv_bytes, keep_ram, err)) {
                if (mtp_kv_host_array_.out_of_memory()) oom = true;
                grew = false;
            }
        }
        if (grew && idx_growth > 0) {
            for (auto& a : dsa_idx_k_arrays_) {
                if (!a.ensure(idx_bytes, keep_vram, err, stream_)) {
                    if (a.out_of_memory()) oom = true;
                    grew = false;
                    break;
                }
            }
            if (grew && model_.mtp_enabled()) {
                if (!mtp_idx_k_array_.ensure(mtp_idx_bytes, keep_vram, err, stream_)) {
                    if (mtp_idx_k_array_.out_of_memory()) oom = true;
                    grew = false;
                }
            }
        }
        // If transitioning from VRAM -> Host with already-backed rows, migrate existing DSA/MTP KV rows D2H
        // strictly within each ElasticHostArray chunk boundary, then release VRAM backing back to ExpertVramCache.
        if (grew && spill_to_host) {
            cudaStream_t cu = static_cast<cudaStream_t>(stream_);
            auto copy_d2h_chunked = [&](uint8_t* dst_host, const uint8_t* src_dev, uint64_t bytes, uint64_t chunk_b) {
                uint64_t off = 0;
                while (off < bytes) {
                    const uint64_t len = std::min<uint64_t>(chunk_b, bytes - off);
                    if (cudaMemcpyAsync(dst_host + off, src_dev + off, static_cast<size_t>(len),
                                        cudaMemcpyDeviceToHost, cu) != cudaSuccess) {
                        (void) cudaGetLastError();
                        return false;
                    }
                    off += len;
                }
                return true;
            };
            bool copied = true;
            for (size_t i = 0; i < dsa_kv_arrays_.size(); ++i) {
                const uint64_t existing = std::min(dsa_kv_arrays_[i].backed(), kv_bytes);
                if (existing > 0) {
                    if (!copy_d2h_chunked(dsa_kv_host_arrays_[i]->data(), dsa_kv_arrays_[i].data(), existing,
                                          dsa_kv_host_arrays_[i]->chunk_bytes())) {
                        copied = false;
                        err = "D2H migration of DSA KV failed";
                        break;
                    }
                }
            }
            if (copied && model_.mtp_enabled()) {
                const uint64_t existing = std::min(mtp_kv_array_.backed(), mtp_kv_bytes);
                if (existing > 0) {
                    if (!copy_d2h_chunked(mtp_kv_host_array_.data(), mtp_kv_array_.data(), existing,
                                          mtp_kv_host_array_.chunk_bytes())) {
                        copied = false;
                        err = "D2H migration of MTP KV failed";
                    }
                }
            }
            if (copied && cudaStreamSynchronize(cu) != cudaSuccess) {
                (void) cudaGetLastError();
                copied = false;
                err = "sync after DSA KV D2H migration failed";
            }
            if (!copied) {
                grew = false;
            }
        }
        if (!grew) {
            for (size_t i = 0; i < dsa_kv_host_arrays_.size(); ++i) {
                if (dsa_kv_host_arrays_[i]->backed() > prev_host_kv[i]) dsa_kv_host_arrays_[i]->trim(prev_host_kv[i]);
            }
            for (size_t i = 0; i < dsa_idx_k_arrays_.size(); ++i) {
                if (dsa_idx_k_arrays_[i].backed() > prev_idx[i]) dsa_idx_k_arrays_[i].trim(prev_idx[i]);
            }
            if (model_.mtp_enabled()) {
                if (mtp_kv_host_array_.backed() > prev_mtp_host_kv) mtp_kv_host_array_.trim(prev_mtp_host_kv);
                if (mtp_idx_k_array_.backed() > prev_mtp_idx) mtp_idx_k_array_.trim(prev_mtp_idx);
            }
            model_.reclaim_vram_from_kv();
            return {oom ? model::Status::Refused : model::Status::Error,
                    err.empty() ? "nemochonk: hybrid host KV grow failed" : "nemochonk: hybrid host KV grow failed: " + err};
        }
        if (spill_to_host) {
            if (stream_ && cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
                (void) cudaGetLastError();
            }
            for (auto& a : dsa_kv_arrays_) a.trim(0);
            if (model_.mtp_enabled()) mtp_kv_array_.trim(0);
            kv_on_host_ = true;
            model_.invalidate_all_kv_graphs();
            model_.reclaim_vram_from_kv();
            model_.expert_cache().sync_device_table(stream_);
            const auto& ec = model_.expert_cache();
            moengine::log::info("moengine nemochonk",
                              "hybrid host KV: slot %d spilled DSA KV to pinned UVA RAM (%lld tokens, %.0f MiB host; expert cache %d / %d slots)",
                              sess_idx_, static_cast<long long>(target),
                              static_cast<double>(host_kv_bytes()) / 1048576.0, ec.active_slots(), ec.max_slots());
        }
        return {};
    }

    // ---- Path B: All-VRAM elastic KV (fast default when ExpertVramCache stays above protection floor) ----
    const uint64_t total_growth = idx_growth + kv_growth;
    const uint64_t spare = model_.kv_spare_bytes();
    if (total_growth > spare) {
        return {model::Status::Refused,
                "nemochonk: elastic KV needs +" + std::to_string((total_growth + 1048575ull) >> 20) +
                    " MiB (" + std::to_string(spare >> 20) + " MiB free/lendable)"};
    }
    if (!model_.lend_vram_for_kv(total_growth)) {
        moengine::log::warn("moengine nemochonk", "elastic KV grow to %lld tokens: expert cache cannot lend %.0f MiB",
                            static_cast<long long>(target), static_cast<double>(total_growth) / 1048576.0);
        model_.reclaim_vram_from_kv();   // return any tail slots the partial lend gave back
        return {model::Status::Refused, "nemochonk: expert cache cannot lend VRAM for elastic KV"};
    }
    std::vector<uint64_t> prev_kv(dsa_kv_arrays_.size()), prev_idx(dsa_idx_k_arrays_.size());
    for (size_t i = 0; i < dsa_kv_arrays_.size(); ++i) prev_kv[i] = dsa_kv_arrays_[i].backed();
    for (size_t i = 0; i < dsa_idx_k_arrays_.size(); ++i) prev_idx[i] = dsa_idx_k_arrays_[i].backed();
    const uint64_t prev_mtp_kv = mtp_kv_array_.backed();
    const uint64_t prev_mtp_idx = mtp_idx_k_array_.backed();

    std::string err;
    bool oom = false;
    auto grow = [&](core::ElasticArray& a, uint64_t bytes) {
        if (a.ensure(bytes, keep_vram, err, stream_)) return true;
        if (a.out_of_memory()) oom = true;
        moengine::log::warn("moengine nemochonk", "elastic KV grow to %lld tokens failed: %s",
                            static_cast<long long>(target), err.c_str());
        return false;
    };
    bool grew = true;
    for (auto& a : dsa_kv_arrays_) {
        if (!grow(a, kv_bytes)) { grew = false; break; }
    }
    if (grew) {
        for (auto& a : dsa_idx_k_arrays_) {
            if (!grow(a, idx_bytes)) { grew = false; break; }
        }
    }
    if (grew && model_.mtp_enabled()) {
        if (!grow(mtp_kv_array_, mtp_kv_bytes) || !grow(mtp_idx_k_array_, mtp_idx_bytes)) grew = false;
    }
    if (!grew) {
        // Leave the session's backing unchanged on failure so Refused obeys ModelSession::kv_back's contract.
        for (size_t i = 0; i < dsa_kv_arrays_.size(); ++i) {
            if (dsa_kv_arrays_[i].backed() > prev_kv[i]) dsa_kv_arrays_[i].trim(prev_kv[i]);
        }
        for (size_t i = 0; i < dsa_idx_k_arrays_.size(); ++i) {
            if (dsa_idx_k_arrays_[i].backed() > prev_idx[i]) dsa_idx_k_arrays_[i].trim(prev_idx[i]);
        }
        if (model_.mtp_enabled()) {
            if (mtp_kv_array_.backed() > prev_mtp_kv) mtp_kv_array_.trim(prev_mtp_kv);
            if (mtp_idx_k_array_.backed() > prev_mtp_idx) mtp_idx_k_array_.trim(prev_mtp_idx);
        }
        model_.reclaim_vram_from_kv();
        return {oom ? model::Status::Refused : model::Status::Error,
                err.empty() ? "nemochonk: elastic KV grow failed" : "nemochonk: elastic KV grow failed: " + err};
    }
    return {};
}

bool NemochonkSession::ensure_kv_capacity(int64_t need_tokens) {
    return ensure_kv_capacity_res(need_tokens).ok();
}

model::Result NemochonkSession::kv_back(int64_t positions) {
    return ensure_kv_capacity_res(positions);
}

std::string NemochonkSession::kv_pool_line() const {
    if (dsa_kv_arrays_.empty()) return {};
    char line[256];
    const auto& ec = model_.expert_cache();
    if (kv_on_host_) {
        std::snprintf(line, sizeof line,
                      "hybrid elastic KV: %lld tokens backed (%.0f MiB VRAM idx, %.0f MiB RAM DSA), expert cache %d / %d slots",
                      static_cast<long long>(kv_backed_tokens()), static_cast<double>(kv_bytes()) / 1048576.0,
                      static_cast<double>(host_kv_bytes()) / 1048576.0, ec.active_slots(), ec.max_slots());
    } else {
        std::snprintf(line, sizeof line, "elastic KV: %lld tokens backed (%.0f MiB), expert cache %d / %d slots",
                      static_cast<long long>(kv_backed_tokens()), static_cast<double>(kv_bytes()) / 1048576.0,
                      ec.active_slots(), ec.max_slots());
    }
    return line;
}

model::ModelSession::KvAdmissionInfo NemochonkSession::kv_admission_info() const {
    KvAdmissionInfo info{};
    if (dsa_kv_arrays_.empty()) return info;
    const auto& m = model_.meta();
    const uint64_t dsa_row = dsa_kv_row_bytes(m.head_dim, model_.main_kv_bf16());
    const uint64_t idx_row = dsa_idx_row_bytes(m.dsa_head_dim, model_.main_idx_bf16());
    uint64_t kv_per_tok = static_cast<uint64_t>(m.n_dsa) * dsa_row;
    uint64_t idx_per_tok = static_cast<uint64_t>(m.n_dsa) * idx_row;
    if (model_.mtp_enabled()) {
        kv_per_tok += dsa_kv_row_bytes(m.head_dim, model_.mtp_kv_bf16());
        idx_per_tok += dsa_idx_row_bytes(m.dsa_head_dim, model_.mtp_idx_bf16());
    }
    const uint64_t vram_per_tok = kv_on_host_ ? idx_per_tok : (kv_per_tok + idx_per_tok);
    if (vram_per_tok == 0) return info;
    const uint64_t used_b = model_.kv_backed_bytes();
    const uint64_t spare_b = model_.kv_spare_bytes();
    const uint64_t total_b = used_b + spare_b;
    info.pooled = true;
    info.vram_bytes_per_token = vram_per_tok;
    info.vram_total_tokens = static_cast<int64_t>(total_b / vram_per_tok);
    info.vram_free_tokens = static_cast<int64_t>(spare_b / vram_per_tok);
    info.vram_used_tokens = std::max<int64_t>(0, info.vram_total_tokens - info.vram_free_tokens);
    info.slot_vram_backed_tokens = kv_backed_tokens();
    if (host_kv_opened_ && kv_per_tok > 0) {
        const uint64_t host_used = model_.host_kv_backed_bytes();
        const uint64_t host_spare = model_.host_kv_spare_bytes();
        info.host_offload = true;
        info.host_bytes_per_token = kv_per_tok;
        info.host_used_bytes = host_used;
        info.host_budget_bytes = host_used + host_spare;
        info.host_total_tokens = static_cast<int64_t>(info.host_budget_bytes / kv_per_tok);
        info.host_free_tokens = static_cast<int64_t>(host_spare / kv_per_tok);
        info.slot_host_backed_tokens = kv_on_host_ ? kv_backed_tokens() : 0;
    }
    return info;
}

void NemochonkSession::kv_room_take() {
    release_prefill_staging();
    if (owns_shared_ && !model_.any_session_kv_on_host()) release_host_kv_staging();
}

int64_t NemochonkSession::kv_ceiling() {
    if (dsa_kv_arrays_.empty()) return -1;
    const auto& m = model_.meta();
    const int64_t backed = kv_backed_tokens();
    const int64_t vram_ceil = elastic_kv_ceiling_tokens(
        backed, max_ctx_, model_.kv_spare_bytes(), m.n_dsa, m.head_dim,
        m.dsa_head_dim, model_.mtp_enabled(), model_.main_kv_bf16(),
        model_.mtp_kv_bf16(), model_.main_idx_bf16(), model_.mtp_idx_bf16());
    if (!host_kv_opened_) return vram_ceil;
    const uint64_t kv_per_tok = static_cast<uint64_t>(m.n_dsa) * dsa_kv_row_bytes(m.head_dim, model_.main_kv_bf16()) +
                                (model_.mtp_enabled() ? dsa_kv_row_bytes(m.head_dim, model_.mtp_kv_bf16()) : 0ull);
    const uint64_t idx_per_tok = static_cast<uint64_t>(m.n_dsa) * dsa_idx_row_bytes(m.dsa_head_dim, model_.main_idx_bf16()) +
                                 (model_.mtp_enabled() ? dsa_idx_row_bytes(m.dsa_head_dim, model_.mtp_idx_bf16()) : 0ull);
    if (kv_per_tok == 0 || idx_per_tok == 0) return vram_ceil;
    const uint64_t add_idx = model_.kv_spare_bytes() / idx_per_tok;
    const uint64_t add_host = model_.host_kv_spare_bytes() / kv_per_tok;
    const uint64_t rem = static_cast<uint64_t>(std::max<int64_t>(0, max_ctx_ - backed));
    const int64_t hybrid_ceil = backed + static_cast<int64_t>(std::min({add_idx, add_host, rem}));
    return kv_on_host_ ? hybrid_ceil : std::max(vram_ceil, hybrid_ceil);
}

bool NemochonkSession::kv_above_base() const {
    return kv_backed_tokens() > 0;
}

int64_t NemochonkSession::trim_kv(int64_t keep) {
    const int64_t before = kv_backed_tokens();
    kv_trim(keep <= 0 ? 0 : keep);
    const int64_t after = kv_backed_tokens();
    return before > after ? before - after : 0;
}


size_t NemochonkSession::running_bytes() const {
    const auto& m = model_.meta();
    const int q_dim = m.gdp_n_qk_heads * m.gdp_qk_head_dim;
    const int k_dim = m.gdp_n_qk_heads * m.gdp_num_householder * m.gdp_qk_head_dim;
    const int v_dim = m.gdp_n_v_heads * m.gdp_num_householder * m.gdp_v_head_dim;
    const RunningStateLayout lay =
        running_state_layout(m.n_gdp, q_dim + k_dim + v_dim, m.gdp_conv_kernel, m.gdp_n_v_heads, m.gdp_v_head_dim,
                             m.gdp_qk_head_dim, model_.mtp_enabled() ? m.dim : 0);
    return sizeof(CacheStateHead) + lay.conv_bytes + lay.ssm_bytes + lay.h_last_bytes;
}

model::Result NemochonkSession::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (!gdp_conv_state_ || !gdp_ssm_state_) return {model::Status::Error, "nemochonk: no running state"};
    if (!save && gdp_elastic_) {
        model::Result gr = ensure_gdp_state_res();
        if (!gr.ok()) return gr;
    }
    if (save && gdp_elastic_ && !gdp_state_backed()) {
        return {model::Status::Error, "nemochonk: GDP running state is not backed"};
    }
    if (pos < 0 || pos > max_ctx_) return {model::Status::Error, "nemochonk: a checkpoint past the context"};
    if (save && mtp_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_mtp_pending(static_cast<int>(pos - last_window_pos_));
    }
    if (save && dflash2_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_dflash2_pending(static_cast<int>(pos - last_window_pos_));
    }
    if (save && pos != cur_pos_) {
        return {model::Status::Error, "nemochonk: a checkpoint at " + std::to_string(pos) +
                                          " while the session is at " + std::to_string(cur_pos_)};
    }
    const auto& m = model_.meta();
    const int q_dim = m.gdp_n_qk_heads * m.gdp_qk_head_dim;
    const int k_dim = m.gdp_n_qk_heads * m.gdp_num_householder * m.gdp_qk_head_dim;
    const int v_dim = m.gdp_n_v_heads * m.gdp_num_householder * m.gdp_v_head_dim;
    const RunningStateLayout lay =
        running_state_layout(m.n_gdp, q_dim + k_dim + v_dim, m.gdp_conv_kernel, m.gdp_n_v_heads, m.gdp_v_head_dim,
                             m.gdp_qk_head_dim, model_.mtp_enabled() ? m.dim : 0);
    CacheStateHead head;
    head.pos = pos;
    head.conv_bytes = lay.conv_bytes;
    head.ssm_bytes = lay.ssm_bytes;
    head.h_last_bytes = lay.h_last_bytes;
    st.head.resize(sizeof(CacheStateHead));
    std::memcpy(st.head.data(), &head, sizeof(CacheStateHead));
    st.regions.clear();
    st.regions.push_back({gdp_conv_state_, lay.conv_bytes});
    st.regions.push_back({gdp_ssm_state_, lay.ssm_bytes});
    if (lay.h_last_bytes > 0 && d_mtp_h_carry_) {
        st.regions.push_back({d_mtp_h_carry_, lay.h_last_bytes});
    }
    st.stream = stream_;
    st.peer_regions.clear();
    st.further.clear();
    return {};
}

model::Result NemochonkSession::running_restored(int64_t pos, const uint8_t* head) {
    if (!head) return {model::Status::Error, "nemochonk: a restored checkpoint has no state header"};
    if (pos < 0 || pos > max_ctx_) return {model::Status::Error, "nemochonk: a restored position past the context"};
    CacheStateHead h;
    std::memcpy(&h, head, sizeof(CacheStateHead));
    if (h.magic != CacheStateHead{}.magic || h.version != CacheStateHead{}.version || h.pos != pos) {
        return {model::Status::Error, "nemochonk: a restored checkpoint has another state layout"};
    }
    const auto& m = model_.meta();
    const int q_dim = m.gdp_n_qk_heads * m.gdp_qk_head_dim;
    const int k_dim = m.gdp_n_qk_heads * m.gdp_num_householder * m.gdp_qk_head_dim;
    const int v_dim = m.gdp_n_v_heads * m.gdp_num_householder * m.gdp_v_head_dim;
    const RunningStateLayout lay =
        running_state_layout(m.n_gdp, q_dim + k_dim + v_dim, m.gdp_conv_kernel, m.gdp_n_v_heads, m.gdp_v_head_dim,
                             m.gdp_qk_head_dim, model_.mtp_enabled() ? m.dim : 0);
    if (h.conv_bytes != lay.conv_bytes || h.ssm_bytes != lay.ssm_bytes || h.h_last_bytes != lay.h_last_bytes) {
        return {model::Status::Error, "nemochonk: a restored checkpoint has another state layout"};
    }
    cur_pos_ = pos;
    last_win_pos_ = -1;
    last_window_pos_ = -1;
    draft_n_ = 0;
    dflash2_stored_ = false;
    dflash2_pending_T_ = 0;
    mtp_pending_T_ = 0;
    mtp_dirty_from_ = std::max(mtp_dirty_from_, pos > 0 ? pos - 1 : 0);
    mtp_h_carry_valid_ = (pos > 0 && lay.h_last_bytes > 0 && d_mtp_h_carry_ != nullptr);
    return {};
}

int64_t NemochonkSession::kv_bytes() const {
    uint64_t total = 0;
    if (!kv_on_host_) {
        for (const auto& a : dsa_kv_arrays_) total += a.backed();
        if (model_.mtp_enabled()) total += mtp_kv_array_.backed();
    }
    for (const auto& a : dsa_idx_k_arrays_) total += a.backed();
    if (model_.mtp_enabled()) total += mtp_idx_k_array_.backed();
    return static_cast<int64_t>(total);
}

uint64_t NemochonkSession::host_kv_bytes() const {
    uint64_t total = 0;
    for (const auto& a : dsa_kv_host_arrays_) {
        if (a) total += a->backed();
    }
    if (model_.mtp_enabled()) total += mtp_kv_host_array_.backed();
    return total;
}

void NemochonkSession::set_host_kv_budget(uint64_t budget_bytes) {
    model_.set_host_kv_budget(budget_bytes);
}

std::vector<model::ModelSession::CardExperts> NemochonkSession::experts_by_card() const {
    int dev = 0;
    cudaGetDevice(&dev);
    const auto& c = model_.expert_cache();
    return {{dev, static_cast<int64_t>(c.active_slots()), model_.expert_cache_vram_bytes()}};
}

bool NemochonkSession::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return model_.expert_cache().sample_expert_map(total, homes, routed);
}

model::Result NemochonkSession::set_low_memory(bool low, int64_t& expert_slots) {
    return set_low_memory_ram(low, expert_slots, -1);
}

model::Result NemochonkSession::set_low_memory_ram(bool low, int64_t& expert_slots, int64_t ram_keep_mib) {
    if (low) {
        release_prefill_staging();
        release_host_kv_staging();
    }
    std::string err;
    if (!model_.sleep_expert_cache_ram(low, expert_slots, ram_keep_mib, err)) {
        return {model::Status::Error, err};
    }
    model_.expert_cache().sync_device_table(stream_);
    const cudaError_t se =
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));  // sync-ok: SLEEP/WAKE lifecycle transition
    if (se != cudaSuccess) {
        return {model::Status::Error, std::string("nemochonk sleep table sync: ") + cudaGetErrorString(se)};
    }
    return {};
}

model::Result NemochonkSession::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    std::string err;
    if (!model_.set_vram_reserve_mib(mib, expert_slots, err)) {
        return {model::Status::Error, err};
    }
    model_.expert_cache().sync_device_table(stream_);
    const cudaError_t se =
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));  // sync-ok: VRAM reserve table sync
    if (se != cudaSuccess) {
        return {model::Status::Error, std::string("nemochonk vram reserve table sync: ") + cudaGetErrorString(se)};
    }
    return {};
}

std::string NemochonkSession::info_words() const {
    const auto& c = model_.expert_cache();
    const char* kv_name = model_.main_kv_bf16() ? "bf16" : "fp8_ds_mla";
    char buf[512];
    std::snprintf(
        buf, sizeof buf,
        "kv=%s spill_total=%lld expert_slots=%lld expert_cache_mib=%lld gpu_weight_mib=%lld "
        "ram_experts_mib=%lld host_embedding_mib=%lld host_vision_mib=%lld ram_pinned=%d pool_workers=%d ",
        kv_name,
        static_cast<long long>(c.total_experts()),
        static_cast<long long>(c.active_slots()),
        static_cast<long long>(model_.expert_cache_vram_bytes() >> 20),
        static_cast<long long>(model_.weight_bytes() >> 20),
        static_cast<long long>(model_.resident_host_expert_bytes() >> 20),
        static_cast<long long>(model_.tok_embeddings_host_bytes() >> 20),
        static_cast<long long>(model_.vision_host_bytes() >> 20),
        model_.host_expert_arena_pinned() ? 1 : 0,
        model_.pool_workers());
    return buf;
}

size_t NemochonkSession::cells_bytes(int64_t positions) const {
    if (positions < 0 || positions > max_ctx_) return 0;
    const auto& m = model_.meta();
    return cells_bytes_for(m.n_dsa, model_.mtp_enabled() ? 1 : 0, positions, m.head_dim, m.dsa_head_dim,
                           model_.main_kv_bf16(), model_.mtp_kv_bf16(), model_.main_idx_bf16(), model_.mtp_idx_bf16());
}

model::Result NemochonkSession::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    const auto& m = model_.meta();
    if (positions < 0 || positions > max_ctx_) return {model::Status::Error, "nemochonk: positions past the context"};
    if (positions > cur_pos_) {
        return {model::Status::Error, "nemochonk: positions past the session's position"};
    }
    if (mtp_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_mtp_pending(static_cast<int>(positions - last_window_pos_));
    }
    if (dflash2_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_dflash2_pending(static_cast<int>(positions - last_window_pos_));
    }
    if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: the window before a cell save failed"};
    }
    kv.clear();
    if (positions == 0) return {};
    const int n_mtp = model_.mtp_enabled() ? 1 : 0;
    const int n_layers = m.n_dsa + n_mtp;
    kv.reserve(static_cast<size_t>(n_layers));
    const size_t rows = static_cast<size_t>(positions);
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    if (kv_on_host_ && cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: synchronizing before host DSA cache save failed"};
    }
    const auto down = [cu](const uint8_t* src, bool is_host, core::ConversationBuffer& to, size_t bytes) {
        return to.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
            if (is_host) {
                std::memcpy(p, src + at, n);
                return true;
            }
            return cudaMemcpyAsync(p, src + at, n, cudaMemcpyDeviceToHost, cu) == cudaSuccess;
        });
    };
    for (int l = 0; l < n_layers; ++l) {
        const bool is_mtp = l >= m.n_dsa;
        const bool bf16_kv = is_mtp ? model_.mtp_kv_bf16() : model_.main_kv_bf16();
        const bool bf16_idx = is_mtp ? model_.mtp_idx_bf16() : model_.main_idx_bf16();
        const size_t kv_bytes = rows * dsa_kv_row_bytes(m.head_dim, bf16_kv);
        const size_t idx_bytes = rows * dsa_idx_row_bytes(m.dsa_head_dim, bf16_idx);
        const uint8_t* kv_dev;
        const uint8_t* idx_dev;
        if (l < m.n_dsa) {
            kv_dev = dsa_kv_data(l);
            idx_dev = dsa_idx_k_arrays_[static_cast<size_t>(l)].data();
        } else {
            kv_dev = mtp_kv_data();
            idx_dev = mtp_idx_k_array_.data();
        }
        core::ConversationKv k;
        k.format = kCacheCellFormat;
        k.page_size = 1;
        k.cells = positions;
        k.heads = 1;
        k.head_dim = m.head_dim;
        k.idx_dim = m.dsa_head_dim;
        k.k.resize_for_overwrite(kv_bytes);
        k.k_scale.resize_for_overwrite(idx_bytes);
        if (!down(kv_dev, kv_on_host_, k.k, kv_bytes) || !down(idx_dev, false, k.k_scale, idx_bytes)) {
            return {model::Status::Error, "nemochonk: reading a DSA cache back failed"};
        }
        kv.push_back(std::move(k));
    }
    if (cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: synchronizing a DSA cache save failed"};
    }
    return {};
}

model::Result NemochonkSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    const auto& m = model_.meta();
    if (positions < 0 || positions > max_ctx_) return {model::Status::Error, "nemochonk: positions past the context"};
    if (positions == 0) {
        cur_pos_ = 0;
        last_win_pos_ = -1;
        last_window_pos_ = -1;
        draft_n_ = 0;
        dflash2_stored_ = false;
        dflash2_pending_T_ = 0;
        mtp_dirty_from_ = 0;
        mtp_pending_T_ = 0;
        mtp_h_carry_valid_ = false;
        return {};
    }
    const int n_mtp = model_.mtp_enabled() ? 1 : 0;
    const int n_layers = m.n_dsa + n_mtp;
    if (kv.size() != static_cast<size_t>(n_layers)) {
        return {model::Status::Error, "nemochonk: a parked conversation has other caches"};
    }
    if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: the window before a cell restore failed"};
    }
    if (!ensure_kv_capacity(positions)) {
        return {model::Status::Error, "nemochonk: elastic KV grow failed on restore"};
    }
    const size_t rows = static_cast<size_t>(positions);
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    const auto up = [cu](uint8_t* dst, bool is_host, const core::ConversationBuffer& from, size_t bytes) {
        return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
            if (is_host) {
                std::memcpy(dst + at, p, n);
                return true;
            }
            return cudaMemcpyAsync(dst + at, p, n, cudaMemcpyHostToDevice, cu) == cudaSuccess;
        });
    };
    for (int l = 0; l < n_layers; ++l) {
        const bool is_mtp = l >= m.n_dsa;
        const bool bf16_kv = is_mtp ? model_.mtp_kv_bf16() : model_.main_kv_bf16();
        const bool bf16_idx = is_mtp ? model_.mtp_idx_bf16() : model_.main_idx_bf16();
        const size_t kv_bytes = rows * dsa_kv_row_bytes(m.head_dim, bf16_kv);
        const size_t idx_bytes = rows * dsa_idx_row_bytes(m.dsa_head_dim, bf16_idx);
        const core::ConversationKv& k = kv[static_cast<size_t>(l)];
        if (k.format != kCacheCellFormat || k.page_size != 1 || k.cells != positions || k.heads != 1 ||
            k.head_dim != m.head_dim || k.idx_dim != m.dsa_head_dim || k.pooled_rows != 0 ||
            k.k.size() < kv_bytes || k.k_scale.size() < idx_bytes) {
            return {model::Status::Error, "nemochonk: a parked conversation has other caches"};
        }
        uint8_t* kv_dev;
        uint8_t* idx_dev;
        if (l < m.n_dsa) {
            kv_dev = dsa_kv_data(l);
            idx_dev = dsa_idx_k_arrays_[static_cast<size_t>(l)].data();
        } else {
            kv_dev = mtp_kv_data();
            idx_dev = mtp_idx_k_array_.data();
        }
        if (!up(kv_dev, kv_on_host_, k.k, kv_bytes) || !up(idx_dev, false, k.k_scale, idx_bytes)) {
            return {model::Status::Error, "nemochonk: writing a DSA cache back failed"};
        }
    }
    if (cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: synchronizing a DSA cache restore failed"};
    }
    cur_pos_ = positions;
    last_win_pos_ = -1;
    last_window_pos_ = -1;
    draft_n_ = 0;
    dflash2_stored_ = false;
    dflash2_pending_T_ = 0;
    mtp_pending_T_ = 0;
    mtp_dirty_from_ = std::max(mtp_dirty_from_, positions > 0 ? positions - 1 : 0);
    return {};
}

size_t NemochonkSession::shareable_block_bytes(int32_t block_tokens) const {
    return block_tokens > 0 ? cells_bytes(block_tokens) : 0;
}

bool NemochonkSession::supports_paged_ram_kv() const {
    return model_.meta().n_dsa > 0;
}

model::Result NemochonkSession::save_kv_blocks(int32_t block_tokens, int32_t first_block, int32_t end_block,
                                               const std::vector<uint8_t*>& page_ptrs,
                                               std::vector<core::ConversationKv>* tail_kv, int64_t total_positions) {
    const auto& m = model_.meta();
    if (block_tokens <= 0) return {model::Status::Error, "nemochonk: invalid block_tokens"};
    if (total_positions < 0 || total_positions > max_ctx_) {
        return {model::Status::Error, "nemochonk: positions past the context"};
    }
    if (total_positions > cur_pos_) {
        return {model::Status::Error, "nemochonk: positions past the session's position"};
    }
    if (first_block < 0 || end_block < first_block ||
        static_cast<int64_t>(end_block) * block_tokens > total_positions ||
        page_ptrs.size() != static_cast<size_t>(end_block - first_block)) {
        return {model::Status::Error, "nemochonk: invalid paged KV block range"};
    }
    if (mtp_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_mtp_pending(static_cast<int>(total_positions - last_window_pos_));
    }
    if (dflash2_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_dflash2_pending(static_cast<int>(total_positions - last_window_pos_));
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    if (cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: the window before a paged KV save failed"};
    }
    if (tail_kv != nullptr) tail_kv->clear();
    if (total_positions == 0) return {};

    if (kv_on_host_ && cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: synchronizing before host paged DSA KV save failed"};
    }
    const int n_mtp = model_.mtp_enabled() ? 1 : 0;
    const int n_layers = m.n_dsa + n_mtp;
    for (int32_t b = first_block; b < end_block; ++b) {
        uint8_t* dst = page_ptrs[static_cast<size_t>(b - first_block)];
        if (dst == nullptr) return {model::Status::Error, "nemochonk: null host KV page pointer"};
        const size_t row_off = static_cast<size_t>(b) * static_cast<size_t>(block_tokens);
        for (int l = 0; l < n_layers; ++l) {
            const bool is_mtp = l >= m.n_dsa;
            const bool bf16_kv = is_mtp ? model_.mtp_kv_bf16() : model_.main_kv_bf16();
            const bool bf16_idx = is_mtp ? model_.mtp_idx_bf16() : model_.main_idx_bf16();
            const size_t kv_row = dsa_kv_row_bytes(m.head_dim, bf16_kv);
            const size_t idx_row = dsa_idx_row_bytes(m.dsa_head_dim, bf16_idx);
            const size_t kv_bytes = static_cast<size_t>(block_tokens) * kv_row;
            const size_t idx_bytes = static_cast<size_t>(block_tokens) * idx_row;
            const uint8_t* kv_dev = is_mtp ? mtp_kv_data() : dsa_kv_data(l);
            const uint8_t* idx_dev =
                is_mtp ? mtp_idx_k_array_.data() : dsa_idx_k_arrays_[static_cast<size_t>(l)].data();
            if (kv_on_host_) {
                std::memcpy(dst, kv_dev + row_off * kv_row, kv_bytes);
            } else if (cudaMemcpyAsync(dst, kv_dev + row_off * kv_row, kv_bytes, cudaMemcpyDeviceToHost, cu) !=
                       cudaSuccess) {
                return {model::Status::Error, "nemochonk: reading a paged DSA KV block back failed"};
            }
            if (cudaMemcpyAsync(dst + kv_bytes, idx_dev + row_off * idx_row, idx_bytes, cudaMemcpyDeviceToHost, cu) !=
                cudaSuccess) {
                return {model::Status::Error, "nemochonk: reading a paged DSA KV block back failed"};
            }
            dst += kv_bytes + idx_bytes;
        }
    }

    const int64_t full_pos = (total_positions / block_tokens) * block_tokens;
    const int64_t rem = total_positions - full_pos;
    if (tail_kv != nullptr && rem > 0) {
        tail_kv->reserve(static_cast<size_t>(n_layers));
        const auto down = [cu](const uint8_t* src, bool is_host, core::ConversationBuffer& to, size_t bytes) {
            return to.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
                if (is_host) {
                    std::memcpy(p, src + at, n);
                    return true;
                }
                return cudaMemcpyAsync(p, src + at, n, cudaMemcpyDeviceToHost, cu) == cudaSuccess;
            });
        };
        for (int l = 0; l < n_layers; ++l) {
            const bool is_mtp = l >= m.n_dsa;
            const bool bf16_kv = is_mtp ? model_.mtp_kv_bf16() : model_.main_kv_bf16();
            const bool bf16_idx = is_mtp ? model_.mtp_idx_bf16() : model_.main_idx_bf16();
            const size_t kv_row = dsa_kv_row_bytes(m.head_dim, bf16_kv);
            const size_t idx_row = dsa_idx_row_bytes(m.dsa_head_dim, bf16_idx);
            const size_t kv_bytes = static_cast<size_t>(rem) * kv_row;
            const size_t idx_bytes = static_cast<size_t>(rem) * idx_row;
            const uint8_t* kv_dev = is_mtp ? mtp_kv_data() : dsa_kv_data(l);
            const uint8_t* idx_dev =
                is_mtp ? mtp_idx_k_array_.data() : dsa_idx_k_arrays_[static_cast<size_t>(l)].data();
            core::ConversationKv k;
            k.format = kCacheCellFormat;
            k.page_size = 1;
            k.cells = rem;
            k.heads = 1;
            k.head_dim = m.head_dim;
            k.idx_dim = m.dsa_head_dim;
            k.k.resize_for_overwrite(kv_bytes);
            k.k_scale.resize_for_overwrite(idx_bytes);
            if (!down(kv_dev + static_cast<size_t>(full_pos) * kv_row, kv_on_host_, k.k, kv_bytes) ||
                !down(idx_dev + static_cast<size_t>(full_pos) * idx_row, false, k.k_scale, idx_bytes)) {
                return {model::Status::Error, "nemochonk: reading trailing DSA KV cells back failed"};
            }
            tail_kv->push_back(std::move(k));
        }
    }

    if (cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: synchronizing paged DSA KV save failed"};
    }
    return {};
}

model::Result NemochonkSession::restore_kv_blocks(int32_t block_tokens, const std::vector<const uint8_t*>& page_ptrs,
                                                  const std::vector<core::ConversationKv>& tail_kv,
                                                  int64_t total_positions) {
    const auto& m = model_.meta();
    if (block_tokens <= 0) return {model::Status::Error, "nemochonk: invalid block_tokens"};
    if (total_positions < 0 || total_positions > max_ctx_) {
        return {model::Status::Error, "nemochonk: positions past the context"};
    }
    if (total_positions == 0) {
        cur_pos_ = 0;
        last_win_pos_ = -1;
        last_window_pos_ = -1;
        draft_n_ = 0;
        dflash2_stored_ = false;
        dflash2_pending_T_ = 0;
        mtp_dirty_from_ = 0;
        mtp_pending_T_ = 0;
        mtp_h_carry_valid_ = false;
        return {};
    }
    const int64_t full_blocks = total_positions / block_tokens;
    const int64_t full_pos = full_blocks * block_tokens;
    const int64_t rem = total_positions - full_pos;
    const int n_mtp = model_.mtp_enabled() ? 1 : 0;
    const int n_layers = m.n_dsa + n_mtp;
    if (page_ptrs.size() != static_cast<size_t>(full_blocks) ||
        (rem > 0 && tail_kv.size() != static_cast<size_t>(n_layers))) {
        return {model::Status::Error, "nemochonk: paged KV block count mismatch on restore"};
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    if (cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: the window before a paged KV restore failed"};
    }
    if (!ensure_kv_capacity(total_positions)) {
        return {model::Status::Error, "nemochonk: elastic KV grow failed on paged restore"};
    }
    for (int64_t b = 0; b < full_blocks; ++b) {
        const uint8_t* src = page_ptrs[static_cast<size_t>(b)];
        if (src == nullptr) return {model::Status::Error, "nemochonk: null host KV page pointer on restore"};
        const size_t row_off = static_cast<size_t>(b) * static_cast<size_t>(block_tokens);
        for (int l = 0; l < n_layers; ++l) {
            const bool is_mtp = l >= m.n_dsa;
            const bool bf16_kv = is_mtp ? model_.mtp_kv_bf16() : model_.main_kv_bf16();
            const bool bf16_idx = is_mtp ? model_.mtp_idx_bf16() : model_.main_idx_bf16();
            const size_t kv_row = dsa_kv_row_bytes(m.head_dim, bf16_kv);
            const size_t idx_row = dsa_idx_row_bytes(m.dsa_head_dim, bf16_idx);
            const size_t kv_bytes = static_cast<size_t>(block_tokens) * kv_row;
            const size_t idx_bytes = static_cast<size_t>(block_tokens) * idx_row;
            uint8_t* kv_dev = is_mtp ? mtp_kv_data() : dsa_kv_data(l);
            uint8_t* idx_dev = is_mtp ? mtp_idx_k_array_.data() : dsa_idx_k_arrays_[static_cast<size_t>(l)].data();
            if (kv_on_host_) {
                std::memcpy(kv_dev + row_off * kv_row, src, kv_bytes);
            } else if (cudaMemcpyAsync(kv_dev + row_off * kv_row, src, kv_bytes, cudaMemcpyHostToDevice, cu) !=
                       cudaSuccess) {
                return {model::Status::Error, "nemochonk: writing a paged DSA KV block failed"};
            }
            if (cudaMemcpyAsync(idx_dev + row_off * idx_row, src + kv_bytes, idx_bytes, cudaMemcpyHostToDevice, cu) !=
                cudaSuccess) {
                return {model::Status::Error, "nemochonk: writing a paged DSA KV block failed"};
            }
            src += kv_bytes + idx_bytes;
        }
    }
    if (rem > 0) {
        const auto up = [cu](uint8_t* dst, bool is_host, const core::ConversationBuffer& from, size_t bytes) {
            return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                if (is_host) {
                    std::memcpy(dst + at, p, n);
                    return true;
                }
                return cudaMemcpyAsync(dst + at, p, n, cudaMemcpyHostToDevice, cu) == cudaSuccess;
            });
        };
        for (int l = 0; l < n_layers; ++l) {
            const bool is_mtp = l >= m.n_dsa;
            const bool bf16_kv = is_mtp ? model_.mtp_kv_bf16() : model_.main_kv_bf16();
            const bool bf16_idx = is_mtp ? model_.mtp_idx_bf16() : model_.main_idx_bf16();
            const size_t kv_row = dsa_kv_row_bytes(m.head_dim, bf16_kv);
            const size_t idx_row = dsa_idx_row_bytes(m.dsa_head_dim, bf16_idx);
            const size_t kv_bytes = static_cast<size_t>(rem) * kv_row;
            const size_t idx_bytes = static_cast<size_t>(rem) * idx_row;
            const core::ConversationKv& k = tail_kv[static_cast<size_t>(l)];
            if (k.format != kCacheCellFormat || k.page_size != 1 || k.cells != rem || k.heads != 1 ||
                k.head_dim != m.head_dim || k.idx_dim != m.dsa_head_dim || k.pooled_rows != 0 ||
                k.k.size() < kv_bytes || k.k_scale.size() < idx_bytes) {
                return {model::Status::Error, "nemochonk: trailing paged KV cache mismatch"};
            }
            uint8_t* kv_dev = is_mtp ? mtp_kv_data() : dsa_kv_data(l);
            uint8_t* idx_dev = is_mtp ? mtp_idx_k_array_.data() : dsa_idx_k_arrays_[static_cast<size_t>(l)].data();
            if (!up(kv_dev + static_cast<size_t>(full_pos) * kv_row, kv_on_host_, k.k, kv_bytes) ||
                !up(idx_dev + static_cast<size_t>(full_pos) * idx_row, false, k.k_scale, idx_bytes)) {
                return {model::Status::Error, "nemochonk: writing trailing DSA KV cells failed"};
            }
        }
    }
    if (cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: synchronizing paged DSA KV restore failed"};
    }
    cur_pos_ = total_positions;
    last_win_pos_ = -1;
    last_window_pos_ = -1;
    draft_n_ = 0;
    dflash2_stored_ = false;
    dflash2_pending_T_ = 0;
    mtp_pending_T_ = 0;
    mtp_dirty_from_ = std::max(mtp_dirty_from_, total_positions > 0 ? total_positions - 1 : 0);
    return {};
}

model::Result NemochonkSession::set_history(const int32_t* tokens, int64_t n) {
    (void)tokens;
    if (n < 0) return {model::Status::Error, "nemochonk: invalid history"};
    return {};
}


}  // namespace moengine::models::nemochonk
