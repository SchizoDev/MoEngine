#include "models/nemochonk/model.hpp"
#include "moengine/core/expert_cache.hpp"
#include "moengine/plugins/registry.hpp"
#include "models/nemochonk/session.hpp"

#include "moengine/core/device.hpp"
#include "moengine/core/device_copy.hpp"
#include "moengine/core/vmm.hpp"
#include "moengine/kernels/mx_screen.hpp"
#include "moengine/models/nemochonk/elastic_kv.hpp"
#include "moengine/platform/memory.hpp"
#include "moengine/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <fstream>
#include <numeric>
#include <cstring>
#include <thread>

namespace moengine::models::nemochonk {
namespace {

inline uint64_t align_up(uint64_t v, uint64_t a = 256) {
    return (v + a - 1) & ~(a - 1);
}

struct PendingTensor {
    std::string name;
    bool to_f32 = false;
    bool to_mxfp8 = false;
    bool mxfp8_scaled = false;
    bool custom_repack = false;
    bool in_repack_slab = false;
    int32_t rows = 0;
    int32_t cols = 0;
    uint64_t custom_src_unit = 0;
    uint64_t custom_dst_unit = 0;
    int qscale_file = -1;
    uint64_t qscale_off = 0;
    uint64_t off = 0;
    uint64_t out_bytes = 0;
    void** dst_ptr = nullptr;
};

constexpr uint64_t kExpertExtentStep = core::kElasticExpertExtentStep;

}  // namespace

void NemochonkModel::register_kv_session(NemochonkSession* session) {
    kv_sessions_.push_back(session);
}

void NemochonkModel::unregister_kv_session(NemochonkSession* session) {
    kv_sessions_.erase(std::remove(kv_sessions_.begin(), kv_sessions_.end(), session), kv_sessions_.end());
}

void NemochonkModel::clear_shared_owner_for(const NemochonkSession* owner) {
    if (!owner) return;
    for (NemochonkSession* session : kv_sessions_) {
        if (session) session->clear_shared_owner_if(owner);
    }
}

bool NemochonkModel::any_session_kv_on_host() const {
    for (const NemochonkSession* session : kv_sessions_) {
        if (session && session->kv_on_host()) return true;
    }
    return false;
}

void NemochonkModel::invalidate_all_kv_graphs() {
    for (NemochonkSession* session : kv_sessions_) {
        if (session) session->invalidate_kv_graphs();
    }
    batch_shared_.graphs.clear();
    batch_shared_.seen.clear();
}

uint64_t NemochonkModel::kv_backed_bytes() const {
    uint64_t total = 0;
    for (const NemochonkSession* session : kv_sessions_) {
        if (!session) continue;
        const int64_t bytes = session->kv_bytes();
        if (bytes > 0) total = moengine::program::saturating_add_bytes(total, (uint64_t) bytes);
    }
    return total;
}

uint64_t NemochonkModel::host_kv_backed_bytes() const {
    uint64_t total = 0;
    for (const NemochonkSession* session : kv_sessions_) {
        if (!session) continue;
        total = moengine::program::saturating_add_bytes(total, session->host_kv_bytes());
    }
    return total;
}

uint64_t NemochonkModel::host_kv_spare_bytes() const {
    const uint64_t avail = moengine::platform::available_memory();
    const uint64_t keep = moengine::platform::ram_reserve();
    uint64_t spare = avail > keep ? avail - keep : 0;
    if (host_kv_budget_given_) {
        const uint64_t used = host_kv_backed_bytes();
        const uint64_t left = host_kv_budget_bytes_ > used ? host_kv_budget_bytes_ - used : 0;
        spare = std::min(spare, left);
    }
    return spare;
}

uint64_t NemochonkModel::kv_spare_bytes() const {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    uint64_t spare = free_b > vram_reserve_ ? static_cast<uint64_t>(free_b) - vram_reserve_ : 0;
    if (expert_cache_vram_.data() && expert_cache_.max_slots() > 0) {
        spare = moengine::program::saturating_add_bytes(
            spare, expert_cache_.releasable_bytes(expert_cache_vram_.backed()));
    }
    if (kv_budget_active_) {
        const uint64_t backed = kv_backed_bytes();
        const uint64_t left = kv_budget_plan_.limit_bytes > backed ? kv_budget_plan_.limit_bytes - backed : 0;
        spare = std::min(spare, left);
    }
    return spare;
}

uint64_t NemochonkModel::vram_kv_spare_above_floor() const {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    uint64_t spare = free_b > vram_reserve_ ? static_cast<uint64_t>(free_b) - vram_reserve_ : 0;
    if (expert_cache_vram_.data() && expert_cache_.max_slots() > 0) {
        const uint64_t backed = expert_cache_vram_.backed();
        const uint64_t blob_b = meta_.expert_blob_bytes();
        const int floor_s = std::max(expert_cache_.min_slots(), expert_cache_floor_slots_);
        const uint64_t floor_b = static_cast<uint64_t>(floor_s) * blob_b;
        const uint64_t keep_aligned = ((floor_b + kExpertExtentStep - 1ull) / kExpertExtentStep) * kExpertExtentStep;
        if (backed > keep_aligned) {
            const uint64_t rel = ((backed - keep_aligned) / kExpertExtentStep) * kExpertExtentStep;
            spare = moengine::program::saturating_add_bytes(spare, rel);
        }
    }
    if (kv_budget_active_) {
        const uint64_t backed = kv_backed_bytes();
        const uint64_t left = kv_budget_plan_.limit_bytes > backed ? kv_budget_plan_.limit_bytes - backed : 0;
        spare = std::min(spare, left);
    }
    return spare;
}

bool NemochonkModel::lend_vram_for_kv_above_floor(uint64_t need_bytes, int floor_slots) {
    if (need_bytes == 0) return true;
    if (!expert_cache_vram_.data() || expert_cache_.max_slots() <= 0) return false;
    if (expert_promo_.promo_pending) {
        (void) cudaDeviceSynchronize();  // sync-ok: drain pending expert promotion DMA before KV lend
        expert_promo_.promo_pending = false;
    }
    const int eff_floor = std::max(expert_cache_.min_slots(), floor_slots);
    const uint64_t blob_b = meta_.expert_blob_bytes();
    for (int attempt = 0; attempt < 8; ++attempt) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const uint64_t shortfall = expert_cache_vram_shortfall(need_bytes, free_b, vram_reserve_);
        if (shortfall == 0) return true;
        const int before = expert_cache_.active_slots();
        if (before <= eff_floor) return false;
        const uint64_t max_shed_bytes = static_cast<uint64_t>(before - eff_floor) * blob_b;
        // Shed enough to cross at least one 32 MiB extent boundary so ElasticArray::trim() releases physical VRAM.
        const uint64_t shed_bytes = std::min(shortfall + kExpertExtentStep, max_shed_bytes);
        if (shed_bytes == 0) return false;
        expert_cache_.shrink_by_bytes(shed_bytes, expert_cache_vram_);
        const int after = expert_cache_.active_slots();
        if (after == before) return false;
        moengine::log::info("moengine nemochonk", "elastic KV: expert cache lends %d slots (%d -> %d)", before - after, before,
                          after);
    }
    return false;
}

bool NemochonkModel::lend_vram_for_kv(uint64_t need_bytes) {
    return lend_vram_for_kv_above_floor(need_bytes, expert_cache_.min_slots());
}

void NemochonkModel::reclaim_vram_from_kv() {
    if (!expert_cache_vram_.data() || expert_cache_.active_slots() >= expert_cache_.max_slots()) return;
    const int before = expert_cache_.active_slots();
    expert_cache_.regrow(expert_cache_vram_, vram_reserve_);
    const int after = expert_cache_.active_slots();
    if (after > before) {
        moengine::log::info("moengine nemochonk", "expert cache reclaims %d slots (%d -> %d)", after - before, before,
                          after);
    }
}

bool NemochonkModel::host_expert_arena_pinned() const {
    if (!direct_source_ || !direct_source_->arena) return false;
    if (ram_layer_resident_.empty()) return direct_source_->arena->registered_bytes > 0;
    bool any_resident = false;
    for (size_t i = 0; i < ram_layer_resident_.size(); ++i) {
        if (!ram_layer_resident_[i]) continue;
        any_resident = true;
        if (i >= ram_layer_pinned_.size() || !ram_layer_pinned_[i]) return false;
    }
    return any_resident;
}

bool NemochonkModel::set_vram_reserve_mib(int64_t mib, int64_t& expert_slots, std::string& err) {
    const cudaError_t se = cudaDeviceSynchronize();  // sync-ok: VRAM reserve adjustment
    if (se != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("nemochonk vram reserve sync: ") + cudaGetErrorString(se);
        return false;
    }
    expert_promo_.promo_pending = false;
    vram_reserve_ = static_cast<uint64_t>(std::max<int64_t>(0, mib)) << 20;
    if (expert_cache_vram_.data() && expert_cache_.max_slots() > 0) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "nemochonk vram reserve: cudaMemGetInfo failed";
            return false;
        }
        if (free_b < vram_reserve_) {
            for (int attempt = 0; attempt < 8; ++attempt) {
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                    (void) cudaGetLastError();
                    break;
                }
                if (free_b >= vram_reserve_) break;
                const int before = expert_cache_.active_slots();
                const uint64_t shortfall = vram_reserve_ - static_cast<uint64_t>(free_b);
                expert_cache_.shrink_by_bytes(shortfall + kExpertExtentStep, expert_cache_vram_);
                if (expert_cache_.active_slots() == before) break;
            }
        } else if (expert_cache_.active_slots() < expert_cache_.max_slots()) {
            expert_cache_.regrow(expert_cache_vram_, vram_reserve_);
        }
    }
    expert_slots = expert_cache_.active_slots();
    return true;
}

bool NemochonkModel::sleep_expert_cache(bool low, int64_t& expert_slots, std::string& err) {
    const cudaError_t se = cudaDeviceSynchronize();  // sync-ok: SLEEP/WAKE lifecycle transition
    if (se != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("nemochonk sleep sync: ") + cudaGetErrorString(se);
        return false;
    }
    expert_promo_.promo_pending = false;
    if (low) {
        const int before = expert_cache_.active_slots();
        const uint64_t backed_before = expert_cache_vram_.backed();
        if (expert_cache_vram_.data() && before > 0) {
            expert_cache_.drain_all(expert_cache_vram_);
            expert_cache_.sync_device_table(nullptr);
        }
        const uint64_t backed_after = expert_cache_vram_.backed();
        moengine::log::info("moengine nemochonk",
                            "SLEEP: released %d VRAM expert slots (%.2f GiB -> %.2f GiB, 0 SSD writes)", before,
                            static_cast<double>(backed_before) / (1024.0 * 1024.0 * 1024.0),
                            static_cast<double>(backed_after) / (1024.0 * 1024.0 * 1024.0));
    } else {
        const int before = expert_cache_.active_slots();
        if (expert_cache_vram_.data() && before < expert_cache_.max_slots()) {
            expert_cache_.regrow(expert_cache_vram_, vram_reserve_);
        }
        const int after = expert_cache_.active_slots();
        moengine::log::info("moengine nemochonk", "WAKE: restored %d VRAM expert slots (%d -> %d, %.2f GiB)",
                            after - before, before, after,
                            static_cast<double>(expert_cache_vram_.backed()) / (1024.0 * 1024.0 * 1024.0));
    }
    expert_slots = expert_cache_.active_slots();
    return true;
}

bool NemochonkModel::sleep_expert_cache_ram(bool low, int64_t& expert_slots, int64_t ram_keep_mib, std::string& err) {
    if (low) {
        if (!sleep_expert_cache(true, expert_slots, err)) return false;
        if (ram_keep_mib < 0 || !direct_source_ || !direct_source_->arena || !direct_source_->arena->sheddable ||
            ram_layer_resident_.empty() || ram_layer_bounds_.size() != ram_layer_resident_.size() + 1) {
            return true;
        }
        const uint64_t page = moengine::platform::system_page_size();
        bool aligned = page > 0 &&
                       (reinterpret_cast<uintptr_t>(direct_source_->arena->base) % page == 0);
        if (aligned) {
            for (uint64_t b : ram_layer_bounds_) {
                if (b % page != 0) {
                    aligned = false;
                    break;
                }
            }
        }
        if (!aligned) {
            moengine::log::warn("moengine nemochonk",
                                "SLEEP: skipping RAM expert shed (layer bounds are not OS-page-aligned)");
            return true;
        }
        const uint64_t keep_bytes = static_cast<uint64_t>(ram_keep_mib) << 20;
        size_t shed_layers = 0;
        uint64_t shed_bytes = 0;
        for (size_t l = ram_layer_resident_.size(); l-- > 0 && resident_host_expert_bytes_ > keep_bytes;) {
            if (!ram_layer_resident_[l]) continue;
            const uint64_t off = ram_layer_bounds_[l];
            const uint64_t len = ram_layer_bounds_[l + 1] - off;
            if (ram_layer_pinned_[l]) {
                if (!direct_source_->arena->unregister_slice(l)) continue;
                ram_layer_pinned_[l] = 0;
            }
            if (moengine::platform::drop_mapped_view(direct_source_->arena->base, direct_source_->arena->capacity,
                                                     off, len)) {
                ram_layer_resident_[l] = 0;
                resident_host_expert_bytes_ = resident_host_expert_bytes_ >= len ? (resident_host_expert_bytes_ - len) : 0;
                ++shed_layers;
                shed_bytes += len;
            } else {
                (void) direct_source_->arena->register_slice(l);
                ram_layer_pinned_[l] = direct_source_->arena->slice_is_pinned(l) ? 1 : 0;
                break;
            }
        }
        if (shed_layers > 0) {
            moengine::log::info("moengine nemochonk",
                                "SLEEP: shed %zu/%zu RAM expert layers (%.2f GiB freed, %.2f GiB kept, 0 SSD writes)",
                                shed_layers, ram_layer_resident_.size(),
                                static_cast<double>(shed_bytes) / (1024.0 * 1024.0 * 1024.0),
                                static_cast<double>(resident_host_expert_bytes_) / (1024.0 * 1024.0 * 1024.0));
        }
        return true;
    }

    // WAKE: reload any shed RAM expert layers from read-only .safetensors BEFORE regrowing VRAM expert cache.
    std::vector<uint8_t> need_mask(ram_layer_resident_.size(), 0);
    size_t missing = 0;
    for (size_t l = 0; l < ram_layer_resident_.size(); ++l) {
        if (!ram_layer_resident_[l]) {
            need_mask[l] = 1;
            ++missing;
        }
    }
    if (missing > 0) {
        if (!direct_source_ || !direct_source_->checkpoint || !direct_source_->arena ||
            !direct_source_->arena->valid()) {
            err = "nemochonk wake: missing direct checkpoint source for shed RAM experts";
            return false;
        }
        load::DirectExpertsReport rep{};
        std::vector<uint8_t> completed;
        const bool ok = load::build_direct_experts(
            direct_source_->checkpoint->shard_index(), meta_, direct_source_->arena->data(),
            direct_source_->arena->capacity, std::max(1, pool_workers_), rep, err, !include_mtp_,
            &need_mask, &completed);
        size_t reloaded = 0;
        for (size_t l = 0; l < ram_layer_resident_.size() && l < completed.size(); ++l) {
            if (completed[l] && !ram_layer_resident_[l]) {
                ram_layer_resident_[l] = 1;
                resident_host_expert_bytes_ += (ram_layer_bounds_[l + 1] - ram_layer_bounds_[l]);
                (void) direct_source_->arena->register_slice(l);
                ram_layer_pinned_[l] = direct_source_->arena->slice_is_pinned(l) ? 1 : 0;
                ++reloaded;
            }
        }
        if (!ok) {
            return false;
        }
        moengine::log::info("moengine nemochonk",
                            "WAKE: reloaded %zu RAM expert layers (%.2f GiB in %.1fs, 0 SSD writes)",
                            reloaded, static_cast<double>(rep.bytes) / (1024.0 * 1024.0 * 1024.0), rep.seconds);
    }
    return sleep_expert_cache(false, expert_slots, err);
}

NemochonkModel::~NemochonkModel() {
    if (!expert_profile_save_.empty() && expert_profile_layers_ > 0 && meta_.num_experts > 0 &&
        expert_cache_.max_slots() > 0) {
        std::vector<uint8_t> resident;
        std::vector<double> heat;
        if (expert_cache_.snapshot_learned_state(resident, heat) &&
            resident.size() == static_cast<size_t>(expert_profile_layers_) * static_cast<size_t>(meta_.num_experts)) {
            const auto ranked = core::rank_learned_profile(expert_profile_layers_, meta_.num_experts, resident, heat, {});
            std::string perr;
            if (core::write_expert_profile(expert_profile_save_, expert_profile_layers_, meta_.num_experts, ranked, perr)) {
                moengine::log::info("moengine nemochonk", "expert profile saved to %s (%dx%d)",
                                    expert_profile_save_.c_str(), expert_profile_layers_, meta_.num_experts);
            } else {
                moengine::log::warn("moengine nemochonk", "could not save expert profile to %s: %s",
                                    expert_profile_save_.c_str(), perr.c_str());
            }
        }
    }
    if (expert_cache_.hits + expert_cache_.misses > 0) {
        double rate = 100.0 * static_cast<double>(expert_cache_.hits) /
                      static_cast<double>(expert_cache_.hits + expert_cache_.misses);
        moengine::log::info("moengine nemochonk", "expert cache stats: %llu hits / %llu misses (%.1f%% hit rate)",
                          static_cast<unsigned long long>(expert_cache_.hits),
                          static_cast<unsigned long long>(expert_cache_.misses), rate);
    }
    if (device_ >= 0) {
        if (cudaSetDevice(device_) == cudaSuccess) {
            if (cudaDeviceSynchronize() != cudaSuccess) {  // sync-ok: model destructor drain
                (void) cudaGetLastError();
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    for (auto& kv : steering_tables_) {
        if (kv.second && kv.second->d_basis) cudaFree(kv.second->d_basis);
    }
    steering_tables_.clear();
    if (d_steer_bases_) {
        cudaFree(d_steer_bases_);
        d_steer_bases_ = nullptr;
    }
    if (d_slot_mods_) {
        cudaFree(d_slot_mods_);
        d_slot_mods_ = nullptr;
    }
    expert_cache_.set_drain_hook({});
    expert_cache_.free_device_table();
    if (draft_head_screen_) cudaFree(draft_head_screen_);
    if (head_screen_) cudaFree(head_screen_);
    if (dense_repack_slab_) cudaFree(dense_repack_slab_);
    if (weight_dev_) cudaFree(weight_dev_);
    if (tok_embeddings_host_) cudaFreeHost(tok_embeddings_host_);
}

model::Result NemochonkModel::ensure_steering_device_tables() {
    std::lock_guard<std::mutex> lock(steering_mu_);
    if (d_steer_bases_ != nullptr && d_slot_mods_ != nullptr) return {};
    if (d_steer_bases_ == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&d_steer_bases_),
                       static_cast<size_t>(kMaxSteerSets) * sizeof(kernels::SteerBasisDev)) != cudaSuccess) {
            (void) cudaGetLastError();
            return {model::Status::Error, "nemochonk: cudaMalloc failed for d_steer_bases_"};
        }
        cudaMemset(d_steer_bases_, 0, static_cast<size_t>(kMaxSteerSets) * sizeof(kernels::SteerBasisDev));
    }
    if (d_slot_mods_ == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&d_slot_mods_),
                       static_cast<size_t>(kMaxSteerSlots) * sizeof(core::SlotModifier)) != cudaSuccess) {
            (void) cudaGetLastError();
            return {model::Status::Error, "nemochonk: cudaMalloc failed for d_slot_mods_"};
        }
        std::vector<core::SlotModifier> defaults(static_cast<size_t>(kMaxSteerSlots));
        core::device_copy(d_slot_mods_, defaults.data(), defaults.size() * sizeof(core::SlotModifier),
                          cudaMemcpyHostToDevice);
    }
    return {};
}

model::Result NemochonkModel::update_slot_modifier_device(int32_t slot, const core::SlotModifier& mod, void* stream) {
    if (slot < 0 || slot >= kMaxSteerSlots) {
        return {model::Status::Error, "nemochonk: slot index exceeds kMaxSteerSlots"};
    }
    if (model::Result r = ensure_steering_device_tables(); !r.ok()) return r;
    if (cudaMemcpyAsync(d_slot_mods_ + slot, &mod, sizeof(core::SlotModifier), cudaMemcpyHostToDevice,
                        static_cast<cudaStream_t>(stream)) != cudaSuccess) {
        (void) cudaGetLastError();
        return {model::Status::Error, "nemochonk: SlotModifier upload failed"};
    }
    return {};
}

model::Result NemochonkModel::ensure_steering_gpu(int32_t steer_id, const core::SteeringBank& bank) {
    if (steer_id < 0) return {};
    if (steer_id >= kMaxSteerSets) {
        return {model::Status::Error, "nemochonk: steer_id exceeds kMaxSteerSets (64)"};
    }
    if (model::Result r = ensure_steering_device_tables(); !r.ok()) return r;
    const core::SteeringVectorSet* set = bank.get(steer_id);
    if (set == nullptr) return {model::Status::Error, "nemochonk: the steering set this slot names is not loaded"};
    std::lock_guard<std::mutex> lock(steering_mu_);
    if (steering_tables_.find(steer_id) != steering_tables_.end()) return {};
    if (set->n_streams != 1) {
        return {model::Status::Error, "nemochonk: steering sets must hold one residual stream"};
    }
    if (set->n_layers <= 0 || set->n_points <= 0 || set->n_points > 16 || set->hidden_size <= 0) {
        return {model::Status::Error, "nemochonk: invalid steering set geometry"};
    }
    if (set->hidden_size != meta_.dim) {
        return {model::Status::Error, "nemochonk: the steering set is " + std::to_string(set->hidden_size) +
                                           " wide, the model's hidden size is " + std::to_string(meta_.dim)};
    }
    const size_t expected = static_cast<size_t>(set->n_layers) * static_cast<size_t>(set->n_points) *
                            static_cast<size_t>(set->hidden_size);
    if (set->vectors.size() != expected) {
        return {model::Status::Error, "nemochonk: the steering set's vector count does not match its shape"};
    }
    auto table = std::make_unique<SteeringGpuTable>();
    table->n_layers = set->n_layers;
    table->rank = set->n_points;
    table->dim = set->hidden_size;
    table->mode = set->mode & (core::kSteerProjectOut | core::kSteerAdditive);
    table->layer_active.assign(static_cast<size_t>(table->n_layers), 0);
    const size_t layer_floats = static_cast<size_t>(table->rank) * static_cast<size_t>(table->dim);
    for (int32_t l = 0; l < table->n_layers; ++l) {
        const float* row = set->vectors.data() + static_cast<size_t>(l) * layer_floats;
        for (size_t i = 0; i < layer_floats; ++i) {
            if (row[i] != 0.0f) {
                table->layer_active[static_cast<size_t>(l)] = 1;
                break;
            }
        }
    }
    if (cudaMalloc(reinterpret_cast<void**>(&table->d_basis), expected * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        return {model::Status::Error, "nemochonk: cudaMalloc failed for the steering basis"};
    }
    if (core::device_copy(table->d_basis, set->vectors.data(), expected * sizeof(float), cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(table->d_basis);
        table->d_basis = nullptr;
        return {model::Status::Error, "nemochonk: the steering basis did not reach the card"};
    }
    kernels::SteerBasisDev dev_desc{};
    dev_desc.d_basis = table->d_basis;
    dev_desc.n_layers = table->n_layers;
    dev_desc.rank = table->rank;
    dev_desc.dim = table->dim;
    dev_desc.default_mode = table->mode;
    if (core::device_copy(d_steer_bases_ + steer_id, &dev_desc, sizeof(kernels::SteerBasisDev),
                          cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(table->d_basis);
        table->d_basis = nullptr;
        return {model::Status::Error, "nemochonk: SteerBasisDev descriptor upload failed"};
    }
    const bool first_upload = steering_tables_.empty();
    steering_tables_.emplace(steer_id, std::move(table));
    any_steering_uploaded_.store(true, std::memory_order_release);
    if (first_upload) {
        batch_shared_.graphs.clear();
        batch_shared_.seen.clear();
    }
    return {};
}

const SteeringGpuTable* NemochonkModel::steering_gpu(int32_t steer_id) const {
    if (steer_id < 0) return nullptr;
    std::lock_guard<std::mutex> lock(steering_mu_);
    const auto it = steering_tables_.find(steer_id);
    return it == steering_tables_.end() ? nullptr : it->second.get();
}

model::Result NemochonkModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                   std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void)sessions;
    if (!req.source || !req.source.data) {
        return {model::Status::Error, "nemochonk: requires direct .safetensors checkpoint source"};
    }
    source_keep_ = req.source.data;
    auto* direct = static_cast<load::DirectSource*>(req.source.data.get());
    direct_source_ = direct;
    const load::DirectCheckpoint& ckpt = *direct->checkpoint;
    meta_ = ckpt.meta();
    include_mtp_ = !ckpt.skip_mtp_experts();
    const safetensors::ShardIndex& idx = ckpt.shard_index();

    host_expert_arena_ = direct->arena ? direct->arena->data() : nullptr;
    host_expert_arena_bytes_ = direct->arena ? direct->arena->capacity : 0;
    host_expert_layer_bytes_ = load::direct_expert_layer_bytes(meta_);
    resident_host_expert_bytes_ = host_expert_arena_bytes_;
    ram_layer_bounds_.clear();
    ram_layer_resident_.clear();
    ram_layer_pinned_.clear();
    if (direct->arena && host_expert_arena_bytes_ > 0) {
        ram_layer_bounds_ = load::direct_expert_layer_bounds(meta_, include_mtp_);
        const size_t n_ram_layers = ram_layer_bounds_.size() > 1 ? ram_layer_bounds_.size() - 1 : 0;
        ram_layer_resident_.assign(n_ram_layers, 1);
        ram_layer_pinned_.assign(n_ram_layers, 0);
        for (size_t i = 0; i < n_ram_layers; ++i) {
            ram_layer_pinned_[i] = direct->arena->slice_is_pinned(i) ? 1 : 0;
        }
    }

    desc_.arch = "nemochonk";
    desc_.n_layers = static_cast<int64_t>(meta_.blocks.size());
    xform_.reset();
    for (const auto& [tname, tcfg] : req.transforms) {
        const TransformPluginVTable* vt = plugins::PluginRegistry::instance().find_transform(tname);
        if (vt == nullptr) continue;
        if ((vt->kind_flags & (TRANSFORM_KIND_LINEAR_OVERRIDE | TRANSFORM_KIND_MOE_ROUTE |
                               TRANSFORM_KIND_SPEC_VERIFY | TRANSFORM_KIND_WEIGHT_REPACK)) == 0u) {
            continue;
        }
        auto exec = std::make_unique<plugins::TransformGpuExecutor>();
        std::string xerr;
        if (!exec->init(vt, tcfg.c_str(), 128, xerr) || !exec->warmup(nullptr, xerr)) {
            return {model::Status::Error, "nemochonk: transform plugin '" + tname + "' init failed: " + xerr};
        }
        xform_ = std::move(exec);
        break;
    }
    desc_.n_embd = meta_.dim;
    desc_.n_vocab = meta_.vocab_size;
    desc_.n_expert = meta_.num_experts;
    desc_.n_expert_used = meta_.num_experts_per_tok;
    desc_.n_ff_exp = meta_.expert_hidden_dim;
    desc_.n_expert_shared = meta_.num_shared_experts;
    desc_.context_length = meta_.max_position_embeddings;

    if (req.max_context <= 0)
        return {model::Status::Error, "nemochonk: context length was not resolved"};
    if (req.max_context > meta_.max_position_embeddings)
        return {model::Status::Error, "nemochonk: --max-model-len " + std::to_string(req.max_context) +
                                          " exceeds the supported maximum of " +
                                          std::to_string(meta_.max_position_embeddings) +
                                          " tokens (checkpoint max_position_embeddings)"};
    max_ctx_ = req.max_context;

    // Resolve DSA KV & indexer dtypes from runtime --kv / --kv-cache-dtype + checkpoint metadata.
    // Mistral's upstream vLLM serving path applies global cache_config (fp8_ds_mla by default, or bfloat16 when
    // explicitly requested) to both main DSA and MTP sparse-MQA layers; mtp.dsa.fp8_kv_cache in params.json does not
    // establish a BF16 MTP override in vLLM. Matching global cache_config saves 496 B/tok (~172 MiB at 346K) of VRAM
    // for expert cache slots with zero target KLD impact (MTP is speculative-only).
    if (req.kv == "bf16" || req.kv == "bfloat16") {
        main_kv_bf16_ = true;
        mtp_kv_bf16_ = true;
    } else if (req.kv == "fp8" || req.kv == "fp8_ds_mla") {
        main_kv_bf16_ = false;
        mtp_kv_bf16_ = false;
    } else {
        main_kv_bf16_ = !meta_.dsa_fp8_kv_cache;
        mtp_kv_bf16_ = main_kv_bf16_;
    }
    main_idx_bf16_ = !meta_.dsa_fp8_indexer;
    mtp_idx_bf16_ = !meta_.mtp_fp8_indexer;
    bf16_conv_state_ = true;

    int dev = req.gpus.cards.empty() ? 0 : req.gpus.cards[0].device;
    if (cudaSetDevice(dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return {model::Status::Error, "nemochonk: cudaSetDevice failed"};
    }
    device_ = dev;

    std::vector<PendingTensor> pending;
    uint64_t total_dev = 0;

    auto add_tensor = [&](const std::string& name, bool to_f32, void** dst_ptr, std::string& err) -> bool {
        const safetensors::TensorEntry* te = idx.find(name);
        if (!te) {
            err = "nemochonk: missing tensor " + name;
            return false;
        }
        uint64_t out_b = te->nbytes();
        if (to_f32 && te->dtype == safetensors::Dtype::BF16) out_b = te->nbytes() * 2;
        total_dev = align_up(total_dev, 256);
        PendingTensor pt;
        pt.name = name;
        pt.to_f32 = to_f32;
        pt.off = total_dev;
        pt.out_bytes = out_b;
        pt.dst_ptr = dst_ptr;
        pending.push_back(std::move(pt));
        total_dev += out_b;
        return true;
    };

    int mxfp8_matrices = 0, mxfp8_scaled_matrices = 0, mxfp8_repacked_matrices = 0, bf16_matrices = 0;
    uint64_t total_repack_dev = 0;
    repack_descs_.clear();
    auto add_bf16_dense = [&](const std::string& name, DenseMatrix* dst, std::string& err) -> bool {
        const safetensors::TensorEntry* te = idx.find(name);
        if (!te) {
            err = "nemochonk: missing BF16 tensor " + name;
            return false;
        }
        if (te->shape.size() != 2 || te->dtype != safetensors::Dtype::BF16) {
            err = "nemochonk: expected 2D BF16 tensor for " + name;
            return false;
        }
        const int rows = static_cast<int>(te->shape[0]);
        const int cols = static_cast<int>(te->shape[1]);
        const uint64_t bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 2ull;
        if (rows <= 0 || cols <= 0 || te->nbytes() != bytes) {
            err = "nemochonk: bad BF16 shape for " + name;
            return false;
        }
        total_dev = align_up(total_dev, 256);
        const uint64_t off = total_dev;
        PendingTensor pt;
        pt.name = name;
        pt.off = off;
        pt.out_bytes = bytes;
        pt.dst_ptr = reinterpret_cast<void**>(&dst->planes);
        pending.push_back(std::move(pt));
        total_dev += bytes;
        dst->rows = rows;
        dst->cols = cols;
        dst->bf16 = true;
        ++bf16_matrices;
        return true;
    };
    auto add_mxfp8 = [&](const std::string& name, DenseMatrix* dst, std::string& err) -> bool {
        std::string src_shard;
        const safetensors::TensorEntry* te = idx.find(name, &src_shard);
        if (!te) {
            err = "nemochonk: missing MXFP8 source tensor " + name;
            return false;
        }
        if (te->shape.size() != 2 || te->dtype != safetensors::Dtype::BF16) {
            err = "nemochonk: expected 2D BF16 tensor for MXFP8 conversion of " + name;
            return false;
        }
        const int rows = static_cast<int>(te->shape[0]);
        const int cols = static_cast<int>(te->shape[1]);
        const uint64_t expected_bf16_bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 2ull;
        if (rows <= 0 || cols <= 0 || (rows % 128) != 0 || (cols % 128) != 0 || te->nbytes() != expected_bf16_bytes) {
            err = "nemochonk: MXFP8 dense shape/size for " + name + " must be [rows, cols] with both multiples of 128";
            return false;
        }
        // Only pack MXFP8 when the upstream checkpoint explicitly ships companion `.qscale_weight` scales.
        // Plain BF16 weights without `.qscale_weight` load verbatim in native BF16 (no heuristic PTQ) into
        // `dense_repack_slab_` so `SWITCH_TRANSFORM` can swap base <-> :fast in place without reloading the model.
        std::string qname = name.size() >= 7 && name.compare(name.size() - 7, 7, ".weight") == 0
                                ? name.substr(0, name.size() - 7) + ".qscale_weight"
                                : name + ".qscale_weight";
        std::string qshard;
        const safetensors::TensorEntry* qs = idx.find(qname, &qshard);
        if (!qs) {
            repack_descs_.push_back(RepackTensorDesc{
                .name = name,
                .rows = rows,
                .cols = cols,
                .dst = dst,
                .shard_path = src_shard,
                .file_offset = te->file_offset,
                .bf16_bytes = expected_bf16_bytes,
            });
            if (xform_ != nullptr && xform_->has_weight_repack()) {
                WeightRepackQuery wq{};
                wq.arch = "nemochonk";
                wq.tensor_name = name.c_str();
                wq.src_fmt = static_cast<uint32_t>(ENGINE_FMT_BF16);
                wq.rows = rows;
                wq.cols = cols;
                uint32_t dst_fmt = 0;
                uint64_t dst_bytes = 0, src_unit = 0, dst_unit = 0;
                const uint64_t expect_mx8 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / 128) * 132ull;
                if (xform_->supports_weight_repack(wq, dst_fmt, dst_bytes, src_unit, dst_unit) &&
                    dst_fmt == static_cast<uint32_t>(ENGINE_FMT_MXFP8) && dst_bytes == expect_mx8 &&
                    src_unit > 0 && dst_unit > 0) {
                    total_repack_dev = align_up(total_repack_dev, 256);
                    const uint64_t off = total_repack_dev;
                    PendingTensor pt;
                    pt.name = name;
                    pt.custom_repack = true;
                    pt.in_repack_slab = true;
                    pt.rows = rows;
                    pt.cols = cols;
                    pt.custom_src_unit = src_unit;
                    pt.custom_dst_unit = dst_unit;
                    pt.off = off;
                    pt.out_bytes = dst_bytes;
                    pt.dst_ptr = reinterpret_cast<void**>(&dst->planes);
                    pending.push_back(std::move(pt));
                    total_repack_dev += dst_bytes;
                    dst->rows = rows;
                    dst->cols = cols;
                    dst->bf16 = false;
                    ++mxfp8_matrices;
                    ++mxfp8_repacked_matrices;
                    return true;
                }
            }
            total_repack_dev = align_up(total_repack_dev, 256);
            const uint64_t off = total_repack_dev;
            PendingTensor pt;
            pt.name = name;
            pt.in_repack_slab = true;
            pt.off = off;
            pt.out_bytes = expected_bf16_bytes;
            pt.dst_ptr = reinterpret_cast<void**>(&dst->planes);
            pending.push_back(std::move(pt));
            total_repack_dev += expected_bf16_bytes;
            dst->rows = rows;
            dst->cols = cols;
            dst->bf16 = true;
            ++bf16_matrices;
            return true;
        }
        int qscale_file = -1;
        uint64_t qscale_off = 0;
        if (qs) {
            const uint64_t want = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / 32) * 4ull;
            if (qs->dtype != safetensors::Dtype::F32 || qs->shape.size() != 2 || qs->shape[0] != rows ||
                qs->shape[1] != cols / 32 || qs->nbytes() != want) {
                err = "nemochonk: companion " + qname + " is not F32[" + std::to_string(rows) + "][" +
                      std::to_string(cols / 32) + "]";
                return false;
            }
            qscale_file = reads.file(qshard);
            qscale_off = qs->file_offset;
        }
        const uint64_t bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / 128) * 132ull;
        total_dev = align_up(total_dev, 256);
        const uint64_t off = total_dev;
        PendingTensor pt;
        pt.name = name;
        pt.to_mxfp8 = true;
        pt.mxfp8_scaled = qs != nullptr;
        pt.qscale_file = qscale_file;
        pt.qscale_off = qscale_off;
        pt.off = off;
        pt.out_bytes = bytes;
        pt.dst_ptr = reinterpret_cast<void**>(&dst->planes);
        pending.push_back(std::move(pt));
        total_dev += bytes;
        dst->rows = rows;
        dst->cols = cols;
        dst->bf16 = false;
        ++mxfp8_matrices;
        if (qs) ++mxfp8_scaled_matrices;
        return true;
    };

    std::string err;
    // Keep tok_embeddings.weight (1.61 GiB) in pinned host RAM to free +1.61 GiB VRAM; the mapping lets the
    // decode/MTP gather kernel read rows over zero-copy while prefill host-gathers rows into pinned staging.
    {
        std::string emb_shard;
        const safetensors::TensorEntry* emb_te = idx.find("tok_embeddings.weight", &emb_shard);
        if (!emb_te) return {model::Status::Error, "nemochonk: missing tok_embeddings.weight"};
        if (cudaHostAlloc(reinterpret_cast<void**>(&tok_embeddings_host_), emb_te->nbytes(), cudaHostAllocMapped) !=
            cudaSuccess) {
            return {model::Status::Error, "nemochonk: cudaHostAlloc failed for tok_embeddings.weight"};
        }
        void* emb_dev = nullptr;
        if (cudaHostGetDevicePointer(&emb_dev, tok_embeddings_host_, 0) != cudaSuccess) {
            return {model::Status::Error, "nemochonk: cudaHostGetDevicePointer failed for tok_embeddings.weight"};
        }
        tok_embeddings_device_ = reinterpret_cast<const uint16_t*>(emb_dev);
        tok_embeddings_host_bytes_ = emb_te->nbytes();
        core::LoadItem emb_item;
        emb_item.file = reads.file(emb_shard);
        emb_item.off = emb_te->file_offset;
        emb_item.bytes = emb_te->nbytes();
        emb_item.host = reinterpret_cast<uint8_t*>(tok_embeddings_host_);
        emb_item.conv = core::Conv::Copy;
        reads.add(emb_item);
    }

    if (!add_mxfp8("output.weight", &output_weight_, err) ||
        !add_tensor("norm.weight", true, reinterpret_cast<void**>(&final_norm_), err) ||
        !add_tensor("wide_residual_readout.read_logit", true, reinterpret_cast<void**>(&final_read_logit_), err)) {
        return {model::Status::Error, err};
    }

    blocks_.resize(meta_.blocks.size());
    for (size_t i = 0; i < meta_.blocks.size(); ++i) {
        BlockWeights& bw = blocks_[i];
        bw.spec = meta_.blocks[i];
        const std::string mp = "layers." + std::to_string(bw.spec.mixer_sublayer) + ".";
        if (!add_tensor(mp + "attention_norm.weight", true, reinterpret_cast<void**>(&bw.attn_norm), err) ||
            !add_tensor(mp + "attention_connection.reader.read_logit", true,
                        reinterpret_cast<void**>(&bw.attn_conn.read_logit), err) ||
            !add_tensor(mp + "attention_connection.writer.write_logit", true,
                        reinterpret_cast<void**>(&bw.attn_conn.write_logit), err) ||
            !add_tensor(mp + "attention_connection.writer.discount.retention_logit", true,
                        reinterpret_cast<void**>(&bw.attn_conn.retention_logit), err)) {
            return {model::Status::Error, err};
        }

        if (bw.spec.mixer == load::MixerKind::Gdp) {
            if (!add_mxfp8(mp + "attention.wq.weight", &bw.gdp.wq, err) ||
                !add_mxfp8(mp + "attention.wk.weight", &bw.gdp.wk, err) ||
                !add_mxfp8(mp + "attention.wv.weight", &bw.gdp.wv, err) ||
                !add_mxfp8(mp + "attention.wo_gate.weight", &bw.gdp.wo_gate, err) ||
                !add_mxfp8(mp + "attention.wo.weight", &bw.gdp.wo, err) ||
                !add_tensor(mp + "attention.w_decay.weight", false, reinterpret_cast<void**>(&bw.gdp.w_decay), err) ||
                !add_tensor(mp + "attention.w_beta.weight", false, reinterpret_cast<void**>(&bw.gdp.w_beta), err) ||
                !add_tensor(mp + "attention.decay.A_log", true, reinterpret_cast<void**>(&bw.gdp.a_log), err) ||
                !add_tensor(mp + "attention.decay.dt_bias", true, reinterpret_cast<void**>(&bw.gdp.dt_bias), err) ||
                !add_tensor(mp + "attention.o_norm.weight", true, reinterpret_cast<void**>(&bw.gdp.o_norm), err)) {
                return {model::Status::Error, err};
            }
            const safetensors::TensorEntry* qc = idx.find(mp + "attention.q_conv1d.weight");
            const safetensors::TensorEntry* kc = idx.find(mp + "attention.k_conv1d.weight");
            const safetensors::TensorEntry* vc = idx.find(mp + "attention.v_conv1d.weight");
            if (!qc || !kc || !vc) {
                return {model::Status::Error, "nemochonk: missing GDP conv1d weights in " + mp};
            }
            total_dev = align_up(total_dev, 256);
            uint64_t q_b = (qc->dtype == safetensors::Dtype::BF16) ? qc->nbytes() * 2 : qc->nbytes();
            uint64_t k_b = (kc->dtype == safetensors::Dtype::BF16) ? kc->nbytes() * 2 : kc->nbytes();
            uint64_t v_b = (vc->dtype == safetensors::Dtype::BF16) ? vc->nbytes() * 2 : vc->nbytes();
            auto add_conv = [&](const std::string& n, uint64_t off, uint64_t bytes, void** dst_ptr) {
                PendingTensor pt;
                pt.name = n;
                pt.to_f32 = true;
                pt.off = off;
                pt.out_bytes = bytes;
                pt.dst_ptr = dst_ptr;
                pending.push_back(std::move(pt));
            };
            add_conv(mp + "attention.q_conv1d.weight", total_dev, q_b,
                     reinterpret_cast<void**>(&bw.gdp.conv_w));
            add_conv(mp + "attention.k_conv1d.weight", total_dev + q_b, k_b, nullptr);
            add_conv(mp + "attention.v_conv1d.weight", total_dev + q_b + k_b, v_b, nullptr);
            total_dev += q_b + k_b + v_b;
        } else {
            if (!add_mxfp8(mp + "attention.wq.weight", &bw.dsa.wq, err) ||
                !add_mxfp8(mp + "attention.wk.weight", &bw.dsa.wk, err) ||
                !add_mxfp8(mp + "attention.wv.weight", &bw.dsa.wv, err) ||
                !add_mxfp8(mp + "attention.wo.weight", &bw.dsa.wo, err)) {
                return {model::Status::Error, err};
            }
            if (bw.spec.has_indexer) {
                if (!add_tensor(mp + "attention.indexer.q_input_norm.weight", true,
                                reinterpret_cast<void**>(&bw.dsa.idx_q_norm_w), err) ||
                    !add_tensor(mp + "attention.indexer.q_input_norm.bias", true,
                                reinterpret_cast<void**>(&bw.dsa.idx_q_norm_b), err) ||
                    !add_tensor(mp + "attention.indexer.k_norm.weight", true,
                                reinterpret_cast<void**>(&bw.dsa.idx_k_norm_w), err) ||
                    !add_tensor(mp + "attention.indexer.k_norm.bias", true,
                                reinterpret_cast<void**>(&bw.dsa.idx_k_norm_b), err) ||
                    !add_mxfp8(mp + "attention.indexer.wq_b.weight", &bw.dsa.idx_wq, err) ||
                    !add_bf16_dense(mp + "attention.indexer.wk.weight", &bw.dsa.idx_wk, err) ||
                    !add_tensor(mp + "attention.indexer.weights_proj.weight", false,
                                reinterpret_cast<void**>(&bw.dsa.idx_w_proj), err)) {
                    return {model::Status::Error, err};
                }
            }
        }

        if (bw.spec.ffn != load::FfnKind::None) {
            const std::string fp = "layers." + std::to_string(bw.spec.ffn_sublayer) + ".";
            if (!add_tensor(fp + "ffn_norm.weight", true, reinterpret_cast<void**>(&bw.ffn_norm), err) ||
                !add_tensor(fp + "ffn_connection.reader.read_logit", true,
                            reinterpret_cast<void**>(&bw.ffn_conn.read_logit), err) ||
                !add_tensor(fp + "ffn_connection.writer.write_logit", true,
                            reinterpret_cast<void**>(&bw.ffn_conn.write_logit), err) ||
                !add_tensor(fp + "ffn_connection.writer.discount.retention_logit", true,
                            reinterpret_cast<void**>(&bw.ffn_conn.retention_logit), err)) {
                return {model::Status::Error, err};
            }
            if (bw.spec.ffn == load::FfnKind::Dense) {
                if (!add_mxfp8(fp + "ffn.ffn.w1.weight", &bw.dense.w1, err) ||
                    !add_mxfp8(fp + "ffn.ffn.w2.weight", &bw.dense.w2, err)) {
                    return {model::Status::Error, err};
                }
            } else {
                if (!add_tensor(fp + "shortcut_moe_reader.read_logit", true,
                                reinterpret_cast<void**>(&bw.moe.shortcut_read_logit), err) ||
                    !add_tensor(fp + "shortcut_moe_pre_norm.weight", true,
                                reinterpret_cast<void**>(&bw.moe.shortcut_norm), err) ||
                    !add_bf16_dense(fp + "gate.weight", &bw.moe.gate, err) ||
                    !add_tensor(fp + "router_biases", true, reinterpret_cast<void**>(&bw.moe.router_biases), err) ||
                    !add_bf16_dense(fp + "routed_expert_down_proj.weight", &bw.moe.down_proj, err) ||
                    !add_tensor(fp + "routed_expert_norm.weight", true,
                                reinterpret_cast<void**>(&bw.moe.routed_norm), err) ||
                    !add_bf16_dense(fp + "routed_expert_up_proj.weight", &bw.moe.up_proj, err) ||
                    !add_mxfp8(fp + "shared_experts.w1.weight", &bw.moe.shared_w1, err) ||
                    !add_mxfp8(fp + "shared_experts.w2.weight", &bw.moe.shared_w2, err)) {
                    return {model::Status::Error, err};
                }
            }
        }
    }

    const bool has_dflash2 = ckpt.has_dflash2();
    if (has_dflash2) {
        // A checkpoint carrying a DFlash 2 section uses the block drafter instead of MTP.
        mtp_enabled_ = false;
    }
    if (meta_.has_mtp && req.spec >= 2 && !has_dflash2 && include_mtp_) {
        const int want_win = std::min(req.spec, 8);
        const std::string mp = "mtp_layers.0.";
        bool ok_mtp =
            add_tensor("mtp_norm_e.weight", true, reinterpret_cast<void**>(&mtp_.norm_e), err) &&
            add_tensor("mtp_norm_h.weight", true, reinterpret_cast<void**>(&mtp_.norm_h), err) &&
            add_tensor("mtp_norm.weight", true, reinterpret_cast<void**>(&mtp_.norm), err) &&
            add_mxfp8("mtp_linear.weight", &mtp_.linear, err) &&
            add_tensor(mp + "attention_norm.weight", true, reinterpret_cast<void**>(&mtp_.attn_norm), err) &&
            add_mxfp8(mp + "attention.wq.weight", &mtp_.dsa.wq, err) &&
            add_mxfp8(mp + "attention.wk.weight", &mtp_.dsa.wk, err) &&
            add_mxfp8(mp + "attention.wv.weight", &mtp_.dsa.wv, err) &&
            add_mxfp8(mp + "attention.wo.weight", &mtp_.dsa.wo, err) &&
            add_tensor(mp + "attention.indexer.q_input_norm.weight", true,
                       reinterpret_cast<void**>(&mtp_.dsa.idx_q_norm_w), err) &&
            add_tensor(mp + "attention.indexer.q_input_norm.bias", true,
                       reinterpret_cast<void**>(&mtp_.dsa.idx_q_norm_b), err) &&
            add_tensor(mp + "attention.indexer.k_norm.weight", true, reinterpret_cast<void**>(&mtp_.dsa.idx_k_norm_w),
                       err) &&
            add_tensor(mp + "attention.indexer.k_norm.bias", true, reinterpret_cast<void**>(&mtp_.dsa.idx_k_norm_b),
                       err) &&
            add_mxfp8(mp + "attention.indexer.wq_b.weight", &mtp_.dsa.idx_wq, err) &&
            add_bf16_dense(mp + "attention.indexer.wk.weight", &mtp_.dsa.idx_wk, err) &&
            add_tensor(mp + "attention.indexer.weights_proj.weight", false,
                       reinterpret_cast<void**>(&mtp_.dsa.idx_w_proj), err) &&
            add_tensor(mp + "ffn_norm.weight", true, reinterpret_cast<void**>(&mtp_.ffn_norm), err) &&
            add_tensor(mp + "shortcut_moe_pre_norm.weight", true, reinterpret_cast<void**>(&mtp_.moe.shortcut_norm),
                       err) &&
            add_bf16_dense(mp + "gate.weight", &mtp_.moe.gate, err) &&
            add_tensor(mp + "router_biases", true, reinterpret_cast<void**>(&mtp_.moe.router_biases), err) &&
            add_bf16_dense(mp + "routed_expert_down_proj.weight", &mtp_.moe.down_proj, err) &&
            add_tensor(mp + "routed_expert_norm.weight", true, reinterpret_cast<void**>(&mtp_.moe.routed_norm), err) &&
            add_bf16_dense(mp + "routed_expert_up_proj.weight", &mtp_.moe.up_proj, err) &&
            add_mxfp8(mp + "shared_experts.w1.weight", &mtp_.moe.shared_w1, err) &&
            add_mxfp8(mp + "shared_experts.w2.weight", &mtp_.moe.shared_w2, err);
        if (!ok_mtp) return {model::Status::Error, err};
        mtp_enabled_ = true;
        spec_window_ = want_win;
    }

    total_dev = align_up(total_dev, 256);
    if (cudaMalloc(&weight_dev_, total_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return {model::Status::Error,
                "nemochonk: cudaMalloc failed for MXFP8/BF16/F32 weights (" + std::to_string(total_dev) + " B)"};
    }
    weight_bytes_ = total_dev;

    total_repack_dev = align_up(total_repack_dev, 256);
    if (total_repack_dev > 0) {
        if (cudaMalloc(&dense_repack_slab_, total_repack_dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return {model::Status::Error,
                    "nemochonk: cudaMalloc failed for dense repack slab (" + std::to_string(total_repack_dev) + " B)"};
        }
    }
    dense_repack_bytes_ = total_repack_dev;

    uint8_t* base = static_cast<uint8_t*>(weight_dev_);
    uint8_t* repack_base = static_cast<uint8_t*>(dense_repack_slab_);
    for (const auto& pt : pending) {
        std::string shard_path;
        const safetensors::TensorEntry* te = idx.find(pt.name, &shard_path);
        uint8_t* dst_addr = (pt.in_repack_slab ? repack_base : base) + pt.off;
        if (pt.dst_ptr) *pt.dst_ptr = dst_addr;
        core::LoadItem item;
        item.file = reads.file(shard_path);
        item.off = te->file_offset;
        item.bytes = te->nbytes();
        item.dev = dst_addr;
        item.device = dev;
        if (pt.custom_repack) {
            item.conv = core::Conv::Custom;
            item.custom_src_unit = pt.custom_src_unit;
            item.custom_dst_unit = pt.custom_dst_unit;
            auto* xf = xform_.get();
            std::string tname = pt.name;
            const int32_t trows = pt.rows;
            const int32_t tcols = pt.cols;
            item.custom_conv = [xf, tname = std::move(tname), trows, tcols](
                                   const uint8_t* src, uint64_t sb, uint8_t* dst, uint64_t db,
                                   std::string& cerr) -> bool {
                WeightRepackQuery wq{};
                wq.arch = "nemochonk";
                wq.tensor_name = tname.c_str();
                wq.src_fmt = static_cast<uint32_t>(ENGINE_FMT_BF16);
                wq.rows = trows;
                wq.cols = tcols;
                return xf->repack_weight_chunk(wq, src, sb, dst, db, cerr) == 0;
            };
        } else if (pt.to_mxfp8) {
            item.conv = core::Conv::Bf16ToMxfp8Scaled;
            item.scale_file = pt.qscale_file;
            item.scale_off = pt.qscale_off;
        } else {
            item.conv = (pt.to_f32 && te->dtype == safetensors::Dtype::BF16) ? core::Conv::Bf16ToF32 : core::Conv::Copy;
        }
        reads.add(item);
    }

    if (has_dflash2 && req.spec >= 2) {
        if (req.spec > 16) {
            return {model::Status::Error, "nemochonk: --spec must be at most 16 with a DFlash 2 drafter"};
        }
        if (!req.source.file) {
            return {model::Status::Error, "nemochonk: DFlash 2 drafter requires the checkpoint metadata"};
        }
        const core::FileRange& section = ckpt.dflash2_section();
        const int64_t targets = static_cast<int64_t>(meta_.blocks.size());
        const int sessions = std::max(req.sessions, 1);
        Dflash2Config dc;
        std::string derr;
        if (!Dflash2Config::from_meta(req.source.file->meta(), meta_.dim, targets, section.bytes, dc, derr)) {
            return {model::Status::Error, "nemochonk: " + derr};
        }
        const uint64_t need = Dflash2Drafter::plan_bytes(dc, meta_.dim, targets, sessions, section.bytes,
                                                         meta_.vocab_size, spec::Dflash2WeightFormat::Bf16);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && need > static_cast<uint64_t>(free_b)) {
            return {model::Status::Error,
                    "nemochonk: DFlash 2 drafter needs " + std::to_string(need >> 20) + " MiB, " +
                        std::to_string(static_cast<uint64_t>(free_b) >> 20) + " MiB of VRAM free"};
        }
        if (!dflash2_.load(section, req.source.file->meta(), meta_.dim, targets, sessions,
                           spec::Dflash2WeightFormat::Bf16, derr)) {
            return {model::Status::Error, "nemochonk: " + derr};
        }
        dflash2_enabled_ = true;
        spec_window_ = std::min(req.spec, 16);
        moengine::log::info("moengine nemochonk",
                            "DFlash 2 drafter: %d layers, block %d, %d targets, %.2f GiB BF16 verbatim, planned %.2f GiB",
                            dc.layers, dc.block, static_cast<int>(dc.targets.size()),
                            static_cast<double>(section.bytes) / (1024.0 * 1024.0 * 1024.0),
                            static_cast<double>(need) / (1024.0 * 1024.0 * 1024.0));
    }

    // Screen the 262K-vocab head through a 2-bit copy (mx_screen) for both MTP drafting and greedy single-slot
    // verify windows; built in attach once the head's rows have landed on the card.
    if (output_weight_.rows == meta_.vocab_size) {
        if (moengine::kernels::mx_screen_supported(meta_.dim)) {
            const size_t screen_bytes = moengine::kernels::mx_screen_bytes(meta_.dim, meta_.vocab_size);
            if (cudaMalloc(reinterpret_cast<void**>(&head_screen_), screen_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return {model::Status::Error, "nemochonk: cudaMalloc failed for the draft head screen (" +
                                                   std::to_string(screen_bytes) + " B)"};
            }
            // Also allocate a compact 33,280-row (30 MiB) 2-bit subset screen for MTP drafting (Tekken tokens 0..33279
            // are special tokens + top-32K BPE frequency merges; Speculative-only, 0 target KLD, 8x faster draft head).
            if (mtp_enabled_ && meta_.vocab_size > 33280) {
                draft_head_rows_ = 33280;
                const size_t draft_bytes = moengine::kernels::mx_screen_bytes(meta_.dim, draft_head_rows_);
                if (cudaMalloc(reinterpret_cast<void**>(&draft_head_screen_), draft_bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    draft_head_screen_ = nullptr;
                    draft_head_rows_ = 0;
                }
            }
        } else {
            moengine::log::warn("moengine nemochonk", "no mx_screen draft head for width %d; drafting uses the verbatim head",
                              meta_.dim);
        }
    }

    moengine::log::info("moengine nemochonk",
                      "planned %.2f GiB dense weights in VRAM (MXFP8: %d, %d release qscale, %d plugin-repacked; BF16: %d)",
                      static_cast<double>(weight_bytes_ + dense_repack_bytes_) / (1024.0 * 1024.0 * 1024.0),
                      mxfp8_matrices, mxfp8_scaled_matrices, mxfp8_repacked_matrices, bf16_matrices);
    return {};
}

model::Result NemochonkModel::attach(const model::LoadRequest& req,
                                     std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    int dev = req.gpus.cards.empty() ? 0 : req.gpus.cards[0].device;
    if (cudaSetDevice(dev) == cudaSuccess) {
        device_ = dev;
    } else {
        (void) cudaGetLastError();
        return {model::Status::Error, "nemochonk: cudaSetDevice failed"};
    }
    // One reserve, resolved once (a --vram-reserve-mib value replaces the 512 MiB default rather than adding to it).
    const uint64_t reserve_mib = req.vram_reserve_given ? static_cast<uint64_t>(std::max(0, req.vram_reserve_mib)) : 512ull;
    vram_reserve_ = reserve_mib << 20;

    // Resolve the KV plan after the checkpoint geometry and cache dtypes are known, but before any session's
    // full-context ElasticArray is opened.  The current room and the explicit future limit are different values.
    // With no budget flags, leave the original allocation path untouched.
    kv_budget_ = req.kv_budget;
    kv_budget_active_ = false;
    const bool budget_requested = moengine::program::kv_budget_constrained(kv_budget_);
    if (budget_requested) {
        if (!moengine::core::vmm::supported()) {
            return {model::Status::Error,
                    "nemochonk: KV budget caps require VMM-backed elastic DSA/indexer/MTP caches; this device uses whole "
                    "cudaMalloc allocations. Omit --gpu-memory-utilization/--kv-max-tokens/--kv-max-mib or use a VMM-capable device"};
        }
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return {model::Status::Error, "nemochonk: cudaMemGetInfo failed while resolving the KV budget"};
        }
        const uint64_t room = free_b > vram_reserve_ ? (uint64_t) free_b - vram_reserve_ : 0;
        auto budget_input = moengine::program::kv_budget_input(kv_budget_);
        budget_input.total_vram_bytes = total_b;
        budget_input.non_kv_used_bytes = moengine::program::saturating_add_bytes(
            total_b > free_b ? (uint64_t) total_b - free_b : 0, vram_reserve_);
        budget_input.bytes_per_token = elastic_kv_total_bytes(
            1, meta_.n_dsa, meta_.head_dim, meta_.dsa_head_dim, mtp_enabled_, main_kv_bf16_, mtp_kv_bf16_,
            main_idx_bf16_, mtp_idx_bf16_);
        // GDP/conv state and other fixed session buffers are outside these KV arrays.  DSA, indexer and MTP rows that
        // grow with positions are all included in bytes_per_token; full-context address reservations are not physical use.
        budget_input.fixed_bytes = 0;
        budget_input.free_room_bytes = room;
        budget_input.free_room_given = true;
        kv_budget_plan_ = moengine::program::resolve_kv_pool_budget(budget_input);
        if (!kv_budget_plan_.valid) {
            return {model::Status::Error, std::string("nemochonk: invalid KV budget: ") +
                                              (kv_budget_plan_.error ? kv_budget_plan_.error : "unknown resolver error")};
        }
        const int64_t first_tokens = elastic_kv_target_tokens(1, max_ctx_);
        const uint64_t first_step_bytes = elastic_kv_total_bytes(
            first_tokens, meta_.n_dsa, meta_.head_dim, meta_.dsa_head_dim, mtp_enabled_, main_kv_bf16_, mtp_kv_bf16_,
            main_idx_bf16_, mtp_idx_bf16_);
        if (kv_budget_plan_.limit_bytes < first_step_bytes) {
            return {model::Status::Error,
                    "nemochonk: the resolved KV budget cannot back the first " + std::to_string(first_tokens) +
                    "-token elastic growth step; raise the cap (NemoChonk grows in 4096-token steps)"};
        }
        kv_budget_active_ = true;
        moengine::log::info("moengine nemochonk", "KV budget: %.0f MiB current room, %.0f MiB explicit limit, %lld pooled tokens (%s)",
                            (double) room / 1048576.0, (double) kv_budget_plan_.limit_bytes / 1048576.0,
                            (long long) kv_budget_plan_.resolved_tokens, kv_budget_plan_.binding_constraint);
    }

    // NemoChonk's row-sliced CPU expert pool scales with every physical core (E-cores included): ABBA sweeps
    // measured 23 workers (all physical cores less the host's) ahead of hybrid 15 on c4/c8 (+28 tok/s at c8),
    // so default to hw - 1 with PoolAffinity::All while honoring explicit --pool-workers / --pool-affinity.
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    pool_affinity_ = req.pool_affinity_given ? req.pool_affinity : moengine::kernels::cpu::PoolAffinity::All;
    pool_workers_ = req.pool_workers > 0 ? req.pool_workers : std::max(1, hw > 1 ? hw - 1 : 1);
    if (pool_workers_ < 1) pool_workers_ = 1;
    moengine::log::info("moengine nemochonk", "CPU expert pool: %d workers%s", pool_workers_,
                        req.pool_workers > 0 ? " (--pool-workers)" : " (auto all-cores)");

    // Build the MTP draft head's 2-bit screen now that the head rows have landed on the card.
    if (head_screen_) {
        if (output_weight_.bf16) {
            moengine::kernels::mx_screen_pack_bf16(output_weight_.bf16_weights(), meta_.dim, meta_.vocab_size,
                                                   head_screen_, nullptr);
        } else {
            moengine::kernels::mx_screen_pack(output_weight_.planes, meta_.dim, meta_.vocab_size, head_screen_, nullptr);
        }
        if (draft_head_screen_ && draft_head_rows_ > 0) {
            if (output_weight_.bf16) {
                moengine::kernels::mx_screen_pack_bf16(output_weight_.bf16_weights(), meta_.dim, draft_head_rows_,
                                                       draft_head_screen_, nullptr);
            } else {
                moengine::kernels::mx_screen_pack(output_weight_.planes, meta_.dim, draft_head_rows_,
                                                  draft_head_screen_, nullptr);
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {  // sync-ok: one-time load screen pack
            (void) cudaGetLastError();
            return {model::Status::Error, "nemochonk: the draft head's 2-bit screen failed"};
        }
        moengine::log::info("moengine nemochonk", "verify head screen: %s %d rows (%.1f MiB)%s",
                            output_weight_.bf16 ? "BF16" : "block-MXFP8", static_cast<int>(meta_.vocab_size),
                            static_cast<double>(moengine::kernels::mx_screen_bytes(meta_.dim, meta_.vocab_size)) /
                                (1024.0 * 1024.0),
                            draft_head_screen_ ? "; MTP subset screen: 33280 rows (30.0 MiB)" : "");
    }

    if (dflash2_enabled_) {
        std::string derr;
        if (!dflash2_.bind(&output_weight_, tok_embeddings_device_, meta_.vocab_size, derr)) {
            return {model::Status::Error, "nemochonk: " + derr};
        }
    }

    // Sessions allocate their persistent state and shared scratch before the expert cache is sized, so the free VRAM
    // query below already reflects every session allocation and no session bytes are reserved a second time.
    int n_sessions = std::max(1, req.sessions);
    sessions.clear();
    sessions.reserve(static_cast<size_t>(n_sessions));
    NemochonkSession* shared_owner = nullptr;
    for (int i = 0; i < n_sessions; ++i) {
        auto s = std::make_unique<NemochonkSession>(*this, max_ctx_);
        s->set_session_index(i);
        model::Result r = s->init(shared_owner);
        if (!r.ok()) return r;
        if (!shared_owner) shared_owner = s.get();
        sessions.push_back(std::move(s));
    }

    // Allocate unified VRAM expert cache (including the MTP MoE layer) from remaining free VRAM. The reserve is applied
    // once here (avail) and once as keep_free when mapping extents; slots shed later are returned by reclaim_vram_from_kv.
    if (meta_.n_moe > 0 && host_expert_arena_ != nullptr) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            return {model::Status::Error, "nemochonk: cudaMemGetInfo failed while sizing the VRAM expert cache"};
        }
        const uint64_t reserve = vram_reserve_;
        uint64_t avail = (free_b > reserve) ? (free_b - reserve) : 0;
        uint64_t blob_b = meta_.expert_blob_bytes();
        const int tier_layers = meta_.n_moe + ((mtp_enabled_ && meta_.has_mtp && meta_.mtp_is_moe) ? 1 : 0);
        int max_experts = tier_layers * meta_.num_experts;
        const int min_slots = std::max(64, meta_.num_experts_per_tok * 2);
        int slots = (req.expert_cache > 0) ? req.expert_cache : static_cast<int>(avail / blob_b);
        slots = std::clamp(slots, min_slots, max_experts);
        uint64_t alloc_b = static_cast<uint64_t>(slots) * blob_b;
        std::string err;
        if (!expert_cache_vram_.open(alloc_b, err, 1)) {
            return {model::Status::Error, "nemochonk: could not reserve VRAM expert cache: " + err};
        }
        // Map in 32 MiB extents so trim() can release physical VRAM incrementally as elastic KV grows.
        for (;;) {
            if (core::ensure_chunked_vram(expert_cache_vram_, alloc_b, reserve, err, kExpertExtentStep)) break;
            const int backed_slots = static_cast<int>(expert_cache_vram_.backed() / blob_b);
            if (backed_slots >= min_slots && expert_cache_vram_.usable()) {
                slots = backed_slots;
                alloc_b = static_cast<uint64_t>(slots) * blob_b;
                break;
            }
            if (!expert_cache_vram_.usable() || slots <= min_slots) {
                return {model::Status::Error, "nemochonk: could not allocate VRAM expert cache: " + err};
            }
            slots = std::max(min_slots, slots * 3 / 4);
            alloc_b = static_cast<uint64_t>(slots) * blob_b;
        }
        // The cache's active slots never exceed the backed bytes; the exact slot count is logged for the 24 GiB audit.
        const int backed_slots = static_cast<int>(expert_cache_vram_.backed() / blob_b);
        slots = std::min(slots, backed_slots);
        expert_cache_.set_drain_hook([this]() {
            if (expert_promo_.promo_pending) {
                (void) cudaDeviceSynchronize();  // sync-ok: drain pending expert promotion DMA before unmap
                expert_promo_.promo_pending = false;
            }
        });
        int hard_min_slots = expert_cache_min_slots(slots);
        if (req.kv_budget.expert_cache_min_gib > 0.0 && blob_b > 0) {
            const uint64_t floor_b = static_cast<uint64_t>(req.kv_budget.expert_cache_min_gib * 1073741824.0);
            const int req_floor = static_cast<int>((floor_b + blob_b - 1ull) / blob_b);
            hard_min_slots = std::clamp(req_floor, hard_min_slots, slots);
            expert_cache_floor_slots_ = hard_min_slots;
        } else {
            // Soft protection floor (75% of initial slots): overflow DSA KV spills to demand-committed pinned UVA
            // host RAM before shrinking the expert cache below this threshold, preserving high decode hit rates.
            expert_cache_floor_slots_ = std::max(hard_min_slots, slots * 3 / 4);
        }
        expert_cache_.init(core::ElasticExpertCacheConfig{
            .vram_base = expert_cache_vram_.data(),
            .blob_bytes = blob_b,
            .max_slots = slots,
            .min_slots = hard_min_slots,
            .num_moe_layers = tier_layers,
            .num_experts = meta_.num_experts,
            .extent_step = kExpertExtentStep,
            .max_slot_ref = 15,
            .fetch_initial_ref = 1,
            .allocate_device_table = true,
            .full_ref_scan = true,
            .track_shed_keys = false,
        });
        expert_promo_.reset(static_cast<size_t>(tier_layers) * static_cast<size_t>(meta_.num_experts));
        expert_profile_save_ = req.expert_profile_save;
        expert_profile_layers_ = tier_layers;
        // Pre-populate VRAM expert cache at load time (~0.3s over PCIe 5.0):
        // 1) If --expert-profile is provided, load the ranked routing profile via ElasticExpertCache::prewarm_profile.
        // 2) Otherwise fall back to learned router_biases ranking (zero extra files or SSD writes).
        {
            cudaStream_t prefill_s = nullptr;
            if (cudaStreamCreateWithFlags(&prefill_s, cudaStreamNonBlocking) == cudaSuccess && prefill_s != nullptr) {
                const uint64_t layer_b = host_expert_layer_bytes();
                int preloaded = 0;
                bool used_profile = false;
                if (!req.expert_profile.empty()) {
                    std::string perr;
                    if (expert_cache_.prewarm_profile(req.expert_profile, {}, meta_.num_experts_per_tok,
                                                      host_expert_arena_, layer_b, prefill_s, preloaded, perr)) {
                        used_profile = true;
                        moengine::log::info("moengine nemochonk", "expert profile: %s (%d / %d slots preloaded)",
                                            req.expert_profile.c_str(), preloaded, slots);
                    } else {
                        moengine::log::warn("moengine nemochonk",
                                            "expert profile %s could not be used (%s); falling back to router_biases",
                                            req.expert_profile.c_str(), perr.empty() ? "invalid" : perr.c_str());
                    }
                }
                if (!used_profile) {
                    const int per_layer = slots / tier_layers;
                    int rem = slots - per_layer * tier_layers;
                    std::vector<float> h_bias(static_cast<size_t>(meta_.num_experts));
                    std::vector<int> order(static_cast<size_t>(meta_.num_experts));
                    for (int l = 0; l < tier_layers; ++l) {
                        const int take = std::min(meta_.num_experts, per_layer + (l < rem ? 1 : 0));
                        if (take <= 0) continue;
                        std::iota(order.begin(), order.end(), 0);
                        const float* d_bias = nullptr;
                        if (l < meta_.n_moe) {
                            for (const auto& bw : blocks_) {
                                if (bw.spec.ffn == load::FfnKind::Moe && bw.spec.moe_idx == l) {
                                    d_bias = bw.moe.router_biases;
                                    break;
                                }
                            }
                        } else if (mtp_enabled_ && meta_.has_mtp && meta_.mtp_is_moe) {
                            d_bias = mtp_.moe.router_biases;
                        }
                        if (d_bias != nullptr &&
                            cudaMemcpyAsync(h_bias.data(), d_bias,
                                            static_cast<size_t>(meta_.num_experts) * sizeof(float),
                                            cudaMemcpyDeviceToHost, prefill_s) == cudaSuccess &&
                            cudaStreamSynchronize(prefill_s) == cudaSuccess) {  // sync-ok: one-time load bias readback
                            std::partial_sort(order.begin(), order.begin() + take, order.end(),
                                              [&](int a, int b) { return h_bias[a] > h_bias[b]; });
                        }
                        for (int i = 0; i < take; ++i) {
                            if (expert_cache_.fetch(l, order[i], host_expert_arena_, layer_b, prefill_s, false) !=
                                nullptr) {
                                ++preloaded;
                            }
                        }
                    }
                    moengine::log::info("moengine nemochonk", "VRAM expert cache preloaded: %d / %d slots (router_biases)",
                                        preloaded, slots);
                }
                expert_cache_.sync_device_table(prefill_s);
                (void) cudaStreamSynchronize(prefill_s);  // sync-ok: one-time load cache pre-population
                (void) cudaStreamDestroy(prefill_s);
            }
        }
        moengine::log::info("moengine nemochonk",
                          "VRAM expert cache: %d / %d experts (%.2f GiB requested, %d slots backed / %.2f GiB, elastic, host-KV spill floor %d slots)",
                          slots, max_experts, static_cast<double>(alloc_b) / (1024.0 * 1024.0 * 1024.0), backed_slots,
                          static_cast<double>(expert_cache_vram_.backed()) / (1024.0 * 1024.0 * 1024.0),
                          expert_cache_floor_slots_);
    }

    if (req.vision) {
        if (!meta_.vision.present) {
            return {model::Status::Error,
                    "nemochonk: --vision: the checkpoint's params.json carries no vision_encoder (text-only checkpoint)"};
        }
        const auto* direct = static_cast<const load::DirectSource*>(req.source.data.get());
        if (direct == nullptr || !direct->checkpoint) {
            return {model::Status::Error, "nemochonk: --vision: no direct checkpoint source to read the image encoder from"};
        }
        std::string verr;
        const bool staged = vision_encoder_.stage(meta_, direct->checkpoint->shard_index(), verr);
        if (!staged) return {model::Status::Error, "nemochonk: image encoder: " + verr};
        moengine::log::info("moengine nemochonk",
                          "image encoder staged: %.2f GiB of weights in page-locked RAM, an image borrows up to "
                          "%.2f GiB of expert-cache slots while it is read",
                          static_cast<double>(vision_encoder_.weights_bytes()) / (1024.0 * 1024.0 * 1024.0),
                          static_cast<double>(vision_encoder_.region_bytes()) / (1024.0 * 1024.0 * 1024.0));
    }

    return {};
}

model::Result NemochonkModel::switch_transform(const std::vector<std::pair<std::string, std::string>>& transforms,
                                               model::TransformSwitchResult& out) {
    out = {};
    if (device_ >= 0) (void) cudaSetDevice(device_);

    // 1. Instantiate candidate transform executor (empty transforms => revert to faithful BF16 base).
    std::unique_ptr<plugins::TransformGpuExecutor> new_xform;
    std::string effect_summary;
    bool is_lossy = false;
    for (const auto& [tname, tcfg] : transforms) {
        const TransformPluginVTable* vt = plugins::PluginRegistry::instance().find_transform(tname);
        if (vt == nullptr) {
            return {model::Status::Error, "nemochonk: unknown transform plugin '" + tname + "'"};
        }
        if ((vt->kind_flags & (TRANSFORM_KIND_LINEAR_OVERRIDE | TRANSFORM_KIND_MOE_ROUTE |
                               TRANSFORM_KIND_SPEC_VERIFY | TRANSFORM_KIND_WEIGHT_REPACK)) == 0u) {
            continue;
        }
        auto exec = std::make_unique<plugins::TransformGpuExecutor>();
        std::string xerr;
        if (!exec->init(vt, tcfg.c_str(), 128, xerr) || !exec->warmup(nullptr, xerr)) {
            return {model::Status::Error, "nemochonk: transform plugin '" + tname + "' init failed: " + xerr};
        }
        is_lossy = true;
        if (vt->effect_summary && vt->effect_summary[0] != '\0') {
            effect_summary = std::string(vt->name) + ": " + vt->effect_summary;
        }
        new_xform = std::move(exec);
        break;
    }

    // 2. Plan target layout for `repack_descs_` and check whether any weight tensor changes format.
    struct PlannedRepack {
        bool to_mxfp8 = false;
        uint64_t off = 0;
        uint64_t out_bytes = 0;
        uint64_t src_unit = 0;
        uint64_t dst_unit = 0;
    };
    std::vector<PlannedRepack> plan;
    plan.reserve(repack_descs_.size());
    uint64_t next_slab_bytes = 0;
    bool layout_changed = false;
    for (const auto& rd : repack_descs_) {
        PlannedRepack pr;
        if (new_xform != nullptr && new_xform->has_weight_repack()) {
            WeightRepackQuery wq{};
            wq.arch = "nemochonk";
            wq.tensor_name = rd.name.c_str();
            wq.src_fmt = static_cast<uint32_t>(ENGINE_FMT_BF16);
            wq.rows = rd.rows;
            wq.cols = rd.cols;
            uint32_t dst_fmt = 0;
            uint64_t dst_bytes = 0, src_unit = 0, dst_unit = 0;
            const uint64_t expect_mx8 = static_cast<uint64_t>(rd.rows) * static_cast<uint64_t>(rd.cols / 128) * 132ull;
            if (new_xform->supports_weight_repack(wq, dst_fmt, dst_bytes, src_unit, dst_unit) &&
                dst_fmt == static_cast<uint32_t>(ENGINE_FMT_MXFP8) && dst_bytes == expect_mx8 &&
                src_unit > 0 && dst_unit > 0) {
                pr.to_mxfp8 = true;
                pr.out_bytes = dst_bytes;
                pr.src_unit = src_unit;
                pr.dst_unit = dst_unit;
            }
        }
        if (!pr.to_mxfp8) {
            pr.out_bytes = rd.bf16_bytes;
        }
        next_slab_bytes = align_up(next_slab_bytes, 256);
        pr.off = next_slab_bytes;
        next_slab_bytes += pr.out_bytes;
        const bool cur_is_mxfp8 = (rd.dst != nullptr && !rd.dst->bf16);
        if (cur_is_mxfp8 != pr.to_mxfp8) layout_changed = true;
        plan.push_back(pr);
    }
    next_slab_bytes = align_up(next_slab_bytes, 256);

    // Non-repacking swap (same dense slab format): swap executor in place with zero weight I/O.
    if (!layout_changed) {
        xform_ = std::move(new_xform);
        invalidate_all_kv_graphs();
        out.lossy = is_lossy;
        out.effect_summary = effect_summary;
        out.expert_slots = expert_cache_.active_slots();
        out.gpu_weight_bytes = static_cast<int64_t>(weight_bytes_ + dense_repack_bytes_);
        return {};
    }

    // 3. Peak-VRAM-safe allocation: temporarily shrink `expert_cache_` if free VRAM cannot cover
    // `next_slab_bytes + vram_reserve_` while the old `dense_repack_slab_` stays live for rollback safety.
    auto rollback_cache = [&]() {
        expert_cache_.regrow(expert_cache_vram_, vram_reserve_);
        expert_cache_.sync_device_table(nullptr);
    };
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return {model::Status::Error, "nemochonk: cudaMemGetInfo failed before SWITCH_TRANSFORM"};
    }
    const uint64_t need_vram = next_slab_bytes + vram_reserve_;
    for (int attempt = 0; attempt < 4 && static_cast<uint64_t>(free_b) < need_vram; ++attempt) {
        if (expert_cache_.active_slots() <= 0) break;
        const uint64_t shortfall = (need_vram - static_cast<uint64_t>(free_b)) + (64ull << 20);
        if (!expert_cache_.shrink_by_bytes(shortfall, expert_cache_vram_, /*allow_below_min=*/true)) break;
        (void) cudaMemGetInfo(&free_b, &total_b);
    }
    if (static_cast<uint64_t>(free_b) < need_vram) {
        rollback_cache();
        return {model::Status::Refused,
                "nemochonk: insufficient free VRAM for SWITCH_TRANSFORM (need " +
                    std::to_string(need_vram >> 20) + " MiB, free " +
                    std::to_string(static_cast<uint64_t>(free_b) >> 20) + " MiB)"};
    }

    void* next_slab = nullptr;
    if (cudaMalloc(&next_slab, next_slab_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        rollback_cache();
        return {model::Status::Refused,
                "nemochonk: cudaMalloc failed for SWITCH_TRANSFORM slab (" +
                    std::to_string(next_slab_bytes >> 20) + " MiB)"};
    }

    // 4. Stream `repack_descs_` from .safetensors (OS page cache warm) into `next_slab`.
    std::vector<uint8_t> src_buf;
    std::vector<uint8_t> dst_buf;
    std::unordered_map<std::string, std::ifstream> shard_files;
    uint8_t* next_base = static_cast<uint8_t*>(next_slab);
    auto abort_switch = [&](const std::string& msg) -> model::Result {
        cudaFree(next_slab);
        rollback_cache();
        return {model::Status::Error, msg};
    };

    for (size_t i = 0; i < repack_descs_.size(); ++i) {
        const auto& rd = repack_descs_[i];
        const auto& pr = plan[i];
        auto& f = shard_files[rd.shard_path];
        if (!f.is_open()) {
            f.open(rd.shard_path, std::ios::binary);
            if (!f.is_open()) {
                return abort_switch("nemochonk: SWITCH_TRANSFORM failed to open shard " + rd.shard_path);
            }
        }
        f.seekg(static_cast<std::streamoff>(rd.file_offset), std::ios::beg);
        if (!f.good()) {
            return abort_switch("nemochonk: SWITCH_TRANSFORM seek failed for " + rd.name);
        }
        if (src_buf.size() < rd.bf16_bytes) src_buf.resize(rd.bf16_bytes);
        f.read(reinterpret_cast<char*>(src_buf.data()), static_cast<std::streamsize>(rd.bf16_bytes));
        if (!f.good()) {
            return abort_switch("nemochonk: SWITCH_TRANSFORM read failed for " + rd.name);
        }
        if (pr.to_mxfp8) {
            if (dst_buf.size() < pr.out_bytes) dst_buf.resize(pr.out_bytes);
            const uint64_t src_row_b = static_cast<uint64_t>(rd.cols) * 2ull;
            const uint64_t dst_row_b = static_cast<uint64_t>(rd.cols / 128) * 132ull;
            const int n_threads = std::min<int>(
                std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency())),
                std::max<int>(1, rd.rows / 256));
            if (n_threads > 1 && rd.bf16_bytes >= (4ull << 20)) {
                std::atomic<bool> repack_ok{true};
                std::string first_err;
                std::mutex err_mu;
                std::vector<std::thread> workers;
                workers.reserve(static_cast<size_t>(n_threads));
                const int rows_per = ((rd.rows + n_threads - 1) / n_threads + 127) & ~127;
                for (int ti = 0; ti < n_threads; ++ti) {
                    const int r0 = ti * rows_per;
                    if (r0 >= rd.rows) break;
                    const int r1 = std::min(rd.rows, r0 + rows_per);
                    const int rcnt = r1 - r0;
                    workers.emplace_back([&, r0, rcnt]() {
                        WeightRepackQuery wq{};
                        wq.arch = "nemochonk";
                        wq.tensor_name = rd.name.c_str();
                        wq.src_fmt = static_cast<uint32_t>(ENGINE_FMT_BF16);
                        wq.rows = rcnt;
                        wq.cols = rd.cols;
                        std::string rerr;
                        if (new_xform->repack_weight_chunk(wq, src_buf.data() + static_cast<size_t>(r0) * src_row_b,
                                                           static_cast<uint64_t>(rcnt) * src_row_b,
                                                           dst_buf.data() + static_cast<size_t>(r0) * dst_row_b,
                                                           static_cast<uint64_t>(rcnt) * dst_row_b, rerr) != 0) {
                            repack_ok.store(false, std::memory_order_relaxed);
                            std::lock_guard<std::mutex> lk(err_mu);
                            if (first_err.empty()) first_err = std::move(rerr);
                        }
                    });
                }
                for (auto& w : workers) w.join();
                if (!repack_ok.load(std::memory_order_relaxed)) {
                    return abort_switch("nemochonk: SWITCH_TRANSFORM repack failed for " + rd.name + ": " + first_err);
                }
            } else {
                WeightRepackQuery wq{};
                wq.arch = "nemochonk";
                wq.tensor_name = rd.name.c_str();
                wq.src_fmt = static_cast<uint32_t>(ENGINE_FMT_BF16);
                wq.rows = rd.rows;
                wq.cols = rd.cols;
                std::string rerr;
                if (new_xform->repack_weight_chunk(wq, src_buf.data(), rd.bf16_bytes, dst_buf.data(), pr.out_bytes, rerr) != 0) {
                    return abort_switch("nemochonk: SWITCH_TRANSFORM repack failed for " + rd.name + ": " + rerr);
                }
            }
            if (cudaMemcpy(next_base + pr.off, dst_buf.data(), pr.out_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: in-place weight slab switch between requests
                (void) cudaGetLastError();
                return abort_switch("nemochonk: SWITCH_TRANSFORM H2D copy failed for " + rd.name);
            }
        } else {
            if (cudaMemcpy(next_base + pr.off, src_buf.data(), pr.out_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: in-place weight slab switch between requests
                (void) cudaGetLastError();
                return abort_switch("nemochonk: SWITCH_TRANSFORM BF16 H2D copy failed for " + rd.name);
            }
        }
    }

    // 5. Atomic commit: swap DenseMatrix pointers/flags, free old slab, repack head screens, regrow expert cache.
    for (size_t i = 0; i < repack_descs_.size(); ++i) {
        const auto& rd = repack_descs_[i];
        const auto& pr = plan[i];
        rd.dst->planes = next_base + pr.off;
        rd.dst->bf16 = !pr.to_mxfp8;
    }
    if (dense_repack_slab_) cudaFree(dense_repack_slab_);
    dense_repack_slab_ = next_slab;
    dense_repack_bytes_ = next_slab_bytes;
    xform_ = std::move(new_xform);

    if (head_screen_) {
        if (output_weight_.bf16) {
            moengine::kernels::mx_screen_pack_bf16(output_weight_.bf16_weights(), meta_.dim, meta_.vocab_size,
                                                   head_screen_, nullptr);
        } else {
            moengine::kernels::mx_screen_pack(output_weight_.planes, meta_.dim, meta_.vocab_size, head_screen_, nullptr);
        }
        if (draft_head_screen_ && draft_head_rows_ > 0) {
            if (output_weight_.bf16) {
                moengine::kernels::mx_screen_pack_bf16(output_weight_.bf16_weights(), meta_.dim, draft_head_rows_,
                                                       draft_head_screen_, nullptr);
            } else {
                moengine::kernels::mx_screen_pack(output_weight_.planes, meta_.dim, draft_head_rows_,
                                                  draft_head_screen_, nullptr);
            }
        }
    }

    expert_cache_.regrow(expert_cache_vram_, vram_reserve_);
    expert_cache_.sync_device_table(nullptr);
    invalidate_all_kv_graphs();
    (void) cudaDeviceSynchronize();  // sync-ok: in-place weight slab switch between requests

    out.lossy = is_lossy;
    out.effect_summary = effect_summary;
    out.expert_slots = expert_cache_.active_slots();
    out.gpu_weight_bytes = static_cast<int64_t>(weight_bytes_ + dense_repack_bytes_);
    moengine::log::info("moengine nemochonk",
                        "SWITCH_TRANSFORM complete: %s (dense slab %.2f GiB, expert_slots=%lld)",
                        output_weight_.bf16 ? "BF16 base" : "MXFP8 :fast",
                        static_cast<double>(dense_repack_bytes_) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<long long>(out.expert_slots));
    return {};
}

}  // namespace moengine::models::nemochonk
