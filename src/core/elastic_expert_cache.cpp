// src/core/elastic_expert_cache.cpp - Shared elastic VMM VRAM cache for routed MoE experts.
#include "moengine/core/elastic_expert_cache.hpp"

#include "moengine/core/expert_cache.hpp"
#include "moengine/core/model_file.hpp"
#include "moengine/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <exception>

namespace moengine::core {

bool ensure_chunked_vram(ElasticArray& arr, uint64_t target_bytes, uint64_t keep_free, std::string& err,
                         uint64_t extent_step) {
    const uint64_t step = extent_step > 0 ? extent_step : kElasticExpertExtentStep;
    uint64_t cur = arr.backed();
    while (cur < target_bytes) {
        const uint64_t next = std::min(target_bytes, cur + step);
        if (!arr.ensure(next, keep_free, err)) return false;
        const uint64_t now = arr.backed();
        if (now <= cur) break;
        cur = now;
    }
    return arr.backed() >= target_bytes;
}

std::vector<int> weighted_layer_slots(int total, const std::vector<float>& weights, int lo, int hi) {
    const size_t n = weights.size();
    std::vector<int> out(n, 0);
    if (n == 0 || total <= 0) return out;
    double sum = 0.0;
    for (float w : weights) sum += w > 0.0f ? w : 0.0;
    std::vector<double> exact(n);
    for (size_t l = 0; l < n; ++l) {
        exact[l] = sum > 0.0 ? static_cast<double>(total) * (weights[l] > 0.0f ? weights[l] : 0.0) / sum
                             : static_cast<double>(total) / static_cast<double>(n);
    }
    int have = 0;
    for (size_t l = 0; l < n; ++l) {
        out[l] = static_cast<int>(std::clamp<int64_t>(static_cast<int64_t>(exact[l]), lo, hi));
        have += out[l];
    }
    while (have != total) {
        const bool up = have < total;
        size_t pick = n;
        double gap = 0.0;
        for (size_t l = 0; l < n; ++l) {
            if (up ? out[l] >= hi : out[l] <= lo) continue;
            const double g = up ? exact[l] - static_cast<double>(out[l]) : static_cast<double>(out[l]) - exact[l];
            if (pick == n || g > gap) {
                pick = l;
                gap = g;
            }
        }
        if (pick == n) break;
        out[pick] += up ? 1 : -1;
        have += up ? 1 : -1;
    }
    return out;
}

ElasticExpertCache::~ElasticExpertCache() {
    invoke_drain();
    free_device_table();
}

void ElasticExpertCache::invoke_drain() {
    if (drain_hook_) drain_hook_();
}

void ElasticExpertCache::copy_blob(void* dst, const void* src, size_t bytes, void* stream) {
    if (copy_fn_) {
        copy_fn_(dst, src, bytes, stream);
        return;
    }
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream));
}

void ElasticExpertCache::init(const ElasticExpertCacheConfig& cfg) {
    vram_base_ = cfg.vram_base;
    blob_bytes_ = cfg.blob_bytes;
    extent_step_ = cfg.extent_step > 0 ? cfg.extent_step : kElasticExpertExtentStep;
    max_slots_ = std::max(0, cfg.max_slots);
    active_slots_ = max_slots_;
    min_slots_ = std::clamp(cfg.min_slots, 0, max_slots_);
    clock_hand_ = 0;
    resident_count_ = 0;
    num_moe_layers_ = std::max(0, cfg.num_moe_layers);
    num_experts_ = std::max(0, cfg.num_experts);
    max_slot_ref_ = cfg.max_slot_ref;
    fetch_initial_ref_ = cfg.fetch_initial_ref;
    victim_half_life_ = cfg.victim_half_life > 0 ? cfg.victim_half_life : 256;
    admit_margin_ = std::max(0, cfg.admit_margin);
    full_ref_scan_ = cfg.full_ref_scan;
    track_shed_keys_ = cfg.track_shed_keys;

    const size_t cap = static_cast<size_t>(max_slots_);
    const size_t total = static_cast<size_t>(num_moe_layers_) * static_cast<size_t>(num_experts_);
    slot_key_.assign(cap, kEmptySlot);
    slot_ref_.assign(cap, 0);
    slot_promo_step_.assign(cap, 0);
    expert_to_slot_.assign(total, -1);
    expert_freq_.assign(total, 0);
    routed_delta_.assign(total, 0);
    h_expert_table_.assign(total, nullptr);
    shed_keys_.clear();
    promo_step_ = 0;
    table_dirty_ = true;
    reset_stats();

    if (cfg.allocate_device_table) {
        free_device_table();
        h_expert_table_.assign(total, nullptr);
        if (total > 0) {
            if (cudaMalloc(reinterpret_cast<void**>(&d_expert_table_), total * sizeof(const uint8_t*)) == cudaSuccess) {
                cudaMemset(d_expert_table_, 0, total * sizeof(const uint8_t*));
                table_dirty_ = false;
            } else {
                (void) cudaGetLastError();
                d_expert_table_ = nullptr;
            }
        }
    }
}

void ElasticExpertCache::init_device_table(int n_moe, int n_exp) {
    if (n_moe <= 0 || n_exp <= 0) return;
    const size_t total = static_cast<size_t>(n_moe) * static_cast<size_t>(n_exp);
    if (num_moe_layers_ == 0 || num_experts_ == 0) {
        num_moe_layers_ = n_moe;
        num_experts_ = n_exp;
    } else if (num_moe_layers_ != n_moe || num_experts_ != n_exp) {
        return;
    }
    if (h_expert_table_.size() != total) {
        h_expert_table_.assign(total, nullptr);
    }
    if (expert_to_slot_.size() == total && vram_base_ && active_slots_ > 0) {
        for (size_t i = 0; i < total; ++i) {
            const int s = expert_to_slot_[i];
            h_expert_table_[i] =
                (s >= 0 && s < active_slots_) ? (vram_base_ + static_cast<uint64_t>(s) * blob_bytes_) : nullptr;
        }
    }
    if (!d_expert_table_) {
        if (cudaMalloc(reinterpret_cast<void**>(&d_expert_table_), total * sizeof(const uint8_t*)) != cudaSuccess) {
            (void) cudaGetLastError();
            d_expert_table_ = nullptr;
        }
    }
    table_dirty_ = true;
}

void ElasticExpertCache::free_device_table() {
    if (d_expert_table_) {
        if (cudaDeviceSynchronize() != cudaSuccess) (void) cudaGetLastError();
        if (cudaFree(d_expert_table_) != cudaSuccess) (void) cudaGetLastError();
        d_expert_table_ = nullptr;
    }
    h_expert_table_.clear();
    table_dirty_ = false;
}

void ElasticExpertCache::sync_device_table(void* stream) {
    if (!d_expert_table_ || !table_dirty_ || h_expert_table_.empty()) return;
    cudaMemcpyAsync(d_expert_table_, h_expert_table_.data(), h_expert_table_.size() * sizeof(const uint8_t*),
                    cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream));
    table_dirty_ = false;
}

void ElasticExpertCache::touch_hit(int moe_idx, int expert_id, int count, bool count_hits) {
    if (!valid_coord(moe_idx, expert_id) || count <= 0) return;
    const size_t flat = flat_index(moe_idx, expert_id);
    if (flat < routed_delta_.size()) routed_delta_[flat] += static_cast<uint32_t>(count);
    if (flat < expert_to_slot_.size()) {
        const int s = expert_to_slot_[flat];
        if (s >= 0 && s < active_slots_ && slot_ref_[static_cast<size_t>(s)] < max_slot_ref_) {
            ++slot_ref_[static_cast<size_t>(s)];
        }
    }
    if (flat < expert_freq_.size() && expert_freq_[flat] < UINT16_MAX) ++expert_freq_[flat];
    if (count_hits && active_slots_ > 0) hits += static_cast<uint64_t>(count);
}

const uint8_t* ElasticExpertCache::peek(int moe_idx, int expert_id, bool count_stats) {
    if (active_slots_ <= 0 || !vram_base_ || !valid_coord(moe_idx, expert_id)) return nullptr;
    const size_t flat = flat_index(moe_idx, expert_id);
    if (flat >= expert_to_slot_.size()) return nullptr;
    const int s = expert_to_slot_[flat];
    if (s < 0 || s >= active_slots_) return nullptr;
    if (slot_ref_[static_cast<size_t>(s)] < max_slot_ref_) ++slot_ref_[static_cast<size_t>(s)];
    if (count_stats) {
        if (flat < expert_freq_.size() && expert_freq_[flat] < UINT16_MAX) ++expert_freq_[flat];
        if (flat < routed_delta_.size()) ++routed_delta_[flat];
        ++hits;
    }
    return vram_base_ + static_cast<uint64_t>(s) * blob_bytes_;
}

const uint8_t* ElasticExpertCache::peek_raw(int moe_idx, int expert_id) const {
    if (active_slots_ <= 0 || !vram_base_ || !valid_coord(moe_idx, expert_id)) return nullptr;
    const size_t flat = flat_index(moe_idx, expert_id);
    if (flat >= expert_to_slot_.size()) return nullptr;
    const int s = expert_to_slot_[flat];
    if (s < 0 || s >= active_slots_) return nullptr;
    return vram_base_ + static_cast<uint64_t>(s) * blob_bytes_;
}

uint16_t ElasticExpertCache::heat(int moe_idx, int expert_id) const {
    if (!valid_coord(moe_idx, expert_id)) return 0;
    const size_t flat = flat_index(moe_idx, expert_id);
    return flat < expert_freq_.size() ? expert_freq_[flat] : 0;
}

uint16_t ElasticExpertCache::note_miss(int moe_idx, int expert_id) {
    ++misses;
    if (!valid_coord(moe_idx, expert_id)) return 0;
    const size_t flat = flat_index(moe_idx, expert_id);
    if (flat >= expert_freq_.size()) return 0;
    if (expert_freq_[flat] < UINT16_MAX) ++expert_freq_[flat];
    if (flat < routed_delta_.size()) ++routed_delta_[flat];
    return expert_freq_[flat];
}

uint16_t ElasticExpertCache::note_fetch(int moe_idx, int expert_id) {
    ++fetched;
    if (!valid_coord(moe_idx, expert_id)) return 0;
    const size_t flat = flat_index(moe_idx, expert_id);
    if (flat >= expert_freq_.size()) return 0;
    if (expert_freq_[flat] < UINT16_MAX) ++expert_freq_[flat];
    if (flat < routed_delta_.size()) ++routed_delta_[flat];
    return expert_freq_[flat];
}

void ElasticExpertCache::note_tokens(int64_t tokens) {
    if (tokens <= 0 || expert_freq_.empty()) return;
    decay_tokens += static_cast<uint64_t>(tokens);
    const uint64_t half_life = static_cast<uint64_t>(victim_half_life_);
    while (decay_tokens >= half_life) {
        decay_tokens -= half_life;
        for (uint16_t& f : expert_freq_) f = static_cast<uint16_t>(f >> 1);
    }
}

void ElasticExpertCache::reset_usage() {
    std::fill(expert_freq_.begin(), expert_freq_.end(), static_cast<uint16_t>(0));
    decay_tokens = 0;
}

void ElasticExpertCache::reset_stats() {
    hits = 0;
    misses = 0;
    dma_loads = 0;
    fetched = 0;
    decay_tokens = 0;
}

void ElasticExpertCache::clear_slot(int slot, bool record_shed) {
    const size_t s = static_cast<size_t>(slot);
    const uint64_t old_k = slot_key_[s];
    if (old_k != kEmptySlot) {
        if (old_k < expert_to_slot_.size()) {
            expert_to_slot_[static_cast<size_t>(old_k)] = -1;
        }
        if (old_k < h_expert_table_.size()) {
            h_expert_table_[static_cast<size_t>(old_k)] = nullptr;
        }
        if (record_shed && track_shed_keys_) {
            shed_keys_.push_back(old_k);
        }
        slot_key_[s] = kEmptySlot;
        if (resident_count_ > 0) --resident_count_;
        table_dirty_ = true;
    }
    slot_ref_[s] = 0;
}

const uint8_t* ElasticExpertCache::fetch(int moe_idx, int expert_id, const uint8_t* host_arena, uint64_t layer_bytes,
                                         void* stream, bool count_stats, int protect_from_layer, int protect_layer,
                                         bool allow_evict) {
    if (!valid_coord(moe_idx, expert_id)) return nullptr;
    const size_t flat = flat_index(moe_idx, expert_id);
    if (count_stats && flat < routed_delta_.size()) ++routed_delta_[flat];

    if (active_slots_ > 0 && vram_base_ && flat < expert_to_slot_.size()) {
        const int existing = expert_to_slot_[flat];
        if (existing >= 0 && existing < active_slots_) {
            if (count_stats) {
                ++hits;
                if (flat < expert_freq_.size() && expert_freq_[flat] < UINT16_MAX) ++expert_freq_[flat];
            }
            if (slot_ref_[static_cast<size_t>(existing)] < max_slot_ref_) ++slot_ref_[static_cast<size_t>(existing)];
            return vram_base_ + static_cast<uint64_t>(existing) * blob_bytes_;
        }
    }

    if (count_stats) ++misses;
    if (active_slots_ <= 0 || !vram_base_ || !host_arena) return nullptr;
    if (!allow_evict && is_full()) return nullptr;

    const int max_scan =
        allow_evict ? (full_ref_scan_ ? (active_slots_ * (static_cast<int>(max_slot_ref_) + 1) + 1) : (active_slots_ * 2))
                    : active_slots_;
    if (clock_hand_ < 0 || clock_hand_ >= active_slots_) clock_hand_ = 0;

    int victim = -1;
    for (int pass = 0; pass < max_scan; ++pass) {
        const int s = clock_hand_;
        clock_hand_ = (clock_hand_ + 1) % active_slots_;
        const uint64_t k = slot_key_[static_cast<size_t>(s)];
        if (k == kEmptySlot) {
            victim = s;
            break;
        }
        if (!allow_evict) continue;
        const int prev_layer = static_cast<int>(k / static_cast<uint64_t>(num_experts_));
        if (prev_layer >= protect_from_layer) continue;
        if (protect_layer >= 0 && prev_layer == protect_layer) continue;
        if (slot_ref_[static_cast<size_t>(s)] > 0) {
            --slot_ref_[static_cast<size_t>(s)];
            continue;
        }
        victim = s;
        break;
    }
    if (victim < 0) return nullptr;

    if (slot_key_[static_cast<size_t>(victim)] != kEmptySlot) {
        clear_slot(victim, /*record_shed=*/false);
    }
    slot_key_[static_cast<size_t>(victim)] = static_cast<uint64_t>(flat);
    slot_ref_[static_cast<size_t>(victim)] = fetch_initial_ref_;
    slot_promo_step_[static_cast<size_t>(victim)] = promo_step_;
    expert_to_slot_[flat] = victim;
    ++resident_count_;

    uint8_t* dst = vram_base_ + static_cast<uint64_t>(victim) * blob_bytes_;
    if (flat < h_expert_table_.size()) h_expert_table_[flat] = dst;
    table_dirty_ = true;

    const uint8_t* src = host_arena + static_cast<uint64_t>(moe_idx) * layer_bytes +
                         static_cast<uint64_t>(expert_id) * blob_bytes_;
    copy_blob(dst, src, static_cast<size_t>(blob_bytes_), stream);
    ++dma_loads;
    return dst;
}

bool ElasticExpertCache::promote(int moe_idx, int expert_id, const uint8_t* host_arena, uint64_t layer_bytes,
                                 void* stream, int protect_layer, bool protect_from_layer) {
    if (active_slots_ <= 0 || !vram_base_ || !host_arena || !valid_coord(moe_idx, expert_id)) return false;
    const size_t flat = flat_index(moe_idx, expert_id);
    if (flat >= expert_to_slot_.size() || expert_to_slot_[flat] >= 0) return false;

    const uint16_t cand_freq = expert_freq_[flat];
    if (clock_hand_ < 0 || clock_hand_ >= active_slots_) clock_hand_ = 0;

    int victim = -1;
    for (int pass = 0; pass < active_slots_ * 2; ++pass) {
        const int s = clock_hand_;
        clock_hand_ = (clock_hand_ + 1) % active_slots_;
        const uint64_t k = slot_key_[static_cast<size_t>(s)];
        if (k == kEmptySlot) {
            victim = s;
            break;
        }
        if (slot_promo_step_[static_cast<size_t>(s)] == promo_step_) continue;
        const int prev_layer = static_cast<int>(k / static_cast<uint64_t>(num_experts_));
        if (protect_layer >= 0 && (protect_from_layer ? (prev_layer >= protect_layer) : (prev_layer == protect_layer))) {
            continue;
        }
        if (static_cast<int>(expert_freq_[static_cast<size_t>(k)]) + admit_margin_ > static_cast<int>(cand_freq)) {
            continue;
        }
        if (slot_ref_[static_cast<size_t>(s)] > 0) {
            --slot_ref_[static_cast<size_t>(s)];
            continue;
        }
        victim = s;
        break;
    }
    if (victim < 0) return false;

    if (slot_key_[static_cast<size_t>(victim)] != kEmptySlot) {
        clear_slot(victim, /*record_shed=*/false);
    }
    slot_key_[static_cast<size_t>(victim)] = static_cast<uint64_t>(flat);
    slot_ref_[static_cast<size_t>(victim)] = fetch_initial_ref_;
    slot_promo_step_[static_cast<size_t>(victim)] = promo_step_;
    expert_to_slot_[flat] = victim;
    ++resident_count_;

    uint8_t* dst = vram_base_ + static_cast<uint64_t>(victim) * blob_bytes_;
    if (flat < h_expert_table_.size()) h_expert_table_[flat] = dst;
    table_dirty_ = true;

    const uint8_t* src = host_arena + static_cast<uint64_t>(moe_idx) * layer_bytes +
                         static_cast<uint64_t>(expert_id) * blob_bytes_;
    copy_blob(dst, src, static_cast<size_t>(blob_bytes_), stream);
    ++dma_loads;
    return true;
}

bool ElasticExpertCache::shrink_by_bytes(uint64_t need_bytes, ElasticArray& backing, bool allow_below_min) {
    if (need_bytes == 0) return true;
    if (active_slots_ <= 0 || blob_bytes_ == 0) return false;
    const int floor_slots = allow_below_min ? 0 : min_slots_;
    if (active_slots_ <= floor_slots) return false;

    invoke_drain();

    const uint64_t q = need_bytes / blob_bytes_ + ((need_bytes % blob_bytes_) != 0 ? 1u : 0u);
    const int shed = static_cast<int>(std::min<uint64_t>(q, static_cast<uint64_t>(active_slots_)));
    int target = std::max(floor_slots, active_slots_ - shed);

    // Align target down across at least one extent boundary when possible so ElasticArray::trim() unmaps VRAM.
    const uint64_t target_bytes = static_cast<uint64_t>(target) * blob_bytes_;
    const uint64_t backed_before = backing.backed();
    if (backed_before > extent_step_ && target_bytes > backed_before - extent_step_) {
        const uint64_t drop_to = backed_before - extent_step_;
        const int aligned_target = static_cast<int>(drop_to / blob_bytes_);
        if (aligned_target >= floor_slots && aligned_target < target) {
            target = aligned_target;
        }
    }
    if (target >= active_slots_) return false;

    for (int s = target; s < active_slots_; ++s) {
        clear_slot(s, /*record_shed=*/true);
    }
    table_dirty_ = true;
    if (track_shed_keys_ && shed_keys_.size() > expert_freq_.size()) {
        shed_keys_.erase(shed_keys_.begin(),
                         shed_keys_.begin() + static_cast<long>(shed_keys_.size() - expert_freq_.size()));
    }
    active_slots_ = target;
    if (clock_hand_ >= active_slots_) clock_hand_ = active_slots_ > 0 ? clock_hand_ % active_slots_ : 0;
    backing.trim(static_cast<uint64_t>(active_slots_) * blob_bytes_);
    return true;
}

void ElasticExpertCache::drain_all(ElasticArray& backing) {
    if (active_slots_ <= 0) return;
    invoke_drain();
    shed_keys_.clear();
    for (int s = 0; s < active_slots_; ++s) {
        clear_slot(s, /*record_shed=*/false);
    }
    table_dirty_ = true;
    active_slots_ = 0;
    resident_count_ = 0;
    clock_hand_ = 0;
    backing.trim(0);
}

void ElasticExpertCache::regrow(ElasticArray& backing, uint64_t keep_free) {
    if (!vram_base_ || max_slots_ <= 0 || active_slots_ >= max_slots_ || blob_bytes_ == 0) return;
    invoke_drain();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (free_b <= keep_free) return;
    const uint64_t avail = static_cast<uint64_t>(free_b) - keep_free;
    const uint64_t can = avail / blob_bytes_;
    const uint64_t room = static_cast<uint64_t>(max_slots_ - active_slots_);
    int target = active_slots_ + static_cast<int>(std::min(can, room));

    while (target > active_slots_) {
        std::string err;
        if (ensure_chunked_vram(backing, static_cast<uint64_t>(target) * blob_bytes_, keep_free, err, extent_step_)) {
            active_slots_ = target;
            return;
        }
        const int actual = static_cast<int>(backing.backed() / blob_bytes_);
        if (actual > active_slots_) {
            active_slots_ = std::min(actual, max_slots_);
            return;
        }
        if (!backing.usable() || !backing.out_of_memory()) return;
        const int grown = target - active_slots_;
        if (grown <= 1) return;
        target = active_slots_ + grown / 2;
    }
}

int ElasticExpertCache::restore_shed(const uint8_t* host_arena, uint64_t layer_bytes, void* stream) {
    if (shed_keys_.empty() || active_slots_ <= 0 || !vram_base_ || !host_arena || !stream) return 0;
    int restored = 0;
    size_t keep = 0;
    for (size_t i = 0; i < shed_keys_.size(); ++i) {
        const uint64_t key = shed_keys_[i];
        if (key >= expert_to_slot_.size() || expert_to_slot_[static_cast<size_t>(key)] >= 0) continue;
        int slot = -1;
        for (int s = 0; s < active_slots_; ++s) {
            if (slot_key_[static_cast<size_t>(s)] == kEmptySlot) {
                slot = s;
                break;
            }
        }
        if (slot < 0) {
            for (size_t j = i; j < shed_keys_.size(); ++j) shed_keys_[keep++] = shed_keys_[j];
            break;
        }
        const int layer = static_cast<int>(key / static_cast<uint64_t>(num_experts_));
        const int expert = static_cast<int>(key % static_cast<uint64_t>(num_experts_));
        slot_key_[static_cast<size_t>(slot)] = key;
        slot_ref_[static_cast<size_t>(slot)] = fetch_initial_ref_;
        slot_promo_step_[static_cast<size_t>(slot)] = promo_step_;
        expert_to_slot_[static_cast<size_t>(key)] = slot;
        ++resident_count_;

        uint8_t* dst = vram_base_ + static_cast<uint64_t>(slot) * blob_bytes_;
        if (static_cast<size_t>(key) < h_expert_table_.size()) h_expert_table_[static_cast<size_t>(key)] = dst;
        table_dirty_ = true;

        const uint8_t* src = host_arena + static_cast<uint64_t>(layer) * layer_bytes +
                             static_cast<uint64_t>(expert) * blob_bytes_;
        copy_blob(dst, src, static_cast<size_t>(blob_bytes_), stream);
        ++restored;
    }
    shed_keys_.resize(keep);
    return restored;
}

bool ElasticExpertCache::lend_region(uint64_t bytes, uint8_t*& base, int& slots) {
    base = nullptr;
    slots = 0;
    if (bytes == 0 || !vram_base_ || blob_bytes_ == 0 || active_slots_ <= 0 || max_slots_ <= 0) return false;
    invoke_drain();
    const uint64_t need = bytes + 255ull;
    const uint64_t want64 = need / blob_bytes_ + (need % blob_bytes_ != 0 ? 1u : 0u);
    if (want64 > static_cast<uint64_t>(active_slots_)) return false;
    const int want = static_cast<int>(want64);
    const int start = active_slots_ - want;
    uint8_t* raw = vram_base_ + static_cast<uint64_t>(start) * blob_bytes_;
    uint8_t* aligned =
        reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 255u) & ~static_cast<uintptr_t>(255u));
    for (int slot = start; slot < active_slots_; ++slot) {
        clear_slot(slot, /*record_shed=*/false);
    }
    active_slots_ = start;
    if (clock_hand_ >= active_slots_) clock_hand_ = active_slots_ > 0 ? clock_hand_ % active_slots_ : 0;
    base = aligned;
    slots = want;
    return true;
}

void ElasticExpertCache::return_region(int slots) {
    if (slots <= 0 || !vram_base_ || blob_bytes_ == 0) return;
    const int target = std::min(max_slots_, active_slots_ + slots);
    for (int slot = active_slots_; slot < target; ++slot) {
        const size_t s = static_cast<size_t>(slot);
        slot_key_[s] = kEmptySlot;
        slot_ref_[s] = 0;
        if (!h_expert_table_.empty()) table_dirty_ = true;
    }
    active_slots_ = target;
}

bool ElasticExpertCache::prewarm_profile(const std::string& profile_path, const std::vector<float>& layer_weights,
                                         int num_experts_per_tok, const uint8_t* host_arena, uint64_t layer_bytes,
                                         void* stream, int& placed, std::string& err) {
    placed = 0;
    err.clear();
    if (profile_path.empty() || active_slots_ <= 0 || num_moe_layers_ <= 0 || num_experts_ <= 0 || !host_arena) {
        err = "expert profile prewarm: cache or profile path not ready";
        return false;
    }
    std::vector<int32_t> rank;
    try {
        uint64_t pbytes = 0;
        if (!moengine::platform::file_size(profile_path, pbytes) || pbytes == 0) {
            err = "expert profile " + profile_path + " is missing or empty";
            return false;
        }
        std::vector<std::pair<int32_t, int32_t>> pairs;
        int64_t pslots = 0;
        if (!read_expert_profile(FileRange{profile_path, 0, pbytes}, num_moe_layers_, num_experts_, pairs, pslots, err)) {
            return false;
        }
        if (!build_expert_rank(pairs, num_moe_layers_, 0, num_moe_layers_, num_experts_, rank, err)) {
            return false;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    std::vector<float> weights = layer_weights;
    if (static_cast<int>(weights.size()) != num_moe_layers_) {
        weights.assign(static_cast<size_t>(num_moe_layers_), 1.0f);
    }
    const int mean = active_slots_ / num_moe_layers_;
    const int lo = std::min(mean, std::max(0, num_experts_per_tok));
    const int hi = std::min(active_slots_, num_experts_);
    const std::vector<int> per_layer = weighted_layer_slots(active_slots_, weights, lo, hi);
    for (int l = 0; l < num_moe_layers_; ++l) {
        const int want = std::min(per_layer[static_cast<size_t>(l)], num_experts_);
        for (int r = 0; r < want; ++r) {
            const int e = rank[static_cast<size_t>(l) * static_cast<size_t>(num_experts_) + static_cast<size_t>(r)];
            if (e >= 0 && e < num_experts_ && fetch(l, e, host_arena, layer_bytes, stream)) {
                ++placed;
            }
        }
    }
    return true;
}

int ElasticExpertCache::prewarm_default(const uint8_t* host_arena, uint64_t layer_bytes, void* stream) {
    if (active_slots_ <= 0 || num_moe_layers_ <= 0 || num_experts_ <= 0 || !host_arena) return 0;
    int placed = 0;
    for (int s = 0; s < active_slots_; ++s) {
        const int m = s % num_moe_layers_;
        const int e = s / num_moe_layers_;
        if (e < num_experts_ && fetch(m, e, host_arena, layer_bytes, stream)) {
            ++placed;
        }
    }
    return placed;
}

bool ElasticExpertCache::sample_expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed,
                                           size_t max_samples) {
    const size_t n = expert_to_slot_.size();
    if (n == 0 || max_samples == 0) return false;
    total = static_cast<int64_t>(n);
    const size_t samples = std::min(n, max_samples);
    homes.resize(samples);
    routed.assign(samples, 0);
    for (size_t i = 0; i < samples; ++i) {
        const size_t start = (i * n) / samples;
        const size_t end = std::max(start + 1, ((i + 1) * n) / samples);
        const int slot = expert_to_slot_[start];
        homes[i] = (slot >= 0 && slot < active_slots_) ? 0u : 2u;  // 0 = VRAM, 2 = RAM
        uint32_t acc = 0;
        for (size_t j = start; j < end && j < routed_delta_.size(); ++j) {
            acc += routed_delta_[j];
            routed_delta_[j] = 0;
        }
        routed[i] = acc;
    }
    return true;
}

bool ElasticExpertCache::snapshot_learned_state(std::vector<uint8_t>& resident, std::vector<double>& heat) const {
    const size_t n = expert_to_slot_.size();
    if (n == 0) return false;
    resident.assign(n, 0u);
    heat.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const int slot = expert_to_slot_[i];
        resident[i] = (slot >= 0 && slot < active_slots_) ? 1u : 0u;
        heat[i] = (i < expert_freq_.size()) ? static_cast<double>(expert_freq_[i]) : 0.0;
    }
    return true;
}

uint64_t ElasticExpertCache::releasable_bytes(uint64_t backed_bytes) const {
    if (backed_bytes == 0 || max_slots_ <= 0 || blob_bytes_ == 0) return 0;
    const uint64_t min_bytes = static_cast<uint64_t>(min_slots_) * blob_bytes_;
    const uint64_t keep_aligned =
        extent_step_ > 0 ? ((min_bytes + extent_step_ - 1ull) / extent_step_) * extent_step_ : min_bytes;
    if (backed_bytes <= keep_aligned) return 0;
    const uint64_t diff = backed_bytes - keep_aligned;
    return extent_step_ > 0 ? (diff / extent_step_) * extent_step_ : diff;
}

}  // namespace moengine::core
