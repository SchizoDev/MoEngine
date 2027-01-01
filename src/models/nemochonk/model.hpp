#pragma once

#include "moengine/core/elastic_array.hpp"
#include "moengine/core/elastic_expert_cache.hpp"
#include "moengine/core/loader.hpp"
#include "moengine/core/model_file.hpp"
#include "models/nemochonk/kernels/nemochonk_kernels.hpp"
#include "moengine/kernels/cpu/pool.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/plugins/gpu_dispatch.hpp"
#include "moengine/model/batch_driver.hpp"
#include "moengine/models/nemochonk/load/direct_checkpoint.hpp"
#include "moengine/models/nemochonk/dflash2.hpp"
#include "moengine/models/nemochonk/load/direct_meta.hpp"
#include "models/nemochonk/vision.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace moengine::models::nemochonk {

struct DenseMatrix {
    uint8_t* planes = nullptr;      // MXFP8: block_mxfp8 rows [rows][cols/128] x 132 bytes; BF16: raw [rows][cols] bf16
    int rows = 0;
    int cols = 0;
    bool bf16 = false;              // sensitive projection kept in BF16 (gate/router, latent down/up, indexer.wk)
    const uint8_t* mxfp8() const { return planes; }
    const uint16_t* bf16_weights() const { return reinterpret_cast<const uint16_t*>(planes); }
};

struct WideConnWeights {
    float* read_logit = nullptr;
    float* write_logit = nullptr;
    float* retention_logit = nullptr;
};

struct GdpWeights {
    DenseMatrix wq;                  // [q_dim, dim]
    DenseMatrix wk;                  // [k_dim, dim]
    DenseMatrix wv;                  // [v_dim, dim]
    DenseMatrix wo_gate;             // [out_dim, dim]
    DenseMatrix wo;                  // [dim, out_dim]
    uint16_t* w_decay = nullptr;  // [n_v_heads, dim] (tiny BF16)
    uint16_t* w_beta = nullptr;   // [n_v_heads * num_hh, dim] (tiny BF16)
    float* conv_w = nullptr;      // [q_dim + k_dim + v_dim, conv_kernel]
    float* a_log = nullptr;       // [n_v_heads]
    float* dt_bias = nullptr;     // [n_v_heads]
    float* o_norm = nullptr;      // [out_dim]
};

struct DsaWeights {
    DenseMatrix wq;                    // [n_heads * head_dim, dim]
    DenseMatrix wk;                    // [head_dim, dim]
    DenseMatrix wv;                    // [head_dim, dim]
    DenseMatrix wo;                    // [dim, n_heads * head_dim]
    float* idx_q_norm_w = nullptr;  // [dim]
    float* idx_q_norm_b = nullptr;  // [dim]
    float* idx_k_norm_w = nullptr;  // [idx_dim]
    float* idx_k_norm_b = nullptr;  // [idx_dim]
    DenseMatrix idx_wq;                // [idx_heads * idx_dim, dim]
    DenseMatrix idx_wk;                // [idx_dim, dim]
    uint16_t* idx_w_proj = nullptr; // [idx_heads, dim] (tiny BF16)
};

struct DenseFfnWeights {
    DenseMatrix w1;  // [hidden_dim, dim]
    DenseMatrix w2;  // [dim, hidden_dim]
};

struct MoeWeights {
    float* shortcut_read_logit = nullptr;  // [num_residuals]
    float* shortcut_norm = nullptr;        // [dim]
    DenseMatrix gate;                         // [num_experts, dim]
    float* router_biases = nullptr;        // [num_experts]
    DenseMatrix down_proj;                    // [latent_dim, dim]
    float* routed_norm = nullptr;          // [latent_dim]
    DenseMatrix up_proj;                      // [dim, latent_dim]
    DenseMatrix shared_w1;                    // [shared_hidden, dim]
    DenseMatrix shared_w2;                    // [dim, shared_hidden]
};

struct BlockWeights {
    load::BlockSpec spec;
    float* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    float* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeWeights moe;
};

struct MtpWeights {
    float* norm_e = nullptr;     // [dim]
    float* norm_h = nullptr;     // [dim]
    float* norm = nullptr;       // [dim]
    DenseMatrix linear;             // [dim, 2 * dim]
    float* attn_norm = nullptr;  // [dim]
    DsaWeights dsa;
    float* ffn_norm = nullptr;   // [dim]
    MoeWeights moe;
};

/// Shared cross-session hot-expert promotion bookkeeping (synchronized via the sibling sessions' shared copy_event_).
struct ExpertPromoState {
    std::vector<uint8_t> miss_freq;
    std::vector<std::pair<int, int>> pending_promos;
    uint32_t promo_epoch = 0;
    bool promo_pending = false;

    void reset(size_t total_experts) {
        miss_freq.assign(total_experts, 0);
        pending_promos.clear();
        promo_epoch = 0;
        promo_pending = false;
    }
};

/// One steering set uploaded to the card for a slot: its [n_layers, rank, dim] FP32 basis, mode, and the layers that
/// actually carry a non-zero basis row (so inactive layers launch no steering kernel at all).
struct SteeringGpuTable {
    float* d_basis = nullptr;
    int32_t n_layers = 0;
    int32_t rank = 0;
    int32_t dim = 0;
    uint32_t mode = 0;
    std::vector<uint8_t> layer_active;
};

class NemochonkSession;

class NemochonkModel final : public model::LoadedModel {
public:
    ~NemochonkModel() override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return max_ctx_; }

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const load::DirectMeta& meta() const { return meta_; }
    const std::vector<BlockWeights>& blocks() const { return blocks_; }
    const MtpWeights& mtp() const { return mtp_; }
    bool mtp_enabled() const { return mtp_enabled_; }
    bool dflash2_enabled() const { return dflash2_enabled_; }
    bool main_kv_bf16() const { return main_kv_bf16_; }
    bool mtp_kv_bf16() const { return mtp_kv_bf16_; }
    bool main_idx_bf16() const { return main_idx_bf16_; }
    bool mtp_idx_bf16() const { return mtp_idx_bf16_; }
    bool bf16_conv_state() const { return bf16_conv_state_; }
    Dflash2Drafter& dflash2() { return dflash2_; }
    const Dflash2Drafter& dflash2() const { return dflash2_; }
    int spec_window() const { return spec_window_; }
    const uint16_t* tok_embeddings_host() const { return tok_embeddings_host_; }
    const uint16_t* tok_embeddings_device() const { return tok_embeddings_device_; }
    const DenseMatrix& output_weight() const { return output_weight_; }
    const uint8_t* head_screen() const { return head_screen_; }
    const uint8_t* draft_head_screen() const { return draft_head_screen_ ? draft_head_screen_ : head_screen_; }
    int64_t draft_head_rows() const { return draft_head_screen_ ? draft_head_rows_ : meta_.vocab_size; }
    float* final_norm() const { return final_norm_; }
    float* final_read_logit() const { return final_read_logit_; }
    const uint8_t* host_expert_arena() const { return host_expert_arena_; }
    uint64_t host_expert_layer_bytes() const { return host_expert_layer_bytes_; }
    uint64_t host_expert_arena_bytes() const { return host_expert_arena_bytes_; }
    uint64_t resident_host_expert_bytes() const { return resident_host_expert_bytes_; }
    bool host_expert_arena_pinned() const;
    uint64_t weight_bytes() const { return weight_bytes_ + dense_repack_bytes_; }
    uint64_t expert_cache_vram_bytes() const { return expert_cache_vram_.backed(); }
    uint64_t tok_embeddings_host_bytes() const { return tok_embeddings_host_bytes_; }
    uint64_t vision_host_bytes() const { return vision_encoder_.weights_bytes(); }
    core::ElasticExpertCache& expert_cache() { return expert_cache_; }
    const core::ElasticExpertCache& expert_cache() const { return expert_cache_; }
    core::ElasticExpertCache& mtp_expert_cache() { return expert_cache_; }
    ExpertPromoState& expert_promo() { return expert_promo_; }
    const ExpertPromoState& expert_promo() const { return expert_promo_; }
    ImageEncoder& encoder() { return vision_encoder_; }
    int64_t max_ctx() const { return max_ctx_; }
    int pool_workers() const { return pool_workers_; }
    moengine::kernels::cpu::PoolAffinity pool_affinity() const { return pool_affinity_; }
    model::BatchShared& batch_shared() { return batch_shared_; }
    /// Uploads `steer_id`'s set once into a cached device basis table and returns it (idempotent).
    model::Result ensure_steering_gpu(int32_t steer_id, const core::SteeringBank& bank);
    /// The cached device table for `steer_id`, or null when it has not been uploaded.
    const SteeringGpuTable* steering_gpu(int32_t steer_id) const;
    /// Allocates fixed-address device steering descriptor and slot-modifier tables once (idempotent).
    model::Result ensure_steering_device_tables();
    /// Mirrors slot `slot`'s 16-byte SlotModifier to the fixed device table (outside graph replay).
    model::Result update_slot_modifier_device(int32_t slot, const core::SlotModifier& mod, void* stream);
    const core::SlotModifier* d_slot_mods() const { return d_slot_mods_; }
    const kernels::SteerBasisDev* d_steer_bases() const { return d_steer_bases_; }
    bool any_steering_uploaded() const { return any_steering_uploaded_.load(std::memory_order_acquire); }
    static constexpr int kMaxSteerSets = kernels::kMaxSteerSets;
    static constexpr int kMaxSteerSlots = kernels::kMaxSteerSlots;
    const plugins::TransformGpuExecutor* xform() const { return xform_.get(); }

    uint64_t vram_reserve() const { return vram_reserve_; }
    void register_kv_session(NemochonkSession* session);
    void unregister_kv_session(NemochonkSession* session);
    void clear_shared_owner_for(const NemochonkSession* owner);
    bool any_session_kv_on_host() const;
    void invalidate_all_kv_graphs();
    uint64_t kv_backed_bytes() const;
    uint64_t host_kv_backed_bytes() const;
    void set_host_kv_budget(uint64_t budget_bytes) {
        host_kv_budget_bytes_ = budget_bytes;
        host_kv_budget_given_ = true;
    }
    uint64_t host_kv_spare_bytes() const;
    bool kv_budget_active() const { return kv_budget_active_; }
    uint64_t kv_budget_limit() const { return kv_budget_plan_.limit_bytes; }
    uint64_t kv_spare_bytes() const;
    uint64_t vram_kv_spare_above_floor() const;
    int expert_cache_floor_slots() const { return expert_cache_floor_slots_; }
    bool lend_vram_for_kv_above_floor(uint64_t need_bytes, int floor_slots);
    bool lend_vram_for_kv(uint64_t need_bytes);
    void reclaim_vram_from_kv();
    /// Adjusts the VRAM headroom reserve and trims or regrows the elastic VRAM expert cache accordingly.
    bool set_vram_reserve_mib(int64_t mib, int64_t& expert_slots, std::string& err);
    /// Releases (low=true) or regrows (low=false) the VRAM expert cache for SLEEP/WAKE RAM parking (0 SSD writes).
    bool sleep_expert_cache(bool low, int64_t& expert_slots, std::string& err);
    /// Releases (low=true) VRAM expert cache and optionally sheds top RAM expert layers down to `ram_keep_mib`
    /// via MADV_DONTNEED (Linux, 0 SSD writes); on WAKE (low=false), reloads shed layers from .safetensors and
    /// regrows the VRAM expert cache.
    bool sleep_expert_cache_ram(bool low, int64_t& expert_slots, int64_t ram_keep_mib, std::string& err);
    /// In-place base <-> :fast transform switch (`dense_mxfp8` slab swap with peak-VRAM-safe shrink + rollback).
    model::Result switch_transform(const std::vector<std::pair<std::string, std::string>>& transforms,
                                   model::TransformSwitchResult& out) override;
    /// Monotonic non-zero 24-bit window id shared across all sibling sessions that share `h_doorbell_`.
    uint32_t next_doorbell_win_seq() {
        doorbell_win_seq_ = (doorbell_win_seq_ + 1u) & 0x00ffffffu;
        if (doorbell_win_seq_ == 0u) doorbell_win_seq_ = 1u;
        return doorbell_win_seq_;
    }

private:
    model::ModelDesc desc_;
    load::DirectMeta meta_;
    std::shared_ptr<void> source_keep_;
    load::DirectSource* direct_source_ = nullptr;
    bool include_mtp_ = false;
    const uint8_t* host_expert_arena_ = nullptr;
    uint64_t host_expert_layer_bytes_ = 0;
    uint64_t host_expert_arena_bytes_ = 0;
    uint64_t resident_host_expert_bytes_ = 0;
    std::vector<uint64_t> ram_layer_bounds_;
    std::vector<uint8_t> ram_layer_resident_;
    std::vector<uint8_t> ram_layer_pinned_;
    int64_t max_ctx_ = 0;

    void* weight_dev_ = nullptr;
    uint64_t weight_bytes_ = 0;
    struct RepackTensorDesc {
        std::string name;
        int32_t rows = 0;
        int32_t cols = 0;
        DenseMatrix* dst = nullptr;
        std::string shard_path;
        uint64_t file_offset = 0;
        uint64_t bf16_bytes = 0;
    };
    void* dense_repack_slab_ = nullptr;
    uint64_t dense_repack_bytes_ = 0;
    std::vector<RepackTensorDesc> repack_descs_;
    uint8_t* head_screen_ = nullptr;        // 2-bit copy of full 262K output head (mx_screen)
    uint8_t* draft_head_screen_ = nullptr;  // 2-bit copy of top-33K frequency-ranked subset for MTP drafting
    int64_t draft_head_rows_ = 0;

    uint16_t* tok_embeddings_host_ = nullptr;
    uint64_t tok_embeddings_host_bytes_ = 0;
    const uint16_t* tok_embeddings_device_ = nullptr;
    core::ElasticArray expert_cache_vram_;
    uint64_t vram_reserve_ = 0;
    core::ElasticExpertCache expert_cache_;
    ExpertPromoState expert_promo_;
    uint32_t doorbell_win_seq_ = 0;
    int device_ = -1;
    int pool_workers_ = 0;
    moengine::kernels::cpu::PoolAffinity pool_affinity_ = moengine::kernels::cpu::PoolAffinity::Auto;
    model::BatchShared batch_shared_;
    program::KvBudgetOptions kv_budget_;
    program::KvBudgetPlan kv_budget_plan_;
    bool kv_budget_active_ = false;
    uint64_t host_kv_budget_bytes_ = 0;
    bool host_kv_budget_given_ = false;
    int expert_cache_floor_slots_ = 0;
    std::string expert_profile_save_;
    int expert_profile_layers_ = 0;
    std::vector<NemochonkSession*> kv_sessions_;

    DenseMatrix output_weight_;
    float* final_norm_ = nullptr;
    float* final_read_logit_ = nullptr;
    std::vector<BlockWeights> blocks_;
    MtpWeights mtp_;
    bool mtp_enabled_ = false;
    bool main_kv_bf16_ = false;
    bool mtp_kv_bf16_ = false;
    bool main_idx_bf16_ = false;
    bool mtp_idx_bf16_ = false;
    bool bf16_conv_state_ = true;
    Dflash2Drafter dflash2_;
    bool dflash2_enabled_ = false;
    int spec_window_ = 1;
    ImageEncoder vision_encoder_;

    mutable std::mutex steering_mu_;
    std::unordered_map<int32_t, std::unique_ptr<SteeringGpuTable>> steering_tables_;
    kernels::SteerBasisDev* d_steer_bases_ = nullptr;
    core::SlotModifier* d_slot_mods_ = nullptr;
    std::atomic<bool> any_steering_uploaded_{false};
    std::unique_ptr<plugins::TransformGpuExecutor> xform_;
};

}  // namespace moengine::models::nemochonk
