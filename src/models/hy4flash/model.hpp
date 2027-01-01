// src/models/hy4flash/model.hpp - Hy4.1-flash LoadedModel (BF16 VRAM backbone, NVFP4 RAM experts + elastic VRAM cache, SSD Engram).
#pragma once

#include "moengine/core/elastic_array.hpp"
#include "moengine/core/elastic_expert_cache.hpp"
#include "moengine/core/loader.hpp"
#include "moengine/kernels/cpu/native_expert.hpp"
#include "moengine/kernels/cpu/pool.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/model/batch_driver.hpp"
#include "moengine/models/hy4flash/direct_checkpoint.hpp"
#include "moengine/models/hy4flash/meta.hpp"
#include "models/hy4flash/engram.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace moengine::vision {
class Mmproj;
class CpuEncoder;
class CudaEncoder;
}  // namespace moengine::vision

namespace moengine::models::hy4flash {

struct Bf16Matrix {
    uint16_t* data = nullptr;  // row-major [rows, cols] BF16 on GPU
    int rows = 0;
    int cols = 0;
};

struct HcWeights {
    float* fn = nullptr;     // [n_mix, 4 * hidden] FP32
    float* scale = nullptr;  // [2] or [1] FP32
    float* base = nullptr;   // [n_mix] FP32
};

struct IndexerWeights {
    Bf16Matrix query_proj;          // [16 * 128, q_lora_rank]
    Bf16Matrix head_weight_proj;    // [16, hidden]
    Bf16Matrix token_key_proj;      // [128, hidden]
    uint16_t* token_key_norm = nullptr;  // [128] BF16
    float* key_val_proj = nullptr;       // [128, 128] FP32
    float* key_gate_proj = nullptr;      // [128, 128] FP32
    float* key_norm = nullptr;           // [128] FP32
    float* intra_group_ape = nullptr;    // [4, 128] FP32
};

struct MlaWeights {
    Bf16Matrix q_a_proj;            // [q_lora_rank, hidden]
    uint16_t* q_a_norm = nullptr;   // [q_lora_rank] BF16
    Bf16Matrix q_b_proj;            // [H * 256, q_lora_rank]
    Bf16Matrix kv_a_proj;           // [576, hidden]
    uint16_t* kv_a_norm = nullptr;  // [512] BF16
    Bf16Matrix kv_b_proj;           // [H * 448, 512] (zero-copy W_k[h,192,512] & W_v[h,256,512])
    Bf16Matrix linear_gate;         // [H * 256, hidden]
    Bf16Matrix o_proj;              // [hidden, H * 256]
    uint16_t* post_proj_norm = nullptr;  // [hidden] BF16 (optional)
    float* sinks = nullptr;              // [H] FP32
    bool has_indexer = false;
    IndexerWeights indexer;
};

struct EngramGpuWeights {
    uint16_t* lookup_norms = nullptr;          // [16, 96] BF16
    Bf16Matrix kv_proj_w;                      // [5 * hidden, 1536] BF16 (key_projs[0..3] stacked + value_proj)
    uint16_t* kv_proj_b = nullptr;             // [5 * hidden] BF16
    uint16_t* norm_key = nullptr;              // [4, hidden] BF16
    uint16_t* norm_query = nullptr;            // [4, hidden] BF16
    uint16_t* unified_pre_gamma = nullptr;     // [hidden] BF16
    uint16_t* unified_per_hc_scales = nullptr; // [4, hidden] BF16
};

struct DenseMlpWeights {
    Bf16Matrix gate_proj;               // [13824, hidden]
    Bf16Matrix up_proj;                 // [13824, hidden]
    Bf16Matrix down_proj;               // [hidden, 13824]
    uint16_t* post_fc2_norm = nullptr;  // [hidden] BF16
};

struct MoeLayerWeights {
    Bf16Matrix router_gate;                 // [512, hidden] BF16
    float* router_bias = nullptr;           // [512] FP32
    Bf16Matrix latent_down;                 // [1536, hidden] BF16
    Bf16Matrix latent_up;                   // [hidden, 1536] BF16
    Bf16Matrix shared_gate;                 // [1536, hidden] BF16
    Bf16Matrix shared_up;                   // [1536, hidden] BF16
    Bf16Matrix shared_down;                 // [hidden, 1536] BF16
    uint16_t* combine_out_norm = nullptr;   // [hidden] BF16
};

struct LayerWeights {
    int layer_idx = 0;
    bool is_swa = false;
    bool is_moe = false;
    int sparse_idx = -1;
    int swa_idx = -1;
    int moe_idx = -1;
    int engram_idx = -1;

    HcWeights hc_attn;
    HcWeights hc_mlp;
    uint16_t* input_norm = nullptr;           // [hidden] BF16
    uint16_t* post_attn_norm = nullptr;       // [hidden] BF16
    MlaWeights attn;
    DenseMlpWeights dense;
    MoeLayerWeights moe;
    EngramGpuWeights engram;
};

struct DflyLayerWeights {
    int target_layer_idx = 0;
    int target_sparse_idx = -1;
    uint16_t* input_norm = nullptr;       // [hidden] BF16
    uint16_t* post_attn_norm = nullptr;   // [hidden] BF16
    MlaWeights attn;                      // 32 heads, no indexer, post_proj_norm present
    DenseMlpWeights mlp;                  // 9216 intermediate, no post_fc2_norm
};

struct DflyWeights {
    bool loaded = false;
    int block_size = 0;                   // V = 8 (1 anchor + 7 drafts)
    int num_drafts = 0;                   // Q = 7
    int draft_index_topk = 0;             // align128(target_index_topk + context_local_window + block_size)
    int intermediate_size = 9216;         // draft dense FFN width
    int mask_token_id = 120009;
    float rms_norm_eps = 1e-5f;
    bool sample_from_anchor = true;
    bool use_fuse012 = true;
    bool enable_lm_head_fp32 = false;
    std::vector<int> target_index_layers; // draft layer i reads producer plane of this target layer
    std::vector<int> producer_layers;     // distinct sorted target index layers (one top-k capture plane each)
    std::vector<int> layer_plane;         // [num_layers] -> index into producer_layers

    // mtp_fusion (fuse012)
    uint16_t* enorm = nullptr;            // [hidden] BF16
    uint16_t* hnorm = nullptr;            // [hidden] BF16
    Bf16Matrix eh_proj;                   // [hidden, 2 * hidden] BF16
    uint16_t* gate = nullptr;             // [hidden] BF16
    uint16_t* gate1 = nullptr;            // [hidden] BF16 (optional when fuse012)
    uint16_t* gate2 = nullptr;            // [hidden] BF16 (optional when fuse012)

    std::vector<DflyLayerWeights> layers; // 5 causal MLA + dense layers
    uint16_t* final_norm = nullptr;       // [hidden] BF16

    // logit_correction (rank-128, 7-slot)
    bool has_logit_correction = false;
    int lc_rank = 128;
    int lc_intermediate = 3072;
    int lc_num_slots = 7;
    uint16_t* lc_hidden_norm = nullptr;   // [hidden] BF16
    uint16_t* lc_embed_norm = nullptr;    // [hidden] BF16
    Bf16Matrix lc_gate_proj;              // [lc_intermediate, 2 * hidden] BF16
    Bf16Matrix lc_up_proj;                // [lc_intermediate, 2 * hidden] BF16
    Bf16Matrix lc_down_proj;              // [lc_rank, lc_intermediate] BF16
    Bf16Matrix lc_out_proj;               // [vocab_size, lc_rank] BF16
    float* lc_slot_scale = nullptr;       // [lc_num_slots] FP32

    // confidence_head
    bool has_confidence_head = false;
    bool confidence_with_lc = true;
    float* conf_weight = nullptr;         // [hidden + lc_rank] FP32
    float* conf_bias = nullptr;           // [1] FP32
};

class Hy4Session;

class Hy4Model final : public model::LoadedModel {
public:
    ~Hy4Model() override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return max_ctx_; }

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const Hy4Meta& meta() const { return meta_; }
    const std::vector<LayerWeights>& layers() const { return layers_; }
    const uint16_t* embed_tokens() const { return embed_tokens_; }
    const Bf16Matrix& lm_head() const { return lm_head_; }
    const uint16_t* final_norm() const { return final_norm_; }
    const HcWeights& hc_head() const { return hc_head_; }
    const DflyWeights& dfly() const { return dfly_; }
    uint64_t dfly_bytes() const { return dfly_bytes_; }
    int spec_window() const { return spec_window_; }
    bool dfly_enabled() const { return dfly_.loaded && spec_window_ >= 2; }
    bool vision_enabled() const { return vision_encoder_ != nullptr; }
    /// Decodes one image (JPEG/PNG/BMP/GIF), runs HYV4VLImageProcessor preprocessing and encodes it to
    /// [n_rows, hidden] embedding rows (newline row appended per merged row; grid.nx = merged cols + newline, grid.ny = rows).
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid);

    const uint8_t* host_expert_arena() const { return host_expert_arena_; }
    uint64_t host_expert_blob_bytes() const { return host_expert_blob_bytes_; }
    uint64_t host_expert_layer_bytes() const { return host_expert_layer_bytes_; }
    const kernels::cpu::NativeFmt& cpu_expert_fmt() const { return cpu_expert_fmt_; }
    int pool_workers() const { return pool_workers_; }
    kernels::cpu::PoolAffinity pool_affinity() const { return pool_affinity_; }

    EngramTables& engram_tables() { return engram_tables_; }
    const EngramTables& engram_tables() const { return engram_tables_; }

    core::ElasticExpertCache& expert_cache() { return expert_cache_; }
    const core::ElasticExpertCache& expert_cache() const { return expert_cache_; }
    uint64_t expert_cache_vram_bytes() const { return expert_cache_vram_.backed(); }
    uint64_t weight_bytes() const { return weight_bytes_; }
    uint64_t host_expert_arena_bytes() const;
    bool host_expert_arena_pinned() const;
    uint64_t vision_host_bytes() const { return vision_mmproj_bytes_.size(); }
    uint64_t engram_host_bytes() const { return engram_tables_.host_bytes(); }
    int device_id() const { return device_id_; }
    uint64_t kv_spare_bytes() const;
    uint64_t vram_reserve() const { return vram_reserve_; }
    bool gpu_expert_tier_disabled() const { return diag_no_gpu_tier_; }
    model::BatchShared& batch_shared() { return batch_shared_; }

    bool lend_vram_for_kv(uint64_t need_bytes, bool allow_below_min = false);
    void reclaim_vram_from_kv();
    bool set_vram_reserve_mib(int64_t mib, int64_t& expert_slots, std::string& err);
    bool sleep_expert_cache(bool low, int64_t& expert_slots, std::string& err);

    // Async hot-expert VRAM cache promotion (non-blocking DMA stream synchronized via CUDA events, zero device sync).
    void sync_dma_on_compute(void* compute_stream);
    void mark_compute_read(void* compute_stream);
    void promote_expert_async(int moe_idx, int expert_id);
    bool promote_expert_completed_async(int moe_idx, int expert_id);
    bool dma_busy() const;
    void wait_dma_host();
    void wait_compute_read();
    uint32_t next_doorbell_win_seq();

private:
    model::ModelDesc desc_;
    Hy4Meta meta_;
    std::shared_ptr<void> source_keep_;
    DirectSource* direct_source_ = nullptr;
    int64_t max_ctx_ = 0;

    void* weight_dev_ = nullptr;
    uint64_t weight_bytes_ = 0;

    uint16_t* embed_tokens_ = nullptr;
    Bf16Matrix lm_head_;
    uint16_t* final_norm_ = nullptr;
    HcWeights hc_head_;
    std::vector<LayerWeights> layers_;
    DflyWeights dfly_;
    uint64_t dfly_bytes_ = 0;
    int spec_window_ = 1;
    // Direct `.safetensors` SigLIP2 vision (loaded only with --vision / --vision-ssd): in-memory hy_v4_flash projector.
    std::vector<uint8_t> vision_mmproj_bytes_;
    vision::Mmproj* vision_mmproj_ = nullptr;
    vision::CpuEncoder* vision_encoder_ = nullptr;
    vision::CudaEncoder* vision_cuda_encoder_ = nullptr;
    bool vision_cuda_ready_ = false;
    int device_id_ = 0;
    std::mutex vision_mutex_;

    const uint8_t* host_expert_arena_ = nullptr;
    uint64_t host_expert_blob_bytes_ = 0;
    uint64_t host_expert_layer_bytes_ = 0;
    kernels::cpu::NativeFmt cpu_expert_fmt_{};
    int pool_workers_ = 16;
    kernels::cpu::PoolAffinity pool_affinity_ = kernels::cpu::PoolAffinity::Auto;

    EngramTables engram_tables_;

    core::ElasticArray expert_cache_vram_;
    core::ElasticExpertCache expert_cache_;
    uint64_t vram_reserve_ = 0;
    void* dma_stream_ = nullptr;
    void* dma_done_ev_ = nullptr;
    void* compute_done_ev_ = nullptr;
    bool dma_pending_ = false;
    bool compute_read_pending_ = false;
    uint32_t doorbell_win_seq_ = 0;
    bool diag_no_gpu_tier_ = false;  // --diag-tier-vram 0: CPU-only experts (no cache, no PCIe decode fetch)
    std::string expert_profile_save_;
    model::BatchShared batch_shared_;
};

}  // namespace moengine::models::hy4flash
