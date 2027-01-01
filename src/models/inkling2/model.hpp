// src/models/inkling2/model.hpp - Inkling 2 Mini LoadedModel:
//   - Verbatim BF16/F32 dense trunk + lm_head in resident VRAM (~2.15 GiB)
//   - Verbatim BF16 token embedding in mapped pinned host RAM (~0.86 GiB)
//   - Bit-exact NVFP4 (L0..19, 10.68 GiB) & MXFP8 (L20..23, 3.92 GiB) experts backed by PinnedArenas +
//     dual shared `core::ElasticExpertCache` VMM VRAM caches (100% GPU-resident for normal context,
//     chunked 32 MiB elastic spill to CPU AVX2/VNNI for 1M max-model-len & SLEEP/WAKE).
// Authored by Gemini (Antigravity).
#pragma once

#include "moengine/core/elastic_array.hpp"
#include "moengine/core/elastic_expert_cache.hpp"
#include "moengine/core/loader.hpp"
#include "moengine/kernels/cpu/native_expert.hpp"
#include "moengine/kernels/cpu/pool.hpp"
#include "moengine/kernels/native_expert_grouped.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/model/batch_driver.hpp"
#include "moengine/models/inkling2/direct_checkpoint.hpp"
#include "moengine/models/inkling2/meta.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace moengine::models::inkling2 {

struct Bf16Matrix {
    uint16_t* data = nullptr;  ///< row-major [rows, cols] BF16 on GPU
    int rows = 0;
    int cols = 0;
};

struct LayerWeights {
    int layer_idx = 0;
    bool is_local = false;
    bool is_core = false;
    bool is_mxfp8 = false;
    int sub_idx = 0;           ///< index in nvfp4 (0..19) or mxfp8 (0..3) expert pool

    // Attention projections (verbatim BF16):
    //   q_side_proj: stacked [wq_du(3072), wr_du(384), gate_attn(3072), attn_sink_proj(24)] = [6552, 2304]
    //   k_proj: [1024, 2304], v_proj: [1024, 2304], o_proj: [2304, 3072]
    //   full layers also have k_sconv_proj [32, 2304], v_sconv_proj [32, 2304]
    Bf16Matrix qkv_proj;       ///< local layers only: contiguous [q_side_proj, k_proj, v_proj] = [8600, 2304]
    Bf16Matrix q_side_proj;
    Bf16Matrix k_proj;
    Bf16Matrix v_proj;
    Bf16Matrix o_proj;
    Bf16Matrix k_sconv_proj;   ///< full layers only
    Bf16Matrix v_sconv_proj;   ///< full layers only

    // Norms & attention parameters (FP32)
    float* attn_norm = nullptr;       ///< local: [D]; full: [3, D] (q/k/v_input_norm stacked)
    float* mlp_norm = nullptr;        ///< [D]
    float* q_scale = nullptr;         ///< [H, D_head]
    float* r_scale = nullptr;         ///< [H, D_rel]
    float* rel_proj_t = nullptr;      ///< [rel_extent, D_rel] transposed for contiguous dot
    float* k_conv = nullptr;          ///< local: [kv_dim, 4]; full: [4, kv_dim]
    float* v_conv = nullptr;          ///< local: [kv_dim, 4]; full: [4, kv_dim]
    float* attn_post_conv = nullptr;  ///< [D, 4]
    float* mlp_post_conv = nullptr;   ///< [D, 4]

    // AttnRes queries (FP32, pre-scaled by D^(-0.5))
    float* attn_res_query = nullptr;  ///< layer > 0: local [1, D], full [3, D]; layer 0: nullptr
    float* mlp_res_query = nullptr;   ///< [1, D]

    // Loop core controllers (core layers 6..17 only; 4 streams: attn, k, v, mlp)
    float* msg_queries = nullptr;     ///< [4, D] FP32, pre-scaled by D^(-0.5)
    Bf16Matrix ctrl_down[4];          ///< [gate_rank, 2*D] BF16
    Bf16Matrix ctrl_gf[4];            ///< [2*D, gate_rank] BF16 ([gain; forget])

    // MoE router
    Bf16Matrix router_gate;           ///< [n_routed_experts, D] BF16
    float* router_bias = nullptr;     ///< [n_routed_experts] FP32
};

class InklingSession;
struct DsparkWeights;
class InklingVisionEncoder;

class InklingModel final : public model::LoadedModel {
public:
    InklingModel();
    ~InklingModel() override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return max_ctx_; }

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const Inkling2Meta& meta() const { return meta_; }
    const std::vector<LayerWeights>& layers() const { return layers_; }
    const uint16_t* embed_tokens_dev() const { return embed_dev_; }
    const float* embed_norm() const { return embed_norm_; }
    const float* output_norm() const { return output_norm_; }
    const float* output_res_query() const { return output_res_query_; }
    const Bf16Matrix& lm_head() const { return lm_head_; }

    /// 0 = BF16, 1 = FP8 E4M3, 2 = NVFP4 (E2M1 codes + E4M3 scale per 16 values).
    int kv_format() const { return kv_format_; }
    const char* kv_name() const { return kv_format_ == 2 ? "nvfp4" : kv_format_ == 1 ? "fp8" : "bf16"; }
    uint64_t kv_row_bytes(int64_t kv_dim) const {
        if (kv_format_ == 2) return static_cast<uint64_t>(kv_dim / 16) * 9ull;
        return static_cast<uint64_t>(kv_dim) * (kv_format_ == 1 ? 1ull : 2ull);
    }
    int64_t max_ctx() const { return max_ctx_; }
    int device_id() const { return device_id_; }
    int pool_workers() const { return pool_workers_; }
    kernels::cpu::PoolAffinity pool_affinity() const { return pool_affinity_; }
    bool dspark_enabled() const { return dspark_ != nullptr && spec_window_ >= 2; }
    int spec_window() const { return spec_window_; }
    const DsparkWeights& dspark() const { return *dspark_; }
    bool vision_enabled() const { return vision_ != nullptr; }
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid);
    void images_done();

    const uint8_t* nvfp4_host_arena() const { return nvfp4_host_arena_; }
    uint64_t nvfp4_blob_bytes() const { return nvfp4_blob_bytes_; }
    uint64_t nvfp4_layer_bytes() const { return nvfp4_layer_bytes_; }
    const uint8_t* mxfp8_host_arena() const { return mxfp8_host_arena_; }
    uint64_t mxfp8_blob_bytes() const { return mxfp8_blob_bytes_; }
    uint64_t mxfp8_layer_bytes() const { return mxfp8_layer_bytes_; }

    const kernels::NativeExpertLayout& gpu_nvfp4_layout() const { return gpu_nvfp4_layout_; }
    const kernels::cpu::NativeFmt& cpu_nvfp4_fmt() const { return cpu_nvfp4_fmt_; }
    const kernels::cpu::NativeFmt& cpu_mxfp8_fmt() const { return cpu_mxfp8_fmt_; }

    core::ElasticExpertCache& nvfp4_cache() { return nvfp4_cache_; }
    const core::ElasticExpertCache& nvfp4_cache() const { return nvfp4_cache_; }
    core::ElasticExpertCache& mxfp8_cache() { return mxfp8_cache_; }
    const core::ElasticExpertCache& mxfp8_cache() const { return mxfp8_cache_; }
    bool all_experts_resident() const {
        return (!meta_.n_nvfp4_layers || nvfp4_cache_.all_resident()) &&
               (!meta_.n_mxfp8_layers || mxfp8_cache_.all_resident());
    }

    uint64_t weight_bytes() const { return weight_bytes_; }
    uint64_t expert_vram_bytes() const { return nvfp4_vram_.backed() + mxfp8_vram_.backed(); }
    uint64_t host_arena_bytes() const;
    uint64_t vram_reserve() const { return vram_reserve_; }

    model::BatchShared& batch_shared() { return batch_shared_; }
    std::mutex& cache_mu() { return cache_mu_; }

    void sync_expert_tables(void* stream);
    bool lend_vram_for_kv(uint64_t need_bytes, bool allow_below_min = false);
    void regrow_expert_caches();
    model::Result set_low_memory(bool low, int64_t& expert_slots);
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots);
    void register_session(InklingSession* s);
    void unregister_session(InklingSession* s);
    void drain_all_sessions();
    void invalidate_graphs();

    // Shared DMA stream + events for async expert cache promotion
    void* dma_stream() const { return dma_stream_; }
    void wait_dma_host();
    void wait_compute_read();

private:
    model::ModelDesc desc_;
    Inkling2Meta meta_;
    std::shared_ptr<DirectSource> source_;

    int device_id_ = 0;
    int64_t max_ctx_ = 1048576;
    int kv_format_ = 0;
    int pool_workers_ = 0;
    kernels::cpu::PoolAffinity pool_affinity_ = kernels::cpu::PoolAffinity::Auto;
    int diag_tier_vram_ = -1;
    uint64_t vram_reserve_ = 512ull << 20;
    uint64_t expert_cache_min_bytes_ = 512ull << 20;
    bool asleep_ = false;

    // Resident GPU dense weights
    void* dev_weights_ = nullptr;
    uint64_t weight_bytes_ = 0;
    uint16_t* embed_host_ = nullptr;   ///< pinned, device-mapped host RAM
    uint16_t* embed_dev_ = nullptr;
    uint64_t embed_bytes_ = 0;
    float* embed_norm_ = nullptr;
    float* output_norm_ = nullptr;
    float* output_res_query_ = nullptr;
    Bf16Matrix lm_head_;
    std::vector<LayerWeights> layers_;

    // Host expert arenas (owned by source_)
    const uint8_t* nvfp4_host_arena_ = nullptr;
    uint64_t nvfp4_blob_bytes_ = 0;
    uint64_t nvfp4_layer_bytes_ = 0;
    const uint8_t* mxfp8_host_arena_ = nullptr;
    uint64_t mxfp8_blob_bytes_ = 0;
    uint64_t mxfp8_layer_bytes_ = 0;

    // Expert kernel layouts
    kernels::NativeExpertLayout gpu_nvfp4_layout_;
    kernels::cpu::NativeFmt cpu_nvfp4_fmt_;
    kernels::cpu::NativeFmt cpu_mxfp8_fmt_;

    // Elastic VMM expert caches (32 MiB chunked extents)
    core::ElasticArray nvfp4_vram_;
    core::ElasticExpertCache nvfp4_cache_;
    core::ElasticArray mxfp8_vram_;
    core::ElasticExpertCache mxfp8_cache_;

    void* dma_stream_ = nullptr;
    std::string expert_profile_save_;
    std::unique_ptr<DsparkWeights> dspark_;
    std::unique_ptr<InklingVisionEncoder> vision_;
    int spec_window_ = 1;
    model::BatchShared batch_shared_;
    std::mutex cache_mu_;
    std::mutex sessions_mu_;
    std::vector<InklingSession*> sessions_;
};

}  // namespace moengine::models::inkling2
