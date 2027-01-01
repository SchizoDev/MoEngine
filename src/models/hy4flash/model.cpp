// src/models/hy4flash/model.cpp - Hy4.1-flash BF16 VRAM backbone loader, elastic NVFP4 ExpertVramCache, and SSD Engram setup.
#include "models/hy4flash/model.hpp"

#include "moengine/core/diag.hpp"
#include "moengine/core/expert_cache.hpp"
#include "moengine/log.hpp"
#include "moengine/platform/file.hpp"
#include "moengine/ngram/ple_reader.hpp"
#include "moengine/safetensors/quant_pack.hpp"
#include "moengine/vision/encoder_cpu.hpp"
#include "moengine/vision/encoder_cuda.hpp"
#include "moengine/vision/mmproj.hpp"
#include "moengine/vision/preprocess.hpp"
#include "moengine/models/hy4flash/vision.hpp"
#include "models/hy4flash/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace moengine::models::hy4flash {
namespace {

namespace st = moengine::safetensors;

constexpr uint64_t kAlign = 256;
constexpr uint64_t kExpertExtentStep = core::kElasticExpertExtentStep;

// Per-layer share of the main card's expert copies: early layers route more widely and miss more often than the
// quiet layers. Ported from upstream Basalt (src/models/hy4flash/model.cpp kLayerSlotWeights, MIT, derived from
// plain decode routing traces of prose and code prompts).
constexpr float kLayerSlotWeights[41] = {1.380f, 1.420f, 1.410f, 1.310f, 1.195f, 1.155f, 1.080f, 1.195f, 1.065f, 1.195f, 1.295f,
                                         1.025f, 1.165f, 1.240f, 1.065f, 0.725f, 0.940f, 0.785f, 1.040f, 0.925f, 1.265f, 1.010f,
                                         0.910f, 0.800f, 0.995f, 0.925f, 0.840f, 0.725f, 0.770f, 0.925f, 0.870f, 0.725f, 0.725f,
                                         0.725f, 0.870f, 0.785f, 1.010f, 0.825f, 0.925f, 0.810f, 0.940f};

inline uint64_t align_up(uint64_t v, uint64_t a = kAlign) {
    return (v + a - 1) & ~(a - 1);
}

struct DeviceArenaBuilder {
    struct Copy {
        std::string tensor_name;
        uint64_t dst_off = 0;
        uint64_t expected_elems = 0;
        bool want_f32 = false;  // false = BF16 (2 B/elem), true = FP32 (4 B/elem)
    };
    uint64_t cursor = 0;
    std::vector<Copy> copies;

    uint64_t reserve_bf16(const std::string& name, int64_t elems) {
        cursor = align_up(cursor);
        const uint64_t off = cursor;
        copies.push_back({name, off, static_cast<uint64_t>(elems), false});
        cursor += static_cast<uint64_t>(elems) * 2ull;
        return off;
    }

    uint64_t reserve_f32(const std::string& name, int64_t elems) {
        cursor = align_up(cursor);
        const uint64_t off = cursor;
        copies.push_back({name, off, static_cast<uint64_t>(elems), true});
        cursor += static_cast<uint64_t>(elems) * 4ull;
        return off;
    }

    // Reserve a contiguous stacked BF16 buffer of `count` tensors (e.g. lookup_per_head_norms[0..15] or key_projs[0..3]+value_proj).
    uint64_t reserve_stacked_bf16(const std::vector<std::string>& names, int64_t elems_each) {
        cursor = align_up(cursor);
        const uint64_t base_off = cursor;
        for (const auto& n : names) {
            copies.push_back({n, cursor, static_cast<uint64_t>(elems_each), false});
            cursor += static_cast<uint64_t>(elems_each) * 2ull;
        }
        return base_off;
    }

    bool materialize(const st::ShardIndex& index, void*& out_dev, uint64_t& out_bytes, std::string& err) {
        out_bytes = align_up(cursor);
        cudaError_t ce = cudaMalloc(&out_dev, out_bytes);
        if (ce != cudaSuccess) {
            err = std::string("hy4flash: cudaMalloc VRAM weights (") +
                  std::to_string(out_bytes / (1024 * 1024)) + " MiB) failed: " + cudaGetErrorString(ce);
            return false;
        }

        // Sort copies by (shard_idx, file_offset) for fast sequential NVMe streaming.
        struct OrderedCopy {
            size_t idx = 0;
            int shard = 0;
            uint64_t foff = 0;
            std::string path;
            const st::TensorEntry* te = nullptr;
        };
        std::vector<OrderedCopy> order;
        order.reserve(copies.size());
        for (size_t i = 0; i < copies.size(); ++i) {
            std::string sp;
            const st::TensorEntry* te = index.find(copies[i].tensor_name, &sp);
            if (!te) {
                cudaFree(out_dev);
                out_dev = nullptr;
                err = "hy4flash: missing required tensor '" + copies[i].tensor_name + "'";
                return false;
            }
            if (static_cast<uint64_t>(te->numel()) != copies[i].expected_elems) {
                cudaFree(out_dev);
                out_dev = nullptr;
                err = "hy4flash: tensor '" + copies[i].tensor_name + "' element count mismatch (got " +
                      std::to_string(te->numel()) + ", expected " + std::to_string(copies[i].expected_elems) + ")";
                return false;
            }
            int shard = 0;
            if (auto it = index.tensor_to_shard.find(copies[i].tensor_name); it != index.tensor_to_shard.end()) {
                shard = static_cast<int>(it->second);
            }
            order.push_back({i, shard, te->file_offset, std::move(sp), te});
        }
        std::sort(order.begin(), order.end(), [](const OrderedCopy& a, const OrderedCopy& b) {
            if (a.shard != b.shard) return a.shard < b.shard;
            return a.foff < b.foff;
        });

        std::vector<uint8_t> raw;
        std::vector<uint8_t> conv;
        uint8_t* dev_base = static_cast<uint8_t*>(out_dev);
        for (const auto& oc : order) {
            const Copy& c = copies[oc.idx];
            const st::TensorEntry& te = *oc.te;
            const size_t nbytes = static_cast<size_t>(te.nbytes());
            raw.resize(nbytes);
            if (!st::stream_tensor_dontneed(oc.path, te.file_offset, nbytes, raw.data(), err)) {
                cudaFree(out_dev);
                out_dev = nullptr;
                return false;
            }
            const void* src_ptr = raw.data();
            size_t copy_bytes = nbytes;
            if (c.want_f32) {
                if (te.dtype == st::Dtype::F32) {
                    // exact copy
                } else if (te.dtype == st::Dtype::BF16) {
                    conv.resize(c.expected_elems * 4ull);
                    auto* dst_f = reinterpret_cast<float*>(conv.data());
                    const auto* src_h = reinterpret_cast<const uint16_t*>(raw.data());
                    for (uint64_t j = 0; j < c.expected_elems; ++j) dst_f[j] = st::bf16_to_f32(src_h[j]);
                    src_ptr = conv.data();
                    copy_bytes = conv.size();
                } else {
                    cudaFree(out_dev);
                    out_dev = nullptr;
                    err = "hy4flash: unexpected dtype " + std::string(st::dtype_name(te.dtype)) +
                          " for FP32 tensor '" + c.tensor_name + "'";
                    return false;
                }
            } else {
                if (te.dtype == st::Dtype::BF16) {
                    // exact copy (zero PTQ)
                } else if (te.dtype == st::Dtype::F32) {
                    // Only tiny 1D norms/biases if checkpoint stored FP32 (e.g. norm weights)
                    conv.resize(c.expected_elems * 2ull);
                    auto* dst_h = reinterpret_cast<uint16_t*>(conv.data());
                    const auto* src_f = reinterpret_cast<const float*>(raw.data());
                    for (uint64_t j = 0; j < c.expected_elems; ++j) dst_h[j] = st::f32_to_bf16(src_f[j]);
                    src_ptr = conv.data();
                    copy_bytes = conv.size();
                } else {
                    cudaFree(out_dev);
                    out_dev = nullptr;
                    err = "hy4flash: unexpected dtype " + std::string(st::dtype_name(te.dtype)) +
                          " for BF16 tensor '" + c.tensor_name + "'";
                    return false;
                }
            }
            ce = cudaMemcpy(dev_base + c.dst_off, src_ptr, copy_bytes, cudaMemcpyHostToDevice);  // sync-ok: one-time model load upload
            if (ce != cudaSuccess) {
                cudaFree(out_dev);
                out_dev = nullptr;
                err = std::string("hy4flash: H2D upload failed on '") + c.tensor_name + "': " + cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    }
};

}  // namespace

// ---- Hy4Model ----

Hy4Model::~Hy4Model() {
    if (!expert_profile_save_.empty() && meta_.n_moe_layers > 0 && meta_.n_routed_experts > 0 &&
        expert_cache_.max_slots() > 0) {
        std::vector<uint8_t> resident;
        std::vector<double> heat;
        if (expert_cache_.snapshot_learned_state(resident, heat) &&
            resident.size() == static_cast<size_t>(meta_.n_moe_layers) * static_cast<size_t>(meta_.n_routed_experts)) {
            const auto ranked =
                core::rank_learned_profile(meta_.n_moe_layers, meta_.n_routed_experts, resident, heat, {});
            std::string perr;
            if (core::write_expert_profile(expert_profile_save_, meta_.n_moe_layers, meta_.n_routed_experts, ranked,
                                           perr)) {
                moengine::log::info("moengine hy4flash", "expert profile saved to %s (%dx%d)",
                                    expert_profile_save_.c_str(), meta_.n_moe_layers, meta_.n_routed_experts);
            } else {
                moengine::log::warn("moengine hy4flash", "could not save expert profile to %s: %s",
                                    expert_profile_save_.c_str(), perr.c_str());
            }
        }
    }
    if (device_id_ >= 0) (void)cudaSetDevice(device_id_);
    if (vision_cuda_encoder_) {
        vision_cuda_encoder_->detach();
        delete vision_cuda_encoder_;
        vision_cuda_encoder_ = nullptr;
    }
    vision_cuda_ready_ = false;
    delete vision_encoder_;
    vision_encoder_ = nullptr;
    delete vision_mmproj_;
    vision_mmproj_ = nullptr;
    wait_dma_host();
    wait_compute_read();
    expert_cache_.set_drain_hook({});
    if (compute_done_ev_) {
        cudaEventDestroy(static_cast<cudaEvent_t>(compute_done_ev_));
        compute_done_ev_ = nullptr;
    }
    if (dma_done_ev_) {
        cudaEventDestroy(static_cast<cudaEvent_t>(dma_done_ev_));
        dma_done_ev_ = nullptr;
    }
    if (dma_stream_) {
        cudaStreamDestroy(static_cast<cudaStream_t>(dma_stream_));
        dma_stream_ = nullptr;
    }
    engram_tables_.close();
    expert_cache_.free_device_table();
    if (weight_dev_) {
        cudaFree(weight_dev_);
        weight_dev_ = nullptr;
    }
}

model::Result Hy4Model::plan(const model::LoadRequest& req, core::LoadPlan&,
                             std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (!req.source.data) {
        return {model::Status::Error, "hy4flash: requires a direct .safetensors checkpoint directory"};
    }
    const int dev = req.gpus.cards.empty() ? 0 : req.gpus.cards[0].device;
    if (cudaSetDevice(dev) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: cudaSetDevice failed"};
    }
    source_keep_ = req.source.data;
    direct_source_ = static_cast<DirectSource*>(source_keep_.get());
    if (!direct_source_ || !direct_source_->checkpoint) {
        return {model::Status::Error, "hy4flash: invalid DirectSource"};
    }
    const DirectCheckpoint& ckpt = *direct_source_->checkpoint;
    meta_ = ckpt.meta();

    desc_.arch = kArch;
    desc_.n_layers = meta_.num_hidden_layers;
    desc_.n_embd = meta_.hidden_size;
    desc_.n_vocab = meta_.vocab_size;
    desc_.n_expert = meta_.n_routed_experts;
    desc_.n_expert_used = meta_.num_experts_per_tok;
    desc_.n_ff_exp = meta_.moe_intermediate_size;
    desc_.n_expert_shared = meta_.n_shared_experts;
    desc_.context_length = meta_.max_position_embeddings;

    // Context sizing (default 32768 if omitted, clamped to max_position_embeddings).
    max_ctx_ = (req.max_context > 0) ? std::min<int64_t>(req.max_context, meta_.max_position_embeddings) : 32768;

    // Setup CPU NVFP4 expert format (type 40, latent=1536, ff=1536, swiglu_limit=10.0).
    std::string err;
    if (meta_.n_moe_layers > 0) {
        if (!moengine::kernels::cpu::native_fmt(40, 40, meta_.routed_expert_hidden_size, meta_.moe_intermediate_size,
                                                cpu_expert_fmt_, err, meta_.swiglu_limit)) {
            return {model::Status::Error, "hy4flash: CPU NVFP4 format init failed: " + err};
        }
        if (direct_source_->arena && direct_source_->arena->valid()) {
            host_expert_arena_ = direct_source_->arena->data();
        }
        host_expert_blob_bytes_ = direct_expert_blob_bytes(meta_);
        host_expert_layer_bytes_ = direct_expert_layer_bytes(meta_);
    }

    pool_affinity_ = req.pool_affinity_given ? req.pool_affinity : moengine::kernels::cpu::PoolAffinity::Auto;
    pool_workers_ = moengine::kernels::cpu::start_pool_workers(
        req.pool_workers, req.pool_affinity_given, pool_affinity_);
    if (pool_workers_ < 1) pool_workers_ = 1;

    // Open 4 native BF16 SSD Engram PleReaders (zero SSD writes).
    ngram::PleOpenOptions ple_opts;
    ple_opts.ram = (req.ple_io == "ram");
    ple_opts.max_inflight = static_cast<uint32_t>(std::max(1, req.ple_inflight));
    ple_opts.cache_rows = static_cast<uint64_t>(std::max<int64_t>(0, req.ple_row_cache));
    ple_opts.delay_us = req.ple_delay_us;
    if (!meta_.engram_layers.empty()) {
        if (!engram_tables_.open(ckpt, ple_opts, err)) {
            return {model::Status::Error, "hy4flash: Engram open failed: " + err};
        }
    }

    // Reserve and upload all 1,886 non-expert BF16/FP32 weights into a single GPU allocation.
    DeviceArenaBuilder ab;
    const int H_hid = meta_.hidden_size;
    const int V = meta_.vocab_size;

    const uint64_t off_embed = ab.reserve_bf16("model.embed_tokens.weight", static_cast<int64_t>(V) * H_hid);
    const uint64_t off_lm_head = ab.reserve_bf16("lm_head.weight", static_cast<int64_t>(V) * H_hid);
    const uint64_t off_final_norm = ab.reserve_bf16("model.norm.weight", H_hid);
    const uint64_t off_hc_head_fn = ab.reserve_f32("model.hc_head.hc_head_fn", static_cast<int64_t>(kHcMult) * kHcMult * H_hid);
    const uint64_t off_hc_head_base = ab.reserve_f32("model.hc_head.hc_head_base", kHcMult);
    const uint64_t off_hc_head_scale = ab.reserve_f32("model.hc_head.hc_head_scale", 1);

    struct DflyLayerOffsets {
        uint64_t input_norm = 0, post_attn_norm = 0;
        uint64_t q_a_proj = 0, q_a_norm = 0, q_b_proj = 0;
        uint64_t kv_a_proj = 0, kv_a_norm = 0, kv_b_proj = 0;
        uint64_t linear_gate = 0, o_proj = 0, post_proj_norm = 0, sinks = 0;
        uint64_t gate = 0, up = 0, down = 0;
    };
    const bool want_dfly = meta_.dfly.present && req.spec >= 2;
    if (req.spec >= 2 && !meta_.dfly.present) {
        return {model::Status::Error, "hy4flash: --spec requires a checkpoint with bundled DFly draft weights"};
    }
    uint64_t df_enorm = 0, df_hnorm = 0, df_eh_proj = 0, df_gate = 0, df_gate1 = 0, df_gate2 = 0, df_final_norm = 0;
    std::vector<DflyLayerOffsets> df_loffs;
    uint64_t df_lc_hnorm = 0, df_lc_enorm = 0, df_lc_gate = 0, df_lc_up = 0, df_lc_down = 0, df_lc_out = 0, df_lc_scale = 0;
    uint64_t df_conf_w = 0, df_conf_b = 0;
    uint64_t dfly_start_cursor = 0;

    struct LayerOffsets {
        uint64_t hc_attn_fn = 0, hc_attn_base = 0, hc_attn_scale = 0;
        uint64_t hc_mlp_fn = 0, hc_mlp_base = 0, hc_mlp_scale = 0;
        uint64_t input_norm = 0, post_attn_norm = 0;
        uint64_t q_a_proj = 0, q_a_norm = 0, q_b_proj = 0;
        uint64_t kv_a_proj = 0, kv_a_norm = 0, kv_b_proj = 0;
        uint64_t linear_gate = 0, o_proj = 0, post_proj_norm = 0, sinks = 0;
        uint64_t idx_q = 0, idx_hw = 0, idx_tk = 0, idx_tkn = 0;
        uint64_t idx_kv = 0, idx_kg = 0, idx_kn = 0, idx_ape = 0;
        uint64_t d_gate = 0, d_up = 0, d_down = 0, d_post_norm = 0;
        uint64_t m_gate = 0, m_bias = 0, m_ldown = 0, m_lup = 0;
        uint64_t m_sgate = 0, m_sup = 0, m_sdown = 0, m_comb_norm = 0;
        uint64_t eg_lnorms = 0, eg_kvw = 0, eg_kvb = 0, eg_nk = 0, eg_nq = 0, eg_pg = 0, eg_hcs = 0;
    };
    std::vector<LayerOffsets> loffs(static_cast<size_t>(meta_.num_hidden_layers));

    for (int l = 0; l < meta_.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        LayerOffsets& o = loffs[static_cast<size_t>(l)];
        const bool is_swa = meta_.is_swa[static_cast<size_t>(l)] != 0;
        const bool is_moe = meta_.is_moe[static_cast<size_t>(l)] != 0;
        const int nh = meta_.heads_for(l);

        o.hc_attn_fn = ab.reserve_f32(p + "hc_attn_layer.hc_pre.hc_fn", static_cast<int64_t>(2 * kHcMult) * kHcMult * H_hid);
        o.hc_attn_base = ab.reserve_f32(p + "hc_attn_layer.hc_pre.hc_base", 2 * kHcMult);
        o.hc_attn_scale = ab.reserve_f32(p + "hc_attn_layer.hc_pre.hc_scale", 2);
        o.hc_mlp_fn = ab.reserve_f32(p + "hc_mlp_layer.hc_pre.hc_fn", static_cast<int64_t>(2 * kHcMult) * kHcMult * H_hid);
        o.hc_mlp_base = ab.reserve_f32(p + "hc_mlp_layer.hc_pre.hc_base", 2 * kHcMult);
        o.hc_mlp_scale = ab.reserve_f32(p + "hc_mlp_layer.hc_pre.hc_scale", 2);
        o.input_norm = ab.reserve_bf16(p + "input_layernorm.weight", H_hid);
        o.post_attn_norm = ab.reserve_bf16(p + "post_attention_layernorm.weight", H_hid);

        const std::string ap = p + "self_attn.";
        o.q_a_proj = ab.reserve_bf16(ap + "q_a_proj.weight", static_cast<int64_t>(meta_.q_lora_rank) * H_hid);
        o.q_a_norm = ab.reserve_bf16(ap + "q_a_layernorm.weight", meta_.q_lora_rank);
        o.q_b_proj = ab.reserve_bf16(ap + "q_b_proj.weight", static_cast<int64_t>(nh) * meta_.qk_head_dim() * meta_.q_lora_rank);
        o.kv_a_proj = ab.reserve_bf16(ap + "kv_a_proj_with_mqa.weight", static_cast<int64_t>(meta_.kv_latent_dim()) * H_hid);
        o.kv_a_norm = ab.reserve_bf16(ap + "kv_a_layernorm.weight", meta_.kv_lora_rank);
        o.kv_b_proj = ab.reserve_bf16(ap + "kv_b_proj.weight",
                                      static_cast<int64_t>(nh) * (meta_.qk_nope_head_dim + meta_.v_head_dim) * meta_.kv_lora_rank);
        o.linear_gate = ab.reserve_bf16(ap + "linear_gate.weight", static_cast<int64_t>(nh) * meta_.v_head_dim * H_hid);
        o.o_proj = ab.reserve_bf16(ap + "o_proj.weight", static_cast<int64_t>(H_hid) * nh * meta_.v_head_dim);
        if (meta_.sandwich_norm && (is_swa || !meta_.dsa_skip_attn_post_norm)) {
            o.post_proj_norm = ab.reserve_bf16(ap + "post_proj_norm.weight", H_hid);
        }
        o.sinks = ab.reserve_f32(ap + "learnable_sink_param", nh);

        if (!is_swa && meta_.use_compressed_indexer) {
            const std::string ip = ap + "compressed_indexer.";
            const int idim = meta_.index_head_dim;
            o.idx_q = ab.reserve_bf16(ip + "query_projection.weight", static_cast<int64_t>(meta_.index_n_heads) * idim * meta_.q_lora_rank);
            o.idx_hw = ab.reserve_bf16(ip + "head_weight_projection.weight", static_cast<int64_t>(meta_.index_n_heads) * H_hid);
            o.idx_tk = ab.reserve_bf16(ip + "token_key_projection.weight", static_cast<int64_t>(idim) * H_hid);
            o.idx_tkn = ab.reserve_bf16(ip + "token_key_norm.weight", idim);
            o.idx_kv = ab.reserve_f32(ip + "key_value_projection.weight", static_cast<int64_t>(idim) * idim);
            o.idx_kg = ab.reserve_f32(ip + "key_gate_projection.weight", static_cast<int64_t>(idim) * idim);
            o.idx_kn = ab.reserve_f32(ip + "key_norm.weight", idim);
            o.idx_ape = ab.reserve_f32(ip + "intra_group_ape", static_cast<int64_t>(meta_.compressed_indexer_compress_ratio) * idim);
        }

        const std::string mp = p + "mlp.";
        if (!is_moe) {
            o.d_gate = ab.reserve_bf16(mp + "gate_proj.weight", static_cast<int64_t>(meta_.intermediate_size) * H_hid);
            o.d_up = ab.reserve_bf16(mp + "up_proj.weight", static_cast<int64_t>(meta_.intermediate_size) * H_hid);
            o.d_down = ab.reserve_bf16(mp + "down_proj.weight", static_cast<int64_t>(H_hid) * meta_.intermediate_size);
            if (meta_.sandwich_norm) o.d_post_norm = ab.reserve_bf16(mp + "post_fc2_norm.weight", H_hid);
        } else {
            o.m_gate = ab.reserve_bf16(mp + "gate.weight", static_cast<int64_t>(meta_.n_routed_experts) * H_hid);
            o.m_bias = ab.reserve_f32(mp + "gate.e_score_correction_bias", meta_.n_routed_experts);
            o.m_ldown = ab.reserve_bf16(mp + "routed_expert_down_proj.weight",
                                        static_cast<int64_t>(meta_.routed_expert_hidden_size) * H_hid);
            o.m_lup = ab.reserve_bf16(mp + "routed_expert_up_proj.weight",
                                      static_cast<int64_t>(H_hid) * meta_.routed_expert_hidden_size);
            const int sff = meta_.moe_intermediate_size * meta_.n_shared_experts;
            o.m_sgate = ab.reserve_bf16(mp + "shared_experts.gate_proj.weight", static_cast<int64_t>(sff) * H_hid);
            o.m_sup = ab.reserve_bf16(mp + "shared_experts.up_proj.weight", static_cast<int64_t>(sff) * H_hid);
            o.m_sdown = ab.reserve_bf16(mp + "shared_experts.down_proj.weight", static_cast<int64_t>(H_hid) * sff);
            if (meta_.sandwich_norm) o.m_comb_norm = ab.reserve_bf16(mp + "combine_output_norm.weight", H_hid);
        }

        if (meta_.layer_to_engram_idx[static_cast<size_t>(l)] >= 0) {
            const std::string ep = p + "engram_layer.";
            std::vector<std::string> lnorms, kvw, kvb, nk, nq, hcs;
            const int n_eg_heads = (meta_.engram_max_ngram_size - 1) * meta_.engram_n_head_per_ngram;
            for (int h = 0; h < n_eg_heads; ++h) {
                lnorms.push_back(ep + "lookup_per_head_norms." + std::to_string(h) + ".weight");
            }
            for (int c = 0; c < kHcMult; ++c) {
                kvw.push_back(ep + "key_projs." + std::to_string(c) + ".weight");
                kvb.push_back(ep + "key_projs." + std::to_string(c) + ".bias");
                nk.push_back(ep + "norm_key." + std::to_string(c) + ".weight");
                nq.push_back(ep + "norm_query." + std::to_string(c) + ".weight");
                hcs.push_back(ep + "unified_per_hc_scales." + std::to_string(c));
            }
            kvw.push_back(ep + "value_proj.weight");
            kvb.push_back(ep + "value_proj.bias");
            o.eg_lnorms = ab.reserve_stacked_bf16(lnorms, meta_.engram_head_dim);
            o.eg_kvw = ab.reserve_stacked_bf16(kvw, static_cast<int64_t>(H_hid) * meta_.engram_embed_dim());
            o.eg_kvb = ab.reserve_stacked_bf16(kvb, H_hid);
            o.eg_nk = ab.reserve_stacked_bf16(nk, H_hid);
            o.eg_nq = ab.reserve_stacked_bf16(nq, H_hid);
            o.eg_pg = ab.reserve_bf16(ep + "unified_pre_gamma", H_hid);
            o.eg_hcs = ab.reserve_stacked_bf16(hcs, H_hid);
        }
    }

    if (want_dfly) {
        const Hy4DflyConfig& dc = meta_.dfly;
        const std::string dp = "model.dfly_layers.";
        const int nh_d = meta_.num_attention_heads;
        dfly_start_cursor = ab.cursor;
        df_enorm = ab.reserve_bf16(dp + "mtp_fusion.enorm.weight", H_hid);
        df_hnorm = ab.reserve_bf16(dp + "mtp_fusion.hnorm.weight", H_hid);
        df_eh_proj = ab.reserve_bf16(dp + "mtp_fusion.eh_proj.weight", 2ll * H_hid * H_hid);
        df_gate = ab.reserve_bf16(dp + "mtp_fusion.gate", H_hid);
        df_gate1 = ab.reserve_bf16(dp + "mtp_fusion.gate1", H_hid);
        df_gate2 = ab.reserve_bf16(dp + "mtp_fusion.gate2", H_hid);
        df_loffs.resize(static_cast<size_t>(dc.num_hidden_layers));
        for (int i = 0; i < dc.num_hidden_layers; ++i) {
            const std::string lp = dp + std::to_string(i) + ".";
            DflyLayerOffsets& o = df_loffs[static_cast<size_t>(i)];
            o.input_norm = ab.reserve_bf16(lp + "input_layernorm.weight", H_hid);
            o.post_attn_norm = ab.reserve_bf16(lp + "post_attention_layernorm.weight", H_hid);
            const std::string ap = lp + "self_attn.";
            o.q_a_proj = ab.reserve_bf16(ap + "q_a_proj.weight", static_cast<int64_t>(meta_.q_lora_rank) * H_hid);
            o.q_a_norm = ab.reserve_bf16(ap + "q_a_layernorm.weight", meta_.q_lora_rank);
            o.q_b_proj = ab.reserve_bf16(ap + "q_b_proj.weight",
                                         static_cast<int64_t>(nh_d) * meta_.qk_head_dim() * meta_.q_lora_rank);
            o.kv_a_proj = ab.reserve_bf16(ap + "kv_a_proj_with_mqa.weight",
                                          static_cast<int64_t>(meta_.kv_latent_dim()) * H_hid);
            o.kv_a_norm = ab.reserve_bf16(ap + "kv_a_layernorm.weight", meta_.kv_lora_rank);
            o.kv_b_proj = ab.reserve_bf16(ap + "kv_b_proj.weight",
                                          static_cast<int64_t>(nh_d) * (meta_.qk_nope_head_dim + meta_.v_head_dim) *
                                              meta_.kv_lora_rank);
            o.linear_gate = ab.reserve_bf16(ap + "linear_gate.weight",
                                            static_cast<int64_t>(nh_d) * meta_.v_head_dim * H_hid);
            o.o_proj = ab.reserve_bf16(ap + "o_proj.weight", static_cast<int64_t>(H_hid) * nh_d * meta_.v_head_dim);
            o.post_proj_norm = ab.reserve_bf16(ap + "post_proj_norm.weight", H_hid);
            o.sinks = ab.reserve_f32(ap + "learnable_sink_param", nh_d);
            const std::string mp = lp + "mlp.";
            o.gate = ab.reserve_bf16(mp + "gate_proj.weight", static_cast<int64_t>(dc.intermediate_size) * H_hid);
            o.up = ab.reserve_bf16(mp + "up_proj.weight", static_cast<int64_t>(dc.intermediate_size) * H_hid);
            o.down = ab.reserve_bf16(mp + "down_proj.weight", static_cast<int64_t>(H_hid) * dc.intermediate_size);
        }
        df_final_norm = ab.reserve_bf16(dp + "final_norm.weight", H_hid);
        if (dc.enable_logit_correction) {
            const std::string lp = dp + "logit_correction.";
            const int R = dc.logit_correction_rank, I = dc.logit_correction_intermediate_size;
            df_lc_hnorm = ab.reserve_bf16(lp + "hidden_norm.weight", H_hid);
            df_lc_enorm = ab.reserve_bf16(lp + "embed_norm.weight", H_hid);
            df_lc_gate = ab.reserve_bf16(lp + "gate_proj.weight", 2ll * I * H_hid);
            df_lc_up = ab.reserve_bf16(lp + "up_proj.weight", 2ll * I * H_hid);
            df_lc_down = ab.reserve_bf16(lp + "down_proj.weight", static_cast<int64_t>(R) * I);
            df_lc_out = ab.reserve_bf16(lp + "out_proj.weight", static_cast<int64_t>(V) * R);
            df_lc_scale = ab.reserve_f32(lp + "slot_scale", dc.logit_correction_num_slots);
        }
        if (dc.enable_confidence_head) {
            const int cin = H_hid + (dc.confidence_head_with_lc ? dc.logit_correction_rank : 0);
            df_conf_w = ab.reserve_f32(dp + "confidence_head.proj.weight", cin);
            df_conf_b = ab.reserve_f32(dp + "confidence_head.proj.bias", 1);
        }
    }

    if (!ab.materialize(ckpt.index(), weight_dev_, weight_bytes_, err)) {
        return {model::Status::Error, err};
    }

    auto* base = static_cast<uint8_t*>(weight_dev_);
    auto ptr_bf16 = [&](uint64_t off) { return reinterpret_cast<uint16_t*>(base + off); };
    auto ptr_f32 = [&](uint64_t off) { return reinterpret_cast<float*>(base + off); };

    embed_tokens_ = ptr_bf16(off_embed);
    lm_head_ = {ptr_bf16(off_lm_head), V, H_hid};
    final_norm_ = ptr_bf16(off_final_norm);
    hc_head_ = {ptr_f32(off_hc_head_fn), ptr_f32(off_hc_head_scale), ptr_f32(off_hc_head_base)};

    layers_.resize(static_cast<size_t>(meta_.num_hidden_layers));
    for (int l = 0; l < meta_.num_hidden_layers; ++l) {
        const LayerOffsets& o = loffs[static_cast<size_t>(l)];
        LayerWeights& lw = layers_[static_cast<size_t>(l)];
        lw.layer_idx = l;
        lw.is_swa = meta_.is_swa[static_cast<size_t>(l)] != 0;
        lw.is_moe = meta_.is_moe[static_cast<size_t>(l)] != 0;
        lw.sparse_idx = meta_.layer_to_sparse_idx[static_cast<size_t>(l)];
        lw.swa_idx = meta_.layer_to_swa_idx[static_cast<size_t>(l)];
        lw.moe_idx = meta_.layer_to_moe_idx[static_cast<size_t>(l)];
        lw.engram_idx = meta_.layer_to_engram_idx[static_cast<size_t>(l)];
        const int nh = meta_.heads_for(l);

        lw.hc_attn = {ptr_f32(o.hc_attn_fn), ptr_f32(o.hc_attn_scale), ptr_f32(o.hc_attn_base)};
        lw.hc_mlp = {ptr_f32(o.hc_mlp_fn), ptr_f32(o.hc_mlp_scale), ptr_f32(o.hc_mlp_base)};
        lw.input_norm = ptr_bf16(o.input_norm);
        lw.post_attn_norm = ptr_bf16(o.post_attn_norm);

        lw.attn.q_a_proj = {ptr_bf16(o.q_a_proj), meta_.q_lora_rank, H_hid};
        lw.attn.q_a_norm = ptr_bf16(o.q_a_norm);
        lw.attn.q_b_proj = {ptr_bf16(o.q_b_proj), nh * meta_.qk_head_dim(), meta_.q_lora_rank};
        lw.attn.kv_a_proj = {ptr_bf16(o.kv_a_proj), meta_.kv_latent_dim(), H_hid};
        lw.attn.kv_a_norm = ptr_bf16(o.kv_a_norm);
        lw.attn.kv_b_proj = {ptr_bf16(o.kv_b_proj), nh * (meta_.qk_nope_head_dim + meta_.v_head_dim), meta_.kv_lora_rank};
        lw.attn.linear_gate = {ptr_bf16(o.linear_gate), nh * meta_.v_head_dim, H_hid};
        lw.attn.o_proj = {ptr_bf16(o.o_proj), H_hid, nh * meta_.v_head_dim};
        lw.attn.post_proj_norm = o.post_proj_norm ? ptr_bf16(o.post_proj_norm) : nullptr;
        lw.attn.sinks = ptr_f32(o.sinks);

        if (!lw.is_swa && meta_.use_compressed_indexer) {
            lw.attn.has_indexer = true;
            lw.attn.indexer.query_proj = {ptr_bf16(o.idx_q), meta_.index_n_heads * meta_.index_head_dim, meta_.q_lora_rank};
            lw.attn.indexer.head_weight_proj = {ptr_bf16(o.idx_hw), meta_.index_n_heads, H_hid};
            lw.attn.indexer.token_key_proj = {ptr_bf16(o.idx_tk), meta_.index_head_dim, H_hid};
            lw.attn.indexer.token_key_norm = ptr_bf16(o.idx_tkn);
            lw.attn.indexer.key_val_proj = ptr_f32(o.idx_kv);
            lw.attn.indexer.key_gate_proj = ptr_f32(o.idx_kg);
            lw.attn.indexer.key_norm = ptr_f32(o.idx_kn);
            lw.attn.indexer.intra_group_ape = ptr_f32(o.idx_ape);
        }

        if (!lw.is_moe) {
            lw.dense.gate_proj = {ptr_bf16(o.d_gate), meta_.intermediate_size, H_hid};
            lw.dense.up_proj = {ptr_bf16(o.d_up), meta_.intermediate_size, H_hid};
            lw.dense.down_proj = {ptr_bf16(o.d_down), H_hid, meta_.intermediate_size};
            lw.dense.post_fc2_norm = o.d_post_norm ? ptr_bf16(o.d_post_norm) : nullptr;
        } else {
            lw.moe.router_gate = {ptr_bf16(o.m_gate), meta_.n_routed_experts, H_hid};
            lw.moe.router_bias = ptr_f32(o.m_bias);
            lw.moe.latent_down = {ptr_bf16(o.m_ldown), meta_.routed_expert_hidden_size, H_hid};
            lw.moe.latent_up = {ptr_bf16(o.m_lup), H_hid, meta_.routed_expert_hidden_size};
            const int sff = meta_.moe_intermediate_size * meta_.n_shared_experts;
            lw.moe.shared_gate = {ptr_bf16(o.m_sgate), sff, H_hid};
            lw.moe.shared_up = {ptr_bf16(o.m_sup), sff, H_hid};
            lw.moe.shared_down = {ptr_bf16(o.m_sdown), H_hid, sff};
            lw.moe.combine_out_norm = o.m_comb_norm ? ptr_bf16(o.m_comb_norm) : nullptr;
        }

        if (lw.engram_idx >= 0) {
            lw.engram.lookup_norms = ptr_bf16(o.eg_lnorms);
            lw.engram.kv_proj_w = {ptr_bf16(o.eg_kvw), (kHcMult + 1) * H_hid, meta_.engram_embed_dim()};
            lw.engram.kv_proj_b = ptr_bf16(o.eg_kvb);
            lw.engram.norm_key = ptr_bf16(o.eg_nk);
            lw.engram.norm_query = ptr_bf16(o.eg_nq);
            lw.engram.unified_pre_gamma = ptr_bf16(o.eg_pg);
            lw.engram.unified_per_hc_scales = ptr_bf16(o.eg_hcs);
        }
    }

    spec_window_ = 1;
    if (want_dfly) {
        const Hy4DflyConfig& dc = meta_.dfly;
        DflyWeights& d = dfly_;
        d.loaded = true;
        d.block_size = dc.block_size;
        d.num_drafts = dc.block_size - 1;
        d.draft_index_topk = dc.draft_index_topk;
        d.intermediate_size = dc.intermediate_size;
        d.mask_token_id = dc.mask_token_id;
        d.rms_norm_eps = dc.rms_norm_eps;
        d.sample_from_anchor = dc.sample_from_anchor;
        d.use_fuse012 = dc.use_mtp_fuse012;
        d.enable_lm_head_fp32 = dc.enable_lm_head_fp32;
        d.enorm = ptr_bf16(df_enorm);
        d.hnorm = ptr_bf16(df_hnorm);
        d.eh_proj = {ptr_bf16(df_eh_proj), H_hid, 2 * H_hid};
        d.gate = ptr_bf16(df_gate);
        d.gate1 = ptr_bf16(df_gate1);
        d.gate2 = ptr_bf16(df_gate2);
        const int nh_d = meta_.num_attention_heads;
        d.layers.resize(static_cast<size_t>(dc.num_hidden_layers));
        for (int i = 0; i < dc.num_hidden_layers; ++i) {
            const DflyLayerOffsets& o = df_loffs[static_cast<size_t>(i)];
            DflyLayerWeights& dl = d.layers[static_cast<size_t>(i)];
            dl.target_layer_idx = dc.target_kv_layers[static_cast<size_t>(i)];
            dl.target_sparse_idx = meta_.layer_to_sparse_idx[static_cast<size_t>(dl.target_layer_idx)];
            dl.input_norm = ptr_bf16(o.input_norm);
            dl.post_attn_norm = ptr_bf16(o.post_attn_norm);
            dl.attn.q_a_proj = {ptr_bf16(o.q_a_proj), meta_.q_lora_rank, H_hid};
            dl.attn.q_a_norm = ptr_bf16(o.q_a_norm);
            dl.attn.q_b_proj = {ptr_bf16(o.q_b_proj), nh_d * meta_.qk_head_dim(), meta_.q_lora_rank};
            dl.attn.kv_a_proj = {ptr_bf16(o.kv_a_proj), meta_.kv_latent_dim(), H_hid};
            dl.attn.kv_a_norm = ptr_bf16(o.kv_a_norm);
            dl.attn.kv_b_proj = {ptr_bf16(o.kv_b_proj), nh_d * (meta_.qk_nope_head_dim + meta_.v_head_dim),
                                 meta_.kv_lora_rank};
            dl.attn.linear_gate = {ptr_bf16(o.linear_gate), nh_d * meta_.v_head_dim, H_hid};
            dl.attn.o_proj = {ptr_bf16(o.o_proj), H_hid, nh_d * meta_.v_head_dim};
            dl.attn.post_proj_norm = ptr_bf16(o.post_proj_norm);
            dl.attn.sinks = ptr_f32(o.sinks);
            dl.attn.has_indexer = false;
            dl.mlp.gate_proj = {ptr_bf16(o.gate), dc.intermediate_size, H_hid};
            dl.mlp.up_proj = {ptr_bf16(o.up), dc.intermediate_size, H_hid};
            dl.mlp.down_proj = {ptr_bf16(o.down), H_hid, dc.intermediate_size};
            dl.mlp.post_fc2_norm = nullptr;
        }
        d.final_norm = ptr_bf16(df_final_norm);
        if (dc.enable_logit_correction) {
            d.has_logit_correction = true;
            d.lc_rank = dc.logit_correction_rank;
            d.lc_intermediate = dc.logit_correction_intermediate_size;
            d.lc_num_slots = dc.logit_correction_num_slots;
            d.lc_hidden_norm = ptr_bf16(df_lc_hnorm);
            d.lc_embed_norm = ptr_bf16(df_lc_enorm);
            d.lc_gate_proj = {ptr_bf16(df_lc_gate), dc.logit_correction_intermediate_size, 2 * H_hid};
            d.lc_up_proj = {ptr_bf16(df_lc_up), dc.logit_correction_intermediate_size, 2 * H_hid};
            d.lc_down_proj = {ptr_bf16(df_lc_down), dc.logit_correction_rank, dc.logit_correction_intermediate_size};
            d.lc_out_proj = {ptr_bf16(df_lc_out), V, dc.logit_correction_rank};
            d.lc_slot_scale = ptr_f32(df_lc_scale);
        }
        if (dc.enable_confidence_head) {
            d.has_confidence_head = true;
            d.confidence_with_lc = dc.confidence_head_with_lc;
            d.conf_weight = ptr_f32(df_conf_w);
            d.conf_bias = ptr_f32(df_conf_b);
        }
        d.target_index_layers = dc.target_index_layers;
        d.producer_layers.clear();
        for (int t : dc.target_index_layers) {
            if (std::find(d.producer_layers.begin(), d.producer_layers.end(), t) == d.producer_layers.end())
                d.producer_layers.push_back(t);
        }
        std::sort(d.producer_layers.begin(), d.producer_layers.end());
        d.layer_plane.clear();
        for (int t : dc.target_index_layers) {
            d.layer_plane.push_back(static_cast<int>(
                std::find(d.producer_layers.begin(), d.producer_layers.end(), t) - d.producer_layers.begin()));
        }
        dfly_bytes_ = align_up(ab.cursor) - dfly_start_cursor;
        spec_window_ = std::clamp(req.spec, 2, dc.block_size);
        moengine::log::info("moengine hy4flash",
                            "DFly2.1 draft loaded: %d BF16 tensors, %.2f GiB VRAM, block %d (anchor + %d drafts), "
                            "draft_index_topk=%d, %zu producer layers, spec window %d",
                            dc.num_hidden_layers * 16 + 19, static_cast<double>(dfly_bytes_) / double(1ull << 30),
                            dc.block_size, dc.block_size - 1, dc.draft_index_topk, d.producer_layers.size(),
                            spec_window_);
    }

    if (req.vision || req.vision_ssd) {
        if (!meta_.vision.present) {
            return {model::Status::Error,
                    "hy4flash: --vision requested but config.json carries no vision_config (drop --vision)"};
        }
        std::string verr;
        if (!build_vision_mmproj(meta_, ckpt.index(), vision_mmproj_bytes_, verr))
            return {model::Status::Error, verr};
        vision_mmproj_ = new vision::Mmproj();
        if (!vision_mmproj_->open(core::FileRange::of_memory(ckpt.dir() + "/vision-mmproj",
                                                              vision_mmproj_bytes_.data(),
                                                              vision_mmproj_bytes_.size()),
                                  verr, "hy_v4_flash"))
            return {model::Status::Error, "hy4flash: vision projector: " + verr};
        vision_encoder_ = new vision::CpuEncoder();
        unsigned hc = std::thread::hardware_concurrency();
        const int vthreads = static_cast<int>(hc > 1 ? hc - 1 : 1);
        if (!vision_encoder_->init(*vision_mmproj_, vthreads, /*round_bf16=*/true, /*f16_quirks=*/false, verr))
            return {model::Status::Error, "hy4flash: vision encoder: " + verr};
        vision_cuda_encoder_ = new vision::CudaEncoder();
        std::string cerr;
        if (!vision_cuda_encoder_->stage(*vision_mmproj_, /*pinned=*/false, cerr)) {
            moengine::log::warn("moengine hy4flash",
                                "vision CUDA staging failed (%s); falling back to CPU vision encoder", cerr.c_str());
            delete vision_cuda_encoder_;
            vision_cuda_encoder_ = nullptr;
        }
        moengine::log::info("moengine hy4flash",
                            "vision encoder: direct safetensors vit (%d layers, %s, %d CPU fallback threads) "
                            "projector %.2f GiB host RAM (0 GiB persistent VRAM)",
                            meta_.vision.num_hidden_layers,
                            vision_cuda_encoder_ ? "dynamic GPU lend" : "CPU", vthreads,
                            static_cast<double>(vision_mmproj_bytes_.size()) / double(1ull << 30));
    }

    return {};
}

model::Result Hy4Model::attach(const model::LoadRequest& req,
                               std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (!weight_dev_) {
        return {model::Status::Error, "hy4flash: model was not planned"};
    }
    const int dev = req.gpus.cards.empty() ? 0 : req.gpus.cards[0].device;
    if (cudaSetDevice(dev) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: cudaSetDevice failed"};
    }
    device_id_ = dev;
    if (vision_cuda_encoder_) {
        std::string cerr;
        if (vision_cuda_encoder_->create(cerr)) {
            vision_cuda_ready_ = true;
        } else {
            moengine::log::warn("moengine hy4flash",
                                "vision CUDA context create failed (%s); falling back to CPU vision encoder",
                                cerr.c_str());
            vision_cuda_ready_ = false;
        }
    }
    diag_no_gpu_tier_ = (req.diag_tier_vram == 0);
    expert_profile_save_ = req.expert_profile_save;

    if (meta_.n_moe_layers > 0 && meta_.n_routed_experts > 0) {
        expert_cache_.init_device_table(meta_.n_moe_layers, meta_.n_routed_experts);
    }

    // Create sessions first so their fixed scratch + SWA ring buffers are allocated before sizing ExpertVramCache.
    const int n_sess = std::max(1, req.sessions);
    sessions.clear();
    sessions.reserve(static_cast<size_t>(n_sess));
    Hy4Session* owner = nullptr;
    for (int i = 0; i < n_sess; ++i) {
        auto s = std::make_unique<Hy4Session>(*this, max_ctx_);
        model::Result r = s->init(owner);
        if (!r.ok()) return r;
        if (i == 0) owner = s.get();
        sessions.push_back(std::move(s));
    }

    // Size elastic VRAM NVFP4 expert cache from remaining free VRAM (honoring --gpu-memory-utilization,
    // --vram-reserve-mib, and --expert-cache-min-gib).
    size_t init_free_b = 0, init_total_b = 0;
    const bool have_mem = (cudaMemGetInfo(&init_free_b, &init_total_b) == cudaSuccess);
    if (req.vram_reserve_given) {
        vram_reserve_ = static_cast<uint64_t>(std::max(0, req.vram_reserve_mib)) << 20;
    } else if (have_mem && std::isfinite(req.kv_budget.gpu_memory_utilization) &&
               req.kv_budget.gpu_memory_utilization > 0.0 && req.kv_budget.gpu_memory_utilization <= 1.0) {
        const double frac = std::max(0.0, 1.0 - req.kv_budget.gpu_memory_utilization);
        const uint64_t util_reserve = static_cast<uint64_t>(frac * static_cast<double>(init_total_b));
        vram_reserve_ = std::max<uint64_t>(256ull << 20, util_reserve);
    } else {
        const uint64_t default_reserve = 512ull << 20;  // match Nemochonk default 512 MiB headroom
        vram_reserve_ = std::max(default_reserve, static_cast<uint64_t>(std::max(0, req.vram_reserve_mib)) << 20);
    }
    if (meta_.n_moe_layers > 0 && host_expert_arena_ && host_expert_blob_bytes_ > 0) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            // The expert cache is elastic: KV growth lends cache slots on demand (ensure_kv_capacity), so the
            // cache may use everything above vram_reserve (plus one 32 MiB extent step of slack) instead of leaving
            // a fixed 2 GiB idle.
            const uint64_t kv_leave = vram_reserve_ + kExpertExtentStep;
            uint64_t target_bytes = (free_b > kv_leave) ? (static_cast<uint64_t>(free_b) - kv_leave) : 0;
            const int max_total_experts = meta_.n_moe_layers * meta_.n_routed_experts;
            int min_cap = 0;
            if (std::isfinite(req.kv_budget.expert_cache_min_gib) && req.kv_budget.expert_cache_min_gib > 0.0) {
                const double floor_d = req.kv_budget.expert_cache_min_gib * double(1ull << 30);
                const uint64_t floor_b = (floor_d >= static_cast<double>(UINT64_MAX))
                                             ? UINT64_MAX
                                             : static_cast<uint64_t>(floor_d);
                min_cap = static_cast<int>(std::min<uint64_t>(floor_b / host_expert_blob_bytes_,
                                                              static_cast<uint64_t>(max_total_experts)));
                if (free_b > vram_reserve_) {
                    target_bytes = std::min(static_cast<uint64_t>(free_b) - vram_reserve_, std::max(target_bytes, floor_b));
                }
            }
            if (req.expert_cache > 0) {
                target_bytes = static_cast<uint64_t>(req.expert_cache) * host_expert_blob_bytes_;
            }
            int cap = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(max_total_experts),
                                                          target_bytes / host_expert_blob_bytes_));
            if (req.diag_tier_vram >= 0) {
                cap = std::min(max_total_experts, req.diag_tier_vram * meta_.n_moe_layers);
            }
            if (cap > 0) {
                const uint64_t cap_bytes = static_cast<uint64_t>(cap) * host_expert_blob_bytes_;
                std::string cerr;
                // Map the elastic arena in kExpertExtentStep extents (not one giant extent) so a KV/staging lend
                // can unmap the tail slots' VRAM back to the driver.
                bool mapped = expert_cache_vram_.open(cap_bytes, cerr, /*step_granules=*/16);
                if (mapped) {
                    mapped = core::ensure_chunked_vram(expert_cache_vram_, cap_bytes, vram_reserve_, cerr,
                                                       kExpertExtentStep);
                }
                if (mapped) {
                    expert_cache_.set_drain_hook([this]() {
                        wait_dma_host();
                        wait_compute_read();
                    });
                    // Enforce --expert-cache-min-gib during elastic KV/staging lending (drain_all on sleep still drains to 0).
                    expert_cache_.init(core::ElasticExpertCacheConfig{
                        .vram_base = expert_cache_vram_.data(),
                        .blob_bytes = host_expert_blob_bytes_,
                        .max_slots = cap,
                        .min_slots = std::min(cap, min_cap),
                        .num_moe_layers = meta_.n_moe_layers,
                        .num_experts = meta_.n_routed_experts,
                        .extent_step = kExpertExtentStep,
                        .fetch_initial_ref = 2,
                        .victim_half_life = 256,
                        .admit_margin = 2,
                    });
                    // Pre-warm the VRAM cache in routing-profile order (weighted by layer) when a profile was
                    // supplied; otherwise fall back to the first experts in ID order.
                    bool prewarmed = false;
                    if (!req.expert_profile.empty() && meta_.n_moe_layers == 41 && meta_.n_routed_experts == 512) {
                        const std::vector<float> weights(std::begin(kLayerSlotWeights), std::end(kLayerSlotWeights));
                        int placed = 0;
                        std::string perr;
                        if (expert_cache_.prewarm_profile(req.expert_profile, weights, meta_.num_experts_per_tok,
                                                          host_expert_arena_, host_expert_layer_bytes_, nullptr, placed,
                                                          perr)) {
                            prewarmed = true;
                            moengine::log::info(
                                "moengine hy4flash",
                                "expert profile: %s (%d ranked pairs, %d experts placed with weighted layer slots)",
                                req.expert_profile.c_str(), meta_.n_moe_layers * meta_.n_routed_experts, placed);
                        } else {
                            moengine::log::warn(
                                "moengine hy4flash",
                                "expert profile %s could not be used (%s); pre-warming in expert-ID order",
                                req.expert_profile.c_str(), perr.empty() ? "invalid" : perr.c_str());
                        }
                    }
                    if (!prewarmed) {
                        (void) expert_cache_.prewarm_default(host_expert_arena_, host_expert_layer_bytes_, nullptr);
                    }
                    cudaDeviceSynchronize();  // sync-ok: one-time VRAM expert cache pre-warm at model load
                    expert_cache_.reset_stats();

                    if (!dma_stream_) {
                        cudaStream_t ds = nullptr;
                        if (cudaStreamCreateWithFlags(&ds, cudaStreamNonBlocking) == cudaSuccess) dma_stream_ = ds;
                    }
                    if (!dma_done_ev_) {
                        cudaEvent_t ev = nullptr;
                        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) dma_done_ev_ = ev;
                    }
                    if (!compute_done_ev_) {
                        cudaEvent_t ev = nullptr;
                        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) compute_done_ev_ = ev;
                    }
                }
            }
        }
    }

    moengine::log::info("moengine hy4flash",
                        "Loaded BF16 backbone %.2f GiB VRAM | NVFP4 RAM experts %.2f GiB | VRAM expert cache: %d / %d experts (%.2f GiB) | CPU pool: %d workers",
                        static_cast<double>(weight_bytes_) / double(1ull << 30),
                        static_cast<double>(direct_expert_arena_bytes(meta_)) / double(1ull << 30),
                        expert_cache_.active_slots(), meta_.n_moe_layers * meta_.n_routed_experts,
                        static_cast<double>(expert_cache_vram_.backed()) / double(1ull << 30),
                        pool_workers_);
    return {};
}

void Hy4Model::sync_dma_on_compute(void* compute_stream) {
    if (!dma_pending_ || !dma_done_ev_) return;
    cudaStreamWaitEvent(static_cast<cudaStream_t>(compute_stream), static_cast<cudaEvent_t>(dma_done_ev_), 0);
    dma_pending_ = false;
}

void Hy4Model::mark_compute_read(void* compute_stream) {
    if (!compute_done_ev_) return;
    cudaEventRecord(static_cast<cudaEvent_t>(compute_done_ev_), static_cast<cudaStream_t>(compute_stream));
    compute_read_pending_ = true;
}

void Hy4Model::promote_expert_async(int moe_idx, int expert_id) {
    if (!dma_stream_ || !dma_done_ev_ || !host_expert_arena_ || expert_cache_.active_slots() <= 0) return;
    cudaStream_t ds = static_cast<cudaStream_t>(dma_stream_);
    if (compute_read_pending_ && compute_done_ev_) {
        cudaStreamWaitEvent(ds, static_cast<cudaEvent_t>(compute_done_ev_), 0);
    }
    if (expert_cache_.promote(moe_idx, expert_id, host_expert_arena_, host_expert_layer_bytes_, dma_stream_,
                              /*protect_layer=*/moe_idx)) {
        cudaEventRecord(static_cast<cudaEvent_t>(dma_done_ev_), ds);
        dma_pending_ = true;
        compute_read_pending_ = false;
    }
}

bool Hy4Model::promote_expert_completed_async(int moe_idx, int expert_id) {
    if (!dma_stream_ || !dma_done_ev_ || !host_expert_arena_ || expert_cache_.active_slots() <= 0 || moe_idx <= 0) {
        return false;
    }
    // Caller guarantees layer moe_idx's doorbell already rang on the in-order compute stream, so every layer < moe_idx
    // has retired from the GPU and its cold VRAM slots can be overwritten on dma_stream_ without waiting for compute_done_ev_.
    if (expert_cache_.promote(moe_idx, expert_id, host_expert_arena_, host_expert_layer_bytes_, dma_stream_,
                              /*protect_layer=*/moe_idx, /*protect_from_layer=*/true)) {
        cudaEventRecord(static_cast<cudaEvent_t>(dma_done_ev_), static_cast<cudaStream_t>(dma_stream_));
        dma_pending_ = true;
        return true;
    }
    return false;
}

bool Hy4Model::dma_busy() const {
    if (!dma_pending_ || !dma_done_ev_) return false;
    const cudaError_t q = cudaEventQuery(static_cast<cudaEvent_t>(dma_done_ev_));
    if (q == cudaSuccess) return false;
    if (q != cudaErrorNotReady) (void) cudaGetLastError();
    return true;
}

void Hy4Model::wait_dma_host() {
    if (!dma_pending_ || !dma_stream_) return;
    cudaStreamSynchronize(static_cast<cudaStream_t>(dma_stream_));
    dma_pending_ = false;
}

void Hy4Model::wait_compute_read() {
    if (!compute_read_pending_ || !compute_done_ev_) return;
    cudaEventSynchronize(static_cast<cudaEvent_t>(compute_done_ev_));  // sync-ok: drain compute reads before VRAM shrink/drain
    compute_read_pending_ = false;
}

uint32_t Hy4Model::next_doorbell_win_seq() {
    ++doorbell_win_seq_;
    if (doorbell_win_seq_ == 0 || (doorbell_win_seq_ & 0x00ffffffu) == 0) doorbell_win_seq_ = 1;
    return doorbell_win_seq_ & 0x00ffffffu;
}

uint64_t Hy4Model::host_expert_arena_bytes() const {
    if (direct_source_ && direct_source_->arena && direct_source_->arena->valid()) {
        return direct_source_->arena->capacity;
    }
    return direct_expert_arena_bytes(meta_);
}

bool Hy4Model::host_expert_arena_pinned() const {
    if (!direct_source_ || !direct_source_->arena || !direct_source_->arena->valid()) return false;
    const auto& a = *direct_source_->arena;
    return a.registered_bytes > 0 || a.backing == core::PageBacking::PinnedByCuda;
}

uint64_t Hy4Model::kv_spare_bytes() const {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    uint64_t spare = free_b > vram_reserve_ ? static_cast<uint64_t>(free_b) - vram_reserve_ : 0;
    if (expert_cache_vram_.data() && expert_cache_.active_slots() > 0) {
        spare += expert_cache_.releasable_bytes(expert_cache_vram_.backed());
    }
    return spare;
}

bool Hy4Model::lend_vram_for_kv(uint64_t need_bytes, bool allow_below_min) {
    if (need_bytes == 0) return true;
    if (!expert_cache_vram_.data() || expert_cache_.active_slots() <= 0) return false;
    wait_dma_host();
    wait_compute_read();
    size_t free0 = 0, total0 = 0;
    if (cudaMemGetInfo(&free0, &total0) != cudaSuccess) return false;
    const uint64_t target_free = static_cast<uint64_t>(free0) + need_bytes;
    for (int pass = 0; pass < 64; ++pass) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
        if (static_cast<uint64_t>(free_b) >= target_free) return true;
        const uint64_t shortfall = target_free - static_cast<uint64_t>(free_b);
        // Extent-granular trim can fall short of the exact shortfall by up to one step; add a step of cushion.
        if (!expert_cache_.shrink_by_bytes(std::max(shortfall, kExpertExtentStep) + kExpertExtentStep,
                                           expert_cache_vram_, allow_below_min)) {
            return static_cast<uint64_t>(free_b) >= target_free;
        }
    }
    size_t free_b = 0, total_b = 0;
    return cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
           static_cast<uint64_t>(free_b) >= target_free;
}

void Hy4Model::reclaim_vram_from_kv() {
    if (!expert_cache_vram_.data() || expert_cache_.active_slots() >= expert_cache_.max_slots()) return;
    expert_cache_.regrow(expert_cache_vram_, vram_reserve_);
    if (dma_stream_ && dma_done_ev_ && host_expert_arena_) {
        if (expert_cache_.restore_shed(host_expert_arena_, host_expert_layer_bytes_, dma_stream_) > 0) {
            cudaEventRecord(static_cast<cudaEvent_t>(dma_done_ev_), static_cast<cudaStream_t>(dma_stream_));
            dma_pending_ = true;
            compute_read_pending_ = false;
        }
    }
}

bool Hy4Model::set_vram_reserve_mib(int64_t mib, int64_t& expert_slots, std::string&) {
    vram_reserve_ = static_cast<uint64_t>(std::max<int64_t>(0, mib)) << 20;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        if (free_b < vram_reserve_) {
            expert_cache_.shrink_by_bytes(vram_reserve_ - free_b + kExpertExtentStep, expert_cache_vram_);
        } else {
            expert_cache_.regrow(expert_cache_vram_, vram_reserve_);
        }
    }
    expert_slots = expert_cache_.active_slots();
    return true;
}

bool Hy4Model::sleep_expert_cache(bool low, int64_t& expert_slots, std::string&) {
    if (low) {
        expert_cache_.drain_all(expert_cache_vram_);
    } else {
        expert_cache_.regrow(expert_cache_vram_, vram_reserve_);
    }
    expert_slots = expert_cache_.active_slots();
    return true;
}

model::Result Hy4Model::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                     model::ImageGrid& grid) {
    if (!vision_encoder_) return {model::Status::NotImplemented, "hy4flash: started without --vision"};
    if (data == nullptr || bytes == 0) return {model::Status::Error, "hy4flash: empty image"};
    vision::Image img;
    std::string err;
    if (!vision::decode_image(data, bytes, img, err)) return {model::Status::Error, "hy4flash: " + err};
    vision::Geometry geo;
    geo.patch = meta_.vision.patch_size;
    geo.merge = meta_.vision.spatial_merge_size;
    geo.min_tokens = 4;  // processor min_pixels 4096 / (patch*merge)^2
    geo.max_tokens = meta_.vision.img_max_token_num > 0 ? meta_.vision.img_max_token_num : 4096;
    const vision::Size sz = vision::fit_size(img.w, img.h, geo);
    if (sz.w <= 0 || sz.h <= 0) return {model::Status::Error, "hy4flash: image dimensions are out of range"};
    if (img.w != sz.w || img.h != sz.h) img = vision::resize_bicubic_to(img, sz.w, sz.h);
    std::vector<float> planar, patches, out;
    vision::normalize_planar(img, planar);
    vision::patchify(planar, sz, geo, patches);

    const int64_t gx = sz.w / geo.patch;
    const int64_t gy = sz.h / geo.patch;
    const int merged_toks = static_cast<int>((gx / geo.merge) * (gy / geo.merge));
    const bool allow_gpu = vision_cuda_encoder_ && vision_cuda_ready_ && merged_toks > 0 &&
                           !moengine::core::diagnostics().hy4_vision_cpu;

    bool encoded = false;
    {
        std::lock_guard<std::mutex> lock(vision_mutex_);
        if (allow_gpu && cudaSetDevice(device_id_) == cudaSuccess) {
            const size_t need = vision_cuda_encoder_->arena_bytes(merged_toks);
            if (need > 0) {
                bool lent = false;
                void* arena = nullptr;
                bool attached = false;
                struct LoanGuard {
                    Hy4Model* self;
                    void*& arena;
                    bool& attached;
                    bool& lent;
                    ~LoanGuard() {
                        if (attached) self->vision_cuda_encoder_->detach();
                        if (arena) cudaFree(arena);
                        if (lent) self->reclaim_vram_from_kv();
                    }
                } guard{this, arena, attached, lent};

                size_t free_b = 0, total_b = 0;
                const uint64_t headroom = static_cast<uint64_t>(need) + vram_reserve_;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    if (free_b < headroom) {
                        if (lend_vram_for_kv(headroom - free_b)) lent = true;
                        (void) cudaMemGetInfo(&free_b, &total_b);
                    }
                    if (free_b >= headroom && cudaMalloc(&arena, need) == cudaSuccess) {
                        std::string gerr;
                        if (vision_cuda_encoder_->attach(arena, need, merged_toks, gerr)) {
                            attached = true;
                            if (vision_cuda_encoder_->encode(patches, sz, out)) {
                                encoded = true;
                            } else {
                                moengine::log::warn("moengine hy4flash",
                                                    "vision CUDA encode failed (%s); falling back to CPU",
                                                    vision_cuda_encoder_->last_error().c_str());
                            }
                        } else {
                            moengine::log::warn("moengine hy4flash",
                                                "vision CUDA attach failed (%s); falling back to CPU", gerr.c_str());
                        }
                    } else {
                        (void) cudaGetLastError();
                        moengine::log::warn("moengine hy4flash",
                                            "vision CUDA arena alloc failed (need %.1f MiB, free %.1f MiB); falling back to CPU",
                                            static_cast<double>(need) / double(1ull << 20),
                                            static_cast<double>(free_b) / double(1ull << 20));
                    }
                }
            }
        }
        if (!encoded) {
            if (!vision_encoder_->encode(patches, sz, out))
                return {model::Status::Error, "hy4flash: vision encoder failed"};
        }
    }

    const int64_t proj = meta_.vision.out_hidden_size;
    if (proj <= 0 || out.size() % static_cast<size_t>(proj) != 0)
        return {model::Status::Error, "hy4flash: vision encoder returned a malformed row block"};
    const int64_t out_rows = static_cast<int64_t>(out.size() / static_cast<size_t>(proj));
    const int64_t cols = gx / geo.merge + 1;  // merged columns + the per-row newline embedding
    const int64_t rws = gy / geo.merge;
    if (cols * rws != out_rows)
        return {model::Status::Error, "hy4flash: vision token grid disagrees with the encoder output"};
    rows = std::move(out);
    n_rows = static_cast<int>(out_rows);
    grid = {static_cast<int32_t>(cols), static_cast<int32_t>(rws)};
    return {};
}

}  // namespace moengine::models::hy4flash
