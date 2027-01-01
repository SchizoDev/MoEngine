// src/models/inkling2/model.cpp - Inkling 2 Mini direct .safetensors VRAM backbone loader and dual elastic VMM expert caches.
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2LoopModel.
#include "models/inkling2/model.hpp"
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/vision.hpp"

#include "moengine/core/diag.hpp"
#include "moengine/core/expert_cache.hpp"
#include "moengine/platform/file.hpp"
#include "moengine/log.hpp"
#include "moengine/safetensors/quant_pack.hpp"
#include "models/inkling2/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <vector>

namespace moengine::models::inkling2 {
namespace {

namespace st = moengine::safetensors;

constexpr uint64_t kAlign = 256;
inline uint64_t align_up(uint64_t v, uint64_t a = kAlign) { return (v + a - 1ull) & ~(a - 1ull); }

struct TensorUpload {
    std::string name;
    uint64_t dst_off = 0;
    uint64_t elems = 0;
    bool want_f32 = false;
    bool slice_rows = false;
    int slice_n_rows = 0;
    int slice_cols = 0;
    float scale_f32 = 1.0f;
    bool transpose_2d = false;
    int t_rows = 0;
    int t_cols = 0;
    bool squeeze_conv = false;  ///< [C, 1, 4] -> [C, 4]
};

struct CustomUpload {
    uint64_t dst_off = 0;
    std::vector<float> data;
};

struct ArenaBuilder {
    uint64_t cursor = 0;
    std::vector<TensorUpload> uploads;
    std::vector<CustomUpload> custom;

    uint64_t reserve_bf16(const std::string& name, int64_t elems) {
        cursor = align_up(cursor);
        const uint64_t off = cursor;
        uploads.push_back(TensorUpload{
            .name = name, .dst_off = off, .elems = static_cast<uint64_t>(elems), .want_f32 = false});
        cursor += static_cast<uint64_t>(elems) * 2ull;
        return off;
    }

    uint64_t reserve_bf16_sliced(const std::string& name, int keep_rows, int cols) {
        cursor = align_up(cursor);
        const uint64_t off = cursor;
        uploads.push_back(TensorUpload{.name = name,
                                       .dst_off = off,
                                       .elems = static_cast<uint64_t>(keep_rows) * static_cast<uint64_t>(cols),
                                       .want_f32 = false,
                                       .slice_rows = true,
                                       .slice_n_rows = keep_rows,
                                       .slice_cols = cols});
        cursor += static_cast<uint64_t>(keep_rows) * static_cast<uint64_t>(cols) * 2ull;
        return off;
    }

    uint64_t reserve_stacked_bf16(const std::vector<std::string>& names, const std::vector<int64_t>& elems_each) {
        cursor = align_up(cursor);
        const uint64_t base = cursor;
        for (size_t i = 0; i < names.size(); ++i) {
            uploads.push_back(TensorUpload{
                .name = names[i], .dst_off = cursor, .elems = static_cast<uint64_t>(elems_each[i]), .want_f32 = false});
            cursor += static_cast<uint64_t>(elems_each[i]) * 2ull;
        }
        return base;
    }

    uint64_t reserve_f32(const std::string& name, int64_t elems, float scale = 1.0f, bool squeeze_conv = false) {
        cursor = align_up(cursor);
        const uint64_t off = cursor;
        uploads.push_back(TensorUpload{.name = name,
                                       .dst_off = off,
                                       .elems = static_cast<uint64_t>(elems),
                                       .want_f32 = true,
                                       .scale_f32 = scale,
                                       .squeeze_conv = squeeze_conv});
        cursor += static_cast<uint64_t>(elems) * 4ull;
        return off;
    }

    uint64_t reserve_stacked_f32(const std::vector<std::string>& names, int64_t elems_each, float scale = 1.0f) {
        cursor = align_up(cursor);
        const uint64_t base = cursor;
        for (const auto& n : names) {
            uploads.push_back(TensorUpload{.name = n,
                                           .dst_off = cursor,
                                           .elems = static_cast<uint64_t>(elems_each),
                                           .want_f32 = true,
                                           .scale_f32 = scale});
            cursor += static_cast<uint64_t>(elems_each) * 4ull;
        }
        return base;
    }

    uint64_t reserve_f32_transposed(const std::string& name, int rows, int cols) {
        cursor = align_up(cursor);
        const uint64_t off = cursor;
        uploads.push_back(TensorUpload{.name = name,
                                       .dst_off = off,
                                       .elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols),
                                       .want_f32 = true,
                                       .transpose_2d = true,
                                       .t_rows = rows,
                                       .t_cols = cols});
        cursor += static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 4ull;
        return off;
    }

    uint64_t reserve_custom_f32(std::vector<float> vals) {
        cursor = align_up(cursor);
        const uint64_t off = cursor;
        cursor += static_cast<uint64_t>(vals.size()) * 4ull;
        custom.push_back(CustomUpload{off, std::move(vals)});
        return off;
    }

    bool materialize(const st::ShardIndex& index, void*& out_dev, uint64_t& out_bytes, std::string& err) {
        out_bytes = align_up(cursor);
        cudaError_t ce = cudaMalloc(&out_dev, out_bytes);
        if (ce != cudaSuccess) {
            err = "inkling2: cudaMalloc VRAM weights (" + std::to_string(out_bytes / (1024 * 1024)) +
                  " MiB) failed: " + cudaGetErrorString(ce);
            return false;
        }

        struct Ordered {
            size_t idx = 0;
            uint64_t foff = 0;
            std::string path;
            const st::TensorEntry* te = nullptr;
        };
        std::vector<Ordered> order;
        order.reserve(uploads.size());
        for (size_t i = 0; i < uploads.size(); ++i) {
            std::string sp;
            const st::TensorEntry* te = index.find(uploads[i].name, &sp);
            if (!te) {
                cudaFree(out_dev);
                out_dev = nullptr;
                err = "inkling2: missing required tensor '" + uploads[i].name + "'";
                return false;
            }
            if (!uploads[i].slice_rows && static_cast<uint64_t>(te->numel()) != uploads[i].elems) {
                cudaFree(out_dev);
                out_dev = nullptr;
                err = "inkling2: tensor '" + uploads[i].name + "' element count mismatch (got " +
                      std::to_string(te->numel()) + ", expected " + std::to_string(uploads[i].elems) + ")";
                return false;
            }
            order.push_back(Ordered{i, te->file_offset, sp, te});
        }
        std::sort(order.begin(), order.end(), [](const Ordered& a, const Ordered& b) { return a.foff < b.foff; });

        std::vector<uint8_t> raw;
        std::vector<float> f32_buf;
        std::vector<float> tr_buf;
        for (const Ordered& o : order) {
            const TensorUpload& u = uploads[o.idx];
            const st::TensorEntry* te = o.te;
            const uint64_t read_bytes = u.slice_rows
                                            ? static_cast<uint64_t>(u.slice_n_rows) * static_cast<uint64_t>(u.slice_cols) *
                                                  st::dtype_element_bytes(te->dtype)
                                            : te->nbytes();
            if (read_bytes > te->nbytes()) {
                cudaFree(out_dev);
                out_dev = nullptr;
                err = "inkling2: tensor '" + u.name + "' shorter than sliced range";
                return false;
            }
            raw.resize(static_cast<size_t>(read_bytes));
            if (!st::stream_tensor_dontneed(o.path, te->file_offset, static_cast<size_t>(read_bytes), raw.data(), err)) {
                cudaFree(out_dev);
                out_dev = nullptr;
                return false;
            }

            uint8_t* dst = static_cast<uint8_t*>(out_dev) + u.dst_off;
            if (!u.want_f32) {
                if (te->dtype != st::Dtype::BF16) {
                    cudaFree(out_dev);
                    out_dev = nullptr;
                    err = "inkling2: tensor '" + u.name + "' expected BF16, got " + st::dtype_name(te->dtype);
                    return false;
                }
                ce = cudaMemcpy(dst, raw.data(), static_cast<size_t>(read_bytes), cudaMemcpyHostToDevice);  // sync-ok: one-time weight upload in plan()
            } else {
                f32_buf.resize(static_cast<size_t>(u.elems));
                if (te->dtype == st::Dtype::F32) {
                    std::memcpy(f32_buf.data(), raw.data(), static_cast<size_t>(u.elems) * 4u);
                } else if (te->dtype == st::Dtype::BF16) {
                    const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
                    for (size_t i = 0; i < static_cast<size_t>(u.elems); ++i) f32_buf[i] = st::bf16_to_f32(src[i]);
                } else {
                    cudaFree(out_dev);
                    out_dev = nullptr;
                    err = "inkling2: tensor '" + u.name + "' expected F32 or BF16, got " + st::dtype_name(te->dtype);
                    return false;
                }
                if (u.scale_f32 != 1.0f) {
                    for (float& v : f32_buf) v *= u.scale_f32;
                }
                const float* up_ptr = f32_buf.data();
                if (u.transpose_2d) {
                    tr_buf.resize(static_cast<size_t>(u.t_rows) * static_cast<size_t>(u.t_cols));
                    for (int r = 0; r < u.t_rows; ++r) {
                        for (int c = 0; c < u.t_cols; ++c) {
                            tr_buf[static_cast<size_t>(c) * static_cast<size_t>(u.t_rows) + static_cast<size_t>(r)] =
                                f32_buf[static_cast<size_t>(r) * static_cast<size_t>(u.t_cols) + static_cast<size_t>(c)];
                        }
                    }
                    up_ptr = tr_buf.data();
                }
                ce = cudaMemcpy(dst, up_ptr, static_cast<size_t>(u.elems) * 4u, cudaMemcpyHostToDevice);  // sync-ok: one-time weight upload in plan()
            }
            if (ce != cudaSuccess) {
                cudaFree(out_dev);
                out_dev = nullptr;
                err = "inkling2: cudaMemcpy '" + u.name + "' failed: " + cudaGetErrorString(ce);
                return false;
            }
        }

        for (const CustomUpload& cu : custom) {
            uint8_t* dst = static_cast<uint8_t*>(out_dev) + cu.dst_off;
            ce = cudaMemcpy(dst, cu.data.data(), cu.data.size() * sizeof(float), cudaMemcpyHostToDevice);  // sync-ok: one-time weight upload in plan()
            if (ce != cudaSuccess) {
                cudaFree(out_dev);
                out_dev = nullptr;
                err = std::string("inkling2: cudaMemcpy custom buffer failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    }
};

bool load_f32_tensor_host(const st::ShardIndex& index, const std::string& name, int64_t expected_elems,
                          std::vector<float>& out, std::string& err) {
    std::string sp;
    const st::TensorEntry* te = index.find(name, &sp);
    if (!te) {
        err = "inkling2: missing tensor '" + name + "'";
        return false;
    }
    if (te->numel() != expected_elems) {
        err = "inkling2: tensor '" + name + "' element count mismatch";
        return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(te->nbytes()));
    if (!st::stream_tensor_dontneed(sp, te->file_offset, raw.size(), raw.data(), err)) return false;
    out.resize(static_cast<size_t>(expected_elems));
    if (te->dtype == st::Dtype::F32) {
        std::memcpy(out.data(), raw.data(), raw.size());
    } else if (te->dtype == st::Dtype::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < out.size(); ++i) out[i] = st::bf16_to_f32(src[i]);
    } else {
        err = "inkling2: tensor '" + name + "' expected F32 or BF16";
        return false;
    }
    return true;
}

}  // namespace

InklingModel::InklingModel() = default;

InklingModel::~InklingModel() {
    if (!expert_profile_save_.empty()) {
        if (meta_.n_nvfp4_layers > 0 && meta_.n_routed_experts > 0 && nvfp4_cache_.max_slots() > 0) {
            std::vector<uint8_t> resident;
            std::vector<double> heat;
            if (nvfp4_cache_.snapshot_learned_state(resident, heat) &&
                resident.size() ==
                    static_cast<size_t>(meta_.n_nvfp4_layers) * static_cast<size_t>(meta_.n_routed_experts)) {
                const auto ranked =
                    core::rank_learned_profile(meta_.n_nvfp4_layers, meta_.n_routed_experts, resident, heat, {});
                std::string perr;
                if (core::write_expert_profile(expert_profile_save_, meta_.n_nvfp4_layers, meta_.n_routed_experts,
                                               ranked, perr)) {
                    moengine::log::info("moengine inkling2", "NVFP4 expert profile saved to %s (%dx%d)",
                                        expert_profile_save_.c_str(), meta_.n_nvfp4_layers, meta_.n_routed_experts);
                } else {
                    moengine::log::warn("moengine inkling2", "could not save NVFP4 expert profile to %s: %s",
                                        expert_profile_save_.c_str(), perr.c_str());
                }
            }
        }
        if (meta_.n_mxfp8_layers > 0 && meta_.n_routed_experts > 0 && mxfp8_cache_.max_slots() > 0) {
            const std::string mx8_path = expert_profile_save_ + ".mxfp8";
            std::vector<uint8_t> resident;
            std::vector<double> heat;
            if (mxfp8_cache_.snapshot_learned_state(resident, heat) &&
                resident.size() ==
                    static_cast<size_t>(meta_.n_mxfp8_layers) * static_cast<size_t>(meta_.n_routed_experts)) {
                const auto ranked =
                    core::rank_learned_profile(meta_.n_mxfp8_layers, meta_.n_routed_experts, resident, heat, {});
                std::string perr;
                if (core::write_expert_profile(mx8_path, meta_.n_mxfp8_layers, meta_.n_routed_experts, ranked, perr)) {
                    moengine::log::info("moengine inkling2", "MXFP8 expert profile saved to %s (%dx%d)",
                                        mx8_path.c_str(), meta_.n_mxfp8_layers, meta_.n_routed_experts);
                } else {
                    moengine::log::warn("moengine inkling2", "could not save MXFP8 expert profile to %s: %s",
                                        mx8_path.c_str(), perr.c_str());
                }
            }
        }
    }
    if (device_id_ >= 0) (void)cudaSetDevice(device_id_);
    drain_all_sessions();
    wait_dma_host();
    nvfp4_cache_.free_device_table();
    mxfp8_cache_.free_device_table();
    nvfp4_vram_.trim(0);
    mxfp8_vram_.trim(0);
    if (dma_stream_) {
        cudaStreamDestroy(static_cast<cudaStream_t>(dma_stream_));
        dma_stream_ = nullptr;
    }
    if (embed_host_) {
        cudaFreeHost(embed_host_);
        embed_host_ = nullptr;
        embed_dev_ = nullptr;
    }
    if (dev_weights_) {
        cudaFree(dev_weights_);
        dev_weights_ = nullptr;
    }
    dspark_.reset();
    vision_.reset();
}

model::Result InklingModel::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                         model::ImageGrid& grid) {
    if (!vision_) {
        return {model::Status::NotImplemented, "inkling2: started without --vision"};
    }
    return vision_->encode_image(data, bytes, *this, rows, n_rows, grid);
}

void InklingModel::images_done() {
    if (vision_) vision_->release_vram(*this);
}

uint64_t InklingModel::host_arena_bytes() const {
    uint64_t total = embed_bytes_;
    if (source_ && source_->nvfp4_arena) total += source_->nvfp4_arena->capacity;
    if (source_ && source_->mxfp8_arena) total += source_->mxfp8_arena->capacity;
    return total;
}

void InklingModel::register_session(InklingSession* s) {
    std::lock_guard<std::mutex> lk(sessions_mu_);
    if (std::find(sessions_.begin(), sessions_.end(), s) == sessions_.end()) sessions_.push_back(s);
}

void InklingModel::unregister_session(InklingSession* s) {
    {
        std::lock_guard<std::mutex> lk(sessions_mu_);
        sessions_.erase(std::remove(sessions_.begin(), sessions_.end(), s), sessions_.end());
    }
    batch_shared_.graphs.clear();
    batch_shared_.seen.clear();
}

void InklingModel::drain_all_sessions() {
    std::vector<InklingSession*> snap;
    {
        std::lock_guard<std::mutex> lk(sessions_mu_);
        snap = sessions_;
    }
    for (InklingSession* s : snap) {
        if (s) s->drain_stream();
    }
}

void InklingModel::invalidate_graphs() {
    std::vector<InklingSession*> snap;
    {
        std::lock_guard<std::mutex> lk(sessions_mu_);
        snap = sessions_;
    }
    for (InklingSession* s : snap) {
        if (s) {
            s->drain_stream();
            s->invalidate_decode_graphs();
        }
    }
    batch_shared_.graphs.clear();
    batch_shared_.seen.clear();
}

void InklingModel::wait_dma_host() {
    if (dma_stream_) {
        // sync-ok: drain async DMA stream before shrink/drain/regrow/teardown
        cudaStreamSynchronize(static_cast<cudaStream_t>(dma_stream_));
    }
}

void InklingModel::wait_compute_read() {
    drain_all_sessions();
}

void InklingModel::sync_expert_tables(void* stream) {
    if (meta_.n_nvfp4_layers > 0 && nvfp4_cache_.table_dirty()) nvfp4_cache_.sync_device_table(stream);
    if (meta_.n_mxfp8_layers > 0 && mxfp8_cache_.table_dirty()) mxfp8_cache_.sync_device_table(stream);
}

model::Result InklingModel::plan(const model::LoadRequest& req, core::LoadPlan& /*reads*/,
                                 std::vector<std::unique_ptr<model::ModelSession>>& /*sessions*/) {
    source_ = std::static_pointer_cast<DirectSource>(req.source.data);
    if (!source_ || !source_->checkpoint) {
        return {model::Status::Error, "inkling2: missing DirectCheckpoint source (direct .safetensors required)"};
    }

    meta_ = source_->checkpoint->meta();
    const st::ShardIndex& index = source_->checkpoint->index();

    device_id_ = req.gpus.cards.empty() ? 0 : req.gpus.cards[0].device;
    if (cudaSetDevice(device_id_) != cudaSuccess) {
        return {model::Status::Error, "inkling2: cudaSetDevice failed"};
    }

    desc_.arch = kArch;
    desc_.n_layers = meta_.num_hidden_layers;
    desc_.n_embd = meta_.hidden_size;
    desc_.n_vocab = meta_.unpadded_vocab_size;
    desc_.n_expert = meta_.n_routed_experts;
    desc_.n_expert_used = meta_.num_experts_per_tok;
    desc_.n_ff_exp = meta_.intermediate_size;
    desc_.context_length = meta_.max_position_embeddings;

    max_ctx_ = (req.max_context > 0) ? std::min<int64_t>(req.max_context, meta_.max_position_embeddings)
                                     : meta_.max_position_embeddings;
    if (req.kv == "nvfp4" || req.kv == "nvfp4_e2m1" || req.kv == "fp4") kv_format_ = 2;
    else if (req.kv == "fp8" || req.kv == "fp8_e4m3") kv_format_ = 1;
    else kv_format_ = 0;
    if (kv_format_ == 2 && (meta_.num_key_value_heads * meta_.head_dim) % 16 != 0) {
        return {model::Status::Error, "inkling2: NVFP4 KV requires kv_dim divisible by 16"};
    }
    pool_workers_ = req.pool_workers;
    pool_affinity_ = req.pool_affinity;
    diag_tier_vram_ = req.diag_tier_vram;
    expert_profile_save_ = req.expert_profile_save;
    if (req.kv_budget.expert_cache_min_gib >= 0.0) {
        expert_cache_min_bytes_ =
            static_cast<uint64_t>(req.kv_budget.expert_cache_min_gib * static_cast<double>(1ull << 30));
    }

    // Honor --gpu-memory-utilization / --vram-reserve-mib (never hardcode 1024 MiB reserve).
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        uint64_t util_reserve = 256ull << 20;
        if (req.kv_budget.gpu_memory_utilization > 0.0 && req.kv_budget.gpu_memory_utilization < 1.0) {
            util_reserve =
                static_cast<uint64_t>(static_cast<double>(total_b) * (1.0 - req.kv_budget.gpu_memory_utilization));
        }
        const uint64_t explicit_res = (req.vram_reserve_mib > 0) ? (static_cast<uint64_t>(req.vram_reserve_mib) << 20) : 0ull;
        vram_reserve_ = std::max<uint64_t>(256ull << 20, std::max(util_reserve, explicit_res));
    }

    cudaStream_t dstream = nullptr;
    if (cudaStreamCreateWithFlags(&dstream, cudaStreamNonBlocking) != cudaSuccess) {
        return {model::Status::Error, "inkling2: cudaStreamCreateWithFlags(dma) failed"};
    }
    dma_stream_ = dstream;

    // 1. Load token embedding verbatim BF16 into device-mapped pinned host RAM (zero VRAM cost).
    {
        std::string sp;
        const st::TensorEntry* te = index.find("model.llm.embed.weight", &sp);
        if (!te || te->dtype != st::Dtype::BF16) {
            return {model::Status::Error, "inkling2: missing or non-BF16 model.llm.embed.weight"};
        }
        embed_bytes_ = static_cast<uint64_t>(meta_.unpadded_vocab_size) * static_cast<uint64_t>(meta_.hidden_size) * 2ull;
        if (te->nbytes() < embed_bytes_) {
            return {model::Status::Error, "inkling2: model.llm.embed.weight shorter than unpadded_vocab_size"};
        }
        cudaError_t ce = cudaHostAlloc(&embed_host_, static_cast<size_t>(embed_bytes_), cudaHostAllocMapped);
        if (ce != cudaSuccess) {
            return {model::Status::Error, std::string("inkling2: cudaHostAlloc(embed) failed: ") + cudaGetErrorString(ce)};
        }
        std::string rerr;
        if (!st::stream_tensor_dontneed(sp, te->file_offset, static_cast<size_t>(embed_bytes_), embed_host_, rerr)) {
            return {model::Status::Error, rerr};
        }
        if (cudaHostGetDevicePointer(&embed_dev_, embed_host_, 0) != cudaSuccess) {
            return {model::Status::Error, "inkling2: cudaHostGetDevicePointer(embed) failed"};
        }
    }

    // 2. Plan & materialize verbatim BF16/F32 dense VRAM weights.
    const int H = meta_.hidden_size;
    const int n_heads = meta_.num_attention_heads;
    const int n_kv = meta_.num_key_value_heads;
    const int hd = meta_.head_dim;
    const int d_rel = meta_.d_rel;
    const int q_dim = n_heads * hd;
    const int kv_dim = n_kv * hd;
    const int q_side_rows = q_dim + n_heads * d_rel + q_dim + n_heads;  // 3072 + 384 + 3072 + 24 = 6552
    const float attn_res_scale = 1.0f / std::sqrt(static_cast<float>(H));

    // Pre-read loop cross-pass message queries to stack into [4, H] per core layer (matches vLLM Inkling2LoopModel).
    std::vector<float> cross_q, cross_kv_q;
    std::string err;
    if (meta_.has_loop) {
        const int n_core = meta_.core_end - meta_.core_start;
        if (!load_f32_tensor_host(index, "model.llm.middle_cycle_cross_pass_queries",
                                  static_cast<int64_t>(2 * n_core) * H, cross_q, err) ||
            !load_f32_tensor_host(index, "model.llm.middle_cycle_cross_pass_kv_queries",
                                  static_cast<int64_t>(2 * n_core) * H, cross_kv_q, err)) {
            return {model::Status::Error, err};
        }
    }

    ArenaBuilder ab;
    const uint64_t off_embed_norm = ab.reserve_f32("model.llm.embed_norm.weight", H);
    const uint64_t off_out_norm = ab.reserve_f32("model.llm.norm.weight", H);
    const uint64_t off_out_query = ab.reserve_f32("model.llm.attn_res.output_query", H, attn_res_scale);
    const uint64_t off_lm_head = ab.reserve_bf16_sliced("model.llm.unembed.weight", meta_.unpadded_vocab_size, H);

    struct LayerOffsets {
        uint64_t q_side = 0, k_proj = 0, v_proj = 0, o_proj = 0;
        uint64_t k_sconv_proj = 0, v_sconv_proj = 0;
        uint64_t attn_norm = 0, mlp_norm = 0;
        uint64_t q_scale = 0, r_scale = 0, rel_proj_t = 0;
        uint64_t k_conv = 0, v_conv = 0, attn_post_conv = 0, mlp_post_conv = 0;
        uint64_t attn_res_q = 0, mlp_res_q = 0;
        uint64_t msg_q = 0;
        uint64_t ctrl_down[4] = {};
        uint64_t ctrl_gf[4] = {};
        uint64_t router_gate = 0, router_bias = 0;
    };
    std::vector<LayerOffsets> loffs(static_cast<size_t>(meta_.num_hidden_layers));

    for (int l = 0; l < meta_.num_hidden_layers; ++l) {
        const std::string p = "model.llm.layers." + std::to_string(l) + ".";
        const bool is_local = meta_.is_local[static_cast<size_t>(l)] != 0;
        const bool is_core = meta_.is_core_layer(l);
        LayerOffsets& o = loffs[static_cast<size_t>(l)];

        if (is_local) {
            // Stack q_side + k_proj + v_proj contiguously so pass 0 / prelude / coda can run one fused QKV projection.
            o.q_side = ab.reserve_stacked_bf16(
                {p + "attn.wq_du.weight", p + "attn.wr_du.weight", p + "attn.gate_attn.weight",
                 p + "attn.attn_sink_proj.weight", p + "attn.wk_dv.weight", p + "attn.wv_dv.weight"},
                {static_cast<int64_t>(q_dim) * H, static_cast<int64_t>(n_heads * d_rel) * H,
                 static_cast<int64_t>(q_dim) * H, static_cast<int64_t>(n_heads) * H,
                 static_cast<int64_t>(kv_dim) * H, static_cast<int64_t>(kv_dim) * H});
            o.k_proj = o.q_side + static_cast<uint64_t>(q_side_rows) * static_cast<uint64_t>(H) * 2ull;
            o.v_proj = o.k_proj + static_cast<uint64_t>(kv_dim) * static_cast<uint64_t>(H) * 2ull;
        } else {
            o.q_side = ab.reserve_stacked_bf16(
                {p + "attn.wq_du.weight", p + "attn.wr_du.weight", p + "attn.gate_attn.weight", p + "attn.attn_sink_proj.weight"},
                {static_cast<int64_t>(q_dim) * H, static_cast<int64_t>(n_heads * d_rel) * H,
                 static_cast<int64_t>(q_dim) * H, static_cast<int64_t>(n_heads) * H});
            o.k_proj = ab.reserve_bf16(p + "attn.wk_dv.weight", static_cast<int64_t>(kv_dim) * H);
            o.v_proj = ab.reserve_bf16(p + "attn.wv_dv.weight", static_cast<int64_t>(kv_dim) * H);
        }
        o.o_proj = ab.reserve_bf16(p + "attn.wo_ud.weight", static_cast<int64_t>(H) * q_dim);

        if (is_local) {
            o.attn_norm = ab.reserve_f32(p + "attn_norm.weight", H);
            o.k_conv = ab.reserve_f32(p + "attn.k_sconv.weight", static_cast<int64_t>(kv_dim) * 4, 1.0f, true);
            o.v_conv = ab.reserve_f32(p + "attn.v_sconv.weight", static_cast<int64_t>(kv_dim) * 4, 1.0f, true);
        } else {
            o.attn_norm = ab.reserve_stacked_f32(
                {p + "q_input_norm.weight", p + "k_input_norm.weight", p + "v_input_norm.weight"}, H);
            o.k_conv = ab.reserve_f32(p + "attn.k_sconv.static_w", static_cast<int64_t>(4) * kv_dim);
            o.v_conv = ab.reserve_f32(p + "attn.v_sconv.static_w", static_cast<int64_t>(4) * kv_dim);
            o.k_sconv_proj = ab.reserve_bf16(p + "attn.k_sconv.weight_proj", static_cast<int64_t>(n_kv * 4) * H);
            o.v_sconv_proj = ab.reserve_bf16(p + "attn.v_sconv.weight_proj", static_cast<int64_t>(n_kv * 4) * H);
        }
        o.mlp_norm = ab.reserve_f32(p + "mlp_norm.weight", H);
        o.q_scale = ab.reserve_f32(p + "attn.q_l2_clip.scale", static_cast<int64_t>(n_heads) * hd);
        o.r_scale = ab.reserve_f32(p + "attn.rel_l2_clip.scale", static_cast<int64_t>(n_heads) * d_rel);
        o.rel_proj_t = ab.reserve_f32_transposed(p + "attn.rel_logits_proj.proj", d_rel, meta_.rel_extent);
        o.attn_post_conv = ab.reserve_f32(p + "attn_sconv.weight", static_cast<int64_t>(H) * 4, 1.0f, true);
        o.mlp_post_conv = ab.reserve_f32(p + "mlp_sconv.weight", static_cast<int64_t>(H) * 4, 1.0f, true);

        if (l > 0) {
            const int n_q = is_local ? 1 : 3;
            o.attn_res_q = ab.reserve_f32("model.llm.attn_res.attn_queries." + std::to_string(l - 1),
                                          static_cast<int64_t>(n_q) * H, attn_res_scale);
        }
        o.mlp_res_q = ab.reserve_f32("model.llm.attn_res.mlp_queries." + std::to_string(l), H, attn_res_scale);

        if (is_core) {
            const int ci = l - meta_.core_start;
            std::vector<float> mq(static_cast<size_t>(4 * H));
            const auto copy_scaled = [&](int dst_slot, const std::vector<float>& src, int src_row) {
                for (int d = 0; d < H; ++d) {
                    mq[static_cast<size_t>(dst_slot) * H + d] =
                        src[static_cast<size_t>(src_row) * H + d] * attn_res_scale;
                }
            };
            copy_scaled(0, cross_q, 2 * ci);       // attn (q)
            copy_scaled(1, cross_kv_q, 2 * ci);    // k
            copy_scaled(2, cross_kv_q, 2 * ci + 1);// v
            copy_scaled(3, cross_q, 2 * ci + 1);   // mlp
            o.msg_q = ab.reserve_custom_f32(std::move(mq));

            static const char* kStreams[4] = {"attn", "k", "v", "mlp"};
            for (int s = 0; s < 4; ++s) {
                const std::string cp = p + "controllers." + kStreams[s] + ".";
                o.ctrl_down[s] = ab.reserve_bf16(cp + "down_weight", static_cast<int64_t>(meta_.gate_rank) * (2 * H));
                o.ctrl_gf[s] = ab.reserve_stacked_bf16(
                    {cp + "gain_weight", cp + "forget_weight"},
                    {static_cast<int64_t>(H) * meta_.gate_rank, static_cast<int64_t>(H) * meta_.gate_rank});
            }
        }

        o.router_gate = ab.reserve_bf16(p + "mlp.gate.weight", static_cast<int64_t>(meta_.n_routed_experts) * H);
        o.router_bias = ab.reserve_f32(p + "mlp.gate.bias", meta_.n_routed_experts);
    }

    if (!ab.materialize(index, dev_weights_, weight_bytes_, err)) {
        return {model::Status::Error, err};
    }

    auto ptr_bf16 = [&](uint64_t off) { return reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dev_weights_) + off); };
    auto ptr_f32 = [&](uint64_t off) { return reinterpret_cast<float*>(static_cast<uint8_t*>(dev_weights_) + off); };

    embed_norm_ = ptr_f32(off_embed_norm);
    output_norm_ = ptr_f32(off_out_norm);
    output_res_query_ = ptr_f32(off_out_query);
    lm_head_ = Bf16Matrix{ptr_bf16(off_lm_head), meta_.unpadded_vocab_size, H};

    layers_.resize(static_cast<size_t>(meta_.num_hidden_layers));
    for (int l = 0; l < meta_.num_hidden_layers; ++l) {
        LayerWeights& w = layers_[static_cast<size_t>(l)];
        const LayerOffsets& o = loffs[static_cast<size_t>(l)];
        w.layer_idx = l;
        w.is_local = meta_.is_local[static_cast<size_t>(l)] != 0;
        w.is_core = meta_.is_core_layer(l);
        w.is_mxfp8 = meta_.is_mxfp8_layer[static_cast<size_t>(l)] != 0;
        w.sub_idx = w.is_mxfp8 ? meta_.layer_to_mxfp8_idx[static_cast<size_t>(l)]
                               : meta_.layer_to_nvfp4_idx[static_cast<size_t>(l)];

        w.qkv_proj = w.is_local ? Bf16Matrix{ptr_bf16(o.q_side), q_side_rows + 2 * kv_dim, H} : Bf16Matrix{};
        w.q_side_proj = Bf16Matrix{ptr_bf16(o.q_side), q_side_rows, H};
        w.k_proj = Bf16Matrix{ptr_bf16(o.k_proj), kv_dim, H};
        w.v_proj = Bf16Matrix{ptr_bf16(o.v_proj), kv_dim, H};
        w.o_proj = Bf16Matrix{ptr_bf16(o.o_proj), H, q_dim};
        if (!w.is_local) {
            w.k_sconv_proj = Bf16Matrix{ptr_bf16(o.k_sconv_proj), n_kv * 4, H};
            w.v_sconv_proj = Bf16Matrix{ptr_bf16(o.v_sconv_proj), n_kv * 4, H};
        }
        w.attn_norm = ptr_f32(o.attn_norm);
        w.mlp_norm = ptr_f32(o.mlp_norm);
        w.q_scale = ptr_f32(o.q_scale);
        w.r_scale = ptr_f32(o.r_scale);
        w.rel_proj_t = ptr_f32(o.rel_proj_t);
        w.k_conv = ptr_f32(o.k_conv);
        w.v_conv = ptr_f32(o.v_conv);
        w.attn_post_conv = ptr_f32(o.attn_post_conv);
        w.mlp_post_conv = ptr_f32(o.mlp_post_conv);
        w.attn_res_query = (l > 0) ? ptr_f32(o.attn_res_q) : nullptr;
        w.mlp_res_query = ptr_f32(o.mlp_res_q);
        if (w.is_core) {
            w.msg_queries = ptr_f32(o.msg_q);
            for (int s = 0; s < 4; ++s) {
                w.ctrl_down[s] = Bf16Matrix{ptr_bf16(o.ctrl_down[s]), meta_.gate_rank, 2 * H};
                w.ctrl_gf[s] = Bf16Matrix{ptr_bf16(o.ctrl_gf[s]), 2 * H, meta_.gate_rank};
            }
        }
        w.router_gate = Bf16Matrix{ptr_bf16(o.router_gate), meta_.n_routed_experts, H};
        w.router_bias = ptr_f32(o.router_bias);
    }

    // 3. Configure expert layouts (GPU & CPU) with exact Inkling-2 SiTU softcaps (4.0 / 25.0).
    nvfp4_blob_bytes_ = direct_nvfp4_blob_bytes(meta_);
    nvfp4_layer_bytes_ = direct_nvfp4_layer_bytes(meta_);
    mxfp8_blob_bytes_ = direct_mxfp8_blob_bytes(meta_);
    mxfp8_layer_bytes_ = direct_mxfp8_layer_bytes(meta_);
    if (source_->nvfp4_arena) nvfp4_host_arena_ = source_->nvfp4_arena->data();
    if (source_->mxfp8_arena) mxfp8_host_arena_ = source_->mxfp8_arena->data();

    if (meta_.n_nvfp4_layers > 0) {
        gpu_nvfp4_layout_ = kernels::native_expert_layout(40, 40, H, meta_.intermediate_size);
        gpu_nvfp4_layout_.gate_softcap = meta_.mlp_gate_softcap;
        gpu_nvfp4_layout_.up_softcap = meta_.mlp_up_softcap;
        if (!kernels::cpu::native_fmt(40, 40, H, meta_.intermediate_size, cpu_nvfp4_fmt_, err)) {
            return {model::Status::Error, "inkling2: CPU NVFP4 fmt failed: " + err};
        }
        cpu_nvfp4_fmt_.gate_softcap = meta_.mlp_gate_softcap;
        cpu_nvfp4_fmt_.up_softcap = meta_.mlp_up_softcap;
    }
    if (meta_.n_mxfp8_layers > 0) {
        if (!kernels::cpu::native_fmt(46, 46, H, meta_.intermediate_size, cpu_mxfp8_fmt_, err)) {
            return {model::Status::Error, "inkling2: CPU MXFP8 fmt failed: " + err};
        }
        cpu_mxfp8_fmt_.gate_softcap = meta_.mlp_gate_softcap;
        cpu_mxfp8_fmt_.up_softcap = meta_.mlp_up_softcap;
    }

    moengine::log::info("moengine inkling2",
                        "loaded verbatim BF16/F32 VRAM backbone %.2f GiB + mapped BF16 embed %.2f GiB "
                        "(%d layers -> %d visits, %s KV, max_ctx=%lld)",
                        static_cast<double>(weight_bytes_) / static_cast<double>(1ull << 30),
                        static_cast<double>(embed_bytes_) / static_cast<double>(1ull << 30),
                        meta_.num_hidden_layers, meta_.num_visits(), kv_name(),
                        static_cast<long long>(max_ctx_));

    // 4. Optional DSpark drafter (mtp.safetensors) when --spec >= 2.
    spec_window_ = 1;
    if (req.spec >= 2 && meta_.mtp.present) {
        auto ds = std::make_unique<DsparkWeights>();
        std::string derr;
        if (!ds->load(source_->checkpoint->dir(), meta_, lm_head_, derr)) {
            return {model::Status::Error, derr};
        }
        spec_window_ = std::min(req.spec, ds->block_size);
        dspark_ = std::move(ds);
    }

    // 5. Optional inkling2v vision tower (`model.visual.*`, staged in host RAM, 0.00 GiB idle VRAM).
    vision_.reset();
    if (req.vision || req.vision_ssd) {
        if (!meta_.vision.present) {
            return {model::Status::Error, "inkling2: --vision requested, but config.json has no vision_config"};
        }
        auto vis = std::make_unique<InklingVisionEncoder>();
        std::string verr;
        if (!vis->stage(meta_, index, verr)) {
            return {model::Status::Error, verr};
        }
        vision_ = std::move(vis);
    }
    return {};
}

model::Result InklingModel::attach(const model::LoadRequest& req,
                                   std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const int n_sessions = std::max(1, req.sessions);
    sessions.clear();
    sessions.reserve(static_cast<size_t>(n_sessions));

    // Create sessions first so their base scratch & SWA rings are allocated before sizing elastic expert caches.
    InklingSession* owner = nullptr;
    for (int i = 0; i < n_sessions; ++i) {
        auto s = std::make_unique<InklingSession>(*this, max_ctx_);
        model::Result r = s->init(owner);
        if (!r.ok()) return r;
        if (i == 0) owner = s.get();
        sessions.push_back(std::move(s));
    }

    // Reserve elastic VMM expert caches (32 MiB chunked extents) for NVFP4 (L0..19) and MXFP8 (L20..23).
    // Leave generous initial headroom for scratch + KV (~1.5 GiB min when all experts fit, or vram_reserve_).
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return {model::Status::Error, "inkling2: cudaMemGetInfo failed in attach"};
    }

    const int max_fp4_slots = meta_.n_nvfp4_layers * meta_.n_routed_experts;
    const int max_mx8_slots = meta_.n_mxfp8_layers * meta_.n_routed_experts;
    const uint64_t full_fp4_bytes = static_cast<uint64_t>(max_fp4_slots) * nvfp4_blob_bytes_;
    const uint64_t full_mx8_bytes = static_cast<uint64_t>(max_mx8_slots) * mxfp8_blob_bytes_;

    // Reserve keep_free so KV and prefill scratch always have room on startup.  The old 1 GiB floor left
    // 512 MiB of the 8 GiB card unused for experts even though KV grows elastically; keep only the configured
    // reserve plus a small extent-rounding margin.
    const uint64_t startup_keep_free = std::max<uint64_t>(vram_reserve_, 512ull << 20);
    uint64_t avail_for_experts =
        (free_b > startup_keep_free + (64ull << 20)) ? (free_b - startup_keep_free - (64ull << 20)) : 0ull;

    if (diag_tier_vram_ == 0) {
        avail_for_experts = 0;
    } else if (diag_tier_vram_ > 0) {
        const uint64_t cap = static_cast<uint64_t>(diag_tier_vram_) * nvfp4_blob_bytes_;
        avail_for_experts = std::min(avail_for_experts, cap);
    }

    // Routing frequency is per physical layer, but the looped core layers (6..17) are visited THREE times per
    // token while prelude/coda layers are visited once.  A slot in a core layer therefore buys 3x the misses of a
    // prelude/coda slot (and ~2x an MXFP8 slot, whose blob is twice as large for the same one visit).  Allocate the
    // VRAM expert budget greedily by visits / blob-byte so the fixed 8 GiB holds the hottest per-byte layers.
    std::vector<int> visits_fp4(static_cast<size_t>(std::max(0, meta_.n_nvfp4_layers)), 0);
    std::vector<int> visits_mx8(static_cast<size_t>(std::max(0, meta_.n_mxfp8_layers)), 0);
    for (const LoopVisit& v : meta_.visits) {
        if (v.layer < 0 || v.layer >= meta_.num_hidden_layers) continue;
        if (meta_.is_mxfp8_layer[static_cast<size_t>(v.layer)]) {
            const int si = meta_.layer_to_mxfp8_idx[static_cast<size_t>(v.layer)];
            if (si >= 0 && si < static_cast<int>(visits_mx8.size())) ++visits_mx8[static_cast<size_t>(si)];
        } else {
            const int si = meta_.layer_to_nvfp4_idx[static_cast<size_t>(v.layer)];
            if (si >= 0 && si < static_cast<int>(visits_fp4.size())) ++visits_fp4[static_cast<size_t>(si)];
        }
    }
    for (int& v : visits_fp4) v = std::max(v, 1);
    for (int& v : visits_mx8) v = std::max(v, 1);

    // Shipped routing profile: within each physical layer the first experts are the hottest, so fill each
    // layer's cache slots in profile order instead of expert id order (huge hit-rate gain when routing is skewed).
    std::vector<std::vector<int>> order_fp4(visits_fp4.size());
    std::vector<std::vector<int>> order_mx8(visits_mx8.size());
    struct ProfileEntry { bool mx; int sub; int expert; };
    std::vector<ProfileEntry> profile_seq;
    bool have_profile = false;
    {
        const std::string pp = moengine::platform::install_root() + "/data/profiles/inkling2-24x128.prof";
        uint64_t pb = 0;
        if (moengine::platform::file_size(pp, pb) && pb > 0) {
            std::vector<std::pair<int32_t, int32_t>> ranked;
            int64_t pslots = 0;
            std::string perr;
            if (moengine::core::read_expert_profile(core::FileRange{pp, 0, pb}, meta_.num_hidden_layers,
                                                    meta_.n_routed_experts, ranked, pslots, perr)) {
                have_profile = true;
                std::vector<std::vector<uint8_t>> seen_fp4(order_fp4.size(), std::vector<uint8_t>(meta_.n_routed_experts, 0));
                std::vector<std::vector<uint8_t>> seen_mx8(order_mx8.size(), std::vector<uint8_t>(meta_.n_routed_experts, 0));
                for (const auto& [l, e] : ranked) {
                    if (l < 0 || l >= meta_.num_hidden_layers || e < 0 || e >= meta_.n_routed_experts) continue;
                    if (meta_.is_mxfp8_layer[static_cast<size_t>(l)]) {
                        const int si = meta_.layer_to_mxfp8_idx[static_cast<size_t>(l)];
                        if (si >= 0 && si < static_cast<int>(order_mx8.size()) && !seen_mx8[static_cast<size_t>(si)][static_cast<size_t>(e)]) {
                            seen_mx8[static_cast<size_t>(si)][static_cast<size_t>(e)] = 1;
                            order_mx8[static_cast<size_t>(si)].push_back(e);
                            profile_seq.push_back(ProfileEntry{true, si, e});
                        }
                    } else {
                        const int si = meta_.layer_to_nvfp4_idx[static_cast<size_t>(l)];
                        if (si >= 0 && si < static_cast<int>(order_fp4.size()) && !seen_fp4[static_cast<size_t>(si)][static_cast<size_t>(e)]) {
                            seen_fp4[static_cast<size_t>(si)][static_cast<size_t>(e)] = 1;
                            order_fp4[static_cast<size_t>(si)].push_back(e);
                            profile_seq.push_back(ProfileEntry{false, si, e});
                        }
                    }
                }
                moengine::log::info("moengine inkling2", "expert profile %s: %zu ranked pairs", pp.c_str(), ranked.size());
            } else {
                moengine::log::warn("moengine inkling2", "expert profile %s not used: %s", pp.c_str(), perr.c_str());
            }
        }
    }
    auto expert_at = [&](const std::vector<std::vector<int>>& order, int sub, int idx) -> int {
        if (have_profile && sub >= 0 && sub < static_cast<int>(order.size()) &&
            idx >= 0 && idx < static_cast<int>(order[static_cast<size_t>(sub)].size()))
            return order[static_cast<size_t>(sub)][static_cast<size_t>(idx)];
        return idx < meta_.n_routed_experts ? idx : -1;
    };

    struct ExpertLayerCand {
        bool mx = false;
        int sub = 0;
        int visits = 1;
        uint64_t blob = 0;
        double ratio = 0.0;
    };
    std::vector<ExpertLayerCand> cands;
    for (int i = 0; i < meta_.n_nvfp4_layers; ++i) {
        const uint64_t b = nvfp4_blob_bytes_;
        cands.push_back(ExpertLayerCand{false, i, visits_fp4[static_cast<size_t>(i)], b,
                                        b ? (double) visits_fp4[static_cast<size_t>(i)] / (double) b : 0.0});
    }
    for (int i = 0; i < meta_.n_mxfp8_layers; ++i) {
        const uint64_t b = mxfp8_blob_bytes_;
        cands.push_back(ExpertLayerCand{true, i, visits_mx8[static_cast<size_t>(i)], b,
                                        b ? (double) visits_mx8[static_cast<size_t>(i)] / (double) b : 0.0});
    }
    std::sort(cands.begin(), cands.end(), [](const ExpertLayerCand& a, const ExpertLayerCand& b) {
        if (a.ratio != b.ratio) return a.ratio > b.ratio;
        return a.blob < b.blob;
    });

    uint64_t want_fp4 = 0, want_mx8 = 0;
    std::vector<std::pair<int, int>> selected_fp4, selected_mx8;   // (sub layer, expert) in placement order
    if (have_profile && !profile_seq.empty()) {
        // The shipped profile ranks all physical-layer experts by measured routing frequency.  Select the hottest
        // pairs that fit the byte budget directly (the core-loop layers naturally dominate because their lookups are
        // 3x, but a few very hot prelude/coda/MXFP8 experts join them).
        std::vector<int> cap_fp4(visits_fp4.size(), 0), cap_mx8(visits_mx8.size(), 0);
        uint64_t budget = avail_for_experts;
        for (const ProfileEntry& pe : profile_seq) {
            const uint64_t blob = pe.mx ? mxfp8_blob_bytes_ : nvfp4_blob_bytes_;
            if (blob == 0 || budget < blob) continue;
            int& cap = pe.mx ? cap_mx8[static_cast<size_t>(pe.sub)] : cap_fp4[static_cast<size_t>(pe.sub)];
            if (cap >= meta_.n_routed_experts) continue;
            ++cap;
            budget -= blob;
            if (pe.mx) {
                want_mx8 += blob;
                selected_mx8.emplace_back(pe.sub, pe.expert);
            } else {
                want_fp4 += blob;
                selected_fp4.emplace_back(pe.sub, pe.expert);
            }
        }
    } else {
        uint64_t budget = avail_for_experts;
        size_t i = 0;
        while (i < cands.size() && budget > 0) {
            size_t j = i + 1;
            while (j < cands.size() && std::fabs(cands[j].ratio - cands[i].ratio) <= 1e-12) ++j;
            bool progressed = true;
            while (progressed) {
                progressed = false;
                for (size_t k = i; k < j; ++k) {
                    ExpertLayerCand& c = cands[k];
                    if (c.blob == 0 || budget < c.blob) continue;
                    budget -= c.blob;
                    if (c.mx) want_mx8 += c.blob;
                    else want_fp4 += c.blob;
                    progressed = true;
                }
            }
            i = j;
        }
    }

    std::string err;
    auto drain_cb = [this]() {
        wait_dma_host();
        wait_compute_read();
    };

    if (max_fp4_slots > 0) {
        const uint64_t fp4_ext = direct_nvfp4_extent_step(meta_);
        const uint64_t va_bytes = align_up(full_fp4_bytes, fp4_ext);
        if (!nvfp4_vram_.open(va_bytes, err, /*step_granules=*/1)) {
            return {model::Status::Error, "inkling2: NVFP4 VMM open failed: " + err};
        }
        if (want_fp4 > 0) {
            core::ensure_chunked_vram(nvfp4_vram_, want_fp4, vram_reserve_, err, fp4_ext);
        }
        const int active_slots = static_cast<int>(nvfp4_vram_.backed() / nvfp4_blob_bytes_);
        const int min_slots = std::min(active_slots,
                                       static_cast<int>((expert_cache_min_bytes_ * 3 / 4) / nvfp4_blob_bytes_));
        nvfp4_cache_.init(core::ElasticExpertCacheConfig{
            .vram_base = static_cast<uint8_t*>(nvfp4_vram_.data()),
            .blob_bytes = nvfp4_blob_bytes_,
            .max_slots = active_slots,
            .min_slots = min_slots,
            .num_moe_layers = meta_.n_nvfp4_layers,
            .num_experts = meta_.n_routed_experts,
            .extent_step = fp4_ext,
            .allocate_device_table = true,
        });
        nvfp4_cache_.set_drain_hook(drain_cb);
        if (active_slots > 0 && nvfp4_host_arena_) {
            bool prewarmed = false;
            if (!req.expert_profile.empty()) {
                const std::vector<float> weights(static_cast<size_t>(meta_.n_nvfp4_layers), 1.0f);
                int placed = 0;
                std::string perr;
                if (nvfp4_cache_.prewarm_profile(req.expert_profile, weights, meta_.num_experts_per_tok,
                                                 nvfp4_host_arena_, nvfp4_layer_bytes_, dma_stream_, placed, perr)) {
                    prewarmed = true;
                    moengine::log::info("moengine inkling2", "expert profile (NVFP4): %s (%d experts placed)",
                                        req.expert_profile.c_str(), placed);
                } else {
                    moengine::log::warn("moengine inkling2",
                                        "NVFP4 expert profile %s could not be used (%s); warming by shipped profile",
                                        req.expert_profile.c_str(), perr.empty() ? "invalid" : perr.c_str());
                }
            }
            if (!prewarmed) {
            std::vector<int> filled(visits_fp4.size(), 0);
            int placed_done = 0;
            if (!selected_fp4.empty()) {
                for (const auto& se : selected_fp4) {
                    if (placed_done >= active_slots) break;
                    if (nvfp4_cache_.fetch(se.first, se.second, nvfp4_host_arena_, nvfp4_layer_bytes_, dma_stream_)) {
                        ++filled[static_cast<size_t>(se.first)];
                        ++placed_done;
                    }
                }
                // Extent rounding can provide a few extra slots: fill them by the visit-weighted fallback.
                while (placed_done < active_slots) {
                    int best = -1, best_visits = -1, best_filled = INT32_MAX;
                    for (int i = 0; i < static_cast<int>(visits_fp4.size()); ++i) {
                        if (filled[static_cast<size_t>(i)] >= meta_.n_routed_experts) continue;
                        if (visits_fp4[static_cast<size_t>(i)] > best_visits ||
                            (visits_fp4[static_cast<size_t>(i)] == best_visits &&
                             filled[static_cast<size_t>(i)] < best_filled)) {
                            best = i;
                            best_visits = visits_fp4[static_cast<size_t>(i)];
                            best_filled = filled[static_cast<size_t>(i)];
                        }
                    }
                    if (best < 0) break;
                    const int e = expert_at(order_fp4, best, filled[static_cast<size_t>(best)]);
                    if (e >= 0 && nvfp4_cache_.fetch(best, e, nvfp4_host_arena_, nvfp4_layer_bytes_, dma_stream_))
                        ++filled[static_cast<size_t>(best)];
                    else
                        break;
                    ++placed_done;
                }
            } else {
                for (int placed = 0; placed < active_slots; ++placed) {
                    int best = -1, best_visits = -1, best_filled = INT32_MAX;
                    for (int i = 0; i < static_cast<int>(visits_fp4.size()); ++i) {
                        if (filled[static_cast<size_t>(i)] >= meta_.n_routed_experts) continue;
                        if (visits_fp4[static_cast<size_t>(i)] > best_visits ||
                            (visits_fp4[static_cast<size_t>(i)] == best_visits &&
                             filled[static_cast<size_t>(i)] < best_filled)) {
                            best = i;
                            best_visits = visits_fp4[static_cast<size_t>(i)];
                            best_filled = filled[static_cast<size_t>(i)];
                        }
                    }
                    if (best < 0) break;
                    const int e = expert_at(order_fp4, best, filled[static_cast<size_t>(best)]);
                    if (e >= 0 && nvfp4_cache_.fetch(best, e, nvfp4_host_arena_, nvfp4_layer_bytes_, dma_stream_))
                        ++filled[static_cast<size_t>(best)];
                    else
                        break;
                }
            }
            }
        }
        nvfp4_cache_.sync_device_table(dma_stream_);
    }

    if (max_mx8_slots > 0) {
        const uint64_t mx8_ext = direct_mxfp8_extent_step(meta_);
        const uint64_t va_bytes = align_up(full_mx8_bytes, mx8_ext);
        if (!mxfp8_vram_.open(va_bytes, err, /*step_granules=*/1)) {
            return {model::Status::Error, "inkling2: MXFP8 VMM open failed: " + err};
        }
        if (want_mx8 > 0) {
            core::ensure_chunked_vram(mxfp8_vram_, want_mx8, vram_reserve_, err, mx8_ext);
        }
        const int active_slots = static_cast<int>(mxfp8_vram_.backed() / mxfp8_blob_bytes_);
        const int min_slots = std::min(active_slots,
                                       static_cast<int>((expert_cache_min_bytes_ / 4) / mxfp8_blob_bytes_));
        mxfp8_cache_.init(core::ElasticExpertCacheConfig{
            .vram_base = static_cast<uint8_t*>(mxfp8_vram_.data()),
            .blob_bytes = mxfp8_blob_bytes_,
            .max_slots = active_slots,
            .min_slots = min_slots,
            .num_moe_layers = meta_.n_mxfp8_layers,
            .num_experts = meta_.n_routed_experts,
            .extent_step = mx8_ext,
            .allocate_device_table = true,
        });
        mxfp8_cache_.set_drain_hook(drain_cb);
        if (active_slots > 0 && mxfp8_host_arena_) {
            bool prewarmed = false;
            if (!req.expert_profile.empty()) {
                const std::string mx8_path = req.expert_profile + ".mxfp8";
                const std::vector<float> weights(static_cast<size_t>(meta_.n_mxfp8_layers), 1.0f);
                int placed = 0;
                std::string perr;
                if (mxfp8_cache_.prewarm_profile(mx8_path, weights, meta_.num_experts_per_tok,
                                                 mxfp8_host_arena_, mxfp8_layer_bytes_, dma_stream_, placed, perr)) {
                    prewarmed = true;
                    moengine::log::info("moengine inkling2", "expert profile (MXFP8): %s (%d experts placed)",
                                        mx8_path.c_str(), placed);
                } else {
                    moengine::log::warn("moengine inkling2",
                                        "MXFP8 expert profile %s could not be used (%s); warming by shipped profile",
                                        mx8_path.c_str(), perr.empty() ? "invalid" : perr.c_str());
                }
            }
            if (!prewarmed) {
            std::vector<int> filled(visits_mx8.size(), 0);
            int placed_done = 0;
            if (!selected_mx8.empty()) {
                for (const auto& se : selected_mx8) {
                    if (placed_done >= active_slots) break;
                    if (mxfp8_cache_.fetch(se.first, se.second, mxfp8_host_arena_, mxfp8_layer_bytes_, dma_stream_)) {
                        ++filled[static_cast<size_t>(se.first)];
                        ++placed_done;
                    }
                }
                while (placed_done < active_slots) {
                    int best = -1, best_visits = -1, best_filled = INT32_MAX;
                    for (int i = 0; i < static_cast<int>(visits_mx8.size()); ++i) {
                        if (filled[static_cast<size_t>(i)] >= meta_.n_routed_experts) continue;
                        if (visits_mx8[static_cast<size_t>(i)] > best_visits ||
                            (visits_mx8[static_cast<size_t>(i)] == best_visits &&
                             filled[static_cast<size_t>(i)] < best_filled)) {
                            best = i;
                            best_visits = visits_mx8[static_cast<size_t>(i)];
                            best_filled = filled[static_cast<size_t>(i)];
                        }
                    }
                    if (best < 0) break;
                    const int e = expert_at(order_mx8, best, filled[static_cast<size_t>(best)]);
                    if (e >= 0 && mxfp8_cache_.fetch(best, e, mxfp8_host_arena_, mxfp8_layer_bytes_, dma_stream_))
                        ++filled[static_cast<size_t>(best)];
                    else
                        break;
                    ++placed_done;
                }
            } else {
                for (int placed = 0; placed < active_slots; ++placed) {
                    int best = -1, best_visits = -1, best_filled = INT32_MAX;
                    for (int i = 0; i < static_cast<int>(visits_mx8.size()); ++i) {
                        if (filled[static_cast<size_t>(i)] >= meta_.n_routed_experts) continue;
                        if (visits_mx8[static_cast<size_t>(i)] > best_visits ||
                            (visits_mx8[static_cast<size_t>(i)] == best_visits &&
                             filled[static_cast<size_t>(i)] < best_filled)) {
                            best = i;
                            best_visits = visits_mx8[static_cast<size_t>(i)];
                            best_filled = filled[static_cast<size_t>(i)];
                        }
                    }
                    if (best < 0) break;
                    const int e = expert_at(order_mx8, best, filled[static_cast<size_t>(best)]);
                    if (e >= 0 && mxfp8_cache_.fetch(best, e, mxfp8_host_arena_, mxfp8_layer_bytes_, dma_stream_))
                        ++filled[static_cast<size_t>(best)];
                    else
                        break;
                }
            }
            }
        }
        mxfp8_cache_.sync_device_table(dma_stream_);
    }

    wait_dma_host();
    moengine::log::info("moengine inkling2",
                        "elastic expert caches ready: NVFP4 %d/%d slots (%.2f GiB), MXFP8 %d/%d slots (%.2f GiB), "
                        "all_resident=%s",
                        nvfp4_cache_.resident_slots(), max_fp4_slots,
                        static_cast<double>(nvfp4_vram_.backed()) / static_cast<double>(1ull << 30),
                        mxfp8_cache_.resident_slots(), max_mx8_slots,
                        static_cast<double>(mxfp8_vram_.backed()) / static_cast<double>(1ull << 30),
                        all_experts_resident() ? "yes" : "no");
    return {};
}

bool InklingModel::lend_vram_for_kv(uint64_t need_bytes, bool allow_below_min) {
    if (need_bytes == 0) return true;
    uint64_t freed = 0;
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        // Shed from NVFP4 cache first (smaller per-slot CPU miss cost than MXFP8).
        if (meta_.n_nvfp4_layers > 0 && nvfp4_vram_.backed() > 0) {
            const uint64_t before = nvfp4_vram_.backed();
            nvfp4_cache_.shrink_by_bytes(need_bytes, nvfp4_vram_, allow_below_min);
            freed += (before - nvfp4_vram_.backed());
            nvfp4_cache_.sync_device_table(dma_stream_);
        }
        if (freed < need_bytes && meta_.n_mxfp8_layers > 0 && mxfp8_vram_.backed() > 0) {
            const uint64_t before = mxfp8_vram_.backed();
            mxfp8_cache_.shrink_by_bytes(need_bytes - freed, mxfp8_vram_, allow_below_min);
            freed += (before - mxfp8_vram_.backed());
            mxfp8_cache_.sync_device_table(dma_stream_);
        }
        wait_dma_host();
    }
    if (freed > 0) invalidate_graphs();
    return freed >= need_bytes;
}

void InklingModel::regrow_expert_caches() {
    if (asleep_ || diag_tier_vram_ == 0) return;
    bool changed = false;
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        if (meta_.n_mxfp8_layers > 0 && mxfp8_cache_.active_slots() < mxfp8_cache_.max_slots()) {
            const int before = mxfp8_cache_.active_slots();
            mxfp8_cache_.regrow(mxfp8_vram_, vram_reserve_);
            if (mxfp8_host_arena_) mxfp8_cache_.restore_shed(mxfp8_host_arena_, mxfp8_layer_bytes_, dma_stream_);
            mxfp8_cache_.sync_device_table(dma_stream_);
            if (mxfp8_cache_.active_slots() != before) changed = true;
        }
        if (meta_.n_nvfp4_layers > 0 && nvfp4_cache_.active_slots() < nvfp4_cache_.max_slots()) {
            const int before = nvfp4_cache_.active_slots();
            nvfp4_cache_.regrow(nvfp4_vram_, vram_reserve_);
            if (nvfp4_host_arena_) nvfp4_cache_.restore_shed(nvfp4_host_arena_, nvfp4_layer_bytes_, dma_stream_);
            nvfp4_cache_.sync_device_table(dma_stream_);
            if (nvfp4_cache_.active_slots() != before) changed = true;
        }
        wait_dma_host();
    }
    if (changed) invalidate_graphs();
}

model::Result InklingModel::set_low_memory(bool low, int64_t& expert_slots) {
    invalidate_graphs();
    std::lock_guard<std::mutex> lk(cache_mu_);
    asleep_ = low;
    if (low) {
        if (meta_.n_nvfp4_layers > 0) {
            nvfp4_cache_.drain_all(nvfp4_vram_);
            nvfp4_cache_.sync_device_table(dma_stream_);
        }
        if (meta_.n_mxfp8_layers > 0) {
            mxfp8_cache_.drain_all(mxfp8_vram_);
            mxfp8_cache_.sync_device_table(dma_stream_);
        }
        wait_dma_host();
    } else if (diag_tier_vram_ != 0) {
        if (meta_.n_mxfp8_layers > 0) {
            mxfp8_cache_.regrow(mxfp8_vram_, vram_reserve_);
            if (mxfp8_host_arena_) {
                mxfp8_cache_.restore_shed(mxfp8_host_arena_, mxfp8_layer_bytes_, dma_stream_);
                if (mxfp8_cache_.resident_slots() < mxfp8_cache_.active_slots()) {
                    mxfp8_cache_.prewarm_default(mxfp8_host_arena_, mxfp8_layer_bytes_, dma_stream_);
                }
            }
            mxfp8_cache_.sync_device_table(dma_stream_);
        }
        if (meta_.n_nvfp4_layers > 0) {
            nvfp4_cache_.regrow(nvfp4_vram_, vram_reserve_);
            if (nvfp4_host_arena_) {
                nvfp4_cache_.restore_shed(nvfp4_host_arena_, nvfp4_layer_bytes_, dma_stream_);
                if (nvfp4_cache_.resident_slots() < nvfp4_cache_.active_slots()) {
                    nvfp4_cache_.prewarm_default(nvfp4_host_arena_, nvfp4_layer_bytes_, dma_stream_);
                }
            }
            nvfp4_cache_.sync_device_table(dma_stream_);
        }
        wait_dma_host();
    }
    expert_slots = static_cast<int64_t>(nvfp4_cache_.active_slots()) + static_cast<int64_t>(mxfp8_cache_.active_slots());
    return {};
}

model::Result InklingModel::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    vram_reserve_ = std::max<uint64_t>(256ull << 20, static_cast<uint64_t>(std::max<int64_t>(0, mib)) << 20);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        if (free_b < vram_reserve_) {
            lend_vram_for_kv(vram_reserve_ - free_b, /*allow_below_min=*/true);
        } else {
            regrow_expert_caches();
        }
    }
    expert_slots = static_cast<int64_t>(nvfp4_cache_.active_slots()) + static_cast<int64_t>(mxfp8_cache_.active_slots());
    return {};
}

}  // namespace moengine::models::inkling2
