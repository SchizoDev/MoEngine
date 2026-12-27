// src/models/hy4flash/direct_checkpoint.cpp - Direct .safetensors loader for Hy4.1-flash NVFP4 checkpoints.
#include "moengine/models/hy4flash/direct_checkpoint.hpp"

#include "moengine/safetensors/quant_pack.hpp"
#include "moengine/safetensors/quant_schema.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <set>
#include <thread>

namespace moengine::models::hy4flash {
namespace {

namespace st = moengine::safetensors;

std::shared_ptr<const std::vector<uint8_t>> bytes_of(const std::string& s) {
    return std::make_shared<const std::vector<uint8_t>>(s.begin(), s.end());
}

struct ExpertTask {
    int moe_idx = 0;
    int layer_idx = 0;
    int expert_id = 0;
    int shard_hint = 0;
    uint64_t offset_hint = 0;
    st::ResolvedModule gate;
    st::ResolvedModule up;
    st::ResolvedModule down;
};

bool read_f32_scalar(const st::ShardIndex& index, const std::string& name, float& out, std::string& err) {
    std::string shard_path;
    const st::TensorEntry* e = index.find(name, &shard_path);
    if (!e) {
        err = "hy4flash: missing scalar tensor '" + name + "'";
        return false;
    }
    if (e->dtype == st::Dtype::F32 && e->nbytes() == 4) {
        if (!st::stream_tensor_dontneed(shard_path, e->file_offset, 4, &out, err)) return false;
        return true;
    }
    if (e->dtype == st::Dtype::BF16 && e->nbytes() == 2) {
        uint16_t h = 0;
        if (!st::stream_tensor_dontneed(shard_path, e->file_offset, 2, &h, err)) return false;
        out = st::bf16_to_f32(h);
        return true;
    }
    err = "hy4flash: unexpected scalar dtype/size for '" + name + "'";
    return false;
}

bool repack_nvfp4_proj(const st::ShardIndex& index, const st::ResolvedModule& rm, int rows, int cols,
                       uint8_t* dst, float& out_scale, std::vector<uint8_t>& codes_buf,
                       std::vector<uint8_t>& scales_buf, std::string& err) {
    if (rm.kind != st::ModuleWeightKind::Nvfp4) {
        err = "hy4flash: routed expert '" + rm.prefix + "' is " + st::module_weight_kind_name(rm.kind) +
              ", expected NVFP4 (zero on-load PTQ policy)";
        return false;
    }
    std::string w_path, s_path;
    const st::TensorEntry* ew = index.find(rm.weight_tensor, &w_path);
    const st::TensorEntry* es = index.find(rm.weight_scale_tensor, &s_path);
    if (!ew || !es) {
        err = "hy4flash: missing NVFP4 tensors for '" + rm.prefix + "'";
        return false;
    }
    const size_t want_w = static_cast<size_t>(rows) * static_cast<size_t>(cols / 2);
    const size_t want_s = static_cast<size_t>(rows) * static_cast<size_t>(cols / st::kNvfp4Sub);
    if (ew->nbytes() != want_w || es->nbytes() != want_s) {
        err = "hy4flash: NVFP4 byte-size mismatch on '" + rm.prefix + "'";
        return false;
    }
    codes_buf.resize(want_w);
    scales_buf.resize(want_s);
    if (!st::stream_tensor_dontneed(w_path, ew->file_offset, want_w, codes_buf.data(), err)) return false;
    if (!st::stream_tensor_dontneed(s_path, es->file_offset, want_s, scales_buf.data(), err)) return false;

    const uint64_t rb = st::nvfp4_row_bytes(cols);
    for (int r = 0; r < rows; ++r) {
        st::nvfp4_repack_row(codes_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(cols / 2),
                             scales_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(cols / st::kNvfp4Sub),
                             cols, dst + static_cast<uint64_t>(r) * rb);
    }

    float raw_s = 0.0f;
    if (!read_f32_scalar(index, rm.global_scale_tensor, raw_s, err)) return false;
    if (!st::canonicalize_global_scale(raw_s, rm.global_scale_is_inverted, out_scale, err)) return false;
    if (!std::isfinite(out_scale) || out_scale <= 0.0f) {
        err = "hy4flash: non-finite/non-positive global scale on '" + rm.prefix + "'";
        return false;
    }
    return true;
}

}  // namespace

namespace {

// Must match kernels::moe::tail_offset / kernels::moe::blob_bytes in src/kernels/cuda/moe_ffn.cu.
constexpr uint64_t nvfp4_tail_offset(int hidden, int ff) {
    return 2ull * static_cast<uint64_t>(ff) * static_cast<uint64_t>(hidden / 64) * 36ull +
           static_cast<uint64_t>(hidden) * static_cast<uint64_t>(ff / 64) * 36ull;
}

constexpr uint64_t nvfp4_blob_bytes(int hidden, int ff) {
    return (nvfp4_tail_offset(hidden, ff) + 16ull + 143ull) / 144ull * 144ull;
}

}  // namespace

uint64_t direct_expert_blob_bytes(const Hy4Meta& meta) {
    return nvfp4_blob_bytes(meta.routed_expert_hidden_size, meta.moe_intermediate_size);
}

uint64_t direct_expert_layer_bytes(const Hy4Meta& meta) {
    return static_cast<uint64_t>(meta.n_routed_experts) * direct_expert_blob_bytes(meta);
}

uint64_t direct_expert_arena_bytes(const Hy4Meta& meta) {
    return static_cast<uint64_t>(meta.n_moe_layers) * direct_expert_layer_bytes(meta);
}

std::vector<uint64_t> direct_expert_layer_bounds(const Hy4Meta& meta) {
    std::vector<uint64_t> bounds;
    bounds.reserve(static_cast<size_t>(meta.n_moe_layers) + 1);
    const uint64_t lb = direct_expert_layer_bytes(meta);
    for (int i = 0; i <= meta.n_moe_layers; ++i) bounds.push_back(static_cast<uint64_t>(i) * lb);
    return bounds;
}

bool build_direct_experts(const st::ShardIndex& index, const Hy4Meta& meta, uint8_t* arena,
                          uint64_t arena_bytes, int threads, DirectExpertsReport& report, std::string& err,
                          const std::vector<uint8_t>* layer_mask, std::vector<uint8_t>* completed_layers) {
    report = {};
    if (completed_layers) completed_layers->assign(static_cast<size_t>(meta.n_moe_layers), 0);
    if (meta.n_moe_layers == 0) return true;

    const uint64_t need = direct_expert_arena_bytes(meta);
    if (!arena || arena_bytes < need) {
        err = "hy4flash: expert arena too small (" + std::to_string(arena_bytes) + " < " + std::to_string(need) + ")";
        return false;
    }

    const int latent = meta.routed_expert_hidden_size;
    const int ff = meta.moe_intermediate_size;
    const uint64_t blob_b = direct_expert_blob_bytes(meta);
    const uint64_t layer_b = direct_expert_layer_bytes(meta);
    const uint64_t gu_bytes = static_cast<uint64_t>(ff) * st::nvfp4_row_bytes(latent);
    const uint64_t down_bytes = static_cast<uint64_t>(latent) * st::nvfp4_row_bytes(ff);
    const uint64_t tail_off = nvfp4_tail_offset(latent, ff);

    std::vector<ExpertTask> tasks;
    tasks.reserve(static_cast<size_t>(meta.n_moe_layers) * static_cast<size_t>(meta.n_routed_experts));

    for (int layer = 0; layer < meta.num_hidden_layers; ++layer) {
        const int moe_idx = meta.layer_to_moe_idx[static_cast<size_t>(layer)];
        if (moe_idx < 0) continue;
        if (layer_mask && static_cast<size_t>(moe_idx) < layer_mask->size() && (*layer_mask)[static_cast<size_t>(moe_idx)] == 0) {
            continue;
        }
        const std::string lp = "model.layers." + std::to_string(layer) + ".mlp.experts.";
        for (int e = 0; e < meta.n_routed_experts; ++e) {
            ExpertTask t;
            t.moe_idx = moe_idx;
            t.layer_idx = layer;
            t.expert_id = e;
            const std::string ep = lp + std::to_string(e);
            if (!st::resolve_module_quant(meta.quant, index, ep + ".gate_proj", t.gate, err) ||
                !st::resolve_module_quant(meta.quant, index, ep + ".up_proj", t.up, err) ||
                !st::resolve_module_quant(meta.quant, index, ep + ".down_proj", t.down, err)) {
                return false;
            }
            if (auto it = index.tensor_to_shard.find(t.gate.weight_tensor); it != index.tensor_to_shard.end()) {
                t.shard_hint = static_cast<int>(it->second);
            }
            if (const st::TensorEntry* ew = index.find(t.gate.weight_tensor)) {
                t.offset_hint = ew->file_offset;
            }
            tasks.push_back(std::move(t));
        }
    }

    // Sort by (shard, file_offset) so worker threads read sequentially across shards instead of random seeking.
    std::sort(tasks.begin(), tasks.end(), [](const ExpertTask& a, const ExpertTask& b) {
        if (a.shard_hint != b.shard_hint) return a.shard_hint < b.shard_hint;
        return a.offset_hint < b.offset_hint;
    });

    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;
    std::vector<std::atomic<int>> layer_done(static_cast<size_t>(meta.n_moe_layers));
    for (auto& c : layer_done) c.store(0, std::memory_order_relaxed);

    const int n_threads = std::max(1, std::min<int>(threads > 0 ? threads : 12, static_cast<int>(tasks.size())));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));

    for (int w = 0; w < n_threads; ++w) {
        workers.emplace_back([&]() {
            std::vector<uint8_t> codes_buf, scales_buf;
            std::string lerr;
            for (;;) {
                if (failed.load(std::memory_order_acquire)) break;
                const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= tasks.size()) break;
                const ExpertTask& t = tasks[i];
                uint8_t* blob = arena + static_cast<uint64_t>(t.moe_idx) * layer_b +
                                static_cast<uint64_t>(t.expert_id) * blob_b;
                float tail[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (!repack_nvfp4_proj(index, t.gate, ff, latent, blob, tail[0], codes_buf, scales_buf, lerr) ||
                    !repack_nvfp4_proj(index, t.up, ff, latent, blob + gu_bytes, tail[1], codes_buf, scales_buf, lerr) ||
                    !repack_nvfp4_proj(index, t.down, latent, ff, blob + 2 * gu_bytes, tail[2], codes_buf, scales_buf, lerr)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_err.empty()) first_err = lerr;
                    failed.store(true, std::memory_order_release);
                    break;
                }
                const uint64_t payload_end = 2 * gu_bytes + down_bytes;
                if (tail_off > payload_end) std::memset(blob + payload_end, 0, static_cast<size_t>(tail_off - payload_end));
                std::memcpy(blob + tail_off, tail, sizeof(tail));
                if (blob_b > tail_off + sizeof(tail)) {
                    std::memset(blob + tail_off + sizeof(tail), 0, static_cast<size_t>(blob_b - (tail_off + sizeof(tail))));
                }
                layer_done[static_cast<size_t>(t.moe_idx)].fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : workers) th.join();

    if (completed_layers) {
        for (int m = 0; m < meta.n_moe_layers; ++m) {
            if (layer_done[static_cast<size_t>(m)].load(std::memory_order_relaxed) == meta.n_routed_experts) {
                (*completed_layers)[static_cast<size_t>(m)] = 1;
            }
        }
    }

    if (failed.load(std::memory_order_acquire)) {
        err = first_err.empty() ? "hy4flash: expert repacking failed" : first_err;
        return false;
    }

    const auto t1 = std::chrono::steady_clock::now();
    report.experts = static_cast<int64_t>(tasks.size());
    report.bytes = static_cast<uint64_t>(tasks.size()) * blob_b;
    report.seconds = std::chrono::duration<double>(t1 - t0).count();
    return true;
}

bool DirectCheckpoint::open(const std::string& dir, const DirectOptions& opts, std::string& err) {
    dir_ = dir;
    if (!meta_.load(dir, err)) return false;
    if (std::string bad = meta_.validate(); !bad.empty()) {
        err = "hy4flash: config.json: " + bad;
        return false;
    }
    if (!index_.open(dir, err)) return false;

    // Verify 1-indexed config.json engram_layer_ids == [L + 1 for L in safetensors_engram_layers].
    std::set<int> st_engram_layers;
    for (int l = 0; l < meta_.num_hidden_layers; ++l) {
        const std::string tname = "model.layers." + std::to_string(l) + ".engram_layer.multi_head_embedding.embedding.weight";
        if (index_.contains(tname)) st_engram_layers.insert(l);
    }
    std::set<int> cfg_engram_layers;
    for (const auto& ec : meta_.engram_layers) cfg_engram_layers.insert(ec.layer_idx_0based);
    if (st_engram_layers != cfg_engram_layers) {
        err = "hy4flash: config.json engram_layer_ids (1-indexed) does not match .safetensors engram_layer.* tensors";
        return false;
    }
    for (int ei = 0; ei < static_cast<int>(meta_.engram_layers.size()); ++ei) {
        std::vector<ngram::PleShardExtent> exts;
        if (!engram_extents(ei, exts, err)) return false;
    }

    // Tokenizer metadata for serve/ & CLI tokenizer.
    safetensors::TokenizerSpec tspec;
    tspec.vocab_size = meta_.vocab_size;
    tspec.eos_hint = meta_.eos_token_id;
    tspec.pre = "hy_v4";
    tspec.pre_ignore_merges = "hy_v4";
    tspec.byte_fallback = false;
    std::string tok_err;
    const bool have_tok = tok_.load(dir, tspec, tok_err);

    if (opts.expert_arena != nullptr && meta_.n_moe_layers > 0) {
        if (!build_direct_experts(index_, meta_, opts.expert_arena, opts.expert_arena_bytes, opts.threads,
                                  experts_report_, err)) {
            return false;
        }
    }

    // Minimal virtual ModelFile metadata (no weight GGUF synthesis).
    std::map<std::string, MetaValue> kv;
    kv["general.architecture"] = st::meta_string(kArch);
    kv["general.name"] = st::meta_string(std::filesystem::path(dir).filename().string());
    kv["hy4flash.block_count"] = st::meta_i32(meta_.num_hidden_layers);
    kv["hy4flash.embedding_length"] = st::meta_i32(meta_.hidden_size);
    kv["hy4flash.context_length"] = st::meta_i32(meta_.max_position_embeddings);
    kv["hy4flash.vocab_size"] = st::meta_i32(meta_.vocab_size);
    kv["hy4flash.expert_count"] = st::meta_i32(meta_.n_routed_experts);
    kv["hy4flash.expert_used_count"] = st::meta_i32(meta_.num_experts_per_tok);
    kv["hy4flash.expert_feed_forward_length"] = st::meta_i32(meta_.moe_intermediate_size);
    kv["hy4flash.expert_shared_count"] = st::meta_i32(meta_.n_shared_experts);
    if (have_tok) {
        tok_.metadata(kv);
        sections_["tokenizer/vocab.json"] = bytes_of(tok_.vocab_json);
        sections_["tokenizer/merges.txt"] = bytes_of(tok_.merges_txt);
        sections_["tokenizer/token_type.json"] = bytes_of(tok_.token_type_json);
        sections_["tokenizer/tokenizer.json"] = bytes_of(tok_.tokenizer_config_json);
        if (!tok_.chat_template.empty()) {
            sections_["tokenizer/chat_template.jinja"] = bytes_of(tok_.chat_template);
        }
    }
    sections_["gguf"] = std::make_shared<const std::vector<uint8_t>>(64, 0);
    std::vector<st::VirtualTensor> anchor = {{"_direct_anchor", 0, {1}, 0, 4}};
    std::string name = std::filesystem::path(dir).filename().string();
    if (name.empty()) name = kArch;
    meta_json_ = st::virtual_meta_json(name, kv, anchor);

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "direct safetensors (%d layers: %d Sparse MLA, %d SWA MLA, %d MoE, %zu Engram; %lld NVFP4 experts %.2f GiB in %.1fs)",
                  meta_.num_hidden_layers, meta_.n_sparse_layers, meta_.n_swa_layers, meta_.n_moe_layers,
                  meta_.engram_layers.size(), static_cast<long long>(experts_report_.experts),
                  static_cast<double>(experts_report_.bytes) / static_cast<double>(1ull << 30),
                  experts_report_.seconds);
    summary_ = buf;
    return true;
}

bool DirectCheckpoint::engram_extents(int engram_idx, std::vector<ngram::PleShardExtent>& out, std::string& err) const {
    out.clear();
    if (engram_idx < 0 || engram_idx >= static_cast<int>(meta_.engram_layers.size())) {
        err = "hy4flash: engram_idx out of range";
        return false;
    }
    const Hy4EngramLayerConfig& ec = meta_.engram_layers[static_cast<size_t>(engram_idx)];
    const std::string tname = "model.layers." + std::to_string(ec.layer_idx_0based) +
                              ".engram_layer.multi_head_embedding.embedding.weight";
    std::string shard_path;
    const st::TensorEntry* te = index_.find(tname, &shard_path);
    if (!te) {
        err = "hy4flash: missing Engram embedding table '" + tname + "'";
        return false;
    }
    if (te->dtype != st::Dtype::BF16) {
        err = "hy4flash: Engram table '" + tname + "' has dtype " + st::dtype_name(te->dtype) +
              ", expected BF16 (zero on-load PTQ policy)";
        return false;
    }
    if (te->shape.size() != 2 || te->shape[0] != ec.total_rows || te->shape[1] != meta_.engram_head_dim) {
        err = "hy4flash: Engram table '" + tname + "' shape mismatch (expected [" +
              std::to_string(ec.total_rows) + ", " + std::to_string(meta_.engram_head_dim) + "])";
        return false;
    }
    ngram::PleShardExtent ext;
    ext.path = shard_path;
    ext.file_offset = te->file_offset;
    ext.row_begin = 0;
    ext.row_count = static_cast<uint64_t>(ec.total_rows);
    ext.is_bf16 = false;
    ext.format = ngram::PleRowFormat::NativeBytes;
    out.push_back(std::move(ext));
    return true;
}

}  // namespace moengine::models::hy4flash
