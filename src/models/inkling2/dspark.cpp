// src/models/inkling2/dspark.cpp - Direct .safetensors Inkling 2 DSpark drafter loader + FP64 Markov fold.
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2DSparkModel.
#include "models/inkling2/dspark.hpp"

#include "moengine/log.hpp"
#include "moengine/models/inkling2/dspark_kernels.hpp"
#include "moengine/safetensors/quant_pack.hpp"
#include "moengine/safetensors/reader.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <vector>

namespace moengine::models::inkling2 {
namespace {

namespace fs = std::filesystem;
namespace st = moengine::safetensors;

inline uint64_t align_up(uint64_t v, uint64_t a = 256) { return (v + a - 1ull) & ~(a - 1ull); }

bool read_st_raw(const st::ShardIndex& idx, const std::string& name, std::vector<uint8_t>& out,
                 const st::TensorEntry*& te, std::string& err) {
    std::string sp;
    te = idx.find(name, &sp);
    if (!te) {
        err = "inkling2 dspark: missing tensor '" + name + "' in mtp.safetensors";
        return false;
    }
    out.resize(static_cast<size_t>(te->nbytes()));
    if (!st::stream_tensor_dontneed(sp, te->file_offset, static_cast<size_t>(te->nbytes()), out.data(), err)) {
        return false;
    }
    return true;
}

bool read_bf16_as_f32(const st::ShardIndex& idx, const std::string& name, int64_t expect_elems,
                      std::vector<float>& out, std::string& err) {
    std::vector<uint8_t> raw;
    const st::TensorEntry* te = nullptr;
    if (!read_st_raw(idx, name, raw, te, err)) return false;
    if (te->numel() != expect_elems) {
        err = "inkling2 dspark: '" + name + "' elem mismatch";
        return false;
    }
    out.resize(static_cast<size_t>(expect_elems));
    if (te->dtype == st::Dtype::F32) {
        std::memcpy(out.data(), raw.data(), static_cast<size_t>(expect_elems) * 4u);
    } else if (te->dtype == st::Dtype::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (int64_t i = 0; i < expect_elems; ++i) out[static_cast<size_t>(i)] = st::bf16_to_f32(src[i]);
    } else {
        err = "inkling2 dspark: '" + name + "' unexpected dtype " + st::dtype_name(te->dtype);
        return false;
    }
    return true;
}

}  // namespace

void DsparkWeights::release() {
    if (dev_arena) {
        cudaFree(dev_arena);
        dev_arena = nullptr;
    }
    if (w1_host) {
        cudaFreeHost(w1_host);
        w1_host = nullptr;
        markov_w1_dev = nullptr;
    }
    dev_bytes = 0;
    w1_bytes = 0;
    layers.clear();
    loaded = false;
}

bool DsparkWeights::load(const std::string& checkpoint_dir, const Inkling2Meta& meta,
                         const Bf16Matrix& lm_head, std::string& err) {
    release();
    if (!meta.mtp.present) {
        err = "inkling2 dspark: config.json has no mtp_config";
        return false;
    }
    const fs::path mtp_path = fs::path(checkpoint_dir) / "mtp.safetensors";
    if (!fs::is_regular_file(mtp_path)) {
        err = "inkling2 dspark: missing " + mtp_path.string();
        return false;
    }

    st::ShardIndex idx;
    if (!idx.open(mtp_path.string(), err)) return false;

    const Inkling2MtpConfig& mc = meta.mtp;
    num_layers = mc.num_hidden_layers;
    block_size = mc.block_size;
    num_drafts = std::max(0, block_size - 1);
    markov_rank = mc.markov_rank;
    hidden_size = mc.hidden_size;
    intermediate_size = mc.intermediate_size;
    num_heads = mc.num_attention_heads;
    num_kv_heads = mc.num_key_value_heads;
    head_dim = mc.head_dim;
    sliding_window = mc.sliding_window_size;
    rms_norm_eps = mc.rms_norm_eps;
    rope_theta = mc.rope_theta;
    target_layer_ids = mc.target_layer_ids;

    if (num_layers <= 0 || block_size < 2 || head_dim <= 0 || head_dim > 128 || (head_dim & 1) != 0 ||
        markov_rank <= 0 || markov_rank > 256 ||
        (markov_rank & (markov_rank - 1)) != 0 || target_layer_ids.size() != 4) {
        err = "inkling2 dspark: unsupported mtp_config geometry";
        return false;
    }

    const int H = hidden_size;
    const int F = intermediate_size;
    const int R = markov_rank;
    const int V = meta.unpadded_vocab_size;
    const int q_size = num_heads * head_dim;
    const int kv_size = num_kv_heads * head_dim;

    // 1. Load markov_head.markov_w1.weight (first V rows) into device-mapped pinned host RAM (0 VRAM).
    {
        std::string sp;
        const st::TensorEntry* te = idx.find("markov_head.markov_w1.weight", &sp);
        if (!te || te->dtype != st::Dtype::BF16) {
            err = "inkling2 dspark: missing or non-BF16 markov_head.markov_w1.weight";
            return false;
        }
        w1_bytes = static_cast<uint64_t>(V) * static_cast<uint64_t>(R) * 2ull;
        if (te->nbytes() < w1_bytes) {
            err = "inkling2 dspark: markov_w1.weight shorter than unpadded_vocab_size * markov_rank";
            return false;
        }
        cudaError_t ce = cudaHostAlloc(&w1_host, static_cast<size_t>(w1_bytes), cudaHostAllocMapped);
        if (ce != cudaSuccess) {
            err = std::string("inkling2 dspark: cudaHostAlloc(markov_w1) failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (!st::stream_tensor_dontneed(sp, te->file_offset, static_cast<size_t>(w1_bytes), w1_host, err)) {
            release();
            return false;
        }
        void* dptr = nullptr;
        if (cudaHostGetDevicePointer(&dptr, w1_host, 0) != cudaSuccess) {
            release();
            err = "inkling2 dspark: cudaHostGetDevicePointer(markov_w1) failed";
            return false;
        }
        markov_w1_dev = reinterpret_cast<const uint16_t*>(dptr);
    }

    // 2. Plan single contiguous VRAM arena for all DSpark weights + folded Markov projection.
    struct LayerOffs {
        uint64_t qkv = 0, kv_ctx = 0, o = 0, gu = 0, dn = 0;
        uint64_t in_n = 0, pa_n = 0, df_n = 0, q_n = 0, k_n = 0, kc_n = 0;
    };
    uint64_t cur = 0;
    auto res = [&](uint64_t bytes) {
        cur = align_up(cur);
        const uint64_t off = cur;
        cur += bytes;
        return off;
    };

    std::vector<LayerOffs> lo(static_cast<size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l) {
        auto& o = lo[static_cast<size_t>(l)];
        o.qkv = res(static_cast<uint64_t>(q_size + 2 * kv_size) * H * 2ull);
        o.kv_ctx = res(static_cast<uint64_t>(2 * kv_size) * H * 2ull);
        o.o = res(static_cast<uint64_t>(H) * q_size * 2ull);
        o.gu = res(static_cast<uint64_t>(2 * F) * H * 2ull);
        o.dn = res(static_cast<uint64_t>(H) * F * 2ull);
        o.in_n = res(static_cast<uint64_t>(H) * 2ull);
        o.pa_n = res(static_cast<uint64_t>(H) * 2ull);
        o.df_n = res(static_cast<uint64_t>(H) * 2ull);
        o.q_n = res(static_cast<uint64_t>(head_dim) * 2ull);
        o.k_n = res(static_cast<uint64_t>(head_dim) * 2ull);
        o.kc_n = res(static_cast<uint64_t>(head_dim) * 2ull);
    }
    const uint64_t off_mask = res(static_cast<uint64_t>(H) * 2ull);
    const uint64_t off_fnorm = res(static_cast<uint64_t>(H) * 2ull);
    const uint64_t off_alpha = res(static_cast<uint64_t>(num_layers + 1) * 4ull * 4ull);
    const uint64_t off_mdfn = res(static_cast<uint64_t>(H) * 2ull);
    const uint64_t off_rnn_st = res(static_cast<uint64_t>(3 * R) * (2 * R) * 2ull);
    const uint64_t off_rnn_ctx = res(static_cast<uint64_t>(3 * R) * (2 * H) * 2ull);
    const uint64_t off_rnn_bias = res(static_cast<uint64_t>(3 * R) * 4ull);
    const uint64_t off_fold_w = res(static_cast<uint64_t>(V) * R * 2ull);
    const uint64_t off_fold_b = res(static_cast<uint64_t>(V) * 2ull);
    dev_bytes = align_up(cur);

    if (cudaMalloc(&dev_arena, dev_bytes) != cudaSuccess) {
        release();
        err = "inkling2 dspark: cudaMalloc(" + std::to_string(dev_bytes >> 20) + " MiB) failed";
        return false;
    }

    auto ptr_u16 = [&](uint64_t off) { return reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dev_arena) + off); };
    auto ptr_f32 = [&](uint64_t off) { return reinterpret_cast<float*>(static_cast<uint8_t*>(dev_arena) + off); };

    std::vector<uint8_t> raw;
    const st::TensorEntry* te = nullptr;
    auto upload_bf16 = [&](const std::string& name, uint64_t dst_off, uint64_t expect_elems) -> bool {
        if (!read_st_raw(idx, name, raw, te, err)) return false;
        if (te->dtype != st::Dtype::BF16 || static_cast<uint64_t>(te->numel()) != expect_elems) {
            err = "inkling2 dspark: tensor '" + name + "' dtype/size mismatch";
            return false;
        }
        const cudaError_t ce = cudaMemcpy(static_cast<uint8_t*>(dev_arena) + dst_off, raw.data(), raw.size(), cudaMemcpyHostToDevice);  // sync-ok: one-time DSpark load
        if (ce != cudaSuccess) {
            err = "inkling2 dspark: cudaMemcpy failed for '" + name + "'";
            return false;
        }
        return true;
    };

    layers.resize(static_cast<size_t>(num_layers));
    n_local_layers = 0;
    n_full_layers = 0;
    for (int l = 0; l < num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const auto& o = lo[static_cast<size_t>(l)];
        auto& lw = layers[static_cast<size_t>(l)];
        lw.is_local = (l < static_cast<int>(mc.is_local.size())) && (mc.is_local[static_cast<size_t>(l)] != 0);
        if (lw.is_local) ++n_local_layers;
        else ++n_full_layers;

        if (!upload_bf16(p + "self_attn.q_proj.weight", o.qkv, static_cast<uint64_t>(q_size) * H) ||
            !upload_bf16(p + "self_attn.k_proj.weight", o.qkv + static_cast<uint64_t>(q_size) * H * 2ull,
                         static_cast<uint64_t>(kv_size) * H) ||
            !upload_bf16(p + "self_attn.v_proj.weight", o.qkv + static_cast<uint64_t>(q_size + kv_size) * H * 2ull,
                         static_cast<uint64_t>(kv_size) * H) ||
            !upload_bf16(p + "self_attn.k_proj_ctx.weight", o.kv_ctx, static_cast<uint64_t>(kv_size) * H) ||
            !upload_bf16(p + "self_attn.v_proj_ctx.weight", o.kv_ctx + static_cast<uint64_t>(kv_size) * H * 2ull,
                         static_cast<uint64_t>(kv_size) * H) ||
            !upload_bf16(p + "self_attn.o_proj.weight", o.o, static_cast<uint64_t>(H) * q_size) ||
            !upload_bf16(p + "mlp.gate_proj.weight", o.gu, static_cast<uint64_t>(F) * H) ||
            !upload_bf16(p + "mlp.up_proj.weight", o.gu + static_cast<uint64_t>(F) * H * 2ull,
                         static_cast<uint64_t>(F) * H) ||
            !upload_bf16(p + "mlp.down_proj.weight", o.dn, static_cast<uint64_t>(H) * F) ||
            !upload_bf16(p + "input_layernorm.weight", o.in_n, static_cast<uint64_t>(H)) ||
            !upload_bf16(p + "post_attention_layernorm.weight", o.pa_n, static_cast<uint64_t>(H)) ||
            !upload_bf16(p + "dflare_norm.weight", o.df_n, static_cast<uint64_t>(H)) ||
            !upload_bf16(p + "self_attn.q_norm.weight", o.q_n, static_cast<uint64_t>(head_dim)) ||
            !upload_bf16(p + "self_attn.k_norm.weight", o.k_n, static_cast<uint64_t>(head_dim)) ||
            !upload_bf16(p + "self_attn.k_norm_ctx.weight", o.kc_n, static_cast<uint64_t>(head_dim))) {
            release();
            return false;
        }

        lw.qkv_proj = Bf16Matrix{ptr_u16(o.qkv), q_size + 2 * kv_size, H};
        lw.kv_proj_ctx = Bf16Matrix{ptr_u16(o.kv_ctx), 2 * kv_size, H};
        lw.o_proj = Bf16Matrix{ptr_u16(o.o), H, q_size};
        lw.gate_up_proj = Bf16Matrix{ptr_u16(o.gu), 2 * F, H};
        lw.down_proj = Bf16Matrix{ptr_u16(o.dn), H, F};
        lw.input_norm = ptr_u16(o.in_n);
        lw.post_attn_norm = ptr_u16(o.pa_n);
        lw.dflare_norm = ptr_u16(o.df_n);
        lw.q_norm = ptr_u16(o.q_n);
        lw.k_norm = ptr_u16(o.k_n);
        lw.k_norm_ctx = ptr_u16(o.kc_n);
    }

    if (!upload_bf16("mask_embed", off_mask, static_cast<uint64_t>(H)) ||
        !upload_bf16("norm.weight", off_fnorm, static_cast<uint64_t>(H)) ||
        !upload_bf16("markov_head.dflare_norm.weight", off_mdfn, static_cast<uint64_t>(H))) {
        release();
        return false;
    }

    // Softmax(fuse_weight.float(), dim=-1) -> fuse_alpha [num_layers + 1, 4].
    {
        std::vector<float> fw;
        if (!read_bf16_as_f32(idx, "fuse_weight", static_cast<int64_t>(num_layers + 1) * 4, fw, err)) {
            release();
            return false;
        }
        for (int r = 0; r < num_layers + 1; ++r) {
            float mx = fw[static_cast<size_t>(r) * 4];
            for (int c = 1; c < 4; ++c) mx = std::max(mx, fw[static_cast<size_t>(r) * 4 + c]);
            float sum = 0.0f;
            for (int c = 0; c < 4; ++c) {
                fw[static_cast<size_t>(r) * 4 + c] = std::exp(fw[static_cast<size_t>(r) * 4 + c] - mx);
                sum += fw[static_cast<size_t>(r) * 4 + c];
            }
            for (int c = 0; c < 4; ++c) fw[static_cast<size_t>(r) * 4 + c] /= sum;
        }
        if (cudaMemcpy(ptr_f32(off_alpha), fw.data(), fw.size() * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: one-time DSpark load
            release();
            err = "inkling2 dspark: fuse_alpha upload failed";
            return false;
        }
    }

    // Split markov_head.rnn_proj.weight [3*R, 2*R + 2*H] into rnn_w_st [3*R, 2*R] and rnn_w_ctx [3*R, 2*H].
    {
        const int rows = 3 * R;
        const int cols = 2 * R + 2 * H;
        if (!read_st_raw(idx, "markov_head.rnn_proj.weight", raw, te, err) ||
            te->dtype != st::Dtype::BF16 || te->numel() != static_cast<int64_t>(rows) * cols) {
            release();
            err = "inkling2 dspark: markov_head.rnn_proj.weight mismatch";
            return false;
        }
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        std::vector<uint16_t> w_st(static_cast<size_t>(rows) * (2 * R));
        std::vector<uint16_t> w_ctx(static_cast<size_t>(rows) * (2 * H));
        for (int r = 0; r < rows; ++r) {
            std::memcpy(w_st.data() + static_cast<size_t>(r) * (2 * R),
                        src + static_cast<size_t>(r) * cols, static_cast<size_t>(2 * R) * 2u);
            std::memcpy(w_ctx.data() + static_cast<size_t>(r) * (2 * H),
                        src + static_cast<size_t>(r) * cols + (2 * R), static_cast<size_t>(2 * H) * 2u);
        }
        if (cudaMemcpy(ptr_u16(off_rnn_st), w_st.data(), w_st.size() * 2u, cudaMemcpyHostToDevice) != cudaSuccess ||  // sync-ok: one-time DSpark load
            cudaMemcpy(ptr_u16(off_rnn_ctx), w_ctx.data(), w_ctx.size() * 2u, cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: one-time DSpark load
            release();
            err = "inkling2 dspark: rnn_proj upload failed";
            return false;
        }
        std::vector<float> rb;
        if (!read_bf16_as_f32(idx, "markov_head.rnn_proj.bias", rows, rb, err)) {
            release();
            return false;
        }
        if (cudaMemcpy(ptr_f32(off_rnn_bias), rb.data(), rb.size() * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: one-time DSpark load
            release();
            err = "inkling2 dspark: rnn_bias upload failed";
            return false;
        }
    }

    // 3. Fold markov_head.hidden_out (weight [H, R] + bias [H]) with target lm_head [V, H] in FP64 on GPU
    //    (exact match to official vLLM Inkling2MarkovHead.fold()).
    {
        std::vector<float> ho_w_f, ho_b_f;
        if (!read_bf16_as_f32(idx, "markov_head.hidden_out.weight", static_cast<int64_t>(H) * R, ho_w_f, err) ||
            !read_bf16_as_f32(idx, "markov_head.hidden_out.bias", H, ho_b_f, err)) {
            release();
            return false;
        }
        std::vector<double> ho_w(static_cast<size_t>(H) * R), ho_b(static_cast<size_t>(H));
        for (size_t i = 0; i < ho_w.size(); ++i) ho_w[i] = static_cast<double>(ho_w_f[i]);
        for (size_t i = 0; i < ho_b.size(); ++i) ho_b[i] = static_cast<double>(ho_b_f[i]);

        constexpr int kChunk = 4096;
        double *d_hw = nullptr, *d_hb = nullptr, *d_lm = nullptr, *d_fw = nullptr, *d_fb = nullptr;
        cublasHandle_t cb = nullptr;
        bool ok = (cublasCreate(&cb) == CUBLAS_STATUS_SUCCESS) &&
                  (cudaMalloc(&d_hw, ho_w.size() * sizeof(double)) == cudaSuccess) &&
                  (cudaMalloc(&d_hb, ho_b.size() * sizeof(double)) == cudaSuccess) &&
                  (cudaMalloc(&d_lm, static_cast<size_t>(kChunk) * H * sizeof(double)) == cudaSuccess) &&
                  (cudaMalloc(&d_fw, static_cast<size_t>(kChunk) * R * sizeof(double)) == cudaSuccess) &&
                  (cudaMalloc(&d_fb, static_cast<size_t>(kChunk) * sizeof(double)) == cudaSuccess) &&
                  (cudaMemcpy(d_hw, ho_w.data(), ho_w.size() * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess) &&  // sync-ok: one-time load
                  (cudaMemcpy(d_hb, ho_b.data(), ho_b.size() * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess);    // sync-ok: one-time load

        const double alpha = 1.0, beta = 0.0;
        for (int r0 = 0; ok && r0 < V; r0 += kChunk) {
            const int nr = std::min(kChunk, V - r0);
            kernels::dspark_bf16_to_f64(lm_head.data + static_cast<size_t>(r0) * H, d_lm,
                                        static_cast<int64_t>(nr) * H, nullptr);
            // Row-major [nr, H] @ [H, R] = [nr, R]  <=>  Col-major [R, H] @ [H, nr] = [R, nr]
            if (cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, R, nr, H, &alpha,
                            d_hw, R, d_lm, H, &beta, d_fw, R) != CUBLAS_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            // Row-major [nr, H] @ [H, 1] = [nr, 1]  <=>  Col-major [1, H] @ [H, nr] = [1, nr]
            if (cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, 1, nr, H, &alpha,
                            d_hb, 1, d_lm, H, &beta, d_fb, 1) != CUBLAS_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            kernels::dspark_f64_to_bf16(d_fw, ptr_u16(off_fold_w) + static_cast<size_t>(r0) * R,
                                        static_cast<int64_t>(nr) * R, nullptr);
            kernels::dspark_f64_to_bf16(d_fb, ptr_u16(off_fold_b) + static_cast<size_t>(r0), nr, nullptr);
        }
        if (ok) ok = (cudaDeviceSynchronize() == cudaSuccess);  // sync-ok: one-time FP64 fold completion before freeing temps
        if (d_hw) cudaFree(d_hw);
        if (d_hb) cudaFree(d_hb);
        if (d_lm) cudaFree(d_lm);
        if (d_fw) cudaFree(d_fw);
        if (d_fb) cudaFree(d_fb);
        if (cb) cublasDestroy(cb);
        if (!ok) {
            release();
            err = "inkling2 dspark: FP64 Markov fold failed";
            return false;
        }
    }

    mask_embed = ptr_u16(off_mask);
    final_norm = ptr_u16(off_fnorm);
    fuse_alpha = ptr_f32(off_alpha);
    markov_dflare_norm = ptr_u16(off_mdfn);
    rnn_w_st = ptr_u16(off_rnn_st);
    rnn_w_ctx = Bf16Matrix{ptr_u16(off_rnn_ctx), 3 * R, 2 * H};
    rnn_bias = ptr_f32(off_rnn_bias);
    fold_weight = ptr_u16(off_fold_w);
    fold_bias = ptr_u16(off_fold_b);
    loaded = true;

    moengine::log::info("moengine inkling2",
                        "DSpark drafter ready: %d layers (block=%d, drafts=%d, markov_rank=%d), %.2f MiB VRAM + %.2f MiB mapped RAM",
                        num_layers, block_size, num_drafts, markov_rank,
                        static_cast<double>(dev_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(w1_bytes) / (1024.0 * 1024.0));
    return true;
}

}  // namespace moengine::models::inkling2
