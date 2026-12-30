// src/models/inkling2/vision.cpp - Direct .safetensors Inkling 2 vision tower (`inkling2v`, dynamic 0-GiB-idle VRAM).
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2VisionEncoder & processing.py.
#include "models/inkling2/vision.hpp"

#include "models/inkling2/model.hpp"
#include "moengine/log.hpp"
#include "moengine/models/inkling2/vision_kernels.hpp"
#include "moengine/safetensors/quant_pack.hpp"
#include "moengine/vision/preprocess.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace moengine::models::inkling2 {
namespace {

namespace st = moengine::safetensors;

inline uint64_t align_up(uint64_t v, uint64_t a = 256) { return (v + a - 1) & ~(a - 1); }

inline uint16_t f32_to_bf16_u16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

bool read_bf16_into(const st::ShardIndex& index, const std::string& name, uint8_t* dst,
                    uint64_t expect_elems, std::string& err) {
    std::string sp;
    const st::TensorEntry* te = index.find(name, &sp);
    if (!te) {
        err = "inkling2 vision: missing tensor '" + name + "'";
        return false;
    }
    if (static_cast<uint64_t>(te->numel()) != expect_elems) {
        err = "inkling2 vision: tensor '" + name + "' has " + std::to_string(te->numel()) +
              " elements, expected " + std::to_string(expect_elems);
        return false;
    }
    if (te->dtype == st::Dtype::BF16) {
        if (!st::stream_tensor_dontneed(sp, te->file_offset, expect_elems * 2ull, dst, err)) {
            err = "inkling2 vision: read '" + name + "': " + err;
            return false;
        }
        return true;
    }
    if (te->dtype == st::Dtype::F32) {
        std::vector<float> tmp(static_cast<size_t>(expect_elems));
        if (!st::stream_tensor_dontneed(sp, te->file_offset, expect_elems * 4ull, tmp.data(), err)) {
            err = "inkling2 vision: read '" + name + "': " + err;
            return false;
        }
        auto* out = reinterpret_cast<uint16_t*>(dst);
        for (uint64_t i = 0; i < expect_elems; ++i) out[i] = f32_to_bf16_u16(tmp[static_cast<size_t>(i)]);
        return true;
    }
    err = "inkling2 vision: unsupported dtype for '" + name + "': " + st::dtype_name(te->dtype);
    return false;
}

// Official vLLM Inkling2VisionEncoder normalization constants (vision.py lines 29-33).
constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kProcClipStd[3] = {0.26862954f, 0.2613026f, 0.2757771f};
constexpr float kClipStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

}  // namespace

InklingVisionEncoder::~InklingVisionEncoder() {
    if (dev_arena_) {
        if (device_id_ >= 0) (void)cudaSetDevice(device_id_);
        cudaFree(dev_arena_);
        dev_arena_ = nullptr;
    }
}

bool InklingVisionEncoder::stage(const Inkling2Meta& meta, const st::ShardIndex& index, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    staged_ = false;
    host_arena_.clear();
    arena_bytes_ = 0;
    if (!meta.vision.present) {
        err = "inkling2 vision: config.json carries no vision_config";
        return false;
    }

    vc_ = meta.vision;
    dim_ = vc_.hidden_size;
    mlp_dim_ = static_cast<int>(std::llround(static_cast<double>(dim_) * static_cast<double>(vc_.mlp_ratio)));
    num_layers_ = vc_.num_hidden_layers;
    num_heads_ = vc_.num_attention_heads;
    head_dim_ = (num_heads_ > 0) ? (dim_ / num_heads_) : 0;
    patch_size_ = vc_.native_patch_size;
    merge_size_ = vc_.adapter_merge_size;
    posemb_grid_ = vc_.posemb_grid_size;
    proj_hidden_ = vc_.projection_hidden_dim;
    text_hidden_ = vc_.text_hidden_size;
    proj_bias_ = vc_.projector_bias;
    eps_ = vc_.layer_norm_eps;

    if (dim_ <= 0 || dim_ > 2048 || mlp_dim_ <= 0 || num_layers_ <= 0 || num_heads_ <= 0 || head_dim_ != 64 ||
        patch_size_ <= 0 || merge_size_ <= 0 || posemb_grid_ <= 0 || proj_hidden_ <= 0 || text_hidden_ <= 0) {
        err = "inkling2 vision: unsupported vision_config geometry (expected PE-Lang ViT with head_dim=64)";
        return false;
    }

    const uint64_t patch_in = static_cast<uint64_t>(3 * patch_size_ * patch_size_);
    const uint64_t merge_in = static_cast<uint64_t>(merge_size_ * merge_size_) * static_cast<uint64_t>(dim_);

    uint64_t cur = 0;
    auto res = [&](uint64_t elems) {
        cur = align_up(cur);
        const uint64_t off = cur;
        cur += elems * 2ull;
        return off;
    };

    off_patch_w_ = res(static_cast<uint64_t>(dim_) * patch_in);
    off_pos_emb_ = res(static_cast<uint64_t>(posemb_grid_ * posemb_grid_) * dim_);
    off_cls_emb_ = res(static_cast<uint64_t>(dim_));
    off_cls_pos_ = res(static_cast<uint64_t>(dim_));
    off_ln_pre_w_ = res(static_cast<uint64_t>(dim_));
    off_ln_pre_b_ = res(static_cast<uint64_t>(dim_));

    layer_offs_.resize(static_cast<size_t>(num_layers_));
    for (int l = 0; l < num_layers_; ++l) {
        auto& lo = layer_offs_[static_cast<size_t>(l)];
        lo.ln1_w = res(static_cast<uint64_t>(dim_));
        lo.ln1_b = res(static_cast<uint64_t>(dim_));
        lo.ln2_w = res(static_cast<uint64_t>(dim_));
        lo.ln2_b = res(static_cast<uint64_t>(dim_));
        lo.ls1_g = res(static_cast<uint64_t>(dim_));
        lo.ls2_g = res(static_cast<uint64_t>(dim_));
        lo.qkv_w = res(3ull * static_cast<uint64_t>(dim_) * dim_);
        lo.qkv_b = res(3ull * static_cast<uint64_t>(dim_));
        lo.out_w = res(static_cast<uint64_t>(dim_) * dim_);
        lo.out_b = res(static_cast<uint64_t>(dim_));
        lo.fc_w = res(static_cast<uint64_t>(mlp_dim_) * dim_);
        lo.fc_b = res(static_cast<uint64_t>(mlp_dim_));
        lo.proj_w = res(static_cast<uint64_t>(dim_) * mlp_dim_);
        lo.proj_b = res(static_cast<uint64_t>(dim_));
    }

    off_proj_in_w_ = res(static_cast<uint64_t>(proj_hidden_) * merge_in);
    if (proj_bias_) off_proj_in_b_ = res(static_cast<uint64_t>(proj_hidden_));
    off_proj_out_w_ = res(static_cast<uint64_t>(text_hidden_) * proj_hidden_);
    if (proj_bias_) off_proj_out_b_ = res(static_cast<uint64_t>(text_hidden_));

    arena_bytes_ = align_up(cur);
    host_arena_.assign(static_cast<size_t>(arena_bytes_), 0u);
    auto dst = [&](uint64_t off) { return host_arena_.data() + off; };

    const std::string bb = "model.visual.backbone.";
    if (!read_bf16_into(index, bb + "embeddings.patch_embedding.weight", dst(off_patch_w_),
                        static_cast<uint64_t>(dim_) * patch_in, err) ||
        !read_bf16_into(index, bb + "embeddings.position_embedding", dst(off_pos_emb_),
                        static_cast<uint64_t>(posemb_grid_ * posemb_grid_) * dim_, err) ||
        !read_bf16_into(index, bb + "embeddings.class_embedding", dst(off_cls_emb_),
                        static_cast<uint64_t>(dim_), err) ||
        !read_bf16_into(index, bb + "embeddings.cls_position_embedding", dst(off_cls_pos_),
                        static_cast<uint64_t>(dim_), err) ||
        !read_bf16_into(index, bb + "ln_pre.weight", dst(off_ln_pre_w_), static_cast<uint64_t>(dim_), err) ||
        !read_bf16_into(index, bb + "ln_pre.bias", dst(off_ln_pre_b_), static_cast<uint64_t>(dim_), err)) {
        host_arena_.clear();
        return false;
    }

    const uint64_t dd = static_cast<uint64_t>(dim_) * dim_;
    for (int l = 0; l < num_layers_; ++l) {
        const std::string p = bb + "layers." + std::to_string(l) + ".";
        const auto& lo = layer_offs_[static_cast<size_t>(l)];
        if (!read_bf16_into(index, p + "ln_1.weight", dst(lo.ln1_w), dim_, err) ||
            !read_bf16_into(index, p + "ln_1.bias", dst(lo.ln1_b), dim_, err) ||
            !read_bf16_into(index, p + "ln_2.weight", dst(lo.ln2_w), dim_, err) ||
            !read_bf16_into(index, p + "ln_2.bias", dst(lo.ln2_b), dim_, err) ||
            !read_bf16_into(index, p + "ls_1.gamma", dst(lo.ls1_g), dim_, err) ||
            !read_bf16_into(index, p + "ls_2.gamma", dst(lo.ls2_g), dim_, err) ||
            !read_bf16_into(index, p + "self_attn.q_proj.weight", dst(lo.qkv_w), dd, err) ||
            !read_bf16_into(index, p + "self_attn.k_proj.weight", dst(lo.qkv_w) + dd * 2ull, dd, err) ||
            !read_bf16_into(index, p + "self_attn.v_proj.weight", dst(lo.qkv_w) + 2ull * dd * 2ull, dd, err) ||
            !read_bf16_into(index, p + "self_attn.q_proj.bias", dst(lo.qkv_b), dim_, err) ||
            !read_bf16_into(index, p + "self_attn.k_proj.bias", dst(lo.qkv_b) + static_cast<uint64_t>(dim_) * 2ull, dim_, err) ||
            !read_bf16_into(index, p + "self_attn.v_proj.bias", dst(lo.qkv_b) + 2ull * static_cast<uint64_t>(dim_) * 2ull, dim_, err) ||
            !read_bf16_into(index, p + "self_attn.out_proj.weight", dst(lo.out_w), dd, err) ||
            !read_bf16_into(index, p + "self_attn.out_proj.bias", dst(lo.out_b), dim_, err) ||
            !read_bf16_into(index, p + "mlp.c_fc.weight", dst(lo.fc_w), static_cast<uint64_t>(mlp_dim_) * dim_, err) ||
            !read_bf16_into(index, p + "mlp.c_fc.bias", dst(lo.fc_b), mlp_dim_, err) ||
            !read_bf16_into(index, p + "mlp.c_proj.weight", dst(lo.proj_w), static_cast<uint64_t>(dim_) * mlp_dim_, err) ||
            !read_bf16_into(index, p + "mlp.c_proj.bias", dst(lo.proj_b), dim_, err)) {
            host_arena_.clear();
            return false;
        }
    }

    if (!read_bf16_into(index, "model.visual.proj_in.weight", dst(off_proj_in_w_),
                        static_cast<uint64_t>(proj_hidden_) * merge_in, err) ||
        !read_bf16_into(index, "model.visual.proj_out.weight", dst(off_proj_out_w_),
                        static_cast<uint64_t>(text_hidden_) * proj_hidden_, err)) {
        host_arena_.clear();
        return false;
    }
    if (proj_bias_) {
        if (!read_bf16_into(index, "model.visual.proj_in.bias", dst(off_proj_in_b_), proj_hidden_, err) ||
            !read_bf16_into(index, "model.visual.proj_out.bias", dst(off_proj_out_b_), text_hidden_, err)) {
            host_arena_.clear();
            return false;
        }
    }

    staged_ = true;
    moengine::log::info("moengine inkling2",
                        "vision encoder ready: inkling2v (%d layers, patch=%d, merge=%d, %.1f MiB host RAM, 0.00 GiB idle VRAM)",
                        num_layers_, patch_size_, merge_size_,
                        static_cast<double>(arena_bytes_) / (1024.0 * 1024.0));
    return true;
}

bool InklingVisionEncoder::preprocess_image(const uint8_t* data, size_t bytes, int patch_size, int merge_size,
                                            std::vector<uint16_t>& out_pixels_bf16, int& out_rows, int& out_cols,
                                            std::string& err) {
    if (!data || bytes == 0) {
        err = "inkling2 vision: empty image payload";
        return false;
    }
    // Mirror processing.py: append JPEG EOI marker if truncated without 0xFF 0xD9.
    std::vector<uint8_t> jpeg_fix;
    const uint8_t* src_ptr = data;
    size_t src_len = bytes;
    if (bytes >= 2 && data[0] == 0xFF && data[1] == 0xD8 &&
        !(data[bytes - 2] == 0xFF && data[bytes - 1] == 0xD9)) {
        jpeg_fix.assign(data, data + bytes);
        jpeg_fix.push_back(0xFF);
        jpeg_fix.push_back(0xD9);
        src_ptr = jpeg_fix.data();
        src_len = jpeg_fix.size();
    }

    moengine::vision::Image img;
    std::vector<uint8_t> alpha;
    constexpr int64_t kMaxImagePixels = 32ll * 1024ll * 1024ll;
    if (!moengine::vision::decode_image(src_ptr, src_len, img, err, kMaxImagePixels, &alpha)) {
        err = "inkling2 vision: " + err;
        return false;
    }

    // Exact 8x8 (204, 153) checkerboard RGBA composite matching processing.py::_composite_on_checkerboard.
    if (!alpha.empty()) {
        for (int y = 0; y < img.h; ++y) {
            for (int x = 0; x < img.w; ++x) {
                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(img.w) + static_cast<size_t>(x);
                const uint32_t a = alpha[idx];
                const uint32_t bg = (((x / 8) + (y / 8)) % 2 == 0) ? 204u : 153u;
                for (int ch = 0; ch < 3; ++ch) {
                    const uint32_t s = img.rgb[idx * 3u + ch];
                    img.rgb[idx * 3u + ch] = static_cast<uint8_t>((s * a + bg * (255u - a) + 127u) / 255u);
                }
            }
        }
    }

    const int side = patch_size * merge_size;  // 40
    out_rows = (img.h + side - 1) / side;
    out_cols = (img.w + side - 1) / side;
    const size_t n_cells = static_cast<size_t>(out_rows) * static_cast<size_t>(out_cols);
    const size_t cell_elems = static_cast<size_t>(side) * static_cast<size_t>(side) * 3u;
    const uint16_t neg1_bf16 = f32_to_bf16_u16(-1.0f);
    out_pixels_bf16.assign(n_cells * cell_elems, neg1_bf16);

    // Precompute uint8 -> BF16 lookup table (256 entries) for fast zero-branch packing.
    uint16_t u8_to_bf16[256];
    for (int v = 0; v < 256; ++v) u8_to_bf16[v] = f32_to_bf16_u16(static_cast<float>(v));

    for (int y = 0; y < img.h; ++y) {
        const int cr = y / side;
        const int py = y % side;
        const uint8_t* src_row = img.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(img.w) * 3u;
        for (int x = 0; x < img.w; ++x) {
            const int cc = x / side;
            const int px = x % side;
            const size_t cell = static_cast<size_t>(cr) * static_cast<size_t>(out_cols) + static_cast<size_t>(cc);
            uint16_t* dst = out_pixels_bf16.data() + cell * cell_elems +
                            (static_cast<size_t>(py) * static_cast<size_t>(side) + static_cast<size_t>(px)) * 3u;
            dst[0] = u8_to_bf16[src_row[x * 3 + 0]];
            dst[1] = u8_to_bf16[src_row[x * 3 + 1]];
            dst[2] = u8_to_bf16[src_row[x * 3 + 2]];
        }
    }
    return true;
}

bool InklingVisionEncoder::ensure_vram(InklingModel& model, std::string& err) {
    if (dev_arena_) return true;
    if (cudaSetDevice(model.device_id()) != cudaSuccess) {
        err = "inkling2 vision: cudaSetDevice failed";
        return false;
    }
    device_id_ = model.device_id();
    const uint64_t need = arena_bytes_ + (128ull << 20);  // weights + activation headroom
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < need) {
        model.lend_vram_for_kv(need - free_b, /*allow_below_min=*/true);
    }
    if (cudaMalloc(&dev_arena_, arena_bytes_) != cudaSuccess) {
        (void) cudaGetLastError();
        model.lend_vram_for_kv(arena_bytes_ + (128ull << 20), /*allow_below_min=*/true);
        if (cudaMalloc(&dev_arena_, arena_bytes_) != cudaSuccess) {
            err = "inkling2 vision: out of VRAM for dynamic vision weights (" +
                  std::to_string(arena_bytes_ >> 20) + " MiB)";
            return false;
        }
    }
    if (cudaMemcpy(dev_arena_, host_arena_.data(), arena_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: dynamic on-demand vision weight upload
        cudaFree(dev_arena_);
        dev_arena_ = nullptr;
        err = "inkling2 vision: weight H2D upload failed";
        return false;
    }
    return true;
}

void InklingVisionEncoder::release_vram(InklingModel& model) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!dev_arena_) return;
    if (model.device_id() >= 0) (void)cudaSetDevice(model.device_id());
    cudaFree(dev_arena_);
    dev_arena_ = nullptr;
    model.regrow_expert_caches();
}

model::Result InklingVisionEncoder::encode_image(const uint8_t* data, size_t bytes, InklingModel& model,
                                                 std::vector<float>& out_rows, int& out_n_rows,
                                                 model::ImageGrid& out_grid) {
    std::lock_guard<std::mutex> lk(mu_);
    out_rows.clear();
    out_n_rows = 0;
    out_grid = {0, 0};
    if (!staged_) {
        return {model::Status::NotImplemented, "inkling2: started without --vision"};
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint16_t> pixels_bf16;
    int rows = 0, cols = 0;
    std::string err;
    if (!preprocess_image(data, bytes, patch_size_, merge_size_, pixels_bf16, rows, cols, err)) {
        return {model::Status::Error, err};
    }

    const int n_cells = rows * cols;
    const int grid_h = rows * merge_size_;
    const int grid_w = cols * merge_size_;
    const int n_native = grid_h * grid_w;
    const int T_vit = 1 + n_native;
    const int patch_in = 3 * patch_size_ * patch_size_;
    const int merge_in = merge_size_ * merge_size_ * dim_;

    if (!ensure_vram(model, err)) {
        return {model::Status::Refused, err};
    }

    // Allocate transient activation scratch for this image (freed immediately on exit).
    uint64_t cur = 0;
    auto res = [&](uint64_t bytes_req) {
        cur = align_up(cur);
        const uint64_t off = cur;
        cur += bytes_req;
        return off;
    };
    const uint64_t o_pix = res(pixels_bf16.size() * sizeof(uint16_t));
    const uint64_t o_pat = res(static_cast<uint64_t>(n_native) * patch_in * sizeof(uint16_t));
    const uint64_t o_pe = res(static_cast<uint64_t>(n_native) * dim_ * sizeof(uint16_t));
    const uint64_t o_hid = res(static_cast<uint64_t>(T_vit) * dim_ * sizeof(uint16_t));
    const uint64_t o_nrm = res(static_cast<uint64_t>(T_vit) * dim_ * sizeof(uint16_t));
    const uint64_t o_qkv = res(static_cast<uint64_t>(T_vit) * (3 * dim_) * sizeof(uint16_t));
    const uint64_t o_att = res(static_cast<uint64_t>(T_vit) * dim_ * sizeof(uint16_t));
    const uint64_t o_mlp = res(static_cast<uint64_t>(T_vit) * std::max(mlp_dim_, proj_hidden_) * sizeof(uint16_t));
    const uint64_t o_mrg = res(static_cast<uint64_t>(n_cells) * merge_in * sizeof(uint16_t));
    const uint64_t o_out_b = res(static_cast<uint64_t>(n_cells) * text_hidden_ * sizeof(uint16_t));
    const uint64_t o_out_f = res(static_cast<uint64_t>(n_cells) * text_hidden_ * sizeof(float));
    const uint64_t work_bytes = align_up(cur);

    void* d_work = nullptr;
    if (cudaMalloc(&d_work, work_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        model.lend_vram_for_kv(work_bytes + (32ull << 20), /*allow_below_min=*/true);
        if (cudaMalloc(&d_work, work_bytes) != cudaSuccess) {
            return {model::Status::Refused, "inkling2 vision: out of VRAM for activation workspace (" +
                                            std::to_string(work_bytes >> 20) + " MiB)"};
        }
    }

    cudaStream_t cu = nullptr;
    cublasHandle_t cb = nullptr;
    bool ok = (cudaStreamCreateWithFlags(&cu, cudaStreamNonBlocking) == cudaSuccess) &&
              (cublasCreate(&cb) == CUBLAS_STATUS_SUCCESS) &&
              (cublasSetStream(cb, cu) == CUBLAS_STATUS_SUCCESS);

    auto cleanup = [&]() {
        if (cu) (void)cudaStreamSynchronize(cu);  // sync-ok: drain vision kernels before freeing work buffer/stream
        if (cb) cublasDestroy(cb);
        if (cu) cudaStreamDestroy(cu);
        if (d_work) cudaFree(d_work);
    };
    if (!ok) {
        cleanup();
        return {model::Status::Error, "inkling2 vision: stream/cublas creation failed"};
    }

    auto wptr = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(dev_arena_) + off); };
    auto dptr = [&](uint64_t off) { return reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(d_work) + off); };
    auto fptr = [&](uint64_t off) { return reinterpret_cast<float*>(static_cast<uint8_t*>(d_work) + off); };

    uint16_t* d_pix = dptr(o_pix);
    uint16_t* d_pat = dptr(o_pat);
    uint16_t* d_pe = dptr(o_pe);
    uint16_t* d_hid = dptr(o_hid);
    uint16_t* d_nrm = dptr(o_nrm);
    uint16_t* d_qkv = dptr(o_qkv);
    uint16_t* d_att = dptr(o_att);
    uint16_t* d_mlp = dptr(o_mlp);
    uint16_t* d_mrg = dptr(o_mrg);
    uint16_t* d_out_b = dptr(o_out_b);
    float* d_out_f = fptr(o_out_f);

    const float alpha = 1.0f, beta = 0.0f;
    auto gemm_bf16 = [&](const uint16_t* x, const uint16_t* w, uint16_t* y, int m_rows, int n_out, int k_in) -> bool {
        // Row-major [m_rows, k_in] @ [n_out, k_in]^T = [m_rows, n_out]
        // Col-major [n_out, k_in]^T? No: W is col-major [k_in, n_out], so op(W)=T gives [n_out, k_in].
        // X is col-major [k_in, m_rows], op(X)=N -> Y is col-major [n_out, m_rows] = row-major [m_rows, n_out].
        return cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                            n_out, m_rows, k_in, &alpha,
                            w, CUDA_R_16BF, k_in,
                            x, CUDA_R_16BF, k_in,
                            &beta, y, CUDA_R_16BF, n_out,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
    };

    if (cudaMemcpyAsync(d_pix, pixels_bf16.data(), pixels_bf16.size() * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, cu) != cudaSuccess) {
        cleanup();
        return {model::Status::Error, "inkling2 vision: pixels H2D failed"};
    }

    // 1. Gather patches (CLIP BF16 round-trip -> PE [-1, 1]) + patch_embedding + pos_emb + CLS + ln_pre + layer 0 ln_1.
    kernels::vision_gather_patches(d_pix, rows, cols, patch_size_, merge_size_,
                                   kClipMean, kProcClipStd, kClipStd, d_pat, cu);
    if (!gemm_bf16(d_pat, wptr(off_patch_w_), d_pe, n_native, dim_, patch_in)) {
        cleanup();
        return {model::Status::Error, "inkling2 vision: patch_embedding GEMM failed"};
    }
    kernels::vision_embed_tokens(d_pe, wptr(off_pos_emb_), wptr(off_cls_emb_), wptr(off_cls_pos_),
                                 wptr(off_ln_pre_w_), wptr(off_ln_pre_b_),
                                 wptr(layer_offs_[0].ln1_w), wptr(layer_offs_[0].ln1_b),
                                 grid_h, grid_w, posemb_grid_, dim_, eps_, d_hid, d_nrm, cu);

    // 2. 23 ViT layers with 2D interleaved RoPE, full bidirectional attention, LayerScale, erf-GELU.
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    for (int l = 0; l < num_layers_; ++l) {
        const auto& lo = layer_offs_[static_cast<size_t>(l)];
        if (!gemm_bf16(d_nrm, wptr(lo.qkv_w), d_qkv, T_vit, 3 * dim_, dim_)) {
            cleanup();
            return {model::Status::Error, "inkling2 vision: qkv GEMM failed"};
        }
        kernels::vision_add_bias_bf16(d_qkv, wptr(lo.qkv_b), T_vit, 3 * dim_, cu);
        kernels::vision_rotary_qk_2d(d_qkv, grid_h, grid_w, num_heads_, head_dim_, 10000.0f, cu);
        kernels::vision_full_attn(d_qkv, T_vit, num_heads_, head_dim_, attn_scale, d_att, cu);
        if (!gemm_bf16(d_att, wptr(lo.out_w), d_nrm, T_vit, dim_, dim_)) {
            cleanup();
            return {model::Status::Error, "inkling2 vision: out_proj GEMM failed"};
        }
        kernels::vision_add_bias_bf16(d_nrm, wptr(lo.out_b), T_vit, dim_, cu);
        kernels::vision_scaled_res_norm(d_hid, d_nrm, wptr(lo.ls1_g), wptr(lo.ln2_w), wptr(lo.ln2_b),
                                        T_vit, dim_, eps_, d_nrm, cu);

        if (!gemm_bf16(d_nrm, wptr(lo.fc_w), d_mlp, T_vit, mlp_dim_, dim_)) {
            cleanup();
            return {model::Status::Error, "inkling2 vision: c_fc GEMM failed"};
        }
        kernels::vision_bias_gelu_erf_bf16(d_mlp, wptr(lo.fc_b), T_vit, mlp_dim_, cu);
        if (!gemm_bf16(d_mlp, wptr(lo.proj_w), d_nrm, T_vit, dim_, mlp_dim_)) {
            cleanup();
            return {model::Status::Error, "inkling2 vision: c_proj GEMM failed"};
        }
        kernels::vision_add_bias_bf16(d_nrm, wptr(lo.proj_b), T_vit, dim_, cu);

        const uint16_t* next_ln_w = (l + 1 < num_layers_) ? wptr(layer_offs_[static_cast<size_t>(l + 1)].ln1_w) : nullptr;
        const uint16_t* next_ln_b = (l + 1 < num_layers_) ? wptr(layer_offs_[static_cast<size_t>(l + 1)].ln1_b) : nullptr;
        kernels::vision_scaled_res_norm(d_hid, d_nrm, wptr(lo.ls2_g), next_ln_w, next_ln_b,
                                        T_vit, dim_, eps_, next_ln_w ? d_nrm : nullptr, cu);
    }

    // 3. Drop CLS, 2x2 spatial merge -> proj_in -> erf-GELU -> proj_out -> FP32 host rows.
    kernels::vision_merge_2x2(d_hid, rows, cols, merge_size_, dim_, d_mrg, cu);
    if (!gemm_bf16(d_mrg, wptr(off_proj_in_w_), d_mlp, n_cells, proj_hidden_, merge_in)) {
        cleanup();
        return {model::Status::Error, "inkling2 vision: proj_in GEMM failed"};
    }
    kernels::vision_bias_gelu_erf_bf16(d_mlp, proj_bias_ ? wptr(off_proj_in_b_) : nullptr, n_cells, proj_hidden_, cu);
    if (!gemm_bf16(d_mlp, wptr(off_proj_out_w_), d_out_b, n_cells, text_hidden_, proj_hidden_)) {
        cleanup();
        return {model::Status::Error, "inkling2 vision: proj_out GEMM failed"};
    }
    if (proj_bias_) {
        kernels::vision_add_bias_bf16(d_out_b, wptr(off_proj_out_b_), n_cells, text_hidden_, cu);
    }
    kernels::vision_bf16_to_f32(d_out_b, d_out_f, static_cast<int64_t>(n_cells) * text_hidden_, cu);

    out_rows.resize(static_cast<size_t>(n_cells) * static_cast<size_t>(text_hidden_));
    if (cudaMemcpyAsync(out_rows.data(), d_out_f, out_rows.size() * sizeof(float),
                        cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
        cudaStreamSynchronize(cu) != cudaSuccess) {  // sync-ok: return encoded image embeddings to serve loop
        cleanup();
        out_rows.clear();
        return {model::Status::Error, "inkling2 vision: output embeddings D2H failed"};
    }

    cleanup();
    out_n_rows = n_cells;
    out_grid = {cols, rows};
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    moengine::log::info("moengine inkling2", "encoded image -> %dx%d (%d tokens) in %.1f ms",
                        cols, rows, n_cells, ms);
    return {};
}

}  // namespace moengine::models::inkling2
