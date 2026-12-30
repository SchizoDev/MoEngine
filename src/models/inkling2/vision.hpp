// src/models/inkling2/vision.hpp - Direct .safetensors Inkling 2 vision tower (`inkling2v`, dynamic 0-GiB-idle VRAM).
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2VisionEncoder & processing.py.
#pragma once

#include "moengine/model/adapter.hpp"
#include "moengine/models/inkling2/meta.hpp"
#include "moengine/safetensors/reader.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace moengine::models::inkling2 {

class InklingModel;

struct VisionLayerOffs {
    uint64_t ln1_w = 0, ln1_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0;
    uint64_t ls1_g = 0, ls2_g = 0;
    uint64_t qkv_w = 0, qkv_b = 0;
    uint64_t out_w = 0, out_b = 0;
    uint64_t fc_w = 0, fc_b = 0;
    uint64_t proj_w = 0, proj_b = 0;
};

/// Direct-`.safetensors` PE-Lang ViT (`model.visual.*`) with dynamic GPU residency:
/// weights stage in a single contiguous host buffer (`~606.5 MiB`), upload to GPU on demand
/// during `encode_image()`, and release completely in `release_vram()` (`0.00 GiB` idle VRAM).
class InklingVisionEncoder {
public:
    ~InklingVisionEncoder();

    bool stage(const Inkling2Meta& meta, const safetensors::ShardIndex& index, std::string& err);
    bool staged() const { return staged_; }
    uint64_t weight_bytes() const { return arena_bytes_; }
    uint64_t vram_bytes() const { return dev_arena_ ? arena_bytes_ : 0; }

    model::Result encode_image(const uint8_t* data, size_t bytes, InklingModel& model,
                               std::vector<float>& out_rows, int& out_n_rows, model::ImageGrid& out_grid);
    void release_vram(InklingModel& model);

    /// Preprocess raw encoded image bytes (PNG/JPEG/BMP/GIF) into [rows*cols, side, side, 3] BF16 pixels
    /// with 8x8 (204, 153) checkerboard RGBA compositing and -1.0 padding to 40px cells.
    static bool preprocess_image(const uint8_t* data, size_t bytes, int patch_size, int merge_size,
                                 std::vector<uint16_t>& out_pixels_bf16, int& out_rows, int& out_cols,
                                 std::string& err);

private:
    bool ensure_vram(InklingModel& model, std::string& err);

    bool staged_ = false;
    Inkling2VisionConfig vc_;
    int dim_ = 1024;
    int mlp_dim_ = 4096;
    int num_layers_ = 23;
    int num_heads_ = 16;
    int head_dim_ = 64;
    int patch_size_ = 20;
    int merge_size_ = 2;
    int posemb_grid_ = 32;
    int proj_hidden_ = 4096;
    int text_hidden_ = 2304;
    bool proj_bias_ = false;
    float eps_ = 1e-5f;

    uint64_t off_patch_w_ = 0;
    uint64_t off_pos_emb_ = 0;
    uint64_t off_cls_emb_ = 0;
    uint64_t off_cls_pos_ = 0;
    uint64_t off_ln_pre_w_ = 0, off_ln_pre_b_ = 0;
    std::vector<VisionLayerOffs> layer_offs_;
    uint64_t off_proj_in_w_ = 0, off_proj_in_b_ = 0;
    uint64_t off_proj_out_w_ = 0, off_proj_out_b_ = 0;

    std::vector<uint8_t> host_arena_;
    uint64_t arena_bytes_ = 0;
    void* dev_arena_ = nullptr;
    int device_id_ = -1;
    std::mutex mu_;
};

}  // namespace moengine::models::inkling2
