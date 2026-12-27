// src/models/muse_glimmer/vision.hpp - Muse Glimmer dynamic vision encoder (issue #43).
//
// Weights are staged from the checkpoint's safetensors shards into host RAM: pinned for --vision, or an unpinned
// mapped region for --vision-ssd that can be shed with MADV_DONTNEED and re-read from the shards on demand. At rest
// the encoder holds no GPU memory; encode() allocates one temporary device workspace, streams each of the 50 layers
// (dequantising MXFP8/NVFP4 weights to BF16 and running cuBLAS BF16 GEMMs), copies the [n_tokens, text_hidden] FP32
// rows to the host and frees the workspace before returning.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace moengine::safetensors {
struct ShardIndex;
}

namespace moengine::models::muse_glimmer {

/// Vision tower geometry parsed from `config.json` -> `vision_config` plus the outer projector/text widths.
struct VisionConfig {
    int hidden = 1536;
    int intermediate = 8960;
    int layers = 50;
    int heads = 16;
    int head_dim = 96;
    int patch = 14;
    int temporal = 2;
    int merge = 2;
    int pos_height = 32;
    int pos_width = 32;
    double norm_eps = 1e-5;
    double rope_theta = 10000.0;
    int out_hidden = 6144;
    int projector_hidden = 4096;
    int text_hidden = 6656;
    std::string projector_act = "gelu";
    std::vector<bool> window_layer;   ///< per vision layer: true = window_attention, false = full_attention

    bool validate(std::string& err) const;
};

class VisionEncoder {
public:
    VisionEncoder();
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    /// Stages all vision / adapter / projection tensors from the checkpoint index into host memory.
    bool stage(const moengine::safetensors::ShardIndex& index, const VisionConfig& cfg, bool pinned, std::string& err);
    bool staged() const { return impl_ != nullptr; }
    const VisionConfig& config() const;

    /// Host bytes staged in page-locked or unpinned mapped RAM.
    uint64_t weights_bytes() const;

    /// Decodes an image, applies Muse smart_resize / preprocessing and encodes it to [n_tokens][text_hidden] rows.
    bool encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, std::string& err);
    /// Encodes a planar [3][height][width] float image already at the resize target.
    bool run_planar(const std::vector<float>& planar, int width, int height, std::vector<float>& rows,
                    std::string& err);

    /// --vision-ssd: drop unpinned host pages via MADV_DONTNEED (zero SSD writes), and reload on demand later.
    bool shed_host();
    bool reload_host(std::string& err);
    bool host_resident() const;
    bool shed_idle(int64_t idle_s);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moengine::models::muse_glimmer
