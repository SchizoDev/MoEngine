// include/moengine/dense/lora.hpp - Runtime LoRA adapter overlay (PEFT .safetensors and GGUF LoRA) for dense::Model.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace moengine::dense {

struct Geometry;
struct Weights;

/// Lightweight non-owning device view of one projection's LoRA matrices attached to dense::Linear.
struct LoraWeight {
    const void* a_bf16 = nullptr;   ///< device BF16 [rank, cols]
    const void* b_bf16 = nullptr;   ///< device BF16 [rows, rank]
    int32_t rank = 0;
    float scale = 0.0f;             ///< (lora_alpha / rank) * user_scale
};

/// Pre-allocated device scratch + resident BF16 slabs for all LoRA adapters on a dense::Model.
class LoraOverlay {
public:
    LoraOverlay() = default;
    ~LoraOverlay();
    LoraOverlay(const LoraOverlay&) = delete;
    LoraOverlay& operator=(const LoraOverlay&) = delete;

    /// Inspect a PEFT directory or GGUF LoRA file and return its total BF16 VRAM footprint in bytes (0 on error).
    static bool estimate_vram_bytes(const std::string& path, size_t& out_bytes, std::string& err);

    /// Load a PEFT (.safetensors + adapter_config.json) or GGUF LoRA file, upload BF16 slabs to VRAM,
    /// allocate pre-sized runtime scratch, and attach LoraWeight handles onto `w.layers` (and `w.head`).
    bool load(const std::string& path, float user_scale, const Geometry& g, Weights& w, std::string& err);

    /// Apply `y[T, rows] += lw.scale * (x[T, cols] @ A^T) @ B^T` on `stream` (CUDA-graph safe, zero allocs/syncs).
    void apply(const LoraWeight& lw, int64_t rows, int64_t cols, const float* x_f32, float* y_f32, int32_t n_tokens,
               cudaStream_t stream) const;

    /// Sleep / wake support: frees VRAM slab on sleep (keeping pinned/host BF16 copy) and restores on wake.
    bool sleep(std::string& err);
    bool wake(Weights& w, std::string& err);

    void release();

    bool loaded() const { return !entries_.empty(); }
    size_t vram_bytes() const { return slab_bytes_ + scratch_bytes_; }
    size_t num_adapters() const { return entries_.size(); }
    int32_t max_rank() const { return max_rank_; }

private:
    struct BoundEntry {
        int layer = -1;     // -1 = head
        int slot = 0;       // 0=q,1=k,2=v,3=o,4=attn_gate,5=gate,6=up,7=down
        size_t a_off = 0;
        size_t b_off = 0;
        int32_t rank = 0;
        float scale = 0.0f;
    };

    void rebind_weights(Weights& w) const;

    void* d_slab_ = nullptr;
    size_t slab_bytes_ = 0;
    float* d_scratch_ = nullptr;
    size_t scratch_bytes_ = 0;
    int32_t max_rank_ = 0;
    std::vector<uint8_t> host_slab_;
    std::vector<BoundEntry> entries_;
};

/// Direct GPU kernel entry point (also used by unit tests).
/// `scratch_f32` must hold at least `min(n_tokens, scratch_max_tokens) * lw.rank` floats.
int lora_add_f32_gpu(const LoraWeight& lw, int64_t rows, int64_t cols, const float* x_f32, float* y_f32,
                     int32_t n_tokens, float* scratch_f32, cudaStream_t stream, int32_t scratch_max_tokens = 64);

}  // namespace moengine::dense
