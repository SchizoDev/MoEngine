// plugins/exl3/exl3_kernels.cuh - Self-contained Blackwell CUDA EXL3 trellis + Hadamard kernels.
//
// Strictly isolated from internal MoEngine headers: includes only STL and CUDA runtime/cuBLAS.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(MOENGINE_EXL3_HAS_CUDA)
#include <cuda_runtime_api.h>
#endif

namespace moengine_exl3_gpu {

static constexpr uint32_t kExl3BlobMagic    = 0x42335845u;  // "EX3B"
static constexpr uint32_t kCodebook3Inst    = 0u;
static constexpr uint32_t kCodebookMcg      = 1u;
static constexpr uint32_t kCodebookMul1     = 2u;

// 64-byte header at the start of every packed EXL3 device weight slab.
// Layout: [Exl3BlobHeader (64B) | pad to 256 | trellis | pad to 256 | suh | pad to 256 | svh]
struct Exl3BlobHeader {
    uint32_t magic;        // kExl3BlobMagic
    uint32_t k_bits;       // Integer K in 1..8, or KA in 1..3 when half_k == 1 (1.5/2.5/3.5 bpw)
    uint32_t half_k;       // 0 = integer K, 1 = KA + 0.5
    uint32_t codebook;     // 0 = 3inst, 1 = mcg, 2 = mul1
    int32_t  k_in;         // Logical input dim K (cols)
    int32_t  k_pad;        // Padded input dim (multiple of 128, >= k_in)
    int32_t  n_out;        // Logical output dim N (rows)
    int32_t  n_pad;        // Padded output dim (multiple of 128, >= n_out)
    uint64_t trellis_off;  // 256-aligned byte offset to I16 trellis[k_pad/16, n_pad/16, tile_u16]
    uint64_t suh_off;      // 256-aligned byte offset to F16 suh[k_pad]
    uint64_t svh_off;      // 256-aligned byte offset to F16 svh[n_pad]
    uint64_t reserved;     // 0
};
static_assert(sizeof(Exl3BlobHeader) == 64, "Exl3BlobHeader must be 64 bytes");

inline uint32_t tile_u16_for(uint32_t k_bits, uint32_t half_k) {
    return 16u * k_bits + (half_k ? 8u : 0u);
}

inline bool valid_bitrate(uint32_t k_bits, uint32_t half_k) {
    if (half_k == 0u) return k_bits >= 1u && k_bits <= 8u;
    if (half_k == 1u) return k_bits >= 1u && k_bits <= 3u;
    return false;
}

inline uint64_t align_up_256(uint64_t v) {
    return (v + 255ull) & ~255ull;
}

// Compute packed blob layout and total byte size for a single EXL3 projection.
inline Exl3BlobHeader make_blob_header(uint32_t k_bits, uint32_t half_k, uint32_t codebook,
                                       int32_t k_in, int32_t k_pad, int32_t n_out, int32_t n_pad) {
    Exl3BlobHeader h{};
    h.magic = kExl3BlobMagic;
    h.k_bits = k_bits;
    h.half_k = half_k;
    h.codebook = codebook;
    h.k_in = k_in;
    h.k_pad = k_pad;
    h.n_out = n_out;
    h.n_pad = n_pad;
    const uint64_t trellis_bytes =
        static_cast<uint64_t>(k_pad / 16) * static_cast<uint64_t>(n_pad / 16) *
        static_cast<uint64_t>(tile_u16_for(k_bits, half_k)) * sizeof(uint16_t);
    const uint64_t suh_bytes = static_cast<uint64_t>(k_pad) * sizeof(uint16_t);
    h.trellis_off = 256ull;
    h.suh_off = align_up_256(h.trellis_off + trellis_bytes);
    h.svh_off = align_up_256(h.suh_off + suh_bytes);
    h.reserved = 0ull;
    return h;
}

inline uint64_t blob_total_bytes(const Exl3BlobHeader& h) {
    const uint64_t svh_bytes = static_cast<uint64_t>(h.n_pad) * sizeof(uint16_t);
    return align_up_256(h.svh_off + svh_bytes);
}

// Host-side descriptor bound at load time (zero device reads during CUDA graph capture).
struct BoundExl3Mat {
    Exl3BlobHeader hdr{};
    const void*    dev_base = nullptr;
};

#if defined(__CUDACC__) || defined(MOENGINE_EXL3_HAS_CUDA)

struct GpuContext;

GpuContext* create_context();
void        destroy_context(GpuContext* ctx);
int         warmup_context(GpuContext* ctx, cudaStream_t stream);

// Device workspace size required for linear_f32 up to max_tokens and max_k_pad.
size_t workspace_bytes(int32_t max_tokens, int32_t max_k_pad);

// Execute Y[T, N_out] = (svh * H_128((H_128(X * suh)) @ B_deq))[:, 0:N_out]
// where X is FP32 [T, K_in] (stride ld_x) and Y is FP32 [T, N_out] (stride ld_y).
// Width-invariant for 1 <= T <= 8; Tensor Core FP16 tiled GEMM for T > 8.
// Returns 0 on success, non-zero on error.
int linear_f32(GpuContext* ctx,
               const BoundExl3Mat& mat,
               const float* x_dev, int32_t ld_x,
               float* y_dev, int32_t ld_y,
               int32_t n_tokens,
               void* workspace, size_t workspace_sz,
               cudaStream_t stream);

// Reconstruct raw B_deq[K_pad, n_cols] (row-major FP16, before Hadamard) for a column slice
// [n_tile_off * 16 .. (n_tile_off + n_tiles) * 16). Exposed for unit tests.
int reconstruct_f16(const BoundExl3Mat& mat,
                    int32_t n_tile_off, int32_t n_tiles,
                    void* out_f16, cudaStream_t stream);

#endif

// Exact CPU FP64 reference dequantizer + Hadamard matmul (for unit tests).
void dequant_tile_cpu(const uint16_t* tile_u16, uint32_t k_bits, uint32_t half_k, uint32_t codebook,
                      float out_16x16[16][16]);

void linear_cpu_ref(const Exl3BlobHeader& hdr,
                    const uint16_t* trellis, const uint16_t* suh_f16, const uint16_t* svh_f16,
                    const float* x, int32_t ld_x,
                    float* y, int32_t ld_y,
                    int32_t n_tokens);

}  // namespace moengine_exl3_gpu
