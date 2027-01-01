// plugins/basalt_speed/kernels/basalt_speed_kernels.cu - Blackwell IEEE-math kernels for basalt_speed.
// Zero fast-math intrinsics (fast_math.allow remains 0) and zero cudaDeviceSynchronize() calls.
// Authored by Gemini (Antigravity).
#include "kernels/basalt_speed_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace moengine::plugins::basalt_speed {
namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t raw) {
    __nv_bfloat16 b;
    *reinterpret_cast<uint16_t*>(&b) = raw;
    return __bfloat162float(b);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float v) {
    __nv_bfloat16 b = __float2bfloat16(v);
    return *reinterpret_cast<uint16_t*>(&b);
}

// Priority 1A: route_prior — add `lambda` to selection logits of VRAM-resident experts (`d_expert_table[...] != nullptr`).
__global__ void moe_route_prior_kernel(float* __restrict__ router_logits,
                                       const void* const* __restrict__ d_expert_table,
                                       int32_t moe_idx,
                                       int32_t n_tokens,
                                       int32_t n_experts,
                                       float lambda) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t e = static_cast<int32_t>(threadIdx.x) + static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.x);
    if (t >= n_tokens || e >= n_experts) return;
    const void* ptr = d_expert_table[static_cast<size_t>(moe_idx) * static_cast<size_t>(n_experts) + static_cast<size_t>(e)];
    if (ptr != nullptr) {
        router_logits[static_cast<size_t>(t) * static_cast<size_t>(n_experts) + static_cast<size_t>(e)] += lambda;
    }
}

// Priority 1B: route_tail_skip — zero off-card experts (`d_expert_table[...] == nullptr`) ranked >= skip_rank and
// renormalize surviving weights so the sum matches `routed_scale` (preserving output variance).
__global__ void moe_route_tail_skip_kernel(const int32_t* __restrict__ topk_ids,
                                           float* __restrict__ topk_weights,
                                           const void* const* __restrict__ d_expert_table,
                                           int32_t moe_idx,
                                           int32_t n_tokens,
                                           int32_t n_experts,
                                           int32_t top_k,
                                           int32_t skip_rank,
                                           float routed_scale) {
    const int32_t t = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (t >= n_tokens) return;
    const int32_t* ids = topk_ids + static_cast<size_t>(t) * static_cast<size_t>(top_k);
    float* w = topk_weights + static_cast<size_t>(t) * static_cast<size_t>(top_k);
    const size_t base = static_cast<size_t>(moe_idx) * static_cast<size_t>(n_experts);
    float orig_sum = 0.0f;
    float kept_sum = 0.0f;
    bool dropped_any = false;
    for (int32_t k = 0; k < top_k; ++k) {
        const float wk = w[k];
        orig_sum += wk;
        const int32_t eid = ids[k];
        const bool on_card = (eid >= 0 && eid < n_experts && d_expert_table[base + static_cast<size_t>(eid)] != nullptr);
        if (k >= skip_rank && !on_card) {
            w[k] = 0.0f;
            dropped_any = true;
        } else {
            kept_sum += wk;
        }
    }
    if (dropped_any && kept_sum > 1e-8f) {
        const float target = (orig_sum > 0.0f) ? orig_sum : routed_scale;
        const float scale = target / kept_sum;
        for (int32_t k = 0; k < top_k; ++k) {
            w[k] *= scale;
        }
    }
}

// Priority 3: Compute-bound prefill override (T > 16) for W4A4 / 1-term FP4 block-scaled projections.
// Uses IEEE FP32 accumulation over 16-element micro-blocks so fast_math.allow remains 0.
__device__ __forceinline__ float decode_fp4_e2m1(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0xFu];
}

__global__ void prefill_fp4_linear_kernel(const float* __restrict__ x,
                                          const uint8_t* __restrict__ w_packed,
                                          float* __restrict__ y,
                                          int32_t n_tokens,
                                          int32_t rows,
                                          int32_t cols,
                                          int32_t ld_y) {
    const int32_t r = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    if (r >= rows || t >= n_tokens) return;
    const float* x_row = x + static_cast<size_t>(t) * static_cast<size_t>(cols);
    const int32_t n_blocks = cols / 16;
    // Packed layout per 16-element block: 2 bytes BF16 block scale + 8 bytes (16 x 4-bit FP4 E2M1).
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 10u;
    const uint8_t* w_row = w_packed + static_cast<size_t>(r) * row_bytes;
    float acc = 0.0f;
    for (int32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 10u;
        const uint16_t raw_s = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float scale = bf16_to_f32(raw_s);
        float blk_dot = 0.0f;
        const float* xb = x_row + static_cast<size_t>(b) * 16u;
        for (int32_t i = 0; i < 8; ++i) {
            const uint8_t byte = blk[2 + i];
            blk_dot = fmaf(xb[2 * i], decode_fp4_e2m1(byte & 0xFu), blk_dot);
            blk_dot = fmaf(xb[2 * i + 1], decode_fp4_e2m1((byte >> 4) & 0xFu), blk_dot);
        }
        acc = fmaf(scale, blk_dot, acc);
    }
    y[static_cast<size_t>(t) * static_cast<size_t>(ld_y) + static_cast<size_t>(r)] = acc;
}

// Priority 4: Lossy KV pack/unpack (k8v5, k8v4, and Hadamard-rotated nvfp4) with IEEE math.
__device__ __forceinline__ uint8_t encode_fp4_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a < 5.0f) mag = 6u;
    else mag = 7u;
    return sign | mag;
}

__global__ void kv_pack_group16_kernel(const uint16_t* __restrict__ src_bf16,
                                       uint8_t* __restrict__ dst_packed,
                                       int32_t n_rows,
                                       int32_t head_dim,
                                       uint32_t mode) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t g = static_cast<int32_t>(threadIdx.x);
    const int32_t n_groups = head_dim / 16;
    if (row >= n_rows || g >= n_groups) return;
    const uint16_t* in = src_bf16 + static_cast<size_t>(row) * static_cast<size_t>(head_dim) + static_cast<size_t>(g) * 16u;
    float vals[16];
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        vals[i] = bf16_to_f32(in[i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
    if (mode == static_cast<uint32_t>(KvPackMode::NvFp4Hadamard)) {
        // 16-point normalized Walsh-Hadamard transform (inv_sqrt16 = 0.25f).
        for (int step = 1; step < 16; step <<= 1) {
            for (int i = 0; i < 16; i += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    const float a = vals[i + j];
                    const float b = vals[i + j + step];
                    vals[i + j] = a + b;
                    vals[i + j + step] = a - b;
                }
            }
        }
        amax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            vals[i] *= 0.25f;
            amax = fmaxf(amax, fabsf(vals[i]));
        }
        const float scale = (amax > 1e-8f) ? (amax / 6.0f) : 1.0f;
        const float inv_s = 1.0f / scale;
        uint8_t* out = dst_packed + (static_cast<size_t>(row) * static_cast<size_t>(n_groups) + static_cast<size_t>(g)) * 10u;
        const uint16_t raw_s = f32_to_bf16(scale);
        out[0] = static_cast<uint8_t>(raw_s & 0xFFu);
        out[1] = static_cast<uint8_t>((raw_s >> 8) & 0xFFu);
        for (int i = 0; i < 8; ++i) {
            const uint8_t lo = encode_fp4_e2m1(vals[2 * i] * inv_s);
            const uint8_t hi = encode_fp4_e2m1(vals[2 * i + 1] * inv_s);
            out[2 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
        return;
    }
    // Symmetric group-16 quantization for k8v5 (qmax=127) and k8v4 (qmax=127 on 8-bit container, 4/5-bit levels).
    const float qmax = (mode == static_cast<uint32_t>(KvPackMode::K8V4)) ? 7.0f : 15.0f;
    const float scale = (amax > 1e-8f) ? (amax / qmax) : 1.0f;
    const float inv_s = 1.0f / scale;
    uint8_t* out = dst_packed + (static_cast<size_t>(row) * static_cast<size_t>(n_groups) + static_cast<size_t>(g)) * 18u;
    const uint16_t raw_s = f32_to_bf16(scale);
    out[0] = static_cast<uint8_t>(raw_s & 0xFFu);
    out[1] = static_cast<uint8_t>((raw_s >> 8) & 0xFFu);
    for (int i = 0; i < 16; ++i) {
        const float qf = fmaxf(-qmax, fminf(qmax, rintf(vals[i] * inv_s)));
        out[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(qf));
    }
}

__global__ void kv_unpack_group16_kernel(const uint8_t* __restrict__ src_packed,
                                         uint16_t* __restrict__ dst_bf16,
                                         int32_t n_rows,
                                         int32_t head_dim,
                                         uint32_t mode) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t g = static_cast<int32_t>(threadIdx.x);
    const int32_t n_groups = head_dim / 16;
    if (row >= n_rows || g >= n_groups) return;
    uint16_t* out = dst_bf16 + static_cast<size_t>(row) * static_cast<size_t>(head_dim) + static_cast<size_t>(g) * 16u;
    if (mode == static_cast<uint32_t>(KvPackMode::NvFp4Hadamard)) {
        const uint8_t* in = src_packed + (static_cast<size_t>(row) * static_cast<size_t>(n_groups) + static_cast<size_t>(g)) * 10u;
        const uint16_t raw_s = static_cast<uint16_t>(in[0]) | (static_cast<uint16_t>(in[1]) << 8);
        const float scale = bf16_to_f32(raw_s);
        float vals[16];
        for (int i = 0; i < 8; ++i) {
            vals[2 * i] = decode_fp4_e2m1(in[2 + i] & 0xFu) * scale;
            vals[2 * i + 1] = decode_fp4_e2m1((in[2 + i] >> 4) & 0xFu) * scale;
        }
        // Inverse 16-point normalized Walsh-Hadamard transform (self-inverse).
        for (int step = 1; step < 16; step <<= 1) {
            for (int i = 0; i < 16; i += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    const float a = vals[i + j];
                    const float b = vals[i + j + step];
                    vals[i + j] = a + b;
                    vals[i + j + step] = a - b;
                }
            }
        }
        for (int i = 0; i < 16; ++i) out[i] = f32_to_bf16(vals[i] * 0.25f);
        return;
    }
    const uint8_t* in = src_packed + (static_cast<size_t>(row) * static_cast<size_t>(n_groups) + static_cast<size_t>(g)) * 18u;
    const uint16_t raw_s = static_cast<uint16_t>(in[0]) | (static_cast<uint16_t>(in[1]) << 8);
    const float scale = bf16_to_f32(raw_s);
    for (int i = 0; i < 16; ++i) {
        const float v = static_cast<float>(static_cast<int8_t>(in[2 + i])) * scale;
        out[i] = f32_to_bf16(v);
    }
}

}  // namespace

int launch_moe_route_prior(const MoERouteViewDev& view, float lambda, cudaStream_t stream) {
    if (view.router_logits == nullptr || view.d_expert_table == nullptr || view.n_tokens <= 0 || view.n_experts <= 0) {
        return 0;
    }
    if (lambda <= 0.0f) return 0;
    constexpr int kThreads = 256;
    dim3 grid(static_cast<unsigned>(view.n_tokens),
              static_cast<unsigned>((view.n_experts + kThreads - 1) / kThreads));
    moe_route_prior_kernel<<<grid, kThreads, 0, stream>>>(
        view.router_logits, view.d_expert_table, view.moe_idx, view.n_tokens, view.n_experts, lambda);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int launch_moe_route_tail_skip(const MoERouteViewDev& view, int32_t skip_rank, cudaStream_t stream) {
    if (view.topk_ids == nullptr || view.topk_weights == nullptr || view.d_expert_table == nullptr ||
        view.n_tokens <= 0 || view.top_k <= 1 || skip_rank <= 0 || skip_rank >= view.top_k) {
        return 0;
    }
    constexpr int kThreads = 64;
    const unsigned blocks = static_cast<unsigned>((view.n_tokens + kThreads - 1) / kThreads);
    moe_route_tail_skip_kernel<<<blocks, kThreads, 0, stream>>>(
        view.topk_ids, view.topk_weights, view.d_expert_table, view.moe_idx, view.n_tokens, view.n_experts,
        view.top_k, skip_rank, view.routed_scale);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int launch_prefill_linear_override(const LinearOverrideDesc& desc, void* /*workspace*/, size_t /*workspace_sz*/,
                                   cudaStream_t stream) {
    if (desc.n_tokens <= 16 || desc.n_mats <= 0 || desc.n_mats > 3 || desc.x.ptr == nullptr) return -1;
    const float* x_f32 = static_cast<const float*>(desc.x.ptr);
    constexpr int kThreads = 128;
    for (int32_t i = 0; i < desc.n_mats; ++i) {
        const auto& m = desc.mats[i];
        if (m.weight_ptr == nullptr || m.y_f32 == nullptr || m.rows <= 0 || m.cols <= 0 || (m.cols % 16) != 0) {
            return -1;
        }
        dim3 grid(static_cast<unsigned>((m.rows + kThreads - 1) / kThreads),
                  static_cast<unsigned>(desc.n_tokens));
        prefill_fp4_linear_kernel<<<grid, kThreads, 0, stream>>>(
            x_f32, static_cast<const uint8_t*>(m.weight_ptr), m.y_f32, desc.n_tokens, m.rows, m.cols, m.ld_y);
        if (cudaGetLastError() != cudaSuccess) return -1;
    }
    return 0;
}

int launch_kv_pack(const void* src_bf16, void* dst_packed, int32_t n_rows, int32_t head_dim, KvPackMode mode,
                   cudaStream_t stream) {
    if (mode == KvPackMode::None || src_bf16 == nullptr || dst_packed == nullptr || n_rows <= 0 || head_dim <= 0 ||
        (head_dim % 16) != 0) {
        return -1;
    }
    const int32_t n_groups = head_dim / 16;
    kv_pack_group16_kernel<<<static_cast<unsigned>(n_rows), static_cast<unsigned>(n_groups), 0, stream>>>(
        static_cast<const uint16_t*>(src_bf16), static_cast<uint8_t*>(dst_packed), n_rows, head_dim,
        static_cast<uint32_t>(mode));
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int launch_kv_unpack(const void* src_packed, void* dst_bf16, int32_t n_rows, int32_t head_dim, KvPackMode mode,
                     cudaStream_t stream) {
    if (mode == KvPackMode::None || src_packed == nullptr || dst_bf16 == nullptr || n_rows <= 0 || head_dim <= 0 ||
        (head_dim % 16) != 0) {
        return -1;
    }
    const int32_t n_groups = head_dim / 16;
    kv_unpack_group16_kernel<<<static_cast<unsigned>(n_rows), static_cast<unsigned>(n_groups), 0, stream>>>(
        static_cast<const uint8_t*>(src_packed), static_cast<uint16_t*>(dst_bf16), n_rows, head_dim,
        static_cast<uint32_t>(mode));
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

}  // namespace moengine::plugins::basalt_speed
