// src/models/nemochonk/session_internal.hpp - shared helpers and NemochonkCpuPool across NemochonkSession TUs.
#pragma once

#include "models/nemochonk/session.hpp"

#include "moengine/core/conversation_cache.hpp"
#include "moengine/core/device_copy.hpp"
#include "moengine/kernels/bf16_gemv.hpp"
#include "moengine/kernels/cpu/expert_layout.hpp"
#include "moengine/kernels/cpu/mxfp4_avx2.hpp"
#include "moengine/kernels/cpu/mxfp4_act_vnni.hpp"
#include "moengine/kernels/cpu/mxfp4_mxfp8_avx2.hpp"
#include "moengine/kernels/cpu/pool.hpp"
#include "moengine/kernels/mxfp4_expert.hpp"
#include "moengine/kernels/dense_ops.hpp"
#include "moengine/kernels/expert_plan.hpp"
#include "moengine/kernels/elementwise.hpp"
#include "moengine/kernels/logprobs.hpp"
#include "moengine/kernels/mx_screen.hpp"
#include "moengine/kernels/pdl.hpp"
#include "moengine/kernels/native_mmvq.hpp"
#include "moengine/kernels/row_norm.hpp"
#include "moengine/kernels/sampler.hpp"
#include "moengine/prefill/moe_mxfp8.hpp"
#include "moengine/log.hpp"
#include "moengine/models/nemochonk/elastic_kv.hpp"
#include "moengine/platform/compiler.hpp"
#include "moengine/platform/memory.hpp"
#include "models/nemochonk/cache_layout.hpp"
#include "models/nemochonk/kernels/dsa_kernels.hpp"
#include "models/nemochonk/kernels/gdp_kernels.hpp"
#include "models/nemochonk/kernels/nemochonk_kernels.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>


namespace moengine::models::nemochonk {

namespace p8 = moengine::prefill::mxfp8;
template <typename T>
bool dev_alloc(T*& ptr, size_t count) {
    if (count == 0) {
        ptr = nullptr;
        return true;
    }
    return cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)) == cudaSuccess;
}

template <typename T>
void dev_free(T*& ptr) {
    if (ptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

template <typename T>
bool host_alloc(T*& ptr, size_t count) {
    if (count == 0) {
        ptr = nullptr;
        return true;
    }
    return cudaMallocHost(reinterpret_cast<void**>(&ptr), count * sizeof(T)) == cudaSuccess;
}

// Host side of the mapped doorbell handshake: system-scope acquire on seq (published by the GPU after it fills the
// miss list / latent_in) and release on done (after the CPU workers have written latent_cpu).
inline uint32_t doorbell_host_seq_load(const kernels::NemochonkDoorbellLayer* lay) {
    return std::atomic_ref<uint32_t>(const_cast<uint32_t&>(lay->seq)).load(std::memory_order_acquire);
}

inline void doorbell_host_done_store(kernels::NemochonkDoorbellLayer* lay, uint32_t win_seq) {
    std::atomic_ref<uint32_t>(lay->done).store(win_seq, std::memory_order_release);
}

// Waits for the GPU to publish `win_seq` on `lay->seq`. Polls `cudaStreamQuery(cu)` only once every
// `kPollStride` spin iterations (zero hot-path overhead) so a GPU fault or aborted launch fails fast
// with the real CUDA error instead of hanging until the 60s stall watchdog fires.
inline bool doorbell_host_wait_seq(kernels::NemochonkDoorbell* h_doorbell,
                                   const kernels::NemochonkDoorbellLayer* lay, uint32_t win_seq,
                                   cudaStream_t cu, const char* context, int layer_idx,
                                   uint32_t& seq_val, std::string& err) {
    constexpr uint32_t kPollStride = 4096u;
    uint32_t spins = 0;
    while (true) {
        seq_val = doorbell_host_seq_load(lay);
        if ((seq_val >> 8) == win_seq) return true;
        if ((++spins & (kPollStride - 1u)) == 0u) {
            const cudaError_t q = cudaStreamQuery(cu);
            if (q != cudaErrorNotReady) {
                seq_val = doorbell_host_seq_load(lay);
                if ((seq_val >> 8) == win_seq) return true;
                if (h_doorbell) {
                    std::atomic_ref<uint32_t>(const_cast<uint32_t&>(h_doorbell->abort_flag))
                        .store(1u, std::memory_order_release);
                }
                if (q != cudaSuccess) {
                    err = std::string("nemochonk ") + context + " doorbell layer " + std::to_string(layer_idx) +
                          " GPU stream error: " + cudaGetErrorString(q);
                } else {
                    err = std::string("nemochonk ") + context + " doorbell layer " + std::to_string(layer_idx) +
                          " stream completed without ringing win_seq=" + std::to_string(win_seq) +
                          " (observed seq=" + std::to_string(seq_val >> 8) + ")";
                }
                return false;
            }
        }
        moengine::platform::cpu_relax();
    }
}

template <typename T>
void host_free(T*& ptr) {
    if (ptr) {
        cudaFreeHost(ptr);
        ptr = nullptr;
    }
}

inline void bf16_tiny_linear(const float* x, const uint16_t* w, float* y, int T, int n_in, int n_out, void* stream) {
    if (T == 1) {
        moengine::kernels::bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream);
    } else {
        moengine::kernels::bf16_gemv_fp32_mmvf_multi(x, n_in, w, y, n_out, n_in, n_out, T, stream);
    }
}

// Affine LayerNorm for one indexer q/k norm: the block-a-row kernel when the width suits it (a multiple of 4, at most
// 8192), the host-exact one-a-thread-a-row kernel otherwise. Both are affine LayerNorm of the same row to within fp32
// rounding; the dispatch keeps the eager, graphed, and MTP paths on the same kernel for a given width.
inline void indexer_layernorm(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                       void* stream) {
    if (n % 4 == 0 && n <= 8192) {
        moengine::kernels::layernorm_rows(x, w, b, n_tokens, n, eps, out, stream);
    } else {
        moengine::kernels::layernorm_affine_rows(x, w, b, n_tokens, n, eps, out, stream);
    }
}

struct CpuExpertGroup {
    int expert_id = 0;
    int p0 = 0;
    int p1 = 0;
};

// Exact IEEE FP32 -> E4M3 (FN, satfinite, round-to-nearest-even) matching __nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3).
inline uint8_t f32_to_e4m3_cpu(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u == 0u) return sign;
    // Clamp to max finite E4M3 (448.0f -> 0x7E)
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    const int exp_f32 = static_cast<int>((abs_u >> 23) & 0xFFu) - 127;
    const uint32_t mant_f32 = abs_u & 0x7FFFFFu;
    int e4 = exp_f32 + 7;
    if (e4 > 0) {
        // Normal E4M3: 3 mantissa bits, round-to-nearest-even from 23 bits (shift 20).
        const uint32_t rem = mant_f32 & 0xFFFFFu;
        uint32_t m3 = mant_f32 >> 20;
        if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
            ++m3;
            if (m3 == 8u) {
                m3 = 0u;
                ++e4;
            }
        }
        if (e4 > 15 || (e4 == 15 && m3 > 6u)) return static_cast<uint8_t>(sign | 0x7Eu);
        return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | m3);
    }
    // Subnormal E4M3: value = m3 * 2^-9
    const int shift = 21 - e4;
    if (shift >= 25) return sign;
    const uint32_t full = 0x800000u | mant_f32;
    const uint32_t half = 1u << (shift - 1);
    const uint32_t mask = (1u << shift) - 1u;
    uint32_t m3 = full >> shift;
    const uint32_t rem = full & mask;
    if (rem > half || (rem == half && (m3 & 1u))) ++m3;
    if (m3 >= 8u) return static_cast<uint8_t>(sign | (1u << 3));  // smallest normal
    return static_cast<uint8_t>(sign | m3);
}

inline const float* e4m3_to_f32_lut() {
    static const auto lut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            const float s = (i & 0x80) ? -1.0f : 1.0f;
            const int e = (i >> 3) & 0xF;
            const int m = i & 0x7;
            if (e == 0) {
                t[static_cast<size_t>(i)] = s * std::ldexp(static_cast<float>(m), -9);
            } else if (e == 15 && m == 7) {
                t[static_cast<size_t>(i)] = 0.0f;
            } else {
                t[static_cast<size_t>(i)] = s * std::ldexp(static_cast<float>(8 + m), e - 10);
            }
        }
        return t;
    }();
    return lut.data();
}

inline float ue8m0_to_f32_cpu(uint8_t sb) {
    uint32_t bits = (sb == 0u) ? 0x00400000u : (static_cast<uint32_t>(sb) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Quantize `cols` (multiple of 128) FP32 values to exact MXFP8 E4M3 LUT values + UE8M0 FP32 scales in one pass.
// Bit-identical to quantize_f32_mxfp8_row_cpu + E4M3 table lookup, eliminating all per-expert E4M3 gather overhead.
inline void quantize_f32_to_mxfp8_deq_cpu(const float* src, int cols, float* dst_deq, float* dst_scales) {
    const float* e4m3 = e4m3_to_f32_lut();
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const float* p = src + static_cast<size_t>(b) * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(p[i]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            dst_scales[b] = 0.0f;
            float* d = dst_deq + static_cast<size_t>(b) * 32;
            std::memset(d, 0, 32 * sizeof(float));
            continue;
        }
        uint8_t sb = 0u;
        float inv = 0.0f;
        {
            const float ratio = amax * (1.0f / 448.0f);
            uint32_t bits = 0;
            std::memcpy(&bits, &ratio, sizeof(bits));
            int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
            if (e < -127) e = -127;
            if (e > 127) e = 127;
            sb = static_cast<uint8_t>(e + 127);
            uint32_t inv_bits = (sb == 0u) ? 0x7F000000u : (static_cast<uint32_t>(254 - sb) << 23);
            std::memcpy(&inv, &inv_bits, sizeof(inv));
        }
        dst_scales[b] = ue8m0_to_f32_cpu(sb);
        float* d = dst_deq + static_cast<size_t>(b) * 32;
        for (int i = 0; i < 32; ++i) d[i] = e4m3[f32_to_e4m3_cpu(p[i] * inv)];
    }
}

// Exact CPU MXFP4 (17 B per 32 elements: 1 UE8M0 + 16 B nibbles) x pre-decoded MXFP8 rows dot product.
inline void mxfp4_mxfp8_deq_rows_cpu(const uint8_t* w_base, size_t w_row_bytes, int n_in,
                                     const float* const* x_deq_ptrs, const float* const* x_scale_ptrs, int nt,
                                     float* const* out_ptrs, int r0, int nr) {
    if (moengine::kernels::cpu::cpu_avx2_ok()) {
        moengine::kernels::cpu::mxfp4_mxfp8_deq_rows_avx2(w_base, w_row_bytes, n_in, x_deq_ptrs, x_scale_ptrs, nt,
                                                          out_ptrs, r0, nr);
        return;
    }
    static constexpr float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    const int nb = n_in / 32;
    for (int r = 0; r < nr; ++r) {
        const uint8_t* w_row = w_base + static_cast<size_t>(r0 + r) * w_row_bytes;
        for (int j = 0; j < nt; ++j) {
            const float* xd = x_deq_ptrs[j];
            const float* xs = x_scale_ptrs ? x_scale_ptrs[j] : nullptr;
            float lane_acc[32] = {};
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wb = w_row + static_cast<size_t>(b) * 17;
                const float sw = ue8m0_to_f32_cpu(wb[0]);
                const uint8_t* qs = wb + 1;
                const float sx = xs ? xs[b] : 1.0f;
                const float* xb = xd + static_cast<size_t>(b) * 32;
                float t[16];
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = qs[i];
                    t[i] = std::fmaf(kE2M1[byte >> 4], xb[i + 16], kE2M1[byte & 0x0Fu] * xb[i]);
                }
                float v[8];
                for (int i = 0; i < 8; ++i) v[i] = t[i] + t[i + 8];
                const float s = ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
                lane_acc[b & 31] = std::fmaf(sw * sx, s, lane_acc[b & 31]);
            }
            for (int off = 16; off > 0; off >>= 1) {
                for (int i = 0; i < off; ++i) lane_acc[i] += lane_acc[i + off];
            }
            out_ptrs[j][r] = lane_acc[0];
        }
    }
}


// Exact CPU MXFP4 (17 B per 32 elements: 1 UE8M0 + 16 B nibbles) x Mxfp4ActBlock32 rows dot product.
// Dispatches to AVX-VNNI (`vpdpbusd`) -> AVX2 -> scalar, matching GPU `mxfp4_expert_w1/w2_grouped` bit-for-bit.
inline void mxfp4_act_quantize_row_cpu(const float* src, moengine::kernels::Mxfp4ActBlock32* dst, int cols) {
    if (moengine::kernels::cpu::cpu_avx2_ok()) {
        moengine::kernels::cpu::mxfp4_act_quantize_row_avx2(src, dst, cols);
        return;
    }
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const float* p = src + static_cast<size_t>(b) * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(p[i]);
            if (a > amax) amax = a;
        }
        dst[b].scale = amax * (1.0f / 127.0f);
        if (amax == 0.0f) {
            std::memset(dst[b].qs, 0, 32);
            continue;
        }
        const float inv = 127.0f / amax;
        for (int i = 0; i < 32; ++i) {
            int q = static_cast<int>(std::nearbyintf(p[i] * inv));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[b].qs[i] = static_cast<int8_t>(q);
        }
    }
}

inline void mxfp4_act_rows_cpu(const uint8_t* w_base, size_t w_row_bytes, int n_in,
                               const moengine::kernels::Mxfp4ActBlock32* const* x_ptrs, int nt,
                               float* const* out_ptrs, int r0, int nr) {
    if (moengine::kernels::cpu::cpu_avxvnni_ok()) {
        moengine::kernels::cpu::mxfp4_act_rows_vnni(w_base, w_row_bytes, n_in, x_ptrs, nt, out_ptrs, r0, nr);
        return;
    }
    if (moengine::kernels::cpu::cpu_avx2_ok()) {
        moengine::kernels::cpu::mxfp4_act_rows_avx2(w_base, w_row_bytes, n_in, x_ptrs, nt, out_ptrs, r0, nr);
        return;
    }
    static constexpr int8_t kE2M1_2x[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int nb = n_in / 32;
    for (int r = 0; r < nr; ++r) {
        const uint8_t* w_row = w_base + static_cast<size_t>(r0 + r) * w_row_bytes;
        for (int j = 0; j < nt; ++j) {
            const auto* xt = x_ptrs[j];
            float lane_acc[32] = {};
            for (int b = 0; b < nb; ++b) {
                const float sx = xt[b].scale;
                if (sx == 0.0f) continue;
                const uint8_t* wb = w_row + static_cast<size_t>(b) * 17;
                const float sw = ue8m0_to_f32_cpu(wb[0]) * 0.5f;
                const uint8_t* qs = wb + 1;
                int32_t sumi = 0;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = qs[i];
                    sumi += static_cast<int32_t>(kE2M1_2x[byte & 0x0Fu]) * static_cast<int32_t>(xt[b].qs[i]);
                    sumi += static_cast<int32_t>(kE2M1_2x[byte >> 4]) * static_cast<int32_t>(xt[b].qs[i + 16]);
                }
                lane_acc[b & 31] = std::fmaf(sw * sx, static_cast<float>(sumi), lane_acc[b & 31]);
            }
            for (int off = 16; off > 0; off >>= 1) {
                for (int i = 0; i < off; ++i) lane_acc[i] += lane_acc[i + off];
            }
            out_ptrs[j][r] = lane_acc[0];
        }
    }
}

inline void mxfp4_w2_colmajor_sparse_cpu(const uint8_t* w2_base, int n_in, int tile0, int n_tiles,
                                         const float* const* h_ptrs, int nt, float* const* out_ptrs) {
    if (moengine::kernels::cpu::cpu_avx2_ok()) {
        moengine::kernels::cpu::mxfp4_w2_colmajor_sparse_avx2(w2_base, n_in, tile0, n_tiles, h_ptrs, nt, out_ptrs);
        return;
    }
    static constexpr float kE2M1_2x[16] = {0.f,  1.f,  2.f,  3.f,  4.f,  6.f,  8.f,  12.f,
                                           0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
    const size_t col_bytes = static_cast<size_t>(n_in >> 1);
    const size_t tile_bytes = static_cast<size_t>(n_in) * 17;
    for (int t = 0; t < nt; ++t) {
        const float* ht = h_ptrs[t];
        float* ot = out_ptrs[t];
        for (int ti = 0; ti < n_tiles; ++ti) {
            const float* h32 = ht + static_cast<size_t>(ti) * 32;
            const uint8_t* tile = w2_base + static_cast<size_t>(tile0 + ti) * tile_bytes;
            const uint8_t* tile_cols = tile + n_in;
            for (int c = 0; c < 32; ++c) {
                const float hc = h32[c];
                if (hc <= 0.0f) continue;
                const uint8_t* col = tile_cols + static_cast<size_t>(c) * col_bytes;
                for (int r_blk = 0; r_blk < n_in; r_blk += 32) {
                    const uint8_t* blk = col + static_cast<size_t>(r_blk >> 1);
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t byte = blk[i];
                        const int r0 = r_blk + i;
                        const int r1 = r_blk + 16 + i;
                        ot[r0] += hc * (ue8m0_to_f32_cpu(tile[r0]) * 0.5f) * kE2M1_2x[byte & 0x0Fu];
                        ot[r1] += hc * (ue8m0_to_f32_cpu(tile[r1]) * 0.5f) * kE2M1_2x[byte >> 4];
                    }
                }
            }
        }
    }
}

/// Persistent spin-then-park multi-core worker pool for RAM-resident MXFP4 experts using Mxfp4ActBlock32 activations.
/// - Lock-free wakeup when workers are spinning (zero mutex/futex per layer).
/// - Task-completion wait (`done_tasks == total_done`) with host-thread participation so a preempted straggler
///   worker never stalls the GPU doorbell.
/// - Row-sliced decode mode (128-row W1 slices, 64-row W2 slices) so P-cores dynamically steal more work than E-cores.
class NemochonkCpuPool {
public:
    static constexpr int kRowSliceMaxT = 64;

    NemochonkCpuPool(int n_workers, int max_chunk, int latent_dim, int ff_dim,
                     moengine::kernels::cpu::PoolAffinity affinity = moengine::kernels::cpu::PoolAffinity::Auto)
        : n_workers_(std::max(1, n_workers)),
          latent_dim_(latent_dim),
          ff_dim_(ff_dim),
          x_nb_(latent_dim / 32),
          h_nb_(ff_dim / 32) {
        x_act_.resize(static_cast<size_t>(max_chunk) * static_cast<size_t>(x_nb_));
        shared_h_stride_t_ = 16;
        const int w1_slices = (ff_dim_ + kW1SliceRows - 1) / kW1SliceRows;
        slice_out_.resize(static_cast<size_t>(n_workers_) * static_cast<size_t>(w1_slices) *
                          static_cast<size_t>(shared_h_stride_t_) * static_cast<size_t>(latent_dim_));
        host_h_fp32_.resize(static_cast<size_t>(kRowSliceMaxT) * static_cast<size_t>(ff_dim_));
        host_o_fp32_.resize(static_cast<size_t>(kRowSliceMaxT) * static_cast<size_t>(latent_dim_));
        const auto topo = moengine::kernels::cpu::detect_cpu_topology(/*skip_first=*/true, affinity);
        workers_.reserve(static_cast<size_t>(n_workers_));
        for (int ti = 0; ti < n_workers_; ++ti) {
            workers_.emplace_back([this, ti]() { worker_loop(ti); });
            if (!topo.worker_cores.empty()) {
                const int core_id = topo.worker_cores[static_cast<size_t>(ti) % topo.worker_cores.size()];
                (void) moengine::platform::pin_thread_to_cpus(workers_.back(), {core_id});
            }
        }
    }

    ~NemochonkCpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    void start(const uint8_t* layer_base, uint64_t blob_bytes, size_t w1_bytes, float clamp_s,
               const float* h_latent_in, int T, const CpuExpertGroup* groups, int n_groups, const int32_t* tokens,
               const float* weights, const int32_t* pair_slots, int topk, float* out_slots = nullptr,
               bool compact_out = false) {
        if (n_groups <= 0) {
            active_ = false;
            return;
        }
        // Quantize input rows ONCE for the entire layer into compact Mxfp4ActBlock32 blocks.
        for (int t = 0; t < T; ++t) {
            mxfp4_act_quantize_row_cpu(h_latent_in + static_cast<size_t>(t) * latent_dim_,
                                       x_act_.data() + static_cast<size_t>(t) * x_nb_, latent_dim_);
        }
        const bool row_slice = (n_groups < n_workers_ && T <= kRowSliceMaxT);
        const int w1_slices = (ff_dim_ + kW1SliceRows - 1) / kW1SliceRows;
        if (row_slice) {
            int max_nt = 1;
            for (int g = 0; g < n_groups; ++g) max_nt = std::max(max_nt, groups[g].p1 - groups[g].p0);
            if (max_nt > shared_h_stride_t_) {
                shared_h_stride_t_ = max_nt;
                slice_out_.resize(static_cast<size_t>(n_workers_) * static_cast<size_t>(w1_slices) *
                                  static_cast<size_t>(shared_h_stride_t_) * static_cast<size_t>(latent_dim_));
            }
        }
        if (out_slots == nullptr) {
            pair_out_.assign(static_cast<size_t>(T) * static_cast<size_t>(topk) * latent_dim_, 0.0f);
        }

        const uint64_t next_ep = epoch_.load(std::memory_order_relaxed) + 1;
        Job& j = jobs_[next_ep & (kJobRing - 1)];
        j.layer_base = layer_base;
        j.blob_bytes = blob_bytes;
        j.w1_bytes = w1_bytes;
        j.clamp_s = clamp_s;
        j.inv_clamp = 1.0f / clamp_s;
        j.T = T;
        j.topk = topk;
        j.n_groups = n_groups;
        j.groups.assign(groups, groups + n_groups);
        j.tokens = tokens;
        j.weights = weights;
        j.pair_slots = pair_slots;
        j.out_slots = out_slots;
        j.compact_out = compact_out;
        j.row_slice_mode = row_slice;
        j.shared_h_stride_t = shared_h_stride_t_;
        j.w1_slices = w1_slices;
        j.total_w1 = n_groups * w1_slices;
        j.total_done = n_groups;
        j.next_task.store(0, std::memory_order_relaxed);
        j.done_tasks.store(0, std::memory_order_relaxed);
        if (row_slice) {
            for (int g = 0; g < n_groups; ++g) j.group_slices_done[g].store(0, std::memory_order_relaxed);
        }

        cur_job_ = &j;
        active_ = true;

        // Lock-free publish: only acquire mutex + cv_.notify_all() if at least one worker is parked.
        if (sleeping_.load(std::memory_order_acquire) == 0) {
            epoch_.store(next_ep, std::memory_order_release);
        } else {
            {
                std::lock_guard<std::mutex> lk(mu_);
                epoch_.store(next_ep, std::memory_order_release);
            }
            cv_.notify_all();
        }
    }

    void wait_only() {
        if (!active_) return;
        Job& j = *cur_job_;
        run_job(j, host_h_fp32_, host_o_fp32_);
        while (j.done_tasks.load(std::memory_order_acquire) < j.total_done) {
            moengine::platform::cpu_relax();
        }
        active_ = false;
    }

    void wait(float* out_buf) {
        if (!active_) return;
        Job& j = *cur_job_;
        run_job(j, host_h_fp32_, host_o_fp32_);
        while (j.done_tasks.load(std::memory_order_acquire) < j.total_done) {
            moengine::platform::cpu_relax();
        }
        active_ = false;
        if (j.out_slots != nullptr) return;
        const size_t total = static_cast<size_t>(j.T) * latent_dim_;
        std::memset(out_buf, 0, total * sizeof(float));
        // Sum every (token, slot) pair in fixed slot order, independent of which worker computed it.
        for (int t = 0; t < j.T; ++t) {
            float* dst = out_buf + static_cast<size_t>(t) * latent_dim_;
            const float* base = pair_out_.data() + static_cast<size_t>(t) * j.topk * latent_dim_;
            for (int s = 0; s < j.topk; ++s) {
                const float* src = base + static_cast<size_t>(s) * latent_dim_;
                for (int k = 0; k < latent_dim_; ++k) dst[k] += src[k];
            }
        }
    }

private:
    static constexpr int kBatch = 8;
    static constexpr int kW1SliceRows = 128;
    static constexpr uint64_t kJobRing = 16;
    static constexpr int kMaxRowSliceGroups = 64;
    static constexpr std::chrono::milliseconds kSpinWindow{4};
    static constexpr unsigned kSpinClockMask = 255u;

    struct Job {
        const uint8_t* layer_base = nullptr;
        uint64_t blob_bytes = 0;
        size_t w1_bytes = 0;
        float clamp_s = 1.0f;
        float inv_clamp = 1.0f;
        int T = 0;
        int topk = 0;
        int n_groups = 0;
        std::vector<CpuExpertGroup> groups;
        const int32_t* tokens = nullptr;
        const float* weights = nullptr;
        const int32_t* pair_slots = nullptr;
        float* out_slots = nullptr;
        bool compact_out = false;
        bool row_slice_mode = false;
        int shared_h_stride_t = 16;
        int w1_slices = 0;
        int total_w1 = 0;
        int total_done = 0;
        alignas(64) std::atomic<int> next_task{0};
        alignas(64) std::atomic<int> done_tasks{0};
        std::atomic<int> group_slices_done[kMaxRowSliceGroups];
    };

    void run_job(Job& j, std::vector<float>& h_fp32, std::vector<float>& o_fp32) {
        using ActBlk = moengine::kernels::Mxfp4ActBlock32;
        const size_t w1_row_bytes = static_cast<size_t>(latent_dim_ / 32) * 17;

        if (!j.row_slice_mode) {
            const ActBlk* x_ptrs[kBatch];
            float* h_ptrs[kBatch];
            const float* hc_ptrs[kBatch];
            float* o_ptrs[kBatch];
            const int total_tiles = ff_dim_ / 32;

            while (true) {
                int gi = j.next_task.fetch_add(1, std::memory_order_relaxed);
                if (gi >= j.n_groups) break;
                const CpuExpertGroup& cg = j.groups[static_cast<size_t>(gi)];
                const uint8_t* blob = j.layer_base + static_cast<uint64_t>(cg.expert_id) * j.blob_bytes;
                const uint8_t* w1 = blob;
                const uint8_t* w2 = blob + j.w1_bytes;

                for (int p = cg.p0; p < cg.p1; p += kBatch) {
                    int nt = std::min(kBatch, cg.p1 - p);
                    for (int k = 0; k < nt; ++k) {
                        int tok = j.tokens[p + k];
                        x_ptrs[k] = x_act_.data() + static_cast<size_t>(tok) * x_nb_;
                        h_ptrs[k] = h_fp32.data() + static_cast<size_t>(k) * ff_dim_;
                        hc_ptrs[k] = h_ptrs[k];
                        o_ptrs[k] = o_fp32.data() + static_cast<size_t>(k) * latent_dim_;
                        std::memset(o_ptrs[k], 0, static_cast<size_t>(latent_dim_) * sizeof(float));
                    }
                    mxfp4_act_rows_cpu(w1, w1_row_bytes, latent_dim_, x_ptrs, nt, h_ptrs, 0, ff_dim_);
                    for (int k = 0; k < nt; ++k) {
                        float* hr = h_ptrs[k];
                        for (int r = 0; r < ff_dim_; ++r) {
                            float v = hr[r];
                            if (v > 0.0f) {
                                const float c = j.clamp_s * std::tanh(v * j.inv_clamp);
                                hr[r] = c * c;
                            } else {
                                hr[r] = 0.0f;
                            }
                        }
                    }
                    mxfp4_w2_colmajor_sparse_cpu(w2, latent_dim_, 0, total_tiles, hc_ptrs, nt, o_ptrs);
                    for (int k = 0; k < nt; ++k) {
                        const float* src = o_ptrs[k];
                        if (j.out_slots != nullptr) {
                            const int idx = j.compact_out ? (p + k) : j.pair_slots[p + k];
                            std::memcpy(j.out_slots + static_cast<size_t>(idx) * latent_dim_, src,
                                        static_cast<size_t>(latent_dim_) * sizeof(float));
                        } else {
                            int slot = j.pair_slots[p + k];
                            float wt = j.weights[p + k];
                            float* dst = pair_out_.data() + static_cast<size_t>(slot) * latent_dim_;
                            for (int r = 0; r < latent_dim_; ++r) dst[r] = wt * src[r];
                        }
                    }
                }
                j.done_tasks.fetch_add(1, std::memory_order_release);
            }
            return;
        }

        // Single-pass fused W1 + sparse col-major W2 row-sliced mode: ZERO W1->W2 spin barrier!
        const ActBlk* x_ptrs[kRowSliceMaxT];
        float* h_ptrs[kRowSliceMaxT];
        const float* hc_ptrs[kRowSliceMaxT];
        float* o_ptrs[kRowSliceMaxT];
        const size_t st_t = static_cast<size_t>(j.shared_h_stride_t);
        const size_t slice_stride = st_t * static_cast<size_t>(latent_dim_);
        const size_t grp_stride = static_cast<size_t>(j.w1_slices) * slice_stride;

        while (true) {
            int task = j.next_task.fetch_add(1, std::memory_order_relaxed);
            if (task >= j.total_w1) break;
            int gi = task / j.w1_slices;
            int si = task % j.w1_slices;
            int r0 = si * kW1SliceRows;
            int r1 = std::min(ff_dim_, r0 + kW1SliceRows);
            const int nr = r1 - r0;
            const CpuExpertGroup& cg = j.groups[static_cast<size_t>(gi)];
            int nt = cg.p1 - cg.p0;
            const uint8_t* blob = j.layer_base + static_cast<uint64_t>(cg.expert_id) * j.blob_bytes;
            const uint8_t* w1 = blob + static_cast<size_t>(r0) * w1_row_bytes;
            const uint8_t* w2 = blob + j.w1_bytes;
            float* sbase = slice_out_.data() + static_cast<size_t>(gi) * grp_stride + static_cast<size_t>(si) * slice_stride;
            for (int k = 0; k < nt; ++k) {
                int tok = j.tokens[cg.p0 + k];
                x_ptrs[k] = x_act_.data() + static_cast<size_t>(tok) * x_nb_;
                h_ptrs[k] = h_fp32.data() + static_cast<size_t>(k) * kW1SliceRows;
                hc_ptrs[k] = h_ptrs[k];
                o_ptrs[k] = sbase + static_cast<size_t>(k) * latent_dim_;
                std::memset(o_ptrs[k], 0, static_cast<size_t>(latent_dim_) * sizeof(float));
            }
            mxfp4_act_rows_cpu(w1, w1_row_bytes, latent_dim_, x_ptrs, nt, h_ptrs, 0, nr);
            for (int k = 0; k < nt; ++k) {
                float* hr = h_ptrs[k];
                for (int r = 0; r < nr; ++r) {
                    float v = hr[r];
                    if (v > 0.0f) {
                        const float c = j.clamp_s * std::tanh(v * j.inv_clamp);
                        hr[r] = c * c;
                    } else {
                        hr[r] = 0.0f;
                    }
                }
            }
            mxfp4_w2_colmajor_sparse_cpu(w2, latent_dim_, r0 / 32, nr / 32, hc_ptrs, nt, o_ptrs);

            // Last slice of expert `gi` reduces the partial slice outputs directly into `out_slots` / `pair_out_`.
            if (j.group_slices_done[gi].fetch_add(1, std::memory_order_acq_rel) == j.w1_slices - 1) {
                const float* gbase = slice_out_.data() + static_cast<size_t>(gi) * grp_stride;
                for (int k = 0; k < nt; ++k) {
                    float* dst = nullptr;
                    float wt = 1.0f;
                    if (j.out_slots != nullptr) {
                        const int idx = j.compact_out ? (cg.p0 + k) : j.pair_slots[cg.p0 + k];
                        dst = j.out_slots + static_cast<size_t>(idx) * latent_dim_;
                    } else {
                        int slot = j.pair_slots[cg.p0 + k];
                        wt = j.weights[cg.p0 + k];
                        dst = pair_out_.data() + static_cast<size_t>(slot) * latent_dim_;
                    }
                    const float* s0 = gbase + static_cast<size_t>(k) * latent_dim_;
                    std::memcpy(dst, s0, static_cast<size_t>(latent_dim_) * sizeof(float));
                    for (int s = 1; s < j.w1_slices; ++s) {
                        const float* ss = gbase + static_cast<size_t>(s) * slice_stride + static_cast<size_t>(k) * latent_dim_;
                        for (int r = 0; r < latent_dim_; ++r) dst[r] += ss[r];
                    }
                    if (j.out_slots == nullptr) {
                        for (int r = 0; r < latent_dim_; ++r) dst[r] *= wt;
                    }
                }
                j.done_tasks.fetch_add(1, std::memory_order_release);
            }
        }
    }

    void worker_loop(int /*ti*/) {
        std::vector<float> h_fp32(static_cast<size_t>(kRowSliceMaxT) * static_cast<size_t>(ff_dim_));
        std::vector<float> o_fp32(static_cast<size_t>(kRowSliceMaxT) * static_cast<size_t>(latent_dim_));
        uint64_t seen = 0;

        while (true) {
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) {
                const auto spin_start = std::chrono::steady_clock::now();
                for (unsigned spins = 0;;) {
                    moengine::platform::cpu_relax();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                    if ((++spins & kSpinClockMask) != 0) continue;
                    if (std::chrono::steady_clock::now() - spin_start >= kSpinWindow) break;
                }
            }
            if (cur == seen) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_.fetch_add(1, std::memory_order_acq_rel);
                cv_.wait(lk, [&]() { return epoch_.load(std::memory_order_acquire) != seen || stop_; });
                sleeping_.fetch_sub(1, std::memory_order_acq_rel);
                cur = epoch_.load(std::memory_order_acquire);
            }
            if (stop_) return;
            seen = cur;
            run_job(jobs_[cur & (kJobRing - 1)], h_fp32, o_fp32);
        }
    }

    int n_workers_ = 1;
    int latent_dim_ = 0;
    int ff_dim_ = 0;
    int x_nb_ = 0;
    int h_nb_ = 0;
    int shared_h_stride_t_ = 16;

    std::vector<moengine::kernels::Mxfp4ActBlock32> x_act_;
    std::vector<float> slice_out_;
    std::vector<float> host_h_fp32_;
    std::vector<float> host_o_fp32_;
    std::vector<float> pair_out_;
    std::vector<std::thread> workers_;

    std::mutex mu_;
    std::condition_variable cv_;
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> sleeping_{0};
    bool stop_ = false;
    bool active_ = false;
    Job* cur_job_ = nullptr;
    Job jobs_[kJobRing];
};

}  // namespace moengine::models::nemochonk
