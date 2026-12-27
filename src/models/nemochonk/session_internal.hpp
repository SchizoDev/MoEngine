// src/models/nemochonk/session_internal.hpp - shared helpers and NemochonkCpuPool across NemochonkSession TUs.
#pragma once

#include "models/nemochonk/session.hpp"

#include "moengine/core/conversation_cache.hpp"
#include "moengine/core/device_copy.hpp"
#include "moengine/kernels/bf16_gemv.hpp"
#include "moengine/kernels/cpu/expert_layout.hpp"
#include "moengine/kernels/cpu/mxfp4_avx2.hpp"
#include "moengine/kernels/cpu/mxfp4_mxfp8_avx2.hpp"
#include "moengine/kernels/cpu/q8_1_row.hpp"
#include "moengine/kernels/dense_ops.hpp"
#include "moengine/kernels/expert_plan.hpp"
#include "moengine/kernels/elementwise.hpp"
#include "moengine/kernels/logprobs.hpp"
#include "moengine/kernels/iq_kernels.hpp"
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
namespace mmq = moengine::prefill::mmq;
constexpr int kGgmlTypeMxfp4 = 39;

// The staged MXFP4 decode kernels (native_expert_grouped's staged/cp.async path) cover the 768 x 4096 gateless expert
// shape; other geometries keep the older grouped dp4a decode path.
inline bool staged_expert_shape_ok(const load::DirectMeta& m, int max_pairs) {
    return m.expert_latent_dim == 768 && m.expert_hidden_dim == 4096 && m.squared_relu_clamp > 0.0f &&
           m.num_experts > 0 && m.num_experts <= 512 && m.num_experts_per_tok > 0 &&
           max_pairs >= m.num_experts_per_tok && max_pairs <= moengine::kernels::kPlanMaxPairs;
}

inline moengine::kernels::NativeExpertLayout staged_expert_layout(const load::DirectMeta& m) {
    moengine::kernels::NativeExpertLayout L =
        moengine::kernels::native_expert_layout(kGgmlTypeMxfp4, kGgmlTypeMxfp4, m.expert_latent_dim, m.expert_hidden_dim);
    moengine::kernels::native_expert_gateless(L, m.squared_relu_clamp);
    return L;
}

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
        uint8_t sb = 0u;
        float inv = 0.0f;
        if (amax > 0.0f) {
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


/// Persistent spin-then-park multi-core worker pool for RAM-resident MXFP4 experts using pre-decoded MXFP8 activations.
/// - Prefill (n_groups >= n_workers or T > kRowSliceMaxT): expert-parallel across all workers.
/// - Decode  (n_groups <  n_workers && T <= kRowSliceMaxT): row-sliced W1 (256-row slices) -> spin barrier ->
///   row-sliced W2 (64-row slices) so even a single miss expert utilizes all CPU cores while overlapped with GPU!
class NemochonkCpuPool {
public:
    static constexpr int kRowSliceMaxT = 64;

    NemochonkCpuPool(int n_workers, int max_chunk, int latent_dim, int ff_dim)
        : n_workers_(std::max(1, n_workers)),
          latent_dim_(latent_dim),
          ff_dim_(ff_dim),
          x_nb_(latent_dim / 32),
          h_nb_(ff_dim / 32) {
        x_deq_.resize(static_cast<size_t>(max_chunk) * static_cast<size_t>(latent_dim_));
        x_scales_.resize(static_cast<size_t>(max_chunk) * static_cast<size_t>(x_nb_));
        // Initial row-sliced decode shared H buffer (auto-grows if group_nt exceeds initial capacity).
        shared_h_stride_t_ = 16;
        shared_h_deq_.resize(static_cast<size_t>(n_workers_) * static_cast<size_t>(shared_h_stride_t_) *
                             static_cast<size_t>(ff_dim_));
        shared_h_scales_.resize(static_cast<size_t>(n_workers_) * static_cast<size_t>(shared_h_stride_t_) *
                                static_cast<size_t>(h_nb_));
        workers_.reserve(static_cast<size_t>(n_workers_));
        for (int ti = 0; ti < n_workers_; ++ti) {
            workers_.emplace_back([this, ti]() { worker_loop(ti); });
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
        // Pre-quantize + decode input rows ONCE for the entire layer (zero E4M3 gathers in W1 across all experts/slices).
        for (int t = 0; t < T; ++t) {
            quantize_f32_to_mxfp8_deq_cpu(
                h_latent_in + static_cast<size_t>(t) * latent_dim_, latent_dim_,
                x_deq_.data() + static_cast<size_t>(t) * latent_dim_,
                x_scales_.data() + static_cast<size_t>(t) * x_nb_);
        }
        layer_base_ = layer_base;
        blob_bytes_ = blob_bytes;
        w1_bytes_ = w1_bytes;
        clamp_s_ = clamp_s;
        inv_clamp_ = 1.0f / clamp_s;
        T_ = T;
        topk_ = topk;
        groups_ = groups;
        n_groups_ = n_groups;
        tokens_ = tokens;
        weights_ = weights;
        pair_slots_ = pair_slots;
        out_slots_ = out_slots;
        compact_out_ = compact_out;
        if (out_slots_ == nullptr) {
            pair_out_.assign(static_cast<size_t>(T) * static_cast<size_t>(topk) * latent_dim_, 0.0f);
        }
        row_slice_mode_ = (n_groups_ < n_workers_ && T_ <= kRowSliceMaxT);
        if (row_slice_mode_) {
            int max_nt = 1;
            for (int g = 0; g < n_groups_; ++g) max_nt = std::max(max_nt, groups_[g].p1 - groups_[g].p0);
            if (max_nt > shared_h_stride_t_) {
                shared_h_stride_t_ = max_nt;
                shared_h_deq_.resize(static_cast<size_t>(n_workers_) * static_cast<size_t>(shared_h_stride_t_) *
                                     static_cast<size_t>(ff_dim_));
                shared_h_scales_.resize(static_cast<size_t>(n_workers_) * static_cast<size_t>(shared_h_stride_t_) *
                                        static_cast<size_t>(h_nb_));
            }
        }

        next_task_.store(0, std::memory_order_relaxed);
        w1_done_.store(0, std::memory_order_relaxed);
        next_w2_.store(0, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_relaxed);
        active_ = true;

        {
            std::lock_guard<std::mutex> lk(mu_);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
    }

    void wait_only() {
        if (!active_) return;
        while (done_workers_.load(std::memory_order_acquire) < n_workers_) {
            moengine::platform::cpu_relax();
        }
        active_ = false;
    }

    void wait(float* out_buf) {
        if (!active_) return;
        while (done_workers_.load(std::memory_order_acquire) < n_workers_) {
            moengine::platform::cpu_relax();
        }
        active_ = false;
        if (out_slots_ != nullptr) return;
        const size_t total = static_cast<size_t>(T_) * latent_dim_;
        std::memset(out_buf, 0, total * sizeof(float));
        // Sum every (token, slot) pair in fixed slot order, independent of which worker computed it.
        for (int t = 0; t < T_; ++t) {
            float* dst = out_buf + static_cast<size_t>(t) * latent_dim_;
            const float* base = pair_out_.data() + static_cast<size_t>(t) * topk_ * latent_dim_;
            for (int s = 0; s < topk_; ++s) {
                const float* src = base + static_cast<size_t>(s) * latent_dim_;
                for (int k = 0; k < latent_dim_; ++k) dst[k] += src[k];
            }
        }
    }

private:
    static constexpr int kBatch = 8;
    static constexpr int kW1SliceRows = 256;
    static constexpr int kW2SliceRows = 64;
    // A worker spins this real-clock window after its last layer before parking on the condition variable: the 28
    // MoE layers of a decode window are ~400 us apart, so a pause-count spin (~12 us) put every worker on the futex
    // between every pair of layers. Matches upstream mistral5's doorbell spin shape.
    static constexpr std::chrono::milliseconds kSpinWindow{1};
    static constexpr unsigned kSpinClockMask = 255u;

    void worker_loop(int /*ti*/) {
        std::vector<float> h_fp32(static_cast<size_t>(kRowSliceMaxT) * static_cast<size_t>(ff_dim_));
        std::vector<float> h_deq(static_cast<size_t>(kBatch) * static_cast<size_t>(ff_dim_));
        std::vector<float> h_scales(static_cast<size_t>(kBatch) * static_cast<size_t>(h_nb_));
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
                cv_.wait(lk, [&]() { return epoch_.load(std::memory_order_acquire) != seen || stop_; });
                cur = epoch_.load(std::memory_order_acquire);
            }
            if (stop_) return;
            seen = cur;

            const size_t w1_row_bytes = static_cast<size_t>(latent_dim_ / 32) * 17;
            const size_t w2_row_bytes = static_cast<size_t>(ff_dim_ / 32) * 17;

            if (!row_slice_mode_) {
                const float* xd_ptrs[kBatch];
                const float* xs_ptrs[kBatch];
                float* h_ptrs[kBatch];
                const float* hd_ptrs[kBatch];
                const float* hs_ptrs[kBatch];
                float* o_ptrs[kBatch];

                while (true) {
                    int gi = next_task_.fetch_add(1, std::memory_order_relaxed);
                    if (gi >= n_groups_) break;
                    const CpuExpertGroup& cg = groups_[gi];
                    const uint8_t* blob = layer_base_ + static_cast<uint64_t>(cg.expert_id) * blob_bytes_;
                    const uint8_t* w1 = blob;
                    const uint8_t* w2 = blob + w1_bytes_;

                    for (int p = cg.p0; p < cg.p1; p += kBatch) {
                        int nt = std::min(kBatch, cg.p1 - p);
                        for (int j = 0; j < nt; ++j) {
                            int tok = tokens_[p + j];
                            xd_ptrs[j] = x_deq_.data() + static_cast<size_t>(tok) * latent_dim_;
                            xs_ptrs[j] = x_scales_.data() + static_cast<size_t>(tok) * x_nb_;
                            h_ptrs[j] = h_fp32.data() + static_cast<size_t>(j) * ff_dim_;
                            hd_ptrs[j] = h_deq.data() + static_cast<size_t>(j) * ff_dim_;
                            hs_ptrs[j] = h_scales.data() + static_cast<size_t>(j) * h_nb_;
                            o_ptrs[j] = o_fp32.data() + static_cast<size_t>(j) * latent_dim_;
                        }
                        mxfp4_mxfp8_deq_rows_cpu(w1, w1_row_bytes, latent_dim_, xd_ptrs, xs_ptrs, nt, h_ptrs, 0,
                                                 ff_dim_);
                        for (int j = 0; j < nt; ++j) {
                            float* hr = h_ptrs[j];
                            for (int r = 0; r < ff_dim_; ++r) {
                                float v = hr[r];
                                if (v > 0.0f) {
                                    float c = static_cast<float>(static_cast<double>(clamp_s_) *
                                                                 std::tanh(static_cast<double>(v) *
                                                                           static_cast<double>(inv_clamp_)));
                                    hr[r] = c * c;
                                } else {
                                    hr[r] = 0.0f;
                                }
                            }
                            quantize_f32_to_mxfp8_deq_cpu(
                                hr, ff_dim_, h_deq.data() + static_cast<size_t>(j) * ff_dim_,
                                h_scales.data() + static_cast<size_t>(j) * h_nb_);
                        }
                        mxfp4_mxfp8_deq_rows_cpu(w2, w2_row_bytes, ff_dim_, hd_ptrs, hs_ptrs, nt, o_ptrs, 0,
                                                 latent_dim_);
                        for (int j = 0; j < nt; ++j) {
                            const float* src = o_ptrs[j];
                            if (out_slots_ != nullptr) {
                                const int idx = compact_out_ ? (p + j) : pair_slots_[p + j];
                                std::memcpy(out_slots_ + static_cast<size_t>(idx) * latent_dim_, src,
                                            static_cast<size_t>(latent_dim_) * sizeof(float));
                            } else {
                                int slot = pair_slots_[p + j];
                                float wt = weights_[p + j];
                                float* dst = pair_out_.data() + static_cast<size_t>(slot) * latent_dim_;
                                for (int r = 0; r < latent_dim_; ++r) dst[r] = wt * src[r];
                            }
                        }
                    }
                }
            } else {
                // Row-sliced decode mode (T <= kRowSliceMaxT, n_groups_ < n_workers_): all cores cooperate on W1 then W2!
                const int w1_slices = (ff_dim_ + kW1SliceRows - 1) / kW1SliceRows;
                const int w2_slices = (latent_dim_ + kW2SliceRows - 1) / kW2SliceRows;
                const int total_w1 = n_groups_ * w1_slices;
                const int total_w2 = n_groups_ * w2_slices;
                const float* xd_ptrs[kRowSliceMaxT];
                const float* xs_ptrs[kRowSliceMaxT];
                float* h_ptrs[kRowSliceMaxT];
                const float* hd_ptrs[kRowSliceMaxT];
                const float* hs_ptrs[kRowSliceMaxT];
                float* o_ptrs[kRowSliceMaxT];
                const size_t st_t = static_cast<size_t>(shared_h_stride_t_);

                // Phase 1: W1 slices -> inline quantize+decode into shared_h_deq_/shared_h_scales_ (zero gathers in W2!).
                while (true) {
                    int task = next_task_.fetch_add(1, std::memory_order_relaxed);
                    if (task >= total_w1) break;
                    int gi = task / w1_slices;
                    int si = task % w1_slices;
                    int r0 = si * kW1SliceRows;
                    int r1 = std::min(ff_dim_, r0 + kW1SliceRows);
                    const CpuExpertGroup& cg = groups_[gi];
                    int nt = cg.p1 - cg.p0;
                    const uint8_t* w1 =
                        layer_base_ + static_cast<uint64_t>(cg.expert_id) * blob_bytes_ + static_cast<size_t>(r0) * w1_row_bytes;
                    const int nr = r1 - r0;
                    for (int j = 0; j < nt; ++j) {
                        int tok = tokens_[cg.p0 + j];
                        xd_ptrs[j] = x_deq_.data() + static_cast<size_t>(tok) * latent_dim_;
                        xs_ptrs[j] = x_scales_.data() + static_cast<size_t>(tok) * x_nb_;
                        h_ptrs[j] = h_fp32.data() + static_cast<size_t>(j) * kW1SliceRows;
                    }
                    mxfp4_mxfp8_deq_rows_cpu(w1, w1_row_bytes, latent_dim_, xd_ptrs, xs_ptrs, nt, h_ptrs, 0, nr);
                    for (int j = 0; j < nt; ++j) {
                        float* hr = h_ptrs[j];
                        for (int k = 0; k < nr; ++k) {
                            float v = hr[k];
                            if (v > 0.0f) {
                                float c = static_cast<float>(static_cast<double>(clamp_s_) *
                                                             std::tanh(static_cast<double>(v) *
                                                                       static_cast<double>(inv_clamp_)));
                                hr[k] = c * c;
                            } else {
                                hr[k] = 0.0f;
                            }
                        }
                        const size_t row_idx = static_cast<size_t>(gi) * st_t + static_cast<size_t>(j);
                        quantize_f32_to_mxfp8_deq_cpu(
                            hr, nr,
                            shared_h_deq_.data() + row_idx * static_cast<size_t>(ff_dim_) + static_cast<size_t>(r0),
                            shared_h_scales_.data() + row_idx * static_cast<size_t>(h_nb_) +
                                static_cast<size_t>(r0 / 32));
                    }
                    w1_done_.fetch_add(1, std::memory_order_release);
                }

                // Spin barrier until all W1 slices are written into shared_h_deq_/shared_h_scales_.
                while (w1_done_.load(std::memory_order_acquire) < total_w1) {
                    moengine::platform::cpu_relax();
                }

                // Phase 2: W2 slices
                while (true) {
                    int task = next_w2_.fetch_add(1, std::memory_order_relaxed);
                    if (task >= total_w2) break;
                    int gi = task / w2_slices;
                    int si = task % w2_slices;
                    int r0 = si * kW2SliceRows;
                    int r1 = std::min(latent_dim_, r0 + kW2SliceRows);
                    const CpuExpertGroup& cg = groups_[gi];
                    int nt = cg.p1 - cg.p0;
                    const uint8_t* w2 = layer_base_ + static_cast<uint64_t>(cg.expert_id) * blob_bytes_ + w1_bytes_ +
                                        static_cast<size_t>(r0) * w2_row_bytes;
                    const int nr = r1 - r0;
                    for (int j = 0; j < nt; ++j) {
                        const size_t row_idx = static_cast<size_t>(gi) * st_t + static_cast<size_t>(j);
                        hd_ptrs[j] = shared_h_deq_.data() + row_idx * static_cast<size_t>(ff_dim_);
                        hs_ptrs[j] = shared_h_scales_.data() + row_idx * static_cast<size_t>(h_nb_);
                        o_ptrs[j] = o_fp32.data() + static_cast<size_t>(j) * kW2SliceRows;
                    }
                    mxfp4_mxfp8_deq_rows_cpu(w2, w2_row_bytes, ff_dim_, hd_ptrs, hs_ptrs, nt, o_ptrs, 0, nr);
                    for (int j = 0; j < nt; ++j) {
                        const float* src = o_ptrs[j];
                        if (out_slots_ != nullptr) {
                            const int idx = compact_out_ ? (cg.p0 + j) : pair_slots_[cg.p0 + j];
                            std::memcpy(out_slots_ + static_cast<size_t>(idx) * latent_dim_ + r0, src,
                                        static_cast<size_t>(nr) * sizeof(float));
                        } else {
                            int slot = pair_slots_[cg.p0 + j];
                            float wt = weights_[cg.p0 + j];
                            float* dst = pair_out_.data() + static_cast<size_t>(slot) * latent_dim_ + r0;
                            for (int k = 0; k < nr; ++k) dst[k] = wt * src[k];
                        }
                    }
                }
            }

            done_workers_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_workers_ = 1;
    int latent_dim_ = 0;
    int ff_dim_ = 0;
    int x_nb_ = 0;
    int h_nb_ = 0;
    int shared_h_stride_t_ = 16;

    std::vector<float> x_deq_;
    std::vector<float> x_scales_;
    std::vector<float> shared_h_deq_;
    std::vector<float> shared_h_scales_;
    std::vector<float> pair_out_;
    std::vector<std::thread> workers_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> epoch_{0};
    bool stop_ = false;
    bool active_ = false;

    const uint8_t* layer_base_ = nullptr;
    uint64_t blob_bytes_ = 0;
    size_t w1_bytes_ = 0;
    float clamp_s_ = 1.0f;
    float inv_clamp_ = 1.0f;
    int T_ = 0;
    int topk_ = 0;
    const CpuExpertGroup* groups_ = nullptr;
    int n_groups_ = 0;
    const int32_t* tokens_ = nullptr;
    const float* weights_ = nullptr;
    const int32_t* pair_slots_ = nullptr;
    float* out_slots_ = nullptr;
    bool compact_out_ = false;
    bool row_slice_mode_ = false;

    std::atomic<int> next_task_{0};
    std::atomic<int> w1_done_{0};
    std::atomic<int> next_w2_{0};
    std::atomic<int> done_workers_{0};
};

}  // namespace moengine::models::nemochonk
