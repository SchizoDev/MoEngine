// src/models/inkling2/session_internal.hpp - Shared scratch structs and helpers for InklingSession TUs.
// Authored by Gemini (Antigravity).
#pragma once

#include "models/inkling2/session.hpp"
#include "models/inkling2/dspark.hpp"

#include "moengine/core/conversation_cache.hpp"
#include "moengine/kernels/bf16_gemv.hpp"
#include "moengine/kernels/cpu/native_expert.hpp"
#include "moengine/kernels/expert_plan.hpp"
#include "moengine/kernels/native_expert_grouped.hpp"
#include "moengine/kernels/logprobs.hpp"
#include "moengine/kernels/router.hpp"
#include "moengine/kernels/sampler.hpp"
#include "moengine/log.hpp"
#include "moengine/models/inkling2/kernels.hpp"
#include "moengine/prefill/moe_fp4.hpp"
#include "moengine/prefill/moe_mxfp8.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <thread>
#include <cmath>
#include <cstring>
#include <vector>

namespace moengine::models::inkling2 {

/// Graph-capturable host-side CPU expert coordinator for spilled Inkling experts.
class InklingCpuDoorbell {
public:
    InklingCpuDoorbell(InklingModel& model, moengine::kernels::cpu::ExpertPool* pool,
                       int H, int K, int E, int max_rows);
    ~InklingCpuDoorbell();
    InklingCpuDoorbell(const InklingCpuDoorbell&) = delete;
    InklingCpuDoorbell& operator=(const InklingCpuDoorbell&) = delete;

    void stop();
    kernels::CpuBell* bell_dev() const { return bell_d_; }
    float* x_dev() const { return x_d_; }
    int32_t* ids_dev() const { return ids_d_; }
    uint8_t* miss_dev() const { return miss_d_; }
    const uint8_t* miss_host() const { return miss_h_; }
    uint8_t* miss_copy_dev() const { return miss_copy_; }
    float* out_dev() const { return out_d_; }
    const float* out_host() const { return out_h_; }
    float* out_copy_dev() const { return out_copy_; }
    uint32_t* seq_dev() const { return seq_; }

private:
    void run_loop();
    void process(int layer, int rows, uint32_t ticket);
    InklingModel& model_;
    moengine::kernels::cpu::ExpertPool* pool_;
    int H_, K_, E_, max_rows_;
    kernels::CpuBell* bell_h_ = nullptr;
    kernels::CpuBell* bell_d_ = nullptr;
    float* x_h_ = nullptr; float* x_d_ = nullptr;
    int32_t* ids_h_ = nullptr; int32_t* ids_d_ = nullptr;
    uint8_t* miss_h_ = nullptr; uint8_t* miss_d_ = nullptr; uint8_t* miss_copy_ = nullptr;
    float* out_h_ = nullptr; float* out_d_ = nullptr; float* out_copy_ = nullptr;
    uint32_t* seq_ = nullptr;
    std::thread thread_;
    std::atomic<bool> stop_{false};
};


struct InklingMoeScratch {
    int cap_T = 0;
    int cap_pairs = 0;
    int n_expert = 0;
    int n_used = 0;
    int hidden = 0;
    int ff = 0;

    // Router & decode grouping buffers (device)
    float* d_router_logits = nullptr;
    int32_t* d_ids = nullptr;
    float* d_weights = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t* d_grp_start = nullptr;
    int32_t* d_n_groups = nullptr;
    int32_t* d_ent_dst = nullptr;
    int32_t* d_ent_tok = nullptr;
    void* d_grouped_scratch = nullptr;
    float* d_expert_y = nullptr;          ///< [cap_pairs, hidden]

    // Prefill sort + Blackwell FP4 / MXFP8 Tensor Core buffers (device)
    void* d_sort_scratch = nullptr;
    int32_t* d_bounds = nullptr;          ///< [n_expert + 1]
    int32_t* d_sorted_tok = nullptr;      ///< [cap_pairs]
    int32_t* d_sorted_dst = nullptr;      ///< [cap_pairs]
    int32_t* d_sorted_exp = nullptr;      ///< [cap_pairs]
    int32_t* d_tile_off = nullptr;        ///< [n_expert + 1]
    int32_t* d_blk_off = nullptr;         ///< [n_expert + 1]

    // FP4 prefill activation planes (`two = true` -> 2 * cols)
    void* d_fp4_a4x = nullptr;
    float* d_fp4_gsx = nullptr;
    uint16_t* d_h_f16 = nullptr;          ///< [cap_pairs, ff] FP16 intermediate H
    void* d_fp4_a4h = nullptr;
    float* d_fp4_gsh = nullptr;

    // MXFP8 prefill activation planes
    void* d_mx8_act_x = nullptr;
    void* d_mx8_act_h = nullptr;

    // Prefill staging for spilled experts (only allocated on demand when not all_resident)
    uint8_t* d_stage_blobs = nullptr;
    size_t d_stage_bytes = 0;
    unsigned long long* d_stage_table = nullptr;

    // Pinned host staging for hybrid CPU MoE fallback when experts spill
    int32_t* h_ids = nullptr;
    float* h_x = nullptr;
    float* h_cpu_y = nullptr;             ///< [cap_pairs, hidden]
    std::vector<uint8_t> cpu_act_buf;
    std::vector<float> cpu_ff_buf;
    std::vector<uint8_t> cpu_hq_buf;

    ~InklingMoeScratch() { release(); }

    void release() {
        auto cf = [](auto*& p) {
            if (p) { cudaFree(p); p = nullptr; }
        };
        auto cfh = [](auto*& p) {
            if (p) { cudaFreeHost(p); p = nullptr; }
        };
        cf(d_router_logits);
        cf(d_ids);
        cf(d_weights);
        cf(d_grp_ptr);
        cf(d_grp_start);
        cf(d_n_groups);
        cf(d_ent_dst);
        cf(d_ent_tok);
        cf(d_grouped_scratch);
        cf(d_expert_y);
        cf(d_sort_scratch);
        cf(d_bounds);
        cf(d_sorted_tok);
        cf(d_sorted_dst);
        cf(d_sorted_exp);
        cf(d_tile_off);
        cf(d_blk_off);
        cf(d_fp4_a4x);
        cf(d_fp4_gsx);
        cf(d_h_f16);
        cf(d_fp4_a4h);
        cf(d_fp4_gsh);
        cf(d_mx8_act_x);
        cf(d_mx8_act_h);
        cf(d_stage_blobs);
        cf(d_stage_table);
        cfh(h_ids);
        cfh(h_x);
        cfh(h_cpu_y);
        d_stage_bytes = 0;
        cap_T = 0;
        cap_pairs = 0;
    }

    bool allocate(int T, int E, int K, int H, int F, std::string& err) {
        release();
        cap_T = T;
        cap_pairs = T * K;
        n_expert = E;
        n_used = K;
        hidden = H;
        ff = F;

        auto alloc_d = [&](auto*& ptr, size_t bytes, const char* what) -> bool {
            if (bytes == 0) return true;
            cudaError_t ce = cudaMalloc(&ptr, bytes);
            if (ce != cudaSuccess) {
                err = std::string("inkling2: cudaMalloc(") + what + ") failed: " + cudaGetErrorString(ce);
                (void) cudaGetLastError();
                return false;
            }
            return true;
        };
        auto alloc_h = [&](auto*& ptr, size_t bytes, const char* what) -> bool {
            if (bytes == 0) return true;
            cudaError_t ce = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                err = std::string("inkling2: cudaHostAlloc(") + what + ") failed: " + cudaGetErrorString(ce);
                (void) cudaGetLastError();
                return false;
            }
            return true;
        };

        const int decode_T = std::min(T, 16);
        const int decode_pairs = decode_T * K;
        const size_t grp_scratch_b = std::max(
            std::max(moengine::kernels::native_expert_scratch_bytes(decode_pairs, F),
                     kernels::mxfp8_expert_grouped_scratch_bytes(decode_T, decode_pairs, H, F)),
            size_t(64));
        const size_t sort_b = moengine::kernels::moe_sort_scratch(cap_pairs, E);
        const size_t fp4_a4x_b = moengine::prefill::fp4::token_bytes(T, 2 * H);
        const size_t fp4_a4h_b = moengine::prefill::fp4::a4_bytes(cap_pairs, 2 * F, E);
        const size_t fp4_gsh_n = moengine::prefill::fp4::scale_count(cap_pairs, E);
        const size_t mx8_ax_b = moengine::prefill::mxfp8::act_bytes(T, H);
        const size_t mx8_ah_b = moengine::prefill::mxfp8::act_bytes(cap_pairs, F);

        if (!alloc_d(d_router_logits, static_cast<size_t>(T) * E * sizeof(float), "router_logits") ||
            !alloc_d(d_ids, static_cast<size_t>(cap_pairs) * sizeof(int32_t), "ids") ||
            !alloc_d(d_weights, static_cast<size_t>(cap_pairs) * sizeof(float), "weights") ||
            !alloc_d(d_grp_ptr, static_cast<size_t>(decode_pairs) * sizeof(unsigned long long), "grp_ptr") ||
            !alloc_d(d_grp_start, static_cast<size_t>(decode_pairs + 2) * sizeof(int32_t), "grp_start") ||
            !alloc_d(d_n_groups, sizeof(int32_t), "n_groups") ||
            !alloc_d(d_ent_dst, static_cast<size_t>(decode_pairs) * sizeof(int32_t), "ent_dst") ||
            !alloc_d(d_ent_tok, static_cast<size_t>(decode_pairs) * sizeof(int32_t), "ent_tok") ||
            !alloc_d(d_grouped_scratch, grp_scratch_b, "grouped_scratch") ||
            !alloc_d(d_expert_y, static_cast<size_t>(cap_pairs) * H * sizeof(float), "expert_y") ||
            !alloc_d(d_sort_scratch, sort_b, "sort_scratch") ||
            !alloc_d(d_bounds, static_cast<size_t>(E + 1) * sizeof(int32_t), "bounds") ||
            !alloc_d(d_sorted_tok, static_cast<size_t>(cap_pairs) * sizeof(int32_t), "sorted_tok") ||
            !alloc_d(d_sorted_dst, static_cast<size_t>(cap_pairs) * sizeof(int32_t), "sorted_dst") ||
            !alloc_d(d_sorted_exp, static_cast<size_t>(cap_pairs) * sizeof(int32_t), "sorted_exp") ||
            !alloc_d(d_tile_off, static_cast<size_t>(E + 1) * sizeof(int32_t), "tile_off") ||
            !alloc_d(d_blk_off, static_cast<size_t>(E + 1) * sizeof(int32_t), "blk_off") ||
            !alloc_d(d_fp4_a4x, fp4_a4x_b, "fp4_a4x") ||
            !alloc_d(d_fp4_gsx, static_cast<size_t>(T) * sizeof(float), "fp4_gsx") ||
            !alloc_d(d_h_f16, static_cast<size_t>(cap_pairs) * F * sizeof(uint16_t), "h_f16") ||
            !alloc_d(d_fp4_a4h, fp4_a4h_b, "fp4_a4h") ||
            !alloc_d(d_fp4_gsh, fp4_gsh_n * sizeof(float), "fp4_gsh") ||
            !alloc_d(d_mx8_act_x, mx8_ax_b, "mx8_act_x") ||
            !alloc_d(d_mx8_act_h, mx8_ah_b, "mx8_act_h") ||
            !alloc_d(d_stage_table, static_cast<size_t>(E) * sizeof(unsigned long long), "stage_table") ||
            !alloc_h(h_ids, static_cast<size_t>(decode_pairs) * sizeof(int32_t), "h_ids") ||
            !alloc_h(h_x, static_cast<size_t>(decode_T) * H * sizeof(float), "h_x") ||
            !alloc_h(h_cpu_y, static_cast<size_t>(decode_pairs) * H * sizeof(float), "h_cpu_y")) {
            release();
            return false;
        }
        return true;
    }
};

}  // namespace moengine::models::inkling2
