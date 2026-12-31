// include/moengine/kernels/cpu/legacy_cpu_hooks.hpp - optional runtime bridge from kernels_cpu_native
// to legacy CPU quantization kernels (compiled only in kernels_cpu_ggml / plugin builds).
#pragma once

#include "moengine/kernels/cpu/expert.hpp"
#include "moengine/kernels/cpu/native_expert.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace moengine::kernels::cpu {

struct LegacyCpuHooks {
    bool (*fmt)(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                float swiglu_limit, int up_type) = nullptr;
    void (*quant_act)(int act_type, const float* x, void* dst, int64_t n) = nullptr;
    void (*gu_rows)(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1) = nullptr;
    void (*down_rows)(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1) = nullptr;
    void (*q2_rows)(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                    int r0, int r1) = nullptr;
    void (*act_quant)(const float* x, int n, ActQ& a) = nullptr;
    bool (*exl3_gu_raw)(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* gp,
                        float* const* up, int r0, int r1) = nullptr;
    bool (*exl3_finish)(const NativeFmt& f, const uint8_t* blob, int nt, float* const* gp, float* const* up,
                        float* const* out) = nullptr;
};

void register_legacy_cpu_hooks(const LegacyCpuHooks& hooks) noexcept;
const LegacyCpuHooks* legacy_cpu_hooks() noexcept;

// Defined in kernels_cpu_ggml (legacy_cpu_hooks.cpp).
void install_legacy_cpu_hooks() noexcept;

}  // namespace moengine::kernels::cpu
