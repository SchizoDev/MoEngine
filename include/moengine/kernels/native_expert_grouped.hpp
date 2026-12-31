// include/moengine/kernels/native_expert_grouped.hpp - Native grouped expert layout and launch API
// (shared by native NVFP4/MXFP8/BF16 models without pulling legacy IQ/Q8_1 declarations).
#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::kernels {

/// The layout of one native expert blob: [gate rows | up rows | down rows].
struct NativeExpertLayout {
    int gu_type = -1, d_type = -1;
    int up_type = -1;                   // the up rows' type (gu_type when they agree)
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       // bytes per gate row and per down row
    size_t up_row = 0;                  // bytes per up row
    size_t up_off = 0, down_off = 0;    // byte offsets inside the blob
    size_t bytes = 0;                   // the whole blob (NVFP4: with its 16-byte FP32 scale tail)
    float swiglu_limit = 0.0f;          // > 0: native_expert_grouped limits the SwiGLU
    /// > 0: softcapped SwiGLU, h = gate_softcap tanh(g / gate_softcap) sigmoid(g) up_softcap tanh(u / up_softcap)
    float gate_softcap = 0.0f, up_softcap = 0.0f;
    /// The gated activation is GELU in its tanh form, h = gelu_tanh(g) up, instead of SiLU.
    bool gelu = false;
    /// > 0: no gate rows (native_expert_gateless): [up rows | down rows] and h = relu(c tanh(u / c))^2.
    float relu2_cap = 0.0f;
};

void native_expert_gateless(NativeExpertLayout& L, float cap);

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, float swiglu_limit = 0.0f,
                                        int up_type = -1);

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type = -1) noexcept;

size_t native_expert_scratch_bytes(int64_t max_entries, int64_t n_ff);
size_t native_expert_scratch_bytes(const NativeExpertLayout& L, int64_t cap_entries);

void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_act, void* scratch, float* out, void* stream,
                           int64_t grid_groups = 0);

void native_expert_grouped_clamped(const NativeExpertLayout& L, float swiglu_limit, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                   const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_act,
                                   void* scratch, float* out, void* stream, int64_t grid_groups = 0);

void native_grouped_set_mma_hint(bool on);

}  // namespace moengine::kernels
