#include "state.hpp"
#include "layout.hpp"
#include "moengine/models/qwen4exp/decode/mtp.hpp"
#include "moengine/models/qwen4exp/decode/layout.hpp"
#include "moengine/models/qwen4exp/prefill/gemm.hpp"
#include "moengine/models/qwen4exp/prefill/kernels.hpp"
#include "moengine/log.hpp"
#include <string>

namespace moengine::prefill {
using namespace detail;

namespace detail {
// The hc up product and the mix: one kernel from kUpMixMinT tokens up (the gate rows never reach memory), else the
// product into `gated` and gr_mix_r.  The same bits either way.
void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const float* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    const uint16_t* w = T >= kUpMixMinT ? gm.bf16_rows(w_up, D, LR) : nullptr;
    if (w != nullptr && gr_up_mix(lo16, w, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h)) return;
    gm.bf16_w(lo16, w_up, gated, T, D, LR);
    gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h);
}

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy) {
    if (w == nullptr) { err = "prefill: " + name + " is missing"; return false; }
    if (!w->native_data) {
        if (w->kind == core::WeightKind::Bf16InF32 && w->data != nullptr) {
            return gm.bf16_w_from_f16(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, err, ldy);
        }
        if ((w->kind == core::WeightKind::Fp8B128 || w->kind == core::WeightKind::Mxfp8) && w->data != nullptr) {
            return gm.fp8_w(X, /*x_is_f16=*/true, w->data, w->kind == core::WeightKind::Mxfp8, Y, T,
                            w->ne1 > 0 ? w->ne1 : 1, w->ne0, err, ldy);
        }
        err = "prefill: " + name + " has no native GGUF blocks or resident BF16/FP8 weights";
        return false;
    }
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy) {
    if (w == nullptr || !w->data) { err = "prefill: " + name + " is missing"; return false; }
    if (w->kind == core::WeightKind::Fp8B128 || w->kind == core::WeightKind::Mxfp8) {
        return gm.fp8_w(X, /*x_is_f16=*/false, w->data, w->kind == core::WeightKind::Mxfp8, Y, T,
                        w->ne1 > 0 ? w->ne1 : 1, w->ne0, err, ldy);
    }
    if (w->kind != core::WeightKind::Bf16InF32) { err = "prefill: " + name + " is not a resident BF16/FP8 tensor"; return false; }
    gm.bf16_w(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}

}

}  // namespace moengine::prefill
