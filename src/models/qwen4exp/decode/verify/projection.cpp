#include "common.hpp"
#include "moengine/models/qwen4exp/decode/verify.hpp"
#include "moengine/models/qwen4exp/kernels/dense_tc.hpp"
#include "moengine/kernels/native_mmvq.hpp"
#include "moengine/kernels/bf16_gemv.hpp"
#include "moengine/kernels/pdl.hpp"
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <set>
#include <string>
#include <tuple>

namespace moengine::core::verify_detail {

// one stderr line per distinct fast-path fallback (what, a, b)
void note_fallback(const char* what, int a, int b) {
    static std::mutex mu;
    static std::set<std::tuple<std::string, int, int>> seen;
    std::lock_guard<std::mutex> lk(mu);
    if (seen.insert({what, a, b}).second)
        moengine::log::warn("moengine verify", "fallback: %s (types %d / %d)", what, a, b);
}
// a dense projection of the window: dense_tc where dense_tc_mask has the projection's bit and the type, else
// native_mmvq (either one for every window width, so a column's value never depends on T).  A 2048-wide model also
// takes the GDN z and the QSA k/v projections on dense_tc: its batch windows run them faster there.
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s) {
    const int mask = kernels::dense_tc_mask() | (n_in == 2048 ? 2 | 32 : 0);
    if ((mask & bit) && kernels::dense_tc_supported(type, n_in, n_out, w) &&
        kernels::dense_tc_type_on(type))
        kernels::dense_tc(type, w, xq, y, n_in, n_out, n, s);
    else {
        if (mask & bit) note_fallback("dense_tc projection on native_mmvq", bit, type);
        kernels::native_mmvq(type, w, xq, y, n_in, n_out, n, s);
    }
}

void dense_proj_w(int bit, const WeightRef* w, const void* xq, const float* x_f32, float* y, int n_in, int n_out,
                  int n, void* s) {
    if (w == nullptr) throw std::invalid_argument("dense_proj_w: missing weight");
    if (w->native_data != nullptr) {
        dense_proj(bit, w->native_type, w->native_data, xq, y, n_in, n_out, n, s);
        return;
    }
    if (w->data != nullptr &&
        (w->kind == WeightKind::Bf16InF32 || w->kind == WeightKind::Fp8B128 || w->kind == WeightKind::Mxfp8)) {
        if (x_f32 == nullptr || n_in != w->ne0 || n_out != w->ne1)
            throw std::invalid_argument("dense_proj_w: BF16/FP8 projection needs its FP32 activation");
        if (w->kind == WeightKind::Bf16InF32)
            kernels::bf16_gemv_fp32_mmvf_cols(x_f32, (const uint16_t*) w->data, y, n_in, n_out, n, s);
        else if (w->kind == WeightKind::Fp8B128)
            kernels::fp8_b128_gemv_fp32_cols(x_f32, w->data, y, n_in, n_out, n, s);
        else
            kernels::mxfp8_gemv_fp32_cols(x_f32, w->data, y, n_in, n_out, n, s);
        return;
    }
    throw std::invalid_argument("dense_proj_w: unsupported weight form");
}

// Memory bandwidth of a card from its attributes, bytes per second.
double card_bandwidth(int dev) {
    int khz = 0, bits = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, dev) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    return 2.0 * khz * 1e3 * bits / 8.0;
}

}  // namespace moengine::core::verify_detail
