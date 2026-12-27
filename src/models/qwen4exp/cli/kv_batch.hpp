#pragma once

#include <string>

namespace moengine::models::qwen4exp::cli {

// Batch windows (several slots' rows in one window) run on INT8 or K8V5 K/V (resident or streamed), or on resident
// FP16 / NVFP4 / Q4_0 K/V (kv_resident == 0) with segment K/V append. Streamed FP16/NVFP4/Q4_0 and K8V4 take turns on
// the verifier's solo windows.
inline bool kv_has_batch_kernels(const std::string& kv, int kv_resident) {
    return kv == "int8" || kv == "k8v5" || ((kv == "bf16" || kv == "fp16" || kv == "nvfp4" || kv == "q4_0") && kv_resident == 0);
}

}  // namespace moengine::models::qwen4exp::cli
