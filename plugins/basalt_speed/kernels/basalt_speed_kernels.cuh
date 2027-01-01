// plugins/basalt_speed/kernels/basalt_speed_kernels.cuh - IEEE-math CUDA kernels for basalt_speed transform plugin.
// Authored by Gemini (Antigravity).
#pragma once

#include "moengine/plugins/transform_plugin.hpp"

#include <cstddef>
#include <cstdint>

namespace moengine::plugins::basalt_speed {

enum class KvPackMode : uint32_t {
    K8V5 = 0,
    K8V4 = 1,
    NvFp4Hadamard = 2,
    None = 3,
};

int launch_moe_route_prior(const MoERouteViewDev& view, float lambda, cudaStream_t stream);
int launch_moe_route_tail_skip(const MoERouteViewDev& view, int32_t skip_rank, cudaStream_t stream);
int launch_prefill_linear_override(const LinearOverrideDesc& desc, void* workspace, size_t workspace_sz,
                                   cudaStream_t stream);
int launch_kv_pack(const void* src_bf16, void* dst_packed, int32_t n_rows, int32_t head_dim, KvPackMode mode,
                   cudaStream_t stream);
int launch_kv_unpack(const void* src_packed, void* dst_bf16, int32_t n_rows, int32_t head_dim, KvPackMode mode,
                     cudaStream_t stream);

}  // namespace moengine::plugins::basalt_speed
