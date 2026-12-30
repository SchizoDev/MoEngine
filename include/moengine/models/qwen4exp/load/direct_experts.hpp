// moengine/models/qwen4exp/load/direct_experts.hpp - the routed experts of a checkpoint, packed into the engine's v6 arena.
//
// The engine reads one routed expert as one blob: gate rows, up rows, down rows, then (NVFP4) the FP32 tail
// {s_gate, s_up, s_down, 0}.  Each row is 64-value blocks of 36 bytes: four UE4M3 sub-block scales, then the 32 E2M1
// code bytes in the engine's split-half order.  A checkpoint stores an expert in one of two forms, and both land in that
// blob here:
//
//   * ModelOpt NVFP4 (a code byte holding two values, a UE4M3 scale a 16 values, one FP32 matrix scale): the nibbles are
//     repacked, the codes and scales unchanged, and the matrix scales go into the tail - no quantization, no loss.
//   * block FP8 (`weight` E4M3 codes with one scale a 128 x 128 block): decoded to values and quantized once to NVFP4,
//     the way the converter does it, so both checkpoints run the same kernels on the same form.
//
// The blobs are written straight into the host arena the expert tier reads (`ArenaExpertSource::open_packed`), in
// parallel over the CPU's cores.
#pragma once

#include "moengine/models/qwen4exp/load/direct_meta.hpp"
#include "moengine/models/qwen4exp/load/safetensors_source.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::models::qwen4exp::load {

/// The ggml type id of a packed NVFP4 blob (`ggml_type_name` 40).
inline constexpr int kExpertNvfp4Type = 40;
/// The ggml type id of a bit-exact block-128 FP8 blob (`ggml_type_name` 47: 4-byte F32 scale + 128 E4M3 codes).
inline constexpr int kExpertFp8B128Type = 47;
/// The ggml type id of a native BF16 blob (`ggml_type_name` 30: raw 16-bit bfloat16 rows, zero PTQ).
inline constexpr int kExpertBf16Type = 30;

/// Probes a checkpoint directory's safetensors headers and returns `kExpertFp8B128Type` for native block-128 FP8,
/// `kExpertBf16Type` for native BF16/F16/F32 experts (2D or fused 3D), or `kExpertNvfp4Type` otherwise.
int direct_expert_type_for_dir(const std::string& dir);

/// One routed expert's blob: gate | up | down (+ NVFP4 FP32 scale tail when `expert_type == kExpertNvfp4Type`).
uint64_t direct_expert_blob_bytes(const DirectMeta& meta, int expert_type = kExpertNvfp4Type);
/// The whole arena the experts need, plus the spare slot a whole-slot copy may start in.
uint64_t direct_expert_arena_bytes(const DirectMeta& meta, int expert_type = kExpertNvfp4Type);
/// The layer boundaries the arena is registered in (`expert_layout().offset` per layer, then the total).
std::vector<uint64_t> direct_expert_layer_bounds(const DirectMeta& meta, int expert_type = kExpertNvfp4Type);
/// The v6 `experts.layout` text, which the engine loads like a pack's.
std::string direct_expert_layout_text(const DirectMeta& meta, int expert_type = kExpertNvfp4Type);

/// What the build did, for the start's log.
struct DirectExpertsReport {
    int64_t experts = 0;
    uint64_t rows = 0;
    uint64_t bytes = 0;
    int expert_type = kExpertNvfp4Type; ///< packed ggml type written into the arena (30 BF16, 40 NVFP4, or 47 FP8_B128)
    bool fp8_source = false;      ///< the checkpoint's experts were block FP8
    bool bf16_source = false;     ///< the checkpoint's experts were BF16/F16/F32
    double seconds = 0.0;
};

/// Reads every routed expert of the checkpoint into `arena` (the layout's own arrangement), on `threads` workers.
/// Repacks NVFP4 and block-128 FP8 bit-exactly, and loads BF16 routed experts natively (2D or fused 3D, zero PTQ).
bool build_direct_experts(const SafetensorsSource& src, const DirectMeta& meta, uint8_t* arena, uint64_t arena_bytes,
                          int threads, DirectExpertsReport& report, std::string& err);

}  // namespace moengine::models::qwen4exp::load
