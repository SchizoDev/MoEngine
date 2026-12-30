// include/moengine/models/inkling2/direct_checkpoint.hpp - Direct Hugging Face .safetensors checkpoint loader
// for Inkling 2 Mini (thinkingmachines/Inkling-2-Mini): zero on-load PTQ, bit-exact NVFP4/MXFP8 expert repack.
// Authored by Gemini (Antigravity).
#pragma once

#include "moengine/core/model_file.hpp"
#include "moengine/core/pinned.hpp"
#include "moengine/models/inkling2/meta.hpp"
#include "moengine/safetensors/reader.hpp"
#include "moengine/safetensors/virtual_pack.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace moengine::models::inkling2 {

struct DirectOptions {
    int threads = 12;
    uint8_t* nvfp4_arena = nullptr;
    uint64_t nvfp4_arena_bytes = 0;
    uint8_t* mxfp8_arena = nullptr;
    uint64_t mxfp8_arena_bytes = 0;
};

struct DirectExpertsReport {
    int64_t nvfp4_experts = 0;
    int64_t mxfp8_experts = 0;
    uint64_t nvfp4_bytes = 0;
    uint64_t mxfp8_bytes = 0;
    double seconds = 0.0;
};

/// Expert blob sizing (matches moengine::kernels::moe / native_expert_layout):
/// - NVFP4 (type 40): [gate | up | down | tail{s_gu, s_gu, s_d, 0}], rounded to 144 B (whole 36 B blocks, 16 B aligned).
/// - MXFP8 (type 46): [gate | up | down], 132 B per 128 values, rounded up to 16 B alignment.
uint64_t direct_nvfp4_tail_offset(const Inkling2Meta& meta);
uint64_t direct_nvfp4_blob_bytes(const Inkling2Meta& meta);
uint64_t direct_nvfp4_extent_step(const Inkling2Meta& meta);
uint64_t direct_nvfp4_layer_bytes(const Inkling2Meta& meta);
uint64_t direct_nvfp4_arena_bytes(const Inkling2Meta& meta);
std::vector<uint64_t> direct_nvfp4_layer_bounds(const Inkling2Meta& meta);

uint64_t direct_mxfp8_blob_bytes(const Inkling2Meta& meta);
uint64_t direct_mxfp8_extent_step(const Inkling2Meta& meta);
uint64_t direct_mxfp8_layer_bytes(const Inkling2Meta& meta);
uint64_t direct_mxfp8_arena_bytes(const Inkling2Meta& meta);
std::vector<uint64_t> direct_mxfp8_layer_bounds(const Inkling2Meta& meta);

/// Streams and bit-exact repacks routed experts from unmodified HF `.safetensors` into host arenas:
/// - NVFP4 layers (L0..19): de-interleaves `w13` (even=gate, odd=up), repacks via `nvfp4_repack_row`,
///   and writes FP32 tail `{amax_w13/denom_w13, amax_w13/denom_w13, amax_w2/denom_w2, 0}`.
/// - MXFP8 layers (L20..23): de-interleaves `w13` (even=gate, odd=up), repacks via `mxfp8_repack_row` (type 46).
/// Fails fast on missing tensors, NaN/signed scales, or non-finite values (zero on-load PTQ).
bool build_direct_experts(const safetensors::ShardIndex& index, const Inkling2Meta& meta,
                          uint8_t* nvfp4_arena, uint64_t nvfp4_arena_bytes,
                          uint8_t* mxfp8_arena, uint64_t mxfp8_arena_bytes,
                          int threads, DirectExpertsReport& report, std::string& err);

class DirectCheckpoint {
public:
    bool open(const std::string& dir, const DirectOptions& opts, std::string& err);

    const std::string& dir() const { return dir_; }
    const Inkling2Meta& meta() const { return meta_; }
    const safetensors::ShardIndex& index() const { return index_; }
    const DirectExpertsReport& experts_report() const { return experts_report_; }
    const std::string& summary() const { return summary_; }

    const std::map<std::string, std::shared_ptr<const std::vector<uint8_t>>>& sections() const { return sections_; }
    const std::map<std::string, core::FileRange>& file_sections() const { return file_sections_; }
    const std::string& meta_json() const { return meta_json_; }

private:
    std::string dir_;
    Inkling2Meta meta_;
    safetensors::ShardIndex index_;
    safetensors::TokenizerSections tok_;
    DirectExpertsReport experts_report_;
    std::map<std::string, std::shared_ptr<const std::vector<uint8_t>>> sections_;
    std::map<std::string, core::FileRange> file_sections_;
    std::string meta_json_;
    std::string summary_;
};

/// Opaque handle stored in `model::ModelSource::data` so `InklingModel` can access the opened checkpoint & PinnedArenas.
struct DirectSource {
    std::unique_ptr<core::PinnedArena> nvfp4_arena;
    std::unique_ptr<core::PinnedArena> mxfp8_arena;
    std::unique_ptr<DirectCheckpoint> checkpoint;
};

}  // namespace moengine::models::inkling2
