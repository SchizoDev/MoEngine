#pragma once

#include "moengine/models/nemochonk/load/direct_meta.hpp"
#include "moengine/safetensors/reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::models::nemochonk::load {

/// Repack one planar MXFP4 matrix (`weight_u8` [rows, cols/2] with even element in low nibble and odd in high nibble,
/// `scale_u8` [rows, cols/32] E8M0 uint8) into GGML `block_mxfp4` (`[rows, cols/32]` blocks of 17 bytes: 1 scale byte
/// followed by 16 nibble-pair bytes where byte j holds elements (j, j+16)).
void repack_mxfp4_matrix(const uint8_t* weight_u8, const uint8_t* scale_u8, uint8_t* dst_blocks, int rows, int cols);

uint64_t direct_expert_layer_bytes(const DirectMeta& meta);
uint64_t direct_expert_arena_bytes(const DirectMeta& meta, bool include_mtp = true);
std::vector<uint64_t> direct_expert_layer_bounds(const DirectMeta& meta, bool include_mtp = true);

struct DirectExpertsReport {
    int64_t experts = 0;
    uint64_t bytes = 0;
    double seconds = 0.0;
};

/// Stream and repack routed MXFP4 experts from `index` into `arena` (`n_moe * num_experts * expert_blob_bytes()`).
/// When `layer_mask` is non-null, only MoE layers with `(*layer_mask)[moe_idx] != 0` are repacked.
/// When `completed_layers` is non-null, it is populated (even on failure) with 1 for each layer whose experts all
/// completed repacking, and 0 otherwise.
bool build_direct_experts(const safetensors::ShardIndex& index, const DirectMeta& meta, uint8_t* arena,
                          uint64_t arena_bytes, int threads, DirectExpertsReport& report, std::string& err,
                          bool skip_mtp = false, const std::vector<uint8_t>* layer_mask = nullptr,
                          std::vector<uint8_t>* completed_layers = nullptr);

}  // namespace moengine::models::nemochonk::load
