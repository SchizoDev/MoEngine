// include/moengine/spec/dflash2_config.hpp - CPU-only DFlash 2 target geometry and configuration parser.
#pragma once

#include "moengine/core/model_file.hpp"
#include "moengine/spec/dflash2_checks.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::spec {

/// Minimal target-model geometry needed to validate and size a DFlash 2 drafter.
struct Dflash2TargetGeom {
    int64_t n_embd = 0;
    int64_t n_layers = 0;
};

struct Dflash2Config {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, ff = 0;
    int conv_kernel = 2;
    int conv_group = 0;
    int rank = 0, top_k = 0;
    bool causal = false;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> targets;           ///< zero-based target layer/block indices tapped in `fc` order
    std::vector<bool> full_attention;   ///< per drafter layer: true for full_attention, false for sliding_attention
    std::vector<bool> no_rope;          ///< per drafter layer: true to skip RoPE (`rope.rot = 0`)
    std::string tap_mode;               ///< optional tap mode tag (e.g. "block_readout")
    Dflash2WeightFormat weight_format = Dflash2WeightFormat::Bf16;

    /// Parses and validates `meta.dflash2` against `geom` and `section_bytes`.
    static bool from_meta(const core::Json& meta, const Dflash2TargetGeom& geom, uint64_t section_bytes,
                          Dflash2Config& out, std::string& err, bool allow_last_target = true);
};

}  // namespace moengine::spec
