// moengine/safetensors/quant_schema.hpp - Format-agnostic ModelConfig and dual-schema
// quantization resolver (NVIDIA ModelOpt NVFP4 + vLLM compressed-tensors NVFP4 + MXFP8 + FP8/FP8_BLOCK + BF16).
#pragma once

#include "moengine/safetensors/reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::safetensors {

/// Top-level quantization schema declared in config.json / hf_quant_config.json.
enum class QuantSchema : uint8_t {
    None = 0,               ///< Unquantized BF16 / F16 / F32 checkpoint
    ModelOptNvfp4,          ///< quant_method: "modelopt" / hf_quant_config.json (direct weight_scale_2)
    CompressedTensorsNvfp4, ///< quant_method: "compressed-tensors" (inverted 1/x weight_global_scale)
    Mxfp8,                  ///< OCP MXFP8: E4M3 codes, one E8M0 exponent per 32 values (no per-tensor scale)
    Fp8PerTensor,           ///< Official FP8 per-tensor (weight_scale)
    Fp8Block128,            ///< Official FP8 128x128 block-scaled (weight_scale_inv)
    Unsupported,
};

const char* quant_schema_name(QuantSchema s);

/// Per-module resolved weight representation (enforces mixed-layer dispatch with zero silent re-quantization).
enum class ModuleWeightKind : uint8_t {
    Invalid = 0,
    DenseBF16,
    DenseF16,
    DenseF32,
    Nvfp4,
    Mxfp8,
    Fp8PerTensor,
    Fp8Block128,
};

const char* module_weight_kind_name(ModuleWeightKind k);

/// Architecture-level metadata loaded from Hugging Face config.json + optional hf_quant_config.json.
struct ModelConfig {
    std::string model_type;
    std::vector<std::string> architectures;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t moe_intermediate_size = 0;
    int64_t num_hidden_layers = 0;
    int64_t num_attention_heads = 0;
    int64_t num_key_value_heads = 0;
    int64_t vocab_size = 0;
    int64_t num_experts = 0;
    int64_t num_experts_per_tok = 0;
    int64_t max_position_embeddings = 0;
    int64_t head_dim = 0;
    double rms_norm_eps = 1e-6;
    double rope_theta = 10000.0;
    bool tie_word_embeddings = false;

    QuantSchema quant_schema = QuantSchema::None;
    std::string quant_method_raw;
    int group_size = 16;             ///< 16 for NVFP4; 128 for FP8_BLOCK
    int fp8_block_m = 0;
    int fp8_block_n = 0;
    bool allow_mixed_fp8 = false;              ///< ModelOpt MIXED_PRECISION combining NVFP4 + FP8 modules
    bool four_over_six = false;                ///< ModelOpt NVFP4 4/6 block scaling (unsupported; must be false)
    std::string kv_scale_policy;               ///< e.g. "forbidden" (forbids quantized KV scales / FP8 KV)
    std::string input_scale_policy;            ///< e.g. "calibrated"
    std::string kv_cache_quant_algo;           ///< null/empty = native KV dtype; non-empty names checkpoint KV quant
    std::vector<std::string> ignore_patterns;  ///< compressed-tensors `ignore` / modelopt `exclude_modules`
};

/// Returns true when the checkpoint explicitly forbids quantized KV cache scales (e.g. RadixArk/Hy4.1-flash-NVFP4).
inline bool kv_quant_forbidden(const ModelConfig& cfg) {
    return cfg.kv_scale_policy == "forbidden";
}

/// Resolved tensor bindings for one LinearOp or MoE expert projection.
struct ResolvedModule {
    std::string prefix;
    ModuleWeightKind kind = ModuleWeightKind::Invalid;
    std::string weight_tensor;        ///< <prefix>.weight or <prefix>.weight_packed
    std::string weight_scale_tensor;  ///< <prefix>.weight_scale or <prefix>.weight_scale_inv
    std::string global_scale_tensor;  ///< <prefix>.weight_scale_2 (ModelOpt) or <prefix>.weight_global_scale (compressed-tensors)
    std::string input_scale_tensor;   ///< Optional static activation scale (<prefix>.input_scale / input_global_scale)
    std::string weight_shape_tensor;  ///< Optional compressed-tensors <prefix>.weight_shape
    int group_size = 16;
    /// True for vLLM compressed-tensors `weight_global_scale` (stored as 1 / weight_scale_2).
    bool global_scale_is_inverted = false;
    bool input_scale_is_inverted = false;
};

/// Converts a raw global scale into the canonical ModelOpt `weight_scale_2` convention expected by NVFP4 kernels.
/// Returns false if inverted and raw_scale <= 0 or non-finite.
bool canonicalize_global_scale(float raw_scale, bool is_inverted, float& out_scale, std::string& err);

/// Loads ModelConfig from `<checkpoint_dir>/config.json` (and optional `hf_quant_config.json`).
bool load_model_config(const std::string& checkpoint_dir, ModelConfig& out, std::string& err);

/// Returns true if `module_prefix` matches any pattern in `ignore_patterns` (exact, suffix, glob `*`, or `re:` prefix).
/// If `err` is provided and an `re:` pattern is invalid, populates `*err` and returns false (never silently skips).
bool matches_ignore_list(const std::string& module_prefix, const std::vector<std::string>& ignore_patterns,
                         std::string* err = nullptr);

/// Resolves exact tensor names and quantization contract for a module prefix (e.g. "model.layers.0.mlp.experts.3.gate_proj").
/// Never silently re-quantizes: fails explicitly if required scale tensors are absent or schema is unsupported.
bool resolve_module_quant(const ModelConfig& cfg, const ShardIndex& index,
                          const std::string& module_prefix, ResolvedModule& out, std::string& err);

}  // namespace moengine::safetensors
