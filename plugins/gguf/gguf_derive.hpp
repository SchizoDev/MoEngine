// plugins/gguf/gguf_derive.hpp - Self-contained Unsloth Dynamic 3.0/3.1 derivation (Option A imatrix +
// Option B .gguf_hdrs sidecar) and offline GGUF export helpers for plugins/gguf.
// Strictly plugin-local: includes only STL and plugin-local headers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace moengine_gguf_derive {

constexpr uint32_t kGghdMagic = 0x44484747u;  // "GGHD"

struct SafetensorEntry {
    std::string shard_path;
    uint32_t ggml_dtype = 30;  // 0=F32, 1=F16, 30=BF16
    std::vector<int64_t> shape;  // HF row-major shape [rows, cols] or [dim]
    uint64_t data_offset = 0;    // absolute byte offset inside shard_path
    uint64_t byte_size = 0;
};

struct SafetensorsDir {
    std::string dir;
    std::string config_json;
    std::unordered_map<std::string, SafetensorEntry> tensors;

    bool open(const std::string& path, std::string& err);
    bool read_tensor_raw(const std::string& name, std::vector<uint8_t>& out, std::string& err) const;
};

struct ImatrixData {
    // Maps GGUF tensor name (e.g. "blk.0.ffn_gate.weight") -> normalized float[cols] = in_sum2 / max(counts, 1).
    std::unordered_map<std::string, std::vector<float>> weights;
    uint64_t chunk_count = 0;

    /// Loads either GGUF-wrapped imatrix (`imatrix_unsloth.gguf_file`, general.type=="imatrix")
    /// or legacy binary `imatrix.dat`.
    bool load(const std::string& path, std::string& err);
};

struct DerivedTensorSpec {
    std::string gguf_name;
    std::string hf_name;           // empty for synthesized tensors (e.g. attn_q_norm/attn_k_norm in export)
    uint32_t ggml_type = 0;        // target GGUF ggml_type
    std::vector<int64_t> gguf_dims;  // [cols, rows] for 2D, [dim] for 1D
    int64_t rows = 1;
    int64_t cols = 1;
    uint64_t quant_bytes = 0;      // quantized byte size in GGUF/engine
    // Option B (.gguf_hdrs) byte range inside sidecar file (0 when Option A):
    uint64_t hdr_file_offset = 0;
    uint64_t hdr_file_bytes = 0;
    bool is_sliding_qk = false;    // sliding-window attn_q / attn_k (RoPE row permute on GGUF export)
    int32_t n_heads = 0;           // head count for sliding Q/K permute
    bool is_block_norm = false;    // block layernorm (+1.0f shift on GGUF export)
    float synth_fill_value = 0.0f; // non-zero only for synthesized attn_q_norm / attn_k_norm in export
    bool is_synthesized = false;
};

enum class DeriveMode {
    kImatrixRecipe = 1,  // Option A: .gguf_recipe.json + imatrix
    kHeaderSidecar = 2,  // Option B: .gguf_hdrs block-scale sidecar
};

struct LoraSourcePair {
    std::string file_path;
    int32_t rank = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    float scale = 0.0f;
    bool from_gguf = false;
    uint32_t a_dtype = 0, b_dtype = 0;
    uint64_t a_off = 0, a_bytes = 0;
    uint64_t b_off = 0, b_bytes = 0;
};

struct LoraSourceMap {
    // Maps GGUF tensor name (e.g. "blk.0.ffn_gate.weight") -> LoRA A/B metadata.
    std::unordered_map<std::string, LoraSourcePair> pairs;
    bool load(const std::string& path, float user_scale, const std::string& arch, std::string& err);
};

struct DerivedPlan {
    DeriveMode mode = DeriveMode::kImatrixRecipe;
    std::string source_path;       // recipe or .gguf_hdrs file path
    std::string base_dir;          // HF BF16/FP16/F32 .safetensors directory
    std::string imatrix_path;      // Option A only (optional: falls back to unweighted if empty)
    std::string lora_path;         // optional Mode 1 merge-before-quant LoRA (PEFT dir or GGUF LoRA)
    float lora_scale = 1.0f;
    std::string architecture;      // e.g. "muse-glimmer"
    std::string template_gguf;     // optional reference GGUF for verbatim KV header on export
    std::string model_name;
    // Muse-Glimmer / dense architecture fields read from base_dir/config.json:
    int32_t n_layers = 0;
    int32_t n_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    float qk_scale_factor = 1.0f;
    std::vector<uint8_t> sliding_pattern;  // 1 = sliding, 0 = full/NoPE
    std::vector<DerivedTensorSpec> tensors;
    SafetensorsDir st;
    ImatrixData imatrix;
    LoraSourceMap lora;
};

/// Parse a GGUF type name ("Q5_K", "Q6_K", "Q8_0", "Q4_K", "Q3_K", "Q2_K", "IQ4_XS", "IQ4_NL", "F32", "F16", "BF16")
/// or decimal integer into ggml_type. Returns false if unknown.
bool parse_ggml_type_name(const std::string& name, uint32_t& out);
std::string ggml_type_to_name(uint32_t t);

/// Returns true if `path` looks like an Option A `.gguf_recipe.json` or Option B `.gguf_hdrs` file.
bool probe_derived_file(const std::string& path, DeriveMode* mode_out = nullptr);

/// Bidirectional Muse-Glimmer / standard dense HF <-> GGUF tensor name mapping.
std::string gguf_to_hf_name(const std::string& gguf_name, const std::string& arch);
std::string hf_to_gguf_name(const std::string& hf_name, const std::string& arch);

/// Opens an Option A `.gguf_recipe.json` or Option B `.gguf_hdrs` sidecar and builds the complete tensor plan.
/// - `include_export_synth`: when true (for `moengine-gguf-pack export`), includes synthesized `attn_q_norm`/`attn_k_norm`.
bool load_derived_plan(const std::string& path, bool include_export_synth, DerivedPlan& plan, std::string& err);

/// Reusable single-tensor GPU staging context for streaming non-concurrent load-time derivation & offline export.
class DeriveRunner {
public:
    DeriveRunner() = default;
    ~DeriveRunner();
    DeriveRunner(const DeriveRunner&) = delete;
    DeriveRunner& operator=(const DeriveRunner&) = delete;

    /// Materialize one derived tensor into `dst` (`spec.quant_bytes` bytes).
    /// - `for_gguf_export`:
    ///   - false (MoEngine load-time serving): keeps HF NeoX Q/K row layout and unshifted norms.
    ///   - true (standalone .gguf export): permutes sliding Q/K rows to GGUF interleaved order and folds +1.0f
    ///     into block layernorms so llama.cpp loads the exported GGUF bit-compatibly.
    bool materialize_tensor(const DerivedPlan& plan, const DerivedTensorSpec& spec, void* dst, size_t dst_bytes,
                            bool for_gguf_export, std::string& err);

    /// Release GPU staging buffers (called after model load completes so 0 extra VRAM remains during serving).
    void release_gpu();

private:
    void* d_src_ = nullptr;
    size_t d_src_cap_ = 0;
    void* d_merged_ = nullptr;
    size_t d_merged_cap_ = 0;
    void* d_lora_a_ = nullptr;
    size_t d_lora_a_cap_ = 0;
    void* d_lora_b_ = nullptr;
    size_t d_lora_b_cap_ = 0;
    void* d_aux_ = nullptr;   // imatrix or .gguf_hdrs block headers
    size_t d_aux_cap_ = 0;
    void* d_dst_ = nullptr;
    size_t d_dst_cap_ = 0;
    std::vector<uint8_t> h_src_;
    std::vector<uint8_t> h_aux_;
};

/// Offline utility: inspect a `.gguf` file and write an Option A `.gguf_recipe.json`.
bool extract_recipe_from_gguf(const std::string& gguf_path, const std::string& base_dir,
                              const std::string& imatrix_path, const std::string& out_json_path, std::string& err,
                              const std::string& lora_path = "", float lora_scale = 1.0f);

/// Offline utility: inspect a `.gguf` file and write an Option B `.gguf_hdrs` sidecar.
bool extract_headers_from_gguf(const std::string& gguf_path, const std::string& base_dir,
                               const std::string& out_hdrs_path, std::string& err);

/// Offline utility: materialize an Option A recipe or Option B sidecar into a standalone, llama.cpp-compatible `.gguf`.
bool export_standalone_gguf(const std::string& recipe_or_hdrs_path, const std::string& out_gguf_path,
                            const std::string& template_gguf_override, std::string& err,
                            const std::string& lora_override = "", float lora_scale_override = 1.0f);

}  // namespace moengine_gguf_derive
