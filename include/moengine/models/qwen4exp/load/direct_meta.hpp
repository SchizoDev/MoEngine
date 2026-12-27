// moengine/models/qwen4exp/load/direct_meta.hpp - a Hugging Face Qwen4 checkpoint's config.json as the pack's metadata.
//
// A model pack states the model's geometry in its own keys (`qwen4exp.block_count`, `qwen4exp.ssm.group_count`, ...), and
// every loader, planner and kernel reads those.  A checkpoint directory states the same thing in transformers' config
// (`text_config` nested or flat), so this is the translation: the same numbers under the same keys, validated against
// what the engine is built for before a single byte is read.
//
// The widths that make an engine shape (hidden size, attention heads, GDN value heads, indexer width, expert width,
// hyper-connection rank) are refused here when they are none of the built shapes, exactly as `geometry_from_meta`
// refuses a pack.  The n-gram table's hash constants are computed from the config the way the module's constructor
// does (`qwen4moe_spec.py`'s splitmix64 and nth prime), and a checkpoint that carries the tensors itself overrides them
// after a cross-check - a hash constant read wrong is a plausible, silently different token.
#pragma once

#include "moengine/core/gguf_meta.hpp"
#include "moengine/models/qwen4exp/shape.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace moengine::models::qwen4exp::load {

/// The mixer of a layer: a Gated DeltaNet or the QSA (indexed) attention.
enum class LayerKind : uint8_t { Linear = 0, Qsa };

/// transformers' `layer_types` value for the QSA layers, in both the released and the transformers spelling.
const char* layer_kind_name(LayerKind k);

// The n-gram hash's geometry, which every layer of a PLE model shares.
inline constexpr int kPleNgramSize = 3;
inline constexpr int kPleHeadsPerNgram = 8;
inline constexpr int kPleHeads = (kPleNgramSize - 1) * kPleHeadsPerNgram;   // 16

/// One PLE table's hash constants: the per-order multipliers, and each head's vocabulary size and row offset.
struct PleHash {
    std::vector<uint64_t> multipliers;
    std::vector<uint64_t> vocab_sizes;
    std::vector<uint64_t> offsets;

    bool operator==(const PleHash&) const = default;
    /// Whether the checkpoint's own tensors agree with the config-derived constants (both must be complete).
    bool matches(const PleHash& other) const;
    std::string diff(const PleHash& other) const;   ///< the first field that differs, for the refusal
};

/// The checkpoint's config.json, resolved to this model's metadata.
struct DirectMeta {
    // ---- config.json: the text tower
    std::string model_type;
    std::string gate_act;              ///< the GDN output gate: "silu" | "sigmoid"
    int64_t hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0, rope_dim = 0, context = 0, vocab = 0;
    double rope_theta = 0.0, eps = 0.0;
    int64_t experts = 0, used = 0, moe_ff = 0, shared_ff = 0, dense_ff = 0;
    bool norm_topk = false;
    int64_t gdn_k_heads = 0, gdn_v_heads = 0, gdn_k_dim = 0, gdn_v_dim = 0, gdn_conv = 0;
    int64_t hc = 0, hc_lr = 0;
    int64_t idx_heads = 0, idx_kv_heads = 0, idx_dim = 0, idx_ratio = 0, idx_budget = 0;
    int64_t ple_embed = 0, ple_ngram = 0, ple_heads_per_ngram = 0, ple_conv = 0;
    int64_t ple_vocab_base = 0, ple_vocab_div = 0, ple_seed = 0, ple_parts = 0;
    std::vector<int64_t> ple_layers;   ///< 0-based layer indices holding a PLE module, in table order
    std::vector<LayerKind> kinds;      ///< per layer
    int64_t eos_token_id = -1;
    int64_t bos_token_id = -1;
    int64_t image_token_id = -1;
    std::vector<int64_t> mrope_section;
    bool mrope_interleaved = false;
    std::vector<int64_t> layer_types_given;   ///< the config's own list, for the summary

    // ---- derived widths the tensors and the kernels use
    bool dense() const { return dense_ff > 0; }
    int64_t hc_dim() const { return hc * hidden; }
    int64_t gdn_key_width() const { return gdn_k_heads * gdn_k_dim; }
    int64_t gdn_value_width() const { return gdn_v_heads * gdn_v_dim; }
    int64_t gdn_conv_channels() const { return 2 * gdn_key_width() + gdn_value_width(); }
    int64_t ple_heads() const { return ple_heads_per_ngram * (ple_ngram - 1); }
    int64_t ple_head_dim() const { return ple_heads() > 0 ? ple_embed / ple_heads() : 0; }
    int64_t q_rows() const { return heads * 2 * head_dim; }
    int64_t kv_rows() const { return kv_heads * head_dim; }
    int64_t idx_rows() const { return (idx_heads + idx_kv_heads) * idx_dim; }
    int64_t idx_q_rows() const { return idx_heads * idx_dim; }
    int64_t qsa_layers() const { return (int64_t) kinds.size() - std::count(kinds.begin(), kinds.end(), LayerKind::Linear); }
    int64_t expert_blob_bytes() const;   ///< a routed expert's v6 NVFP4 blob: gate | up | down | the FP32 scale tail

    // ---- the n-gram tables' hashing constants (qwen4moe_spec.py)
    PleHash ple_hash(int64_t table) const;
    /// One table's rows: its heads' vocabularies padded to `ple_vocab_div`.
    int64_t ple_rows(int64_t table) const;
    /// The checkpoint's own constants, cross-checked against `ple_hash`: a disagreement is refused (the config and the
    /// tensors are two statements of one hash, and a different hash is a different model).
    bool adopt_ple_hash(int64_t table, const PleHash& from_checkpoint, std::string& err);
    /// The constants in force for `table` (the checkpoint's when adopted, else the config's).
    const PleHash& ple_hash_effective(int64_t table) const;
    bool ple_hash_adopted() const { return !ple_adopted_.empty(); }

    // ---- reading and checking
    /// Parses `<dir>/config.json` (a `text_config` object or the flat form).
    bool load(const std::string& dir, std::string& err);
    /// Parses config.json text directly (tests).
    bool from_json(const std::string& json, std::string& err);
    /// "" or the refusal: the widths against the built shapes, the rotaries, the experts and the PLE rules.
    std::string validate() const;

    /// The pack's `gguf_kv` keys for this geometry (`qwen4exp.*` plus the sampling defaults).
    void gguf_kv(std::map<std::string, MetaValue>& out) const;

private:
    std::vector<PleHash> ple_adopted_;                  ///< the checkpoint tensors' constants, adopted per table
    mutable std::map<int64_t, PleHash> ple_computed_;   ///< the config-derived constants, computed once per table
};

/// The sampling defaults every Qwen4 pack states (`arch/qwen4exp.py`'s `sampling_kv`).
inline constexpr double kDefaultTemp = 1.0;
inline constexpr double kDefaultTopP = 0.95;
inline constexpr int64_t kDefaultTopK = 20;

}  // namespace moengine::models::qwen4exp::load
