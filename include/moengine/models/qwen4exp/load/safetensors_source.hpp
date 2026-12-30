// include/moengine/models/qwen4exp/load/safetensors_source.hpp - the engine's view of a Hugging Face Qwen4 checkpoint
// directory (a `config.json` beside `.safetensors` shards), read directly by moengine/safetensors/.
//
// A model pack is one file of sections the engine's tables name; a checkpoint is a directory of shards whose tensor
// names follow transformers' (`model.language_model.layers.3.mlp.experts.7.gate_proj.weight`).  This source opens the
// second form on its own - no conversion, no intermediate file - and answers the three things the loader needs to read
// it: the shard ranges (`moengine::safetensors::ShardIndex`), the quantization contract of every module
// (`ModelConfig` + `resolve_module_quant`, which refuses anything it cannot serve unchanged), and this model's role for
// every tensor (the dense, expert, MTP and embedding groups the pack stores in its sections).
//
// The payloads are read through `stream_tensor_dontneed`: chunked pread with the page cache dropped behind the reader,
// so opening a 30 GiB checkpoint into pinned host RAM does not also cost a 30 GiB page cache.
#pragma once

#include "moengine/safetensors/quant_schema.hpp"
#include "moengine/safetensors/reader.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace moengine::models::qwen4exp::load {

/// The role a checkpoint tensor plays in this engine.
enum class TensorRole : uint8_t {
    Unknown = 0,
    Embedding,         ///< the token embedding (the pack's `gguf`/token_embd rows)
    Head,              ///< lm_head (the pack's `gguf`/output rows); the engine keeps the head BF16/F32
    LayerMixer,        ///< a layer's attention or Gated DeltaNet projections and their norms
    LayerRouter,       ///< the MoE router of a layer (mlp.gate.weight)
    LayerSharedExpert, ///< a layer's shared expert and its scalar gate
    LayerExpert,       ///< one routed expert of a layer (mlp.experts.<e>.gate_proj/up_proj/down_proj)
    LayerExpertFused,  ///< a checkpoint's packed expert tensors (mlp.experts.gate_up_proj / down_proj)
    LayerDense,        ///< a dense MLP of a layer (mlp.gate_proj/up_proj/down_proj) or any other per-layer linear
    HyperConnection,   ///< a hyper-connection mixer (attn_/mlp_hyper_connection.*, hyper_connection_mixer.*)
    Ple,               ///< the per-layer embedding of a layer (ple.*)
    Mtp,               ///< the MTP draft layer (mtp.*)
    Vision,            ///< the vision tower (model.visual.*), which the language engine does not read
};

const char* tensor_role_name(TensorRole r);

/// What a checkpoint tensor's name says about it, before any file is read.
struct HfTensor {
    TensorRole role = TensorRole::Unknown;
    int64_t layer = -1;    ///< the layer the tensor belongs to, -1 outside the layers (and for the MTP's own index)
    int64_t expert = -1;   ///< the routed expert of a `LayerExpert`, else -1
    std::string local;     ///< the name inside its group: a layer's suffix ("mlp.experts.7.up_proj.weight"), "mtp.*", ...
};

/// Maps a Hugging Face Qwen4 tensor name to this engine's role.  Both transformers' `model.language_model.` prefix and
/// the older `model.` one are accepted, as are the MTP's `mtp.` and `model.mtp.` forms.
HfTensor map_hf_name(const std::string& hf_name);

/// The model-pack section a role's tensors land in ("gguf", "dense", "experts", "mtp/dense", "mtp/experts", "vision").
const char* pack_section_for(const HfTensor& h);

/// Whether `path` is a Hugging Face checkpoint directory of a Qwen4 text tower: a safetensors checkpoint whose
/// config.json `model_type` (top-level or `text_config`) starts with `qwen4` (`qwen4_moe`, `qwen4_moe_text`,
/// `qwen4_exp`, `qwen4_exp_text`, `qwen4`, `qwen4_text`).  Another architecture's checkpoint is not claimed.
bool is_qwen4_checkpoint(const std::string& path);

/// The logical local name of a weight tensor: a compressed-tensors `.weight_packed` is its module's `.weight`.
std::string logical_weight_local(const std::string& local);

/// One checkpoint tensor, resolved to its role and its storage contract.
struct TensorBinding {
    std::string name;          ///< the tensor's name in the checkpoint
    std::string shard_path;    ///< the shard file that holds it
    uint64_t file_offset = 0;  ///< its first payload byte inside that file
    uint64_t nbytes = 0;       ///< its payload size
    safetensors::Dtype dtype = safetensors::Dtype::Unknown;
    std::vector<int64_t> shape;

    HfTensor hf;
    const char* pack_section = "";
    /// How the module is stored: the code and scale dtypes the kernels must read, never a conversion of them.
    safetensors::ModuleWeightKind kind = safetensors::ModuleWeightKind::Invalid;
    std::string module;                ///< the module prefix its contract was resolved for (empty when not a module)
    std::string weight_scale;          ///< its scale companions, empty unless the module is quantized
    std::string global_scale;
    std::string input_scale;           ///< a static activation scale, when the checkpoint carries one
    std::string weight_shape;          ///< compressed-tensors' packed shape tensor, when it carries one
    bool global_scale_is_inverted = false;
    bool input_scale_is_inverted = false;
    bool is_scale = false;             ///< the tensor is a module's scale, not its weight
    int group_size = 0;
};

/// A checkpoint directory opened with moengine::safetensors and bound to this model's roles.
class SafetensorsSource {
public:
    /// Opens `dir_or_file` (a checkpoint directory, or one shard) and reads its config.json / hf_quant_config.json.
    /// No tensor payload is read here: only the shard headers and the config.
    bool open(const std::string& dir_or_file, std::string& err);
    /// Binds every tensor of the checkpoint to its role and quantization contract.  Fails explicitly - never by
    /// falling back to a denser or differently quantized storage - on a schema it cannot serve, a module whose scales
    /// do not match the schema, or an unattributable scale tensor.
    bool bind(std::string& err);
    bool open_and_bind(const std::string& dir_or_file, std::string& err) { return open(dir_or_file, err) && bind(err); }

    const safetensors::ShardIndex& index() const { return index_; }
    const safetensors::ModelConfig& config() const { return cfg_; }
    safetensors::QuantSchema schema() const { return cfg_.quant_schema; }
    const char* schema_name() const { return safetensors::quant_schema_name(cfg_.quant_schema); }
    const std::vector<TensorBinding>& bindings() const { return bindings_; }
    /// The tensors whose names no role knows: reported, never dropped silently (a scale tensor among them is an error).
    const std::vector<std::string>& unmapped() const { return unmapped_; }

    const TensorBinding* find(const std::string& name) const;
    /// The module's weight tensor: `.weight_packed` (compressed-tensors NVFP4) when present, else `.weight`.
    const TensorBinding* find_module_weight(const std::string& module_prefix) const;
    /// The logical number of values in one row of a weight tensor (an NVFP4 `.weight_packed` stores 2 values a U8
    /// byte or 8 an I32 element; every other storage stores its columns directly).
    int64_t weight_cols(const TensorBinding& b) const;
    size_t count(TensorRole role) const;
    uint64_t bytes(TensorRole role) const;
    uint64_t total_bytes() const;

    /// Streams a tensor's payload into `dst` (which must hold exactly `nbytes`), page-cache clean.
    bool stream(const TensorBinding& b, void* dst, uint64_t nbytes, std::string& err) const;
    /// Streams a tensor's payload into `out`, sized to the tensor.
    bool stream(const TensorBinding& b, std::vector<uint8_t>& out, std::string& err) const;
    /// Streams `rows` rows of a 2-D tensor from row `row0` into `dst` (contiguous rows of the tensor's own row width), so
    /// a matrix larger than the host wants to hold is read a window at a time.
    bool stream_rows(const TensorBinding& b, int64_t row0, int64_t rows, void* dst, std::string& err) const;
    /// Streams an arbitrary contiguous byte slice `[byte_offset, byte_offset + nbytes)` of a tensor into `dst`
    /// (used for 3-D fused expert slices `[experts, rows, cols]` without loading the full tensor).
    bool stream_slice(const TensorBinding& b, uint64_t byte_offset, uint64_t nbytes, void* dst, std::string& err) const;

    /// One line for the loader: the schema, the shards, the tensors and their size per role.
    std::string summary() const;

private:
    safetensors::ShardIndex index_;
    safetensors::ModelConfig cfg_;
    std::vector<TensorBinding> bindings_;
    std::vector<std::string> unmapped_;
};

}  // namespace moengine::models::qwen4exp::load
