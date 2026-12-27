// moengine/safetensors/checkpoint_probe.hpp - what a checkpoint directory says about itself before any tensor is read:
// whether it is one, which model type its config.json names, whether it carries a vision tower, and where its side
// shards are (the draft layer of a checkpoint, or a drafter kept in its own directory beside it).
#pragma once

#include "moengine/safetensors/reader.hpp"

#include <string>
#include <vector>

namespace moengine::safetensors {

/// A checkpoint directory is a Hugging Face one when it holds a config.json and at least one `.safetensors`: a
/// `model.safetensors` (or an index over several), or else loose shards.  A model pack, a bare directory of weights
/// and a missing path are all false.
bool is_safetensors_checkpoint(const std::string& path);

/// A Mistral-style checkpoint directory holds `params.json` beside its weights: a consolidated or model index, or at
/// least one `*.safetensors` file.  A model pack, a bare directory and a missing path are all false.
bool is_mistral_params_checkpoint(const std::string& path);

/// `<dir>/config.json`'s `model_type`, a text tower's (`text_config.model_type`) when the config nests it as a
/// multimodal checkpoint does.  False with the reason when the file is missing, unreadable or names neither.
bool read_hf_model_type(const std::string& dir, std::string& model_type, std::string& err);

/// Whether `<dir>/config.json` carries a `vision_config`, i.e. the checkpoint has a vision tower beside its text one.
bool hf_config_has_vision(const std::string& dir, bool& has_vision, std::string& err);

/// The `.safetensors` files of `dir` whose names begin with `prefix`, sorted: a checkpoint's `mtp*.safetensors` draft
/// layer, or every shard of the directory for an empty prefix.
std::vector<std::string> side_shard_paths(const std::string& dir, const std::string& prefix);

/// The shards of a side checkpoint as one index: the files `prefix` names inside `dir` (`mtp` for a checkpoint's draft
/// layer), or every shard of the directory `dir` itself for an empty prefix (a drafter kept in its own directory).
/// The index's `checkpoint_dir` is `dir`, so a tensor's path resolves beside the main checkpoint's config.json.  False
/// with the reason when no file matches or a header does not parse.
bool open_side_index(const std::string& dir, const std::string& prefix, ShardIndex& out, std::string& err);

}  // namespace moengine::safetensors
