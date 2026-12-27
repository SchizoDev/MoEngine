// src/safetensors/checkpoint_probe.cpp - a checkpoint directory's own account of itself.  See the header.
#include "moengine/safetensors/checkpoint_probe.hpp"

#include "moengine/core/model_file.hpp"

#include <algorithm>
#include <filesystem>

namespace moengine::safetensors {
namespace {

namespace fs = std::filesystem;

bool read_config_json(const std::string& dir, core::Json& out, std::string& err) {
    const std::string path = (fs::path(dir) / "config.json").string();
    std::vector<uint8_t> raw;
    if (!core::read_range(core::FileRange(path), raw, err)) {
        err = path + ": " + err;
        return false;
    }
    const std::string text(raw.begin(), raw.end());
    if (!core::parse_json(text.data(), text.size(), out, err)) {
        err = path + ": " + err;
        return false;
    }
    return true;
}

bool has_safetensors_file(const fs::path& dir) {
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (ent.is_regular_file(ec) && ent.path().extension() == ".safetensors") return true;
    }
    return false;
}

}  // namespace

bool is_safetensors_checkpoint(const std::string& path) {
    std::error_code ec;
    const fs::path dir(path);
    if (!fs::is_directory(dir, ec)) return false;
    // a config.json is what makes a directory a checkpoint rather than a folder of weights
    if (!fs::is_regular_file(dir / "config.json", ec)) return false;
    if (fs::is_regular_file(dir / "model.safetensors.index.json", ec)) return true;
    if (fs::is_regular_file(dir / "model.safetensors", ec)) return true;
    return has_safetensors_file(dir);
}

bool is_mistral_params_checkpoint(const std::string& path) {
    std::error_code ec;
    const fs::path dir(path);
    if (!fs::is_directory(dir, ec)) return false;
    if (!fs::is_regular_file(dir / "params.json", ec)) return false;
    if (fs::is_regular_file(dir / "consolidated.safetensors.index.json", ec)) return true;
    if (fs::is_regular_file(dir / "model.safetensors.index.json", ec)) return true;
    return has_safetensors_file(dir);
}

bool read_hf_model_type(const std::string& dir, std::string& model_type, std::string& err) {
    model_type.clear();
    core::Json root;
    if (!read_config_json(dir, root, err)) return false;
    if (!root.is_object()) {
        err = (fs::path(dir) / "config.json").string() + ": not an object";
        return false;
    }
    const core::Json* text = root.get("text_config");
    const core::Json* own = root.get("model_type");
    const core::Json* nested = text != nullptr && text->is_object() ? text->get("model_type") : nullptr;
    for (const core::Json* j : {nested, own}) {
        if (j != nullptr && j->is_string() && !j->s.empty()) {
            model_type = j->s;
            return true;
        }
    }
    err = (fs::path(dir) / "config.json").string() + ": no model_type (top-level or text_config)";
    return false;
}

bool hf_config_has_vision(const std::string& dir, bool& has_vision, std::string& err) {
    has_vision = false;
    core::Json root;
    if (!read_config_json(dir, root, err)) return false;
    if (!root.is_object()) {
        err = (fs::path(dir) / "config.json").string() + ": not an object";
        return false;
    }
    const core::Json* vision = root.get("vision_config");
    has_vision = vision != nullptr && vision->is_object();
    return true;
}

std::vector<std::string> side_shard_paths(const std::string& dir, const std::string& prefix) {
    std::vector<std::string> paths;
    std::error_code ec;
    const fs::path root(dir);
    if (!fs::is_directory(root, ec)) return paths;
    for (const auto& ent : fs::directory_iterator(root, ec)) {
        if (!ent.is_regular_file(ec) || ent.path().extension() != ".safetensors") continue;
        if (!ent.path().filename().string().starts_with(prefix)) continue;
        paths.push_back(ent.path().string());
    }
    std::sort(paths.begin(), paths.end());
    return paths;
}

bool open_side_index(const std::string& dir, const std::string& prefix, ShardIndex& out, std::string& err) {
    out = ShardIndex{};
    out.checkpoint_dir = dir;
    const std::vector<std::string> paths = side_shard_paths(dir, prefix);
    if (paths.empty()) {
        err = "safetensors: no " + (prefix.empty() ? std::string() : "'" + prefix + "*.safetensors' ") +
              ".safetensors shards in " + dir;
        return false;
    }
    for (const std::string& path : paths) {
        ShardHeader hdr;
        if (!parse_shard_header(path, hdr, err)) return false;
        const size_t idx = out.shards.size();
        for (const auto& [name, entry] : hdr.tensors) {
            (void) entry;
            if (!out.tensor_to_shard.emplace(name, idx).second) {
                err = "safetensors: duplicate tensor '" + name + "' across shards";
                return false;
            }
        }
        out.shards.push_back(std::move(hdr));
    }
    return true;
}

}  // namespace moengine::safetensors
