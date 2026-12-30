// src/plugins/model_file_plugin_bridge.cpp - ModelFile::open() through the format plugin registry.
//
// The only bridge between Core's generic ModelFile container and the opt-in format plugins (plugins/basalt/).  The
// plugin parses its own on-disk header and section table and reports the container layout through the public
// FormatPluginVTable::describe_container hook; Core then serves the sections as ordinary FileRanges.  Keeping the
// bridge here lets Core include only moengine/core/model_file.hpp while the plugin ABI stays on the plugin side of the
// one-way wall.
#include "moengine/core/model_file.hpp"
#include "moengine/plugins/registry.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace moengine::core {
namespace {

struct OpenRepo {
    const FormatPluginVTable* vtable = nullptr;
    PluginRepoHandle handle = nullptr;
    ~OpenRepo() {
        if (handle != nullptr && vtable != nullptr && vtable->close != nullptr) vtable->close(handle);
    }
};

bool open_with_plugin(const FormatPluginVTable* vtable, const std::string& path, ModelFile& out,
                      std::string& err) {
    if (vtable->open == nullptr || vtable->close == nullptr || vtable->describe_container == nullptr) {
        err = path + ": format plugin '" + std::string(vtable->name != nullptr ? vtable->name : "?") +
              "' does not expose a container section table";
        return false;
    }
    OpenRepo repo;
    repo.vtable = vtable;
    char msg[512] = {};
    if (vtable->open(path.c_str(), "", &repo.handle, msg, sizeof msg) != 0 || repo.handle == nullptr) {
        err = msg[0] != '\0' ? msg
                             : (path + ": format plugin '" + std::string(vtable->name) + "' could not open the file");
        return false;
    }
    PluginContainerInfo info{};
    if (vtable->describe_container(repo.handle, &info, nullptr, 0, msg, sizeof msg) != 0) {
        err = msg[0] != '\0' ? msg : (path + ": format plugin '" + std::string(vtable->name) + "' has no section table");
        return false;
    }
    if (info.section_count == 0 || info.section_count > 4096u) {
        err = path + ": format plugin '" + std::string(vtable->name) + "' reports an invalid section count";
        return false;
    }
    std::vector<PluginSectionInfo> entries(info.section_count);
    info = {};
    if (vtable->describe_container(repo.handle, &info, entries.data(), static_cast<uint32_t>(entries.size()), msg,
                                   sizeof msg) != 0) {
        err = msg[0] != '\0' ? msg
                             : (path + ": format plugin '" + std::string(vtable->name) + "' could not list its sections");
        return false;
    }
    if (entries.size() > info.section_count) entries.resize(info.section_count);
    std::vector<ModelFile::Section> sections;
    sections.reserve(entries.size());
    for (const PluginSectionInfo& entry : entries) {
        ModelFile::Section s;
        size_t n = 0;
        while (n < sizeof entry.name && entry.name[n] != '\0') ++n;
        s.name.assign(entry.name, n);
        s.offset = entry.offset;
        s.bytes = entry.bytes;
        sections.push_back(std::move(s));
    }
    return out.set_file_sections(path, info.file_bytes, std::move(sections), err);
}

}  // namespace

bool open_model_file_via_plugins(const std::string& path, ModelFile& out, std::string& err) {
    plugins::PluginRegistry& registry = plugins::PluginRegistry::instance();
    const FormatPluginVTable* vtable = registry.probe(path);
    if (vtable == nullptr) {
        // A container plugin whose probe is strict about a detail (a container version this build refuses) still owns
        // the format-specific refusal.  When it is the only container plugin registered, let its open() explain.
        const FormatPluginVTable* fallback = nullptr;
        size_t container_plugins = 0;
        for (const FormatPluginVTable* candidate : registry.all()) {
            if (candidate->describe_container != nullptr) {
                fallback = candidate;
                ++container_plugins;
            }
        }
        if (container_plugins == 1) vtable = fallback;
    }
    if (vtable == nullptr) {
        err = path +
              ": unrecognized model container: this build has no format plugin for it; build with a format plugin "
              "enabled (-DMOENGINE_PLUGINS=<name>) or serve an official Hugging Face .safetensors checkpoint directory "
              "directly";
        return false;
    }
    return open_with_plugin(vtable, path, out, err);
}

}  // namespace moengine::core
