// src/plugins/loader.cpp - explicit-path runtime shared-library plugin loader (--plugin PATH).
#include "moengine/plugins/loader.hpp"

#include "moengine/platform/dynlib.hpp"

#include <mutex>
#include <string>
#include <vector>

namespace moengine::plugins {
namespace {

using FormatEntryFn = const FormatPluginVTable* (*)();
using TransformEntryFn = const TransformPluginVTable* (*)();

struct LoadedSharedLib {
    std::string key;
    platform::DynLib lib;
};

std::mutex& loaded_libs_mutex() {
    static std::mutex mu;
    return mu;
}

std::vector<LoadedSharedLib>& loaded_libs() {
    static auto* libs = new std::vector<LoadedSharedLib>();
    return *libs;
}

}  // namespace

bool load_runtime_plugin(const std::string& path, PluginRegistry& registry, std::string& err) {
    err.clear();
    platform::DynLib lib = platform::DynLib::open_path(path, err);
    if (!lib) return false;

    const auto format_entry = lib.sym<FormatEntryFn>(kFormatPluginEntrySymbol);
    const auto transform_entry = lib.sym<TransformEntryFn>(kTransformPluginEntrySymbol);
    if (format_entry == nullptr && transform_entry == nullptr) {
        err = "plugin '" + path + "' exports neither '" + kFormatPluginEntrySymbol + "' nor '" +
              kTransformPluginEntrySymbol + "'";
        return false;
    }

    const FormatPluginVTable* fmt_vt = nullptr;
    const TransformPluginVTable* xform_vt = nullptr;

    if (format_entry != nullptr) {
        fmt_vt = format_entry();
        if (!validate_format_plugin_vtable(fmt_vt, err)) return false;
    }
    if (transform_entry != nullptr) {
        xform_vt = transform_entry();
        if (!validate_transform_plugin_vtable(xform_vt, err)) return false;
    }

    bool registered_fmt = false;
    if (fmt_vt != nullptr) {
        if (!registry.register_plugin(fmt_vt, err)) return false;
        registered_fmt = true;
    }
    if (xform_vt != nullptr) {
        if (!registry.register_transform_plugin(xform_vt, err)) {
            if (registered_fmt) registry.unregister_plugin(fmt_vt->name);
            return false;
        }
    }

    std::lock_guard<std::mutex> lock(loaded_libs_mutex());
    std::string resolved = lib.path();
    if (resolved.empty()) resolved = path;
    loaded_libs().push_back(LoadedSharedLib{std::move(resolved), std::move(lib)});
    return true;
}

bool load_runtime_plugin(const std::string& path, std::string& err) {
    return load_runtime_plugin(path, PluginRegistry::instance(), err);
}

}  // namespace moengine::plugins
