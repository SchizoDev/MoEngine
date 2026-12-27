// include/moengine/plugins/loader.hpp - explicit-path runtime shared-library plugin loader (--plugin PATH).
#pragma once

#include "moengine/plugins/registry.hpp"

#include <string>

namespace moengine::plugins {

/// Exported C symbol names resolved inside runtime `.so` plugins.
/// A runtime plugin shared library must export at least one of these two functions.
inline constexpr const char* kFormatPluginEntrySymbol = "moengine_format_plugin_entry";
inline constexpr const char* kTransformPluginEntrySymbol = "moengine_transform_plugin_entry";

/// Loads a shared-library plugin from an explicit filesystem path (must contain `/`, no `LD_LIBRARY_PATH` fallback
/// or directory scanning), validates its ABI version and mandatory hooks, registers it into `registry`, and pins the
/// loaded `DynLib` handle for the process lifetime.
bool load_runtime_plugin(const std::string& path, PluginRegistry& registry, std::string& err);

/// Convenience overload registering into `PluginRegistry::instance()`.
bool load_runtime_plugin(const std::string& path, std::string& err);

}  // namespace moengine::plugins
