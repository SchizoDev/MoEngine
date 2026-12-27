// include/moengine/plugins/registry.hpp - format plugin registry and vtable validation.
//
// The registry holds the built-in format plugins a binary links.  Every vtable is validated against the public ABI
// before it can be found, probed or listed.
#pragma once

#include "moengine/plugins/format_plugin.hpp"
#include "moengine/plugins/transform_plugin.hpp"

#include <cstddef>
#include <mutex>
#include <string>
#include <vector>

namespace moengine::plugins {

/// Checks a vtable against the ABI: non-null, non-empty name, exact ABI version and every mandatory hook.
bool validate_format_plugin_vtable(const FormatPluginVTable* vtable, std::string& err);

/// Checks a TransformPluginVTable against the ABI: non-null, non-empty name/effect, exact ABI version,
/// non-zero kind_flags, and all mandatory lifecycle + kind-specific hooks.
bool validate_transform_plugin_vtable(const TransformPluginVTable* vtable, std::string& err);

/// Registers every format plugin compiled into this binary (enabled at build time) into PluginRegistry::instance().
/// Idempotent: a second call does nothing.
void register_builtin_plugins();

class PluginRegistry {
public:
    PluginRegistry() = default;
    PluginRegistry(const PluginRegistry&) = delete;
    PluginRegistry& operator=(const PluginRegistry&) = delete;

    /// Registers a vtable. False (with err) for a null vtable, empty name, ABI mismatch, missing mandatory hook or a
    /// duplicate name. The vtable must stay valid until it is unregistered.
    bool register_plugin(const FormatPluginVTable* vtable);
    bool register_plugin(const FormatPluginVTable* vtable, std::string& err);
    /// Removes a plugin by name. False when no plugin has that name.
    bool unregister_plugin(const char* name);
    bool unregister_plugin(const std::string& name);
    /// A registered plugin by name, or null.
    const FormatPluginVTable* find(const char* name) const;
    const FormatPluginVTable* find(const std::string& name) const;
    /// The first registered plugin whose probe(path) accepts the path, or null.
    const FormatPluginVTable* probe(const char* path) const;
    const FormatPluginVTable* probe(const std::string& path) const;
    /// Every registered vtable, in registration order.
    std::vector<const FormatPluginVTable*> all() const;
    size_t size() const;
    bool empty() const;
    void clear();

    /// Registers an opt-in lossy transform plugin vtable.
    bool register_transform_plugin(const TransformPluginVTable* vtable);
    bool register_transform_plugin(const TransformPluginVTable* vtable, std::string& err);
    bool unregister_transform_plugin(const char* name);
    bool unregister_transform_plugin(const std::string& name);
    const TransformPluginVTable* find_transform(const char* name) const;
    const TransformPluginVTable* find_transform(const std::string& name) const;
    std::vector<const TransformPluginVTable*> all_transforms() const;

    /// Process-wide registry used by the engine's plugin discovery. The first call registers the builtin plugins.
    static PluginRegistry& instance();

private:
    mutable std::mutex mu_;
    std::vector<const FormatPluginVTable*> plugins_;
    std::vector<const TransformPluginVTable*> transforms_;
};

}  // namespace moengine::plugins
