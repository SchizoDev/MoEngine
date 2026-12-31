// src/plugins/builtin_plugins.cpp - registers the format plugins enabled at build time.
//
// Plugin factories are plain C entry points declared from the CMake-generated `builtin_plugins.inc`
// (`cmake/plugins.cmake`): this file never includes anything from plugins/ and needs zero edits when adding a new
// plugin under plugins/<name>/. Standalone builds without `builtin_plugins.inc` register zero plugins cleanly.
#include "moengine/plugins/registry.hpp"

#include <mutex>
#include <string>

namespace moengine::plugins {

// Defined in registry.cpp: the process-wide registry storage, used here without re-entering instance().
PluginRegistry& builtin_plugin_registry();

}  // namespace moengine::plugins

#if defined(__has_include)
#if __has_include("builtin_plugins.inc")
#define MOENGINE_HAVE_BUILTIN_PLUGINS_INC 1
#endif
#endif

#if defined(MOENGINE_HAVE_BUILTIN_PLUGINS_INC)
#define MOENGINE_BUILT_PLUGIN(name) extern "C" const FormatPluginVTable* moengine_format_plugin_##name(void);
#define MOENGINE_BUILT_TRANSFORM_PLUGIN(name) extern "C" const TransformPluginVTable* moengine_transform_plugin_##name(void);
#include "builtin_plugins.inc"
#undef MOENGINE_BUILT_TRANSFORM_PLUGIN
#undef MOENGINE_BUILT_PLUGIN
#endif

namespace moengine::plugins {

void register_builtin_plugins() {
    PluginRegistry& registry = builtin_plugin_registry();
    (void) registry;
#if defined(MOENGINE_HAVE_BUILTIN_PLUGINS_INC)
#define MOENGINE_BUILT_PLUGIN(plugin_id)                                                                    \
    if (const FormatPluginVTable* vtable = moengine_format_plugin_##plugin_id(); vtable != nullptr) {       \
        std::string err;                                                                                    \
        if (!registry.find(vtable->name)) registry.register_plugin(vtable, err);                            \
    }
#define MOENGINE_BUILT_TRANSFORM_PLUGIN(plugin_id)                                                          \
    if (const TransformPluginVTable* vtable = moengine_transform_plugin_##plugin_id(); vtable != nullptr) { \
        std::string err;                                                                                    \
        if (!registry.find_transform(vtable->name)) registry.register_transform_plugin(vtable, err);        \
    }
#include "builtin_plugins.inc"
#undef MOENGINE_BUILT_TRANSFORM_PLUGIN
#undef MOENGINE_BUILT_PLUGIN
#endif
}

}  // namespace moengine::plugins
