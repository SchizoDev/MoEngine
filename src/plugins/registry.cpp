// src/plugins/registry.cpp - format plugin vtable validation and registry.
#include "moengine/plugins/registry.hpp"

#include <string>
#include <utility>
#include <vector>

namespace moengine::plugins {

// The process-wide registry storage, shared with builtin_plugins.cpp so register_builtin_plugins() never re-enters
// PluginRegistry::instance().
PluginRegistry& builtin_plugin_registry() {
    static PluginRegistry registry;
    return registry;
}

namespace {

bool same_name(const char* a, const char* b) {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        if (*a != *b) return false;
        ++a;
        ++b;
    }
    return *a == *b;
}

}  // namespace

bool validate_format_plugin_vtable(const FormatPluginVTable* vtable, std::string& err) {
    if (vtable == nullptr) {
        err = "format plugin: null vtable";
        return false;
    }
    if (vtable->name == nullptr || vtable->name[0] == '\0') {
        err = "format plugin: empty name";
        return false;
    }
    if (vtable->abi_version != MOENGINE_FORMAT_PLUGIN_ABI_VERSION) {
        err = "format plugin '" + std::string(vtable->name) + "': ABI version " +
              std::to_string(vtable->abi_version) + " does not match " +
              std::to_string(MOENGINE_FORMAT_PLUGIN_ABI_VERSION);
        return false;
    }
    struct Hook {
        const char* name;
        bool present;
    };
    const Hook mandatory[] = {
        {"probe", vtable->probe != nullptr},
        {"open", vtable->open != nullptr},
        {"close", vtable->close != nullptr},
        {"workspace_bytes", vtable->workspace_bytes != nullptr},
        {"warmup", vtable->warmup != nullptr},
        {"state_epoch", vtable->state_epoch != nullptr},
        {"describe_tensor", vtable->describe_tensor != nullptr},
        {"read_tensor", vtable->read_tensor != nullptr},
    };
    for (const Hook& hook : mandatory) {
        if (!hook.present) {
            err = "format plugin '" + std::string(vtable->name) + "': missing mandatory hook " + hook.name;
            return false;
        }
    }
    return true;
}

bool validate_transform_plugin_vtable(const TransformPluginVTable* vtable, std::string& err) {
    if (vtable == nullptr) {
        err = "transform plugin: null vtable";
        return false;
    }
    if (vtable->name == nullptr || vtable->name[0] == '\0') {
        err = "transform plugin: empty name";
        return false;
    }
    if (vtable->effect_summary == nullptr || vtable->effect_summary[0] == '\0') {
        err = "transform plugin '" + std::string(vtable->name) + "': missing effect_summary";
        return false;
    }
    if (vtable->abi_version != MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION) {
        err = "transform plugin '" + std::string(vtable->name) + "': ABI version " +
              std::to_string(vtable->abi_version) + " does not match " +
              std::to_string(MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION);
        return false;
    }
    if (vtable->kind_flags == TRANSFORM_KIND_NONE) {
        err = "transform plugin '" + std::string(vtable->name) + "': kind_flags must enable at least one transform kind";
        return false;
    }
    if (vtable->tier < TRANSFORM_TIER_BIT_EXACT_REPACK || vtable->tier > TRANSFORM_TIER_LOSSY_APPROXIMATE) {
        err = "transform plugin '" + std::string(vtable->name) + "': tier must be 1 (Bit-exact repack), 2 (Speculative-only), or 3 (Lossy / approximate)";
        return false;
    }
    struct Hook {
        const char* name;
        bool present;
    };
    const Hook mandatory[] = {
        {"create", vtable->create != nullptr},
        {"destroy", vtable->destroy != nullptr},
        {"workspace_bytes", vtable->workspace_bytes != nullptr},
        {"warmup", vtable->warmup != nullptr},
        {"state_epoch", vtable->state_epoch != nullptr},
    };
    for (const Hook& hook : mandatory) {
        if (!hook.present) {
            err = "transform plugin '" + std::string(vtable->name) + "': missing mandatory hook " + hook.name;
            return false;
        }
    }
    if ((vtable->kind_flags & TRANSFORM_KIND_KV_CACHE) != 0u) {
        const Hook kv_hooks[] = {
            {"kv_row_bytes", vtable->kv_row_bytes != nullptr},
            {"kv_pack", vtable->kv_pack != nullptr},
            {"kv_unpack", vtable->kv_unpack != nullptr},
        };
        for (const Hook& hook : kv_hooks) {
            if (!hook.present) {
                err = "transform plugin '" + std::string(vtable->name) + "': KV kind missing hook " + hook.name;
                return false;
            }
        }
    }
    if ((vtable->kind_flags & TRANSFORM_KIND_LOGITS) != 0u && vtable->transform_logits == nullptr) {
        err = "transform plugin '" + std::string(vtable->name) + "': logits kind missing hook transform_logits";
        return false;
    }
    if ((vtable->kind_flags & TRANSFORM_KIND_LINEAR_OVERRIDE) != 0u) {
        if (vtable->supports_linear == nullptr || vtable->linear_override == nullptr) {
            err = "transform plugin '" + std::string(vtable->name) + "': linear override kind missing supports_linear or linear_override";
            return false;
        }
    }
    if ((vtable->kind_flags & TRANSFORM_KIND_MOE_ROUTE) != 0u) {
        if (vtable->moe_route_score_bias == nullptr && vtable->moe_route_post_topk == nullptr) {
            err = "transform plugin '" + std::string(vtable->name) + "': MoE route kind requires moe_route_score_bias or moe_route_post_topk";
            return false;
        }
    }
    if ((vtable->kind_flags & TRANSFORM_KIND_SPEC_VERIFY) != 0u && vtable->spec_verify_accept_host == nullptr) {
        err = "transform plugin '" + std::string(vtable->name) + "': spec verify kind missing hook spec_verify_accept_host";
        return false;
    }
    if ((vtable->kind_flags & TRANSFORM_KIND_WEIGHT_REPACK) != 0u) {
        if (vtable->supports_weight_repack == nullptr || vtable->repack_weight_chunk == nullptr) {
            err = "transform plugin '" + std::string(vtable->name) +
                  "': weight repack kind missing supports_weight_repack or repack_weight_chunk";
            return false;
        }
    }
    return true;
}

bool PluginRegistry::register_plugin(const FormatPluginVTable* vtable) {
    std::string err;
    return register_plugin(vtable, err);
}

bool PluginRegistry::register_plugin(const FormatPluginVTable* vtable, std::string& err) {
    err.clear();
    if (!validate_format_plugin_vtable(vtable, err)) return false;
    std::lock_guard<std::mutex> lock(mu_);
    for (const FormatPluginVTable* existing : plugins_) {
        if (same_name(existing->name, vtable->name)) {
            err = "format plugin '" + std::string(vtable->name) + "': already registered";
            return false;
        }
    }
    plugins_.push_back(vtable);
    return true;
}

bool PluginRegistry::unregister_plugin(const char* name) {
    if (name == nullptr) return false;
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = plugins_.begin(); it != plugins_.end(); ++it) {
        if (same_name((*it)->name, name)) {
            plugins_.erase(it);
            return true;
        }
    }
    return false;
}

bool PluginRegistry::unregister_plugin(const std::string& name) {
    return unregister_plugin(name.c_str());
}

const FormatPluginVTable* PluginRegistry::find(const char* name) const {
    if (name == nullptr) return nullptr;
    std::lock_guard<std::mutex> lock(mu_);
    for (const FormatPluginVTable* vtable : plugins_) {
        if (same_name(vtable->name, name)) return vtable;
    }
    return nullptr;
}

const FormatPluginVTable* PluginRegistry::find(const std::string& name) const {
    return find(name.c_str());
}

const FormatPluginVTable* PluginRegistry::probe(const char* path) const {
    if (path == nullptr) return nullptr;
    std::vector<const FormatPluginVTable*> snapshot;
    {
        std::lock_guard<std::mutex> lock(mu_);
        snapshot = plugins_;
    }
    for (const FormatPluginVTable* vtable : snapshot) {
        if (vtable->probe != nullptr && vtable->probe(path) != 0) return vtable;
    }
    return nullptr;
}

const FormatPluginVTable* PluginRegistry::probe(const std::string& path) const {
    return probe(path.c_str());
}

std::vector<const FormatPluginVTable*> PluginRegistry::all() const {
    std::lock_guard<std::mutex> lock(mu_);
    return plugins_;
}

size_t PluginRegistry::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return plugins_.size();
}

bool PluginRegistry::empty() const {
    std::lock_guard<std::mutex> lock(mu_);
    return plugins_.empty();
}

void PluginRegistry::clear() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        plugins_.clear();
        transforms_.clear();
    }
    if (this == &builtin_plugin_registry()) {
        register_builtin_plugins();
    }
}

bool PluginRegistry::register_transform_plugin(const TransformPluginVTable* vtable) {
    std::string err;
    return register_transform_plugin(vtable, err);
}

bool PluginRegistry::register_transform_plugin(const TransformPluginVTable* vtable, std::string& err) {
    err.clear();
    if (!validate_transform_plugin_vtable(vtable, err)) return false;
    std::lock_guard<std::mutex> lock(mu_);
    for (const TransformPluginVTable* existing : transforms_) {
        if (same_name(existing->name, vtable->name)) {
            err = "transform plugin '" + std::string(vtable->name) + "': already registered";
            return false;
        }
    }
    transforms_.push_back(vtable);
    return true;
}

bool PluginRegistry::unregister_transform_plugin(const char* name) {
    if (name == nullptr) return false;
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = transforms_.begin(); it != transforms_.end(); ++it) {
        if (same_name((*it)->name, name)) {
            transforms_.erase(it);
            return true;
        }
    }
    return false;
}

bool PluginRegistry::unregister_transform_plugin(const std::string& name) {
    return unregister_transform_plugin(name.c_str());
}

const TransformPluginVTable* PluginRegistry::find_transform(const char* name) const {
    if (name == nullptr) return nullptr;
    std::lock_guard<std::mutex> lock(mu_);
    for (const TransformPluginVTable* vtable : transforms_) {
        if (same_name(vtable->name, name)) return vtable;
    }
    return nullptr;
}

const TransformPluginVTable* PluginRegistry::find_transform(const std::string& name) const {
    return find_transform(name.c_str());
}

std::vector<const TransformPluginVTable*> PluginRegistry::all_transforms() const {
    std::lock_guard<std::mutex> lock(mu_);
    return transforms_;
}

PluginRegistry& PluginRegistry::instance() {
    static std::once_flag once;
    std::call_once(once, [] { register_builtin_plugins(); });
    return builtin_plugin_registry();
}

}  // namespace moengine::plugins
