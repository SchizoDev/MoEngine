// src/artifact/steering_gguf.cpp - the llama.cpp control-vector GGUF steering profile loader.  It lives beside the
// GGUF reader and registers itself with the core profile loader, so moengine_slot_modifiers stays free of artifact.
#include "moengine/artifact/gguf_reader.hpp"
#include "moengine/core/slot_modifiers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace moengine::core {
namespace {

std::string num(long long v) { return std::to_string(v); }

bool finite(const std::vector<float>& v) {
    for (const float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

/// llama.cpp's control vector: `general.architecture == "controlvector"` and `direction.<l>` float32 tensors (1-based: the
/// direction of the model's layer l, layer 0 having none).
bool load_control_vector_gguf(const std::string& path, int32_t model_layers, int32_t model_hidden, const std::string& name,
                              uint32_t mode, SteeringVectorSet& out, std::string& err) {
    std::unique_ptr<GgufFile> file;
    try {
        file = std::make_unique<GgufFile>(path);
    } catch (const std::exception& e) {
        err = std::string(e.what());
        return false;
    }
    const MetaValue* arch = file->get("general.architecture");
    if (arch == nullptr || arch->s != "controlvector") {
        err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
        return false;
    }
    int32_t width = 0, deepest = 0;
    for (const TensorInfo& t : file->tensors()) {
        if (t.name.rfind("direction.", 0) != 0) continue;
        const char* digits = t.name.c_str() + 10;
        char* end = nullptr;
        const long l = std::strtol(digits, &end, 10);
        if (end == digits || *end != '\0' || l < 1) {
            err = path + ": '" + t.name + "' is not a layer direction";
            return false;
        }
        if (t.type != 0) {
            err = path + ": " + t.name + " must be float32, not ggml type " + num((long long) t.type);
            return false;
        }
        if (t.elements() == 0 || t.elements() > (uint64_t) INT32_MAX) {
            err = path + ": " + t.name + " has no width";
            return false;
        }
        if (width == 0) width = (int32_t) t.elements();
        if ((int32_t) t.elements() != width) {
            err = path + ": " + t.name + " is " + num((long long) t.elements()) + " wide, the other directions " + num(width);
            return false;
        }
        if (model_hidden > 0 && width != model_hidden) {
            err = path + ": the directions are " + num(width) + " wide, the model's hidden size is " + num(model_hidden);
            return false;
        }
        deepest = std::max<int32_t>(deepest, (int32_t) l);
    }
    if (width == 0) {
        err = path + ": no direction.<layer> tensors";
        return false;
    }
    if (model_layers > 0 && deepest >= model_layers) {
        err = path + ": direction." + num(deepest) + " is past the model's " + num(model_layers) + " layers";
        return false;
    }
    const int32_t layers = model_layers > 0 ? model_layers : deepest + 1;
    std::vector<float> vectors((size_t) layers * (size_t) width, 0.0f);   // layer 0 has no direction, as llama.cpp leaves it
    for (const TensorInfo& t : file->tensors()) {
        if (t.name.rfind("direction.", 0) != 0) continue;
        const int32_t l = (int32_t) std::strtol(t.name.c_str() + 10, nullptr, 10);
        if (l < 1 || l >= layers) continue;   // past the model: ignored, as llama.cpp does
        std::memcpy(vectors.data() + (size_t) l * (size_t) width, file->tensor_data(t), (size_t) width * sizeof(float));
    }
    if (!finite(vectors)) {
        err = path + ": a direction holds a non-finite value";
        return false;
    }
    out = SteeringVectorSet{};
    out.name = name;
    out.mode = mode;
    out.n_layers = layers;
    out.n_streams = 1;
    out.n_points = 1;
    out.hidden_size = width;
    out.vectors = std::move(vectors);
    return true;
}

struct SteeringGgufRegistrar {
    SteeringGgufRegistrar() noexcept {
        moengine::core::register_steering_profile_gguf_loader(&load_control_vector_gguf);
    }
};

[[maybe_unused]] const SteeringGgufRegistrar g_steering_gguf_registrar;

}  // namespace
}  // namespace moengine::core
