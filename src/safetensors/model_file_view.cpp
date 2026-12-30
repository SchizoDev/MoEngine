// src/safetensors/model_file_view.cpp - the in-memory `gguf` section's virtual view for a direct checkpoint.
#include "moengine/safetensors/virtual_pack.hpp"

#include "moengine/artifact/gguf_reader.hpp"
#include "moengine/core/model_file.hpp"

#include <limits>
#include <memory>
#include <string>

namespace moengine::safetensors {
namespace {

MetaValue meta_value(const core::Json& j) {
    MetaValue v;
    switch (j.type) {
        case core::Json::Type::Bool: v.type = MetaType::BOOL; v.u = j.b ? 1 : 0; break;
        case core::Json::Type::Int:
            v.type = j.neg ? MetaType::I64 : MetaType::U64;
            v.u = j.neg ? (uint64_t(0) - j.u) : j.u;
            if (j.neg) v.f = -(double) j.u;
            break;
        case core::Json::Type::Float: v.type = MetaType::F64; v.f = j.f; break;
        case core::Json::Type::String: v.type = MetaType::STRING; v.s = j.s; break;
        case core::Json::Type::Array:
            v.type = MetaType::ARRAY;
            v.count = j.count;
            for (const core::Json& x : j.items) v.items.push_back(meta_value(x));
            v.elem = v.items.empty() ? MetaType::U32 : v.items[0].type;
            break;
        default: v.type = MetaType::U32; break;
    }
    return v;
}

}  // namespace

bool register_model_view(const core::ModelFile& file, std::string& err) {
    const core::Json* kv = file.meta().get("gguf_kv");
    const core::Json* tensors = file.meta().get("tensors");
    const core::ModelFile::Section* gg = file.find("gguf");
    if (kv == nullptr || !kv->is_object() || tensors == nullptr || !tensors->is_object()) {
        err = file.path() + ": meta has no gguf_kv / tensors";
        return false;
    }
    auto view = std::make_shared<VirtualModelView>();
    for (const auto& [k, v] : kv->members) view->meta.emplace(k, meta_value(v));
    auto is_nonneg_int = [](const core::Json* j) {
        return j != nullptr && j->type == core::Json::Type::Int && !j->neg;
    };
    for (const auto& [name, t] : tensors->members) {
        const core::Json* type_id = t.get("type_id");
        const core::Json* shape = t.get("shape");
        const core::Json* off = t.get("offset");
        if (gg == nullptr || !is_nonneg_int(type_id) || type_id->u64() > std::numeric_limits<uint32_t>::max() ||
            shape == nullptr || !shape->is_array() || !is_nonneg_int(off) ||
            shape->items.empty() || shape->items.size() > 4 || shape->count != shape->items.size()) {
            err = file.path() + ": meta.tensors['" + name + "'] is malformed (or there is no gguf section)";
            return false;
        }
        TensorInfo ti;
        ti.name = name;
        for (const core::Json& d : shape->items) {
            if (!is_nonneg_int(&d)) {
                err = file.path() + ": meta.tensors['" + name + "'] has a non-integer or negative dimension";
                return false;
            }
            ti.shape.push_back(d.u64());
        }
        ti.type = (uint32_t) type_id->u64();
        // a tensor may name another section (the Engram table); its offset is relative to that section
        const core::ModelFile::Section* sec = gg;
        if (const core::Json* sn = t.get("section"); sn != nullptr && sn->is_string()) {
            sec = file.find(sn->s);
            if (sec == nullptr) {
                err = file.path() + ": tensor " + name + " names a missing section " + sn->s;
                return false;
            }
        }
        if (off->u64() > sec->bytes) {
            err = file.path() + ": tensor " + name + " runs past the end of its section";
            return false;
        }
        if (const core::Json* nb = t.get("bytes")) {
            if (!is_nonneg_int(nb) || nb->u64() > sec->bytes - off->u64()) {
                err = file.path() + ": tensor " + name + " runs past the end of its section";
                return false;
            }
        }
        if (sec->data != nullptr) {
            // a section in host memory: the view serves these bytes itself, so the offsets are the section's own
            if (view->data == nullptr) view->data = sec->data;
            else if (view->data != sec->data) {
                err = file.path() + ": two in-memory sections hold tensors, a virtual GGUF serves one";
                return false;
            }
            ti.offset = off->u64();
        } else if (!sec->file.empty()) {
            err = file.path() + ": tensor " + name + " names the file-backed section " + sec->name +
                  ", which the GGUF view cannot serve";
            return false;
        } else {
            if (off->u64() > std::numeric_limits<uint64_t>::max() - sec->offset) {
                err = file.path() + ": tensor " + name + " offset overflows section base";
                return false;
            }
            ti.offset = sec->offset + off->u64();
        }
        view->tensors.push_back(std::move(ti));
    }
    register_model_file_view(file.path(), std::move(view));
    return true;
}

}  // namespace moengine::safetensors
