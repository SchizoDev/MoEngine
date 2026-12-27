// src/spec/dflash2_config.cpp - CPU-only parser and validator for Dflash2Config::from_meta.
#include "moengine/spec/dflash2_config.hpp"

#include "moengine/kernels/logprobs.hpp"

#include <climits>

namespace moengine::spec {
namespace {

int num(const core::Json& m, const char* k, bool& ok) {
    const core::Json* v = m.get(k);
    const bool whole = v != nullptr && v->type == core::Json::Type::Int && v->u <= (uint64_t) INT_MAX;
    if (!whole) { ok = false; return 0; }
    return v->neg ? -(int) v->u : (int) v->u;
}

}  // namespace

bool Dflash2Config::from_meta(const core::Json& meta, const Dflash2TargetGeom& geom, uint64_t section_bytes,
                              Dflash2Config& c, std::string& err, bool allow_last_target) {
    const core::Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) { err = "dflash2: metadata has no dflash2 object"; return false; }
    c = Dflash2Config{};
    bool ok = true;
    c.layers = num(*d, "layers", ok);
    c.block = num(*d, "block", ok);
    c.mask_id = num(*d, "mask_token_id", ok);
    c.window = num(*d, "window", ok);
    c.n_head = num(*d, "heads", ok);
    c.n_kv = num(*d, "kv_heads", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.ff = num(*d, "ff", ok);
    c.conv_group = num(*d, "conv_group", ok);
    c.rank = num(*d, "rank", ok);
    c.top_k = num(*d, "top_k", ok);
    if (d->get("conv_kernel") != nullptr) {
        c.conv_kernel = num(*d, "conv_kernel", ok);
    } else {
        c.conv_kernel = 2;
    }
    const core::Json* th = d->get("rope_theta");
    const core::Json* eps = d->get("eps");
    const core::Json* causal = d->get("causal");
    const core::Json* t = d->get("target_layers");
    if (!ok || th == nullptr || eps == nullptr || causal == nullptr || t == nullptr || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a setting";
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    c.causal = causal->b;
    c.targets.clear();
    if (t->count != t->items.size()) { err = "dflash2: more target layers than the engine reads"; return false; }
    for (const core::Json& x : t->items) {
        if (!dflash2_target_ok(x, geom.n_layers, allow_last_target)) {
            err = "dflash2: a target layer outside the model";
            return false;
        }
        c.targets.push_back((int) x.u);
    }
    if (c.block < 2 || c.block > 16 || c.layers < 1 || c.head_dim != 128 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.conv_kernel < 1 || c.conv_kernel > kDflash2MaxConvKernel || c.conv_group < 1 ||
        geom.n_embd % c.conv_group != 0 || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop || c.rank < 1 ||
        c.window < 1 || c.targets.empty()) {
        err = "dflash2: a drafter shape the engine does not run";
        return false;
    }

    // Per-layer sliding vs full attention (defaults to all sliding for legacy packs without layer_types).
    c.full_attention.assign((size_t) c.layers, false);
    if (const core::Json* lt = d->get("layer_types"); lt != nullptr && lt->type != core::Json::Type::Null) {
        if (!lt->is_array() || lt->count != (uint64_t) c.layers || lt->items.size() != lt->count) {
            err = "dflash2: layer_types count does not match layers";
            return false;
        }
        for (size_t i = 0; i < lt->items.size(); ++i) {
            const core::Json& x = lt->items[i];
            if (!x.is_string() || (x.s != "sliding_attention" && x.s != "full_attention")) {
                err = "dflash2: unsupported layer_types entry";
                return false;
            }
            c.full_attention[i] = (x.s == "full_attention");
        }
    }

    // Per-layer no-RoPE flags (defaults to all RoPE when absent).
    c.no_rope.assign((size_t) c.layers, false);
    if (const core::Json* nr = d->get("no_rope_layers"); nr != nullptr && nr->type != core::Json::Type::Null) {
        if (!nr->is_array() || nr->count != nr->items.size()) {
            err = "dflash2: invalid no_rope_layers";
            return false;
        }
        for (const core::Json& x : nr->items) {
            if (x.type != core::Json::Type::Int || x.neg || x.u >= (uint64_t) c.layers) {
                err = "dflash2: no_rope_layers entry out of range";
                return false;
            }
            c.no_rope[(size_t) x.u] = true;
        }
    }

    if (const core::Json* tm = d->get("tap_mode"); tm != nullptr && tm->is_string()) {
        c.tap_mode = tm->s;
    }

    if (!dflash2_shapes_bounded(geom.n_embd, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group,
                                (int64_t) c.targets.size(), c.rank, c.window, c.conv_kernel)) {
        err = "dflash2: a drafter shape past the engine's limits";
        return false;
    }
    if (!dflash2_shapes_fit(geom.n_embd, c.layers, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group,
                            (int64_t) c.targets.size(), section_bytes, c.conv_kernel)) {
        err = "dflash2: the drafter's shapes do not fit its section";
        return false;
    }
    return true;
}

}  // namespace moengine::spec
