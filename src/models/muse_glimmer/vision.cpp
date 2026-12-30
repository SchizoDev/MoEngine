// src/models/muse_glimmer/vision.cpp - Muse Glimmer dynamic vision encoder (issue #43).
#include "models/muse_glimmer/vision.hpp"

#include "models/muse_glimmer/kernels/vision_kernels.hpp"
#include "models/muse_glimmer/vision_math.hpp"

#include "moengine/core/on_device.hpp"
#include "moengine/platform/memory.hpp"
#include "moengine/safetensors/reader.hpp"
#include "moengine/vision/preprocess.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace moengine::models::muse_glimmer {
namespace {

namespace st = moengine::safetensors;

inline uint64_t align256(uint64_t v) { return (v + 255ull) & ~255ull; }

struct TensorPlan {
    std::string shard;
    uint64_t file_offset = 0;
    uint64_t bytes = 0;
    uint64_t host_off = 0;
};

struct Planner {
    const st::ShardIndex* idx = nullptr;
    uint64_t off = 0;
    std::vector<TensorPlan> refs;

    void align() { off = align256(off); }

    bool add(const std::string& name, st::Dtype dtype, std::initializer_list<int64_t> shape, uint64_t& at,
             std::string& err) {
        std::string shard;
        const st::TensorEntry* t = idx->find(name, &shard);
        if (t == nullptr) {
            err = "muse vision: missing tensor " + name;
            return false;
        }
        if (t->dtype != dtype) {
            err = "muse vision: " + name + ": expected " + st::dtype_name(dtype) + ", got " + st::dtype_name(t->dtype);
            return false;
        }
        if (t->shape.size() != shape.size()) {
            err = "muse vision: " + name + ": unexpected shape rank";
            return false;
        }
        size_t i = 0;
        for (int64_t d : shape)
            if (t->shape[i++] != d) {
                err = "muse vision: " + name + ": unexpected shape";
                return false;
            }
        uint64_t elems = 1;
        for (int64_t d : shape) elems *= (uint64_t) d;
        if (t->nbytes() != elems * st::dtype_element_bytes(dtype)) {
            err = "muse vision: " + name + ": byte size disagrees with shape";
            return false;
        }
        align();
        at = off;
        refs.push_back({shard, t->file_offset, t->nbytes(), at});
        off = at + t->nbytes();
        return true;
    }

    bool add_f32_scalar(const std::string& name, uint64_t& at, std::string& err) {
        std::string shard;
        const st::TensorEntry* t = idx->find(name, &shard);
        if (t == nullptr) {
            err = "muse vision: missing tensor " + name;
            return false;
        }
        if (t->dtype != st::Dtype::F32 || t->nbytes() != 4 ||
            !(t->shape.empty() || (t->shape.size() == 1 && t->shape[0] == 1))) {
            err = "muse vision: " + name + ": expected an F32 scalar";
            return false;
        }
        align();
        at = off;
        refs.push_back({shard, t->file_offset, 4, at});
        off = at + 4;
        return true;
    }
};

struct LayerOffsets {
    uint64_t n1w = 0, n1b = 0, n2w = 0, n2b = 0;
    uint64_t qw = 0, qs = 0, qb = 0;
    uint64_t kw = 0, ks = 0, kb = 0;
    uint64_t vw = 0, vs = 0, vb = 0;
    uint64_t ow = 0, os = 0, ob = 0;
    uint64_t f1w = 0, f1s = 0, f1g = 0, f1b = 0;
    uint64_t f2w = 0, f2s = 0, f2b = 0;
};

bool plan_layer(Planner& pl, int layer, int H, int F, LayerOffsets& o, std::string& err) {
    const std::string p = "model.vision_tower.layers." + std::to_string(layer) + ".";
    auto mx = [&](const std::string& suffix, uint64_t& at) {
        return pl.add(p + suffix, st::Dtype::F8_E4M3, {H, H}, at, err);
    };
    auto mx_scale = [&](const std::string& suffix, uint64_t& at) {
        return pl.add(p + suffix, st::Dtype::U8, {H, H / 32}, at, err);
    };
    auto bias = [&](const std::string& suffix, uint64_t& at) {
        return pl.add(p + suffix, st::Dtype::BF16, {H}, at, err);
    };
    if (!pl.add(p + "norm1.weight", st::Dtype::BF16, {H}, o.n1w, err) ||
        !pl.add(p + "norm1.bias", st::Dtype::BF16, {H}, o.n1b, err) ||
        !pl.add(p + "norm2.weight", st::Dtype::BF16, {H}, o.n2w, err) ||
        !pl.add(p + "norm2.bias", st::Dtype::BF16, {H}, o.n2b, err))
        return false;
    if (!mx("attn.q_proj.weight", o.qw) || !mx_scale("attn.q_proj.weight_scale_inv", o.qs) ||
        !bias("attn.q_proj.bias", o.qb) || !mx("attn.k_proj.weight", o.kw) ||
        !mx_scale("attn.k_proj.weight_scale_inv", o.ks) || !bias("attn.k_proj.bias", o.kb) ||
        !mx("attn.v_proj.weight", o.vw) || !mx_scale("attn.v_proj.weight_scale_inv", o.vs) ||
        !bias("attn.v_proj.bias", o.vb) || !mx("attn.proj.weight", o.ow) ||
        !mx_scale("attn.proj.weight_scale_inv", o.os) || !bias("attn.proj.bias", o.ob))
        return false;
    if (!pl.add(p + "mlp.fc1.weight", st::Dtype::U8, {F, H / 2}, o.f1w, err) ||
        !pl.add(p + "mlp.fc1.weight_scale", st::Dtype::F8_E4M3, {F, H / 16}, o.f1s, err) ||
        !pl.add_f32_scalar(p + "mlp.fc1.weight_scale_2", o.f1g, err) ||
        !pl.add(p + "mlp.fc1.bias", st::Dtype::BF16, {F}, o.f1b, err) ||
        !pl.add(p + "mlp.fc2.weight", st::Dtype::F8_E4M3, {H, F}, o.f2w, err) ||
        !pl.add(p + "mlp.fc2.weight_scale_inv", st::Dtype::U8, {H, F / 32}, o.f2s, err) ||
        !pl.add(p + "mlp.fc2.bias", st::Dtype::BF16, {H}, o.f2b, err))
        return false;
    return true;
}

}  // namespace

struct VisionEncoder::Impl {
    std::mutex mu;
    VisionConfig cfg;
    bool pinned = false;
    int device = -1;
    uint8_t* host = nullptr;
    uint64_t host_bytes = 0;
    void* map_base = nullptr;
    uint64_t map_bytes = 0;
    bool resident = false;
    std::chrono::steady_clock::time_point last_use{};
    std::vector<TensorPlan> refs;

    uint64_t g_patch = 0, g_pos = 0, g_lnp_w = 0, g_lnp_b = 0, g_lnq_w = 0, g_lnq_b = 0;
    uint64_t g_ad1 = 0, g_ad2 = 0, g_proj = 0;
    uint64_t layer_base = 0, layer_stride = 0;
    LayerOffsets lo;

    ~Impl() {
        if (host != nullptr) {
            if (pinned) {
                if (device >= 0) (void) cudaSetDevice(device);
                cudaFreeHost(host);
            } else {
                moengine::platform::free_region(map_base, map_bytes);
            }
        }
    }

    bool read_refs(std::string& err) {
        for (const TensorPlan& r : refs)
            if (!st::stream_range_dontneed(r.shard, r.file_offset, r.bytes, host + r.host_off, err)) return false;
        return true;
    }

    bool read_all(std::string& err) {
        if (!read_refs(err)) return false;
        resident = true;
        return true;
    }
};

namespace {

// Compact temporary device workspace. The five [N, hidden] BF16 buffers are phase-reused:
//   q: patch-embedding input -> q projection -> attention context -> pixel-shuffled adapter input
//   buf: patch-embedding output -> normed acts / projection output / MLP chunk products
//   k, v: k/v projections -> k/v reused as [n_merged, projector_hidden] adapter intermediates
struct Workspace {
    uint8_t* base = nullptr;
    uint64_t bytes = 0;
    uint8_t* weight_buf = nullptr;
    uint8_t* raw_layer = nullptr;
    uint16_t* dequant_a = nullptr;
    uint16_t* dequant_b = nullptr;
    uint16_t* x = nullptr;
    uint16_t* q = nullptr;
    uint16_t* k = nullptr;
    uint16_t* v = nullptr;
    uint16_t* buf = nullptr;
    uint16_t* act = nullptr;
    int* pos_idx = nullptr;
    float* pos_w = nullptr;
    int* rope_pos = nullptr;
    int* reverse = nullptr;
    float* ad_out = nullptr;
    uint8_t* attn_scratch = nullptr;
};

struct Carver {
    uint8_t* base = nullptr;
    uint64_t off = 0;
    uint8_t* take(uint64_t n) {
        const uint64_t at = align256(off);
        off = at + n;
        return base ? base + at : nullptr;
    }
    template <class T>
    T* take_n(uint64_t count) {
        return reinterpret_cast<T*>(take(count * sizeof(T)));
    }
};

Workspace carve_workspace(Workspace* w, uint8_t* base, const VisionConfig& c, int N, int chunk,
                          int adchunk, uint64_t layer_bytes, uint64_t weight_buf_bytes, uint64_t attn_bytes,
                          uint64_t deq_elems) {
    Workspace out{};
    Carver cv{base, 0};
    out.base = base;
    out.weight_buf = cv.take(weight_buf_bytes);
    out.raw_layer = cv.take(layer_bytes);
    out.dequant_a = cv.take_n<uint16_t>(deq_elems);
    out.dequant_b = cv.take_n<uint16_t>(deq_elems);
    out.x = cv.take_n<uint16_t>((uint64_t) N * c.hidden);
    out.q = cv.take_n<uint16_t>((uint64_t) N * c.hidden);
    out.k = cv.take_n<uint16_t>((uint64_t) N * c.hidden);
    out.v = cv.take_n<uint16_t>((uint64_t) N * c.hidden);
    out.buf = cv.take_n<uint16_t>((uint64_t) N * c.hidden);
    out.act = cv.take_n<uint16_t>((uint64_t) chunk * c.intermediate);
    out.pos_idx = cv.take_n<int>((uint64_t) N * 4);
    out.pos_w = cv.take_n<float>((uint64_t) N * 4);
    out.rope_pos = cv.take_n<int>((uint64_t) N * 2);
    out.reverse = cv.take_n<int>((uint64_t) N);
    out.ad_out = cv.take_n<float>((uint64_t) adchunk * c.text_hidden);
    out.attn_scratch = cv.take(attn_bytes);
    out.bytes = cv.off;
    if (w) *w = out;
    return out;
}

struct Cleanup {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    void* base = nullptr;
    ~Cleanup() {
        if (stream) cudaStreamSynchronize(stream);
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
        if (base) cudaFree(base);
        (void) cudaGetLastError();
    }
};

}  // namespace

bool VisionConfig::validate(std::string& err) const {
    if (hidden <= 0 || intermediate <= 0 || layers <= 0 || heads <= 0 || patch <= 0 || temporal <= 0 || merge <= 0 ||
        pos_height <= 0 || pos_width <= 0 || out_hidden <= 0 || projector_hidden <= 0 || text_hidden <= 0) {
        err = "muse vision: invalid geometry in vision_config";
        return false;
    }
    if (hidden % heads != 0) {
        err = "muse vision: hidden_size is not divisible by num_attention_heads";
        return false;
    }
    const int hd = hidden / heads;
    if (head_dim != hd) {
        err = "muse vision: head_dim does not match hidden_size / num_attention_heads";
        return false;
    }
    if (head_dim <= 0 || head_dim % 4 != 0 || head_dim > 256) {
        err = "muse vision: axial RoPE needs head_dim divisible by 4 and at most 256";
        return false;
    }
    if (hidden % 32 != 0 || intermediate % 32 != 0) {
        err = "muse vision: hidden/intermediate widths are not quantisation aligned";
        return false;
    }
    if (pos_height != pos_width) {
        err = "muse vision: only a square position embedding table is supported";
        return false;
    }
    if (out_hidden != hidden * merge * merge) {
        err = "muse vision: out_hidden_size does not match hidden_size * merge_size^2";
        return false;
    }
    if (projector_hidden > out_hidden) {
        err = "muse vision: projector_hidden_size exceeds the adapter input width";
        return false;
    }
    if (projector_act != "gelu") {
        err = "muse vision: unsupported projector_hidden_act '" + projector_act + "'";
        return false;
    }
    if (norm_eps <= 0.0 || rope_theta <= 0.0) {
        err = "muse vision: invalid norm epsilon or rope theta";
        return false;
    }
    if ((int) window_layer.size() != layers) {
        err = "muse vision: layer_types does not cover the vision layers";
        return false;
    }
    return true;
}

VisionEncoder::VisionEncoder() = default;
VisionEncoder::~VisionEncoder() = default;

const VisionConfig& VisionEncoder::config() const { return impl_->cfg; }
uint64_t VisionEncoder::weights_bytes() const { return impl_ ? impl_->host_bytes : 0; }
bool VisionEncoder::host_resident() const {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->host != nullptr && impl_->resident;
}

bool VisionEncoder::stage(const st::ShardIndex& index, const VisionConfig& cfg, bool pinned, std::string& err) {
    if (!cfg.validate(err)) return false;
    auto m = std::make_unique<Impl>();
    m->cfg = cfg;
    m->pinned = pinned;
    (void) cudaGetDevice(&m->device);
    Planner pl{&index, 0, {}};
    const int H = cfg.hidden, F = cfg.intermediate, PH = cfg.projector_hidden, E = cfg.text_hidden,
              outH = cfg.out_hidden;
    const int pp = cfg.temporal * 3 * cfg.patch * cfg.patch;
    if (!pl.add("model.vision_tower.patch_embedder.patch_embedding.weight", st::Dtype::BF16, {H, pp}, m->g_patch, err) ||
        !pl.add("model.vision_tower.patch_embedder.position_embedding_table.weight", st::Dtype::BF16,
                {cfg.pos_height * cfg.pos_width, H}, m->g_pos, err) ||
        !pl.add("model.vision_tower.ln_pre.weight", st::Dtype::BF16, {H}, m->g_lnp_w, err) ||
        !pl.add("model.vision_tower.ln_pre.bias", st::Dtype::BF16, {H}, m->g_lnp_b, err) ||
        !pl.add("model.vision_tower.ln_post.weight", st::Dtype::BF16, {H}, m->g_lnq_w, err) ||
        !pl.add("model.vision_tower.ln_post.bias", st::Dtype::BF16, {H}, m->g_lnq_b, err) ||
        !pl.add("model.vision_adapter.fc1.weight", st::Dtype::BF16, {PH, outH}, m->g_ad1, err) ||
        !pl.add("model.vision_adapter.fc2.weight", st::Dtype::BF16, {PH, PH}, m->g_ad2, err) ||
        !pl.add("model.vision_projection.weight", st::Dtype::BF16, {E, PH}, m->g_proj, err))
        return false;
    pl.align();
    const uint64_t base0 = pl.off;
    m->layer_base = base0;
    LayerOffsets lo0{};
    if (!plan_layer(pl, 0, H, F, lo0, err)) return false;
    pl.align();
    const uint64_t layer_stride = pl.off - base0;
    for (int i = 1; i < cfg.layers; ++i) {
        pl.align();
        const uint64_t b = pl.off;
        LayerOffsets li{};
        if (!plan_layer(pl, i, H, F, li, err)) return false;
        pl.align();
        const uint64_t d = b - base0;
        if (pl.off - b != layer_stride || li.n1w != lo0.n1w + d || li.qw != lo0.qw + d || li.f2b != lo0.f2b + d) {
            err = "muse vision: inconsistent per-layer tensor layout";
            return false;
        }
    }
    m->layer_stride = layer_stride;
    auto rel = [&](uint64_t v) { return v - base0; };
    m->lo = LayerOffsets{};
    m->lo.n1w = rel(lo0.n1w);
    m->lo.n1b = rel(lo0.n1b);
    m->lo.n2w = rel(lo0.n2w);
    m->lo.n2b = rel(lo0.n2b);
    m->lo.qw = rel(lo0.qw);
    m->lo.qs = rel(lo0.qs);
    m->lo.qb = rel(lo0.qb);
    m->lo.kw = rel(lo0.kw);
    m->lo.ks = rel(lo0.ks);
    m->lo.kb = rel(lo0.kb);
    m->lo.vw = rel(lo0.vw);
    m->lo.vs = rel(lo0.vs);
    m->lo.vb = rel(lo0.vb);
    m->lo.ow = rel(lo0.ow);
    m->lo.os = rel(lo0.os);
    m->lo.ob = rel(lo0.ob);
    m->lo.f1w = rel(lo0.f1w);
    m->lo.f1s = rel(lo0.f1s);
    m->lo.f1g = rel(lo0.f1g);
    m->lo.f1b = rel(lo0.f1b);
    m->lo.f2w = rel(lo0.f2w);
    m->lo.f2s = rel(lo0.f2s);
    m->lo.f2b = rel(lo0.f2b);
    pl.align();
    m->host_bytes = pl.off;
    m->refs = std::move(pl.refs);

    if (pinned) {
        void* p = nullptr;
        const cudaError_t e = cudaHostAlloc(&p, m->host_bytes, cudaHostAllocPortable);
        if (e != cudaSuccess) {
            err = std::string("muse vision: cannot pin host weights: ") + cudaGetErrorString(e);
            return false;
        }
        m->host = (uint8_t*) p;
    } else {
        moengine::platform::RegionBacking backing = moengine::platform::RegionBacking::NormalPages;
        std::string note;
        void* p = moengine::platform::alloc_region(m->host_bytes, backing, note, "", 0, m->map_base, m->map_bytes);
        if (p == nullptr) {
            err = "muse vision: cannot allocate host weight region" + (note.empty() ? std::string() : ": " + note);
            return false;
        }
        m->host = (uint8_t*) p;
    }
    if (!m->read_all(err)) return false;
    m->last_use = std::chrono::steady_clock::now();
    impl_ = std::move(m);
    return true;
}

bool VisionEncoder::shed_host() {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->pinned || !impl_->resident || impl_->map_base == nullptr || impl_->map_bytes == 0)
        return false;
    if (!moengine::platform::drop_mapped_view(impl_->map_base, impl_->map_bytes, 0, impl_->map_bytes)) return false;
    impl_->resident = false;
    return true;
}

bool VisionEncoder::reload_host(std::string& err) {
    if (!impl_) {
        err = "muse vision: no staged weights";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->resident) return true;
    if (impl_->pinned) {
        err = "muse vision: pinned host weights are not resident";
        return false;
    }
    return impl_->read_all(err);
}

bool VisionEncoder::shed_idle(int64_t idle_s) {
    if (!impl_ || idle_s <= 0) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->pinned || !impl_->resident || impl_->map_base == nullptr || impl_->map_bytes == 0) return false;
    const auto now = std::chrono::steady_clock::now();
    const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - impl_->last_use).count();
    if (elapsed < idle_s) return false;
    if (!moengine::platform::drop_mapped_view(impl_->map_base, impl_->map_bytes, 0, impl_->map_bytes)) return false;
    impl_->resident = false;
    return true;
}

bool VisionEncoder::encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, std::string& err) {
    if (!impl_) {
        err = "muse vision: no staged encoder";
        return false;
    }
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err, vision::kMaxImagePixels, &alpha)) return false;
    if (!alpha.empty()) {   // Composite RGBA/grey+alpha over opaque white so dark graphics on transparent backgrounds stay legible.
        for (size_t i = 0; i < alpha.size(); ++i) {
            const int a = alpha[i];
            if (a == 255) continue;
            for (int c = 0; c < 3; ++c) {
                const int s = img.rgb[i * 3 + c];
                const int t = 255 * (255 - a) + s * a + 128;
                img.rgb[i * 3 + c] = (uint8_t) (((t >> 8) + t) >> 8);
            }
        }
    }
    const MuseImagePlan p = plan_muse_image(img.w, img.h, impl_->cfg.patch, impl_->cfg.temporal, impl_->cfg.merge, 4096);
    if (p.width <= 0 || p.height <= 0) {
        err = "muse vision: invalid image resize plan";
        return false;
    }
    const vision::Image resized =
        (img.w == p.width && img.h == p.height) ? img : vision::resize_bicubic_to(img, p.width, p.height);
    std::vector<float> planar;
    normalize_muse(resized.rgb.data(), p.width, p.height, planar);
    return run_planar(planar, p.width, p.height, rows, err);
}

bool VisionEncoder::run_planar(const std::vector<float>& planar, int w, int h, std::vector<float>& rows,
                               std::string& err) {
    if (!impl_) {
        err = "muse vision: no staged encoder";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->device < 0) {
        (void) cudaGetDevice(&impl_->device);
    }
    const core::OnDevice on(impl_->device);
    if (!impl_->resident && (impl_->pinned || !impl_->read_all(err))) {
        if (err.empty()) err = "muse vision: pinned host weights are not resident";
        return false;
    }
    impl_->last_use = std::chrono::steady_clock::now();
    const VisionConfig& c = impl_->cfg;
    const int H = c.hidden, F = c.intermediate, E = c.text_hidden, outH = c.out_hidden, PH = c.projector_hidden;
    if (w <= 0 || h <= 0 || w % c.patch != 0 || h % c.patch != 0 || planar.size() != (size_t) 3 * w * h) {
        err = "muse vision: invalid planar image";
        return false;
    }
    const int gh = h / c.patch, gw = w / c.patch;
    if (gh < 1 || gw < 1 || gh % c.merge != 0 || gw % c.merge != 0) {
        err = "muse vision: patch grid is not divisible by merge_size";
        return false;
    }
    const int N = gh * gw;
    const int n_merged = (gh / c.merge) * (gw / c.merge);
    const int pp = c.temporal * 3 * c.patch * c.patch;
    if ((int64_t) n_merged * outH != (int64_t) N * H) {
        err = "muse vision: unexpected merged output width";
        return false;
    }
    if (pp > H) {
        err = "muse vision: patch width exceeds the workspace row capacity";
        return false;
    }
    if ((uint64_t) n_merged * PH > (uint64_t) N * H) {
        err = "muse vision: adapter width exceeds the workspace row capacity";
        return false;
    }

    const MuseWindowPlan win = plan_vision_windows(1, gh, gw, c.pos_height);
    if ((int) win.index.size() != N || win.cu_full.size() != 2 || win.cu_window.back() != N) {
        err = "muse vision: inconsistent window plan";
        return false;
    }
    std::vector<int> pos_idx_base, pos_idx((size_t) N * 4);
    std::vector<float> pos_w_base, pos_w((size_t) N * 4);
    muse_pos_interp(gh, gw, c.pos_height, pos_idx_base, pos_w_base);
    std::vector<int> rope_pos((size_t) N * 2);
    for (int i = 0; i < N; ++i) {
        const int orig = win.index[(size_t) i];
        for (int k = 0; k < 4; ++k) {
            pos_idx[(size_t) i * 4 + k] = pos_idx_base[(size_t) orig * 4 + k];
            pos_w[(size_t) i * 4 + k] = pos_w_base[(size_t) orig * 4 + k];
        }
        rope_pos[(size_t) i * 2] = (orig % gw) + 1;      // column + 1
        rope_pos[(size_t) i * 2 + 1] = (orig / gw) + 1;  // row + 1
    }
    std::vector<float> patch_f32;
    patchify_muse(planar.data(), w, h, c.patch, c.temporal, patch_f32);
    std::vector<uint16_t> patch_bf16((size_t) N * pp);
    for (int i = 0; i < N; ++i) {
        const float* src = &patch_f32[(size_t) win.index[(size_t) i] * pp];
        uint16_t* dst = &patch_bf16[(size_t) i * pp];
        for (int j = 0; j < pp; ++j) dst[j] = muse_f32_to_bf16(src[j]);
    }

    const int chunk = std::min(N, 128);
    const int adchunk = std::min(n_merged, 128);
    const uint64_t deq_elems = std::max<uint64_t>((uint64_t) H * H, (uint64_t) F * H);
    constexpr uint64_t kAttnScratchBytes = 16ull << 20;
    auto check_cu_scratch = [&](const std::vector<int>& cu) -> bool {
        for (size_t seg = 0; seg + 1 < cu.size(); ++seg) {
            const int Lseg = cu[seg + 1] - cu[seg];
            if (Lseg <= 0) continue;
            const uint64_t need = align256((uint64_t) c.heads * (uint64_t) Lseg * 4) +
                                  (uint64_t) c.heads * (uint64_t) Lseg * 2;
            if (need > kAttnScratchBytes) return false;
        }
        return true;
    };
    if (!check_cu_scratch(win.cu_full) || !check_cu_scratch(win.cu_window)) {
        err = "muse vision: attention scratch is too small for the image segment length";
        return false;
    }
    const uint64_t ad1_bytes = (uint64_t) PH * outH * 2;
    const uint64_t ad2_bytes = (uint64_t) PH * PH * 2;
    const uint64_t proj_bytes = (uint64_t) E * PH * 2;
    const uint64_t weight_buf_bytes = std::max(std::max(impl_->g_ad1, ad1_bytes), std::max(ad2_bytes, proj_bytes));
    const Workspace layout = carve_workspace(nullptr, nullptr, c, N, chunk, adchunk, impl_->layer_stride,
                                             weight_buf_bytes, kAttnScratchBytes, deq_elems);

    Cleanup cu;
    cudaError_t ce = cudaMalloc(&cu.base, layout.bytes);
    if (ce != cudaSuccess) {
        err = std::string("muse vision: out of device memory for workspace (") +
              std::to_string(layout.bytes >> 20) + " MiB): " + cudaGetErrorString(ce);
        return false;
    }
    ce = cudaStreamCreateWithFlags(&cu.stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) {
        err = std::string("muse vision: stream: ") + cudaGetErrorString(ce);
        return false;
    }
    const cudaStream_t s = cu.stream;
    if (cublasCreate(&cu.blas) != CUBLAS_STATUS_SUCCESS) {
        err = "muse vision: cublasCreate failed";
        return false;
    }
    const cublasHandle_t blas = cu.blas;
    cublasSetStream(blas, s);
    cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH);
    Workspace ws = carve_workspace(nullptr, (uint8_t*) cu.base, c, N, chunk, adchunk, impl_->layer_stride,
                                   weight_buf_bytes, kAttnScratchBytes, deq_elems);

    bool ok = true;
    auto set_err = [&](const std::string& what, cudaError_t e) {
        if (ok) err = "muse vision: " + what + ": " + cudaGetErrorString(e);
        ok = false;
    };
    auto h2d = [&](void* dst, const void* src, uint64_t bytes) {
        if (!ok) return;
        const cudaError_t e = cudaMemcpyAsync(dst, src, (size_t) bytes, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) set_err("copy to device", e);
    };
    auto gemm_bf16 = [&](const uint16_t* X, int rows, int in_cols, const uint16_t* Wt, int out_cols, uint16_t* Y,
                         int ld_y) {
        if (!ok) return;
        const float one = 1.0f, zero = 0.0f;
        const cublasStatus_t st = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out_cols, rows, in_cols, &one, Wt,
                                               CUDA_R_16BF, in_cols, X, CUDA_R_16BF, in_cols, &zero, Y, CUDA_R_16BF,
                                               ld_y, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS && ok) {
            err = "muse vision: BF16 GEMM failed (status " + std::to_string((int) st) + ")";
            ok = false;
        }
    };
    auto sync_stream = [&]() {
        if (!ok) return;
        const cudaError_t e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) set_err("stream synchronize", e);
    };
    try {
        const uint8_t* host = impl_->host;
        uint8_t* wb = ws.weight_buf;
        h2d(wb, host, impl_->g_ad1);   // patch embedding, position table, ln_pre, ln_post prefix
        h2d(ws.q, patch_bf16.data(), (uint64_t) N * pp * 2);
        h2d(ws.pos_idx, pos_idx.data(), (uint64_t) N * 4 * 4);
        h2d(ws.pos_w, pos_w.data(), (uint64_t) N * 4 * 4);
        h2d(ws.rope_pos, rope_pos.data(), (uint64_t) N * 2 * 4);
        h2d(ws.reverse, win.reverse.data(), (uint64_t) N * 4);
        if (!ok) return false;

        const uint16_t* g_patch = reinterpret_cast<const uint16_t*>(wb + impl_->g_patch);
        const uint16_t* g_pos = reinterpret_cast<const uint16_t*>(wb + impl_->g_pos);
        const uint16_t* g_lnp_w = reinterpret_cast<const uint16_t*>(wb + impl_->g_lnp_w);
        const uint16_t* g_lnp_b = reinterpret_cast<const uint16_t*>(wb + impl_->g_lnp_b);
        const uint16_t* g_lnq_w = reinterpret_cast<const uint16_t*>(wb + impl_->g_lnq_w);
        const uint16_t* g_lnq_b = reinterpret_cast<const uint16_t*>(wb + impl_->g_lnq_b);

        // Patch embedding into buf (BF16), then fused position-table gather + ln_pre into x.
        {
            const float one = 1.0f, zero = 0.0f;
            const cublasStatus_t st = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, H, N, pp, &one, g_patch,
                                                   CUDA_R_16BF, pp, ws.q, CUDA_R_16BF, pp, &zero, ws.buf,
                                                   CUDA_R_16BF, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "muse vision: patch embedding GEMM failed";
                return false;
            }
        }
        v_patch_pos_ln_bf16(ws.buf, g_pos, ws.pos_idx, ws.pos_w, g_lnp_w, g_lnp_b, N, H, (float) c.norm_eps, ws.x, s);

        const int Q = c.heads * c.head_dim;
        const int max_scores = (int) std::max<uint64_t>(1, kAttnScratchBytes / 6);
        for (int layer = 0; layer < c.layers && ok; ++layer) {
            const uint8_t* host_layer = host + impl_->layer_base + (uint64_t) layer * impl_->layer_stride;
            h2d(ws.raw_layer, host_layer, impl_->layer_stride);
            if (!ok) break;
            const uint8_t* L = ws.raw_layer;
            const uint16_t* n1w = reinterpret_cast<const uint16_t*>(L + impl_->lo.n1w);
            const uint16_t* n1b = reinterpret_cast<const uint16_t*>(L + impl_->lo.n1b);
            const uint16_t* n2w = reinterpret_cast<const uint16_t*>(L + impl_->lo.n2w);
            const uint16_t* n2b = reinterpret_cast<const uint16_t*>(L + impl_->lo.n2b);
            const uint8_t* qs = L + impl_->lo.qs;
            const uint8_t* ks = L + impl_->lo.ks;
            const uint8_t* vs = L + impl_->lo.vs;
            const uint8_t* os = L + impl_->lo.os;
            const uint16_t* qb = reinterpret_cast<const uint16_t*>(L + impl_->lo.qb);
            const uint16_t* kb = reinterpret_cast<const uint16_t*>(L + impl_->lo.kb);
            const uint16_t* vb = reinterpret_cast<const uint16_t*>(L + impl_->lo.vb);
            const uint16_t* ob = reinterpret_cast<const uint16_t*>(L + impl_->lo.ob);
            const uint16_t* f1b = reinterpret_cast<const uint16_t*>(L + impl_->lo.f1b);
            const uint16_t* f2b = reinterpret_cast<const uint16_t*>(L + impl_->lo.f2b);
            float fc1_gscale = 0.0f;
            std::memcpy(&fc1_gscale, host_layer + impl_->lo.f1g, 4);

            v_layernorm_bf16(ws.x, n1w, n1b, N, H, (float) c.norm_eps, ws.buf, s);
            v_dequant_mxfp8(L + impl_->lo.qw, qs, H, H, ws.dequant_a, s);
            gemm_bf16(ws.buf, N, H, ws.dequant_a, H, ws.q, H);
            v_dequant_mxfp8(L + impl_->lo.kw, ks, H, H, ws.dequant_a, s);
            gemm_bf16(ws.buf, N, H, ws.dequant_a, H, ws.k, H);
            v_dequant_mxfp8(L + impl_->lo.vw, vs, H, H, ws.dequant_a, s);
            gemm_bf16(ws.buf, N, H, ws.dequant_a, H, ws.v, H);
            v_qkv_bias_rope(ws.q, ws.k, ws.v, qb, kb, vb, ws.rope_pos, N, c.heads, c.head_dim, (float) c.rope_theta,
                            ws.q, ws.k, ws.v, s);
            if (!ok) break;

            const std::vector<int>& cu_seqlens = c.window_layer[(size_t) layer] ? win.cu_window : win.cu_full;
            for (size_t seg = 0; seg + 1 < cu_seqlens.size() && ok; ++seg) {
                const int start = cu_seqlens[seg], end = cu_seqlens[seg + 1];
                const int Lseg = end - start;
                if (Lseg <= 0) continue;
                int qb_rows = (int) std::min<int64_t>(256, std::max<int64_t>(1, (int64_t) max_scores /
                                                                                       ((int64_t) c.heads * Lseg)));
                if (qb_rows > Lseg) qb_rows = Lseg;
                auto scratch_need = [&](int nq) -> uint64_t {
                    const uint64_t scores = align256((uint64_t) c.heads * nq * Lseg * 4);
                    return scores + (uint64_t) c.heads * nq * Lseg * 2;
                };
                while (qb_rows > 1 && scratch_need(qb_rows) > kAttnScratchBytes) --qb_rows;
                for (int q0 = 0; q0 < Lseg && ok; q0 += qb_rows) {
                    const int qblk = std::min(qb_rows, Lseg - q0);
                    const uint64_t scores_bytes = align256((uint64_t) c.heads * qblk * Lseg * 4);
                    if (scores_bytes + (uint64_t) c.heads * qblk * Lseg * 2 > kAttnScratchBytes) {
                        err = "muse vision: attention scratch is too small";
                        ok = false;
                        break;
                    }
                    float* scores = reinterpret_cast<float*>(ws.attn_scratch);
                    uint16_t* probs = reinterpret_cast<uint16_t*>(ws.attn_scratch + scores_bytes);
                    const uint16_t* Qptr = ws.q + (size_t) (start + q0) * Q;
                    const uint16_t* Kptr = ws.k + (size_t) start * Q;
                    const uint16_t* Vptr = ws.v + (size_t) start * Q;
                    const float scale = 1.0f / std::sqrt((float) c.head_dim);
                    const float zero = 0.0f, one = 1.0f;
                    cublasStatus_t st = cublasGemmStridedBatchedEx(
                        blas, CUBLAS_OP_T, CUBLAS_OP_N, Lseg, qblk, c.head_dim, &scale, Kptr, CUDA_R_16BF, Q,
                        c.head_dim, Qptr, CUDA_R_16BF, Q, c.head_dim, &zero, scores, CUDA_R_32F, Lseg,
                        (long long) qblk * Lseg, c.heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        err = "muse vision: attention score GEMM failed";
                        ok = false;
                        break;
                    }
                    v_softmax_bf16(scores, (int64_t) c.heads * qblk, Lseg, probs, s);
                    st = cublasGemmStridedBatchedEx(
                        blas, CUBLAS_OP_N, CUBLAS_OP_N, c.head_dim, qblk, Lseg, &one, Vptr, CUDA_R_16BF, Q,
                        c.head_dim, probs, CUDA_R_16BF, Lseg, (long long) qblk * Lseg, &zero,
                        ws.q + (size_t) (start + q0) * Q, CUDA_R_16BF, Q, c.head_dim, c.heads, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        err = "muse vision: attention value GEMM failed";
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) break;
            v_dequant_mxfp8(L + impl_->lo.ow, os, H, H, ws.dequant_a, s);
            gemm_bf16(ws.q, N, H, ws.dequant_a, H, ws.buf, H);
            v_add_bias_residual_bf16(ws.buf, ob, ws.x, N, H, s);
            if (!ok) break;

            v_dequant_nvfp4(L + impl_->lo.f1w, L + impl_->lo.f1s, fc1_gscale, F, H, ws.dequant_a, s);
            v_dequant_mxfp8(L + impl_->lo.f2w, L + impl_->lo.f2s, H, F, ws.dequant_b, s);
            for (int r0 = 0; r0 < N && ok; r0 += chunk) {
                const int rc = std::min(chunk, N - r0);
                v_layernorm_bf16(ws.x + (size_t) r0 * H, n2w, n2b, rc, H, (float) c.norm_eps, ws.buf, s);
                gemm_bf16(ws.buf, rc, H, ws.dequant_a, F, ws.act, F);
                v_bias_gelu_bf16(ws.act, f1b, rc, F, ws.act, s);
                gemm_bf16(ws.act, rc, F, ws.dequant_b, H, ws.buf, H);
                v_add_bias_residual_bf16(ws.buf, f2b, ws.x + (size_t) r0 * H, rc, H, s);
            }
        }
        if (!ok) return false;

        v_layernorm_bf16(ws.x, g_lnq_w, g_lnq_b, N, H, (float) c.norm_eps, ws.x, s);
        // Pixel-shuffled adapter input lands in q (same N*H elements as [n_merged, out_hidden]).
        v_pixel_shuffle_bf16(ws.x, gh, gw, H, c.merge, ws.reverse, ws.q, s);
        if (!ok) return false;

        uint16_t* adapter_in = ws.q;
        uint16_t* ad_mid = ws.k;
        uint16_t* ad_mid2 = ws.v;

        // Adapter stage A: fc1 (upload once) -> gelu, into ad_mid [n_merged, projector_hidden].
        h2d(wb, host + impl_->g_ad1, ad1_bytes);
        if (!ok) return false;
        for (int r0 = 0; r0 < n_merged && ok; r0 += adchunk) {
            const int rc = std::min(adchunk, n_merged - r0);
            gemm_bf16(adapter_in + (size_t) r0 * outH, rc, outH, reinterpret_cast<const uint16_t*>(wb), PH,
                      ad_mid + (size_t) r0 * PH, PH);
            v_bias_gelu_bf16(ad_mid + (size_t) r0 * PH, nullptr, rc, PH, ad_mid + (size_t) r0 * PH, s);
        }
        if (!ok) return false;
        // Adapter stage B: fc2 (upload once) -> gelu, into ad_mid2 [n_merged, projector_hidden].
        h2d(wb, host + impl_->g_ad2, ad2_bytes);
        if (!ok) return false;
        for (int r0 = 0; r0 < n_merged && ok; r0 += adchunk) {
            const int rc = std::min(adchunk, n_merged - r0);
            gemm_bf16(ad_mid + (size_t) r0 * PH, rc, PH, reinterpret_cast<const uint16_t*>(wb), PH,
                      ad_mid2 + (size_t) r0 * PH, PH);
            v_bias_gelu_bf16(ad_mid2 + (size_t) r0 * PH, nullptr, rc, PH, ad_mid2 + (size_t) r0 * PH, s);
        }
        if (!ok) return false;
        // Adapter stage C: projection (upload once) -> perception_emb_norm -> host rows.
        h2d(wb, host + impl_->g_proj, proj_bytes);
        if (!ok) return false;
        rows.assign((size_t) n_merged * E, 0.0f);
        for (int r0 = 0; r0 < n_merged && ok; r0 += adchunk) {
            const int rc = std::min(adchunk, n_merged - r0);
            {
                const float one = 1.0f, zero = 0.0f;
                const cublasStatus_t st = cublasGemmEx(
                    blas, CUBLAS_OP_T, CUBLAS_OP_N, E, rc, PH, &one, reinterpret_cast<const uint16_t*>(wb),
                    CUDA_R_16BF, PH, ad_mid2 + (size_t) r0 * PH, CUDA_R_16BF, PH, &zero, ws.ad_out, CUDA_R_32F, E,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    err = "muse vision: projection GEMM failed";
                    ok = false;
                    break;
                }
            }
            v_rmsnorm_noscale(ws.ad_out, rc, E, (float) c.norm_eps, ws.ad_out, s);
            if (!ok) break;
            const cudaError_t e = cudaMemcpyAsync(rows.data() + (size_t) r0 * E, ws.ad_out, (size_t) rc * E * 4,
                                                  cudaMemcpyDeviceToHost, s);
            if (e != cudaSuccess) {
                set_err("copy rows to host", e);
                break;
            }
        }
        sync_stream();
        if (!ok) return false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return ok;
}

}  // namespace moengine::models::muse_glimmer
