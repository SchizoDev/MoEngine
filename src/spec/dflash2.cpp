// src/spec/dflash2.cpp - shared, model-agnostic DFlash 2 block drafter on the GPU.
#include "moengine/spec/dflash2.hpp"

#include "moengine/core/loader.hpp"
#include "moengine/kernels/dense_ops.hpp"
#include "moengine/kernels/gqa_attn.hpp"
#include "moengine/kernels/logprobs.hpp"
#include "moengine/kernels/nvfp4_planes.hpp"
#include "moengine/kernels/window_segs.hpp"
#include "moengine/log.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <vector>

namespace moengine::spec {
namespace wg = moengine::kernels::wgemm;

namespace {

uint64_t q8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 32) * 34; }

struct Shape { int64_t rows, K; };
std::vector<Shape> layer_shapes(const Dflash2Config& c, int64_t N) {
    const int64_t AQ = (int64_t) c.n_head * c.head_dim;
    const int64_t KV = (int64_t) c.n_kv * c.head_dim;
    const int64_t conv = 2LL * c.conv_kernel * (N / c.conv_group);
    return {{AQ, N}, {KV, N}, {KV, N}, {N, AQ}, {c.ff, N}, {c.ff, N}, {N, c.ff}, {conv, N}, {conv, N}};
}
constexpr size_t kBigMats = 7;

uint64_t mat_bytes(wg::Format f, int64_t rows, int64_t K) {
    return f == wg::Format::Nvfp4 ? kernels::nvfp4p::bytes(rows, K)
         : f == wg::Format::Q8    ? q8_bytes(rows, K)
                                  : (uint64_t) rows * (uint64_t) K * 2;
}

int64_t resolve_layer_cap(const Dflash2Config& c, int l, int64_t full_kv_cap) {
    const bool is_full = l >= 0 && (size_t) l < c.full_attention.size() && c.full_attention[(size_t) l];
    if (!is_full) return (int64_t) c.window + 64;
    const int64_t w = full_kv_cap > 0 ? full_kv_cap : std::max<int64_t>(c.window, Dflash2Drafter::kDefaultFullAttentionWindow);
    return w + 64;
}

void lane_workspace(const Dflash2Config& c, int64_t N, wg::Format big, wg::Format small, size_t& need_p, size_t& need_t) {
    const int64_t AQ = (int64_t) c.n_head * c.head_dim;
    const int64_t KV = (int64_t) c.n_kv * c.head_dim;
    const int64_t NT = (int64_t) c.targets.size();
    const int64_t groups = N / c.conv_group;
    const int64_t conv_rows = 2LL * c.conv_kernel * groups;
    const int B = c.block, R = Dflash2Drafter::kTapRows;
    need_p = need_t = 0;
    auto need = [&](wg::Format f, int64_t K, std::initializer_list<int64_t> rows, int T,
                    wg::Epilogue epi = wg::Epilogue::Store) {
        wg::Call cl;
        cl.fmt = f;
        cl.epi = epi;
        cl.K = K;
        cl.n = 0;
        for (int64_t r : rows) cl.m[cl.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(cl, p, t);
        const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
        need_p = std::max(need_p, p * gr);
        need_t = std::max(need_t, t * gr);
    };
    need(small, N * NT, {N}, R);
    need(big, N, {KV, KV}, R);
    need(small, N, {conv_rows}, B);
    need(big, N, {AQ, KV, KV}, B);
    need(big, AQ, {N}, B);
    need(big, N, {c.ff, c.ff}, B, big == wg::Format::Nvfp4 ? wg::Epilogue::SwiGLU : wg::Epilogue::Store);
    need(big, c.ff, {N}, B);
    need(wg::Format::Bf16, N, {c.rank}, B);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    if (h_tree_) cudaFreeHost(h_tree_);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    allocs_.push_back(p);
    return p;
}

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, const Dflash2TargetGeom& geom, int sessions,
                                    uint64_t section_bytes, Dflash2WeightFormat wf, int64_t full_kv_cap) {
    if (wf == Dflash2WeightFormat::W4A16Nvfp4) {
        const wg::Format big = wg::Format::Nvfp4, small = wg::Format::Q8;
        const int64_t N = geom.n_embd, K = N * (int64_t) c.targets.size();
        uint64_t bf = (uint64_t) N * (uint64_t) K * 2, rounded = mat_bytes(small, N, K);
        const std::vector<Shape> sh = layer_shapes(c, N);
        for (size_t i = 0; i < sh.size(); ++i) {
            bf += (uint64_t) c.layers * (uint64_t) sh[i].rows * (uint64_t) sh[i].K * 2;
            rounded += (uint64_t) c.layers * mat_bytes(i < kBigMats ? big : small, sh[i].rows, sh[i].K);
        }
        section_bytes = section_bytes - std::min(section_bytes, bf) + rounded;
    }
    uint64_t rings = 0;
    for (int l = 0; l < c.layers; ++l) {
        const uint64_t cap = (uint64_t) resolve_layer_cap(c, l, full_kv_cap);
        rings += (uint64_t) sessions * 2 * cap * (uint64_t) c.n_kv * (uint64_t) c.head_dim * 2;
    }
    const uint64_t taps = (uint64_t) kTapRows * c.targets.size() * (uint64_t) geom.n_embd * (4 + 2);
    uint64_t rounded = 0;
    if (wf == Dflash2WeightFormat::W4A16Nvfp4) {
        const int64_t N = geom.n_embd;
        size_t p0 = 0, t0 = 0, p1 = 0, t1 = 0;
        lane_workspace(c, N, wg::Format::Bf16, wg::Format::Bf16, p0, t0);
        lane_workspace(c, N, wg::Format::Nvfp4, wg::Format::Q8, p1, t1);
        const uint64_t ws0 = (p0 + t0) * 4, ws1 = (p1 + t1) * 4;
        uint64_t staging = q8_bytes(N, N * (int64_t) c.targets.size());
        for (const Shape& sh : layer_shapes(c, N)) staging = std::max(staging, q8_bytes(sh.rows, sh.K));
        rounded = 2 * (ws1 > ws0 ? ws1 - ws0 : 0) + wg::act_bytes(c.ff) + staging;
    }
    return section_bytes + rings + taps + rounded + (64ull << 20);
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

bool Dflash2Drafter::load(const core::FileRange& section, const core::Json& meta, const Dflash2TargetGeom& geom,
                          int sessions, Dflash2WeightFormat wf, std::string& err, int64_t full_kv_cap,
                          bool allow_last_target) {
    if (!Dflash2Config::from_meta(meta, geom, section.bytes, c_, err, allow_last_target)) return false;
    c_.weight_format = wf;
    const core::Json* tens = meta.get("dflash2")->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dflash2: meta.dflash2 has no tensor table"; return false; }
    n_embd_ = geom.n_embd;
    const int64_t N = n_embd_;
    const int64_t AQ = (int64_t) c_.n_head * c_.head_dim;
    const int64_t KV = (int64_t) c_.n_kv * c_.head_dim;
    const int NT = (int) c_.targets.size();
    const int64_t groups = N / c_.conv_group;
    const int64_t conv_rows = 2LL * c_.conv_kernel * groups;
    const int64_t conv_base_elems = 2LL * c_.conv_kernel * N;

    big_ = wf == Dflash2WeightFormat::W4A16Nvfp4 ? wg::Format::Nvfp4 : wg::Format::Bf16;
    small_ = wf == Dflash2WeightFormat::W4A16Nvfp4 ? wg::Format::Q8 : wg::Format::Bf16;

    std::vector<uint8_t> host((size_t) section.bytes);
    if (!core::read_range_at(section, 0, host.data(), section.bytes, err)) return false;
    bool ok = true;
    if (wf == Dflash2WeightFormat::Bf16) {
        w_ = (uint8_t*) dev(section.bytes, ok);
        if (!ok || cudaMemcpy(w_, host.data(), section.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: the weights do not fit on the device";
            return false;
        }
    }
    auto find = [&](const std::string& name, int64_t elems, uint64_t& off) {
        if (!dflash2_span(tens->get(name), (uint64_t) elems * 2, section.bytes, off)) {
            err = "dflash2: tensor " + name + " is missing or has the wrong size";
            return false;
        }
        return true;
    };
    auto bf = [&](const std::string& name, int64_t elems) -> const uint16_t* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        if (w_ != nullptr) return (const uint16_t*) (w_ + off);
        void* d = dev((size_t) elems * 2, ok);
        if (!ok || cudaMemcpy(d, host.data() + off, (size_t) elems * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: the weights do not fit on the device";
            return nullptr;
        }
        return (const uint16_t*) d;
    };
    std::vector<uint8_t> q8h;
    void* q8d = nullptr;
    struct Free {
        void*& p;
        ~Free() { if (p) cudaFree(p); }
    } free_q8d{q8d};
    auto mat = [&](wg::Format f, const std::string& name, int64_t rows, int64_t K) -> Dflash2Matrix {
        Dflash2Matrix m;
        m.format = wf;
        m.gemm_format = f;
        m.rows = rows;
        m.cols = K;
        uint64_t off = 0;
        if (!find(name, rows * K, off)) return m;
        if (f == wg::Format::Bf16) {
            m.data = (const uint8_t*) bf(name, rows * K);
            return m;
        }
        if (!dflash2_roundable(rows, K, wg::k_chunk(f), f == wg::Format::Nvfp4)) {
            err = "dflash2: " + name + " has a shape --dflash2-weights cannot round; use bf16";
            return m;
        }
        const uint64_t qb = q8_bytes(rows, K);
        if (q8d == nullptr) {
            uint64_t most = q8_bytes(N, N * NT);
            for (const Shape& sh : layer_shapes(c_, N)) most = std::max(most, q8_bytes(sh.rows, sh.K));
            if (cudaMalloc(&q8d, most) != cudaSuccess) {
                q8d = nullptr;
                (void) cudaGetLastError();
                ok = false;
            }
        }
        void* d = dev(mat_bytes(f, rows, K), ok);
        float* sc = f == wg::Format::Nvfp4 ? (float*) dev(16, ok) : nullptr;
        if (!ok) { err = "dflash2: the weights do not fit on the device"; return m; }
        q8h.resize(qb);
        core::quantize_bf16_q8_0((const uint16_t*) (host.data() + off), qb / 34 * 32, q8h.data());
        if (cudaMemcpy(q8d, q8h.data(), qb, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: rounding " + name + " failed on the device";
            return m;
        }
        if (f == wg::Format::Q8) wg::q8_planes(q8d, rows, K, d, nullptr);
        else kernels::nvfp4p::from_q8(q8d, rows, K, d, sc, nullptr);
        // One-time load-time quantization: synchronize only the default stream before reusing staging buffer.
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
            err = "dflash2: rounding " + name + " failed on the device";
            return m;
        }
        m.data = (const uint8_t*) d;
        m.scale = sc;
        return m;
    };
    auto f32 = [&](const std::string& name, int64_t elems) -> float* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        std::vector<float> v((size_t) elems);
        const uint16_t* src = (const uint16_t*) (host.data() + off);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(src[i]);
        float* d = (float*) dev((size_t) elems * 4, ok);
        if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return nullptr;
        }
        return d;
    };
    fc_ = mat(small_, "fc.weight", N, N * NT);
    hidden_norm_ = f32("hidden_norm.weight", N);
    norm_ = f32("norm.weight", N);
    sel_h_ = bf("candidate_selector.hidden_projection.weight", (int64_t) c_.rank * N);
    {
        if (c_.rank <= 0) {
            err = "dflash2: invalid selector rank";
            return false;
        }
        const core::Json* t = tens->get("candidate_selector.predecessor_codebook");
        const core::Json* b = t ? t->get("bytes") : nullptr;
        sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
        pred_ = bf("candidate_selector.predecessor_codebook", sel_rows_ * c_.rank);
        succ_ = bf("candidate_selector.successor_codebook", sel_rows_ * c_.rank);
    }
    L_.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers && err.empty(); ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& D = L_[(size_t) l];
        D.q = mat(big_, p + "self_attn.q_proj.weight", AQ, N);
        D.k = mat(big_, p + "self_attn.k_proj.weight", KV, N);
        D.v = mat(big_, p + "self_attn.v_proj.weight", KV, N);
        D.o = mat(big_, p + "self_attn.o_proj.weight", N, AQ);
        D.gate = mat(big_, p + "mlp.gate_proj.weight", c_.ff, N);
        D.up = mat(big_, p + "mlp.up_proj.weight", c_.ff, N);
        D.down = mat(big_, p + "mlp.down_proj.weight", N, c_.ff);
        D.conv_a = mat(small_, p + "attention_conv.kernel_projection.weight", conv_rows, N);
        D.conv_f = mat(small_, p + "mlp_conv.kernel_projection.weight", conv_rows, N);
        D.attn_norm = f32(p + "input_layernorm.weight", N);
        D.post_norm = f32(p + "post_attention_layernorm.weight", N);
        D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
        D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
        D.base_a = f32(p + "attention_conv.base_kernel", conv_base_elems);
        D.base_f = f32(p + "mlp_conv.base_kernel", conv_base_elems);
    }
    if (!err.empty()) return false;
    host.clear();
    host.shrink_to_fit();
    if (q8d != nullptr) {
        cudaFree(q8d);
        q8d = nullptr;
    }

    layer_cap_.resize((size_t) c_.layers);
    max_cap_ = 0;
    for (int l = 0; l < c_.layers; ++l) {
        layer_cap_[(size_t) l] = resolve_layer_cap(c_, l, full_kv_cap);
        max_cap_ = std::max(max_cap_, layer_cap_[(size_t) l]);
    }
    rings_.assign((size_t) sessions, std::vector<Ring>((size_t) c_.layers));
    for (auto& rs : rings_)
        for (int l = 0; l < c_.layers; ++l) {
            const size_t cap = (size_t) layer_cap_[(size_t) l];
            rs[(size_t) l].k = (uint16_t*) dev(cap * (size_t) KV * 2, ok);
            rs[(size_t) l].v = (uint16_t*) dev(cap * (size_t) KV * 2, ok);
        }

    const int B = c_.block, R = kTapRows;
    for (Lane& ln : lane_) {
        ln.taps = (float*) dev((size_t) R * NT * N * 4, ok);
        ln.act = dev((size_t) R * NT * N * 2, ok);
        ln.ctx = (float*) dev((size_t) R * N * 4, ok);
        ln.kb = (float*) dev((size_t) R * KV * 4, ok);
        ln.vb = (float*) dev((size_t) R * KV * 4, ok);
        ln.pos3 = (int32_t*) dev((size_t) R * 3 * 4, ok);
        if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * R * 3 * 4, cudaHostAllocDefault) != cudaSuccess) ok = false;
    }
    act_ = lane_[0].act;
    if (big_ == wg::Format::Nvfp4) act_h_ = dev(wg::act_bytes(c_.ff), ok);
    kb_ = lane_[0].kb;
    vb_ = lane_[0].vb;
    xn_ = (float*) dev((size_t) B * N * 4, ok);
    pos3_ = (int32_t*) dev((size_t) B * 3 * 4, ok);
    if (ok && cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    x_ = (float*) dev((size_t) B * N * 4, ok);
    bh_ = (float*) dev((size_t) B * N * 4, ok);
    dyn_ = (float*) dev((size_t) B * (size_t) conv_rows * 4, ok);
    q_ = (float*) dev((size_t) B * AQ * 4, ok);
    qo_ = (float*) dev((size_t) B * AQ * 4, ok);
    ao_ = (float*) dev((size_t) B * AQ * 4, ok);
    tmp_ = (float*) dev((size_t) B * N * 4, ok);
    g_ = (float*) dev((size_t) B * c_.ff * 4, ok);
    u_ = (float*) dev((size_t) B * c_.ff * 4, ok);
    h_ = (float*) dev((size_t) B * c_.ff * 4, ok);
    att_cells_ = max_cap_ + 64;
    att_scr_ = (float*) dev(kernels::gqa_decode_scratch_floats(att_cells_ + B, B, c_.n_head, c_.head_dim) * 4, ok);
    selh_ = (float*) dev((size_t) B * c_.rank * 4, ok);
    lp_ = (float*) dev((size_t) B * kernels::kLogprobStride * 4, ok);
    const size_t n_tok_cap = (size_t) std::max(64, B);
    const size_t n_meta_cap = (size_t) std::max(64, 1 + 3 * B);
    tok_ = (int32_t*) dev(n_tok_cap * 4, ok);
    ids_ = (int32_t*) dev(n_tok_cap * 4, ok);
    conf_ = (float*) dev(n_tok_cap * 4, ok);
    d_tree_ = (kernels::DraftTree*) dev(sizeof(kernels::DraftTree), ok);
    if (!ok || cudaHostAlloc((void**) &h_meta_, n_meta_cap * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, n_tok_cap * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf_, n_tok_cap * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_tree_, sizeof(kernels::DraftTree), cudaHostAllocDefault) != cudaSuccess) {
        err = "dflash2: out of device memory for its rings and scratch";
        return false;
    }
    size_t need_p = 0, need_t = 0;
    lane_workspace(c_, N, big_, small_, need_p, need_t);
    for (Lane& ln : lane_) {
        ln.ws.partial = (float*) dev(need_p * 4, ok);
        ln.ws.tickets = (int32_t*) dev(need_t * 4, ok);
        ln.ws.partial_floats = need_p;
        ln.ws.tickets_n = need_t;
        if (ok) cudaMemset(ln.ws.tickets, 0, need_t * 4);
    }
    if (!ok) { err = "dflash2: out of device memory for its workspace"; return false; }
    std::vector<int32_t> tk((size_t) B, c_.mask_id);
    cudaMemcpy(tok_, tk.data(), (size_t) B * 4, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    if (wf == Dflash2WeightFormat::W4A16Nvfp4)
        moengine::log::info("moengine generate", "dflash2: projections rounded at load to NVFP4 (fc and convolutions Q8)");
    loaded_ = true;
    return true;
}

bool Dflash2Drafter::bind(Dflash2TargetHooks hooks, int64_t n_vocab, std::string& err) {
    if (!hooks.embed || !hooks.score_topk) {
        err = "dflash2: target embed/score_topk hooks are required";
        return false;
    }
    if (sel_rows_ != n_vocab) {
        err = "dflash2: the selector's vocabulary (" + std::to_string(sel_rows_) +
              ") does not match the target's (" + std::to_string(n_vocab) + ")";
        return false;
    }
    hooks_ = std::move(hooks);
    n_vocab_ = n_vocab;
    bound_ = true;
    return true;
}

void Dflash2Drafter::gemm(const uint16_t* const* w, const int64_t* rows, float* const* y, int n, int64_t K,
                          const void* act, int T, const kernels::wgemm::Workspace& ws, cudaStream_t s) const {
    wg::Call cl;
    cl.fmt = wg::Format::Bf16;
    cl.K = K;
    cl.n = n;
    for (int i = 0; i < n; ++i) cl.m[i] = {(const uint8_t*) w[i], rows[i], nullptr, y[i], rows[i]};
    wg::gemm(cl, act, T, ws, s);
}

void Dflash2Drafter::gemm(const Dflash2Matrix* w, float* const* y, int n, const void* act, int T,
                          const kernels::wgemm::Workspace& ws, cudaStream_t s) const {
    wg::Call cl;
    cl.fmt = w[0].gemm_format;
    cl.K = w[0].cols;
    cl.n = n;
    for (int i = 0; i < n; ++i) cl.m[i] = {w[i].data, w[i].rows, w[i].scale, y[i], w[i].rows};
    wg::gemm(cl, act, T, ws, s);
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > kTapRows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    const int64_t N = n_embd_, K = tap_ld();
    if (ln.at + n > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    wg::pack(ln.taps + (size_t) row0 * K, K, K, n, ln.act, s);
    {
        float* y[1] = {ln.ctx};
        gemm(&fc_, y, 1, ln.act, n, ln.ws, s);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Dflash2Matrix w[2] = {D.k, D.v};
        float* y[2] = {ln.kb, ln.vb};
        gemm(w, y, 2, ln.act, n, ln.ws, s);
        kernels::RopeSpec rope;
        rope.rot = c_.no_rope[(size_t) l] ? 0 : c_.head_dim;
        rope.theta = c_.theta;
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        kernels::attn_qk_prepare(nullptr, ln.kb, ln.vb, nullptr, D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr,
                                 rg.k, rg.v, pos, s, c_.head_dim, false, layer_cap_[(size_t) l]);
    }
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > kTapRows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    if (ln.at + T > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += T;
    for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < n[i]; ++t) {
            int32_t* h = hp + (size_t) (row0[i] + t) * 3;
            h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
        }
    cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s);
    wg::pack(ln.taps, K, K, T, ln.act, s);
    {
        float* y[1] = {ln.ctx};
        gemm(&fc_, y, 1, ln.act, T, ln.ws, s);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Dflash2Matrix w[2] = {D.k, D.v};
        float* y[2] = {ln.kb, ln.vb};
        gemm(w, y, 2, ln.act, T, ln.ws, s);
        kernels::RopeSpec rope;
        rope.rot = c_.no_rope[(size_t) l] ? 0 : c_.head_dim;
        rope.theta = c_.theta;
        for (int i = 0; i < count; ++i) {
            if (n[i] <= 0) continue;
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) row0[i] * KV, ln.vb + (size_t) row0[i] * KV, nullptr,
                                     D.k_norm, c_.eps, rope, ln.pos3 + (size_t) row0[i] * 3, n[i], 0, c_.n_kv, nullptr,
                                     rg.k, rg.v, pos[i], s, c_.head_dim, false, layer_cap_[(size_t) l]);
        }
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::run_backbone_and_score(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size() || !bound_) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim;
    const int64_t groups = N / c_.conv_group;
    const int64_t conv_half_dyn = (int64_t) c_.conv_kernel * groups;
    const int64_t conv_rows = 2LL * conv_half_dyn;
    const int64_t conv_half_base = (int64_t) c_.conv_kernel * N;

    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    cudaMemcpyAsync(tok_, h_meta_, 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(pos3_, h_meta_ + 1, (size_t) B * 3 * 4, cudaMemcpyHostToDevice, s);
    hooks_.embed(tok_, B, x_, s);

    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        const int64_t lcap = layer_cap_[(size_t) l];
        kernels::RopeSpec rope;
        rope.rot = c_.no_rope[(size_t) l] ? 0 : c_.head_dim;
        rope.theta = c_.theta;

        // attention, between the convolution's two halves
        wg::norm_pack(x_, D.attn_norm, c_.eps, N, B, act_, xn_, s);
        {
            float* y[1] = {dyn_};
            gemm(&D.conv_a, y, 1, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv(xn_, dyn_, conv_rows, D.base_a, bh_, B, N, c_.conv_kernel, c_.conv_group, s, &segs);
        wg::pack(bh_, N, N, B, act_, s);
        {
            const Dflash2Matrix w[3] = {D.q, D.k, D.v};
            float* y[3] = {q_, kb_, vb_};
            gemm(w, y, 3, act_, B, lane_[0].ws, s);
        }
        kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3_, B, c_.n_head, c_.n_kv, qo_,
                                 rg.k, rg.v, pos, s, c_.head_dim, false, lcap);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = pos;
        gs.T = B;
        gs.hi = pos + B;
        gs.cap = lcap;
        gs.causal = c_.causal;
        if (c_.full_attention[(size_t) l]) {
            const int64_t max_win = lcap - 64;
            gs.window = max_win;
            gs.min_pos = pos > max_win ? pos - max_win + 1 : 0;
        } else {
            gs.window = c_.window;
            gs.min_pos = 0;
        }
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, ao_, s, true);
        wg::pack(ao_, AQ, AQ, B, act_, s);
        {
            float* y[1] = {tmp_};
            gemm(&D.o, y, 1, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv(tmp_, dyn_ + conv_half_dyn, conv_rows, D.base_a + conv_half_base, bh_, B, N, c_.conv_kernel,
                          c_.conv_group, s, &segs);
        kernels::add_scaled(x_, bh_, nullptr, (int64_t) B * N, s);

        // MLP, likewise
        wg::norm_pack(x_, D.post_norm, c_.eps, N, B, act_, xn_, s);
        {
            float* y[1] = {dyn_};
            gemm(&D.conv_f, y, 1, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv(xn_, dyn_, conv_rows, D.base_f, bh_, B, N, c_.conv_kernel, c_.conv_group, s, &segs);
        wg::pack(bh_, N, N, B, act_, s);
        const void* act_down = act_;
        if (big_ == wg::Format::Nvfp4) {
            wg::Call cl;
            cl.fmt = big_;
            cl.K = N;
            cl.n = 2;
            cl.epi = wg::Epilogue::SwiGLU;
            cl.m[0] = {D.gate.data, c_.ff, D.gate.scale, nullptr, c_.ff};
            cl.m[1] = {D.up.data, c_.ff, D.up.scale, nullptr, c_.ff};
            cl.act_out = act_h_;
            wg::gemm(cl, act_, B, lane_[0].ws, s);
            act_down = act_h_;
        } else {
            const Dflash2Matrix w[2] = {D.gate, D.up};
            float* y[2] = {g_, u_};
            gemm(w, y, 2, act_, B, lane_[0].ws, s);
            kernels::swiglu_scaled(g_, u_, nullptr, nullptr, h_, B, c_.ff, c_.ff, s);
            wg::pack(h_, c_.ff, c_.ff, B, act_, s);
        }
        {
            float* y[1] = {tmp_};
            gemm(&D.down, y, 1, act_down, B, lane_[0].ws, s);
        }
        kernels::dyn_conv(tmp_, dyn_ + conv_half_dyn, conv_rows, D.base_f + conv_half_base, bh_, B, N, c_.conv_kernel,
                          c_.conv_group, s, &segs);
        kernels::add_scaled(x_, bh_, nullptr, (int64_t) B * N, s);
    }

    // rows 1 .. B - 1: target head top-k candidates and selector hidden projection
    wg::norm_pack(x_ + N, norm_, c_.eps, N, D1, act_, xn_, s);
    hooks_.score_topk(xn_, D1, c_.top_k, lp_, kernels::kLogprobStride, s);
    {
        const uint16_t* w[1] = {sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s);
    }
    return true;
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
                           const kernels::CandidateDraw& draw) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!run_backbone_and_score(sess, anchor, pos, s, err)) return false;
    const int D1 = c_.block - 1;
    kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, ids_, conf_,
                            draw, s);
    cudaMemcpyAsync(h_ids_, ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

int Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    if (max_n <= 0 || cudaStreamSynchronize(s) != cudaSuccess) return 0;
    const int n = std::min(drafts(), max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    if (conf != nullptr) std::copy(h_conf_, h_conf_ + n, conf);
    return n;
}

bool Dflash2Drafter::draft_tree(int sess, int32_t anchor, int64_t pos, int n_nodes, cudaStream_t s, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    if (n_nodes < 2 || n_nodes > 32) {
        err = "dflash2: tree size must be in [2, 32]";
        return false;
    }
    if (!run_backbone_and_score(sess, anchor, pos, s, err)) return false;
    const int D1 = c_.block - 1;
    kernels::candidate_tree(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, n_nodes,
                            d_tree_, s);
    cudaMemcpyAsync(h_tree_, d_tree_, sizeof(kernels::DraftTree), cudaMemcpyDeviceToHost, s);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: tree draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

bool Dflash2Drafter::take_tree(cudaStream_t s, kernels::DraftTree& out) {
    if (cudaStreamSynchronize(s) != cudaSuccess) return false;
    out = *h_tree_;
    return out.n_nodes >= 1 && out.n_nodes <= 32;
}

}  // namespace moengine::spec
