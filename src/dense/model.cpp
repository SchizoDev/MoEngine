// src/dense/model.cpp - the dense stack's shared scratch and geometry checks.
#include "moengine/core/device_copy.hpp"
#include "moengine/core/gpu_mem_info.hpp"
#include "moengine/core/on_device.hpp"
#include "moengine/platform/memory.hpp"
#include "internal.hpp"

#include "moengine/kernels/gdn_prompt.hpp"
#include "moengine/kernels/gqa_attn.hpp"
#include "moengine/kernels/logprobs.hpp"
#include "moengine/kernels/moe_ffn.hpp"
#include "moengine/kernels/nvfp4_planes.hpp"
#include "moengine/prefill/moe_fp4.hpp"
#include "moengine/prefill/fp4_dense.hpp"
#include "moengine/prefill/fp8_gemm.hpp"
#include "moengine/log.hpp"
#include "moengine/vision/encoder_cuda.hpp"
#include "moengine/vision/mmproj.hpp"

#include <algorithm>
#include <cstdlib>

namespace moengine::dense {

Arena::~Arena() {
    if (base_ && owned_) cudaFree(base_);
}

void Arena::adopt(void* base, size_t bytes) {
    if (base_ && owned_) cudaFree(base_);
    base_ = static_cast<uint8_t*>(base);
    size_ = bytes;
    used_ = 0;
    owned_ = false;
}

bool Arena::reserve(size_t bytes) {
    if (base_ && owned_) cudaFree(base_);
    owned_ = true;
    base_ = nullptr;
    size_ = used_ = 0;
    if (bytes == 0) return true;
    if (cudaMalloc(&base_, bytes) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        return false;
    }
    size_ = bytes;
    return true;
}

void* Arena::take_bytes(size_t n) {
    const size_t at = (used_ + 255) & ~(size_t) 255;
    if (at + n > size_) return nullptr;
    used_ = at + n;
    return base_ + at;
}

int Geometry::gdn_layers() const { return (int) std::count(kinds.begin(), kinds.end(), Mixer::Gdn); }
int Geometry::attn_layers() const { return (int) std::count(kinds.begin(), kinds.end(), Mixer::Attention); }

std::string Geometry::check() const {
    if ((int) kinds.size() != n_layers || n_layers <= 0) return "the layer kinds do not cover the layers";
    if (n_embd % 256 || n_ff % 256) return "widths must be whole 256-value blocks";
    if (n_vocab <= 0) return "the vocabulary must be positive";
    if (head_rows != 0 && head_rows < n_vocab) return "the output head has fewer rows than the vocabulary";
    if (!attn_window.empty() && (int) attn_window.size() != n_layers) return "attention windows do not cover the layers";
    if (!no_rope.empty() && (int) no_rope.size() != n_layers) return "no_rope flags do not cover the layers";
    if (attn_layers() > 0) {
        if (head_dim != 128 && head_dim != 256) return "attention heads must be 128 or 256 wide";
        if (n_kv <= 0 || n_head % n_kv || n_head / n_kv > kernels::kGqaMaxGroup) return "attention head grouping not supported";
        if (rope.rot <= 0 || rope.rot > head_dim || rope.rot % 2 || rope.rot / 2 > 64) return "rotary width not supported";
        if (!kv_formats.empty() && (int) kv_formats.size() != attn_layers()) return "per-layer KV formats do not cover the attention layers";
    }
    for (int w : attn_window)
        if (w < 0) return "an attention window is negative";
    for (uint8_t f : kv_formats)
        if (f > 4) return "a per-layer KV format is not supported";
    if (moe_experts > 0 && (moe_used <= 0 || moe_used > moe_experts || moe_used > 16 || moe_experts > 512 || moe_ff % 64 || n_embd % 64))
        return "routed experts: used 1-16 of at most 512, widths in 64-value blocks";
    if (gdn_layers() > 0) {
        if (!kernels::gdn_prompt_supported(gdn_state, gdn_k_heads, gdn_v_heads, gdn_conv)) return "GDN geometry not supported";
        if (!kernels::dec_gdn_rec_supported(n_embd)) return "GDN window kernel not built for this width";
    }
    return {};
}

namespace {

// bytes of the decode window's scratch
// the block drafter's rows in the window scratch
size_t block_scratch_floats(const Geometry& g, const BlockDrafter& bd) {
    if (!bd.present) return 0;
    const size_t W = kBatch, AQ = (size_t) bd.n_head * bd.head_dim, KV = (size_t) bd.n_kv * bd.head_dim;
    return W * (3 * AQ + 2 * KV + bd.layers[0].conv_a.rows + g.n_embd + kernels::kLogprobStride + bd.rank + 3) +
           kernels::gqa_decode_scratch_floats(bd.window + 256, kBatch, bd.n_head, bd.head_dim) + 64 * 64;
}

int64_t widest_input(const Geometry& g) {
    const size_t AQ = (size_t) g.n_head * g.head_dim;
    return (int64_t) std::max<size_t>({(size_t) g.n_embd, (size_t) g.n_ff, (size_t) g.value_width(), AQ, 2 * (size_t) g.n_embd});
}
// a window's activation buffers for the widest input: the window gemm's bf16 rows, MMQ's q8_1 rows
size_t act_slot(const Geometry& g) {
    return (kernels::wgemm::act_bytes(widest_input(g)) * (kBatch / kernels::wgemm::kRows) + 255) / 256 * 256;
}
size_t q8_slot(const Geometry& g) { return (prefill::mmq::q8_bytes(kBatch, widest_input(g)) + 255) / 256 * 256; }

// The window gemm's split-K workspace for every call a window makes (forward.cpp): the groups and each matrix alone, in
// either format (a superset is harmless).
void wgemm_need(const Geometry& g, size_t& partial, size_t& tickets) {
    namespace wg = kernels::wgemm;
    const int64_t H = g.n_embd, AQ = (int64_t) g.n_head * g.head_dim, KV = (int64_t) g.n_kv * g.head_dim;
    const int64_t C = g.conv_channels(), VD = g.value_width(), F = g.n_ff;
    struct Shape {
        int64_t rows[wg::kMaxMatrices];
        int n;
        int64_t K;
        wg::Epilogue epi;
    };
    std::vector<Shape> shapes = {{{2 * AQ, KV, KV}, 3, H, wg::Epilogue::Store}, {{2 * AQ}, 1, H, wg::Epilogue::Store},
                                 {{AQ, KV, KV, AQ}, 4, H, wg::Epilogue::Store},
                                 {{AQ, KV, KV}, 3, H, wg::Epilogue::Store},   {{AQ}, 1, H, wg::Epilogue::Store},
                                 {{KV}, 1, H, wg::Epilogue::Store},          {{H}, 1, AQ, wg::Epilogue::Add},
                                 {{H}, 1, AQ, wg::Epilogue::Store},          {{F, F}, 2, H, wg::Epilogue::SwiGLU},
                                 {{F}, 1, H, wg::Epilogue::Store},           {{H}, 1, F, wg::Epilogue::Add},
                                 {{head_rows_of(g)}, 1, H, wg::Epilogue::Store}, {{256}, 1, H, wg::Epilogue::Store},
                                 {{kDraftVocab}, 1, H, wg::Epilogue::Store}};   // selector rank and draft head rows
    if (g.gdn_layers() > 0) {
        shapes.push_back({{C, VD}, 2, H, wg::Epilogue::Store});
        shapes.push_back({{C}, 1, H, wg::Epilogue::Store});
        shapes.push_back({{VD}, 1, H, wg::Epilogue::Store});
        shapes.push_back({{H}, 1, VD, wg::Epilogue::Add});
    }
    partial = tickets = 0;
    for (const Shape& sh : shapes)
        for (const wg::Format f : {wg::Format::F8, wg::Format::Nvfp4, wg::Format::Bf16}) {
            if (sh.K <= 0 || sh.K % 256 != 0) continue;
            wg::Call c;
            c.fmt = f;
            c.K = sh.K;
            c.n = sh.n;
            c.epi = sh.epi;
            bool ok = true;
            for (int i = 0; i < sh.n; ++i) {
                c.m[i].rows = sh.rows[i];
                ok = ok && sh.rows[i] > 0 && (f == wg::Format::F8 || sh.rows[i] % 128 == 0);
            }
            if (!ok || (f != wg::Format::Nvfp4 && sh.epi == wg::Epilogue::SwiGLU)) continue;
            size_t p, t;
            wg::workspace_need(c, p, t);
            partial = std::max(partial, p * (kBatch / wg::kRows));   // a batch window's row groups each have their own part
            tickets = std::max(tickets, t * (kBatch / wg::kRows));
        }
}

size_t window_bytes(const Geometry& g, const BlockDrafter& bd, int64_t max_context) {
    const size_t W = kBatch, H = (size_t) g.n_embd, AQ = (size_t) g.n_head * g.head_dim;
    size_t f = 4 * W * H + W * g.value_width() + W * (2 * AQ + 2 * (size_t) g.n_kv * g.head_dim + 3 * AQ) + 3 * W * g.n_ff;
    if (g.attn_layers() > 0) f += kernels::gqa_decode_scratch_floats(max_context, kBatch, g.n_head, g.head_dim);
    f += W * (2 * (size_t) g.conv_channels() + 2 * (size_t) g.gdn_v_heads) + (sizeof(BatchTable) + 3) / 4;
    f += (size_t) g.gdn_layers() * W * (2 * (size_t) g.conv_channels() + 2 * (size_t) g.gdn_v_heads);   // the rows until their commit
    f += W * 2 * H + kernels::row_logprobs_scratch_floats(kBatch, g.n_vocab) + W * g.value_width() +
         W * (size_t) head_rows_of(g) + W * kernels::kLogprobStride;
    f += block_scratch_floats(g, bd);
    size_t wp, wt;
    wgemm_need(g, wp, wt);
    return f * 4 + 2 * act_slot(g) + q8_slot(g) + (wp + wt + 1) * 4 + W * 4 * 6 + 76 * 256;
}

size_t chunk_bytes(const Geometry& g, size_t T = kChunk, int64_t max_context = 0) {
    const size_t H = (size_t) g.n_embd, AQ = (size_t) g.n_head * g.head_dim, C = (size_t) g.conv_channels();
    const size_t VD = (size_t) g.value_width(), HV = (size_t) g.gdn_v_heads;
    const size_t widest = std::max<size_t>({H, (size_t) g.n_ff, VD, AQ});
    size_t wp = 1, wt = 1;
    wgemm_need(g, wp, wt);
    const size_t wgemm_ws = kernels::wgemm::act_bytes(widest) +
                            std::max<size_t>(wp, 1) * sizeof(float) +
                            std::max<size_t>(wt, 1) * sizeof(int32_t) + 3 * 256;
    const size_t keep = 6 * T * H * 4 + H * 4 +
                        std::max(prefill::mmq::q8_bytes(T, (int64_t) widest), prefill::fp8::act_bytes(T, (int64_t) widest)) +
                        prefill::fp4_dense::act_bytes((int64_t) T, (int64_t) widest) + wgemm_ws + 2 * T * 4 + 5 * 256;
    const size_t gdn = g.gdn_layers() ? (2 * T * C + 3 * T * VD + 4 * T * HV) * 4 + kernels::gdn_work_bytes(T, HV) : 0;
    const size_t attn_qk = (size_t) std::max<int64_t>(kernels::gqa_prompt_split_floats((int64_t) T, g.n_head, kAttnSplits),
                                                      kernels::gqa_decode_scratch_floats(max_context > 0 ? max_context : 4096, 32, g.n_head, g.head_dim));
    const size_t attn = g.attn_layers() ? T * (2 * AQ + 2 * (size_t) g.n_kv * g.head_dim + 4 * AQ) * 4 + attn_qk * 4 : 0;
    const size_t ffn = 3 * T * g.n_ff * 4;
    return keep + std::max({gdn, attn, ffn}) + T * 4 * 6 + 32 * 256;
}

}  // namespace

namespace {
// The block drafter as decode windows run it, on the window gemm: q, o, gate, up and down rounded to NVFP4 planes in place
// and the convolutions repacked to Q8 planes in place (prompt chunks never read them); k and v (NVFP4) and the feature
// projection (Q8 planes), which prompt chunks read as blocks, get copies.  Then the window gemm's workspace grows to its
// calls if they need more.
bool decode_drafter(Model& m, std::string& err) {
    m.bd_dec = m.w.dflash;
    BlockDrafter& bd = m.bd_dec;
    if (!bd.present || m.o.drafter != Drafter::Block) return true;
    // the memory and the new forms now (later sizing sees them); the kernels that make them once the weights have landed
    // (attach_drafter), in this order, through one scratch buffer of the largest matrix
    std::vector<std::function<bool(void*)>>& steps = m.drafter_steps;
    size_t& tmp_bytes = m.drafter_tmp;
    auto q8 = [](const Linear& l) { return l.type == 8 && l.cols % 256 == 0 && l.rows > 0; };
    auto bytes = [](const Linear& l) { return (size_t) l.rows * (size_t) l.cols / 32 * 34; };
    auto in_place = [&](Linear& l) -> bool {
        if (!q8(l)) return true;
        const size_t n = bytes(l);
        tmp_bytes = std::max(tmp_bytes, n);
        void* w = const_cast<void*>(l.w);
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void* tmp) {
            if (moengine::core::device_copy(tmp, w, n, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
            kernels::wgemm::q8_planes(tmp, rows, cols, w, nullptr);
            return cudaDeviceSynchronize() == cudaSuccess;  // sync-ok: model load
        });
        l.type = kTypeQ8P;
        return true;
    };
    auto copy = [&](Linear& l) -> bool {
        if (!q8(l)) return true;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes(l)) != cudaSuccess) return false;
        m.owned.push_back(p);
        const void* w = l.w;
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void*) {
            kernels::wgemm::q8_planes(w, rows, cols, p, nullptr);
            return true;
        });
        l.w = p;
        l.type = kTypeQ8P;
        return true;
    };
    // The drafter's big products (gate, up, down, q, o) in NVFP4 planes, rounded from its Q8_0 at load: the drafts' precision
    // only (every draft is verified exactly, so the output does not change); about half the bytes a pass reads.
    auto to_fp4 = [&](Linear& l) -> bool {
        if (!q8(l) || !kernels::nvfp4p::fits(l.rows, l.cols)) return in_place(l);
        const size_t n = bytes(l);
        tmp_bytes = std::max(tmp_bytes, n);
        void* sc = nullptr;
        if (cudaMalloc(&sc, 16) != cudaSuccess) return false;
        m.owned.push_back(sc);
        void* w = const_cast<void*>(l.w);
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void* tmp) {
            if (moengine::core::device_copy(tmp, w, n, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
            kernels::nvfp4p::from_q8(tmp, rows, cols, w, (float*) sc, nullptr);
            return cudaDeviceSynchronize() == cudaSuccess;  // sync-ok: model load
        });
        l.scale = (const float*) sc;
        l.type = kTypeNvfp4Planes;
        return true;
    };
    bool ok = true;
    for (BlockDrafter::Layer& D : bd.layers) {
        for (Linear* l : {&D.gate, &D.up, &D.down, &D.q, &D.o}) ok = ok && to_fp4(*l);
        for (Linear* l : {&D.conv_a, &D.conv_f}) ok = ok && in_place(*l);
        if (kernels::nvfp4p::fits(D.k.rows, D.k.cols) && kernels::nvfp4p::fits(D.v.rows, D.v.cols)) {
            // k and v as NVFP4 copies (prompt chunks read their blocks), so q, k and v stay one call
            for (Linear* l : {&D.k, &D.v}) {
                if (!q8(*l)) continue;   // already in a window-gemm form (prequantized NVFP4 planes / BF16)
                void* p = nullptr;
                void* sc = nullptr;
                if (cudaMalloc(&p, kernels::nvfp4p::bytes(l->rows, l->cols)) != cudaSuccess ||
                    cudaMalloc(&sc, 16) != cudaSuccess) {
                    ok = false;
                    break;
                }
                m.owned.push_back(p);
                m.owned.push_back(sc);
                const void* w = l->w;
                const int rows = l->rows, cols = l->cols;
                steps.push_back([=](void*) {
                    kernels::nvfp4p::from_q8(w, rows, cols, p, (float*) sc, nullptr);
                    return true;
                });
                l->w = p;
                l->scale = (const float*) sc;
                l->type = kTypeNvfp4Planes;
            }
        } else {
            ok = ok && copy(D.k) && copy(D.v);
        }
    }
    for (Linear& l : bd.fc) ok = ok && copy(l);
    if (!ok) {
        err = m.o.arch + ": laying out the block drafter for decode windows failed";
        return false;
    }
    // the workspace for the drafter's calls (each matrix, q + k + v, k + v)
    namespace wg = kernels::wgemm;
    size_t need_p = m.ws.w8.partial_floats, need_t = m.ws.w8.tickets_n;
    auto need = [&](std::initializer_list<const Linear*> ls) {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.n = 0;
        for (const Linear* l : ls) {
            if (l->type != kTypeQ8P && l->type != kTypeNvfp4Planes && l->type != kTypeNvfp4PlanesW4A16 &&
                l->type != kTypeBf16)
                return;
            c.fmt = l->type == kTypeQ8P ? wg::Format::Q8
                    : l->type == kTypeBf16 ? wg::Format::Bf16
                                           : wg::Format::Nvfp4;
            c.K = l->cols;
            c.m[c.n++].rows = l->rows;
        }
        if (ls.size() == 2 && c.fmt == wg::Format::Nvfp4) c.epi = wg::Epilogue::SwiGLU;   // the FFN pair
        size_t p, t;
        wg::workspace_need(c, p, t);
        need_p = std::max(need_p, p);
        need_t = std::max(need_t, t);
    };
    for (const BlockDrafter::Layer& D : bd.layers) {
        for (const Linear* l : {&D.q, &D.k, &D.v, &D.o, &D.gate, &D.up, &D.down, &D.conv_a, &D.conv_f}) need({l});
        need({&D.q, &D.k, &D.v});
        need({&D.k, &D.v});
        need({&D.gate, &D.up});
    }
    for (const Linear& l : bd.fc) need({&l});
    if (need_p > m.ws.w8.partial_floats || need_t > m.ws.w8.tickets_n) {
        void *p = nullptr, *t = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(need_p, 1) * 4) != cudaSuccess || cudaMalloc(&t, need_t * 4) != cudaSuccess ||
            cudaMemset(t, 0, need_t * 4) != cudaSuccess) {
            err = m.o.arch + ": out of device memory for the drafter's workspace";
            return false;
        }
        m.owned.push_back(p);
        m.owned.push_back(t);
        m.ws.w8.partial = (float*) p;
        m.ws.w8.tickets = (int32_t*) t;
        m.ws.w8.partial_floats = need_p;
        m.ws.w8.tickets_n = need_t;
    }
    return true;
}

}  // namespace

bool attach_drafter(Model& m, std::string& err) {
    if (m.drafter_steps.empty()) return true;
    void* tmp = nullptr;
    bool ok = m.drafter_tmp == 0 || cudaMalloc(&tmp, m.drafter_tmp) == cudaSuccess;
    for (const auto& step : m.drafter_steps) ok = ok && step(tmp);
    if (tmp) cudaFree(tmp);
    m.drafter_steps.clear();
    if (!ok || cudaDeviceSynchronize() != cudaSuccess) {  // sync-ok: model load
        err = m.o.arch + ": laying out the block drafter for decode windows failed";
        return false;
    }
    return true;
}

namespace {
}  // namespace

void centered_norm_weights(float* w, int64_t n) {
    for (int64_t i = 0; i < n; ++i) w[i] += 1.0f;
}

int64_t resident_cells(int64_t max_context, int64_t kv_resident) {
    return kv_resident > 0 && kv_resident < max_context ? kv_resident : max_context;
}

uint64_t shared_bytes(const Geometry& g, int64_t max_context, int kv, int64_t kv_resident) {
    uint64_t stage = 0;
    int ai = 0;
    for (int il = 0; il < g.n_layers; ++il) {
        if (g.kinds[(size_t) il] != Mixer::Attention) continue;
        const int fmt = !g.kv_formats.empty() && (size_t) ai < g.kv_formats.size() ? g.kv_formats[(size_t) ai] : kv;
        const int64_t cap = layer_kv_cap(g, il, max_context);
        const int64_t far = cap - resident_cells(cap, kv_resident);
        stage += (uint64_t) far * kv_cell_bytes(g, fmt);
        ++ai;
    }
    const uint64_t kv8 = g.kv_formats.empty() && g.attn_layers() > 0 && kv == 2 ? (uint64_t) max_context * kv_cell_bytes(g, 1) : 0;
    return window_bytes(g, BlockDrafter{}, max_context) + chunk_bytes(g, kMinChunk, max_context) + stage + kv8 + (512ull << 20);
}

uint64_t session_host_bytes(const Geometry& g, int64_t max_context, int kv, int64_t kv_resident) {
    uint64_t total = 0;
    int ai = 0;
    for (int il = 0; il < g.n_layers; ++il) {
        if (g.kinds[(size_t) il] != Mixer::Attention) continue;
        const int fmt = !g.kv_formats.empty() && (size_t) ai < g.kv_formats.size() ? g.kv_formats[(size_t) ai] : kv;
        const int64_t cap = layer_kv_cap(g, il, max_context);
        const int64_t far = cap - resident_cells(cap, kv_resident);
        total += (uint64_t) far * kv_cell_bytes(g, fmt);
        ++ai;
    }
    return total;
}

uint64_t session_layer_bytes(const Geometry& g, int il, int64_t max_context, int kv, int64_t kv_resident) {
    if (g.kinds[(size_t) il] == Mixer::Gdn) {
        const uint64_t C = (uint64_t) g.conv_channels();
        return 2 * ((uint64_t) g.gdn_state * g.gdn_v_heads * g.gdn_state + C * 3) * 4;
    }
    int ai = -1;
    for (int j = 0; j <= il; ++j)
        if (g.kinds[(size_t) j] == Mixer::Attention) ++ai;
    if (!g.kv_formats.empty()) kv = (size_t) ai < g.kv_formats.size() ? g.kv_formats[(size_t) ai] : 0;
    const int64_t cap = layer_kv_cap(g, il, max_context);
    return (uint64_t) resident_cells(cap, kv_resident) * kv_cell_bytes(g, kv) + 4 * 256;
}

uint64_t session_bytes(const Geometry& g, int64_t max_context, bool mtp, int kv, int64_t kv_resident, int lb, int le) {
    uint64_t b = 64 * 256;
    for (int il = lb; il < (le > 0 ? le : g.n_layers); ++il) b += session_layer_bytes(g, il, max_context, kv, kv_resident);
    if (lb > 0) return b;
    const uint64_t drafter = mtp ? (uint64_t) max_context * kv_cell_bytes(g, 0) + ((uint64_t) (kWindow + 3) * g.n_embd + (uint64_t) kWindow * 64) * 4
                                 : 0;
    return b + drafter + (uint64_t) kWindow * g.n_vocab * 4;
}

uint64_t block_session_bytes(const Geometry& g, const BlockDrafter& bd) {
    if (!bd.present) return 0;
    return bd.layers.size() * 2 * (uint64_t) (bd.window + 256) * bd.n_kv * bd.head_dim * 2 + (uint64_t) kWindow * (g.n_embd * 4 + 16) +
           64 * 256;
}

model::SplitSpec split_spec(const Geometry& g, const Options& o, const BlockDrafter& bd, const std::vector<uint64_t>& layer_weights,
                            uint64_t main_weights, int n_cards) {
    model::SplitSpec s;
    const bool mtp = o.drafter == Drafter::Mtp;
    // with the KV pool one conversation of the whole context counts: the slots beside it are made as the pool allows
    const uint64_t slots = o.kv_pool ? 1 : (uint64_t) std::max(o.sessions, 1);
    uint64_t layers = 0;
    for (int il = 0; il < g.n_layers; ++il) {
        const uint64_t per_slot = session_layer_bytes(g, il, o.max_context, o.kv_format(), o.kv_resident); // (upper bound)
        s.layer.push_back((il < (int) layer_weights.size() ? layer_weights[(size_t) il] : 0) + slots * per_slot);
        layers += per_slot;
    }
    const uint64_t slot_rest = session_bytes(g, o.max_context, mtp, o.kv_format(), o.kv_resident) - layers +
                               (o.drafter == Drafter::Block ? block_session_bytes(g, bd) : 0);
    const uint64_t scratch = shared_bytes(g, o.max_context, o.kv_format(), o.kv_resident);
    const uint64_t later = scratch + 2ull * kChunk * g.n_embd * 2;   // a later card: its scratch and the landing residuals
    s.fixed.assign((size_t) std::max(n_cards, 2), later);
    s.fixed[0] = main_weights + scratch + slots * slot_rest + stage_main_bytes(g, bd);
    return s;
}

Model::~Model() {
    const core::OnDevice on(dev);
    if (pre_stream) cudaStreamDestroy(pre_stream);
    if (clear_stream) cudaStreamDestroy(clear_stream);
    if (pre_in) cudaEventDestroy(pre_in);
    if (pre_out) cudaEventDestroy(pre_out);
    for (cudaEvent_t e : pace)
        if (e) cudaEventDestroy(e);
    if (gate_side) cudaStreamDestroy(gate_side);
    if (gate_fork) cudaEventDestroy(gate_fork);
    if (gate_join) cudaEventDestroy(gate_join);
    if (ffn_side) cudaStreamDestroy(ffn_side);
    if (ffn_fork) cudaEventDestroy(ffn_fork);
    if (ffn_join) cudaEventDestroy(ffn_join);
    if (stage_side) cudaStreamDestroy(stage_side);
    if (stage_free) cudaEventDestroy(stage_free);
    if (stage_ready) cudaEventDestroy(stage_ready);
    if (host_copy_stream) cudaStreamDestroy(host_copy_stream);
    for (int k = 0; k < kHostStageSlots; ++k) {
        if (host_copy_ready[k]) cudaEventDestroy(host_copy_ready[k]);
        if (host_copy_done[k]) cudaEventDestroy(host_copy_done[k]);
    }
    for (void* p : owned) cudaFree(p);
    vision_detach();
    if (ws_done) cudaEventDestroy(ws_done);
    for (cudaEvent_t e : commit_ev)
        if (e) cudaEventDestroy(e);
}

bool Model::vision_attach(int tokens, std::string& err) {
    if (!encoder) {
        err = o.arch + ": started without --vision";
        return false;
    }
    const size_t need = encoder->arena_bytes(tokens);
    if (enc_arena && enc_bytes >= need) return true;
    vision_detach();
    if (cudaMalloc(&enc_arena, need) != cudaSuccess) {
        cudaGetLastError();
        enc_arena = nullptr;
        err = o.arch + ": no device memory for the image encoder (" + std::to_string((unsigned long long) (need >> 20)) + " MiB)";
        return false;
    }
    enc_bytes = need;
    if (!encoder->attach(enc_arena, enc_bytes, tokens, err)) {
        vision_detach();
        return false;
    }
    return true;
}

void Model::vision_detach() {
    if (!enc_arena) return;
    if (encoder) encoder->detach();
    cudaFree(enc_arena);
    enc_arena = nullptr;
    enc_bytes = 0;
}

// A routed-expert model's dense matrices (Q8_0 blocks, which prompt chunks read through MMQ) as Q8 planes on the window gemm for
// decode windows, which it reads in a fraction of MMQ's time: copies, made once the weights have landed (attach_drafter).  Other
// models read the weights as they are.
namespace {
bool decode_planes(Model& m, std::string& err) {
    if (m.g.moe_experts > 0) {   // each routed-expert layer's blob addresses, for the decode windows' expert plans
        const size_t E = (size_t) m.g.moe_experts, blob = kernels::moe::blob_bytes(m.g.n_embd, m.g.moe_ff);
        auto table = [&](Layer& L) {
            if (!L.experts) return true;
            std::vector<unsigned long long> t(E);
            for (size_t e = 0; e < E; ++e) t[e] = (unsigned long long) (uintptr_t) (L.experts + e * blob);
            void* p = nullptr;
            if (cudaMalloc(&p, E * 8) != cudaSuccess || cudaMemcpy(p, t.data(), E * 8, cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: model load
                if (p) cudaFree(p);
                return false;
            }
            m.owned.push_back(p);
            L.expert_blobs = (const unsigned long long*) p;
            return true;
        };
        bool ok = true;
        for (Layer& L : m.w.layers) ok = ok && table(L);
        if (m.w.mtp.present) ok = ok && table(m.w.mtp.layer);
        if (!ok) {
            err = m.o.arch + ": out of device memory for the experts' tables";
            return false;
        }
    }
    m.wd = m.w;
    if (m.g.moe_experts <= 0) return true;
    namespace wg = kernels::wgemm;
    std::vector<std::function<bool(void*)>>& steps = m.drafter_steps;
    bool ok = true;
    auto conv = [&](Linear& l) {
        if (!l.w || l.type != 8 || l.cols % 256 != 0 || l.rows <= 0) return;
        const size_t n = (size_t) l.rows * (size_t) l.cols / 32 * 34;
        void* p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) {
            ok = false;
            return;
        }
        m.owned.push_back(p);
        const void* w = l.w;
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void*) {
            kernels::wgemm::q8_planes(w, rows, cols, p, nullptr);
            return true;
        });
        l.w = p;
        l.type = kTypeQ8P;
    };
    auto layer = [&](Layer& L) {
        for (Linear* l : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) conv(*l);
    };
    for (Layer& L : m.wd.layers) layer(L);
    if (m.o.drafter == Drafter::Mtp) {
        conv(m.wd.mtp.fc);
        layer(m.wd.mtp.layer);
        // the drafter's head rows from the F8 head as NVFP4 planes: the drafts' precision only (every draft is verified
        // exactly, so the output does not change); a bit over half the bytes each draft step's head reads
        const Linear& hd = m.w.head;
        const int64_t nv = mtp_vocab(m);
        if (hd.type == kTypeF8 && hd.row_scales && nv < m.g.n_vocab && kernels::nvfp4p::fits(nv, hd.cols)) {
            void *p = nullptr, *sc = nullptr;
            if (cudaMalloc(&p, kernels::nvfp4p::bytes(nv, hd.cols)) != cudaSuccess || cudaMalloc(&sc, 16) != cudaSuccess) {
                if (p) cudaFree(p);
                err = m.o.arch + ": out of device memory for the drafter's head";
                return false;
            }
            m.owned.push_back(p);
            m.owned.push_back(sc);
            const void* w = hd.w;
            const float* rs = hd.row_scales;
            const int64_t cols = hd.cols;
            steps.push_back([=](void*) {
                kernels::nvfp4p::from_f8(w, rs, nv, cols, p, (float*) sc, nullptr);
                return true;
            });
            m.mtp_head = hd;
            m.mtp_head.w = p;
            m.mtp_head.rows = nv;
            m.mtp_head.type = kTypeNvfp4Planes;
            m.mtp_head.scale = (const float*) sc;
            m.mtp_head.row_scales = nullptr;
        }
    }
    // the window gemm's workspace for these calls (each matrix alone and the groups a layer runs together)
    size_t need_p = m.ws.w8.partial_floats, need_t = m.ws.w8.tickets_n;
    auto need = [&](std::initializer_list<const Linear*> ls) {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.n = 0;
        for (const Linear* l : ls) {
            if (l->type != kTypeQ8P) return;
            c.K = l->cols;
            c.m[c.n++].rows = l->rows;
        }
        size_t p, t;
        wg::workspace_need(c, p, t);
        need_p = std::max(need_p, p);
        need_t = std::max(need_t, t);
    };
    auto needs = [&](const Layer& L) {
        for (const Linear* l : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) need({l});
        need({&L.qkv, &L.z});
        need({&L.q, &L.k, &L.v});
        need({&L.gate, &L.up});
    };
    for (const Layer& L : m.wd.layers) needs(L);
    if (m.o.drafter == Drafter::Mtp) {
        need({&m.wd.mtp.fc});
        needs(m.wd.mtp.layer);
    }
    if (m.mtp_head.w) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = m.mtp_head.cols;
        c.m[0].rows = m.mtp_head.rows;
        size_t p, t;
        wg::workspace_need(c, p, t);
        need_p = std::max(need_p, p);
        need_t = std::max(need_t, t);
    }
    if (need_p > m.ws.w8.partial_floats || need_t > m.ws.w8.tickets_n) {
        void *p = nullptr, *t = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(need_p, 1) * 4) != cudaSuccess || cudaMalloc(&t, need_t * 4) != cudaSuccess ||
            cudaMemset(t, 0, need_t * 4) != cudaSuccess) {
            err = m.o.arch + ": out of device memory for the decode windows' workspace";
            return false;
        }
        m.owned.push_back(p);
        m.owned.push_back(t);
        m.ws.w8.partial = (float*) p;
        m.ws.w8.tickets = (int32_t*) t;
        m.ws.w8.partial_floats = need_p;
        m.ws.w8.tickets_n = need_t;
    }
    if (!ok) err = m.o.arch + ": out of device memory for the decode windows' Q8 planes";
    return ok;
}
}  // namespace

bool Model::ready_products(std::string& err) {
    mmq = std::make_unique<prefill::mmq::Context>();
    mmq_chunk = std::make_unique<prefill::mmq::Context>();
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&pre_stream, cudaStreamNonBlocking, hi) != cudaSuccess ||
        cudaStreamCreateWithPriority(&clear_stream, cudaStreamNonBlocking, hi) != cudaSuccess ||
        cudaEventCreateWithFlags(&pre_in, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pre_out, cudaEventDisableTiming) != cudaSuccess) {
        err = o.arch + ": creating the prompt stream failed";
        return false;
    }
    for (cudaEvent_t& e : pace)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = o.arch + ": creating the prompt stream failed";
            return false;
        }
    std::vector<const Layer*> all;
    for (const Layer& L : w.layers) all.push_back(&L);
    if (o.drafter == Drafter::Mtp) all.push_back(&w.mtp.layer);
    std::vector<const Linear*> ls = {&w.head};
    if (o.drafter == Drafter::Mtp) ls.push_back(&w.mtp.fc);
    if (o.drafter == Drafter::Block) {
        for (const Linear& l : w.dflash.fc) ls.push_back(&l);
        for (const BlockDrafter::Layer& D : w.dflash.layers)
            for (const Linear* l : {&D.q, &D.k, &D.v, &D.o, &D.gate, &D.up, &D.down, &D.conv_a, &D.conv_f})
                if (l->w) ls.push_back(l);
    }
    for (const Layer* Lp : all)
        for (const Linear* l : {&Lp->qkv, &Lp->z, &Lp->out, &Lp->q, &Lp->k, &Lp->v, &Lp->o, &Lp->attn_gate, &Lp->gate, &Lp->up, &Lp->down})
            if (l->w) ls.push_back(l);
    bool has_plugin_opaque = false;
    for (const Linear* l : ls) {
        if (l->type == kTypePluginOpaque) {
            has_plugin_opaque = true;
            continue;   // Tier-2 plugin linear_group, not MMQ
        }
        if (l->type == kTypeF8 || l->type == kTypeNvfp4Planes || l->type == kTypeNvfp4PlanesW4A16 ||
            l->type == kTypeBf16 || l->type == kTypeQ8P)
            continue;   // the window gemm's, not MMQ's
        if (!prefill::mmq::fits(l->type, l->rows)) {
            err = o.arch + ": the products have no tile for a " + std::to_string(l->rows) + "-row matrix";
            return false;
        }
        prefill::mmq::load(l->type, l->rows);
    }
    if (has_plugin_opaque && (!plugin_exec || !plugin_exec->has_linear_group())) {
        err = o.arch + ": opaque plugin projection requires a bound FormatPluginVTable with linear_group";
        return false;
    }
    if (plugin_exec && plugin_exec->bound()) {
        if (!plugin_exec->warmup(pre_stream, err)) return false;
    }
    return true;
}

bool Model::ensure_chunk(std::string& err) {
    if (chunk_ready) return true;
    const Geometry& gg = g;
    // The full chunk, or on one card short of memory a smaller one, halved while its workspaces do not fit or leave less
    // than kChunkHeadroom for the decode windows' graphs. The layer and prompt splits size their hand-offs by kChunk.
    int rows = kChunk;
    for (;;) {
        const bool fits = pre_arena.reserve(chunk_bytes(gg, (size_t) rows, o.max_context));
        const bool fixed = split || prompt_split || rows <= kMinChunk;
        size_t free_b = 0, total_b = 0;
        if (fits && (fixed || (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= kChunkHeadroom))) break;
        if (fixed) {
            err = o.arch + ": out of device memory for the prompt workspaces";
            return false;
        }
        pre_arena.reserve(0);
        rows /= 2;
    }
    if (rows < kChunk)
        moengine::log::info("moengine dense", "%s: prompt chunks of %d tokens (the device is short of memory for %d)", o.arch.c_str(),
                          rows, kChunk);
    chunk = rows;
    const size_t T = (size_t) rows, H = (size_t) gg.n_embd, AQ = (size_t) gg.n_head * gg.head_dim, C = (size_t) gg.conv_channels();
    const size_t VD = (size_t) gg.value_width(), HV = (size_t) gg.gdn_v_heads, KV = (size_t) gg.n_kv * gg.head_dim;
    const size_t widest = std::max<size_t>({H, (size_t) gg.n_ff, VD, AQ});
    ChunkScratch& b = cs;
    b.x = pre_arena.take<float>(T * H);
    b.xn = pre_arena.take<float>(T * H);
    b.tmp = pre_arena.take<float>(T * H);
    b.xq = pre_arena.take_bytes(std::max(prefill::mmq::q8_bytes(T, (int64_t) widest), prefill::fp8::act_bytes(T, (int64_t) widest)));
    b.tok = pre_arena.take<int32_t>(T);
    b.pos = pre_arena.take<int32_t>(3 * T);
    b.iota = pre_arena.take<int32_t>(T);
    b.bounds = pre_arena.take<int32_t>(2);
    if (o.drafter == Drafter::Mtp) {
        b.cat = pre_arena.take<float>(T * H);
        b.hn = pre_arena.take<float>((T + 1) * H);
    }
    if (o.drafter == Drafter::Block) b.dacc = pre_arena.take<float>(T * H);
    // the FP4 activations (fp4_dense) of the widest product input and their token scales
    b.a4 = pre_arena.take_bytes(prefill::fp4_dense::act_bytes((int64_t) T, (int64_t) widest));
    b.gs = pre_arena.take<float>(T);
    b.hmax = pre_arena.take<float>(T);
    {
        size_t wp = 1, wt = 1;
        wgemm_need(gg, wp, wt);
        b.wact = pre_arena.take_bytes(kernels::wgemm::act_bytes(widest));
        b.wpart = pre_arena.take<float>(std::max<size_t>(wp, 1));
        b.wtick = pre_arena.take<int32_t>(std::max<size_t>(wt, 1));
        b.wpart_n = std::max<size_t>(wp, 1);
        b.wtick_n = std::max<size_t>(wt, 1);
    }
    const size_t phase = pre_arena.mark();
    if (gg.gdn_layers()) {
        b.qkv = pre_arena.take<float>(T * C);
        b.hc = pre_arena.take<float>(T * C);
        b.z = pre_arena.take<float>(T * VD);
        b.y = pre_arena.take<float>(T * VD);
        b.yn = pre_arena.take<float>(T * VD);
        b.gate = pre_arena.take<float>(T * HV);
        b.beta = pre_arena.take<float>(T * HV);
        b.ab = pre_arena.take<float>(T * 2 * HV);
        b.work = pre_arena.take_bytes(kernels::gdn_work_bytes(T, HV));
        pre_arena.rewind(phase);
    }
    if (gg.attn_layers()) {
        b.qfull = pre_arena.take<float>(T * 2 * AQ);
        b.k = pre_arena.take<float>(T * KV);
        b.v = pre_arena.take<float>(T * KV);
        b.qo = pre_arena.take<float>(T * AQ);
        b.ao = pre_arena.take<float>(T * AQ);
        b.ag = pre_arena.take<float>(T * AQ);
        b.attn_gate_proj = pre_arena.take<float>(T * AQ);
        const size_t attn_qk = std::max<size_t>(kernels::gqa_prompt_split_floats((int64_t) T, gg.n_head, kAttnSplits),
                                                kernels::gqa_decode_scratch_floats(o.max_context, kernels::kGqaMaxWindow, gg.n_head, gg.head_dim));
        b.attn_split = pre_arena.take<float>(attn_qk);
        pre_arena.rewind(phase);
    }
    b.g = pre_arena.take<float>(T * gg.n_ff);
    b.u = pre_arena.take<float>(T * gg.n_ff);
    b.h = pre_arena.take<float>(T * gg.n_ff);
    if (!b.h || !b.x) {
        err = o.arch + ": the prompt workspaces do not fit their arena";
        return false;
    }
    prefill::mmq::iota(b.iota, (int64_t) T, nullptr);
    if (b.wtick) cudaMemset(b.wtick, 0, b.wtick_n * sizeof(int32_t));
    if (cudaDeviceSynchronize() != cudaSuccess) {  // sync-ok: model load
        err = o.arch + ": preparing the prompt kernels failed";
        return false;
    }
    chunk_ready = true;
    return true;
}

namespace {
// A routed-expert layer's scratch for R rows at a time; `grouped`: also the grouped FP4 products' buffers (a prompt chunk's).
bool moe_scratch(const Model& m, Arena& arena, MoeScratch& ms, size_t R, bool grouped) {
    const Geometry& g = m.g;
    const size_t E = (size_t) g.moe_experts, K = (size_t) g.moe_used, H = (size_t) g.n_embd;
    const size_t F = (size_t) g.moe_ff, P = R * K;
    const size_t floats = R * (E + 1) + P + P * H + (grouped ? P * 2 * F : 0);
    const size_t a4x = grouped ? prefill::fp4::token_bytes((int64_t) R, 2 * (int64_t) H) : 0;
    const size_t a4h = grouped ? prefill::fp4::a4_bytes((int64_t) P, 2 * (int64_t) F, (int) E) : 0;
    const size_t gsx = grouped ? R : 0, gsh = grouped ? prefill::fp4::scale_count((int64_t) P, (int) E) : 0;
    const size_t tile = R * H * 2 + P * F * 2 + P * 8 + (P + 3) * 4;
    if (!arena.reserve(floats * 4 + 4 * P * 4 + 3 * (E + 1) * 4 + a4x + a4h + (gsx + gsh) * 4 + tile + 22 * 256))
        return false;
    ms.logits = arena.take<float>(R * (E + 1));
    ms.idx = arena.take<int32_t>(R * K);
    ms.wgt = arena.take<float>(R * K);
    ms.y = arena.take<float>(P * H);
    if (grouped) {
        ms.gu = arena.take<float>(P * 2 * F);
        ms.a4x = arena.take_bytes(a4x);
        ms.a4h = arena.take_bytes(a4h);
        ms.gsx = arena.take<float>(gsx);
        ms.gsh = arena.take<float>(gsh);
    }
    ms.bounds = arena.take<int32_t>(E + 1);
    ms.tile_off = arena.take<int32_t>(E + 1);
    ms.blk_off = arena.take<int32_t>(E + 1);
    ms.tok = arena.take<int32_t>(P);
    ms.dst = arena.take<int32_t>(P);
    ms.exp = arena.take<int32_t>(P);
    ms.xh = arena.take<uint16_t>(R * H);
    ms.h16 = arena.take<uint16_t>(P * F);
    ms.ptr = arena.take<unsigned long long>(P);
    ms.start = arena.take<int32_t>(P + 2);
    ms.n_groups = arena.take<int32_t>(1);
    return ms.n_groups != nullptr;
}
}  // namespace

namespace {
// with the KV pool: one position's cells across the session's caches, and the device memory the pool may take now (what is
// left past the reserve, the prompt workspaces still to be placed, and a spare for what the engine allocates later: the
// batch windows' graphs, the image encoder's per-request buffers)
int global_attn_offset(const Geometry& g, int lb) {
    int ai = 0;
    for (int il = 0; il < lb && il < g.n_layers; ++il)
        if (g.kinds[(size_t) il] == Mixer::Attention) ++ai;
    return ai;
}
uint64_t pool_position_bytes(const Model& m) {
    uint64_t cells = 0;
    int ai = global_attn_offset(m.g, m.lb);
    int local_ai = 0;
    for (int il = m.lb; il < m.le; ++il) {
        if (m.g.kinds[(size_t) il] != Mixer::Attention) continue;
        // Fixed-cap sliding-window layers live in the session's fixed arena; host-offloaded global layers live in RAM;
        // only VRAM-resident full-context layers grow with position inside the VRAM KV pool.
        const bool host_layer = (size_t) local_ai < m.host_kv_layer.size() && m.host_kv_layer[(size_t) local_ai] != 0;
        if (!host_layer && layer_kv_cap(m.g, il, m.o.max_context) >= m.o.max_context)
            cells = moengine::program::saturating_add_bytes(cells, kv_cell_bytes(m.g, kv_format_of(m.g, ai, m.o)));
        ++ai;
        ++local_ai;
    }
    return moengine::program::saturating_add_bytes(cells, m.o.drafter == Drafter::Mtp ? kv_cell_bytes(m.g, 0) : 0);
}
uint64_t host_layer_position_bytes(const Model& m) {
    uint64_t cells = 0;
    int ai = global_attn_offset(m.g, m.lb);
    int local_ai = 0;
    for (int il = m.lb; il < m.le; ++il) {
        if (m.g.kinds[(size_t) il] != Mixer::Attention) continue;
        const bool host_layer = (size_t) local_ai < m.host_kv_layer.size() && m.host_kv_layer[(size_t) local_ai] != 0;
        if (host_layer)
            cells = moengine::program::saturating_add_bytes(cells, kv_cell_bytes(m.g, kv_format_of(m.g, ai, m.o)));
        ++ai;
        ++local_ai;
    }
    return cells;
}
bool alloc_host_stage_slots(Model& m, int64_t cap, int fmt, std::string& err) {
    if (cap <= 0) return true;
    const uint64_t kv_row = (uint64_t) m.g.n_kv * (uint64_t) m.g.head_dim;
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    const bool quant = kv_is_quantized_format(fmt);
    const bool f4 = fmt == 2;
    const size_t cb_raw = quant ? kernels::kv_code_bytes((size_t) kv_row, f4) * (size_t) cap : (size_t) cap * (size_t) kv_row * 2;
    const size_t sb_raw = quant ? kernels::kv_scale_bytes((size_t) kv_row, f4) * (size_t) cap : 0;
    const size_t cb_al = align256(cb_raw);
    const size_t sb_al = align256(sb_raw);
    const size_t slot_bytes = 2 * cb_al + 2 * sb_al;
    for (int s = 0; s < Model::kHostStageSlots; ++s) {
        void* p = nullptr;
        if (cudaMalloc(&p, slot_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = m.o.arch + ": out of VRAM for host KV ping-pong staging";
            return false;
        }
        m.owned.push_back(p);
        kernels::KvFar& f = m.host_stage[s];
        f = {};
        f.at = 0;
        uint8_t* ptr = static_cast<uint8_t*>(p);
        if (quant) {
            f.q8.fp4 = f4;
            f.q8.k = reinterpret_cast<int8_t*>(ptr); ptr += cb_al;
            f.q8.v = reinterpret_cast<int8_t*>(ptr); ptr += cb_al;
            f.q8.ks = reinterpret_cast<uint16_t*>(ptr); ptr += sb_al;
            f.q8.vs = reinterpret_cast<uint16_t*>(ptr);
        } else {
            f.k = reinterpret_cast<uint16_t*>(ptr); ptr += cb_al;
            f.v = reinterpret_cast<uint16_t*>(ptr);
            f.q8.bf16 = (fmt == 4);
        }
    }
    if (!m.host_copy_stream) {
        if (cudaStreamCreateWithFlags(&m.host_copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            err = m.o.arch + ": creating host KV copy stream failed";
            return false;
        }
        for (int s = 0; s < Model::kHostStageSlots; ++s) {
            if (cudaEventCreateWithFlags(&m.host_copy_ready[s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&m.host_copy_done[s], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = m.o.arch + ": creating host KV copy events failed";
                return false;
            }
        }
    }
    m.host_stage_cap = cap;
    m.host_stage_fmt = fmt;
    return true;
}
uint64_t pool_swa_fixed_bytes(const Model& m) {
    uint64_t fixed = 0;
    int ai = global_attn_offset(m.g, m.lb);
    for (int il = m.lb; il < m.le; ++il) {
        if (m.g.kinds[(size_t) il] != Mixer::Attention) continue;
        const int64_t cap = layer_kv_cap(m.g, il, m.o.max_context);
        if (cap < m.o.max_context) {
            const uint64_t cells = moengine::program::saturating_mul_bytes((uint64_t) cap,
                                                                           kv_cell_bytes(m.g, kv_format_of(m.g, ai, m.o)));
            fixed = moengine::program::saturating_add_bytes(fixed, moengine::program::saturating_add_bytes(cells, 4 * 256));
        }
        ++ai;
    }
    return fixed;
}
uint64_t pool_reserve(const Model& m, uint64_t reserve) {
    // When a runtime LoRA adapter is resident in VRAM, keep a lean 256 MiB graph/runtime spare instead of 1 GiB
    // so 20+ GiB checkpoints + ~730 MiB LoRAs still retain a full KV pool on 24 GiB cards.
    const uint64_t base_spare = m.o.vision ? (3ull << 29) : (m.lora.loaded() ? (256ull << 20) : (1ull << 30));
    const uint64_t spare = moengine::program::saturating_add_bytes(reserve, base_spare);
    return moengine::program::saturating_add_bytes(spare, m.chunk_ready ? 0 : chunk_bytes(m.g, kChunk, m.o.max_context));
}
struct DenseKvPlan {
    moengine::program::KvBudgetPlan plan;
    uint64_t fixed_bytes = 0;
    uint64_t full_bytes = 0;
};

bool resolve_pool_plan(Model& m, uint64_t reserve, DenseKvPlan& out, std::string& err) {
    size_t free_b = 0, total_b = 0;
    core::gpu_mem_info(&free_b, &total_b);
    const uint64_t reserved = pool_reserve(m, reserve);
    const uint64_t room = free_b > reserved ? free_b - reserved : 0;
    const uint64_t pos_bytes = pool_position_bytes(m);
    // m.last_fixed already includes swa_fixed_bytes once session 0 has been initialized.
    const uint64_t fixed = moengine::program::saturating_add_bytes(m.last_fixed, m.last_fixed ? 0 : pool_swa_fixed_bytes(m));
    auto in = moengine::program::kv_budget_input(m.o.kv_budget);
    in.total_vram_bytes = total_b;
    in.non_kv_used_bytes = moengine::program::saturating_add_bytes(total_b > free_b ? total_b - free_b : 0, reserved);
    in.bytes_per_token = pos_bytes;
    in.fixed_bytes = fixed;
    in.free_room_bytes = room;
    in.free_room_given = true;
    out.plan = moengine::program::resolve_kv_pool_budget(in);
    if (!out.plan.valid) {
        err = m.o.arch + ": invalid KV budget: " + out.plan.error;
        return false;
    }
    out.fixed_bytes = fixed;
    const int64_t vram_cells = resident_cells(m.o.max_context, m.o.kv_resident);
    out.full_bytes = moengine::program::saturating_add_bytes(
        fixed, moengine::program::saturating_mul_bytes(pos_bytes, (uint64_t) vram_cells));
    return true;
}
}  // namespace

int64_t model_context(const Model& m) { return m.o.max_context; }

bool room_for_session(Model& m, uint64_t reserve) {
    if (!m.o.kv_pool) return true;
    const core::OnDevice on(m.dev);
    DenseKvPlan planned;
    std::string err;
    return resolve_pool_plan(m, reserve, planned, err) && planned.plan.resolved_bytes >= planned.full_bytes;
}

bool size_kv_pool(Model& m, uint64_t reserve, std::string& err) {
    if (!m.o.kv_pool) return true;
    const core::OnDevice on(m.dev);
    if (!m.ensure_chunk(err)) return false;   // the prompt workspaces before the pool takes what is left
    DenseKvPlan planned;
    if (!resolve_pool_plan(m, reserve, planned, err)) return false;
    uint64_t budget = planned.plan.resolved_bytes;
    const uint64_t pos_bytes = pool_position_bytes(m);
    const uint64_t slot_fixed_est = m.last_fixed > 0
        ? m.last_fixed
        : moengine::program::saturating_add_bytes(
              planned.fixed_bytes,
              moengine::program::saturating_add_bytes(
                  session_bytes(m.g, 0, m.o.drafter == Drafter::Mtp, m.o.kv_format(), 0, m.lb, m.le),
                  moengine::program::saturating_add_bytes(
                      m.o.drafter == Drafter::Block ? block_session_bytes(m.g, m.w.dflash) : 0,
                      kSessionGraphs)));

    // 1. Default native per-layer host-RAM KV offload (Muse Glimmer): when full checkpoint context cannot fit in VRAM
    //    alone, keep SWA rings + as many whole global layers as fit in VRAM and back the remaining spilled global
    //    layers in evenly spaced, per-layer contiguous pinned UVA ElasticHostArrays with 2-slot ping-pong VRAM DMA
    //    staging overlapped behind intervening SWA+FFN layers (zero upfront RAM waste, zero SSD writes).
    if (budget < planned.full_bytes && m.o.auto_host_kv_offload && m.o.kv_resident == 0 && pos_bytes > 0 &&
        budget > slot_fixed_est) {
        std::vector<int> global_local_ais;
        std::vector<int> global_fmts;
        int ai = global_attn_offset(m.g, m.lb);
        int local_ai = 0;
        for (int il = m.lb; il < m.le; ++il) {
            if (m.g.kinds[(size_t) il] != Mixer::Attention) continue;
            if (layer_kv_cap(m.g, il, m.o.max_context) >= m.o.max_context) {
                global_local_ais.push_back(local_ai);
                global_fmts.push_back(kv_format_of(m.g, ai, m.o));
            }
            ++ai;
            ++local_ai;
        }
        bool uniform_global_fmt = !global_fmts.empty();
        for (int f : global_fmts) if (f != global_fmts[0]) uniform_global_fmt = false;
        const int n_global = (int) global_local_ais.size();
        const int gfmt = uniform_global_fmt ? global_fmts[0] : -1;
        const uint64_t one_layer_cell_b = gfmt >= 0 ? kv_cell_bytes(m.g, gfmt) : 0;
        const uint64_t one_layer_full_b = one_layer_cell_b * (uint64_t) m.o.max_context;

        if (uniform_global_fmt && n_global > 0 && gfmt != 3 && one_layer_cell_b > 0) {
            const uint64_t avail_ram = moengine::platform::available_memory();
            const uint64_t total_ram = moengine::platform::effective_total_memory();
            const uint64_t configured_reserve = moengine::platform::ram_reserve();
            const uint64_t os_reserve = configured_reserve > 0
                ? configured_reserve
                : std::max<uint64_t>(2ull << 30, total_ram / 20);
            const uint64_t host_room = avail_ram > os_reserve ? avail_ram - os_reserve : 0;

            // Choose 2-slot ping-pong staging capacity from VRAM headroom after 1 slot's fixed SWA/state buffers.
            const uint64_t after_1_fixed = budget > slot_fixed_est ? budget - slot_fixed_est : 0;
            int64_t stage_cap = 0;
            const int64_t cap_candidates[] = {262144, 131072, 65536, 32768, 16384};
            for (int64_t cand : cap_candidates) {
                const int64_t c = std::min<int64_t>(m.o.max_context, cand);
                const uint64_t need_stage = (uint64_t) Model::kHostStageSlots * (uint64_t) c * one_layer_cell_b;
                // Keep at least 256 MiB past staging for pool overhead / additional slots' fixed SWA arenas.
                if (after_1_fixed > need_stage + (256ull << 20)) {
                    stage_cap = c;
                    break;
                }
            }
            const uint64_t stage_bytes = (uint64_t) Model::kHostStageSlots * (uint64_t) stage_cap * one_layer_cell_b;
            const uint64_t pool_after_stage = budget > stage_bytes ? budget - stage_bytes : 0;
            const int64_t target_streams = std::clamp<int64_t>(m.o.sessions, 1, 4);
            int64_t eff_streams = target_streams;
            while (eff_streams > 1 && pool_after_stage <= (uint64_t) eff_streams * slot_fixed_est) --eff_streams;
            const uint64_t fixed_reserve = moengine::program::saturating_add_bytes(
                (uint64_t) eff_streams * slot_fixed_est, 128ull << 20);
            const uint64_t vram_for_globals = pool_after_stage > fixed_reserve ? pool_after_stage - fixed_reserve : 0;
            // Size VRAM-resident global layers to fit one full max_context conversation alongside `eff_streams`
            // fixed SWA arenas inside the demand-paged VMM KV pool. Maximizing VRAM-resident global layers minimizes
            // PCIe DMA traffic and widens the compute-layer gap between consecutive spilled layers.
            const int vram_globals = one_layer_full_b > 0
                ? (int) std::min<uint64_t>((uint64_t) n_global, vram_for_globals / one_layer_full_b)
                : 0;
            const int spilled = n_global - vram_globals;

            // Check that host RAM can cover at least 1 conversation of the spilled layers (auto-fit max_context if omitted).
            const uint64_t host_pos_b = (uint64_t) spilled * one_layer_cell_b;
            if (!m.o.max_context_given && avail_ram > 0 && host_pos_b > 0) {
                const int64_t host_toks = (int64_t) (host_room / host_pos_b);
                if (host_toks < m.o.max_context) {
                    const int64_t fitted = std::max<int64_t>(256, (host_toks / 256) * 256);
                    if (fitted < m.o.max_context) {
                        moengine::log::info("moengine dense",
                                            "context auto-fitted from %lld to %lld tokens to fit %.1f GiB host RAM (--max-model-len omitted)",
                                            (long long) m.o.max_context, (long long) fitted,
                                            (double) host_room / 1073741824.0);
                        m.o.max_context = fitted;
                        stage_cap = std::min<int64_t>(stage_cap, m.o.max_context);
                    }
                }
            }
            if (spilled > 0) {
                m.host_kv_layer.assign((size_t) m.n_attn, 0);
                // Space spilled layers evenly across global indices to maximize GPU compute layers between H2D DMAs.
                for (int k = 0; k < spilled; ++k) {
                    const int gidx = ((2 * k + 1) * n_global) / (2 * spilled);
                    m.host_kv_layer[(size_t) global_local_ais[(size_t) gidx]] = 1;
                }
                if (stage_cap > 0 && !alloc_host_stage_slots(m, stage_cap, gfmt, err)) {
                    // Fall back cleanly to direct UVA if staging allocation fails on ultra-tight VRAM.
                    moengine::log::warn("moengine dense", "%s; continuing with direct UVA host KV", err.c_str());
                    err.clear();
                    m.host_stage_cap = 0;
                }
                if (!resolve_pool_plan(m, reserve, planned, err)) return false;
                budget = planned.plan.resolved_bytes;
                moengine::log::info(
                    "moengine dense",
                    "per-layer host KV offload active: %d/%d global layers in VRAM, %d/%d in contiguous pinned host RAM "
                    "(evenly spaced, up to %lld tokens, zero SSD writes), ping-pong VRAM stage: %lld cells x %d (%.0f MiB)",
                    vram_globals, n_global, spilled, n_global, (long long) m.o.max_context,
                    (long long) m.host_stage_cap, m.host_stage_cap > 0 ? Model::kHostStageSlots : 0,
                    (double) ((uint64_t) m.host_stage_cap * (uint64_t) Model::kHostStageSlots * one_layer_cell_b) / 1048576.0);
            }
        }
    }

    // 2. Auto-fit fallback when --max-model-len is omitted and VRAM still cannot hold one full conversation
    //    (e.g., host KV offload explicitly disabled or host RAM exhausted).
    const uint64_t vram_pos_bytes = pool_position_bytes(m);
    if (budget < planned.full_bytes && !m.o.max_context_given && vram_pos_bytes > 0 && budget > slot_fixed_est) {
        const uint64_t avail_vram_cells = (budget - slot_fixed_est) / vram_pos_bytes;
        const int64_t fitted = std::max<int64_t>(256, (int64_t) ((avail_vram_cells / 256) * 256));
        if (fitted < m.o.max_context) {
            moengine::log::info("moengine dense",
                                "context auto-fitted from %lld to %lld tokens to fit %.0f MiB VRAM KV pool (--max-model-len omitted)",
                                (long long) m.o.max_context, (long long) fitted, (double) budget / 1048576.0);
            m.o.max_context = fitted;
            if (m.o.kv_resident >= m.o.max_context) m.o.kv_resident = 0;
            if (!resolve_pool_plan(m, reserve, planned, err)) return false;
            budget = planned.plan.resolved_bytes;
        }
    }

    if (budget < planned.full_bytes) {
        err = m.o.arch + ": the capped KV pool's " + std::to_string(budget >> 20) + " MiB do not hold one conversation of the whole context (" +
              std::to_string(planned.full_bytes >> 20) + " MiB); raise the KV byte/token cap or lower --max-context or --max-running";
        return false;
    }
    m.kv_pool.pool.set_budget(budget);
    // Size the shared host-RAM KV pool from the unified --ram-utilization reserve (moengine::platform::ram_reserve())
    // instead of a static load-time snapshot; dynamically resizable via ModelSession::set_host_kv_budget() (Issue #241).
    const uint64_t host_layer_pos_b = host_layer_position_bytes(m);
    if (host_layer_pos_b > 0) {
        const uint64_t avail_ram = moengine::platform::available_memory();
        const uint64_t total_ram = moengine::platform::effective_total_memory();
        const uint64_t configured_reserve = moengine::platform::ram_reserve();
        const uint64_t os_reserve = configured_reserve > 0
            ? configured_reserve
            : std::max<uint64_t>(2ull << 30, total_ram / 20);
        const uint64_t usable_ram = total_ram > os_reserve ? total_ram - os_reserve : 0;
        const uint64_t host_room = avail_ram > os_reserve ? avail_ram - os_reserve : usable_ram;
        const uint64_t host_budget = host_room > 0 ? host_room : usable_ram;
        m.host_kv_reserve_bytes = os_reserve;
        {
            const std::lock_guard<std::mutex> lk(m.host_kv_pool.mu);
            m.host_kv_pool.pool.set_budget(host_budget);
        }
        moengine::log::info("moengine dense",
                            "host KV pool: %.2f GiB unified demand-backed pinned RAM budget (reserve %.2f GiB, %.1f KiB/tok across spilled layers)",
                            (double) host_budget / 1073741824.0, (double) os_reserve / 1073741824.0,
                            (double) host_layer_pos_b / 1024.0);
    } else if (m.o.kv_resident > 0 && m.o.kv_resident < m.o.max_context && pos_bytes > 0) {
        const uint64_t avail_ram = moengine::platform::available_memory();
        const uint64_t total_ram = moengine::platform::effective_total_memory();
        const uint64_t configured_reserve = moengine::platform::ram_reserve();
        const uint64_t os_reserve = configured_reserve > 0
            ? configured_reserve
            : std::max<uint64_t>(2ull << 30, total_ram / 20);
        const uint64_t usable_ram = total_ram > os_reserve ? total_ram - os_reserve : 0;
        const uint64_t host_room = avail_ram > os_reserve ? avail_ram - os_reserve : usable_ram;
        const uint64_t host_budget = host_room > 0 ? host_room : usable_ram;
        m.host_kv_reserve_bytes = os_reserve;
        {
            const std::lock_guard<std::mutex> lk(m.host_kv_pool.mu);
            m.host_kv_pool.pool.set_budget(host_budget);
        }
        moengine::log::info("moengine dense",
                            "host KV pool: %.2f GiB unified demand-backed pinned RAM budget (reserve %.2f GiB, %lld far cells max/slot)",
                            (double) host_budget / 1073741824.0, (double) os_reserve / 1073741824.0,
                            (long long) (m.o.max_context - m.o.kv_resident));
    }
    moengine::log::info("moengine dense", "KV pool: %.2f GiB for the running slots' own buffers and cells, fixed %.0f MiB, %lld positions in all (%.1f KiB each), budget=%s",
                      (double) budget / 1073741824.0, (double) planned.fixed_bytes / 1048576.0,
                      (long long) planned.plan.resolved_tokens, (double) pool_position_bytes(m) / 1024.0,
                      planned.plan.binding_constraint);
    return true;
}

ModelPtr make_model(const Geometry& g, const Weights& w, const Options& o, std::string& err) {
    ModelPtr m(new Model());
    cudaGetDevice(&m->dev);
    m->home = m->dev;
    m->g = g;
    m->w = w;
    m->o = o;
    if (const std::string e = g.check(); !e.empty()) {
        err = o.arch + ": " + e;
        return nullptr;
    }
    // the adapter refuses these at its flags; a caller of this stack that skips them gets the reason here, not cells
    // misread: the write's Hadamard transform and kv4_to_int8 take a head as one transform's width, the format lives in
    // the int8 buffers, and streamed cells are only ever read as int8
    if (g.kv_formats.empty() && o.kv_fp4 && (g.head_dim != 256 || !o.kv_int8 || o.kv_resident > 0)) {
        err = o.arch + ": --kv nvfp4 needs 256-wide heads, the int8 buffers (kv_int8) and every cell on the card (no --kv-resident)";
        return nullptr;
    }
    if (g.kv_formats.empty() && o.kv_k8v5 && (g.head_dim != 256 || o.kv_resident > 0)) {
        err = o.arch + ": --kv k8v5 needs 256-wide heads (the Hadamard transform) and every cell on the card (no --kv-resident)";
        return nullptr;
    }
    if (!g.kv_formats.empty()) {
        for (int i = 0; i < (int) g.kv_formats.size(); ++i) {
            if (kv_format_of(g, i, o) == 3 && (g.head_dim != 256 || o.kv_resident > 0)) {
                err = o.arch + ": --kv k8v5 needs 256-wide heads (the Hadamard transform) and every cell on the card (no --kv-resident)";
                return nullptr;
            }
        }
    }
    if (!g.kv_formats.empty() && o.kv_resident > 0 && !o.kv_pool) {
        // Non-pooled legacy staging requires uniform KV format; pooled mode streams per-layer global KV via ElasticHostArray.
        const uint8_t f0 = g.kv_formats[0];
        for (uint8_t fi : g.kv_formats) {
            if (fi != f0) {
                err = o.arch + ": non-pooled per-layer KV formats do not support --kv-resident streaming";
                return nullptr;
            }
        }
    }
    if (cudaEventCreateWithFlags(&m->ws_done, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        err = o.arch + ": creating the workspace sync event failed";
        return nullptr;
    }
    m->commit_ev.assign(2 * kBatch, nullptr);
    for (cudaEvent_t& e : m->commit_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            err = o.arch + ": creating the commit events failed";
            return nullptr;
        }
    m->lb = o.layer_begin;
    m->le = o.layer_end > 0 ? o.layer_end : g.n_layers;
    if (m->lb < 0 || m->lb >= m->le || m->le > g.n_layers) {
        err = o.arch + ": layers " + std::to_string(m->lb) + "-" + std::to_string(m->le - 1) + " of " + std::to_string(g.n_layers);
        return nullptr;
    }
    for (int il = 0; il < g.n_layers; ++il) {
        const bool here = il >= m->lb && il < m->le;
        const Mixer k = g.kinds[(size_t) il];
        m->gdn_index.push_back(here && k == Mixer::Gdn ? m->n_gdn++ : -1);
        m->attn_index.push_back(here && k == Mixer::Attention ? m->n_attn++ : -1);
    }
    if (o.vision) {   // the projector stays in page-locked RAM; each request's pictures take it to the card
        m->mmproj = std::make_unique<vision::Mmproj>();
        m->encoder = std::make_unique<vision::CudaEncoder>();
        if (o.mmproj.empty()) {
            err = o.arch + ": --vision needs the pack's vision/mmproj section";
            return nullptr;
        }
        if (!m->mmproj->open(o.mmproj, err) || !m->encoder->stage(*m->mmproj, true, err) || !m->encoder->create(err)) {
            err = o.arch + ": vision: " + err;
            return nullptr;
        }
        if (m->mmproj->hp().proj != g.n_embd) {
            err = o.arch + ": the vision projector's width differs from the model's";
            return nullptr;
        }
        m->mmproj->release();
        moengine::log::info("moengine dense", "image encoder: %.2f GiB staged in page-locked RAM, on the card per request",
                          (double) m->encoder->weights_bytes() / 1073741824.0);
    }
    if (g.moe_experts > 0 && (!moe_scratch(*m, m->moe_arena, m->moe, kMoeTile, true) ||
                              !moe_scratch(*m, m->wmoe_arena, m->wmoe, kBatch, false))) {
        err = o.arch + ": out of device memory for the routed experts' scratch";
        return nullptr;
    }
    if (!m->dec_arena.reserve(window_bytes(g, o.drafter == Drafter::Block ? w.dflash : BlockDrafter{}, o.max_context))) {
        err = o.arch + ": out of device memory for the decode scratch";
        return nullptr;
    }
    const size_t W = kBatch, H = (size_t) g.n_embd, AQ = (size_t) g.n_head * g.head_dim, KV = (size_t) g.n_kv * g.head_dim;
    WindowScratch& b = m->ws;
    Arena& a = m->dec_arena;
    b.x = a.take<uint16_t>(W * H);
    b.xn = a.take<float>(W * H);
    b.tmp = a.take<float>(W * H);
    b.dacc = a.take<float>(W * H);
    b.xq = a.take_bytes(act_slot(g));
    b.hq = a.take_bytes(act_slot(g));
    b.x8 = a.take_bytes(q8_slot(g));
    wgemm_need(g, b.w8.partial_floats, b.w8.tickets_n);
    b.w8.partial = a.take<float>(std::max<size_t>(b.w8.partial_floats, 1));
    b.w8.tickets = a.take<int32_t>(std::max<size_t>(b.w8.tickets_n, 1));   // zero: the arena is cleared below
    b.z = a.take<float>(W * g.value_width());
    b.qfull = a.take<float>(W * 2 * AQ);
    b.k = a.take<float>(W * KV);
    b.v = a.take<float>(W * KV);
    b.qo = a.take<float>(W * AQ);
    b.ao = a.take<float>(W * AQ);
    b.ag = a.take<float>(W * AQ);
    b.g = a.take<float>(W * g.n_ff);
    b.u = a.take<float>(W * g.n_ff);
    b.h = a.take<float>(W * g.n_ff);
    if (g.attn_layers() > 0) b.attn = a.take<float>(kernels::gqa_decode_scratch_floats(o.max_context, kBatch, g.n_head, g.head_dim));
    b.tok = a.take<int32_t>(W);
    b.pos = a.take<int32_t>(W * 3);
    b.cat = a.take<float>(W * 2 * H);
    b.lp_scratch = a.take<float>(kernels::row_logprobs_scratch_floats(kBatch, g.n_vocab));
    b.lp = a.take<float>(W * kernels::kLogprobStride);   // a batched drafter step's picks
    if (o.drafter == Drafter::Block) {
        const BlockDrafter& bd = w.dflash;
        const size_t AQd = (size_t) bd.n_head * bd.head_dim, KVd = (size_t) bd.n_kv * bd.head_dim;
        b.bq = a.take<float>(W * AQd);
        b.bk = a.take<float>(W * KVd);
        b.bv = a.take<float>(W * KVd);
        b.bqo = a.take<float>(W * AQd);
        b.bao = a.take<float>(W * AQd);
        b.dyn = a.take<float>(W * bd.layers[0].conv_a.rows);
        b.bh = a.take<float>(W * H);
        b.blp = a.take<float>(W * kernels::kLogprobStride);
        b.bsel = a.take<float>(W * bd.rank);
        b.bpos = a.take<int32_t>(W * 3);
        b.battn = a.take<float>(kernels::gqa_decode_scratch_floats(bd.window + 256, kBatch, bd.n_head, bd.head_dim));
    }
    b.y = a.take<float>(W * g.value_width());
    b.hl = a.take<float>(W * (size_t) head_rows_of(g));
    b.iota = a.take<int32_t>(W);
    b.bounds = a.take<int32_t>(2);
    b.pos0 = a.take<int32_t>(2);
    if (g.gdn_layers() > 0) {
        b.rq = a.take<float>(W * (size_t) g.conv_channels());
        const size_t ng = (size_t) m->n_gdn;
        b.rec_qkv = a.take<float>(ng * W * (size_t) g.conv_channels());
        b.rec_h = a.take<float>(ng * W * (size_t) g.conv_channels());
        b.rec_gate = a.take<float>(ng * W * (size_t) g.gdn_v_heads);
        b.rec_beta = a.take<float>(ng * W * (size_t) g.gdn_v_heads);
        b.gab = a.take<float>(2 * W * (size_t) g.gdn_v_heads);
        if (cudaStreamCreateWithPriority(&m->gate_side, cudaStreamNonBlocking, decode_priority()) != cudaSuccess ||
            cudaEventCreateWithFlags(&m->gate_fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&m->gate_join, cudaEventDisableTiming) != cudaSuccess) {
            err = o.arch + ": creating the GDN gate stream failed";
            return nullptr;
        }
    }
    if (g.moe_experts > 0 &&
        (cudaStreamCreateWithPriority(&m->ffn_side, cudaStreamNonBlocking, decode_priority()) != cudaSuccess ||
         cudaEventCreateWithFlags(&m->ffn_fork, cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&m->ffn_join, cudaEventDisableTiming) != cudaSuccess)) {
        err = o.arch + ": creating the shared expert stream failed";
        return nullptr;
    }
    b.btab = a.take<BatchTable>(1);
    if (!b.bounds) {
        err = o.arch + ": the decode scratch does not fit its arena";
        return nullptr;
    }
    // rows past a window's last stay finite: they are quantized with it
    if (cudaMemset(b.x, 0, a.mark()) != cudaSuccess) {   // b.x is the arena's first buffer
        err = o.arch + ": clearing the decode scratch failed";
        return nullptr;
    }
    prefill::mmq::iota(b.iota, kBatch, nullptr);
    if (const int64_t kept = resident_cells(o.max_context, o.kv_resident); !o.kv_pool && kept < o.max_context && g.attn_layers() > 0) {
        if (kv_is_quantized_format(o.kv_format()) && !o.kv_int8) {
            err = o.arch + ": streamed far KV without --kv-pool only supports FP16/BF16 or INT8 KV";
            return nullptr;
        }
        // the prompt chunks' VRAM copy of one layer's far cells, laid out as a session's far buffers
        const size_t cells = (size_t) (o.max_context - kept) * g.n_kv * g.head_dim;
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) (o.max_context - kept) * kv_cell_bytes(g, o.kv_format())) != cudaSuccess ||
            cudaStreamCreateWithFlags(&m->stage_side, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&m->stage_free, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&m->stage_ready, cudaEventDisableTiming) != cudaSuccess) {
            if (p) cudaFree(p);
            err = o.arch + ": out of device memory for the streamed K/V's prompt copy";
            return nullptr;
        }
        m->owned.push_back(p);
        kernels::KvFar& f = m->stage;
        f.at = kept;
        if (o.kv_int8) {
            f.q8.k = (int8_t*) p;
            f.q8.v = f.q8.k + cells;
            f.q8.ks = (uint16_t*) (f.q8.v + cells);
            f.q8.vs = f.q8.ks + cells / 64;
        } else {
            f.k = (uint16_t*) p;
            f.v = f.k + cells;
        }
    }
    if (o.kv_fp4 && g.kv_formats.empty() && g.attn_layers() > 0) {
        const size_t cells = (size_t) o.max_context * g.n_kv * g.head_dim;
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) o.max_context * kv_cell_bytes(g, 1)) != cudaSuccess) {
            err = o.arch + ": out of device memory for the NVFP4 cache's prompt copy";
            return nullptr;
        }
        m->owned.push_back(p);
        m->kv8.k = (int8_t*) p;
        m->kv8.v = m->kv8.k + cells;
        m->kv8.ks = (uint16_t*) (m->kv8.v + cells);
        m->kv8.vs = m->kv8.ks + cells / 64;
    }
    if (o.plugin_vtable != nullptr && o.plugin_repo != nullptr) {
        m->plugin_exec = std::make_unique<plugins::PluginGpuExecutor>();
        if (!m->plugin_exec->init(o.plugin_vtable, o.plugin_repo, kChunk, err)) return nullptr;
    }
    if (!o.lora_path.empty()) {
        if (!m->lora.load(o.lora_path, o.lora_scale, g, m->w, err)) return nullptr;
    }
    if (!decode_drafter(*m, err) || !decode_planes(*m, err)) return nullptr;
    if (!m->ready_products(err) || cudaDeviceSynchronize() != cudaSuccess) {  // sync-ok: model load
        if (err.empty()) err = o.arch + ": readying the products failed";
        return nullptr;
    }
    return m;
}

void destroy(Model* m) { delete m; }

}  // namespace moengine::dense
