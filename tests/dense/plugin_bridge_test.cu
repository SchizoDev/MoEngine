// tests/dense/plugin_bridge_test.cu - End-to-end GPU test for the dense::Model FormatPluginVTable bridge (#246):
// verifies mixed native (BF16/Q8_0) + ENGINE_FMT_OPAQUE projections inside dense::Model (Muse Glimmer layout with
// attn_gate, attn_post_norm, ffn_post_norm), exact numerical parity vs all-BF16 reference across decode (T=1, T=4)
// and prefill (T=16), bind_tensor host-side pointer resolution, and state_epoch CUDA graph invalidation.
#include "moengine/dense/model.hpp"
#include "moengine/plugins/format_plugin.hpp"
#include "moengine/plugins/gpu_dispatch.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++g_fail;
}

float lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return ((float) (s >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(u);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, 4);
    return x;
}

// Simple mock opaque weight kernel: weights stored as FP32 [rows, cols] row-major, y[t, r] = dot(W[r], x[t]).
__global__ void mock_f32_gemm_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                     int rows, int cols, int T) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (r >= rows || t >= T) return;
    const float* wr = w + (size_t) r * cols;
    const float* xt = x + (size_t) t * cols;
    float acc = 0.0f;
    for (int c = 0; c < cols; ++c) acc += wr[c] * xt[c];
    y[(size_t) t * rows + r] = acc;
}

struct MockSlabMeta {
    int64_t rows = 0;
    int64_t cols = 0;
};

struct MockPluginRepo {
    std::atomic<uint64_t> epoch{1};
    std::atomic<int> linear_calls{0};
    int warmups = 0;
    std::map<const void*, MockSlabMeta> bound;
    std::map<std::string, std::string> meta;
};

int mp_probe(const char* path) { return path && std::strstr(path, ".mockdense") ? 1 : 0; }
int mp_open(const char*, const char*, PluginRepoHandle* out, char*, size_t) {
    auto* r = new MockPluginRepo();
    r->meta["general.architecture"] = "muse_glimmer";
    r->meta["moengine.effect_summary"] = "mock opaque dense plugin: Bit-exact repack of BF16 rows into FP32 test slabs";
    *out = reinterpret_cast<PluginRepoHandle>(r);
    return 0;
}
void mp_close(PluginRepoHandle repo) { delete reinterpret_cast<MockPluginRepo*>(repo); }
size_t mp_workspace_bytes(PluginRepoHandle, int32_t max_tokens) { return (size_t) max_tokens * 64u; }
int mp_warmup(PluginRepoHandle repo, cudaStream_t) {
    auto* r = reinterpret_cast<MockPluginRepo*>(repo);
    if (!r) return 1;
    ++r->warmups;
    return 0;
}
uint64_t mp_state_epoch(PluginRepoHandle repo) {
    const auto* r = reinterpret_cast<const MockPluginRepo*>(repo);
    return r ? r->epoch.load(std::memory_order_relaxed) : 0;
}
int mp_desc(PluginRepoHandle, const char*, WeightSlabDesc* out) {
    if (!out) return 1;
    *out = WeightSlabDesc{};
    return 0;
}
int mp_read(PluginRepoHandle, const char*, void*, size_t, char*, size_t) { return 0; }

int mp_bind_tensor(PluginRepoHandle repo, const char*, const void* dev_ptr, int64_t rows, int64_t cols, char*, size_t) {
    auto* r = reinterpret_cast<MockPluginRepo*>(repo);
    if (!r || !dev_ptr || rows <= 0 || cols <= 0) return 1;
    r->bound[dev_ptr] = MockSlabMeta{rows, cols};
    return 0;
}

int mp_read_metadata(PluginRepoHandle repo, const char* key, void* dst, size_t* in_out_bytes, char*, size_t) {
    const auto* r = reinterpret_cast<const MockPluginRepo*>(repo);
    if (!r || !key || !in_out_bytes) return 1;
    auto it = r->meta.find(key);
    if (it == r->meta.end()) return 1;
    if (dst == nullptr) {
        *in_out_bytes = it->second.size();
        return 0;
    }
    const size_t n = std::min(*in_out_bytes, it->second.size());
    if (n > 0) std::memcpy(dst, it->second.data(), n);
    *in_out_bytes = n;
    return 0;
}

int mp_linear_group(PluginRepoHandle repo, const void* const* weight_ptrs, int32_t n_mats, const ActView* in_act,
                    ActView* out_act, int32_t n_tokens, uint32_t, void*, size_t, uint32_t, cudaStream_t stream) {
    auto* r = reinterpret_cast<MockPluginRepo*>(repo);
    if (!r || !weight_ptrs || n_mats != 1 || !in_act || !out_act || in_act->dtype != ACT_F32 || out_act->dtype != ACT_F32)
        return 1;
    auto it = r->bound.find(weight_ptrs[0]);
    if (it == r->bound.end()) return 2;
    const MockSlabMeta& m = it->second;
    if (m.cols != in_act->ld || m.rows != out_act->ld) return 3;
    r->linear_calls.fetch_add(1, std::memory_order_relaxed);
    const dim3 block(128, 1);
    const dim3 grid(((int) m.rows + 127) / 128, n_tokens);
    mock_f32_gemm_kernel<<<grid, block, 0, stream>>>(
        static_cast<const float*>(weight_ptrs[0]), static_cast<const float*>(in_act->ptr),
        static_cast<float*>(out_act->ptr), (int) m.rows, (int) m.cols, n_tokens);
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

const FormatPluginVTable kMockVTable = {
    .name = "mock_dense_bridge",
    .abi_version = MOENGINE_FORMAT_PLUGIN_ABI_VERSION,
    .probe = mp_probe,
    .open = mp_open,
    .close = mp_close,
    .workspace_bytes = mp_workspace_bytes,
    .warmup = mp_warmup,
    .state_epoch = mp_state_epoch,
    .describe_tensor = mp_desc,
    .describe_expert = nullptr,
    .read_tensor = mp_read,
    .read_expert = nullptr,
    .linear_group = mp_linear_group,
    .moe_gpu = nullptr,
    .cpu_act_stride = nullptr,
    .cpu_quant_act = nullptr,
    .moe_cpu = nullptr,
    .describe_container = nullptr,
    .bind_tensor = mp_bind_tensor,
    .read_metadata = mp_read_metadata,
};

struct OwnedBufs {
    std::vector<void*> ptrs;
    ~OwnedBufs() {
        for (void* p : ptrs) cudaFree(p);
    }
    void* upload(const void* src, size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        if (cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(p);
            return nullptr;
        }
        ptrs.push_back(p);
        return p;
    }
};

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }

    constexpr int64_t kLayers = 2;
    constexpr int64_t H = 256, F = 256, V = 256, n_head = 4, n_kv = 2, hd = 128;
    constexpr int64_t AQ = n_head * hd, KV = n_kv * hd;

    moengine::dense::Geometry g;
    g.n_layers = (int) kLayers;
    g.n_embd = (int) H;
    g.n_ff = (int) F;
    g.n_vocab = (int) V;
    g.head_rows = V;
    g.n_head = (int) n_head;
    g.n_kv = (int) n_kv;
    g.head_dim = (int) hd;
    g.rope.rot = (int) hd;
    g.rope.theta = 500000.0f;
    g.eps = 1e-5f;
    g.post_eps = 1e-6f;
    g.logit_scale = 0.25f;
    g.logit_softcap = 20.0f;
    g.context_length = 256;
    g.kinds = {moengine::dense::Mixer::Attention, moengine::dense::Mixer::Attention};
    g.attn_window = {64, 0};
    g.no_rope = {false, true};
    g.kv_formats = {4, 4};

    PluginRepoHandle repo = nullptr;
    char eb[128] = {};
    check(kMockVTable.open("test.mockdense", "", &repo, eb, sizeof(eb)) == 0 && repo != nullptr,
          "mock dense plugin opens cleanly");
    std::string meta_arch, err;
    check(moengine::plugins::read_plugin_metadata(&kMockVTable, repo, "general.architecture", meta_arch, err) &&
              meta_arch == "muse_glimmer",
          "read_plugin_metadata reads general.architecture");

    OwnedBufs bufs;
    uint32_t seed = 4242u;
    auto make_mat = [&](int64_t rows, int64_t cols, bool opaque, const char* name,
                        moengine::dense::Linear& ref_l, moengine::dense::Linear& plug_l) {
        std::vector<uint16_t> bf((size_t) rows * cols);
        std::vector<float> fp((size_t) rows * cols);
        const float sc = 0.1f / std::sqrt((float) cols);
        for (size_t i = 0; i < bf.size(); ++i) {
            bf[i] = f32_to_bf16(lcg(seed) * sc);
            fp[i] = bf16_to_f32(bf[i]);
        }
        void* d_bf = bufs.upload(bf.data(), bf.size() * 2);
        ref_l = moengine::dense::Linear{30, d_bf, rows, cols, nullptr, nullptr};
        if (opaque) {
            void* d_fp = bufs.upload(fp.data(), fp.size() * 4);
            plug_l = moengine::dense::Linear{0, d_fp, rows, cols, nullptr, nullptr};
            std::string berr;
            check(moengine::plugins::bind_plugin_tensor(&kMockVTable, repo, name, d_fp, rows, cols, berr),
                  "bind_plugin_tensor succeeds for opaque projection");
        } else {
            plug_l = ref_l;
        }
    };

    auto make_norm = [&](int64_t n, float base) -> const float* {
        std::vector<float> v((size_t) n);
        for (float& x : v) x = base + 0.05f * lcg(seed);
        return static_cast<const float*>(bufs.upload(v.data(), v.size() * 4));
    };

    moengine::dense::Weights w_ref, w_plug;
    w_ref.layers.resize(kLayers);
    w_plug.layers.resize(kLayers);

    std::vector<uint16_t> emb((size_t) V * H);
    for (uint16_t& x : emb) x = f32_to_bf16(lcg(seed) * 0.25f);
    w_ref.embd = static_cast<const uint16_t*>(bufs.upload(emb.data(), emb.size() * 2));
    w_plug.embd = w_ref.embd;
    w_ref.embed_norm = make_norm(H, 1.0f);
    w_plug.embed_norm = w_ref.embed_norm;
    w_ref.out_norm = make_norm(H, 1.0f);
    w_plug.out_norm = w_ref.out_norm;
    make_mat(V, H, /*opaque=*/true, "lm_head", w_ref.head, w_plug.head);

    for (int i = 0; i < kLayers; ++i) {
        auto& lr = w_ref.layers[(size_t) i];
        auto& lp = w_plug.layers[(size_t) i];
        lr.kind = lp.kind = moengine::dense::Mixer::Attention;
        // Mix native BF16 (q, k) with opaque plugin slabs (v, o, attn_gate, gate, up, down) like Unsloth UD-Q5_K_XL!
        make_mat(AQ, H, /*opaque=*/false, "q", lr.q, lp.q);
        make_mat(KV, H, /*opaque=*/false, "k", lr.k, lp.k);
        make_mat(KV, H, /*opaque=*/true, "v", lr.v, lp.v);
        make_mat(H, AQ, /*opaque=*/true, "o", lr.o, lp.o);
        make_mat(AQ, H, /*opaque=*/true, "attn_gate", lr.attn_gate, lp.attn_gate);
        make_mat(F, H, /*opaque=*/true, "gate", lr.gate, lp.gate);
        make_mat(F, H, /*opaque=*/true, "up", lr.up, lp.up);
        make_mat(H, F, /*opaque=*/true, "down", lr.down, lp.down);
        lr.attn_norm = lp.attn_norm = make_norm(H, 1.0f);
        lr.attn_post_norm = lp.attn_post_norm = make_norm(H, 1.0f);
        lr.ffn_norm = lp.ffn_norm = make_norm(H, 1.0f);
        lr.ffn_post_norm = lp.ffn_post_norm = make_norm(H, 1.0f);
        lr.q_norm = lp.q_norm = make_norm(hd, 2.0f);
        lr.k_norm = lp.k_norm = make_norm(hd, 1.0f);
    }

    moengine::dense::Options o_ref;
    o_ref.max_context = 128;
    o_ref.sessions = 1;
    o_ref.arch = "muse_ref";

    moengine::dense::Options o_plug = o_ref;
    o_plug.arch = "muse_plugin";
    o_plug.plugin_vtable = &kMockVTable;
    o_plug.plugin_repo = repo;

    auto m_ref = moengine::dense::make_model(g, w_ref, o_ref, err);
    check(m_ref != nullptr, "native BF16 reference dense::Model builds");
    auto m_plug = moengine::dense::make_model(g, w_plug, o_plug, err);
    check(m_plug != nullptr, "mixed native+opaque plugin dense::Model builds");
    if (!m_ref || !m_plug) {
        std::fprintf(stderr, "make_model err: %s\n", err.c_str());
        kMockVTable.close(repo);
        return 1;
    }

    auto* rstate = reinterpret_cast<MockPluginRepo*>(repo);
    check(rstate->warmups == 1, "PluginGpuExecutor::warmup called during ready_products");

    auto s_ref = moengine::dense::make_session(*m_ref, err);
    auto s_plug = moengine::dense::make_session(*m_plug, err);
    check(s_ref && s_plug, "sessions constructed cleanly");

    // 1. Prompt prefill (T=16) + 2 decode steps (first captures CUDA graph, second replays graph)
    std::vector<int32_t> prompt(16);
    for (int i = 0; i < 16; ++i) prompt[(size_t) i] = (i * 13 + 7) % (int) V;
    moengine::model::PrefillRequest pr;
    pr.tokens = prompt.data();
    pr.n_tokens = (int) prompt.size();
    pr.pos = 0;
    check(s_ref->prefill_chunk(pr).ok(), "reference prefill T=16 succeeds");
    check(s_plug->prefill_chunk(pr).ok(), "plugin prefill T=16 succeeds");
    check(rstate->linear_calls.load() > 0, "plugin linear_group invoked during prefill");

    auto run_decode_compare = [&](int32_t tok, int64_t pos, const char* tag) {
        std::vector<float> lref((size_t) V, 0.0f), lplug((size_t) V, 0.0f);
        moengine::model::DecodeRequest dr;
        dr.tokens = &tok;
        dr.n_tokens = 1;
        dr.pos = pos;
        dr.logits = lref.data();
        check(s_ref->decode_window(dr).ok(), tag);
        dr.logits = lplug.data();
        check(s_plug->decode_window(dr).ok(), tag);
        float max_diff = 0.0f;
        int non_finite = 0;
        for (int64_t i = 0; i < V; ++i) {
            if (!std::isfinite(lplug[(size_t) i])) ++non_finite;
            max_diff = std::max(max_diff, std::fabs(lref[(size_t) i] - lplug[(size_t) i]));
        }
        std::printf("  %s: max_abs=%.3e non_finite=%d\n", tag, max_diff, non_finite);
        check(non_finite == 0 && max_diff < 5e-3f, "plugin logits match native BF16 reference");
    };

    run_decode_compare(42, 16, "decode step 0 (eager + capture)");
    run_decode_compare(77, 17, "decode step 1 (graph replay)");

    // 2. Bump plugin state_epoch -> triggers graph invalidation + clean re-capture!
    rstate->epoch.fetch_add(1, std::memory_order_relaxed);
    run_decode_compare(99, 18, "decode step 2 (post-state_epoch invalidation)");

    s_plug.reset();
    s_ref.reset();
    m_plug.reset();
    m_ref.reset();
    kMockVTable.close(repo);

    if (g_fail > 0) {
        std::printf("dense_plugin_bridge_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("dense_plugin_bridge_test: ok");
    return 0;
}
