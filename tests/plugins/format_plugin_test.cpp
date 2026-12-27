// tests/plugins/format_plugin_test.cpp - format plugin ABI, registry validation, slab layout and mock CPU hooks (CPU only).
#include "moengine/plugins/format_plugin.hpp"
#include "moengine/plugins/registry.hpp"
#include "moengine/core/expert_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace moengine::plugins;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

struct MockRepo {
    uint64_t epoch = 1;
    int warmups = 0;
    int quants = 0;
    int moe_calls = 0;
};

int mock_probe(const char* path) {
    return path != nullptr && std::strstr(path, ".mock") != nullptr ? 1 : 0;
}

int mock_probe_second(const char* path) {
    return path != nullptr && std::strstr(path, ".m2") != nullptr ? 1 : 0;
}

int mock_open(const char* path, const char* swizzle_cache_dir, PluginRepoHandle* out_repo, char* err,
              size_t err_len) {
    (void) path;
    (void) swizzle_cache_dir;
    if (out_repo == nullptr) {
        if (err != nullptr && err_len > 0) std::snprintf(err, err_len, "no out repo");
        return 1;
    }
    *out_repo = reinterpret_cast<PluginRepoHandle>(new MockRepo());
    return 0;
}

void mock_close(PluginRepoHandle repo) {
    delete reinterpret_cast<MockRepo*>(repo);
}

size_t mock_workspace_bytes(PluginRepoHandle repo, int32_t max_tokens) {
    const MockRepo* r = reinterpret_cast<const MockRepo*>(repo);
    return r != nullptr ? (size_t) max_tokens * 64u : 0;
}

int mock_warmup(PluginRepoHandle repo, cudaStream_t stream) {
    (void) stream;
    MockRepo* r = reinterpret_cast<MockRepo*>(repo);
    if (r != nullptr) ++r->warmups;
    return 0;
}

uint64_t mock_state_epoch(PluginRepoHandle repo) {
    const MockRepo* r = reinterpret_cast<const MockRepo*>(repo);
    return r != nullptr ? r->epoch : 0;
}

int mock_describe_tensor(PluginRepoHandle repo, const char* name, WeightSlabDesc* out_desc) {
    (void) repo;
    (void) name;
    if (out_desc == nullptr) return 1;
    *out_desc = WeightSlabDesc{};
    out_desc->byte_size = 1000;
    out_desc->alignment = 4096;
    out_desc->guard_bytes = 8192;
    out_desc->engine_fmt = ENGINE_FMT_OPAQUE;
    out_desc->n_planes = 2;
    out_desc->plane_off[0] = 0;
    out_desc->plane_off[1] = 512;
    return 0;
}

int mock_describe_expert(PluginRepoHandle repo, int32_t layer, WeightSlabDesc* out_desc) {
    (void) repo;
    (void) layer;
    if (out_desc == nullptr) return 1;
    *out_desc = WeightSlabDesc{};
    out_desc->byte_size = 2048;
    out_desc->alignment = 256;
    out_desc->guard_bytes = 4096;
    out_desc->engine_fmt = ENGINE_FMT_OPAQUE;
    out_desc->n_planes = 1;
    return 0;
}

int mock_read_tensor(PluginRepoHandle repo, const char* name, void* dst_host, size_t bytes, char* err,
                     size_t err_len) {
    (void) repo;
    (void) name;
    if (dst_host != nullptr && bytes > 0) std::memset(dst_host, 0, bytes);
    if (err != nullptr && err_len > 0) err[0] = '\0';
    return 0;
}

int mock_read_expert(PluginRepoHandle repo, int32_t layer, int32_t expert, void* dst_host, size_t bytes, char* err,
                     size_t err_len) {
    (void) repo;
    (void) layer;
    (void) expert;
    if (dst_host != nullptr && bytes > 0) std::memset(dst_host, 0, bytes);
    if (err != nullptr && err_len > 0) err[0] = '\0';
    return 0;
}

size_t mock_cpu_act_stride(PluginRepoHandle repo, int32_t layer) {
    (void) repo;
    (void) layer;
    return 32;
}

void mock_cpu_quant_act(PluginRepoHandle repo, int32_t layer, const float* in_f32, void* act_scratch) {
    MockRepo* r = reinterpret_cast<MockRepo*>(repo);
    (void) layer;
    if (r != nullptr) ++r->quants;
    float* out = static_cast<float*>(act_scratch);
    for (int i = 0; i < 4; ++i) out[i] = in_f32[i] * 2.0f;
}

void mock_moe_cpu(PluginRepoHandle repo, int32_t layer, const void* act_scratch, const uint8_t* const* host_blobs,
                  const float* weights, int32_t n_experts, float* out_f32) {
    MockRepo* r = reinterpret_cast<MockRepo*>(repo);
    (void) layer;
    if (r != nullptr) ++r->moe_calls;
    const float* act = static_cast<const float*>(act_scratch);
    for (int i = 0; i < 4; ++i) {
        float sum = 0.0f;
        for (int e = 0; e < n_experts; ++e)
            sum += weights[e] * (act[i] + (float) host_blobs[e][0]);
        out_f32[i] = sum;
    }
}

FormatPluginVTable valid_vtable() {
    FormatPluginVTable v{};
    v.name = "mock";
    v.abi_version = MOENGINE_FORMAT_PLUGIN_ABI_VERSION;
    v.probe = mock_probe;
    v.open = mock_open;
    v.close = mock_close;
    v.workspace_bytes = mock_workspace_bytes;
    v.warmup = mock_warmup;
    v.state_epoch = mock_state_epoch;
    v.describe_tensor = mock_describe_tensor;
    v.describe_expert = mock_describe_expert;
    v.read_tensor = mock_read_tensor;
    v.read_expert = mock_read_expert;
    v.cpu_act_stride = mock_cpu_act_stride;
    v.cpu_quant_act = mock_cpu_quant_act;
    v.moe_cpu = mock_moe_cpu;
    return v;
}

void test_abi_constants() {
    CHECK(MOENGINE_FORMAT_PLUGIN_ABI_VERSION == 2);
    CHECK(ENGINE_FMT_OPAQUE == 0);
    CHECK(ENGINE_FMT_F32 == 1);
    CHECK(ENGINE_FMT_BF16 == 30);
    CHECK(ENGINE_FMT_Q8_0 == 8);
    CHECK(ENGINE_FMT_NVFP4_BLK == 40);
    CHECK(ENGINE_FMT_F8_E4M3 == 44);
    CHECK(ENGINE_FMT_NVFP4_PLANES == 45);
    CHECK(ENGINE_FMT_MXFP8 == 46);
    CHECK(ACT_F32 == 0 && ACT_BF16 == 1 && ACT_Q8_1 == 2);
    CHECK(EPILOGUE_STORE == 0 && EPILOGUE_ADD_F32 == 1 && EPILOGUE_SWIGLU == 2 && EPILOGUE_GEGLU == 3);
    CHECK(PDL_NONE == 0 && PDL_WAIT_PREV == 1u && PDL_LAUNCH_NEXT == 2u);
}

void test_registry_validation() {
    PluginRegistry reg;
    std::string err;

    CHECK(!reg.register_plugin(nullptr, err));
    CHECK(!err.empty());

    FormatPluginVTable no_name = valid_vtable();
    no_name.name = "";
    CHECK(!reg.register_plugin(&no_name, err));
    no_name.name = nullptr;
    CHECK(!reg.register_plugin(&no_name, err));

    FormatPluginVTable wrong_abi = valid_vtable();
    wrong_abi.abi_version = MOENGINE_FORMAT_PLUGIN_ABI_VERSION + 1;
    CHECK(!reg.register_plugin(&wrong_abi, err));
    CHECK(err.find("ABI") != std::string::npos);

    const FormatPluginVTable base = valid_vtable();
    struct NullHook {
        const char* name;
        void (*set_null)(FormatPluginVTable&);
    };
    const NullHook nulls[] = {
        {"probe", [](FormatPluginVTable& v) { v.probe = nullptr; }},
        {"open", [](FormatPluginVTable& v) { v.open = nullptr; }},
        {"close", [](FormatPluginVTable& v) { v.close = nullptr; }},
        {"workspace_bytes", [](FormatPluginVTable& v) { v.workspace_bytes = nullptr; }},
        {"warmup", [](FormatPluginVTable& v) { v.warmup = nullptr; }},
        {"state_epoch", [](FormatPluginVTable& v) { v.state_epoch = nullptr; }},
        {"describe_tensor", [](FormatPluginVTable& v) { v.describe_tensor = nullptr; }},
        {"read_tensor", [](FormatPluginVTable& v) { v.read_tensor = nullptr; }},
    };
    for (const NullHook& h : nulls) {
        FormatPluginVTable bad = base;
        h.set_null(bad);
        CHECK(!reg.register_plugin(&bad, err));
        CHECK(err.find(h.name) != std::string::npos);
    }

    // Optional hooks may be null (an ingestion-only plugin).
    FormatPluginVTable ht_only = base;
    ht_only.name = "ingest";
    ht_only.describe_expert = nullptr;
    ht_only.read_expert = nullptr;
    ht_only.linear_group = nullptr;
    ht_only.moe_gpu = nullptr;
    ht_only.cpu_act_stride = nullptr;
    ht_only.cpu_quant_act = nullptr;
    ht_only.moe_cpu = nullptr;
    ht_only.bind_tensor = nullptr;
    ht_only.read_metadata = nullptr;
    CHECK(reg.register_plugin(&ht_only, err));
    CHECK(reg.find("ingest") == &ht_only);
    CHECK(reg.unregister_plugin("ingest"));
    CHECK(reg.find("ingest") == nullptr);
    CHECK(!reg.unregister_plugin("ingest"));
}

void test_registry_probe_find_all() {
    PluginRegistry reg;
    FormatPluginVTable first = valid_vtable();
    FormatPluginVTable second = valid_vtable();
    second.name = "mock2";
    second.probe = mock_probe_second;
    std::string err;
    CHECK(reg.register_plugin(&first, err));
    CHECK(!reg.register_plugin(&first, err));   // duplicate name
    CHECK(reg.register_plugin(&second, err));
    CHECK(reg.size() == 2 && !reg.empty());
    CHECK(reg.find("mock") == &first);
    CHECK(reg.find("missing") == nullptr);
    CHECK(reg.probe("weights.mock") == &first);
    CHECK(reg.probe("weights.m2") == &second);
    CHECK(reg.probe("weights.bin") == nullptr);
    const std::vector<const FormatPluginVTable*> all = reg.all();
    CHECK(all.size() == 2 && all[0] == &first && all[1] == &second);
    CHECK(reg.unregister_plugin(std::string("mock")));
    CHECK(reg.size() == 1);
    reg.clear();
    CHECK(reg.empty());
}

void test_slab_layout() {
    using namespace moengine::core;
    WeightSlabDesc d{};
    d.byte_size = 1000;
    d.alignment = 4096;
    d.guard_bytes = 8192;
    d.engine_fmt = ENGINE_FMT_NVFP4_BLK;
    d.n_planes = 2;
    d.plane_off[0] = 0;
    d.plane_off[1] = 512;
    CHECK(slab_alignment_bytes(d) == 4096);
    CHECK(slab_stride_bytes(d) == 12288);   // 4096 payload + 8192 guard

    WeightSlabDesc default_align{};
    default_align.byte_size = 300;
    CHECK(slab_alignment_bytes(default_align) == 256);
    CHECK(slab_stride_bytes(default_align) == 512);

    WeightSlabDesc guarded{};
    guarded.byte_size = 300;
    guarded.alignment = 256;
    guarded.guard_bytes = 64;
    CHECK(slab_stride_bytes(guarded) == 768);   // 512 payload + 64 guard, rounded to the 256B slot grid

    WeightSlabDesc large_guard{};
    large_guard.byte_size = 4096;
    large_guard.alignment = 256;
    large_guard.guard_bytes = 65536;
    CHECK(slab_stride_bytes(large_guard) == 4096 + 65536);
}

void test_mock_plugin_hooks() {
    PluginRegistry reg;
    FormatPluginVTable v = valid_vtable();
    std::string err;
    CHECK(reg.register_plugin(&v, err));
    const FormatPluginVTable* found = reg.find("mock");
    CHECK(found != nullptr);
    if (found == nullptr) return;

    PluginRepoHandle repo = nullptr;
    char open_err[64] = {};
    CHECK(found->open("model.mock", "", &repo, open_err, sizeof open_err) == 0);
    CHECK(repo != nullptr);
    CHECK(found->workspace_bytes(repo, 16) == 16u * 64u);
    CHECK(found->state_epoch(repo) == 1);
    CHECK(found->warmup(repo, nullptr) == 0);
    reinterpret_cast<MockRepo*>(repo)->epoch = 7;
    CHECK(found->state_epoch(repo) == 7);

    WeightSlabDesc desc{};
    CHECK(found->describe_tensor(repo, "dense.weight", &desc) == 0);
    CHECK(desc.byte_size == 1000 && desc.alignment == 4096 && desc.guard_bytes == 8192 &&
          desc.engine_fmt == ENGINE_FMT_OPAQUE && desc.n_planes == 2 && desc.plane_off[1] == 512);
    uint8_t bytes[16] = {};
    CHECK(found->read_tensor(repo, "dense.weight", bytes, sizeof bytes, open_err, sizeof open_err) == 0);

    CHECK(found->cpu_act_stride != nullptr && found->cpu_act_stride(repo, 3) == 32);
    const float input[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    alignas(64) uint8_t scratch[32] = {};
    found->cpu_quant_act(repo, 3, input, scratch);
    const float* q = reinterpret_cast<const float*>(scratch);
    CHECK(q[0] == 2.0f && q[1] == 4.0f && q[2] == 6.0f && q[3] == 8.0f);

    const uint8_t blob_a[1] = {5};
    const uint8_t blob_b[1] = {10};
    const uint8_t* blobs[2] = {blob_a, blob_b};
    const float weights[2] = {1.0f, 0.5f};
    float out[4] = {};
    found->moe_cpu(repo, 3, scratch, blobs, weights, 2, out);
    CHECK(out[0] == (2.0f + 5.0f) + 0.5f * (2.0f + 10.0f));
    CHECK(out[1] == (4.0f + 5.0f) + 0.5f * (4.0f + 10.0f));
    const MockRepo* state = reinterpret_cast<const MockRepo*>(repo);
    CHECK(state->warmups == 1 && state->quants == 1 && state->moe_calls == 1);

    found->close(repo);
}

void test_builtin_plugin_registration() {
    PluginRegistry& reg = PluginRegistry::instance();
    size_t expected = 0;
#if defined(MOENGINE_PLUGIN_GGUF)
    ++expected;
    const FormatPluginVTable* gguf = reg.find("gguf");
    CHECK(gguf != nullptr);
    if (gguf != nullptr) CHECK(std::strcmp(gguf->name, "gguf") == 0);
#else
    CHECK(reg.find("gguf") == nullptr);
#endif
#if defined(MOENGINE_PLUGIN_BASALT)
    ++expected;
    const FormatPluginVTable* basalt = reg.find("basalt");
    CHECK(basalt != nullptr);
    if (basalt != nullptr) CHECK(std::strcmp(basalt->name, "basalt") == 0);
#else
    CHECK(reg.find("basalt") == nullptr);
#endif
#if defined(MOENGINE_PLUGIN_EXL3)
    ++expected;
    const FormatPluginVTable* exl3 = reg.find("exl3");
    CHECK(exl3 != nullptr);
    if (exl3 != nullptr) CHECK(std::strcmp(exl3->name, "exl3") == 0);
#else
    CHECK(reg.find("exl3") == nullptr);
#endif
    CHECK(reg.size() == expected);
    // The registration is idempotent.
    register_builtin_plugins();
    CHECK(reg.size() == expected);
}

}  // namespace

int main() {
    test_builtin_plugin_registration();
    test_abi_constants();
    test_registry_validation();
    test_registry_probe_find_all();
    test_slab_layout();
    test_mock_plugin_hooks();
    if (g_fail != 0) {
        std::printf("format_plugin_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("format_plugin_test: ok\n");
    return 0;
}
