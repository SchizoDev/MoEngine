// plugins/exl3/exl3_plugin_test.cpp - CPU unit test for the self-contained EXL3 quarantine plugin.
#include "moengine/plugins/format_plugin.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

extern "C" const FormatPluginVTable* moengine_format_plugin_exl3(void);

namespace {

namespace fs = std::filesystem;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

}  // namespace

int main() {
    const FormatPluginVTable* vt = moengine_format_plugin_exl3();
    CHECK(vt != nullptr);
    CHECK(vt->abi_version == MOENGINE_FORMAT_PLUGIN_ABI_VERSION);
    CHECK(std::strcmp(vt->name, "exl3") == 0);

    const fs::path dir = fs::temp_directory_path() / "moengine_exl3_plugin_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    CHECK(!ec);

    // Non-EXL3 path is rejected by probe.
    const fs::path non_dir = fs::temp_directory_path() / "moengine_exl3_non_exl3";
    fs::remove_all(non_dir, ec);
    fs::create_directories(non_dir, ec);
    {
        std::ofstream f(non_dir / "config.json", std::ios::binary);
        f << R"({"model_type":"qwen4","hidden_size":16})";
    }
    CHECK(vt->probe(non_dir.string().c_str()) == 0);
    fs::remove_all(non_dir, ec);

    // Write EXL3 config.json, shard payload, and exl3_index.txt.
    {
        std::ofstream f(dir / "config.json", std::ios::binary);
        f << R"({"quantization_config":{"quant_method":"exl3","bits_per_weight":3.5},"hidden_size":4,"moe_intermediate_size":8})";
    }

    const std::vector<uint8_t> dense_payload = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    // Expert blob: magic='EX3C' + type_id=(160+7) + 4 float scales.
    std::vector<uint8_t> exp_payload(8 + 4 * sizeof(float), 0);
    const uint32_t magic = 0x43335845u;
    const int32_t tid = 160 + 7;
    const float scales[4] = {2.0f, -1.0f, 0.5f, 4.0f};
    std::memcpy(exp_payload.data(), &magic, 4);
    std::memcpy(exp_payload.data() + 4, &tid, 4);
    std::memcpy(exp_payload.data() + 8, scales, sizeof(scales));

    {
        std::ofstream f(dir / "weights.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(dense_payload.data()), static_cast<std::streamsize>(dense_payload.size()));
        f.write(reinterpret_cast<const char*>(exp_payload.data()), static_cast<std::streamsize>(exp_payload.size()));
    }
    {
        std::ofstream f(dir / "exl3_index.txt", std::ios::binary);
        f << "tensor model.layers.0.self_attn.q_proj weights.bin 0 " << dense_payload.size() << " 7 4 4\n";
        f << "expert 0 2 weights.bin " << dense_payload.size() << " " << exp_payload.size() << " 7 4 8\n";
    }

    CHECK(vt->probe(dir.string().c_str()) == 1);

    PluginRepoHandle repo = nullptr;
    char err[256] = {};
    CHECK(vt->open(dir.string().c_str(), nullptr, &repo, err, sizeof(err)) == 0);
    CHECK(repo != nullptr);
    CHECK(vt->warmup(repo, nullptr) == 0);
    CHECK(vt->state_epoch(repo) >= 1);
    CHECK(vt->workspace_bytes(repo, 8) > 0);

    WeightSlabDesc td = {};
    CHECK(vt->describe_tensor(repo, "model.layers.0.self_attn.q_proj", &td) == 0);
    CHECK(td.engine_fmt == ENGINE_FMT_OPAQUE);
    CHECK(td.alignment == 256);
    CHECK(td.guard_bytes == 65536);
    CHECK(td.byte_size == dense_payload.size());

    std::vector<uint8_t> got_dense(td.byte_size, 0);
    CHECK(vt->read_tensor(repo, "model.layers.0.self_attn.q_proj", got_dense.data(), got_dense.size(), err, sizeof(err)) == 0);
    CHECK(got_dense == dense_payload);

    WeightSlabDesc ed = {};
    CHECK(vt->describe_expert(repo, 0, &ed) == 0);
    CHECK(ed.engine_fmt == ENGINE_FMT_OPAQUE);
    CHECK(ed.alignment == 256);
    CHECK(ed.guard_bytes == 65536);
    CHECK(ed.byte_size == exp_payload.size());

    std::vector<uint8_t> got_exp(ed.byte_size, 0);
    CHECK(vt->read_expert(repo, 0, 2, got_exp.data(), got_exp.size(), err, sizeof(err)) == 0);
    CHECK(got_exp == exp_payload);

    // CPU expert hook round-trip
    const size_t stride = vt->cpu_act_stride(repo, 0);
    CHECK(stride == 4 * sizeof(float));
    std::vector<uint8_t> scratch(stride, 0);
    const float in_act[4] = {1.0f, 2.0f, 4.0f, -0.5f};
    vt->cpu_quant_act(repo, 0, in_act, scratch.data());
    float out_act[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* blobs[1] = {got_exp.data()};
    const float routing_w[1] = {0.5f};
    vt->moe_cpu(repo, 0, scratch.data(), blobs, routing_w, 1, out_act);
    // expected: 0.5 * [2*1, -1*2, 0.5*4, 4*(-0.5)] = [1.0, -1.0, 1.0, -1.0]
    CHECK(std::fabs(out_act[0] - 1.0f) < 1e-6f);
    CHECK(std::fabs(out_act[1] + 1.0f) < 1e-6f);
    CHECK(std::fabs(out_act[2] - 1.0f) < 1e-6f);
    CHECK(std::fabs(out_act[3] + 1.0f) < 1e-6f);

    vt->close(repo);
    fs::remove_all(dir, ec);
    std::printf("plugin_exl3_test: ok\n");
    return 0;
}
