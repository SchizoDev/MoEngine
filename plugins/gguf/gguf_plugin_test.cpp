// plugins/gguf/gguf_plugin_test.cpp - CPU unit test for the self-contained GGUF quarantine plugin.
#include "moengine/plugins/format_plugin.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

extern "C" const FormatPluginVTable* moengine_format_plugin_gguf(void);

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xffu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
}

void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    put_u32(b, static_cast<uint32_t>(v & 0xffffffffu));
    put_u32(b, static_cast<uint32_t>(v >> 32));
}

void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

void put_kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) {
    put_str(b, k);
    put_u32(b, 8);
    put_str(b, v);
}

void put_kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
    put_str(b, k);
    put_u32(b, 4);
    put_u32(b, v);
}

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 0;
    std::vector<uint8_t> data;
};

std::vector<uint8_t> pattern_bytes(uint8_t seed, size_t n) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i)
        out[i] = static_cast<uint8_t>((seed * 131u + i * 7u + i / 4093u) & 0xffu);
    return out;
}

// One Q8_0 expert slice: `rows` rows of `cols` values, constant fp16 scale 1.0 and constant int8 code.
std::vector<uint8_t> q8_constant_slice(uint64_t rows, uint64_t cols, int8_t code) {
    const uint64_t blocks = cols / 32;
    std::vector<uint8_t> out(static_cast<size_t>(rows * blocks * 34), 0);
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t b = 0; b < blocks; ++b) {
            uint8_t* p = out.data() + static_cast<size_t>((r * blocks + b) * 34);
            p[0] = 0x00;
            p[1] = 0x3c;   // fp16 1.0
            for (int j = 0; j < 32; ++j) p[2 + j] = static_cast<uint8_t>(code);
        }
    }
    return out;
}

bool write_file(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(f);
}

std::string utf8_path(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

double expected_expert(uint64_t n_ff, double gate, double up, double down) {
    const double h = (gate / (1.0 + std::exp(-gate))) * up;
    return static_cast<double>(n_ff) * down * h;
}

void write_gguf(const std::filesystem::path& path, const std::map<std::string, std::vector<uint8_t>>& payloads) {
    std::vector<TensorSpec> tensors;
    // Native Q8_0 dense tensor.
    tensors.push_back({"token_embd.weight", {32, 4}, 8, payloads.at("token_embd.weight")});
    // Legacy Q4_K dense tensor (would be OPAQUE).
    tensors.push_back({"blk.0.attn_q.weight", {256, 2}, 12, payloads.at("blk.0.attn_q.weight")});
    // Layer 0: native Q8_0 routed experts, 2 experts of 32x32.
    tensors.push_back({"blk.0.ffn_gate_exps.weight", {32, 32, 2}, 8, payloads.at("blk.0.ffn_gate_exps.weight")});
    tensors.push_back({"blk.0.ffn_up_exps.weight", {32, 32, 2}, 8, payloads.at("blk.0.ffn_up_exps.weight")});
    tensors.push_back({"blk.0.ffn_down_exps.weight", {32, 32, 2}, 8, payloads.at("blk.0.ffn_down_exps.weight")});
    // Layer 1: legacy Q4_K routed experts, 2 experts of 256x256 (OPAQUE execution role).
    tensors.push_back({"blk.1.ffn_gate_exps.weight", {256, 256, 2}, 12, payloads.at("blk.1.ffn_gate_exps.weight")});
    tensors.push_back({"blk.1.ffn_up_exps.weight", {256, 256, 2}, 12, payloads.at("blk.1.ffn_up_exps.weight")});
    tensors.push_back({"blk.1.ffn_down_exps.weight", {256, 256, 2}, 12, payloads.at("blk.1.ffn_down_exps.weight")});

    std::vector<uint8_t> b;
    put_u32(b, 0x46554747u);
    put_u32(b, 3);
    put_u64(b, tensors.size());
    const uint64_t n_kv = 6;
    put_u64(b, n_kv);
    put_kv_str(b, "general.architecture", "testarch");
    put_kv_u32(b, "general.alignment", 32);
    put_kv_u32(b, "testarch.embedding_length", 32);
    put_kv_u32(b, "testarch.feed_forward_length", 32);
    put_kv_u32(b, "testarch.expert_count", 2);
    put_kv_u32(b, "testarch.block_count", 1);

    uint64_t offset = 0;
    std::vector<uint64_t> offsets;
    for (const TensorSpec& t : tensors) {
        put_str(b, t.name);
        put_u32(b, static_cast<uint32_t>(t.shape.size()));
        for (uint64_t d : t.shape) put_u64(b, d);
        put_u32(b, t.type);
        put_u64(b, offset);
        offsets.push_back(offset);
        offset = (offset + t.data.size() + 31u) / 32u * 32u;
    }
    const uint64_t data_start = (b.size() + 31u) / 32u * 32u;
    b.resize(static_cast<size_t>(data_start), 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        b.resize(static_cast<size_t>(data_start + offsets[i]), 0);
        b.insert(b.end(), tensors[i].data.begin(), tensors[i].data.end());
    }
    CHECK(write_file(path, b));
}

}  // namespace

int main() {
    const FormatPluginVTable* vt = moengine_format_plugin_gguf();
    CHECK(vt != nullptr);
    if (vt == nullptr) return 1;
    CHECK(std::strcmp(vt->name, "gguf") == 0);
    CHECK(vt->abi_version == MOENGINE_FORMAT_PLUGIN_ABI_VERSION);
    CHECK(vt->probe != nullptr && vt->open != nullptr && vt->close != nullptr);
    CHECK(vt->describe_tensor != nullptr && vt->describe_expert != nullptr);
    CHECK(vt->read_tensor != nullptr && vt->read_expert != nullptr);

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::filesystem::path gguf_path = dir / ("plugin_gguf_test_" + std::to_string(stamp) + ".gguf");
    const std::filesystem::path garbage_path = dir / ("plugin_gguf_test_" + std::to_string(stamp) + ".garbage");
    const std::filesystem::path v4_path = dir / ("plugin_gguf_test_" + std::to_string(stamp) + ".v4");

    std::map<std::string, std::vector<uint8_t>> payloads;
    payloads["token_embd.weight"] = pattern_bytes(0x11, 136);
    payloads["blk.0.attn_q.weight"] = pattern_bytes(0x22, 288);

    // Layer 0 Q8_0 experts: constant matrices so the CPU reference output is checkable by hand.
    const uint64_t l0_slice = 32 * 34;   // 32 out rows of one 32-value Q8_0 block = 1088 bytes
    {
        auto gate = q8_constant_slice(32, 32, 1);
        auto gate1 = q8_constant_slice(32, 32, 2);
        gate.insert(gate.end(), gate1.begin(), gate1.end());
        payloads["blk.0.ffn_gate_exps.weight"] = gate;
        auto up = q8_constant_slice(32, 32, 2);
        auto up1 = q8_constant_slice(32, 32, 4);
        up.insert(up.end(), up1.begin(), up1.end());
        payloads["blk.0.ffn_up_exps.weight"] = up;
        auto down = q8_constant_slice(32, 32, 3);
        auto down1 = q8_constant_slice(32, 32, 1);
        down.insert(down.end(), down1.begin(), down1.end());
        payloads["blk.0.ffn_down_exps.weight"] = down;
    }
    // Layer 1 Q4_K experts: 256 x 256 x 2 experts per tensor (144 bytes per 256-value block).
    const size_t l1_tensor_bytes = 256u * 256u * 2u / 256u * 144u;
    payloads["blk.1.ffn_gate_exps.weight"] = pattern_bytes(0x31, l1_tensor_bytes);
    payloads["blk.1.ffn_up_exps.weight"] = pattern_bytes(0x32, l1_tensor_bytes);
    payloads["blk.1.ffn_down_exps.weight"] = pattern_bytes(0x33, l1_tensor_bytes);

    write_gguf(gguf_path, payloads);
    CHECK(write_file(garbage_path, {'n', 'o', 't', 'g', 'g', 'u', 'f'}));
    {
        std::vector<uint8_t> v4;
        put_u32(v4, 0x46554747u);
        put_u32(v4, 4);
        put_u64(v4, 0);
        put_u64(v4, 0);
        CHECK(write_file(v4_path, v4));
    }

    const std::string gguf_str = utf8_path(gguf_path);
    CHECK(vt->probe(gguf_str.c_str()) == 1);
    CHECK(vt->probe(utf8_path(garbage_path).c_str()) == 0);
    CHECK(vt->probe(utf8_path(v4_path).c_str()) == 0);
    CHECK(vt->probe("/definitely/not/a/real/model.gguf") == 0);

    PluginRepoHandle repo = nullptr;
    char err[256] = {};
    CHECK(vt->open(gguf_str.c_str(), "", &repo, err, sizeof err) == 0);
    CHECK(repo != nullptr);
    if (repo == nullptr) return 1;

    WeightSlabDesc desc{};
    CHECK(vt->describe_tensor(repo, "token_embd.weight", &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_Q8_0);
    CHECK(desc.byte_size == 136);
    CHECK(desc.alignment == 256 && desc.guard_bytes == 4096);

    CHECK(vt->describe_tensor(repo, "blk.0.attn_q.weight", &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_OPAQUE);
    CHECK(desc.byte_size == 288);

    CHECK(vt->describe_tensor(repo, "missing.weight", &desc) != 0);

    std::vector<uint8_t> read_buf(288);
    CHECK(vt->read_tensor(repo, "token_embd.weight", read_buf.data(), 136, err, sizeof err) == 0);
    CHECK(std::memcmp(read_buf.data(), payloads["token_embd.weight"].data(), 136) == 0);
    CHECK(vt->read_tensor(repo, "blk.0.attn_q.weight", read_buf.data(), 288, err, sizeof err) == 0);
    CHECK(std::memcmp(read_buf.data(), payloads["blk.0.attn_q.weight"].data(), 288) == 0);
    CHECK(vt->read_tensor(repo, "blk.0.attn_q.weight", read_buf.data(), 289, err, sizeof err) != 0);
    CHECK(err[0] != '\0');
    CHECK(vt->read_tensor(repo, "missing.weight", read_buf.data(), 16, err, sizeof err) != 0);

    // Experts
    CHECK(vt->describe_expert(repo, 0, &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_Q8_0);
    CHECK(desc.byte_size == 3 * l0_slice);
    CHECK(desc.alignment == 256 && desc.guard_bytes == 4096);
    CHECK(vt->describe_expert(repo, 1, &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_OPAQUE);
    CHECK(desc.byte_size == 3 * (l1_tensor_bytes / 2));
    CHECK(vt->describe_expert(repo, 99, &desc) != 0);

    std::vector<uint8_t> expert_buf(3 * l0_slice);
    CHECK(vt->read_expert(repo, 0, 0, expert_buf.data(), expert_buf.size(), err, sizeof err) == 0);
    {
        std::vector<uint8_t> expect;
        for (const char* n : {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"}) {
            const auto& p = payloads[n];
            expect.insert(expect.end(), p.begin(), p.begin() + static_cast<std::ptrdiff_t>(l0_slice));
        }
        CHECK(expect == expert_buf);
    }
    std::vector<uint8_t> expert1_buf(3 * l0_slice);
    CHECK(vt->read_expert(repo, 0, 1, expert1_buf.data(), expert1_buf.size(), err, sizeof err) == 0);
    {
        std::vector<uint8_t> expect;
        for (const char* n : {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"}) {
            const auto& p = payloads[n];
            expect.insert(expect.end(), p.begin() + static_cast<std::ptrdiff_t>(l0_slice), p.end());
        }
        CHECK(expect == expert1_buf);
    }
    CHECK(vt->read_expert(repo, 0, 2, expert_buf.data(), expert_buf.size(), err, sizeof err) != 0);
    CHECK(vt->read_expert(repo, 0, 0, expert_buf.data(), expert_buf.size() + 1, err, sizeof err) != 0);

    // Hooks
    CHECK(vt->warmup(repo, nullptr) == 0);
    CHECK(vt->workspace_bytes(repo, 8) > 0);
    CHECK(vt->workspace_bytes(repo, 16) > vt->workspace_bytes(repo, 8));
    CHECK(vt->workspace_bytes(repo, 0) == 0);
    const uint64_t epoch0 = vt->state_epoch(repo);
    CHECK(epoch0 >= 1);
    CHECK(vt->state_epoch(repo) >= epoch0);

    // CPU expert dot hook on native Q8_0 layer 0.
    CHECK(vt->cpu_act_stride != nullptr && vt->cpu_quant_act != nullptr && vt->moe_cpu != nullptr);
    const size_t stride0 = vt->cpu_act_stride(repo, 0);
    CHECK(stride0 >= 32 * sizeof(float));
    float input[32];
    for (int i = 0; i < 32; ++i) input[i] = 1.0f / 32.0f;
    std::vector<uint8_t> scratch(stride0, 0);
    vt->cpu_quant_act(repo, 0, input, scratch.data());
    float out0[32] = {};
    const float w1[1] = {1.0f};
    const uint8_t* blobs0[1] = {expert_buf.data()};
    vt->moe_cpu(repo, 0, scratch.data(), blobs0, w1, 1, out0);
    const double want0 = expected_expert(32, 1.0, 2.0, 3.0);
    for (int i = 0; i < 32; ++i) CHECK(std::fabs(out0[i] - want0) < 1e-2);

    float out1[32] = {};
    const uint8_t* blobs1[1] = {expert1_buf.data()};
    vt->moe_cpu(repo, 0, scratch.data(), blobs1, w1, 1, out1);
    const double want1 = expected_expert(32, 2.0, 4.0, 1.0);
    for (int i = 0; i < 32; ++i) CHECK(std::fabs(out1[i] - want1) < 2e-2);

    float out_weighted[32] = {};
    const uint8_t* blobs_both[2] = {expert_buf.data(), expert1_buf.data()};
    const float weights_both[2] = {0.25f, 0.75f};
    vt->moe_cpu(repo, 0, scratch.data(), blobs_both, weights_both, 2, out_weighted);
    for (int i = 0; i < 32; ++i)
        CHECK(std::fabs(out_weighted[i] - (0.25 * want0 + 0.75 * want1)) < 2e-2);

    // CPU reference hook on legacy Q4_K expert layer 1 (OPAQUE): deterministic and linear in expert weights.
    const size_t l1_slice = l1_tensor_bytes / 2;
    std::vector<uint8_t> blob1(3 * l1_slice);
    CHECK(vt->read_expert(repo, 1, 0, blob1.data(), blob1.size(), err, sizeof err) == 0);
    const size_t stride1 = vt->cpu_act_stride(repo, 1);
    CHECK(stride1 >= 256 * sizeof(float));
    std::vector<float> input1(256);
    for (int i = 0; i < 256; ++i) input1[i] = static_cast<float>((i % 17) - 8) * 0.01f;
    std::vector<uint8_t> scratch1(stride1, 0);
    vt->cpu_quant_act(repo, 1, input1.data(), scratch1.data());
    std::vector<float> outa(256, 0.0f), outb(256, 0.0f), out_half(256, 0.0f);
    const uint8_t* blobs_l1[1] = {blob1.data()};
    const float w_1[1] = {1.0f};
    const float w_half[1] = {0.5f};
    vt->moe_cpu(repo, 1, scratch1.data(), blobs_l1, w_1, 1, outa.data());
    vt->moe_cpu(repo, 1, scratch1.data(), blobs_l1, w_1, 1, outb.data());
    vt->moe_cpu(repo, 1, scratch1.data(), blobs_l1, w_half, 1, out_half.data());
    // Opaque unsupported Q4_K CPU decode fails closed (zeroed finite output, no placeholder byte-code fallback per Pillar 3).
    CHECK(outa == outb);
    for (int i = 0; i < 256; ++i) {
        CHECK(std::isfinite(outa[static_cast<size_t>(i)]));
        CHECK(outa[static_cast<size_t>(i)] == 0.0f);
        CHECK(out_half[static_cast<size_t>(i)] == 0.0f);
    }

    vt->close(repo);
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
    std::filesystem::remove(garbage_path, ec);
    std::filesystem::remove(v4_path, ec);

    if (g_fail != 0) {
        std::printf("plugin_gguf_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("plugin_gguf_test: ok\n");
    return 0;
}
