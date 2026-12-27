// plugins/basalt/basalt_plugin_test.cpp - CPU unit test for the self-contained .basalt quarantine plugin.
#include "moengine/plugins/format_plugin.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

extern "C" const FormatPluginVTable* moengine_format_plugin_basalt(void);

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

constexpr uint64_t kSectionAlign = 2ull << 20;
constexpr uint64_t kHeaderBytes = 64ull << 10;

std::vector<uint8_t> pattern_bytes(uint8_t seed, size_t n) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i)
        out[i] = static_cast<uint8_t>((seed * 131u + i * 7u + i / 4093u) & 0xffu);
    return out;
}

std::string utf8_path(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

void put_u32(std::vector<uint8_t>& b, size_t off, uint32_t v) {
    b[off + 0] = static_cast<uint8_t>(v & 0xffu);
    b[off + 1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    b[off + 2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    b[off + 3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

void put_u64(std::vector<uint8_t>& b, size_t off, uint64_t v) {
    put_u32(b, off, static_cast<uint32_t>(v & 0xffffffffu));
    put_u32(b, off + 4, static_cast<uint32_t>(v >> 32));
}

using SectionSpec = std::pair<std::string, std::vector<uint8_t>>;

bool write_pack(const std::filesystem::path& path, const std::vector<SectionSpec>& secs,
                std::map<std::string, std::pair<uint64_t, uint64_t>>* out_sections = nullptr) {
    std::vector<uint8_t> head(static_cast<size_t>(kHeaderBytes), 0);
    std::memcpy(head.data(), "BASALTMF", 8);
    put_u32(head, 8, 2);   // version
    put_u32(head, 12, static_cast<uint32_t>(secs.size()));
    uint64_t off = kSectionAlign;
    std::vector<uint64_t> offs;
    for (size_t i = 0; i < secs.size(); ++i) {
        uint8_t* e = head.data() + 64 + i * 128;
        const size_t nlen = secs[i].first.size() < 64 ? secs[i].first.size() : 63;
        std::memcpy(e, secs[i].first.data(), nlen);
        put_u64(head, 64 + i * 128 + 64, off);
        put_u64(head, 64 + i * 128 + 72, secs[i].second.size());
        offs.push_back(off);
        if (out_sections != nullptr) (*out_sections)[secs[i].first] = {off, secs[i].second.size()};
        const uint64_t end = off + secs[i].second.size();
        off = ((end + kSectionAlign - 1) / kSectionAlign) * kSectionAlign;
        if (off == offs.back()) off += kSectionAlign;
    }
    put_u64(head, 16, off);   // file_bytes
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(head.data()), static_cast<std::streamsize>(head.size()));
    for (size_t i = 0; i < secs.size(); ++i) {
        f.seekp(static_cast<std::streamoff>(offs[i]));
        f.write(reinterpret_cast<const char*>(secs[i].second.data()),
                static_cast<std::streamsize>(secs[i].second.size()));
    }
    const char zero = 0;
    f.seekp(static_cast<std::streamoff>(off - 1));
    f.write(&zero, 1);
    return static_cast<bool>(f);
}

bool write_file(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(f);
}

}  // namespace

int main() {
    const FormatPluginVTable* vt = moengine_format_plugin_basalt();
    CHECK(vt != nullptr);
    if (vt == nullptr) return 1;
    CHECK(std::strcmp(vt->name, "basalt") == 0);
    CHECK(vt->abi_version == MOENGINE_FORMAT_PLUGIN_ABI_VERSION);
    CHECK(vt->probe != nullptr && vt->open != nullptr && vt->close != nullptr);
    CHECK(vt->describe_tensor != nullptr && vt->describe_expert != nullptr);
    CHECK(vt->read_tensor != nullptr && vt->read_expert != nullptr);

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::filesystem::path pack_path = dir / ("plugin_basalt_test_" + std::to_string(stamp) + ".basalt");
    const std::filesystem::path garbage_path = dir / ("plugin_basalt_test_" + std::to_string(stamp) + ".garbage");
    const std::filesystem::path v1_path = dir / ("plugin_basalt_test_" + std::to_string(stamp) + ".v1");

    const std::string meta =
        "{"
        "\"arch\":\"testarch\","
        "\"geometry\":{\"block_count\":1,\"embedding_length\":32,\"expert_count\":2,"
        "\"expert_feed_forward_length\":32},"
        "\"tensors\":{"
        "\"token_embd.weight\":{\"type\":\"Q8_0\",\"type_id\":8,\"shape\":[32,4],\"bytes\":136,\"offset\":0},"
        "\"blk.0.attn_nvfp4.weight\":{\"type\":\"NVFP4\",\"type_id\":40,\"shape\":[64,2],\"offset\":4096},"
        "\"blk.0.attn_mxfp8.weight\":{\"type\":\"MXFP8\",\"type_id\":46,\"shape\":[128,1],\"offset\":8192},"
        "\"blk.0.attn_bf16.weight\":{\"type\":\"BF16\",\"type_id\":30,\"shape\":[16],\"offset\":12288},"
        "\"blk.0.attn_f32.weight\":{\"type\":\"F32\",\"type_id\":0,\"shape\":[8],\"offset\":16384},"
        "\"legacy.stq.weight\":{\"type\":\"STQ_Trellis\",\"shape\":[16,16],\"bytes\":512,\"offset\":20480},"
        "\"legacy.dense_i8.weight\":{\"type\":\"dense_i8\",\"shape\":[32,32],\"bytes\":1024,\"offset\":24576}"
        "}"
        "}";
    const std::string layout = "# experts v5\n0 46 46 0 1024\n1 166 166 2048 1024\n";
    const std::vector<uint8_t> gguf_bytes = pattern_bytes(0x41, 32768);
    const std::vector<uint8_t> experts_bytes = pattern_bytes(0x55, 4096);

    std::vector<SectionSpec> secs;
    secs.push_back({"meta", std::vector<uint8_t>(meta.begin(), meta.end())});
    secs.push_back({"gguf", gguf_bytes});
    secs.push_back({"experts.layout", std::vector<uint8_t>(layout.begin(), layout.end())});
    secs.push_back({"experts", experts_bytes});
    std::map<std::string, std::pair<uint64_t, uint64_t>> expected_sections;
    CHECK(write_pack(pack_path, secs, &expected_sections));
    CHECK(write_file(garbage_path, {'g', 'a', 'r', 'b', 'a', 'g', 'e'}));
    {
        std::vector<uint8_t> v1(static_cast<size_t>(kHeaderBytes), 0);
        std::memcpy(v1.data(), "BASALTMF", 8);
        put_u32(v1, 8, 1);
        put_u64(v1, 16, kHeaderBytes);
        CHECK(write_file(v1_path, v1));
    }

    const std::string pack_str = utf8_path(pack_path);
    CHECK(vt->probe(pack_str.c_str()) == 1);
    CHECK(vt->probe(utf8_path(garbage_path).c_str()) == 0);
    CHECK(vt->probe(utf8_path(v1_path).c_str()) == 0);
    CHECK(vt->probe("/definitely/not/a/real/pack.basalt") == 0);

    // A version 1 pack is refused by open() (probe() declines it above).
    {
        PluginRepoHandle v1_repo = nullptr;
        char v1_err[256] = {};
        CHECK(vt->open(utf8_path(v1_path).c_str(), "", &v1_repo, v1_err, sizeof v1_err) != 0);
        CHECK(v1_repo == nullptr);
        CHECK(std::strstr(v1_err, "version 1") != nullptr);
    }

    PluginRepoHandle repo = nullptr;
    char err[256] = {};
    CHECK(vt->open(pack_str.c_str(), "", &repo, err, sizeof err) == 0);
    CHECK(repo != nullptr);
    if (repo == nullptr) return 1;

    WeightSlabDesc desc{};
    CHECK(vt->describe_tensor(repo, "token_embd.weight", &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_Q8_0 && desc.byte_size == 136);
    CHECK(desc.alignment == 256 && desc.guard_bytes == 4096);

    CHECK(vt->describe_tensor(repo, "blk.0.attn_nvfp4.weight", &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_NVFP4_BLK && desc.byte_size == 72);
    CHECK(vt->describe_tensor(repo, "blk.0.attn_mxfp8.weight", &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_MXFP8 && desc.byte_size == 132);
    CHECK(vt->describe_tensor(repo, "blk.0.attn_bf16.weight", &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_BF16 && desc.byte_size == 32);
    CHECK(vt->describe_tensor(repo, "blk.0.attn_f32.weight", &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_F32 && desc.byte_size == 32);
    CHECK(vt->describe_tensor(repo, "legacy.stq.weight", &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_OPAQUE && desc.byte_size == 512);
    CHECK(vt->describe_tensor(repo, "legacy.dense_i8.weight", &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_OPAQUE && desc.byte_size == 1024);
    // Section fallback for ingestion-only lookups.
    CHECK(vt->describe_tensor(repo, "experts", &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_OPAQUE && desc.byte_size == 4096);
    CHECK(vt->describe_tensor(repo, "missing", &desc) != 0);

    // Container section table (used by Core's ModelFile::open through the plugin registry).
    CHECK(vt->describe_container != nullptr);
    if (vt->describe_container != nullptr) {
        PluginContainerInfo cinfo{};
        CHECK(vt->describe_container(repo, nullptr, nullptr, 0, err, sizeof err) != 0);
        CHECK(vt->describe_container(repo, &cinfo, nullptr, 0, err, sizeof err) == 0);
        CHECK(cinfo.section_count == expected_sections.size());
        CHECK(cinfo.file_bytes == std::filesystem::file_size(pack_path));
        std::vector<PluginSectionInfo> listed(cinfo.section_count);
        CHECK(vt->describe_container(repo, &cinfo, listed.data(), static_cast<uint32_t>(listed.size()), err,
                                     sizeof err) == 0);
        std::map<std::string, std::pair<uint64_t, uint64_t>> got;
        for (const PluginSectionInfo& entry : listed) {
            got[std::string(entry.name)] = {entry.offset, entry.bytes};
            CHECK(entry.offset % kSectionAlign == 0);
        }
        CHECK(got == expected_sections);
        std::vector<uint8_t> meta_bytes(meta.size());
        CHECK(vt->read_tensor(repo, "meta", meta_bytes.data(), meta_bytes.size(), err, sizeof err) == 0);
        CHECK(std::memcmp(meta_bytes.data(), meta.data(), meta.size()) == 0);
    }

    std::vector<uint8_t> buf(1024);
    CHECK(vt->read_tensor(repo, "token_embd.weight", buf.data(), 136, err, sizeof err) == 0);
    CHECK(std::memcmp(buf.data(), gguf_bytes.data(), 136) == 0);
    CHECK(vt->read_tensor(repo, "legacy.dense_i8.weight", buf.data(), 1024, err, sizeof err) == 0);
    CHECK(std::memcmp(buf.data(), gguf_bytes.data() + 24576, 1024) == 0);
    CHECK(vt->read_tensor(repo, "legacy.dense_i8.weight", buf.data(), 1025, err, sizeof err) != 0);
    CHECK(vt->read_tensor(repo, "missing", buf.data(), 16, err, sizeof err) != 0);

    CHECK(vt->describe_expert(repo, 0, &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_MXFP8 && desc.byte_size == 1024);
    CHECK(desc.alignment == 256 && desc.guard_bytes == 4096);
    CHECK(vt->describe_expert(repo, 1, &desc) == 0);
    CHECK(desc.engine_fmt == ENGINE_FMT_OPAQUE && desc.byte_size == 1024);
    CHECK(vt->describe_expert(repo, 2, &desc) != 0);

    CHECK(vt->read_expert(repo, 1, 1, buf.data(), 1024, err, sizeof err) == 0);
    CHECK(std::memcmp(buf.data(), experts_bytes.data() + 2048 + 1024, 1024) == 0);
    CHECK(vt->read_expert(repo, 0, 0, buf.data(), 1024, err, sizeof err) == 0);
    CHECK(std::memcmp(buf.data(), experts_bytes.data(), 1024) == 0);
    CHECK(vt->read_expert(repo, 1, 2, buf.data(), 1024, err, sizeof err) != 0);
    CHECK(vt->read_expert(repo, 1, 0, buf.data(), 1025, err, sizeof err) != 0);
    CHECK(vt->read_expert(repo, 5, 0, buf.data(), 1024, err, sizeof err) != 0);

    CHECK(vt->warmup(repo, nullptr) == 0);
    CHECK(vt->workspace_bytes(repo, 4) > 0);
    CHECK(vt->workspace_bytes(repo, 8) > vt->workspace_bytes(repo, 4));
    const uint64_t epoch0 = vt->state_epoch(repo);
    CHECK(epoch0 >= 1);
    CHECK(vt->state_epoch(repo) >= epoch0);

    vt->close(repo);
    std::error_code ec;
    std::filesystem::remove(pack_path, ec);
    std::filesystem::remove(garbage_path, ec);
    std::filesystem::remove(v1_path, ec);

    if (g_fail != 0) {
        std::printf("plugin_basalt_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("plugin_basalt_test: ok\n");
    return 0;
}
