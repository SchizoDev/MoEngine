// tests/core/model_file_test.cpp - ModelFile (moengine/core/model_file.hpp) on a synthetic checkpoint/pack:
//   * generic Core utilities that work in every build: open_memory / virtual packs, section ranges, the JSON of
//     `meta`, the GGUF view of the `gguf` section, the expert layout text and the hc8 table round trip;
//   * file-backed `.basalt` behavior: with -DMOENGINE_PLUGINS=basalt the plugin parses the pack's section table and
//     metadata; with the default Core-only build (-DMOENGINE_PLUGINS="") a valid pack is refused with an actionable
//     message and no format reader lives in Core.
// No model, no GPU.
#include "moengine/artifact/gguf_reader.hpp"
#include "moengine/safetensors/virtual_pack.hpp"
#include "moengine/core/model_file.hpp"
#include "moengine/kernels/cpu/expert_layout.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace moengine::core;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("moengine-model-file-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() { std::error_code ignored; fs::remove_all(path, ignored); }
};

// The on-disk fixture layout (the format identity lives in plugins/basalt/basalt_format.hpp now; the fixture writer
// spells it locally so both the Core-only refusal test and the plugin test read the same bytes).
constexpr char kPackMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'M', 'F'};
constexpr uint32_t kPackVersion = 2;
constexpr uint64_t kPackSectionAlign = 2ull << 20;
constexpr uint64_t kPackHeaderBytes = 64ull << 10;

struct Sec { std::string name; std::string data; };
struct WrittenPack {
    std::string path;
    uint64_t file_bytes = 0;
    std::map<std::string, std::pair<uint64_t, uint64_t>> sections;   // name -> (offset, bytes)
};

/// Writes a `.basalt` fixture with the given sections, each at a multiple of kPackSectionAlign.
WrittenPack write_pack(const fs::path& path, const std::vector<Sec>& secs, bool truncate = false,
                       uint32_t version = kPackVersion) {
    WrittenPack out;
    out.path = path.string();
    std::vector<char> file(static_cast<size_t>(kPackHeaderBytes), 0);
    std::memcpy(file.data(), kPackMagic, 8);
    auto put_u32 = [&](size_t off, uint32_t v) {
        for (int i = 0; i < 4; ++i) file[off + (size_t) i] = (char) ((v >> (8 * i)) & 0xffu);
    };
    auto put_u64 = [&](size_t off, uint64_t v) {
        for (int i = 0; i < 8; ++i) file[off + (size_t) i] = (char) ((v >> (8 * i)) & 0xffu);
    };
    put_u32(8, version);
    put_u32(12, static_cast<uint32_t>(secs.size()));
    for (size_t i = 0; i < secs.size(); ++i) {
        const uint64_t off = (file.size() + kPackSectionAlign - 1) / kPackSectionAlign * kPackSectionAlign;
        file.resize(static_cast<size_t>(off), 0);
        file.insert(file.end(), secs[i].data.begin(), secs[i].data.end());
        const size_t e = 64 + i * 128;
        const size_t nlen = secs[i].name.size() < 64 ? secs[i].name.size() : 63;
        std::memcpy(file.data() + e, secs[i].name.data(), nlen);
        put_u64(e + 64, off);
        put_u64(e + 72, secs[i].data.size());
        out.sections[secs[i].name] = {off, secs[i].data.size()};
    }
    // The complete aligned file ends just past the last section's bytes.
    uint64_t last_end = static_cast<uint64_t>(file.size());
    put_u64(16, last_end);
    out.file_bytes = last_end;
    if (truncate) file.resize(file.size() - 10);
    std::ofstream(path, std::ios::binary | std::ios::trunc).write(file.data(), (std::streamsize) file.size());
    return out;
}

/// An hc8 section holding one copy (the layout model_file.hpp describes).
std::string hc8_section(const Hc8Copy& c) {
    Hc8Header h{};
    std::memcpy(h.magic, "MOENGH8", 8);
    h.version = 1;
    h.n_entries = 1;
    Hc8Entry e{};
    std::memcpy(e.name, c.name.data(), c.name.size());
    e.rows = c.rows;
    e.cols = c.cols;
    e.srow = c.srow;
    e.offset = 256;
    e.bytes = c.data.size();
    std::string out(256, '\0');
    std::memcpy(out.data(), &h, sizeof h);
    std::memcpy(out.data() + sizeof h, &e, sizeof e);
    out.append(reinterpret_cast<const char*>(c.data.data()), c.data.size());
    return out;
}

std::shared_ptr<const std::vector<uint8_t>> bytes_of(const std::string& s) {
    return std::make_shared<const std::vector<uint8_t>>(s.begin(), s.end());
}

void test_generic_memory_container(const std::string& meta, const std::string& gg, const std::string& hc8_bytes,
                                   const std::string& layout, const Hc8Copy& hc8_copy) {
    std::string err;
    ModelFile::MemorySections mem;
    mem.emplace("meta", bytes_of(meta));
    mem.emplace("gguf", bytes_of(gg));
    mem.emplace("hc8", bytes_of(hc8_bytes));
    mem.emplace("experts.layout", bytes_of(layout));

    std::printf("1. the memory-backed container (virtual pack)\n");
    ModelFile m;
    {
        const bool ok = m.open_memory("memory-checkpoint", mem, "", err);
        check(ok, "open_memory: " + err);
    }
    check(m.find("gguf") != nullptr && m.find("nothing") == nullptr, "find");
    check(m.range("gguf").in_memory() && m.range("gguf").bytes == gg.size(),
          "a memory section is exposed as a sized in-memory range");
    check(m.range("nothing").empty(), "an absent section is an empty range");
    std::vector<uint8_t> raw;
    check(m.read("gguf", raw, err) && raw.size() == gg.size() && raw[5] == 5, "read a section");

    std::printf("2. meta and the GGUF view (memory-backed)\n");
    {
        const bool ok = m.load_meta(err);
        check(ok, "load_meta: " + err);
    }
    {
        const bool ok = moengine::safetensors::register_model_view(m, err);
        check(ok, "register_model_view: " + err);
    }
    {
        const moengine::GgufModel g(std::vector<std::string>{"memory-checkpoint"});
        const moengine::MetaValue* ec = g.meta().get("qwen4exp.expert_count");
        const moengine::MetaValue* fb = g.meta().get("qwen4exp.rope.freq_base");
        const moengine::MetaValue* nm = g.meta().get("name");
        const moengine::MetaValue* tk = g.meta().get("tok");
        check(ec && ec->u == 512 && fb && fb->num() == 1e7 && nm && nm->s == "h\xc3\xa9" && tk && tk->count == 3,
              "kv: integer, float, escaped string, array");
        size_t shard = 9;
        const moengine::TensorInfo* t = g.find("b.weight", &shard);
        check(t && shard == 0 && t->shape.size() == 2 && t->shape[1] == 2 && t->type == 0 &&
                  g.shard(0).tensor_data(*t)[0] == (uint8_t) 200 && g.shard(0).memory_data() != nullptr,
              "a tensor's bytes are served from the in-memory gguf section");
        check(g.in_bounds(*t, 0), "in_bounds");
    }

    std::printf("3. the expert layout text and the hc8 table\n");
    {
        std::vector<uint8_t> text;
        check(m.read("experts.layout", text, err), "read the layout section");
        // a header of the .basalt spelling with no rows is refused as incomplete, not for its header
        const bool ok = moengine::kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), 2, 2, err,
                                                                      2560, 640);
        check(!ok && err.find("missing or not contiguous") != std::string::npos,
              "\"# experts v5\" is read as a layout header: " + err);
        check(!moengine::kernels::cpu::expert_layout_load_text(std::string(), 2, 2, err, 2560, 640), "empty text is refused");
    }
    {
        std::map<std::string, Hc8Copy> back;
        const bool ok = hc8_read(m.range("hc8"), back, err) && back.count(hc8_copy.name) &&
                        back[hc8_copy.name].data == hc8_copy.data && back[hc8_copy.name].rows == 3 &&
                        back[hc8_copy.name].srow == 8;
        check(ok, "the hc8 section reads back byte for byte: " + err);
        hc8_set_table(back);
        check(hc8_find(hc8_copy.name, 3, 64) != nullptr && hc8_find(hc8_copy.name, 3, 32) == nullptr &&
                  hc8_find("x", 3, 64) == nullptr,
              "hc8_find matches name and shape");
    }

    std::printf("4. integer bounds, malformed GGUF view, range and hc8 overflow guards\n");
    {
        Json j;
        std::string jerr;
        const std::string jtxt =
            R"({"u64_max":18446744073709551615,"u64_over":18446744073709551616,)"
            R"("i64_min":-9223372036854775808,"i64_under":-9223372036854775809,"neg_zero":-0})";
        check(parse_json(jtxt.data(), jtxt.size(), j, jerr), "parse boundary integers: " + jerr);
        const Json* umax = j.get("u64_max");
        const Json* uover = j.get("u64_over");
        const Json* imin = j.get("i64_min");
        const Json* iunder = j.get("i64_under");
        const Json* nzero = j.get("neg_zero");
        check(umax && umax->type == Json::Type::Int && !umax->neg &&
                  umax->u64() == std::numeric_limits<uint64_t>::max(),
              "20-digit UINT64_MAX parses as exact Int");
        check(uover && uover->type == Json::Type::Float, "UINT64_MAX + 1 falls back to Float");
        check(imin && imin->type == Json::Type::Int && imin->neg &&
                  imin->i64() == std::numeric_limits<int64_t>::min(),
              "INT64_MIN parses as exact signed Int without UB");
        check(iunder && iunder->type == Json::Type::Float, "INT64_MIN - 1 falls back to Float");
        check(nzero && nzero->type == Json::Type::Int && !nzero->neg && nzero->u64() == 0,
              "-0 normalizes to non-negative zero");
    }
    {
        uint8_t buf[4] = {};
        std::string rerr;
        FileRange overflow_range("synthetic.bin", std::numeric_limits<uint64_t>::max() - 10, 0);
        check(!read_range_at(overflow_range, 20, buf, sizeof buf, rerr) && rerr.find("overflow") != std::string::npos,
              "read_range_at rejects uint64 offset overflow: " + rerr);
    }
    {
        const std::vector<std::string> bad_metas = {
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":-1,"shape":[4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":4294967296,"shape":[4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[-4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":-1}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":999999}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":0,"bytes":-8}}})",
        };
        for (size_t idx = 0; idx < bad_metas.size(); ++idx) {
            ModelFile::MemorySections bad_mem;
            bad_mem.emplace("meta", bytes_of(bad_metas[idx]));
            bad_mem.emplace("gguf", bytes_of(gg));
            ModelFile bm;
            std::string berr;
            const bool ok = bm.open_memory("bad_meta_" + std::to_string(idx), bad_mem, "", berr) &&
                            bm.load_meta(berr) && !moengine::safetensors::register_model_view(bm, berr);
            check(ok, "malformed tensor metadata #" + std::to_string(idx) + " refused: " + berr);
        }
    }
    {
        Hc8Header hh{};
        std::memcpy(hh.magic, "MOENGH8", 8);
        hh.version = 1;
        hh.n_entries = 1;
        Hc8Entry he{};
        std::memcpy(he.name, "blk.0.overflow", 14);
        he.rows = 0x80000000u;
        he.cols = 0x80000000u;   // rows*cols (2^62) + rows*srow*2 (3*2^62) wraps to 0 mod 2^64, while cols % 32 == 0
        he.srow = 0xC0000000u;
        he.offset = 256;
        he.bytes = 0;
        std::string bad_hc8(256, '\0');
        std::memcpy(bad_hc8.data(), &hh, sizeof hh);
        std::memcpy(bad_hc8.data() + sizeof hh, &he, sizeof he);
        ModelFile::MemorySections hm_mem;
        hm_mem.emplace("hc8", bytes_of(bad_hc8));
        ModelFile hm;
        std::string herr;
        std::map<std::string, Hc8Copy> out_hc8;
        const bool ok = hm.open_memory("bad_hc8", hm_mem, "{}", herr) && !hc8_read(hm.range("hc8"), out_hc8, herr);
        check(ok, "hc8_read rejects rows*cols uint64 overflow: " + herr);
    }
}

void test_basalt_pack(const fs::path& dir, const std::string& meta, const std::string& gg,
                      const std::string& hc8_bytes, const std::string& layout, const Hc8Copy& hc8_copy) {
    (void) hc8_copy;
    std::string err;
    const WrittenPack pack = write_pack(dir / "m.basalt", {{"meta", meta}, {"gguf", gg}, {"hc8", hc8_bytes},
                                                           {"experts", std::string(4, '\0')},
                                                           {"experts.layout", layout}});

    std::printf("5. the .basalt pack on disk\n");
#if defined(MOENGINE_PLUGIN_BASALT)
    ModelFile m;
    {
        const bool ok = m.open(pack.path, err);
        check(ok, "plugin-enabled build opens the .basalt pack: " + err);
    }
    check(m.file_bytes() == pack.file_bytes, "the pack's file size is preserved");
    check(m.find("gguf") != nullptr && m.find("nothing") == nullptr, "find");
    bool ranges_match = m.sections().size() == pack.sections.size();
    for (const auto& [name, off_bytes] : pack.sections) {
        const FileRange r = m.range(name);
        ranges_match = ranges_match && !r.empty() && !r.in_memory() && r.path == pack.path &&
                       r.offset == off_bytes.first && r.bytes == off_bytes.second &&
                       r.offset % kPackSectionAlign == 0;
    }
    check(ranges_match, "every section offset/size matches the pack's section table");
    std::vector<uint8_t> raw;
    {
        const bool ok = m.read("gguf", raw, err) && raw.size() == gg.size() && raw[5] == 5;
        check(ok, "read a section");
    }
    {
        const bool ok = m.load_meta(err);
        check(ok, "load_meta: " + err);
    }
    const Json* arch = m.meta().get("arch");
    check(arch != nullptr && arch->is_string() && arch->s == "testarch", "metadata came through the plugin");
    {
        const bool ok = moengine::safetensors::register_model_view(m, err);
        check(ok, "register_model_view: " + err);
        if (!ok) return;
    }
    {
        const moengine::GgufModel g(std::vector<std::string>{pack.path});
        const moengine::MetaValue* ec = g.meta().get("qwen4exp.expert_count");
        const moengine::MetaValue* nm = g.meta().get("name");
        size_t shard = 9;
        const moengine::TensorInfo* t = g.find("b.weight", &shard);
        check(ec && ec->u == 512 && nm && nm->s == "h\xc3\xa9" && t && shard == 0 &&
                  g.shard(0).data_start() + t->offset == m.range("gguf").offset + 4096 &&
                  g.shard(0).tensor_data(*t)[0] == (uint8_t) 200 && g.in_bounds(*t, 0),
              "a tensor is at the section offset + its own, and its bytes are in the mapping");
    }
    {
        std::map<std::string, Hc8Copy> back;
        const bool ok = hc8_read(m.range("hc8"), back, err) && back.count(hc8_copy.name) &&
                        back[hc8_copy.name].data == hc8_copy.data;
        check(ok, "the hc8 section reads back byte for byte: " + err);
    }
    {
        ModelFile bad;
        std::string e2;
        const WrittenPack trunc = write_pack(dir / "t.basalt", {{"meta", meta}}, true);
        bool ok = !bad.open(trunc.path, e2) && e2.find("truncated") != std::string::npos;
        check(ok, "a truncated file is refused: " + e2);
        std::ofstream(dir / "n.basalt") << std::string(70000, 'x');
        ok = !bad.open((dir / "n.basalt").string(), e2);
        check(ok, "a file without the magic is refused: " + e2);
        const WrittenPack v1 = write_pack(dir / "v1.basalt", {{"meta", meta}}, false, 1);
        ok = !bad.open(v1.path, e2) && e2.find("version 1") != std::string::npos;
        check(ok, "a version 1 file is refused: " + e2);
    }
#else
    ModelFile m;
    const bool opened = m.open(pack.path, err);
    check(!opened, "Core-only build rejects a valid .basalt pack");
    check(err.find("-DMOENGINE_PLUGINS=<name>") != std::string::npos, "the refusal names the plugin build flag: " + err);
    check(err.find("model container") != std::string::npos, "the refusal names the model container");
    check(err.find(".safetensors") != std::string::npos, "the refusal points at official .safetensors checkpoints");
    check(m.sections().empty() && m.find("gguf") == nullptr, "a refused pack installs no sections");
    {
        ModelFile bad;
        std::string e2;
        const WrittenPack trunc = write_pack(dir / "t.basalt", {{"meta", meta}}, true);
        bool ok = !bad.open(trunc.path, e2) && e2.find("-DMOENGINE_PLUGINS=<name>") != std::string::npos;
        check(ok, "a truncated pack is refused actionably too: " + e2);
        std::ofstream(dir / "n.basalt") << std::string(70000, 'x');
        ok = !bad.open((dir / "n.basalt").string(), e2) && e2.find("-DMOENGINE_PLUGINS=<name>") != std::string::npos;
        check(ok, "a file without the magic is refused actionably: " + e2);
        const WrittenPack v1 = write_pack(dir / "v1.basalt", {{"meta", meta}}, false, 1);
        ok = !bad.open(v1.path, e2) && e2.find("-DMOENGINE_PLUGINS=<name>") != std::string::npos;
        check(ok, "a version 1 pack is refused actionably: " + e2);
    }
#endif
}
}  // namespace

int main() {
    TempDir d;
    // the gguf section: two tensors at kTensorAlign
    std::string gg(2 * 4096, '\0');
    for (size_t i = 0; i < 100; ++i) gg[i] = (char) i;
    for (size_t i = 0; i < 40; ++i) gg[4096 + i] = (char) (200 + i);
    const std::string meta =
        R"({"format":"basalt","arch":"testarch",)"
        R"("gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.expert_count":512,)"
        R"("qwen4exp.rope.freq_base":10000000.0,"tok":["a","b","c"],"neg":-3,"name":"hé"},)"
        R"("tensors":{"a.weight":{"type":"F32","type_id":0,"shape":[25],"bytes":100,"offset":0},)"
        R"("b.weight":{"type":"F32","type_id":0,"shape":[5,2],"bytes":40,"offset":4096}}})";
    moengine::core::Hc8Copy c;
    c.name = "blk.0.hc_attn_down.weight";
    c.rows = 3; c.cols = 64; c.srow = 8;
    c.data.resize(3 * 64 + 3 * 8 * 2);
    for (size_t i = 0; i < c.data.size(); ++i) c.data[i] = (uint8_t) (i * 7);
    const std::string hc8_bytes = hc8_section(c);
    const std::string layout =
        "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 2, total 0)\n";

    test_generic_memory_container(meta, gg, hc8_bytes, layout, c);
    test_basalt_pack(d.path, meta, gg, hc8_bytes, layout, c);

    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
