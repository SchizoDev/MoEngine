// tests/safetensors/test_safetensors_probe.cpp - what a checkpoint directory says about itself: whether it is one, the
// model type its config.json names (a text tower's when the config nests it), whether it carries a vision tower, and
// where its side shards are (a draft layer beside the main checkpoint, or a drafter in its own directory).
#include "moengine/safetensors/checkpoint_probe.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace moengine::safetensors;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

void write_text(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

/// One `.safetensors` file holding a single BF16 tensor of `rows` rows of `cols` values (zeros).
void write_shard(const fs::path& path, const std::string& name, int64_t rows, int64_t cols) {
    const uint64_t bytes = (uint64_t) rows * (uint64_t) cols * 2;
    const std::string hdr = "{\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(rows) + "," +
                            std::to_string(cols) + "],\"data_offsets\":[0," + std::to_string(bytes) + "]}}";
    std::ofstream out(path, std::ios::binary);
    const uint64_t hlen = hdr.size();
    for (int i = 0; i < 8; ++i) out.put((char) ((hlen >> (8 * i)) & 0xFF));
    out.write(hdr.data(), (std::streamsize) hdr.size());
    const std::vector<uint8_t> zeros((size_t) bytes, 0);
    out.write((const char*) zeros.data(), (std::streamsize) zeros.size());
}

void test_is_checkpoint(const fs::path& root) {
    // a config.json beside a single model.safetensors
    const fs::path single = root / "single";
    fs::create_directories(single);
    write_text(single / "config.json", R"({"model_type": "gemma4_text"})");
    write_shard(single / "model.safetensors", "a", 2, 4);
    CHECK(is_safetensors_checkpoint(single.string()));

    // an index over several shards, a loose shard, and a directory of nothing but a config
    const fs::path sharded = root / "sharded";
    fs::create_directories(sharded);
    write_text(sharded / "config.json", "{}");
    write_text(sharded / "model.safetensors.index.json", R"({"weight_map": {"a": "x.safetensors"}})");
    CHECK(is_safetensors_checkpoint(sharded.string()));

    const fs::path loose = root / "loose";
    fs::create_directories(loose);
    write_text(loose / "config.json", "{}");
    write_shard(loose / "custom-00001-of-00002.safetensors", "a", 1, 1);
    CHECK(is_safetensors_checkpoint(loose.string()));

    const fs::path bare = root / "bare";
    fs::create_directories(bare);
    write_text(bare / "config.json", "{}");
    CHECK(!is_safetensors_checkpoint(bare.string()));       // no weights at all
    CHECK(!is_safetensors_checkpoint((root / "missing").string()));
    const fs::path pack = root / "model.pack";
    write_text(pack, "not a directory");
    CHECK(!is_safetensors_checkpoint(pack.string()));       // a file is never a checkpoint directory
}

void test_model_type(const fs::path& root) {
    const fs::path dir = root / "types";
    fs::create_directories(dir);
    std::string type, err;

    write_text(dir / "config.json", R"({"model_type": "qwen4_moe_text"})");
    CHECK(read_hf_model_type(dir.string(), type, err));
    CHECK(type == "qwen4_moe_text");

    // a multimodal config keeps the text tower's model type beside the vision tower's
    write_text(dir / "config.json", R"({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"},
        "vision_config": {"model_type": "gemma4_vision", "depth": 27}})");
    CHECK(read_hf_model_type(dir.string(), type, err));
    CHECK(type == "gemma4_text");
    bool vision = false;
    CHECK(hf_config_has_vision(dir.string(), vision, err));
    CHECK(vision);

    // a text_config without a model type falls back to the top-level one
    write_text(dir / "config.json", R"({"model_type": "gemma4_unified", "text_config": {"hidden_size": 8}})");
    CHECK(read_hf_model_type(dir.string(), type, err));
    CHECK(type == "gemma4_unified");
    CHECK(hf_config_has_vision(dir.string(), vision, err));
    CHECK(!vision);

    // nothing to read
    write_text(dir / "config.json", R"({"architectures": ["Unknown"]})");
    CHECK(!read_hf_model_type(dir.string(), type, err));
    CHECK(err.find("no model_type") != std::string::npos);
    CHECK(!read_hf_model_type((root / "absent").string(), type, err));
    CHECK(!err.empty());
}

void test_side_shards(const fs::path& root) {
    const fs::path dir = root / "side";
    fs::create_directories(dir);
    write_text(dir / "config.json", R"({"model_type": "qwen4_moe_text"})");
    write_shard(dir / "model-00001-of-00002.safetensors", "model.layers.0.weight", 2, 2);
    write_shard(dir / "mtp-00001-of-00002.safetensors", "mtp.layers.0.a", 2, 2);
    write_shard(dir / "mtp-00002-of-00002.safetensors", "mtp.layers.0.b", 2, 2);
    write_text(dir / "notes.txt", "not a shard");

    const std::vector<std::string> mtp = side_shard_paths(dir.string(), "mtp");
    CHECK(mtp.size() == 2);
    CHECK(fs::path(mtp[0]).filename() == "mtp-00001-of-00002.safetensors");   // sorted
    CHECK(side_shard_paths(dir.string(), "").size() == 3);

    ShardIndex side;
    std::string err;
    CHECK(open_side_index(dir.string(), "mtp", side, err));
    CHECK(side.shards.size() == 2 && side.tensor_count() == 2);
    CHECK(side.contains("mtp.layers.0.a") && side.contains("mtp.layers.0.b"));
    CHECK(!side.contains("model.layers.0.weight"));      // the main checkpoint is a different index
    CHECK(side.checkpoint_dir == dir.string());

    // an empty prefix opens every shard of the directory: a drafter kept in its own folder
    const fs::path drafter = root / "drafter";
    fs::create_directories(drafter);
    write_shard(drafter / "model.safetensors", "mtp.layers.0.a", 1, 4);
    ShardIndex own;
    CHECK(open_side_index(drafter.string(), "", own, err));
    CHECK(own.tensor_count() == 1 && own.contains("mtp.layers.0.a"));

    ShardIndex none;
    CHECK(!open_side_index(dir.string(), "assistant", none, err));
    CHECK(err.find("no ") != std::string::npos);
    CHECK(!open_side_index((root / "absent").string(), "", none, err));
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "moengine_safetensors_probe_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    test_is_checkpoint(root);
    test_model_type(root);
    test_side_shards(root);
    fs::remove_all(root, ec);
    if (g_fail == 0) std::printf("safetensors probe: OK\n");
    return g_fail == 0 ? 0 : 1;
}
