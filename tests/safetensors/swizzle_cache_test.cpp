// tests/safetensors/swizzle_cache_test.cpp - deterministic keys, publish/lookup round-trip, invalidation and no-op when
// the cache directory is empty (CPU only).
#include "moengine/safetensors/swizzle_cache.hpp"

#include "moengine/platform/file.hpp"
#include "moengine/platform/system.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

using namespace moengine::safetensors;
namespace fs = std::filesystem;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

void write_file(const std::string& path, const std::string& data) {
    const int fd = moengine::platform::open_write_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return;
    CHECK(data.empty() || moengine::platform::pwrite_all(fd, data.data(), data.size(), 0));
    CHECK(moengine::platform::sync_fd(fd));
    moengine::platform::close_fd(fd);
}

std::vector<std::string> list_names(const std::string& dir) {
    std::vector<moengine::platform::DirFile> files;
    std::vector<std::string> names;
    if (!moengine::platform::list_files(dir, files)) return names;
    for (const auto& f : files) names.push_back(f.name);
    return names;
}

bool has_tmp_file(const std::string& dir) {
    for (const std::string& name : list_names(dir))
        if (name.find(".tmp") != std::string::npos) return true;
    return false;
}

void test_keys(const std::string& ckpt) {
    SwizzleCacheInputs inputs;
    inputs.checkpoint_dir = ckpt;
    inputs.model_family = "qwen4exp";
    inputs.quant_format = "nvfp4";
    inputs.abi_version = 1;

    SwizzleCacheKey k1, k2;
    std::string err;
    CHECK(make_swizzle_cache_key(inputs, k1, err));
    CHECK(k1.hex.size() == 16);
    CHECK(make_swizzle_cache_key(inputs, k2, err));
    CHECK(k1 == k2 && !(k1 != k2));
    CHECK(!k1.empty());

    SwizzleCacheInputs changed = inputs;
    changed.model_family = "gemma4";
    CHECK(make_swizzle_cache_key(changed, k2, err) && k1 != k2);
    changed = inputs;
    changed.quant_format = "mxfp8";
    CHECK(make_swizzle_cache_key(changed, k2, err) && k1 != k2);
    changed = inputs;
    changed.abi_version = 2;
    CHECK(make_swizzle_cache_key(changed, k2, err) && k1 != k2);

    // Adding a checkpoint file changes the file list.
    write_file(ckpt + "/extra.json", "{}");
    CHECK(make_swizzle_cache_key(inputs, k2, err) && k1 != k2);
    // Changing a file's size changes the key.
    write_file(ckpt + "/extra.json", "{\"longer\":true}");
    SwizzleCacheKey k3;
    CHECK(make_swizzle_cache_key(inputs, k3, err) && k2 != k3);
    // Changing a file's mtime changes the key.
    std::error_code ec;
    const fs::path config = fs::path(ckpt) / "config.json";
    const auto old_time = fs::last_write_time(config, ec);
    CHECK(!ec);
    fs::last_write_time(config, old_time + std::chrono::seconds(60), ec);
    CHECK(!ec);
    SwizzleCacheKey k4;
    CHECK(make_swizzle_cache_key(inputs, k4, err) && k3 != k4);

    changed = inputs;
    changed.checkpoint_dir = ckpt + "/missing";
    CHECK(!make_swizzle_cache_key(changed, k2, err));
    CHECK(!err.empty());
}

void test_publish_lookup(const std::string& ckpt, const std::string& cache_dir) {
    SwizzleCacheInputs inputs;
    inputs.checkpoint_dir = ckpt;
    inputs.model_family = "qwen4exp";
    inputs.quant_format = "nvfp4";
    inputs.abi_version = 1;

    SwizzleCacheKey key;
    std::string err;
    CHECK(make_swizzle_cache_key(inputs, key, err));

    CHECK(SwizzleCache::lookup(cache_dir, key).empty());

    const std::vector<uint8_t> dense = {1, 2, 3, 4, 5, 6};
    const std::vector<uint8_t> experts = {7, 8, 9, 10};
    const std::vector<SwizzleCacheSection> sections = {
        {"dense", dense.data(), dense.size()},
        {"experts", experts.data(), experts.size()},
    };
    CHECK(SwizzleCache::publish(cache_dir, key, sections, err));
    CHECK(err.empty());
    const std::string hit = SwizzleCache::lookup(cache_dir, key);
    CHECK(!hit.empty());
    CHECK(hit.find(key.hex) != std::string::npos);
    CHECK(hit.size() >= std::string(".swizzle").size() &&
          hit.compare(hit.size() - std::string(".swizzle").size(), std::string(".swizzle").size(), ".swizzle") == 0);
    uint64_t size = 0;
    CHECK(moengine::platform::file_size(hit, size) && size > 0);
    const std::vector<std::string> names = list_names(cache_dir);
    CHECK(names.size() == 1 && !has_tmp_file(cache_dir));
    CHECK(SwizzleCache::publish(cache_dir, key, sections, err));   // idempotent once valid

    // Streaming writer overload for a second key.
    SwizzleCacheInputs other = inputs;
    other.quant_format = "fp8";
    SwizzleCacheKey key2;
    CHECK(make_swizzle_cache_key(other, key2, err));
    const std::string payload = "pre-swizzled-dense-and-expert-slabs";
    bool writer_called = false;
    CHECK(SwizzleCache::publish(cache_dir, key2, [&](SwizzleCacheWriter& w, std::string&) {
        writer_called = true;
        return w.write(payload.data(), payload.size()) && w.write(payload.data(), 8);
    }, err));
    CHECK(writer_called);
    const std::string hit2 = SwizzleCache::lookup(cache_dir, key2);
    CHECK(!hit2.empty() && !has_tmp_file(cache_dir));

    // A writer failure leaves no ready file and no temporary file behind.
    SwizzleCacheInputs failed = inputs;
    failed.quant_format = "bad";
    SwizzleCacheKey key3;
    CHECK(make_swizzle_cache_key(failed, key3, err));
    err.clear();
    CHECK(!SwizzleCache::publish(cache_dir, key3, [](SwizzleCacheWriter& w, std::string& e) {
        w.write("partial", 7);
        e = "simulated writer failure";
        return false;
    }, err));
    CHECK(err == "simulated writer failure");
    CHECK(SwizzleCache::lookup(cache_dir, key3).empty());
    CHECK(!has_tmp_file(cache_dir));

    // Corrupting or truncating a published file invalidates the hit and a fresh publish repairs it (#303).
    write_file(hit, "bad");
    CHECK(SwizzleCache::lookup(cache_dir, key).empty());
    CHECK(SwizzleCache::publish(cache_dir, key, sections, err));
    CHECK(!SwizzleCache::lookup(cache_dir, key).empty());

    // Truncate right after fixed header + key + 1 byte: must be rejected as a miss (#303).
    {
        const size_t header_plus_1 = 8 + 8 + key.hex.size() + 1;
        fs::resize_file(hit, header_plus_1);
        CHECK(SwizzleCache::lookup(cache_dir, key).empty());
        CHECK(SwizzleCache::publish(cache_dir, key, sections, err));
        CHECK(!SwizzleCache::lookup(cache_dir, key).empty());
    }
}

void test_disabled_noop() {
    SwizzleCache disabled;
    CHECK(!disabled.enabled());
    SwizzleCacheKey key;
    key.hex = "0123456789abcdef";
    std::string err;
    CHECK(disabled.lookup(key).empty());
    CHECK(SwizzleCache::lookup("", key).empty());
    bool called = false;
    CHECK(disabled.publish(key, [&](SwizzleCacheWriter&, std::string&) {
        called = true;
        return true;
    }, err));
    CHECK(!called);   // disabled: the writer is never invoked and nothing is written
    CHECK(err.empty());
    CHECK(SwizzleCache::path_for("", key).empty());

    SwizzleCacheKey bad;
    bad.hex = "../escape";
    CHECK(SwizzleCache::path_for("/tmp/moengine-swizzle", bad).empty());
}

}  // namespace

int main() {
    const std::string root = moengine::platform::temp_dir() + "/moengine-swizzle-test-" +
                             std::to_string((long long) moengine::platform::process_id());
    std::error_code ec;
    fs::remove_all(root, ec);
    const std::string ckpt = root + "/ckpt";
    CHECK(moengine::platform::make_dirs(ckpt));
    write_file(ckpt + "/config.json", "{\"model_type\":\"qwen4exp\"}");
    write_file(ckpt + "/model.safetensors", std::string(4096, 'x'));

    test_keys(ckpt);
    // The validation chain left the checkpoint with config.json, model.safetensors and extra.json (changed mtime).
    test_publish_lookup(ckpt, root + "/cache");
    test_disabled_noop();

    fs::remove_all(root, ec);
    if (g_fail != 0) {
        std::printf("swizzle_cache_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("swizzle_cache_test: ok\n");
    return 0;
}
