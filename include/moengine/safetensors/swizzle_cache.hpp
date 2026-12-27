// moengine/safetensors/swizzle_cache.hpp - opt-in read-only NVMe cache of pre-swizzled model weight slabs.
//
// The cache is keyed by the checkpoint directory's file list (name, size, mtime), the model family, the quant format
// and the format-plugin ABI version.  It is completely disabled when the cache directory is empty: lookups miss and
// publication performs no disk writes.  It never stores conversations or KV cache state.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace moengine::safetensors {

/// Deterministic content key for one swizzled model layout.
struct SwizzleCacheKey {
    std::string hex;   ///< lowercase hexadecimal digest
    bool empty() const { return hex.empty(); }
    bool operator==(const SwizzleCacheKey& other) const { return hex == other.hex; }
    bool operator!=(const SwizzleCacheKey& other) const { return hex != other.hex; }
};

/// Inputs hashed into a SwizzleCacheKey.
struct SwizzleCacheInputs {
    std::string checkpoint_dir;
    std::string model_family;
    std::string quant_format;
    uint32_t abi_version = 1;
};

/// Computes a deterministic hex key from the checkpoint directory's regular files plus the model/format/ABI fields.
bool make_swizzle_cache_key(const SwizzleCacheInputs& inputs, SwizzleCacheKey& out, std::string& err);

/// One named slab payload in a swizzle cache file.
struct SwizzleCacheSection {
    std::string name;
    const void* data = nullptr;
    uint64_t bytes = 0;
};

/// Sequential writer handed to SwizzleCache::publish's streaming overload.
class SwizzleCacheWriter {
public:
    explicit SwizzleCacheWriter(int fd);
    bool write(const void* data, uint64_t bytes);
    uint64_t bytes_written() const { return written_; }
    bool ok() const { return ok_; }
    const std::string& error() const { return error_; }
    void fail(const std::string& reason);

private:
    int fd_ = -1;
    uint64_t written_ = 0;
    bool ok_ = true;
    std::string error_;
};

using SwizzleWriteFn = std::function<bool(SwizzleCacheWriter&, std::string&)>;

class SwizzleCache {
public:
    static constexpr const char* kSuffix = ".swizzle";
    static constexpr uint32_t kFormatVersion = 1;

    explicit SwizzleCache(std::string dir = {}) : dir_(std::move(dir)) {}
    bool enabled() const { return !dir_.empty(); }
    const std::string& dir() const { return dir_; }

    /// Path of `key`'s cache file inside `dir` (not checked for existence); empty for an invalid key or empty dir.
    static std::string path_for(const std::string& dir, const SwizzleCacheKey& key);
    /// Path of an existing, valid ready cache file for `key`, or empty on a miss or when the cache is disabled.
    static std::string lookup(const std::string& dir, const SwizzleCacheKey& key);
    static std::string lookup(const std::string& dir, const std::string& key_hex);
    /// Writes `key` once to a temporary file in `dir` and atomically renames it into place.  A disabled cache
    /// (empty `dir`) is a no-op that returns true without touching the disk.
    static bool publish(const std::string& dir, const SwizzleCacheKey& key,
                        const std::vector<SwizzleCacheSection>& sections, std::string& err);
    static bool publish(const std::string& dir, const SwizzleCacheKey& key,
                        const SwizzleWriteFn& writer, std::string& err);
    static bool publish(const std::string& dir, const std::string& key_hex,
                        const std::vector<SwizzleCacheSection>& sections, std::string& err);
    static bool publish(const std::string& dir, const std::string& key_hex,
                        const SwizzleWriteFn& writer, std::string& err);

    std::string lookup(const SwizzleCacheKey& key) const { return lookup(dir_, key); }
    bool publish(const SwizzleCacheKey& key, const std::vector<SwizzleCacheSection>& sections,
                 std::string& err) const {
        return publish(dir_, key, sections, err);
    }
    bool publish(const SwizzleCacheKey& key, const SwizzleWriteFn& writer, std::string& err) const {
        return publish(dir_, key, writer, err);
    }

private:
    std::string dir_;
};

}  // namespace moengine::safetensors
