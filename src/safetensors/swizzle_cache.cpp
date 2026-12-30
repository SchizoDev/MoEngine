// src/safetensors/swizzle_cache.cpp - opt-in read-only swizzle cache.  See the header.
#include "moengine/safetensors/swizzle_cache.hpp"

#include "moengine/platform/file.hpp"
#include "moengine/platform/system.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace moengine::safetensors {
namespace {

constexpr char kMagic[8] = {'M', 'O', 'E', 'N', 'G', 'S', 'W', 'Z'};
constexpr char kFooterMagic[4] = {'S', 'W', 'Z', 'E'};
constexpr uint32_t kKindRaw = 0;
constexpr uint32_t kKindSections = 1;
constexpr size_t kHeaderFixed = sizeof(kMagic) + sizeof(uint32_t) * 2;
constexpr size_t kFooterSize = sizeof(kFooterMagic) + sizeof(uint32_t) + sizeof(uint64_t) + sizeof(uint64_t);

std::atomic<uint64_t> g_tmp_seq{0};

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64_le(const uint8_t* p) {
    return static_cast<uint64_t>(read_u32_le(p)) | (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

uint64_t fnv1a_init() { return 14695981039346656037ull; }
void fnv1a_bytes(uint64_t& h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
}
void fnv1a_u32(uint64_t& h, uint32_t v) {
    uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                    static_cast<uint8_t>(v >> 24)};
    fnv1a_bytes(h, b, sizeof b);
}
void fnv1a_u64(uint64_t& h, uint64_t v) {
    uint8_t b[8] = {static_cast<uint8_t>(v),         static_cast<uint8_t>(v >> 8),
                    static_cast<uint8_t>(v >> 16),   static_cast<uint8_t>(v >> 24),
                    static_cast<uint8_t>(v >> 32),   static_cast<uint8_t>(v >> 40),
                    static_cast<uint8_t>(v >> 48),   static_cast<uint8_t>(v >> 56)};
    fnv1a_bytes(h, b, sizeof b);
}
void fnv1a_field(uint64_t& h, const std::string& s) {
    fnv1a_u64(h, static_cast<uint64_t>(s.size()));
    fnv1a_bytes(h, s.data(), s.size());
}

std::mutex& active_hash_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<int, uint64_t>& active_hashes() {
    static std::unordered_map<int, uint64_t> m;
    return m;
}

struct ActiveHashScope {
    int fd = -1;
    explicit ActiveHashScope(int f) : fd(f) {
        std::lock_guard<std::mutex> lock(active_hash_mu());
        active_hashes()[fd] = fnv1a_init();
    }
    uint64_t finish() {
        if (fd < 0) return fnv1a_init();
        uint64_t h = fnv1a_init();
        std::lock_guard<std::mutex> lock(active_hash_mu());
        auto it = active_hashes().find(fd);
        if (it != active_hashes().end()) {
            h = it->second;
            active_hashes().erase(it);
        }
        fd = -1;
        return h;
    }
    ~ActiveHashScope() {
        if (fd >= 0) {
            std::lock_guard<std::mutex> lock(active_hash_mu());
            active_hashes().erase(fd);
        }
    }
};

std::string hex_of(uint64_t v) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[(size_t) i] = kHex[v & 0xfu];
        v >>= 4;
    }
    return out;
}

bool valid_key_hex(const std::string& hex) {
    if (hex.empty() || hex.size() > 128) return false;
    for (const char c : hex) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        const bool upper = c >= 'A' && c <= 'F';
        if (!digit && !lower && !upper) return false;
    }
    return true;
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    if (dir.back() == '/' || dir.back() == '\\') return dir + name;
    return dir + "/" + name;
}

bool write_u32(SwizzleCacheWriter& w, uint32_t v) {
    const uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                          static_cast<uint8_t>(v >> 24)};
    return w.write(b, sizeof b);
}

bool write_u64(SwizzleCacheWriter& w, uint64_t v) {
    const uint8_t b[8] = {static_cast<uint8_t>(v),         static_cast<uint8_t>(v >> 8),
                          static_cast<uint8_t>(v >> 16),   static_cast<uint8_t>(v >> 24),
                          static_cast<uint8_t>(v >> 32),   static_cast<uint8_t>(v >> 40),
                          static_cast<uint8_t>(v >> 48),   static_cast<uint8_t>(v >> 56)};
    return w.write(b, sizeof b);
}

bool write_header(SwizzleCacheWriter& w, const SwizzleCacheKey& key) {
    return w.write(kMagic, sizeof kMagic) && write_u32(w, SwizzleCache::kFormatVersion) &&
           write_u32(w, static_cast<uint32_t>(key.hex.size())) && w.write(key.hex.data(), key.hex.size());
}

bool publish_impl(const std::string& dir, const SwizzleCacheKey& key, const std::vector<SwizzleCacheSection>* sections,
                  const SwizzleWriteFn* writer, std::string& err) {
    err.clear();
    if (dir.empty()) return true;   // disabled: no writes
    if (!valid_key_hex(key.hex)) {
        err = "swizzle cache: invalid cache key";
        return false;
    }
    if (sections == nullptr && writer == nullptr) {
        err = "swizzle cache: no payload";
        return false;
    }
    const std::string final_path = SwizzleCache::path_for(dir, key);
    if (final_path.empty()) {
        err = "swizzle cache: invalid cache path";
        return false;
    }
    if (!SwizzleCache::lookup(dir, key).empty()) return true;   // already published and valid

    if (!moengine::platform::make_dirs(dir)) {
        err = "swizzle cache: cannot create directory " + dir;
        return false;
    }
    const std::string tmp = final_path + ".tmp." + std::to_string((long long) moengine::platform::process_id()) +
                            "." + std::to_string((unsigned long long) g_tmp_seq.fetch_add(1, std::memory_order_relaxed));
    const int fd = moengine::platform::open_write_utf8(tmp);
    if (fd < 0) {
        err = "swizzle cache: cannot create " + tmp;
        return false;
    }

    bool ok = true;
    {
        SwizzleCacheWriter w(fd);
        ok = write_header(w, key);
        const uint64_t header_end = w.bytes_written();
        ActiveHashScope hash_scope(fd);
        if (ok && sections != nullptr) {
            if (sections->size() > (size_t) std::numeric_limits<uint32_t>::max()) {
                w.fail("swizzle cache: too many sections");
                ok = false;
            } else {
                ok = write_u32(w, static_cast<uint32_t>(sections->size()));
            }
            for (const SwizzleCacheSection& section : *sections) {
                if (!ok) break;
                if (section.bytes > 0 && section.data == nullptr) {
                    w.fail("swizzle cache: section '" + section.name + "' has no data");
                    ok = false;
                    break;
                }
                if (section.name.size() > (size_t) std::numeric_limits<uint32_t>::max()) {
                    w.fail("swizzle cache: section name is too long");
                    ok = false;
                    break;
                }
                ok = write_u32(w, static_cast<uint32_t>(section.name.size())) &&
                     w.write(section.name.data(), section.name.size()) && write_u64(w, section.bytes) &&
                     (section.bytes == 0 || w.write(section.data, section.bytes));
            }
        } else if (ok && writer != nullptr) {
            ok = (*writer)(w, err);
            if (ok && !w.ok()) {
                err = w.error().empty() ? "swizzle cache: payload write failed" : w.error();
                ok = false;
            }
        }
        const uint64_t payload_hash = hash_scope.finish();
        if (ok && !w.ok()) {
            if (err.empty()) err = w.error().empty() ? "swizzle cache: write failed" : w.error();
            ok = false;
        }
        if (ok && w.bytes_written() <= header_end) {
            err = "swizzle cache: empty cache file";
            ok = false;
        }
        if (ok) {
            const uint64_t payload_bytes = w.bytes_written() - header_end;
            const uint32_t kind = (sections != nullptr) ? kKindSections : kKindRaw;
            ok = w.write(kFooterMagic, sizeof kFooterMagic) && write_u32(w, kind) &&
                 write_u64(w, payload_bytes) && write_u64(w, payload_hash);
            if (!ok && err.empty()) err = w.error().empty() ? "swizzle cache: footer write failed" : w.error();
        }
        if (ok && !moengine::platform::sync_fd(fd)) {
            err = "swizzle cache: cannot flush " + tmp;
            ok = false;
        }
    }
    moengine::platform::close_fd(fd);
    if (ok) ok = moengine::platform::rename_replace(tmp, final_path);
    if (!ok) {
        moengine::platform::remove_file(tmp);
        if (err.empty()) err = "swizzle cache: cannot publish " + final_path;
        return false;
    }
    return true;
}

}  // namespace

SwizzleCacheWriter::SwizzleCacheWriter(int fd) : fd_(fd) {}

bool SwizzleCacheWriter::write(const void* data, uint64_t bytes) {
    if (!ok_) return false;
    if (bytes == 0) return true;
    if (fd_ < 0 || data == nullptr) {
        fail("swizzle cache: write with no descriptor or data");
        return false;
    }
    if (!moengine::platform::pwrite_all(fd_, data, bytes, written_)) {
        fail("swizzle cache: write failed");
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(active_hash_mu());
        auto it = active_hashes().find(fd_);
        if (it != active_hashes().end()) {
            fnv1a_bytes(it->second, data, static_cast<size_t>(bytes));
        }
    }
    written_ += bytes;
    return true;
}

void SwizzleCacheWriter::fail(const std::string& reason) {
    ok_ = false;
    error_ = reason;
}

bool make_swizzle_cache_key(const SwizzleCacheInputs& inputs, SwizzleCacheKey& out, std::string& err) {
    out = {};
    err.clear();
    std::vector<moengine::platform::DirFile> files;
    if (!moengine::platform::list_files(inputs.checkpoint_dir, files)) {
        err = "swizzle cache: cannot list checkpoint directory " + inputs.checkpoint_dir;
        return false;
    }
    std::sort(files.begin(), files.end(), [](const moengine::platform::DirFile& a, const moengine::platform::DirFile& b) {
        return a.name < b.name;
    });
    uint64_t h = fnv1a_init();
    fnv1a_field(h, "moengine-swizzle-key-v1");
    fnv1a_field(h, inputs.model_family);
    fnv1a_field(h, inputs.quant_format);
    fnv1a_u32(h, inputs.abi_version);
    fnv1a_u64(h, static_cast<uint64_t>(files.size()));
    for (const moengine::platform::DirFile& f : files) {
        fnv1a_field(h, f.name);
        fnv1a_u64(h, f.bytes);
        fnv1a_u64(h, static_cast<uint64_t>(f.mtime));
    }
    out.hex = hex_of(h);
    return true;
}

std::string SwizzleCache::path_for(const std::string& dir, const SwizzleCacheKey& key) {
    if (dir.empty() || !valid_key_hex(key.hex)) return {};
    return join_path(dir, key.hex + kSuffix);
}

std::string SwizzleCache::lookup(const std::string& dir, const SwizzleCacheKey& key) {
    if (dir.empty() || !valid_key_hex(key.hex)) return {};
    const std::string path = path_for(dir, key);
    if (path.empty()) return {};
    uint64_t size = 0;
    if (!moengine::platform::file_size(path, size)) return {};
    const uint64_t header_size = kHeaderFixed + (uint64_t) key.hex.size();
    if (size <= header_size + kFooterSize) return {};
    const int fd = moengine::platform::open_fd_utf8(path);
    if (fd < 0) return {};
    auto close_and_miss = [&]() -> std::string {
        moengine::platform::close_fd(fd);
        return {};
    };
    std::vector<uint8_t> hdr((size_t) header_size);
    if (!moengine::platform::pread_all(fd, hdr.data(), hdr.size(), 0)) return close_and_miss();
    if (hdr.size() < kHeaderFixed || std::equal(kMagic, kMagic + sizeof kMagic, reinterpret_cast<const char*>(hdr.data())) == false) {
        return close_and_miss();
    }
    const uint8_t* p = hdr.data() + sizeof kMagic;
    const uint32_t version = read_u32_le(p);
    const uint32_t key_len = read_u32_le(p + 4);
    if (version != kFormatVersion || key_len != key.hex.size()) return close_and_miss();
    if (std::equal(key.hex.begin(), key.hex.end(), reinterpret_cast<const char*>(hdr.data() + kHeaderFixed)) == false) {
        return close_and_miss();
    }
    uint8_t ftr[kFooterSize];
    if (!moengine::platform::pread_all(fd, ftr, sizeof ftr, size - kFooterSize)) return close_and_miss();
    if (!std::equal(kFooterMagic, kFooterMagic + sizeof kFooterMagic, reinterpret_cast<const char*>(ftr))) {
        return close_and_miss();
    }
    const uint32_t kind = read_u32_le(ftr + 4);
    const uint64_t payload_bytes = read_u64_le(ftr + 8);
    const uint64_t expected_hash = read_u64_le(ftr + 16);
    const uint64_t payload_end = size - kFooterSize;
    if (payload_bytes == 0 || payload_bytes != payload_end - header_size) return close_and_miss();
    {
        uint64_t actual_hash = fnv1a_init();
        std::vector<uint8_t> hbuf(64 * 1024);
        uint64_t rem = payload_bytes;
        uint64_t hoff = header_size;
        while (rem > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, hbuf.size()));
            if (!moengine::platform::pread_all(fd, hbuf.data(), chunk, hoff)) return close_and_miss();
            fnv1a_bytes(actual_hash, hbuf.data(), chunk);
            hoff += chunk;
            rem -= chunk;
        }
        if (actual_hash != expected_hash) return close_and_miss();
    }
    if (kind == kKindSections) {
        uint64_t off = header_size;
        if (payload_end - off < 4) return close_and_miss();
        uint8_t u32b[4];
        if (!moengine::platform::pread_all(fd, u32b, 4, off)) return close_and_miss();
        const uint32_t sec_count = read_u32_le(u32b);
        off += 4;
        for (uint32_t i = 0; i < sec_count; ++i) {
            if (payload_end - off < 4) return close_and_miss();
            if (!moengine::platform::pread_all(fd, u32b, 4, off)) return close_and_miss();
            const uint32_t name_len = read_u32_le(u32b);
            off += 4;
            if (name_len > payload_end - off) return close_and_miss();
            off += name_len;
            if (payload_end - off < 8) return close_and_miss();
            uint8_t u64b[8];
            if (!moengine::platform::pread_all(fd, u64b, 8, off)) return close_and_miss();
            const uint64_t sec_bytes = read_u64_le(u64b);
            off += 8;
            if (sec_bytes > payload_end - off) return close_and_miss();
            off += sec_bytes;
        }
        if (off != payload_end) return close_and_miss();
    } else if (kind != kKindRaw) {
        return close_and_miss();
    }
    moengine::platform::close_fd(fd);
    return path;
}

bool SwizzleCache::publish(const std::string& dir, const SwizzleCacheKey& key,
                           const std::vector<SwizzleCacheSection>& sections, std::string& err) {
    return publish_impl(dir, key, &sections, nullptr, err);
}

bool SwizzleCache::publish(const std::string& dir, const SwizzleCacheKey& key, const SwizzleWriteFn& writer,
                           std::string& err) {
    return publish_impl(dir, key, nullptr, &writer, err);
}

std::string SwizzleCache::lookup(const std::string& dir, const std::string& key_hex) {
    SwizzleCacheKey key;
    key.hex = key_hex;
    return lookup(dir, key);
}

bool SwizzleCache::publish(const std::string& dir, const std::string& key_hex,
                           const std::vector<SwizzleCacheSection>& sections, std::string& err) {
    SwizzleCacheKey key;
    key.hex = key_hex;
    return publish(dir, key, sections, err);
}

bool SwizzleCache::publish(const std::string& dir, const std::string& key_hex, const SwizzleWriteFn& writer,
                           std::string& err) {
    SwizzleCacheKey key;
    key.hex = key_hex;
    return publish(dir, key, writer, err);
}

}  // namespace moengine::safetensors
