// src/core/model_file.cpp - the byte ranges the loaders share, the memory-backed model container, a small JSON
// parser and the hc8 table. Host only.  File-backed model containers are opened through the format
// plugin registry; see src/plugins/model_file_plugin_bridge.cpp.  See the header.
#include "moengine/core/model_file.hpp"

#include "moengine/platform/file.hpp"
#include "moengine/platform/memory.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace moengine::core {

// ================================ byte ranges ================================

bool FileRange::exists() const {
    if (memory != nullptr) return bytes <= std::numeric_limits<uint64_t>::max() - offset;
    uint64_t sz = 0;
    if (path.empty() || !platform::file_size(path, sz)) return false;
    return offset <= sz && (bytes == 0 || bytes <= sz - offset);
}

uint64_t FileRange::size() const {
    if (memory != nullptr) return bytes;
    uint64_t sz = 0;
    if (path.empty() || !platform::file_size(path, sz) || offset > sz) return 0;
    return bytes != 0 ? bytes : sz - offset;
}

namespace {

// A large read without the file cache: block-aligned unbuffered reads into an aligned bounce buffer, copied out.
// False when the file system, the platform or the allocation refuses, and the caller takes the ordinary read.
bool pread_direct(const std::string& path, void* dst, uint64_t n, uint64_t off) {
    constexpr uint64_t kAlign = 4096, kChunk = 16ull << 20;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    if (n > kMaxU64 - off || off + n > kMaxU64 - (kAlign - 1)) return false;
    const int fd = platform::open_unbuffered(path);
    if (fd < 0) return false;
    void* bounce = moengine::platform::alloc_aligned((size_t) (std::min<uint64_t>(n, kChunk) + 2 * kAlign), kAlign);
    if (bounce == nullptr) { platform::close_fd(fd); return false; }
    bool ok = true;
    for (uint64_t done = 0; ok && done < n;) {
        const uint64_t pos = off + done, len = std::min<uint64_t>(kChunk, n - done);
        const uint64_t a0 = pos - pos % kAlign, a1 = (pos + len + kAlign - 1) / kAlign * kAlign;
        uint64_t got = 0;
        while (got < pos + len - a0) {
            const int64_t r = platform::pread(fd, (uint8_t*) bounce + got, (size_t) (a1 - a0 - got), a0 + got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            got += (uint64_t) r;
        }
        ok = got >= pos + len - a0;
        if (ok) std::memcpy((uint8_t*) dst + done, (uint8_t*) bounce + (pos - a0), (size_t) len);
        done += len;
    }
    moengine::platform::free_aligned(bounce);
    platform::close_fd(fd);
    return ok;
}

}  // namespace

bool read_range_at(const FileRange& r, uint64_t off, void* dst, uint64_t n, std::string& err) {
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    if (r.bytes != 0 && (off > r.bytes || n > r.bytes - off)) { err = "read past the end of a section of " + r.path; return false; }
    if (r.memory != nullptr) {
        if (n == 0) return true;
        if (dst == nullptr || off > kMaxU64 - r.offset || n > kMaxU64 - (r.offset + off)) {
            err = "read offset overflows in " + r.path;
            return false;
        }
        std::memcpy(dst, r.memory + r.offset + off, (size_t) n);
        return true;
    }
    if (off > kMaxU64 - r.offset || n > kMaxU64 - (r.offset + off)) { err = "read offset overflows in " + r.path; return false; }
    constexpr uint64_t kDirectMin = 256ull << 10;
    if (n >= kDirectMin && pread_direct(r.path, dst, n, r.offset + off)) return true;
    const int fd = platform::open_fd_utf8(r.path);
    if (fd < 0) { err = "cannot open " + r.path; return false; }
    const bool ok = platform::pread_all(fd, dst, n, r.offset + off);
    platform::close_fd(fd);
    if (!ok) err = "short read from " + r.path;
    return ok;
}

bool read_range(const FileRange& r, std::vector<uint8_t>& out, std::string& err) {
    if (r.memory != nullptr) {
        out.assign(r.memory + r.offset, r.memory + r.offset + r.bytes);
        return true;
    }
    uint64_t sz = 0;
    if (r.path.empty() || !platform::file_size(r.path, sz)) { err = "cannot open " + r.path; return false; }
    if (r.offset > sz || (r.bytes != 0 && r.bytes > sz - r.offset)) {
        err = r.path + ": the section runs past the end of the file";
        return false;
    }
    const uint64_t n = r.bytes != 0 ? r.bytes : sz - r.offset;
    out.resize((size_t) n);
    return n == 0 || read_range_at(r, 0, out.data(), n, err);
}

// ================================ JSON ================================

bool parse_json(const char* text, size_t n, Json& out, std::string& err) {
    return moengine::parse_json(std::string_view(text, n), out, err,
                                {.max_array_items = Json::kJsonArrayKeep,
                                 .max_depth = 64,
                                 .reject_control_chars = false,
                                 .strict_surrogates = false});
}

// ================================ the model file ================================

#ifdef MOENGINE_HAVE_PLUGIN_REGISTRY
bool open_model_file_via_plugins(const std::string& path, ModelFile& out, std::string& err);
#endif

bool ModelFile::open(const std::string& path, std::string& err) {
    path_ = path;
    sections_.clear();
    meta_ = Json{};
    meta_loaded_ = false;
    meta_text_.clear();
    file_bytes_ = 0;
#ifdef MOENGINE_HAVE_PLUGIN_REGISTRY
    return open_model_file_via_plugins(path, *this, err);
#else
    err = path +
          ": unrecognized model container: this build has no format plugin support; build with a format plugin "
          "enabled (-DMOENGINE_PLUGINS=<name>) or serve an official Hugging Face .safetensors checkpoint directory "
          "directly";
    return false;
#endif
}

bool ModelFile::set_file_sections(const std::string& path, uint64_t file_bytes, std::vector<Section> sections,
                                  std::string& err) {
    path_ = path;
    sections_.clear();
    meta_ = Json{};
    meta_loaded_ = false;
    meta_text_.clear();
    file_bytes_ = file_bytes;
    for (Section& s : sections) {
        if (s.name.empty()) {
            err = path + ": section table has an empty name";
            sections_.clear();
            return false;
        }
        if (s.bytes > file_bytes_ || s.offset > file_bytes_ - s.bytes) {
            err = path + ": section '" + s.name + "' lies outside the file";
            sections_.clear();
            return false;
        }
        if (find(s.name) != nullptr) {
            err = path + ": duplicate section '" + s.name + "'";
            sections_.clear();
            return false;
        }
        sections_.push_back(std::move(s));
    }
    return true;
}

bool ModelFile::open_memory(const std::string& name, MemorySections sections, std::string meta_json, std::string& err) {
    return open_memory(name, std::move(sections), FileSections{}, std::move(meta_json), err);
}

bool ModelFile::open_memory(const std::string& name, MemorySections sections, FileSections file_sections,
                            std::string meta_json, std::string& err) {
    path_ = name;
    sections_.clear();
    meta_ = Json{};
    meta_loaded_ = false;
    meta_text_ = std::move(meta_json);
    file_bytes_ = 0;
    for (const auto& [section_name, bytes] : sections) {
        if (bytes == nullptr) { err = name + ": section '" + section_name + "' has no bytes"; return false; }
        Section s;
        s.name = section_name;
        s.bytes = bytes->size();
        s.data = bytes;
        file_bytes_ += s.bytes;
        sections_.push_back(std::move(s));
    }
    for (const auto& [section_name, range] : file_sections) {
        if (range.empty() || !range.exists()) {
            err = name + ": file-backed section '" + section_name + "' cannot be read at " + range.path;
            return false;
        }
        Section s;
        s.name = section_name;
        s.bytes = range.size();
        s.file = range;
        if (s.file.bytes == 0) s.file.bytes = s.bytes;
        file_bytes_ += s.bytes;
        sections_.push_back(std::move(s));
    }
    return meta_text_.empty() ? true : load_meta(err);
}

const ModelFile::Section* ModelFile::find(const std::string& name) const {
    for (const Section& s : sections_)
        if (s.name == name) return &s;
    return nullptr;
}

FileRange ModelFile::range(const std::string& name) const {
    const Section* s = find(name);
    // an empty section reads as absent (a zero size would mean "to the end of the file")
    if (s == nullptr || s->bytes == 0) return {};
    if (s->data != nullptr) return FileRange::of_memory(path_, s->data->data(), s->bytes);
    if (!s->file.empty()) return s->file;
    return FileRange(path_, s->offset, s->bytes);
}

bool ModelFile::read(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
    const Section* s = find(name);
    if (s == nullptr) { err = path_ + " has no '" + name + "' section"; return false; }
    if (s->data != nullptr) { out = *s->data; return true; }
    out.resize((size_t) s->bytes);
    if (s->bytes == 0) return true;
    if (!s->file.empty()) return read_range_at(s->file, 0, out.data(), s->bytes, err);
    return read_range_at(FileRange(path_, s->offset, s->bytes), 0, out.data(), s->bytes, err);
}

bool ModelFile::load_meta(std::string& err) {
    if (meta_loaded_) return true;
    std::vector<uint8_t> raw;
    if (!meta_text_.empty()) raw.assign(meta_text_.begin(), meta_text_.end());
    else if (!read("meta", raw, err)) return false;
    if (!parse_json((const char*) raw.data(), raw.size(), meta_, err)) { err = path_ + ": meta: " + err; return false; }
    if (!meta_.is_object()) { err = path_ + ": meta is not a JSON object"; return false; }
    meta_loaded_ = true;
    return true;
}

// ================================ the sources ================================

void model_sources(const ModelFile& m, ModelSources& s) {
    s.dense = m.range("dense");
    s.dense_index = m.range("dense.index");
    s.experts = m.range("experts");
    s.experts_layout = m.range("experts.layout");
    s.hc8 = m.range("hc8");
    s.mtp_dense = m.range("mtp/dense");
    s.mtp_dense_index = m.range("mtp/dense.index");
    s.mtp_experts = m.range("mtp/experts");
    s.mtp_draft_vocab = m.range("mtp/draft_vocab");
    s.dflash2 = m.range("dflash2");
    s.vision = m.range("vision/mmproj");
    s.model_path = m.path();
}

// ================================ the hc8 table ================================

namespace {
std::map<std::string, Hc8Copy>& hc8_table() {
    static std::map<std::string, Hc8Copy> t;
    return t;
}
}  // namespace

void hc8_set_table(std::map<std::string, Hc8Copy> table) { hc8_table() = std::move(table); }

const Hc8Copy* hc8_find(const std::string& name, int rows, int cols) {
    const auto it = hc8_table().find(name);
    if (it == hc8_table().end() || (int) it->second.rows != rows || (int) it->second.cols != cols) return nullptr;
    return &it->second;
}

bool hc8_table_present() { return !hc8_table().empty(); }

bool hc8_read(const FileRange& r, std::map<std::string, Hc8Copy>& out, std::string& err) {
    out.clear();
    if (r.empty()) return true;   // no hc8 section: resident BF16 hyper-connection weights
    Hc8Header h{};
    if (!read_range_at(r, 0, &h, sizeof h, err)) return false;
    bool magic_ok = std::memcmp(h.magic, "MOENGH8", 8) == 0;
#if defined(MOENGINE_PLUGIN_BASALT)
    magic_ok = magic_ok || std::memcmp(h.magic, "BASALTH8", 8) == 0;
#endif
    if (!magic_ok || h.version != 1) { err = "hc8: bad magic or version in " + r.path; return false; }
    const uint64_t total = r.size();
    if (h.n_entries > 4096) { err = "hc8: implausible entry count"; return false; }
    std::vector<Hc8Entry> entries(h.n_entries);
    if (h.n_entries && !read_range_at(r, sizeof h, entries.data(), entries.size() * sizeof(Hc8Entry), err)) return false;
    for (const Hc8Entry& e : entries) {
        Hc8Copy c;
        c.name.assign(e.name, strnlen(e.name, sizeof e.name));
        c.rows = e.rows;
        c.cols = e.cols;
        c.srow = e.srow;
        const auto mul_u64 = [](uint64_t a, uint64_t b, uint64_t& prod) {
            if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
            prod = a * b;
            return true;
        };
        uint64_t q_bytes = 0, s_elems = 0, s_bytes = 0;
        const bool ok_size = mul_u64(e.rows, e.cols, q_bytes) && mul_u64(e.rows, e.srow, s_elems) &&
                             mul_u64(s_elems, 2, s_bytes) &&
                             q_bytes <= std::numeric_limits<uint64_t>::max() - s_bytes;
        const uint64_t want = ok_size ? q_bytes + s_bytes : 0;
        if (!ok_size || e.bytes != want || e.offset > total || want > total - e.offset || e.cols % 32 != 0 ||
            e.srow < e.cols / 32) {
            err = "hc8: entry " + c.name + " is malformed";
            return false;
        }
        c.data.resize((size_t) want);
        if (!read_range_at(r, e.offset, c.data.data(), want, err)) return false;
        out[c.name] = std::move(c);
    }
    return true;
}

}  // namespace moengine::core
