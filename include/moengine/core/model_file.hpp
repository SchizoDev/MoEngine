#pragma once
// The byte ranges the loaders read, a generic model-section container (`open_memory` / plugin-opened file
// containers), the JSON parser and the hc8 table.
//
// Every loader takes a FileRange: a path, an offset and a size; `--model` gives the sections of one container.
// A file-backed model container's section table and header belong to the opt-in format plugin (plugins/basalt/);
// Core reaches it only through `open()` and the format plugin registry, so a Core-only build carries no
// container disk reader. Hugging Face `.safetensors` checkpoints are built straight into host memory and served by
// `open_memory()` with the pack's section names, so every loader takes the same path either way.
//
// The `gguf` section is exposed as a model view by moengine/safetensors/virtual_pack.hpp (and the optional
// gguf plugin's moengine/artifact/model_file_gguf_view.hpp wrapper).
//
// The `hc8` section is a table of the 8-bit hyper-connection copies, little-endian:
//   Hc8Header                 magic "MOENGH8", version, n_entries
//   n_entries x Hc8Entry      name (NUL-padded), rows, cols, srow, offset (from the start of the section), bytes
//   data                      at each entry's offset (a multiple of 256): rows x cols int8 codes, then
//                             rows x srow f16 scales (a row's cols / 32 scales first, the rest zero), `bytes` in all
// The names are the weight table's tensor names (e.g. blk.0.hc_attn_down.weight); the draft layer's matrices are
// prefixed "mtp." and use the drafter's own tensor names.  The loader derives them from the checkpoint's bf16
// matrices, bit for bit as the kernels' quantizer (hc8_adopt) does.
#include "moengine/json.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace moengine::core {

/// A byte range of a file, or of host memory.  `bytes == 0` means to the end of the file.
///
/// The memory form is what a checkpoint read straight out of Hugging Face shards becomes: the sections of a pack that
/// exist only in RAM, named like the pack's so every reader takes the same path it takes for a model pack.
struct FileRange {
    std::string path;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    /// Set when the range is host memory: `bytes` bytes at `memory + offset`.  The owner keeps them alive for the run.
    const uint8_t* memory = nullptr;

    FileRange() = default;
    explicit FileRange(std::string p, uint64_t off = 0, uint64_t n = 0) : path(std::move(p)), offset(off), bytes(n) {}
    /// A memory range: `n` bytes at `base`, named `p` (a checkpoint's path, for messages), `off` bytes in.
    static FileRange of_memory(std::string p, const uint8_t* base, uint64_t n, uint64_t off = 0) {
        FileRange r(std::move(p), off, n);
        r.memory = base;
        return r;
    }

    bool empty() const { return path.empty() && memory == nullptr; }
    bool in_memory() const { return memory != nullptr; }
    /// Whether the file exists (or the memory range is set) and, for a bounded range, holds the range.
    bool exists() const;
    /// The range's size (the file's size past `offset` when unbounded); 0 when the file cannot be read.
    uint64_t size() const;
    /// Whether this is a whole file rather than a section.
    bool whole() const { return offset == 0 && bytes == 0; }
};

/// The range's bytes.  False with `err` when it cannot be read in full.
bool read_range(const FileRange& r, std::vector<uint8_t>& out, std::string& err);
/// Reads `n` bytes at `off` inside the range into `dst` (bounds-checked against a bounded range).
bool read_range_at(const FileRange& r, uint64_t off, void* dst, uint64_t n, std::string& err);

/// Alias to the unified `moengine::Json` type (for metadata arrays, `core::parse_json` keeps up to `kJsonArrayKeep`
/// items while preserving the true length in `count`).
using Json = moengine::Json;

/// Parses `text`.  False with `err` (and the position) on a syntax error.
bool parse_json(const char* text, size_t n, Json& out, std::string& err);

class ModelFile {
public:
    struct Section {
        std::string name;
        uint64_t offset = 0;
        uint64_t bytes = 0;
        /// A section held in host memory rather than at `offset` of the file (see `open_memory`); null otherwise.
        std::shared_ptr<const std::vector<uint8_t>> data;
        /// A section held in an external file (a zero-copy `FileRange`, read on demand); empty otherwise.
        FileRange file;
    };

    /// Opens a file-backed model container through the format plugin registry (when the build enables a container
    /// format plugin). Core-only builds refuse with an actionable message.
    bool open(const std::string& path, std::string& err);

    /// Installs a file-backed section table parsed by a container format plugin (used by `open`).
    bool set_file_sections(const std::string& path, uint64_t file_bytes, std::vector<Section> sections,
                           std::string& err);

    /// A model whose sections and metadata were built in memory instead of written to a container file: the sections are named
    /// like a pack's and served by `range()` from their own buffers, so every loader reads them unchanged.
    using MemorySections = std::map<std::string, std::shared_ptr<const std::vector<uint8_t>>>;
    /// Sections that live in an external file (a direct checkpoint's DFlash 2 `model.safetensors`, for example): their
    /// ranges are served in place, never copied into host memory.
    using FileSections = std::map<std::string, FileRange>;
    bool open_memory(const std::string& name, MemorySections sections, std::string meta_json, std::string& err);
    bool open_memory(const std::string& name, MemorySections sections, FileSections file_sections,
                     std::string meta_json, std::string& err);
    const std::string& path() const { return path_; }
    uint64_t file_bytes() const { return file_bytes_; }
    const std::vector<Section>& sections() const { return sections_; }
    const Section* find(const std::string& name) const;
    /// The section as a range of the file; an empty range when there is no such section.
    FileRange range(const std::string& name) const;
    bool read(const std::string& name, std::vector<uint8_t>& out, std::string& err) const;

    /// Parses the `meta` section (once).
    bool load_meta(std::string& err);
    const Json& meta() const { return meta_; }

private:
    std::string path_;
    std::string meta_text_;    ///< a memory file's meta section (parsed by load_meta)
    uint64_t file_bytes_ = 0;
    std::vector<Section> sections_;
    Json meta_;
    bool meta_loaded_ = false;
};

/// Where each loader reads from: the sections of the model container.
struct ModelSources {
    FileRange dense, dense_index, experts, experts_layout, hc8;
    FileRange mtp_dense, mtp_dense_index, mtp_experts, mtp_draft_vocab;
    FileRange dflash2;   ///< a block drafter's safetensors, stored whole (meta.dflash2 maps it)
    /// The vision projector GGUF (`vision/mmproj`), opened in place by the image encoders.
    FileRange vision;
    /// The file that serves the source GGUF tensors and metadata when they come from a file-backed pack, else empty.
    std::string model_path;
};

/// The ranges of a model container's sections (those that exist).
void model_sources(const ModelFile& m, ModelSources& s);

// ---- the hc8 table
struct Hc8Header {
    char magic[8];             ///< "MOENGH8"
    uint32_t version;          ///< 1
    uint32_t n_entries;
};
static_assert(sizeof(Hc8Header) == 16);

struct Hc8Entry {
    char name[128];
    uint32_t rows, cols, srow, reserved;
    uint64_t offset;
    uint64_t bytes;
};
static_assert(sizeof(Hc8Entry) == 160);

/// One copy in memory: the int8 codes then the f16 scales, as Hc8Entry describes them.
struct Hc8Copy {
    std::string name;
    uint32_t rows = 0, cols = 0, srow = 0;
    std::vector<uint8_t> data;
    const int8_t* q() const { return (const int8_t*) data.data(); }
    const uint16_t* s() const { return (const uint16_t*) (data.data() + (size_t) rows * cols); }
};

/// The table the engine loads copies from at startup (process-wide).
void hc8_set_table(std::map<std::string, Hc8Copy> table);
/// The loaded copy of `name` when its shape is rows x cols, else nullptr.
const Hc8Copy* hc8_find(const std::string& name, int rows, int cols);
/// Whether the loaded pack has any 8-bit hyper-connection copy at all (a direct BF16 load has none).
bool hc8_table_present();

/// Reads a table from a range (the `hc8` section of a model container).
bool hc8_read(const FileRange& r, std::map<std::string, Hc8Copy>& out, std::string& err);

}  // namespace moengine::core
