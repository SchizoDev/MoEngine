// moengine/safetensors/reader.hpp - Zero-dependency .safetensors binary header parser,
// multi-shard index resolver, and page-cache-clean streaming reader (POSIX_FADV_DONTNEED).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace moengine::safetensors {

/// Tensor storage dtypes encountered in official Hugging Face / ModelOpt / compressed-tensors checkpoints.
enum class Dtype : uint8_t {
    Unknown = 0,
    F32,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    F8_E8M0,   ///< the OCP MX block exponent (one per 32 values of an MXFP8 tensor)
    F4_E2M1,   ///< packed 4-bit FP4 (two values per byte; "F4" or "F4_E2M1")
    BOOL,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
};

Dtype parse_dtype(const std::string& s);
const char* dtype_name(Dtype d);
size_t dtype_element_bits(Dtype d);
size_t dtype_element_bytes(Dtype d);

/// Metadata for a single tensor inside a .safetensors shard.
struct TensorEntry {
    std::string name;
    Dtype dtype = Dtype::Unknown;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;   ///< Byte offset relative to start of binary payload
    uint64_t data_end = 0;     ///< Exclusive byte offset relative to start of binary payload
    uint64_t file_offset = 0;  ///< Absolute byte offset inside the shard file (8 + header_len + data_begin)

    uint64_t nbytes() const { return data_end >= data_begin ? (data_end - data_begin) : 0; }
    int64_t numel() const {
        if (shape.empty()) return 0;
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

/// Parsed header of one .safetensors file.
struct ShardHeader {
    std::string path;
    uint64_t file_size = 0;
    uint64_t header_bytes = 0;
    uint64_t data_base_offset = 0;
    std::map<std::string, TensorEntry> tensors;
    std::map<std::string, std::string> metadata;

    const TensorEntry* find(const std::string& name) const;
};

/// Parses a single .safetensors file header and validates all tensor byte ranges against file_size.
bool parse_shard_header(const std::string& path, ShardHeader& out, std::string& err);

/// Multi-shard (or single-file) checkpoint index resolved from a Hugging Face checkpoint directory.
struct ShardIndex {
    std::string checkpoint_dir;
    std::vector<ShardHeader> shards;
    std::map<std::string, size_t> tensor_to_shard;  ///< tensor name -> index into shards

    bool open(const std::string& dir_or_file, std::string& err);
    const TensorEntry* find(const std::string& name, std::string* shard_path = nullptr) const;
    bool contains(const std::string& name) const { return tensor_to_shard.find(name) != tensor_to_shard.end(); }
    size_t tensor_count() const { return tensor_to_shard.size(); }
};

/// Reads `nbytes` starting at `file_offset` from `shard_path` into `dst` in chunks via `moengine::platform::pread_all`
/// and immediately drops kernel page-cache pages via `moengine::platform::advise_dontneed`
/// to prevent a 2x host-RAM page-cache spike during checkpoint boot.
bool stream_tensor_dontneed(const std::string& shard_path, uint64_t file_offset, uint64_t nbytes,
                            void* dst, std::string& err, size_t chunk_bytes = 16ull << 20);

/// The same read of one contiguous range, under the name the range readers use: a slice of a shard, not necessarily a whole
/// tensor (a row window of an expert matrix, the codes without their scales).
bool stream_range_dontneed(const std::string& shard_path, uint64_t file_offset, uint64_t nbytes,
                           void* dst, std::string& err, size_t chunk_bytes = 16ull << 20);

/// `rows` rows of `row_bytes` taken `file_stride` bytes apart from `file_offset` into contiguous `dst`.  A row window of a
/// matrix that is too large to hold whole: the rows are read in windows of whole rows, each dropped from the page cache
/// behind the reader.
bool stream_rows_dontneed(const std::string& shard_path, uint64_t file_offset, uint64_t file_stride, uint64_t row_bytes,
                          uint64_t rows, void* dst, std::string& err, size_t chunk_bytes = 16ull << 20);

}  // namespace moengine::safetensors
