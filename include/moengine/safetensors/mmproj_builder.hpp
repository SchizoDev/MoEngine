// moengine/safetensors/mmproj_builder.hpp - an in-memory GGUF v3 serializer for vision projector sections (`vision/mmproj`).
//
// A direct checkpoint loader reads the vision tower out of the checkpoint's shards and builds the same clip GGUF a pack
// carries, without writing a file: the bytes go straight into `ModelFile::MemorySections`.  Metadata keeps insertion
// order and tensors are laid out 32-byte aligned, deterministically, exactly as the vision serializer writes them.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::safetensors {

/// The ggml tensor types a vision projector file carries.
enum class MmprojTensorType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    BF16 = 30,
};

/// Builds one GGUF v3 byte image: typed metadata entries and aligned tensors, in insertion order.
class MmprojBuilder {
public:
    explicit MmprojBuilder(uint32_t alignment = 32);

    // ---- metadata (GGUF scalar / array types the projectors use)
    bool add_u32(const std::string& key, uint32_t value);
    bool add_i32(const std::string& key, int32_t value);
    bool add_f32(const std::string& key, float value);
    bool add_bool(const std::string& key, bool value);
    bool add_string(const std::string& key, const std::string& value);
    bool add_f32_array(const std::string& key, const std::vector<float>& values);
    bool add_i32_array(const std::string& key, const std::vector<int32_t>& values);
    bool add_u32_array(const std::string& key, const std::vector<uint32_t>& values);
    bool add_string_array(const std::string& key, const std::vector<std::string>& values);

    // ---- tensors: dimensions in ggml order (ne[0] is the contiguous axis), bytes already in `type`'s storage form
    bool add_tensor(const std::string& name, const std::vector<int64_t>& ne, MmprojTensorType type, const void* data,
                    size_t bytes);
    bool add_tensor(const std::string& name, const std::vector<int64_t>& ne, MmprojTensorType type,
                    std::vector<uint8_t> data);
    /// Typed helpers: `values` are F32 in ggml layout (ne[0] fastest), converted once to the target storage.
    bool add_tensor_f32(const std::string& name, const std::vector<int64_t>& ne, const float* values);
    bool add_tensor_f16(const std::string& name, const std::vector<int64_t>& ne, const float* values);
    bool add_tensor_bf16(const std::string& name, const std::vector<int64_t>& ne, const float* values);
    bool add_tensor_q8_0(const std::string& name, const std::vector<int64_t>& ne, const float* values);

    /// The serialized GGUF v3 file, or empty if any add failed (see `error()`).
    std::vector<uint8_t> build() const;

    bool ok() const { return error_.empty(); }
    const std::string& error() const { return error_; }
    uint32_t alignment() const { return alignment_; }

private:
    struct Kv {
        std::string key;
        uint32_t type = 0;
        std::vector<uint8_t> payload;   ///< value bytes after the type id (arrays include their element type/count)
    };
    struct Tensor {
        std::string name;
        std::vector<int64_t> ne;
        uint32_t type = 0;
        std::vector<uint8_t> data;
    };

    bool fail(const std::string& msg) {
        if (error_.empty()) error_ = msg;
        return false;
    }
    bool unique_key(const std::string& key);
    bool unique_tensor(const std::string& name);
    bool add_kv(const std::string& key, uint32_t type, std::vector<uint8_t> payload);
    bool add_tensor_impl(const std::string& name, const std::vector<int64_t>& ne, MmprojTensorType type,
                         std::vector<uint8_t> data, uint64_t expected_bytes);

    uint32_t alignment_ = 32;
    std::vector<Kv> kvs_;
    std::vector<Tensor> tensors_;
    std::string error_;
};

}  // namespace moengine::safetensors
