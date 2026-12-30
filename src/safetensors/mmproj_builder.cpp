// src/safetensors/mmproj_builder.cpp - see moengine/safetensors/mmproj_builder.hpp.
#include "moengine/safetensors/mmproj_builder.hpp"

#include "moengine/kernels/f16_bits.hpp"
#include "moengine/safetensors/quant_pack.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace moengine::safetensors {
namespace {

constexpr uint32_t kGgufMagic = 0x46554747u;   // "GGUF" little-endian
constexpr uint32_t kGgufVersion = 3;

constexpr uint32_t kTypeU32 = 4;
constexpr uint32_t kTypeI32 = 5;
constexpr uint32_t kTypeF32 = 6;
constexpr uint32_t kTypeBool = 7;
constexpr uint32_t kTypeString = 8;
constexpr uint32_t kTypeArray = 9;

void put_u8(std::vector<uint8_t>& out, uint8_t v) { out.push_back(v); }

void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xFFu));
}

void put_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xFFu));
}

void put_f32(std::vector<uint8_t>& out, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    put_u32(out, bits);
}

void put_string(std::vector<uint8_t>& out, const std::string& s) {
    put_u64(out, (uint64_t) s.size());
    out.insert(out.end(), s.begin(), s.end());
}

uint64_t align_up(uint64_t v, uint64_t a) {
    if (a == 0 || v > std::numeric_limits<uint64_t>::max() - (a - 1)) return 0;
    return (v + a - 1) / a * a;
}

uint64_t tensor_bytes(MmprojTensorType type, uint64_t elems, bool& ok) {
    ok = true;
    switch (type) {
        case MmprojTensorType::F32:
            if (elems > std::numeric_limits<uint64_t>::max() / 4u) { ok = false; return 0; }
            return elems * 4;
        case MmprojTensorType::F16:
        case MmprojTensorType::BF16:
            if (elems > std::numeric_limits<uint64_t>::max() / 2u) { ok = false; return 0; }
            return elems * 2;
        case MmprojTensorType::Q8_0:
            if (elems % (uint64_t) kQ8Block != 0 ||
                (elems / (uint64_t) kQ8Block) > std::numeric_limits<uint64_t>::max() / (uint64_t) kQ8Bytes) {
                ok = false;
                return 0;
            }
            return elems / (uint64_t) kQ8Block * (uint64_t) kQ8Bytes;
    }
    ok = false;
    return 0;
}

bool tensor_shape(const std::vector<int64_t>& ne, uint64_t& elems) {
    if (ne.empty() || ne.size() > 4) return false;
    elems = 1;
    for (int64_t d : ne) {
        if (d <= 0 || (uint64_t) d > std::numeric_limits<uint64_t>::max() / elems) return false;
        elems *= (uint64_t) d;
    }
    return true;
}

}  // namespace

MmprojBuilder::MmprojBuilder(uint32_t alignment) : alignment_(alignment) {
    if (alignment_ == 0 || (alignment_ & (alignment_ - 1u)) != 0) {
        alignment_ = 32;
        error_ = "GGUF alignment must be a power of two";
    }
}

bool MmprojBuilder::unique_key(const std::string& key) {
    if (!ok()) return false;
    if (key.empty()) return fail("a GGUF metadata key is empty");
    for (const Kv& k : kvs_)
        if (k.key == key) return fail("duplicate GGUF metadata key " + key);
    return true;
}

bool MmprojBuilder::unique_tensor(const std::string& name) {
    if (!ok()) return false;
    if (name.empty()) return fail("a GGUF tensor name is empty");
    for (const Tensor& t : tensors_)
        if (t.name == name) return fail("duplicate GGUF tensor " + name);
    return true;
}

bool MmprojBuilder::add_kv(const std::string& key, uint32_t type, std::vector<uint8_t> payload) {
    Kv kv;
    kv.key = key;
    kv.type = type;
    kv.payload = std::move(payload);
    kvs_.push_back(std::move(kv));
    return true;
}

bool MmprojBuilder::add_u32(const std::string& key, uint32_t value) {
    if (!unique_key(key)) return false;
    std::vector<uint8_t> p;
    put_u32(p, value);
    return add_kv(key, kTypeU32, std::move(p));
}

bool MmprojBuilder::add_i32(const std::string& key, int32_t value) {
    if (!unique_key(key)) return false;
    std::vector<uint8_t> p;
    put_u32(p, (uint32_t) value);
    return add_kv(key, kTypeI32, std::move(p));
}

bool MmprojBuilder::add_f32(const std::string& key, float value) {
    if (!unique_key(key)) return false;
    std::vector<uint8_t> p;
    put_f32(p, value);
    return add_kv(key, kTypeF32, std::move(p));
}

bool MmprojBuilder::add_bool(const std::string& key, bool value) {
    if (!unique_key(key)) return false;
    std::vector<uint8_t> p;
    put_u8(p, value ? 1 : 0);
    return add_kv(key, kTypeBool, std::move(p));
}

bool MmprojBuilder::add_string(const std::string& key, const std::string& value) {
    if (!unique_key(key)) return false;
    std::vector<uint8_t> p;
    put_string(p, value);
    return add_kv(key, kTypeString, std::move(p));
}

bool MmprojBuilder::add_f32_array(const std::string& key, const std::vector<float>& values) {
    if (!unique_key(key)) return false;
    std::vector<uint8_t> p;
    put_u32(p, kTypeF32);
    put_u64(p, (uint64_t) values.size());
    for (float v : values) put_f32(p, v);
    return add_kv(key, kTypeArray, std::move(p));
}

bool MmprojBuilder::add_i32_array(const std::string& key, const std::vector<int32_t>& values) {
    if (!unique_key(key)) return false;
    std::vector<uint8_t> p;
    put_u32(p, kTypeI32);
    put_u64(p, (uint64_t) values.size());
    for (int32_t v : values) put_u32(p, (uint32_t) v);
    return add_kv(key, kTypeArray, std::move(p));
}

bool MmprojBuilder::add_u32_array(const std::string& key, const std::vector<uint32_t>& values) {
    if (!unique_key(key)) return false;
    std::vector<uint8_t> p;
    put_u32(p, kTypeU32);
    put_u64(p, (uint64_t) values.size());
    for (uint32_t v : values) put_u32(p, v);
    return add_kv(key, kTypeArray, std::move(p));
}

bool MmprojBuilder::add_string_array(const std::string& key, const std::vector<std::string>& values) {
    if (!unique_key(key)) return false;
    std::vector<uint8_t> p;
    put_u32(p, kTypeString);
    put_u64(p, (uint64_t) values.size());
    for (const std::string& v : values) put_string(p, v);
    return add_kv(key, kTypeArray, std::move(p));
}

bool MmprojBuilder::add_tensor_impl(const std::string& name, const std::vector<int64_t>& ne, MmprojTensorType type,
                                    std::vector<uint8_t> data, uint64_t expected_bytes) {
    if (!unique_tensor(name)) return false;
    if (data.size() != expected_bytes) {
        return fail("tensor " + name + " has " + std::to_string(data.size()) + " bytes, expected " +
                    std::to_string(expected_bytes));
    }
    Tensor t;
    t.name = name;
    t.ne = ne;
    t.type = (uint32_t) type;
    t.data = std::move(data);
    tensors_.push_back(std::move(t));
    return true;
}

bool MmprojBuilder::add_tensor(const std::string& name, const std::vector<int64_t>& ne, MmprojTensorType type,
                               const void* data, size_t bytes) {
    if (!ok()) return false;
    uint64_t elems = 0;
    if (!tensor_shape(ne, elems)) return fail("tensor " + name + " has invalid dimensions");
    bool ok_type = false;
    const uint64_t want = tensor_bytes(type, elems, ok_type);
    if (!ok_type) return fail("tensor " + name + " has an unsupported type or block count");
    if (bytes != want) {
        return fail("tensor " + name + " has " + std::to_string(bytes) + " bytes, expected " + std::to_string(want));
    }
    std::vector<uint8_t> copy((size_t) bytes);
    if (bytes != 0 && data == nullptr) return fail("tensor " + name + " has no data");
    if (bytes != 0) std::memcpy(copy.data(), data, bytes);
    return add_tensor_impl(name, ne, type, std::move(copy), want);
}

bool MmprojBuilder::add_tensor(const std::string& name, const std::vector<int64_t>& ne, MmprojTensorType type,
                               std::vector<uint8_t> data) {
    if (!ok()) return false;
    uint64_t elems = 0;
    if (!tensor_shape(ne, elems)) return fail("tensor " + name + " has invalid dimensions");
    bool ok_type = false;
    const uint64_t want = tensor_bytes(type, elems, ok_type);
    if (!ok_type) return fail("tensor " + name + " has an unsupported type or block count");
    return add_tensor_impl(name, ne, type, std::move(data), want);
}

bool MmprojBuilder::add_tensor_f32(const std::string& name, const std::vector<int64_t>& ne, const float* values) {
    if (!ok()) return false;
    uint64_t elems = 0;
    if (!tensor_shape(ne, elems)) return fail("tensor " + name + " has invalid dimensions");
    if (elems > std::numeric_limits<size_t>::max() / 4 || (elems != 0 && values == nullptr))
        return fail("tensor " + name + " has no data");
    std::vector<uint8_t> data((size_t) (elems * 4));
    for (uint64_t i = 0; i < elems; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &values[i], 4);
        data[(size_t) (i * 4)] = (uint8_t) (bits & 0xFFu);
        data[(size_t) (i * 4 + 1)] = (uint8_t) ((bits >> 8) & 0xFFu);
        data[(size_t) (i * 4 + 2)] = (uint8_t) ((bits >> 16) & 0xFFu);
        data[(size_t) (i * 4 + 3)] = (uint8_t) ((bits >> 24) & 0xFFu);
    }
    return add_tensor_impl(name, ne, MmprojTensorType::F32, std::move(data), elems * 4);
}

bool MmprojBuilder::add_tensor_f16(const std::string& name, const std::vector<int64_t>& ne, const float* values) {
    if (!ok()) return false;
    uint64_t elems = 0;
    if (!tensor_shape(ne, elems)) return fail("tensor " + name + " has invalid dimensions");
    if (elems > std::numeric_limits<size_t>::max() / 2 || (elems != 0 && values == nullptr))
        return fail("tensor " + name + " has no data");
    std::vector<uint8_t> data((size_t) (elems * 2));
    for (uint64_t i = 0; i < elems; ++i) {
        const uint16_t h = kernels::f16_from_f32(values[i]);
        data[(size_t) (i * 2)] = (uint8_t) (h & 0xFFu);
        data[(size_t) (i * 2 + 1)] = (uint8_t) ((h >> 8) & 0xFFu);
    }
    return add_tensor_impl(name, ne, MmprojTensorType::F16, std::move(data), elems * 2);
}

bool MmprojBuilder::add_tensor_bf16(const std::string& name, const std::vector<int64_t>& ne, const float* values) {
    if (!ok()) return false;
    uint64_t elems = 0;
    if (!tensor_shape(ne, elems)) return fail("tensor " + name + " has invalid dimensions");
    if (elems > std::numeric_limits<size_t>::max() / 2 || (elems != 0 && values == nullptr))
        return fail("tensor " + name + " has no data");
    std::vector<uint8_t> data((size_t) (elems * 2));
    for (uint64_t i = 0; i < elems; ++i) {
        const uint16_t h = f32_to_bf16(values[i]);
        data[(size_t) (i * 2)] = (uint8_t) (h & 0xFFu);
        data[(size_t) (i * 2 + 1)] = (uint8_t) ((h >> 8) & 0xFFu);
    }
    return add_tensor_impl(name, ne, MmprojTensorType::BF16, std::move(data), elems * 2);
}

bool MmprojBuilder::add_tensor_q8_0(const std::string& name, const std::vector<int64_t>& ne, const float* values) {
    if (!ok()) return false;
    uint64_t elems = 0;
    if (!tensor_shape(ne, elems)) return fail("tensor " + name + " has invalid dimensions");
    if (elems % (uint64_t) kQ8Block != 0) return fail("tensor " + name + " is not whole Q8_0 blocks");
    if (elems > std::numeric_limits<size_t>::max() / (size_t) kQ8Bytes) return fail("tensor " + name + " is too large");
    if (values == nullptr) return fail("tensor " + name + " has no data");
    const uint64_t nbytes = elems / (uint64_t) kQ8Block * (uint64_t) kQ8Bytes;
    std::vector<uint8_t> data((size_t) nbytes);
    q8_0_encode(values, (int64_t) elems, data.data());
    return add_tensor_impl(name, ne, MmprojTensorType::Q8_0, std::move(data), nbytes);
}

std::vector<uint8_t> MmprojBuilder::build() const {
    if (!ok()) return {};
    const uint64_t align = alignment_;
    if (align < 1) return {};
    std::vector<uint8_t> out;
    put_u32(out, kGgufMagic);
    put_u32(out, kGgufVersion);
    put_u64(out, (uint64_t) tensors_.size());
    put_u64(out, (uint64_t) kvs_.size());
    for (const Kv& kv : kvs_) {
        put_string(out, kv.key);
        put_u32(out, kv.type);
        out.insert(out.end(), kv.payload.begin(), kv.payload.end());
    }
    // offsets are relative to the data section's aligned start
    std::vector<uint64_t> offsets;
    offsets.reserve(tensors_.size());
    uint64_t offset = 0;
    for (const Tensor& t : tensors_) {
        offsets.push_back(offset);
        offset += (uint64_t) t.data.size();
        offset = align_up(offset, align);
    }
    for (size_t i = 0; i < tensors_.size(); ++i) {
        const Tensor& t = tensors_[i];
        put_string(out, t.name);
        put_u32(out, (uint32_t) t.ne.size());
        for (int64_t d : t.ne) put_u64(out, (uint64_t) d);
        put_u32(out, t.type);
        put_u64(out, offsets[i]);
    }
    const uint64_t hdr_aligned = align_up((uint64_t) out.size(), align);
    if ((hdr_aligned == 0 && !out.empty()) || hdr_aligned > std::numeric_limits<size_t>::max()) return {};
    out.resize((size_t) hdr_aligned, 0);
    for (const Tensor& t : tensors_) {
        out.insert(out.end(), t.data.begin(), t.data.end());
        const uint64_t next_aligned = align_up((uint64_t) out.size(), align);
        if ((next_aligned == 0 && !out.empty()) || next_aligned > std::numeric_limits<size_t>::max()) return {};
        out.resize((size_t) next_aligned, 0);
    }
    return out;
}

}  // namespace moengine::safetensors
