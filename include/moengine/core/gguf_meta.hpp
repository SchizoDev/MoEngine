// include/moengine/core/gguf_meta.hpp - the GGUF metadata value types shared by the reader and the safetensors pack
// builders, with no dependency on the GGUF file reader itself.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace moengine {

enum class MetaType : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

struct MetaValue {
    MetaType type = MetaType::U32;
    uint64_t u = 0;                // integer payloads
    double f = 0;                  // float payloads
    std::string s;                 // string payloads
    MetaType elem = MetaType::U32; // arrays
    uint64_t count = 0;
    std::vector<MetaValue> items;
    bool is_num() const { return type != MetaType::STRING && type != MetaType::ARRAY; }
    double num() const {
        if (type == MetaType::F32 || type == MetaType::F64) return f;
        if (type == MetaType::I8 || type == MetaType::I16 || type == MetaType::I32 || type == MetaType::I64)
            return (double) (int64_t) u;
        return (double) u;
    }
};

}  // namespace moengine
