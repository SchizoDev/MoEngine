// tests/vision/mmproj_memory_test.cpp - the in-memory GGUF v3 projector builder and memory-backed Mmproj::open:
// every metadata type and tensor layout parses with exact byte parity from a FileRange::of_memory span, with no file
// on disk and no file I/O.
#include "moengine/core/model_file.hpp"
#include "moengine/kernels/f16_bits.hpp"
#include "moengine/safetensors/mmproj_builder.hpp"
#include "moengine/safetensors/quant_pack.hpp"
#include "moengine/vision/mmproj.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using moengine::safetensors::MmprojBuilder;
using moengine::safetensors::MmprojTensorType;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <class T>
    T get() {
        T v{};
        if ((size_t) (end - p) < sizeof(T)) {
            ok = false;
            return v;
        }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || (uint64_t) (end - p) < n) {
            ok = false;
            return {};
        }
        std::string s((const char*) p, (size_t) n);
        p += n;
        return s;
    }
};

float value_at(int tag, int i) { return (float) (((tag * 17 + i * 13) % 97) - 48) / 8.0f; }

std::vector<float> make_f32(int tag, int n) {
    std::vector<float> v((size_t) n);
    for (int i = 0; i < n; ++i) v[(size_t) i] = value_at(tag, i);
    return v;
}

bool bit_equal(float a, float b) {
    uint32_t x = 0, y = 0;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

// The builder's output parsed independently: header, every metadata entry (type and value) in insertion order.
void check_metadata(const std::vector<uint8_t>& bytes) {
    Cursor c{bytes.data(), bytes.data() + bytes.size()};
    CHECK(c.get<uint32_t>() == 0x46554747u);
    CHECK(c.get<uint32_t>() == 3);
    CHECK(c.get<uint64_t>() == 5);    // tensors
    CHECK(c.get<uint64_t>() == 23);   // metadata entries

    auto str = [&](const char* want) {
        const std::string got = c.str();
        CHECK(got == want);
        CHECK(c.ok);
    };
    auto u32 = [&](const char* key, uint32_t want) {
        str(key);
        CHECK(c.get<uint32_t>() == 4);
        CHECK(c.get<uint32_t>() == want);
    };
    auto i32 = [&](const char* key, int32_t want) {
        str(key);
        CHECK(c.get<uint32_t>() == 5);
        CHECK(c.get<int32_t>() == want);
    };
    auto f32 = [&](const char* key, float want) {
        str(key);
        CHECK(c.get<uint32_t>() == 6);
        CHECK(bit_equal(c.get<float>(), want));
    };
    auto boolean = [&](const char* key, bool want) {
        str(key);
        CHECK(c.get<uint32_t>() == 7);
        CHECK(c.get<uint8_t>() == (want ? 1 : 0));
    };
    auto string = [&](const char* key, const char* want) {
        str(key);
        CHECK(c.get<uint32_t>() == 8);
        const std::string got = c.str();
        CHECK(got == want);
    };

    string("general.architecture", "clip");
    string("general.type", "mmproj");
    string("general.name", "synthetic (mmproj)");
    boolean("clip.has_vision_encoder", true);
    string("clip.vision.projector_type", "qwen3vl_merger");
    u32("clip.vision.image_size", 448);
    u32("clip.vision.patch_size", 16);
    u32("clip.vision.embedding_length", 64);
    u32("clip.vision.feed_forward_length", 128);
    u32("clip.vision.block_count", 2);
    u32("clip.vision.attention.head_count", 4);
    f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    u32("clip.vision.projection_dim", 96);
    u32("clip.vision.spatial_merge_size", 2);
    u32("clip.vision.image_min_pixels", 3136);
    str("clip.vision.image_mean");
    CHECK(c.get<uint32_t>() == 9);
    CHECK(c.get<uint32_t>() == 6);
    CHECK(c.get<uint64_t>() == 3);
    for (float want : {0.48145466f, 0.4578275f, 0.40821073f}) CHECK(bit_equal(c.get<float>(), want));
    str("clip.vision.image_std");
    CHECK(c.get<uint32_t>() == 9);
    CHECK(c.get<uint32_t>() == 6);
    CHECK(c.get<uint64_t>() == 3);
    for (float want : {0.26862954f, 0.26130258f, 0.27577711f}) CHECK(bit_equal(c.get<float>(), want));
    i32("test.i32", -7);
    str("test.u32_array");
    CHECK(c.get<uint32_t>() == 9);
    CHECK(c.get<uint32_t>() == 4);
    CHECK(c.get<uint64_t>() == 4);
    for (uint32_t want : {1u, 2u, 3000000000u, 42u}) CHECK(c.get<uint32_t>() == want);
    str("test.i32_array");
    CHECK(c.get<uint32_t>() == 9);
    CHECK(c.get<uint32_t>() == 5);
    CHECK(c.get<uint64_t>() == 3);
    for (int32_t want : {-1, 0, 1234567}) CHECK(c.get<int32_t>() == want);
    str("test.string_array");
    CHECK(c.get<uint32_t>() == 9);
    CHECK(c.get<uint32_t>() == 8);
    CHECK(c.get<uint64_t>() == 3);
    CHECK(c.str() == "alpha");
    CHECK(c.str() == "beta");
    CHECK(c.str().empty());
    string("test.string", "hello gguf");
    boolean("test.bool", true);
    CHECK(c.ok);
}

// The tensor directory and data bytes match the typed buffers the builder converted, at 32-byte-aligned offsets.
void check_tensors(const std::vector<uint8_t>& bytes, const std::vector<uint8_t>& f32_bytes,
                   const std::vector<uint8_t>& f16_bytes, const std::vector<uint8_t>& bf16_bytes,
                   const std::vector<uint8_t>& q8_bytes, const std::vector<uint8_t>& raw_bytes) {
    Cursor c{bytes.data(), bytes.data() + bytes.size()};
    CHECK(c.get<uint32_t>() == 0x46554747u);
    CHECK(c.get<uint32_t>() == 3);
    CHECK(c.get<uint64_t>() == 5);
    const uint64_t n_kv = c.get<uint64_t>();
    for (uint64_t i = 0; i < n_kv; ++i) {
        (void) c.str();
        const uint32_t t = c.get<uint32_t>();
        if (t == 8) {
            (void) c.str();
        } else if (t == 9) {
            const uint32_t et = c.get<uint32_t>();
            const uint64_t n = c.get<uint64_t>();
            for (uint64_t j = 0; j < n; ++j) {
                if (et == 8) {
                    (void) c.str();
                } else if (et == 4 || et == 5 || et == 6) {
                    (void) c.get<uint32_t>();
                } else {
                    CHECK(false);
                }
            }
        } else if (t == 7) {
            (void) c.get<uint8_t>();
        } else if (t == 4 || t == 5 || t == 6) {
            (void) c.get<uint32_t>();
        } else {
            CHECK(false);
        }
    }
    CHECK(c.ok);
    struct Info {
        std::string name;
        uint32_t type;
        std::vector<int64_t> ne;
        uint64_t off;
    };
    std::vector<Info> infos;
    for (int i = 0; i < 5; ++i) {
        Info t;
        t.name = c.str();
        const uint32_t nd = c.get<uint32_t>();
        for (uint32_t d = 0; d < nd; ++d) t.ne.push_back((int64_t) c.get<uint64_t>());
        t.type = c.get<uint32_t>();
        t.off = c.get<uint64_t>();
        CHECK(t.off % 32 == 0);
        infos.push_back(std::move(t));
    }
    CHECK(c.ok);
    const size_t hdr = (size_t) (c.p - bytes.data());
    const size_t data0 = (hdr + 31) / 32 * 32;
    CHECK(data0 <= bytes.size());
    for (size_t i = hdr; i < data0; ++i) CHECK(bytes[i] == 0);
    CHECK((infos[0].name == "t.f32" && infos[0].type == 0 && infos[0].ne == std::vector<int64_t>({4, 3})));
    CHECK((infos[1].name == "t.f16" && infos[1].type == 1 && infos[1].ne == std::vector<int64_t>({8})));
    CHECK((infos[2].name == "t.bf16" && infos[2].type == 30 && infos[2].ne == std::vector<int64_t>({4, 4})));
    CHECK((infos[3].name == "t.q8_0" && infos[3].type == 8 && infos[3].ne == std::vector<int64_t>({64})));
    CHECK((infos[4].name == "t.raw" && infos[4].type == 0 && infos[4].ne == std::vector<int64_t>({2, 2})));
    CHECK(infos[0].off == 0);
    CHECK(infos[1].off >= infos[0].off + f32_bytes.size());
    CHECK(infos[2].off >= infos[1].off + f16_bytes.size());
    CHECK(infos[3].off >= infos[2].off + bf16_bytes.size());
    CHECK(infos[4].off >= infos[3].off + q8_bytes.size());
    const std::vector<const std::vector<uint8_t>*> expected = {&f32_bytes, &f16_bytes, &bf16_bytes, &q8_bytes, &raw_bytes};
    for (size_t i = 0; i < infos.size(); ++i) {
        const size_t at = data0 + (size_t) infos[i].off;
        CHECK(at + expected[i]->size() <= bytes.size());
        if (at + expected[i]->size() <= bytes.size())
            CHECK(std::memcmp(bytes.data() + at, expected[i]->data(), expected[i]->size()) == 0);
    }
    // the file's tail is zero-padded to the alignment
    CHECK(bytes.size() % 32 == 0);
}

}  // namespace

int main() {
    MmprojBuilder b;
    const std::vector<float> f32_a = make_f32(1, 12);
    const std::vector<float> f16_a = make_f32(2, 8);
    const std::vector<float> bf16_a = make_f32(3, 16);
    const std::vector<float> q8_a = make_f32(4, 64);
    const std::vector<float> raw_a = make_f32(5, 4);

    // expected storage bytes for each tensor
    std::vector<uint8_t> f32_bytes(f32_a.size() * 4), f16_bytes(f16_a.size() * 2), bf16_bytes(bf16_a.size() * 2),
        q8_bytes(64 / 32 * 34), raw_bytes(raw_a.size() * 4);
    std::memcpy(f32_bytes.data(), f32_a.data(), f32_bytes.size());
    std::memcpy(raw_bytes.data(), raw_a.data(), raw_bytes.size());
    for (size_t i = 0; i < f16_a.size(); ++i) {
        const uint16_t h = moengine::kernels::f16_from_f32(f16_a[i]);
        std::memcpy(f16_bytes.data() + i * 2, &h, 2);
    }
    for (size_t i = 0; i < bf16_a.size(); ++i) {
        const uint16_t h = moengine::safetensors::f32_to_bf16(bf16_a[i]);
        std::memcpy(bf16_bytes.data() + i * 2, &h, 2);
    }
    moengine::safetensors::q8_0_encode(q8_a.data(), 64, q8_bytes.data());

    CHECK(b.add_string("general.architecture", "clip"));
    CHECK(b.add_string("general.type", "mmproj"));
    CHECK(b.add_string("general.name", "synthetic (mmproj)"));
    CHECK(b.add_bool("clip.has_vision_encoder", true));
    CHECK(b.add_string("clip.vision.projector_type", "qwen3vl_merger"));
    CHECK(b.add_u32("clip.vision.image_size", 448));
    CHECK(b.add_u32("clip.vision.patch_size", 16));
    CHECK(b.add_u32("clip.vision.embedding_length", 64));
    CHECK(b.add_u32("clip.vision.feed_forward_length", 128));
    CHECK(b.add_u32("clip.vision.block_count", 2));
    CHECK(b.add_u32("clip.vision.attention.head_count", 4));
    CHECK(b.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f));
    CHECK(b.add_u32("clip.vision.projection_dim", 96));
    CHECK(b.add_u32("clip.vision.spatial_merge_size", 2));
    CHECK(b.add_u32("clip.vision.image_min_pixels", 3136));
    CHECK(b.add_f32_array("clip.vision.image_mean", {0.48145466f, 0.4578275f, 0.40821073f}));
    CHECK(b.add_f32_array("clip.vision.image_std", {0.26862954f, 0.26130258f, 0.27577711f}));
    CHECK(b.add_i32("test.i32", -7));
    CHECK(b.add_u32_array("test.u32_array", {1u, 2u, 3000000000u, 42u}));
    CHECK(b.add_i32_array("test.i32_array", {-1, 0, 1234567}));
    CHECK(b.add_string_array("test.string_array", {"alpha", "beta", ""}));
    CHECK(b.add_string("test.string", "hello gguf"));
    CHECK(b.add_bool("test.bool", true));
    CHECK(b.add_tensor_f32("t.f32", {4, 3}, f32_a.data()));
    CHECK(b.add_tensor_f16("t.f16", {8}, f16_a.data()));
    CHECK(b.add_tensor_bf16("t.bf16", {4, 4}, bf16_a.data()));
    CHECK(b.add_tensor_q8_0("t.q8_0", {64}, q8_a.data()));
    CHECK(b.add_tensor("t.raw", {2, 2}, MmprojTensorType::F32, raw_a.data(), raw_a.size() * 4));
    CHECK(b.ok());

    const std::vector<uint8_t> bytes = b.build();
    CHECK(!bytes.empty());
    CHECK(bytes == b.build());   // deterministic
    check_metadata(bytes);
    check_tensors(bytes, f32_bytes, f16_bytes, bf16_bytes, q8_bytes, raw_bytes);

    // invalid additions are refused rather than corrupting the file
    MmprojBuilder bad;
    CHECK(!bad.add_tensor_q8_0("bad", {33}, q8_a.data()));
    CHECK(!bad.ok());
    CHECK(bad.build().empty());

    // the builder's GGUF opens from a memory span named by a path that does not exist: no file I/O at all
    moengine::vision::Mmproj mp;
    std::string err;
    moengine::core::FileRange range =
        moengine::core::FileRange::of_memory("memory-only-projector.gguf", bytes.data(), (uint64_t) bytes.size());
    CHECK(range.in_memory());
    CHECK(mp.open(range, err, "qwen3vl_merger"));
    if (!err.empty()) std::fprintf(stderr, "  open: %s\n", err.c_str());
    CHECK(mp.projector() == "qwen3vl_merger");
    const moengine::vision::Hparams& hp = mp.hp();
    CHECK(hp.image_size == 448 && hp.patch == 16 && hp.embd == 64 && hp.ffn == 128 && hp.layers == 2);
    CHECK(hp.heads == 4 && hp.merge == 2 && hp.proj == 96 && hp.min_pixels == 3136);
    CHECK(std::fabs(hp.eps - 1e-5f) < 1e-12f);
    CHECK(hp.rope_theta == 0.0f);
    CHECK(hp.mean[0] == 0.48145466f && hp.mean[1] == 0.4578275f && hp.mean[2] == 0.40821073f);
    CHECK(hp.std[0] == 0.26862954f && hp.std[1] == 0.26130258f && hp.std[2] == 0.27577711f);

    // every tensor's type, ggml shape and data bytes match the input exactly, sliced out of the caller's memory
    const moengine::vision::TensorRef* t = mp.find("t.f32");
    CHECK(t != nullptr && t->type == 0 && t->ne == std::vector<int64_t>({4, 3}) && t->elems() == 12 && t->bytes == 48);
    CHECK(t != nullptr && std::memcmp(t->data, f32_bytes.data(), f32_bytes.size()) == 0);
    t = mp.find("t.f16");
    CHECK(t != nullptr && t->type == 1 && t->ne == std::vector<int64_t>({8}) && t->bytes == 16);
    CHECK(t != nullptr && std::memcmp(t->data, f16_bytes.data(), f16_bytes.size()) == 0);
    t = mp.find("t.bf16");
    CHECK(t != nullptr && t->type == 30 && t->ne == std::vector<int64_t>({4, 4}) && t->bytes == 32);
    CHECK(t != nullptr && std::memcmp(t->data, bf16_bytes.data(), bf16_bytes.size()) == 0);
    t = mp.find("t.q8_0");
    CHECK(t != nullptr && t->type == 8 && t->ne == std::vector<int64_t>({64}) && t->bytes == 68);
    CHECK(t != nullptr && std::memcmp(t->data, q8_bytes.data(), q8_bytes.size()) == 0);
    t = mp.find("t.raw");
    CHECK(t != nullptr && t->type == 0 && t->bytes == 16 && std::memcmp(t->data, raw_bytes.data(), 16) == 0);
    CHECK(mp.need("t.f32", 0, 12, err) != nullptr);
    std::string need_err;
    CHECK(mp.need("t.f32", 0, 13, need_err) == nullptr);
    // the tensor pointers slice the caller's memory directly (zero-copy)
    const uint8_t* base = bytes.data();
    CHECK((const uint8_t*) mp.find("t.f32")->data >= base && (const uint8_t*) mp.find("t.f32")->data < base + bytes.size());

    // a nonzero FileRange::of_memory offset addresses the same GGUF inside a larger buffer
    std::vector<uint8_t> padded(16, 0xAB);
    padded.insert(padded.end(), bytes.begin(), bytes.end());
    moengine::vision::Mmproj mp2;
    CHECK(mp2.open(moengine::core::FileRange::of_memory("padded-memory.gguf", padded.data(), (uint64_t) bytes.size(), 16),
                   err, "qwen3vl_merger"));
    CHECK(mp2.find("t.bf16") != nullptr && std::memcmp(mp2.find("t.bf16")->data, bf16_bytes.data(), bf16_bytes.size()) == 0);

    // release drops tensor pointers but keeps the hyper-parameters; the caller's memory is still valid
    mp.release();
    CHECK(mp.find("t.f32") == nullptr);
    CHECK(mp.hp().embd == 64 && mp.projector() == "qwen3vl_merger");

    // a truncated or wrong-projector span is refused cleanly, never read from disk
    moengine::vision::Mmproj bad_mp;
    std::string berr;
    CHECK(!bad_mp.open(moengine::core::FileRange::of_memory("truncated", bytes.data(), 24), berr));
    berr.clear();
    CHECK(!bad_mp.open(range, berr, "gemma4v"));

    if (g_fail == 0) std::printf("mmproj memory/builder: OK\n");
    return g_fail == 0 ? 0 : 1;
}
