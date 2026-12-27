// tests/core/slot_modifiers_test.cpp - CPU unit tests for SlotModifier, SteeringBank, and LoraPool.
#include "moengine/core/slot_modifiers.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace moengine::core;

namespace {
int g_fail = 0;
#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

void test_cache_key_isolation() {
    SlotModifier base{};
    SlotModifier abl_half{-1, 0, 0.5f, kSteerProjectOut};
    SlotModifier abl_full{-1, 0, 1.0f, kSteerProjectOut};
    SlotModifier lora0{0, -1, 0.0f, 0};
    SlotModifier combo{0, 0, 1.0f, kSteerProjectOut};

    const uint64_t h_base = modifier_cache_hash(make_cache_modifier_key(base));
    const uint64_t h_half = modifier_cache_hash(make_cache_modifier_key(abl_half));
    const uint64_t h_full = modifier_cache_hash(make_cache_modifier_key(abl_full));
    const uint64_t h_lora = modifier_cache_hash(make_cache_modifier_key(lora0));
    const uint64_t h_combo = modifier_cache_hash(make_cache_modifier_key(combo));

    CHECK(h_base != h_half);
    CHECK(h_half != h_full);
    CHECK(h_base != h_lora);
    CHECK(h_lora != h_combo);
    // alpha=0 with steer_id set must collapse to base key
    SlotModifier zero_steer{-1, 0, 0.0f, kSteerProjectOut};
    CHECK(modifier_cache_hash(make_cache_modifier_key(zero_steer)) == h_base);
}

void test_steering_bank_math() {
    SteeringBank bank;
    std::string err;

    SteeringVectorSet refusal;
    refusal.name = "refusal_v1";
    refusal.mode = kSteerProjectOut;
    refusal.n_layers = 2;
    refusal.hidden_size = 4;
    // Unnormalized vectors to verify L2 normalization on register
    refusal.vectors = {3.0f, 4.0f, 0.0f, 0.0f,  0.0f, 0.0f, 2.0f, 0.0f};
    const int32_t rid = bank.register_set(std::move(refusal), err);
    CHECK(rid == 0);

    std::vector<float> h = {1.0f, 2.0f, 3.0f, 4.0f};
    SlotModifier mod{-1, rid, 1.0f, kSteerProjectOut};
    CHECK(bank.apply_layer_f32(mod, 0, h.data(), 4));
    // Residual must now be strictly orthogonal to [0.6, 0.8, 0, 0]
    const float dot = 0.6f * h[0] + 0.8f * h[1];
    CHECK(std::fabs(dot) < 1e-5f);
    CHECK(std::fabs(h[2] - 3.0f) < 1e-5f);

    // Additive thinking-level steering
    SteeringVectorSet think;
    think.name = "think_depth";
    think.mode = kSteerAdditive;
    think.n_layers = 1;
    think.hidden_size = 4;
    think.vectors = {0.5f, -0.5f, 1.0f, 0.0f};
    const int32_t tid = bank.register_set(std::move(think), err);
    CHECK(tid == 1);
    std::vector<float> h2 = {1.0f, 1.0f, 1.0f, 1.0f};
    CHECK(bank.apply_layer_f32(SlotModifier{-1, tid, 2.0f, kSteerAdditive}, 0, h2.data(), 4));
    CHECK(std::fabs(h2[0] - 2.0f) < 1e-5f);
    CHECK(std::fabs(h2[1] - 0.0f) < 1e-5f);
    CHECK(std::fabs(h2[2] - 3.0f) < 1e-5f);
}

// A set with one direction per hyper-connection stream and two residual hooks per layer (hy4flash's shape): the
// [n_layers, n_streams, n_points, hidden] layout, the per-slice normalization, and the hook the caller is at.
void test_multistream_two_point_set() {
    SteeringBank bank;
    std::string err;
    SteeringVectorSet set;
    set.name = "hy4_refusal";
    set.mode = kSteerProjectOut;
    set.n_layers = 2;
    set.n_streams = 4;
    set.n_points = 2;
    set.hidden_size = 4;
    // every slice is one non-zero value, so register_set's normalization must take exactly that one to 1
    for (int32_t l = 0; l < set.n_layers; ++l)
        for (int32_t s = 0; s < set.n_streams; ++s)
            for (int32_t p = 0; p < set.n_points; ++p)
                for (int32_t d = 0; d < set.hidden_size; ++d)
                    set.vectors.push_back(d == (s + p) % set.hidden_size ? 2.0f * (float) (1 + l + s + p) : 0.0f);
    const int32_t id = bank.register_set(std::move(set), err);
    CHECK(id == 0);
    const SteeringVectorSet* got = bank.get(id);
    CHECK(got != nullptr && got->n_layers == 2 && got->n_streams == 4 && got->n_points == 2 && got->hidden_size == 4);

    // every one of the 16 slices normalized on its own
    for (int32_t l = 0; l < 2; ++l)
        for (int32_t s = 0; s < 4; ++s)
            for (int32_t p = 0; p < 2; ++p) {
                const float* v = got->vectors.data() + ((((size_t) l * 4 + s) * 2 + p) * 4);
                for (int32_t d = 0; d < 4; ++d) CHECK(std::fabs(v[d] - (d == (s + p) % 4 ? 1.0f : 0.0f)) < 1e-6f);
            }

    const SlotModifier mod{-1, id, 1.0f, kSteerProjectOut};
    std::vector<float> post_attn = {1.0f, 2.0f, 3.0f, 4.0f}, post_ffn = {1.0f, 2.0f, 3.0f, 4.0f};
    CHECK(bank.apply_point_f32(mod, 0, 2, 0, post_attn.data(), 4));
    CHECK(bank.apply_point_f32(mod, 0, 2, 1, post_ffn.data(), 4));
    // stream 2: point 0's direction is one at index (2 + 0) % 4 = 2, point 1's at (2 + 1) % 4 = 3
    CHECK(std::fabs(post_attn[2]) < 1e-5f && std::fabs(post_attn[0] - 1.0f) < 1e-5f && std::fabs(post_attn[3] - 4.0f) < 1e-5f);
    CHECK(std::fabs(post_ffn[3]) < 1e-5f && std::fabs(post_ffn[2] - 3.0f) < 1e-5f);
    // the end-of-layer reference is point 1, stream 0: direction index (0 + 1) % 4 = 1
    std::vector<float> h = {1.0f, 2.0f, 3.0f, 4.0f};
    CHECK(bank.apply_layer_f32(mod, 0, h.data(), 4));
    CHECK(std::fabs(h[1]) < 1e-5f && std::fabs(h[3] - 4.0f) < 1e-5f);
    // a stream past the set's is not an error: it reads direction 0, as the kernel does for a shared set
    std::vector<float> shared = {1.0f, 2.0f, 3.0f, 4.0f};
    CHECK(bank.apply_point_f32(mod, 0, 7, 1, shared.data(), 4));
    CHECK(std::fabs(shared[1]) < 1e-5f);
    // a hook the set has no direction for
    CHECK(!bank.apply_point_f32(mod, 0, 0, 2, h.data(), 4));
    // a layer past the set's
    CHECK(!bank.apply_point_f32(mod, 2, 0, 1, h.data(), 4));

    // an additive two-point set: point 0 and point 1 add their own vectors
    SteeringVectorSet think;
    think.name = "hy4_think";
    think.mode = kSteerAdditive;
    think.n_layers = 1;
    think.n_streams = 4;
    think.n_points = 2;
    think.hidden_size = 2;
    for (int32_t s = 0; s < 4; ++s)
        for (int32_t p = 0; p < 2; ++p) think.vectors.insert(think.vectors.end(), {(float) (s + 1), (float) (p + 1)});
    const int32_t tid = bank.register_set(std::move(think), err);
    CHECK(tid == 1);
    std::vector<float> a = {0.0f, 0.0f};
    CHECK(bank.apply_point_f32(SlotModifier{-1, tid, 2.0f, kSteerAdditive}, 0, 3, 0, a.data(), 2));
    CHECK(std::fabs(a[0] - 8.0f) < 1e-6f && std::fabs(a[1] - 2.0f) < 1e-6f);   // 2 * [4, 1]
    CHECK(bank.apply_point_f32(SlotModifier{-1, tid, 0.5f, kSteerAdditive}, 0, 1, 1, a.data(), 2));
    CHECK(std::fabs(a[0] - 9.0f) < 1e-6f && std::fabs(a[1] - 3.0f) < 1e-6f);   // + 0.5 * [2, 2]
    // a slot that states no mode runs the set's
    std::vector<float> b = {0.0f, 0.0f};
    CHECK(bank.apply_point_f32(SlotModifier{-1, tid, 1.0f, 0}, 0, 0, 0, b.data(), 2));
    CHECK(std::fabs(b[0] - 1.0f) < 1e-6f && std::fabs(b[1] - 1.0f) < 1e-6f);

    // the registration's guards
    SteeringVectorSet bad_streams;
    bad_streams.name = "bad_streams";
    bad_streams.n_layers = 1;
    bad_streams.hidden_size = 2;
    bad_streams.n_streams = 0;
    bad_streams.vectors = {1.0f, 0.0f};
    CHECK(bank.register_set(std::move(bad_streams), err) < 0);
    SteeringVectorSet short_set;
    short_set.name = "short";
    short_set.n_layers = 1;
    short_set.n_streams = 4;
    short_set.n_points = 2;
    short_set.hidden_size = 2;
    short_set.vectors = {1.0f, 0.0f, 0.0f, 1.0f};   // 4 of the 16 values the shape needs
    CHECK(bank.register_set(std::move(short_set), err) < 0);
}

/// A raw Hy4 direction table on disk: int32 L, S, P, D then L * S * P * D float32.
std::string write_bin(const char* tag, int32_t L, int32_t S, int32_t P, int32_t D, const std::vector<float>& values,
                      size_t extra_bytes = 0) {
    const std::string path = (std::filesystem::temp_directory_path() / (std::string("moengine_steer_test_") + tag + ".bin")).string();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return std::string();
    const int32_t head[4] = {L, S, P, D};
    std::fwrite(head, sizeof head, 1, f);
    if (!values.empty()) std::fwrite(values.data(), sizeof(float), values.size(), f);
    for (size_t i = 0; i < extra_bytes; ++i) std::fputc(0, f);
    std::fclose(f);
    return path;
}

// A slice per layer, all but `zero_first` a multiple of its own unit vector, so a normalization after the load is checkable.
std::vector<float> bin_values(int32_t L, int32_t S, int32_t P, int32_t D, bool zero_first) {
    std::vector<float> v;
    for (int32_t l = 0; l < L; ++l)
        for (int32_t s = 0; s < S; ++s)
            for (int32_t p = 0; p < P; ++p)
                for (int32_t d = 0; d < D; ++d)
                    v.push_back(l == 0 && zero_first ? 0.0f : (d == (l + s + p) % D ? 3.0f + (float) l : 0.0f));
    return v;
}

/// A minimal MoEngine steering-bank .safetensors file: one tensor `steer.<name>.vectors` with string metadata.
std::string write_steering_safetensors(const char* tag, const std::string& meta_members, const std::string& tensor_name,
                                       const std::string& dtype, int32_t L, int32_t D, const std::vector<uint8_t>& bytes) {
    std::string hdr = "{\"__metadata__\":{" + meta_members + "},\"" + tensor_name + "\":{\"dtype\":\"" + dtype +
                      "\",\"shape\":[" + std::to_string(L) + "," + std::to_string(D) + "],\"data_offsets\":[0," +
                      std::to_string(bytes.size()) + "]}}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    const std::string path =
        (std::filesystem::temp_directory_path() / (std::string("moengine_steer_test_") + tag + ".safetensors")).string();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return std::string();
    const uint64_t hlen = (uint64_t) hdr.size();
    for (int i = 0; i < 8; ++i) std::fputc((int) ((hlen >> (8 * i)) & 0xFF), f);
    std::fwrite(hdr.data(), 1, hdr.size(), f);
    if (!bytes.empty()) std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    return path;
}

std::vector<uint8_t> f32_bytes(const std::vector<float>& values) {
    std::vector<uint8_t> out(values.size() * 4);
    if (!values.empty()) std::memcpy(out.data(), values.data(), out.size());
    return out;
}

/// Exact for the low-mantissa values the test uses (and for Inf/NaN bit patterns).
std::vector<uint8_t> bf16_bytes(const std::vector<float>& values) {
    std::vector<uint8_t> out(values.size() * 2);
    for (size_t i = 0; i < values.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &values[i], 4);
        const uint16_t h = (uint16_t) (bits >> 16);
        out[i * 2] = (uint8_t) (h & 0xFFu);
        out[i * 2 + 1] = (uint8_t) (h >> 8);
    }
    return out;
}

struct StTensorSpec {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

/// A multi-tensor .safetensors file with no metadata (the layout OpenUncensored's abliteration file uses).
std::string write_safetensors_multi(const char* tag, const std::vector<StTensorSpec>& tensors) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const StTensorSpec& t = tensors[i];
        if (i) hdr += ",";
        const uint64_t end = off + t.bytes.size();
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < t.shape.size(); ++k) hdr += (k ? "," : "") + std::to_string((long long) t.shape[k]);
        hdr += "],\"data_offsets\":[" + std::to_string((long long) off) + "," + std::to_string((long long) end) + "]}";
        off = end;
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    const std::string path =
        (std::filesystem::temp_directory_path() / (std::string("moengine_steer_test_") + tag + ".safetensors")).string();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return std::string();
    const uint64_t hlen = (uint64_t) hdr.size();
    for (int i = 0; i < 8; ++i) std::fputc((int) ((hlen >> (8 * i)) & 0xFF), f);
    std::fwrite(hdr.data(), 1, hdr.size(), f);
    for (const StTensorSpec& t : tensors) {
        if (!t.bytes.empty()) std::fwrite(t.bytes.data(), 1, t.bytes.size(), f);
    }
    std::fclose(f);
    return path;
}

// The extractor's `moengine-steering-bank` .safetensors profile: F32 and BF16 tensors, metadata (format, n_layers,
// hidden_size, mode), projection and additive application through SteeringBank, and non-finite refusals.
void test_steering_profile_safetensors() {
    const int32_t L = 2, D = 4;
    std::string err;

    // F32 tensor, metadata says project (overriding the caller's default of add)
    {
        const std::vector<float> values = {3.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 5.0f, 0.0f};
        const std::string path = write_steering_safetensors(
            "f32", "\"format\":\"moengine-steering-bank\",\"n_layers\":\"2\",\"hidden_size\":\"4\",\"mode\":\"project\"",
            "steer.refusal.vectors", "F32", L, D, f32_bytes(values));
        SteeringVectorSet set;
        CHECK(!path.empty() && load_steering_profile_file(path, "refusal", kSteerAdditive, L, D, set, err));
        CHECK(set.name == "refusal" && set.mode == kSteerProjectOut);
        CHECK(set.n_layers == L && set.hidden_size == D && set.n_streams == 1 && set.n_points == 1);
        CHECK(set.vectors.size() == (size_t) L * (size_t) D);
        CHECK(std::fabs(set.vectors[0] - 3.0f) < 1e-6f && std::fabs(set.vectors[1] - 4.0f) < 1e-6f &&
              std::fabs(set.vectors[6] - 5.0f) < 1e-6f);

        SteeringBank bank;
        const int32_t id = bank.register_set(std::move(set), err);
        CHECK(id == 0);
        std::vector<float> h = {1.0f, 2.0f, 3.0f, 4.0f};
        CHECK(bank.apply_layer_f32(SlotModifier{-1, id, 1.0f, kSteerProjectOut}, 0, h.data(), D));
        // layer 0 normalized [0.6, 0.8, 0, 0]: dot = 2.2 -> [1 - 1.32, 2 - 1.76, 3, 4]
        CHECK(std::fabs(h[0] + 0.32f) < 1e-5f && std::fabs(h[1] - 0.24f) < 1e-5f &&
              std::fabs(h[2] - 3.0f) < 1e-5f && std::fabs(h[3] - 4.0f) < 1e-5f);
        std::vector<float> g = {1.0f, 2.0f, 3.0f, 4.0f};
        CHECK(bank.apply_layer_f32(SlotModifier{-1, id, 1.0f, kSteerProjectOut}, 1, g.data(), D));
        // layer 1 normalized [0, 0, 1, 0]: projects out the third component
        CHECK(std::fabs(g[0] - 1.0f) < 1e-5f && std::fabs(g[1] - 2.0f) < 1e-5f &&
              std::fabs(g[2]) < 1e-5f && std::fabs(g[3] - 4.0f) < 1e-5f);
        std::remove(path.c_str());
    }

    // BF16 tensor, metadata says add (overriding the caller's default of project)
    {
        const std::vector<float> values = {0.5f, -0.5f, 1.0f, 0.0f, 0.0f, 0.25f, 0.0f, -0.75f};
        const std::string path = write_steering_safetensors(
            "bf16", "\"format\":\"moengine-steering-bank\",\"n_layers\":\"2\",\"hidden_size\":\"4\",\"mode\":\"add\"",
            "steer.think.vectors", "BF16", L, D, bf16_bytes(values));
        SteeringVectorSet set;
        CHECK(!path.empty() && load_steering_profile_file(path, "think", kSteerProjectOut, L, D, set, err));
        CHECK(set.name == "think" && set.mode == kSteerAdditive);
        CHECK(set.n_layers == L && set.hidden_size == D && set.n_streams == 1 && set.n_points == 1);
        CHECK(set.vectors.size() == values.size());
        for (size_t i = 0; i < values.size(); ++i) CHECK(std::fabs(set.vectors[i] - values[i]) < 1e-6f);

        SteeringBank bank;
        const int32_t id = bank.register_set(std::move(set), err);
        CHECK(id == 0);
        std::vector<float> h = {1.0f, 1.0f, 1.0f, 1.0f};
        // alpha 2: [1 + 1, 1 - 1, 1 + 2, 1 + 0]
        CHECK(bank.apply_layer_f32(SlotModifier{-1, id, 2.0f, kSteerAdditive}, 0, h.data(), D));
        CHECK(std::fabs(h[0] - 2.0f) < 1e-5f && std::fabs(h[1]) < 1e-5f &&
              std::fabs(h[2] - 3.0f) < 1e-5f && std::fabs(h[3] - 1.0f) < 1e-5f);
        std::vector<float> z = {0.0f, 0.0f, 0.0f, 0.0f};
        CHECK(bank.apply_layer_f32(SlotModifier{-1, id, 1.0f, kSteerAdditive}, 1, z.data(), D));
        CHECK(z[0] == 0.0f && std::fabs(z[1] - 0.25f) < 1e-5f && z[2] == 0.0f && std::fabs(z[3] + 0.75f) < 1e-5f);
        std::remove(path.c_str());
    }

    // Non-finite values are refused (F32 NaN and BF16 +Inf), as are a wrong format marker and mismatched metadata
    {
        const std::vector<float> nan_values = {0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
        const std::string p_nan = write_steering_safetensors(
            "f32_nan", "\"format\":\"moengine-steering-bank\",\"n_layers\":\"1\",\"hidden_size\":\"4\"",
            "steer.bad.vectors", "F32", 1, 4, f32_bytes(nan_values));
        SteeringVectorSet set;
        err.clear();
        CHECK(!load_steering_profile_file(p_nan, "bad", kSteerAdditive, 1, 4, set, err));
        CHECK(err.find("non-finite") != std::string::npos);
        std::remove(p_nan.c_str());

        const std::vector<float> inf_values = {std::numeric_limits<float>::infinity(), 0.0f, 0.0f, 0.0f};
        const std::string p_inf = write_steering_safetensors(
            "bf16_inf", "\"format\":\"moengine-steering-bank\",\"n_layers\":\"1\",\"hidden_size\":\"4\"",
            "steer.bad.vectors", "BF16", 1, 4, bf16_bytes(inf_values));
        err.clear();
        CHECK(!load_steering_profile_file(p_inf, "bad", kSteerAdditive, 1, 4, set, err));
        CHECK(err.find("non-finite") != std::string::npos);
        std::remove(p_inf.c_str());

        const std::string p_fmt = write_steering_safetensors(
            "bad_fmt", "\"format\":\"other-bank\",\"n_layers\":\"1\",\"hidden_size\":\"4\"",
            "steer.bad.vectors", "F32", 1, 4, f32_bytes({1.0f, 0.0f, 0.0f, 0.0f}));
        err.clear();
        CHECK(!load_steering_profile_file(p_fmt, "bad", kSteerAdditive, 1, 4, set, err));
        CHECK(err.find("moengine-steering-bank") != std::string::npos);
        std::remove(p_fmt.c_str());

        const std::string p_depth = write_steering_safetensors(
            "bad_depth", "\"format\":\"moengine-steering-bank\",\"n_layers\":\"3\",\"hidden_size\":\"4\"",
            "steer.bad.vectors", "F32", 1, 4, f32_bytes({1.0f, 0.0f, 0.0f, 0.0f}));
        err.clear();
        CHECK(!load_steering_profile_file(p_depth, "bad", kSteerAdditive, 1, 4, set, err));
        CHECK(err.find("metadata says") != std::string::npos);
        std::remove(p_depth.c_str());
    }
}

// OpenUncensored's `abliteration_edit.safetensors`: per-block B.<b> [D, R] bases and optional s.<b> [R] strengths packed
// into one [n_layers, 1, R, D] set with column k = sqrt(s[k]) * B[:, k].
void test_steering_profile_abliteration_safetensors() {
    const int32_t L = 5, D = 4, R = 3;
    std::string err;
    // row-major [D, R]: row c holds B[c, 0..R-1]
    const std::vector<float> b = {
        1.0f, 0.0f, 2.0f,
        0.0f, 4.0f, 0.0f,
        0.0f, 0.0f, 6.0f,
        3.0f, 1.0f, 0.0f,
    };
    const std::vector<float> s = {4.0f, 0.25f, 0.0f};
    const std::string path = write_safetensors_multi("abliteration", {
        {"B.2", "F32", {D, R}, f32_bytes(b)},
        {"s.2", "F32", {R}, f32_bytes(s)},
    });
    SteeringVectorSet set;
    CHECK(!path.empty() && load_steering_profile_file(path, "abliterated", kSteerProjectOut, L, D, set, err));
    CHECK(set.name == "abliterated" && set.mode == kSteerProjectOut);
    CHECK(set.n_layers == L && set.n_streams == 1 && set.n_points == R && set.hidden_size == D);
    CHECK(set.vectors.size() == (size_t) L * (size_t) R * (size_t) D);
    for (int32_t layer = 0; layer < L; ++layer) {
        for (int32_t k = 0; k < R; ++k) {
            for (int32_t c = 0; c < D; ++c) {
                const float want = layer == 2 ? b[(size_t) c * (size_t) R + (size_t) k] * std::sqrt(s[k]) : 0.0f;
                CHECK(std::fabs(set.vectors[((size_t) layer * (size_t) R + (size_t) k) * (size_t) D + (size_t) c] - want) <
                      1e-6f);
            }
        }
    }
    // Registration keeps the packed sqrt(s[k]) scale for an abliteration basis.
    SteeringBank bank;
    const int32_t id = bank.register_set(std::move(set), err);
    CHECK(id == 0);
    const SteeringVectorSet* got = bank.get(id);
    CHECK(got != nullptr && std::fabs(got->vectors[((size_t) 2 * (size_t) R) * (size_t) D] - 2.0f) < 1e-6f);
    std::remove(path.c_str());

    // A missing s.<b> defaults to 1.0, a negative strength is refused, and a non-finite basis is refused.
    const std::string no_s = write_safetensors_multi("abliteration_no_s", {
        {"B.0", "F32", {D, R}, f32_bytes(b)},
    });
    CHECK(!no_s.empty() && load_steering_profile_file(no_s, "abliterated", kSteerProjectOut, L, D, set, err));
    CHECK(set.n_points == R && std::fabs(set.vectors[0] - 1.0f) < 1e-6f);
    std::remove(no_s.c_str());

    const std::string neg_s = write_safetensors_multi("abliteration_neg_s", {
        {"B.0", "F32", {D, R}, f32_bytes(b)},
        {"s.0", "F32", {R}, f32_bytes({1.0f, -1.0f, 1.0f})},
    });
    err.clear();
    CHECK(!load_steering_profile_file(neg_s, "abliterated", kSteerProjectOut, L, D, set, err));
    CHECK(err.find("negative") != std::string::npos);
    std::remove(neg_s.c_str());

    const std::string nan_b = write_safetensors_multi("abliteration_nan", {
        {"B.0", "F32", {D, R},
         f32_bytes({std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                    0.0f, 0.0f})},
    });
    err.clear();
    CHECK(!load_steering_profile_file(nan_b, "abliterated", kSteerProjectOut, L, D, set, err));
    CHECK(err.find("non-finite") != std::string::npos);
    std::remove(nan_b.c_str());
}

// --steering-profile's loader: the raw Hy4 table (1-based layers shifted onto the model's), the fit checks, and what a
// malformed or truncated file does (nothing is registered).
void test_steering_profile_file() {
    const int32_t L = 3, S = 2, P = 2, D = 4;
    std::string err;

    // L == n_layers + 1 with a zero slice 0: the model's layers 0..n-1 are the file's slices 1..n
    {
        const std::string path = write_bin("shift", L, S, P, D, bin_values(L, S, P, D, true));
        SteeringVectorSet set;
        CHECK(load_steering_profile_file(path, "shift", kSteerProjectOut, 2, D, set, err));
        CHECK(set.name == "shift" && set.mode == kSteerProjectOut);
        CHECK(set.n_layers == 2 && set.n_streams == S && set.n_points == P && set.hidden_size == D);
        CHECK(set.vectors.size() == (size_t) 2 * S * P * D);
        // the file's slice 1 is the model's layer 0: its one non-zero value sits at index 1 of the slice
        CHECK(std::fabs(set.vectors[0]) < 1e-6f && std::fabs(set.vectors[1] - 4.0f) < 1e-6f);
        SteeringBank bank;
        const int32_t id = bank.register_set(std::move(set), err);
        CHECK(id == 0);
        const SteeringVectorSet* got = bank.get(id);
        CHECK(got != nullptr && std::fabs(got->vectors[1] - 1.0f) < 1e-6f);   // the loader's table, normalized
        std::remove(path.c_str());
    }

    // L == n_layers exactly: no shift
    {
        const std::string path = write_bin("exact", L, S, P, D, bin_values(L, S, P, D, false));
        SteeringVectorSet set;
        CHECK(load_steering_profile_file(path, "exact", kSteerAdditive, L, D, set, err));
        CHECK(set.n_layers == L && set.mode == kSteerAdditive && set.vectors.size() == (size_t) L * S * P * D);
        CHECK(std::fabs(set.vectors[0] - 3.0f) < 1e-6f);
        std::remove(path.c_str());
    }

    // model_n_layers <= 0: the file's count is kept
    {
        const std::string path = write_bin("nocount", L, S, P, D, bin_values(L, S, P, D, false));
        SteeringVectorSet set;
        CHECK(load_steering_profile_file(path, "nocount", kSteerProjectOut, 0, 0, set, err));
        CHECK(set.n_layers == L && set.hidden_size == D);
        std::remove(path.c_str());
    }

    // refused: a truncated table, an extra byte, a width another model has, a 1-based table whose layer 0 is not zero,
    // a depth the model does not have, three points, no name
    const std::vector<float> values = bin_values(L, S, P, D, true);
    const std::string good = write_bin("good", L, S, P, D, values);
    const std::string cut = write_bin("cut", L, S, P, D, std::vector<float>(values.begin(), values.end() - 1));
    const std::string extra = write_bin("extra", L, S, P, D, values, 4);
    const std::string nonzero = write_bin("nonzero", L, S, P, D, bin_values(L, S, P, D, false));
    const std::string three = write_bin("three", L, S, 3, D, bin_values(L, S, 3, D, true));
    SteeringVectorSet set;
    CHECK(!load_steering_profile_file(cut, "cut", kSteerProjectOut, 2, D, set, err));
    CHECK(!load_steering_profile_file(extra, "extra", kSteerProjectOut, 2, D, set, err));
    CHECK(!load_steering_profile_file(good, "good", kSteerProjectOut, 2, D + 1, set, err));
    CHECK(!load_steering_profile_file(nonzero, "nonzero", kSteerProjectOut, 2, D, set, err));
    CHECK(!load_steering_profile_file(good, "good", kSteerProjectOut, 5, D, set, err));
    CHECK(!load_steering_profile_file(three, "three", kSteerProjectOut, 2, D, set, err));
    CHECK(!load_steering_profile_file(good, "", kSteerProjectOut, 2, D, set, err));
    CHECK(!load_steering_profile_file(good, "good", 0, 2, D, set, err));
    CHECK(!load_steering_profile_file("/nonexistent/steer.bin", "gone", kSteerProjectOut, 2, D, set, err));
    for (const std::string& path : {good, cut, extra, nonzero, three}) std::remove(path.c_str());
}

// --steering-profile NAME=PATH[:project|add], repeatable and comma-separated, refused when it names no file or mode.
void test_steering_profile_specs() {
    std::vector<SteeringProfileSpec> specs;
    std::string err;
    CHECK(parse_steering_profile_specs("refusal=/tmp/moengine/run/hy4.bin", specs, err));
    CHECK(specs.size() == 1 && specs[0].name == "refusal" && specs[0].path == "/tmp/moengine/run/hy4.bin");
    CHECK(specs[0].mode == kSteerProjectOut);   // the default
    specs.clear();
    CHECK(parse_steering_profile_specs("think=/x/y.gguf:add,both=/x/z.safetensors:project", specs, err));
    CHECK(specs.size() == 2);
    CHECK(specs[0].name == "think" && specs[0].mode == kSteerAdditive && specs[0].path == "/x/y.gguf");
    CHECK(specs[1].name == "both" && specs[1].mode == kSteerProjectOut && specs[1].path == "/x/z.safetensors");
    specs.clear();
    // a path with a colon in it is not a mode, and one with a comma stays a single entry
    CHECK(parse_steering_profile_specs("a=/tmp/x:y/dir.bin", specs, err));
    CHECK(specs.size() == 1 && specs[0].path == "/tmp/x:y/dir.bin" && specs[0].mode == kSteerProjectOut);
    specs.clear();
    CHECK(parse_steering_profile_specs("a=/tmp/one,two.bin", specs, err));
    CHECK(specs.size() == 1 && specs[0].path == "/tmp/one,two.bin");
    specs.clear();
    CHECK(parse_steering_profile_specs("a=/x.bin:sometimes", specs, err));   // an unknown mode stays part of the path
    CHECK(specs.size() == 1 && specs[0].path == "/x.bin:sometimes");
    specs.clear();
    CHECK(!parse_steering_profile_specs("nofile", specs, err));
    CHECK(!parse_steering_profile_specs("=/x.bin", specs, err));
    CHECK(!parse_steering_profile_specs("a=", specs, err));
    CHECK(!parse_steering_profile_specs("a=:add", specs, err));
}

void test_lora_pool_and_guards() {
    LoraPool pool(150ull << 20, 0.50f);  // 150 MiB budget
    std::string err;

    // Reject raw N-gram table & routed MoE expert targets
    CHECK(!is_v1_supported_lora_target("model.per_layer_token_embd.weight"));
    CHECK(!is_v1_supported_lora_target("model.layers.0.mlp.experts.3.gate_proj"));
    CHECK(is_v1_supported_lora_target("model.layers.0.self_attn.q_proj"));
    CHECK(is_v1_supported_lora_target("model.layers.0.mlp.shared_expert.up_proj"));
    CHECK(is_v1_supported_lora_target("model.layers.0.ple_proj"));

    const int32_t bad = pool.register_adapter({"bad_moe", 16, 16.0f, 64ull << 20, {"model.layers.0.mlp.experts.0.up_proj"}}, err);
    CHECK(bad < 0);

    const int32_t a0 = pool.register_adapter({"coder", 16, 16.0f, 64ull << 20, {"model.layers.0.self_attn.q_proj"}}, err);
    const int32_t a1 = pool.register_adapter({"rp", 16, 16.0f, 64ull << 20, {"model.layers.0.self_attn.v_proj"}}, err);
    const int32_t a2 = pool.register_adapter({"sql", 16, 16.0f, 64ull << 20, {"model.layers.0.ple_proj"}}, err);
    CHECK(a0 == 0 && a1 == 1 && a2 == 2);

    // Acquire a0 & a1 (128 MiB <= 150 MiB)
    CHECK(pool.acquire(a0, err));
    CHECK(pool.acquire(a1, err));
    // Budget exhausted while both pinned -> must fail cleanly for 429/503 backpressure
    CHECK(!pool.acquire(a2, err));
    // Release a0 -> LRU evicts a0 so a2 acquires cleanly
    pool.release(a0);
    CHECK(pool.acquire(a2, err));
    CHECK(!pool.is_resident(a0));
    CHECK(pool.is_resident(a1) && pool.is_resident(a2));

    // MTP auto-bypass hysteresis
    for (int i = 0; i < 6; ++i) pool.record_mtp_window(a1, 1, 4);  // 25% acceptance
    CHECK(pool.should_bypass_mtp(a1));
    for (int i = 0; i < 6; ++i) pool.record_mtp_window(a2, 4, 4);  // 100% acceptance
    CHECK(!pool.should_bypass_mtp(a2));
}

void test_state_key_isolation() {
    const ConversationStateKey base{};
    CHECK(base.is_base());
    CHECK(conversation_state_hash(base) == 0);   // an older store's keys are of the base state

    ConversationStateKey abl{true, CacheModifierKey{-1, 0, 800, kSteerProjectOut}};
    CHECK(!abl.is_base());
    abl.cvec = false;
    CHECK(!abl.is_base());
    CHECK(conversation_state_hash(abl) != conversation_state_hash(ConversationStateKey{}));

    ConversationStateKey lora{true, CacheModifierKey{0, -1, 0, 0, 1000}};
    ConversationStateKey lora_half{true, CacheModifierKey{0, -1, 0, 0, 500}};
    CHECK(conversation_state_hash(lora) != conversation_state_hash(lora_half));   // a scale is another state
    CHECK(conversation_state_hash(lora) != conversation_state_hash(base));
    // the alpha buckets the engine keys on: 0.8004 and 0.8002 are one state, 0.801 is another
    ConversationStateKey a{true, make_cache_modifier_key(SlotModifier{-1, 0, 0.8004f, kSteerProjectOut})};
    ConversationStateKey b{true, make_cache_modifier_key(SlotModifier{-1, 0, 0.8002f, kSteerProjectOut})};
    ConversationStateKey c{true, make_cache_modifier_key(SlotModifier{-1, 0, 0.8010f, kSteerProjectOut})};
    CHECK(a == b);
    CHECK(!(a == c));
}

void test_modifier_table_seam() {
    ModifierTable table(4);
    CHECK(table.capacity() == 4 && table.bytes() == 4 * sizeof(SlotModifier));
    CHECK(table.dirty());
    CHECK(!table.has_any_active());
    CHECK(table.set_slot(1, SlotModifier{-1, 0, 0.5f, kSteerProjectOut}));
    CHECK(table.has_any_active() && table.has_any_active_steering() && !table.has_any_active_lora());
    table.mark_uploaded();
    CHECK(!table.dirty());
    table.clear_slot(1);
    CHECK(table.dirty() && !table.has_any_active());
    table.mark_uploaded();
    // a window binds every slot at once; slots past the list are the stock model
    CHECK(table.set_all({SlotModifier{0, -1, 0.0f, 0}, SlotModifier{}}));
    CHECK(table.dirty() && table.has_any_active_lora());
    CHECK(table.slot(0).lora_id == 0 && table.slot(2).is_base());
    CHECK(!table.set_slot(4, SlotModifier{}));       // out of range
    CHECK(!table.set_all(std::vector<SlotModifier>(5)));
    CHECK(table.slot(-1).is_base() && table.slot(9).is_base());
}

// A server's slot lifecycle over the table: a request binds its modifier into its slot, the slot's neighbours keep
// theirs, the end of the request clears it, and a table with no active slot at all is what tells a window to run the
// stock model's graph (no modifier kernel in it, nothing uploaded).
void test_slot_bind_and_clear() {
    ModifierTable table(4);
    table.mark_uploaded();
    CHECK(!table.has_any_active());

    // slot 2 admitted a steered request, slot 0 a LoRA one: one table, one upload, two different models
    CHECK(table.set_slot(2, SlotModifier{-1, 0, 0.75f, kSteerProjectOut}));
    CHECK(table.set_slot(0, SlotModifier{3, -1, 0.0f, 0}));
    CHECK(table.has_any_active() && table.has_any_active_steering() && table.has_any_active_lora());
    CHECK(table.slot(2).steer_alpha == 0.75f && table.slot(0).lora_id == 3 && table.slot(1).is_base());
    // the cache identity of each slot is its own: no two of them share parked state
    const uint64_t h0 = modifier_cache_hash(make_cache_modifier_key(table.slot(0)));
    const uint64_t h1 = modifier_cache_hash(make_cache_modifier_key(table.slot(1)));
    const uint64_t h2 = modifier_cache_hash(make_cache_modifier_key(table.slot(2)));
    CHECK(h0 != h1 && h1 != h2 && h0 != h2);

    // slot 0's request ends: its entry is gone and its neighbours are untouched (the pointer the graph holds stays)
    table.clear_slot(0);
    CHECK(table.dirty() && table.slot(0).is_base());
    CHECK(table.has_any_active() && !table.has_any_active_lora() && table.slot(2).steer_alpha == 0.75f);
    // the last modifier leaves with its request: the table is the stock model again
    table.clear_slot(2);
    CHECK(!table.has_any_active() && !table.has_any_active_lora() && !table.has_any_active_steering());
    table.mark_uploaded();
    CHECK(!table.dirty());

    // an entry cleared and re-bound marks the table for the next window's upload
    CHECK(table.set_slot(3, SlotModifier{-1, 1, -0.5f, kSteerAdditive}));
    CHECK(table.dirty() && table.has_any_active_steering() && table.slot(3).steer_alpha == -0.5f);
    table.clear_slot(3);
    CHECK(!table.has_any_active());
}

void test_lora_tensors_and_container() {
    LoraPool pool(64ull << 20, 0.5f);
    std::string err;
    const int32_t id = pool.register_adapter({"coder", 2, 2.0f, 1, {"model.layers.0.self_attn.q_proj"}}, err);
    CHECK(id == 0);

    LoraTensor t;
    t.module = "model.layers.0.self_attn.q_proj";
    t.rank = 2;
    t.in_dim = 3;
    t.out_dim = 2;
    t.a = {1.0f, 0.0f, 2.0f,      // [2, 3]
           0.0f, 1.0f, -1.0f};
    t.b = {1.0f, 0.5f,           // [2, 2]
           -1.0f, 2.0f};
    CHECK(pool.attach_tensors(id, {t}, err));
    CHECK(pool.module_index(id, t.module) == 0);
    CHECK(pool.module_index(id, "model.layers.0.self_attn.k_proj") == -1);
    CHECK(pool.tensors(id) != nullptr && pool.tensors(id)->size() == 1);
    CHECK(pool.tensors(id)->at(0).in_dim == 3);

    const float x[3] = {1.0f, 2.0f, 3.0f};
    float y[2] = {10.0f, 20.0f};
    CHECK(pool.delta_f32(id, 0, x, y, 1.0f));
    // A x = [7, -1]; B (A x) = [7 - 0.5, -7 - 2] = [6.5, -9]
    CHECK(std::fabs(y[0] - 16.5f) < 1e-5f);
    CHECK(std::fabs(y[1] - 11.0f) < 1e-5f);
    CHECK(pool.delta_f32(id, 0, x, y, 0.5f));   // the request's own scale
    CHECK(std::fabs(y[0] - 19.75f) < 1e-5f);
    CHECK(!pool.delta_f32(id, 1, x, y, 1.0f));  // no such module
    CHECK(!pool.delta_f32(-1, 0, x, y, 1.0f));

    LoraTensor bad = t;
    bad.module = "model.layers.0.mlp.experts.3.up_proj";
    CHECK(!pool.attach_tensors(id, {bad}, err));
    LoraTensor ragged = t;
    ragged.b.pop_back();
    CHECK(!pool.attach_tensors(id, {ragged}, err));
    LoraTensor nan = t;
    nan.a[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!pool.attach_tensors(id, {nan}, err));
    CHECK(std::string(err).find("non-finite") != std::string::npos);
}

/// A MoEngine LoRA container, byte for byte the layout the extractor writes (tools/extract_modifiers.py).
std::vector<uint8_t> container_bytes() {
    std::vector<uint8_t> out = {'M', 'O', 'E', 'N', 'G', 'L', 'O', 'R'};
    auto u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xFFu));
    };
    auto u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xFFu));
    };
    auto u16 = [&](uint16_t v) {
        out.push_back((uint8_t) (v & 0xFFu));
        out.push_back((uint8_t) ((v >> 8) & 0xFFu));
    };
    auto str = [&](const std::string& s) {
        u16((uint16_t) s.size());
        out.insert(out.end(), s.begin(), s.end());
    };
    auto f32 = [&](float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof bits);
        u32(bits);
    };
    const std::string name = "coder", module = "model.layers.0.self_attn.q_proj";
    const std::vector<float> a = {1.0f, 0.0f, 2.0f, 0.0f, 1.0f, -1.0f};   // [2, 3]
    const std::vector<float> b = {1.0f, 0.5f, -1.0f, 2.0f};              // [2, 2]
    const uint64_t blob = (a.size() + b.size()) * sizeof(float);
    u32(1);              // version
    u32(1);              // adapters
    u64(blob);
    str(name);
    u32(2);              // rank
    f32(2.0f);           // alpha
    u32(1);              // modules
    str(module);
    u32(3);              // in_dim
    u32(2);              // out_dim
    u32(2);              // rank
    u32(0);              // flags
    u64(0);              // a_off
    u64(a.size() * sizeof(float));
    for (float v : a) f32(v);
    for (float v : b) f32(v);
    return out;
}

void test_lora_container_load() {
    const std::vector<uint8_t> bytes = container_bytes();
    LoraPool pool(64ull << 20, 0.5f);
    std::string err;
    CHECK(lora_pool_load(bytes.data(), bytes.size(), pool, err));
    CHECK(pool.adapter_count() == 1);
    const int32_t id = pool.find_id("coder");
    CHECK(id == 0);
    const std::vector<LoraTensor>* ts = pool.tensors(id);
    CHECK(ts != nullptr && ts->size() == 1 && ts->at(0).module == "model.layers.0.self_attn.q_proj");
    CHECK(ts->at(0).in_dim == 3 && ts->at(0).out_dim == 2 && ts->at(0).rank == 2);
    const float x[3] = {1.0f, 2.0f, 3.0f};
    float y[2] = {0.0f, 0.0f};
    CHECK(pool.delta_f32(id, 0, x, y, 1.0f) && std::fabs(y[0] - 6.5f) < 1e-5f && std::fabs(y[1] + 9.0f) < 1e-5f);

    // a byte-perfect copy loads; one cut short or with a broken magic does not, and leaves the pool untouched
    std::vector<uint8_t> cut(bytes.begin(), bytes.end() - 4);
    LoraPool other(64ull << 20, 0.5f);
    CHECK(!lora_pool_load(cut.data(), cut.size(), other, err));
    CHECK(other.adapter_count() == 0);
    std::vector<uint8_t> wrong = bytes;
    wrong[0] = 'X';
    CHECK(!lora_pool_load(wrong.data(), wrong.size(), other, err));
    CHECK(other.adapter_count() == 0);
    CHECK(!lora_pool_load(bytes.data(), bytes.size(), pool, err));   // a duplicate name is refused
    CHECK(pool.adapter_count() == 1);
}

// ---- Hugging Face PEFT adapter directory fixtures ------------------------------------------------
std::string peft_f32_bytes(const std::vector<float>& v) {
    return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}

std::string peft_bf16_bytes(const std::vector<float>& v) {
    std::string out(v.size() * 2, '\0');
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v[i], sizeof bits);
        const uint16_t h = static_cast<uint16_t>(bits >> 16);
        out[i * 2] = static_cast<char>(h & 0xFF);
        out[i * 2 + 1] = static_cast<char>(h >> 8);
    }
    return out;
}

uint16_t f16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof u);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

std::string f16_bytes(const std::vector<float>& v) {
    std::string out(v.size() * 2, '\0');
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t h = f16_bits(v[i]);
        out[i * 2] = static_cast<char>(h & 0xFF);
        out[i * 2 + 1] = static_cast<char>(h >> 8);
    }
    return out;
}

struct PeftTensor {
    std::string name, dtype, bytes;
    std::vector<int64_t> shape;
};

bool write_peft_dir(const std::filesystem::path& dir, const std::string& config_json,
                    const std::vector<PeftTensor>& tensors, std::string& err) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    if (ec) { err = "cannot create temp dir"; return false; }
    {
        std::ofstream f(dir / "adapter_config.json", std::ios::binary);
        f << config_json;
        if (!f) { err = "cannot write adapter_config.json"; return false; }
    }
    std::string header = "{";
    for (size_t i = 0; i < tensors.size(); ++i) {
        const PeftTensor& t = tensors[i];
        if (i) header += ",";
        header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < t.shape.size(); ++k) header += (k ? "," : "") + std::to_string((long long) t.shape[k]);
        header += "],\"data_offsets\":[";
        // offsets filled after header length is known by two-pass build below
    }
    // data offsets depend on payload position after the header; build entries with cumulative offsets in a second pass.
    uint64_t off = 0;
    header = "{";
    for (size_t i = 0; i < tensors.size(); ++i) {
        const PeftTensor& t = tensors[i];
        if (i) header += ",";
        const uint64_t end = off + t.bytes.size();
        header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < t.shape.size(); ++k) header += (k ? "," : "") + std::to_string((long long) t.shape[k]);
        header += "],\"data_offsets\":[" + std::to_string((long long) off) + "," + std::to_string((long long) end) + "]}";
        off = end;
    }
    header += "}";
    // pad header to 8-byte alignment
    while ((header.size() + 8) % 8 != 0) header.push_back(' ');
    std::ofstream f(dir / "adapter_model.safetensors", std::ios::binary);
    uint64_t hlen = header.size();
    char lenbuf[8];
    for (int i = 0; i < 8; ++i) lenbuf[i] = static_cast<char>((hlen >> (8 * i)) & 0xFF);
    f.write(lenbuf, 8);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const PeftTensor& t : tensors) f.write(t.bytes.data(), static_cast<std::streamsize>(t.bytes.size()));
    if (!f) { err = "cannot write adapter_model.safetensors"; return false; }
    return true;
}

void test_lora_peft_loader_and_specs() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "moengine_lora_peft_test";
    std::string err;
    const std::string config = R"({
        "peft_type": "LORA", "r": 2, "lora_alpha": 4.0,
        "target_modules": ["q_proj", "k_proj", "v_proj", "in_proj_qkv"]
    })";
    const std::vector<float> a0 = {1.0f, 0.0f, 2.0f, 0.0f, 1.0f, -1.0f};   // [2, 3]
    const std::vector<float> b0 = {1.0f, 0.5f, -1.0f, 2.0f};               // [2, 2]
    const std::vector<float> b1 = {1.0f, 2.0f, 0.5f, 1.0f, -1.0f, 0.0f, 2.0f, 0.5f};   // [4, 2]
    const std::vector<float> a2 = {0.5f, 1.0f, 0.0f, 1.0f, 0.0f, 2.0f};
    const std::vector<float> b2 = {1.0f, 0.0f, 0.0f, 1.0f};
    const std::vector<PeftTensor> tensors = {
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", "F32", peft_f32_bytes(a0), {2, 3}},
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", "F32", peft_f32_bytes(b0), {2, 2}},
        {"model.llm.layers.1.attn.wk_dv.lora_A.weight", "BF16", peft_bf16_bytes(a0), {2, 3}},
        {"model.llm.layers.1.attn.wk_dv.lora_B.weight", "BF16", peft_bf16_bytes(b1), {4, 2}},
        {"model.layers.2.self_attn.v_proj.lora_A.weight", "F16", f16_bytes(a2), {2, 3}},
        {"model.layers.2.self_attn.v_proj.lora_B.weight", "F16", f16_bytes(b2), {2, 2}},
        {"model.layers.3.linear_attn.in_proj_qkv.lora_A.weight", "F32", peft_f32_bytes(a0), {2, 3}},
        {"model.layers.3.linear_attn.in_proj_qkv.lora_B.weight", "F32", peft_f32_bytes(b0), {2, 2}},
    };
    CHECK(write_peft_dir(dir, config, tensors, err));
    LoraPool pool(64ull << 20, 0.5f);
    CHECK(lora_pool_load_peft(dir.string(), "coder", pool, err));
    CHECK(pool.adapter_count() == 1);
    const int32_t id = pool.find_id("coder");
    CHECK(id == 0);
    const LoraAdapterMeta* meta = pool.meta(id);
    CHECK(meta != nullptr && meta->rank == 2 && std::fabs(meta->alpha - 4.0f) < 1e-6f);
    CHECK(std::fabs(pool.adapter_scale(id) - 2.0f) < 1e-6f);   // alpha / rank
    CHECK(pool.module_index(id, "model.layers.0.self_attn.q_proj") >= 0);
    CHECK(pool.module_index(id, "model.layers.1.self_attn.k_proj") >= 0);
    CHECK(pool.module_index(id, "model.layers.2.self_attn.v_proj") >= 0);
    CHECK(pool.module_index(id, "model.layers.3.linear_attn.in_proj_qkv") >= 0);
    const auto* ts = pool.tensors(id);
    CHECK(ts != nullptr && ts->size() == 4);

    // alpha / rank scaling is folded into delta_f32 consistently (request scale 1 -> 2 * B(Ax)).
    const int32_t qi = pool.module_index(id, "model.layers.0.self_attn.q_proj");
    const float x[3] = {1.0f, 2.0f, 3.0f};
    float y[2] = {10.0f, 20.0f};
    CHECK(pool.delta_f32(id, qi, x, y, 1.0f));
    // A x = [7, -1]; B (A x) = [6.5, -9]; alpha/r = 2 -> [13, -18]
    CHECK(std::fabs(y[0] - 23.0f) < 1e-4f && std::fabs(y[1] - 2.0f) < 1e-4f);
    float y_half[2] = {0.0f, 0.0f};
    CHECK(pool.delta_f32(id, qi, x, y_half, 0.5f));
    CHECK(std::fabs(y_half[0] - 6.5f) < 1e-4f && std::fabs(y_half[1] + 9.0f) < 1e-4f);

    // A second adapter from a file with an overriding name (MoEngine container path).
    const std::vector<uint8_t> container = container_bytes();
    const fs::path cpath = fs::temp_directory_path() / "moengine_lora_test.moenglor";
    {
        std::ofstream f(cpath, std::ios::binary);
        f.write(reinterpret_cast<const char*>(container.data()), static_cast<std::streamsize>(container.size()));
    }
    LoraPool pool2(64ull << 20, 0.5f);
    CHECK(lora_pool_load_file(cpath.string(), "renamed", pool2, err));
    CHECK(pool2.find_id("renamed") == 0 && pool2.adapter_count() == 1);
    fs::remove(cpath);

    // Wrong peft_type, missing B, routed-expert target and raw N-gram table are refused atomically.
    {
        LoraPool bad(64ull << 20, 0.5f);
        const std::string cfg_bad = R"({"peft_type":"IA3","r":2,"lora_alpha":2.0,"target_modules":["q_proj"]})";
        CHECK(write_peft_dir(dir, cfg_bad, tensors, err));
        CHECK(!lora_pool_load_peft(dir.string(), "bad", bad, err));
        CHECK(bad.adapter_count() == 0);
        CHECK(write_peft_dir(dir, config, {
            {"model.layers.0.self_attn.q_proj.lora_A.weight", "F32", peft_f32_bytes(a0), {2, 3}},
        }, err));
        CHECK(!lora_pool_load_peft(dir.string(), "bad", bad, err));
        CHECK(bad.adapter_count() == 0);
        const std::string cfg_exp = R"({"peft_type":"LORA","r":2,"lora_alpha":2.0,"target_modules":["q_proj"]})";
        CHECK(write_peft_dir(dir, cfg_exp, {
            {"model.layers.0.mlp.experts.3.up_proj.lora_A.weight", "F32", peft_f32_bytes(a0), {2, 3}},
            {"model.layers.0.mlp.experts.3.up_proj.lora_B.weight", "F32", peft_f32_bytes(b0), {2, 2}},
        }, err));
        CHECK(!lora_pool_load_peft(dir.string(), "bad", bad, err));
        CHECK(bad.adapter_count() == 0);
        CHECK(write_peft_dir(dir, cfg_exp, {
            {"model.per_layer_token_embd.lora_A.weight", "F32", peft_f32_bytes(a0), {2, 3}},
            {"model.per_layer_token_embd.lora_B.weight", "F32", peft_f32_bytes(b0), {2, 2}},
        }, err));
        CHECK(!lora_pool_load_peft(dir.string(), "bad", bad, err));
        CHECK(bad.adapter_count() == 0);
    }
    fs::remove_all(dir);

    // --lora-adapter spec parser.
    std::vector<LoraAdapterSpec> specs;
    CHECK(parse_lora_adapter_specs("coder=/adapters/coder", specs, err));
    CHECK(specs.size() == 1 && specs[0].name == "coder" && specs[0].path == "/adapters/coder");
    specs.clear();
    CHECK(parse_lora_adapter_specs("a=/x/c,b=/y/c.moenglor", specs, err));
    CHECK(specs.size() == 2 && specs[1].name == "b" && specs[1].path == "/y/c.moenglor");
    specs.clear();
    CHECK(parse_lora_adapter_specs("a=/tmp/one,two", specs, err));
    CHECK(specs.size() == 1 && specs[0].path == "/tmp/one,two");
    CHECK(!parse_lora_adapter_specs("nofile", specs, err));
    CHECK(!parse_lora_adapter_specs("=/x", specs, err));
    CHECK(!parse_lora_adapter_specs("a=", specs, err));
}

}  // namespace

int main() {
    test_cache_key_isolation();
    test_steering_bank_math();
    test_multistream_two_point_set();
    test_steering_profile_file();
    test_steering_profile_safetensors();
    test_steering_profile_abliteration_safetensors();
    test_steering_profile_specs();
    test_lora_pool_and_guards();
    test_state_key_isolation();
    test_modifier_table_seam();
    test_slot_bind_and_clear();
    test_lora_tensors_and_container();
    test_lora_container_load();
    test_lora_peft_loader_and_specs();
    if (g_fail == 0) {
        std::printf("slot_modifiers_test: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "slot_modifiers_test: %d FAILURES\n", g_fail);
    return 1;
}
