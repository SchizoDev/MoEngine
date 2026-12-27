// tests/models/hy4flash/hy4flash_vision_test.cpp - CPU-only check of Hy4.1-flash's direct `.safetensors` SigLIP2 vision:
// a synthetic HF checkpoint with `vit.*` tensors becomes an in-memory `hy_v4_flash` clip projector, opens from
// FileRange::of_memory, and the shared CpuEncoder turns merge-order patches into rows with per-line newline rows.
#include "moengine/core/model_file.hpp"
#include "moengine/models/hy4flash/meta.hpp"
#include "moengine/models/hy4flash/vision.hpp"
#include "moengine/safetensors/quant_pack.hpp"
#include "moengine/safetensors/reader.hpp"
#include "moengine/vision/encoder_cpu.hpp"
#ifdef MOENGINE_HY4_VISION_TEST_CUDA
#include "moengine/vision/encoder_cuda.hpp"
#include <cuda_runtime.h>
#endif
#include "moengine/vision/mmproj.hpp"
#include "moengine/vision/preprocess.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace hy4 = moengine::models::hy4flash;
namespace st = moengine::safetensors;
using namespace moengine::vision;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        if (!(c)) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

struct SynthTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_safetensors(const fs::path& path, const std::vector<SynthTensor>& tensors) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (i > 0) hdr += ",";
        const auto& t = tensors[i];
        hdr += "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr += ",";
            hdr += std::to_string(t.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
    }
    hdr += "}";
    std::ofstream out(path, std::ios::binary);
    uint64_t hlen = hdr.size();
    uint8_t le[8];
    for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFF);
    out.write(reinterpret_cast<const char*>(le), 8);
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
}

std::vector<uint8_t> filled_bf16(int64_t n, float base, float step) {
    std::vector<uint8_t> raw(static_cast<size_t>(n) * 2);
    for (int64_t i = 0; i < n; ++i) {
        const float v = base + step * static_cast<float>((i % 19) - 9);
        const uint16_t h = st::f32_to_bf16(v);
        std::memcpy(raw.data() + static_cast<size_t>(i) * 2, &h, 2);
    }
    return raw;
}

void test_direct_vision(const fs::path& dir) {
    constexpr int64_t E = 1152, F = 4304, P = 16, M = 2, PROJ = 32, EDGE = 4;  // max_image_size 64 / patch 16
    hy4::Hy4Meta meta;
    meta.vision.present = true;
    meta.vision.hidden_size = static_cast<int>(E);
    meta.vision.intermediate_size = static_cast<int>(F);
    meta.vision.num_hidden_layers = 1;
    meta.vision.num_attention_heads = 16;
    meta.vision.patch_size = static_cast<int>(P);
    meta.vision.spatial_merge_size = static_cast<int>(M);
    meta.vision.out_hidden_size = static_cast<int>(PROJ);
    meta.vision.max_image_size = static_cast<int>(EDGE * P);
    meta.vision.rms_norm_eps = 1e-5f;

    std::vector<SynthTensor> ts;
    auto add = [&](const std::string& name, std::vector<int64_t> ne, float base, float step) {
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        ts.push_back({name, std::move(ne), filled_bf16(n, base, step)});
    };
    add("vit.embeddings.patch_embedding.weight", {E, 3, P, P}, 0.02f, 0.001f);
    add("vit.embeddings.patch_embedding.bias", {E}, 0.01f, 0.0005f);
    add("vit.embeddings.position_embedding.weight", {1 + EDGE * EDGE, E}, 0.05f, 0.001f);
    add("vit.perceive.norm.weight", {E}, 1.0f, 0.001f);
    add("vit.perceive.proj.0.weight", {4 * E, E, 2, 2}, 0.02f, 0.0005f);
    add("vit.perceive.proj.0.bias", {4 * E}, 0.0f, 0.0005f);
    add("vit.perceive.proj.2.weight", {PROJ, 4 * E, 1, 1}, 0.02f, 0.0005f);
    add("vit.perceive.proj.2.bias", {PROJ}, 0.01f, 0.0005f);
    add("vit.perceive.image_newline", {PROJ}, 0.5f, 0.01f);
    const std::string lp = "vit.layers.0.";
    add(lp + "input_layernorm.weight", {E}, 1.0f, 0.001f);
    add(lp + "input_layernorm.bias", {E}, 0.0f, 0.0005f);
    add(lp + "post_attention_layernorm.weight", {E}, 1.0f, 0.001f);
    add(lp + "post_attention_layernorm.bias", {E}, 0.0f, 0.0005f);
    for (const char* n : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"}) {
        add(lp + n + ".weight", {E, E}, 0.02f, 0.0005f);
        add(lp + n + ".bias", {E}, 0.0f, 0.0005f);
    }
    add(lp + "mlp.dense_h_to_4h.weight", {F, E}, 0.02f, 0.0005f);
    add(lp + "mlp.dense_h_to_4h.bias", {F}, 0.0f, 0.0005f);
    add(lp + "mlp.dense_4h_to_h.weight", {E, F}, 0.02f, 0.0005f);
    add(lp + "mlp.dense_4h_to_h.bias", {E}, 0.0f, 0.0005f);
    write_safetensors(dir / "model.safetensors", ts);

    st::ShardIndex index;
    std::string err;
    CHECK(index.open(dir.string(), err), "ShardIndex::open: %s", err.c_str());
    std::vector<uint8_t> mm;
    const bool built = hy4::build_vision_mmproj(meta, index, mm, err);
    CHECK(built, "build_vision_mmproj: %s", err.c_str());
    if (!built) return;

    Mmproj mp;
    CHECK(mp.open(moengine::core::FileRange::of_memory(dir.string() + "/vision-mmproj", mm.data(), mm.size()), err, "hy_v4_flash"),
          "in-memory Mmproj open: %s", err.c_str());
    CHECK(mp.hp().embd == E && mp.hp().ffn == F && mp.hp().layers == 1 && mp.hp().heads == 16 &&
              mp.hp().patch == P && mp.hp().merge == M && mp.hp().proj == PROJ && mp.hp().image_size == EDGE * P,
          "projector hyper-parameters");

    // Mapped tensor layout: patch weight F32, position rows 1.. (row 0 skipped), BF16 block/projector matrices.
    const TensorRef* patch = mp.find("v.patch_embd.weight");
    CHECK(patch && patch->type == 0 && patch->bytes == static_cast<size_t>(E) * 768 * 4, "patch weight F32 shape");
    if (patch) {
        const auto* f = reinterpret_cast<const float*>(patch->data);
        const auto& src = ts[0].bytes;
        uint16_t h0 = 0;
        std::memcpy(&h0, src.data(), 2);
        CHECK(f[0] == st::bf16_to_f32(h0), "patch weight mapped element 0");
    }
    const TensorRef* pos = mp.find("v.position_embd.weight");
    CHECK(pos && pos->type == 0 && pos->bytes == static_cast<size_t>(EDGE * EDGE) * E * 4, "position table F32 shape");
    if (pos) {
        const auto* f = reinterpret_cast<const float*>(pos->data);
        const auto& src = ts[2].bytes;  // [1 + EDGE*EDGE, E]
        const auto src_at = [&](int64_t e) {
            uint16_t h = 0;
            std::memcpy(&h, src.data() + static_cast<size_t>(e) * 2, 2);
            return st::bf16_to_f32(h);
        };
        CHECK(f[0] == src_at(E), "position table skips row 0 (first mapped row is row 1)");
        CHECK(f[E] == src_at(2 * E), "position table row 2");
    }
    const TensorRef* q = mp.find("v.blk.0.attn_q.weight");
    CHECK(q && q->type == 30 && q->bytes == static_cast<size_t>(E * E) * 2, "block q_proj stored BF16 verbatim");
    if (q) CHECK(std::memcmp(q->data, ts[13].bytes.data(), q->bytes) == 0, "block q_proj bytes copied verbatim");
    const TensorRef* w0 = mp.find("mm.0.weight");
    const TensorRef* w2 = mp.find("mm.2.weight");
    const TensorRef* nl = mp.find("v.image_newline");
    CHECK(w0 && w0->type == 0 && w0->bytes == static_cast<size_t>(4 * E) * (4 * E) * 4, "merge conv F32 product layout");
    CHECK(w2 && w2->type == 0 && w2->bytes == static_cast<size_t>(PROJ) * (4 * E) * 4, "1x1 conv F32 product layout");
    CHECK(nl && nl->type == 0 && nl->bytes == static_cast<size_t>(PROJ) * 4, "newline F32");

    // Geometry (HYV4VLImageProcessor smart_resize: factor 32, min 4096 px, max 4096 merged cells).
    Geometry geo;
    geo.patch = P;
    geo.merge = M;
    geo.min_tokens = 4;
    geo.max_tokens = 4096;
    CHECK(fit_size(224, 224, geo).w == 224 && fit_size(224, 224, geo).h == 224, "fit_size 224x224");
    CHECK(fit_size(200, 150, geo).w == 192 && fit_size(200, 150, geo).h == 160, "fit_size 200x150 -> 192x160");
    CHECK(fit_size(4096, 4096, geo).w == 2048 && fit_size(4096, 4096, geo).h == 2048,
          "fit_size 4096x4096 caps at 2048x2048 (4096 merged cells)");

    // Encode a 64 x 64 picture (4 x 4 patches in merge order) through the shared CPU encoder.
    CpuEncoder enc;
    CHECK(enc.init(mp, 2, /*round_bf16=*/true, /*f16_quirks=*/false, err), "CpuEncoder::init: %s", err.c_str());
    const int gx = 4, gy = 4, n = gx * gy;
    std::vector<float> patches(static_cast<size_t>(n) * 768);
    for (size_t i = 0; i < patches.size(); ++i)
        patches[i] = 0.25f * static_cast<float>(static_cast<int>(i % 13) - 6) / 6.0f;
    std::vector<float> out;
    CHECK(enc.encode(patches, {gx * P, gy * P}, out), "CpuEncoder encode 64x64");
    const int cols = gx / 2 + 1, rows = gy / 2;  // merged cols + newline, merged rows
    CHECK(out.size() == static_cast<size_t>(rows * cols) * PROJ, "64x64 gives %d x %d = %d rows of %d", cols, rows,
          cols * rows, static_cast<int>(PROJ));
    bool finite = true;
    for (float v : out) finite = finite && std::isfinite(v);
    CHECK(finite, "encoded rows are finite");
    const auto* nl_f = reinterpret_cast<const float*>(nl->data);
    float nl_diff = 0.0f;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < PROJ; ++c)
            nl_diff = std::max(nl_diff, std::fabs(out[static_cast<size_t>(r * cols + cols - 1) * PROJ + c] - nl_f[c]));
    CHECK(nl_diff == 0.0f, "newline rows equal the projector newline (max diff %.3g)", nl_diff);
    std::vector<float> again;
    CHECK(enc.encode(patches, {gx * P, gy * P}, again) && again == out, "CPU encode is deterministic");

#ifdef MOENGINE_HY4_VISION_TEST_CUDA
    {
        int dev_cnt = 0;
        if (cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0) {
            CudaEncoder genc;
            std::string gerr;
            CHECK(genc.stage(mp, /*pinned=*/false, gerr), "CudaEncoder stage: %s", gerr.c_str());
            CHECK(genc.create(gerr), "CudaEncoder create: %s", gerr.c_str());
            const int merged_toks = (gx / 2) * (gy / 2);
            const size_t need = genc.arena_bytes(merged_toks);
            CHECK(need > 0, "CudaEncoder arena_bytes > 0");
            void* arena = nullptr;
            CHECK(cudaMalloc(&arena, need) == cudaSuccess && arena != nullptr, "cudaMalloc vision arena");
            CHECK(genc.attach(arena, need, merged_toks, gerr), "CudaEncoder attach: %s", gerr.c_str());
            std::vector<float> gout;
            CHECK(genc.encode(patches, {gx * P, gy * P}, gout), "CudaEncoder encode 64x64: %s",
                  genc.last_error().c_str());
            genc.detach();
            cudaFree(arena);

            CHECK(gout.size() == out.size(), "GPU/CPU output size match (%zu vs %zu)", gout.size(), out.size());
            bool gfinite = true;
            double dot = 0.0, na = 0.0, nb = 0.0;
            float max_abs = 0.0f;
            float max_mag = 1e-6f;
            for (size_t i = 0; i < std::min(out.size(), gout.size()); ++i) {
                if (!std::isfinite(gout[i])) gfinite = false;
                max_abs = std::max(max_abs, std::fabs(gout[i] - out[i]));
                max_mag = std::max(max_mag, std::fabs(out[i]));
                dot += static_cast<double>(out[i]) * static_cast<double>(gout[i]);
                na += static_cast<double>(out[i]) * static_cast<double>(out[i]);
                nb += static_cast<double>(gout[i]) * static_cast<double>(gout[i]);
            }
            const float max_rel = max_abs / max_mag;
            const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
            std::printf("hy4flash_vision_cuda_test: GPU vs CPU max_abs=%g max_rel=%g cos_sim=%.8f arena_mib=%.1f\n",
                        max_abs, max_rel, cos_sim, static_cast<double>(need) / double(1ull << 20));
            CHECK(gfinite, "GPU encoded rows are finite");
            CHECK(cos_sim > 0.9999 && max_rel < 2e-2f,
                  "GPU vs CPU vision parity (max_abs=%g max_rel=%g cos_sim=%.8f)", max_abs, max_rel, cos_sim);
        }
    }
#endif

    // A checkpoint without vision_config / with unsupported geometry fails fast instead of building a broken pack.
    hy4::Hy4Meta absent = meta;
    absent.vision.present = false;
    std::vector<uint8_t> bad_out;
    std::string bad_err;
    CHECK(!hy4::build_vision_mmproj(absent, index, bad_out, bad_err) && !bad_err.empty(),
          "no vision_config is refused");
    hy4::Hy4Meta wrong = meta;
    wrong.vision.hidden_size = 1024;
    bad_err.clear();
    CHECK(!hy4::build_vision_mmproj(wrong, index, bad_out, bad_err) && bad_err.find("geometry") != std::string::npos,
          "unsupported geometry is refused: %s", bad_err.c_str());
}

}  // namespace

int main() {
#ifdef MOENGINE_HY4_VISION_TEST_CUDA
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        std::printf("hy4flash_vision_cuda_test: no CUDA device, skipping\n");
        return 77;
    }
#endif
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto nonce = std::random_device{}();
    const fs::path dir = fs::temp_directory_path() /
                         ("hy4flash_vision_test_" + std::to_string(static_cast<long long>(stamp)) + "_" +
                          std::to_string(nonce));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    test_direct_vision(dir);
    fs::remove_all(dir, ec);
    if (g_fail == 0) std::printf("hy4flash_vision_test: ALL PASSED\n");
    else std::fprintf(stderr, "hy4flash_vision_test: %d FAILURE(S)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
