// tests/kernels/lora_sgmv_parity.cpp - the shared CUDA-graph-safe LoRA SGMV kernel and LoraMirror against a
// double-precision CPU reference.
//
//   1. Real Q/K/V/O geometry from Qwen4-Flash-Next with ranks 8, 16, 64 and 128, mixed base + multiple adapters.
//   2. Base slots, zero request scales and modules absent from an adapter are bitwise untouched.
//   3. A row's result is identical alone and inside a mixed batch (row-position invariance).
//   4. FP32/BF16 activation inputs and outputs, the uniform-slot fallback, and an arbitrary rank above the shared-memory
//      fast path.
//   5. CUDA graph capture/replay: the graph holds the mirror's fixed addresses and replays after the slot table / request
//      scales change, without a recapture.
#include "moengine/core/slot_modifiers.hpp"
#include "moengine/kernels/lora_sgmv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = moengine::kernels;
using moengine::core::LoraAdapterMeta;
using moengine::core::LoraPool;
using moengine::core::LoraTensor;
using moengine::core::ModifierTable;
using moengine::core::SlotModifier;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

uint16_t bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

float bf16_to_float(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::string module_name(int layer, const char* proj) {
    return "model.layers." + std::to_string(layer) + ".self_attn." + proj;
}

const LoraTensor* find_tensor(const std::vector<LoraTensor>& ts, const std::string& name) {
    for (const LoraTensor& t : ts)
        if (t.module == name) return &t;
    return nullptr;
}

void module_dims(const LoraPool& pool, const std::string& mod, int& in_dim, int& out_dim) {
    in_dim = out_dim = 0;
    for (int32_t lid = 0; lid < (int32_t) pool.adapter_count() && in_dim == 0; ++lid) {
        const std::vector<LoraTensor>* ts = pool.tensors(lid);
        if (ts == nullptr) continue;
        if (const LoraTensor* t = find_tensor(*ts, mod)) {
            in_dim = t->in_dim;
            out_dim = t->out_dim;
        }
    }
}

std::vector<double> reference_row(const LoraTensor& t, float adapter_scale, float request_scale,
                                  const std::vector<double>& x, const float* y_base) {
    std::vector<double> ax((size_t) t.rank, 0.0);
    for (int r = 0; r < t.rank; ++r) {
        const float* row = t.a.data() + (size_t) r * (size_t) t.in_dim;
        double acc = 0.0;
        for (int i = 0; i < t.in_dim; ++i) acc += (double) row[i] * x[(size_t) i];
        ax[(size_t) r] = acc;
    }
    std::vector<double> out((size_t) t.out_dim);
    const double s = (double) request_scale * (double) adapter_scale;
    for (int o = 0; o < t.out_dim; ++o) {
        const float* row = t.b.data() + (size_t) o * (size_t) t.rank;
        double delta = 0.0;
        for (int r = 0; r < t.rank; ++r) delta += (double) row[r] * ax[(size_t) r];
        out[(size_t) o] = (double) y_base[o] + s * delta;
    }
    return out;
}

struct ParityResult {
    double max_abs = 0.0, max_rel = 0.0;
};

// Runs `rows` FP32 rows through the kernel and compares every active row with the double reference; base rows are
// checked bitwise against `y0`.
ParityResult run_f32_case(const LoraPool& pool, const ModifierTable& table, const k::LoraMirror& mirror,
                          const std::string& mod, int rows, const int32_t* slots, const std::vector<float>& scales,
                          bool check_base_bitwise, std::vector<float>* out_y = nullptr, int row_seed0 = 0) {
    int in_dim = 0, out_dim = 0;
    module_dims(pool, mod, in_dim, out_dim);
    if (in_dim <= 0 || out_dim <= 0) {
        std::printf("missing module %s\n", mod.c_str());
        std::exit(2);
    }
    const int32_t mid = mirror.module_id(mod);
    std::vector<float> x((size_t) rows * (size_t) in_dim), y0((size_t) rows * (size_t) out_dim),
        y((size_t) rows * (size_t) out_dim);
    for (int r = 0; r < rows; ++r) {
        std::mt19937 rng(2026107u + (unsigned) (row_seed0 + r) * 1000003u + (unsigned) in_dim * 37u +
                         (unsigned) out_dim);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int i = 0; i < in_dim; ++i) x[(size_t) r * in_dim + i] = nd(rng);
        for (int o = 0; o < out_dim; ++o) y0[(size_t) r * out_dim + o] = nd(rng) * 0.1f;
    }
    y = y0;
    float *dx = nullptr, *dy = nullptr;
    int32_t* dslots = nullptr;
    ck(cudaMalloc(&dx, x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&dy, y.size() * sizeof(float)), "malloc y");
    ck(cudaMalloc(&dslots, (size_t) rows * sizeof(int32_t)), "malloc slots");
    ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "up x");
    ck(cudaMemcpy(dy, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice), "up y");
    ck(cudaMemcpy(dslots, slots, (size_t) rows * sizeof(int32_t), cudaMemcpyHostToDevice), "up slots");
    k::lora_sgmv_delta(dy, dx, rows, in_dim, out_dim, in_dim, out_dim, mirror.table(), mirror.slot_scale(),
                       mirror.adapters(), mirror.adapter_count(), mirror.module_count(), mid, -1, dslots, nullptr,
                       k::LoraElem::F32, k::LoraElem::F32, false, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "down y");
    if (out_y != nullptr) *out_y = y;
    ParityResult res;
    for (int r = 0; r < rows; ++r) {
        const int32_t lid = table.slot(slots[r]).lora_id;
        bool base = lid < 0;
        float request_scale = 1.0f;
        if (!base) {
            request_scale = scales.empty() ? 1.0f : scales[(size_t) slots[r]];
            if (request_scale == 0.0f) base = true;
        }
        const LoraTensor* t = nullptr;
        if (!base) {
            const std::vector<LoraTensor>* ts = pool.tensors(lid);
            if (ts != nullptr) t = find_tensor(*ts, mod);
            if (t == nullptr) base = true;
        }
        if (base) {
            if (check_base_bitwise) {
                for (int o = 0; o < out_dim; ++o) {
                    const uint32_t got = *reinterpret_cast<const uint32_t*>(&y[(size_t) r * out_dim + o]);
                    const uint32_t orig = *reinterpret_cast<const uint32_t*>(&y0[(size_t) r * out_dim + o]);
                    if (got != orig) {
                        std::printf("base row %d changed at %d\n", r, o);
                        ++g_fail;
                        break;
                    }
                }
            }
            continue;
        }
        std::vector<double> xr((size_t) in_dim);
        for (int i = 0; i < in_dim; ++i) xr[(size_t) i] = (double) x[(size_t) r * in_dim + i];
        const std::vector<double> want =
            reference_row(*t, pool.adapter_scale(lid), request_scale, xr, y0.data() + (size_t) r * out_dim);
        double row_max = 0.0;
        for (int o = 0; o < out_dim; ++o) row_max = std::max(row_max, std::fabs(want[(size_t) o]));
        for (int o = 0; o < out_dim; ++o) {
            const double got = (double) y[(size_t) r * out_dim + o];
            const double ad = std::fabs(got - want[(size_t) o]);
            res.max_abs = std::max(res.max_abs, ad);
            res.max_rel = std::max(res.max_rel, ad / std::max(1e-6, row_max));
        }
    }
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dslots);
    return res;
}

// One adapter's factors for the four real Qwen4 QSA shapes (optionally only a subset of modules).
void add_adapter(LoraPool& pool, const std::string& name, int32_t rank, float alpha,
                 const std::vector<std::string>& modules, std::mt19937& rng, std::string& err) {
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<LoraTensor> ts;
    std::vector<std::string> targets;
    for (const std::string& mod : modules) {
        int in_dim = 0, out_dim = 0;
        if (mod.find("q_proj") != std::string::npos) {
            in_dim = 2560;
            out_dim = 12288;
        } else if (mod.find("k_proj") != std::string::npos || mod.find("v_proj") != std::string::npos) {
            in_dim = 2560;
            out_dim = 512;
        } else {   // o_proj
            in_dim = 6144;
            out_dim = 2560;
        }
        LoraTensor t;
        t.module = mod;
        t.rank = rank;
        t.in_dim = in_dim;
        t.out_dim = out_dim;
        t.a.resize((size_t) rank * in_dim);
        t.b.resize((size_t) out_dim * rank);
        for (float& v : t.a) v = nd(rng);
        for (float& v : t.b) v = nd(rng);
        ts.push_back(std::move(t));
        targets.push_back(mod);
    }
    LoraAdapterMeta meta;
    meta.name = name;
    meta.rank = rank;
    meta.alpha = alpha;
    meta.vram_bytes = moengine::core::lora_tensor_vram_bytes(ts);
    meta.target_modules = targets;
    const int32_t id = pool.register_adapter(meta, err);
    if (id < 0 || !pool.attach_tensors(id, std::move(ts), err)) {
        std::printf("adapter setup failed: %s\n", err.c_str());
        std::exit(2);
    }
}

void test_arbitrary_rank() {
    LoraPool pool(64ull << 20, 0.5f);
    std::mt19937 rng(77u);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    constexpr int kRank = 1100, kIn = 16, kOut = 12, kRows = 2;
    const std::string mod = module_name(0, "q_proj");
    LoraTensor t;
    t.module = mod;
    t.rank = kRank;
    t.in_dim = kIn;
    t.out_dim = kOut;
    t.a.resize((size_t) kRank * kIn);
    t.b.resize((size_t) kOut * kRank);
    for (float& v : t.a) v = nd(rng);
    for (float& v : t.b) v = nd(rng);
    std::string err;
    const int32_t id = pool.register_adapter({"big", kRank, 2200.0f, moengine::core::lora_tensor_vram_bytes({t}), {mod}}, err);
    if (id < 0 || !pool.attach_tensors(id, {t}, err)) {
        std::printf("big adapter failed: %s\n", err.c_str());
        std::exit(2);
    }
    ModifierTable table(2);
    table.set_slot(0, SlotModifier{});
    table.set_slot(1, SlotModifier{id, -1, 0.0f, 0});
    k::LoraMirror mirror;
    if (!mirror.upload(table, pool, kRows, err)) {
        std::printf("mirror upload failed: %s\n", err.c_str());
        std::exit(2);
    }
    mirror.set_slot_scale(1, 0.5f);
    const int32_t slots[kRows] = {0, 1};
    const std::vector<float> scales = {1.0f, 0.5f};
    const ParityResult r = run_f32_case(pool, table, mirror, mod, kRows, slots, scales, true);
    char label[160];
    std::snprintf(label, sizeof label, "rank 1100 fallback matches double ref (abs %.3g rel %.3g)", r.max_abs, r.max_rel);
    check(r.max_abs < 5e-4 && r.max_rel < 5e-4, label);
    mirror.destroy();
}

}  // namespace

int main() {
    LoraPool pool(512ull << 20, 0.5f);
    std::mt19937 rng(20260107u);
    std::string err;
    const std::vector<std::string> all_mods = {module_name(0, "q_proj"), module_name(0, "k_proj"),
                                               module_name(0, "v_proj"), module_name(0, "o_proj")};
    add_adapter(pool, "r8", 8, 16.0f, all_mods, rng, err);                       // alpha/rank = 2.0
    add_adapter(pool, "r16", 16, 16.0f, all_mods, rng, err);                     // alpha/rank = 1.0
    add_adapter(pool, "r64", 64, 32.0f, all_mods, rng, err);                     // alpha/rank = 0.5
    add_adapter(pool, "r128", 128, 128.0f, {module_name(0, "q_proj"), module_name(0, "o_proj")}, rng, err);
    check(pool.adapter_count() == 4, "four adapters with ranks 8/16/64/128 register");

    constexpr int32_t kSlots = 6;
    ModifierTable table(kSlots);
    table.set_slot(0, SlotModifier{});
    table.set_slot(1, SlotModifier{0, -1, 0.0f, 0});   // r8, request scale 1.0
    table.set_slot(2, SlotModifier{1, -1, 0.0f, 0});   // r16, request scale 0.5
    table.set_slot(3, SlotModifier{0, -1, 0.0f, 0});   // r8, request scale 0.0 (skips)
    table.set_slot(4, SlotModifier{3, -1, 0.0f, 0});   // r128, q/o only; k/v absent
    table.set_slot(5, SlotModifier{2, -1, 0.0f, 0});   // r64, request scale 0.25
    std::vector<float> scales = {1.0f, 1.0f, 0.5f, 0.0f, 1.0f, 0.25f};

    k::LoraMirror mirror;
    if (!mirror.upload(table, pool, 64, err)) {
        std::printf("mirror upload failed: %s\n", err.c_str());
        return 2;
    }
    for (int32_t s = 0; s < kSlots; ++s) mirror.set_slot_scale(s, scales[(size_t) s]);
    ck(cudaDeviceSynchronize(), "setup");
    check(mirror.resident() && mirror.active(), "the mirror uploads its table and factor slabs");
    check(mirror.module_id(module_name(0, "q_proj")) >= 0 && mirror.module_id("model.layers.9.self_attn.q_proj") < 0,
          "canonical module ids resolve from the uploaded adapters");

    // ---- 1. real Q/K/V/O shapes, ranks 8/16/64/128 against the double reference
    std::printf("\n== real shapes and ranks ==\n");
    struct ShapeCase {
        const char* name;
        const char* mod;
        int32_t slot;
        int rows;
        double tolerance;
    };
    const ShapeCase cases[] = {
        {"q_proj rank 8", "q_proj", 1, 2, 5e-4},
        {"k_proj rank 16", "k_proj", 2, 3, 5e-4},
        {"v_proj rank 64", "v_proj", 5, 2, 5e-4},
        {"o_proj rank 128", "o_proj", 4, 2, 5e-4},
    };
    for (const ShapeCase& c : cases) {
        const std::string mod = module_name(0, c.mod);
        std::vector<int32_t> slots((size_t) c.rows, c.slot);
        const ParityResult r =
            run_f32_case(pool, table, mirror, mod, c.rows, slots.data(), scales, true);
        char label[180];
        std::snprintf(label, sizeof label, "%s: max abs %.3g, max rel %.3g vs double reference", c.name, r.max_abs,
                      r.max_rel);
        check(r.max_abs < c.tolerance && r.max_rel < c.tolerance, label);
    }

    // ---- 2. mixed batch: base, zero-scale, module-absent and several adapters; base rows bitwise identical
    std::printf("\n== mixed base + multi-LoRA batch ==\n");
    {
        const std::string kmod = module_name(0, "k_proj");
        const int32_t slots[6] = {0, 1, 2, 3, 4, 5};   // slot 4's r128 adapter has no k_proj; slot 3 scale 0
        std::vector<float> y_mix;
        const ParityResult r = run_f32_case(pool, table, mirror, kmod, 6, slots, scales, true, &y_mix);
        char label[180];
        std::snprintf(label, sizeof label, "mixed batch matches double ref (abs %.3g rel %.3g), base rows bitwise",
                      r.max_abs, r.max_rel);
        check(r.max_abs < 5e-4 && r.max_rel < 5e-4, label);

        // row-position invariance: row 2 alone in a 1-row launch is bitwise the batch's row 2 (and likewise row 5)
        for (const int row : {1, 2, 5}) {
            const int32_t one = slots[row];
            std::vector<float> y_alone;
            (void) run_f32_case(pool, table, mirror, kmod, 1, &one, scales, false, &y_alone, row);
            int in_dim = 0, out_dim = 0;
            module_dims(pool, kmod, in_dim, out_dim);
            bool same = true;
            for (int o = 0; o < out_dim; ++o) {
                const uint32_t a = *reinterpret_cast<const uint32_t*>(&y_alone[(size_t) o]);
                const uint32_t b = *reinterpret_cast<const uint32_t*>(&y_mix[(size_t) row * out_dim + o]);
                if (a != b) same = false;
            }
            char l2[140];
            std::snprintf(l2, sizeof l2, "row %d is bitwise identical alone and in the mixed batch", row);
            check(same, l2);
        }
    }

    // ---- 3. uniform-slot fallback (a prompt / solo call with no per-row map)
    std::printf("\n== uniform slot ==\n");
    {
        const std::string kmod = module_name(0, "k_proj");
        const int rows = 3;
        int in_dim = 0, out_dim = 0;
        module_dims(pool, kmod, in_dim, out_dim);
        std::mt19937 r2(99u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x((size_t) rows * in_dim), y0((size_t) rows * out_dim), y((size_t) rows * out_dim);
        for (float& v : x) v = nd(r2);
        for (float& v : y0) v = nd(r2) * 0.1f;
        y = y0;
        float *dx = nullptr, *dy = nullptr;
        ck(cudaMalloc(&dx, x.size() * sizeof(float)), "u malloc x");
        ck(cudaMalloc(&dy, y.size() * sizeof(float)), "u malloc y");
        ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "u up x");
        ck(cudaMemcpy(dy, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice), "u up y");
        check(mirror.set_uniform_slot(2, nullptr), "uniform slot word uploads");
        ck(cudaDeviceSynchronize(), "uniform sync");
        k::lora_sgmv_delta(dy, dx, rows, in_dim, out_dim, in_dim, out_dim, mirror.table(), mirror.slot_scale(),
                           mirror.adapters(), mirror.adapter_count(), mirror.module_count(),
                           mirror.module_id(kmod), -1, nullptr, mirror.uniform_slot(), k::LoraElem::F32,
                           k::LoraElem::F32, false, nullptr);
        ck(cudaDeviceSynchronize(), "uniform run");
        ck(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "u down y");
        const LoraTensor* t = find_tensor(*pool.tensors(1), kmod);
        double worst = 0.0;
        for (int row = 0; row < rows; ++row) {
            std::vector<double> xr((size_t) in_dim);
            for (int i = 0; i < in_dim; ++i) xr[(size_t) i] = (double) x[(size_t) row * in_dim + i];
            const std::vector<double> want =
                reference_row(*t, pool.adapter_scale(1), scales[2], xr, y0.data() + (size_t) row * out_dim);
            for (int o = 0; o < out_dim; ++o)
                worst = std::max(worst, std::fabs((double) y[(size_t) row * out_dim + o] - want[(size_t) o]));
        }
        char label[140];
        std::snprintf(label, sizeof label, "uniform slot matches double ref (max abs %.3g)", worst);
        check(worst < 5e-4, label);
        // uniform slot 0 (base): nothing changes
        check(mirror.set_uniform_slot(0, nullptr), "uniform base slot uploads");
        ck(cudaDeviceSynchronize(), "uniform base sync");
        cudaMemcpy(dy, y0.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice);
        k::lora_sgmv_delta(dy, dx, rows, in_dim, out_dim, in_dim, out_dim, mirror.table(), mirror.slot_scale(),
                           mirror.adapters(), mirror.adapter_count(), mirror.module_count(), mirror.module_id(kmod),
                           -1, nullptr, mirror.uniform_slot(), k::LoraElem::F32, k::LoraElem::F32, false, nullptr);
        ck(cudaDeviceSynchronize(), "uniform base run");
        ck(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "u base down y");
        bool same = std::memcmp(y.data(), y0.data(), y.size() * sizeof(float)) == 0;
        check(same, "a uniform base slot leaves every row bitwise untouched");
        cudaFree(dx);
        cudaFree(dy);
    }

    // ---- 4. BF16 activation inputs / outputs
    std::printf("\n== BF16 activations ==\n");
    {
        const std::string kmod = module_name(0, "k_proj");
        const int in_dim = 2560, out_dim = 512, rows = 2, slot = 2;
        std::mt19937 r2(123u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> xf((size_t) rows * in_dim), y0((size_t) rows * out_dim), y((size_t) rows * out_dim);
        for (float& v : xf) v = nd(r2);
        for (float& v : y0) v = nd(r2) * 0.1f;
        std::vector<uint16_t> xbf((size_t) rows * in_dim);
        for (size_t i = 0; i < xf.size(); ++i) xbf[i] = bf16_bits(xf[i]);
        uint16_t* dxbf = nullptr;
        float* dy = nullptr;
        int32_t* dslots = nullptr;
        const int32_t slots[rows] = {slot, slot};
        ck(cudaMalloc(&dxbf, xbf.size() * sizeof(uint16_t)), "bf malloc x");
        ck(cudaMalloc(&dy, y0.size() * sizeof(float)), "bf malloc y");
        ck(cudaMalloc(&dslots, sizeof(slots)), "bf malloc slots");
        ck(cudaMemcpy(dxbf, xbf.data(), xbf.size() * 2, cudaMemcpyHostToDevice), "bf up x");
        ck(cudaMemcpy(dy, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice), "bf up y");
        ck(cudaMemcpy(dslots, slots, sizeof(slots), cudaMemcpyHostToDevice), "bf up slots");
        k::lora_sgmv_delta(dy, dxbf, rows, in_dim, out_dim, in_dim, out_dim, mirror.table(), mirror.slot_scale(),
                           mirror.adapters(), mirror.adapter_count(), mirror.module_count(), mirror.module_id(kmod),
                           -1, dslots, nullptr, k::LoraElem::BF16, k::LoraElem::F32, false, nullptr);
        ck(cudaDeviceSynchronize(), "bf bf16->f32");
        ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "bf down y");
        const LoraTensor* t = find_tensor(*pool.tensors(1), kmod);
        double worst = 0.0;
        for (int r = 0; r < rows; ++r) {
            std::vector<double> xr((size_t) in_dim);
            for (int i = 0; i < in_dim; ++i) xr[(size_t) i] = (double) bf16_to_float(xbf[(size_t) r * in_dim + i]);
            const std::vector<double> want =
                reference_row(*t, pool.adapter_scale(1), scales[2], xr, y0.data() + (size_t) r * out_dim);
            for (int o = 0; o < out_dim; ++o)
                worst = std::max(worst, std::fabs((double) y[(size_t) r * out_dim + o] - want[(size_t) o]));
        }
        char label[150];
        std::snprintf(label, sizeof label, "BF16 input -> FP32 output matches double ref (max abs %.3g)", worst);
        check(worst < 5e-4, label);

        // FP32 input -> BF16 output, base rows bitwise untouched and active rows match within bf16 rounding
        const int slot1 = 1, rows1 = 1;
        std::vector<uint16_t> y0bf((size_t) rows1 * out_dim), ybf((size_t) rows1 * out_dim);
        for (float& v : y0) v = nd(r2) * 0.1f;
        for (int o = 0; o < out_dim; ++o) y0bf[(size_t) o] = bf16_bits(y0[(size_t) o]);
        float* dxf = nullptr;
        uint16_t* dybf = nullptr;
        ck(cudaMalloc(&dxf, (size_t) rows1 * in_dim * 4), "bf2 malloc x");
        ck(cudaMalloc(&dybf, y0bf.size() * 2), "bf2 malloc y");
        ck(cudaMemcpy(dxf, xf.data(), (size_t) rows1 * in_dim * 4, cudaMemcpyHostToDevice), "bf2 up x");
        ck(cudaMemcpy(dybf, y0bf.data(), y0bf.size() * 2, cudaMemcpyHostToDevice), "bf2 up y");
        ck(cudaMemcpy(dslots, &slot1, sizeof(int32_t), cudaMemcpyHostToDevice), "bf2 up slots");
        k::lora_sgmv_delta(dybf, dxf, rows1, in_dim, out_dim, in_dim, out_dim, mirror.table(), mirror.slot_scale(),
                           mirror.adapters(), mirror.adapter_count(), mirror.module_count(), mirror.module_id(kmod),
                           -1, dslots, nullptr, k::LoraElem::F32, k::LoraElem::BF16, false, nullptr);
        ck(cudaDeviceSynchronize(), "bf f32->bf16");
        ck(cudaMemcpy(ybf.data(), dybf, ybf.size() * 2, cudaMemcpyDeviceToHost), "bf2 down y");
        const LoraTensor* t1 = find_tensor(*pool.tensors(0), kmod);
        std::vector<double> xr((size_t) in_dim);
        for (int i = 0; i < in_dim; ++i) xr[(size_t) i] = (double) xf[(size_t) i];
        std::vector<float> ybase((size_t) out_dim);
        for (int o = 0; o < out_dim; ++o) ybase[(size_t) o] = bf16_to_float(y0bf[(size_t) o]);
        const std::vector<double> want = reference_row(*t1, pool.adapter_scale(0), scales[1], xr, ybase.data());
        double worst2 = 0.0, maxv = 1.0;
        for (int o = 0; o < out_dim; ++o) {
            maxv = std::max(maxv, std::fabs(want[(size_t) o]));
            worst2 = std::max(worst2, std::fabs((double) bf16_to_float(ybf[(size_t) o]) - want[(size_t) o]));
        }
        std::snprintf(label, sizeof label, "FP32 input -> BF16 output matches double ref (max abs %.3g)",
                      worst2);
        check(worst2 < 0.02 * maxv + 1e-4, label);
        cudaFree(dxbf);
        cudaFree(dy);
        cudaFree(dybf);
        cudaFree(dxf);
        cudaFree(dslots);
    }

    // ---- 5. CUDA graph capture/replay across table and scale changes
    std::printf("\n== CUDA graph capture/replay ==\n");
    {
        const std::string kmod = module_name(0, "k_proj");
        const int rows = 4, in_dim = 2560, out_dim = 512;
        const int32_t mid = mirror.module_id(kmod);
        const int32_t h_slots[rows] = {0, 1, 2, 3};
        cudaStream_t stream = nullptr;
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        check(mirror.set_row_slots(h_slots, rows, stream), "row slots staged");
        ck(cudaStreamSynchronize(stream), "row slots landed");
        std::mt19937 r2(77u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x((size_t) rows * in_dim), y0((size_t) rows * out_dim), y((size_t) rows * out_dim);
        for (float& v : x) v = nd(r2);
        for (float& v : y0) v = nd(r2) * 0.1f;
        y = y0;
        float *dx = nullptr, *dy = nullptr;
        ck(cudaMalloc(&dx, x.size() * 4), "g malloc x");
        ck(cudaMalloc(&dy, y.size() * 4), "g malloc y");
        // capture: row slots device values fixed for the graph; table/scales/factors are read on the card
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        k::lora_sgmv_delta(dy, dx, rows, in_dim, out_dim, in_dim, out_dim, mirror.table(), mirror.slot_scale(),
                           mirror.adapters(), mirror.adapter_count(), mirror.module_count(), mid, -1,
                           mirror.row_slots(), nullptr, k::LoraElem::F32, k::LoraElem::F32, false, stream);
        ck(cudaStreamEndCapture(stream, &graph), "end capture");
        ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        cudaGraphDestroy(graph);

        auto replay_and_check = [&](const ModifierTable& tab, const std::vector<float>& req_scales, const char* what) {
            std::vector<float> yy((size_t) rows * out_dim, 0.0f);
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "g up x");
            ck(cudaMemcpy(dy, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice), "g up y");
            ck(cudaGraphLaunch(exec, stream), "graph launch");
            ck(cudaStreamSynchronize(stream), "graph sync");
            ck(cudaMemcpy(yy.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "g down y");
            double worst = 0.0;
            for (int r = 0; r < rows; ++r) {
                const int32_t lid = tab.slot(h_slots[r]).lora_id;
                if (lid < 0) continue;
                const LoraTensor* t = find_tensor(*pool.tensors(lid), kmod);
                if (t == nullptr) continue;
                std::vector<double> xr((size_t) in_dim);
                for (int i = 0; i < in_dim; ++i) xr[(size_t) i] = (double) x[(size_t) r * in_dim + i];
                const std::vector<double> want =
                    reference_row(*t, pool.adapter_scale(lid), req_scales[(size_t) h_slots[r]], xr, y0.data() + (size_t) r * out_dim);
                for (int o = 0; o < out_dim; ++o)
                    worst = std::max(worst, std::fabs((double) yy[(size_t) r * out_dim + o] - want[(size_t) o]));
            }
            char label[180];
            std::snprintf(label, sizeof label, "%s (max abs %.3g)", what, worst);
            check(worst < 5e-4, label);
        };
        replay_and_check(table, scales, "captured graph replays the initial table");

        // Change the table and per-slot scales in place (same capacity, same mirror pointers), then replay the SAME graph.
        ModifierTable table2(kSlots);
        table2.set_slot(0, SlotModifier{});
        table2.set_slot(1, SlotModifier{2, -1, 0.0f, 0});   // slot 1 now r64
        table2.set_slot(2, SlotModifier{1, -1, 0.0f, 0});   // slot 2 r16
        table2.set_slot(3, SlotModifier{0, -1, 0.0f, 0});   // slot 3 r8
        table2.set_slot(4, SlotModifier{});
        table2.set_slot(5, SlotModifier{});
        std::vector<float> scales2 = {1.0f, 0.75f, 1.25f, 0.5f, 1.0f, 1.0f};
        for (int32_t s = 0; s < kSlots; ++s) mirror.set_slot_scale(s, scales2[(size_t) s]);
        check(mirror.upload_table(table2, err), "a new window uploads its slot table in place");
        replay_and_check(table2, scales2, "same captured graph replays the updated table and scales");

        // Back to all-base: the same graph launches nothing active (all base rows bitwise untouched).
        ModifierTable base(kSlots);
        check(mirror.upload_table(base, err), "the table clears to all base");
        std::vector<float> yy((size_t) rows * out_dim, 0.0f);
        ck(cudaMemcpy(dy, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice), "g base up y");
        ck(cudaGraphLaunch(exec, stream), "base graph launch");
        ck(cudaStreamSynchronize(stream), "base graph sync");
        ck(cudaMemcpy(yy.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "g base down y");
        check(std::memcmp(yy.data(), y0.data(), y0.size() * 4) == 0, "all-base replay leaves every row bitwise untouched");

        cudaGraphExecDestroy(exec);
        cudaStreamDestroy(stream);
        cudaFree(dx);
        cudaFree(dy);
        mirror.set_row_slots(nullptr, 0, nullptr);
    }

    test_arbitrary_rank();
    mirror.destroy();
    if (g_fail == 0) {
        std::printf("\nlora_sgmv_parity: ALL PASSED\n");
        return 0;
    }
    std::printf("\nlora_sgmv_parity: %d FAILURES\n", g_fail);
    return 1;
}
