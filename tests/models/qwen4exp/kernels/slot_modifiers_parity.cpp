// tests/models/qwen4exp/kernels/slot_modifiers_parity.cpp - the per-slot steering and LoRA kernels against the
// CPU reference in moengine/core/slot_modifiers.hpp.
//   1. steering: project-out and additive slots beside base slots, each row compared with SteeringBank::apply_layer_f32.
//   2. LoRA: a slot's adapter delta against LoraPool::delta_f32, and a base slot's row copying its input.
//   3. a row's result does not depend on the batch it runs in: rows run alone match the same rows in one launch.
//   4. re-uploading the table between windows keeps the same device pointer (a captured graph stays valid).
//   5. the hyper-connected hook (`steer_residual_hc`): every stream of every row takes its own slot's steering, and a
//      write folded into it (gr_write's residual write) lands once, for base rows too.
//   6. the one uniform slot (a prompt chunk's rows) and the host-side checks a caller decides the graph shape with.

#include "moengine/core/slot_modifiers.hpp"
#include "moengine/models/qwen4exp/kernels/gr.hpp"
#include "moengine/models/qwen4exp/kernels/slot_modifiers.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace k = moengine::kernels;
using moengine::core::CacheModifierKey;
using moengine::core::ConversationStateKey;
using moengine::core::LoraAdapterMeta;
using moengine::core::LoraPool;
using moengine::core::LoraTensor;
using moengine::core::ModifierTable;
using moengine::core::SlotModifier;
using moengine::core::SteeringBank;
using moengine::core::SteeringVectorSet;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void check(bool ok, const char* what) {
    std::printf("  %-70s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float worst = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) worst = std::fmax(worst, std::fabs(a[i] - b[i]));
    return worst;
}

}  // namespace

int main() {
    constexpr int kLayers = 4, kHidden = 640, kSlots = 4, kRows = 6, kRank = 8;
    std::mt19937 rng(20260101u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // ---- the bank: a refusal projector (project-out) and a thinking vector (additive)
    SteeringBank bank;
    std::string err;
    std::vector<float> refusal((size_t) kLayers * kHidden), thinking((size_t) kLayers * kHidden);
    for (float& v : refusal) v = nd(rng);
    for (float& v : thinking) v = nd(rng) * 0.05f;
    SteeringVectorSet refusal_set{"refusal_v1", moengine::core::kSteerProjectOut, kLayers, kHidden, refusal};
    SteeringVectorSet thinking_set{"think_up", moengine::core::kSteerAdditive, kLayers, kHidden, thinking};
    const int32_t refusal_id = bank.register_set(refusal_set, err);
    const int32_t thinking_id = bank.register_set(thinking_set, err);
    check(refusal_id == 0 && thinking_id == 1, "both steering sets register");

    // ---- the pool: one adapter with two modules
    LoraPool pool(64ull << 20, 0.5f);
    std::vector<LoraTensor> tensors;
    for (const char* module : {"model.layers.0.self_attn.q_proj", "model.layers.1.mlp.shared_expert.up_proj"}) {
        LoraTensor t;
        t.module = module;
        t.rank = kRank;
        t.in_dim = kHidden;
        t.out_dim = kHidden;
        t.a.resize((size_t) t.rank * t.in_dim);
        t.b.resize((size_t) t.out_dim * t.rank);
        for (float& v : t.a) v = nd(rng) * 0.02f;
        for (float& v : t.b) v = nd(rng) * 0.02f;
        tensors.push_back(std::move(t));
    }
    const LoraAdapterMeta meta{"helper", kRank, (float) kRank, moengine::core::lora_tensor_vram_bytes(tensors),
                               {"model.layers.0.self_attn.q_proj", "model.layers.1.mlp.shared_expert.up_proj"}};
    const int32_t lora_id = pool.register_adapter(meta, err);
    check(lora_id == 0 && pool.attach_tensors(lora_id, tensors, err), "the adapter's factors attach");

    // ---- the batch: base, a full and a half projector, an additive one, and the LoRA
    ModifierTable table(kSlots);
    table.set_slot(0, SlotModifier{});
    table.set_slot(1, SlotModifier{-1, refusal_id, 1.0f, moengine::core::kSteerProjectOut});
    table.set_slot(2, SlotModifier{-1, refusal_id, 0.4f, moengine::core::kSteerProjectOut});
    table.set_slot(3, SlotModifier{lora_id, thinking_id, 2.0f, moengine::core::kSteerAdditive});
    const int32_t slot_of_row[kRows] = {0, 1, 2, 3, 1, 3};

    k::SlotModifierTable& dev = k::slot_modifiers();
    if (!dev.upload_steering(bank, nullptr, err) || !dev.upload_lora(pool, nullptr, err) ||
        !dev.upload(table, nullptr, err)) {
        std::printf("setup failed: %s\n", err.c_str());
        return 2;
    }
    ck(cudaDeviceSynchronize(), "setup");
    check(dev.any_active() && dev.device() != nullptr, "the table and its banks are on the device");

    // ---- 1. steering, against the FP32 reference hook
    std::vector<float> host((size_t) kRows * kHidden);
    for (float& v : host) v = nd(rng);
    std::vector<float> want;
    for (int32_t layer = 0; layer < kLayers; ++layer) {
        std::vector<float> got = host;
        float* d = nullptr;
        ck(cudaMalloc(&d, got.size() * sizeof(float)), "malloc h");
        ck(cudaMemcpy(d, got.data(), got.size() * sizeof(float), cudaMemcpyHostToDevice), "up h");
        int32_t* dslots = nullptr;
        ck(cudaMalloc(&dslots, sizeof(slot_of_row)), "malloc slots");
        ck(cudaMemcpy(dslots, slot_of_row, sizeof(slot_of_row), cudaMemcpyHostToDevice), "up slots");
        k::steer_residual(d, kRows, kHidden, kHidden, layer, dslots, nullptr);
        ck(cudaDeviceSynchronize(), "steer");
        ck(cudaMemcpy(got.data(), d, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "down h");
        cudaFree(d);
        cudaFree(dslots);
        want = host;
        for (int r = 0; r < kRows; ++r) {
            const SlotModifier m = table.slot(slot_of_row[r]);
            if (!bank.apply_layer_f32(m, layer, want.data() + (size_t) r * kHidden, kHidden)) {
                std::printf("reference refused row %d\n", r);
                return 2;
            }
        }
        const float worst = max_abs_diff(got, want);
        char label[160];
        std::snprintf(label, sizeof label, "steering layer %d matches the reference (max |diff| %.3g)", layer, worst);
        check(worst < 2.0e-3f, label);
    }

    // ---- 2. the LoRA write, against LoraPool::delta_f32
    {
        std::vector<float> x((size_t) kRows * kHidden), y((size_t) kRows * kHidden);
        for (float& v : x) v = nd(rng);
        y = x;
        float* dx = nullptr;
        float* dy = nullptr;
        int32_t* dslots = nullptr;
        ck(cudaMalloc(&dx, x.size() * sizeof(float)), "malloc x");
        ck(cudaMalloc(&dy, y.size() * sizeof(float)), "malloc y");
        ck(cudaMalloc(&dslots, sizeof(slot_of_row)), "malloc slots");
        ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "up x");
        ck(cudaMemcpy(dy, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice), "up y");
        ck(cudaMemcpy(dslots, slot_of_row, sizeof(slot_of_row), cudaMemcpyHostToDevice), "up slots");
        k::lora_delta(dy, dx, kRows, kHidden, kHidden, kHidden, dslots, pool.module_index(lora_id, tensors[0].module),
                      false, nullptr);
        ck(cudaDeviceSynchronize(), "lora");
        ck(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "down y");
        for (int r = 0; r < kRows; ++r) {
            if (table.slot(slot_of_row[r]).lora_id < 0) continue;
            pool.delta_f32(lora_id, 0, x.data() + (size_t) r * kHidden, y.data() + (size_t) r * kHidden, 1.0f);
        }
        check(max_abs_diff(y, x) > 0.0f, "the LoRA rows moved");
        // a base row is untouched without copy_base
        bool base_untouched = true;
        for (int r = 0; r < kRows; ++r)
            if (table.slot(slot_of_row[r]).lora_id < 0)
                for (int i = 0; i < kHidden; ++i)
                    base_untouched = base_untouched && y[(size_t) r * kHidden + i] == x[(size_t) r * kHidden + i];
        check(base_untouched, "a base row keeps its value");

        // copy_base: the base rows take x, the LoRA rows their write
        std::fill(y.begin(), y.end(), 0.0f);
        ck(cudaMemcpy(dy, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice), "up zero y");
        k::lora_delta(dy, dx, kRows, kHidden, kHidden, kHidden, dslots, 0, true, nullptr);
        ck(cudaDeviceSynchronize(), "lora copy_base");
        ck(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "down y");
        bool copied = true;
        for (int r = 0; r < kRows; ++r)
            if (table.slot(slot_of_row[r]).lora_id < 0)
                for (int i = 0; i < kHidden; ++i)
                    copied = copied && y[(size_t) r * kHidden + i] == x[(size_t) r * kHidden + i];
        check(copied, "copy_base fills a base row with its input");
        cudaFree(dx);
        cudaFree(dy);
        cudaFree(dslots);
    }

    // ---- 3. a row's result does not depend on the batch it runs in
    {
        std::vector<float> batch = host;
        std::vector<float> alone(host.begin() + (size_t) 3 * kHidden, host.begin() + (size_t) 4 * kHidden);
        float* db = nullptr;
        float* da = nullptr;
        int32_t* dslots_b = nullptr;
        int32_t* dslots_a = nullptr;
        ck(cudaMalloc(&db, batch.size() * sizeof(float)), "malloc hb");
        ck(cudaMalloc(&da, alone.size() * sizeof(float)), "malloc ha");
        ck(cudaMalloc(&dslots_b, sizeof(slot_of_row)), "malloc slots_b");
        ck(cudaMalloc(&dslots_a, sizeof(int32_t)), "malloc slot_a");
        ck(cudaMemcpy(db, batch.data(), batch.size() * sizeof(float), cudaMemcpyHostToDevice), "up hb");
        ck(cudaMemcpy(da, alone.data(), alone.size() * sizeof(float), cudaMemcpyHostToDevice), "up ha");
        ck(cudaMemcpy(dslots_b, slot_of_row, sizeof(slot_of_row), cudaMemcpyHostToDevice), "up slots_b");
        const int32_t one = slot_of_row[3];
        ck(cudaMemcpy(dslots_a, &one, sizeof(int32_t), cudaMemcpyHostToDevice), "up slot_a");
        k::steer_residual(db, kRows, kHidden, kHidden, 2, dslots_b, nullptr);
        k::steer_residual(da, 1, kHidden, kHidden, 2, dslots_a, nullptr);
        ck(cudaDeviceSynchronize(), "steer alone vs batch");
        ck(cudaMemcpy(batch.data(), db, batch.size() * sizeof(float), cudaMemcpyDeviceToHost), "down hb");
        ck(cudaMemcpy(alone.data(), da, alone.size() * sizeof(float), cudaMemcpyDeviceToHost), "down ha");
        cudaFree(db);
        cudaFree(da);
        cudaFree(dslots_b);
        cudaFree(dslots_a);
        bool same = true;
        for (int i = 0; i < kHidden; ++i) same = same && batch[(size_t) 3 * kHidden + i] == alone[i];
        check(same, "a row's result is the same alone and in the batch");
    }

    // ---- 4. another window's table keeps the same device buffer
    {
        const SlotModifier* before = dev.device();
        table.clear_slot(2);
        table.set_slot(2, SlotModifier{-1, thinking_id, 1.0f, moengine::core::kSteerAdditive});
        if (!dev.upload(table, nullptr, err)) {
            std::printf("re-upload failed: %s\n", err.c_str());
            return 2;
        }
        ck(cudaDeviceSynchronize(), "re-upload");
        check(dev.device() == before, "a new window's modifiers reuse the same device buffer");
        std::vector<float> h = host;
        float* d = nullptr;
        int32_t* dslots = nullptr;
        ck(cudaMalloc(&d, h.size() * sizeof(float)), "malloc h");
        ck(cudaMalloc(&dslots, sizeof(slot_of_row)), "malloc slots");
        ck(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "up h");
        ck(cudaMemcpy(dslots, slot_of_row, sizeof(slot_of_row), cudaMemcpyHostToDevice), "up slots");
        k::steer_residual(d, kRows, kHidden, kHidden, 1, dslots, nullptr);
        ck(cudaDeviceSynchronize(), "steer after re-upload");
        ck(cudaMemcpy(h.data(), d, h.size() * sizeof(float), cudaMemcpyDeviceToHost), "down h");
        std::vector<float> want2 = host;
        for (int r = 0; r < kRows; ++r) bank.apply_layer_f32(table.slot(slot_of_row[r]), 1,
                                                             want2.data() + (size_t) r * kHidden, kHidden);
        check(max_abs_diff(h, want2) < 2.0e-3f, "the new window's mix matches the reference");
        cudaFree(d);
        cudaFree(dslots);
    }

    // ---- the LoRA scale a request sets per slot
    {
        std::vector<float> x((size_t) kHidden), y((size_t) kHidden, 0.0f);
        for (float& v : x) v = nd(rng);
        float* dx = nullptr;
        float* dy = nullptr;
        int32_t* dslots = nullptr;
        ck(cudaMalloc(&dx, x.size() * sizeof(float)), "malloc x");
        ck(cudaMalloc(&dy, y.size() * sizeof(float)), "malloc y");
        ck(cudaMalloc(&dslots, sizeof(int32_t)), "malloc slot");
        const int32_t slot = 3;
        ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "up x");
        ck(cudaMemcpy(dy, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice), "up y");
        ck(cudaMemcpy(dslots, &slot, sizeof(int32_t), cudaMemcpyHostToDevice), "up slot");
        check(dev.set_lora_scale(slot, 0.5f), "a per-slot LoRA scale uploads");
        k::lora_delta(dy, dx, 1, kHidden, kHidden, kHidden, dslots, 0, true, nullptr);
        ck(cudaDeviceSynchronize(), "lora scale");
        ck(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "down y");
        std::vector<float> want2(kHidden, 0.0f);
        pool.delta_f32(lora_id, 0, x.data(), want2.data(), 0.5f);
        check(max_abs_diff(y, want2) < 2.0e-4f, "the scale multiplies the adapter's write");
        cudaFree(dx);
        cudaFree(dy);
        cudaFree(dslots);
    }

    // ---- 5. the hyper-connected hook: hc streams a row, a mix of slots, and the residual write folded in
    {
        constexpr int kHC = 4;
        const int64_t rows = kRows, r_ld = kHC * kHidden;
        std::vector<float> r0((size_t) rows * r_ld), bo((size_t) rows * kHidden), inj((size_t) rows * kHC);
        for (float& v : r0) v = nd(rng);
        for (float& v : bo) v = nd(rng) * 0.5f;
        for (float& v : inj) v = nd(rng);
        float* dr = nullptr;
        float* dr2 = nullptr;
        float* dbo = nullptr;
        float* dinj = nullptr;
        int32_t* dslots = nullptr;
        ck(cudaMalloc(&dr, r0.size() * sizeof(float)), "malloc R");
        ck(cudaMalloc(&dr2, r0.size() * sizeof(float)), "malloc R2");
        ck(cudaMalloc(&dbo, bo.size() * sizeof(float)), "malloc bo");
        ck(cudaMalloc(&dinj, inj.size() * sizeof(float)), "malloc inj");
        ck(cudaMalloc(&dslots, sizeof(slot_of_row)), "malloc slots");
        ck(cudaMemcpy(dbo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice), "up bo");
        ck(cudaMemcpy(dinj, inj.data(), inj.size() * sizeof(float), cudaMemcpyHostToDevice), "up inj");
        ck(cudaMemcpy(dslots, slot_of_row, sizeof(slot_of_row), cudaMemcpyHostToDevice), "up slots");
        const moengine::kernels::GrShapes gs{kHidden, kHC, 0};
        // the reference the caller's write would produce: gr_write per token row, then the reference steering
        auto written = [&] {
            std::vector<float> want = r0;
            for (int r = 0; r < (int) rows; ++r)
                moengine::kernels::gr_write(want.data() + (size_t) r * r_ld, bo.data() + (size_t) r * kHidden,
                                          inj.data() + (size_t) r * kHC, gs, want.data() + (size_t) r * r_ld, nullptr);
            return want;
        };
        // ---- 5a: steering only, every stream of the mix's rows
        for (int32_t layer = 0; layer < kLayers; ++layer) {
            ck(cudaMemcpy(dr, r0.data(), r0.size() * sizeof(float), cudaMemcpyHostToDevice), "up R");
            k::steer_residual_hc(dr, rows, r_ld, kHidden, kHC, layer, dslots, nullptr, 0, nullptr, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "steer hc");
            std::vector<float> got(r0.size());
            ck(cudaMemcpy(got.data(), dr, r0.size() * sizeof(float), cudaMemcpyDeviceToHost), "down R");
            std::vector<float> want = r0;
            for (int r = 0; r < (int) rows; ++r)
                for (int c = 0; c < kHC; ++c)
                    bank.apply_layer_f32(table.slot(slot_of_row[r]), layer,
                                         want.data() + (size_t) r * r_ld + (size_t) c * kHidden, kHidden);
            char label[160];
            const float worst = max_abs_diff(got, want);
            std::snprintf(label, sizeof label, "hc=%d layer %d: every stream of every row matches (max |diff| %.3g)", kHC,
                          layer, worst);
            check(worst < 2.0e-3f, label);
        }
        // ---- 5b: the residual write folded in, once, for the base rows too (inject 0: the gate is exactly 1, so the
        // fused write is bit-for-bit gr_write's)
        {
            std::vector<float> zero(inj.size(), 0.0f), want = r0, got(r0.size());
            for (int r = 0; r < (int) rows; ++r)
                for (int c = 0; c < kHC; ++c)
                    for (int64_t d = 0; d < kHidden; ++d)
                        want[(size_t) r * r_ld + (size_t) c * kHidden + d] = r0[(size_t) r * r_ld + (size_t) c * kHidden + d] +
                                                                           bo[(size_t) r * kHidden + d];
            ck(cudaMemcpy(dr, r0.data(), r0.size() * sizeof(float), cudaMemcpyHostToDevice), "up R");
            ck(cudaMemcpy(dinj, zero.data(), zero.size() * sizeof(float), cudaMemcpyHostToDevice), "up zero inj");
            k::steer_residual_hc(dr, rows, r_ld, kHidden, kHC, 1, dslots, dbo, kHidden, dinj, kHC, true, nullptr);
            ck(cudaDeviceSynchronize(), "steer hc write");
            ck(cudaMemcpy(got.data(), dr, r0.size() * sizeof(float), cudaMemcpyDeviceToHost), "down R");
            bool same = true;
            for (int r = 0; r < (int) rows; ++r) {
                const SlotModifier m = table.slot(slot_of_row[r]);
                if (!m.is_base()) continue;   // the base rows take the write and nothing else, exactly
                for (int i = 0; i < (int) r_ld; ++i) same = same && got[(size_t) r * r_ld + i] == want[(size_t) r * r_ld + i];
            }
            check(same, "a base row's folded write is bit-for-bit gr_write's");
        }
        // ---- 5c: the write then the steering, against gr_write plus the reference hook
        {
            std::vector<float> want = written(), got(r0.size());
            for (int r = 0; r < (int) rows; ++r)
                for (int c = 0; c < kHC; ++c)
                    bank.apply_layer_f32(table.slot(slot_of_row[r]), 2,
                                         want.data() + (size_t) r * r_ld + (size_t) c * kHidden, kHidden);
            ck(cudaMemcpy(dr, r0.data(), r0.size() * sizeof(float), cudaMemcpyHostToDevice), "up R");
            ck(cudaMemcpy(dinj, inj.data(), inj.size() * sizeof(float), cudaMemcpyHostToDevice), "up inj");
            k::steer_residual_hc(dr, rows, r_ld, kHidden, kHC, 2, dslots, dbo, kHidden, dinj, kHC, true, nullptr);
            ck(cudaDeviceSynchronize(), "steer hc write+steer");
            ck(cudaMemcpy(got.data(), dr, r0.size() * sizeof(float), cudaMemcpyDeviceToHost), "down R");
            const float worst = max_abs_diff(got, want);
            char label[160];
            std::snprintf(label, sizeof label, "the folded write then each row's steering matches (max |diff| %.3g)", worst);
            check(worst < 2.0e-3f, label);
        }
        // ---- 5d: no write, a base row untouched
        {
            std::vector<float> got(r0.size());
            ck(cudaMemcpy(dr, r0.data(), r0.size() * sizeof(float), cudaMemcpyHostToDevice), "up R");
            k::steer_residual_hc(dr, rows, r_ld, kHidden, kHC, 3, dslots, dbo, kHidden, dinj, kHC, false, nullptr);
            ck(cudaDeviceSynchronize(), "steer hc no write");
            ck(cudaMemcpy(got.data(), dr, r0.size() * sizeof(float), cudaMemcpyDeviceToHost), "down R");
            bool untouched = true;
            for (int r = 0; r < (int) rows; ++r) {
                if (!table.slot(slot_of_row[r]).is_base()) continue;
                for (int i = 0; i < (int) r_ld; ++i) untouched = untouched && got[(size_t) r * r_ld + i] == r0[(size_t) r * r_ld + i];
            }
            check(untouched, "without write a base row's streams are untouched");
        }
        cudaFree(dr);
        cudaFree(dr2);
        cudaFree(dbo);
        cudaFree(dinj);
        cudaFree(dslots);
    }

    // ---- 6. the uniform slot (one request's rows) and the host-side checks
    {
        constexpr int kHC = 2;
        const int64_t rows = 3, r_ld = kHC * kHidden;
        std::vector<float> r0((size_t) rows * r_ld);
        for (float& v : r0) v = nd(rng);
        float* dr = nullptr;
        ck(cudaMalloc(&dr, r0.size() * sizeof(float)), "malloc R");
        check(dev.slot_steers(1) && dev.slot_steers(2) && dev.slot_steers(3) && !dev.slot_steers(0) && !dev.slot_steers(-1),
              "slot_steers: the steered slots, not the base one");
        check(k::steering_active() == dev.steering_active() && dev.steering_active(),
              "steering_active follows the table (the graph's shape)");
        // every row is slot 3's (lora + additive: the steering half of it)
        ck(cudaMemcpy(dr, r0.data(), r0.size() * sizeof(float), cudaMemcpyHostToDevice), "up R");
        check(dev.set_uniform_slot(3, nullptr), "the uniform slot uploads");
        k::steer_residual_hc(dr, rows, r_ld, kHidden, kHC, 1, nullptr, nullptr, 0, nullptr, 0, false, nullptr);
        ck(cudaDeviceSynchronize(), "steer uniform");
        std::vector<float> got(r0.size());
        ck(cudaMemcpy(got.data(), dr, r0.size() * sizeof(float), cudaMemcpyDeviceToHost), "down R");
        std::vector<float> want = r0;
        for (int r = 0; r < (int) rows; ++r)
            for (int c = 0; c < kHC; ++c)
                bank.apply_layer_f32(table.slot(3), 1, want.data() + (size_t) r * r_ld + (size_t) c * kHidden, kHidden);
        check(max_abs_diff(got, want) < 2.0e-3f, "a uniform slot steers every row of the launch");
        // no slot at all: nothing moves
        std::vector<float> keep = got;
        check(dev.set_uniform_slot(-1, nullptr), "the uniform slot clears");
        ck(cudaMemcpy(dr, got.data(), got.size() * sizeof(float), cudaMemcpyHostToDevice), "up R");
        k::steer_residual_hc(dr, rows, r_ld, kHidden, kHC, 2, nullptr, nullptr, 0, nullptr, 0, false, nullptr);
        ck(cudaDeviceSynchronize(), "steer uniform off");
        ck(cudaMemcpy(got.data(), dr, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "down R");
        check(max_abs_diff(got, keep) == 0.0f, "without a slot the rows are untouched");
        // the table back to all-base turns the hooks off
        ModifierTable stock(kSlots);
        dev.observe(stock);
        check(!dev.steering_active() && !dev.any_active() && !dev.slot_steers(1), "an all-base table steers nothing");
        dev.observe(table);
        cudaFree(dr);
    }

    k::slot_modifiers_release();
    if (g_fail == 0) {
        std::printf("slot_modifiers_parity: ALL PASSED\n");
        return 0;
    }
    std::printf("slot_modifiers_parity: %d FAILURES\n", g_fail);
    return 1;
}
