// src/models/qwen4exp/load/direct_experts.cpp - the routed experts packed into the engine's arena.  See the header.
#include "moengine/models/qwen4exp/load/direct_experts.hpp"

#include "moengine/safetensors/dequant.hpp"
#include "moengine/kernels/cpu/native_expert.hpp"
#include "moengine/kernels/f16_bits.hpp"
#include "moengine/safetensors/quant_pack.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <mutex>

namespace moengine::models::qwen4exp::load {
namespace {

namespace st = moengine::safetensors;
using Binding = moengine::models::qwen4exp::load::TensorBinding;

uint64_t row_bytes_of(int64_t cols, int expert_type = kExpertNvfp4Type) {
    if (expert_type == kExpertBf16Type) return (uint64_t) cols * 2ull;
    if (expert_type == kExpertFp8B128Type) return (uint64_t) ((cols + 127) / 128) * 132ull;
    return st::nvfp4_row_bytes(cols);
}

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

struct Role {
    const Binding* weight = nullptr;
    const Binding* scale = nullptr;    // weight_scale (UE4M3) or weight_scale_inv (F32/BF16)
    const Binding* global = nullptr;   // weight_scale_2 (F32) or weight_global_scale (compressed-tensors)
    int64_t rows = 0, cols = 0;
    int64_t fused_expert = -1;         // >= 0: `weight` is [experts, rows, cols] and this expert's slice is read
    uint64_t fused_elem_offset = 0;    // elements into the fused slice (up half of gate_up_proj)
    bool global_inverted = false;
    enum class Kind { Nvfp4, Fp8Block, Float } kind = Kind::Nvfp4;
};

bool read_scales_f32(const SafetensorsSource& src, const Binding& b, std::vector<float>& out, std::string& err) {
    std::vector<uint8_t> raw((size_t) b.nbytes);
    if (!src.stream(b, raw.data(), b.nbytes, err)) return false;
    const int64_t elem = b.dtype == st::Dtype::F32 ? 4 : b.dtype == st::Dtype::BF16 || b.dtype == st::Dtype::F16 ? 2 : 0;
    if (elem == 0) { err = "a scale tensor that is neither F32 nor BF16"; return false; }
    out.resize(raw.size() / (size_t) elem);
    for (size_t i = 0; i < out.size(); ++i) {
        if (elem == 4) {
            std::memcpy(&out[i], raw.data() + i * 4, 4);
        } else {
            uint16_t h;
            std::memcpy(&h, raw.data() + i * 2, 2);
            out[i] = b.dtype == st::Dtype::BF16 ? st::bf16_to_f32(h) : kernels::f32_from_f16(h);
        }
    }
    return true;
}

// One role's matrix into the blob's slice.
bool pack_role(const SafetensorsSource& src, const Role& r, uint8_t* dst, float& tail, int expert_type,
               std::string& err) {
    if (r.kind == Role::Kind::Nvfp4) {
        if (r.scale == nullptr) { err = "an NVFP4 expert without its scale"; return false; }
        std::vector<uint8_t> codes((size_t) (r.rows * r.cols / 2)), scales((size_t) (r.rows * r.cols / st::kNvfp4Sub));
        if (!src.stream_rows(*r.weight, 0, r.rows, codes.data(), err)) return false;
        if (!src.stream_rows(*r.scale, 0, r.rows, scales.data(), err)) return false;
        for (int64_t row = 0; row < r.rows; ++row)
            st::nvfp4_repack_row(codes.data() + (size_t) row * (size_t) (r.cols / 2),
                                 scales.data() + (size_t) row * (size_t) (r.cols / st::kNvfp4Sub), r.cols,
                                 dst + (uint64_t) row * row_bytes_of(r.cols, expert_type));
        std::vector<float> g;
        if (r.global == nullptr || !read_scales_f32(src, *r.global, g, err) || g.empty()) {
            if (err.empty()) err = "an NVFP4 expert without its global scale";
            return false;
        }
        if (!st::canonicalize_global_scale(g[0], r.global_inverted, tail, err)) return false;
        if (!std::isfinite(tail) || tail <= 0.0f) { err = "an NVFP4 expert's global scale is not finite and positive"; return false; }
        return true;
    }
    if (r.kind == Role::Kind::Float) {
        const uint64_t elems = (uint64_t) r.rows * (uint64_t) r.cols;
        const uint64_t elem_bytes = r.weight->dtype == st::Dtype::F32 ? 4ull : 2ull;
        const uint64_t raw_bytes = elems * elem_bytes;
        uint64_t slice_off = 0;
        if (r.fused_expert >= 0) {
            const uint64_t per_expert_elems = (uint64_t) r.weight->shape[1] * (uint64_t) r.weight->shape[2];
            slice_off = ((uint64_t) r.fused_expert * per_expert_elems + r.fused_elem_offset) * elem_bytes;
        }
        if (r.weight->dtype == st::Dtype::BF16) {
            // Bit-exact direct copy into the BF16 expert arena (zero PTQ, zero float roundtrip).
            if (r.fused_expert >= 0) {
                if (!src.stream_slice(*r.weight, slice_off, raw_bytes, dst, err)) return false;
            } else {
                if (!src.stream_rows(*r.weight, 0, r.rows, dst, err)) return false;
            }
            tail = 1.0f;
            return true;
        }
        std::vector<uint8_t> raw((size_t) raw_bytes);
        if (r.fused_expert >= 0) {
            if (!src.stream_slice(*r.weight, slice_off, raw_bytes, raw.data(), err)) return false;
        } else {
            if (!src.stream_rows(*r.weight, 0, r.rows, raw.data(), err)) return false;
        }
        auto* out16 = reinterpret_cast<uint16_t*>(dst);
        if (r.weight->dtype == st::Dtype::F32) {
            for (uint64_t i = 0; i < elems; ++i) {
                float v = 0.0f;
                std::memcpy(&v, raw.data() + i * 4, 4);
                out16[i] = f32_to_bf16_rne(v);
            }
        } else if (r.weight->dtype == st::Dtype::F16) {
            for (uint64_t i = 0; i < elems; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, raw.data() + i * 2, 2);
                out16[i] = f32_to_bf16_rne(kernels::f32_from_f16(h));
            }
        } else {
            err = "direct_experts: unsupported floating-point expert dtype";
            return false;
        }
        tail = 1.0f;
        return true;
    }
    // block FP8 (128 x 128) -> bit-exact repack into block_fp8_b128 ({float d; uint8_t qs[128];}, 132 B per 128 values)
    const int64_t bm = (r.rows + 127) / 128, bn = (r.cols + 127) / 128;
    std::vector<uint8_t> codes((size_t) (r.rows * r.cols));
    if (!src.stream_rows(*r.weight, 0, r.rows, codes.data(), err)) return false;
    std::vector<float> sc;
    if (r.scale == nullptr || !read_scales_f32(src, *r.scale, sc, err)) return false;
    if ((int64_t) sc.size() != bm * bn) { err = "a block FP8 expert's scale is not one a 128 x 128 block"; return false; }
    const uint64_t rb = row_bytes_of(r.cols, kExpertFp8B128Type);
    for (int64_t row = 0; row < r.rows; ++row) {
        const uint8_t* src_row = codes.data() + (size_t) row * (size_t) r.cols;
        uint8_t* dst_row = dst + (uint64_t) row * rb;
        const int64_t sb_r = row / 128;
        for (int64_t cb = 0; cb < bn; ++cb) {
            uint8_t* blk = dst_row + (uint64_t) cb * 132ull;
            const float d = sc[(size_t) (sb_r * bn + cb)];
            std::memcpy(blk, &d, sizeof(float));
            const int64_t c0 = cb * 128;
            const int64_t n = std::min<int64_t>(128, r.cols - c0);
            std::memcpy(blk + 4, src_row + c0, (size_t) n);
            if (n < 128) std::memset(blk + 4 + n, 0, (size_t) (128 - n));
        }
    }
    tail = 1.0f;
    return true;
}

}  // namespace

int direct_expert_type_for_dir(const std::string& dir) {
    SafetensorsSource src;
    std::string err;
    if (!src.open_and_bind(dir, err)) return kExpertNvfp4Type;
    // Probe across all layers (not just layer 0, which may be dense in hybrid checkpoints), covering both
    // per-expert 2-D tensors and fused 3-D tensors (`mlp.experts.gate_up_proj` / `down_proj`).
    for (const Binding& b : src.bindings()) {
        if (b.is_scale) continue;
        if (b.hf.role != TensorRole::LayerExpert && b.hf.role != TensorRole::LayerExpertFused) continue;
        if (b.kind == st::ModuleWeightKind::Fp8Block128) return kExpertFp8B128Type;
        if (b.kind == st::ModuleWeightKind::DenseBF16 || b.kind == st::ModuleWeightKind::DenseF16 ||
            b.kind == st::ModuleWeightKind::DenseF32) {
            return kExpertBf16Type;
        }
        if (b.kind == st::ModuleWeightKind::Nvfp4) return kExpertNvfp4Type;
    }
    return kExpertNvfp4Type;
}

uint64_t direct_expert_blob_bytes(const DirectMeta& meta, int expert_type) {
    const int64_t h = meta.hidden, f = meta.moe_ff;
    const uint64_t tail = expert_type == kExpertNvfp4Type ? (uint64_t) kernels::cpu::kNvfp4Tail : 0ull;
    return 2 * (uint64_t) f * row_bytes_of(h, expert_type) + (uint64_t) h * row_bytes_of(f, expert_type) + tail;
}

uint64_t direct_expert_arena_bytes(const DirectMeta& meta, int expert_type) {
    const uint64_t blob = direct_expert_blob_bytes(meta, expert_type);
    return (uint64_t) meta.layers * (uint64_t) meta.experts * blob + blob;
}

std::vector<uint64_t> direct_expert_layer_bounds(const DirectMeta& meta, int expert_type) {
    const uint64_t layer_bytes = (uint64_t) meta.experts * direct_expert_blob_bytes(meta, expert_type);
    std::vector<uint64_t> bounds;
    for (int64_t l = 0; l < meta.layers; ++l) bounds.push_back((uint64_t) l * layer_bytes);
    bounds.push_back((uint64_t) meta.layers * layer_bytes);
    return bounds;
}

std::string direct_expert_layout_text(const DirectMeta& meta, int expert_type) {
    const uint64_t blob = direct_expert_blob_bytes(meta, expert_type);
    const uint64_t layer_bytes = (uint64_t) meta.experts * blob;
    const uint64_t total = (uint64_t) meta.layers * layer_bytes;
    std::string text = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert " + std::to_string(meta.experts) +
                       ", total " + std::to_string(total) + ")\n";
    for (int64_t l = 0; l < meta.layers; ++l)
        text += std::to_string(l) + " " + std::to_string(expert_type) + " " + std::to_string(expert_type) +
                " " + std::to_string((uint64_t) l * layer_bytes) + " " + std::to_string(blob) + "\n";
    return text;
}

bool build_direct_experts(const SafetensorsSource& src, const DirectMeta& meta, uint8_t* arena, uint64_t arena_bytes,
                          int threads, DirectExpertsReport& report, std::string& err) {
    report = DirectExpertsReport{};
    // one entry per (layer, expert), resolved by name once
    const std::string prefix = "model.language_model.layers.";
    struct Unit {
        int64_t layer = 0, expert = 0;
        Role roles[3];
    };
    std::vector<Unit> units;
    units.reserve((size_t) (meta.layers * meta.experts));
    bool fp8 = false, nvfp4 = false, bf16 = false;
    for (int64_t l = 0; l < meta.layers; ++l) {
        const std::string lp = prefix + std::to_string(l) + ".mlp.experts.";
        const Binding* fu = src.find(lp + "gate_up_proj");
        const Binding* fd = src.find(lp + "down_proj");
        if ((fu != nullptr) != (fd != nullptr)) {
            err = "layer " + std::to_string(l) + " has one of mlp.experts.gate_up_proj / down_proj and not the other";
            return false;
        }
        const bool fused = fu != nullptr;
        if (fused) {
            const auto fused_kind = [&](const Binding* b, const char* what) -> bool {
                if (b->kind != st::ModuleWeightKind::DenseBF16 && b->kind != st::ModuleWeightKind::DenseF16 &&
                    b->kind != st::ModuleWeightKind::DenseF32) {
                    err = b->name + " is " + st::module_weight_kind_name(b->kind) +
                          "; the direct loader reads fused experts from BF16/F16/F32 tensors";
                    return false;
                }
                if (b->shape.size() != 3) {
                    err = b->name + " is not a 3-D [experts, rows, cols] tensor";
                    return false;
                }
                (void) what;
                return true;
            };
            if (!fused_kind(fu, "gate_up_proj") || !fused_kind(fd, "down_proj")) return false;
            if (fu->shape[0] != meta.experts || fd->shape[0] != meta.experts ||
                fu->shape[1] != 2 * meta.moe_ff || fu->shape[2] != meta.hidden || fd->shape[1] != meta.hidden ||
                fd->shape[2] != meta.moe_ff) {
                err = lp + "gate_up_proj/down_proj shapes do not match the config's " + std::to_string(meta.experts) +
                      " experts of " + std::to_string(meta.moe_ff) + " x " + std::to_string(meta.hidden);
                return false;
            }
        }
        for (int64_t e = 0; e < meta.experts; ++e) {
            Unit u;
            u.layer = l;
            u.expert = e;
            static const char* kRoles[3] = {"gate_proj", "up_proj", "down_proj"};
            for (int r = 0; r < 3; ++r) {
                Role& role = u.roles[r];
                if (fused) {
                    role.weight = r == 2 ? fd : fu;
                    role.rows = r == 2 ? meta.hidden : meta.moe_ff;
                    role.cols = r == 2 ? meta.moe_ff : meta.hidden;
                    role.fused_expert = e;
                    role.fused_elem_offset = r == 1 ? (uint64_t) meta.moe_ff * (uint64_t) meta.hidden : 0;
                    role.kind = Role::Kind::Float;
                    bf16 = true;
                } else {
                    const std::string n = lp + std::to_string(e) + "." + kRoles[r];
                    const Binding* w = src.find_module_weight(n);
                    if (w == nullptr) {
                        err = "the checkpoint lacks " + n + ".weight" + (r == 0 ? " (or .weight_packed)" : "");
                        return false;
                    }
                    role.weight = w;
                    if (w->shape.size() != 2) {
                        err = w->name + ": an expert matrix is not 2-D";
                        return false;
                    }
                    role.rows = (int64_t) w->shape[0];
                    role.cols = src.weight_cols(*w);
                    role.global_inverted = w->global_scale_is_inverted;
                    if (w->kind == st::ModuleWeightKind::Nvfp4) {
                        role.kind = Role::Kind::Nvfp4;
                        role.scale = src.find(w->weight_scale);
                        role.global = src.find(w->global_scale);
                        nvfp4 = true;
                    } else if (w->kind == st::ModuleWeightKind::Fp8Block128) {
                        role.kind = Role::Kind::Fp8Block;
                        role.scale = src.find(w->weight_scale);
                        fp8 = true;
                    } else if (w->kind == st::ModuleWeightKind::DenseBF16 ||
                               w->kind == st::ModuleWeightKind::DenseF16 ||
                               w->kind == st::ModuleWeightKind::DenseF32) {
                        role.kind = Role::Kind::Float;
                        bf16 = true;
                    } else {
                        err = "the checkpoint's experts are stored as " +
                              std::string(st::module_weight_kind_name(w->kind)) +
                              ", which the direct loader does not pack (NVFP4, block FP8 and BF16 are)";
                        return false;
                    }
                }
                if (role.kind == Role::Kind::Float) {
                    if (role.rows % 8 || role.cols % 64) {
                        err = (role.weight ? role.weight->name : lp) + ": a BF16 expert matrix of " +
                              std::to_string(role.rows) + " x " + std::to_string(role.cols) +
                              " is not aligned to BF16 kernel widths";
                        return false;
                    }
                } else if (role.rows % 128 || role.cols % 64) {
                    err = (role.weight ? role.weight->name : lp) + ": a matrix of " + std::to_string(role.rows) +
                          " x " + std::to_string(role.cols) + " is not whole NVFP4 blocks";
                    return false;
                }
            }
            units.push_back(std::move(u));
        }
    }
    if ((int) fp8 + (int) nvfp4 + (int) bf16 > 1) {
        err = "the checkpoint mixes NVFP4, block FP8, and BF16 experts in one model";
        return false;
    }
    const int target_type = fp8 ? kExpertFp8B128Type : bf16 ? kExpertBf16Type : kExpertNvfp4Type;
    const uint64_t blob = direct_expert_blob_bytes(meta, target_type);
    const uint64_t total = (uint64_t) meta.layers * (uint64_t) meta.experts * blob;
    if (arena == nullptr || arena_bytes < total) {
        err = "the expert arena holds " + std::to_string(arena_bytes) + " B, the experts need " + std::to_string(total);
        return false;
    }
    report.expert_type = target_type;
    report.fp8_source = fp8;
    report.bf16_source = bf16;

    const auto t0 = std::chrono::steady_clock::now();
    const int workers = std::max(1, std::min<int>(threads, (int) units.size()));
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::string first_err;
    std::mutex err_mutex;
    auto work = [&] {
        while (!failed.load()) {
            const size_t i = next.fetch_add(1);
            if (i >= units.size()) return;
            const Unit& u = units[i];
            uint8_t* dst = arena + ((uint64_t) u.layer * (uint64_t) meta.experts + (uint64_t) u.expert) * blob;
            float tails[3] = {0.0f, 0.0f, 0.0f};
            std::string e;
            uint8_t* at = dst;
            for (int r = 0; r < 3 && !failed.load(); ++r) {
                if (!pack_role(src, u.roles[r], at, tails[r], target_type, e)) {
                    std::lock_guard<std::mutex> lock(err_mutex);
                    if (first_err.empty()) first_err = "layer " + std::to_string(u.layer) + " expert " +
                                                       std::to_string(u.expert) + ": " + e;
                    failed.store(true);
                    return;
                }
                at += (uint64_t) u.roles[r].rows * row_bytes_of(u.roles[r].cols, target_type);
            }
            if (target_type == kExpertNvfp4Type) {
                std::memcpy(dst + (blob - kernels::cpu::kNvfp4Tail), tails, 3 * sizeof(float));
                const float zero = 0.0f;
                std::memcpy(dst + blob - 4, &zero, 4);
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < workers; ++i) pool.emplace_back(work);
    work();
    for (std::thread& t : pool) t.join();
    if (failed.load()) {
        err = first_err.empty() ? "the expert pack failed" : first_err;
        return false;
    }
    report.experts = (int64_t) units.size();
    report.rows = (uint64_t) units.size() * (uint64_t) (meta.moe_ff * 2 + meta.hidden);
    report.bytes = total;
    report.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace moengine::models::qwen4exp::load
