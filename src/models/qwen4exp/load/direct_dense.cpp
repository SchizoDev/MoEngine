// src/models/qwen4exp/load/direct_dense.cpp - the checkpoint's dense tensors in the engine's forms.  See the header.
#include "moengine/models/qwen4exp/load/direct_dense.hpp"

#include "moengine/safetensors/dequant.hpp"
#include "moengine/kernels/f16_bits.hpp"
#include "moengine/safetensors/quant_pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

namespace moengine::models::qwen4exp::load {
namespace {

namespace st = moengine::safetensors;
using Binding = moengine::models::qwen4exp::load::TensorBinding;

constexpr uint64_t kAlign = 64;
constexpr int64_t kQ6KBlock = 256;
constexpr uint64_t kQ6KBytes = 210;

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// ---- the checkpoint's storage, decoded to values a row at a time
struct Quant {
    enum class Kind : uint8_t { BF16, F16, F32, Fp8Block, Fp8, Fp8Channel, Mxfp8, Nvfp4 } kind = Kind::BF16;
    int64_t cols = 0;
    bool global_inverted = false;
};

class Rows {
public:
    Rows(const SafetensorsSource& src, Quant q, const Binding& w, const Binding* s,
         const Binding* s2)
        : src_(src), q_(q), w_(w), s_(s), s2_(s2) {}

    bool decode(int64_t row0, int64_t rows, float* out, std::string& err) const {
        const int64_t cols = q_.cols, n = rows * cols;
        switch (q_.kind) {
            case Quant::Kind::BF16:
            case Quant::Kind::F16:
            case Quant::Kind::F32: {
                const int64_t width = q_.kind == Quant::Kind::F32 ? 4 : 2;
                raw_.resize((size_t) (n * width));
                if (w_.shape.size() == 1) {
                    if (!src_.stream(w_, raw_.data(), raw_.size(), err)) return false;
                } else {
                    if (!src_.stream_rows(w_, row0, rows, raw_.data(), err)) return false;
                }
                for (int64_t i = 0; i < n; ++i) {
                    if (width == 4) std::memcpy(&out[i], raw_.data() + i * 4, 4);
                    else {
                        uint16_t h;
                        std::memcpy(&h, raw_.data() + i * 2, 2);
                        out[i] = q_.kind == Quant::Kind::BF16 ? st::bf16_to_f32(h) : kernels::f32_from_f16(h);
                    }
                }
                return true;
            }
            case Quant::Kind::Fp8Block: {
                if (s_ == nullptr) { err = "a block FP8 tensor without its scale"; return false; }
                const int64_t blocks = (cols + 127) / 128;
                std::vector<uint8_t> codes((size_t) n);
                if (!src_.stream_rows(w_, row0, rows, codes.data(), err)) return false;
                const int64_t sr0 = row0 / 128, sr1 = (row0 + rows + 127) / 128;
                std::vector<float> sc;
                if (s_->shape.size() >= 2) {
                    if (!read_values(*s_, sr0, sr1 - sr0, sc, err)) return false;
                } else {
                    if (!read_all_values(*s_, sc, err)) return false;
                    if ((int64_t) sc.size() < sr1 * blocks) { err = "a block FP8 scale is shorter than its blocks"; return false; }
                }
                if (s_->shape.size() >= 2 && (int64_t) sc.size() < (sr1 - sr0) * blocks) {
                    err = "a block FP8 scale is not one a 128 x 128 block";
                    return false;
                }
                for (int64_t r = 0; r < rows; ++r) {
                    const int64_t sr = s_->shape.size() >= 2 ? (row0 + r) / 128 - sr0 : (row0 + r) / 128;
                    for (int64_t c = 0; c < cols; ++c)
                        out[r * cols + c] = moengine::e4m3_to_fp32(codes[(size_t) (r * cols + c)]) *
                                            sc[(size_t) (sr * blocks + c / 128)];
                }
                return true;
            }
            case Quant::Kind::Fp8: {
                if (s_ == nullptr) { err = "an FP8 tensor without its scale"; return false; }
                float s = 1.0f;
                if (!read_scalar(*s_, s, err)) return false;
                std::vector<uint8_t> codes((size_t) n);
                if (!src_.stream_rows(w_, row0, rows, codes.data(), err)) return false;
                for (int64_t i = 0; i < n; ++i) out[i] = moengine::e4m3_to_fp32(codes[(size_t) i]) * s;
                return true;
            }
            case Quant::Kind::Fp8Channel: {
                if (s_ == nullptr) { err = "an FP8 tensor without its row scale"; return false; }
                std::vector<float> sc;
                if (!read_values(*s_, row0, rows, sc, err)) return false;
                if ((int64_t) sc.size() < rows) { err = "an FP8 tensor's row scale is shorter than its rows"; return false; }
                std::vector<uint8_t> codes((size_t) n);
                if (!src_.stream_rows(w_, row0, rows, codes.data(), err)) return false;
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t c = 0; c < cols; ++c)
                        out[r * cols + c] = moengine::e4m3_to_fp32(codes[(size_t) (r * cols + c)]) * sc[(size_t) r];
                return true;
            }
            case Quant::Kind::Mxfp8: {
                if (s_ == nullptr) { err = "an MXFP8 tensor without its scale"; return false; }
                const int64_t groups = (cols + 31) / 32;
                std::vector<uint8_t> codes((size_t) n), exps((size_t) (rows * groups));
                if (!src_.stream_rows(w_, row0, rows, codes.data(), err)) return false;
                if (!src_.stream_rows(*s_, row0, rows, exps.data(), err)) return false;
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t c = 0; c < cols; ++c)
                        out[r * cols + c] = moengine::e4m3_to_fp32(codes[(size_t) (r * cols + c)]) *
                                            std::exp2((float) exps[(size_t) (r * groups + c / 32)] - 127.0f);
                return true;
            }
            case Quant::Kind::Nvfp4: {
                if (s_ == nullptr || s2_ == nullptr) { err = "an NVFP4 tensor without its scales"; return false; }
                static const float kE2M1[16] = {0.f,  .5f,  1.f,  1.5f, 2.f,  3.f,  4.f,  6.f,
                                                -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
                const int64_t groups = (cols + 15) / 16;
                std::vector<uint8_t> codes((size_t) (rows * cols / 2)), sc((size_t) (rows * groups));
                if (!src_.stream_rows(w_, row0, rows, codes.data(), err)) return false;
                if (!src_.stream_rows(*s_, row0, rows, sc.data(), err)) return false;
                float raw_global = 0.0f;
                if (!read_scalar(*s2_, raw_global, err)) return false;
                float global = 0.0f;
                if (!st::canonicalize_global_scale(raw_global, q_.global_inverted, global, err)) return false;
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t c = 0; c < cols; ++c) {
                        const uint8_t byte = codes[(size_t) (r * cols / 2 + c / 2)];
                        const uint8_t nib = (c & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 0xF);
                        // ModelOpt stores the E4M3 sub-block scale halved: the block scale is twice the code
                        const float sub = moengine::ue4m3_to_fp32_half(sc[(size_t) (r * groups + c / 16)]) * 2.0f;
                        out[r * cols + c] = kE2M1[nib] * sub * global;
                    }
                return true;
            }
        }
        err = "a checkpoint storage the dense reader has no decoder for";
        return false;
    }

private:
    const SafetensorsSource& src_;
    Quant q_;
    const Binding& w_;
    const Binding* s_ = nullptr;
    const Binding* s2_ = nullptr;
    mutable std::vector<uint8_t> raw_;

    static int64_t elem_bytes(const Binding& b) {
        return b.dtype == st::Dtype::F32 ? 4 : b.dtype == st::Dtype::BF16 || b.dtype == st::Dtype::F16 ? 2 : 0;
    }

    /// `rows` rows (each `rows` elements of the tensor's own row width) from `row0` as floats; a scalar (shape empty)
    /// is read whole.
    bool read_values(const Binding& b, int64_t row0, int64_t rows, std::vector<float>& out, std::string& err) const {
        const int64_t elem = elem_bytes(b);
        if (elem == 0) { err = "'" + b.name + "' is neither F32, BF16 nor F16"; return false; }
        std::vector<uint8_t> raw;
        if (b.shape.empty()) {
            if (!src_.stream(b, raw, err)) return false;
        } else {
            if (row0 < 0 || rows < 0 || b.shape[0] < row0 + rows) {
                err = "safetensors source: '" + b.name + "' has no rows [" + std::to_string(row0) + ", " +
                      std::to_string(row0 + rows) + ")";
                return false;
            }
            if (b.nbytes % (uint64_t) b.shape[0] != 0) {
                err = "safetensors source: '" + b.name + "' does not divide into whole rows";
                return false;
            }
            const uint64_t row_bytes = b.nbytes / (uint64_t) b.shape[0];
            raw.resize((size_t) ((uint64_t) rows * row_bytes));
            if (rows > 0 && !src_.stream_rows(b, row0, rows, raw.data(), err)) return false;
        }
        decode_values(b, raw, out);
        return true;
    }

    bool read_all_values(const Binding& b, std::vector<float>& out, std::string& err) const {
        const int64_t elem = elem_bytes(b);
        if (elem == 0) { err = "'" + b.name + "' is neither F32, BF16 nor F16"; return false; }
        std::vector<uint8_t> raw;
        if (!src_.stream(b, raw, err)) return false;
        decode_values(b, raw, out);
        return true;
    }

    void decode_values(const Binding& b, const std::vector<uint8_t>& raw, std::vector<float>& out) const {
        const int64_t elem = elem_bytes(b);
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
    }

    bool read_scalar(const Binding& b, float& out, std::string& err) const {
        std::vector<float> v;
        if (!read_all_values(b, v, err)) return false;
        if (v.empty()) { err = "a scale tensor '" + b.name + "' is empty"; return false; }
        out = v[0];
        return true;
    }

public:
    /// Bit-exact repack of Fp8Block or Fp8 (per-tensor) rows into block_fp8_b128 ({float d; uint8_t qs[128];}, 132 B per 128 cols).
    bool repack_fp8_b128(int64_t row0, int64_t rows, const std::vector<int64_t>* row_perm_vec,
                         const std::vector<int64_t>* col_perm_vec, uint8_t* dst, std::string& err) const {
        if (s_ == nullptr) { err = w_.name + ": FP8 dense tensor missing scale"; return false; }
        const int64_t cols = q_.cols;
        const int64_t bn = (cols + 127) / 128;
        const uint64_t rb = (uint64_t) bn * 132ull;
        const int64_t src_rows = row_perm_vec ? (int64_t) w_.shape[0] : rows;
        const int64_t src_row0 = row_perm_vec ? 0 : row0;
        std::vector<uint8_t> codes((size_t) (src_rows * cols));
        if (!src_.stream_rows(w_, src_row0, src_rows, codes.data(), err)) return false;
        std::vector<float> sc;
        float scalar_s = 1.0f;
        int64_t sr0 = 0;
        if (q_.kind == Quant::Kind::Fp8) {
            if (!read_scalar(*s_, scalar_s, err)) return false;
            if (!std::isfinite(scalar_s)) { err = w_.name + ": non-finite FP8 scale"; return false; }
        } else if (q_.kind == Quant::Kind::Fp8Block) {
            sr0 = src_row0 / 128;
            const int64_t sr1 = (src_row0 + src_rows + 127) / 128;
            if (s_->shape.size() >= 2) {
                if (!read_values(*s_, sr0, sr1 - sr0, sc, err)) return false;
                if ((int64_t) sc.size() < (sr1 - sr0) * bn) { err = w_.name + ": block FP8 scale shorter than blocks"; return false; }
            } else {
                if (!read_all_values(*s_, sc, err)) return false;
                if ((int64_t) sc.size() < sr1 * bn) { err = w_.name + ": block FP8 scale shorter than blocks"; return false; }
            }
            for (float v : sc) if (!std::isfinite(v)) { err = w_.name + ": non-finite block FP8 scale"; return false; }
        } else {
            err = w_.name + ": unsupported kind for FP8_B128 repack";
            return false;
        }
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t orig_r = row_perm_vec ? (*row_perm_vec)[(size_t) r] : (row0 + r);
            const uint8_t* src_row = codes.data() + (size_t) ((orig_r - src_row0) * cols);
            uint8_t* dst_row = dst + (uint64_t) r * rb;
            const int64_t sr = (q_.kind == Quant::Kind::Fp8Block)
                                   ? (s_->shape.size() >= 2 ? orig_r / 128 - sr0 : orig_r / 128)
                                   : 0;
            for (int64_t cb = 0; cb < bn; ++cb) {
                uint8_t* blk = dst_row + (uint64_t) cb * 132ull;
                const int64_t c0 = cb * 128;
                const int64_t n = std::min<int64_t>(128, cols - c0);
                const int64_t sc_cb = col_perm_vec ? ((*col_perm_vec)[(size_t) c0] / 128) : cb;
                const float d = q_.kind == Quant::Kind::Fp8 ? scalar_s : sc[(size_t) (sr * bn + sc_cb)];
                std::memcpy(blk, &d, sizeof(float));
                if (col_perm_vec) {
                    for (int64_t j = 0; j < n; ++j) blk[4 + j] = src_row[(*col_perm_vec)[(size_t) (c0 + j)]];
                } else {
                    std::memcpy(blk + 4, src_row + c0, (size_t) n);
                }
                if (n < 128) std::memset(blk + 4 + n, 0, (size_t) (128 - n));
            }
        }
        return true;
    }

    /// Bit-exact repack of Mxfp8 rows into block_mxfp8 ({uint8_t d[4]; uint8_t qs[128];}, 132 B per 128 cols).
    bool repack_mxfp8(int64_t row0, int64_t rows, const std::vector<int64_t>* row_perm_vec,
                      const std::vector<int64_t>* col_perm_vec, uint8_t* dst, std::string& err) const {
        if (s_ == nullptr) { err = w_.name + ": MXFP8 dense tensor missing scale"; return false; }
        const int64_t cols = q_.cols;
        const int64_t bn = (cols + 127) / 128;
        const int64_t groups = (cols + 31) / 32;
        const uint64_t rb = (uint64_t) bn * 132ull;
        const int64_t src_rows = row_perm_vec ? (int64_t) w_.shape[0] : rows;
        const int64_t src_row0 = row_perm_vec ? 0 : row0;
        std::vector<uint8_t> codes((size_t) (src_rows * cols));
        std::vector<uint8_t> exps((size_t) (src_rows * groups));
        if (!src_.stream_rows(w_, src_row0, src_rows, codes.data(), err)) return false;
        if (!src_.stream_rows(*s_, src_row0, src_rows, exps.data(), err)) return false;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t orig_r = row_perm_vec ? (*row_perm_vec)[(size_t) r] : (row0 + r);
            const uint8_t* src_row = codes.data() + (size_t) ((orig_r - src_row0) * cols);
            const uint8_t* src_exp = exps.data() + (size_t) ((orig_r - src_row0) * groups);
            uint8_t* dst_row = dst + (uint64_t) r * rb;
            for (int64_t cb = 0; cb < bn; ++cb) {
                uint8_t* blk = dst_row + (uint64_t) cb * 132ull;
                const int64_t c0 = cb * 128;
                const int64_t n = std::min<int64_t>(128, cols - c0);
                for (int g = 0; g < 4; ++g) {
                    const int64_t gc = c0 + g * 32;
                    if (gc < cols) {
                        const int64_t orig_gc = col_perm_vec ? (*col_perm_vec)[(size_t) gc] : gc;
                        blk[g] = src_exp[orig_gc / 32];
                    } else {
                        blk[g] = 0u;
                    }
                }
                if (col_perm_vec) {
                    for (int64_t j = 0; j < n; ++j) blk[4 + j] = src_row[(*col_perm_vec)[(size_t) (c0 + j)]];
                } else {
                    std::memcpy(blk + 4, src_row + c0, (size_t) n);
                }
                if (n < 128) std::memset(blk + 4 + n, 0, (size_t) (128 - n));
            }
        }
        return true;
    }
};

// ---- the engine's forms
void encode_bf16(const float* x, int64_t n, uint8_t* out) {
    for (int64_t i = 0; i < n; ++i) {
        const uint16_t h = st::f32_to_bf16(x[i]);
        std::memcpy(out + i * 2, &h, 2);
    }
}

// ggml block_q6_K: per 16-value group the signed-max starting grid, the least-squares scale in f64, 8-bit group scales
// against one fp16 super-scale, then the values re-rounded against the scales as stored.
void q6_k_block(const float* x, uint8_t* out) {
    float scale[16];
    for (int g = 0; g < 16; ++g) {
        const float* v = x + g * 16;
        float mx = v[0];
        for (int k = 1; k < 16; ++k)
            if (std::fabs(v[k]) > std::fabs(mx)) mx = v[k];
        const double start = mx != 0.0f ? -32.0 / (double) mx : 0.0;
        double l[16];
        for (int k = 0; k < 16; ++k) {
            const double q = std::nearbyint((double) v[k] * start);
            l[k] = q < -32.0 ? -32.0 : q > 31.0 ? 31.0 : q;
        }
        double den = 0.0, num = 0.0;
        for (int k = 0; k < 16; ++k) {
            den += l[k] * l[k];
            num += (double) v[k] * l[k];
        }
        scale[g] = den > 0.0 ? (float) (num / den) : 0.0f;
    }
    float smax = scale[0];
    for (int g = 1; g < 16; ++g)
        if (std::fabs(scale[g]) > std::fabs(smax)) smax = scale[g];
    const float d = smax / 127.0f;
    const uint16_t d16 = f32_to_f16(d);
    const float d32 = kernels::f32_from_f16(d16);
    int8_t sc[16];
    for (int g = 0; g < 16; ++g) {
        const double q = d != 0.0f ? std::nearbyint((double) scale[g] / (double) d) : 0.0;
        sc[g] = (int8_t) (q < -128.0 ? -128.0 : q > 127.0 ? 127.0 : q);
    }
    int q[256];
    for (int g = 0; g < 16; ++g) {
        const double eff = (double) d32 * (double) sc[g];
        for (int k = 0; k < 16; ++k) {
            const double v = eff != 0.0 ? std::nearbyint((double) x[g * 16 + k] / eff) : 0.0;
            q[g * 16 + k] = (int) (v < -32.0 ? -32.0 : v > 31.0 ? 31.0 : v) + 32;
        }
    }
    for (int h = 0; h < 2; ++h)
        for (int m = 0; m < 32; ++m) {
            const int b = h * 128 + m, i0 = b, i1 = b + 32, i2 = b + 64, i3 = b + 96;
            out[h * 64 + m] = (uint8_t) ((q[i0] & 15) | ((q[i2] & 15) << 4));
            out[h * 64 + 32 + m] = (uint8_t) ((q[i1] & 15) | ((q[i3] & 15) << 4));
            out[128 + h * 32 + m] = (uint8_t) (((q[i0] >> 4) & 3) | (((q[i1] >> 4) & 3) << 2) |
                                               (((q[i2] >> 4) & 3) << 4) | (((q[i3] >> 4) & 3) << 6));
        }
    for (int g = 0; g < 16; ++g) ((int8_t*) (out + 192))[g] = sc[g];
    std::memcpy(out + 208, &d16, 2);
}

}  // namespace

const char* direct_transform_name(DirectTransform t) {
    switch (t) {
        case DirectTransform::Id: return "id";
        case DirectTransform::Norm: return "norm";
        case DirectTransform::NegExp: return "negexp";
        case DirectTransform::Heads: return "heads";
        case DirectTransform::Conv: return "conv";
        case DirectTransform::GConv: return "gconv";
        case DirectTransform::VRows: return "vrows";
        case DirectTransform::ZRows: return "zrows";
        case DirectTransform::VCols: return "vcols";
        case DirectTransform::SplitQ: return "split_q";
        case DirectTransform::SplitK: return "split_k";
    }
    return "?";
}

const char* direct_form_name(DirectForm f) {
    switch (f) {
        case DirectForm::BF16: return "BF16";
        case DirectForm::F16: return "F16";
        case DirectForm::F32: return "F32";
        case DirectForm::Q8_0: return "Q8_0";
        case DirectForm::Q6_K: return "Q6_K";
        case DirectForm::FP8_B128: return "FP8_B128";
        case DirectForm::MXFP8: return "MXFP8";
        default: return "auto";
    }
}

int64_t gdn_block_source(int64_t j, int64_t value_heads, int64_t key_heads) {
    return (j % key_heads) * (value_heads / key_heads) + j / key_heads;
}

int64_t gdn_index(int64_t i, int64_t first, int64_t value_heads, int64_t key_heads, int64_t head) {
    if (i < first) return i;
    const int64_t blocks = (i - first) / head, within = (i - first) % head;
    return first + gdn_block_source(blocks, value_heads, key_heads) * head + within;
}

void apply_norm_plus_one(float* x, int64_t n) {
    for (int64_t i = 0; i < n; ++i) x[i] = x[i] + 1.0f;
}

void apply_neg_exp(const float* in, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = (float) (-std::exp((double) in[i]));
}

void encode_q6_k(const float* x, int64_t n, uint8_t* out) {
    for (int64_t b = 0; b < n / kQ6KBlock; ++b) q6_k_block(x + b * kQ6KBlock, out + (uint64_t) b * kQ6KBytes);
}

uint64_t direct_form_bytes(DirectForm f, int64_t n) {
    switch (f) {
        case DirectForm::BF16:
        case DirectForm::F16: return (uint64_t) n * 2;
        case DirectForm::F32: return (uint64_t) n * 4;
        case DirectForm::Q8_0: return st::q8_0_bytes(n);
        case DirectForm::Q6_K: return n % kQ6KBlock == 0 ? (uint64_t) n / kQ6KBlock * kQ6KBytes : 0;
        case DirectForm::FP8_B128:
        case DirectForm::MXFP8: return (uint64_t) ((n + 127) / 128) * 132ull;
        default: return 0;
    }
}

uint16_t f32_to_f16(float v) { return kernels::f16_from_f32(v); }

const DirectDenseSpec* direct_dense_spec(const std::string& n) {
    static const DirectDenseSpec kSpec[] = {
        {"attn_hyper_connection.block_inject_weight.weight", "hc_attn_inject.weight", DirectForm::BF16, DirectTransform::Id},
        {"attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight", DirectForm::F32, DirectTransform::Norm},
        {"attn_hyper_connection.input_mix_weight_down.weight", "hc_attn_down.weight", DirectForm::BF16, DirectTransform::Id},
        {"attn_hyper_connection.input_mix_weight_up.weight", "hc_attn_up.weight", DirectForm::BF16, DirectTransform::Id},
        {"mlp_hyper_connection.block_inject_weight.weight", "hc_ffn_inject.weight", DirectForm::BF16, DirectTransform::Id},
        {"mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight", DirectForm::F32, DirectTransform::Norm},
        {"mlp_hyper_connection.input_mix_weight_down.weight", "hc_ffn_down.weight", DirectForm::BF16, DirectTransform::Id},
        {"mlp_hyper_connection.input_mix_weight_up.weight", "hc_ffn_up.weight", DirectForm::BF16, DirectTransform::Id},
        {"linear_attn.A_log", "ssm_a", DirectForm::F32, DirectTransform::NegExp},
        {"linear_attn.conv1d.weight", "ssm_conv1d.weight", DirectForm::F32, DirectTransform::GConv},
        {"linear_attn.dt_bias", "ssm_dt.bias", DirectForm::F32, DirectTransform::Heads},
        {"linear_attn.in_proj_a.weight", "ssm_alpha.weight", DirectForm::BF16, DirectTransform::Heads},
        {"linear_attn.in_proj_b.weight", "ssm_beta.weight", DirectForm::BF16, DirectTransform::Heads},
        {"linear_attn.in_proj_qkv.weight", "attn_qkv.weight", DirectForm::Auto, DirectTransform::VRows},
        {"linear_attn.in_proj_z.weight", "attn_gate.weight", DirectForm::Auto, DirectTransform::ZRows},
        {"linear_attn.norm.weight", "ssm_norm.weight", DirectForm::F32, DirectTransform::Id},
        {"linear_attn.out_proj.weight", "ssm_out.weight", DirectForm::Auto, DirectTransform::VCols},
        {"mlp.gate.weight", "ffn_gate_inp.weight", DirectForm::BF16, DirectTransform::Id},
        {"mlp.gate_proj.weight", "ffn_gate.weight", DirectForm::Auto, DirectTransform::Id},
        {"mlp.up_proj.weight", "ffn_up.weight", DirectForm::Auto, DirectTransform::Id},
        {"mlp.down_proj.weight", "ffn_down.weight", DirectForm::Auto, DirectTransform::Id},
        {"mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", DirectForm::Auto, DirectTransform::Id},
        {"mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", DirectForm::Auto, DirectTransform::Id},
        {"mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", DirectForm::Auto, DirectTransform::Id},
        {"mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight", DirectForm::BF16, DirectTransform::Id},
        {"ple.conv1d.weight", "ple_conv1d.weight", DirectForm::BF16, DirectTransform::Conv},
        {"ple.key_proj.weight", "ple_key.weight", DirectForm::BF16, DirectTransform::Id},
        {"ple.value_proj.weight", "ple_value.weight", DirectForm::BF16, DirectTransform::Id},
        {"ple.norm_conv.weight", "ple_norm_conv.weight", DirectForm::F32, DirectTransform::Norm},
        {"ple.norm_key.weight", "ple_norm_key.weight", DirectForm::F32, DirectTransform::Norm},
        {"ple.norm_query.weight", "ple_norm_query.weight", DirectForm::F32, DirectTransform::Norm},
        {"self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight", DirectForm::F32, DirectTransform::Norm},
        {"self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight", DirectForm::F32, DirectTransform::Norm},
        {"self_attn.k_norm.weight", "attn_k_norm.weight", DirectForm::F32, DirectTransform::Norm},
        {"self_attn.q_norm.weight", "attn_q_norm.weight", DirectForm::F32, DirectTransform::Norm},
        {"self_attn.k_proj.weight", "attn_k.weight", DirectForm::Auto, DirectTransform::Id},
        {"self_attn.o_proj.weight", "attn_output.weight", DirectForm::Auto, DirectTransform::Id},
        {"self_attn.q_proj.weight", "attn_q.weight", DirectForm::Auto, DirectTransform::Id},
        {"self_attn.v_proj.weight", "attn_v.weight", DirectForm::Auto, DirectTransform::Id},
        {"lm_head.weight", "output.weight", DirectForm::Q8_0, DirectTransform::Id},
        {"embed_tokens.weight", "token_embd.weight", DirectForm::Q8_0, DirectTransform::Id},
        {"hyper_connection_mixer.hc_norm.weight", "output_hc_norm.weight", DirectForm::F32, DirectTransform::Norm},
        {"hyper_connection_mixer.input_mix_weight_down.weight", "output_hc_down.weight", DirectForm::BF16, DirectTransform::Id},
        {"hyper_connection_mixer.input_mix_weight_up.weight", "output_hc_up.weight", DirectForm::BF16, DirectTransform::Id},
    };
    for (const DirectDenseSpec& s : kSpec)
        if (n == s.hf_name) return &s;
    return nullptr;
}

namespace {

struct Item {
    std::string gguf_name;
    const Binding* weight = nullptr;
    Quant quant;
    DirectForm form = DirectForm::BF16;
    DirectTransform how = DirectTransform::Id;
    int64_t ne0 = 0, ne1 = 0;      // the engine's shape
    int64_t split_row0 = 0;        // the indexer's q/k split
    bool served = false;           // goes to the gguf payload
    bool conv = false;             // [C, 1, K] -> [C, K]
    uint64_t src_off = 0, src_bytes = 0, dst_bytes = 0;
};

}  // namespace

bool build_direct_dense(const SafetensorsSource& src, const DirectMeta& meta, DirectDenseOutput& out,
                        std::string& err) {
    const int64_t first_v = 2 * meta.gdn_k_heads * meta.gdn_k_dim;   // the GDN q and k channels ahead of the values
    std::map<std::string, const Binding*> by_name;
    for (const Binding& b : src.bindings()) by_name.emplace(b.name, &b);

    auto map_quant_kind = [&](const Binding& b, Quant::Kind& qk) -> bool {
        switch (b.kind) {
            case st::ModuleWeightKind::DenseBF16: qk = Quant::Kind::BF16; return true;
            case st::ModuleWeightKind::DenseF16: qk = Quant::Kind::F16; return true;
            case st::ModuleWeightKind::DenseF32: qk = Quant::Kind::F32; return true;
            case st::ModuleWeightKind::Fp8Block128: qk = Quant::Kind::Fp8Block; return true;
            case st::ModuleWeightKind::Fp8PerTensor: qk = Quant::Kind::Fp8; return true;
            case st::ModuleWeightKind::Mxfp8: qk = Quant::Kind::Mxfp8; return true;
            case st::ModuleWeightKind::Nvfp4: qk = Quant::Kind::Nvfp4; return true;
            default:
                err = b.name + ": a storage the dense reader cannot decode";
                return false;
        }
    };

    // ---- the plan
    std::vector<Item> items;
    auto add = [&](Item it) { items.push_back(std::move(it)); };
    for (const Binding& b : src.bindings()) {
        if (b.is_scale) continue;
        if (b.hf.role != TensorRole::LayerDense && b.hf.role != TensorRole::LayerMixer &&
            b.hf.role != TensorRole::LayerRouter && b.hf.role != TensorRole::LayerSharedExpert &&
            b.hf.role != TensorRole::HyperConnection && b.hf.role != TensorRole::Ple &&
            b.hf.role != TensorRole::Embedding && b.hf.role != TensorRole::Head)
            continue;
        if (b.hf.local.find("ple_embedding.") != std::string::npos) continue;
        const bool in_layer = b.hf.layer >= 0;
        const std::string local = logical_weight_local(b.hf.local);
        const bool split = in_layer && local == "self_attn.indexer.index_qk_proj.weight";
        if (!split && direct_dense_spec(local) == nullptr) {
            err = "the checkpoint's '" + b.name + "' has no engine counterpart";
            return false;
        }
        if (split) {
            Quant::Kind qk = Quant::Kind::BF16;
            if (!map_quant_kind(b, qk)) return false;
            if ((b.weight_scale.empty() && (qk != Quant::Kind::BF16 && qk != Quant::Kind::F16 && qk != Quant::Kind::F32)) ||
                (qk == Quant::Kind::Nvfp4 && b.global_scale.empty())) {
                err = b.name + ": a quantized tensor without its scales";
                return false;
            }
            DirectForm form = DirectForm::BF16;
            if (qk == Quant::Kind::Fp8Block || qk == Quant::Kind::Fp8) form = DirectForm::FP8_B128;
            else if (qk == Quant::Kind::Mxfp8) form = DirectForm::MXFP8;
            else if (qk != Quant::Kind::BF16 && qk != Quant::Kind::F16 && qk != Quant::Kind::F32) {
                err = b.name + ": unsupported storage " + std::string(st::module_weight_kind_name(b.kind)) +
                      " for indexer projection";
                return false;
            }
            for (const bool q : {true, false}) {
                Item it;
                it.gguf_name = "blk." + std::to_string(b.hf.layer) + (q ? ".indexer.q_proj.weight" : ".indexer.k_proj.weight");
                it.weight = &b;
                it.quant.kind = qk;
                it.quant.global_inverted = b.global_scale_is_inverted;
                it.quant.cols = src.weight_cols(b);
                it.form = form;
                it.how = q ? DirectTransform::SplitQ : DirectTransform::SplitK;
                it.split_row0 = q ? 0 : meta.idx_q_rows();
                it.ne0 = it.quant.cols;
                it.ne1 = q ? meta.idx_q_rows() : (int64_t) b.shape[0] - meta.idx_q_rows();
                if (it.ne1 <= 0) { err = b.name + ": the indexer's rows do not split"; return false; }
                add(std::move(it));
            }
            continue;
        }
        const DirectDenseSpec* spec = direct_dense_spec(local);
        Item it;
        it.gguf_name = in_layer ? "blk." + std::to_string(b.hf.layer) + "." + spec->gguf_suffix : spec->gguf_suffix;
        it.weight = &b;
        it.how = spec->how;
        it.form = spec->form;
        if (!map_quant_kind(b, it.quant.kind)) return false;
        it.quant.global_inverted = b.global_scale_is_inverted;
        if ((b.weight_scale.empty() && (it.quant.kind != Quant::Kind::BF16 && it.quant.kind != Quant::Kind::F16 &&
                                        it.quant.kind != Quant::Kind::F32)) ||
            (it.quant.kind == Quant::Kind::Nvfp4 && b.global_scale.empty())) {
            err = b.name + ": a quantized tensor without its scales";
            return false;
        }
        const bool is_proj = spec->form == DirectForm::Auto ||
                             std::string(spec->gguf_suffix) == "output.weight" ||
                             std::string(spec->gguf_suffix) == "token_embd.weight";
        const bool is_fp8 = it.quant.kind == Quant::Kind::Fp8Block || it.quant.kind == Quant::Kind::Fp8;
        const bool is_mxfp8 = it.quant.kind == Quant::Kind::Mxfp8;
        if (is_proj || ((is_fp8 || is_mxfp8) && spec->form == DirectForm::BF16)) {
            if (it.quant.kind == Quant::Kind::BF16 || it.quant.kind == Quant::Kind::F16 ||
                it.quant.kind == Quant::Kind::F32) {
                it.form = DirectForm::BF16;
            } else if (is_fp8) {
                if (it.how == DirectTransform::VCols && it.quant.kind == Quant::Kind::Fp8Block &&
                    (meta.gdn_k_dim % 128 != 0)) {
                    err = b.name + ": block-128 FP8 VCols requires gdn_k_dim divisible by 128";
                    return false;
                }
                it.form = DirectForm::FP8_B128;
            } else if (is_mxfp8) {
                if (it.how == DirectTransform::VCols && (meta.gdn_k_dim % 32 != 0)) {
                    err = b.name + ": MXFP8 VCols requires gdn_k_dim divisible by 32";
                    return false;
                }
                it.form = DirectForm::MXFP8;
            } else {
                err = b.name + ": Pillar #1 fail-fast refused on-load conversion for dense projection stored as " +
                      std::string(st::module_weight_kind_name(b.kind)) +
                      " (supported zero-PTQ dense formats: BF16/F16/F32, Fp8Block128, Fp8PerTensor, Mxfp8)";
                return false;
            }
        }
        it.conv = spec->how == DirectTransform::Conv || spec->how == DirectTransform::GConv;
        if (it.conv) {
            if (b.shape.size() != 3 || b.shape[1] != 1) { err = b.name + ": a conv weight that is not [C, 1, K]"; return false; }
            it.quant.cols = (int64_t) b.shape[2];
            it.ne0 = (int64_t) b.shape[2];
            it.ne1 = (int64_t) b.shape[0];
        } else if (b.shape.size() == 1) {
            it.quant.cols = (int64_t) b.shape[0];
            it.ne0 = (int64_t) b.shape[0];
            it.ne1 = 1;
        } else {
            if (b.shape.size() != 2) { err = b.name + ": a dense tensor that is not 2-D"; return false; }
            it.quant.cols = src.weight_cols(b);
            it.ne0 = it.quant.cols;
            it.ne1 = (int64_t) b.shape[0];
        }
        it.served = false;
        if (direct_form_bytes(it.form, it.ne0) == 0) {
            err = b.name + ": rows of " + std::to_string(it.ne0) + " values cannot be " + direct_form_name(it.form);
            return false;
        }
        add(std::move(it));
    }

    // ---- the pool and its index
    out = DirectDenseOutput{};
    std::string index = "# dense index v3\n";
    std::string rows;
    std::vector<uint8_t> f32;
    std::vector<uint8_t> encoded;

    for (Item& it : items) {
        const int64_t rows_n = it.ne1, cols = it.ne0;
        // ---- decode, transform, encode
        auto row_perm = [&](int64_t i) -> int64_t {
            switch (it.how) {
                case DirectTransform::Heads: return gdn_block_source(i, meta.gdn_v_heads, meta.gdn_k_heads);
                case DirectTransform::VRows: return gdn_index(i, first_v, meta.gdn_v_heads, meta.gdn_k_heads, meta.gdn_k_dim);
                case DirectTransform::ZRows: return gdn_index(i, 0, meta.gdn_v_heads, meta.gdn_k_heads, meta.gdn_k_dim);
                case DirectTransform::GConv: return gdn_index(i, first_v, meta.gdn_v_heads, meta.gdn_k_heads, meta.gdn_k_dim);
                default: return i;
            }
        };
        auto lookup = [&](const std::string& n) -> const Binding* {
            if (n.empty()) return nullptr;
            auto f = by_name.find(n);
            return f == by_name.end() ? nullptr : f->second;
        };
        Rows dec(src, it.quant, *it.weight, lookup(it.weight->weight_scale), lookup(it.weight->global_scale));

        // Bit-exact native FP8_B128 / MXFP8 dense repack (zero dequantization, zero PTQ).
        if (it.form == DirectForm::FP8_B128 || it.form == DirectForm::MXFP8) {
            const int kind = it.form == DirectForm::FP8_B128 ? 6 : 7;
            const uint64_t dst_bytes = direct_form_bytes(it.form, cols) * (uint64_t) rows_n;
            const uint64_t off = align_up(out.pool.size(), kAlign);
            it.src_off = off;
            it.src_bytes = dst_bytes;
            it.dst_bytes = dst_bytes;
            out.pool.resize((size_t) off, 0);
            encoded.resize((size_t) dst_bytes);
            std::vector<int64_t> rperm, cperm;
            const bool need_rperm = it.how == DirectTransform::Heads || it.how == DirectTransform::VRows ||
                                    it.how == DirectTransform::ZRows;
            if (need_rperm) {
                rperm.resize((size_t) rows_n);
                for (int64_t r = 0; r < rows_n; ++r) rperm[(size_t) r] = row_perm(r);
            }
            if (it.how == DirectTransform::VCols) {
                cperm.resize((size_t) cols);
                for (int64_t c = 0; c < cols; ++c)
                    cperm[(size_t) c] = gdn_index(c, 0, meta.gdn_v_heads, meta.gdn_k_heads, meta.gdn_k_dim);
            }
            const int64_t from = it.how == DirectTransform::SplitK ? it.split_row0 : 0;
            const bool ok = it.form == DirectForm::FP8_B128
                                ? dec.repack_fp8_b128(from, rows_n, need_rperm ? &rperm : nullptr,
                                                      it.how == DirectTransform::VCols ? &cperm : nullptr, encoded.data(), err)
                                : dec.repack_mxfp8(from, rows_n, need_rperm ? &rperm : nullptr,
                                                   it.how == DirectTransform::VCols ? &cperm : nullptr, encoded.data(), err);
            if (!ok) return false;
            out.pool.insert(out.pool.end(), encoded.begin(), encoded.end());
            char row[512];
            std::snprintf(row, sizeof row, "%s 0 %d %llu %llu %llu %llu %lld %lld 8 0 %d 0 0 0 0 0 0 0\n",
                          it.gguf_name.c_str(), kind, (unsigned long long) it.src_off, (unsigned long long) it.src_bytes,
                          (unsigned long long) it.src_off, (unsigned long long) it.dst_bytes, (long long) cols,
                          (long long) rows_n, it.form == DirectForm::FP8_B128 ? 128 : 32);
            rows += row;
            ++out.dense_tensors;
            out.src_bytes += dst_bytes;
            out.dst_bytes += dst_bytes;
            continue;
        }

        const bool gather = it.how == DirectTransform::Heads || it.how == DirectTransform::NegExp ||
                            it.how == DirectTransform::VRows || it.how == DirectTransform::ZRows ||
                            it.how == DirectTransform::GConv || it.how == DirectTransform::VCols;
        f32.resize((size_t) (rows_n * cols * 4));
        float* x = (float*) f32.data();
        if (gather || it.conv) {
            // a whole matrix: the row order is a permutation, and a conv's rows are the channel order;
            // 1-D per-head vectors (A_log, dt_bias) permute their elements in value-head order.
            std::vector<float> all((size_t) (rows_n * cols));
            if (!dec.decode(0, it.ne1, all.data(), err)) return false;
            if (rows_n == 1 && (it.how == DirectTransform::Heads || it.how == DirectTransform::NegExp)) {
                for (int64_t c = 0; c < cols; ++c) x[c] = all[(size_t) gdn_block_source(c, meta.gdn_v_heads, meta.gdn_k_heads)];
            } else {
                for (int64_t r = 0; r < rows_n; ++r) {
                    const float* src_row = all.data() + row_perm(r) * cols;
                    float* dst_row = x + r * cols;
                    if (it.how == DirectTransform::VCols)
                        for (int64_t c = 0; c < cols; ++c) dst_row[c] = src_row[gdn_index(c, 0, meta.gdn_v_heads, meta.gdn_k_heads, meta.gdn_k_dim)];
                    else
                        std::memcpy(dst_row, src_row, (size_t) cols * 4);
                }
            }
        } else {
            const int64_t from = it.how == DirectTransform::SplitK ? it.split_row0 : 0;
            if (!dec.decode(from, rows_n, x, err)) return false;
        }
        if (it.how == DirectTransform::Norm) apply_norm_plus_one(x, rows_n * cols);
        if (it.how == DirectTransform::NegExp) {
            std::vector<float> y((size_t) (rows_n * cols));
            apply_neg_exp(x, y.data(), rows_n * cols);
            std::memcpy(x, y.data(), y.size() * 4);
        }
        // a value that is not finite would decode to a plausible wrong token: refuse it here
        for (int64_t i = 0; i < rows_n * cols; ++i)
            if (!std::isfinite(x[i])) {
                err = it.gguf_name + ": a non-finite value";
                return false;
            }
        // the pool: a float row's kind says its width
        int kind = 0, code_bits = 0, group = 1, act = 0;
        uint64_t dst_bytes = 0;
        switch (it.form) {
            case DirectForm::BF16: kind = 4; dst_bytes = (uint64_t) rows_n * cols * 2; break;
            case DirectForm::F16: kind = 5; dst_bytes = (uint64_t) rows_n * cols * 2; break;
            case DirectForm::F32: kind = 2; dst_bytes = (uint64_t) rows_n * cols * 4; break;
            default: err = it.gguf_name + ": no storage chosen"; return false;
        }
        const uint64_t off = align_up(out.pool.size(), kAlign);
        it.src_off = off;
        it.src_bytes = dst_bytes;
        it.dst_bytes = dst_bytes;
        out.pool.resize((size_t) off, 0);
        if (it.form == DirectForm::F16) {
            std::vector<uint8_t> f16((size_t) dst_bytes);
            for (int64_t i = 0; i < rows_n * cols; ++i) {
                const uint16_t h = f32_to_f16(x[i]);
                if (!std::isfinite((float) kernels::f32_from_f16(h))) {
                    err = it.gguf_name + ": a value overflows F16";
                    return false;
                }
                std::memcpy(f16.data() + (size_t) i * 2, &h, 2);
            }
            out.pool.insert(out.pool.end(), f16.begin(), f16.end());
        } else if (it.form == DirectForm::BF16) {
            encoded.resize((size_t) dst_bytes);
            encode_bf16(x, rows_n * cols, encoded.data());
            out.pool.insert(out.pool.end(), encoded.begin(), encoded.end());
        } else {
            out.pool.insert(out.pool.end(), f32.begin(), f32.end());
        }
        char row[512];
        std::snprintf(row, sizeof row, "%s 0 %d %llu %llu %llu %llu %lld %lld %d 0 %d 0 0 0 0 0 0 0\n",
                      it.gguf_name.c_str(), kind, (unsigned long long) it.src_off, (unsigned long long) it.src_bytes,
                      (unsigned long long) it.src_off, (unsigned long long) it.dst_bytes, (long long) cols,
                      (long long) rows_n, code_bits, group);
        rows += row;
        (void) act;
        ++out.dense_tensors;
        out.src_bytes += dst_bytes;
        out.dst_bytes += dst_bytes;
    }
    out.index_text = index + "# align " + std::to_string(kAlign) + " pool " + std::to_string(out.pool.size()) +
                     " tensors " + std::to_string(out.dense_tensors + out.served_tensors) + "\n" + rows;
    return true;
}

}  // namespace moengine::models::qwen4exp::load
