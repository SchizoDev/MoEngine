// src/models/muse_glimmer/vision_math.hpp - Muse Glimmer vision preprocessing and index math.
//
// Pure CPU, header-only helpers shared by the CUDA encoder and the unit test: the processor's smart_resize, the
// Muse patch layout (temporal, channel, row, column), the learned 32x32 position table's bilinear resampling
// (including the upstream swapped grid coordinates), window attention permutation, axial 2D RoPE tables, pixel
// shuffle, and the MXFP8 / NVFP4 weight dequantisation arithmetic.
#pragma once

#include "moengine/core/fp8_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace moengine::models::muse_glimmer {

/// One decoded image's resize plan: the pixel canvas (a multiple of patch * merge) and its patch / merged grids.
struct MuseImagePlan {
    int width = 0, height = 0;          ///< resized pixels
    int grid_w = 0, grid_h = 0;         ///< patches across / down (canvas / patch)
    int merged_w = 0, merged_h = 0;     ///< merged tokens across / down (grid / merge)
};

/// The processor's smart_resize(height, width, patch_size * merge_size, max_tokens): a patch-block canvas whose
/// aspect ratio is closest to the source among the floor/ceil candidates inside the token cap.
inline MuseImagePlan plan_muse_image(int w, int h, int patch = 14, int temporal = 2, int merge = 2,
                                     int max_tokens = 4096) {
    (void) temporal;
    MuseImagePlan p;
    if (w <= 0 || h <= 0 || patch <= 0 || merge <= 0 || max_tokens <= 0) return p;
    const int factor = patch * merge;
    double ih = (double) h / (double) factor;   // ideal patches (in merged blocks)
    double iw = (double) w / (double) factor;
    const double ratio = ih > 0.0 ? iw / ih : 1.0;
    if (ih * iw > (double) max_tokens) {
        ih = std::sqrt((double) max_tokens / ratio);
        iw = ih * ratio;
    }
    const int fh = (int) std::floor(ih), ch = (int) std::ceil(ih);
    const int fw = (int) std::floor(iw), cw = (int) std::ceil(iw);
    const int cand[4][2] = {{fh, fw}, {fh, cw}, {ch, fw}, {ch, cw}};
    int uniq[4][2], nu = 0;
    for (int i = 0; i < 4; ++i) {
        const int ph = cand[i][0], pw = cand[i][1];
        if (ph < 1 || pw < 1 || ph * pw > max_tokens) continue;
        bool dup = false;
        for (int j = 0; j < nu; ++j)
            if (uniq[j][0] == ph && uniq[j][1] == pw) dup = true;
        if (!dup) {
            uniq[nu][0] = ph;
            uniq[nu][1] = pw;
            ++nu;
        }
    }
    int best_h = 0, best_w = 0;
    if (nu == 0) {
        best_h = std::max(1, (int) std::nearbyint(ih));
        best_w = std::max(1, (int) std::nearbyint(iw));
    } else {
        double best_err = 1e300;
        for (int j = 0; j < nu; ++j) {
            const double err = std::fabs((double) uniq[j][0] / (double) uniq[j][1] - (double) h / (double) w);
            if (j == 0 || err < best_err) {
                best_err = err;
                best_h = uniq[j][0];
                best_w = uniq[j][1];
            }
        }
    }
    p.merged_h = best_h;
    p.merged_w = best_w;
    p.grid_h = best_h * merge;
    p.grid_w = best_w * merge;
    p.height = best_h * factor;
    p.width = best_w * factor;
    return p;
}

/// Patch rows [grid_h * grid_w][temporal * 3 * patch * patch] in raster patch order; each patch is
/// (t, c, ph, pw), with the still frame duplicated across the temporal taps.
inline void patchify_muse(const float* planar, int w, int h, int patch, int temporal, std::vector<float>& out) {
    const int gh = h / patch, gw = w / patch;
    const size_t per = (size_t) temporal * 3 * patch * patch;
    out.assign((size_t) gh * gw * per, 0.0f);
    size_t p = 0;
    for (int gy = 0; gy < gh; ++gy)
        for (int gx = 0; gx < gw; ++gx, ++p) {
            float* d = &out[p * per];
            for (int t = 0; t < temporal; ++t)
                for (int c = 0; c < 3; ++c)
                    for (int ky = 0; ky < patch; ++ky) {
                        const float* src = planar + ((size_t) c * h + (size_t) (gy * patch + ky)) * w + gx * patch;
                        std::copy(src, src + patch, d + (((size_t) t * 3 + c) * patch + ky) * patch);
                    }
        }
}

/// The [3][h][w] channel-first planar float image the encoder reads (v / 255 - 0.5) / 0.5 from an RGB byte image.
inline void normalize_muse(const uint8_t* rgb, int w, int h, std::vector<float>& planar) {
    const size_t n = (size_t) w * h;
    planar.resize(n * 3);
    for (int c = 0; c < 3; ++c)
        for (size_t i = 0; i < n; ++i) planar[(size_t) c * n + i] = ((float) rgb[i * 3 + (size_t) c] / 255.0f - 0.5f) / 0.5f;
}

/// Round-to-nearest-even F32 -> BF16 bits.
inline uint16_t muse_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

/// BF16 bits -> F32.
inline float muse_bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- position table interpolation (get_vision_interpolation_indices_and_weights) --------------------------------

/// Bilinear taps for one axis with align_corners=False and zero out-of-range padding (grid_sample's zeros mode).
inline void axis_bilinear_zero(int coord, int size, int side, int taps[2], float weights[2]) {
    const double src = ((double) coord + 0.5) * (double) side / (double) size - 0.5;
    const int fl = (int) std::floor(src);
    for (int k = 0; k < 2; ++k) {
        const int raw = fl + k;
        const double dist = std::fabs(src - (double) raw);
        double w = 1.0 - dist;
        if (w < 0.0) w = 0.0;
        if (raw < 0 || raw > side - 1) w = 0.0;
        taps[k] = std::clamp(raw, 0, side - 1);
        weights[k] = (float) w;
    }
}

/// Per-patch bilinear gather indices and weights into a learned side x side table, matching the upstream packed
/// helper (raster / merge-block decoded rows and columns, 4 taps per token in row-tap then col-tap order).
inline void vision_interp_indices_weights(int frames, int grid_h, int grid_w, int side, int merge,
                                          std::vector<int>& indices, std::vector<float>& weights) {
    const int total = frames * grid_h * grid_w;
    indices.resize((size_t) total * 4);
    weights.resize((size_t) total * 4);
    const int frame_tokens = grid_h * grid_w;
    const int blocks_w = grid_w / merge;
    for (int p = 0; p < total; ++p) {
        const int within = p % frame_tokens;   // each frame repeats the same within-frame patch order
        const int in_col = within % merge;
        const int in_row = (within / merge) % merge;
        const int block_col = (within / (merge * merge)) % blocks_w;
        const int block_row = within / (merge * merge * blocks_w);
        const int row = block_row * merge + in_row;
        const int col = block_col * merge + in_col;
        int ht[2], wt[2];
        float hw[2], ww[2];
        axis_bilinear_zero(row, grid_h, side, ht, hw);
        axis_bilinear_zero(col, grid_w, side, wt, ww);
        for (int hi = 0; hi < 2; ++hi)
            for (int wi = 0; wi < 2; ++wi) {
                const size_t at = (size_t) p * 4 + (size_t) (hi * 2 + wi);
                indices[at] = ht[hi] * side + wt[wi];
                weights[at] = hw[hi] * ww[wi];
            }
    }
}

/// Muse's position embedding gather: the upstream passes `grid_thw[:, [0, 2, 1]]`, i.e. height/width swapped,
/// to the packed helper with spatial_merge_size = 1. The image has one frame (grid_t = 1).
inline void muse_pos_interp(int grid_h, int grid_w, int side, std::vector<int>& indices, std::vector<float>& weights) {
    vision_interp_indices_weights(1, grid_w, grid_h, side, 1, indices, weights);
}

// ---- window attention permutation (get_vision_window_index) ----------------------------------------------------

struct MuseWindowPlan {
    std::vector<int> index;      ///< window-ordered position -> raster position
    std::vector<int> reverse;    ///< raster position -> where it sits in `index` (argsort(index))
    std::vector<int> cu_window;  ///< cumulative window token counts in window order (unique boundaries)
    std::vector<int> cu_full;    ///< cumulative full-attention token counts (one segment per frame)
};

/// The upstream window plan for spatial_merge_size = 1, window_size = 448, patch = 14 (32x32 patch windows).
inline MuseWindowPlan plan_vision_windows(int grid_t, int grid_h, int grid_w, int window_patches = 32) {
    MuseWindowPlan out;
    const int n = grid_t * grid_h * grid_w;
    out.index.reserve((size_t) n);
    out.cu_window.clear();
    out.cu_window.push_back(0);
    out.cu_full.clear();
    out.cu_full.push_back(0);
    for (int t = 0; t < grid_t; ++t) {
        const int pad_h = window_patches - (grid_h % window_patches);
        const int pad_w = window_patches - (grid_w % window_patches);
        const int nwh = (grid_h + pad_h) / window_patches;
        const int nww = (grid_w + pad_w) / window_patches;
        for (int wh = 0; wh < nwh; ++wh)
            for (int ww = 0; ww < nww; ++ww) {
                int count = 0;
                for (int r = 0; r < window_patches; ++r) {
                    const int y = wh * window_patches + r;
                    if (y >= grid_h) continue;
                    for (int c = 0; c < window_patches; ++c) {
                        const int x = ww * window_patches + c;
                        if (x >= grid_w) continue;
                        out.index.push_back(t * grid_h * grid_w + y * grid_w + x);
                        ++count;
                    }
                }
                if (count > 0) out.cu_window.push_back(out.cu_window.back() + count);
            }
        out.cu_full.push_back(out.cu_full.back() + grid_h * grid_w);
    }
    out.reverse.assign((size_t) n, 0);
    for (int i = 0; i < n; ++i) out.reverse[(size_t) out.index[(size_t) i]] = i;
    return out;
}

// ---- axial 2D RoPE (MuseGlimmerVisionRotaryEmbedding) ----------------------------------------------------------

/// Cos/sin tables per window-ordered token, each [N][head_dim] laid out [w_pairs, h_pairs, w_pairs, h_pairs]
/// for position_ids = get_vision_position_ids(...).flip(-1) + 1, i.e. (col + 1, row + 1).
inline void vision_rope_tables(int grid_h, int grid_w, const std::vector<int>& window_index, int head_dim,
                               double theta, std::vector<float>& cos_tab, std::vector<float>& sin_tab) {
    (void) grid_h;
    const int n = (int) window_index.size();
    const int spatial_dim = head_dim / 2;
    const int pairs = spatial_dim / 2;
    cos_tab.resize((size_t) n * head_dim);
    sin_tab.resize((size_t) n * head_dim);
    for (int i = 0; i < n; ++i) {
        const int orig = window_index[(size_t) i];
        const int h = orig / grid_w;
        const int w = orig % grid_w;
        const double pos_w = (double) (w + 1);
        const double pos_h = (double) (h + 1);
        float* ct = &cos_tab[(size_t) i * head_dim];
        float* st = &sin_tab[(size_t) i * head_dim];
        for (int d = 0; d < pairs; ++d) {
            const double inv = std::pow(theta, -2.0 * (double) d / (double) spatial_dim);
            const double aw = pos_w * inv;
            const double ah = pos_h * inv;
            const float cw = (float) std::cos(aw), sw = (float) std::sin(aw);
            const float ch = (float) std::cos(ah), sh = (float) std::sin(ah);
            ct[d] = cw;
            st[d] = sw;
            ct[pairs + d] = ch;
            st[pairs + d] = sh;
            ct[2 * pairs + d] = cw;
            st[2 * pairs + d] = sw;
            ct[3 * pairs + d] = ch;
            st[3 * pairs + d] = sh;
        }
    }
}

/// In-place FP32 rotate-half application for one head vector: pairs (d, d + head_dim/2) rotated by cos/sin[d].
inline void vision_rope_rotate(float* x, int head_dim, const float* cos, const float* sin) {
    const int half = head_dim / 2;
    for (int d = 0; d < half; ++d) {
        const float a = x[d], b = x[d + half];
        x[d] = a * cos[d] - b * sin[d];
        x[d + half] = b * cos[d + half] + a * sin[d + half];
    }
}

// ---- pixel shuffle -----------------------------------------------------------------------------------------------

/// pixel_shuffle(factor = merge): group merge x merge spatial patches, permute(0, 2, 1), flatten to dim*merge^2.
inline void vision_pixel_shuffle(const float* x, int grid_h, int grid_w, int dim, int merge, std::vector<float>& out) {
    const int mh = grid_h / merge, mw = grid_w / merge;
    const int k = merge * merge;
    const size_t row = (size_t) dim * k;
    out.assign((size_t) mh * mw * row, 0.0f);
    for (int by = 0; by < mh; ++by)
        for (int bx = 0; bx < mw; ++bx) {
            const size_t block = (size_t) by * mw + bx;
            for (int dy = 0; dy < merge; ++dy)
                for (int dx = 0; dx < merge; ++dx) {
                    const int kk = dy * merge + dx;
                    const size_t src_row = (size_t) (by * merge + dy) * grid_w + (bx * merge + dx);
                    for (int d = 0; d < dim; ++d)
                        out[block * row + (size_t) d * k + kk] = x[src_row * dim + d];
                }
        }
}

// ---- quantized weight dequantisation arithmetic --------------------------------------------------------------------

/// MXFP8 checkpoint value: one E4M3 code times the UE8M0 scale of its 32-value block.
inline float muse_mxfp8_dequant(uint8_t code, uint8_t scale_byte) {
    return ::moengine::e4m3_to_fp32(code) * ::moengine::ue8m0_to_fp32(scale_byte);
}

/// NVFP4 checkpoint value: one E2M1 nibble (low = even column, high = odd column) times its 16-value E4M3
/// sub-block scale and the matrix's FP32 global scale. `kvalues_fp4` holds doubled E2M1 magnitudes.
inline float muse_nvfp4_dequant(uint8_t code_byte, bool high_nibble, uint8_t scale_e4m3, float global_scale) {
    const int nib = high_nibble ? ((code_byte >> 4) & 0xF) : (code_byte & 0xF);
    const float v = (float) ::moengine::kvalues_fp4[nib] * 0.5f;
    const float sc = ::moengine::e4m3_to_fp32((uint8_t) (scale_e4m3 & 0x7Fu));
    return v * sc * global_scale;
}

}  // namespace moengine::models::muse_glimmer
