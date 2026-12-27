// tests/models/muse_glimmer/vision_test.cpp - CPU unit tests for Muse Glimmer vision math (issue #43).
#include "models/muse_glimmer/vision_math.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

using namespace moengine::models::muse_glimmer;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

bool near(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps; }

void test_smart_resize() {
    MuseImagePlan p = plan_muse_image(1000, 1000);
    check(p.width == 980 && p.height == 980 && p.grid_w == 70 && p.grid_h == 70 && p.merged_w == 35 &&
              p.merged_h == 35,
          "smart_resize 1000x1000 -> 980x980 (35x35 merged tokens)");
    p = plan_muse_image(10000, 10000);
    check(p.width == 1792 && p.height == 1792 && p.merged_w == 64 && p.merged_h == 64,
          "smart_resize caps a huge square at 4096 merged tokens");
    p = plan_muse_image(448, 448);
    check(p.width == 448 && p.height == 448 && p.grid_w == 32 && p.grid_h == 32, "smart_resize 448x448 -> 32x32 patches");
    p = plan_muse_image(1000, 500);
    check(p.width % 28 == 0 && p.height % 28 == 0 && p.merged_w * p.merged_h <= 4096 && p.width > p.height,
          "smart_resize keeps aspect ratio on a non-square image within the token cap");
}

void test_patchify() {
    const int w = 4, h = 4, patch = 2, temporal = 2;
    std::vector<float> planar((size_t) 3 * w * h);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) planar[(size_t) c * w * h + (size_t) y * w + x] = (float) (c * 100 + y * 10 + x);
    std::vector<float> out;
    patchify_muse(planar.data(), w, h, patch, temporal, out);
    const size_t per = (size_t) temporal * 3 * patch * patch;
    check(out.size() == 4 * per, "patchify gives grid_h * grid_w * (temporal * 3 * 14 * 14)");
    bool ok = true;
    // Patch (gy=0, gx=0): t=0 then duplicated t=1; inside each t: channel, row, col.
    const float expect[12] = {0, 1, 10, 11, 100, 101, 110, 111, 200, 201, 210, 211};
    for (int t = 0; t < 2; ++t)
        for (int i = 0; i < 12; ++i)
            if (out[(size_t) t * 12 + i] != expect[i]) ok = false;
    check(ok, "patchify layout is (t, c, ph, pw) with the still frame duplicated");
    check(out[per + 0] == 2 && out[per + 1] == 3 && out[per + 2] == 12 && out[per + 3] == 13,
          "patchify walks grid_h outer / grid_w inner");
}

void test_position_interpolation() {
    // muse_pos_interp swaps height/width before the packed helper: grid_h=2, grid_w=4 -> helper grid (4, 2).
    std::vector<int> idx;
    std::vector<float> wts;
    muse_pos_interp(2, 4, 32, idx, wts);
    check(idx.size() == 8 * 4 && wts.size() == 8 * 4, "position interpolation yields 4 bilinear taps per patch");
    // Token 0: helper row=0 over 4 -> table coords 3,4 at weight .5/.5; col=0 over 2 -> 7,8 at .5/.5.
    const int want0[4] = {3 * 32 + 7, 3 * 32 + 8, 4 * 32 + 7, 4 * 32 + 8};
    bool ok = true;
    for (int k = 0; k < 4; ++k)
        if (idx[k] != want0[k] || !near(wts[k], 0.25f, 1e-6f)) ok = false;
    check(ok, "swapped-axis position table taps match the upstream grid sample (token 0)");
    // Token 1 -> helper (row=0, col=1): col over 2 -> 23,24.
    check(idx[4] == 3 * 32 + 23 && idx[5] == 3 * 32 + 24 && near(wts[4], 0.25f, 1e-6f),
          "swapped-axis position table taps match token 1");
    // Axis edge case: zero padding kills out-of-range taps.
    int taps[2];
    float weights[2];
    axis_bilinear_zero(0, 2, 32, taps, weights);
    check(taps[0] == 7 && taps[1] == 8 && near(weights[0], .5f) && near(weights[1], .5f),
          "bilinear align_corners=False half-pixel taps");
}

void test_window_plan() {
    MuseWindowPlan w = plan_vision_windows(1, 3, 3, 2);
    const std::vector<int> want_idx = {0, 1, 3, 4, 2, 5, 6, 7, 8};
    const std::vector<int> want_cu = {0, 4, 6, 8, 9};
    bool ok = w.index == want_idx && w.cu_window == want_cu && w.cu_full == std::vector<int>({0, 9});
    check(ok, "window permutation groups 2x2 patch windows and records cu_seqlens");
    ok = w.reverse.size() == 9;
    for (int i = 0; i < 9 && ok; ++i)
        if (w.index[(size_t) w.reverse[(size_t) i]] != i) ok = false;
    check(ok, "reverse window permutation restores raster order");
    // A grid that matches the window size pads one whole empty window; unique_consecutive drops its duplicate bound.
    MuseWindowPlan aligned = plan_vision_windows(1, 2, 2, 2);
    check(aligned.index == std::vector<int>({0, 1, 2, 3}) && aligned.cu_window == std::vector<int>({0, 4}),
          "empty padded windows do not emit duplicate cu_seqlens boundaries");
    // Default 32x32 patch windows.
    MuseWindowPlan big = plan_vision_windows(1, 40, 32, 32);
    check(big.index.size() == 1280 && big.cu_window == std::vector<int>({0, 1024, 1280}) &&
              big.cu_full == std::vector<int>({0, 1280}),
          "default 32x32 patch windows cover a 40x32 grid in two window segments");
    ok = true;
    for (int i = 0; i < 1280 && ok; ++i)
        if (big.index[(size_t) big.reverse[(size_t) i]] != i) ok = false;
    check(ok, "large window plan inverse is consistent");
}

void test_rope() {
    const int gh = 2, gw = 3, head_dim = 8;
    const MuseWindowPlan win = plan_vision_windows(1, gh, gw, 32);
    std::vector<float> cos_tab, sin_tab;
    vision_rope_tables(gh, gw, win.index, head_dim, 10000.0, cos_tab, sin_tab);
    const int pairs = head_dim / 4;
    const int spatial = head_dim / 2;
    // Token raster 5 -> h=1, w=2 -> position_ids after flip+1 = (col+1=3, row+1=2).
    const int tok = 5;
    bool ok = true;
    for (int d = 0; d < pairs; ++d) {
        const double inv = std::pow(10000.0, -2.0 * (double) d / (double) spatial);
        const float cw = (float) std::cos(3.0 * inv), sw = (float) std::sin(3.0 * inv);
        const float ch = (float) std::cos(2.0 * inv), sh = (float) std::sin(2.0 * inv);
        const size_t at = (size_t) tok * head_dim;
        if (!near(cos_tab[at + d], cw, 1e-5f) || !near(sin_tab[at + d], sw, 1e-5f) ||
            !near(cos_tab[at + pairs + d], ch, 1e-5f) || !near(sin_tab[at + pairs + d], sh, 1e-5f) ||
            !near(cos_tab[at + 2 * pairs + d], cw, 1e-5f) || !near(cos_tab[at + 3 * pairs + d], ch, 1e-5f))
            ok = false;
    }
    check(ok, "axial RoPE tables use (col+1, row+1) with [w,h,w,h] layout");
    float v[8] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    const float* c = &cos_tab[(size_t) tok * head_dim];
    const float* s = &sin_tab[(size_t) tok * head_dim];
    vision_rope_rotate(v, head_dim, c, s);
    ok = true;
    for (int d = 0; d < head_dim / 2; ++d) {
        const float a = (float) (d + 1), b = (float) (d + 5);
        if (!near(v[d], a * c[d] - b * s[d]) || !near(v[d + head_dim / 2], b * c[d + head_dim / 2] + a * s[d + head_dim / 2]))
            ok = false;
    }
    check(ok, "rotate-half pairs (d, d + head_dim/2) match the reference formula");
}

void test_pixel_shuffle() {
    const int gh = 4, gw = 2, dim = 2, merge = 2;
    std::vector<float> x((size_t) gh * gw * dim);
    for (int r = 0; r < gh * gw; ++r)
        for (int d = 0; d < dim; ++d) x[(size_t) r * dim + d] = (float) (r * 10 + d);
    std::vector<float> out;
    vision_pixel_shuffle(x.data(), gh, gw, dim, merge, out);
    const int k = 4;
    check(out.size() == 2 * (size_t) dim * k, "pixel_shuffle output width is dim * merge^2");
    // Block 0 patches (0,0)=row0, (0,1)=row1, (1,0)=row2, (1,1)=row3; permute(0,2,1) puts dim outer.
    bool ok = true;
    const float want0[8] = {0, 10, 20, 30, 1, 11, 21, 31};
    for (int i = 0; i < 8; ++i)
        if (!near(out[(size_t) i], want0[i])) ok = false;
    const float want1[8] = {40, 50, 60, 70, 41, 51, 61, 71};
    for (int i = 0; i < 8; ++i)
        if (!near(out[8 + (size_t) i], want1[i])) ok = false;
    check(ok, "pixel_shuffle applies verify view + permute(0,2,1) on 2x2 merged patches");
}

void test_dequant_math() {
    // E4M3 0x38 = 1.0, 0xB8 = -1.0; E8M0 127 = 1.0, 128 = 2.0, 126 = 0.5.
    check(near(muse_mxfp8_dequant(0x38, 127), 1.0f) && near(muse_mxfp8_dequant(0x38, 128), 2.0f) &&
              near(muse_mxfp8_dequant(0xB8, 126), -0.5f),
          "MXFP8 dequantises E4M3 codes times their per-32 E8M0 scale");
    // NVFP4 byte 0x42: low nibble 2 -> E2M1 1.0, high nibble 4 -> E2M1 2.0; scale 0x38 = 1.0.
    check(near(muse_nvfp4_dequant(0x42, false, 0x38, 2.0f), 2.0f) &&
              near(muse_nvfp4_dequant(0x42, true, 0x38, 2.0f), 4.0f),
          "NVFP4 dequantises low/high nibbles with E4M3 sub-block scales and the global scale");
    check(near(muse_nvfp4_dequant(0x0A, false, 0x38, 1.0f), -1.0f) && near(muse_nvfp4_dequant(0xA0, true, 0x38, 1.0f), -1.0f) &&
              near(muse_nvfp4_dequant(0x00, false, 0x38, 1.0f), 0.0f),
          "NVFP4 negative and zero nibble decoding");
}

}  // namespace

int main() {
    test_smart_resize();
    test_patchify();
    test_position_interpolation();
    test_window_plan();
    test_rope();
    test_pixel_shuffle();
    test_dequant_math();
    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all Muse Glimmer vision math checks passed\n");
    return 0;
}
