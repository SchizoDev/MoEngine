// tests/models/nemochonk/gdp_kernels_parity.cpp - GDP conv1d + recurrence kernels on the real geometry
// against a CPU double-precision reference, plus chunk/batch width independence. Exit 77 without a GPU.
#include "models/nemochonk/kernels/gdp_kernels.hpp"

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

namespace K = moengine::models::nemochonk::kernels;

namespace {

constexpr int kHeads = 24;
constexpr int kQkDim = 128;
constexpr int kVdim = 64;
constexpr int kNumHouseholder = 3;
constexpr int kKernelSize = 4;
constexpr int kHist = kKernelSize - 1;
constexpr int kQDim = kHeads * kQkDim;
constexpr int kKDim = kHeads * kNumHouseholder * kQkDim;
constexpr int kVDimTotal = kHeads * kNumHouseholder * kVdim;
constexpr int kChannels = kQDim + kKDim + kVDimTotal;

int g_fail = 0;

void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "cudaMalloc");
    return p;
}

template <typename T>
void upload(T* d, const std::vector<T>& h) {
    if (h.empty()) return;
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

template <typename T>
std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n == 0) return h;
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

template <typename RefT>
struct Diff {
    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t bad = 0;
    size_t nonfinite = 0;
};

template <typename RefT>
Diff<RefT> compare_vec(const std::vector<float>& got, const std::vector<RefT>& ref, double atol, double rtol) {
    Diff<RefT> d;
    if (got.size() != ref.size()) {
        d.bad = 1;
        d.nonfinite = 1;
        return d;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(g)) {
            ++d.nonfinite;
            continue;
        }
        const double ad = std::fabs(g - r);
        const double denom = std::max(std::fabs(r), 1e-6);
        d.max_abs = std::max(d.max_abs, ad);
        d.max_rel = std::max(d.max_rel, ad / denom);
        if (ad > atol + rtol * std::fabs(r)) ++d.bad;
    }
    return d;
}

template <typename T>
void report(const std::string& name, const Diff<T>& d, double atol, double rtol) {
    bool ok = d.nonfinite == 0 && d.bad == 0;
    std::printf("  %-38s max_abs=%.3e max_rel=%.3e bad=%zu %s\n", name.c_str(), d.max_abs, d.max_rel, d.bad,
                ok ? "ok" : "FAIL");
    if (!ok) {
        std::printf("    (atol=%.1e rtol=%.1e nonfinite=%zu)\n", atol, rtol, d.nonfinite);
        ++g_fail;
    }
}

void conv_cpu_ref(int T, const std::vector<float>& state0, const std::vector<float>& qkv_in,
                  const std::vector<float>& w, int kernel_size, int channels, std::vector<double>& out,
                  std::vector<double>& state, std::vector<double>* snap, size_t snap_stride) {
    const int hist = kernel_size - 1;
    std::vector<double> h(static_cast<size_t>(channels) * hist);
    for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<double>(state0[i]);
    out.assign(static_cast<size_t>(T) * channels, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < channels; ++c) {
            const double x = static_cast<double>(qkv_in[static_cast<size_t>(t) * channels + c]);
            double acc = static_cast<double>(w[static_cast<size_t>(c) * kernel_size + hist]) * x;
            for (int i = 0; i < hist; ++i) {
                acc = std::fma(static_cast<double>(w[static_cast<size_t>(c) * kernel_size + i]),
                               h[static_cast<size_t>(c) * hist + i], acc);
            }
            for (int i = 0; i < hist - 1; ++i) h[static_cast<size_t>(c) * hist + i] = h[static_cast<size_t>(c) * hist + i + 1];
            if (hist > 0) h[static_cast<size_t>(c) * hist + hist - 1] = x;
            const double y = acc / (1.0 + std::exp(-acc));
            out[static_cast<size_t>(t) * channels + c] = y;
            if (snap && t + 1 < T) {
                for (int i = 0; i < hist; ++i) {
                    (*snap)[static_cast<size_t>(t) * snap_stride + static_cast<size_t>(c) * hist + i] =
                        h[static_cast<size_t>(c) * hist + i];
                }
            }
        }
    }
    state = h;
}

void recurrence_cpu_ref(int T, const std::vector<float>& qkv, const std::vector<float>& decay_logits,
                        const std::vector<float>& beta_logits, const std::vector<float>& a_log,
                        const std::vector<float>& dt_bias, const std::vector<float>& state0, int n_heads, int qk_dim,
                        int v_dim, int num_householder, std::vector<double>& out, std::vector<double>& state,
                        std::vector<double>* snap, size_t snap_stride) {
    const int q_dim = n_heads * qk_dim;
    const int k_dim = n_heads * num_householder * qk_dim;
    const int v_total = n_heads * num_householder * v_dim;
    const int channels = q_dim + k_dim + v_total;
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(qk_dim));
    state.assign(static_cast<size_t>(n_heads) * v_dim * qk_dim, 0.0);
    for (size_t i = 0; i < state.size(); ++i) state[i] = static_cast<double>(state0[i]);
    out.assign(static_cast<size_t>(T) * n_heads * v_dim, 0.0);
    std::vector<double> kbuf(static_cast<size_t>(qk_dim));
    std::vector<double> qbuf(static_cast<size_t>(qk_dim));

    for (int t = 0; t < T; ++t) {
        const float* row = qkv.data() + static_cast<size_t>(t) * channels;
        for (int h = 0; h < n_heads; ++h) {
            const double a_val = std::exp(static_cast<double>(a_log[h]));
            const double dec_x = static_cast<double>(decay_logits[static_cast<size_t>(t) * n_heads + h]) +
                                 static_cast<double>(dt_bias[h]);
            const double sp = (dec_x <= 20.0) ? std::log1p(std::exp(dec_x)) : dec_x;
            const double alpha = std::exp(-a_val * sp);

            for (int hh = 0; hh < num_householder; ++hh) {
                const float* k_src = row + q_dim + (h * num_householder + hh) * qk_dim;
                const float* v_src = row + q_dim + k_dim + (h * num_householder + hh) * v_dim;
                const double beta =
                    1.0 / (1.0 + std::exp(-static_cast<double>(
                                   beta_logits[static_cast<size_t>(t) * n_heads * num_householder +
                                               h * num_householder + hh])));
                double k_sq = 0.0;
                for (int j = 0; j < qk_dim; ++j) {
                    const double kv = static_cast<double>(k_src[j]);
                    k_sq += kv * kv;
                }
                const double k_inv = 1.0 / std::sqrt(k_sq + 1e-6);
                for (int j = 0; j < qk_dim; ++j) kbuf[j] = static_cast<double>(k_src[j]) * k_inv;

                for (int vi = 0; vi < v_dim; ++vi) {
                    double* srow = &state[(static_cast<size_t>(h) * v_dim + vi) * qk_dim];
                    if (hh == 0) {
                        for (int j = 0; j < qk_dim; ++j) srow[j] *= alpha;
                    }
                    double pred = 0.0;
                    for (int j = 0; j < qk_dim; ++j) pred += srow[j] * kbuf[j];
                    const double delta = beta * (static_cast<double>(v_src[vi]) - pred);
                    for (int j = 0; j < qk_dim; ++j) srow[j] += delta * kbuf[j];
                }
            }

            const float* q_src = row + h * qk_dim;
            double q_sq = 0.0;
            for (int j = 0; j < qk_dim; ++j) {
                const double qv = static_cast<double>(q_src[j]);
                qbuf[j] = qv;
                q_sq += qv * qv;
            }
            const double q_inv = 1.0 / std::sqrt(q_sq + 1e-6) * q_scale;
            for (int vi = 0; vi < v_dim; ++vi) {
                const double* srow = &state[(static_cast<size_t>(h) * v_dim + vi) * qk_dim];
                double sum = 0.0;
                for (int j = 0; j < qk_dim; ++j) sum += srow[j] * qbuf[j];
                out[static_cast<size_t>(t) * n_heads * v_dim + h * v_dim + vi] = sum * q_inv;
            }

            if (snap && t + 1 < T) {
                for (int vi = 0; vi < v_dim; ++vi) {
                    const double* srow = &state[(static_cast<size_t>(h) * v_dim + vi) * qk_dim];
                    const size_t base =
                        static_cast<size_t>(t) * snap_stride +
                        (static_cast<size_t>(h) * v_dim + vi) * qk_dim;
                    for (int j = 0; j < qk_dim; ++j) (*snap)[base + j] = srow[j];
                }
            }
        }
    }
}

struct RecOutputs {
    std::vector<float> out;
    std::vector<float> state;
    std::vector<float> snap;
};

// prep_mode: 0 = inline only, 1 = session threshold (prep when chunk >= 16), 2 = always prep.
RecOutputs run_recurrence_gpu(const std::vector<float>& qkv, const std::vector<float>& decay_logits,
                              const std::vector<float>& beta_logits, const std::vector<float>& a_log,
                              const std::vector<float>& dt_bias, const std::vector<float>& state0, int T,
                              int n_heads, int qk_dim, int v_dim, int num_householder, int prep_mode,
                              int chunk_len, bool want_snap, size_t snap_stride) {
    const int channels = n_heads * qk_dim + n_heads * num_householder * qk_dim +
                         n_heads * num_householder * v_dim;
    float* d_qkv = dalloc<float>(static_cast<size_t>(T) * channels);
    float* d_decay = dalloc<float>(static_cast<size_t>(T) * n_heads);
    float* d_beta = dalloc<float>(static_cast<size_t>(T) * n_heads * num_householder);
    float* d_a = dalloc<float>(n_heads);
    float* d_dt = dalloc<float>(n_heads);
    float* d_state = dalloc<float>(static_cast<size_t>(n_heads) * v_dim * qk_dim);
    float* d_out = dalloc<float>(static_cast<size_t>(T) * n_heads * v_dim);
    const int eff_chunk = chunk_len > 0 ? std::min(chunk_len, T) : T;
    float* d_prep = nullptr;
    if (prep_mode != 0) {
        size_t need = K::gdp_prep_scratch_floats(std::max(1, eff_chunk), n_heads, qk_dim, num_householder);
        if (need > 0) d_prep = dalloc<float>(need);
    }
    const size_t snap_rows = static_cast<size_t>(std::max(1, T - 1));
    float* d_snap = nullptr;
    if (want_snap) {
        d_snap = dalloc<float>(snap_rows * snap_stride);
        std::vector<float> sentinel(snap_rows * snap_stride, 7.25f);
        upload(d_snap, sentinel);
    }

    upload(d_qkv, qkv);
    upload(d_decay, decay_logits);
    upload(d_beta, beta_logits);
    upload(d_a, a_log);
    upload(d_dt, dt_bias);
    upload(d_state, state0);

    const size_t out_stride = static_cast<size_t>(n_heads) * v_dim;
    for (int t0 = 0; t0 < T; t0 += eff_chunk) {
        const int n = std::min(eff_chunk, T - t0);
        const bool use_prep = prep_mode == 2 || (prep_mode == 1 && n >= 16);
        const float* prep = nullptr;
        if (use_prep && d_prep) {
            K::gdp_prep(d_qkv + static_cast<size_t>(t0) * channels,
                        d_decay + static_cast<size_t>(t0) * n_heads,
                        d_beta + static_cast<size_t>(t0) * n_heads * num_householder, d_a, d_dt, d_prep, n, n_heads,
                        qk_dim, v_dim, num_householder, nullptr);
            prep = d_prep;
        }
        float* out_ptr = d_out + static_cast<size_t>(t0) * out_stride;
        float* snap_ptr = d_snap;
        size_t snap_stride_arg = snap_stride;
        if (want_snap) {
            // Full-window runs only: snapshots for chunked runs are not checked here.
            snap_stride_arg = snap_stride;
        }
        K::gdp_recurrence(d_state, d_qkv + static_cast<size_t>(t0) * channels,
                          d_decay + static_cast<size_t>(t0) * n_heads,
                          d_beta + static_cast<size_t>(t0) * n_heads * num_householder, d_a, d_dt, out_ptr, n,
                          n_heads, qk_dim, v_dim, num_householder, nullptr, want_snap ? snap_ptr : nullptr,
                          snap_stride_arg, prep);
    }
    ck(cudaDeviceSynchronize(), "recurrence sync");

    RecOutputs r;
    r.out = download(d_out, static_cast<size_t>(T) * out_stride);
    r.state = download(d_state, static_cast<size_t>(n_heads) * v_dim * qk_dim);
    if (want_snap) r.snap = download(d_snap, snap_rows * snap_stride);

    cudaFree(d_qkv);
    cudaFree(d_decay);
    cudaFree(d_beta);
    cudaFree(d_a);
    cudaFree(d_dt);
    cudaFree(d_state);
    cudaFree(d_out);
    if (d_prep) cudaFree(d_prep);
    if (d_snap) cudaFree(d_snap);
    return r;
}

std::vector<float> run_conv_gpu(const std::vector<float>& state0, const std::vector<float>& qkv_in,
                                const std::vector<float>& w, int T, int channels, int kernel_size, int chunk_len,
                                std::vector<float>* final_state, float* snap_out, size_t snap_rows, size_t snap_stride) {
    float* d_state = dalloc<float>(static_cast<size_t>(channels) * kHist);
    float* d_in = dalloc<float>(static_cast<size_t>(T) * channels);
    float* d_w = dalloc<float>(static_cast<size_t>(channels) * kernel_size);
    float* d_out = dalloc<float>(static_cast<size_t>(T) * channels);
    float* d_snap = nullptr;
    if (snap_out) {
        d_snap = dalloc<float>(snap_rows * snap_stride);
        std::vector<float> sentinel(snap_rows * snap_stride, 7.25f);
        upload(d_snap, sentinel);
    }
    upload(d_state, state0);
    upload(d_in, qkv_in);
    upload(d_w, w);

    const int eff_chunk = chunk_len > 0 ? std::min(chunk_len, T) : T;
    for (int t0 = 0; t0 < T; t0 += eff_chunk) {
        const int n = std::min(eff_chunk, T - t0);
        K::gdp_conv1d_silu(d_state, d_in + static_cast<size_t>(t0) * channels, d_w,
                           d_out + static_cast<size_t>(t0) * channels, n, channels, kernel_size, nullptr,
                           d_snap, d_snap ? snap_stride : 0);
    }
    ck(cudaDeviceSynchronize(), "conv sync");
    std::vector<float> out = download(d_out, static_cast<size_t>(T) * channels);
    if (final_state) *final_state = download(d_state, static_cast<size_t>(channels) * kHist);
    if (snap_out) {
        std::vector<float> snap = download(d_snap, snap_rows * snap_stride);
        std::memcpy(snap_out, snap.data(), snap.size() * sizeof(float));
    }
    cudaFree(d_state);
    cudaFree(d_in);
    cudaFree(d_w);
    cudaFree(d_out);
    if (d_snap) cudaFree(d_snap);
    return out;
}

void test_conv(int T, bool with_snap) {
    std::mt19937 rng(0xC0A7u + static_cast<uint32_t>(T) * 977u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> state0(static_cast<size_t>(kChannels) * kHist);
    std::vector<float> qkv_in(static_cast<size_t>(T) * kChannels);
    std::vector<float> w(static_cast<size_t>(kChannels) * kKernelSize);
    for (float& v : state0) v = dist(rng);
    for (float& v : qkv_in) v = dist(rng);
    for (float& v : w) v = 0.5f * dist(rng);

    const size_t snap_rows = static_cast<size_t>(std::max(1, T - 1));
    const size_t snap_stride = static_cast<size_t>(kChannels) * kHist + 64;
    std::vector<double> snap_ref;
    if (with_snap) {
        snap_ref.assign(snap_rows * snap_stride, 7.25);
        snap_ref.resize(snap_rows * snap_stride);
        // Only the valid fields are written below; initialize to the sentinel first.
        std::fill(snap_ref.begin(), snap_ref.end(), 7.25);
    }
    std::vector<double> out_ref;
    std::vector<double> state_ref;
    conv_cpu_ref(T, state0, qkv_in, w, kKernelSize, kChannels, out_ref, state_ref,
                 with_snap ? &snap_ref : nullptr, snap_stride);

    std::vector<float> gpu_snap(with_snap ? snap_rows * snap_stride : 0);
    std::vector<float> gpu_state;
    std::vector<float> gpu_out =
        run_conv_gpu(state0, qkv_in, w, T, kChannels, kKernelSize, 0, &gpu_state, with_snap ? gpu_snap.data() : nullptr,
                     snap_rows, snap_stride);

    const double atol = 5e-5;
    const double rtol = 5e-5;
    char name[128];
    std::snprintf(name, sizeof(name), "conv T=%d out", T);
    report(name, compare_vec(gpu_out, out_ref, atol, rtol), atol, rtol);
    std::snprintf(name, sizeof(name), "conv T=%d state", T);
    report(name, compare_vec(gpu_state, state_ref, atol, rtol), atol, rtol);
    if (with_snap) {
        std::snprintf(name, sizeof(name), "conv T=%d snap", T);
        report(name, compare_vec(gpu_snap, snap_ref, atol, rtol), atol, rtol);
    }

    if (T == 512) {
        const double indep_tol = 1e-5;
        for (int chunk : {7, 16, 64, 128}) {
            std::vector<float> chunk_state;
            std::vector<float> chunk_out = run_conv_gpu(state0, qkv_in, w, T, kChannels, kKernelSize, chunk, &chunk_state,
                                                        nullptr, 0, 0);
            std::snprintf(name, sizeof(name), "conv T=%d chunk=%d out", T, chunk);
            report(name, compare_vec(chunk_out, std::vector<double>(gpu_out.begin(), gpu_out.end()), indep_tol,
                                     indep_tol),
                   indep_tol, indep_tol);
            std::snprintf(name, sizeof(name), "conv T=%d chunk=%d state", T, chunk);
            report(name, compare_vec(chunk_state, std::vector<double>(gpu_state.begin(), gpu_state.end()), indep_tol,
                                     indep_tol),
                   indep_tol, indep_tol);
        }
    }
}

void test_recurrence(int T, bool with_snap) {
    std::mt19937 rng(0x6D9u + static_cast<uint32_t>(T) * 1319u);
    std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sdist(-0.25f, 0.25f);
    std::vector<float> qkv(static_cast<size_t>(T) * kChannels);
    std::vector<float> decay(static_cast<size_t>(T) * kHeads);
    std::vector<float> beta(static_cast<size_t>(T) * kHeads * kNumHouseholder);
    std::vector<float> a_log(kHeads);
    std::vector<float> dt_bias(kHeads);
    std::vector<float> state0(static_cast<size_t>(kHeads) * kVdim * kQkDim);
    for (float& v : qkv) v = qdist(rng);
    for (float& v : decay) v = qdist(rng);
    for (float& v : beta) v = 2.0f * qdist(rng);
    for (float& v : a_log) v = qdist(rng);
    for (float& v : dt_bias) v = qdist(rng);
    for (float& v : state0) v = sdist(rng);

    const size_t snap_rows = static_cast<size_t>(std::max(1, T - 1));
    const size_t snap_stride = static_cast<size_t>(kHeads) * kVdim * kQkDim + 64;
    std::vector<double> snap_ref;
    if (with_snap) snap_ref.assign(snap_rows * snap_stride, 7.25);
    std::vector<double> out_ref;
    std::vector<double> state_ref;
    recurrence_cpu_ref(T, qkv, decay, beta, a_log, dt_bias, state0, kHeads, kQkDim, kVdim, kNumHouseholder, out_ref,
                       state_ref, with_snap ? &snap_ref : nullptr, snap_stride);

    const double atol = 2e-4;
    const double rtol = 2e-4;
    auto check = [&](const char* tag, int prep_mode, bool want_snap) {
        RecOutputs r = run_recurrence_gpu(qkv, decay, beta, a_log, dt_bias, state0, T, kHeads, kQkDim, kVdim,
                                          kNumHouseholder, prep_mode, 0, want_snap, snap_stride);
        char name[128];
        std::snprintf(name, sizeof(name), "recurrence T=%d %s out", T, tag);
        report(name, compare_vec(r.out, out_ref, atol, rtol), atol, rtol);
        std::snprintf(name, sizeof(name), "recurrence T=%d %s state", T, tag);
        report(name, compare_vec(r.state, state_ref, atol, rtol), atol, rtol);
        if (want_snap) {
            std::snprintf(name, sizeof(name), "recurrence T=%d %s snap", T, tag);
            report(name, compare_vec(r.snap, snap_ref, atol, rtol), atol, rtol);
        }
        return r;
    };

    RecOutputs inline_out = check("inline", 0, with_snap);
    RecOutputs prep_out = check("prep", 2, with_snap);
    RecOutputs session_out = (T >= 16) ? prep_out : check("session", 1, with_snap);

    const double parity_tol = 1e-5;
    char name[128];
    std::snprintf(name, sizeof(name), "recurrence T=%d prep-vs-inline out", T);
    report(name,
           compare_vec(prep_out.out, std::vector<double>(inline_out.out.begin(), inline_out.out.end()), parity_tol,
                       parity_tol),
           parity_tol, parity_tol);
    std::snprintf(name, sizeof(name), "recurrence T=%d prep-vs-inline state", T);
    report(name,
           compare_vec(prep_out.state, std::vector<double>(inline_out.state.begin(), inline_out.state.end()),
                       parity_tol, parity_tol),
           parity_tol, parity_tol);

    if (T == 512) {
        const double indep_tol = 1e-5;
        const std::vector<double> full_out(session_out.out.begin(), session_out.out.end());
        const std::vector<double> full_state(session_out.state.begin(), session_out.state.end());
        for (int chunk : {7, 16, 64, 128}) {
            RecOutputs c = run_recurrence_gpu(qkv, decay, beta, a_log, dt_bias, state0, T, kHeads, kQkDim, kVdim,
                                              kNumHouseholder, 1, chunk, false, snap_stride);
            std::snprintf(name, sizeof(name), "recurrence T=%d chunk=%d out", T, chunk);
            report(name, compare_vec(c.out, full_out, indep_tol, indep_tol), indep_tol, indep_tol);
            std::snprintf(name, sizeof(name), "recurrence T=%d chunk=%d state", T, chunk);
            report(name, compare_vec(c.state, full_state, indep_tol, indep_tol), indep_tol, indep_tol);
        }
    }
}

void test_prompt_scan(int T) {
    std::mt19937 rng(0x9157u + static_cast<uint32_t>(T) * 3571u);
    std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);
    std::vector<float> state0(static_cast<size_t>(kChannels) * kHist);
    std::vector<float> proj(static_cast<size_t>(T) * kChannels);
    std::vector<float> w(static_cast<size_t>(kChannels) * kKernelSize);
    for (float& v : state0) v = qdist(rng);
    for (float& v : proj) v = qdist(rng);
    for (float& v : w) v = 0.5f * qdist(rng);
    std::vector<float> decay(static_cast<size_t>(T) * kHeads);
    std::vector<float> beta(static_cast<size_t>(T) * kHeads * kNumHouseholder);
    std::vector<float> a_log(kHeads), dt_bias(kHeads);
    for (float& v : decay) v = qdist(rng);
    for (float& v : beta) v = 2.0f * qdist(rng);
    for (float& v : a_log) v = qdist(rng);
    for (float& v : dt_bias) v = qdist(rng);
    std::vector<float> ssm0(static_cast<size_t>(kHeads) * kVdim * kQkDim);
    for (float& v : ssm0) v = 0.25f * qdist(rng);

    // CPU reference: the post-SiLU convolution then the sequential delta-product recurrence.
    std::vector<double> conv_ref, state_ref, out_ref, ssm_ref;
    conv_cpu_ref(T, state0, proj, w, kKernelSize, kChannels, conv_ref, state_ref, nullptr, 0);
    std::vector<float> conv_ref_f(conv_ref.begin(), conv_ref.end());
    recurrence_cpu_ref(T, conv_ref_f, decay, beta, a_log, dt_bias, ssm0, kHeads, kQkDim, kVdim, kNumHouseholder,
                       out_ref, ssm_ref, nullptr, 0);

    const int ab_stride = K::gdp_prompt_ab_stride(kHeads, kNumHouseholder);
    const size_t ab_floats = K::gdp_prompt_ab_scratch_floats(T, kHeads, kNumHouseholder);
    float* d_proj = dalloc<float>(proj.size());
    float* d_w = dalloc<float>(w.size());
    float* d_conv_state = dalloc<float>(state0.size());
    float* d_conv_out = dalloc<float>(proj.size());
    float* d_ab = dalloc<float>(ab_floats);
    float* d_decay = dalloc<float>(decay.size());
    float* d_beta = dalloc<float>(beta.size());
    float* d_a = dalloc<float>(a_log.size());
    float* d_dt = dalloc<float>(dt_bias.size());
    float* d_ssm = dalloc<float>(ssm0.size());
    float* d_out = dalloc<float>(static_cast<size_t>(T) * kHeads * kVdim);
    upload(d_proj, proj);
    upload(d_w, w);
    upload(d_conv_state, state0);
    upload(d_decay, decay);
    upload(d_beta, beta);
    upload(d_a, a_log);
    upload(d_dt, dt_bias);
    upload(d_ssm, ssm0);

    K::gdp_conv_prep(d_proj, d_w, d_conv_state, d_decay, d_beta, d_a, d_dt, d_conv_out, d_ab, ab_stride, T, kHeads,
                     kQkDim, kVdim, kNumHouseholder, kKernelSize, 0);
    ck(cudaGetLastError(), "prompt conv_prep launch");
    K::gdp_gram(d_conv_out, d_ab, ab_stride, T, kHeads, kVdim, kNumHouseholder, 0);
    ck(cudaGetLastError(), "prompt gram launch");
    K::gdp_scan_prompt(d_conv_out, d_ab, ab_stride, d_ssm, d_out, T, kHeads, kVdim, kNumHouseholder, 0);
    ck(cudaGetLastError(), "prompt scan launch");
    ck(cudaDeviceSynchronize(), "prompt scan sync");

    std::vector<float> gpu_out = download(d_out, static_cast<size_t>(T) * kHeads * kVdim);
    std::vector<float> gpu_state = download(d_ssm, ssm0.size());
    std::vector<float> gpu_conv_state = download(d_conv_state, state0.size());
    char name[128];
    std::snprintf(name, sizeof(name), "prompt scan T=%d out", T);
    report(name, compare_vec(gpu_out, out_ref, 5e-4, 5e-4), 5e-4, 5e-4);
    std::snprintf(name, sizeof(name), "prompt scan T=%d state", T);
    report(name, compare_vec(gpu_state, ssm_ref, 5e-4, 5e-4), 5e-4, 5e-4);
    std::snprintf(name, sizeof(name), "prompt scan T=%d conv_state", T);
    report(name, compare_vec(gpu_conv_state, state_ref, 5e-5, 5e-5), 5e-5, 5e-5);

    cudaFree(d_proj);
    cudaFree(d_w);
    cudaFree(d_conv_state);
    cudaFree(d_conv_out);
    cudaFree(d_ab);
    cudaFree(d_decay);
    cudaFree(d_beta);
    cudaFree(d_a);
    cudaFree(d_dt);
    cudaFree(d_ssm);
    cudaFree(d_out);
}

void test_segs_parity() {
    // 4 heterogeneous segments: mixed lengths {1, 3, 2, 4} and mixed in-place vs record/keep_ssm modes.
    constexpr int kSegs = 4;
    const int lens[kSegs] = {1, 3, 2, 4};
    const bool record_mode[kSegs] = {false, true, false, true};
    int row0[kSegs + 1] = {};
    for (int s = 0; s < kSegs; ++s) row0[s + 1] = row0[s] + lens[s];
    const int total_T = row0[kSegs];

    std::mt19937 rng(0x5E65u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<float> conv_w(static_cast<size_t>(kChannels) * kKernelSize);
    std::vector<float> a_log(kHeads), dt_bias(kHeads);
    for (float& v : conv_w) v = 0.5f * dist(rng);
    for (float& v : a_log) v = 0.25f * dist(rng);
    for (float& v : dt_bias) v = 0.25f * dist(rng);

    std::vector<float> qkv_in(static_cast<size_t>(total_T) * kChannels);
    std::vector<float> dec_in(static_cast<size_t>(total_T) * kHeads);
    std::vector<float> beta_in(static_cast<size_t>(total_T) * kHeads * kNumHouseholder);
    for (float& v : qkv_in) v = dist(rng);
    for (float& v : dec_in) v = dist(rng);
    for (float& v : beta_in) v = dist(rng);

    const size_t conv_st_elems = static_cast<size_t>(kChannels) * kHist;
    const size_t ssm_elems = static_cast<size_t>(kHeads) * kVdim * kQkDim;
    std::vector<std::vector<float>> conv0(kSegs), ssm0(kSegs);
    for (int s = 0; s < kSegs; ++s) {
        conv0[s].resize(conv_st_elems);
        ssm0[s].resize(ssm_elems);
        for (float& v : conv0[s]) v = dist(rng);
        for (float& v : ssm0[s]) v = 0.2f * dist(rng);
    }

    float* d_qkv_in = dalloc<float>(qkv_in.size());
    float* d_conv_w = dalloc<float>(conv_w.size());
    float* d_qkv_bat = dalloc<float>(qkv_in.size());
    float* d_qkv_solo = dalloc<float>(qkv_in.size());
    float* d_dec = dalloc<float>(dec_in.size());
    float* d_beta = dalloc<float>(beta_in.size());
    float* d_a = dalloc<float>(kHeads);
    float* d_dt = dalloc<float>(kHeads);
    float* d_y_bat = dalloc<float>(static_cast<size_t>(total_T) * kHeads * kVdim);
    float* d_y_solo = dalloc<float>(static_cast<size_t>(total_T) * kHeads * kVdim);
    upload(d_qkv_in, qkv_in);
    upload(d_conv_w, conv_w);
    upload(d_dec, dec_in);
    upload(d_beta, beta_in);
    upload(d_a, a_log);
    upload(d_dt, dt_bias);

    K::GdpSegTable segs{};
    segs.n = kSegs;
    for (int s = 0; s <= kSegs; ++s) segs.row0[s] = row0[s];

    std::vector<float*> d_conv_bat(kSegs), d_conv_solo(kSegs), d_ssm_bat(kSegs), d_ssm_solo(kSegs);
    std::vector<float*> d_rec_bat(kSegs, nullptr), d_rec_solo(kSegs, nullptr);
    for (int s = 0; s < kSegs; ++s) {
        d_conv_bat[s] = dalloc<float>(conv_st_elems);
        d_conv_solo[s] = dalloc<float>(conv_st_elems);
        d_ssm_bat[s] = dalloc<float>(ssm_elems);
        d_ssm_solo[s] = dalloc<float>(ssm_elems);
        upload(d_conv_bat[s], conv0[s]);
        upload(d_conv_solo[s], conv0[s]);
        upload(d_ssm_bat[s], ssm0[s]);
        upload(d_ssm_solo[s], ssm0[s]);
        segs.conv_state[s] = d_conv_bat[s];
        segs.ssm_state[s] = d_ssm_bat[s];
        if (record_mode[s]) {
            d_rec_bat[s] = dalloc<float>(static_cast<size_t>(lens[s]) * kChannels);
            d_rec_solo[s] = dalloc<float>(static_cast<size_t>(lens[s]) * kChannels);
            segs.rec_in[s] = d_rec_bat[s];
            segs.keep_ssm[s] = 1;
        }
    }

    K::gdp_conv1d_silu_segs(segs, d_qkv_in, d_conv_w, d_qkv_bat, kChannels, kKernelSize, nullptr);
    K::gdp_recurrence_segs(segs, d_qkv_bat, d_dec, d_beta, d_a, d_dt, d_y_bat, kHeads, kQkDim, kVdim, kNumHouseholder,
                           nullptr);

    for (int s = 0; s < kSegs; ++s) {
        const size_t qoff = static_cast<size_t>(row0[s]) * kChannels;
        const size_t doff = static_cast<size_t>(row0[s]) * kHeads;
        const size_t boff = static_cast<size_t>(row0[s]) * kHeads * kNumHouseholder;
        const size_t yoff = static_cast<size_t>(row0[s]) * kHeads * kVdim;
        if (record_mode[s]) {
            K::gdp_conv1d_silu_record(d_conv_solo[s], d_qkv_in + qoff, d_conv_w, d_qkv_solo + qoff, d_rec_solo[s],
                                      lens[s], kChannels, kKernelSize, nullptr);
            float* d_tmp_ssm = dalloc<float>(ssm_elems);
            K::gdp_recurrence(d_ssm_solo[s], d_qkv_solo + qoff, d_dec + doff, d_beta + boff, d_a, d_dt,
                              d_y_solo + yoff, lens[s], kHeads, kQkDim, kVdim, kNumHouseholder, nullptr, nullptr, 0,
                              nullptr, d_tmp_ssm);
            ck(cudaDeviceSynchronize(), "segs solo sync");
            cudaFree(d_tmp_ssm);
        } else {
            K::gdp_conv1d_silu(d_conv_solo[s], d_qkv_in + qoff, d_conv_w, d_qkv_solo + qoff, lens[s], kChannels,
                               kKernelSize, nullptr);
            K::gdp_recurrence(d_ssm_solo[s], d_qkv_solo + qoff, d_dec + doff, d_beta + boff, d_a, d_dt,
                              d_y_solo + yoff, lens[s], kHeads, kQkDim, kVdim, kNumHouseholder, nullptr);
        }
    }
    ck(cudaDeviceSynchronize(), "segs parity sync");

    report("segs conv_out vs solo", compare_vec(download(d_qkv_bat, qkv_in.size()), download(d_qkv_solo, qkv_in.size()), 0.0, 0.0), 0.0, 0.0);
    report("segs rec_y vs solo", compare_vec(download(d_y_bat, static_cast<size_t>(total_T) * kHeads * kVdim), download(d_y_solo, static_cast<size_t>(total_T) * kHeads * kVdim), 0.0, 0.0), 0.0, 0.0);
    for (int s = 0; s < kSegs; ++s) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "segs[%d] conv_state vs solo", s);
        report(nm, compare_vec(download(d_conv_bat[s], conv_st_elems), download(d_conv_solo[s], conv_st_elems), 0.0, 0.0), 0.0, 0.0);
        std::snprintf(nm, sizeof(nm), "segs[%d] ssm_state vs solo", s);
        report(nm, compare_vec(download(d_ssm_bat[s], ssm_elems), download(d_ssm_solo[s], ssm_elems), 0.0, 0.0), 0.0, 0.0);
        if (record_mode[s]) {
            std::snprintf(nm, sizeof(nm), "segs[%d] rec_in vs solo", s);
            const size_t n = static_cast<size_t>(lens[s]) * kChannels;
            report(nm, compare_vec(download(d_rec_bat[s], n), download(d_rec_solo[s], n), 0.0, 0.0), 0.0, 0.0);
        }
        cudaFree(d_conv_bat[s]);
        cudaFree(d_conv_solo[s]);
        cudaFree(d_ssm_bat[s]);
        cudaFree(d_ssm_solo[s]);
        if (d_rec_bat[s]) cudaFree(d_rec_bat[s]);
        if (d_rec_solo[s]) cudaFree(d_rec_solo[s]);
    }
    cudaFree(d_qkv_in);
    cudaFree(d_conv_w);
    cudaFree(d_qkv_bat);
    cudaFree(d_qkv_solo);
    cudaFree(d_dec);
    cudaFree(d_beta);
    cudaFree(d_a);
    cudaFree(d_dt);
    cudaFree(d_y_bat);
    cudaFree(d_y_solo);
}

void test_segs_keep_ssm_generic() {
    constexpr int heads = 1, qk_dim = 64, v_dim = 2, householder = 1, rows = 1;
    const size_t channels = static_cast<size_t>(heads) * qk_dim + static_cast<size_t>(heads) * householder * qk_dim +
                            static_cast<size_t>(heads) * householder * v_dim;
    const size_t state_elems = static_cast<size_t>(heads) * v_dim * qk_dim;
    std::vector<float> qkv(channels, 1.0f), dec(1, 0.0f), beta(1, 0.0f), a(1, 0.0f), dt(1, 0.0f);
    std::vector<float> initial(state_elems, 0.0f);
    float* d_qkv = dalloc<float>(qkv.size());
    float* d_dec = dalloc<float>(dec.size());
    float* d_beta = dalloc<float>(beta.size());
    float* d_a = dalloc<float>(a.size());
    float* d_dt = dalloc<float>(dt.size());
    float* d_out = dalloc<float>(static_cast<size_t>(rows) * heads * v_dim);
    float* d_state = dalloc<float>(state_elems);
    upload(d_qkv, qkv);
    upload(d_dec, dec);
    upload(d_beta, beta);
    upload(d_a, a);
    upload(d_dt, dt);
    upload(d_state, initial);

    K::GdpSegTable segs{};
    segs.n = 1;
    segs.row0[0] = 0;
    segs.row0[1] = rows;
    segs.ssm_state[0] = d_state;
    segs.keep_ssm[0] = 1;  // ssm_out remains null: replay must preserve the initial state.
    K::gdp_recurrence_segs(segs, d_qkv, d_dec, d_beta, d_a, d_dt, d_out, heads, qk_dim, v_dim, householder, nullptr);
    ck(cudaDeviceSynchronize(), "generic keep_ssm sync");
    report("generic keep_ssm preserves state", compare_vec(download(d_state, state_elems), initial, 0.0, 0.0), 0.0, 0.0);

    cudaFree(d_qkv);
    cudaFree(d_dec);
    cudaFree(d_beta);
    cudaFree(d_a);
    cudaFree(d_dt);
    cudaFree(d_out);
    cudaFree(d_state);
}

void test_gdp_recurrence_generic_ssm_out_heads() {
    constexpr int heads = 2, qk_dim = 64, v_dim = 2, householder = 1, T = 2;
    const size_t channels = static_cast<size_t>(heads) * qk_dim + static_cast<size_t>(heads) * householder * qk_dim +
                            static_cast<size_t>(heads) * householder * v_dim;
    const size_t state_elems = static_cast<size_t>(heads) * v_dim * qk_dim;
    std::vector<float> qkv(channels * T), dec(T * heads), beta(T * heads * householder), a(heads), dt(heads), initial(state_elems);
    for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = 0.03f * static_cast<float>(i % 19) - 0.25f;
    for (size_t i = 0; i < dec.size(); ++i) dec[i] = 0.07f * static_cast<float>(i);
    for (size_t i = 0; i < beta.size(); ++i) beta[i] = -0.2f + 0.05f * static_cast<float>(i);
    for (int h = 0; h < heads; ++h) {
        a[h] = 0.1f * h;
        dt[h] = -0.15f * h;
    }
    for (size_t i = 0; i < initial.size(); ++i) initial[i] = 0.01f * static_cast<float>(i % 11) - 0.04f;

    std::vector<double> expected_out, expected_state;
    recurrence_cpu_ref(T, qkv, dec, beta, a, dt, initial, heads, qk_dim, v_dim, householder,
                       expected_out, expected_state, nullptr, 0);

    float* d_qkv = dalloc<float>(qkv.size());
    float* d_dec = dalloc<float>(dec.size());
    float* d_beta = dalloc<float>(beta.size());
    float* d_a = dalloc<float>(a.size());
    float* d_dt = dalloc<float>(dt.size());
    float* d_out = dalloc<float>(static_cast<size_t>(T) * heads * v_dim);
    float* d_state = dalloc<float>(state_elems);
    float* d_ssm_out = dalloc<float>(state_elems);
    upload(d_qkv, qkv);
    upload(d_dec, dec);
    upload(d_beta, beta);
    upload(d_a, a);
    upload(d_dt, dt);
    upload(d_state, initial);
    upload(d_ssm_out, initial);

    K::gdp_recurrence(d_state, d_qkv, d_dec, d_beta, d_a, d_dt, d_out, T, heads, qk_dim, v_dim, householder,
                      nullptr, nullptr, 0, nullptr, d_ssm_out);
    ck(cudaDeviceSynchronize(), "generic ssm_out heads sync");
    report("generic ssm_out token output", compare_vec(download(d_out, static_cast<size_t>(T) * heads * v_dim), expected_out, 1e-4, 1e-4), 1e-4, 1e-4);
    report("generic ssm_out per-head layout", compare_vec(download(d_ssm_out, state_elems), expected_state, 1e-4, 1e-4), 1e-4, 1e-4);

    cudaFree(d_qkv);
    cudaFree(d_dec);
    cudaFree(d_beta);
    cudaFree(d_a);
    cudaFree(d_dt);
    cudaFree(d_out);
    cudaFree(d_state);
    cudaFree(d_ssm_out);
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    if (cudaSetDevice(0) != cudaSuccess) return 77;

    std::printf("gdp_kernels_parity: heads=%d qk=%d v=%d hh=%d kernel=%d channels=%d\n", kHeads, kQkDim, kVdim,
                kNumHouseholder, kKernelSize, kChannels);

    for (int T : {1, 4, 64, 512}) {
        test_conv(T, T == 4 || T == 64);
    }
    test_conv(65, false);

    for (int T : {1, 4, 64, 512}) {
        test_recurrence(T, T == 4);
    }
    test_prompt_scan(16);
    test_prompt_scan(31);
    test_prompt_scan(64);
    test_prompt_scan(257);
    test_prompt_scan(512);
    test_segs_parity();
    test_segs_keep_ssm_generic();
    test_gdp_recurrence_generic_ssm_out_heads();

    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d cases)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
