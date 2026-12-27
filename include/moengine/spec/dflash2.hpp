// include/moengine/spec/dflash2.hpp - shared, model-agnostic DFlash 2 block drafter on the GPU.
//
// Reusable across model families:
// - Supports arbitrary grouped dynamic convolution kernel sizes (`conv_kernel >= 1`, e.g. 2 or 4)
// - Supports per-layer `sliding_attention` vs `full_attention` and `no_rope_layers`
// - Tagged weight storage (`Dflash2WeightFormat::Bf16` verbatim default, explicit `W4A16Nvfp4` extension point; never
//   silently quantizes weights)
// - Model-agnostic target binding (`Dflash2TargetHooks` for token embedding gather and target output-head top-k scoring)
// - Supports both linear-chain drafting (`candidate_path`) and best-first tree drafting (`candidate_tree` -> `DraftTree`)
#pragma once

#include "moengine/core/model_file.hpp"
#include "moengine/kernels/dense_ops.hpp"
#include "moengine/kernels/window_gemm.hpp"
#include "moengine/spec/dflash2_checks.hpp"
#include "moengine/spec/dflash2_config.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace moengine::spec {

/// Model-agnostic target hooks bound onto the drafter: embedding gather and output-head top-k scoring.
struct Dflash2TargetHooks {
    /// Gather `T` token embeddings for device token ids `d_tok[0..T)` into `d_out[T][n_embd]` fp32 on `s`.
    std::function<void(const int32_t* d_tok, int T, float* d_out, cudaStream_t s)> embed;
    /// Score `T` RMS-normed hidden rows `d_xn[T][n_embd]` fp32 against the target's output head and write each row's
    /// top-`top_k` candidates (ids + raw logits or logprobs) into `d_lp` (`lp_stride` floats/row, `row_logprobs` layout).
    std::function<void(const float* d_xn, int T, int top_k, float* d_lp, int lp_stride, cudaStream_t s)> score_topk;
};

/// Tagged device storage for a single projection matrix.
struct Dflash2Matrix {
    Dflash2WeightFormat format = Dflash2WeightFormat::Bf16;
    kernels::wgemm::Format gemm_format = kernels::wgemm::Format::Bf16;
    const uint8_t* data = nullptr;
    const float* scale = nullptr;   ///< NVFP4 per-matrix FP32 multiplier (null for Bf16/Q8)
    int64_t rows = 0;
    int64_t cols = 0;
};

class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// Default bounded ring capacity for `full_attention` layers when no tighter `full_kv_cap` is given.
    static constexpr int64_t kDefaultFullAttentionWindow = 16384;

    /// Estimated device bytes placed by `load` for `sessions` ring sets (weights, rings, scratch).
    static uint64_t plan_bytes(const Dflash2Config& c, const Dflash2TargetGeom& geom, int sessions,
                               uint64_t section_bytes, Dflash2WeightFormat wf = Dflash2WeightFormat::Bf16,
                               int64_t full_kv_cap = 0);

    /// Reads the section's weights to the current device in `wf` (`Bf16` verbatim by default; never silently quantizes)
    /// and allocates `sessions` ring sets. `full_kv_cap` sets the max window for `full_attention` layers (0 -> default).
    bool load(const core::FileRange& section, const core::Json& meta, const Dflash2TargetGeom& geom, int sessions,
              Dflash2WeightFormat wf, std::string& err, int64_t full_kv_cap = 0, bool allow_last_target = true);

    /// Binds target embedding gather and output-head top-k scorer hooks, checking selector vocab parity.
    bool bind(Dflash2TargetHooks hooks, int64_t n_vocab, std::string& err);

    bool on() const { return loaded_; }
    const Dflash2Config& config() const { return c_; }
    int drafts() const { return c_.block - 1; }
    int64_t selector_rows() const { return sel_rows_; }
    int64_t layer_cap(int l) const { return l >= 0 && (size_t) l < layer_cap_.size() ? layer_cap_[(size_t) l] : 0; }

    /// Device tap buffers: [kTapRows][targets][n_embd] fp32, lane 0 for decode windows, lane 1 for prompt prefill.
    static constexpr int kTapRows = 2048;
    float* taps(int lane) const { return lane_[lane].taps; }
    int64_t tap_ld() const { return (int64_t) c_.targets.size() * n_embd_; }
    /// The tap slot index for target layer/block `l`, or -1 if not tapped.
    int tap_slot(int64_t l) const;

    /// Context commit: tap rows `[row0, row0 + n)` of `lane` are positions `pos .. pos + n - 1` of session `sess`.
    bool commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// Batched context commit on lane 0 across `count` sessions in one projection pass.
    bool commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                       std::string& err);

    /// Linear-chain draft of `block - 1` tokens from `anchor` at `pos` for session `sess`.
    bool draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
               const kernels::CandidateDraw& draw = {});
    /// Reads back the linear-chain draft tokens and confidences (syncs `s`).
    int take(cudaStream_t s, int32_t* ids, float* conf, int max_n);

    /// Best-first candidate tree draft (`n_nodes` in `[2, min(32, block)]`, node 0 = anchor) at `pos` for session `sess`.
    bool draft_tree(int sess, int32_t anchor, int64_t pos, int n_nodes, cudaStream_t s, std::string& err);
    /// Reads back the last drafted tree into `out` (syncs `s`).
    bool take_tree(cudaStream_t s, kernels::DraftTree& out);

    double ms_draft = 0;
    int64_t rounds = 0;

private:
    struct Layer {
        Dflash2Matrix q, k, v, o, gate, up, down, conv_a, conv_f;
        float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        float *base_a = nullptr, *base_f = nullptr;
    };
    struct Ring {
        uint16_t *k = nullptr, *v = nullptr;
    };
    bool run_backbone_and_score(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err);
    void gemm(const uint16_t* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
              const kernels::wgemm::Workspace& ws, cudaStream_t s) const;
    void gemm(const Dflash2Matrix* w, float* const* y, int n, const void* act, int T,
              const kernels::wgemm::Workspace& ws, cudaStream_t s) const;
    void* dev(size_t bytes, bool& ok);

    Dflash2Config c_;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    std::vector<int64_t> layer_cap_;   // per-layer KV ring capacity
    int64_t max_cap_ = 0;
    std::vector<void*> allocs_;
    uint8_t* w_ = nullptr;             // BF16 weights: whole section bytes on device
    bool loaded_ = false;
    kernels::wgemm::Format big_ = kernels::wgemm::Format::Bf16;
    kernels::wgemm::Format small_ = kernels::wgemm::Format::Bf16;
    Dflash2Matrix fc_;
    const uint16_t *sel_h_ = nullptr, *pred_ = nullptr, *succ_ = nullptr;
    float *hidden_norm_ = nullptr, *norm_ = nullptr;
    std::vector<Layer> L_;
    std::vector<std::vector<Ring>> rings_;   // [session][layer]
    Dflash2TargetHooks hooks_;
    bool bound_ = false;

    struct Lane {
        float* taps = nullptr;
        void* act = nullptr;
        float *ctx = nullptr, *kb = nullptr, *vb = nullptr;
        int32_t* pos3 = nullptr;
        int32_t* h_pos = nullptr;
        int64_t at = 0;
        kernels::wgemm::Workspace ws;
    };
    static constexpr int kStages = 4;
    Lane lane_[2];
    cudaStream_t own_ = nullptr;
    void* act_ = nullptr;
    void* act_h_ = nullptr;
    float *xn_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *x_ = nullptr, *bh_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qo_ = nullptr, *ao_ = nullptr, *tmp_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr, *h_ = nullptr, *att_scr_ = nullptr, *lp_ = nullptr;
    float* selh_ = nullptr;
    int32_t *tok_ = nullptr, *pos3_ = nullptr, *ids_ = nullptr;
    kernels::DraftTree* d_tree_ = nullptr;
    kernels::DraftTree* h_tree_ = nullptr;
    int64_t sel_rows_ = 0;
    float* conf_ = nullptr;
    int32_t *h_meta_ = nullptr, *h_ids_ = nullptr;
    float* h_conf_ = nullptr;
    int64_t att_cells_ = 0;
};

}  // namespace moengine::spec
