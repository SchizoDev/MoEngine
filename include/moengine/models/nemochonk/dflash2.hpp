// include/moengine/models/nemochonk/dflash2.hpp - NemoChonk wrapper around shared moengine::spec::Dflash2Drafter.
#pragma once

#include "moengine/core/model_file.hpp"
#include "moengine/spec/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::models::nemochonk {

struct DenseMatrix;

struct Dflash2Config : spec::Dflash2Config {
    /// meta.dflash2 of a NemoChonk checkpoint, checked against the target's widths; false with `err` when it cannot run.
    static bool from_meta(const core::Json& meta, int64_t n_embd, int64_t n_layers, uint64_t section_bytes,
                          Dflash2Config& out, std::string& err);
};

/// NemoChonk BF16 DFlash 2 block drafter: loads the checkpoint weights verbatim (never silently quantized) and binds
/// the target embedding gather and MXFP8 output-head top-k count using shared moengine::spec::Dflash2Drafter.
class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    static constexpr int kTapRows = spec::Dflash2Drafter::kTapRows;

    static uint64_t plan_bytes(const Dflash2Config& c, int64_t n_embd, int64_t n_layers, int sessions,
                               uint64_t section_bytes, int64_t n_vocab,
                               spec::Dflash2WeightFormat wf = spec::Dflash2WeightFormat::Bf16);
    bool load(const core::FileRange& section, const core::Json& meta, int64_t n_embd, int64_t n_layers, int sessions,
              spec::Dflash2WeightFormat wf, std::string& err);
    bool bind(const DenseMatrix* head, const uint16_t* tok_embeddings, int64_t n_vocab, std::string& err);

    bool on() const { return core_.on(); }
    const spec::Dflash2Config& config() const { return core_.config(); }
    int drafts() const { return core_.drafts(); }

    float* taps(int lane) const { return core_.taps(lane); }
    int64_t tap_ld() const { return core_.tap_ld(); }
    int tap_slot(int64_t l) const { return core_.tap_slot(l); }

    bool commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err) {
        return core_.commit(lane, sess, row0, n, pos, s, err);
    }
    bool commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                       std::string& err) {
        return core_.commit_window(sess, row0, n, pos, count, s, err);
    }
    bool draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
               const moengine::kernels::CandidateDraw& draw = {}) {
        const bool ok = core_.draft(sess, anchor, pos, s, err, draw);
        ms_draft = core_.ms_draft;
        rounds = core_.rounds;
        return ok;
    }
    int take(cudaStream_t s, int32_t* ids, float* conf, int max_n) { return core_.take(s, ids, conf, max_n); }

    double ms_draft = 0;
    int64_t rounds = 0;

private:
    void* dev(size_t bytes, bool& ok);

    spec::Dflash2Drafter core_;
    int64_t n_embd_ = 0;
    int64_t n_vocab_ = 0;
    const DenseMatrix* head_ = nullptr;
    std::vector<void*> head_allocs_;
    void* hq_ = nullptr;
    float* logits_ = nullptr;
    float* lp_scr_ = nullptr;
    int32_t* picks_ = nullptr;
};

}  // namespace moengine::models::nemochonk
