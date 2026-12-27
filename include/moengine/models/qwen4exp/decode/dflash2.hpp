// include/moengine/models/qwen4exp/decode/dflash2.hpp - Qwen4Exp wrapper around shared moengine::spec::Dflash2Drafter.
#pragma once

#include "moengine/core/model_file.hpp"
#include "moengine/models/qwen4exp/decode/layout.hpp"
#include "moengine/spec/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::core {

class NativeHead;
class WeightTable;
struct WeightRef;

/// Qwen4Exp --dflash2-weights alias onto shared tagged weight storage format.
enum class Dflash2Weights { Bf16, Nvfp4 };
inline Dflash2Weights dflash2_weights_of(const std::string& v) {
    return spec::dflash2_weight_format_of(v) == spec::Dflash2WeightFormat::W4A16Nvfp4 ? Dflash2Weights::Nvfp4
                                                                                      : Dflash2Weights::Bf16;
}
inline spec::Dflash2WeightFormat to_spec_weight_format(Dflash2Weights wf) {
    return wf == Dflash2Weights::Nvfp4 ? spec::Dflash2WeightFormat::W4A16Nvfp4 : spec::Dflash2WeightFormat::Bf16;
}

struct Dflash2Config : spec::Dflash2Config {
    /// meta.dflash2 of a Qwen4Exp pack, checked against the target's widths; false with `err` when it cannot run.
    static bool from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& out,
                          std::string& err);
};

class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    static constexpr int kTapRows = spec::Dflash2Drafter::kTapRows;

    static uint64_t plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                               uint64_t head_bytes, Dflash2Weights wf);
    bool load(const FileRange& section, const Json& meta, const ModelGeometry& g, int sessions, Dflash2Weights wf,
              std::string& err);
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err, const WeightTable* wt = nullptr);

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
    bool draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err) {
        const bool ok = core_.draft(sess, anchor, pos, s, err);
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
    const NativeHead* head_ = nullptr;
    const WeightRef* head_bf16_ = nullptr;
    const WeightRef* embed_bf16_ = nullptr;
    std::vector<void*> head_allocs_;
    void* hq_ = nullptr;
    void* screen_ = nullptr;
    void* screen_scr_ = nullptr;
    float* logits_ = nullptr;
    float* lp_scr_ = nullptr;
    int32_t* picks_ = nullptr;
};

}  // namespace moengine::core
