// src/models/qwen4exp/serve/qfn_read.hpp - one prompt part's read: the prompt path's buffers lent from the expert cache (or
// the stages' tiers), the read on the main card or across the cards, and the buffers given back.
#pragma once

#include "qfn_engine.hpp"

#include "moengine/model/prefill_yield.hpp"

namespace moengine::models::qwen4exp::serve {

class QfnRead {
public:
    using PfPart = QfnEngine::PfPart;
    /// `ids`: the prompt's tokens indexed by position (valid from the part's first), `view`: the session state the part is
    /// read into, `last`: the position of the prompt's last token (the one its first window feeds).  `yield`: the caller's
    /// cooperative return (a text part then stops at a chunk boundary), `resumed_chunk`: the chunk the part this one
    /// continues was read in (its original partition, 0: none).
    QfnRead(QfnEngine& rt, moengine::core::SessionState* view, const int64_t* ids, int64_t last,
            moengine::model::PrefillYield* yield = nullptr, int64_t resumed_chunk = 0)
        : rt_(rt), view(view), ids(ids), last(last), yield_(yield), resumed_chunk(resumed_chunk) {}

    /// Positions [a0, b0) read into the session (across the cards when the part is long enough and they are idle).
    bool read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e);
    /// The prompt is read: every lent slot gets its expert back and the memory of its own goes.
    bool finish(std::string& e);

    struct SplitPlan { int64_t chunk = 0, head = 0; int stages = 0; std::vector<int> cuts; };

private:
    bool refill_issue(PfPart& p, std::string& e, bool assign = true);
    bool refill_wait(PfPart& p, std::string& e);
    bool refill_one(PfPart& p, std::string& e);
    void free_own(PfPart& p);
    bool refill(std::string& e);
    bool read_part(int64_t a0, int64_t b0, std::string& e);
    bool lend(int64_t tokens, std::string& e, int64_t chunk = 0, int64_t head = 0);
    SplitPlan split_plan(int64_t a0, int64_t b0, const char* no_split);
    bool read_split(int64_t a0, int64_t b0, const SplitPlan& plan, bool& ran, std::string& e);

    QfnEngine& rt_;
    moengine::core::SessionState* view;
    const int64_t* ids;
    int64_t last;
    std::function<void(int64_t)> progress_;
    bool ov_copied = false;
    bool beside_ = false;
    moengine::model::PrefillYield* yield_ = nullptr;         ///< a text part's cooperative return (null: read it whole)
    int64_t resumed_chunk = 0;                              ///< the chunk of the part this read continues, 0: none
};

}  // namespace moengine::models::qwen4exp::serve
