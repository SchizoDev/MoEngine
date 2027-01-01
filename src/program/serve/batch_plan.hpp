// src/program/serve/batch_plan.hpp - how a round's windows share a batch's rows (header-only, no GPU).
#pragma once

#include "moengine/kernels/window_segs.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <functional>
#include <utility>
#include <vector>

namespace moengine::program::serve {

/// The drafts to ask for the next window: up to one more than the window just verified used (at least 2), so a chained
/// drafter's long window grows a row at a time where its drafts pay.  A block drafter makes its whole block in one pass and
/// offers every draft of it; the drafts read back are as many as the session made.
inline int drafts_ahead(int T, int most) {
    if (most <= 1) return 0;
    return std::clamp(std::max(T, 2), 1, most - 1);
}

/// The most rows each active slot's window may take in a batch of `cap` rows. joint[i][k] is the chance slot i's drafts
/// 0..k are all kept. With no more slots than rows, one pass serves them all: each slot takes one row, then each further
/// row goes to the slot whose next draft is likeliest kept (the earlier slot on a tie), and rows no draft wants go round
/// the slots in turn (a lookup proposal may still take them). With more slots than rows each may take the cap.
inline std::vector<int> batch_shares(const std::vector<std::vector<double>>& joint, int cap) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<int> rows(n, 1);
    int left = cap - (int) n;
    for (; left > 0; --left) {
        size_t best = n;
        for (size_t i = 0; i < n; ++i) {
            const size_t k = (size_t) rows[i] - 1;   // the draft its next row would verify
            if (k < joint[i].size() && joint[i][k] > 0 && (best == n || joint[i][k] > joint[best][(size_t) rows[best] - 1])) best = i;
        }
        if (best == n) break;
        ++rows[best];
    }
    for (size_t i = 0; left > 0; i = (i + 1) % n, --left) ++rows[i];
    return rows;
}

/// Drafts with stated chances in a batch round: each slot verifies its leading drafts while the chance that all of them
/// are kept stays above kConfident x the busy share of the slots (with fewer slots busy a round's tokens fall while a row
/// costs about the same), at least kSpecMin and at most kSpecMax of them (as many as it has). After ingine-batch's
/// batch_engine.cpp (Apache-2.0).
constexpr double kConfident = 0.5;
constexpr int kSpecMin = 2, kSpecMax = 4;

/// Concurrency-scaled minimum draft floor for stated-chance batch rounds: keeps kSpecMin=2 solo,
/// tapers to 1 at c=2, and drops to 0 at c>=3 so low-confidence drafts are dropped instead of wasted.
inline int batch_spec_min(int active_slots) {
    return active_slots <= 1 ? kSpecMin : (active_slots == 2 ? 1 : 0);
}

/// Per-slot verify-row cap scaled by active concurrency and off-card expert share:
/// - VRAM-resident models (`off_card_share == 0`): caps verify rows <= 16 at c=2 and <= 12 at c=3..5
///   to avoid hitting KV-bandwidth and laptop-TGP cliffs while keeping c=1/2 throughput intact.
/// - RAM-spilled MoE models (`off_card_share > 0`): tighter cap limits distinct cold DDR5 experts per round.
inline int slot_cap_for_concurrency(int total_act, int cap, double off_card_share) {
    if (total_act <= 1) return cap;
    if (off_card_share > 0.0) {
        if (total_act >= 24) return 1;
        if (total_act >= 3) return std::min(cap, 2);
        return std::min(cap, 3);
    }
    if (total_act >= 24) return 1;
    if (total_act >= 16) return std::min(cap, 2);
    if (total_act >= 4) return std::min(cap, 3);
    if (total_act == 3) return std::min(cap, 4);
    return std::min(cap, 8);
}

/// The rows of each slot's window by that rule (joint[i][k]: the chance slot i's drafts 0..k are all kept; `slots` the
/// batch slots there are), within `cap`: past it the least likely drafts beyond each slot's first spec_min come off first,
/// then a row at a time from the slot with most, the later slot on a tie, down to one each. With more slots than rows
/// each may take the cap.
inline std::vector<int> batch_confident_shares(const std::vector<std::vector<double>>& joint, int slots, int cap,
                                               int active_slots = 0) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    const size_t busy = active_slots > 0 ? std::max<size_t>(n, (size_t) active_slots) : n;
    const int spec_min = batch_spec_min((int) busy);
    const double theta = std::max(0.05, kConfident * (double) busy / (double) std::max<size_t>(busy, (size_t) slots));
    std::vector<int> rows(n, 1);
    int total = 0;
    for (size_t i = 0; i < n; ++i) {
        int k = 0;
        while (k < kSpecMax && k < (int) joint[i].size() && (joint[i][(size_t) k] > theta || k < spec_min)) ++k;
        rows[i] = 1 + k;
        total += rows[i];
    }
    while (total > cap) {   // the least likely draft past the first spec_min of its slot, the later slot on a tie
        size_t worst = n;
        for (size_t i = 0; i < n; ++i)
            if (rows[i] - 1 > spec_min && (worst == n || joint[i][(size_t) rows[i] - 2] <= joint[worst][(size_t) rows[worst] - 2])) worst = i;
        if (worst == n) break;
        --rows[worst];
        --total;
    }
    while (total > cap) {
        size_t most = 0;
        for (size_t i = 1; i < n; ++i)
            if (rows[i] >= rows[most]) most = i;
        --rows[most];
        --total;
    }
    return rows;
}

/// The rows of a batch round for drafters that set their own windows' length (no chances to weigh): from the rows each window would take
/// alone (`want`, at least 1 each). With no more slots than rows one pass serves them all: windows that fit together keep their rows, else the
/// rows are shared max-min fairly (the windows wanting least are served in full, the others split what is left evenly, a
/// remainder row going to the window wanting less, then the earlier slot), so no slot is held to one row while another
/// takes the pass. With more slots than rows each may take the cap.
inline std::vector<int> batch_fair_shares(const std::vector<int>& want, int cap) {
    const size_t n = want.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<size_t> ord(n);
    for (size_t i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return want[a] < want[b]; });
    std::vector<int> rows(n, 1);
    int left = cap;
    for (size_t k = 0; k < n; ++k) {
        const int rest = (int) (n - k);
        const int share = std::max(1, (left + rest - 1) / rest);
        rows[ord[k]] = std::max(1, std::min(want[ord[k]], share));
        left -= rows[ord[k]];
    }
    return rows;
}

/// The windows of `rows` packed into groups of at most `cap` rows and at most `max_segs` segments, first fit in slot
/// order: each group starts at the first window not yet taken and takes every later one that still fits. Any window
/// larger than `cap` runs alone in its own group rather than being dropped.
inline std::vector<std::vector<size_t>> batch_groups(const std::vector<int>& rows, int cap,
                                                     size_t max_segs = moengine::kernels::kWindowSegsMax) {
    std::vector<std::vector<size_t>> out;
    const size_t seg_cap = std::max<size_t>(1, max_segs);
    std::vector<bool> taken(rows.size(), false);
    for (size_t first = 0; first < rows.size(); ++first) {
        if (taken[first]) continue;
        std::vector<size_t> group;
        if (rows[first] > cap) {
            group.push_back(first);
            taken[first] = true;
            out.push_back(std::move(group));
            continue;
        }
        int n = 0;
        for (size_t i = first; i < rows.size() && group.size() < seg_cap; ++i)
            if (!taken[i] && n + rows[i] <= cap) {
                group.push_back(i);
                taken[i] = true;
                n += rows[i];
            }
        out.push_back(std::move(group));
    }
    return out;
}

/// Partitions `rows` into batch groups while isolating every index where `ready[i]` is 0 into its own 1-slot group,
/// so a session that cannot join a multi-slot decode_batch runs decode_window + decode_kept alone without sharing
/// uncommitted scratch with sibling slots. Ready indices are grouped by `group_ready(ready_rows)`.
template <class GroupFn>
inline std::vector<std::vector<size_t>> partition_ready_groups(const std::vector<int>& rows,
                                                               const std::vector<uint8_t>& ready,
                                                               GroupFn&& group_ready) {
    std::vector<size_t> ready_map;
    std::vector<int> ready_rows;
    std::vector<size_t> isolated;
    ready_map.reserve(rows.size());
    ready_rows.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i < ready.size() && ready[i] == 0) {
            isolated.push_back(i);
        } else {
            ready_map.push_back(i);
            ready_rows.push_back(rows[i]);
        }
    }
    std::vector<std::vector<size_t>> out;
    if (!ready_rows.empty()) {
        out = group_ready(ready_rows);
        for (auto& g : out) {
            for (size_t& idx : g) idx = ready_map[idx];
        }
    }
    for (const size_t idx : isolated) out.push_back({idx});
    return out;
}

/// How a round's windows are cut into groups, by what the rounds measured: a model's cost a row is not smooth in the group's
/// rows (a device-planned tail that holds a few rows, an attention tile, a kernel that runs a wide window in tiles), and the
/// engine does not know where it bends. For each class of a round's total rows (4, 8, 12, 16, 24, 32, 48 and more) every number
/// of near-equal groups (1..4) keeps a running mean of the rows a millisecond of the round's windows took; a round takes the
/// number that has run fastest, a number never run is tried now and then, and every 24th round of the class tries the next number
/// so the means follow the state (the experts' placement, the slots' lengths) the measurements were made in. A retry that leaves
/// the number it tried clearly behind (kClear) waits twice as long before the class's next one, up to kBackoffMax times; a retry
/// that does not starts the wait over. A model whose wide window is cheapest a row keeps one group; a model whose narrow groups
/// are cheaper splits.
class GroupPolicy {
public:
    static constexpr int kClasses = 8, kArms = 4;
    GroupPolicy() {
        for (int k = 0; k < kClasses; ++k) due_[k] = wait_[k] = kRefreshEvery;
    }
    /// The row-count class of a round: 4, 8, 12, 16, 24, 32, 48 rows and more.
    static int klass(int rows) {
        static constexpr int up[kClasses - 1] = {4, 8, 12, 16, 24, 32, 48};
        int k = 0;
        while (k < kClasses - 1 && rows > up[k]) ++k;
        return k;
    }
    /// The groups of `rows` (one per slot window) under `cap` rows and `max_segs` segments a group.
    std::vector<std::vector<size_t>> groups(const std::vector<int>& rows, int cap, size_t max_segs) {
        auto one = batch_groups(rows, cap, max_segs);
        ++round_;
        last_arms_ = 0;
        if (rows.size() < 2 || one.size() > 1) return one;   // a window of more rows than one group takes already splits
        int total = 0;
        for (const int r : rows) total += r;
        const int key = klass(total), kmax = (int) std::min<size_t>(rows.size(), kArms);
        int k = 1;
        const int64_t r = ++rounds_[key];
        last_retry_ = false;
        if (n_[key][1] >= kMinSamples) {
            double best = value_[key][1];
            for (int a = 2; a <= kmax; ++a)
                if (n_[key][a] >= 2 && value_[key][a] > best) { best = value_[key][a]; k = a; }
            int unmeasured = 0;
            for (int a = 2; a <= kmax && unmeasured == 0; ++a)
                if (n_[key][a] < 2) unmeasured = a;
            if (unmeasured != 0 && round_ % 8 == 0) {
                k = unmeasured;
            } else if (r >= due_[key]) {   // the next number: its mean follows the state too
                last_best_ = k;
                k = k % kmax + 1;
                last_retry_ = true;
            }
        }
        auto g = k == 1 ? std::move(one) : batch_groups(rows, (total + k - 1) / k, max_segs);
        last_key_ = key;
        last_arms_ = (int) std::min<size_t>(g.size(), kArms);
        ++taken_[last_arms_];
        return g;
    }
    /// The round's windows (all its groups) took `ms` for `rows` rows in all.
    void observe_round(int rows, double ms) {
        if (last_arms_ == 0 || rows < 1 || ms <= 0.0) return;
        const double v = (double) rows / ms;
        double& val = value_[last_key_][last_arms_];
        int& n = n_[last_key_][last_arms_];
        val = n == 0 ? v : val + kRate * (v - val);
        if (n < 1 << 20) ++n;
        if (last_retry_) {   // a number clearly behind the fastest waits longer for its next retry
            const double best = value_[last_key_][last_best_];
            wait_[last_key_] = best > 0.0 && val < best * (1.0 - kClear) ? std::min(2 * wait_[last_key_], kRefreshEvery * kBackoffMax)
                                                                         : kRefreshEvery;
            due_[last_key_] = rounds_[last_key_] + wait_[last_key_];
            last_retry_ = false;
        }
        last_arms_ = 0;
    }
    /// The rounds cut into 1..4 groups since the last call, and the rows a ms (x100) of each measured number of groups for the
    /// classes seen; empty before any round.
    std::string describe() {
        std::string out;
        char b[96];
        for (int a = 1; a <= kArms; ++a) {
            std::snprintf(b, sizeof b, "%s%d groups x%lld", a > 1 ? ", " : "", a, (long long) taken_[a]);
            out += b;
            taken_[a] = 0;
        }
        out += "; rows a ms by round class (4,8,12,16,24,32,48,64) and groups:";
        for (int k = 0; k < kClasses; ++k) {
            bool any = false;
            for (int a = 1; a <= kArms; ++a) any = any || n_[k][a] > 0;
            if (!any) continue;
            std::snprintf(b, sizeof b, " [%d:", k);
            out += b;
            for (int a = 1; a <= kArms; ++a) {
                std::snprintf(b, sizeof b, " %.2f", n_[k][a] > 0 ? value_[k][a] : 0.0);
                out += b;
            }
            out += "]";
        }
        return out;
    }
private:
    static constexpr double kRate = 0.15, kClear = 0.05;
    static constexpr int kMinSamples = 3;
    static constexpr int64_t kRefreshEvery = 24, kBackoffMax = 16;
    double value_[kClasses][kArms + 1] = {};
    int n_[kClasses][kArms + 1] = {};
    int64_t round_ = 0;
    int64_t rounds_[kClasses] = {};   ///< the class's rounds, its next retry and the wait before the one after
    int64_t due_[kClasses], wait_[kClasses];
    int64_t taken_[kArms + 1] = {};
    int last_key_ = 0, last_arms_ = 0, last_best_ = 1;
    bool last_retry_ = false;
};

/// Two ways to run a round, chosen by what the rounds measured: for each class of running slots (as GroupPolicy's classes) the
/// rounds keep a running mean of the tokens a millisecond of the whole round gave each way (arm 0 and arm 1). An arm holds for
/// a run of kRun rounds, whose first is not counted (its windows verify the drafts the round before made, or made none); each
/// arm is measured kMinSamples times, arm 0 first, then the faster one runs and every kRefreshRuns-th run of the class tries the
/// other, so the means follow the state; as GroupPolicy's retries, one that leaves the other arm clearly behind doubles the
/// wait before the next, up to kBackoffMax times. A lone slot always takes arm 0.
class RoundArms {
public:
    using KlassFn = int (*)(int);
    static constexpr int kRun = 4, kMinSamples = 2, kRefreshRuns = 32, kBackoffMax = 8;
    explicit RoundArms(double arm1_margin = 0.0, int64_t refresh_runs = kRefreshRuns,
                       int64_t backoff_max = kBackoffMax, KlassFn klass_fn = GroupPolicy::klass,
                       const char* const* class_labels = nullptr, int class_label_count = 0,
                       double skip_retry_ratio = 0.0)
        : arm1_margin_(arm1_margin),
          skip_retry_ratio_(skip_retry_ratio),
          refresh_runs_(refresh_runs),
          backoff_max_(backoff_max),
          klass_fn_(klass_fn ? klass_fn : GroupPolicy::klass),
          class_labels_(class_labels),
          class_label_count_(class_label_count) {
        for (int k = 0; k < GroupPolicy::kClasses; ++k) due_[k] = wait_[k] = refresh_runs_;
    }
    /// Controls whether wall-clock timing EMAs govern arm selection; when false, first() returns the deterministic arm 0 prior.
    void set_timed(bool timed) { timed_ = timed; }
    bool timed() const { return timed_; }
    /// Whether this round of `slots` running slots takes arm 0.
    bool first(int slots) {
        if (!timed_ || slots < 2) {
            key_ = -1;
            arm_retry_ = false;
            return true;
        }
        const int raw = klass_fn_(slots);
        const int key = std::max(0, std::min(GroupPolicy::kClasses - 1, raw));
        if (key != key_ || ++run_ >= kRun) {
            if (retry_) {   // the retried arm's run ended: clearly behind, the next retry waits longer
                const double best = value_[key_][1 - arm_];
                wait_[key_] = best > 0.0 && value_[key_][arm_] < best * (1.0 - kClear)
                                  ? std::min<int64_t>(2 * wait_[key_], refresh_runs_ * backoff_max_)
                                  : refresh_runs_;
                due_[key_] = runs_[key_] + wait_[key_];
                retry_ = false;
            }
            if (key != key_) key_ = key;
            run_ = 0;
            ++runs_[key];
            arm_ = pick(key);
        }
        return arm_ == 0;
    }
    /// True while the arm of the current run was picked as the periodic retry of the arm behind, not because it won.
    bool retrying() const { return arm_retry_; }
    /// The round gave `tokens` tokens in `ms`.
    void observe(int tokens, double ms) {
        if (!timed_ || key_ < 0 || run_ == 0 || tokens < 1 || ms <= 0.0) return;
        const double v = (double) tokens / ms;
        double& val = value_[key_][arm_];
        int& n = n_[key_][arm_];
        val = n == 0 ? v : val + kRate * (v - val);
        if (n < 1 << 20) ++n;
    }
    /// The tokens a ms (x1) of arm 0 and arm 1 for the classes measured; empty before any.
    std::string describe() const {
        std::string out;
        char b[64];
        for (int k = 0; k < GroupPolicy::kClasses; ++k) {
            if (n_[k][0] + n_[k][1] == 0) continue;
            if (class_labels_ && k < class_label_count_ && class_labels_[k]) {
                std::snprintf(b, sizeof b, " [%s: %.3f %.3f]", class_labels_[k], value_[k][0], value_[k][1]);
            } else {
                std::snprintf(b, sizeof b, " [%d: %.3f %.3f]", k, value_[k][0], value_[k][1]);
            }
            out += b;
        }
        return out;
    }
private:
    static constexpr double kRate = 0.15, kClear = 0.05;
    int pick(int key) {
        if (n_[key][0] < kMinSamples) { arm_retry_ = false; return 0; }
        if (n_[key][1] < kMinSamples) { arm_retry_ = false; return 1; }
        const int best = value_[key][1] > value_[key][0] * (1.0 + arm1_margin_) ? 1 : 0;
        if (runs_[key] < due_[key]) { arm_retry_ = false; return best; }
        if (best == 0 && skip_retry_ratio_ > 0.0 && value_[key][1] > 0.0 &&
            value_[key][0] >= value_[key][1] * skip_retry_ratio_) {
            due_[key] = runs_[key] + refresh_runs_ * backoff_max_;
            arm_retry_ = false;
            return 0;
        }
        retry_ = true;
        arm_retry_ = true;
        return 1 - best;
    }
    double arm1_margin_ = 0.0;
    double skip_retry_ratio_ = 0.0;
    int64_t refresh_runs_ = kRefreshRuns;
    int64_t backoff_max_ = kBackoffMax;
    KlassFn klass_fn_ = GroupPolicy::klass;
    const char* const* class_labels_ = nullptr;
    int class_label_count_ = 0;
    bool timed_ = true;
    double value_[GroupPolicy::kClasses][2] = {};
    int n_[GroupPolicy::kClasses][2] = {};
    int key_ = -1, arm_ = 0, run_ = 0;
    int64_t runs_[GroupPolicy::kClasses] = {};   ///< the class's runs, its next retry and the wait before the one after
    int64_t due_[GroupPolicy::kClasses], wait_[GroupPolicy::kClasses];
    bool retry_ = false, arm_retry_ = false;
};

/// Whether a round's slots draft (arm 0) or run one row a slot (arm 1): a draft row's cost against what it returns depends on
/// the model's window (a row of the same sequence, an expert tail that plans a wider window another way) and on its drafter
/// (one pass for every slot or one slot at a time).  A lone slot always drafts (the solo loop's rule).
class SpecPolicy : public RoundArms {
public:
    static int klass(int slots) {
        if (slots <= 2) return 0;  // c == 2
        if (slots == 3) return 1;  // c == 3
        if (slots <= 5) return 2;  // c == 4..5
        if (slots <= 8) return 3;  // c == 6..8
        return 4;                  // c >= 9
    }
    SpecPolicy() : RoundArms(0.0, kRefreshRuns, kBackoffMax, klass, kLabels, 5) {}
    bool draft(int slots) { return first(slots); }
private:
    static constexpr const char* kLabels[5] = {"c2", "c3", "c4-5", "c6-8", "c9+"};
};

/// Whether a round runs every ready slot (arm 0) or one of them while the others wait (arm 1): on a model whose rows of
/// different sequences share little (each conversation routes its own experts) a lone slot's window with its full drafts
/// can give more tokens a ms than a batch of all. To prevent starving concurrent interactive streams on noise or transient
/// cold-expert skew, arm 1 must beat arm 0 by kSerialMargin and retries back off at most kSerialBackoffMax times.
class SerialPolicy : public RoundArms {
public:
    static constexpr double kSerialMargin = 0.15;
    static constexpr double kSerialSkipRetryRatio = 1.5;
    static constexpr int64_t kSerialRefreshRuns = 64;
    static constexpr int64_t kSerialBackoffMax = 16;
    static constexpr int kSerialSliceRounds = 16;
    SerialPolicy()
        : RoundArms(kSerialMargin, kSerialRefreshRuns, kSerialBackoffMax, GroupPolicy::klass, nullptr, 0,
                    kSerialSkipRetryRatio) {}
    bool batch(int slots) { return first(slots); }
};

/// Chooses the slot to serve during a serial round while enforcing bounded round-robin slices (`slice_rounds`):
/// if `serial_b` is active and has not exhausted its slice, it keeps the turn; once its slice expires, the turn
/// rotates to the next ready slot in `act` so no concurrent stream stalls indefinitely. If `serial_b` was cleared
/// (e.g. finished via `end_slot`) or is not in `act`, the earliest-started ready slot takes the turn.
template <class EarlierFn>
inline int pick_serial_slot(const std::vector<int>& act, int& serial_b, int& serial_run, EarlierFn&& started_earlier,
                            int slice_rounds = SerialPolicy::kSerialSliceRounds) {
    int idx = -1;
    for (int i = 0; i < (int) act.size(); ++i) {
        if (act[(size_t) i] == serial_b) {
            idx = i;
            break;
        }
    }
    int chosen = -1;
    if (idx >= 0) {
        if (slice_rounds > 0 && serial_run >= slice_rounds && act.size() >= 2) {
            chosen = act[(size_t) ((idx + 1) % (int) act.size())];
            serial_run = 1;
        } else {
            chosen = act[(size_t) idx];
            ++serial_run;
        }
    } else {
        chosen = act[0];
        for (const int b : act)
            if (started_earlier(b, chosen)) chosen = b;
        serial_run = 1;
    }
    serial_b = chosen;
    return chosen;
}

/// Splits `rows` (with >= 2 windows) into two row-balanced microbatches of at most `cap` rows and `max_segs` segments
/// each for 2-card split pipelining, keeping slot order inside each microbatch. Falls back to `batch_groups` when
/// fewer than 2 windows exist or the windows do not fit into two groups.
inline std::vector<std::vector<size_t>> split_pipeline_groups(const std::vector<int>& rows, int cap,
                                                              size_t max_segs = moengine::kernels::kWindowSegsMax) {
    if (rows.size() < 2) return batch_groups(rows, cap, max_segs);
    const size_t seg_cap = std::max<size_t>(1, max_segs);
    std::vector<size_t> ord(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return rows[a] > rows[b]; });
    std::vector<size_t> g[2];
    int sum[2] = {0, 0};
    for (const size_t idx : ord) {
        const int r = rows[idx];
        const int first = (sum[0] <= sum[1]) ? 0 : 1;
        const int second = 1 - first;
        if (g[first].size() < seg_cap && sum[first] + r <= cap) {
            g[first].push_back(idx);
            sum[first] += r;
        } else if (g[second].size() < seg_cap && sum[second] + r <= cap) {
            g[second].push_back(idx);
            sum[second] += r;
        } else {
            return batch_groups(rows, cap, max_segs);
        }
    }
    if (g[0].empty() || g[1].empty()) return batch_groups(rows, cap, max_segs);
    std::sort(g[0].begin(), g[0].end());
    std::sort(g[1].begin(), g[1].end());
    return {std::move(g[0]), std::move(g[1])};
}

}  // namespace moengine::program::serve
