// include/moengine/program/admission_policy.hpp - vLLM-style FCFS dual-guard KV admission and bounded backfilling.
// Pure arithmetic - no CUDA, no model, no OS I/O - shared by src/program/serve/, src/program/server/, and unit tests.
// Native admission queue semantics shared by the engine and server.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace moengine::program {

/// Default dual-guard admission thresholds (Issue #241).
constexpr int64_t kAdmissionWatermarkNum = 9;
constexpr int64_t kAdmissionWatermarkDen = 10;   // 90% max post-admission utilization when running >= 1
constexpr int64_t kAdmissionDecodeCushion = 8192;

/// Default bounded-backfilling thresholds on the BWAIT queue (Issue #241).
constexpr int kMaxBackfills = 4;
constexpr double kMaxHeadWaitSec = 30.0;
constexpr int64_t kBackfillHeadroomNum = 1;
constexpr int64_t kBackfillHeadroomDen = 4;      // candidate must need < 25% of currently available KV headroom

struct KvAdmissionConfig {
    int64_t watermark_num = kAdmissionWatermarkNum;
    int64_t watermark_den = kAdmissionWatermarkDen;
    int64_t decode_cushion_cap = kAdmissionDecodeCushion;
};

struct KvAdmissionQuery {
    int running_slots = 0;              ///< currently active batch slots (guards bypassed when == 0)
    int64_t uncached_prompt_tokens = 0; ///< prompt tokens not already backed in the target slot
    int64_t max_new = 0;                ///< requested max_new generation tokens
    int64_t verify_window = 1;          ///< first decode/verify window size
    int64_t max_context = 0;            ///< optional max context clamp (0 = unclamped)
    bool vram_pooled = false;
    int64_t vram_total_tokens = 0;
    int64_t vram_free_tokens = 0;
    bool host_offload = false;
    int64_t host_total_tokens = 0;
    int64_t host_free_tokens = 0;
};

struct KvAdmissionVerdict {
    bool admit = true;
    const char* reason = "";
    int64_t decode_cushion = 0;
    int64_t vram_admittable_tokens = 0;  ///< max uncached tokens admittable under 90% VRAM watermark
    int64_t host_admittable_tokens = 0;  ///< max uncached tokens admittable under 90% host-KV watermark
    int64_t effective_free_tokens = 0;   ///< min(vram_admittable, host_admittable) for bounded backfilling
};

/// Computes maximum additional uncached tokens a pool can accept while staying <= watermark_num / watermark_den.
inline int64_t watermark_admittable_tokens(int64_t total_tokens, int64_t free_tokens,
                                           const KvAdmissionConfig& cfg = {}) {
    if (total_tokens <= 0 || cfg.watermark_den <= 0) return 0;
    const int64_t clamped_free = std::clamp<int64_t>(free_tokens, 0, total_tokens);
    const int64_t used = total_tokens - clamped_free;
    const int64_t cap = (int64_t) (((__int128) total_tokens * cfg.watermark_num) / cfg.watermark_den);
    return cap > used ? (cap - used) : 0;
}

/// Evaluates the dual-budget (VRAM + Host KV) and dual-guard (90% watermark + min(max_new, 8192) cushion)
/// admission rules. When `running_slots == 0`, both guards are bypassed so a lone max-context request always runs.
inline KvAdmissionVerdict evaluate_kv_admission(const KvAdmissionQuery& q, const KvAdmissionConfig& cfg = {}) {
    KvAdmissionVerdict out{};
    const int64_t uncached = std::max<int64_t>(0, q.uncached_prompt_tokens);
    const int64_t cap_new = std::min<int64_t>(std::max<int64_t>(0, q.max_new), cfg.decode_cushion_cap);
    int64_t cushion = std::max<int64_t>(std::max<int64_t>(1, q.verify_window), cap_new);
    if (q.max_context > 0 && uncached < q.max_context) {
        cushion = std::min<int64_t>(cushion, q.max_context - uncached);
    }
    out.decode_cushion = cushion;

    const bool check_vram = q.vram_pooled && q.vram_total_tokens > 0;
    const bool check_host = q.host_offload && q.host_total_tokens > 0;
    if (check_vram) {
        out.vram_admittable_tokens = watermark_admittable_tokens(q.vram_total_tokens, q.vram_free_tokens, cfg);
    }
    if (check_host) {
        out.host_admittable_tokens = watermark_admittable_tokens(q.host_total_tokens, q.host_free_tokens, cfg);
    }
    if (check_vram && check_host) {
        out.effective_free_tokens = std::min(out.vram_admittable_tokens, out.host_admittable_tokens);
    } else if (check_vram) {
        out.effective_free_tokens = out.vram_admittable_tokens;
    } else if (check_host) {
        out.effective_free_tokens = out.host_admittable_tokens;
    }

    // Both guards are bypassed when no other slot is currently running so a single max-context request always runs.
    if (q.running_slots <= 0) {
        out.admit = true;
        return out;
    }

    if (check_vram) {
        const int64_t clamped_free = std::clamp<int64_t>(q.vram_free_tokens, 0, q.vram_total_tokens);
        if (clamped_free < uncached + cushion) {
            out.admit = false;
            out.reason = "VRAM KV decode cushion guard";
            return out;
        }
        if (uncached > out.vram_admittable_tokens) {
            out.admit = false;
            out.reason = "VRAM KV 90% utilization watermark";
            return out;
        }
    }

    if (check_host) {
        const int64_t clamped_free = std::clamp<int64_t>(q.host_free_tokens, 0, q.host_total_tokens);
        if (clamped_free < uncached + cushion) {
            out.admit = false;
            out.reason = "host KV decode cushion guard";
            return out;
        }
        if (uncached > out.host_admittable_tokens) {
            out.admit = false;
            out.reason = "host KV 90% utilization watermark";
            return out;
        }
    }

    out.admit = true;
    return out;
}

/// Evaluates whether a request queued behind the head-of-line BWAIT waiter may backfill into idle KV headroom.
/// Returns true only when:
///   1. Fewer than `max_backfills` requests have jumped ahead of the current head-of-line waiter,
///   2. The head-of-line waiter has waited `< max_head_wait_sec`, and
///   3. The candidate's estimated KV need (`prompt_tokens + min(max_new, 8192)`) is strictly `< 25%` of
///      currently available KV headroom (`free_kv_headroom_tokens`).
struct BackfillPolicyConfig {
    int max_backfills = kMaxBackfills;
    double max_head_wait_sec = kMaxHeadWaitSec;
    int64_t headroom_num = kBackfillHeadroomNum;
    int64_t headroom_den = kBackfillHeadroomDen;
    int64_t decode_cushion_cap = kAdmissionDecodeCushion;
};

inline bool is_in_drain_mode(int backfills_since_head, double head_wait_sec,
                             const BackfillPolicyConfig& cfg = {}) {
    return backfills_since_head >= cfg.max_backfills || head_wait_sec >= cfg.max_head_wait_sec;
}

inline bool candidate_may_backfill(int64_t candidate_prompt_tokens, int64_t candidate_max_new,
                                   int64_t free_kv_headroom_tokens, int backfills_since_head,
                                   double head_wait_sec, const BackfillPolicyConfig& cfg = {}) {
    if (free_kv_headroom_tokens <= 0 || cfg.headroom_den <= 0) return false;
    if (is_in_drain_mode(backfills_since_head, head_wait_sec, cfg)) return false;
    const int64_t cushion = std::min<int64_t>(std::max<int64_t>(0, candidate_max_new), cfg.decode_cushion_cap);
    const int64_t need = std::max<int64_t>(1, candidate_prompt_tokens) + cushion;
    // Strict `< 25%` of currently available KV headroom: need * den < free_kv_headroom_tokens * num.
    return ((__int128) need * cfg.headroom_den) < ((__int128) free_kv_headroom_tokens * cfg.headroom_num);
}

}  // namespace moengine::program
