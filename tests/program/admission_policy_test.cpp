// tests/program/admission_policy_test.cpp - unit tests for Issue #241 dual-guard FCFS admission & bounded backfilling.
#include "moengine/program/admission_policy.hpp"

#include <cstdio>

using namespace moengine::program;

namespace {

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

void test_bypass_when_idle() {
    KvAdmissionQuery q{};
    q.running_slots = 0;
    q.uncached_prompt_tokens = 524280;
    q.max_new = 8192;
    q.verify_window = 16;
    q.max_context = 524288;
    q.vram_pooled = true;
    q.vram_total_tokens = 524288;
    q.vram_free_tokens = 524288;
    const KvAdmissionVerdict v = evaluate_kv_admission(q);
    check(v.admit, "lone max-context request bypasses 90% watermark and cushion at running == 0");
}

void test_4x400k_dual_guard_vram() {
    // 1,043,404-token VRAM KV pool (Muse Glimmer reference configuration).
    // 90% watermark = 939,063 tokens.
    KvAdmissionQuery q{};
    q.vram_pooled = true;
    q.vram_total_tokens = 1043404;
    q.max_new = 4096;
    q.verify_window = 16;
    q.max_context = 524288;

    // 2nd 400K request while 1st 400K is running: used=400K, free=643,404 -> post=800K <= 939,063 and free >= 404,096 -> ADMIT.
    q.running_slots = 1;
    q.uncached_prompt_tokens = 400000;
    q.vram_free_tokens = 1043404 - 400000;
    KvAdmissionVerdict v2 = evaluate_kv_admission(q);
    check(v2.admit, "2nd 400K request admitted under 90% watermark + 4K cushion");

    // 3rd 400K request while 2x400K running: used=800K, free=243,404 -> refused with ~139,063 admittable headroom.
    q.running_slots = 2;
    q.vram_free_tokens = 1043404 - 800000;
    KvAdmissionVerdict v3 = evaluate_kv_admission(q);
    check(!v3.admit, "3rd 400K request refused (BWAIT) without preempting running slots");
    check(v3.effective_free_tokens == 139063, "effective_free_tokens exposes exact 90%-watermark headroom (139063)");

    // 230K request when 243K free (800K used): 800K + 230K = 1,030K > 939K -> refused by watermark!
    q.uncached_prompt_tokens = 230000;
    q.max_new = 16384;
    KvAdmissionVerdict v_mid = evaluate_kv_admission(q);
    check(!v_mid.admit, "230K request refused when post-admission exceeds 90% watermark");

    // Decode cushion guard: 100K pool, 80K used, 20K free, 90% cap = 90K (10K admittable).
    // Request with 9K prompt + 8K cushion = 17K <= 20K free, 80K+9K=89K<=90K -> ADMIT.
    // Request with 13K prompt + 8K cushion = 21K > 20K free -> REFUSED by cushion guard even before watermark check.
    KvAdmissionQuery qc{};
    qc.running_slots = 1;
    qc.vram_pooled = true;
    qc.vram_total_tokens = 100000;
    qc.vram_free_tokens = 20000;
    qc.uncached_prompt_tokens = 9000;
    qc.max_new = 32768;  // capped at 8192
    KvAdmissionVerdict vc_ok = evaluate_kv_admission(qc);
    check(vc_ok.admit && vc_ok.decode_cushion == 8192, "cushion capped at 8192 admits 9K prompt into 20K free");

    qc.vram_total_tokens = 100000;
    qc.vram_free_tokens = 15000;  // used = 85K, 90% cap = 90K, admittable = 5K
    qc.uncached_prompt_tokens = 8000;  // 8K + 8192 = 16192 > 15000 free
    KvAdmissionVerdict vc_ref = evaluate_kv_admission(qc);
    check(!vc_ref.admit, "decode cushion guard refuses when free < uncached + min(max_new, 8192)");
}

void test_dual_budget_host_kv_guard() {
    KvAdmissionQuery q{};
    q.running_slots = 1;
    q.uncached_prompt_tokens = 50000;
    q.max_new = 4096;
    q.vram_pooled = true;
    q.vram_total_tokens = 1000000;
    q.vram_free_tokens = 900000;  // plenty of VRAM
    q.host_offload = true;
    q.host_total_tokens = 100000;
    q.host_free_tokens = 45000;   // host KV too tight!
    const KvAdmissionVerdict v = evaluate_kv_admission(q);
    check(!v.admit, "host KV guard refuses even when VRAM pool has ample headroom");
    check(v.host_admittable_tokens == 35000, "host_admittable_tokens reflects 90% host KV watermark");
    check(v.effective_free_tokens == 35000, "effective_free_tokens takes min(vram, host)");
}

void test_bounded_backfilling_and_drain() {
    const int64_t free_kv = 139063;  // 25% = 34,765 tokens
    // 2K prompt + 2K max_new = 4K < 34,765 -> allowed for backfills 0..3 while head wait < 30s.
    for (int bf = 0; bf < kMaxBackfills; ++bf) {
        check(candidate_may_backfill(2000, 2000, free_kv, bf, 5.0), "short request backfills under count/age cap");
    }
    // Count bound: 4th backfill already happened -> drain mode!
    check(is_in_drain_mode(kMaxBackfills, 5.0), "count cap trips strict drain mode");
    check(!candidate_may_backfill(2000, 2000, free_kv, kMaxBackfills, 5.0), "no backfill once count cap hit");

    // Age bound: head waited >= 30s -> drain mode!
    check(is_in_drain_mode(0, 30.0), "30s head wait trips strict drain mode");
    check(!candidate_may_backfill(2000, 2000, free_kv, 0, 30.0), "no backfill once 30s age cap hit");

    // Short-request filter: >= 25% of free_kv refused!
    check(!candidate_may_backfill(30000, 8192, free_kv, 0, 1.0), "request >= 25% of free KV cannot backfill");
    check(!candidate_may_backfill(400000, 4096, free_kv, 0, 1.0), "400K request cannot backfill behind 400K head");
    check(candidate_may_backfill(25000, 8192, free_kv, 0, 1.0), "33,192 < 34,765 passes < 25% filter");
}

}  // namespace

int main() {
    test_bypass_when_idle();
    test_4x400k_dual_guard_vram();
    test_dual_budget_host_kv_guard();
    test_bounded_backfilling_and_drain();
    if (g_failed > 0) {
        std::fprintf(stderr, "%d test(s) failed\n", g_failed);
        return 1;
    }
    std::printf("admission_policy_test: all tests passed\n");
    return 0;
}
