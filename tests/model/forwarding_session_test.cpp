// tests/model/forwarding_session_test.cpp - verifies model::ForwardingSession delegation and batch peer unwrapping.
#include "moengine/core/conversation_cache.hpp"
#include "moengine/model/forwarding_session.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace moengine::model;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

class SpySession final : public ModelSession {
public:
    int id = 0;
    int decode_window_calls = 0;
    int prefill_calls = 0;
    int decode_batch_calls = 0;
    int decode_kept_calls = 0;
    int draft_batch_calls = 0;
    int stage0_calls = 0;
    int stage1_calls = 0;
    int row_logprobs_calls = 0;
    int save_kv_blocks_calls = 0;
    int restore_kv_blocks_calls = 0;
    int set_low_memory_ram_calls = 0;
    int shed_dense_calls = 0;
    int map_dense_calls = 0;
    int kv_trim_calls = 0;
    int round_begin_calls = 0;
    int64_t last_ram_keep = -999;
    std::vector<ModelSession*> last_peers;

    explicit SpySession(int i) : id(i) {}

    Result decode_window(const DecodeRequest&) override {
        ++decode_window_calls;
        return {};
    }
    Result prefill_chunk(const PrefillRequest&) override {
        ++prefill_calls;
        return {};
    }
    int batch_rows() const override { return 16; }
    bool batch_ready() const override { return false; }
    int round_rows(int slots) const override { return slots * 2; }
    bool measured_rounds() const override { return true; }
    int max_window() const override { return 8; }
    int max_verify_window() const override { return 16; }
    bool split_pipeline_capable() const override { return true; }
    bool supports_paged_ram_kv() const override { return true; }
    size_t shareable_block_bytes(int32_t bt) const override { return (size_t) bt * 128u; }
    uint64_t dense_slab_bytes() const override { return 4096u; }
    int64_t kv_ceiling() override { return 524288; }
    std::string info_words() const override { return "spy=1"; }

    Result round_begin(int running) override {
        round_begin_calls += running;
        return {};
    }
    Result decode_batch(ModelSession* const* sessions, const DecodeRequest*, int n) override {
        ++decode_batch_calls;
        last_peers.assign(sessions, sessions + n);
        return {};
    }
    Result decode_batch_stage0(ModelSession* const* sessions, const DecodeRequest*, int n) override {
        ++stage0_calls;
        last_peers.assign(sessions, sessions + n);
        return {};
    }
    Result decode_batch_stage1(ModelSession* const* sessions, const DecodeRequest*, int n) override {
        ++stage1_calls;
        last_peers.assign(sessions, sessions + n);
        return {};
    }
    Result decode_kept(ModelSession* const* sessions, const int*, int n) override {
        ++decode_kept_calls;
        last_peers.assign(sessions, sessions + n);
        return {};
    }
    Result draft_batch(ModelSession* const* peers, const int32_t*, const int64_t*, const int*, int count) override {
        ++draft_batch_calls;
        last_peers.assign(peers, peers + count);
        return {};
    }
    Result row_logprobs(int, int, const int32_t*, int, float*) override {
        ++row_logprobs_calls;
        return {};
    }
    Result set_low_memory_ram(bool, int64_t& expert_slots, int64_t ram_keep_mib) override {
        ++set_low_memory_ram_calls;
        last_ram_keep = ram_keep_mib;
        expert_slots = 42;
        return {};
    }
    uint64_t shed_dense(uint64_t bytes, std::string&) override {
        ++shed_dense_calls;
        return bytes;
    }
    uint64_t map_dense(uint64_t bytes, std::string&) override {
        ++map_dense_calls;
        return bytes;
    }
    void kv_trim(int64_t) override { ++kv_trim_calls; }
    Result save_kv_blocks(int32_t, int32_t, int32_t, const std::vector<uint8_t*>&,
                          std::vector<moengine::core::ConversationKv>*, int64_t) override {
        ++save_kv_blocks_calls;
        return {};
    }
    Result restore_kv_blocks(int32_t, const std::vector<const uint8_t*>&,
                             const std::vector<moengine::core::ConversationKv>&, int64_t) override {
        ++restore_kv_blocks_calls;
        return {};
    }
};

class OuterDecorator final : public ForwardingSession {
public:
    using ForwardingSession::ForwardingSession;
};

}  // namespace

int main() {
    auto s0_uptr = std::make_unique<SpySession>(0);
    auto s1_uptr = std::make_unique<SpySession>(1);
    SpySession* s0 = s0_uptr.get();
    SpySession* s1 = s1_uptr.get();

    // Test both single-level and nested ForwardingSession wrapping.
    ForwardingSession w0(std::move(s0_uptr));
    OuterDecorator w1(std::make_unique<ForwardingSession>(std::move(s1_uptr)));

    CHECK(ForwardingSession::unwrap(&w0) == s0);
    CHECK(ForwardingSession::unwrap(&w1) == s1);
    CHECK(ForwardingSession::unwrap(s0) == s0);

    CHECK(w0.batch_rows() == 16);
    CHECK(w0.batch_ready() == false);
    CHECK(w0.round_rows(4) == 8);
    CHECK(w0.measured_rounds() == true);
    CHECK(w0.max_window() == 8);
    CHECK(w0.max_verify_window() == 16);
    CHECK(w0.split_pipeline_capable() == true);
    CHECK(w0.supports_paged_ram_kv() == true);
    CHECK(w0.shareable_block_bytes(16) == 2048u);
    CHECK(w0.dense_slab_bytes() == 4096u);
    CHECK(w0.kv_ceiling() == 524288);
    CHECK(w0.info_words() == "spy=1");

    DecodeRequest dreq{};
    PrefillRequest preq{};
    CHECK(w0.decode_window(dreq).ok() && s0->decode_window_calls == 1);
    CHECK(w0.prefill_chunk(preq).ok() && s0->prefill_calls == 1);
    CHECK(w0.round_begin(3).ok() && s0->round_begin_calls == 3);

    ModelSession* batch_ptrs[2] = {&w0, &w1};
    DecodeRequest batch_reqs[2] = {dreq, dreq};
    const int kept[2] = {1, 2};
    const int32_t anchors[2] = {10, 20};
    const int64_t pos[2] = {5, 6};
    const int n_drafts[2] = {3, 4};

    CHECK(w0.decode_batch(batch_ptrs, batch_reqs, 2).ok());
    CHECK(s0->decode_batch_calls == 1 && s0->last_peers.size() == 2 && s0->last_peers[0] == s0 && s0->last_peers[1] == s1);

    CHECK(w0.decode_batch_stage0(batch_ptrs, batch_reqs, 2).ok());
    CHECK(s0->stage0_calls == 1 && s0->last_peers[0] == s0 && s0->last_peers[1] == s1);

    CHECK(w0.decode_batch_stage1(batch_ptrs, batch_reqs, 2).ok());
    CHECK(s0->stage1_calls == 1 && s0->last_peers[0] == s0 && s0->last_peers[1] == s1);

    CHECK(w0.decode_kept(batch_ptrs, kept, 2).ok());
    CHECK(s0->decode_kept_calls == 1 && s0->last_peers[0] == s0 && s0->last_peers[1] == s1);

    CHECK(w0.draft_batch(batch_ptrs, anchors, pos, n_drafts, 2).ok());
    CHECK(s0->draft_batch_calls == 1 && s0->last_peers[0] == s0 && s0->last_peers[1] == s1);

    CHECK(w0.row_logprobs(0, 1, nullptr, 5, nullptr).ok() && s0->row_logprobs_calls == 1);

    int64_t slots = 0;
    CHECK(w0.set_low_memory_ram(true, slots, 8192).ok() && s0->set_low_memory_ram_calls == 1 &&
          s0->last_ram_keep == 8192 && slots == 42);
    std::string err;
    CHECK(w0.shed_dense(1024, err) == 1024 && s0->shed_dense_calls == 1);
    CHECK(w0.map_dense(2048, err) == 2048 && s0->map_dense_calls == 1);
    w0.kv_trim(128);
    CHECK(s0->kv_trim_calls == 1);

    std::vector<uint8_t*> save_ptrs;
    std::vector<const uint8_t*> restore_ptrs;
    std::vector<moengine::core::ConversationKv> tail;
    CHECK(w0.save_kv_blocks(16, 0, 1, save_ptrs, &tail, 16).ok() && s0->save_kv_blocks_calls == 1);
    CHECK(w0.restore_kv_blocks(16, restore_ptrs, tail, 16).ok() && s0->restore_kv_blocks_calls == 1);

    if (g_fail != 0) {
        std::printf("forwarding_session_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("forwarding_session_test: ok\n");
    return 0;
}
