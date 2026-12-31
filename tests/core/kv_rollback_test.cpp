// tests/core/kv_rollback_test.cpp - CPU fault-injection tests for transactional KV grow-or-rollback.
// Authored by Gemini (Antigravity).
#include "core/kv_rollback.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

struct MockGrowable {
    int id = 0;
    uint64_t backed_bytes = 0;
    bool is_usable = true;
    bool fail_on_ensure = false;
    bool mark_unusable_on_fail = false;
    std::vector<int>* trim_order = nullptr;

    MockGrowable(int i, uint64_t initial_bytes, std::vector<int>* order)
        : id(i), backed_bytes(initial_bytes), trim_order(order) {}
    MockGrowable(const MockGrowable&) = delete;
    MockGrowable& operator=(const MockGrowable&) = delete;

    uint64_t backed() const { return backed_bytes; }
    bool usable() const { return is_usable; }

    bool ensure(uint64_t target_bytes, std::string& err) {
        if (fail_on_ensure) {
            if (mark_unusable_on_fail) is_usable = false;
            err = "injected OOM at layer " + std::to_string(id);
            return false;
        }
        if (target_bytes > backed_bytes) backed_bytes = target_bytes;
        return true;
    }

    void trim(uint64_t bytes) {
        if (trim_order) trim_order->push_back(id);
        if (!is_usable) return;
        if (bytes < backed_bytes) backed_bytes = bytes;
    }
};

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_value_arrays_mid_loop_rollback() {
    std::vector<int> trim_order;
    MockGrowable a0(0, 1024, &trim_order);
    MockGrowable a1(1, 2048, &trim_order);
    MockGrowable a2(2, 512, &trim_order);
    MockGrowable a3(3, 4096, &trim_order);
    a2.fail_on_ensure = true;

    std::vector<moengine::core::KvGrowItem<MockGrowable>> items = {
        moengine::core::make_kv_grow_item(a0, 8192),
        moengine::core::make_kv_grow_item(a1, 16384),
        moengine::core::make_kv_grow_item(a2, 4096),
        moengine::core::make_kv_grow_item(a3, 32768),
    };

    int before_calls = 0;
    int after_calls = 0;
    bool saw_unusable = true;
    std::string err;

    const bool ok = moengine::core::ensure_all_or_rollback(
        items,
        [](MockGrowable& g, uint64_t target, std::string& e) { return g.ensure(target, e); },
        [&]() {
            check(trim_order.empty(), "before_trim must run before any trim()");
            ++before_calls;
        },
        [&](bool any_unusable) {
            saw_unusable = any_unusable;
            ++after_calls;
        },
        err);

    check(!ok, "expected failure when layer 2 fails");
    check(before_calls == 1, "before_trim must fire once");
    check(after_calls == 1, "after_trim must fire once");
    check(!saw_unusable, "expected usable arrays");
    check(a0.backed() == 1024, "a0 must roll back to 1024");
    check(a1.backed() == 2048, "a1 must roll back to 2048");
    check(a2.backed() == 512, "a2 must remain at 512");
    check(a3.backed() == 4096, "a3 must never have been grown");
    check(trim_order.size() == 2 && trim_order[0] == 1 && trim_order[1] == 0,
          "rollback must trim layers in reverse order (1 then 0)");
}

void test_unique_ptr_with_nulls_and_unusable() {
    std::vector<int> trim_order;
    auto p0 = std::make_unique<MockGrowable>(10, 4096, &trim_order);
    std::unique_ptr<MockGrowable> p_null;
    auto p1 = std::make_unique<MockGrowable>(11, 8192, &trim_order);
    p1->fail_on_ensure = true;
    p1->mark_unusable_on_fail = true;

    std::vector<moengine::core::KvGrowItem<MockGrowable>> items = {
        moengine::core::make_kv_grow_item(p0, 65536),
        moengine::core::make_kv_grow_item(p_null, 65536),
        moengine::core::make_kv_grow_item(p1, 65536),
    };

    int after_calls = 0;
    bool saw_unusable = false;
    std::string err;

    const bool ok = moengine::core::ensure_all_or_rollback(
        items,
        [](MockGrowable& g, uint64_t target, std::string& e) { return g.ensure(target, e); },
        []() {},
        [&](bool any_unusable) {
            saw_unusable = any_unusable;
            ++after_calls;
        },
        err);

    check(!ok, "expected failure when p1 fails");
    check(after_calls == 1, "after_trim must fire once");
    check(saw_unusable, "must surface unusable array");
    check(err.find("unusable") != std::string::npos, "error string must mention unusable array");
    check(p0->backed() == 4096, "p0 must roll back to 4096");
    check(trim_order.size() == 1 && trim_order[0] == 10, "p0 must be trimmed cleanly while skipping null");
}

void test_success_path() {
    std::vector<int> trim_order;
    MockGrowable a0(0, 1024, &trim_order);
    MockGrowable a1(1, 2048, &trim_order);
    std::vector<moengine::core::KvGrowItem<MockGrowable>> items = {
        moengine::core::make_kv_grow_item(a0, 4096),
        moengine::core::make_kv_grow_item(a1, 8192),
    };
    int rollback_calls = 0;
    std::string err;
    const bool ok = moengine::core::ensure_all_or_rollback(
        items,
        [](MockGrowable& g, uint64_t target, std::string& e) { return g.ensure(target, e); },
        [&]() { ++rollback_calls; },
        [&](bool) { ++rollback_calls; },
        err);
    check(ok, "expected success");
    check(rollback_calls == 0, "no rollback callbacks on success");
    check(trim_order.empty(), "no trims on success");
    check(a0.backed() == 4096 && a1.backed() == 8192, "targets must be backed on success");
}

}  // namespace

int main() {
    test_value_arrays_mid_loop_rollback();
    test_unique_ptr_with_nulls_and_unusable();
    test_success_path();
    std::printf("kv_rollback_test: PASS\n");
    return 0;
}
