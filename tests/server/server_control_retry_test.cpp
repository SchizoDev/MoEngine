// tests/server/server_control_retry_test.cpp - unit tests for busy 409 Retry-After classification on control routes.
// Authored by Gemini (Antigravity).
#include "http_internal.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

}  // namespace

int main() {
    using moengine::program::serve_cpp::is_busy_control_error;

    // Exact busy error strings returned by ModelRouter::sleep_model / unload_model / wake_model / load_model
    check(is_busy_control_error("SLEEP: not while requests are active"),
          "sleep_model active-requests error must classify as busy");
    check(is_busy_control_error("cannot unload while requests are running"),
          "unload_model running-requests error must classify as busy");
    check(is_busy_control_error("active model 'nemochonk-nano-95b' is busy; retry wake shortly"),
          "wake_model busy error must classify as busy");
    check(is_busy_control_error("model swap is busy; retry shortly"),
          "load_model busy error must classify as busy");

    // Non-busy errors must NOT emit Retry-After: 2
    check(!is_busy_control_error("model 'foo' not found"),
          "not-found error must not classify as busy");
    check(!is_busy_control_error("engine is not running"),
          "engine-down error must not classify as busy");
    check(!is_busy_control_error("model is already asleep"),
          "already-asleep conflict must not classify as busy");
    check(!is_busy_control_error(""),
          "empty error must not classify as busy");

    std::printf("server_control_retry_test: PASS\n");
    return 0;
}
