// Host-only max-length parsing and two-stage context resolution tests.
#include "moengine/program/context.hpp"

#include <cstdio>
#include <string>

namespace prog = moengine::program;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void parsing() {
    for (const auto& [raw, expected] : {std::pair<const char*, int64_t>{"131072", 131072},
                                       {"128K", 131072}, {"1m", 1048576}, {"64 ki tokens", 65536},
                                       {"2G", 2147483648LL}}) {
        int64_t value = 0;
        std::string error;
        check(prog::parse_max_context_value(raw, value, error) && value == expected && error.empty(), raw);
    }
    for (const char* raw : {"auto", "-1", "0", "-2", "12MB", "1.5M", "", "1 2"}) {
        int64_t value = 0;
        std::string error;
        check(!prog::parse_max_context_value(raw, value, error) && !error.empty(), raw);
        if (std::string(raw) == "auto" || std::string(raw) == "-1")
            check(error.find("memory auto-fit") != std::string::npos &&
                  error.find("not implemented") != std::string::npos, "auto/-1 migration message");
    }
}

void resolution() {
    auto r = prog::resolve_max_context(0, false, 1048576, prog::kSingleSequenceContextCapacity);
    check(r.error.empty() && r.value == 1048576 &&
          r.binding_constraint.find("checkpoint") != std::string::npos, "omitted uses checkpoint metadata");

    r = prog::resolve_max_context(0, false, 1048576, 65536);
    check(r.error.empty() && r.value == 65536 && r.binding_constraint == "single-sequence capacity",
          "omitted is capped by single-sequence capacity");

    r = prog::resolve_max_context(0, false, 0, 65536);
    check(r.error.empty() && r.value == 8192 && r.binding_constraint.find("legacy") != std::string::npos,
          "missing metadata retains only the legacy fallback");

    r = prog::resolve_max_context(65536, true, 1048576, prog::kSingleSequenceContextCapacity);
    check(r.error.empty() && r.value == 65536 && r.binding_constraint == "explicit --max-model-len",
          "explicit value is preserved");

    r = prog::resolve_max_context(1048577, true, 1048576, prog::kSingleSequenceContextCapacity);
    check(!r.error.empty() && r.error.find("supported maximum of 1048576") != std::string::npos &&
          r.error.find("checkpoint native context limit") != std::string::npos,
          "explicit oversized value names checkpoint maximum");

    r = prog::resolve_max_context(65537, true, 1048576, 65536);
    check(!r.error.empty() && r.error.find("supported maximum of 65536") != std::string::npos &&
          r.error.find("single-sequence capacity") != std::string::npos,
          "explicit oversized value names capacity maximum when capacity < checkpoint");

    // Wide-context roundtrip (>INT32_MAX checkpoint capped by kSingleSequenceContextCapacity).
    r = prog::resolve_max_context(0, false, 4294967296LL, prog::kSingleSequenceContextCapacity);
    check(r.error.empty() && r.value == prog::kSingleSequenceContextCapacity &&
          r.binding_constraint == "single-sequence capacity",
          "wide checkpoint context caps cleanly at single-sequence capacity");

    r = prog::resolve_max_context(65536, true, 1048576, 65536);
    check(r.error.empty() && r.value == 65536, "exact supported maximum is accepted");
}

void application() {
    prog::CommonOptions o;
    check(o.max_context == 0 && !o.max_context_given && !o.max_context_resolved,
          "options start unresolved and omitted");
    auto r = prog::apply_max_context(o, 131072, "context_test", 65536);
    check(r.error.empty() && o.max_context == 65536 && o.max_context_resolved && !o.max_context_given,
          "application records the capped omitted value");
    r = prog::apply_max_context(o, 1048576, "context_test", 65536);
    check(r.error.empty() && o.max_context == 65536, "resolution is idempotent");

    prog::CommonOptions explicit_options;
    explicit_options.max_context = 1048577;
    explicit_options.max_context_given = true;
    r = prog::apply_max_context(explicit_options, 1048576, "context_test");
    check(!r.error.empty() && !explicit_options.max_context_resolved && explicit_options.max_context == 1048577,
          "failed explicit resolution does not rewrite intent");
}

}  // namespace

int main() {
    parsing();
    resolution();
    application();
    if (failures == 0) std::printf("context_test: PASS\n");
    return failures ? 1 : 0;
}
