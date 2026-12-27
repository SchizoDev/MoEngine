// moengine/program/context.hpp - max-length parsing and checkpoint/capacity resolution.
#pragma once

#include "moengine/log.hpp"
#include "moengine/program/options.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>

namespace moengine::program {

// Positions and several device indices are 32-bit.  Keep the eight tokens of request slack inside that range.
inline constexpr int64_t kSingleSequenceContextCapacity = 2147483647LL - 8;
// Only packs without a native context key retain the old fallback.  Checkpoint-backed models resolve their own limit.
inline constexpr int64_t kFallbackContext = 8192;

struct MaxContextResolution {
    int64_t value = 0;
    std::string binding_constraint;
    std::string error;
};

namespace detail {

inline std::string context_trim(std::string_view raw) {
    size_t first = 0, last = raw.size();
    while (first < last && std::isspace(static_cast<unsigned char>(raw[first]))) ++first;
    while (last > first && std::isspace(static_cast<unsigned char>(raw[last - 1]))) --last;
    return std::string(raw.substr(first, last - first));
}

inline std::string context_lower(std::string_view raw) {
    std::string out(raw);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline std::string invalid_context_message() {
    return "--max-model-len needs a positive whole token count (for example 131072, 128K, or 1M)";
}

}  // namespace detail

/// Parse a token count, including binary K/M/G suffixes.  Memory auto-fit is deliberately not accepted as a number.
inline bool parse_max_context_value(const std::string& raw, int64_t& value, std::string& error) {
    error.clear();
    const std::string text = detail::context_trim(raw);
    const std::string lower = detail::context_lower(text);
    if (lower == "auto" || text == "-1") {
        error = "--max-model-len auto and -1 request memory auto-fit, which is not implemented; "
                "omit the flag for checkpoint-derived context or pass a positive whole token count";
        return false;
    }
    uint64_t number = 0;
    const char* first = text.data();
    const char* last = first + text.size();
    const auto parsed = std::from_chars(first, last, number);
    if (parsed.ec != std::errc{} || parsed.ptr == first) {
        error = detail::invalid_context_message();
        return false;
    }
    const std::string suffix = detail::context_lower(detail::context_trim(
        std::string_view(text).substr(static_cast<size_t>(parsed.ptr - first))));
    uint64_t factor = 1;
    if (!suffix.empty()) {
        if (suffix == "k" || suffix == "ki" || suffix == "k tokens" || suffix == "ki tokens") factor = 1024ull;
        else if (suffix == "m" || suffix == "mi" || suffix == "m tokens" || suffix == "mi tokens") factor = 1024ull * 1024ull;
        else if (suffix == "g" || suffix == "gi" || suffix == "g tokens" || suffix == "gi tokens") factor = 1024ull * 1024ull * 1024ull;
        else {
            error = detail::invalid_context_message();
            return false;
        }
    }
    if (number == 0 || number > static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / factor)) {
        error = detail::invalid_context_message();
        return false;
    }
    value = static_cast<int64_t>(number * factor);
    return true;
}

/// Stage 1 chooses the requested ceiling from an explicit value or checkpoint metadata.  Stage 2 applies the actual
/// single-sequence capacity.  An explicit request is never clamped: the error names the exact supported maximum.
inline MaxContextResolution resolve_max_context(int64_t requested, bool given, int64_t checkpoint_limit, int64_t capacity) {
    if (capacity <= 0) return {0, "", "single-sequence capacity must be positive"};
    const int64_t native_limit = checkpoint_limit > 0 ? std::min(checkpoint_limit, capacity) : capacity;
    if (given) {
        if (requested <= 0) return {0, "", detail::invalid_context_message()};
        if (requested > native_limit) {
            const bool checkpoint_binds = checkpoint_limit > 0 && checkpoint_limit <= capacity;
            const std::string constraint = checkpoint_binds ? "checkpoint native context limit" : "single-sequence capacity";
            return {0, "", "--max-model-len " + std::to_string(requested) +
                                " exceeds the supported maximum of " + std::to_string(native_limit) + " tokens (" +
                                constraint + ")"};
        }
        return {requested, "explicit --max-model-len", {}};
    }
    if (checkpoint_limit <= 0)
        return {std::min(kFallbackContext, capacity), "legacy default (checkpoint context unavailable)", {}};
    const bool capacity_binds = checkpoint_limit > capacity;
    return {native_limit, capacity_binds ? "single-sequence capacity" : "checkpoint context_length / max_position_embeddings", {}};
}

/// Resolve and record the effective value once, so the custom and shared start paths cannot overwrite user intent.
inline MaxContextResolution apply_max_context(CommonOptions& o, int64_t checkpoint_limit, const char* area,
                                             int64_t capacity = kSingleSequenceContextCapacity) {
    if (o.max_context_resolved) return {o.max_context, "already resolved", {}};
    MaxContextResolution resolved = resolve_max_context(o.max_context, o.max_context_given, checkpoint_limit, capacity);
    if (!resolved.error.empty()) return resolved;
    o.max_context = resolved.value;
    o.max_context_resolved = true;
    moengine::log::info(area, "context %lld tokens: %s", (long long) o.max_context, resolved.binding_constraint.c_str());
    return resolved;
}

}  // namespace moengine::program
