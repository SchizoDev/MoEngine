#include "moengine/core/gpu_mem_info.hpp"
#include "moengine/models/qwen4exp/shared_names.hpp"
#include "helpers.hpp"

#include <algorithm>

namespace moengine::models::qwen4exp::generate {

// A byte count in GiB with one decimal, rounded down (a safe limit must not round up past itself).
std::string gib_text(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f", std::floor((double) bytes / 1073741824.0 * 10.0) / 10.0);
    return buf;
}

// A start-ending failure: one `moengine error:` line, which the server shows as the reason.  Returns the exit code.
int fatal_start_error(const std::string& text) {
    moengine::log::error("moengine", "%s", text.c_str());
    return 1;
}

void warn_conversation_cache_ram(const Options& o, uint64_t avail_after) {
    if (o.conversation_cache_mib <= 0) return;
    const uint64_t ram_reserve = (uint64_t) std::max<int64_t>(0, o.ram_reserve_mib) << 20;
    const uint64_t cache = (uint64_t) std::max<int64_t>(0, o.conversation_cache_mib) << 20;
    const uint64_t min_free = (uint64_t) std::max<int64_t>(0, o.conversation_cache_min_free_mib) << 20;
    const bool disk = o.conversation_cache_disk_mib > 0;   // never enabled here; only mirrors an explicit flag
    if (!moengine::core::conversation_cache_ram_short(avail_after, ram_reserve, cache, min_free, disk)) return;
    const uint64_t floor = moengine::core::conversation_cache_guard_floor(ram_reserve, min_free, disk);
    const uint64_t need = moengine::core::tier_ram_plan_reserve(ram_reserve, cache, min_free, disk);
    moengine::log::warn(
        "moengine generate",
        "conversation cache: host RAM after RAM expert tier planning %llu MiB free < %llu MiB needed "
        "(%lld MiB RAM cache + %llu MiB guard floor); conversation parking may be refused "
        "(--conversation-cache-mib %lld, --conversation-cache-min-free-mib %lld, --ram-reserve-mib %lld)",
        (unsigned long long) (avail_after >> 20), (unsigned long long) (need >> 20),
        (long long) o.conversation_cache_mib, (unsigned long long) (floor >> 20),
        (long long) o.conversation_cache_mib, (long long) o.conversation_cache_min_free_mib,
        (long long) o.ram_reserve_mib);
}
// " (N MiB of M MiB VRAM free on this GPU)" for an allocation's failure message (clears the error first)
std::string vram_free_note() {
    (void) cudaGetLastError();
    size_t free_b = 0, total_b = 0;
    if (moengine::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, " (%llu MiB of %llu MiB VRAM free on this GPU)", (unsigned long long) (free_b >> 20),
                  (unsigned long long) (total_b >> 20));
    return buf;
}

/// Calls `f` with the tensor name of every row of a pack index (the first field of each non-comment line).
bool for_each_index_name(const moengine::core::FileRange& index, const std::function<void(const std::string&)>& f) {
    std::vector<uint8_t> raw;
    std::string err;
    if (!moengine::core::read_range(index, raw, err)) return false;
    const std::string text(raw.begin(), raw.end());
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(at, nl - at);
        at = nl + 1;
        char name[256];
        if (line.empty() || line[0] == '#' || std::sscanf(line.c_str(), "%255s", name) != 1) continue;
        f(name);
    }
    return true;
}


int argmax(const std::vector<float>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] > v[best]) best = (int) i;
    return best;
}

// The PCIe share of the missed experts for a link measured at `gbps`: `base` (the share for a x16 link) from 20 GB/s
// up, and below that in proportion to the bandwidth, so the time the link spends on its share stays about what the
// x16 share costs.  Continuous, so a reading near either edge does not move the share by a large part of its range.
double pcie_frac_for_gbps(double gbps, double base) {
    return gbps <= 0.0 ? base : base * std::min(1.0, gbps / 20.0);
}


}  // namespace
