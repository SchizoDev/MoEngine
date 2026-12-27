// src/model/ple_flags.cpp - see moengine/model/ple_flags.hpp.
#include "moengine/model/ple_flags.hpp"

#include "moengine/log.hpp"
#include "moengine/model/flags.hpp"
#include "moengine/program/options.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>

namespace moengine::model {

bool parse_ple_flag(const std::string& a, FlagArgs& args, program::CommonOptions& o, int& code) {
    if (a == "--ple-io") {
        o.ple_io = args.next("--ple-io");
    } else if (a == "--ple-row-cache") {
        // From chars, so "1048576rows" and "" are refused rather than read as a prefix.
        const std::string raw = args.next("--ple-row-cache");
        long long rows = 0;
        const auto res = std::from_chars(raw.data(), raw.data() + raw.size(), rows);
        if (res.ec != std::errc{} || res.ptr != raw.data() + raw.size() || rows < 0 || rows > kMaxPleRowCacheRows) {
            moengine::log::error("moengine", "--ple-row-cache: expected integer in [0, %lld], got '%s'", kMaxPleRowCacheRows,
                               raw.c_str());
            code = 2;
        }
        o.ple_row_cache = rows;
    } else if (a == "--ple-inflight") {
        o.ple_inflight = std::atoi(args.next("--ple-inflight"));
    } else if (a == "--ple-delay-us") {
        o.ple_delay_us = std::atof(args.next("--ple-delay-us"));
    } else {
        return false;
    }
    return true;
}

std::optional<int> finish_ple_flags(const program::CommonOptions& o, const char* area) {
    if (o.ple_io != "direct" && o.ple_io != "ram") {
        moengine::log::error(area, "--ple-io %s: direct (the default) or ram", o.ple_io.c_str());
        return 2;
    }
    if (o.ple_row_cache < 0 || o.ple_row_cache > kMaxPleRowCacheRows) {
        moengine::log::error(area, "--ple-row-cache %lld: rows must be in [0, %lld]", (long long) o.ple_row_cache,
                           kMaxPleRowCacheRows);
        return 2;
    }
    if (o.ple_inflight < 1 || o.ple_inflight > 1024) {
        moengine::log::error(area, "--ple-inflight %d: outstanding reads must be in [1, 1024]", o.ple_inflight);
        return 2;
    }
    if (!(o.ple_delay_us >= 0) || std::isnan(o.ple_delay_us)) {
        moengine::log::error(area, "--ple-delay-us: must be zero or more");
        return 2;
    }
    return std::nullopt;
}

}  // namespace moengine::model
