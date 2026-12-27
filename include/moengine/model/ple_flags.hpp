// include/moengine/model/ple_flags.hpp - the n-gram table's flags, shared by every model that has one:
//
//   --ple-io direct|ram  rows read unbuffered from the pack (direct, the default) or the table staged into RAM
//   --ple-row-cache N    rows the direct mode's bounded cache keeps (0 = off; at most kMaxPleRowCacheRows)
//   --ple-inflight N     outstanding SSD reads (1..1024)
//   --ple-delay-us U     fault injection: every row read completes no earlier than U microseconds after it was issued
//
// Every model with a table takes them in its own parse_flag and checks them in its finish_flags, so the values and the
// refusals are the same wherever the flag is given.
#pragma once

#include <optional>
#include <string>

namespace moengine::program {
struct CommonOptions;
}

namespace moengine::model {

class FlagArgs;

constexpr long long kMaxPleRowCacheRows = 1LL << 22;   ///< about 394 MiB of 90-byte rows

/// Takes one of the table's flags; false for any other flag. A value out of range is an error line and `code` 2.
bool parse_ple_flag(const std::string& a, FlagArgs& args, program::CommonOptions& o, int& code);
/// Refuses a value no table can run with (area `area`); nullopt when every one is sound.
std::optional<int> finish_ple_flags(const program::CommonOptions& o, const char* area);

}  // namespace moengine::model
