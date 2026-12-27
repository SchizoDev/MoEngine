// include/moengine/core/diag.hpp - the engine's diagnostic switches, set from the command line before any work starts.
#pragma once

#include <map>
#include <string>

namespace moengine::core {

struct Diag {
    enum class TriState { Auto = 0, Off = 1, On = 2 };

    bool profile = false;      ///< --profile: per-stage GPU stamps of the verify window (turns PDL off; not for A/B)
    bool wait_stats = false;   ///< --wait-stats: the MoE tail's wait counters, one report per 200 windows
    bool decode_timing = false;   ///< --decode-timing: the per-request decode timing line
    bool gap_warnings = false;      ///< --gap-warnings[=N|all]: a warning line per decode gap over N ms (50), rate-limited; all: no per-slot limit
    double gap_warnings_bar_ms = 50;
    bool gap_warnings_all = false;
    double trace_ring_s = 0;   ///< --trace-ring SECONDS (0-60): > 0 runs the flight recorder, dumping on request
    std::string trace_dir;     ///< --trace-dir DIR: where the dumps go (default: moengine-traces)
    double trace_gap_ms = 0;   ///< --trace-gap-ms MS: a decode gap of MS or more dumps the flight recorder (at most once a minute)
    std::string draft_log;     ///< --draft-log FILE: one line per verify window (width, accepted, ms)
    bool zero_doorbell = false;   ///< --force-zero-doorbell: every window on the zero-doorbell graph (a scheduling test)
    bool main_card_bits = false;   ///< --diag-main-card-bits: a stage on another card computes the main card's bits (its cuBLAS algorithms, the SM count its kernels plan by): the bitwise A/B of a peer or a split against one card
    bool hy4_vision_cpu = false;                 ///< --diag-hy4-vision-cpu: force Hy4.1-flash SigLIP2 vision onto CPU
    TriState hy4_decode_graph = TriState::Auto;  ///< --diag-hy4-decode-graph auto|on|off: override Hy4.1-flash decode CUDA graph
    int hy4_graph_max_t = 1;                     ///< --diag-hy4-graph-max-t N: max token width T for Hy4.1-flash decode CUDA graph
    bool hy4_l2_prefetch = false;                ///< --diag-hy4-l2-prefetch: toggle L2 prefetch in Hy4.1-flash decode doorbell graph
    std::string qsa_dump_path;                   ///< --diag-qsa-dump PATH: append QSA prefill top-k selected cell IDs to file
    std::map<std::string, double> exp;   ///< --exp NAME=V: short-lived experiment gates, removed when they resolve
};

inline Diag& diagnostics() {
    static Diag d;
    return d;
}

// The value of experiment gate `name` (--exp name=V), or `def` when it was not given.
inline double exp_flag(const char* name, double def = 0.0) {
    const auto& m = diagnostics().exp;
    const auto it = m.find(name);
    return it == m.end() ? def : it->second;
}

}  // namespace moengine::core
