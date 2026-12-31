// tests/models/qwen4exp/flags_test.cpp - what --disable-mtp (and the 16g VRAM profile, which sets it) leaves of the
// drafter options: the pack's MTP or dflash2 drafter is never loaded, while the verify window stays what the start asked
// for (host only, no pack and no GPU).
//
// --vram-profile 16g sets disable_mtp in the common parse and finish_flags() runs after it, so the state built here is
// the one the CLI hands the load: a drafter name is not selected for the pack (qfn_run honours the same flag), and the
// window a start without --spec takes is the one a drafterless start takes.  planned_spec() reads spec_given, so the
// pack cannot put a window back either.
#include "models/qwen4exp/adapter.hpp"

#include "moengine/core/diag.hpp"
#include "moengine/model/flags.hpp"
#include "moengine/models/qwen4exp/options.hpp"

#include <cstdio>
#include <string>

using namespace moengine;
using moengine::models::qwen4exp::Options;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

// --vram-profile 16g, as the common parse leaves the options: the profile's own switches
static Options profile_16g(bool serve) {
    Options o;
    o.vram_profile = "16g";
    o.serve = serve;
    o.vision = false;
    o.vision_in_engine = false;
    o.disable_mtp = true;
    o.kv = "nvfp4";
    return o;
}

int main() {
    {   // serve: no drafter and one-token windows, the mode a drafterless serve run starts in
        Options o = profile_16g(true);
        const auto code = models::qwen4exp::finish_flags(o);
        check(!code.has_value(), "the 16g profile's serve run is accepted");
        check(o.mtp.empty() && o.dflash2.empty() && o.drafter.empty(), "the 16g profile loads no drafter");
        check(o.spec == 1 && o.spec_given, "the 16g profile's serve run takes one-token windows");
    }
    {   // generate: the verify window the pack's drafter would have run, drafting from the prompt lookup only
        Options o = profile_16g(false);
        const auto code = models::qwen4exp::finish_flags(o);
        check(!code.has_value(), "the 16g profile's generate run is accepted");
        check(o.mtp.empty() && o.dflash2.empty(), "the 16g profile's generate run loads no drafter");
        check(o.spec == 8 && o.spec_given, "the 16g profile's generate run keeps a verify window");
    }
    {   // an explicit --spec wins, and the drafter is still not loaded
        Options o = profile_16g(false);
        o.spec = 5;
        o.spec_given = true;
        check(!models::qwen4exp::finish_flags(o).has_value() && o.spec == 5 && o.mtp.empty() && o.dflash2.empty(),
              "an explicit --spec survives --disable-mtp");
    }
    {   // --disable-mtp drops a drafter named before it and the flag that asked for it: no refusal for a stale --drafter
        Options o;
        o.mtp = "pack.pack";
        o.dflash2 = "pack.pack";
        o.drafter = "mtp";
        o.disable_mtp = true;
        check(!models::qwen4exp::finish_flags(o).has_value(), "--disable-mtp with a named drafter is accepted");
        check(o.mtp.empty() && o.dflash2.empty() && o.drafter.empty(), "--disable-mtp drops the drafter names");
    }
    {   // without the flag nothing of a drafter choice is touched here: the pack's own selection decides
        Options o;
        o.mtp = "pack.pack";
        check(!models::qwen4exp::finish_flags(o).has_value() && o.mtp == "pack.pack" && !o.spec_given,
              "without --disable-mtp a drafter choice is left to the pack");
    }
    {   // --diag-qsa-dump wires into core::diagnostics().qsa_dump_path (default empty)
        check(core::diagnostics().qsa_dump_path.empty(), "qsa_dump_path defaults empty");
        Options o;
        const char* argv[] = {"moengine", "--diag-qsa-dump", "/tmp/qsa_sel.bin"};
        int idx = 1;
        model::FlagArgs args{3, const_cast<char**>(argv), idx};
        int code = 0;
        const bool handled = models::qwen4exp::parse_flag("--diag-qsa-dump", args, o, code);
        check(handled && code == 0 && core::diagnostics().qsa_dump_path == "/tmp/qsa_sel.bin",
              "--diag-qsa-dump sets core::diagnostics().qsa_dump_path");
        core::diagnostics().qsa_dump_path.clear();
    }
    {   // #263: dflash2_weights defaults to bf16 (zero silent drafter quantization)
        Options o;
        check(o.dflash2_weights == "bf16", "dflash2_weights defaults to bf16");
    }
    {   // #263/#264: --kv-cache-dtype auto resolves to faithful bf16; silent alias q4 is refused; quantized KV + kv_hybrid register in o.lossy
        Options o;
        o.kv = "auto";
        check(!models::qwen4exp::finish_flags(o).has_value() && o.kv == "bf16" && o.lossy.empty(),
              "--kv-cache-dtype auto resolves to faithful bf16 default with empty o.lossy");

        Options f16;
        f16.kv = "fp16";
        check(!models::qwen4exp::finish_flags(f16).has_value() && f16.kv == "fp16" && f16.lossy.empty(),
              "--kv-cache-dtype fp16 is accepted explicitly");

        Options bad;
        bad.kv = "q4";
        check(models::qwen4exp::finish_flags(bad).has_value(), "silent alias --kv-cache-dtype q4 is refused");

        for (const char* mode : {"int8", "q4_0", "nvfp4", "k8v4", "k8v5"}) {
            Options q;
            q.kv = mode;
            const auto code = models::qwen4exp::finish_flags(q);
            check(!code.has_value() && q.lossy.size() == 1 &&
                      q.lossy[0].flag == std::string("--kv-cache-dtype ") + mode,
                  "quantized --kv-cache-dtype registers in o.lossy");
        }

        Options hyb_off;
        hyb_off.kv = "auto";
        hyb_off.kv_hybrid = "off";
        check(!models::qwen4exp::finish_flags(hyb_off).has_value() && hyb_off.lossy.empty(),
              "--kv-hybrid off leaves o.lossy empty");

        Options hyb_auto;
        hyb_auto.kv = "auto";
        hyb_auto.kv_hybrid = "auto";
        check(!models::qwen4exp::finish_flags(hyb_auto).has_value() && hyb_auto.lossy.size() == 1 &&
                  hyb_auto.lossy[0].flag == "--kv-hybrid auto",
              "--kv-hybrid auto registers in o.lossy");

        Options hyb;
        hyb.kv = "auto";
        hyb.kv_hybrid = "0:int8";
        check(!models::qwen4exp::finish_flags(hyb).has_value() && hyb.lossy.size() == 1 &&
                  hyb.lossy[0].flag == "--kv-hybrid 0:int8",
              "non-off --kv-hybrid registers in o.lossy");

        Options bad_df;
        const char* argv_df[] = {"moengine", "--dflash2-weights", "q4_0"};
        int idx_df = 1;
        model::FlagArgs args_df{3, const_cast<char**>(argv_df), idx_df};
        int code_df = 0;
        check(models::qwen4exp::parse_flag("--dflash2-weights", args_df, bad_df, code_df) && code_df == 2,
              "invalid --dflash2-weights value fails fast with exit 2");
    }
    std::printf("%s\n", failures ? "flags_test: FAILED" : "flags_test: all passed");
    return failures ? 1 : 0;
}
