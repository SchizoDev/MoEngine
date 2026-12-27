#include "moengine/artifact/gguf_reader.hpp"
#include "moengine/core/diag.hpp"
#include "moengine/core/model_file.hpp"
#include "moengine/core/pinned.hpp"
#include "moengine/log.hpp"
#include "moengine/model/flags.hpp"
#include "moengine/models/nemochonk/load/direct_checkpoint.hpp"
#include "moengine/models/nemochonk/load/direct_experts.hpp"
#include "moengine/models/nemochonk/load/direct_meta.hpp"
#include "moengine/program/options.hpp"
#include "moengine/safetensors/checkpoint_probe.hpp"
#include "models/nemochonk/meta.hpp"
#include "models/nemochonk/model.hpp"
#include "models/nemochonk/pretok_nemochonk.hpp"

#include <charconv>
#include <climits>

namespace moengine::models::nemochonk {
namespace {

constexpr int kDirectThreads = 6;
constexpr int64_t kEosId = 2;         // Tekken v15 "</s>"
constexpr int64_t kInstCloseId = 4;   // Tekken v15 "[/INST]"

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NemochonkModel>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "nemochonk"}; }

    int max_slots() const override { return 16; }
    int pool_slots(const program::CommonOptions& o) const override {
        // Each DFlash 2 session holds non-elastic KV rings (~135 MiB/slot); default to 4 pooled slots when DFlash 2 is
        // attached so the VRAM expert cache keeps its headroom (--max-num-seqs N still raises up to max_slots()).
        return o.dflash2_dir.empty() ? 16 : 4;
    }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }

    model::TokenNames token_names() const override {
        model::TokenNames t;
        t.eos = {"</s>"};
        // [/INST] closes the user message and opens the assistant reply. A checkpoint at its position resumes a new
        // turn after the cached conversation (including the thinking-off [THINK][/THINK] generation prompt); using
        // [INST] here checkpointed only the start of the first user message.
        t.turn = "[/INST]";
        t.image_pad = "[IMG]";
        return t;
    }

    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "nemochonk";
        p.split = pretok_nemochonk;
        p.ignore_merges = true;
        return p;
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "[TOOL_CALLS]";
        f.call_close = "";
        f.fn_open = "";
        f.fn_mid = "[ARGS]";
        f.fn_close = "";
        f.json_args = true;
        f.trigger = "[TOOL_CALLS]";
        return f;
    }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "[THINK]";
        f.think_close = "[/THINK]";
        f.reply_opens_think = true;
        return f;
    }

    const char* model_name(const core::Json& kv) const override {
        const core::Json* layers = kv.get("nemochonk.sublayer_count");
        if (layers && layers->i64() > 100) return "NemoChonk-Flash-422B-A24B";
        return "NemoChonk-Nano-95B-A7B";
    }

    const char* community_quant(const core::Json&) const override { return "MXFP4"; }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (a == "--spec") {
            const std::string raw = args.next("--spec");
            int64_t v = 0;
            const auto res = std::from_chars(raw.data(), raw.data() + raw.size(), v);
            if (raw.empty() || res.ec != std::errc{} || res.ptr != raw.data() + raw.size() || v < 0 || v > INT_MAX) {
                moengine::log::error("moengine", "--spec needs a nonnegative integer within range");
                code = 2;
                return true;
            }
            o.spec = static_cast<int>(v);
            o.spec_given = true;
            return true;
        }
        if (a == "--draft-log") {
            moengine::core::diagnostics().draft_log = args.next("--draft-log");
            return true;
        }
        if (a == "--kv") {
            o.kv = args.next("--kv");
            return true;
        }
        return false;
    }

    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec;
        if (!o.dflash2_dir.empty()) return 16;
        return 4;  // default: 1 anchor + 3 MTP drafts
    }

    // A direct checkpoint has no pack to name its end-of-text token: Tekken v15 fixes </s> at id 2. Without it the
    // grammar guard treats </s> as a non-text token and masks it, so a tool-call reply never ends (#160).
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.dflash2_dir.empty()) {
            // DFlash 2 drafting is on by default (--spec 16); --spec 0/1 turns it off, and explicit values are bounded.
            if (!o.spec_given) o.spec = 16;
            if (o.spec < 0 || o.spec > 16) {
                moengine::log::error("moengine", "nemochonk: --spec must be an integer in [0, 16] with --dflash2-dir");
                return 2;
            }
        } else if (!o.spec_given) {
            // MTP drafting is on by default (--spec 4); --spec 0/1 turns it off and skips the drafter's expert layer.
            o.spec = 4;
        }
        if (o.eos_ids.empty()) o.eos_ids.push_back(kEosId);
        // A direct checkpoint has no pack vocabulary for pack_tokens() to resolve TokenNames::turn from. Tekken v15
        // fixes [/INST] at id 4: it closes the user turn and opens the assistant reply, so a prompt checkpoint there
        // resumes every later turn of the conversation (including the thinking-off [THINK][/THINK] generation suffix,
        // which is not part of the rendered history).
        if (!o.turn_token_given) o.turn_token = kInstCloseId;
        // Official NemoChonk DSA KV cache defaults to FP8 (fp8_ds_mla), with explicit BF16 full-precision override.
        if (!o.kv.empty() && o.kv != "auto" && o.kv != "fp8" && o.kv != "fp8_ds_mla" && o.kv != "bf16" &&
            o.kv != "bfloat16") {
            moengine::log::error("nemochonk",
                               "unsupported --kv-cache-dtype %s: NemoChonk supports auto, fp8 (fp8_ds_mla), or bf16 (bfloat16)",
                               o.kv.c_str());
            return 2;
        }
        if (o.kv.empty()) o.kv = "auto";
        // A direct checkpoint's image encoder comes from its own params.json `vision_encoder` and safetensors tensors;
        // a text-only checkpoint refuses --vision here, before any card or arena is made.
        if (o.vision && accepts_source(o.model)) {
            load::DirectMeta probe;
            std::string err;
            if (!probe.load(o.model, err) || !probe.vision.present) {
                moengine::log::error("moengine generate",
                                   "--vision: this checkpoint's params.json carries no vision_encoder, so a picture "
                                   "cannot be encoded; drop --vision or use a checkpoint that carries one");
                return 2;
            }
            // A direct checkpoint has no pack vocabulary for pack_tokens() to resolve the picture pad token from:
            // params.json vision_encoder.image_token_id names the [IMG] token the prompt's picture rows replace.
            if (!o.image_pad_given && probe.vision.image_token_id >= 0) o.image_pad_id = probe.vision.image_token_id;
        }
        return std::nullopt;
    }

    bool accepts_source(const std::string& path) const override {
        if (!moengine::safetensors::is_mistral_params_checkpoint(path)) return false;
        load::DirectMeta probe;
        std::string err;
        if (!probe.load(path, err)) return false;
        return probe.validate().empty();
    }

    bool open_source(const std::string& path, const program::CommonOptions& o, model::ModelSource& out,
                     std::string& err) const override {
        load::DirectMeta probe;
        if (!probe.load(path, err)) return false;
        if (std::string bad = probe.validate(); !bad.empty()) {
            err = "params.json: " + bad;
            return false;
        }
        auto source = std::make_shared<load::DirectSource>();
        load::DirectOptions opts;
        opts.threads = kDirectThreads;
        opts.dflash2_dir = o.dflash2_dir;
        const bool skip_mtp = o.spec < 2 || !o.dflash2_dir.empty();   // plain decode or DFlash 2: no MTP experts
        opts.skip_mtp_experts = skip_mtp;
        if (probe.n_moe > 0) {
            const uint64_t bytes = load::direct_expert_arena_bytes(probe, !skip_mtp);
            source->arena = std::make_unique<moengine::core::PinnedArena>(
                bytes, load::direct_expert_layer_bounds(probe, !skip_mtp),
                std::string{}, 0, /*per_slice_sheddable=*/true);
            if (!source->arena->valid()) {
                err = "nemochonk: expert arena could not be reserved (" + std::to_string(bytes) +
                      " B): " + source->arena->note;
                return false;
            }
            opts.expert_arena = source->arena->data();
            opts.expert_arena_bytes = source->arena->capacity;
        }
        source->checkpoint = std::make_unique<load::DirectCheckpoint>();
        if (!source->checkpoint->open(path, opts, err)) return false;
        moengine::log::info("moengine nemochonk", "%s: %s", path.c_str(), source->checkpoint->summary().c_str());
        if (!source->checkpoint->sections().empty()) {
            core::ModelFile file;
            if (!file.open_memory(path, source->checkpoint->sections(), source->checkpoint->file_sections(),
                                  source->checkpoint->meta_json(), err)) {
                return false;
            }
            out.file = std::make_shared<const core::ModelFile>(std::move(file));
        }
        out.data = std::move(source);
        return true;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace moengine::models::nemochonk
