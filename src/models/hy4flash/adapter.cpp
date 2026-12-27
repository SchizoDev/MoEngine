// src/models/hy4flash/adapter.cpp - ModelAdapter registration for Hy4.1-flash direct .safetensors checkpoints.
#include "moengine/artifact/gguf_reader.hpp"
#include "moengine/core/diag.hpp"
#include "moengine/core/model_file.hpp"
#include "moengine/core/pinned.hpp"
#include "moengine/log.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/model/flags.hpp"
#include "moengine/models/hy4flash/direct_checkpoint.hpp"
#include "moengine/models/hy4flash/meta.hpp"
#include "moengine/program/options.hpp"
#include "moengine/safetensors/quant_schema.hpp"
#include "models/hy4flash/model.hpp"
#include "models/hy4flash/pretok_hy4.hpp"

#include <cstdlib>
#include <filesystem>

namespace moengine::models::hy4flash {
namespace {

constexpr int kDirectThreads = 12;
constexpr int64_t kEosId = 120025;          // <｜hy_end:opensource｜>
constexpr int64_t kTurnId = 120001;         // <｜hy_middle:opensource｜>
constexpr int64_t kImagePadId = 120120;     // <｜hy_image▁pad:opensource｜>

int64_t key_i(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string("hy4flash.") + suffix);
    return v ? static_cast<int64_t>(v->u) : 0;
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override {
        const MetaValue* a = g.get("general.architecture");
        if (!a) return "missing general.architecture";
        if (a->s != kArch) return "architecture is '" + a->s + "', this adapter requires '" + kArch + "'";
        for (const char* k : {"block_count", "embedding_length", "context_length", "vocab_size"}) {
            if (key_i(g, k) <= 0) return std::string("missing or zero hy4flash.") + k;
        }
        return {};
    }
    model::ModelDesc describe(const GgufFile& g) const override {
        model::ModelDesc d;
        d.arch = kArch;
        d.n_layers = key_i(g, "block_count");
        d.n_embd = key_i(g, "embedding_length");
        d.context_length = key_i(g, "context_length");
        d.n_expert = key_i(g, "expert_count");
        d.n_expert_used = key_i(g, "expert_used_count");
        d.n_ff_exp = key_i(g, "expert_feed_forward_length");
        if (const MetaValue* t = g.get("tokenizer.ggml.tokens"); t && t->count > 0) d.n_vocab = static_cast<int64_t>(t->count);
        else d.n_vocab = key_i(g, "vocab_size");
        return d;
    }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Hy4Model>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "hy_v4"}; }

    int max_slots() const override { return 16; }
    int pool_slots(const program::CommonOptions&) const override { return 8; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key == "hy4flash-42x512") return {"hy4flash-42x512.prof"};
        return {};
    }

    model::TokenNames token_names() const override {
        model::TokenNames t;
        t.eos = {"<｜hy_end:opensource｜>"};
        t.turn = "<｜hy_middle:opensource｜>";
        t.image_pad = "<｜hy_image▁pad:opensource｜>";
        return t;
    }

    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "hy_v4";
        p.split = pretok_hy4;
        p.ignore_merges = false;
        return p;
    }

    program::grammar::ToolForm tool_form() const override {
        // <tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource>
        // <arg_value:opensource>V</arg_value:opensource></tool_call:opensource>...</tool_calls:opensource>
        program::grammar::ToolForm f;
        f.call_open = "<tool_calls:opensource>";
        f.call_close = "</tool_calls:opensource>";
        f.fn_open = "<tool_call:opensource>";
        f.fn_mid = "";
        f.fn_close = "</tool_call:opensource>";
        f.param_open = "<arg_key:opensource>";
        f.param_mid_text = f.param_mid_value = "</arg_key:opensource><arg_value:opensource>";
        f.param_close = "</arg_value:opensource>";
        f.text_end = "</arg_value:opensource>";
        f.calls_share_block = true;
        f.trigger = f.call_open;
        return f;
    }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<think:opensource>";
        f.think_close = "</think:opensource>";
        f.reply_opens_think = true;
        return f;
    }

    const char* model_name(const core::Json&) const override { return "Hy4.1-flash"; }
    const char* community_quant(const core::Json&) const override { return "NVFP4"; }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (a == "--kv") {
            o.kv = args.next("--kv");
            return true;
        }
        if (a == "--spec") {
            char* end = nullptr;
            const char* raw = args.next("--spec");
            const long v = std::strtol(raw, &end, 10);
            if (end == raw || *end != '\0' || v < 0 || v > 32) {
                moengine::log::error("moengine", "hy4flash: --spec must be an integer in [0, 32]");
                code = 2;
                return true;
            }
            o.spec = static_cast<int>(v);
            o.spec_given = true;
            return true;
        }
        if (a == "--diag-hy4-vision-cpu") {
            core::diagnostics().hy4_vision_cpu = true;
            return true;
        }
        if (a == "--diag-hy4-decode-graph") {
            const std::string v = args.next("--diag-hy4-decode-graph");
            if (v == "auto") core::diagnostics().hy4_decode_graph = core::Diag::TriState::Auto;
            else if (v == "on") core::diagnostics().hy4_decode_graph = core::Diag::TriState::On;
            else if (v == "off") core::diagnostics().hy4_decode_graph = core::Diag::TriState::Off;
            else {
                moengine::log::error("moengine", "hy4flash: --diag-hy4-decode-graph must be auto, on, or off");
                code = 2;
            }
            return true;
        }
        if (a == "--diag-hy4-graph-max-t") {
            char* end = nullptr;
            const char* raw = args.next("--diag-hy4-graph-max-t");
            const long v = std::strtol(raw, &end, 10);
            if (end == raw || *end != '\0' || v < 0 || v > 8) {
                moengine::log::error("moengine", "hy4flash: --diag-hy4-graph-max-t must be an integer in [0, 8]");
                code = 2;
                return true;
            }
            core::diagnostics().hy4_graph_max_t = static_cast<int>(v);
            return true;
        }
        if (a == "--diag-hy4-l2-prefetch") {
            core::diagnostics().hy4_l2_prefetch = true;
            return true;
        }
        return false;
    }

    int planned_spec(const program::CommonOptions& o) const override { return o.spec; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.eos_ids.empty()) o.eos_ids.push_back(kEosId);
        if (!o.turn_token_given) o.turn_token = kTurnId;
        if (!o.image_pad_given) o.image_pad_id = kImagePadId;

        // Bundled DFly2.1 draft: default the verify window to the checkpoint's dfly_block_size (V=8 = anchor + 7
        // drafts, matching SGLang's speculative_num_draft_tokens), unless --spec was passed explicitly.
        if (accepts_source(o.model)) {
            Hy4Meta probe;
            std::string perr;
            if (probe.load(o.model, perr) && probe.dfly.present) {
                if (!o.spec_given) o.spec = probe.dfly.block_size;
                if (o.spec >= 2 && o.spec > probe.dfly.block_size) {
                    moengine::log::error("moengine",
                                         "hy4flash: --spec %d exceeds the checkpoint's dfly_block_size %d", o.spec,
                                         probe.dfly.block_size);
                    return 2;
                }
            } else if (o.spec_given && o.spec >= 2) {
                moengine::log::error("moengine",
                                     "hy4flash: --spec needs a checkpoint with bundled DFly draft weights");
                return 2;
            }
        }

        // Enforce checkpoint kv_scale_policy: RadixArk/Hy4.1-flash-NVFP4 forbids quantized KV scales.
        if (o.kv.empty()) o.kv = "bf16";
        if (o.kv != "auto" && o.kv != "bf16" && o.kv != "bfloat16") {
            moengine::log::error("hy4flash",
                                 "unsupported --kv-cache-dtype %s: Hy4.1-flash enforces BF16 KV (kv_scale_policy: forbidden; no silent aliasing)",
                                 o.kv.c_str());
            return 2;
        }
        return std::nullopt;
    }

    bool accepts_source(const std::string& path) const override {
        namespace fs = std::filesystem;
        if (!fs::is_directory(path) || !fs::is_regular_file(fs::path(path) / "config.json")) return false;
        Hy4Meta probe;
        std::string err;
        if (!probe.load(path, err)) return false;
        return probe.model_type == "hy_v4_flash" && probe.validate().empty();
    }

    bool open_source(const std::string& path, const program::CommonOptions&, model::ModelSource& out,
                     std::string& err) const override {
        Hy4Meta probe;
        if (!probe.load(path, err)) return false;
        if (std::string bad = probe.validate(); !bad.empty()) {
            err = "hy4flash: config.json: " + bad;
            return false;
        }
        auto source = std::make_shared<DirectSource>();
        DirectOptions opts;
        opts.threads = kDirectThreads;
        if (probe.n_moe_layers > 0) {
            const uint64_t bytes = direct_expert_arena_bytes(probe);
            source->arena = std::make_unique<core::PinnedArena>(
                bytes, direct_expert_layer_bounds(probe), std::string{}, 0, /*per_slice_sheddable=*/true);
            if (!source->arena->valid()) {
                err = "hy4flash: NVFP4 expert PinnedArena reservation failed (" +
                      std::to_string(bytes / (1024 * 1024)) + " MiB): " + source->arena->note;
                return false;
            }
            opts.expert_arena = source->arena->data();
            opts.expert_arena_bytes = source->arena->capacity;
        }
        source->checkpoint = std::make_unique<DirectCheckpoint>();
        if (!source->checkpoint->open(path, opts, err)) return false;
        moengine::log::info("moengine hy4flash", "%s: %s", path.c_str(), source->checkpoint->summary().c_str());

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

}  // namespace moengine::models::hy4flash
