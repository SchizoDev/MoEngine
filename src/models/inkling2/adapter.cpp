// src/models/inkling2/adapter.cpp - ModelAdapter registration for Inkling 2 Mini direct .safetensors checkpoints.
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2 & InklingParser specs.
#include "moengine/artifact/gguf_reader.hpp"
#include "moengine/core/diag.hpp"
#include "moengine/core/model_file.hpp"
#include "moengine/core/pinned.hpp"
#include "moengine/log.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/model/flags.hpp"
#include "moengine/models/inkling2/direct_checkpoint.hpp"
#include "moengine/models/inkling2/meta.hpp"
#include "moengine/program/options.hpp"
#include "models/inkling2/model.hpp"
#include "models/inkling2/pretok_inkling2.hpp"

#include <cstdlib>
#include <filesystem>

namespace moengine::models::inkling2 {
namespace {

constexpr int kDirectThreads = 12;
constexpr int64_t kEosId = 200006;       // <|content_model_end_sampling|>
constexpr int64_t kTurnId = 200000;      // <|message_user|>
constexpr int64_t kImagePadId = 200054;  // <|unused_200054|>

int64_t key_i(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string("inkling2.") + suffix);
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
            if (key_i(g, k) <= 0) return std::string("missing or zero inkling2.") + k;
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

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<InklingModel>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "inkling2"}; }

    int max_slots() const override { return 16; }
    int pool_slots(const program::CommonOptions&) const override { return 8; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }

    model::TokenNames token_names() const override {
        model::TokenNames t;
        t.eos = {"<|content_model_end_sampling|>"};
        t.turn = "<|message_user|>";
        t.image_pad = "<|unused_200054|>";
        return t;
    }

    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "inkling2";
        p.split = pretok_inkling2;
        p.ignore_merges = true;
        return p;
    }

    // Matches official Inkling-2 chat_template.jinja & vLLM InklingParser:
    //   <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<|message_model|>";
        f.fn_mid = "<|content_invoke_tool_json|>{\"name\":{name},\"args\":";
        f.fn_close = "}";
        f.call_close = "<|end_message|>";
        f.json_args = true;
        f.sorted_args = true;
        f.trigger_pattern = "<\\|message_model\\|>[^<]";
        return f;
    }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.header = "<|message_model|>";
        f.think_open = "<|content_thinking|>";
        f.think_close = "<|end_message|>";
        f.answer_open = "<|content_text|>";
        return f;
    }

    const char* model_name(const core::Json&) const override { return "Inkling-2-Mini"; }
    const char* community_quant(const core::Json&) const override { return "NVFP4-MXFP8"; }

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
                moengine::log::error("moengine", "inkling2: --spec must be an integer in [0, 32]");
                code = 2;
                return true;
            }
            o.spec = static_cast<int>(v);
            o.spec_given = true;
            return true;
        }
        if (a == "--draft-log") {
            core::diagnostics().draft_log = args.next("--draft-log");
            return true;
        }
        return false;
    }

    int planned_spec(const program::CommonOptions& o) const override { return o.spec; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.eos_ids.empty()) o.eos_ids.push_back(kEosId);
        if (!o.turn_token_given) o.turn_token = kTurnId;
        if (!o.image_pad_given) o.image_pad_id = kImagePadId;

        // Bundled DSpark drafter (mtp.safetensors): default verify window to block_size (8 = anchor + 7 drafts)
        // when present and --spec was not passed explicitly.
        if (accepts_source(o.model)) {
            Inkling2Meta probe;
            std::string perr;
            const std::filesystem::path mtp_path = std::filesystem::path(o.model) / "mtp.safetensors";
            if (probe.load(o.model, perr) && probe.mtp.present && std::filesystem::is_regular_file(mtp_path)) {
                if (!o.spec_given) o.spec = probe.mtp.block_size;
                if (o.spec >= 2 && o.spec > probe.mtp.block_size) {
                    moengine::log::error("inkling2",
                                         "--spec %d exceeds the checkpoint's mtp block_size %d",
                                         o.spec, probe.mtp.block_size);
                    return 2;
                }
            } else if (o.spec_given && o.spec >= 2) {
                moengine::log::error("inkling2",
                                     "--spec %d requires mtp_config and mtp.safetensors in the checkpoint directory",
                                     o.spec);
                return 2;
            }
        }

        // Official vLLM default KV cache dtype is bfloat16 (`auto` -> `bfloat16`); `fp8`/`fp8_e4m3` and
        // `nvfp4`/`fp4` are opt-in lossy formats.
        if (o.kv.empty() || o.kv == "auto" || o.kv == "bfloat16") o.kv = "bf16";
        if (o.kv == "fp8_e4m3") o.kv = "fp8";
        if (o.kv == "nvfp4_e2m1" || o.kv == "fp4") o.kv = "nvfp4";
        if (o.kv != "bf16" && o.kv != "fp8" && o.kv != "nvfp4") {
            moengine::log::error("inkling2",
                                 "unsupported --kv-cache-dtype '%s': official Inkling 2 supports 'bf16' (default), opt-in 'fp8', or opt-in 'nvfp4' (no silent aliasing)",
                                 o.kv.c_str());
            return 2;
        }
        if (o.kv == "fp8") {
            o.lossy.push_back({"--kv-cache-dtype fp8",
                               "unit-scale E4M3 KV cache (Lossy / approximate vs official bfloat16 baseline)"});
        } else if (o.kv == "nvfp4") {
            o.lossy.push_back({"--kv-cache-dtype nvfp4",
                               "NVFP4 KV cache: E2M1 codes with an E4M3 scale per 16 values (Lossy / approximate vs official bfloat16 baseline)"});
        }
        return std::nullopt;
    }

    bool accepts_source(const std::string& path) const override {
        namespace fs = std::filesystem;
        if (!fs::is_directory(path) || !fs::is_regular_file(fs::path(path) / "config.json")) return false;
        Inkling2Meta probe;
        std::string err;
        if (!probe.load(path, err)) return false;
        return probe.validate().empty();
    }

    bool open_source(const std::string& path, const program::CommonOptions&, model::ModelSource& out,
                     std::string& err) const override {
        Inkling2Meta probe;
        if (!probe.load(path, err)) return false;
        if (std::string bad = probe.validate(); !bad.empty()) {
            err = "inkling2: config.json: " + bad;
            return false;
        }

        auto source = std::make_shared<DirectSource>();
        DirectOptions opts;
        opts.threads = kDirectThreads;

        if (probe.n_nvfp4_layers > 0) {
            const uint64_t bytes = direct_nvfp4_arena_bytes(probe);
            source->nvfp4_arena = std::make_unique<core::PinnedArena>(
                bytes, direct_nvfp4_layer_bounds(probe), std::string{}, 0, /*per_slice_sheddable=*/true);
            if (!source->nvfp4_arena->valid()) {
                err = "inkling2: NVFP4 expert PinnedArena reservation failed (" +
                      std::to_string(bytes / (1024 * 1024)) + " MiB): " + source->nvfp4_arena->note;
                return false;
            }
            opts.nvfp4_arena = source->nvfp4_arena->data();
            opts.nvfp4_arena_bytes = source->nvfp4_arena->capacity;
            moengine::log::info("moengine inkling2", "NVFP4 expert arena: %s", source->nvfp4_arena->note.c_str());
        }

        if (probe.n_mxfp8_layers > 0) {
            const uint64_t bytes = direct_mxfp8_arena_bytes(probe);
            source->mxfp8_arena = std::make_unique<core::PinnedArena>(
                bytes, direct_mxfp8_layer_bounds(probe), std::string{}, 0, /*per_slice_sheddable=*/true);
            if (!source->mxfp8_arena->valid()) {
                err = "inkling2: MXFP8 expert PinnedArena reservation failed (" +
                      std::to_string(bytes / (1024 * 1024)) + " MiB): " + source->mxfp8_arena->note;
                return false;
            }
            opts.mxfp8_arena = source->mxfp8_arena->data();
            opts.mxfp8_arena_bytes = source->mxfp8_arena->capacity;
            moengine::log::info("moengine inkling2", "MXFP8 expert arena: %s", source->mxfp8_arena->note.c_str());
        }

        source->checkpoint = std::make_unique<DirectCheckpoint>();
        if (!source->checkpoint->open(path, opts, err)) return false;
        moengine::log::info("moengine inkling2", "%s: %s", path.c_str(), source->checkpoint->summary().c_str());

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

}  // namespace moengine::models::inkling2
