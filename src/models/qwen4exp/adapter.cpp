// Flash-Next adapter. Decode, prefill and the drafter stay on the engine's own paths (core/verify, prefill,
// mtp); this adapter owns the architecture guard, the geometry and the side-table/tokenizer descriptions.
#include "models/qwen4exp/adapter.hpp"
#include "models/qwen4exp/load/engine_local.hpp"
#include "moengine/models/qwen4exp/load/direct_meta.hpp"
#include "moengine/models/qwen4exp/load/direct_vision.hpp"
#include "moengine/models/qwen4exp/load/safetensors_source.hpp"
#include "moengine/safetensors/checkpoint_probe.hpp"
#include "models/qwen4exp/meta.hpp"

#include "moengine/artifact/gguf_reader.hpp"
#if defined(MOENGINE_PLUGIN_GGUF)
#include "moengine/artifact/model_file_gguf_view.hpp"
#endif
#include "moengine/core/model_file.hpp"
#include "moengine/log.hpp"
#include "moengine/models/qwen4exp/decode/layout.hpp"
#include "moengine/models/qwen4exp/kernels/verify_kernels.hpp"
#include "moengine/models/qwen4exp/kernels/dec_moe.hpp"
#include "unicode_flags.hpp"
#include "moengine/models/qwen4exp/options.hpp"
#include "moengine/program/context.hpp"
#include "moengine/program/qwen_forms.hpp"
#include "moengine/core/elastic_kv.hpp"

#include <exception>

namespace moengine::models::qwen4exp {
namespace {

constexpr const char* kPrefix = "qwen4exp.";

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "qwen4exp"; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const override {
        return run_engine(static_cast<Options&>(o), cards);
    }

    // A Hugging Face checkpoint directory of this architecture, served without a converter in between: its text
    // tower's model_type (`qwen4_moe`, `qwen4_exp`, their `*_text` forms, ...) says whether it is one, so another
    // architecture's checkpoint is left to its own adapter instead of being refused here as "not a Qwen4 text tower".
    bool accepts_source(const std::string& path) const override { return load::is_qwen4_checkpoint(path); }

    int max_slots() const override { return kernels::kMaxBatchSlots; }   // a round of more slots runs several batch windows
    // The slots are state slots while the K/V backs from the elastic KV (the expert cache's tail gives way to cells as a
    // conversation grows): every slot costs its recurrent state and its first cells, and the cache is sized for one
    // conversation of the whole context.  A start whose K/V is not elastic (a layer split, --kv-resident, --vram-elastic,
    // or a context the elastic base covers) holds every slot's cells whole: one slot, --max-running N for more.
    int pool_slots(const program::CommonOptions& o) const override {
        const size_t gb = o.gpu_mode.find_first_not_of(" \t"), ge = o.gpu_mode.find_last_not_of(" \t");
        const bool split = gb != std::string::npos && o.gpu_mode.compare(gb, ge - gb + 1, "split") == 0;   // (--gpu-mode, as given)
        const bool elastic = !split && o.kv_resident == 0 && !static_cast<const Options&>(o).vram_elastic &&
                             ((!o.max_context_resolved && o.max_context == 0) || o.max_context > core::kElasticKvBaseBatch);
        return elastic ? kernels::kMaxBatchSlots : 1;
    }
    // the prompt path lends the expert cache's tail and the CPU pool, which the windows use: a read owns the card
    bool reads_beside(const program::CommonOptions&) const override { return false; }

    // peer: the main card, kDmMaxX peers with their own rings and one more; split: one stage per card (SplitDrive)
    program::GpuModes gpu_modes() const override { return {kernels::kDmMaxX + 2, engine_local::SplitDrive::kMax, 0, true}; }

    // pinned tiers; without --resident-experts a pack larger than free RAM is refused
    const char* quality_flags() const override { return "--spec 5 --adapt-swaps 0 --peer-adapt-swaps 0 --resident-experts"; }
    int quality_window() const override { return 0; }

    // Qwen4-35B-A3B is the 2048-wide shape with routed experts
    const char* model_name(const core::Json& kv) const override {
        const core::Json* w = kv.get("qwen4exp.embedding_length");
        return w != nullptr && w->i64() == 2048 && kv.get("qwen4exp.expert_count") != nullptr ? "Qwen4-35B-A3B" : "Qwen3.8-Flash-Next";
    }

    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override {
        return {{model::SideTableSpec::Kind::Ple, "per_layer_token_embd.weight", 0, 0}};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }

    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    // Qwen4 packs name `qwen4`: Qwen3.5's split, tiktoken-encoded (a piece that is a vocabulary entry is that token)
    std::vector<PreTokenizer> pretokenizers() const override {
        return {pretokenizer(), {"qwen4", program::tokenizer::pretok_qwen35, true}};
    }

    model::TokenNames token_names() const override { return program::qwen_token_names(); }

    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }

    std::unique_ptr<program::CommonOptions> make_options() const override { return std::make_unique<Options>(); }
    bool parse_flag(const std::string& name, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        return qwen4exp::parse_flag(name, args, static_cast<Options&>(o), code);
    }
    // the pack's drafter runs in windows of 8 unless --spec says otherwise (resolve_model_options)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        core::ModelFile file;
        std::string err;
        if (o.model.empty() || !file.open(o.model, err)) return 0;
        core::ModelSources srcs;
        core::model_sources(file, srcs);
        return !srcs.dflash2.empty() || (!srcs.mtp_dense.empty() && !srcs.mtp_dense_index.empty() && !srcs.mtp_experts.empty()) ? 8 : 0;
    }
    std::optional<int> resolve_context(program::CommonOptions& o) const override {
        if (o.max_context_resolved || o.model.empty()) return std::nullopt;
        int64_t checkpoint = 0;
        if (accepts_source(o.model)) {
            load::DirectMeta probe;
            std::string err;
            if (!probe.load(o.model, err)) {
                moengine::log::error("moengine generate", "%s: %s", o.model.c_str(), err.c_str());
                return 2;
            }
            checkpoint = probe.context;
        } else {
            // Container packs expose their metadata through a registered GGUF view; raw GGUF files open directly.
            core::ModelFile pack;
            std::string merr;
            if (pack.open(o.model, merr)) {
                if (!pack.load_meta(merr)) {
                    moengine::log::error("moengine generate", "%s: %s", o.model.c_str(), merr.c_str());
                    return 2;
                }
#if defined(MOENGINE_PLUGIN_GGUF)
                if (!core::register_gguf_view(pack, merr)) {
                    moengine::log::error("moengine generate", "%s: %s", o.model.c_str(), merr.c_str());
                    return 2;
                }
#endif
            }
            try {
                const GgufFile pack_meta(o.model);
                checkpoint = describe_meta(pack_meta).context_length;
            } catch (const std::exception& e) {
                moengine::log::error("moengine generate", "%s: %s", o.model.c_str(), e.what());
                return 2;
            }
        }
        if (const auto resolution = moengine::program::apply_max_context(o, checkpoint, "moengine generate");
            !resolution.error.empty()) {
            moengine::log::error("moengine generate", "%s", resolution.error.c_str());
            return 2;
        }
        return std::nullopt;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = qwen4exp::finish_flags(static_cast<Options&>(o))) return code;
        // A checkpoint read directly carries its vision tower in the in-memory `vision/mmproj` section when its shards
        // hold `model.visual.*` tensors; a text-only checkpoint refuses --vision here, before any card or arena is made.
        if (o.vision && accepts_source(o.model)) {
            moengine::safetensors::ShardIndex index;
            std::string err;
            if (!index.open(o.model, err)) {
                moengine::log::error("moengine generate", "--vision: %s", err.c_str());
                return 2;
            }
            if (!load::has_direct_vision(index)) {
                moengine::log::error("moengine generate",
                                   "--vision: this checkpoint's shards carry no vision tower, so a picture cannot be "
                                   "encoded; drop --vision or use a checkpoint that carries one");
                return 2;
            }
        }
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace moengine::models::qwen4exp
