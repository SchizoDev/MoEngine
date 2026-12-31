#include "models/muse_glimmer/model.hpp"
#include "models/muse_glimmer/pretok_muse.hpp"

#include "moengine/artifact/gguf_reader.hpp"
#include "moengine/core/diag.hpp"
#include "moengine/core/model_file.hpp"
#include "moengine/dense/model.hpp"
#include "moengine/log.hpp"
#include "moengine/model/flags.hpp"
#include "moengine/plugins/format_plugin.hpp"
#include "moengine/plugins/gpu_dispatch.hpp"
#include "moengine/plugins/registry.hpp"
#include "moengine/program/options.hpp"
#include "moengine/safetensors/checkpoint_probe.hpp"
#include "moengine/safetensors/virtual_pack.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>

namespace moengine::models::muse_glimmer {
namespace {

namespace fs = std::filesystem;
namespace st = moengine::safetensors;

uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string("muse_glimmer.") + suffix);
    return v ? v->u : 0;
}

std::shared_ptr<const std::vector<uint8_t>> bytes_of(const std::string& s) {
    return std::make_shared<const std::vector<uint8_t>>(s.begin(), s.end());
}

bool is_muse_arch_name(const std::string& arch) {
    return arch == "muse_glimmer" || arch == "muse-glimmer" || arch.rfind("muse_glimmer", 0) == 0 ||
           arch.rfind("muse-glimmer", 0) == 0;
}

const FormatPluginVTable* probe_muse_plugin(const std::string& path, std::string* out_effect = nullptr) {
    const FormatPluginVTable* vt = plugins::PluginRegistry::instance().probe(path);
    if (vt == nullptr || vt->read_metadata == nullptr) return nullptr;
    PluginRepoHandle repo = nullptr;
    char err_buf[256] = {};
    if (vt->open(path.c_str(), "", &repo, err_buf, sizeof(err_buf)) != 0 || repo == nullptr) return nullptr;
    std::string arch, merr;
    const bool ok = plugins::read_plugin_metadata(vt, repo, "general.architecture", arch, merr) &&
                    is_muse_arch_name(arch);
    if (ok && out_effect != nullptr) {
        std::string eff, eerr;
        if (plugins::read_plugin_metadata(vt, repo, "moengine.effect_summary", eff, eerr) && !eff.empty()) {
            *out_effect = eff;
        } else {
            *out_effect = std::string("format plugin '") + (vt->name ? vt->name : "unknown") +
                          "': Lossy / approximate non-native checkpoint";
        }
    }
    vt->close(repo);
    return ok ? vt : nullptr;
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "muse_glimmer"; }

    std::string validate(const GgufFile& g) const override {
        const MetaValue* arch = g.get("general.architecture");
        if (!arch) return "missing general.architecture";
        if (arch->s != "muse_glimmer") return "architecture is '" + arch->s + "', this adapter requires 'muse_glimmer'";
        for (const char* k : {"block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
                              "attention.key_length", "feed_forward_length", "context_length"})
            if (key_u(g, k) == 0) return std::string("missing or zero muse_glimmer.") + k;
        return {};
    }

    model::ModelDesc describe(const GgufFile& g) const override {
        model::ModelDesc d;
        d.arch = "muse_glimmer";
        d.n_layers = (int64_t) key_u(g, "block_count");
        d.n_embd = (int64_t) key_u(g, "embedding_length");
        d.n_ff_exp = (int64_t) key_u(g, "feed_forward_length");
        d.context_length = (int64_t) key_u(g, "context_length");
        if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
        else d.n_vocab = (int64_t) key_u(g, "vocab_size");
        return d;
    }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<MuseGlimmerModel>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "muse"}; }

    int max_slots() const override { return dense::kBatch / 2; }
    int pool_slots(const program::CommonOptions& o) const override {
        return o.kv_pool ? (dense::kBatch / 2) : 1;
    }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }

    model::TokenNames token_names() const override {
        model::TokenNames t;
        t.eos = {"<|end_of_text|>", "<|eot|>"};
        t.image_pad = "<|patch|>";
        return t;
    }

    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "muse";
        p.split = pretok_muse;
        p.ignore_merges = true;
        return p;
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<atem:function_calls>\n";
        f.call_close = "</atem:function_calls>";
        f.fn_open = "<atem:invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</atem:invoke>\n";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.calls_share_block = true;
        f.trigger = f.call_open;
        return f;
    }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = " to=self<|message|>";
        f.think_close = "<|eom|><|start|>assistant to=user<|message|>";
        f.reply_opens_think = true;
        return f;
    }

    const char* model_name(const core::Json&) const override { return "Muse-Glimmer-1.5-30B-NVFP4"; }
    const char* community_quant(const core::Json&) const override { return "NVFP4"; }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (a == "--kv") {
            o.kv = args.next("--kv");
            return true;
        }
        if (a == "--kv-resident") {
            const std::string raw = args.next("--kv-resident");
            if (raw == "auto") {
                o.kv_resident = 0;
                return true;
            }
            if (raw == "off" || raw == "none" || raw == "vram") {
                o.kv_resident = -1;
                return true;
            }
            char* end = nullptr;
            const long long v = std::strtoll(raw.c_str(), &end, 10);
            if (end == raw.c_str() || *end != '\0' || v < -1) {
                moengine::log::error("moengine", "muse_glimmer: --kv-resident must be 'auto', 'off', -1, or a nonnegative token count");
                code = 2;
                return true;
            }
            o.kv_resident = (int64_t) v;
            return true;
        }
        if (a == "--draft-log") {
            moengine::core::diagnostics().draft_log = args.next("--draft-log");
            return true;
        }
        if (a == "--spec") {
            char* end = nullptr;
            const char* raw = args.next("--spec");
            const long v = std::strtol(raw, &end, 10);
            if (end == raw || *end != '\0' || v < 0 || v > 32) {
                moengine::log::error("moengine", "muse_glimmer: --spec must be an integer in [0, 32]");
                code = 2;
                return true;
            }
            o.spec = (int) v;
            o.spec_given = true;
            return true;
        }
        return false;
    }
    int planned_spec(const program::CommonOptions& o) const override { return o.spec; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.eos_ids.empty()) {
            o.eos_ids.push_back(200001);
            o.eos_ids.push_back(200008);
        }
        if (o.kv.empty() || o.kv == "auto") o.kv = "bf16";
        if (!o.dflash2_dir.empty() && !o.spec_given) o.spec = 16;
        if (o.dflash2_dir.empty() && o.spec_given && o.spec >= 2) {
            moengine::log::error("moengine", "muse_glimmer: --spec needs --dflash2-dir DIR");
            return 2;
        }
        if (o.kv == "fp8") {
            moengine::log::error("moengine", "muse_glimmer: --kv-cache-dtype fp8 is not implemented (never silently aliased to int8); use bf16, fp16, int8, nvfp4, or hybrid");
            return 2;
        }
        if (o.kv == "k8v5") {
            moengine::log::error("moengine", "muse_glimmer: --kv-cache-dtype k8v5 requires 256-wide heads (Muse Glimmer uses head_dim=128); use bf16, fp16, int8, nvfp4, or hybrid");
            return 2;
        }
        if (o.kv != "hybrid" && o.kv != "bf16" && o.kv != "fp16" && o.kv != "f16" &&
            o.kv != "int8" && o.kv != "nvfp4") {
            moengine::log::error("moengine", "muse_glimmer: unsupported --kv-cache-dtype %s", o.kv.c_str());
            return 2;
        }
        if (o.kv == "hybrid") {
            o.lossy.push_back({"--kv-cache-dtype hybrid",
                               "checkpoint-trained hybrid KV (13 Global NVFP4 1x16 unit-scale / 39 Local SWA BF16) vs bf16 serving default"});
        } else if (o.kv == "int8" || o.kv == "nvfp4") {
            o.lossy.push_back({"--kv-cache-dtype " + o.kv,
                               "non-native PTQ --kv-cache-dtype " + o.kv + " quantizes all KV layers relative to bf16 serving default"});
        }
        if (!st::is_safetensors_checkpoint(o.model)) {
            std::string eff;
            if (const FormatPluginVTable* vt = probe_muse_plugin(o.model, &eff); vt != nullptr) {
                o.lossy.push_back({std::string("plugin:") + (vt->name ? vt->name : "format"), eff});
            }
        }
        if ((o.vision || o.vision_ssd) && accepts_source(o.model)) {
            MuseConfig cfg;
            std::string err;
            bool loaded = false;
            if (!o.vision_dir.empty()) {
                loaded = cfg.load(o.vision_dir, err);
            } else if (st::is_safetensors_checkpoint(o.model)) {
                loaded = cfg.load(o.model, err);
            } else if (const FormatPluginVTable* vt = probe_muse_plugin(o.model); vt != nullptr) {
                PluginRepoHandle repo = nullptr;
                char eb[256] = {};
                if (vt->open(o.model.c_str(), "", &repo, eb, sizeof(eb)) == 0 && repo != nullptr) {
                    std::string base_dir, berr;
                    if (plugins::read_plugin_metadata(vt, repo, "moengine.base_dir", base_dir, berr) &&
                        !base_dir.empty()) {
                        loaded = cfg.load(base_dir, err);
                    }
                    vt->close(repo);
                }
            }
            if (!loaded || !cfg.vision_present) {
                moengine::log::error("moengine",
                                   "muse_glimmer: --vision requires a checkpoint with a vision_config (%s)",
                                   err.empty() ? "vision_config missing" : err.c_str());
                return 2;
            }
            if (!o.image_pad_given && cfg.image_token_id >= 0) o.image_pad_id = cfg.image_token_id;
        }
        return std::nullopt;
    }

    bool accepts_source(const std::string& path) const override {
        if (st::is_safetensors_checkpoint(path)) {
            std::string type, err;
            if (!st::read_hf_model_type(path, type, err)) return false;
            return type.rfind("muse_glimmer", 0) == 0;
        }
        return probe_muse_plugin(path) != nullptr;
    }

    bool open_source(const std::string& path, const program::CommonOptions& o, model::ModelSource& out,
                     std::string& err) const override {
        std::string effect;
        const FormatPluginVTable* vt = probe_muse_plugin(path, &effect);
        if (!st::is_safetensors_checkpoint(path) || vt != nullptr) {
            if (vt == nullptr) {
                err = "muse_glimmer: path is neither a direct .safetensors checkpoint nor a supported format plugin source";
                return false;
            }
            PluginRepoHandle repo = nullptr;
            char eb[256] = {};
            if (vt->open(path.c_str(), "", &repo, eb, sizeof(eb)) != 0 || repo == nullptr) {
                err = eb[0] != '\0' ? std::string(eb) : "muse_glimmer: plugin open failed";
                return false;
            }
            std::string base_dir, cfg_json, merr;
            (void) plugins::read_plugin_metadata(vt, repo, "moengine.base_dir", base_dir, merr);
            const bool has_cfg_json = plugins::read_plugin_metadata(vt, repo, "moengine.config_json", cfg_json, merr) &&
                                      !cfg_json.empty();
            MuseConfig cfg;
            bool cfg_ok = false;
            if (has_cfg_json) {
                cfg_ok = load_config_json(cfg_json, cfg, err);
            } else if (!base_dir.empty()) {
                cfg_ok = cfg.load(base_dir, err);
            } else {
                err = "muse_glimmer: plugin source missing both moengine.config_json and moengine.base_dir";
            }
            if (!cfg_ok) {
                vt->close(repo);
                return false;
            }
            core::ModelFile::MemorySections sections;
            std::map<std::string, MetaValue> kv;
            kv["general.architecture"] = st::meta_string("muse_glimmer");
            kv["general.name"] = st::meta_string(fs::path(path).filename().string());
            kv["muse_glimmer.block_count"] = st::meta_i32(cfg.layers);
            kv["muse_glimmer.embedding_length"] = st::meta_i32(cfg.hidden);
            kv["muse_glimmer.feed_forward_length"] = st::meta_i32(cfg.intermediate);
            kv["muse_glimmer.attention.head_count"] = st::meta_i32(cfg.n_head);
            kv["muse_glimmer.attention.head_count_kv"] = st::meta_i32(cfg.n_kv);
            kv["muse_glimmer.attention.key_length"] = st::meta_i32(cfg.head_dim);
            kv["muse_glimmer.context_length"] = st::meta_i64(cfg.max_positions);
            kv["muse_glimmer.vocab_size"] = st::meta_i32(cfg.vocab);
            kv["muse_glimmer.rope.freq_base"] = st::meta_f64(cfg.rope_theta);
            kv["muse_glimmer.attention.sliding_window"] = st::meta_i32(cfg.sliding_window);
            if (!base_dir.empty()) {
                st::TokenizerSections tok;
                st::TokenizerSpec tspec;
                tspec.vocab_size = cfg.vocab;
                tspec.eos_hint = 200001;
                tspec.pre = "muse";
                tspec.pre_ignore_merges = "muse";
                tspec.byte_fallback = false;
                if (!tok.load(base_dir, tspec, err)) {
                    vt->close(repo);
                    err = "muse_glimmer: base_dir tokenizer: " + err;
                    return false;
                }
                tok.metadata(kv);
                sections["tokenizer/vocab.json"] = bytes_of(tok.vocab_json);
                sections["tokenizer/merges.txt"] = bytes_of(tok.merges_txt);
                sections["tokenizer/token_type.json"] = bytes_of(tok.token_type_json);
                sections["tokenizer/tokenizer.json"] = bytes_of(tok.tokenizer_config_json);
                if (!tok.chat_template.empty()) sections["tokenizer/chat_template.jinja"] = bytes_of(tok.chat_template);
            } else {
                std::string s_vocab, s_merges, s_ttype, s_tjson, s_chat, s_bos, s_eos;
                if (!plugins::read_plugin_metadata(vt, repo, "moengine.tokenizer.vocab_json", s_vocab, merr) ||
                    s_vocab.empty()) {
                    vt->close(repo);
                    err = "muse_glimmer: plugin source missing moengine.tokenizer.vocab_json (and no base_dir)";
                    return false;
                }
                (void) plugins::read_plugin_metadata(vt, repo, "moengine.tokenizer.merges_txt", s_merges, merr);
                (void) plugins::read_plugin_metadata(vt, repo, "moengine.tokenizer.token_type_json", s_ttype, merr);
                (void) plugins::read_plugin_metadata(vt, repo, "moengine.tokenizer.tokenizer_json", s_tjson, merr);
                (void) plugins::read_plugin_metadata(vt, repo, "moengine.tokenizer.chat_template", s_chat, merr);
                sections["tokenizer/vocab.json"] = bytes_of(s_vocab);
                sections["tokenizer/merges.txt"] = bytes_of(s_merges);
                if (!s_ttype.empty()) sections["tokenizer/token_type.json"] = bytes_of(s_ttype);
                if (!s_tjson.empty()) sections["tokenizer/tokenizer.json"] = bytes_of(s_tjson);
                if (!s_chat.empty()) sections["tokenizer/chat_template.jinja"] = bytes_of(s_chat);
                kv["tokenizer.ggml.model"] = st::meta_string("gpt2");
                kv["tokenizer.ggml.pre"] = st::meta_string("muse");
                auto parse_tok_id = [](const std::string& s, int32_t& out) -> bool {
                    char* end = nullptr;
                    const long long v = std::strtoll(s.c_str(), &end, 10);
                    if (end == s.c_str() || *end != '\0' || v < 0 || v > INT32_MAX) return false;
                    out = static_cast<int32_t>(v);
                    return true;
                };
                int32_t tok_id = 0;
                if (plugins::read_plugin_metadata(vt, repo, "tokenizer.ggml.bos_token_id", s_bos, merr) && !s_bos.empty() &&
                    parse_tok_id(s_bos, tok_id))
                    kv["tokenizer.ggml.bos_token_id"] = st::meta_i32(tok_id);
                if (plugins::read_plugin_metadata(vt, repo, "tokenizer.ggml.eos_token_id", s_eos, merr) && !s_eos.empty() &&
                    parse_tok_id(s_eos, tok_id))
                    kv["tokenizer.ggml.eos_token_id"] = st::meta_i32(tok_id);
                else
                    kv["tokenizer.ggml.eos_token_id"] = st::meta_i32(200001);
            }
            vt->close(repo);
            sections["gguf"] = std::make_shared<const std::vector<uint8_t>>(64, 0);
            std::vector<st::VirtualTensor> anchor = {{"_plugin_anchor", 0, {1}, 0, 4}};
            std::string name = fs::path(path).filename().string();
            if (name.empty()) name = "muse_glimmer";
            std::string meta_json = st::virtual_meta_json(name, kv, anchor);
            core::ModelFile file;
            if (!file.open_memory(path, std::move(sections), std::move(meta_json), err)) return false;
            out.file = std::make_shared<const core::ModelFile>(std::move(file));
            auto src = std::make_shared<MuseSource>();
            src->dir = base_dir;
            src->dflash2_dir = o.dflash2_dir;
            src->vision_dir = o.vision_dir;
            src->lora_path = o.lora_path;
            src->lora_scale = o.lora_scale;
            src->plugin_vtable = vt;
            src->plugin_path = path;
            src->base_dir = base_dir;
            src->effect_summary = effect;
            src->config_json = cfg_json;
            out.data = std::move(src);
            return true;
        }
        MuseConfig cfg;
        if (!cfg.load(path, err)) return false;
        // Only the audited ModelOpt NVFP4 upstream checkpoint is served by this direct loader.
        const bool has_quant = fs::is_regular_file(fs::path(path) / "hf_quant_config.json");
        if (!has_quant) {
            err = "muse_glimmer: this direct loader serves the audited ModelOpt NVFP4 checkpoint "
                  "(`meta-models/Muse-Glimmer-1.5-30B-NVFP4`); hf_quant_config.json is missing";
            return false;
        }
        st::TokenizerSections tok;
        st::TokenizerSpec tspec;
        tspec.vocab_size = cfg.vocab;
        tspec.eos_hint = 200001;
        tspec.pre = "muse";
        tspec.pre_ignore_merges = "muse";
        tspec.byte_fallback = false;
        if (!tok.load(path, tspec, err)) {
            err = "muse_glimmer: tokenizer: " + err;
            return false;
        }
        std::map<std::string, MetaValue> kv;
        kv["general.architecture"] = st::meta_string("muse_glimmer");
        kv["general.name"] = st::meta_string(fs::path(path).filename().string());
        kv["muse_glimmer.block_count"] = st::meta_i32(cfg.layers);
        kv["muse_glimmer.embedding_length"] = st::meta_i32(cfg.hidden);
        kv["muse_glimmer.feed_forward_length"] = st::meta_i32(cfg.intermediate);
        kv["muse_glimmer.attention.head_count"] = st::meta_i32(cfg.n_head);
        kv["muse_glimmer.attention.head_count_kv"] = st::meta_i32(cfg.n_kv);
        kv["muse_glimmer.attention.key_length"] = st::meta_i32(cfg.head_dim);
        kv["muse_glimmer.context_length"] = st::meta_i64(cfg.max_positions);
        kv["muse_glimmer.vocab_size"] = st::meta_i32(cfg.vocab);
        kv["muse_glimmer.rope.freq_base"] = st::meta_f64(cfg.rope_theta);
        kv["muse_glimmer.attention.sliding_window"] = st::meta_i32(cfg.sliding_window);
        tok.metadata(kv);
        // generation_config.json's sampling defaults (the server also reads the file directly).
        std::vector<uint8_t> graw;
        std::string gerr;
        if (core::read_range(core::FileRange((fs::path(path) / "generation_config.json").string()), graw, gerr)) {
            core::Json gen;
            std::string jerr;
            if (core::parse_json((const char*) graw.data(), graw.size(), gen, jerr) && gen.is_object()) {
                auto add_num = [&](const char* key, const char* meta_key, bool integer) {
                    const core::Json* v = gen.get(key);
                    if (v == nullptr || !v->is_number()) return;
                    if (integer) kv[meta_key] = st::meta_i32(v->i64());
                    else kv[meta_key] = st::meta_f64(v->num());
                };
                add_num("temperature", "general.sampling.temp", false);
                add_num("top_p", "general.sampling.top_p", false);
                add_num("top_k", "general.sampling.top_k", true);
                add_num("min_p", "general.sampling.min_p", false);
                add_num("repetition_penalty", "general.sampling.penalty_repeat", false);
            }
        }
        core::ModelFile::MemorySections sections;
        sections["tokenizer/vocab.json"] = bytes_of(tok.vocab_json);
        sections["tokenizer/merges.txt"] = bytes_of(tok.merges_txt);
        sections["tokenizer/token_type.json"] = bytes_of(tok.token_type_json);
        sections["tokenizer/tokenizer.json"] = bytes_of(tok.tokenizer_config_json);
        if (!tok.chat_template.empty()) sections["tokenizer/chat_template.jinja"] = bytes_of(tok.chat_template);
        sections["gguf"] = std::make_shared<const std::vector<uint8_t>>(64, 0);
        std::vector<st::VirtualTensor> anchor = {{"_direct_anchor", 0, {1}, 0, 4}};
        std::string name = fs::path(path).filename().string();
        if (name.empty()) name = "muse_glimmer";
        std::string meta_json = st::virtual_meta_json(name, kv, anchor);
        core::ModelFile file;
        if (!file.open_memory(path, std::move(sections), std::move(meta_json), err)) return false;
        out.file = std::make_shared<const core::ModelFile>(std::move(file));
        auto src = std::make_shared<MuseSource>();
        src->dir = path;
        src->dflash2_dir = o.dflash2_dir;
        src->vision_dir = o.vision_dir;
        src->lora_path = o.lora_path;
        src->lora_scale = o.lora_scale;
        out.data = std::move(src);
        return true;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace moengine::models::muse_glimmer
