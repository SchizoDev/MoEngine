// src/models/qwen4exp/load/direct_checkpoint.cpp - a checkpoint as the pack the engine runs.  See the header.
#include "moengine/models/qwen4exp/load/direct_checkpoint.hpp"

#include "moengine/log.hpp"
#include "moengine/models/qwen4exp/load/direct_vision.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>

namespace moengine::models::qwen4exp::load {
namespace {

namespace fs = std::filesystem;
namespace st = moengine::safetensors;

// The PLE module's own tensors (I64), which the config's constants are checked against.
bool read_i64(const SafetensorsSource& src, const std::string& name, std::vector<uint64_t>& out, std::string& err) {
    const TensorBinding* b = src.find(name);
    if (b == nullptr) return false;
    std::vector<uint8_t> raw((size_t) b->nbytes);
    if (!src.stream(*b, raw.data(), raw.size(), err)) return false;
    if (b->dtype != st::Dtype::I64) {
        err = name + " is not I64";
        return false;
    }
    out.resize(raw.size() / 8);
    for (size_t i = 0; i < out.size(); ++i) std::memcpy(&out[i], raw.data() + i * 8, 8);
    return true;
}

core::ModelFile::MemorySections::mapped_type owned(std::vector<uint8_t> bytes) {
    return std::make_shared<const std::vector<uint8_t>>(std::move(bytes));
}

/// The tokenizer a checkpoint is read as: Qwen4 hashes like Qwen3.5, but a checkpoint whose tokenizer merges by whole
/// entry is encoded by the other pre-tokenizer.
st::TokenizerSpec tokenizer_spec(const DirectMeta& meta) {
    st::TokenizerSpec spec;
    spec.vocab_size = meta.vocab;
    spec.eos_hint = meta.eos_token_id;
    spec.pre = "qwen35";
    spec.pre_ignore_merges = "qwen4";
    return spec;
}

}  // namespace

DirectCheckpoint::DirectCheckpoint() = default;
DirectCheckpoint::~DirectCheckpoint() = default;

bool DirectCheckpoint::open(const std::string& dir, const DirectOptions& opts, bool mmap_experts, std::string& err) {
    if (mmap_experts) {
        err = "--mmap-experts reads the experts' file through the OS cache, and a Hugging Face checkpoint has no expert "
              "file: the experts are packed into RAM from the shards. Drop --mmap-experts (the arena is the mode), or "
              "convert the checkpoint into a file-backed model pack and run with --mmap-experts on it";
        return false;
    }
    ple_cache_rows_ = opts.ple_cache_rows;
    if (!source_.open_and_bind(dir, err)) return false;
    if (!meta_.load(source_.index().checkpoint_dir.empty() ? dir : source_.index().checkpoint_dir, err)) return false;
    if (const std::string bad = meta_.validate(); !bad.empty()) { err = "config.json: " + bad; return false; }
    if (!tokenizer_.load(dir, tokenizer_spec(meta_), err)) {
        moengine::log::warn("moengine generate", "%s: the tokenizer is not readable (%s)", dir.c_str(), err.c_str());
        err.clear();
    }
    // a checkpoint that ships the model's own chat encoder writes its prompts in that protocol
    if (fs::is_regular_file(fs::path(dir) / "encoding_qwen4.py")) tokenizer_.chat_protocol = "qwen4";
    if (!adopt_ple_hash(err)) return false;
    if (!build_direct_dense(source_, meta_, dense_, err)) return false;
    if (!meta_.dense() && opts.read_experts) {
        if (!build_direct_experts(source_, meta_, opts.expert_arena, opts.expert_arena_bytes, opts.threads, experts_, err))
            return false;
    }
    DirectDflash2 dflash2;
    if (!opts.dflash2_dir.empty()) {
        if (!build_direct_dflash2(opts.dflash2_dir, meta_.hidden, meta_.vocab, meta_.layers, dflash2, err)) return false;
    }
    std::vector<uint8_t> mmproj;
    bool vision_found = false;
    if (!build_direct_vision(dir, source_, fs::path(dir).filename().string(), mmproj, vision_found, err)) return false;
    const size_t mmproj_bytes = mmproj.size();
    // ---- the pack's sections
    sections_.clear();
    file_sections_.clear();
    dflash2_section_ = dflash2.section;
    // With no GGUF-served weights the payload still needs one anchor tensor over non-empty memory so the virtual
    // GGUF view binds its host buffer instead of trying to map the checkpoint directory.
    if (dense_.gguf_tensors.empty()) {
        dense_.gguf.assign(64, 0);
        dense_.gguf_tensors.push_back(st::VirtualTensor{"_direct_anchor", 0, {1}, 0, 4});
    }
    sections_.emplace("dense", owned(std::move(dense_.pool)));
    sections_.emplace("dense.index", owned(std::vector<uint8_t>(dense_.index_text.begin(), dense_.index_text.end())));
    sections_.emplace("gguf", owned(std::move(dense_.gguf)));
    if (!meta_.dense()) {
        const std::string layout = direct_expert_layout_text(meta_, experts_.expert_type);
        sections_.emplace("experts.layout", owned(std::vector<uint8_t>(layout.begin(), layout.end())));
    }
    if (vision_found) sections_.emplace("vision/mmproj", owned(std::move(mmproj)));
    if (!dflash2.section.empty()) file_sections_.emplace("dflash2", dflash2.section);
    if (!tokenizer_.tokens.empty()) {
        auto text = [](const std::string& s) { return owned(std::vector<uint8_t>(s.begin(), s.end())); };
        sections_.emplace("tokenizer/vocab.json", text(tokenizer_.vocab_json));
        sections_.emplace("tokenizer/merges.txt", text(tokenizer_.merges_txt));
        sections_.emplace("tokenizer/token_type.json", text(tokenizer_.token_type_json));
        sections_.emplace("tokenizer/tokenizer.json", text(tokenizer_.tokenizer_config_json));
        if (!tokenizer_.chat_template.empty()) sections_.emplace("tokenizer/chat_template.jinja", text(tokenizer_.chat_template));
    }
    {
        std::map<std::string, MetaValue> kv;
        meta_.gguf_kv(kv);
        if (!tokenizer_.tokens.empty()) {
            std::map<std::string, MetaValue> tk;
            tokenizer_.metadata(tk);
            for (auto& [k, v] : tk) kv[k] = std::move(v);
        }
        std::string extra;
        if (!dflash2.meta_json.empty()) {
            extra += "\"dflash2\":" + dflash2.meta_json;
        }
        meta_json_ = st::virtual_meta_json(fs::path(source_.index().checkpoint_dir).filename().string(), kv,
                                           dense_.gguf_tensors, extra);
    }
    char buf[320];
    if (meta_.dense()) {
        std::snprintf(buf, sizeof buf,
                      "%s: %lld layers, dense (ff %lld), %s, dense pool %.2f GiB in %llu tensors, served payload "
                      "%.2f GiB, schema %s",
                      dir.c_str(), (long long) meta_.layers, (long long) meta_.dense_ff,
                      tokenizer_.summary().c_str(), (double) sections_["dense"]->size() / 1073741824.0,
                      (unsigned long long) dense_.dense_tensors, (double) sections_["gguf"]->size() / 1073741824.0,
                      source_.schema_name());
    } else {
        std::snprintf(buf, sizeof buf,
                      "%s: %lld layers, %lld experts (%lld used), %s, dense pool %.2f GiB in %llu tensors, served payload "
                      "%.2f GiB, schema %s",
                      dir.c_str(), (long long) meta_.layers, (long long) meta_.experts, (long long) meta_.used,
                      tokenizer_.summary().c_str(), (double) sections_["dense"]->size() / 1073741824.0,
                      (unsigned long long) dense_.dense_tensors, (double) sections_["gguf"]->size() / 1073741824.0,
                      source_.schema_name());
    }
    summary_ = buf;
    if (!meta_.dense() && opts.read_experts) {
        const char* how = experts_.expert_type == kExpertFp8B128Type
                              ? "block FP8 repacked natively (FP8_B128)"
                              : experts_.expert_type == kExpertBf16Type
                                    ? "BF16 copied natively (zero PTQ)"
                                    : "ModelOpt NVFP4 repacked";
        std::snprintf(buf, sizeof buf, "experts packed: %lld blobs, %.2f GiB, %s, %.1f s (%d threads)",
                      (long long) experts_.experts, (double) experts_.bytes / 1073741824.0, how,
                      experts_.seconds, opts.threads);
        summary_ += std::string(", ") + buf;
    }
    if (!dflash2.meta_json.empty()) {
        std::snprintf(buf, sizeof buf, "DFlash 2 drafter %lld layers (%llu tensors, %llu bytes, file-backed)",
                      (long long) dflash2.layers, (unsigned long long) dflash2.tensors,
                      (unsigned long long) dflash2.bytes);
        summary_ += std::string(", ") + buf;
    }
    if (vision_found) {
        std::snprintf(buf, sizeof buf, "vision projector %.2f MiB in memory", (double) mmproj_bytes / 1048576.0);
        summary_ += std::string(", ") + buf;
    }
    return true;
}

bool DirectCheckpoint::adopt_ple_hash(std::string& err) {
    if (meta_.ple_layers.empty()) return true;
    const std::string base = "model.language_model.layers." + std::to_string(meta_.ple_layers.front()) +
                             ".ple.ple_embedding.";
    PleHash h;
    std::string e;
    for (int field = 0; field < 3; ++field) {
        const char* name = field == 0 ? "layer_multipliers" : field == 1 ? "ngram_heads_vocab_sizes" : "ngram_heads_offsets";
        std::vector<uint64_t> values;
        if (!read_i64(source_, base + name, values, e)) {
            // a checkpoint that does not carry them is hashed with the config's own constants
            moengine::log::warn("moengine generate", "%s%s is not in the checkpoint (%s): hashing with the config's constants",
                              base.c_str(), name, e.empty() ? "no such tensor" : e.c_str());
            return true;
        }
        if (field == 0) h.multipliers = values;
        else if (field == 1) h.vocab_sizes = values;
        else h.offsets = values;
    }
    return meta_.adopt_ple_hash(0, h, err);
}

bool DirectCheckpoint::open_ple(const DirectPleOptions& opts, std::string& err) {
    auto p = std::make_unique<DirectPle>();
    if (!p->open(source_, meta_, opts, err)) return false;
    ple_ = std::move(p);
    return true;
}

bool DirectCheckpoint::open_ple(std::string& err) {
    DirectPleOptions o;
    o.cache_rows = ple_cache_rows_;
    return open_ple(o, err);
}

}  // namespace moengine::models::qwen4exp::load
