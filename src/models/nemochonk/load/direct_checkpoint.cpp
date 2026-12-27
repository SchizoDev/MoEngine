#include "moengine/models/nemochonk/load/direct_checkpoint.hpp"

#include "moengine/spec/direct_dflash2.hpp"

#include <cstdio>
#include <filesystem>

namespace moengine::models::nemochonk::load {
namespace {

std::shared_ptr<const std::vector<uint8_t>> bytes_of(const std::string& s) {
    return std::make_shared<const std::vector<uint8_t>>(s.begin(), s.end());
}

}  // namespace

bool DirectCheckpoint::open(const std::string& dir, const DirectOptions& opts, std::string& err) {
    skip_mtp_experts_ = opts.skip_mtp_experts;
    if (!meta_.load(dir, err)) return false;
    if (std::string bad = meta_.validate(); !bad.empty()) {
        err = "nemochonk: params.json: " + bad;
        return false;
    }
    if (!index_.open(dir, err)) return false;
    spec::DirectDflash2 dflash2;
    if (!opts.dflash2_dir.empty()) {
        if (!spec::build_direct_dflash2_shared(opts.dflash2_dir, meta_.dim, meta_.vocab_size,
                                               static_cast<int64_t>(meta_.blocks.size()), dflash2, err,
                                               /*allow_last_target=*/true)) {
            return false;
        }
    }
    file_sections_.clear();
    dflash2_section_ = dflash2.section;
    if (!dflash2.section.empty()) file_sections_.emplace("dflash2", dflash2.section);

    safetensors::TokenizerSpec tspec;
    tspec.vocab_size = meta_.vocab_size;
    tspec.eos_hint = 2;
    tspec.pre = "nemochonk";
    tspec.pre_ignore_merges = "nemochonk";
    tspec.byte_fallback = false;
    std::string tok_err;
    bool have_tok = tok_.load(dir, tspec, tok_err);

    if (opts.expert_arena != nullptr && meta_.n_moe > 0) {
        if (!build_direct_experts(index_, meta_, opts.expert_arena, opts.expert_arena_bytes, opts.threads,
                                  experts_report_, err, opts.skip_mtp_experts)) {
            return false;
        }
        expert_arena_ = core::FileRange::of_memory(dir, opts.expert_arena, experts_report_.bytes);
    }

    std::map<std::string, MetaValue> kv;
    meta_.gguf_kv(kv);
    if (have_tok) {
        tok_.metadata(kv);
        sections_["tokenizer/vocab.json"] = bytes_of(tok_.vocab_json);
        sections_["tokenizer/merges.txt"] = bytes_of(tok_.merges_txt);
        sections_["tokenizer/token_type.json"] = bytes_of(tok_.token_type_json);
        sections_["tokenizer/tokenizer.json"] = bytes_of(tok_.tokenizer_config_json);
        if (!tok_.chat_template.empty()) {
            sections_["tokenizer/chat_template.jinja"] = bytes_of(tok_.chat_template);
        }
    }

    // Non-empty virtual gguf section + 1 anchor tensor so the model view binds its host buffer in memory (never mmap dir).
    sections_["gguf"] = std::make_shared<const std::vector<uint8_t>>(64, 0);
    std::vector<safetensors::VirtualTensor> anchor = {{"_direct_anchor", 0, {1}, 0, 4}};
    std::string name = std::filesystem::path(dir).filename().string();
    if (name.empty()) name = "nemochonk";
    std::string extra;
    if (!dflash2.meta_json.empty()) extra = "\"dflash2\":" + dflash2.meta_json;
    meta_json_ = safetensors::virtual_meta_json(name, kv, anchor, extra);

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "direct safetensors (%zu blocks: %d GDP, %d DSA, %d MoE, %d dense; %lld MXFP4 experts %.2f GiB in %.1fs)",
                  meta_.blocks.size(), meta_.n_gdp, meta_.n_dsa, meta_.n_moe, meta_.n_dense_ffn,
                  static_cast<long long>(experts_report_.experts),
                  static_cast<double>(experts_report_.bytes) / (1024.0 * 1024.0 * 1024.0), experts_report_.seconds);
    summary_ = buf;
    if (!dflash2.meta_json.empty()) {
        std::snprintf(buf, sizeof(buf), ", DFlash 2 drafter %lld layers (%llu tensors, %llu bytes, file-backed)",
                      static_cast<long long>(dflash2.layers), static_cast<unsigned long long>(dflash2.tensors),
                      static_cast<unsigned long long>(dflash2.bytes));
        summary_ += buf;
    }
    return true;
}

}  // namespace moengine::models::nemochonk::load
