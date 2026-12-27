// src/program/server/hub.hpp - Native URI/path resolver, .safetensors validator, and libcurl Hub downloader (Stage 7).
#pragma once

#include <string>

namespace moengine::program::serve_cpp {

enum class HubProvider {
    Local,
    HuggingFace,
    ModelScope,
};

const char* hub_provider_name(HubProvider p);

struct ModelReference {
    HubProvider provider = HubProvider::Local;
    std::string raw;
    std::string local_path;
    std::string repo_id;
    std::string revision;
};

/// Parses a model reference (`file://`, existing local path, `hf://`, `hugging_face://`, `modelscope://`, `ms://`,
/// `https://huggingface.co/...`, or bare `owner/repo`, with `@rev` or `?rev=...`). Existing local paths ALWAYS take
/// precedence over repo-id-shaped strings. Zero network I/O.
bool parse_model_reference(const std::string& ref, const std::string& default_hub,
                           const std::string& default_revision, ModelReference& out, std::string& err);

/// Validates that `dir` looks like a usable `.safetensors` checkpoint (`config.json` or `params.json` plus at least
/// one `.safetensors` file).
bool validate_safetensors_checkpoint(const std::string& dir, std::string& err);

/// Resolves a local or already-cached remote snapshot under `download_dir` without performing network downloads.
bool resolve_cached_model_path(const ModelReference& ref, const std::string& download_dir,
                               std::string& out_path, std::string& err);

/// Downloads a Hugging Face or ModelScope `.safetensors` checkpoint snapshot natively via `libcurl` into
/// `<download_dir>/<owner>/<repo>` with atomic `.part` writes, HTTP `Range` resume, and TLS verification.
/// Never called during `--validate-config`.
bool download_hub_model(const ModelReference& ref, const std::string& download_dir,
                        std::string& out_local_path, std::string& err);

}  // namespace moengine::program::serve_cpp
