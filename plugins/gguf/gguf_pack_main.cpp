// plugins/gguf/gguf_pack_main.cpp - Offline Unsloth Dynamic 3.0/3.1 recipe/header extractor and standalone GGUF exporter.
// Usage:
//   moengine-gguf-pack extract-recipe <src.gguf> --base-dir <hf_dir> [--imatrix <path>] -o <out.gguf_recipe.json>
//   moengine-gguf-pack extract-headers <src.gguf> --base-dir <hf_dir> -o <out.gguf_hdrs>
//   moengine-gguf-pack export <recipe.gguf_recipe.json | sidecar.gguf_hdrs> -o <out.gguf> [--template-gguf <src.gguf>]
#include "gguf_derive.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <cstring>
#include <string>

namespace {

void print_usage() {
    std::fprintf(stderr,
        "Usage:\n"
        "  moengine-gguf-pack extract-recipe <src.gguf> --base-dir <hf_dir> [--imatrix <path>] [--lora <path>] [--lora-scale <f>] -o <out.gguf_recipe.json>\n"
        "  moengine-gguf-pack extract-headers <src.gguf> --base-dir <hf_dir> -o <out.gguf_hdrs>\n"
        "  moengine-gguf-pack export <recipe_or_hdrs> -o <out.gguf> [--template-gguf <src.gguf>] [--lora <path>] [--lora-scale <f>]\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const std::string cmd = argv[1];
    std::string input_path;
    std::string base_dir;
    std::string imatrix_path;
    std::string out_path;
    std::string template_gguf;
    std::string lora_path;
    float lora_scale = 1.0f;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "-o" || a == "--output") && i + 1 < argc) {
            out_path = argv[++i];
        } else if (a == "--base-dir" && i + 1 < argc) {
            base_dir = argv[++i];
        } else if (a == "--imatrix" && i + 1 < argc) {
            imatrix_path = argv[++i];
        } else if (a == "--template-gguf" && i + 1 < argc) {
            template_gguf = argv[++i];
        } else if (a == "--lora" && i + 1 < argc) {
            lora_path = argv[++i];
        } else if (a == "--lora-scale" && i + 1 < argc) {
            try {
                lora_scale = std::stof(argv[++i]);
            } catch (const std::exception&) {
                std::fprintf(stderr, "moengine-gguf-pack: invalid --lora-scale '%s'\n", argv[i]);
                return 2;
            }
        } else if (!a.empty() && a[0] != '-' && input_path.empty()) {
            input_path = a;
        } else {
            std::fprintf(stderr, "moengine-gguf-pack: unknown argument '%s'\n", a.c_str());
            print_usage();
            return 2;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    bool ok = false;

    if (cmd == "extract-recipe") {
        if (input_path.empty() || base_dir.empty() || out_path.empty()) {
            print_usage();
            return 2;
        }
        ok = moengine_gguf_derive::extract_recipe_from_gguf(input_path, base_dir, imatrix_path, out_path, err,
                                                            lora_path, lora_scale);
    } else if (cmd == "extract-headers") {
        if (input_path.empty() || base_dir.empty() || out_path.empty()) {
            print_usage();
            return 2;
        }
        ok = moengine_gguf_derive::extract_headers_from_gguf(input_path, base_dir, out_path, err);
    } else if (cmd == "export") {
        if (input_path.empty() || out_path.empty()) {
            print_usage();
            return 2;
        }
        ok = moengine_gguf_derive::export_standalone_gguf(input_path, out_path, template_gguf, err,
                                                          lora_path, lora_scale);
    } else {
        std::fprintf(stderr, "moengine-gguf-pack: unknown command '%s'\n", cmd.c_str());
        print_usage();
        return 2;
    }

    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) {
        std::fprintf(stderr, "moengine-gguf-pack: error: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "moengine-gguf-pack: %s -> %s ok (%.2fs)\n", cmd.c_str(), out_path.c_str(), secs);
    return 0;
}
