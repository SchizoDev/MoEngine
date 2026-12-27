# Format plugins

MoEngine serves official Hugging Face `.safetensors` checkpoints directly in Core (`-DMOENGINE_PLUGINS=""`). Optional
plugins under `plugins/` isolate legacy container formats (`.basalt`, `.gguf`, `exl3`) and non-Core format backends
behind a fixed-layout C ABI with a strict one-way header wall.

## One-way isolation wall

- **Core never includes `plugins/`:** `src/` and `include/` never include plugin headers; Core interacts with plugins
  only through [format_plugin.hpp](../../include/moengine/plugins/format_plugin.hpp) and
  [registry.hpp](../../include/moengine/plugins/registry.hpp).
- **Plugins include only the public ABI:** files under `plugins/<name>/` may include only
  `"moengine/plugins/format_plugin.hpp"`, plugin-local headers, the C/C++ standard library, and CUDA headers — never
  internal `moengine/core`, `moengine/models`, `moengine/safetensors`, `moengine/kernels`, or `moengine/artifact`.
- **Automated enforcement:**
  - `bash tools/check_plugin_layering.sh` verifies both directions of the header wall.
  - `tools/check_core_symbols.sh` verifies Core-only archives (`-DMOENGINE_PLUGINS=""`) contain zero plugin symbols.

## Adding a compile-time drop-in plugin

Compile-time plugins require **zero Core C++ edits**. Create `plugins/<name>/` with two files:

1. **`plugins/<name>/CMakeLists.txt`** defining static library `moengine_plugin_<name>`:

```cmake
add_library(moengine_plugin_myfmt STATIC myfmt_plugin.cpp)
target_include_directories(moengine_plugin_myfmt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(moengine_plugin_myfmt PRIVATE warnings)
```

2. **`plugins/<name>/<name>_plugin.cpp`** exporting `moengine_format_plugin_<name>`:

```cpp
#include "moengine/plugins/format_plugin.hpp"

namespace {
int myfmt_probe(const char* path) { /* return non-zero when path matches */ return 0; }
int myfmt_open(const char* path, const char* swizzle_dir, PluginRepoHandle* out_repo,
               char* err, size_t err_len) { /* allocate opaque repo */ return 1; }
void myfmt_close(PluginRepoHandle repo) { (void) repo; }
size_t myfmt_workspace_bytes(PluginRepoHandle repo, int32_t max_tokens) { (void) repo; (void) max_tokens; return 0; }
int myfmt_warmup(PluginRepoHandle repo, cudaStream_t stream) { (void) repo; (void) stream; return 0; }
uint64_t myfmt_state_epoch(PluginRepoHandle repo) { (void) repo; return 1; }
int myfmt_describe_tensor(PluginRepoHandle repo, const char* name, WeightSlabDesc* out) { return 1; }
int myfmt_read_tensor(PluginRepoHandle repo, const char* name, void* dst, size_t bytes,
                      char* err, size_t err_len) { return 1; }

const FormatPluginVTable kVTable = {
    .name = "myfmt",
    .abi_version = MOENGINE_FORMAT_PLUGIN_ABI_VERSION,
    .probe = myfmt_probe,
    .open = myfmt_open,
    .close = myfmt_close,
    .workspace_bytes = myfmt_workspace_bytes,
    .warmup = myfmt_warmup,
    .state_epoch = myfmt_state_epoch,
    .describe_tensor = myfmt_describe_tensor,
    .describe_expert = nullptr,
    .read_tensor = myfmt_read_tensor,
    .read_expert = nullptr,
    .linear_group = nullptr,
    .moe_gpu = nullptr,
    .cpu_act_stride = nullptr,
    .cpu_quant_act = nullptr,
    .moe_cpu = nullptr,
    .describe_container = nullptr,
    .bind_tensor = nullptr,
    .read_metadata = nullptr,
};
}  // namespace

extern "C" const FormatPluginVTable* moengine_format_plugin_myfmt(void) {
    return &kVTable;
}
```

Then configure and build with `-DMOENGINE_PLUGINS=myfmt` (or a semicolon-separated list such as
`-DMOENGINE_PLUGINS="basalt;gguf;myfmt"`). [cmake/plugins.cmake](../../cmake/plugins.cmake) validates the plugin
identifier and directory, generates `builtin_plugins.inc`, and links `moengine_plugin_<name>` into `moengine_plugins`.

## ABI roles and CUDA-graph safety

Every `FormatPluginVTable` must set `abi_version = MOENGINE_FORMAT_PLUGIN_ABI_VERSION` (`2`) and populate the 8 mandatory
hooks (`probe`, `open`, `close`, `workspace_bytes`, `warmup`, `state_epoch`, `describe_tensor`, `read_tensor`).
`PluginRegistry::register_plugin` rejects ABI mismatches, duplicate names, and missing mandatory hooks.

- **Container role (`describe_container`):** reports named byte ranges (`PluginSectionInfo`) for packed containers such
  as `.basalt`. Wired into `ModelFile::open` via `src/plugins/model_file_plugin_bridge.cpp`.
- **Ingestion role (`EngineQuantFmt != ENGINE_FMT_OPAQUE`):** maps tensor slabs onto Core's native Blackwell fast path
  (`BF16`, `Q8_0`, `NVFP4`, `F8_E4M3`, `MXFP8`) with alignment and over-read guard bytes (`WeightSlabDesc`).
- **Dense-model slab binding & metadata (`bind_tensor`, `read_metadata`, ABI v2):** `bind_tensor` associates each opaque
  projection's fixed device pointer (`VmmSlab` VA) with its logical `(rows, cols)` shape on the host so `linear_group`
  runs with zero device-to-host reads during CUDA graph capture. `read_metadata` exposes architecture, config JSON,
  tokenizer sections, norm centering (`moengine.norms_centered`), and 3-tier transform summaries
  (`moengine.effect_summary`).
- **Opaque CPU MoE execution (`cpu_act_stride`, `cpu_quant_act`, `moe_cpu`):** wired into `core::ExpertTier` for
  opaque expert formats.
- **CUDA-graph safety hooks (`workspace_bytes`, `warmup`, `state_epoch`, `PdlFlags`):** plugins must never allocate
  inside capture; `warmup` prepares handles before `cudaStreamBeginCapture`, and `state_epoch` increments whenever an
  internal pointer changes so Core invalidates captured graphs.

## Runtime loading (`--plugin`)

Plugins can also be loaded dynamically at startup with explicit, opt-in paths — MoEngine never scans directories or
falls back to `LD_LIBRARY_PATH`:

- **CLI:** `moengine --plugin /abs/or/rel/libmyfmt.so ...` (repeatable). The path must contain `/` and point to an
  existing regular file; `platform::DynLib::open_path` opens it with `RTLD_NOW | RTLD_LOCAL` and fails fast (exit code
  `2`) on missing symbols or ABI mismatch.
- **Server config (`moengine_config.json`):** set `"plugins": ["./libmyfmt.so"]` inside the `engine` block (resolved
  relative to the config file).
- **Exported C entry points:** a runtime `.so` exports `moengine_format_plugin_entry` returning
  `const FormatPluginVTable*` and/or `moengine_transform_plugin_entry` returning `const TransformPluginVTable*`.

## GPU execution & opt-in lossy transforms

- **Tier-2 GPU dispatch (`linear_group`, `moe_gpu`):** `plugins::PluginGpuExecutor` (wired into `dense::Model` and
  `core::ExpertTier`) pre-allocates `workspace_bytes(repo, max_tokens)`, calls `warmup(repo, stream)` before CUDA graph
  capture, tracks `state_epoch(repo)` for graph invalidation, and passes `PdlFlags` through. Default Tier-1
  `.safetensors` serving never invokes it (`0%` overhead).
- **Shipped Blackwell (`sm_120`) dense format plugins** (enabled via `-DMOENGINE_PLUGINS="gguf;exl3"`):
  - **`plugins/gguf/` (`gguf`):** Direct `.gguf` K/IQ-quant serving (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`,
    `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `BF16`, `F16`, `F32`) with
    vectorized Blackwell decode GEMV and tiled BF16 Tensor Core prefill; Unsloth Dynamic 3.0/3.1 load-time GPU
    derivation from BF16 `.safetensors` via `.gguf_recipe` + `imatrix` (Option A) or `.gguf_hdrs` sidecar (Option B)
    with zero SSD writes during serving; and the offline `bin/moengine-gguf-pack` exporter CLI (`extract-recipe`,
    `extract-headers`, `export`, plus Mode 1 merge-before-quant LoRA).
  - **`plugins/exl3/` (`exl3`):** Direct ExLlamaV3 `.safetensors` directory serving (`*.trellis`, `*.suh`, `*.svh`,
    `*.mul1` / `*.mcg`) across all integer bitrates (`1..8` bpw), half-integer bitrates (`1.5`, `2.5`, `3.5` bpw), and
    all three codebooks (`3inst`, `mcg`, and Blackwell `__dp4a` `mul1`), with 1-warp Sylvester `H_128` pre/post scales,
    2-stage ping-pong `K_STEP=2` width-invariant decode GEMV, and tiled FP16 Tensor Core prefill.
- **Opt-in lossy transforms ([transform_plugin.hpp](../../include/moengine/plugins/transform_plugin.hpp)):**
  `TransformPluginVTable` (`MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION = 1`) isolates opt-in accuracy-trading KV cache
  quantization (`TRANSFORM_KIND_KV_CACHE`, selected via `--kv-cache-dtype <name>`) and logit transforms
  (`TRANSFORM_KIND_LOGITS`). Active KV transform plugins automatically record their `effect_summary` in `o.lossy`.

## Verification

```sh
bash tools/check_plugin_layering.sh
cmake -B build -DBUILD_TESTING=ON -DMOENGINE_PLUGINS=myfmt
cmake --build build -j --target format_plugin_test runtime_plugin_test
ctest --test-dir build --output-on-failure -R "plugin"
```

Always also verify a Core-only build (`-DMOENGINE_PLUGINS=""`) passes `format_plugin_test`, `runtime_plugin_test`, and
`tools/check_core_symbols.sh`.
