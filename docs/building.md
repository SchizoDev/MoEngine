# Building and testing

The build commands are in the [README](../README.md). Platform notes: [platforms](platforms.md).

## Repository layout

- `src/`, `include/`: the MoEngine engine (`moengine`) and the vision sidecar (`moengine-vision`).
- `src/program/server/`: the native C++20 OpenAI HTTP/SSE server, configuration, router, dialects, and WebUI routes.
- `src/program/serve/`: the engine's stdin/stdout generation protocol and continuous-batching runtime.
- `tools/`: quality-suite, tokenizer, parity, and benchmark utilities.
- `tests/`: parity and unit tests. `data/`: expert profiles and benchmark fixtures.

The build fetches nothing. Model downloads happen automatically when you serve a hub reference; local checkpoints need
no network. MoEngine is licensed under MITNC-1.0. The ggml and llama.cpp components MoEngine uses are in
`src/` and `include/moengine/ggml/`, under the MIT license in `THIRD_PARTY_LICENSES`.

`-DWERROR=ON` makes project warnings errors. `-DMOENGINE_IO_URING=OFF` disables the Linux io_uring backend for
`DirectFile`; the default uses one ring per open file when liburing and its 64-bit SQE data are available, otherwise it
uses the blocking pread pool.

## Building only some models

`-DMOENGINE_MODELS=<ids>` is a semicolon-separated list of architecture IDs, or `all`. It defaults to `all`, so no
model-selection flag is needed for a normal build.

| Model family | ID | Status |
| --- | --- | --- |
| NemoChonk | `nemochonk` | Built-in `.safetensors` |
| Qwen4 Exp | `qwen4exp` | Built-in `.safetensors` |
| Muse Glimmer | `muse_glimmer` | Built-in `.safetensors` |
| Hy4.1-flash | `hy4flash` | Built-in `.safetensors` |
| Inkling 2 Mini | `inkling2` | Built-in `.safetensors` |

All five are built-in `.safetensors` model families; `-DMOENGINE_MODELS=all` selects every built-in model.

```sh
cmake -B build
cmake --build build -j
# Or select only one family:
cmake -B build -DMOENGINE_MODELS=nemochonk
```

Use a single family (for example `-DMOENGINE_MODELS=nemochonk`) for a smaller build.

An unknown ID or an explicitly empty value stops configuration and names the valid IDs. Omitting the option selects
`all`. The value is cached in the build folder; pass it again to change it.

## Optional format plugins (`-DMOENGINE_PLUGINS`)

Core builds default to `-DMOENGINE_PLUGINS=""` (zero legacy container symbols in Core archives, verified by
`tools/check_core_symbols.sh`). To include optional quarantined format plugins under `plugins/`, pass a semicolon-separated
list:

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DMOENGINE_PLUGINS="gguf;exl3"
cmake --build build -j --target moengine moengine-gguf-pack
```

- `gguf`: Direct `.gguf` serving, Unsloth Dynamic 3.0/3.1 load-time derivation (`.gguf_recipe` / `.gguf_hdrs`), and the
  offline `bin/moengine-gguf-pack` CLI.
- `exl3`: Direct ExLlamaV3 `.safetensors` trellis + `H_128` serving on Blackwell (`sm_120`).
- `basalt`: Legacy `.basalt` container reader.

See [model formats](model-file.md) and [plugin architecture](architecture/plugins.md) for usage and ABI isolation rules.

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run:

```sh
cmake -B build -DBUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

- Kernel parity tests need a GPU. Targets include `native_expert_parity`, `nemochonk_expert_parity_test`, `kv_pool_test`,
  `dense_lora_test`, and (when plugins are enabled) `plugin_gguf_gpu_test`, `plugin_gguf_derive_test`, and
  `plugin_exl3_gpu_test`.
- Native server tests: build with `-DBUILD_TESTING=ON`, then run
  `ctest --test-dir build --output-on-failure -R "server|serve_validate"`. WebUI contract tests are
  `node tests/web/test_web_logs.cjs` and `node tests/web/test_webui_contract.mjs`. Python is used only by optional
  offline tools, not by the server or its tests.
- Tokenizer parity: register `tokenizer_parity` with `-DMOENGINE_TOKENIZER_DIR=<a checkpoint's tokenizer directory>`.

The `data/bench` fixtures are used by the CTest parity programs and the serving test harness.
