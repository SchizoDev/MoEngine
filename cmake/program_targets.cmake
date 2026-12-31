# cmake/program_targets.cmake - tokenizer, grammar, moengine_server, serve_shared, vision sidecar, and moengine CLI.

# `moengine` (generate.cpp): the engine program that composes the components into a token.  The prompt arrives as
# ids, so a tokenizer is never on one side of a logit comparison.
# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).

add_library(serve_shared STATIC src/program/serve/commands.cpp
            src/program/serve/batch_round.cpp
            src/program/probe_rates.cpp
            src/program/serve/protocol.cpp
            src/program/serve/runtime.cpp
            src/program/serve/request.cpp
            src/program/serve/request_finish.cpp
            src/program/serve/request_image.cpp
            src/program/serve/request_parse.cpp
            src/program/serve/request_prefill.cpp
            src/program/serve/request_restore.cpp
            src/program/serve/prompt_handles.cpp
            src/program/serve/session_engine.cpp
            src/program/cli/tokens.cpp
            src/program/cli/help.cpp)
target_include_directories(serve_shared PUBLIC include PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(serve_shared PUBLIC tiers model engine_session grammar tokenizer spec trace_recorder moengine_slot_modifiers ${_gpu_runtime_target})

add_executable(moengine src/program/generate.cpp
                       src/program/generate/adapter.cpp
                       src/program/generate/configure.cpp
                       src/program/cli/arguments.cpp
                       src/program/cli/startup.cpp
                       src/program/cli/gpu.cpp)
moengine_ship_to_bin(moengine)
target_include_directories(moengine PRIVATE ${_gpu_include_directories} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(moengine PRIVATE artifact models serve_shared moengine_server engine_session ${_gpu_runtime_target})
# `moengine serve` runs the native C++ HTTP/SSE server; expert profiles live in data/profiles and WebUI assets in web/

# The standard benchmark: a host-only program that drives the engine over its stdin/stdout protocol.
# The commit stamp is refreshed on every build (not only at configure time), by a target that rewrites the header
# only when the commit changed.
set(_git_stamp ${CMAKE_BINARY_DIR}/stamp/moengine_git.h)
add_custom_target(git_stamp
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake
  BYPRODUCTS ${_git_stamp}
  COMMENT "Refreshing the commit stamp")
execute_process(COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake)
# the engine driven as a child process and the host-side configuration logic shared by serve_shared
add_library(engine_session STATIC src/program/engine_session.cpp src/program/load_summary.cpp src/program/auto_plan.cpp
            src/program/gpu_select.cpp src/program/image_loan.cpp)
target_include_directories(engine_session PUBLIC include)
find_package(Threads REQUIRED)

# Pure C++ HTTP/SSE serve frontend (host-only, zero CUDA dependencies, zero Python runtime).
find_package(CURL QUIET)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(WEBP QUIET libwebp)
endif()

add_library(moengine_server STATIC
            src/program/server/security.cpp
            src/program/server/config.cpp
            src/program/server/hub.cpp
            src/program/server/multimodal.cpp
            src/program/server/arbitrator.cpp
            src/program/server/jinja_engine.cpp
            src/program/server/dialect_templates.cpp
            src/program/server/stream_parser.cpp
            src/program/server/grammar_wire.cpp
            src/program/server/engine_client.cpp
            src/program/server/router.cpp
            src/program/server/http_transport.cpp
            src/program/server/routes_openai.cpp
            src/program/server/routes_control.cpp
            src/program/server/routes_dashboard.cpp
            src/program/server/cli.cpp)
target_include_directories(moengine_server PUBLIC include src/program/server)
target_include_directories(moengine_server SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/minja/include)
target_link_libraries(moengine_server PUBLIC moengine_json platform moengine_safetensors tokenizer warnings Threads::Threads)
if(CURL_FOUND)
  target_compile_definitions(moengine_server PRIVATE MOENGINE_HAS_CURL=1)
  target_link_libraries(moengine_server PRIVATE CURL::libcurl)
endif()
if(WEBP_FOUND)
  target_compile_definitions(moengine_server PRIVATE MOENGINE_HAS_WEBP=1)
  target_include_directories(moengine_server SYSTEM PRIVATE ${WEBP_INCLUDE_DIRS})
  target_link_libraries(moengine_server PRIVATE ${WEBP_LIBRARIES})
endif()
target_link_libraries(engine_session PUBLIC platform kernels_cpu_native Threads::Threads)   # the pool's sizing rule (auto_pool_workers)
# the GBNF grammar engine and the JSON-schema and tool-call grammar builders (CPU only, no engine dependency)
add_library(grammar STATIC src/program/grammar/grammar.cpp src/program/grammar/schema.cpp src/program/grammar/json_schema.cpp
            src/program/grammar/schema_convert.cpp src/program/grammar/guard.cpp)
target_include_directories(grammar PUBLIC include)
target_link_libraries(grammar PUBLIC moengine_json PRIVATE warnings)

# the C++ byte-level BPE tokenizer the engine runs on request text (CPU only)
add_library(tokenizer STATIC src/program/tokenizer/bpe.cpp
            src/program/tokenizer/unicode_flags.cpp src/program/tokenizer/pretok_qwen35.cpp
            src/program/tokenizer/pretok_glm4.cpp src/program/tokenizer/pretok_cased.cpp)
target_include_directories(tokenizer PUBLIC include PRIVATE src/program/tokenizer)
target_link_libraries(tokenizer PUBLIC moengine_json PRIVATE warnings)
# the image encoder sidecar, bin/moengine-vision (its own project, built with this one)
add_subdirectory(tools/vision)
target_link_libraries(serve_shared PUBLIC vision_core)
add_dependencies(serve_shared git_stamp)   # the engine's INFO commit=
target_include_directories(serve_shared PRIVATE ${CMAKE_BINARY_DIR}/stamp)
