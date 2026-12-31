# cmake/tests.cmake - CPU and GPU unit, parity, and integration test targets (included when BUILD_TESTING=ON).

if(BUILD_TESTING)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test tests/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE artifact)
  moengine_cpu_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_include_directories(gguf_split_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(gguf_split_test PRIVATE artifact model)
  moengine_cpu_test(NAME gguf_split_test COMMAND gguf_split_test)
  # the adapter registry: lookup by architecture, geometry from metadata, the DeepSeek skeleton (synthetic)
  add_executable(adapter_registry_test tests/model/adapter_registry_test.cpp)
  target_include_directories(adapter_registry_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(adapter_registry_test PRIVATE model artifact)
  moengine_cpu_test(NAME adapter_registry_test COMMAND adapter_registry_test)
  # transactional multi-array KV grow-or-rollback helper (header-only, CPU)
  add_executable(kv_rollback_test tests/core/kv_rollback_test.cpp)
  target_include_directories(kv_rollback_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(kv_rollback_test PRIVATE warnings)
  moengine_cpu_test(NAME kv_rollback_test COMMAND kv_rollback_test)
  # several sessions' windows as one window of segments, and the composition graphs' eviction (header-only, CPU)
  add_executable(batch_window_test tests/model/batch_window_test.cpp)
  target_include_directories(batch_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(batch_window_test PRIVATE warnings)
  moengine_cpu_test(NAME batch_window_test COMMAND batch_window_test)
  # a composition's graph that finds no device memory: the batch goes on without it (GPU)
  add_executable(batch_graph_memory_test tests/model/batch_graph_memory_test.cu)
  target_include_directories(batch_graph_memory_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(batch_graph_memory_test PRIVATE core ${_gpu_runtime_target})
  moengine_gpu_test(NAME batch_graph_memory_test COMMAND batch_graph_memory_test)
  set_tests_properties(batch_graph_memory_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the real adapters, through the program's registration (needs the CUDA runtime, not a GPU's work)
  add_executable(adapter_builtin_test tests/model/adapter_builtin_test.cpp)
  target_link_libraries(adapter_builtin_test PRIVATE models grammar)
  moengine_gpu_test(NAME adapter_builtin_test COMMAND adapter_builtin_test)
  # the split of a layer's RAM experts between the cards (no GPU)
  add_executable(peer_take_test tests/prefill/peer_take_test.cpp)
  target_include_directories(peer_take_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  moengine_cpu_test(NAME peer_take_test COMMAND peer_take_test)
  # the two-pass QSA scorer's bound and cut-off rule (no GPU)
  add_executable(qsa_two_pass_test tests/models/qwen4exp/kernels/qsa_two_pass_test.cpp)
  target_include_directories(qsa_two_pass_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  moengine_cpu_test(NAME qsa_two_pass_test COMMAND qsa_two_pass_test)
  # shared code must not include a model; models must not include each other
  add_test(NAME model_layering COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_model_layering.sh)
  set_property(TEST model_layering APPEND PROPERTY LABELS cpu)
  # the logit_bias protocol key: what parses and what is refused (host only)
  add_executable(logit_bias_test tests/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  moengine_cpu_test(NAME logit_bias_test COMMAND logit_bias_test)
endif()
if(MOENGINE_MODEL_QWEN4EXP)
# the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
if(BUILD_TESTING)
  add_executable(qsa_prompt_attn_parity tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp)
  target_include_directories(qsa_prompt_attn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_prompt_attn_parity PRIVATE model_qwen4exp_kernels model_qwen4exp_prefill CUDA::cudart)
  moengine_gpu_test(NAME qsa_prompt_attn_parity COMMAND qsa_prompt_attn_parity 32768 2048 1)
  set_tests_properties(qsa_prompt_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# the top-k's active-block bound against
# the capacity rule, selected ids bitwise
if(BUILD_TESTING)
  add_executable(qsa_topk_active_parity tests/models/qwen4exp/kernels/qsa_topk_active_parity.cpp)
  target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_topk_active_parity PRIVATE model_qwen4exp_kernels CUDA::cudart)
  moengine_gpu_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
  set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
endif()
endif()
if(BUILD_TESTING)
  if(MOENGINE_MODEL_QWEN4EXP)
  add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
  target_link_libraries(file_expert_source_test PRIVATE model_qwen4exp_engine)
  moengine_cpu_test(NAME file_expert_source_test COMMAND file_expert_source_test)
  set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
  endif()

  add_executable(peer_reassign_test tests/core/peer_reassign_test.cpp)
  target_link_libraries(peer_reassign_test PRIVATE tiers)
  moengine_gpu_test(NAME peer_reassign_test COMMAND peer_reassign_test)
  set_tests_properties(peer_reassign_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

  add_executable(host_registration_test tests/core/host_registration_test.cpp)
  target_link_libraries(host_registration_test PRIVATE tiers)
  moengine_gpu_test(NAME host_registration_test COMMAND host_registration_test)
  set_tests_properties(host_registration_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
if(MOENGINE_MODEL_QWEN4EXP)
# the learned expert profile (--expert-profile-save): its order and file format (CPU only)
if(BUILD_TESTING)
  add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
  target_link_libraries(expert_profile_save_test PRIVATE model_qwen4exp_engine)
  moengine_cpu_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
  set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
endif()
endif()
if(BUILD_TESTING)
  if(MOENGINE_MODEL_QWEN4EXP)
  # the shape check over a synthetic weight table: the canonical shapes pass, one wrong dimension or form fails
  add_executable(layout_check_test tests/core/layout_check_test.cpp)
  target_link_libraries(layout_check_test PRIVATE model_qwen4exp_engine core)
  moengine_cpu_test(NAME layout_check_test COMMAND layout_check_test)
  # the expert layout text: real models' layouts and the refusals
  add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
  target_link_libraries(expert_layout_test PRIVATE model_qwen4exp_engine)
  moengine_cpu_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
  set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
  endif()
  # header-only core sizing/retention tests (CPU, no GPU, no file)
  add_executable(core_header_tests
    tests/core/core_header_suite_main.cpp
    tests/core/conversation_cache_test.cpp
    tests/core/resident_pack_room_test.cpp
    tests/core/ram_expert_guard_test.cpp)
  target_include_directories(core_header_tests PRIVATE include)
  moengine_cpu_test(NAME core_header_tests COMMAND core_header_tests)
  # conversation_memory.cpp asks the platform layer for the free RAM, so the probe comes along; it needs the system
  # allocator and the OS memory query, and nothing from the GPU runtime.
  add_executable(conversation_memory_test tests/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  target_link_libraries(conversation_memory_test PRIVATE platform)
  moengine_cpu_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(checkpoint_transfer_test tests/core/checkpoint_transfer_test.cpp)
  target_link_libraries(checkpoint_transfer_test PRIVATE core)
  moengine_gpu_test(NAME checkpoint_transfer_test COMMAND checkpoint_transfer_test)
  set_tests_properties(checkpoint_transfer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(region_copy_test tests/core/region_copy_test.cpp)
  target_link_libraries(region_copy_test PRIVATE core)
  moengine_gpu_test(NAME region_copy_test COMMAND region_copy_test)
  set_tests_properties(region_copy_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  if(MOENGINE_MODEL_QWEN4EXP)
  add_executable(conversation_validation_test tests/core/conversation_validation_test.cpp)
  target_link_libraries(conversation_validation_test PRIVATE model_qwen4exp_engine)
  moengine_cpu_test(NAME conversation_validation_test COMMAND conversation_validation_test)
  set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  # the disk tier: write, match, cut reads (queued and from the file, in a fresh store), corruption, identity, budget
  add_executable(conversation_store_test tests/core/conversation_store_test.cpp)
  target_link_libraries(conversation_store_test PRIVATE model_qwen4exp_engine)
  moengine_cpu_test(NAME conversation_store_test COMMAND conversation_store_test)
  set_tests_properties(conversation_store_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  # The transfer-failure paths are reached by GNU ld's --wrap, which symbolizes the runtime calls.
  add_executable(conversation_transfer_test tests/core/conversation_validation_test.cpp)
  target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
  target_link_options(conversation_transfer_test PRIVATE
    -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize
    -Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
  target_link_libraries(conversation_transfer_test PRIVATE model_qwen4exp_engine)
  moengine_cpu_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
  set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  add_executable(conversation_snapshot_test tests/core/conversation_snapshot_test.cpp)
  target_link_libraries(conversation_snapshot_test PRIVATE model_qwen4exp_engine)
  moengine_gpu_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
  set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the prompt-time layer split's state moves (a layer range into a prompt session, back, into a checkpoint)
  add_executable(prompt_split_state_test tests/core/prompt_split_state_test.cpp)
  target_link_libraries(prompt_split_state_test PRIVATE model_qwen4exp_engine)
  moengine_gpu_test(NAME prompt_split_state_test COMMAND prompt_split_state_test)
  set_tests_properties(prompt_split_state_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the model container reader: table, meta JSON, the GGUF view of the source tensors, the layout text, the hc8 table
  add_executable(model_file_test tests/core/model_file_test.cpp)
  target_link_libraries(model_file_test PRIVATE model_qwen4exp_engine artifact moengine_safetensors)
  moengine_cpu_test(NAME model_file_test COMMAND model_file_test)
  set_tests_properties(model_file_test PROPERTIES TIMEOUT 60)
  # a PLE key held unquantized in the dense index stays in the arena; a quantized key row loads as before
  add_executable(native_dense_ple_key_test tests/core/native_dense_ple_key_test.cpp)
  target_link_libraries(native_dense_ple_key_test PRIVATE model_qwen4exp_engine models artifact)
  moengine_gpu_test(NAME native_dense_ple_key_test COMMAND native_dense_ple_key_test)
  set_tests_properties(native_dense_ple_key_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # per-layer admission on a sized cache starts each layer in its own range
  add_executable(expert_cache_per_layer_test tests/core/expert_cache_per_layer_test.cpp)
  target_link_libraries(expert_cache_per_layer_test PRIVATE model_qwen4exp_engine)
  moengine_gpu_test(NAME expert_cache_per_layer_test COMMAND expert_cache_per_layer_test)
  set_tests_properties(expert_cache_per_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(expert_cache_segmented_test tests/core/expert_cache_segmented_test.cpp)
  target_link_libraries(expert_cache_segmented_test PRIVATE model_qwen4exp_engine)
  moengine_gpu_test(NAME expert_cache_segmented_test COMMAND expert_cache_segmented_test)
  set_tests_properties(expert_cache_segmented_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(file_expert_homes_test tests/core/file_expert_homes_test.cpp)
  target_link_libraries(file_expert_homes_test PRIVATE model_qwen4exp_engine)
  moengine_gpu_test(NAME file_expert_homes_test COMMAND file_expert_homes_test)
  set_tests_properties(file_expert_homes_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(file_expert_repin_test tests/core/file_expert_repin_test.cpp)
  target_link_libraries(file_expert_repin_test PRIVATE model_qwen4exp_engine)
  moengine_gpu_test(NAME file_expert_repin_test COMMAND file_expert_repin_test)
  set_tests_properties(file_expert_repin_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(kv_arena_test tests/core/kv_arena_test.cpp)
  target_link_libraries(kv_arena_test PRIVATE model_qwen4exp_engine)
  moengine_gpu_test(NAME kv_arena_test COMMAND kv_arena_test)
  set_tests_properties(kv_arena_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
endif()
if(BUILD_TESTING)
  string(REPLACE "." "\\." _version_regex "${PROJECT_VERSION}")
  moengine_cpu_test(NAME version_flag_test COMMAND moengine --version)
  set_tests_properties(version_flag_test PROPERTIES PASS_REGULAR_EXPRESSION "^v${_version_regex}\r?\n$")
  # the server asks the binary for its flags; the list is one flag a line, with its own name among them
  moengine_cpu_test(NAME list_flags_test COMMAND moengine --list-flags)
  set_tests_properties(list_flags_test PROPERTIES PASS_REGULAR_EXPRESSION "(^|\n)--list-flags\r?\n")
  moengine_cpu_test(NAME serve_validate_test COMMAND moengine serve --model /tmp/dummy --validate-config)
  set_tests_properties(serve_validate_test PROPERTIES PASS_REGULAR_EXPRESSION "serve config valid:")
endif()
if(BUILD_TESTING)
  add_executable(moengine_json_test tests/core/json_test.cpp)
  target_link_libraries(moengine_json_test PRIVATE moengine_json warnings)
  moengine_cpu_test(NAME moengine_json_test COMMAND moengine_json_test)

  # built from the tokenizer sources with the standard library range checks on, so an out-of-range index aborts the test
  add_executable(tokenizer_test tests/program/tokenizer_test.cpp src/program/tokenizer/bpe.cpp
                 src/program/tokenizer/pretok_qwen35.cpp src/program/tokenizer/pretok_glm4.cpp
                 src/program/tokenizer/unicode_flags.cpp)
  target_include_directories(tokenizer_test PRIVATE include src src/program/tokenizer)
  target_compile_definitions(tokenizer_test PRIVATE _GLIBCXX_ASSERTIONS)
  target_link_libraries(tokenizer_test PRIVATE moengine_json warnings)
  if(MOENGINE_BUILD_BENCH)
    add_executable(tokenizer_bench tests/program/tokenizer_bench.cpp)
    target_link_libraries(tokenizer_bench PRIVATE tokenizer warnings)
  endif()
  moengine_cpu_test(NAME tokenizer_test COMMAND tokenizer_test)
  set_tests_properties(tokenizer_test PROPERTIES TIMEOUT 60)
endif()
if(BUILD_TESTING)
  # the host half of the vision library needs no GPU: the decode guard is checked here
  add_executable(vision_preprocess_test tests/vision/preprocess_limit_test.cpp)
  target_link_libraries(vision_preprocess_test PRIVATE vision_core)
  moengine_cpu_test(NAME vision_preprocess_test COMMAND vision_preprocess_test)
  # the image grid and canvas against the reference processor's sizes and Pillow's pixels (host only)
  add_executable(vision_resize_test tests/vision/preprocess_test.cpp)
  target_link_libraries(vision_resize_test PRIVATE vision_core warnings)
  moengine_cpu_test(NAME vision_resize_test COMMAND vision_resize_test)
  # an in-memory projector GGUF built by mmproj_builder opens from FileRange::of_memory with exact KV/tensor parity
  add_executable(mmproj_memory_test tests/vision/mmproj_memory_test.cpp)
  target_link_libraries(mmproj_memory_test PRIVATE vision_core moengine_safetensors warnings)
  moengine_cpu_test(NAME mmproj_memory_test COMMAND mmproj_memory_test)
  # the CPU vision encoder GEMM (bf16 and fp32 weights): bit-exact 8-lane reference, edge shapes, and invariants
  add_executable(vision_gemm_cpu_test tests/vision/gemm_cpu_test.cpp)
  target_include_directories(vision_gemm_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/vision)
  target_link_libraries(vision_gemm_cpu_test PRIVATE vision_core warnings)
  moengine_cpu_test(NAME vision_gemm_cpu_test COMMAND vision_gemm_cpu_test)
  moengine_gpu_test(NAME cls_encoder_parity COMMAND cls_encoder_parity)
  moengine_gpu_test(NAME pool_encoder_parity COMMAND pool_encoder_parity)
  # FFmpeg found at run time, or the reason it is not (any machine: CI has no FFmpeg)
  add_executable(ffmpeg_load_test tests/vision/ffmpeg_load_test.cpp)
  target_link_libraries(ffmpeg_load_test PRIVATE vision_core warnings)
  moengine_cpu_test(NAME ffmpeg_load_test COMMAND ffmpeg_load_test)
  # video sampling, canvas, timestamps and patches against the reference processor; the committed clip is decoded
  # where this machine has FFmpeg
  add_executable(video_test tests/vision/video_test.cpp)
  target_link_libraries(video_test PRIVATE vision_core warnings)
  moengine_cpu_test(NAME video_test COMMAND video_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/video/synth.mp4)
  # a prompt's rotary positions with pictures and video groups against the reference's get_rope_index
  add_executable(mrope_positions_test tests/vision/mrope_positions_test.cpp)
  target_link_libraries(mrope_positions_test PRIVATE vision_core warnings)
  moengine_cpu_test(NAME mrope_positions_test COMMAND mrope_positions_test)
  # the hand-declared FFmpeg ABI against FFmpeg's own headers, where this machine has them (nothing is linked)
  find_path(MOENGINE_FFMPEG_HEADERS libavformat/avformat.h)
  if(MOENGINE_FFMPEG_HEADERS)
    add_executable(ffmpeg_abi_test tests/vision/ffmpeg_abi_test.cpp)
    target_include_directories(ffmpeg_abi_test PRIVATE include ${MOENGINE_FFMPEG_HEADERS})
    moengine_cpu_test(NAME ffmpeg_abi_test COMMAND ffmpeg_abi_test)
    set_tests_properties(ffmpeg_abi_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
if(BUILD_TESTING)
find_package(Python3 3.12 COMPONENTS Interpreter QUIET)

# closing the engine's stdin mid-request stops it (runs the real engine on a model pack:
# -DMOENGINE_STDIN_STOP_MODEL=<pack>, with python3)
if(MOENGINE_STDIN_STOP_MODEL AND Python3_Interpreter_FOUND)
  moengine_gpu_test(NAME stdin_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/stdin_stop_test.py
                          $<TARGET_FILE:moengine> ${MOENGINE_STDIN_STOP_MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/data/bench/conv.ids
                          ${MOENGINE_STDIN_STOP_ARGS})
  set_tests_properties(stdin_stop_test PROPERTIES TIMEOUT 600)
endif()

# the engine enforces a request grammar on what it samples (runs the real engine on a model pack:
# -DMOENGINE_GRAMMAR_MODEL=<pack>, with python3)
if(MOENGINE_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  moengine_gpu_test(NAME grammar_engine_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_engine_test.py
                          $<TARGET_FILE:moengine> ${MOENGINE_GRAMMAR_MODEL} ${MOENGINE_GRAMMAR_ARGS})
  set_tests_properties(grammar_engine_test PROPERTIES TIMEOUT 900)
endif()

# grammar requests under --batch: each slot held to its own grammar (starts the server on a model pack, same
# -DMOENGINE_GRAMMAR_MODEL, with python3; -DMOENGINE_GRAMMAR_BATCH_ARGS=<server args>)
if(MOENGINE_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  moengine_gpu_test(NAME grammar_batch_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_batch_test.py
                          $<TARGET_FILE:moengine> ${MOENGINE_GRAMMAR_MODEL} ${MOENGINE_GRAMMAR_BATCH_ARGS})
  set_tests_properties(grammar_batch_test PROPERTIES TIMEOUT 1500)
endif()

# speculative multi-slot batch identity (`--serve --batch 2..64 --spec 8` vs `--batch 1`, cold + warm replay;
# configure with -DMOENGINE_BATCH_IDENTITY_MODEL=/path/to/model and optional -DMOENGINE_BATCH_IDENTITY_ARGS=...)
if(MOENGINE_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  moengine_gpu_test(NAME batch_spec_identity_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_spec_identity_test.py
                          $<TARGET_FILE:moengine> ${MOENGINE_BATCH_IDENTITY_MODEL} ${MOENGINE_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_spec_identity_test PROPERTIES TIMEOUT 1500)
endif()

# where batch invariance ends for a model with experts in RAM: a short request alone, then beside a conversation whose cache
# grow evicts card copies (configure with -DMOENGINE_COPY_EVICTION_MODEL=/path/to/inkling2 and optional
# -DMOENGINE_COPY_EVICTION_ARGS=...)
if(MOENGINE_COPY_EVICTION_MODEL AND Python3_Interpreter_FOUND)
  moengine_gpu_test(NAME copy_eviction_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/copy_eviction_test.py
                          $<TARGET_FILE:moengine> ${MOENGINE_COPY_EVICTION_MODEL} -- ${MOENGINE_COPY_EVICTION_ARGS})
  set_tests_properties(copy_eviction_test PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)
endif()

# a batch slot stopped by its client holds what the client saw, so the conversation continues without a re-read (same model
# variable as above)
if(MOENGINE_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  moengine_gpu_test(NAME batch_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_stop_test.py
                          $<TARGET_FILE:moengine> ${MOENGINE_BATCH_IDENTITY_MODEL} ${MOENGINE_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_stop_test PROPERTIES TIMEOUT 600)
endif()

# a pass that continues a reply takes no turn checkpoint inside it (same model variable as above)
if(MOENGINE_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  moengine_gpu_test(NAME reply_checkpoint_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_checkpoint_test.py
                          $<TARGET_FILE:moengine> ${MOENGINE_BATCH_IDENTITY_MODEL} ${MOENGINE_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_checkpoint_test PROPERTIES TIMEOUT 600)
endif()

# a seeded reply continued in a new run (solo, batch slot, a pass after a thinking budget) draws what one run draws
if(MOENGINE_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  moengine_gpu_test(NAME reply_seed_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_seed_test.py
                          $<TARGET_FILE:moengine> ${MOENGINE_BATCH_IDENTITY_MODEL} ${MOENGINE_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_seed_test PROPERTIES TIMEOUT 600)
endif()

if(MOENGINE_BUILD_BENCH)
  add_executable(dense_window_bench tests/kernels/dense_window_bench.cpp)
  target_link_libraries(dense_window_bench PRIVATE kernels mmq ${_gpu_runtime_target})
endif()
add_executable(dense_ops_parity tests/kernels/dense_ops_parity.cpp)
target_link_libraries(dense_ops_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME dense_ops_parity COMMAND dense_ops_parity)
set_tests_properties(dense_ops_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(nvfp4_planes_test tests/kernels/nvfp4_planes_test.cpp)
target_link_libraries(nvfp4_planes_test PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME nvfp4_planes_test COMMAND nvfp4_planes_test)
set_tests_properties(nvfp4_planes_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(gdn_seg_split_parity tests/kernels/gdn_seg_split_parity.cpp)
target_link_libraries(gdn_seg_split_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME gdn_seg_split_parity COMMAND gdn_seg_split_parity)
set_tests_properties(gdn_seg_split_parity PROPERTIES SKIP_RETURN_CODE 77)
add_executable(moe_ffn_parity tests/kernels/moe_ffn_parity.cpp)
target_link_libraries(moe_ffn_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME moe_ffn_parity COMMAND moe_ffn_parity)
add_executable(q8_wide_window_test tests/kernels/q8_wide_window_test.cpp)
target_link_libraries(q8_wide_window_test PRIVATE window_gemm kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME q8_wide_window_test COMMAND q8_wide_window_test)
add_executable(window_gemm_parity tests/kernels/window_gemm_parity.cpp)
target_link_libraries(window_gemm_parity PRIVATE window_gemm kernels core ${_gpu_runtime_target})
moengine_gpu_test(NAME window_gemm_parity COMMAND window_gemm_parity)
set_tests_properties(window_gemm_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
# a second card planned as the main card gives its window products bit for bit (two GPUs; skipped without)
add_executable(window_gemm_two_gpu tests/kernels/window_gemm_two_gpu.cpp)
target_link_libraries(window_gemm_two_gpu PRIVATE window_gemm kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME window_gemm_two_gpu COMMAND window_gemm_two_gpu)
set_tests_properties(window_gemm_two_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the FP8 and FP4 codes as bf16x2 (narrow_bf16.cuh): the direct cvt (CUDA 13.2+) and the f16 route, every input
add_executable(narrow_bf16_parity tests/kernels/narrow_bf16_parity.cu)
set_target_properties(narrow_bf16_parity PROPERTIES CUDA_ARCHITECTURES ${MOENGINE_CUDA_ARCH_A})
target_include_directories(narrow_bf16_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(narrow_bf16_parity PRIVATE ${_gpu_runtime_target})
moengine_gpu_test(NAME narrow_bf16_parity COMMAND narrow_bf16_parity)
set_tests_properties(narrow_bf16_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(gqa_attn_parity tests/kernels/gqa_attn_parity.cpp)
target_link_libraries(gqa_attn_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME gqa_attn_parity COMMAND gqa_attn_parity)
set_tests_properties(gqa_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# a cache split in two places (K/V streaming): every attention kernel and the cache writes bitwise their one-buffer launches
add_executable(gqa_far_parity tests/kernels/gqa_far_parity.cpp)
target_link_libraries(gqa_far_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME gqa_far_parity COMMAND gqa_far_parity)
set_tests_properties(gqa_far_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the block drafters' window attention at the DSpark geometry (--bench times the full layer's call at 4K..160K cells)
add_executable(gqa_window_parity tests/kernels/gqa_window_parity.cpp)
target_link_libraries(gqa_window_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME gqa_window_parity COMMAND gqa_window_parity)
set_tests_properties(gqa_window_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(iq_parity tests/kernels/iq_parity.cpp)
target_include_directories(iq_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_parity PRIVATE kernels ${_gpu_runtime_target})
# iq_parity accepts an externally supplied fixture directory; the fixture generator is not shipped.

if(Python3_Interpreter_FOUND)
  if(MOENGINE_MODEL_QWEN4EXP)
  moengine_gpu_test(NAME generate_prompt_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/generate_prompt_test.py
                          --engine $<TARGET_FILE:moengine>
                          --model ${CMAKE_CURRENT_SOURCE_DIR}/models/Qwen4-35B-A3B-NVFP4)
  set_tests_properties(generate_prompt_test PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)
  endif()
  # protocol lines written from several threads each arrive whole on stdout
  add_executable(protocol_test tests/core/protocol_test.cpp)
  target_include_directories(protocol_test PRIVATE include)
  target_link_libraries(protocol_test PRIVATE warnings Threads::Threads)
  moengine_cpu_test(NAME protocol_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/protocol_test.py
                          $<TARGET_FILE:protocol_test>)
  set_tests_properties(protocol_test PROPERTIES TIMEOUT 60)

    # --gap-warnings: its value is consumed and checked while parsing, with no model and no GPU
    moengine_cpu_test(NAME gap_warnings_flag_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/gap_warnings_flag_test.py
                            $<TARGET_FILE:moengine>)
    set_tests_properties(gap_warnings_flag_test PROPERTIES TIMEOUT 60)
    # --trace-ring: the bare flag means 10 s, a bad value is refused while parsing, with no model and no GPU
    moengine_cpu_test(NAME trace_ring_flag_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/trace_ring_flag_test.py
                            $<TARGET_FILE:moengine>)
    set_tests_properties(trace_ring_flag_test PROPERTIES TIMEOUT 60)
    # --expert-cache-min-gib / --kv-vram-max-gib: GiB values, checked while parsing, with no model and no GPU
    moengine_cpu_test(NAME vram_budget_flag_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/vram_budget_flag_test.py
                            $<TARGET_FILE:moengine>)
    set_tests_properties(vram_budget_flag_test PROPERTIES TIMEOUT 60)
    # removed route, diagnostic, and direct-loader flags must remain unknown-argument errors
    moengine_cpu_test(NAME removed_flags_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/removed_flags_test.py
                            $<TARGET_FILE:moengine>)
    set_tests_properties(removed_flags_test PROPERTIES TIMEOUT 60)
endif()

# the C++ tokenizer's ids against tools/tokenizer.py over a corpus
# (-DMOENGINE_TOKENIZER_DIR=<a pack's extracted tokenizer/ directory>, with python3 and the regex package)
if(MOENGINE_TOKENIZER_DIR AND Python3_Interpreter_FOUND)
  moengine_cpu_test(NAME tokenizer_parity
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/tokenizer_parity.py
                          $<TARGET_FILE:tokenizer_test> ${MOENGINE_TOKENIZER_DIR} ${MOENGINE_TOKENIZER_BIG})
  set_tests_properties(tokenizer_parity PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
endif()
# the generator needs an interpreter WITH numpy: probe the configured one, a .venv, and the
# system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
set(_iq_python "")
set(_iq_candidates "")
if(IQ_FIXTURE_PYTHON)
  list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
else()
  if(Python3_Interpreter_FOUND)
    list(APPEND _iq_candidates ${Python3_EXECUTABLE})
  endif()
  list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                              /usr/bin/python3
                              python3)
endif()
foreach(_cand IN LISTS _iq_candidates)
  if(_cand STREQUAL "")
    continue()
  endif()
  execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
  if(_iq_probe EQUAL 0)
    set(_iq_python "${_cand}")
    break()
  endif()
endforeach()
if(NOT _iq_python STREQUAL "")
  # config v1 -> v2 migration tests
  moengine_cpu_test(NAME migration_tests COMMAND ${_iq_python} -m unittest discover -s tools/migrations -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
else()
  message(STATUS "moengine tests: no python3 with numpy was found (the configured interpreter and .venv "
                 "were probed) - migration tests are not registered")
endif()
# native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
# bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
add_executable(mmvq_multi_parity tests/kernels/mmvq_multi_parity.cpp)
target_include_directories(mmvq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
# the draft head screen (q80_screen) against native_mmvq's one-column logits and their argmax, and against a CPU reference
# (synthetic at the real width, GPU, no model; --bench adds the microbench)
add_executable(q80_screen_parity tests/kernels/q80_screen_parity.cpp)
target_include_directories(q80_screen_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q80_screen_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME q80_screen_parity COMMAND q80_screen_parity)
# the verbatim BF16 draft head screen (mx_screen_pack_bf16 / mx_screen_top1_bf16) against bf16_gemv_split's one-token
# logits and their argmax (synthetic at the real width, GPU, no model)
add_executable(mx_screen_bf16_parity tests/kernels/mx_screen_bf16_parity.cpp)
target_include_directories(mx_screen_bf16_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mx_screen_bf16_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME mx_screen_bf16_parity COMMAND mx_screen_bf16_parity)
if(MOENGINE_MODEL_QWEN4EXP)
# the decode GDN block against the per-stage verify kernels, bitwise (synthetic, GPU, no model; --bench)
add_executable(dec_gdn_parity tests/models/qwen4exp/kernels/dec_gdn_parity.cpp)
target_include_directories(dec_gdn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dec_gdn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME dec_gdn_parity COMMAND dec_gdn_parity)
set_tests_properties(dec_gdn_parity PROPERTIES SKIP_RETURN_CODE 77)
# a GDN layer split by key-head group across two cards against the whole layer and a CPU reference (synthetic, GPU,
# no model; --bench)
add_executable(gdn_head_split_parity tests/models/qwen4exp/kernels/gdn_head_split_parity.cpp)
target_include_directories(gdn_head_split_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(gdn_head_split_parity PRIVATE model_qwen4exp_kernels artifact ${_gpu_runtime_target})
moengine_gpu_test(NAME gdn_head_split_parity COMMAND gdn_head_split_parity)
set_tests_properties(gdn_head_split_parity PROPERTIES SKIP_RETURN_CODE 77)
# the peer table update by kernel and the counter zeroing against the span copy and memset they replace, bitwise
# (GPU, synthetic, no model; --bench times each behind a burst of expert copies on another stream)
add_executable(dm_table_put_parity tests/models/qwen4exp/kernels/dm_table_put_parity.cpp)
target_include_directories(dm_table_put_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dm_table_put_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME dm_table_put_parity COMMAND dm_table_put_parity)
set_tests_properties(dm_table_put_parity PROPERTIES SKIP_RETURN_CODE 77)
# the router that plans its rows itself against the router and resident_plan, bitwise (GPU, synthetic, no model)
add_executable(route_plan_parity tests/models/qwen4exp/kernels/route_plan_parity.cpp)
target_include_directories(route_plan_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_plan_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME route_plan_parity COMMAND route_plan_parity)
set_tests_properties(route_plan_parity PROPERTIES SKIP_RETURN_CODE 77)
# the overlapped windows kernels: the list copy of a stage snapshot against a CPU copy, and the flag raised behind a
# stream writes (GPU, synthetic, no model; --bench)
add_executable(pair_snapshot_parity tests/models/qwen4exp/kernels/pair_snapshot_parity.cpp)
target_include_directories(pair_snapshot_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(pair_snapshot_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME pair_snapshot_parity COMMAND pair_snapshot_parity)
set_tests_properties(pair_snapshot_parity PROPERTIES SKIP_RETURN_CODE 77)
# dense_tc (DEC_DTC) against native_mmvq: its columns' T contract bitwise, its error vs the dp4a kernels
add_executable(dense_tc_parity tests/models/qwen4exp/kernels/dense_tc_parity.cpp)
target_include_directories(dense_tc_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dense_tc_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME dense_tc_parity COMMAND dense_tc_parity)
set_tests_properties(dense_tc_parity PROPERTIES SKIP_RETURN_CODE 77)
# the DEC_COMMIT launches against the commit graph's per-layer calls, bitwise (synthetic, GPU; --bench)
add_executable(dec_commit_parity tests/models/qwen4exp/kernels/dec_commit_parity.cpp)
target_include_directories(dec_commit_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dec_commit_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME dec_commit_parity COMMAND dec_commit_parity)
moengine_gpu_test(NAME dec_commit_finisher COMMAND dec_commit_parity --finisher)
moengine_gpu_test(NAME dec_commit_lazy COMMAND dec_commit_parity --lazy)
endif()
# the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
# (GPU, synthetic, no model; --bench adds timings)
add_executable(iq_multi_parity tests/kernels/iq_multi_parity.cpp)
target_include_directories(iq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME iq_multi_parity COMMAND iq_multi_parity)
# MXFP4 gateless (Act::Relu2) grouped experts staged/cp.async vs the double reference and the other regimes
add_executable(native_grouped_mxfp4_parity tests/kernels/native_grouped_mxfp4_parity.cpp)
target_include_directories(native_grouped_mxfp4_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(native_grouped_mxfp4_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME native_grouped_mxfp4_parity COMMAND native_grouped_mxfp4_parity)
set_tests_properties(native_grouped_mxfp4_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
if(MOENGINE_MODEL_QWEN4EXP)
# the prompt path's chunked DeltaNet recurrence against the token-serial kernel before it and a double-precision
# CPU reference, output and state (GPU, synthetic, no model; --bench adds timings)
add_executable(gdn_chunk_parity tests/models/qwen4exp/prefill/gdn_chunk_parity.cu)
target_link_libraries(gdn_chunk_parity PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
target_include_directories(gdn_chunk_parity PRIVATE ${CMAKE_SOURCE_DIR}/include)
moengine_gpu_test(NAME gdn_chunk_parity COMMAND gdn_chunk_parity)
# native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the separate launches (GPU, synthetic,
# no model; --bench adds timings of a window's calls in a graph)
add_executable(native_grouped_parity tests/models/qwen4exp/kernels/native_grouped_parity.cpp)
target_include_directories(native_grouped_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(native_grouped_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME native_grouped_parity COMMAND native_grouped_parity)
# dec_moe_glue (plan built inside, gate/up pair kernel, SwiGLU, down) bitwise vs native_expert_grouped, every covered pair
moengine_gpu_test(NAME native_grouped_parity_glue COMMAND native_grouped_parity --glue)
set_tests_properties(native_grouped_parity_glue PROPERTIES TIMEOUT 300)
# a layer whose gate and up rows differ in type: the decode kernels per half bitwise vs the uniform ones, the persistent
# kernel vs grouped, the CPU tier vs its row kernels, all against a double reference
add_executable(mixed_gu_parity tests/models/qwen4exp/kernels/mixed_gu_parity.cpp)
target_include_directories(mixed_gu_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mixed_gu_parity PRIVATE model_qwen4exp_kernels kernels_cpu ${_gpu_runtime_target})
moengine_gpu_test(NAME mixed_gu_parity COMMAND mixed_gu_parity)
set_tests_properties(mixed_gu_parity PROPERTIES TIMEOUT 300)
add_executable(shared_expert_parity tests/models/qwen4exp/kernels/shared_expert_parity.cpp)
target_include_directories(shared_expert_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(shared_expert_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)

# the MoE half of a decode layer: the engine's launch sequence against the persistent experts kernel (GPU, synthetic)
if(MOENGINE_BUILD_BENCH)
  add_executable(pk_moe_bench tests/models/qwen4exp/kernels/pk_moe_bench.cpp)
  target_include_directories(pk_moe_bench PRIVATE ${_gpu_include_directories})
  target_link_libraries(pk_moe_bench PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
endif()

add_executable(hc_fused_parity tests/models/qwen4exp/kernels/hc_fused_parity.cpp)
target_include_directories(hc_fused_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc_fused_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME hc_fused_parity COMMAND hc_fused_parity 20 1 8 --check-only --stress 200)
add_executable(mid_chain_parity tests/models/qwen4exp/kernels/mid_chain_parity.cpp)
target_include_directories(mid_chain_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mid_chain_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME mid_chain_parity COMMAND mid_chain_parity 20)
set_tests_properties(mid_chain_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
# mid_chain with one SM held (mid_chain_parity --hold), built with a short wait bound: below it the launch waits for the
# release and is bitwise, past it the waits give up through the abort word instead of trapping
add_executable(mid_chain_hold tests/models/qwen4exp/kernels/mid_chain_parity.cpp src/models/qwen4exp/kernels/mid_chain.cu)
target_include_directories(mid_chain_hold PRIVATE ${_gpu_include_directories})
target_compile_definitions(mid_chain_hold PRIVATE MKB_NS=200000000ull)
target_link_libraries(mid_chain_hold PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME mid_chain_hold COMMAND mid_chain_hold 1 --hold 50)
moengine_gpu_test(NAME mid_chain_hold_abort COMMAND mid_chain_hold 1 --hold 600)
set_tests_properties(mid_chain_hold mid_chain_hold_abort PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
add_executable(qsa_mid_parity tests/models/qwen4exp/kernels/qsa_mid_parity.cpp)
target_include_directories(qsa_mid_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_mid_parity PRIVATE model_qwen4exp_kernels ggml_quants ${_gpu_runtime_target})
moengine_gpu_test(NAME qsa_mid_parity COMMAND qsa_mid_parity)
set_tests_properties(qsa_mid_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_executable(gr_parity tests/models/qwen4exp/kernels/gr_parity.cpp)
target_include_directories(gr_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(gr_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME gr_parity COMMAND gr_parity --selftest)

add_executable(gdn_parity tests/models/qwen4exp/kernels/gdn_parity.cpp)
target_include_directories(gdn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(gdn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME gdn_parity COMMAND gdn_parity --selftest)

add_executable(s2_gemv_q8_parity tests/models/qwen4exp/kernels/s2_gemv_q8_parity.cpp)
target_include_directories(s2_gemv_q8_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s2_gemv_q8_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)
endif()

add_executable(sampler_parity tests/kernels/sampler_parity.cpp)
target_include_directories(sampler_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(sampler_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME sampler_parity COMMAND sampler_parity --selftest)
moengine_gpu_test(NAME sampler_split_parity COMMAND sampler_parity --split)
moengine_gpu_test(NAME sampler_drawn_parity COMMAND sampler_parity --drawn)
# a pick's log probability and the row's likeliest tokens (row_logprobs) against a double CPU reference
add_executable(logprobs_parity tests/kernels/logprobs_parity.cpp)
target_include_directories(logprobs_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(logprobs_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME logprobs_parity COMMAND logprobs_parity)
if(MOENGINE_MODEL_QWEN4EXP)
# the decode QSA top-k and the greedy argmax on thread-block clusters vs the one-CTA kernels, bitwise,
# captured in a graph too (GPU, synthetic, no model; skips without cluster support); --bench: per-call times
add_executable(decode_cluster_parity tests/models/qwen4exp/kernels/decode_cluster_parity.cpp)
target_include_directories(decode_cluster_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(decode_cluster_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME decode_cluster_parity COMMAND decode_cluster_parity --selftest)
# the two-pass QSA block scores vs the 3xTF32 prompt scorer (the same ids, scored-again blocks bitwise) and vs a
# CPU reference (GPU, synthetic, no model); --bench: per-call times
add_executable(qsa_two_pass_parity tests/models/qwen4exp/kernels/qsa_two_pass_parity.cpp)
target_include_directories(qsa_two_pass_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_two_pass_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME qsa_two_pass_parity COMMAND qsa_two_pass_parity --selftest)

add_executable(rope_parity tests/models/qwen4exp/kernels/rope_parity.cpp)
target_include_directories(rope_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(rope_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME rope_parity COMMAND rope_parity --selftest)
endif()

add_executable(quantize_act_parity tests/kernels/quantize_act_parity.cpp)
target_include_directories(quantize_act_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(quantize_act_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

if(MOENGINE_MODEL_QWEN4EXP)
# the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
add_executable(route_window_parity tests/models/qwen4exp/kernels/route_window_parity.cpp)
target_include_directories(route_window_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_window_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME route_window_parity COMMAND route_window_parity)

add_executable(router_top10_parity tests/models/qwen4exp/kernels/router_top10_parity.cpp)
target_include_directories(router_top10_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(router_top10_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)

add_executable(s_gemv_parity tests/models/qwen4exp/kernels/s_gemv_parity.cpp)
target_include_directories(s_gemv_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s_gemv_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)
endif()

add_executable(elementwise_parity tests/kernels/elementwise_parity.cpp)
target_include_directories(elementwise_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(elementwise_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

# the device layernorm of a row, and the fused rms_norm_rows + q8_1, against the host loop and the two calls they
# replace (bitwise; a one-ULP layernorm difference is reported with its distance)
add_executable(row_norm_parity tests/kernels/row_norm_parity.cpp)
target_include_directories(row_norm_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(row_norm_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME row_norm_parity COMMAND row_norm_parity)

if(BUILD_TESTING)
  add_executable(doorbell_abort_test tests/kernels/doorbell_abort_test.cu)
  target_link_libraries(doorbell_abort_test PRIVATE kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME doorbell_abort_test COMMAND doorbell_abort_test)
  set_tests_properties(doorbell_abort_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()

# The red-control of the compute-sanitizer tail check: it plants a one-byte over-read past a 17-byte allocation, so a
# sanitizer run that cannot see the over-read is caught before a green parity run is believed.  The plain run reads
# inside the allocation and must stay clean.  tools/run_sanitizer.sh runs both under `--padding 65536`.
add_executable(red_control tests/kernels/red_control.cu)
target_include_directories(red_control PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernels)
# `warnings` carries the project's warning policy, which under -DWERROR=ON turns a CUDA warning into an error.
target_link_libraries(red_control PRIVATE warnings ${_gpu_runtime_target})
moengine_gpu_test(NAME red_control COMMAND red_control)
set_tests_properties(red_control PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

add_executable(bf16_gemv_parity tests/kernels/bf16_gemv_parity.cpp)
target_include_directories(bf16_gemv_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(bf16_gemv_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

if(MOENGINE_MODEL_QWEN4EXP)
add_executable(s_gemv_q8k_parity tests/models/qwen4exp/kernels/s_gemv_q8k_parity.cpp)
target_include_directories(s_gemv_q8k_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s_gemv_q8k_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

add_executable(qsa_parity tests/models/qwen4exp/kernels/qsa_parity.cpp)
target_include_directories(qsa_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME qsa_parity COMMAND qsa_parity --selftest)

# the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
# kernel's reach, with tied and with equal scores (synthetic, no model)
add_executable(qsa_scores_parity tests/models/qwen4exp/kernels/qsa_scores_parity.cpp)
target_include_directories(qsa_scores_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_scores_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME qsa_scores_parity COMMAND qsa_scores_parity 20)
endif()
add_executable(dequant_f16_parity tests/kernels/dequant_f16_parity.cpp)
target_include_directories(dequant_f16_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dequant_f16_parity PRIVATE kernels artifact ${_gpu_runtime_target})
if(MOENGINE_MODEL_QWEN4EXP)
add_executable(qsa_topk_parity tests/models/qwen4exp/kernels/qsa_topk_parity.cpp)
target_include_directories(qsa_topk_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_topk_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)

# ---- the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
# `ngram.cpp` is host-only but lives in `kernels` because `ple.cu` shares its geometry constants, and
# splitting them across two libraries would only add a layer.
#
# The dense section (extracted to a file), the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
# artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
# INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
# re-learning.
add_executable(ple_parity tests/models/qwen4exp/kernels/ple_parity.cpp)
target_include_directories(ple_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
set(PLE_FIXTURE_DIR "" CACHE PATH "Directory containing the ple_in.bin and ple_out.bin parity fixtures")
if(PLE_FIXTURE_DIR)
  moengine_gpu_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${PLE_FIXTURE_DIR}/ple_in.bin" --out "${PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
add_executable(kv_q8_parity tests/models/qwen4exp/kernels/kv_q8_parity.cpp)
target_include_directories(kv_q8_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_q8_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME kv_q8_parity COMMAND kv_q8_parity)

# Decode attention for a few queries vs qsa_decode_attn_batch + the gate, bitwise (GPU, synthetic, no model).
add_executable(qsa_dec_attn_parity tests/models/qwen4exp/kernels/qsa_dec_attn_parity.cpp)
target_include_directories(qsa_dec_attn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_dec_attn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME qsa_dec_attn_parity COMMAND qsa_dec_attn_parity 20)
add_executable(qsa_dec_fused_parity tests/models/qwen4exp/kernels/qsa_dec_fused_parity.cpp)
target_include_directories(qsa_dec_fused_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_dec_fused_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME qsa_dec_fused_parity COMMAND qsa_dec_fused_parity 20)
moengine_gpu_test(NAME qsa_dec_fused_q4_parity COMMAND qsa_dec_fused_parity 20 0 1)
moengine_gpu_test(NAME qsa_dec_fused_q4_split_parity COMMAND qsa_dec_fused_parity 20 1 1)
moengine_gpu_test(NAME qsa_dec_fused_fp4_parity COMMAND qsa_dec_fused_parity 20 0 1 1)
moengine_gpu_test(NAME qsa_dec_fused_fp4_split_parity COMMAND qsa_dec_fused_parity 20 1 1 1)
add_executable(qsa_seg_parity tests/models/qwen4exp/kernels/qsa_seg_parity.cpp)
target_include_directories(qsa_seg_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_seg_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME qsa_seg_parity COMMAND qsa_seg_parity 20)
add_executable(ple_win_parity tests/models/qwen4exp/kernels/ple_win_parity.cpp)
target_include_directories(ple_win_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_win_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME ple_win_parity COMMAND ple_win_parity 20)
add_executable(ple_key_rows_parity tests/models/qwen4exp/kernels/ple_key_rows_parity.cpp)
target_include_directories(ple_key_rows_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_key_rows_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME ple_key_rows_parity COMMAND ple_key_rows_parity 20)

# KV streaming: streamed vs resident attention, bitwise (GPU, synthetic, no model).
add_executable(kv_stream_parity tests/models/qwen4exp/kernels/kv_stream_parity.cpp)
target_include_directories(kv_stream_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_stream_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME kv_stream_parity COMMAND kv_stream_parity)

# the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
add_executable(kv_hybrid_parity tests/models/qwen4exp/kernels/kv_hybrid_parity.cpp)
target_include_directories(kv_hybrid_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_hybrid_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
# the dense stack's K8V5 cache: prepare writes, decode/prompt readers and the output un-rotation (GPU, synthetic).
add_executable(dense_kv_k8v5_parity tests/kernels/dense_kv_k8v5_parity.cpp)
target_include_directories(dense_kv_k8v5_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dense_kv_k8v5_parity PRIVATE kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME dense_kv_k8v5_parity COMMAND dense_kv_k8v5_parity)
# the K8V5 KV (rotated Q8_0 K + rotated Q5_1 V) vs host references (GPU, synthetic, no model).
add_executable(kv_k8v5_parity tests/models/qwen4exp/kernels/kv_k8v5_parity.cpp)
target_include_directories(kv_k8v5_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_k8v5_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME kv_k8v5_parity COMMAND kv_k8v5_parity)
# Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
add_executable(kv_q4_parity tests/models/qwen4exp/kernels/kv_q4_parity.cpp)
target_include_directories(kv_q4_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_q4_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME kv_q4_parity COMMAND kv_q4_parity)
# NVFP4 KV (E2M1 + E4M3/16) in the Q4_0 slots: the append, prompt batch, staging and gather against the CPU
# block reference (GPU, synthetic, no model).
add_executable(kv_nvfp4_parity tests/models/qwen4exp/kernels/kv_nvfp4_parity.cpp)
target_include_directories(kv_nvfp4_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_nvfp4_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME kv_nvfp4_parity COMMAND kv_nvfp4_parity)
# The fused decode attention on a q4_0 cache against int8: us per call and the GB/s over the bytes each reads.
if(MOENGINE_BUILD_BENCH)
  add_executable(q4_attn_bench tests/models/qwen4exp/kernels/q4_attn_bench.cpp)
  target_include_directories(q4_attn_bench PRIVATE ${_gpu_include_directories})
  target_link_libraries(q4_attn_bench PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME q4_attn_bench COMMAND q4_attn_bench)
endif()
add_executable(cvec_parity tests/models/qwen4exp/kernels/cvec_parity.cpp)
target_include_directories(cvec_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(cvec_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME cvec_parity COMMAND cvec_parity)

# Per-slot runtime modifiers: the fused residual steering kernel and the LoRA delta against the CPU reference
# (moengine/core/slot_modifiers.hpp), plus batch-width independence and a stable device table across windows.
add_executable(slot_modifiers_parity tests/models/qwen4exp/kernels/slot_modifiers_parity.cpp)
target_include_directories(slot_modifiers_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(slot_modifiers_parity PRIVATE model_qwen4exp_kernels moengine_slot_modifiers ${_gpu_runtime_target})
moengine_gpu_test(NAME slot_modifiers_parity COMMAND slot_modifiers_parity)

# The per-hit and grouped expert kernels vs the reference ones, bitwise (GPU, synthetic, no model).
# `--bench` adds timings on engine-like shapes.
add_executable(s2_expert_grouped_parity tests/models/qwen4exp/kernels/s2_expert_grouped_parity.cpp)
target_include_directories(s2_expert_grouped_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s2_expert_grouped_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
moengine_gpu_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)
endif()

# working-set lock of a host region (CPU only).
add_executable(platform_memory_test tests/platform/memory_test.cpp)
target_link_libraries(platform_memory_test PRIVATE core ${_gpu_runtime_target})
moengine_cpu_test(NAME platform_memory_test COMMAND platform_memory_test)

# A path carried as UTF-8 reaching the OS intact: the seam in both directions, and a long path. The program
# also runs itself as a child with a non-ASCII name as one argument, which is how a pack path typed by a user
# arrives.
add_executable(path_utf8_test tests/platform/path_utf8_test.cpp)
target_link_libraries(path_utf8_test PRIVATE platform)
moengine_cpu_test(NAME path_utf8_test COMMAND path_utf8_test)
set_tests_properties(path_utf8_test PROPERTIES TIMEOUT 60)

# platform::MappedFile, file_size and pread_all on a scratch file (CPU only).
add_executable(mapped_file_test tests/platform/mapped_file_test.cpp)
target_link_libraries(mapped_file_test PRIVATE platform)
moengine_cpu_test(NAME mapped_file_test COMMAND mapped_file_test)
set_tests_properties(mapped_file_test PROPERTIES TIMEOUT 60)
add_executable(mapped_file_large_test tests/platform/mapped_file_large_test.cpp)
target_link_libraries(mapped_file_large_test PRIVATE platform)
moengine_cpu_test(NAME mapped_file_large_test COMMAND mapped_file_large_test)
set_tests_properties(mapped_file_large_test PROPERTIES TIMEOUT 60)

# the platform seams below the engine: thread placement and topology, the compiler helpers, large host regions, the
# piped child, the system questions, the dynamic loader and the file writes and directory calls (CPU only, both platforms).
foreach(_t cpu_test compiler_test region_test process_pipe_test system_test file_write_test)
  add_executable(platform_${_t} tests/platform/${_t}.cpp)
  target_link_libraries(platform_${_t} PRIVATE platform Threads::Threads)
  target_include_directories(platform_${_t} PRIVATE include)
  moengine_cpu_test(NAME platform_${_t} COMMAND platform_${_t})
  set_tests_properties(platform_${_t} PROPERTIES TIMEOUT 120)
endforeach()

if(Python3_Interpreter_FOUND)
  moengine_cpu_test(NAME platform_exec_interrupt_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/platform/exec_interrupt_test.py
                          $<TARGET_FILE:platform_process_pipe_test>)
  set_tests_properties(platform_exec_interrupt_test PROPERTIES TIMEOUT 30)
endif()

# the engine's load lines condensed: lines, throttling, terminal mode (CPU only)
add_executable(load_summary_test tests/program/load_summary_test.cpp)
target_link_libraries(load_summary_test PRIVATE engine_session warnings)
moengine_cpu_test(NAME load_summary_test COMMAND load_summary_test)
set_tests_properties(load_summary_test PROPERTIES TIMEOUT 60)

# the engine as a child process: an error line in a healthy start does not fail it, an exit before READY does (CPU only)
add_executable(engine_session_test tests/program/engine_session_test.cpp)
target_link_libraries(engine_session_test PRIVATE engine_session warnings)
moengine_cpu_test(NAME engine_session_test COMMAND engine_session_test)
set_tests_properties(engine_session_test PROPERTIES TIMEOUT 60)

# the engine log helper: the line each level renders (CPU only)
add_executable(log_test tests/core/log_test.cpp)
target_include_directories(log_test PRIVATE include)
target_link_libraries(log_test PRIVATE warnings)
moengine_cpu_test(NAME log_test COMMAND log_test)
set_tests_properties(log_test PROPERTIES TIMEOUT 60)
# the expert tiers' admission and placement rules on synthetic id streams (no GPU)
add_executable(tier_policy_test tests/core/tier_policy_test.cpp)
target_include_directories(tier_policy_test PRIVATE include)
moengine_cpu_test(NAME tier_policy_test COMMAND tier_policy_test)
add_executable(file_reads_test tests/core/file_reads_test.cpp src/core/file_reads.cpp)
target_include_directories(file_reads_test PRIVATE include)
target_compile_definitions(file_reads_test PRIVATE MOENGINE_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(file_reads_test PRIVATE platform Threads::Threads)
moengine_cpu_test(NAME file_reads_test COMMAND file_reads_test)
# the shared expert tier on a synthetic pack: slots follow a routing stream with an admission threshold (needs a GPU)
add_executable(expert_tier_test tests/core/expert_tier_test.cpp)
target_include_directories(expert_tier_test PRIVATE include ${_gpu_include_directories})
target_compile_definitions(expert_tier_test PRIVATE MOENGINE_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(expert_tier_test PRIVATE expert_tier ${_gpu_runtime_target})
moengine_gpu_test(NAME expert_tier_test COMMAND expert_tier_test)
set_tests_properties(expert_tier_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(exact_slots_test tests/core/exact_slots_test.cpp)
target_include_directories(exact_slots_test PRIVATE include)
target_link_libraries(exact_slots_test PRIVATE warnings)
moengine_cpu_test(NAME exact_slots_test COMMAND exact_slots_test)
set_tests_properties(exact_slots_test PROPERTIES TIMEOUT 60)
# the per-lane SPSC trace rings: order, drop-newest, wrap, a producer thread against the draining main thread (CPU only)
add_executable(trace_ring_test tests/core/trace_ring_test.cpp)
target_include_directories(trace_ring_test PRIVATE include)
target_link_libraries(trace_ring_test PRIVATE warnings Threads::Threads)
moengine_cpu_test(NAME trace_ring_test COMMAND trace_ring_test)
set_tests_properties(trace_ring_test PROPERTIES TIMEOUT 120)
# the last-look hook of core/progress.hpp: once per process, a null hook does nothing, racing exits (CPU only)
add_executable(last_look_test tests/core/last_look_test.cpp)
target_include_directories(last_look_test PRIVATE include)
target_link_libraries(last_look_test PRIVATE warnings Threads::Threads)
moengine_cpu_test(NAME last_look_test COMMAND last_look_test)
set_tests_properties(last_look_test PROPERTIES TIMEOUT 60)
# the flight recorder: chrome_json's exact text and a Recorder end to end - dump, window, pruning (CPU only)
add_executable(trace_recorder_test tests/core/trace_recorder_test.cpp)
target_include_directories(trace_recorder_test PRIVATE include)
target_link_libraries(trace_recorder_test PRIVATE trace_recorder warnings Threads::Threads)
target_compile_definitions(trace_recorder_test PRIVATE MOENGINE_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
moengine_cpu_test(NAME trace_recorder_test COMMAND trace_recorder_test)
set_tests_properties(trace_recorder_test PROPERTIES TIMEOUT 120)
# the TRACE command's reply line: trace_reply.hpp's pure state machine (CPU only)
add_executable(trace_reply_test tests/program/trace_reply_test.cpp)
target_include_directories(trace_reply_test PRIVATE src/program/serve include)
target_link_libraries(trace_reply_test PRIVATE warnings)
moengine_cpu_test(NAME trace_reply_test COMMAND trace_reply_test)
set_tests_properties(trace_reply_test PROPERTIES TIMEOUT 60)

# the gpu setting: parsing, the card choice and the roles, over fake card tables (CPU only)
add_executable(gpu_select_test tests/program/gpu_select_test.cpp)
target_link_libraries(gpu_select_test PRIVATE engine_session warnings)
moengine_cpu_test(NAME gpu_select_test COMMAND gpu_select_test)
set_tests_properties(gpu_select_test PROPERTIES TIMEOUT 60)
add_executable(ppl_gate_test tests/program/ppl_gate_test.cpp)
target_link_libraries(ppl_gate_test PRIVATE engine_session warnings)
moengine_cpu_test(NAME ppl_gate_test COMMAND ppl_gate_test)
set_tests_properties(ppl_gate_test PROPERTIES TIMEOUT 60)

add_executable(safetensors_schema_test tests/safetensors/test_safetensors_schema.cpp)
target_include_directories(safetensors_schema_test PRIVATE include)
target_link_libraries(safetensors_schema_test PRIVATE moengine_safetensors warnings)
moengine_cpu_test(NAME safetensors_schema_test COMMAND safetensors_schema_test)
set_tests_properties(safetensors_schema_test PROPERTIES TIMEOUT 60)

# What a checkpoint directory says about itself: is it one, its config.json's model type, and its side shards
add_executable(safetensors_probe_test tests/safetensors/test_safetensors_probe.cpp)
target_include_directories(safetensors_probe_test PRIVATE include)
target_link_libraries(safetensors_probe_test PRIVATE moengine_safetensors warnings)
moengine_cpu_test(NAME safetensors_probe_test COMMAND safetensors_probe_test)
set_tests_properties(safetensors_probe_test PROPERTIES TIMEOUT 60)

# The block encoders a checkpoint loader packs with: Q8_0, NVFP4 (40), F8_E4M3 (44), NVFP4_PLANES (45), MXFP8 (46)
add_executable(safetensors_quant_pack_test tests/safetensors/test_safetensors_quant_pack.cpp)
target_include_directories(safetensors_quant_pack_test PRIVATE include)
target_link_libraries(safetensors_quant_pack_test PRIVATE moengine_safetensors warnings)
moengine_cpu_test(NAME safetensors_quant_pack_test COMMAND safetensors_quant_pack_test)
set_tests_properties(safetensors_quant_pack_test PROPERTIES TIMEOUT 180)

# The in-memory pack a checkpoint loader builds: the meta JSON, the tensor table and the tokenizer sections
add_executable(safetensors_virtual_pack_test tests/safetensors/test_safetensors_virtual_pack.cpp)
target_include_directories(safetensors_virtual_pack_test PRIVATE include)
target_link_libraries(safetensors_virtual_pack_test PRIVATE moengine_safetensors warnings)
moengine_cpu_test(NAME safetensors_virtual_pack_test COMMAND safetensors_virtual_pack_test)
set_tests_properties(safetensors_virtual_pack_test PROPERTIES TIMEOUT 60)

# Opt-in read-only swizzle cache: deterministic key, publish/lookup round-trip, invalidation, disabled no-op (CPU only)
add_executable(swizzle_cache_test tests/safetensors/swizzle_cache_test.cpp)
target_include_directories(swizzle_cache_test PRIVATE include)
target_link_libraries(swizzle_cache_test PRIVATE moengine_safetensors platform warnings)
moengine_cpu_test(NAME swizzle_cache_test COMMAND swizzle_cache_test)
set_tests_properties(swizzle_cache_test PROPERTIES TIMEOUT 60)

# Format plugin ABI, registry validation/probe and WeightSlabDesc layout helpers (CPU only)
add_executable(format_plugin_test tests/plugins/format_plugin_test.cpp)
target_include_directories(format_plugin_test PRIVATE include)
target_link_libraries(format_plugin_test PRIVATE moengine_plugins warnings)
moengine_cpu_test(NAME format_plugin_test COMMAND format_plugin_test)
set_tests_properties(format_plugin_test PROPERTIES TIMEOUT 60)

# Explicit runtime --plugin .so loader, ABI rejection, CUDA-graph capture/replay of linear_group & moe_gpu, and TransformPluginVTable
add_library(moengine_test_plugin SHARED tests/plugins/test_runtime_plugin_lib.cu)
target_include_directories(moengine_test_plugin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(moengine_test_plugin PRIVATE ${_gpu_runtime_target})

add_library(moengine_bad_abi_plugin SHARED tests/plugins/test_bad_abi_plugin_lib.cpp)
target_include_directories(moengine_bad_abi_plugin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(moengine_bad_abi_plugin PRIVATE warnings)

add_executable(runtime_plugin_test tests/plugins/runtime_plugin_test.cpp)
target_include_directories(runtime_plugin_test PRIVATE include ${_gpu_include_directories})
target_link_libraries(runtime_plugin_test PRIVATE moengine_plugins_gpu moengine_plugins platform ${_gpu_runtime_target} warnings)
moengine_gpu_test(NAME runtime_plugin_test COMMAND runtime_plugin_test $<TARGET_FILE:moengine_test_plugin> $<TARGET_FILE:moengine_bad_abi_plugin>)
set_tests_properties(runtime_plugin_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

# ModelSession ForwardingSession delegation and batch unwrap contract test (CPU only)
add_executable(forwarding_session_test tests/model/forwarding_session_test.cpp)
target_include_directories(forwarding_session_test PRIVATE include)
target_link_libraries(forwarding_session_test PRIVATE warnings)
moengine_cpu_test(NAME forwarding_session_test COMMAND forwarding_session_test)
set_tests_properties(forwarding_session_test PROPERTIES TIMEOUT 60)

# The qwen4exp source for a Hugging Face checkpoint directory: roles, schema and streaming (CPU only, no GPU code)
add_executable(qwen4exp_safetensors_source_test tests/model/qwen4exp_safetensors_source_test.cpp
  src/models/qwen4exp/load/safetensors_source.cpp)
target_include_directories(qwen4exp_safetensors_source_test PRIVATE include)
target_link_libraries(qwen4exp_safetensors_source_test PRIVATE moengine_safetensors warnings)
moengine_cpu_test(NAME qwen4exp_safetensors_source_test COMMAND qwen4exp_safetensors_source_test)
set_tests_properties(qwen4exp_safetensors_source_test PROPERTIES TIMEOUT 60)

# the direct Hugging Face loader: config.json -> the pack's metadata, and the checkpoint's tokenizer -> the pack's files
add_executable(qwen4exp_direct_test tests/model/qwen4exp_direct_test.cpp
  src/models/qwen4exp/load/direct_meta.cpp
  src/models/qwen4exp/load/direct_dense.cpp
  src/models/qwen4exp/load/direct_experts.cpp
  src/models/qwen4exp/load/direct_dflash2.cpp
  src/models/qwen4exp/load/direct_ple.cpp
  src/models/qwen4exp/load/direct_vision.cpp
  src/models/qwen4exp/load/direct_checkpoint.cpp
  src/models/qwen4exp/load/safetensors_source.cpp
  src/ngram/ple_reader.cpp)
target_include_directories(qwen4exp_direct_test PRIVATE include src)
target_link_libraries(qwen4exp_direct_test PRIVATE spec_dflash2_host moengine_safetensors model_file platform warnings Threads::Threads)
moengine_cpu_test(NAME qwen4exp_direct_test COMMAND qwen4exp_direct_test)
set_tests_properties(qwen4exp_direct_test PROPERTIES TIMEOUT 60)

# the direct loader's hardened paths: source gating, compressed-tensors NVFP4, BF16 experts, MTP packing and DFlash 2
add_executable(qwen4exp_direct_hardening_test tests/models/qwen4exp/direct_hardening_test.cpp
  src/models/qwen4exp/load/direct_meta.cpp
  src/models/qwen4exp/load/direct_dense.cpp
  src/models/qwen4exp/load/direct_experts.cpp
  src/models/qwen4exp/load/direct_dflash2.cpp
  src/models/qwen4exp/load/direct_ple.cpp
  src/models/qwen4exp/load/direct_vision.cpp
  src/models/qwen4exp/load/direct_checkpoint.cpp
  src/models/qwen4exp/load/safetensors_source.cpp
  src/ngram/ple_reader.cpp)
target_include_directories(qwen4exp_direct_hardening_test PRIVATE include src)
target_link_libraries(qwen4exp_direct_hardening_test PRIVATE spec_dflash2_host moengine_safetensors model_file platform vision_core warnings Threads::Threads)
moengine_cpu_test(NAME qwen4exp_direct_hardening_test COMMAND qwen4exp_direct_hardening_test)
set_tests_properties(qwen4exp_direct_hardening_test PROPERTIES TIMEOUT 120)

add_executable(multi_gpu_test tests/model/multi_gpu_test.cpp src/model/multi_gpu.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_include_directories(multi_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(multi_gpu_test PRIVATE warnings)
moengine_cpu_test(NAME multi_gpu_test COMMAND multi_gpu_test)
set_tests_properties(multi_gpu_test PROPERTIES TIMEOUT 60)

add_executable(stage_tuner_test tests/model/stage_tuner_test.cpp src/model/stage_tuner.cpp)
target_include_directories(stage_tuner_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(stage_tuner_test PRIVATE warnings)
moengine_cpu_test(NAME stage_tuner_test COMMAND stage_tuner_test)
set_tests_properties(stage_tuner_test PROPERTIES TIMEOUT 60)
add_executable(slot_modifiers_test tests/core/slot_modifiers_test.cpp)
target_include_directories(slot_modifiers_test PRIVATE include)
target_link_libraries(slot_modifiers_test PRIVATE moengine_slot_modifiers warnings)
moengine_cpu_test(NAME slot_modifiers_test COMMAND slot_modifiers_test)
set_tests_properties(slot_modifiers_test PROPERTIES TIMEOUT 60)
# Shared CUDA-graph-safe LoRA SGMV kernel + LoraMirror: ranks 8/16/64/128 real Q/K/V/O shapes, mixed base+multi-LoRA,
# BF16, uniform slot, arbitrary rank, and CUDA graph capture/replay (GPU).
add_executable(lora_sgmv_parity tests/kernels/lora_sgmv_parity.cpp)
target_include_directories(lora_sgmv_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(lora_sgmv_parity PRIVATE kernels moengine_slot_modifiers ${_gpu_runtime_target})
moengine_gpu_test(NAME lora_sgmv_parity COMMAND lora_sgmv_parity)
add_executable(gpu_check_test tests/model/gpu_check_test.cpp src/model/gpu_check.cpp)
target_include_directories(gpu_check_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gpu_check_test PRIVATE warnings)
moengine_cpu_test(NAME gpu_check_test COMMAND gpu_check_test)
set_tests_properties(gpu_check_test PROPERTIES TIMEOUT 60)
add_executable(chunk_plan_test tests/prefill/chunk_plan_test.cpp)
target_include_directories(chunk_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(chunk_plan_test PRIVATE warnings)
moengine_cpu_test(NAME chunk_plan_test COMMAND chunk_plan_test)
set_tests_properties(chunk_plan_test PROPERTIES TIMEOUT 60)
# --expert-cache-min-gib / --kv-vram-max-gib: the routed experts' VRAM floor, the KV's ceiling and the 16 GiB line (no GPU)
add_executable(vram_budget_test tests/program/vram_budget_test.cpp)
target_include_directories(vram_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vram_budget_test PRIVATE warnings)
moengine_cpu_test(NAME vram_budget_test COMMAND vram_budget_test)
set_tests_properties(vram_budget_test PROPERTIES TIMEOUT 60)

# --ram-utilization: unified system-RAM budget planning (no GPU)
add_executable(ram_budget_test tests/program/ram_budget_test.cpp)
target_include_directories(ram_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ram_budget_test PRIVATE warnings)
moengine_cpu_test(NAME ram_budget_test COMMAND ram_budget_test)
set_tests_properties(ram_budget_test PROPERTIES TIMEOUT 60)

add_executable(admission_policy_test tests/program/admission_policy_test.cpp)
target_include_directories(admission_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(admission_policy_test PRIVATE warnings)
moengine_cpu_test(NAME admission_policy_test COMMAND admission_policy_test)
set_tests_properties(admission_policy_test PROPERTIES TIMEOUT 60)

# the start-up picks for settings left out: the rules and the printed line (CPU only)
add_executable(image_loan_test tests/program/image_loan_test.cpp)
target_link_libraries(image_loan_test PRIVATE engine_session warnings)
moengine_cpu_test(NAME image_loan_test COMMAND image_loan_test)
set_tests_properties(image_loan_test PROPERTIES TIMEOUT 60)
if(MOENGINE_MODEL_QWEN4EXP)
# a prompt loan's table work: the re-lend split and the routed experts' trades, on a model of the cache (CPU only)
add_executable(loan_moves_test tests/program/loan_moves_test.cpp src/models/qwen4exp/serve/loan_moves.cpp)
target_include_directories(loan_moves_test PRIVATE include src/models/qwen4exp/serve)
target_link_libraries(loan_moves_test PRIVATE warnings)
moengine_cpu_test(NAME loan_moves_test COMMAND loan_moves_test)
set_tests_properties(loan_moves_test PROPERTIES TIMEOUT 60)
endif()
# the rows a verify window keeps when it ends the reply or not (CPU only)
add_executable(reply_rows_test tests/program/reply_rows_test.cpp)
target_include_directories(reply_rows_test PRIVATE src/program/serve)
target_link_libraries(reply_rows_test PRIVATE warnings)
moengine_cpu_test(NAME reply_rows_test COMMAND reply_rows_test)
set_tests_properties(reply_rows_test PROPERTIES TIMEOUT 60)
# the console's per-slot counts and the expert map's sample (CPU only)
add_executable(console_stats_test tests/program/console_stats_test.cpp)
target_include_directories(console_stats_test PRIVATE src/program/serve include)
target_link_libraries(console_stats_test PRIVATE warnings)
moengine_cpu_test(NAME console_stats_test COMMAND console_stats_test)
set_tests_properties(console_stats_test PROPERTIES TIMEOUT 60)
# the decode-gap warning: cause picker, counters, limiter and XGAP line (CPU only)
add_executable(decode_gaps_test tests/program/decode_gaps_test.cpp)
target_include_directories(decode_gaps_test PRIVATE src/program/serve include)
target_link_libraries(decode_gaps_test PRIVATE warnings)
moengine_cpu_test(NAME decode_gaps_test COMMAND decode_gaps_test)
set_tests_properties(decode_gaps_test PROPERTIES TIMEOUT 60)
# a sent pick's log probability and the row's likeliest tokens (CPU only)
add_executable(logprobs_test tests/program/logprobs_test.cpp)
target_include_directories(logprobs_test PRIVATE src/program/serve include)
target_link_libraries(logprobs_test PRIVATE warnings)
moengine_cpu_test(NAME logprobs_test COMMAND logprobs_test)
set_tests_properties(logprobs_test PROPERTIES TIMEOUT 60)
# the lines the server reads from the engine: the conversation cache's figures and the context-overflow ERR
add_executable(protocol_lines_test tests/program/protocol_lines_test.cpp)
target_include_directories(protocol_lines_test PRIVATE include)
target_link_libraries(protocol_lines_test PRIVATE warnings)
moengine_cpu_test(NAME protocol_lines_test COMMAND protocol_lines_test)
set_tests_properties(protocol_lines_test PROPERTIES TIMEOUT 60)
add_executable(auto_plan_test tests/program/auto_plan_test.cpp)
target_link_libraries(auto_plan_test PRIVATE engine_session warnings)
moengine_cpu_test(NAME auto_plan_test COMMAND auto_plan_test)
set_tests_properties(auto_plan_test PROPERTIES TIMEOUT 60)

# the grammar engine, guard, schema-to-grammar, and llama.cpp grammar tests (CPU only)
add_executable(grammar_tests
  tests/program/grammar_suite_main.cpp
  tests/program/grammar_test.cpp
  tests/program/grammar_guard_test.cpp
  tests/program/grammar_schema_test.cpp
  tests/program/grammar_llama_parser_test.cpp
  tests/program/grammar_llama_state_test.cpp
  tests/program/grammar_llama_accept_test.cpp
  tests/program/grammar_llama_schema_test.cpp)
target_include_directories(grammar_tests PRIVATE src/program/grammar)
target_link_libraries(grammar_tests PRIVATE grammar warnings)
moengine_cpu_test(NAME grammar_tests COMMAND grammar_tests)
set_tests_properties(grammar_tests PROPERTIES TIMEOUT 300)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(pinned_shared_test tests/core/pinned_shared_test.cpp)
  target_link_libraries(pinned_shared_test PRIVATE core ${_gpu_runtime_target})
  moengine_cpu_test(NAME pinned_shared_test COMMAND pinned_shared_test)
endif()

add_executable(loader_test tests/core/loader_test.cpp)
target_link_libraries(loader_test PRIVATE core ${_gpu_runtime_target})
moengine_cpu_test(NAME loader_test COMMAND loader_test)
add_executable(load_progress_tests
  tests/core/load_progress_suite_main.cpp
  tests/core/load_progress_test.cpp
  tests/core/load_progress_two_starts_test.cpp)
target_link_libraries(load_progress_tests PRIVATE platform warnings)
target_include_directories(load_progress_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
moengine_cpu_test(NAME load_progress_tests COMMAND load_progress_tests)
add_executable(device_memory_test tests/core/device_memory_test.cpp)
target_link_libraries(device_memory_test PRIVATE core ${_gpu_runtime_target})
moengine_gpu_test(NAME device_memory_test COMMAND device_memory_test)
set_tests_properties(device_memory_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
add_executable(elastic_array_test tests/core/elastic_array_test.cpp)
target_link_libraries(elastic_array_test PRIVATE core ${_gpu_runtime_target})
moengine_gpu_test(NAME elastic_array_test COMMAND elastic_array_test)
set_tests_properties(elastic_array_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

add_executable(elastic_expert_cache_test tests/core/elastic_expert_cache_test.cpp)
target_link_libraries(elastic_expert_cache_test PRIVATE core ${_gpu_runtime_target} warnings)
moengine_gpu_test(NAME elastic_expert_cache_test COMMAND elastic_expert_cache_test)
set_tests_properties(elastic_expert_cache_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

add_executable(elastic_host_array_test tests/core/elastic_host_array_test.cpp)
target_link_libraries(elastic_host_array_test PRIVATE core ${_gpu_runtime_target})
moengine_gpu_test(NAME elastic_host_array_test COMMAND elastic_host_array_test)
set_tests_properties(elastic_host_array_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
add_executable(vmm_slab_test tests/core/vmm_slab_test.cpp)
target_link_libraries(vmm_slab_test PRIVATE core ${_gpu_runtime_target})
moengine_gpu_test(NAME vmm_slab_test COMMAND vmm_slab_test)
set_tests_properties(vmm_slab_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
add_executable(kv_pool_test tests/core/kv_pool_test.cpp)
target_include_directories(kv_pool_test PRIVATE include)
moengine_cpu_test(NAME kv_pool_test COMMAND kv_pool_test)
# the shared prefix tree: multi-user system-prompt hits, modifier isolation, DeltaNet checkpoint snapping,
# copy-on-write forks and refcounted eviction (no GPU)
add_executable(radix_kv_test tests/core/radix_kv_test.cpp src/core/radix_kv.cpp)
target_include_directories(radix_kv_test PRIVATE include)
target_link_libraries(radix_kv_test PRIVATE warnings moengine_slot_modifiers)
moengine_cpu_test(NAME radix_kv_test COMMAND radix_kv_test)
set_tests_properties(radix_kv_test PROPERTIES TIMEOUT 60)

add_executable(ram_kv_pool_test tests/core/ram_kv_pool_test.cpp src/core/ram_kv_pool.cpp src/core/radix_kv.cpp)
target_include_directories(ram_kv_pool_test PRIVATE include)
target_link_libraries(ram_kv_pool_test PRIVATE warnings platform moengine_slot_modifiers)
moengine_cpu_test(NAME ram_kv_pool_test COMMAND ram_kv_pool_test)
set_tests_properties(ram_kv_pool_test PROPERTIES TIMEOUT 60)
# the residency ladder: L0 -> L1 -> L2 -> L3 -> L0, 128 MiB granules and zero SSD writes (no GPU)
add_executable(residency_ladder_test tests/core/residency_ladder_test.cpp src/core/residency_ladder.cpp)
target_include_directories(residency_ladder_test PRIVATE include)
target_link_libraries(residency_ladder_test PRIVATE warnings)
moengine_cpu_test(NAME residency_ladder_test COMMAND residency_ladder_test)
set_tests_properties(residency_ladder_test PROPERTIES TIMEOUT 60)
add_executable(shipped_profiles_test tests/core/shipped_profiles_test.cpp)
target_link_libraries(shipped_profiles_test PRIVATE tiers platform)
target_include_directories(shipped_profiles_test PRIVATE include)
moengine_cpu_test(NAME shipped_profiles_test COMMAND shipped_profiles_test ${CMAKE_CURRENT_SOURCE_DIR}/data/profiles)

add_executable(ple_reader_ram_test tests/ngram/ple_reader_ram_test.cpp src/ngram/ple_reader.cpp)
target_link_libraries(ple_reader_ram_test PRIVATE platform warnings Threads::Threads)
target_include_directories(ple_reader_ram_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
moengine_cpu_test(NAME ple_reader_ram_test COMMAND ple_reader_ram_test)
set_tests_properties(ple_reader_ram_test PROPERTIES TIMEOUT 60)

add_executable(ple_sharded_test tests/ngram/ple_sharded_test.cpp src/ngram/ple_reader.cpp)
target_link_libraries(ple_sharded_test PRIVATE platform warnings Threads::Threads)
target_include_directories(ple_sharded_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
moengine_cpu_test(NAME ple_sharded_test COMMAND ple_sharded_test)
set_tests_properties(ple_sharded_test PROPERTIES TIMEOUT 60)

if(MOENGINE_MODEL_QWEN4EXP)
# the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
add_executable(ple_reader_test tests/ngram/ple_reader_test.cpp)
target_include_directories(ple_reader_test PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_reader_test PRIVATE model_qwen4exp_kernels kernels core artifact moengine_safetensors ${_gpu_runtime_target})
moengine_gpu_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)
endif()

endif()

if(BUILD_TESTING)
  add_executable(spec_tests
    tests/spec/spec_suite_main.cpp
    tests/spec/suffix_drafter_test.cpp
    tests/spec/controller_test.cpp
    tests/spec/draft_policy_test.cpp)
  target_link_libraries(spec_tests PRIVATE spec)
  moengine_cpu_test(NAME spec_tests COMMAND spec_tests)
  add_executable(spec_dflash2_test tests/spec/dflash2_core_test.cpp)
  target_include_directories(spec_dflash2_test PRIVATE include)
  target_link_libraries(spec_dflash2_test PRIVATE spec_dflash2_host artifact warnings)
  moengine_cpu_test(NAME spec_dflash2_test COMMAND spec_dflash2_test)
endif()
if(BUILD_TESTING)
  # header-only serve/program policy tests (CPU)
  add_executable(program_header_tests
    tests/program/program_header_suite_main.cpp
    tests/program/conv_cache_test.cpp
    tests/program/prefix_anchor_test.cpp
    tests/program/prompt_parts_test.cpp
    tests/program/batch_plan_test.cpp
    tests/program/prepare_image_test.cpp)
  target_include_directories(program_header_tests PRIVATE src include)
  target_link_libraries(program_header_tests PRIVATE warnings)
  moengine_cpu_test(NAME program_header_tests COMMAND program_header_tests)
  # header-only kernel bit/rule tests (CPU)
  add_executable(kernels_header_tests
    tests/kernels/kernels_header_suite_main.cpp
    tests/kernels/bf16_bits_test.cpp)
  target_include_directories(kernels_header_tests PRIVATE include)
  moengine_cpu_test(NAME kernels_header_tests COMMAND kernels_header_tests)
  # Pure C++ HTTP/SSE server tests (CPU; mock line-protocol child, zero GPU)
  add_executable(server_test tests/server/server_test.cpp)
  target_link_libraries(server_test PRIVATE moengine_server warnings)
  moengine_cpu_test(NAME server_test COMMAND server_test)
  add_executable(server_stage7_test tests/server/server_stage7_test.cpp)
  target_link_libraries(server_stage7_test PRIVATE moengine_server warnings)
  moengine_cpu_test(NAME server_stage7_test COMMAND server_stage7_test)
  add_executable(server_control_retry_test tests/server/server_control_retry_test.cpp)
  target_include_directories(server_control_retry_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/server)
  target_link_libraries(server_control_retry_test PRIVATE moengine_server warnings)
  moengine_cpu_test(NAME server_control_retry_test COMMAND server_control_retry_test)
endif()
if(BUILD_TESTING)
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity tests/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE kernels_cpu)
  moengine_gpu_test(NAME router_dot_parity COMMAND router_dot_parity)
endif()
if(BUILD_TESTING)
  # the quantizer and product against CPU references, rows bitwise at any chunk length; --bench for TFLOP/s
  add_executable(fp8_gemm_test tests/kernels/fp8_gemm_test.cpp)
  target_link_libraries(fp8_gemm_test PRIVATE prefill_fp8 ${_gpu_runtime_target})
  moengine_gpu_test(NAME fp8_gemm_test COMMAND fp8_gemm_test)
  set_tests_properties(fp8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the producers that round their rows to E4M3 for an F8 output projection: bitwise quantize's
  add_executable(e4m3_producers_test tests/kernels/e4m3_producers_test.cpp)
  target_link_libraries(e4m3_producers_test PRIVATE prefill_fp8 kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME e4m3_producers_test COMMAND e4m3_producers_test)
  set_tests_properties(e4m3_producers_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the prompt chunk's BF16 entry points against the FP32 kernels on the widened values
  add_executable(bf16_chunk_test tests/kernels/bf16_chunk_test.cpp)
  target_link_libraries(bf16_chunk_test PRIVATE prefill_fp8 prefill_fp4 kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME bf16_chunk_test COMMAND bf16_chunk_test)
  set_tests_properties(bf16_chunk_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
if(BUILD_TESTING)
  add_executable(moe_mxfp8_test tests/kernels/moe_mxfp8_test.cpp)
  target_link_libraries(moe_mxfp8_test PRIVATE prefill_mxfp8 ${_gpu_runtime_target})
  moengine_gpu_test(NAME moe_mxfp8_test COMMAND moe_mxfp8_test)
  set_tests_properties(moe_mxfp8_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
if(BUILD_TESTING)
  add_executable(q8_gemm_test tests/kernels/q8_gemm_test.cpp)
  target_link_libraries(q8_gemm_test PRIVATE prefill_q8 window_gemm kernels mmq ${_gpu_runtime_target})
  moengine_gpu_test(NAME q8_gemm_test COMMAND q8_gemm_test)
  set_tests_properties(q8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
if(BUILD_TESTING)
  add_executable(dense_muse_extensions_test tests/dense/muse_extensions_test.cpp)
  target_link_libraries(dense_muse_extensions_test PRIVATE dense_core kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME dense_muse_extensions_test COMMAND dense_muse_extensions_test)
  set_tests_properties(dense_muse_extensions_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

  add_executable(dense_plugin_bridge_test tests/dense/plugin_bridge_test.cu)
  target_link_libraries(dense_plugin_bridge_test PRIVATE dense_core moengine_plugins_gpu kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME dense_plugin_bridge_test COMMAND dense_plugin_bridge_test)
  set_tests_properties(dense_plugin_bridge_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

  add_executable(dense_lora_test tests/dense/lora_test.cu)
  target_link_libraries(dense_lora_test PRIVATE dense_core kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME dense_lora_test COMMAND dense_lora_test)
  set_tests_properties(dense_lora_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
if(BUILD_TESTING)
  if(MOENGINE_MODEL_QWEN4EXP AND _moengine_legacy_mmq)
  # the fused int8 experts against a double-precision reference and the MMQ path (exit 77 without int8 tensor cores)
  add_executable(prefill_fused_moe_test tests/models/qwen4exp/prefill/prefill_fused_moe_test.cpp)
  target_link_libraries(prefill_fused_moe_test PRIVATE model_qwen4exp_moe_fused ${_gpu_runtime_target})
  moengine_gpu_test(NAME prefill_fused_moe_test COMMAND prefill_fused_moe_test)
  set_tests_properties(prefill_fused_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the same for the native packs' formats (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL)
  add_executable(prefill_fused_iq_test tests/models/qwen4exp/prefill/prefill_fused_iq_test.cpp)
  target_link_libraries(prefill_fused_iq_test PRIVATE model_qwen4exp_moe_fused ${_gpu_runtime_target})
  moengine_gpu_test(NAME prefill_fused_iq_test COMMAND prefill_fused_iq_test)
  set_tests_properties(prefill_fused_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
  if(_moengine_legacy_mmq)
  # a small chunk's experts on the CPU pool against MMQ and a double-precision reference
  add_executable(prefill_cpu_share_test tests/cuda/prefill_cpu_share_test.cpp)
  target_link_libraries(prefill_cpu_share_test PRIVATE mmq kernels_cpu ${_gpu_runtime_target})
  moengine_gpu_test(NAME prefill_cpu_share_test COMMAND prefill_cpu_share_test)
  set_tests_properties(prefill_cpu_share_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
  # a second card's share of a chunk's experts against the main card's MMQ and a double-precision reference (two GPUs)
  add_executable(peer_share_parity tests/prefill/peer_share_parity.cu)
  target_link_libraries(peer_share_parity PRIVATE peer_share core ggml_quants ${_gpu_runtime_target})
  moengine_gpu_test(NAME peer_share_parity COMMAND peer_share_parity)
  set_tests_properties(peer_share_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  if(MOENGINE_MODEL_QWEN4EXP)
  add_executable(prefill_pinned_copy_test tests/models/qwen4exp/prefill/prefill_pinned_copy_test.cpp)
  target_include_directories(prefill_pinned_copy_test PRIVATE src)
  moengine_cpu_test(NAME prefill_pinned_copy_test COMMAND prefill_pinned_copy_test)

  add_executable(moe_fp4_safety_test tests/prefill/moe_fp4_safety_test.cpp)
  target_link_libraries(moe_fp4_safety_test PRIVATE prefill_fp4 kernels_tile kernels)
  moengine_cpu_test(NAME moe_fp4_safety_test COMMAND moe_fp4_safety_test)

  add_executable(dense_correctness_test tests/dense/dense_correctness_test.cpp)
  target_include_directories(dense_correctness_test PRIVATE src)
  target_link_libraries(dense_correctness_test PRIVATE dense_core)
  moengine_cpu_test(NAME dense_correctness_test COMMAND dense_correctness_test)

  add_executable(kv_budget_test tests/program/kv_budget_test.cpp)
  target_include_directories(kv_budget_test PRIVATE include)
  moengine_cpu_test(NAME kv_budget_test COMMAND kv_budget_test)

  add_executable(options_test tests/program/options_test.cpp)
  target_include_directories(options_test PRIVATE include)
  moengine_cpu_test(NAME options_test COMMAND options_test)

  add_executable(context_test tests/program/context_test.cpp)
  target_include_directories(context_test PRIVATE include)
  moengine_cpu_test(NAME context_test COMMAND context_test)

  add_executable(muse_glimmer_decoder_parity_test tests/models/muse_glimmer/decoder_parity_test.cpp
                 src/models/qwen4exp/kv_hybrid.cpp)
  target_include_directories(muse_glimmer_decoder_parity_test PRIVATE include)
  moengine_cpu_test(NAME muse_glimmer_decoder_parity_test COMMAND muse_glimmer_decoder_parity_test)
  # the prompt path's routed-entry histogram against a host count
  add_executable(prefill_route_count_test tests/models/qwen4exp/prefill/prefill_route_count_test.cpp)
  target_link_libraries(prefill_route_count_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  moengine_gpu_test(NAME prefill_route_count_test COMMAND prefill_route_count_test)
  set_tests_properties(prefill_route_count_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the prompt path's buffer layout against its sizing (no device memory), once per expert layout
  add_executable(prefill_layout_test tests/models/qwen4exp/prefill/prefill_layout_test.cpp)
  target_link_libraries(prefill_layout_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  foreach(_mode nvfp4 mixed kquant q2 mxfp8 mixed_mx8 mixed_mx8_fb)
    moengine_gpu_test(NAME prefill_layout_${_mode} COMMAND prefill_layout_test ${_mode})
    set_tests_properties(prefill_layout_${_mode} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endforeach()
  if(_moengine_legacy_mmq)
  # MMQ for the K-quant experts against the FP16 dequant + cuBLAS path and a double-precision reference (--bench: timings)
  add_executable(prefill_mmq_iq1s_test tests/cuda/prefill_mmq_iq1s_test.cpp)
  target_link_libraries(prefill_mmq_iq1s_test PRIVATE model_qwen4exp_prefill mmq kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME prefill_mmq_iq1s_test COMMAND prefill_mmq_iq1s_test)
  set_tests_properties(prefill_mmq_iq1s_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_executable(prefill_mmq_kq_test tests/models/qwen4exp/prefill/prefill_mmq_kq_test.cpp)
  target_link_libraries(prefill_mmq_kq_test PRIVATE model_qwen4exp_prefill mmq model_qwen4exp_kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME prefill_mmq_kq_test COMMAND prefill_mmq_kq_test)
  set_tests_properties(prefill_mmq_kq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
  endif()
endif()
if(BUILD_TESTING)
  # NVFP4 experts through MMQ (tile loader, per-16-scale dot, scale tail in SwiGLU) against CPU references, with a
  # microbench line
  add_executable(prefill_mmq_nvfp4_test tests/cuda/prefill_mmq_nvfp4_test.cpp)
  target_link_libraries(prefill_mmq_nvfp4_test PRIVATE mmq ${_gpu_runtime_target})
  moengine_gpu_test(NAME prefill_mmq_nvfp4_test COMMAND prefill_mmq_nvfp4_test --no-bench)
  set_tests_properties(prefill_mmq_nvfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  if(_moengine_legacy_mmq)
  add_executable(prefill_mmq_mxfp4_test tests/cuda/prefill_mmq_mxfp4_test.cpp)
  target_link_libraries(prefill_mmq_mxfp4_test PRIVATE mmq ${_gpu_runtime_target})
  moengine_gpu_test(NAME prefill_mmq_mxfp4_test COMMAND prefill_mmq_mxfp4_test --no-bench)
  set_tests_properties(prefill_mmq_mxfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
endif()
if(BUILD_TESTING)
  # NVFP4 block decode against the E2M1/UE4M3 spec (exhaustive) and ggml's row dequantizer; with an experts.bin,
  # a real NVFP4 expert's blocks and scale tail
  add_executable(nvfp4_format_test tests/core/nvfp4_format_test.cpp)
  target_link_libraries(nvfp4_format_test PRIVATE artifact ggml_quants)
  moengine_cpu_test(NAME nvfp4_format_test COMMAND nvfp4_format_test)
  set_tests_properties(nvfp4_format_test PROPERTIES TIMEOUT 60)
endif()
if(MOENGINE_MODEL_QWEN4EXP)
if(BUILD_TESTING)
  # the hc up product fused with the mix against cuBLAS + gr_mix_r (bitwise) and a double-precision reference
  add_executable(prefill_hc_up_mix_test tests/models/qwen4exp/prefill/prefill_hc_up_mix_test.cpp)
  target_link_libraries(prefill_hc_up_mix_test PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME prefill_hc_up_mix_test COMMAND prefill_hc_up_mix_test --no-bench)
  set_tests_properties(prefill_hc_up_mix_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the TMA dense W4A4 product against a double reference, rows bitwise at any chunk length; --bench for TFLOP/s
  add_executable(fp4_dense_tma_test tests/kernels/fp4_dense_tma_test.cpp)
  target_link_libraries(fp4_dense_tma_test PRIVATE prefill_fp4 kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME fp4_dense_tma_test COMMAND fp4_dense_tma_test)
  set_tests_properties(fp4_dense_tma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the SwiGLU epilogue's branch-free SiLU quotient against the plain expression on every float (built as the product is)
  add_executable(silu_parity tests/kernels/silu_parity.cu)
  set_target_properties(silu_parity PROPERTIES CUDA_ARCHITECTURES ${MOENGINE_CUDA_ARCH_A})
  target_include_directories(silu_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(silu_parity PRIVATE ${_gpu_runtime_target})
  moengine_gpu_test(NAME silu_parity COMMAND silu_parity)
  set_tests_properties(silu_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(prefill_fp4_test tests/models/qwen4exp/prefill/prefill_fp4_test.cpp)
  target_link_libraries(prefill_fp4_test PRIVATE prefill_fp4 mmq ${_gpu_runtime_target})
  moengine_gpu_test(NAME prefill_fp4_test COMMAND prefill_fp4_test --no-bench)
  set_tests_properties(prefill_fp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
endif()
if(BUILD_TESTING)
  add_executable(native_expert_parity tests/kernels/native_expert_parity.cpp)
  target_include_directories(native_expert_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(native_expert_parity PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
  if(MOENGINE_BUILD_BENCH)
    add_executable(native_expert_bench tests/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
  endif()
  # IQ1_S and the limited-SwiGLU expert pairs at the DeepSeek geometry, GPU and CPU tiers against a double reference
  add_executable(iq1s_parity tests/kernels/iq1s_parity.cpp)
  target_include_directories(iq1s_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(iq1s_parity PRIVATE MOENGINE_IQ1S_GPU)
  target_link_libraries(iq1s_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  if(MOENGINE_MODEL_QWEN4EXP)
  add_executable(ds41_peer_parity tests/kernels/ds41_peer_parity.cpp)
  target_include_directories(ds41_peer_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(ds41_peer_parity PRIVATE model_qwen4exp_engine kernels kernels_cpu core ${_gpu_runtime_target})
  moengine_gpu_test(NAME ds41_peer_parity COMMAND ds41_peer_parity)
  endif()
  moengine_gpu_test(NAME iq1s_parity COMMAND iq1s_parity)
  set_tests_properties(iq1s_parity PROPERTIES TIMEOUT 300)
  moengine_cpu_test(NAME iq1s_parity_cpu COMMAND iq1s_parity --cpu)
  if(_moengine_have_plugin_exl3)
  # the EXL3 experts' CPU rows (scalar, AVX2) against the format's decoder in double
  add_executable(exl3_cpu_parity tests/kernels/exl3_cpu_parity.cpp)
  target_link_libraries(exl3_cpu_parity PRIVATE kernels_cpu)
  moengine_cpu_test(NAME exl3_cpu_parity COMMAND exl3_cpu_parity)
  # the EXL3 experts' GPU decode and the prompt path's dequantizer against the same reference (--bench: timings)
  add_executable(exl3_gpu_parity tests/kernels/exl3_gpu_parity.cpp)
  target_include_directories(exl3_gpu_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_gpu_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  moengine_gpu_test(NAME exl3_gpu_parity COMMAND exl3_gpu_parity)
  set_tests_properties(exl3_gpu_parity PROPERTIES TIMEOUT 300)
  endif()
  if(MOENGINE_MODEL_QWEN4EXP)
  # DEC_MOE's kernels on real GGUF experts, bitwise vs the path they replace (--bench: timings)
  add_executable(dec_moe_parity tests/models/qwen4exp/kernels/dec_moe_parity.cpp)
  target_include_directories(dec_moe_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(dec_moe_parity PRIVATE model_qwen4exp_kernels artifact ggml_quants ${_gpu_runtime_target})
  moengine_gpu_test(NAME dec_moe_parity_nvfp4 COMMAND dec_moe_parity --nvfp4)   # synthetic experts: no GGUF needed
  moengine_gpu_test(NAME dec_moe_parity_a3b COMMAND dec_moe_parity --a3b)   # the same at Qwen4-35B-A3B's widths, CUDA0's tail
  moengine_gpu_test(NAME dec_moe_parity_kq COMMAND dec_moe_parity --kq)   # synthetic K-quant and i-quant experts at the real geometry
  endif()
  # native expert pairs on synthetic ggml-quantized weights at 2560/640: GPU and CPU experts against the float
  # reference, GPU dequantizers against to_float.
  foreach(_pair q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q6_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q2_K/q8_0 q3_K/q8_0)
    string(REPLACE "/" "_" _name "${_pair}")
    moengine_gpu_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
    set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
  endforeach()
  # GLM-5.3-Flash's own expert geometry: IQ1_S gate/up and IQ3_XXS down at 4096x2048 with the SwiGLU clamp 10.
  # The tier sends a routed expert either to these device kernels or to the CPU pool's vec_dots, each over the
  # activation its own quantizer makes, so this pair's spread is how far the tier's choice can move a window.
  moengine_gpu_test(NAME native_expert_parity_glm5next COMMAND native_expert_parity --synthetic "iq1_s/iq3_xxs@4096:2048#c10")
  set_tests_properties(native_expert_parity_glm5next PROPERTIES TIMEOUT 300)
  foreach(_pair q6_K/q8_0 q2_K/q8_0 q3_K/q8_0)
    string(REPLACE "/" "_" _name "${_pair}")
    moengine_cpu_test(NAME native_expert_parity_cpu_${_name} COMMAND native_expert_parity --cpu-synthetic ${_pair})
  endforeach()
  moengine_gpu_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
  # Gemma 4's GELU experts, NVFP4 and MXFP8 (the padded down), CPU tier and GPU against a double reference
  moengine_gpu_test(NAME native_expert_parity_gemma4 COMMAND native_expert_parity --gemma4)
  # the AVX-512 Q8_K activation quantizer bit for bit against ggml's reference
  moengine_cpu_test(NAME native_expert_parity_q8k_quant COMMAND native_expert_parity --q8k-quant)
  # MXFP4 down experts at the deepseek41 geometry: dequantizer, the AVX-2/AVX-512 dots and one native expert
  moengine_cpu_test(NAME native_expert_parity_mxfp4 COMMAND native_expert_parity --mxfp4)
  # the BF16 token embedding gathered and dequantized bit for bit
  moengine_gpu_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
  # the Q6_K token embedding dequantized against ggml's reference
  moengine_gpu_test(NAME native_expert_parity_q6k_embd COMMAND native_expert_parity --q6k-embd)
  # the Q8_0 token embedding with its hot rows in VRAM, bit for bit against the mapped-only gather and ggml's reference
  moengine_gpu_test(NAME native_expert_parity_q8_embd_hot COMMAND native_expert_parity --q8-embd-hot)
  # NVFP4 and FP8_B128 on CPU+GPU with zero-q8_1 FP32 activations vs double reference
  moengine_gpu_test(NAME native_expert_parity_nvfp4 COMMAND native_expert_parity --synthetic nvfp4/nvfp4)
  set_tests_properties(native_expert_parity_nvfp4 PROPERTIES TIMEOUT 120)
  moengine_gpu_test(NAME native_expert_parity_fp8_b128 COMMAND native_expert_parity --synthetic fp8_b128/fp8_b128)
  set_tests_properties(native_expert_parity_fp8_b128 PROPERTIES TIMEOUT 120)
  moengine_gpu_test(NAME native_expert_parity_bf16 COMMAND native_expert_parity --synthetic bf16/bf16 bf16/bf16@2048:512)
  set_tests_properties(native_expert_parity_bf16 PROPERTIES TIMEOUT 120)
endif()
# real-weight checks: test programs, not part of a release
if(BUILD_TESTING)
  if(MOENGINE_MODEL_QWEN4EXP)
  add_executable(ple_q5_parity tests/kernels/ple_q5_parity.cpp)
  target_link_libraries(ple_q5_parity PRIVATE model_qwen4exp_kernels kernels artifact ggml_quants ${_gpu_runtime_target})
  # a synthetic BF16 PLE table through PleTable: single reads, the batched issue/collect path and the Direct
  # reader, every element against an independent field-by-field decode (host, synthetic, no model)
  add_executable(ple_bf16_parity tests/kernels/ple_bf16_parity.cpp)
  target_include_directories(ple_bf16_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_bf16_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  moengine_cpu_test(NAME ple_bf16_parity COMMAND ple_bf16_parity)
  # a synthetic Q5_1 PLE table through PleTable: single reads, the batched issue/collect path and the Direct
  # reader, every element against an independent decode of the logical codes on the d/m grid (host, synthetic)
  add_executable(ple_q5_1_parity tests/kernels/ple_q5_1_parity.cpp)
  target_include_directories(ple_q5_1_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_q5_1_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  moengine_cpu_test(NAME ple_q5_1_parity COMMAND ple_q5_1_parity)
  if(_moengine_have_plugin_exl3)
  # the n-gram table's EXL3 rows (types 180 + K) against the format's decoder, through PleTable (host, synthetic)
  add_executable(exl3_ngram_parity tests/kernels/exl3_ngram_parity.cpp)
  target_include_directories(exl3_ngram_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_ngram_parity PRIVATE model_qwen4exp_kernels kernels core artifact ${_gpu_runtime_target})
  moengine_cpu_test(NAME exl3_ngram_parity COMMAND exl3_ngram_parity)
  endif()
  endif()
  add_executable(q5_projection_parity tests/kernels/q5_projection_parity.cpp)
  target_include_directories(q5_projection_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(q5_projection_parity PRIVATE kernels artifact ggml_quants ${_gpu_runtime_target})
endif()

if(BUILD_TESTING)
  # Both programs test a Linux surface: the cgroup quota files and the Linux affinity backend's headers.
  add_executable(cpu_quota_test tests/kernels/cpu/cpu_quota_test.cpp)
  target_link_libraries(cpu_quota_test PRIVATE kernels_cpu)
  moengine_cpu_test(NAME cpu_quota_test COMMAND cpu_quota_test)
  add_executable(pool_affinity_test tests/platform/affinity_linux_test.cpp)
  target_include_directories(pool_affinity_test PRIVATE src/platform)
  target_link_libraries(pool_affinity_test PRIVATE kernels_cpu)
  moengine_cpu_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  # one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the full model; run it by hand)
  add_executable(dequant_bf16_test tests/kernels/dequant_bf16_test.cpp)
  target_link_libraries(dequant_bf16_test PRIVATE kernels artifact ${_gpu_runtime_target})

  # the CPU expert kernels on each instruction set side by side (timing; the parity checks are native_expert_parity)
  if(MOENGINE_BUILD_BENCH)
    add_executable(avx_bench tests/kernels/cpu/avx_bench.cpp)
    target_link_libraries(avx_bench PRIVATE kernels_cpu)
  endif()

  # needs the AVX-512 VNNI and VBMI instruction sets, which not every host has

  add_executable(nvfp4_cpu_rows_test tests/kernels/cpu/nvfp4_cpu_rows_test.cpp)
  target_link_libraries(nvfp4_cpu_rows_test PRIVATE kernels_cpu)
  moengine_cpu_test(NAME nvfp4_cpu_rows_test COMMAND nvfp4_cpu_rows_test)
  set_tests_properties(nvfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  # the MXFP8 CPU dot on each instruction set, bit for bit against the scalar row (the AVX-512 rows run where the host has them)
  add_executable(mxfp8_cpu_rows_test tests/kernels/cpu/mxfp8_cpu_rows_test.cpp)
  target_link_libraries(mxfp8_cpu_rows_test PRIVATE kernels_cpu)
  moengine_cpu_test(NAME mxfp8_cpu_rows_test COMMAND mxfp8_cpu_rows_test)
  if(MOENGINE_ARM64)
    set_tests_properties(mxfp8_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;neon")
  else()
    set_tests_properties(mxfp8_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  endif()

  # MXFP4 experts x block_mxfp8 activations on AVX2+FMA against the scalar fallback and a double reference
  add_executable(mxfp4_mxfp8_avx2_test tests/kernels/cpu/mxfp4_mxfp8_avx2_test.cpp)
  target_link_libraries(mxfp4_mxfp8_avx2_test PRIVATE kernels_cpu)
  moengine_cpu_test(NAME mxfp4_mxfp8_avx2_test COMMAND mxfp4_mxfp8_avx2_test)
  set_tests_properties(mxfp4_mxfp8_avx2_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  if(MOENGINE_ARM64)
    moengine_arm64_disable(mxfp4_mxfp8_avx2_test)
  endif()

  add_executable(kq_cpu_rows_test tests/kernels/cpu/kq_cpu_rows_test.cpp)
  target_link_libraries(kq_cpu_rows_test PRIVATE kernels_cpu)
  moengine_cpu_test(NAME kq_cpu_rows_test COMMAND kq_cpu_rows_test)
  set_tests_properties(kq_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  # Both tests run on a synthetic expert fixture by default; --file experts.bin (the pack's experts section) checks real blobs.

  # tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress tests/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE kernels_cpu)
  moengine_cpu_test(NAME pool_stress COMMAND pool_stress 20)
  # one pool driven by several threads at once (the layer split's shared CPU budget); a hang fails it
  add_executable(pool_shared_test tests/kernels/cpu/pool_shared_test.cpp)
  target_link_libraries(pool_shared_test PRIVATE kernels_cpu platform)
  moengine_cpu_test(NAME pool_shared_test COMMAND pool_shared_test)
  # the multi-token native path against a serial reference, bitwise, at several worker counts
  add_executable(pool_native_test tests/kernels/cpu/pool_native_test.cpp)
  target_link_libraries(pool_native_test PRIVATE kernels_cpu platform)
  moengine_cpu_test(NAME pool_native_test COMMAND pool_native_test)
  # the AVX2 i-quant rows: the madd build against the AVX-VNNI build (bitwise) and a double reference
  add_executable(iq_avx2_test tests/kernels/cpu/iq_avx2_test.cpp)
  target_link_libraries(iq_avx2_test PRIVATE kernels_cpu platform)
  moengine_cpu_test(NAME iq_avx2_test COMMAND iq_avx2_test)
  add_executable(iq1_avx2_test tests/kernels/cpu/iq1_avx2_test.cpp)
  target_link_libraries(iq1_avx2_test PRIVATE kernels_cpu)
  moengine_cpu_test(NAME iq1_avx2_test COMMAND iq1_avx2_test)
  set_tests_properties(iq1_avx2_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  # the AVX-512 i-quant rows: frozen output hashes, token-count independence and a double reference
  add_executable(iq_avx512_test tests/kernels/cpu/iq_avx512_test.cpp)
  target_link_libraries(iq_avx512_test PRIVATE kernels_cpu platform)
  moengine_cpu_test(NAME iq_avx512_test COMMAND iq_avx512_test)
  set_property(TEST iq_avx512_test APPEND PROPERTY LABELS avx512)

  # DirectFile's Linux backends (io_uring and the blocking pread pool); macOS is not a platform the engine builds for.
  if(UNIX AND NOT APPLE)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(direct_file_async_test PRIVATE MOENGINE_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(direct_file_async_test PRIVATE platform Threads::Threads)
    moengine_cpu_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
endif()
