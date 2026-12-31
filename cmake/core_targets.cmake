# cmake/core_targets.cmake - core runtime, plugin ABI, safetensors, tiers, and model registry targets.

# ---- artifact -------------------------------------------------------
if(_moengine_have_plugin_gguf)
  # GGUF control-vector steering profile loader: a small object that registers with moengine_slot_modifiers' callback hook,
  # so the core seam stays free of the artifact reader while any binary linking artifact still loads GGUF profiles.
  add_library(moengine_steering_gguf OBJECT src/artifact/steering_gguf.cpp)
  set_target_properties(moengine_steering_gguf PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(moengine_steering_gguf PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(moengine_steering_gguf PRIVATE platform warnings)

  # The GGUF reader (header-only) and the model pack -> GGUF virtual view registration. The steering GGUF registration
  # object rides along with artifact's link interface so linking artifact enables it.
  add_library(artifact STATIC src/artifact/model_file_gguf_view.cpp)
  target_include_directories(artifact PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_definitions(artifact PUBLIC MOENGINE_PLUGIN_GGUF=1)
  target_link_libraries(artifact PUBLIC model_file platform warnings moengine_steering_gguf)
else()
  # Core-only build: no legacy GGUF artifact objects; direct `.safetensors` views are built by moengine_safetensors.
  add_library(artifact INTERFACE)
  target_include_directories(artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(artifact INTERFACE model_file platform warnings)
endif()

# Format & transform plugin ABI registry + explicit runtime loader: zero legacy/artifact/ggml/exl3 dependencies.
add_library(moengine_plugins STATIC src/plugins/registry.cpp src/plugins/builtin_plugins.cpp src/plugins/loader.cpp)
target_include_directories(moengine_plugins PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(moengine_plugins PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(moengine_plugins PUBLIC platform warnings)

# CUDA-graph-safe Tier-2 plugin GPU execution helper (workspace_bytes, warmup, state_epoch, linear_group, moe_gpu).
add_library(moengine_plugins_gpu STATIC src/plugins/gpu_dispatch.cpp)
target_include_directories(moengine_plugins_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(moengine_plugins_gpu PUBLIC moengine_plugins ${_gpu_runtime_target} warnings)
# Core's ModelFile::open reaches file-backed model containers only through the plugin registry. The
# bridge lives under src/plugins so Core carries no plugin implementation header; in the default Core-only build the
# registry is empty and opening a file-backed model container fails with an actionable message.
target_sources(model_file PRIVATE src/plugins/model_file_plugin_bridge.cpp)
target_compile_definitions(model_file PRIVATE MOENGINE_HAVE_PLUGIN_REGISTRY=1)
target_link_libraries(model_file PUBLIC moengine_plugins)

# Direct Hugging Face .safetensors reader + ModelOpt / compressed-tensors / FP8_BLOCK dual-schema resolver, and the
# model-agnostic primitives a direct checkpoint loader builds its pack from (no CUDA, so a CPU test reads a checkpoint)
add_library(moengine_safetensors STATIC src/safetensors/reader.cpp src/safetensors/quant_schema.cpp
  src/safetensors/checkpoint_probe.cpp src/safetensors/quant_pack.cpp src/safetensors/virtual_pack.cpp
  src/safetensors/model_file_view.cpp src/safetensors/mmproj_builder.cpp src/safetensors/swizzle_cache.cpp)
target_include_directories(moengine_safetensors PUBLIC include)
target_link_libraries(moengine_safetensors PRIVATE platform model_file warnings)
if(_moengine_have_plugin_gguf)
  target_link_libraries(artifact PUBLIC moengine_safetensors)
endif()

# Per-slot abliteration / thinking-level SteeringBank + bounded-VRAM LoraPool seam (CPU only), and the steering profile
# files a start loads into the bank: the raw Hy4 direction table and the extractor's .safetensors are native here, and
# a control-vector GGUF registers through slot_modifiers.hpp's optional artifact loader hook.
add_library(moengine_slot_modifiers STATIC src/core/slot_modifiers.cpp src/core/steering_profile.cpp src/core/lora_loader.cpp)
target_include_directories(moengine_slot_modifiers PUBLIC include)
target_link_libraries(moengine_slot_modifiers PRIVATE moengine_safetensors model_file platform warnings)

# ---- model adapters ---------------------------------------------------
# `model` is the registry and the adapter interface (shared code may use it). Each model is its own library under
# src/models/<arch>/; `models` is the composition root that registers them. tools/check_model_layering.sh keeps
# shared code from including src/models and models from including each other.
add_library(model STATIC src/model/registry.cpp src/model/rope_flags.cpp src/model/ple_flags.cpp src/model/start.cpp src/model/batch_check.cpp src/model/gpu_check.cpp src/model/multi_gpu.cpp src/model/stage_tuner.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_compile_definitions(model PRIVATE MOENGINE_KNOWN_MODELS="${_moengine_known}" MOENGINE_BUILT_MODELS="${_moengine_built}")
target_include_directories(model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model PUBLIC warnings model_file)

# Each enabled built-in model defines its targets/kernels/tests in `src/models/<arch>/model.cmake`.
moengine_add_enabled_models()


# The composition root links the built models and sees their ids (MOENGINE_MODEL_<ARCH>) and the registration list.
add_library(models STATIC src/models/builtin.cpp)
target_include_directories(models PRIVATE ${CMAKE_BINARY_DIR}/generated)
foreach(_m IN LISTS MOENGINE_MODELS)
  string(TOUPPER ${_m} _up)
  target_link_libraries(models PUBLIC model_${_m})
  target_compile_definitions(models PUBLIC MOENGINE_MODEL_${_up}=1)
endforeach()

# ---- core (GPU runtime) ---------------------------------------------
add_library(core STATIC src/core/device.cu src/core/pinned.cu src/core/region_copy.cu src/core/ram_load.cpp src/core/vmm.cpp src/core/elastic_array.cpp src/core/elastic_expert_cache.cpp src/core/expert_profile.cpp src/core/elastic_host_array.cpp src/core/vmm_slab.cpp src/core/pooled_kv.cpp src/core/file_reads.cpp src/core/graph.cpp src/core/weights.cpp src/core/loader.cpp
                             src/core/host_plan.cpp src/core/checkpoint_transfer.cpp src/core/staged_copy.cpp src/core/prompt_stage.cpp src/core/card_link.cpp
                             src/core/radix_kv.cpp src/core/ram_kv_pool.cpp src/core/residency_ladder.cpp)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
# cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
# linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
target_link_libraries(core PUBLIC model_file platform warnings ${_gpu_runtime_target})

# ---- engine -----------------------------------------------------
# The COMPOSED layer lives here and not in `core`, because it calls kernels and `kernels`
# already links `core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
# library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
# about arithmetic, and this one knows the ORDER the arithmetic happens in.
# ---- tiers: the storage and transfer tier shared by the models (VRAM slots, RAM and file source, peer card) ----
add_library(tiers STATIC src/core/expert_source.cpp src/core/expert_cache.cpp src/core/peer_experts.cpp src/core/conversation_store.cpp src/core/conversation_memory.cpp)
foreach(_p IN LISTS MOENGINE_PLUGINS)
  if(_p STREQUAL "gguf" OR _p STREQUAL "basalt")
    target_compile_definitions(tiers PRIVATE MOENGINE_LEGACY_MMQ=1)
  endif()
endforeach()
target_include_directories(tiers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tiers PUBLIC core kernels kernels_cpu_native moengine_slot_modifiers ${_gpu_runtime_target})
# the routed-expert tier: slots, per-layer LRU, RAM tier with CPU compute, file reads, second cards
add_library(expert_tier STATIC src/core/expert_tier.cpp)
target_include_directories(expert_tier PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(expert_tier PUBLIC model tiers peer_share core kernels kernels_cpu_native moengine_plugins_gpu platform ${_gpu_runtime_target})
# the flight recorder over the trace rings (trace_recorder.hpp): its thread and its JSON dumps (CPU only)
add_library(trace_recorder STATIC src/core/trace_recorder.cpp)
target_include_directories(trace_recorder PUBLIC include)
target_link_libraries(trace_recorder PRIVATE warnings platform Threads::Threads)
