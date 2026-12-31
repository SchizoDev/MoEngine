# cmake/kernel_targets.cmake - Blackwell CUDA kernels, CPU ISA kernels, prefill, spec, and dense_core targets.

# ---- kernels ----
# Naive first, each with a parity test against a reference that was itself validated against ggml.  The
# parity tests link `artifact` for the scalar dequantizers: using the VALIDATED scalar path as the reference
# is the whole point - a kernel checked against another copy of itself proves nothing.
add_library(kernels STATIC src/kernels/cuda/quantize_act.cu
                        src/kernels/cuda/expert_plan.cu
                        src/kernels/cuda/sampler.cu
                        src/kernels/cuda/logprobs.cu
                        src/kernels/cuda/elementwise.cu
                        src/kernels/cuda/bf16_gemv.cu
                        src/kernels/cuda/native_mmvq.cu
                        src/kernels/cuda/native_mmvq_mx.cu
                        src/kernels/cuda/q80_screen.cu
                        src/kernels/cuda/mx_screen.cu
                        src/kernels/cuda/native_bf16.cu
                        src/kernels/cuda/dequant_bf16.cu
                        src/kernels/cuda/wait_abort.cu
                        src/kernels/cuda/iq_kernels.cu
                        src/kernels/cuda/gdn_window.cu
                        src/kernels/cuda/gdn_commit.cu
                        src/kernels/cuda/gdn_prompt.cu
                        src/kernels/cuda/dense_ops.cu
                        src/kernels/cuda/mxfp4_expert.cu
                        src/kernels/cuda/moe_ffn.cu
                        src/kernels/cuda/nvfp4_planes.cu
                        src/kernels/cuda/mhc.cu
                        src/kernels/cuda/mhc_plain.cu
                        src/kernels/cuda/router.cu
                        src/kernels/cuda/row_norm.cu
                        src/kernels/cuda/slot_steer.cu
                        src/kernels/cuda/lora_sgmv.cu
                        src/ngram/ple_reader.cpp)
if(_moengine_have_plugin_exl3)
  target_sources(kernels PRIVATE src/kernels/cuda/exl3_kernels.cu)
  target_compile_definitions(kernels PUBLIC MOENGINE_PLUGIN_EXL3=1)
endif()
# the dense stack's decode-window experts on tensor cores (the E2M1 codes convert with sm_120a instructions)
add_library(kernels_tile STATIC src/kernels/cuda/moe_tile.cu src/kernels/cuda/gqa_attn.cu)
set_target_properties(kernels_tile PROPERTIES CUDA_ARCHITECTURES ${MOENGINE_CUDA_ARCH_A})
target_include_directories(kernels_tile PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(kernels_tile PUBLIC core ${_gpu_runtime_target})
target_link_libraries(kernels PUBLIC core kernels_tile moengine_slot_modifiers)
# ---- kernels_cpu ----
#
# A SEPARATE LIBRARY from `kernels`, and the AVX-512 flags are set on the SOURCE rather than on the target
# so that they apply only to the TU that needs them.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI);
#   * a TU compiled WITH AVX-512 may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests.
# speculation components that need no GPU.
add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(spec PUBLIC include)
add_library(spec_dflash2_host STATIC src/spec/dflash2_config.cpp src/spec/direct_dflash2.cpp)
target_include_directories(spec_dflash2_host PUBLIC include)
target_link_libraries(spec_dflash2_host PUBLIC moengine_safetensors model_file platform PRIVATE warnings)
add_library(spec_dflash2 STATIC src/spec/dflash2.cpp)
target_include_directories(spec_dflash2 PUBLIC include)
target_link_libraries(spec_dflash2 PUBLIC spec_dflash2_host core kernels window_gemm ${_gpu_runtime_target} PRIVATE warnings)
find_package(Threads REQUIRED)

# ---- kernels_cpu_native (Core, zero ggml_quants / q8_1 / q2_0 / IQ / K-quant symbols) ----
add_library(kernels_cpu_native STATIC
            src/kernels/cpu/pool.cpp
            src/kernels/cpu/cpu_quota.cpp
            src/kernels/cpu/expert_layout.cpp
            src/kernels/cpu/native_expert.cpp
            src/kernels/cpu/fp32_act_avx2.cpp
            src/kernels/cpu/fp32_act_avx512.cpp
            src/kernels/cpu/mxfp4_mxfp8_avx2.cpp
            src/kernels/cpu/mxfp4_act_avx2.cpp
            src/kernels/cpu/mxfp4_act_vnni.cpp
            src/kernels/cpu/kq_avx1.cpp)
target_include_directories(kernels_cpu_native PUBLIC include)
target_link_libraries(kernels_cpu_native PUBLIC Threads::Threads platform)

# ---- kernels_cpu_ggml (Legacy GGML/IQ/K-quant/Q2/EXL3 CPU backend) ----
add_library(kernels_cpu_ggml STATIC
            src/kernels/cpu/legacy_cpu_hooks.cpp
            src/kernels/cpu/expert.cpp
            src/kernels/cpu/q2_avx2.cpp
            src/kernels/cpu/q2_avx2_vnni.cpp)
target_include_directories(kernels_cpu_ggml PUBLIC include)
# only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
# `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
set_source_files_properties(src/kernels/cpu/expert.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same Q2_0 rows with the AVX-VNNI instructions, called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/q2_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
target_link_libraries(kernels_cpu_ggml PUBLIC kernels_cpu_native Threads::Threads platform)

add_library(kernels_cpu_ggml_init OBJECT src/kernels/cpu/legacy_cpu_hooks_init.cpp)
target_include_directories(kernels_cpu_ggml_init PRIVATE include)

add_library(kernels_cpu INTERFACE)
target_link_libraries(kernels_cpu INTERFACE kernels_cpu_native kernels_cpu_ggml)
target_sources(kernels_cpu INTERFACE $<TARGET_OBJECTS:kernels_cpu_ggml_init>)

# ---- ggml, extracted ----
#
# The parts of ggml (MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d) the engine uses, in
# src/kernels/cpu/ggml and src/prefill/mmq: the reference quantizers and the format table, the CPU row dot
# products, and the prompt path's MMQ kernels.  Nothing is fetched at build time.
add_library(ggml_quants STATIC src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(ggml_quants PUBLIC include PRIVATE src/kernels/cpu/ggml)
set_target_properties(ggml_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
# The CPU dot products are built for AVX2 and for AVX-512, each with its own name for the table lookup;
# ggml_cpu_dispatch.cpp picks one at run time (cpu_avx512_ok / cpu_avx2_ok).
set(_ggml_dots_avx2_flags ${_isa_avx2_flags})
set(_ggml_dots_avx512_flags ${_isa_avx512_flags})
foreach(_isa avx2 avx512)
  add_library(ggml_dots_${_isa} OBJECT src/kernels/cpu/ggml/ggml_cpu_dots.c)
  target_include_directories(ggml_dots_${_isa} PRIVATE include src/kernels/cpu/ggml)
  target_compile_options(ggml_dots_${_isa} PRIVATE ${_ggml_dots_${_isa}_flags})
  target_compile_definitions(ggml_dots_${_isa} PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_${_isa}
                             ggml_vec_dot_mxfp8_q8_0=ggml_vec_dot_mxfp8_q8_0_${_isa}
                             ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_${_isa}
                             ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_${_isa}
                             ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_${_isa})
  set_target_properties(ggml_dots_${_isa} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
  # MXFP8 rows are a standalone Core TU with its own block layouts, built with the same ISA flags and symbol names.
  add_library(mxfp8_dots_${_isa} OBJECT src/kernels/cpu/mxfp8_dots.c)
  target_compile_options(mxfp8_dots_${_isa} PRIVATE ${_ggml_dots_${_isa}_flags})
  target_compile_definitions(mxfp8_dots_${_isa} PRIVATE
                             ggml_vec_dot_mxfp8_q8_0=ggml_vec_dot_mxfp8_q8_0_${_isa}
                             ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_${_isa}
                             ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_${_isa}
                             ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_${_isa})
  set_target_properties(mxfp8_dots_${_isa} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
endforeach()
# part of kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
# one-pass static linking has no cycle to resolve)
target_sources(kernels_cpu_ggml PRIVATE src/kernels/cpu/iq_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/nvfp4_avx2_vnni.cpp
                                         src/kernels/cpu/nvfp4_avx2_dpbusd.cpp
                                         src/kernels/cpu/mxfp4_avx2.cpp src/kernels/cpu/mxfp4_avx2_vnni.cpp
                                         src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/iq_avx2_vnni.cpp
                                         src/kernels/cpu/iq1_avx2.cpp
                                         src/kernels/cpu/kq_avx2.cpp
                                         src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp
                                         $<TARGET_OBJECTS:ggml_dots_avx2> $<TARGET_OBJECTS:ggml_dots_avx512>
                                         $<TARGET_OBJECTS:mxfp8_dots_avx2> $<TARGET_OBJECTS:mxfp8_dots_avx512>)
if(_moengine_have_plugin_exl3)
  target_sources(kernels_cpu_ggml PRIVATE src/kernels/cpu/exl3_cpu.cpp src/kernels/cpu/exl3_avx2.cpp
                                   src/kernels/cpu/exl3_avx512.cpp)
  target_compile_definitions(kernels_cpu_ggml PUBLIC MOENGINE_PLUGIN_EXL3=1)
endif()
# the i-quant rows also use BMI2 (pdep/pext for the sign masks; cpu_avx512_ok requires it).
set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
set_source_files_properties(src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                            "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/fp32_act_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/fp32_act_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/iq1_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with the AVX-VNNI instructions and BMI2 (pdep for the grid indices), called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/iq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with AVX-VNNI-INT8 (`vpdpbssd`), called only behind cpu_avxvnni_int8_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
# the same rows with AVX-VNNI (`vpdpbusd`), for the AVX2 CPUs without AVX-VNNI-INT8, called behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_dpbusd.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_mxfp8_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_act_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_act_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the router lookahead's AVX1 dot (called behind cpu_avx1_ok)
set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx1_flags}")
# the EXL3 experts' AVX2 and AVX-512 rows (called behind cpu_avx2_ok / cpu_avx512_ok)
if(_moengine_have_plugin_exl3)
  set_source_files_properties(src/kernels/cpu/exl3_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
  set_source_files_properties(src/kernels/cpu/exl3_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
endif()
target_link_libraries(kernels_cpu_ggml PUBLIC ggml_quants)
if(MOENGINE_ARM64)
  moengine_arm64_kernels_cpu()   # the NEON kernels in place of the x86 ones (cmake/arm64.cmake)
  # deferred to the end of this file, when every target and test exists: the x86 kernels' own tests are not built
  cmake_language(DEFER CALL moengine_arm64_disable avx_bench exl3_cpu_parity exl3_gpu_parity iq_avx2_test iq1_avx2_test iq_avx512_test nvfp4_cpu_rows_test kq_cpu_rows_test router_dot_parity)
endif()
# MMQ (ggml-cuda) for the prompt path's experts: the kernel, one instance per format the packs use, and the
# activation quantizer; mmq_host.cu holds its few host symbols
# Legacy GGML/IQ/K-quant MMQ instances are quarantined behind MOENGINE_PLUGINS (gguf/basalt) (#64).
# Core builds compile only Blackwell-native FP4 (nvfp4, mxfp4) + q8_0 (drafter).
set(_moengine_legacy_mmq OFF)
foreach(_p IN LISTS MOENGINE_PLUGINS)
  if(_p STREQUAL "gguf" OR _p STREQUAL "basalt")
    set(_moengine_legacy_mmq ON)
  endif()
endforeach()
set(_mmq_types mxfp4 q8_0 nvfp4)
if(_moengine_legacy_mmq)
  list(APPEND _mmq_types q2_0 iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q5_0 q5_1 q2_k q3_k q4_k q5_k q6_k)
endif()
# the Q2_0 pack's prompt experts on the engine's own int8 kernels (moe_fused.cu)
set(_mmq_fast_srcs src/prefill/moe_mmq.cu
            src/prefill/mmq/mmq_host.cu src/prefill/mmq/quantize.cu)
# q8_0: the drafter's matrices
foreach(_t IN LISTS _mmq_types)
  list(APPEND _mmq_fast_srcs src/prefill/mmq/instances/mmq_${_t}.cu)
endforeach()
add_library(mmq STATIC ${_mmq_fast_srcs} src/prefill/mmq/quantize_swiglu.cu)
if(_moengine_legacy_mmq)
  target_compile_definitions(mmq PRIVATE MOENGINE_LEGACY_MMQ=1)
endif()
target_include_directories(mmq PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
target_link_libraries(mmq PUBLIC ggml_quants core ${_gpu_runtime_target})
# multi-GPU: a second card's share of a prompt chunk's routed experts, on the MMQ products
add_library(peer_share STATIC src/prefill/peer_share.cpp)
target_include_directories(peer_share PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(peer_share PUBLIC mmq kernels ${_gpu_runtime_target})
# a prompt chunk's products against FP8 E4M3 weights on the FP8 tensor cores (W8A8)
add_library(prefill_fp8 STATIC src/prefill/fp8_gemm.cu)
set_target_properties(prefill_fp8 PROPERTIES CUDA_ARCHITECTURES ${MOENGINE_CUDA_ARCH_A})   # the block-scaled mma
target_include_directories(prefill_fp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp8 PUBLIC core ${_gpu_runtime_target})
# a decode window's products against FP8 and NVFP4 matrices (the NVFP4 codes convert with sm_120a instructions)
add_library(window_gemm STATIC src/kernels/cuda/window_gemm.cu src/kernels/cuda/window_gemm_f8.cu
                               src/kernels/cuda/window_gemm_nvfp4.cu)
set_target_properties(window_gemm PROPERTIES CUDA_ARCHITECTURES ${MOENGINE_CUDA_ARCH_A})
target_include_directories(window_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(window_gemm PUBLIC core ${_gpu_runtime_target})
add_library(prefill_fp4 STATIC src/prefill/moe_fp4.cu src/prefill/fp4_dense.cu)
set_target_properties(prefill_fp4 PROPERTIES CUDA_ARCHITECTURES ${MOENGINE_CUDA_ARCH_A})
target_include_directories(prefill_fp4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# no MMQ dependency: the FP4 kernels are self-contained and only their parity test uses mmq
target_link_libraries(prefill_fp4 PUBLIC core ${_gpu_runtime_target})
add_library(prefill_mxfp8 STATIC src/prefill/moe_mxfp8.cu)
set_target_properties(prefill_mxfp8 PROPERTIES CUDA_ARCHITECTURES ${MOENGINE_CUDA_ARCH_A})
target_include_directories(prefill_mxfp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_mxfp8 PUBLIC core ${_gpu_runtime_target})
add_library(prefill_q8 STATIC src/prefill/q8_gemm.cu)
set_target_properties(prefill_q8 PROPERTIES CUDA_ARCHITECTURES ${MOENGINE_CUDA_ARCH_A})
target_include_directories(prefill_q8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_q8 PUBLIC core ${_gpu_runtime_target})
# The dense Blackwell backend: hybrid layers (gated attention / GDN), dense SwiGLU FFNs, a block drafter and
# model-agnostic session serving. Models convert their checkpoint into Geometry/Weights and link this library.
add_library(dense_core STATIC
  src/dense/model.cpp
  src/dense/session.cpp
  src/dense/forward.cpp
  src/dense/stage.cpp
  src/dense/lora.cpp
  src/dense/lora_kernels.cu)
target_include_directories(dense_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(dense_core PUBLIC core model model_file artifact kernels kernels_cpu_native window_gemm prefill_fp8 prefill_fp4 prefill_mxfp8 tiers vision_core vision_cuda moengine_plugins_gpu ${_gpu_runtime_target} ${_gpu_blas_target})
