# src/models/qwen4exp/model.cmake - self-contained Qwen4 (qwen4exp) kernels, engine, prefill, adapter, and CPU tests.
# Built with standard IEEE CUDA arithmetic (no global --use_fast_math).

add_library(model_qwen4exp_kernels STATIC
  src/models/qwen4exp/kernels/ngram.cpp
  src/models/qwen4exp/kernels/dec_moe.cu
  src/models/qwen4exp/kernels/dec_moe_peer_q0_m0.cu
  src/models/qwen4exp/kernels/dec_moe_peer_q0_m1.cu
  src/models/qwen4exp/kernels/dec_moe_peer_q1_m0.cu
  src/models/qwen4exp/kernels/dec_moe_peer_q1_m1.cu
  src/models/qwen4exp/kernels/s_gemv.cu
  src/models/qwen4exp/kernels/router_top10.cu
  src/models/qwen4exp/kernels/rope.cu
  src/models/qwen4exp/kernels/s2_gemv_q8.cu
  src/models/qwen4exp/kernels/s2_expert_grouped.cu
  src/models/qwen4exp/kernels/shared_expert.cu
  src/models/qwen4exp/kernels/gr.cu
  src/models/qwen4exp/kernels/gdn.cu
  src/models/qwen4exp/kernels/qsa.cu
  src/models/qwen4exp/kernels/native_gr_norm.cu
  src/models/qwen4exp/kernels/native_moe.cu
  src/models/qwen4exp/kernels/native_gdn.cu
  src/models/qwen4exp/kernels/native_gr_postops.cu
  src/models/qwen4exp/kernels/native_router.cu
  src/models/qwen4exp/kernels/native_gdn_preprocess.cu
  src/models/qwen4exp/kernels/native_qsa.cu
  src/models/qwen4exp/kernels/native_rope.cu
  src/models/qwen4exp/kernels/native_ple_postops.cu
  src/models/qwen4exp/kernels/native_qsa_indexer.cu
  src/models/qwen4exp/kernels/ple.cu
  src/models/qwen4exp/kernels/kv_q8.cu
  src/models/qwen4exp/kernels/kv_k8v5.cu
  src/models/qwen4exp/kernels/kv_stream.cu
  src/models/qwen4exp/kernels/kv_q4.cu
  src/models/qwen4exp/kernels/fused_gr.cu
  src/models/qwen4exp/kernels/cvec.cu
  src/models/qwen4exp/kernels/slot_modifiers.cu
  src/models/qwen4exp/kernels/qsa_decode_attn.cu
  src/models/qwen4exp/kernels/qsa_dec_attn.cu
  src/models/qwen4exp/kernels/qsa_dec_fused.cu
  src/models/qwen4exp/kernels/qsa_prompt_attn.cu
  src/models/qwen4exp/kernels/fused_gdn.cu
  src/models/qwen4exp/kernels/qsa_select.cu
  src/models/qwen4exp/kernels/qsa_select_wide.cu
  src/models/qwen4exp/kernels/verify_kernels.cu
  src/models/qwen4exp/kernels/dense_tc.cu
  src/models/qwen4exp/kernels/mid_chain.cu
  src/models/qwen4exp/kernels/mid_chain_a3b.cu
  src/models/qwen4exp/kernels/qsa_mid.cu
  src/models/qwen4exp/kernels/hc_fused.cu
  src/models/qwen4exp/kernels/hc_fused_a3b.cu
)
target_link_libraries(model_qwen4exp_kernels PUBLIC artifact kernels kernels_cpu moengine_slot_modifiers)

add_library(model_qwen4exp_engine STATIC
  src/models/qwen4exp/kv_hybrid.cpp
  src/models/qwen4exp/decode/layer.cpp
  src/models/qwen4exp/decode/expert_dispatch.cpp
  src/models/qwen4exp/decode/session.cpp
  src/models/qwen4exp/decode/kv_arena.cpp
  src/models/qwen4exp/decode/layout.cpp
  src/models/qwen4exp/decode/native_head.cpp
  src/models/qwen4exp/decode/native_dense.cpp
  src/models/qwen4exp/decode/verify/batch_capture.cpp
  src/models/qwen4exp/decode/verify/batch_execution.cpp
  src/models/qwen4exp/decode/verify/batch_sessions.cpp
  src/models/qwen4exp/decode/verify/capture.cpp
  src/models/qwen4exp/decode/verify/commit.cpp
  src/models/qwen4exp/decode/verify/cpu_warm.cpp
  src/models/qwen4exp/decode/verify/diagnostics.cpp
  src/models/qwen4exp/decode/verify/execution.cpp
  src/models/qwen4exp/decode/verify/expert_execution.cpp
  src/models/qwen4exp/decode/verify/expert_plan.cpp
  src/models/qwen4exp/decode/verify/expert_resources.cpp
  src/models/qwen4exp/decode/verify/gdn_split.cpp
  src/models/qwen4exp/decode/verify/head_split.cpp
  src/models/qwen4exp/decode/verify/lifecycle.cpp
  src/models/qwen4exp/decode/verify/pipeline.cpp
  src/models/qwen4exp/decode/verify/profile.cpp
  src/models/qwen4exp/decode/verify/projection.cpp
  src/models/qwen4exp/decode/verify/record.cpp
  src/models/qwen4exp/decode/verify/record_gdn.cpp
  src/models/qwen4exp/decode/verify/record_head.cpp
  src/models/qwen4exp/decode/verify/record_inputs.cpp
  src/models/qwen4exp/decode/verify/record_layer.cpp
  src/models/qwen4exp/decode/verify/record_moe.cpp
  src/models/qwen4exp/decode/verify/record_qsa.cpp
  src/models/qwen4exp/decode/verify/sampling.cpp
  src/models/qwen4exp/decode/mtp/helpers.cpp
  src/models/qwen4exp/decode/mtp/lifecycle.cpp
  src/models/qwen4exp/decode/mtp/tensors.cpp
  src/models/qwen4exp/decode/mtp/load.cpp
  src/models/qwen4exp/decode/mtp/head.cpp
  src/models/qwen4exp/decode/mtp/forward.cpp
  src/models/qwen4exp/decode/mtp/graphs.cpp
  src/models/qwen4exp/decode/mtp/branches.cpp
  src/models/qwen4exp/decode/mtp/conditional.cpp
  src/models/qwen4exp/decode/mtp/prefill.cpp
  src/models/qwen4exp/decode/dflash2.cpp
  src/models/qwen4exp/decode/mtp/context.cpp
  src/models/qwen4exp/decode/mtp/draft.cpp
  src/models/qwen4exp/decode/mtp/stores.cpp
  src/models/qwen4exp/decode/mtp/batching.cpp
  src/models/qwen4exp/conversation/conversation_snapshot.cpp
  src/models/qwen4exp/conversation/conversation_state.cpp)
target_include_directories(model_qwen4exp_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model_qwen4exp_engine PUBLIC artifact core model tiers model_qwen4exp_kernels kernels_cpu window_gemm spec_dflash2 ${_gpu_runtime_target})

add_library(model_qwen4exp_moe_fused STATIC
  src/models/qwen4exp/prefill/moe_fused.cu
  src/models/qwen4exp/prefill/moe_fused_iq.cu)
target_include_directories(model_qwen4exp_moe_fused PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(model_qwen4exp_moe_fused PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
target_link_libraries(model_qwen4exp_moe_fused PUBLIC mmq ${_gpu_runtime_target})

add_library(model_qwen4exp_prefill STATIC
  src/models/qwen4exp/prefill/gemm.cu
  src/models/qwen4exp/prefill/kernels.cu
  src/models/qwen4exp/prefill/lifecycle.cpp
  src/models/qwen4exp/prefill/layout.cpp
  src/models/qwen4exp/prefill/projection.cpp
  src/models/qwen4exp/prefill/draft_kv.cpp
  src/models/qwen4exp/prefill/peer.cpp
  src/models/qwen4exp/prefill/pipeline.cpp
  src/models/qwen4exp/prefill/statistics.cpp
  src/models/qwen4exp/prefill/run.cpp
  src/models/qwen4exp/prefill/inputs.cpp
  src/models/qwen4exp/prefill/ple.cpp
  src/models/qwen4exp/prefill/stream.cpp
  src/models/qwen4exp/prefill/ahead.cpp
  src/models/qwen4exp/prefill/layer.cpp
  src/models/qwen4exp/prefill/gdn.cpp
  src/models/qwen4exp/prefill/qsa.cpp
  src/models/qwen4exp/prefill/shared_expert.cpp
  src/models/qwen4exp/prefill/routing.cpp
  src/models/qwen4exp/prefill/cpu_experts.cpp
  src/models/qwen4exp/prefill/experts.cpp
  src/models/qwen4exp/prefill/expert_fused.cpp
  src/models/qwen4exp/prefill/expert_mmq.cpp
  src/models/qwen4exp/prefill/expert_fp4.cpp
  src/models/qwen4exp/prefill/expert_mx8.cpp
  src/models/qwen4exp/prefill/expert_fp16.cpp
  src/models/qwen4exp/prefill/peer_experts.cpp
  src/models/qwen4exp/prefill/expert_stream.cpp
  src/models/qwen4exp/prefill/combine.cpp
  src/models/qwen4exp/prefill/handoff.cpp)
target_include_directories(model_qwen4exp_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(model_qwen4exp_prefill PUBLIC artifact model_qwen4exp_engine model_qwen4exp_moe_fused mmq peer_share prefill_fp4 prefill_mxfp8 prefill_fp8 ${_gpu_blas_target} CUDA::cublasLt ${_gpu_runtime_target})

add_library(model_qwen4exp STATIC
  src/models/qwen4exp/adapter.cpp
  src/models/qwen4exp/flags.cpp
  src/models/qwen4exp/load/engine_local.cpp
  src/models/qwen4exp/load/peers.cpp
  src/models/qwen4exp/load/split.cpp
  src/models/qwen4exp/serve/probe_peer.cpp
  src/models/qwen4exp/load/helpers.cpp
  src/models/qwen4exp/load/model.cpp
  src/models/qwen4exp/load/safetensors_source.cpp
  src/models/qwen4exp/load/layer_plan.cpp
  src/models/qwen4exp/load/weights.cpp
  src/models/qwen4exp/load/vision.cpp
  src/models/qwen4exp/load/sessions.cpp
  src/models/qwen4exp/load/sources.cpp
  src/models/qwen4exp/load/cache_size.cpp
  src/models/qwen4exp/load/cache_fill.cpp
  src/models/qwen4exp/load/token_path.cpp
  src/models/qwen4exp/load/resident_plan.cpp
  src/models/qwen4exp/load/resident_load.cpp
  src/models/qwen4exp/load/prompt_split.cpp
  src/models/qwen4exp/load/dispatch.cpp
  src/models/qwen4exp/load/prefill.cpp
  src/models/qwen4exp/load/decode.cpp
  src/models/qwen4exp/serve/batch.cpp
  src/models/qwen4exp/serve/qfn_commands.cpp
  src/models/qwen4exp/serve/kv.cpp
  src/models/qwen4exp/serve/loans.cpp
  src/models/qwen4exp/serve/loan_moves.cpp
  src/models/qwen4exp/serve/memory.cpp
  src/models/qwen4exp/serve/prompt.cpp
  src/models/qwen4exp/serve/prompt_split.cpp
  src/models/qwen4exp/serve/qfn_session.cpp
  src/models/qwen4exp/serve/qfn_modifiers.cpp
  src/models/qwen4exp/serve/qfn_slots.cpp
  src/models/qwen4exp/serve/qfn_read.cpp
  src/models/qwen4exp/serve/qfn_serve.cpp
  src/models/qwen4exp/serve/qfn_solo.cpp
  src/models/qwen4exp/serve/qfn_vision.cpp
  src/models/qwen4exp/serve/tier_profile.cpp
  src/models/qwen4exp/serve/tiers.cpp
  src/models/qwen4exp/serve/verify.cpp
  src/models/qwen4exp/measure/gpu_modes.cpp
  src/models/qwen4exp/measure/dump_set.cpp
  src/models/qwen4exp/cli/options.cpp
  src/models/qwen4exp/cli/control_vectors.cpp
  src/models/qwen4exp/cli/report.cpp
  src/models/qwen4exp/load/direct_meta.cpp
  src/models/qwen4exp/load/direct_dense.cpp
  src/models/qwen4exp/load/direct_experts.cpp
  src/models/qwen4exp/load/direct_dflash2.cpp
  src/models/qwen4exp/load/direct_ple.cpp
  src/models/qwen4exp/load/direct_vision.cpp
  src/models/qwen4exp/load/direct_checkpoint.cpp
  src/models/qwen4exp/load/qfn_run.cpp)
target_include_directories(model_qwen4exp PRIVATE ${_gpu_include_directories})
target_include_directories(model_qwen4exp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
if(_moengine_legacy_mmq)
  target_compile_definitions(model_qwen4exp PRIVATE MOENGINE_LEGACY_MMQ=1)
endif()
target_link_libraries(model_qwen4exp PUBLIC artifact model tokenizer serve_shared model_qwen4exp_engine engine_session grammar model_qwen4exp_prefill spec spec_dflash2_host moengine_safetensors vision_cuda ${_gpu_runtime_target})

if(BUILD_TESTING)
  # which --kv formats run with batch slots, and the refusal for the rest (host only)
  add_executable(qwen4exp_kv_batch_test tests/models/qwen4exp/cli/kv_batch_test.cpp)
  target_include_directories(qwen4exp_kv_batch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_kv_batch_test PRIVATE warnings)
  moengine_cpu_test(NAME qwen4exp_kv_batch_test COMMAND qwen4exp_kv_batch_test)
  # the `--kv-hybrid` spec: its per-layer plan, the negative ordinals, the byte budget and the refusals (host only)
  add_executable(qwen4exp_kv_hybrid_test tests/models/qwen4exp/kv_hybrid_test.cpp src/models/qwen4exp/kv_hybrid.cpp)
  target_include_directories(qwen4exp_kv_hybrid_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_kv_hybrid_test PRIVATE warnings)
  moengine_cpu_test(NAME qwen4exp_kv_hybrid_test COMMAND qwen4exp_kv_hybrid_test)
  # the geometry a pack's metadata states: the two shapes, the refusals and the knobs (host only)
  add_executable(qwen4exp_meta_test tests/models/qwen4exp/meta_test.cpp)
  target_include_directories(qwen4exp_meta_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_meta_test PRIVATE artifact warnings)
  moengine_cpu_test(NAME qwen4exp_meta_test COMMAND qwen4exp_meta_test)
  # what the DFlash 2 loader accepts from a pack: tensor spans and the shapes it rounds (host only)
  add_executable(qwen4exp_dflash2_checks_test tests/models/qwen4exp/dflash2_checks_test.cpp)
  target_include_directories(qwen4exp_dflash2_checks_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_dflash2_checks_test PRIVATE model_file artifact warnings)
  moengine_cpu_test(NAME qwen4exp_dflash2_checks_test COMMAND qwen4exp_dflash2_checks_test)
  # --disable-mtp and the 16g profile: no drafter is loaded, the verify window stays what the start asked for (host only)
  add_executable(qwen4exp_flags_test tests/models/qwen4exp/flags_test.cpp src/models/qwen4exp/flags.cpp
                 src/model/rope_flags.cpp src/model/ple_flags.cpp)
  target_include_directories(qwen4exp_flags_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_flags_test PRIVATE artifact warnings)
  moengine_cpu_test(NAME qwen4exp_flags_test COMMAND qwen4exp_flags_test)
  # #1540 / #1566: the hc read writes clear the MoE combine inputs and a batch window rooms its graph after the choice
  # can flip (host only)
  add_executable(qwen4exp_correctness_test tests/models/qwen4exp/correctness_test.cpp)
  target_include_directories(qwen4exp_correctness_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_correctness_test PRIVATE warnings)
  moengine_cpu_test(NAME qwen4exp_correctness_test COMMAND qwen4exp_correctness_test)
endif()
