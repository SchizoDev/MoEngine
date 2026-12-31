# src/models/nemochonk/model.cmake - NemoChonk model adapter, Blackwell kernels, and unit/parity tests.

add_library(nemochonk_kernels STATIC
  src/models/nemochonk/kernels/nemochonk_kernels.cu
  src/models/nemochonk/kernels/gdp_kernels.cu
  src/models/nemochonk/kernels/dsa_kernels.cu
  src/models/nemochonk/kernels/vision.cu)
target_include_directories(nemochonk_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(nemochonk_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_nemochonk STATIC
  src/models/nemochonk/adapter.cpp
  src/models/nemochonk/dflash2.cpp
  src/models/nemochonk/model.cpp
  src/models/nemochonk/session_init.cpp
  src/models/nemochonk/session_dense_moe.cpp
  src/models/nemochonk/session_kv.cpp
  src/models/nemochonk/session_forward.cpp
  src/models/nemochonk/session_batch.cpp
  src/models/nemochonk/session_spec.cpp
  src/models/nemochonk/vision.cpp
  src/models/nemochonk/pretok_nemochonk.cpp
  src/models/nemochonk/load/direct_meta.cpp
  src/models/nemochonk/load/direct_experts.cpp
  src/models/nemochonk/load/direct_checkpoint.cpp)
target_include_directories(model_nemochonk PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_nemochonk PUBLIC artifact model tokenizer engine_session nemochonk_kernels kernels kernels_cpu_native window_gemm prefill_fp4 prefill_mxfp8 core
  spec_dflash2 spec_dflash2_host moengine_safetensors moengine_plugins_gpu vision_core ${_gpu_runtime_target} ${_gpu_blas_target})

if(BUILD_TESTING)
  add_executable(dsa_kernels_parity tests/models/nemochonk/dsa_kernels_parity.cpp)
  target_include_directories(dsa_kernels_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(dsa_kernels_parity PRIVATE nemochonk_kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME dsa_kernels_parity COMMAND dsa_kernels_parity)
  set_tests_properties(dsa_kernels_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(nemochonk_direct_test tests/nemochonk_direct_test.cpp
    src/models/nemochonk/load/direct_meta.cpp
    src/models/nemochonk/load/direct_experts.cpp
    src/models/nemochonk/load/direct_checkpoint.cpp
    src/models/nemochonk/pretok_nemochonk.cpp
    src/program/tokenizer/pretok_cased.cpp
    src/program/tokenizer/unicode_flags.cpp)
  target_include_directories(nemochonk_direct_test PRIVATE include src)
  target_link_libraries(nemochonk_direct_test PRIVATE spec_dflash2_host moengine_safetensors model_file platform warnings)
  moengine_cpu_test(NAME nemochonk_direct_test COMMAND nemochonk_direct_test)
  set_tests_properties(nemochonk_direct_test PROPERTIES TIMEOUT 120)

  add_executable(nemochonk_dflash2_direct_test tests/models/nemochonk/dflash2_direct_test.cpp)
  target_include_directories(nemochonk_dflash2_direct_test PRIVATE include src)
  target_link_libraries(nemochonk_dflash2_direct_test PRIVATE model_nemochonk spec_dflash2_host moengine_safetensors model_file platform warnings)
  moengine_cpu_test(NAME nemochonk_dflash2_direct_test COMMAND nemochonk_dflash2_direct_test)
  set_tests_properties(nemochonk_dflash2_direct_test PROPERTIES TIMEOUT 120)

  add_executable(nemochonk_pretok_test tests/models/nemochonk/pretok_nemochonk_test.cpp
    src/models/nemochonk/pretok_nemochonk.cpp
    src/program/tokenizer/pretok_cased.cpp
    src/program/tokenizer/unicode_flags.cpp)
  target_include_directories(nemochonk_pretok_test PRIVATE include src)
  target_link_libraries(nemochonk_pretok_test PRIVATE warnings)
  moengine_cpu_test(NAME nemochonk_pretok_test COMMAND nemochonk_pretok_test)
  set_tests_properties(nemochonk_pretok_test PROPERTIES TIMEOUT 60)

  add_executable(nemochonk_vision_test src/models/nemochonk/vision_test.cpp)
  target_include_directories(nemochonk_vision_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(nemochonk_vision_test PRIVATE model_nemochonk)
  moengine_cpu_test(NAME nemochonk_vision_test COMMAND nemochonk_vision_test)
  set_tests_properties(nemochonk_vision_test PROPERTIES TIMEOUT 60)

  add_executable(gdp_kernels_parity tests/models/nemochonk/gdp_kernels_parity.cpp)
  target_include_directories(gdp_kernels_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(gdp_kernels_parity PRIVATE nemochonk_kernels ${_gpu_runtime_target})
  moengine_gpu_test(NAME gdp_kernels_parity COMMAND gdp_kernels_parity)
  set_tests_properties(gdp_kernels_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(nemochonk_expert_parity_test tests/models/nemochonk/nemochonk_expert_parity_test.cpp)
  target_include_directories(nemochonk_expert_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(nemochonk_expert_parity_test PRIVATE nemochonk_kernels kernels kernels_cpu ${_gpu_runtime_target} warnings)
  moengine_gpu_test(NAME nemochonk_expert_parity_test COMMAND nemochonk_expert_parity_test)
  set_tests_properties(nemochonk_expert_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(tekken_loader_test tests/tekken_loader_test.cpp)
  target_include_directories(tekken_loader_test PRIVATE include src)
  target_link_libraries(tekken_loader_test PRIVATE moengine_safetensors model_file platform warnings)
  moengine_cpu_test(NAME tekken_loader_test COMMAND tekken_loader_test)
  set_tests_properties(tekken_loader_test PROPERTIES TIMEOUT 60)
endif()
