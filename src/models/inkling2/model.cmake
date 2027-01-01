# src/models/inkling2/model.cmake - Inkling 2 Mini direct .safetensors model adapter, Blackwell kernels, and tests.

add_library(inkling2_kernels STATIC
  src/models/inkling2/kernels/inkling2_ops.cu
  src/models/inkling2/kernels/doorbell.cu
  src/models/inkling2/kernels/inkling2_attn.cu
  src/models/inkling2/kernels/dspark.cu
  src/models/inkling2/kernels/vision.cu)
target_include_directories(inkling2_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(inkling2_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_inkling2 STATIC
  src/models/inkling2/adapter.cpp
  src/models/inkling2/meta.cpp
  src/models/inkling2/direct_checkpoint.cpp
  src/models/inkling2/dspark.cpp
  src/models/inkling2/model.cpp
  src/models/inkling2/session_init.cpp
  src/models/inkling2/session_kv.cpp
  src/models/inkling2/session_moe.cpp
  src/models/inkling2/session_forward.cpp
  src/models/inkling2/session_spec.cpp
  src/models/inkling2/vision.cpp
  src/models/inkling2/pretok_inkling2.cpp)
target_include_directories(model_inkling2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_inkling2 PUBLIC artifact model tokenizer engine_session vision_core inkling2_kernels kernels kernels_cpu_native prefill_fp4 prefill_mxfp8 core moengine_safetensors ${_gpu_runtime_target} ${_gpu_blas_target})

if(BUILD_TESTING)
  add_executable(inkling2_direct_test tests/models/inkling2/inkling2_direct_test.cpp
    src/models/inkling2/meta.cpp
    src/models/inkling2/direct_checkpoint.cpp
    src/models/inkling2/pretok_inkling2.cpp
    src/program/tokenizer/pretok_cased.cpp
    src/program/tokenizer/unicode_flags.cpp)
  target_include_directories(inkling2_direct_test PRIVATE include src)
  target_link_libraries(inkling2_direct_test PRIVATE moengine_safetensors model_file platform warnings)
  moengine_cpu_test(NAME inkling2_direct_test COMMAND inkling2_direct_test)
  set_tests_properties(inkling2_direct_test PROPERTIES TIMEOUT 120)

  add_executable(inkling2_kernels_parity tests/models/inkling2/inkling2_kernels_parity.cpp)
  target_include_directories(inkling2_kernels_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(inkling2_kernels_parity PRIVATE inkling2_kernels kernels ${_gpu_runtime_target} warnings)
  moengine_gpu_test(NAME inkling2_kernels_parity COMMAND inkling2_kernels_parity)
  set_tests_properties(inkling2_kernels_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(inkling2_dspark_parity tests/models/inkling2/inkling2_dspark_parity.cpp)
  target_include_directories(inkling2_dspark_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(inkling2_dspark_parity PRIVATE inkling2_kernels ${_gpu_runtime_target} warnings)
  moengine_gpu_test(NAME inkling2_dspark_parity COMMAND inkling2_dspark_parity)
  set_tests_properties(inkling2_dspark_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(inkling2_vision_parity tests/models/inkling2/inkling2_vision_parity.cpp)
  target_include_directories(inkling2_vision_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(inkling2_vision_parity PRIVATE inkling2_kernels ${_gpu_runtime_target} warnings)
  moengine_gpu_test(NAME inkling2_vision_parity COMMAND inkling2_vision_parity)
  set_tests_properties(inkling2_vision_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
