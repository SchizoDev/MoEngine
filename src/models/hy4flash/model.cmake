# src/models/hy4flash/model.cmake - Hy4.1-flash model adapter, Blackwell kernels, and unit/parity tests.

add_library(hy4flash_kernels STATIC
  src/models/hy4flash/kernels/hy4_kernels.cu)
target_include_directories(hy4flash_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(hy4flash_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_hy4flash STATIC
  src/models/hy4flash/adapter.cpp
  src/models/hy4flash/meta.cpp
  src/models/hy4flash/direct_checkpoint.cpp
  src/models/hy4flash/engram.cpp
  src/models/hy4flash/model.cpp
  src/models/hy4flash/session_init.cpp
  src/models/hy4flash/session_kv.cpp
  src/models/hy4flash/session_moe.cpp
  src/models/hy4flash/session_graph.cpp
  src/models/hy4flash/session_forward.cpp
  src/models/hy4flash/session_spec.cpp
  src/models/hy4flash/pretok_hy4.cpp
  src/models/hy4flash/vision.cpp)
target_include_directories(model_hy4flash PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_hy4flash PUBLIC artifact model tokenizer engine_session hy4flash_kernels kernels kernels_cpu_native prefill_fp4 core moengine_safetensors vision_core vision_cuda ${_gpu_runtime_target} ${_gpu_blas_target})

if(BUILD_TESTING)
  add_executable(hy4flash_direct_test tests/models/hy4flash/hy4flash_direct_test.cpp
    src/models/hy4flash/meta.cpp
    src/models/hy4flash/direct_checkpoint.cpp
    src/models/hy4flash/engram.cpp
    src/models/hy4flash/pretok_hy4.cpp
    src/ngram/ple_reader.cpp
    src/program/tokenizer/unicode_flags.cpp)
  target_include_directories(hy4flash_direct_test PRIVATE include src)
  target_link_libraries(hy4flash_direct_test PRIVATE moengine_safetensors model_file platform warnings)
  moengine_cpu_test(NAME hy4flash_direct_test COMMAND hy4flash_direct_test)
  set_tests_properties(hy4flash_direct_test PROPERTIES TIMEOUT 120)

  # direct `.safetensors` vit.* -> in-memory hy_v4_flash projector + shared CPU encoder (no model file, CPU only)
  add_executable(hy4flash_vision_test tests/models/hy4flash/hy4flash_vision_test.cpp
    src/models/hy4flash/vision.cpp)
  target_include_directories(hy4flash_vision_test PRIVATE include src)
  target_link_libraries(hy4flash_vision_test PRIVATE vision_core moengine_safetensors warnings)
  moengine_cpu_test(NAME hy4flash_vision_test COMMAND hy4flash_vision_test)
  set_tests_properties(hy4flash_vision_test PROPERTIES TIMEOUT 120)

  add_executable(hy4flash_vision_cuda_test tests/models/hy4flash/hy4flash_vision_test.cpp
    src/models/hy4flash/vision.cpp)
  target_compile_definitions(hy4flash_vision_cuda_test PRIVATE MOENGINE_HY4_VISION_TEST_CUDA=1)
  target_include_directories(hy4flash_vision_cuda_test PRIVATE include src ${_gpu_include_directories})
  target_link_libraries(hy4flash_vision_cuda_test PRIVATE vision_cuda vision_core moengine_safetensors ${_gpu_runtime_target} warnings)
  moengine_gpu_test(NAME hy4flash_vision_cuda_test COMMAND hy4flash_vision_cuda_test)
  set_tests_properties(hy4flash_vision_cuda_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

  add_executable(hy4flash_kernels_parity tests/models/hy4flash/hy4flash_kernels_parity.cpp)
  target_include_directories(hy4flash_kernels_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(hy4flash_kernels_parity PRIVATE hy4flash_kernels kernels ${_gpu_runtime_target} warnings)
  moengine_gpu_test(NAME hy4flash_kernels_parity COMMAND hy4flash_kernels_parity)
  set_tests_properties(hy4flash_kernels_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
