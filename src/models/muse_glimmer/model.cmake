# src/models/muse_glimmer/model.cmake - Muse Glimmer dense model adapter, vision kernel, and unit tests.

add_library(model_muse_glimmer STATIC
  src/models/muse_glimmer/adapter.cpp
  src/models/muse_glimmer/model.cpp
  src/models/muse_glimmer/pretok_muse.cpp
  src/models/muse_glimmer/vision.cpp
  src/models/muse_glimmer/kernels/vision.cu)
target_include_directories(model_muse_glimmer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_muse_glimmer PUBLIC artifact model tokenizer dense_core moengine_safetensors moengine_plugins_gpu core vision_core ${_gpu_runtime_target} ${_gpu_blas_target})

if(BUILD_TESTING)
  add_executable(muse_glimmer_vision_test tests/models/muse_glimmer/vision_test.cpp)
  target_include_directories(muse_glimmer_vision_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(muse_glimmer_vision_test PRIVATE warnings)
  moengine_cpu_test(NAME muse_glimmer_vision_test COMMAND muse_glimmer_vision_test)
  set_tests_properties(muse_glimmer_vision_test PROPERTIES TIMEOUT 60)
endif()
