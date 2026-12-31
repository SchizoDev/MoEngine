# plugins/basalt_speed/CMakeLists.txt - Roofline-verified opt-in TransformPluginVTable v2 plugin.
# Authored by Gemini (Antigravity).

set(_basalt_speed_sources
  basalt_speed_plugin.cpp
)
if(_gpu_runtime_target)
  list(APPEND _basalt_speed_sources kernels/basalt_speed_kernels.cu)
endif()

add_library(moengine_plugin_basalt_speed STATIC ${_basalt_speed_sources})
target_include_directories(moengine_plugin_basalt_speed PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_gpu_include_directories}
)
target_link_libraries(moengine_plugin_basalt_speed PRIVATE warnings ${_gpu_runtime_target})
if(_gpu_runtime_target)
  target_compile_definitions(moengine_plugin_basalt_speed PRIVATE MOENGINE_BASALT_SPEED_HAS_CUDA=1)
endif()

# Also build a runtime-loadable shared object (`--plugin libmoengine_basalt_speed.so`).
add_library(moengine_basalt_speed_shared SHARED ${_basalt_speed_sources})
set_target_properties(moengine_basalt_speed_shared PROPERTIES
  OUTPUT_NAME "moengine_basalt_speed"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
)
target_include_directories(moengine_basalt_speed_shared PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_gpu_include_directories}
)
target_link_libraries(moengine_basalt_speed_shared PRIVATE warnings ${_gpu_runtime_target})
if(_gpu_runtime_target)
  target_compile_definitions(moengine_basalt_speed_shared PRIVATE MOENGINE_BASALT_SPEED_HAS_CUDA=1)
endif()

if(BUILD_TESTING)
  add_executable(plugin_basalt_speed_test basalt_speed_plugin_test.cpp)
  target_include_directories(plugin_basalt_speed_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(plugin_basalt_speed_test PRIVATE moengine_plugin_basalt_speed warnings)
  if(COMMAND moengine_cpu_test)
    moengine_cpu_test(NAME plugin_basalt_speed_test COMMAND plugin_basalt_speed_test)
  else()
    add_test(NAME plugin_basalt_speed_test COMMAND plugin_basalt_speed_test)
  endif()
  set_tests_properties(plugin_basalt_speed_test PROPERTIES TIMEOUT 60)
endif()
