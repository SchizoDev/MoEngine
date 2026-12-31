# Format plugins compiled into the binary (opt-in through MOENGINE_PLUGINS).
# Adding a compile-time plugin requires zero Core C++ edits: create plugins/<name>/CMakeLists.txt defining static
# library target `moengine_plugin_<name>` that exports `extern "C" const FormatPluginVTable* moengine_format_plugin_<name>(void)`,
# then build with `-DMOENGINE_PLUGINS=<name>` (or a semicolon-separated list).

set(MOENGINE_PLUGINS "" CACHE STRING "Semicolon-separated format plugins to build from plugins/")
set(_moengine_plugins "${MOENGINE_PLUGINS}")
if(_moengine_plugins)
  list(REMOVE_DUPLICATES _moengine_plugins)
endif()

set(_moengine_have_plugin_gguf OFF)
set(_moengine_have_plugin_exl3 OFF)
set(_moengine_have_plugin_basalt OFF)

set(_moengine_plugin_registrations "")
foreach(_p IN LISTS _moengine_plugins)
  if(NOT _p MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
    message(FATAL_ERROR "MOENGINE_PLUGINS name '${_p}' is not a valid C identifier")
  endif()
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/plugins/${_p}/CMakeLists.txt")
    message(FATAL_ERROR "MOENGINE_PLUGINS names '${_p}' but plugins/${_p}/CMakeLists.txt does not exist")
  endif()
  if(_p STREQUAL "gguf")
    set(_moengine_have_plugin_gguf ON)
  elseif(_p STREQUAL "exl3")
    set(_moengine_have_plugin_exl3 ON)
  elseif(_p STREQUAL "basalt")
    set(_moengine_have_plugin_basalt ON)
  endif()
  if(_p STREQUAL "basalt_speed" OR EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/plugins/${_p}/TRANSFORM_PLUGIN")
    string(APPEND _moengine_plugin_registrations "MOENGINE_BUILT_TRANSFORM_PLUGIN(${_p})\n")
  else()
    string(APPEND _moengine_plugin_registrations "MOENGINE_BUILT_PLUGIN(${_p})\n")
  endif()
endforeach()

# Generated registration list expanded by src/plugins/builtin_plugins.cpp (empty in Core-only builds).
file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/generated/builtin_plugins.inc"
     CONTENT "${_moengine_plugin_registrations}" @ONLY)

if(_moengine_plugins)
  message(STATUS "moengine: plugins ${_moengine_plugins}")
endif()

function(moengine_add_enabled_plugins)
  if(NOT _moengine_plugins)
    return()
  endif()
  foreach(_p IN LISTS _moengine_plugins)
    string(TOUPPER "${_p}" _upper)
    add_subdirectory("${CMAKE_SOURCE_DIR}/plugins/${_p}" "${CMAKE_BINARY_DIR}/plugins/${_p}")
    target_link_libraries(moengine_plugins PUBLIC "moengine_plugin_${_p}")
    target_compile_definitions(moengine_plugins PUBLIC "MOENGINE_PLUGIN_${_upper}=1")
  endforeach()
endfunction()
