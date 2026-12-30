# The models a build contains. Adding a model is one word in MOENGINE_BUILTIN_MODELS plus its own library under
# src/models/<arch> (named model_<arch>, in the namespace moengine::models::<arch>, with make_adapter()), gated by
# `if(MOENGINE_MODEL_<ARCH>)`. A model left out is not compiled, not linked and not registered.

# Every model that ships: the architecture ids, as `general.architecture` names them.
set(MOENGINE_BUILTIN_MODELS qwen4exp nemochonk muse_glimmer hy4flash inkling2)

# MOENGINE_MODELS defaults to "all", so a plain `cmake -B build` builds every built-in family. "all" follows
# MOENGINE_BUILTIN_MODELS, so a build folder picks up a model added later. The cache keeps the word, not the list: a list
# would stay in the folder and leave every newer model out. A folder that already holds a value keeps it.
set(MOENGINE_MODELS "all" CACHE STRING
    "Models to build: all, or a semicolon list from: ${MOENGINE_BUILTIN_MODELS}")
string(REPLACE ";" ", " _moengine_valid "${MOENGINE_BUILTIN_MODELS}")
if(NOT MOENGINE_MODELS)
  message(FATAL_ERROR "MOENGINE_MODELS is empty: pass -DMOENGINE_MODELS=all to build every model, or a semicolon list "
                      "from: ${_moengine_valid} (quote the list, as in \"-DMOENGINE_MODELS=qwen4exp;nemochonk\")")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure.
if(MOENGINE_MODELS STREQUAL "all")
  set(MOENGINE_MODELS ${MOENGINE_BUILTIN_MODELS})
endif()

list(REMOVE_DUPLICATES MOENGINE_MODELS)
foreach(_m IN LISTS MOENGINE_MODELS)
  if(NOT _m IN_LIST MOENGINE_BUILTIN_MODELS)
    message(FATAL_ERROR "MOENGINE_MODELS names '${_m}', which is not a MoEngine model. Valid: all, ${_moengine_valid}")
  endif()
endforeach()

foreach(_m IN LISTS MOENGINE_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST MOENGINE_MODELS)
    set(MOENGINE_MODEL_${_up} ON)
  else()
    set(MOENGINE_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "moengine: models ${MOENGINE_MODELS}")

# The registration list the composition root (src/models/builtin.cpp) expands, one entry per built model.
set(_moengine_registrations "")
foreach(_m IN LISTS MOENGINE_MODELS)
  string(APPEND _moengine_registrations "MOENGINE_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_moengine_registrations}" @ONLY)

# The registry names the models in its error for a pack whose model this build left out.
string(REPLACE ";" "," _moengine_known "${MOENGINE_BUILTIN_MODELS}")
string(REPLACE ";" "," _moengine_built "${MOENGINE_MODELS}")

# Include each enabled model's self-contained build file (`src/models/<arch>/model.cmake`).
macro(moengine_add_enabled_models)
  foreach(_m IN LISTS MOENGINE_MODELS)
    set(_model_cmake "${CMAKE_CURRENT_SOURCE_DIR}/src/models/${_m}/model.cmake")
    if(NOT EXISTS "${_model_cmake}")
      message(FATAL_ERROR "MOENGINE_MODELS includes '${_m}', but '${_model_cmake}' does not exist")
    endif()
    include("${_model_cmake}")
  endforeach()
endmacro()
