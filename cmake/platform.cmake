# The `warnings` and `platform` targets in one file, read by the root project and by the standalone
# `tools/vision` configuration alike, so the platform source list and the warning flags are written once.
# Paths hang off this file's own directory, so either project can include it wherever it is configured.

get_filename_component(MOENGINE_CMAKE_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "MoEngine supports native Linux x64 and Linux Arm64 only; this platform is not supported")
endif()

# Warnings live on an INTERFACE target the project's own C++ code links, NOT in add_compile_options: applied
# globally they would also hit the extracted ggml C and CUDA sources, whose warnings are not this project's to fix.
# The flags are guarded by COMPILE_LANGUAGE:CXX so nvcc never receives them as inputs.
add_library(warnings INTERFACE)
target_compile_options(warnings INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
if(WERROR)
  target_compile_options(warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Werror>
    $<$<COMPILE_LANGUAGE:CUDA>:SHELL:--Werror all-warnings>)
endif()

# The file, memory and process calls the engine makes, over POSIX.
# Host-only: no CUDA runtime, which is why the header-only `artifact` target, the vision library, the bench and the
# standalone test programs can all link it.
add_library(platform STATIC
  ${MOENGINE_CMAKE_ROOT}/src/platform/file.cpp ${MOENGINE_CMAKE_ROOT}/src/platform/memory.cpp
  ${MOENGINE_CMAKE_ROOT}/src/platform/direct_file.cpp ${MOENGINE_CMAKE_ROOT}/src/platform/process.cpp
  ${MOENGINE_CMAKE_ROOT}/src/platform/mapped_file.cpp ${MOENGINE_CMAKE_ROOT}/src/platform/cpu.cpp
  ${MOENGINE_CMAKE_ROOT}/src/platform/system.cpp ${MOENGINE_CMAKE_ROOT}/src/platform/dynlib.cpp
  ${MOENGINE_CMAKE_ROOT}/src/platform/net.cpp)
target_include_directories(platform PUBLIC ${MOENGINE_CMAKE_ROOT}/include)
# dlopen (DynLib) lives in libdl before glibc 2.34
target_link_libraries(platform PUBLIC warnings ${CMAKE_DL_LIBS})

  # The Linux DirectFile backend: one io_uring ring per open file, and the blocking pread pool as the fallback. The
  # symbols are checked in the library, not only in the header: an older liburing would compile against the header
  # and fail to link, or lack the 64-bit SQE data the bookkeeping needs.
  option(MOENGINE_IO_URING "Enable Linux io_uring backend for DirectFile" ON)
  if(MOENGINE_IO_URING)
    include(CheckSymbolExists)
    find_library(MOENGINE_URING_LIB uring)
    if(MOENGINE_URING_LIB)
      set(CMAKE_REQUIRED_LIBRARIES ${MOENGINE_URING_LIB})
      check_symbol_exists(io_uring_sqe_set_data64 "liburing.h" MOENGINE_URING_SQE_DATA64)
      check_symbol_exists(io_uring_cqe_get_data64 "liburing.h" MOENGINE_URING_CQE_DATA64)
      unset(CMAKE_REQUIRED_LIBRARIES)
      if(MOENGINE_URING_SQE_DATA64 AND MOENGINE_URING_CQE_DATA64)
        target_compile_definitions(platform PRIVATE MOENGINE_HAVE_IO_URING=1)
        target_link_libraries(platform PUBLIC ${MOENGINE_URING_LIB})
        message(STATUS "MoEngine platform: Linux io_uring backend for DirectFile (${MOENGINE_URING_LIB})")
      else()
        message(STATUS "MoEngine platform: liburing has no 64-bit SQE data; DirectFile uses the blocking pread pool")
      endif()
    else()
      message(STATUS "MoEngine platform: no liburing; DirectFile uses the blocking pread pool")
    endif()
  endif()

# Unified JSON parser/serializer and UTF-8 forward scanner (host-only, zero external deps).
add_library(moengine_json STATIC ${MOENGINE_CMAKE_ROOT}/src/core/json.cpp)
target_include_directories(moengine_json PUBLIC ${MOENGINE_CMAKE_ROOT}/include)
target_link_libraries(moengine_json PUBLIC warnings)

# The model container reader (host-only like `platform`): the engine's `core` and the vision programs, which open a section in
# place, link the one copy.
add_library(model_file STATIC ${MOENGINE_CMAKE_ROOT}/src/core/model_file.cpp)
target_include_directories(model_file PUBLIC ${MOENGINE_CMAKE_ROOT}/include)
target_link_libraries(model_file PUBLIC moengine_json platform warnings)

# The executables a release ships go to <source>/bin for every generator. A plain RUNTIME_OUTPUT_DIRECTORY gets a
# per-configuration subdirectory (bin/Release) from multi-config generators, and the engine finds data/ and its
# sibling programs relative to bin/; the generator expression stops that.
function(moengine_ship_to_bin target)
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${MOENGINE_CMAKE_ROOT}/bin>")
endfunction()
