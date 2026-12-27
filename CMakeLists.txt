# MoEngine (MixtureOfEngines): a Blackwell-focused local inference engine (forked from Basalt).
cmake_minimum_required(VERSION 3.24)
# The compute capability defaults by target architecture (120 on x86-64, 121 on Arm64), which is known only after
# project(): cmake/target_arch.cmake sets it there when the caller named none.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(_moengine_cuda_arch_default ON)
endif()
project(moengine VERSION 0.0.1 LANGUAGES C CXX CUDA)
include(cmake/target_arch.cmake)
add_compile_definitions(MOENGINE_VERSION="${PROJECT_VERSION}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(BUILD_TESTING "Build the tests and parity programs" OFF)
option(MOENGINE_BUILD_BENCH "Build microbenchmark executables when BUILD_TESTING is ON" OFF)
# Covers the project's own C++ and CUDA sources only; off by default so a newer compiler's new warning cannot break a user build.
option(WERROR "Treat compiler warnings as errors" OFF)
option(MOENGINE_NVTX "NVTX ranges and marks in domain moengine (header-only, no cost without a tool attached)" ON)
include(cmake/plugins.cmake)
# The define and the include stay global on purpose: trace.hpp's inline Scope/mark must compile the same in every
# translation unit. A CUDA toolkit installed without its nvtx3 headers builds with NVTX off.
if(MOENGINE_NVTX)
  find_path(MOENGINE_NVTX_INCLUDE_DIR nvtx3/nvToolsExt.h HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} NO_DEFAULT_PATH)
  if(MOENGINE_NVTX_INCLUDE_DIR)
    add_compile_definitions(MOENGINE_NVTX=1)
    include_directories(SYSTEM ${MOENGINE_NVTX_INCLUDE_DIR})
  else()
    message(STATUS "moengine: NVTX off, the CUDA toolkit has no nvtx3/nvToolsExt.h")
  endif()
endif()
if(BUILD_TESTING)
  enable_testing()
endif()

# Every test is registered through one of these so it carries a label: `cpu` tests run with no GPU or driver present,
# `gpu` tests need a device. `ctest -L cpu` is what the hosted CI runs.
function(_moengine_labelled_test label)
  add_test(${ARGN})
  cmake_parse_arguments(_t "" "NAME" "" ${ARGN})
  set_property(TEST ${_t_NAME} APPEND PROPERTY LABELS ${label})
endfunction()
function(moengine_cpu_test)
  _moengine_labelled_test(cpu ${ARGN})
endfunction()
function(moengine_gpu_test)
  _moengine_labelled_test(gpu ${ARGN})
endfunction()

# the CUDA language gives the .cu compile rules but not the imported targets, so `CUDA::cudart` is brought in
# explicitly for the host-side programs that call the runtime themselves
find_package(CUDAToolkit REQUIRED)
# Main kernels (NVFP4 tensor cores, TMA, Blackwell instructions) compile for sm_120 only.
# cmake/target_arch.cmake has checked CMAKE_CUDA_ARCHITECTURES: one capability, 12.0 or 12.1 (MOENGINE_CUDA_CC).
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
  message(FATAL_ERROR "CUDA ${CMAKE_CUDA_COMPILER_VERSION}: moengine needs CUDA 13.0 or newer")
endif()
message(STATUS "moengine: CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
set(_gpu_runtime_target CUDA::cudart)
set(_gpu_blas_target CUDA::cublas)
set(_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})


# The `warnings` and `platform` targets, one file shared with the standalone `tools/vision` configuration.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/platform.cmake)

# MOENGINE_MODELS: which models this build contains.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/engine_flags.cmake)


# The vector-extension flags per file. The run-time probe still decides which of these objects runs.
#
# __BMI2__ is left alone because -mavx2 and -mavx512* do not enable BMI2 either, so that branch is out.
  set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set(_isa_avx2_flags "-mavx2;-mfma;-mf16c")
  set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2")
  # -mno-avx512f keeps the file below EVEX under a global -march=native: there vpdpbssd lands on ymm16+, which
  # only its AVX10.2 form encodes, so the assembler refuses it or emits an instruction AVX-512 CPUs do not run.
  set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
set(_isa_avx1_flags "-mavx")


# ---- modular target definitions ----
include(cmake/core_targets.cmake)
include(cmake/kernel_targets.cmake)
include(cmake/program_targets.cmake)
if(BUILD_TESTING)
  include(cmake/tests.cmake)
endif()

# ---- format plugins (opt-in through MOENGINE_PLUGINS, wired via cmake/plugins.cmake) ----
moengine_add_enabled_plugins()
