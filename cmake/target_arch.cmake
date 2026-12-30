# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and one GPU compute capability.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   MOENGINE_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   MOENGINE_CUDA_CC  120 (discrete Blackwell) or 121 (the integrated Blackwell of a system-on-chip).
#                   It follows CMAKE_CUDA_ARCHITECTURES, which defaults to 121 on Arm64 and 120 elsewhere. The two are
#                   independent: -DCMAKE_CUDA_ARCHITECTURES=120 on Arm64 builds for a discrete card in an Arm machine.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(MOENGINE_ARM64 ON)
else()
  set(MOENGINE_ARM64 OFF)
endif()

# _moengine_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_moengine_cuda_arch_default)
  if(MOENGINE_ARM64)
    set(CMAKE_CUDA_ARCHITECTURES 121 CACHE STRING "CUDA architectures" FORCE)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures" FORCE)
  endif()
endif()

set(MOENGINE_CUDA_CC "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 120-real / 121a are still 120 / 121
  if(NOT _base MATCHES "^(120|121)$" OR (MOENGINE_CUDA_CC AND NOT _base STREQUAL MOENGINE_CUDA_CC))
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': moengine builds for one compute capability, 12.0 or 12.1 (peer-arch kernels are compiled separately)")
  endif()
  set(MOENGINE_CUDA_CC ${_base})
endforeach()
if(NOT MOENGINE_CUDA_CC)
  message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is empty: pass 120 or 121 (or leave unset for the platform default)")
endif()
# the architecture of the targets that use the FP4 / block-scaled tensor-core instructions
set(MOENGINE_CUDA_ARCH_A "${MOENGINE_CUDA_CC}a-real")
add_compile_definitions(MOENGINE_CUDA_CC=${MOENGINE_CUDA_CC})
if(MOENGINE_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  moengine_arm64_global_flags()
  message(STATUS "moengine: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "moengine: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
