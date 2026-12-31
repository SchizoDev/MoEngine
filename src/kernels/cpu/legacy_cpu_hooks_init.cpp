// src/kernels/cpu/legacy_cpu_hooks_init.cpp - static registrar for legacy CPU quantization hooks.
#include "moengine/kernels/cpu/legacy_cpu_hooks.hpp"

namespace {
struct LegacyCpuHooksRegistrar {
    LegacyCpuHooksRegistrar() { moengine::kernels::cpu::install_legacy_cpu_hooks(); }
} g_legacy_cpu_hooks_registrar;
}  // namespace
