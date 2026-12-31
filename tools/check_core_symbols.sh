#!/usr/bin/env bash
# Zero-legacy-symbol gate for the required Core build (-DMOENGINE_PLUGINS="").
# Inspects Core static libraries in BUILD_DIR (default: build) with nm and fails loudly
# if any ggml, exl3, basalt_pack, moengine_format_plugin_* (or legacy basalt_format_plugin_*), or VirtualGguf symbols leak in.
set -euo pipefail

build_dir="${1:-build}"
if [[ ! -d "${build_dir}" ]]; then
  echo "core symbols: build directory '${build_dir}' does not exist" >&2
  exit 1
fi

if ! command -v nm >/dev/null 2>&1; then
  echo "core symbols: 'nm' not found in PATH" >&2
  exit 1
fi

# When CMakeCache.txt exists, verify MOENGINE_PLUGINS is empty for the Core gate.
if [[ -f "${build_dir}/CMakeCache.txt" ]]; then
  for _key in MOENGINE_PLUGINS; do
    plugins_val=$(grep -E "^${_key}:(STRING|UNINITIALIZED)=" "${build_dir}/CMakeCache.txt" | head -n 1 | cut -d= -f2- || true)
    if [[ -n "${plugins_val}" && "${plugins_val}" != "\"\"" ]]; then
      echo "core symbols: ${build_dir}/CMakeCache.txt has ${_key}='${plugins_val}' (expected empty Core gate)" >&2
      exit 1
    fi
  done
fi

forbidden_re='(ggml_|ggml::|exl3_|exl3::|basalt_pack|basalt_format_plugin_|moengine_format_plugin_|moengine_transform_plugin_|basalt_speed|VirtualGguf|gguf_register_virtual|register_gguf_view|q8_1|block_q8_1|native_q8_1|dp4a|mmq|iq_kernels|moe_fused_iq|s2_gemv_q8|q80_screen|q6_k|q5_k|q4_k|q2_0)'
core_libs=(
  libcore.a
  libmodel_file.a
  libmoengine_safetensors.a
  libmoengine_plugins.a
  libmoengine_slot_modifiers.a
  libmodel_hy4flash.a
  libhy4flash_kernels.a
  libmodel_muse_glimmer.a
  libnemochonk_kernels.a
  libmodel_nemochonk.a
  libinkling2_kernels.a
  libmodel_inkling2.a
  libdense_core.a
  libspec_dflash2.a
  libtiers.a
  libexpert_tier.a
  libkernels_cpu_native.a
  libmodel_qwen4exp.a
)

checked=0
status=0
for lib in "${core_libs[@]}"; do
  path="${build_dir}/${lib}"
  if [[ ! -f "${path}" ]]; then
    continue
  fi
  checked=$((checked + 1))
  hits=$(nm -C "${path}" 2>/dev/null | grep -iE "${forbidden_re}" || true)
  if [[ -n "${hits}" ]]; then
    echo "core symbols: forbidden legacy symbol(s) found in ${path}:" >&2
    echo "${hits}" >&2
    status=1
  fi
done

if [[ "${checked}" -eq 0 ]]; then
  echo "core symbols: no Core static libraries found under '${build_dir}'" >&2
  exit 1
fi

if [[ "${status}" -eq 0 ]]; then
  echo "core symbols: ok (${checked} Core archive(s) clean)"
fi
exit "${status}"
