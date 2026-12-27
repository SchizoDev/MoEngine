#!/usr/bin/env bash
# One-way format plugin isolation wall:
#   1. Shared/core code never includes in-repo plugin implementation code under plugins/.
#   2. A file under plugins/<name>/ may only include the public format_plugin.hpp ABI, plugin-local headers, STL and
#      CUDA headers - never internal moengine/core, moengine/models, moengine/safetensors, moengine/kernels or moengine/artifact.
set -euo pipefail
cd "$(dirname "$0")/.."

status=0

# 1. Core/shared code must not include plugin implementation files (repo-root plugins/).
#    The public ABI header moengine/plugins/format_plugin.hpp is not a plugin implementation and is allowed.
core_dirs=(
  src/core src/safetensors src/kernels src/models
  include/moengine/core include/moengine/safetensors include/moengine/kernels include/moengine/models
)
for dir in "${core_dirs[@]}"; do
  [[ -d "${dir}" ]] || continue
  hits=$(grep -rnE '#[[:space:]]*include[[:space:]]*[<"][^">]*plugins/' \
           --include='*.[ch]pp' --include='*.cu' --include='*.cuh' --include='*.h' "${dir}" 2>/dev/null \
         | grep -vE '"moengine/plugins/(format_plugin|transform_plugin|gpu_dispatch|registry)\.hpp"' || true)
  if [[ -n "${hits}" ]]; then
    echo "plugin layering: shared code includes plugin implementation code:" >&2
    echo "${hits}" >&2
    status=1
  fi
done

# 2. Plugin code may only include moengine/plugins/format_plugin.hpp from moengine/, plus plugin-local/STL/CUDA headers.
include_re='^[[:space:]]*#[[:space:]]*include[[:space:]]*["<]([^">]*)[">]'
if [[ -d plugins ]]; then
  while IFS= read -r file; do
    while IFS= read -r line || [[ -n "${line}" ]]; do
      if [[ "${line}" =~ ${include_re} ]]; then
        inc="${BASH_REMATCH[1]}"
      else
        continue
      fi
      if [[ "${inc}" == "moengine/plugins/format_plugin.hpp" || "${inc}" == "moengine/plugins/transform_plugin.hpp" ]]; then
        continue
      fi
      if [[ "${inc}" == moengine/* || "${inc}" == */moengine/* ||
            "${inc}" == plugins/* || "${inc}" == */plugins/* ||
            "${inc}" == ../* || "${inc}" == *"/../"* || "${inc}" == /* ]]; then
        echo "plugin layering: ${file} includes forbidden header '${inc}'" >&2
        status=1
      fi
    done < "${file}"
  done < <(find plugins -type f \( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \
                                      -o -name '*.cu' -o -name '*.cuh' \) | sort)
fi

exit "${status}"
