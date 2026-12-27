// src/kernels/cpu/mxfp4_avx2_vnni.cpp - mxfp4_avx2_rows.inc compiled with AVX-VNNI (`vpdpbusd`).
#include "moengine/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "moengine/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#include "moengine/kernels/cpu/expert_layout.hpp"

#define MOENGINE_MXFP4_VNNI 1
#define MOENGINE_MXFP4_EXPORT(name) name##_vnni
#include "mxfp4_avx2_rows.inc"
