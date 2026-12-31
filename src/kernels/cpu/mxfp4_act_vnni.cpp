// src/kernels/cpu/mxfp4_act_vnni.cpp - AVX-VNNI (`vpdpbusd`) MXFP4 x Mxfp4ActBlock32 row dot-product.
#include "moengine/kernels/cpu/mxfp4_act_vnni.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstring>

#define MOENGINE_MXFP4_ACT_VNNI 1
#define MOENGINE_MXFP4_ACT_EXPORT(name) name##_vnni
#include "mxfp4_act_rows.inc"
