// include/moengine/kernels/dp4a.hpp - legacy byte-wise dot product macro (quarantined for legacy Q-quant kernels).
#pragma once

#include "moengine/kernels/spin_pause.cuh"

#include <cstdint>

#define DP4A(a, b, c) __dp4a((a), (b), (c))
