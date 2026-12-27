// include/moengine/models/qwen4exp/decode/dflash2_checks.hpp - Qwen4Exp compatibility alias over shared
// moengine/spec/dflash2_checks.hpp.
#pragma once

#include "moengine/spec/dflash2_checks.hpp"

namespace moengine::core {

using spec::Dflash2WeightFormat;
using spec::dflash2_roundable;
using spec::dflash2_shapes_bounded;
using spec::dflash2_shapes_fit;
using spec::dflash2_span;
using spec::dflash2_target_ok;
using spec::dflash2_weight_format_name;
using spec::dflash2_weight_format_of;
using spec::kDflash2MaxConvKernel;
using spec::kDflash2MaxK;
using spec::kDflash2MaxRows;

}  // namespace moengine::core
