// include/moengine/models/qwen4exp/shared_names.hpp - this model's namespaces see the shared server's and tools' names.
#pragma once

namespace moengine::program {
namespace cli {}
namespace serve {}
namespace tokenizer {}
}  // namespace moengine::program

namespace moengine::models::qwen4exp {
using namespace moengine::program;
namespace cli { using namespace moengine::program::cli; }
namespace serve { using namespace moengine::program::serve; }
namespace tokenizer { using namespace moengine::program::tokenizer; }
}  // namespace moengine::models::qwen4exp
