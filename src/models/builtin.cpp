#include "moengine/models/builtin.hpp"

#include "moengine/model/adapter.hpp"

#include <memory>

// One MOENGINE_BUILT_MODEL(<arch>) line per model in MOENGINE_MODELS, written by cmake/models.cmake. Each model's adapter
// factory is moengine::models::<arch>::make_adapter(), declared here so the model's headers stay out of this file.
namespace moengine::models {
#define MOENGINE_BUILT_MODEL(arch) \
    namespace arch { std::unique_ptr<model::ModelAdapter> make_adapter(); }
#include "builtin_models.inc"
#undef MOENGINE_BUILT_MODEL

void register_builtin_models() {
#define MOENGINE_BUILT_MODEL(arch) \
    if (model::find_adapter(#arch) == nullptr) model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef MOENGINE_BUILT_MODEL
}

}  // namespace moengine::models
