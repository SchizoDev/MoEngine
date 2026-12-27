#pragma once

#include "moengine/core/model_file.hpp"
#include "moengine/core/vmm_slab.hpp"
#include "moengine/dense/model.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/plugins/format_plugin.hpp"
#include "models/muse_glimmer/vision.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace moengine::models::muse_glimmer {

struct MuseConfig {
    int64_t layers = 0, hidden = 0, intermediate = 0, vocab = 0, max_positions = 0;
    int64_t n_head = 0, n_kv = 0, head_dim = 0, sliding_window = 0;
    double rms_eps = 1e-5, post_eps = 1e-8, qk_scale = 3.87, logit_scale = 1.0, logit_softcap = 0.0, rope_theta = 500000.0;
    std::vector<std::string> layer_types;
    std::vector<double> layer_rope_theta;

    // Multimodal fields parsed from the outer config.json (`vision_config`, image/video token ids, projector width).
    bool vision_present = false;
    int64_t image_token_id = 200092, video_token_id = 200091;
    VisionConfig vision;

    bool load(const std::string& dir, std::string& err);
    bool validate(std::string& err) const;
};

struct MuseSource {
    std::string dir;
    std::string dflash2_dir;
    std::string vision_dir;
    std::string lora_path;
    float lora_scale = 1.0f;
    const FormatPluginVTable* plugin_vtable = nullptr;
    std::string plugin_path;
    std::string base_dir;
    std::string effect_summary;
    std::string config_json;
};

struct MuseModelConfigContext {
    MuseConfig config;
};

/// Parses MuseConfig from JSON text (config.json or plugin metadata "moengine.config_json").
bool load_config_json(const std::string& text, MuseConfig& cfg, std::string& err);
/// Reads config.json from a Muse Glimmer checkpoint directory and validates the audited text geometry.
bool load_config(const std::string& dir, MuseConfig& cfg, std::string& err);

class MuseGlimmerModel final : public model::LoadedModel {
public:
    ~MuseGlimmerModel() override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return max_context_; }

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    // ---- L2/L3 dense weight shedding over weight_slab_ (zero SSD writes; read-only .safetensors reload)
    uint64_t dense_slab_bytes() const;
    uint64_t host_embedding_bytes() const { return host_embd_bytes_; }
    uint64_t shed_dense(uint64_t bytes, std::string& err);
    uint64_t map_dense(uint64_t bytes, std::string& err);
    model::Result sleep_dense_ram(bool low, int64_t ram_keep_mib);

private:
    bool reload_slab_range(uint64_t from_off, uint64_t to_off, std::string& err);
    model::Result plan_plugin(const model::LoadRequest& req);
    bool reload_plugin_slab_range(uint64_t from_off, uint64_t to_off, std::string& err);

    model::ModelDesc desc_;
    MuseConfig cfg_;
    int64_t max_context_ = 0;
    int sessions_ = 1;
    int device_ = 0;
    std::shared_ptr<MuseSource> source_;
    const FormatPluginVTable* plugin_vtable_ = nullptr;
    PluginRepoHandle plugin_repo_ = nullptr;
    bool plugin_norms_centered_ = true;
    struct PluginSlabSpan {
        uint64_t off = 0;
        uint64_t bytes = 0;
        uint64_t guard = 0;
        std::string name;
        bool is_norm = false;
        float norm_add = 0.0f;
        uint32_t engine_fmt = 0;
    };
    std::vector<PluginSlabSpan> plugin_spans_;
    core::VmmSlab weight_slab_;
    uint64_t weight_arena_bytes_ = 0;
    void* host_embd_arena_ = nullptr;
    uint64_t host_embd_bytes_ = 0;
    bool host_embd_ = false;
    std::vector<std::pair<uint64_t, uint64_t>> layer_spans_;
    uint64_t tail_span_begin_ = 0;
    uint64_t tail_span_end_ = 0;
    void* dflash_arena_ = nullptr;
    dense::ModelPtr dense_;
    std::shared_ptr<VisionEncoder> vision_;
    bool vision_ssd_ = false;
};

}  // namespace moengine::models::muse_glimmer
