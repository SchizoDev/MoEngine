// moengine/models/qwen4exp/load/direct_checkpoint.hpp - a Hugging Face checkpoint as the pack the engine runs.
//
// Stage 2 of the direct loader: everything a model pack holds, built in memory from the checkpoint's shards - the
// metadata, the tokenizer's four files, the dense pool and its index, the served GGUF payload, the hc8 table, the
// experts' packed arena, the MTP/DFlash 2 drafter sections, the n-gram table's reader, and the vision projector's
// `vision/mmproj` section when the shards carry `model.visual.*` tensors.  `ModelFile::open_memory` then serves them
// under a pack's section names, so the engine's loaders, planners and kernels read a checkpoint exactly as they read a pack.
//
// Nothing is written to disk, and no tensor is converted twice: the dense pool is built once (in the engine's forms) and
// uploaded, the experts are packed once into the arena the expert tier reads.
#pragma once

#include "moengine/core/model_file.hpp"
#include "moengine/models/qwen4exp/load/direct_dense.hpp"
#include "moengine/models/qwen4exp/load/direct_experts.hpp"
#include "moengine/models/qwen4exp/load/direct_dflash2.hpp"
#include "moengine/models/qwen4exp/load/direct_meta.hpp"
#include "moengine/models/qwen4exp/load/direct_ple.hpp"
#include "moengine/models/qwen4exp/load/safetensors_source.hpp"
#include "moengine/safetensors/virtual_pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::models::qwen4exp::load {

struct DirectOptions {
    /// The experts' packed arena, allocated by the caller (a `PinnedArena`, so the expert tier can DMA out of it).
    uint8_t* expert_arena = nullptr;
    uint64_t expert_arena_bytes = 0;
    int threads = 6;
    bool read_experts = true;   ///< false: the metadata and the dense half only (a probe of the checkpoint)
    uint64_t ple_cache_rows = 1u << 20;
    std::string dflash2_dir;    ///< --dflash2-dir DIR: a DFlash 2 drafter directory attached as `dflash2` (zero-copy)
};

/// Where a direct load gets its n-gram rows from: the reader itself, opened over the checkpoint's shards.
struct DirectPleHandle {
    std::unique_ptr<DirectPle> ple;
    bool open = false;
};

class DirectCheckpoint {
public:
    DirectCheckpoint();
    ~DirectCheckpoint();
    DirectCheckpoint(const DirectCheckpoint&) = delete;
    DirectCheckpoint& operator=(const DirectCheckpoint&) = delete;

    /// Reads `dir` and builds every section (the dense pool, experts, MTP drafter when present).  Refuses
    /// `mmap_experts` (there is no expert file behind a checkpoint); a `--dflash2-dir` drafter is attached as the
    /// file-backed `dflash2` section.
    bool open(const std::string& dir, const DirectOptions& opts, bool mmap_experts, std::string& err);

    const DirectMeta& meta() const { return meta_; }
    DirectMeta& meta() { return meta_; }
    const safetensors::TokenizerSections& tokenizer() const { return tokenizer_; }
    const SafetensorsSource& source() const { return source_; }
    /// The sections `ModelFile::open_memory` serves (a pack's names).
    const core::ModelFile::MemorySections& sections() const { return sections_; }
    /// Sections served directly from an external file (the DFlash 2 `dflash2` section), never copied into RAM.
    const core::ModelFile::FileSections& file_sections() const { return file_sections_; }
    const core::FileRange& dflash2_section() const { return dflash2_section_; }
    bool has_mtp() const { return false; }
    const std::string& meta_json() const { return meta_json_; }
    const std::string& summary() const { return summary_; }
    const DirectExpertsReport& experts() const { return experts_; }
    uint64_t dense_bytes() const { return dense_.pool.size(); }
    uint64_t gguf_bytes() const { return dense_.gguf.size(); }
    /// The n-gram reader, opened over the checkpoint's shards.
    bool open_ple(std::string& err);
    bool open_ple(const DirectPleOptions& opts, std::string& err);
    moengine::kernels::PleSource* ple() const { return ple_.get(); }

private:
    bool adopt_ple_hash(std::string& err);

    SafetensorsSource source_;
    DirectMeta meta_;
    safetensors::TokenizerSections tokenizer_;
    DirectDenseOutput dense_;
    DirectExpertsReport experts_;
    core::ModelFile::MemorySections sections_;
    core::ModelFile::FileSections file_sections_;
    core::FileRange dflash2_section_;
    std::string meta_json_;
    std::string summary_;
    uint64_t ple_cache_rows_ = 1u << 20;
    std::unique_ptr<DirectPle> ple_;
};

}  // namespace moengine::models::qwen4exp::load
