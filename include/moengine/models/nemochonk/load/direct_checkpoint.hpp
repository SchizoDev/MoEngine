#pragma once

#include "moengine/core/model_file.hpp"
#include "moengine/core/pinned.hpp"
#include "moengine/models/nemochonk/load/direct_experts.hpp"
#include "moengine/models/nemochonk/load/direct_meta.hpp"
#include "moengine/safetensors/reader.hpp"
#include "moengine/safetensors/virtual_pack.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace moengine::models::nemochonk::load {

struct DirectOptions {
    uint8_t* expert_arena = nullptr;
    uint64_t expert_arena_bytes = 0;
    int threads = 6;
    bool skip_mtp_experts = false;   // --spec 0/1 or --dflash2-dir: the MTP drafter's expert layer is never read
    std::string dflash2_dir;         // --dflash2-dir DIR: a DFlash 2 drafter directory attached as `dflash2`
};

class DirectCheckpoint {
public:
    bool open(const std::string& dir, const DirectOptions& opts, std::string& err);

    const DirectMeta& meta() const { return meta_; }
    const safetensors::ShardIndex& shard_index() const { return index_; }
    const safetensors::TokenizerSections& tokenizer() const { return tok_; }
    const core::ModelFile::MemorySections& sections() const { return sections_; }
    /// Sections served directly from an external file (the DFlash 2 `dflash2` section), never copied into RAM.
    const core::ModelFile::FileSections& file_sections() const { return file_sections_; }
    const core::FileRange& dflash2_section() const { return dflash2_section_; }
    bool has_dflash2() const { return !dflash2_section_.empty(); }
    const std::string& meta_json() const { return meta_json_; }
    const std::string& summary() const { return summary_; }
    const DirectExpertsReport& experts() const { return experts_report_; }
    core::FileRange expert_arena() const { return expert_arena_; }
    bool skip_mtp_experts() const { return skip_mtp_experts_; }

private:
    DirectMeta meta_;
    safetensors::ShardIndex index_;
    safetensors::TokenizerSections tok_;
    core::ModelFile::MemorySections sections_;
    core::ModelFile::FileSections file_sections_;
    core::FileRange dflash2_section_;
    std::string meta_json_;
    std::string summary_;
    DirectExpertsReport experts_report_;
    core::FileRange expert_arena_;
    bool skip_mtp_experts_ = false;
};

struct DirectSource {
    std::unique_ptr<core::PinnedArena> arena;
    std::unique_ptr<DirectCheckpoint> checkpoint;
};

}  // namespace moengine::models::nemochonk::load
