// include/moengine/models/hy4flash/direct_checkpoint.hpp - Direct Hugging Face .safetensors checkpoint loader
// for Hy4.1-flash / RadixArk/Hy4.1-flash-NVFP4 (zero on-load PTQ, bit-exact NVFP4 expert repack, native BF16 Engram).
#pragma once

#include "moengine/core/model_file.hpp"
#include "moengine/core/pinned.hpp"
#include "moengine/models/hy4flash/meta.hpp"
#include "moengine/ngram/ple_reader.hpp"
#include "moengine/safetensors/reader.hpp"
#include "moengine/safetensors/virtual_pack.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace moengine::models::hy4flash {

struct DirectOptions {
    int threads = 12;
    uint8_t* expert_arena = nullptr;
    uint64_t expert_arena_bytes = 0;
};

struct DirectExpertsReport {
    int64_t experts = 0;
    uint64_t bytes = 0;
    double seconds = 0.0;
};

/// Expert blob sizing (type 40 NVFP4 [gate | up | down | tail{s_gate, s_up, s_down, 0}] rounded to 144 B).
uint64_t direct_expert_blob_bytes(const Hy4Meta& meta);
uint64_t direct_expert_layer_bytes(const Hy4Meta& meta);
uint64_t direct_expert_arena_bytes(const Hy4Meta& meta);
std::vector<uint64_t> direct_expert_layer_bounds(const Hy4Meta& meta);

/// Streams and bit-exact repacks ModelOpt NVFP4 routed experts (`62,976` projections across 41 MoE layers) into
/// `arena` in shard/file-offset order with `POSIX_FADV_DONTNEED`. Fails fast if any expert tensor is missing or
/// has an unsupported dtype (zero silent requantization).
bool build_direct_experts(const safetensors::ShardIndex& index, const Hy4Meta& meta, uint8_t* arena,
                          uint64_t arena_bytes, int threads, DirectExpertsReport& report, std::string& err,
                          const std::vector<uint8_t>* layer_mask = nullptr,
                          std::vector<uint8_t>* completed_layers = nullptr);

class DirectCheckpoint {
public:
    bool open(const std::string& dir, const DirectOptions& opts, std::string& err);

    const std::string& dir() const { return dir_; }
    const Hy4Meta& meta() const { return meta_; }
    const safetensors::ShardIndex& index() const { return index_; }
    const DirectExpertsReport& experts_report() const { return experts_report_; }
    const std::string& summary() const { return summary_; }

    /// Native BF16 (`PleRowFormat::NativeBytes`, 192 B/row) SSD extent for Engram layer index `engram_idx` (0..3).
    bool engram_extents(int engram_idx, std::vector<ngram::PleShardExtent>& out, std::string& err) const;

    const std::map<std::string, std::shared_ptr<const std::vector<uint8_t>>>& sections() const { return sections_; }
    const std::map<std::string, core::FileRange>& file_sections() const { return file_sections_; }
    const std::string& meta_json() const { return meta_json_; }

private:
    std::string dir_;
    Hy4Meta meta_;
    safetensors::ShardIndex index_;
    safetensors::TokenizerSections tok_;
    DirectExpertsReport experts_report_;
    std::map<std::string, std::shared_ptr<const std::vector<uint8_t>>> sections_;
    std::map<std::string, core::FileRange> file_sections_;
    std::string meta_json_;
    std::string summary_;
};

/// Opaque handle stored in `model::ModelSource::data` so `Hy4Model` can access the opened checkpoint & PinnedArena.
struct DirectSource {
    std::unique_ptr<core::PinnedArena> arena;
    std::unique_ptr<DirectCheckpoint> checkpoint;
};

}  // namespace moengine::models::hy4flash
