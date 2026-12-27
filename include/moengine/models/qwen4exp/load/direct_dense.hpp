// moengine/models/qwen4exp/load/direct_dense.hpp - a checkpoint's dense tensors as the pack's pool, gguf payload and hc8.
//
// The engine reads its non-expert tensors in one of three places: the `dense` pool (a flat buffer a small index
// describes), the `gguf` payload (the token embedding, the head and the n-gram table, served through the GGUF view), and
// the `hc8` table (the 8-bit hyper-connection copies).  A checkpoint stores them in its own names and forms, so this is
// the converter's translation done in memory: the GDN value heads move into the engine's order, the conv weights lose
// their unit axis, `A_log` becomes `-exp(A_log)` in f64, the RMSNorm weights take their `+1` (except `ssm_norm`, which is
// already a scale), the indexer's fused projection splits, a projection is quantized once (Q6_K when its rows are whole
// 256-value blocks, else Q8_0), the embedding and the head are Q8_0, and a checkpoint's own quantization (block FP8,
// per-tensor FP8, MXFP8, NVFP4) is decoded to values first.
#pragma once

#include "moengine/models/qwen4exp/load/direct_meta.hpp"
#include "moengine/safetensors/virtual_pack.hpp"
#include "moengine/models/qwen4exp/load/safetensors_source.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::models::qwen4exp::load {

enum class DirectTransform : uint8_t {
    Id = 0, Norm, NegExp, Heads, Conv, GConv, VRows, ZRows, VCols, SplitQ, SplitK,
};
const char* direct_transform_name(DirectTransform t);

enum class DirectForm : uint8_t { Auto = 0, BF16, F16, F32, Q8_0, Q6_K, FP8_B128, MXFP8 };
const char* direct_form_name(DirectForm f);

/// The GDN value head that takes the engine's head `j`, and the engine's table order to the checkpoint's.
int64_t gdn_block_source(int64_t j, int64_t value_heads, int64_t key_heads);
int64_t gdn_index(int64_t i, int64_t first, int64_t value_heads, int64_t key_heads, int64_t head);

void apply_norm_plus_one(float* x, int64_t n);
void apply_neg_exp(const float* in, float* out, int64_t n);
/// ggml's Q6_K encoder, shared with the checkpoint loader; Q8_0 and the BF16 conversions are
/// `moengine::safetensors`' (safetensors/quant_pack.hpp), shared with every checkpoint loader.
void encode_q6_k(const float* x, int64_t n, uint8_t* out);
uint64_t direct_form_bytes(DirectForm f, int64_t n);
uint16_t f32_to_f16(float v);

struct DirectDenseOutput {
    std::vector<uint8_t> pool;         ///< the `dense` section
    std::string index_text;            ///< the `dense.index` section
    std::vector<uint8_t> gguf;         ///< the `gguf` payload
    std::vector<safetensors::VirtualTensor> gguf_tensors;   ///< the payload's tensor table (the pack's meta)
    uint64_t dense_tensors = 0, served_tensors = 0;
    uint64_t src_bytes = 0, dst_bytes = 0;
};

/// The checkpoint loader's per-name rule (LAYER/GLOBAL with the model's FORM).
struct DirectDenseSpec {
    const char* hf_name;       ///< the tensor's name inside `layers.N.` (or the full name outside the layers)
    const char* gguf_suffix;   ///< its name inside `blk.N.`
    DirectForm form;
    DirectTransform how;
};
const DirectDenseSpec* direct_dense_spec(const std::string& hf_local);

/// Builds the dense pool and its index from `src` without silent on-load PTQ.
/// Dense projections stay BF16 when stored as BF16/F16/F32, or are repacked bit-exactly into FP8_B128 / MXFP8
/// when stored as Fp8Block128 / Fp8PerTensor / Mxfp8.
bool build_direct_dense(const SafetensorsSource& src, const DirectMeta& meta, DirectDenseOutput& out,
                        std::string& err);

}  // namespace moengine::models::qwen4exp::load
