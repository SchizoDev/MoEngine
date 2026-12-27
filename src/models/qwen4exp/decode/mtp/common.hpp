#pragma once

#include "moengine/models/qwen4exp/decode/mtp.hpp"
#include "moengine/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "moengine/models/qwen4exp/decode/verify.hpp"
#include "moengine/core/diag.hpp"
#include "moengine/core/draft_cum.hpp"
#include "moengine/models/qwen4exp/decode/kv_arena.hpp"
#include "moengine/core/loader.hpp"
#include "moengine/core/load_progress.hpp"
#include "moengine/core/on_device.hpp"

#include "moengine/models/qwen4exp/decode/native_head.hpp"
#include "moengine/core/peer_experts.hpp"
#include "moengine/platform/file.hpp"
#include "moengine/platform/memory.hpp"
#include "moengine/kernels/bf16_gemv.hpp"
#include "moengine/kernels/cpu/expert.hpp"
#include "moengine/models/qwen4exp/geometry.hpp"
#include "moengine/kernels/elementwise.hpp"
#include "moengine/models/qwen4exp/kernels/fused_gr.hpp"
#include "moengine/models/qwen4exp/kernels/gr.hpp"
#include "moengine/models/qwen4exp/kernels/hc_fused.hpp"
#include "moengine/models/qwen4exp/kernels/kv_q4.hpp"
#include "moengine/models/qwen4exp/kernels/kv_q8.hpp"
#include "moengine/models/qwen4exp/kernels/native_moe.hpp"
#include "moengine/kernels/native_mmvq.hpp"
#include "moengine/models/qwen4exp/kernels/native_qsa.hpp"
#include "moengine/models/qwen4exp/kernels/native_rope.hpp"
#include "moengine/models/qwen4exp/kernels/native_router.hpp"
#include "moengine/models/qwen4exp/kernels/qsa.hpp"
#include "moengine/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "moengine/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "moengine/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "moengine/kernels/quantize_act.hpp"
#include "moengine/models/qwen4exp/kernels/rope.hpp"
#include "moengine/models/qwen4exp/kernels/router_top10.hpp"
#include "moengine/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "moengine/kernels/sampler.hpp"
#include "moengine/models/qwen4exp/kernels/shared_expert.hpp"
#include "moengine/models/qwen4exp/kernels/verify_kernels.hpp"
#include "moengine/models/qwen4exp/kernels/ngram.hpp"
#include "moengine/models/qwen4exp/kernels/dense_tc.hpp"
#include "moengine/kernels/pdl.hpp"

#include <memory>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <optional>
#include <sstream>
#include <vector>
#include "moengine/platform/compiler.hpp"
#include "moengine/log.hpp"


namespace moengine::core::mtp_detail {

constexpr float EPS = 1e-6f;
constexpr int GGML_Q8_0 = 8;
using Clock = std::chrono::steady_clock;

// spare rows the draft head carries after the base rows, for the head rows of tokens the subset lacks
constexpr int64_t kDraftCtxRows = 512;
// of them, the rows a prompt's tokens may take: the rest stay free for the reply's own
constexpr int64_t kDraftCtxPromptRows = 384;
// the rows the target's candidates leave free for the reply's own picks
constexpr int64_t kDraftCtxPickRows = 64;

double ms_since(Clock::time_point t);
moengine::kernels::QsaShapes shapes_of(const ModelGeometry& g);
bool read_file(const FileRange& r, std::vector<uint8_t>& out);

}
