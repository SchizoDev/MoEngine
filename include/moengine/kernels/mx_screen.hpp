// include/moengine/kernels/mx_screen.hpp - the argmax of an MXFP8 or verbatim BF16 head over one FP32
// activation, screened by a 2-bit copy of every row (head_proxy.cuh): the approximate pass scores every row
// directly against FP32 activations (zero q8_1/dp4a), then the rows near its best are rescored exactly against
// the full head weights. A Speculative-only draft head: every drafted token is verified exactly by the target.
#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::kernels {

/// Whether rows of `n_in` values have a screen (the widths the kernels are built for).
bool mx_screen_supported(int n_in) noexcept;
/// The 2-bit copy of `n_rows` rows of `n_in` values, and the scratch a call needs.
size_t mx_screen_bytes(int n_in, int64_t n_rows);
size_t mx_screen_scratch_bytes(int64_t n_rows);
/// Packs the copy (mx_screen_bytes) from the head's rows.
void mx_screen_pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* screen, void* stream);
/// Packs the copy from a verbatim BF16 head (`n_rows` rows of `n_in` BF16 values, as dense_linear stores them).
void mx_screen_pack_bf16(const void* head_bf16, int n_in, int64_t n_rows, void* screen, void* stream);
/// Repacks rows row0 .. row0 + n of a copy of `n_rows` rows (a head's rows rewritten in place). Capturable.
void mx_screen_pack_rows(const void* head_mxfp8, int n_in, int64_t n_rows, int64_t row0, int64_t n, void* screen,
                         void* stream);
/// out_id = the MXFP8 head's argmax over x_f32 (n_in FP32 values), the lowest row on a tie; `map` (device, may be
/// null): a subset head's rows' tokens, out_id the pick's token. out_prob / out_logprob, when given: the pick's
/// softmax probability over the head's rows (its log), the copy's approximate terms with the rescored rows' exact
/// ones. Capturable.
void mx_screen_top1(const void* screen, const void* head_mxfp8, const float* x_f32, int n_in, int64_t n_rows,
                    const int32_t* map, void* scratch, int32_t* out_id, float* out_prob, float* out_logprob, void* stream);
/// As mx_screen_top1, for a verbatim BF16 head: both the approximate pass and exact rescoring consume `x_f32`
/// directly (exact rescoring uses BF16-rounded `x_f32` matching the head's dense_linear contract at T=1).
void mx_screen_top1_bf16(const void* screen, const void* head_bf16, const float* x_f32, int n_in,
                         int64_t n_rows, const int32_t* map, void* scratch, int32_t* out_id, float* out_prob,
                         float* out_logprob, void* stream);
/// Batched greedy argmax for T in [1..4] rows: reads the 2-bit screen ONCE across all T rows, then rescores each
/// row's candidates against the exact head weights. `scratch` must hold T * mx_screen_scratch_bytes(n_rows) bytes.
void mx_screen_top1_batch(const void* screen, const void* head_mxfp8, const float* x_f32, int n_in, int64_t n_rows,
                          int T, void* scratch, int32_t* out_ids, void* stream);
void mx_screen_top1_bf16_batch(const void* screen, const void* head_bf16, const float* x_f32, int n_in,
                               int64_t n_rows, int T, void* scratch, int32_t* out_ids, void* stream);

}  // namespace moengine::kernels
