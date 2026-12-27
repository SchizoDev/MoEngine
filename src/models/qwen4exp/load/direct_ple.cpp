// src/models/qwen4exp/load/direct_ple.cpp - the n-gram table read from a checkpoint's shards.  See the header.
#include "moengine/models/qwen4exp/load/direct_ple.hpp"

#include "moengine/core/fp8_bits.hpp"
#include "moengine/kernels/f16_bits.hpp"
#include "moengine/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace moengine::models::qwen4exp::load {
namespace {

namespace st = moengine::safetensors;

float bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

DirectPle::DirectPle() = default;
DirectPle::~DirectPle() { close(); }

bool DirectPle::open(const SafetensorsSource& src, const DirectMeta& meta, const DirectPleOptions& opts,
                     std::string& err) {
    close();
    rows_per_shard_ = head_dim_ = 0;
    rows_ = 0;
    form_ = Form::BF16;
    open_scale_bytes_ = 0;
    if (meta.ple_layers.empty()) { err = "the model has no PLE layer, so no n-gram table"; return false; }
    const int64_t layer = meta.ple_layers.front();
    const std::string base = "model.language_model.layers." + std::to_string(layer) + ".ple.ple_embedding.";
    std::vector<moengine::ngram::PleShardExtent> weight_extents;
    std::vector<moengine::ngram::PleShardExtent> scale_extents;
    weight_extents.reserve(meta.ple_parts > 0 ? (size_t) meta.ple_parts : 0);
    scale_extents.reserve(meta.ple_parts > 0 ? (size_t) meta.ple_parts : 0);
    for (int64_t i = 0; i < meta.ple_parts; ++i) {
        const std::string module = base + "ngram_embedding.shard_" + std::to_string(i);
        const TensorBinding* w = src.find_module_weight(module);
        if (w == nullptr) { err = "the checkpoint lacks " + module + ".weight"; return false; }
        if (w->shape.size() != 2) { err = w->name + " is not a 2-D table shard"; return false; }
        Shard s;
        const TensorBinding* scale = src.find(w->weight_scale);
        const TensorBinding* global = src.find(w->global_scale);
        if (w->kind == st::ModuleWeightKind::Nvfp4) form_ = Form::Nvfp4;
        else if (w->kind == st::ModuleWeightKind::DenseBF16) form_ = Form::BF16;
        else if (w->kind == st::ModuleWeightKind::DenseF16) form_ = Form::F16;
        else if (w->kind == st::ModuleWeightKind::DenseF32) form_ = Form::F32;
        else if (w->kind == st::ModuleWeightKind::Fp8PerTensor || w->kind == st::ModuleWeightKind::Fp8Block128)
            form_ = Form::Fp8;
        else {
            err = w->name + " is stored as " + st::module_weight_kind_name(w->kind) +
                  ", which the n-gram reader does not decode (BF16, F16, F32, FP8 and NVFP4 are)";
            return false;
        }
        const int64_t cols = src.weight_cols(*w);
        if (i == 0) {
            rows_per_shard_ = (int64_t) w->shape[0];
            head_dim_ = cols;
        } else if ((int64_t) w->shape[0] != rows_per_shard_ || cols != head_dim_) {
            err = w->name + " does not match the first shard's shape";
            return false;
        }
        moengine::ngram::PleShardExtent we;
        we.path = w->shard_path;
        we.file_offset = w->file_offset;
        we.row_begin = (uint64_t) i * (uint64_t) rows_per_shard_;
        we.row_count = (uint64_t) rows_per_shard_;
        we.is_bf16 = false;   // raw stored rows: DirectPle decodes BF16/F16/F32/FP8/NVFP4 itself
        weight_extents.push_back(std::move(we));
        if (form_ == Form::Nvfp4) {
            if (scale == nullptr || global == nullptr) {
                err = w->name + ": an NVFP4 table without its scales";
                return false;
            }
            std::vector<uint8_t> raw((size_t) global->nbytes);
            if (!src.stream(*global, raw.data(), raw.size(), err)) return false;
            open_scale_bytes_ += raw.size();
            float raw_scale = 0.0f;
            const int64_t elem = global->dtype == st::Dtype::F32 ? 4
                               : global->dtype == st::Dtype::BF16 || global->dtype == st::Dtype::F16 ? 2 : 0;
            if (elem == 0) { err = w->name + ": its global scale is neither F32 nor BF16"; return false; }
            if (raw.size() >= (size_t) elem) {
                if (elem == 4) std::memcpy(&raw_scale, raw.data(), 4);
                else {
                    uint16_t h = 0;
                    std::memcpy(&h, raw.data(), 2);
                    raw_scale = global->dtype == st::Dtype::BF16 ? bf16(h) : moengine::kernels::f32_from_f16(h);
                }
            }
            if (!st::canonicalize_global_scale(raw_scale, w->global_scale_is_inverted, s.global_scale, err)) return false;
            if (!std::isfinite(s.global_scale) || s.global_scale <= 0.0f) {
                err = w->name + ": an NVFP4 table's global scale is not finite and positive";
                return false;
            }
            moengine::ngram::PleShardExtent se;
            se.path = scale->shard_path;
            se.file_offset = scale->file_offset;
            se.row_begin = (uint64_t) i * (uint64_t) rows_per_shard_;
            se.row_count = (uint64_t) rows_per_shard_;
            se.is_bf16 = false;
            scale_extents.push_back(std::move(se));
        } else if (form_ == Form::Fp8) {
            if (scale == nullptr) { err = w->name + ": an FP8 table without its scale"; return false; }
            if (scale->shape.empty() || (scale->shape.size() == 1 && scale->shape[0] == 1)) {
                std::vector<uint8_t> raw((size_t) scale->nbytes);
                if (!src.stream(*scale, raw.data(), raw.size(), err)) return false;
                open_scale_bytes_ += raw.size();
                float v = 1.0f;
                if (scale->dtype == st::Dtype::F32 && raw.size() >= 4) {
                    std::memcpy(&v, raw.data(), 4);
                } else if (raw.size() >= 2) {
                    uint16_t h = 0;
                    std::memcpy(&h, raw.data(), 2);
                    v = scale->dtype == st::Dtype::BF16 ? bf16(h) : moengine::kernels::f32_from_f16(h);
                }
                s.global_scale = v;
            } else if (scale->shape.size() == 1 && (int64_t) scale->shape[0] == rows_per_shard_) {
                s.row_scale.resize((size_t) rows_per_shard_);
                std::vector<uint8_t> raw((size_t) scale->nbytes);
                if (!src.stream(*scale, raw.data(), raw.size(), err)) return false;
                open_scale_bytes_ += raw.size();
                for (size_t r = 0; r < s.row_scale.size(); ++r) {
                    if (scale->dtype == st::Dtype::F32 && raw.size() >= (r + 1) * 4)
                        std::memcpy(&s.row_scale[r], raw.data() + r * 4, 4);
                    else if (raw.size() >= (r + 1) * 2) {
                        uint16_t h;
                        std::memcpy(&h, raw.data() + r * 2, 2);
                        s.row_scale[r] = scale->dtype == st::Dtype::BF16 ? bf16(h) : moengine::kernels::f32_from_f16(h);
                    }
                }
            } else {
                err = w->name + ": an FP8 table's scale is neither one a tensor nor one a row";
                return false;
            }
        }
        shards_.push_back(std::move(s));
    }
    rows_ = (uint64_t) rows_per_shard_ * (uint64_t) shards_.size();
    if (head_dim_ <= 0 || head_dim_ > moengine::kernels::PLE_HEAD_DIM) {
        err = "the n-gram table's rows are " + std::to_string(head_dim_) + " wide, the engine reads up to " +
              std::to_string(moengine::kernels::PLE_HEAD_DIM);
        return false;
    }
    switch (form_) {
        case Form::BF16:
        case Form::F16:
            weight_row_bytes_ = (uint32_t) (head_dim_ * 2);
            break;
        case Form::F32:
            weight_row_bytes_ = (uint32_t) (head_dim_ * 4);
            break;
        case Form::Fp8:
            weight_row_bytes_ = (uint32_t) head_dim_;
            break;
        case Form::Nvfp4:
            if (head_dim_ % 16 != 0) {
                err = "an NVFP4 n-gram table's row width must be a multiple of 16 values";
                return false;
            }
            weight_row_bytes_ = (uint32_t) (head_dim_ / 2);
            scale_row_bytes_ = (uint32_t) (head_dim_ / 16);
            break;
    }
    const uint64_t want = (uint64_t) meta.ple_rows(0);
    if (want != 0 && want != rows_)
        moengine::log::warn("moengine generate", "the n-gram table holds %llu rows, the config's heads pad to %llu: "
                                              "reading the checkpoint's", (unsigned long long) rows_,
                          (unsigned long long) want);
    moengine::ngram::PleOpenOptions ple_opts;
    ple_opts.ram = opts.ram;
    ple_opts.max_inflight = opts.max_inflight;
    ple_opts.cache_rows = opts.cache_rows;
    ple_opts.delay_us = opts.delay_us;
    if (!moengine::ngram::open_sharded_table(weight_reader_, weight_extents, weight_row_bytes_, ple_opts, err)) {
        close();
        return false;
    }
    if (form_ == Form::Nvfp4) {
        if (!moengine::ngram::open_sharded_table(scale_reader_, scale_extents, scale_row_bytes_, ple_opts, err)) {
            close();
            return false;
        }
    }
    if (!opts.ram && opts.keepalive_ms > 0) {
        weight_reader_.set_keepalive(opts.keepalive_ms, opts.keepalive_window_s);
        if (scale_reader_.is_open()) scale_reader_.set_keepalive(opts.keepalive_ms, opts.keepalive_window_s);
    }
    weight_reader_.set_injected_delay_us(opts.delay_us);
    if (scale_reader_.is_open()) scale_reader_.set_injected_delay_us(opts.delay_us);
    // Buffers for the single-token slot and the bounded prefetch ring; their addresses must stay fixed while a
    // ticket is in flight.
    pending_raw_.assign((size_t) moengine::kernels::PLE_N_HEADS * weight_row_bytes_, 0);
    pending_scale_raw_.assign(form_ == Form::Nvfp4
                                  ? (size_t) moengine::kernels::PLE_N_HEADS * scale_row_bytes_
                                  : 0,
                              0);
    for (size_t i = 0; i < kMaxPrefetch; ++i) {
        prefetch_raw_[i].assign((size_t) moengine::kernels::PLE_N_HEADS * weight_row_bytes_, 0);
        prefetch_scale_raw_[i].assign(form_ == Form::Nvfp4
                                          ? (size_t) moengine::kernels::PLE_N_HEADS * scale_row_bytes_
                                          : 0,
                                      0);
        prefetch_queued_[i] = prefetch_busy_[i] = false;
        prefetch_seq_[i] = 0;
    }
    prefetch_next_seq_ = 0;
    pending_ = false;
    // one row, so a form the shards disagree with is refused here and not at the first token
    std::vector<uint8_t> probe_w((size_t) weight_row_bytes_, 0);
    std::vector<uint8_t> probe_s((size_t) scale_row_bytes_, 0);
    const uint32_t zero = 0;
    const auto tw = weight_reader_.issue(&zero, 1, probe_w.data());
    moengine::ngram::PleReader::Ticket ts{};
    if (form_ == Form::Nvfp4) ts = scale_reader_.issue(&zero, 1, probe_s.data());
    std::string werr, serr;
    const bool ok_w = weight_reader_.collect(tw, werr);
    const bool ok_s = form_ != Form::Nvfp4 || scale_reader_.collect(ts, serr);
    if (!ok_w || !ok_s) {
        err = "the n-gram table's first row cannot be read: " + (ok_w ? serr : werr);
        close();
        return false;
    }
    std::vector<float> probe((size_t) head_dim_);
    decode_raw_row(0, probe_w.data(), form_ == Form::Nvfp4 ? probe_s.data() : nullptr, probe.data());
    for (float v : probe)
        if (!std::isfinite(v)) { err = "the n-gram table's first row is not finite"; close(); return false; }
    return true;
}

void DirectPle::close() {
    wait_prefetches();
    {
        std::lock_guard<std::mutex> lk(ring_mu_);
        pending_ = false;
        for (size_t i = 0; i < kMaxPrefetch; ++i) {
            prefetch_queued_[i] = prefetch_busy_[i] = false;
            prefetch_seq_[i] = 0;
        }
        prefetch_next_seq_ = 0;
    }
    scale_reader_.close();
    weight_reader_.close();
    shards_.clear();
    rows_ = 0;
    head_dim_ = 0;
    rows_per_shard_ = 0;
    weight_row_bytes_ = scale_row_bytes_ = 0;
    open_scale_bytes_ = 0;
    form_ = Form::BF16;
    pending_raw_.clear();
    pending_scale_raw_.clear();
    for (size_t i = 0; i < kMaxPrefetch; ++i) {
        prefetch_raw_[i].clear();
        prefetch_scale_raw_[i].clear();
    }
}

const char* DirectPle::format() const {
    switch (form_) {
        case Form::BF16: return "BF16";
        case Form::F16: return "F16";
        case Form::F32: return "F32";
        case Form::Fp8: return "FP8";
        case Form::Nvfp4: return "NVFP4";
    }
    return "?";
}

void DirectPle::decode_raw_row(uint32_t row, const uint8_t* raw_w, const uint8_t* raw_s, float* out) const {
    if (head_dim_ <= 0) return;
    if (shards_.empty() || (uint64_t) row >= rows_ || raw_w == nullptr) {
        std::fill(out, out + head_dim_, 0.0f);
        return;
    }
    const int64_t shard_index = (int64_t) (row / (uint64_t) rows_per_shard_);
    const int64_t local = (int64_t) (row % (uint64_t) rows_per_shard_);
    const Shard& s = shards_[(size_t) shard_index];
    switch (form_) {
        case Form::BF16:
        case Form::F16: {
            for (int64_t i = 0; i < head_dim_; ++i) {
                uint16_t h;
                std::memcpy(&h, raw_w + (size_t) i * 2, 2);
                out[i] = form_ == Form::BF16 ? bf16(h) : moengine::kernels::f32_from_f16(h);
            }
            break;
        }
        case Form::F32:
            std::memcpy(out, raw_w, (size_t) head_dim_ * 4);
            break;
        case Form::Fp8: {
            const float scale = s.row_scale.empty() ? s.global_scale : s.row_scale[(size_t) local];
            for (int64_t i = 0; i < head_dim_; ++i) out[i] = moengine::e4m3_to_fp32(raw_w[(size_t) i]) * scale;
            break;
        }
        case Form::Nvfp4: {
            static const float kE2M1[16] = {0.f,  .5f,  1.f,  1.5f, 2.f,  3.f,  4.f,  6.f,
                                            -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
            if (raw_s == nullptr) { std::fill(out, out + head_dim_, 0.0f); return; }
            for (int64_t i = 0; i < head_dim_; ++i) {
                const uint8_t byte = raw_w[(size_t) (i / 2)];
                const uint8_t n = (i & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 0xF);
                const float sub = moengine::ue4m3_to_fp32_half(raw_s[(size_t) (i / 16)]) * 2.0f;
                out[i] = kE2M1[n] * sub * s.global_scale;
            }
            break;
        }
    }
}

bool DirectPle::fetch_raw(const uint32_t* rows, size_t n_rows, std::vector<uint8_t>& raw_w,
                          std::vector<uint8_t>& raw_s, std::string& err) const {
    if (n_rows == 0) return true;
    if (!is_open()) { err = "the n-gram table is not open"; return false; }
    raw_w.assign(n_rows * (size_t) weight_row_bytes_, 0);
    const bool nv = form_ == Form::Nvfp4;
    if (nv) raw_s.assign(n_rows * (size_t) scale_row_bytes_, 0);
    const auto tw = weight_reader_.issue(rows, n_rows, raw_w.data());
    moengine::ngram::PleReader::Ticket ts{};
    if (nv) ts = scale_reader_.issue(rows, n_rows, raw_s.data());
    std::string werr, serr;
    const bool ok_w = weight_reader_.collect(tw, werr);
    const bool ok_s = !nv || scale_reader_.collect(ts, serr);
    if (!ok_w) { err = werr; return false; }
    if (!ok_s) { err = serr; return false; }
    return true;
}

uint64_t DirectPle::bytes_read() const {
    uint64_t bytes = open_scale_bytes_;
    if (weight_reader_.is_open()) bytes += weight_reader_.snapshot().bytes;
    if (scale_reader_.is_open()) bytes += scale_reader_.snapshot().bytes;
    return bytes;
}

uint64_t DirectPle::rows_served() const {
    return weight_reader_.is_open() ? weight_reader_.snapshot().requests : 0;
}

uint64_t DirectPle::cache_hits() const {
    return weight_reader_.is_open() ? weight_reader_.snapshot().cache_hits : 0;
}

void DirectPle::read_row(uint32_t row, float* out) const {
    if (!is_open()) {
        std::fill(out, out + head_dim_, 0.0f);
        return;
    }
    std::vector<uint8_t> raw_w, raw_s;
    std::string e;
    if (!fetch_raw(&row, 1, raw_w, raw_s, e)) {
        std::fill(out, out + head_dim_, 0.0f);
        return;
    }
    decode_raw_row(row, raw_w.data(), form_ == Form::Nvfp4 ? raw_s.data() : nullptr, out);
}

void DirectPle::gather(const uint32_t* rows16, float* out2560) const {
    if (!is_open() || rows16 == nullptr) {
        std::fill(out2560, out2560 + (size_t) moengine::kernels::PLE_N_HEADS * (size_t) head_dim_, 0.0f);
        return;
    }
    std::vector<uint8_t> raw_w, raw_s;
    std::string e;
    if (!fetch_raw(rows16, moengine::kernels::PLE_N_HEADS, raw_w, raw_s, e)) {
        std::fill(out2560, out2560 + (size_t) moengine::kernels::PLE_N_HEADS * (size_t) head_dim_, 0.0f);
        return;
    }
    const bool nv = form_ == Form::Nvfp4;
    for (int h = 0; h < moengine::kernels::PLE_N_HEADS; ++h)
        decode_raw_row(rows16[h], raw_w.data() + (size_t) h * weight_row_bytes_,
                       nv ? raw_s.data() + (size_t) h * scale_row_bytes_ : nullptr,
                       out2560 + (size_t) h * (size_t) head_dim_);
}

bool DirectPle::gather_rows(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    if (!is_open()) { err = "the n-gram table is not open"; return false; }
    const size_t n = n_tokens * (size_t) moengine::kernels::PLE_N_HEADS;
    if (n == 0) return true;
    std::vector<uint8_t> raw_w, raw_s;
    if (!fetch_raw(rows, n, raw_w, raw_s, err)) return false;
    const bool nv = form_ == Form::Nvfp4;
    for (size_t i = 0; i < n; ++i)
        decode_raw_row(rows[i], raw_w.data() + i * (size_t) weight_row_bytes_,
                       nv ? raw_s.data() + i * (size_t) scale_row_bytes_ : nullptr,
                       out + i * (size_t) head_dim_);
    return true;
}

bool DirectPle::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    return gather_rows(rows, n_tokens, out, err);
}

bool DirectPle::warm_rows(const uint32_t* rows, size_t n_tokens, std::string& err) {
    if (!is_open()) { err = "the n-gram table is not open"; return false; }
    const size_t n = n_tokens * (size_t) moengine::kernels::PLE_N_HEADS;
    if (n == 0) return true;
    std::vector<uint8_t> raw_w, raw_s;
    return fetch_raw(rows, n, raw_w, raw_s, err);
}

bool DirectPle::issue(const uint32_t* rows16) {
    if (!is_open() || rows16 == nullptr) return false;
    wait_prefetches();
    std::lock_guard<std::mutex> lk(ring_mu_);
    if (pending_) return false;
    std::memcpy(pending_rows_, rows16, sizeof(pending_rows_));
    pending_ticket_ = weight_reader_.issue(pending_rows_, moengine::kernels::PLE_N_HEADS, pending_raw_.data());
    if (form_ == Form::Nvfp4)
        pending_scale_ticket_ = scale_reader_.issue(pending_rows_, moengine::kernels::PLE_N_HEADS,
                                                    pending_scale_raw_.data());
    pending_ = true;
    return true;
}

bool DirectPle::collect(float* out2560, std::string& err) {
    if (!is_open()) { err = "the n-gram table is not open"; return false; }
    moengine::ngram::PleReader::Ticket tw{}, ts{};
    uint32_t rows[moengine::kernels::PLE_N_HEADS];
    const bool nv = form_ == Form::Nvfp4;
    {
        std::lock_guard<std::mutex> lk(ring_mu_);
        if (!pending_) { err = "DirectPle::collect without issue"; return false; }
        tw = pending_ticket_;
        if (nv) ts = pending_scale_ticket_;
        std::memcpy(rows, pending_rows_, sizeof(rows));
        pending_ = false;
    }
    std::string werr, serr;
    const bool ok_w = weight_reader_.collect(tw, werr);
    const bool ok_s = !nv || scale_reader_.collect(ts, serr);
    if (!ok_w) { err = werr; return false; }
    if (!ok_s) { err = serr; return false; }
    for (int h = 0; h < moengine::kernels::PLE_N_HEADS; ++h)
        decode_raw_row(rows[h], pending_raw_.data() + (size_t) h * weight_row_bytes_,
                       nv ? pending_scale_raw_.data() + (size_t) h * scale_row_bytes_ : nullptr,
                       out2560 + (size_t) h * (size_t) head_dim_);
    return true;
}

void DirectPle::prefetch_rows(const uint32_t* rows16) {
    if (!is_open() || rows16 == nullptr) return;
    const bool nv = form_ == Form::Nvfp4;
    for (;;) {
        size_t victim = kMaxPrefetch;
        moengine::ngram::PleReader::Ticket vw{}, vs{};
        {
            std::unique_lock<std::mutex> lk(ring_mu_);
            bool duplicate = false;
            for (size_t i = 0; i < kMaxPrefetch; ++i)
                if (prefetch_queued_[i] &&
                    std::memcmp(prefetch_keys_[i], rows16, sizeof(uint32_t) * moengine::kernels::PLE_N_HEADS) == 0) {
                    duplicate = true;
                    break;
                }
            if (duplicate) return;
            size_t free_slot = kMaxPrefetch;
            for (size_t i = 0; i < kMaxPrefetch; ++i)
                if (!prefetch_queued_[i] && !prefetch_busy_[i]) { free_slot = i; break; }
            if (free_slot < kMaxPrefetch) {
                std::memcpy(prefetch_keys_[free_slot], rows16, sizeof(uint32_t) * moengine::kernels::PLE_N_HEADS);
                prefetch_tickets_[free_slot] = weight_reader_.issue(
                    prefetch_keys_[free_slot], moengine::kernels::PLE_N_HEADS, prefetch_raw_[free_slot].data());
                if (nv)
                    prefetch_scale_tickets_[free_slot] = scale_reader_.issue(
                        prefetch_keys_[free_slot], moengine::kernels::PLE_N_HEADS,
                        prefetch_scale_raw_[free_slot].data());
                prefetch_queued_[free_slot] = true;
                prefetch_seq_[free_slot] = ++prefetch_next_seq_;
                return;
            }
            size_t oldest = kMaxPrefetch;
            uint64_t oldest_seq = UINT64_MAX;
            for (size_t i = 0; i < kMaxPrefetch; ++i)
                if (prefetch_queued_[i] && prefetch_seq_[i] < oldest_seq) {
                    oldest_seq = prefetch_seq_[i];
                    oldest = i;
                }
            if (oldest >= kMaxPrefetch) {   // every slot is being collected elsewhere
                ring_cv_.wait(lk, [&] {
                    for (size_t i = 0; i < kMaxPrefetch; ++i)
                        if (!prefetch_queued_[i] && !prefetch_busy_[i]) return true;
                    for (size_t i = 0; i < kMaxPrefetch; ++i)
                        if (prefetch_queued_[i]) return true;
                    return false;
                });
                continue;
            }
            prefetch_queued_[oldest] = false;
            prefetch_busy_[oldest] = true;
            victim = oldest;
            vw = prefetch_tickets_[oldest];
            if (nv) vs = prefetch_scale_tickets_[oldest];
        }
        std::string dummy;
        (void) weight_reader_.collect(vw, dummy);
        if (nv) (void) scale_reader_.collect(vs, dummy);
        {
            std::lock_guard<std::mutex> lk(ring_mu_);
            prefetch_busy_[victim] = false;
        }
        ring_cv_.notify_all();
        // loop: retry the duplicate check and insert into the freed slot
    }
}

void DirectPle::wait_prefetches() {
    struct Claimed {
        size_t slot;
        moengine::ngram::PleReader::Ticket w;
        moengine::ngram::PleReader::Ticket s;
        bool has_s;
    };
    for (;;) {
        Claimed batch[kMaxPrefetch];
        size_t n = 0;
        {
            std::unique_lock<std::mutex> lk(ring_mu_);
            for (size_t i = 0; i < kMaxPrefetch; ++i)
                if (prefetch_queued_[i]) {
                    prefetch_queued_[i] = false;
                    prefetch_busy_[i] = true;
                    batch[n++] = Claimed{i, prefetch_tickets_[i], prefetch_scale_tickets_[i], form_ == Form::Nvfp4};
                }
            if (n == 0) {
                bool busy = false;
                for (size_t i = 0; i < kMaxPrefetch; ++i) busy = busy || prefetch_busy_[i];
                if (!busy) return;
                ring_cv_.wait(lk, [&] {
                    for (size_t i = 0; i < kMaxPrefetch; ++i)
                        if (prefetch_busy_[i]) return false;
                    return true;
                });
                continue;
            }
        }
        std::string dummy;
        for (size_t i = 0; i < n; ++i) {
            (void) weight_reader_.collect(batch[i].w, dummy);
            if (batch[i].has_s) (void) scale_reader_.collect(batch[i].s, dummy);
        }
        {
            std::lock_guard<std::mutex> lk(ring_mu_);
            for (size_t i = 0; i < n; ++i) prefetch_busy_[batch[i].slot] = false;
        }
        ring_cv_.notify_all();
    }
}

void DirectPle::set_injected_delay_us(double us) {
    if (weight_reader_.is_open()) weight_reader_.set_injected_delay_us(us);
    if (scale_reader_.is_open()) scale_reader_.set_injected_delay_us(us);
}

void DirectPle::rearm_keepalive() {
    weight_reader_.rearm_keepalive();
    if (scale_reader_.is_open()) scale_reader_.rearm_keepalive();
}

std::string DirectPle::io_report() const {
    if (!is_open()) return {};
    const moengine::ngram::ReaderStats s = weight_reader_.snapshot();
    const moengine::ngram::ReaderStats ss = scale_reader_.is_open() ? scale_reader_.snapshot()
                                                                  : moengine::ngram::ReaderStats{};
    const uint64_t reads = s.reads + ss.reads;
    const uint64_t bytes = open_scale_bytes_ + s.bytes + ss.bytes;
    const double keep_max = std::max(s.keepalive_us_max, ss.keepalive_us_max);
    const uint64_t keep_reads = s.keepalive_reads + ss.keepalive_reads;
    char buf[400];
    int n = std::snprintf(buf, sizeof buf,
                          "ple io: %llu rows, %s, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us "
                          "p99 %.0f us, blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                          (unsigned long long) s.requests, format(),
                          s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                          (unsigned long long) reads, (double) bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                          s.wait_us / 1000.0, s.submit_us / 1000.0,
                          (unsigned long long) weight_reader_.cache_size(),
                          (unsigned long long) weight_reader_.cache_capacity());
    if (keep_reads > 0 && n > 0 && n < (int) sizeof buf)
        std::snprintf(buf + n, sizeof buf - (size_t) n, ", SSD kept awake by %llu reads (slowest %.1f ms)",
                      (unsigned long long) keep_reads, keep_max / 1000.0);
    return buf;
}

}  // namespace moengine::models::qwen4exp::load
