#include "moengine/models/nemochonk/elastic_kv.hpp"
#include "moengine/models/nemochonk/load/direct_experts.hpp"
#include "moengine/models/nemochonk/load/direct_meta.hpp"
#include "models/nemochonk/cache_layout.hpp"
#include "models/nemochonk/pretok_nemochonk.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

int fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++fails;
    }
}

void test_meta_nano() {
    const std::string json = R"({
      "dim": 3072,
      "n_layers": 72,
      "head_dim": 256,
      "hidden_dim": 12288,
      "n_heads": 16,
      "n_kv_heads": 1,
      "norm_eps": 1e-05,
      "vocab_size": 262144,
      "max_position_embeddings": 1048576,
      "dsa": {
        "topk": 2048,
        "n_heads": 4,
        "head_dim": 128,
        "norm_eps": 1e-06,
        "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off"
      },
      "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "routed_scale": 3.16,
        "expert_hidden_dim": 4096,
        "num_shared_experts": 1,
        "expert_latent_dim": 768,
        "shortcut_moe_pos1": true
      },
      "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
      "squared_relu_tanh_clamp_scale": 16.0,
      "gdp": {
        "n_qk_heads": 24,
        "n_v_heads": 24,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "num_householder": 3
      },
      "mtp": {
        "n_layers": 1,
        "depth": 3,
        "is_moe": false,
        "dsa": { "fp8_kv_cache": false }
      },
      "residual": {
        "wide_residual": {
          "num_residuals": 3,
          "retention": { "max_forget": 0.1 }
        }
      }
    })";
    moengine::models::nemochonk::load::DirectMeta m;
    std::string err;
    check(m.from_json(json, err), "DirectMeta::from_json failed");
    check(m.validate().empty(), "DirectMeta::validate failed");
    check(m.blocks.size() == 40, "expected 40 decoder blocks");
    check(m.n_gdp == 32, "expected 32 GDP layers");
    check(m.n_dsa == 8, "expected 8 DSA layers");
    check(m.n_moe == 28, "expected 28 MoE layers");
    check(m.n_dense_ffn == 4, "expected 4 Dense FFN layers");
    check(m.expert_w1_bytes() == 1671168ull, "expert_w1_bytes == 1671168");
    check(m.expert_w2_bytes() == 1671168ull, "expert_w2_bytes == 1671168");
    check(m.expert_blob_bytes() == 3342592ull, "expert_blob_bytes == 3342592");
    check(m.has_mtp && m.mtp_depth == 3 && !m.mtp_fp8_kv_cache, "MTP params keep KV in BF16");
    check(m.max_position_embeddings == 1048576, "checkpoint native context is retained");
    std::map<std::string, moengine::MetaValue> kv;
    m.gguf_kv(kv);
    check(kv["nemochonk.context_length"].u == 1048576, "native context reaches virtual pack metadata");
}

void test_mxfp4_repack() {
    // 1 row of 32 elements: elem[i] = i % 16.
    // Input (even=lo, odd=hi): byte k has elem[2k] in lo, elem[2k+1] in hi.
    uint8_t w_in[16];
    for (int k = 0; k < 16; ++k) {
        uint8_t lo = static_cast<uint8_t>((2 * k) & 0x0f);
        uint8_t hi = static_cast<uint8_t>((2 * k + 1) & 0x0f);
        w_in[k] = static_cast<uint8_t>(lo | (hi << 4));
    }
    uint8_t s_in[1] = {129};
    uint8_t out[17] = {};
    moengine::models::nemochonk::load::repack_mxfp4_matrix(w_in, s_in, out, 1, 32);
    check(out[0] == 129, "E8M0 scale preserved");
    for (int j = 0; j < 16; ++j) {
        uint8_t got_lo = out[1 + j] & 0x0f;
        uint8_t got_hi = out[1 + j] >> 4;
        check(got_lo == static_cast<uint8_t>(j & 0x0f), "repack lo nibble matches elem[j]");
        check(got_hi == static_cast<uint8_t>((j + 16) & 0x0f), "repack hi nibble matches elem[j+16]");
    }
}

void test_cache_layout() {
    using namespace moengine::models::nemochonk;
    const auto lay = running_state_layout(32, 3072 + 9216 + 4608, 4, 24, 64, 128, 3072);
    check(lay.conv_bytes == 32ull * 16896ull * 3ull * sizeof(float), "GDP conv running state bytes");
    check(lay.ssm_bytes == 32ull * 24ull * 64ull * 128ull * sizeof(float), "GDP SSM running state bytes");
    check(lay.h_last_bytes == 3072ull * sizeof(float), "MTP h_last running state bytes");
    check(sizeof(CacheStateHead) == 40, "cache state head size");
    CacheStateHead head;
    check(head.version == 2, "cache state head version 2");
    head.pos = 8192;
    head.conv_bytes = lay.conv_bytes;
    head.ssm_bytes = lay.ssm_bytes;
    head.h_last_bytes = lay.h_last_bytes;
    CacheStateHead back{};
    std::memcpy(&back, &head, sizeof(back));
    check(back.magic == head.magic && back.version == head.version && back.pos == head.pos &&
              back.conv_bytes == lay.conv_bytes && back.ssm_bytes == lay.ssm_bytes &&
              back.h_last_bytes == lay.h_last_bytes,
          "cache state head round trip");
    check(kCacheCellFormat == 2, "cache cell format is 2 (scaled FP8 main + MTP by default)");
    check(dsa_kv_row_bytes(256, false) == 528, "main FP8 KV row is 528 bytes");
    check(dsa_kv_row_bytes(256, true) == 1024, "BF16 KV row is 1024 bytes");
    check(dsa_idx_row_bytes(128) == 132, "scaled FP8 indexer row is 132 bytes");
    check(dsa_cell_bytes(256, 128) == 660, "main DSA cell bytes (528 + 132)");
    check(dsa_cell_bytes(256, 128, true) == 1156, "BF16 DSA cell bytes (1024 + 132)");
    check(cells_bytes_for(8, 1, 8192, 256, 128) == 8192ull * (8ull * 660ull + 660ull),
          "cells bytes (FP8 main + FP8 MTP default)");
    check(cells_bytes_for(8, 1, 8192, 256, 128, false, true) == 8192ull * (8ull * 660ull + 1156ull),
          "cells bytes (FP8 main + explicit BF16 MTP)");
    check(cells_bytes_for(8, 0, 0, 256, 128) == 0, "zero cells");
}

void test_pretok() {
    const std::string s = "Hello, world! 12345\n";
    std::vector<size_t> ends;
    moengine::models::nemochonk::pretok_nemochonk(s.data(), s.size(), ends);
    check(!ends.empty() && ends.back() == s.size(), "pretok covers full string");
}

void test_elastic_kv_math() {
    using namespace moengine::models::nemochonk;
    check(elastic_kv_target_tokens(0, 524288) == 0, "0 tokens stays 0");
    check(elastic_kv_target_tokens(1, 524288) == 4096, "1 token rounds to a full step");
    check(elastic_kv_target_tokens(4096, 524288) == 4096, "step boundary stays put");
    check(elastic_kv_target_tokens(4097, 524288) == 8192, "past a step rounds up");
    check(elastic_kv_target_tokens(524288, 524288) == 524288, "max_ctx stays max_ctx");
    check(elastic_kv_target_tokens(900000, 524288) == 524288, "past max_ctx clamps");
    check(elastic_kv_target_tokens(1, 2048) == 2048, "small max_ctx clamps below one step");
    check(elastic_kv_layer_bytes(4096, 256, false) == 4096ull * 528ull,
          "4096 tokens x 528 B FP8 KV row");
    check(elastic_kv_layer_bytes(4096, 256, true) == 4096ull * 1024ull,
          "4096 tokens x 1024 B BF16 KV row");
    check(elastic_kv_idx_bytes(4096, 128) == 4096ull * 132ull, "4096 tokens x 132 B indexer row");
    check(elastic_kv_layer_bytes(0, 256, false) == 0, "0 tokens is 0 bytes");
    check(elastic_kv_idx_bytes(0, 128) == 0, "0 tokens is 0 idx bytes");
    const uint64_t main_cell = 528ull + 132ull;
    const uint64_t mtp_fp8_cell = 528ull + 132ull;
    const uint64_t mtp_bf16_cell = 1024ull + 132ull;
    check(elastic_kv_total_bytes(4096, 8, 256, 128, false) == 4096ull * 8ull * main_cell,
          "8 DSA layers hold scaled FP8 KV and indexer rows");
    check(elastic_kv_total_bytes(4096, 8, 256, 128, true) == 4096ull * (8ull * main_cell + mtp_fp8_cell),
          "MTP defaults to global fp8_ds_mla KV and scaled FP8 indexer rows");
    check(elastic_kv_total_bytes(4096, 8, 256, 128, true, false, true) == 4096ull * (8ull * main_cell + mtp_bf16_cell),
          "explicit BF16 MTP override adds 1024 B KV + 132 B indexer rows");
    check(elastic_kv_total_bytes(512 * 1024, 8, 256, 128, true) ==
              512ull * 1024ull * (8ull * main_cell + mtp_fp8_cell),
          "4x512K geometry holds exact main + MTP fp8_ds_mla row sizes");

    // Releasable expert-cache bytes and elastic KV ceiling math (continuous=1 KV pool).
    constexpr uint64_t kExtent = 32ull << 20;
    constexpr uint64_t kBlob = 3174400ull;  // Nano 768x4096 MXFP4 expert blob
    check(expert_cache_releasable_bytes(0, 5000, kBlob, kExtent) == 0, "empty cache releases 0");
    // 128 * 3,174,400 = 406,323,200 B -> aligned up to 32 MiB = 402,653,184? No, 13 * 32 MiB = 436,207,616 B.
    const uint64_t min_aligned = ((128ull * kBlob + kExtent - 1ull) / kExtent) * kExtent;
    check(expert_cache_releasable_bytes(min_aligned, 5000, kBlob, kExtent) == 0, "floor-aligned cache releases 0");
    check(expert_cache_releasable_bytes(min_aligned + 3ull * kExtent, 5000, kBlob, kExtent) == 3ull * kExtent,
          "whole extents above floor are releasable");
    check(expert_cache_releasable_bytes(min_aligned + 3ull * kExtent + (16ull << 20), 5000, kBlob, kExtent) ==
              3ull * kExtent,
          "partial extent past floor is not counted as releasable");
    const uint64_t per_tok = 8ull * main_cell + mtp_fp8_cell;  // 5940 B/tok
    check(elastic_kv_ceiling_tokens(0, 1048576, 100000ull * per_tok, 8, 256, 128, true) == 100000,
          "ceiling adds spare/per_tok to backed tokens");
    check(elastic_kv_ceiling_tokens(262144, 1048576, 100000ull * per_tok, 8, 256, 128, true) == 362144,
          "ceiling includes already backed tokens");
    check(elastic_kv_ceiling_tokens(262144, 1048576, 2000000ull * per_tok, 8, 256, 128, true) == 1048576,
          "ceiling clamps to max_ctx");

    // MTP dirty-row zeroing range must stay within each ElasticArray's currently backed bytes (VMM safety).
    {
        const RowRange r = elastic_kv_backed_row_range(292228, 321221, 1048576, 294912ull * 528ull, 528);
        check(r.from == 292228 && r.count == 294912 - 292228,
              "dirty range past backed VMM extent clamps to backed rows");
    }
    {
        const RowRange r = elastic_kv_backed_row_range(300000, 321221, 1048576, 294912ull * 528ull, 528);
        check(r.count == 0, "dirty range starting at/past backed rows produces empty memset");
    }
    {
        // Indexer (132 B/row) can have more backed rows than KV (528 B/row) at the same VMM extent boundary.
        const uint64_t kv_backed = 294912ull * 528ull;
        const uint64_t idx_backed = 300000ull * 132ull;
        const RowRange kv_r = elastic_kv_backed_row_range(292228, 321221, 1048576, kv_backed, 528);
        const RowRange idx_r = elastic_kv_backed_row_range(292228, 321221, 1048576, idx_backed, 132);
        check(kv_r.count == 294912 - 292228 && idx_r.count == 300000 - 292228,
              "KV and indexer arrays clamp independently to their own backed extents");
    }
    check(elastic_kv_backed_row_range(0, 100, 1048576, 0, 528).count == 0, "unbacked array zeroes 0 rows");
    check(elastic_kv_backed_row_range(100, 100, 1048576, 1000ull * 528ull, 528).count == 0, "empty range zeroes 0 rows");
    check(elastic_kv_backed_row_range(-10, 50, 32, 1000ull * 528ull, 528).from == 0 &&
              elastic_kv_backed_row_range(-10, 50, 32, 1000ull * 528ull, 528).count == 32,
          "negative from and to past max_ctx clamp to [0, max_ctx)");
}

void test_expert_cache_shrink_regrow() {
    using namespace moengine::models::nemochonk;
    check(expert_cache_min_slots(1000) == 128, "shrink floor is 128 slots");
    check(expert_cache_min_slots(64) == 64, "floor is capped by max_slots");
    check(expert_cache_shrink_slots(0, 1000, 1000, 1000) == 0, "0 bytes sheds nothing");
    check(expert_cache_shrink_slots(1, 1000, 1000, 1000) == 1, "partial blob rounds up to one slot");
    check(expert_cache_shrink_slots(5000, 1000, 1000, 1000) == 5, "5 blobs shed 5 slots");
    check(expert_cache_shrink_slots(1, 1000, 129, 1000) == 1, "shrink stops at the floor");
    check(expert_cache_shrink_slots(1, 1000, 128, 1000) == 0, "floor never sheds");
    check(expert_cache_shrink_slots(1, 1000, 64, 64) == 0, "small cache floor never sheds");
    check(expert_cache_regrow_slots(900, 1000, 160, 100, 10) == 906, "regrow maps only free slots above reserve");
    check(expert_cache_regrow_slots(900, 1000, 100, 100, 10) == 900, "no room above reserve means no regrow");
    check(expert_cache_regrow_slots(900, 1000, 90, 100, 10) == 900, "free below reserve means no regrow");
    check(expert_cache_regrow_slots(900, 1000, 1ull << 40, 100, 10) == 1000, "regrow clamps to max_slots");
    check(expert_cache_regrow_slots(1000, 1000, 1ull << 40, 0, 10) == 1000, "full cache does not regrow");
    check(expert_cache_vram_shortfall(50, 100, 80) == 30, "shortfall counts only bytes above reserve");
    check(expert_cache_vram_shortfall(20, 100, 80) == 0, "enough free VRAM has 0 shortfall");
    check(expert_cache_vram_shortfall(20, 70, 80) == 20, "below reserve all bytes are shortfall");
    for (int active = 0; active <= 1000; active += 37) {
        const int shed = expert_cache_shrink_slots(100000, 4096, active, 1000);
        const int next = active - shed;
        check(shed >= 0 && shed <= active, "shed count is in [0, active]");
        check(next >= std::min(active, expert_cache_min_slots(1000)), "shrink never passes the floor");
        check(expert_cache_regrow_slots(next, 1000, static_cast<uint64_t>(shed) * 4096, 0, 4096) == active,
              "regrowing exactly what a shrink freed restores active slots");
    }
}

void test_decode_ctx_buckets() {
    using namespace moengine::models::nemochonk;
    constexpr int topk = 2048;
    constexpr int64_t ctx_1m = 1048576;
    check(kDecodeCtxBuckets == 10, "10 context buckets cover <=2K through 1M");
    check(decode_ctx_bucket(1, topk) == 0, "pos 1 -> bucket 0");
    check(decode_ctx_bucket(2048, topk) == 0, "pos 2K -> bucket 0");
    check(decode_ctx_bucket(2049, topk) == 1, "pos 2K+1 -> bucket 1");
    check(decode_ctx_bucket(524288, topk) == 8, "pos 512K -> bucket 8");
    check(decode_ctx_bucket(524289, topk) == 9, "pos 512K+1 -> bucket 9 (1M)");
    check(decode_ctx_bucket(ctx_1m, topk) == 9, "pos 1M -> bucket 9");
    check(decode_ctx_bucket_max_keys(0, topk, ctx_1m) == topk, "bucket 0 max_keys == topk");
    check(decode_ctx_bucket_max_keys(1, topk, ctx_1m) == 4096, "bucket 1 max_keys == 4K");
    check(decode_ctx_bucket_max_keys(8, topk, ctx_1m) == 524288, "bucket 8 max_keys == 512K");
    check(decode_ctx_bucket_max_keys(9, topk, ctx_1m) == 1048576, "bucket 9 max_keys == 1M");
    check(decode_ctx_bucket_max_keys(8, topk, 300000) == 300000, "interior bucket clamps to max_ctx");
    // Even above 1M, the top bucket spans full max_ctx rather than truncating keys or overrunning chunks.
    check(decode_ctx_bucket(ctx_1m + 4096, topk) == 9, "above 1M lands in top bucket");
    check(decode_ctx_bucket_max_keys(9, topk, ctx_1m * 2) == static_cast<int>(ctx_1m * 2),
          "top bucket always covers max_ctx");
}

}  // namespace

int main() {
    test_meta_nano();
    test_mxfp4_repack();
    test_cache_layout();
    test_pretok();
    test_elastic_kv_math();
    test_expert_cache_shrink_regrow();
    test_decode_ctx_buckets();
    if (fails == 0) {
        std::printf("nemochonk_direct_test: ok\n");
        return 0;
    }
    return 1;
}
