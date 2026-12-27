// tests/ngram/ple_sharded_test.cpp - multi-shard O_DIRECT PleReader: unaligned tensor offsets, shard boundaries,
// BF16 -> E4M3 conversion parity with the checkpoint loader's rounding, and cache hits. CPU/disk only.
#include "moengine/ngram/ple_reader.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace ng = moengine::ngram;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                                \
    do {                                                             \
        if (!(c)) {                                                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                       \
            std::fprintf(stderr, "\n");                              \
            ++g_fail;                                                \
        }                                                            \
    } while (0)

constexpr uint32_t kRb = 96;   // Hy4-flash Engram row: 96 E4M3 values

// Independent E4M3 reference (non-negative sorted codes 0..126), nearest with ties to the even code, saturating 448.
uint8_t e4m3_ref(float f) {
    if (!std::isfinite(f) || f == 0.0f) return 0;
    double vals[127];
    for (int c = 0; c < 127; ++c) {
        const int e = (c >> 3) & 15, m = c & 7;
        vals[c] = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp((double) m, -9);
    }
    const double x = std::min(std::fabs((double) f), 448.0);
    int best = 0;
    double bd = 1e300;
    for (int c = 0; c < 127; ++c) {
        const double d = std::fabs(x - vals[c]);
        if (d < bd || (d == bd && (c & 1) == 0)) { bd = d; best = c; }
    }
    return (uint8_t) ((f < 0.0f && best > 0) ? (best | 0x80) : best);
}

uint16_t f32_to_bf16(float f) {   // round nearest even, exact ties to even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1;
    u += 0x7FFF + lsb;
    return (uint16_t) (u >> 16);
}
float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void e4m3_row(uint32_t global_row, uint8_t* out) {
    for (uint32_t b = 0; b < kRb; ++b) out[b] = (uint8_t) ((global_row * 131u + b * 17u + 3u) & 0xFFu);
}

void bf16_row(uint32_t global_row, uint16_t* out) {
    // A spread of magnitudes, including exact E4M3 values, ties, negatives, zero, subnormal, saturation and non-finite.
    static const uint16_t special[] = {0x0000, 0x8000, 0x3F80, 0xBF80, 0x43E0, 0xC3E0, 0x7F80, 0xFF80,
                                       0x7FC0, 0x0001, 0x8001, 0x3F88, 0x3F81, 0x3C00, 0xBC00};
    for (uint32_t b = 0; b < kRb; ++b) {
        if (b < sizeof(special) / sizeof(special[0])) out[b] = special[b];
        else {
            const float v = (float) ((int) ((global_row * 37u + b * 53u) % 2001) - 1000) * 0.0137f;
            out[b] = f32_to_bf16(v);
        }
    }
}

void write_file_prefix(const std::filesystem::path& path, uint64_t offset, const uint8_t* data, size_t bytes,
                       uint8_t fill) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> pre((size_t) offset, fill);
    f.write((const char*) pre.data(), (std::streamsize) pre.size());
    f.write((const char*) data, (std::streamsize) bytes);
}

void test_sharded(const std::filesystem::path& dir) {
    const std::string p1 = (dir / "shard0.bin").string();
    const std::string p2 = (dir / "shard1_bf16.bin").string();
    const std::string p3 = (dir / "shard2.bin").string();
    const uint32_t n0 = 113, n1 = 47, n2 = 91;   // total 251 rows
    const uint64_t off0 = 137;                   // unaligned file offsets
    const uint64_t off1 = 3;
    const uint64_t off2 = 4096 + 7;

    std::vector<uint8_t> raw0((size_t) n0 * kRb);
    for (uint32_t i = 0; i < n0; ++i) e4m3_row(i, raw0.data() + (size_t) i * kRb);
    write_file_prefix(p1, off0, raw0.data(), raw0.size(), 0xA5);

    std::vector<uint8_t> raw1((size_t) n1 * kRb * 2);
    for (uint32_t i = 0; i < n1; ++i) {
        uint16_t row[kRb];
        bf16_row(n0 + i, row);
        std::memcpy(raw1.data() + (size_t) i * kRb * 2, row, sizeof row);
    }
    write_file_prefix(p2, off1, raw1.data(), raw1.size(), 0x5A);

    std::vector<uint8_t> raw2((size_t) n2 * kRb);
    for (uint32_t i = 0; i < n2; ++i) e4m3_row(n0 + n1 + i, raw2.data() + (size_t) i * kRb);
    write_file_prefix(p3, off2, raw2.data(), raw2.size(), 0x3C);

    std::vector<ng::PleShardExtent> ext = {
        {p1, off0, 0, n0, false},
        {p2, off1, n0, n1, true},
        {p3, off2, n0 + n1, n2, false},
    };
    const uint32_t total = n0 + n1 + n2;

    ng::PleOpenOptions o;
    o.max_inflight = 16;
    o.cache_rows = 512;
    ng::PleReader rd;
    std::string err;
    CHECK(ng::open_sharded_table(rd, ext, kRb, o, err), "open_sharded_table: %s", err.c_str());
    CHECK(rd.is_open() && rd.row_bytes() == kRb, "open state");
    CHECK(rd.ram_bytes() == 0, "direct reader claims RAM table");
    CHECK(rd.cache_bytes() == (512 / 8) * 8 * kRb, "cache host bytes");

    auto expected = [&](uint32_t row, uint8_t* out) {
        if (row < n0) e4m3_row(row, out);
        else if (row < n0 + n1) {
            uint16_t raw[kRb];
            bf16_row(row, raw);
            for (uint32_t b = 0; b < kRb; ++b) out[b] = e4m3_ref(bf16_to_f32(raw[b]));
        } else e4m3_row(row, out);
    };
    auto check_batch = [&](const std::vector<uint32_t>& rows, const char* what) {
        std::vector<uint8_t> out(rows.size() * kRb, 0xCC);
        const auto tk = rd.issue(rows.data(), rows.size(), out.data());
        CHECK(rd.collect(tk, err), "%s: collect: %s", what, err.c_str());
        std::vector<uint8_t> want(kRb);
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i] >= total) std::memset(want.data(), 0, kRb);
            else expected(rows[i], want.data());
            if (std::memcmp(want.data(), out.data() + i * kRb, kRb) != 0) {
                CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
                return;
            }
        }
    };

    // Every row, including the shard boundaries and rows straddling 4 KiB pages, plus out-of-range zero-fill.
    std::vector<uint32_t> all;
    for (uint32_t r = 0; r < total; ++r) all.push_back(r);
    all.push_back(total);
    all.push_back(0xFFFFFFFFu);
    check_batch(all, "all rows");

    // Cross-shard ticket: tail of shard 0, all of shard 1 (BF16), head of shard 2, duplicates and out of range.
    check_batch({n0 - 2, n0 - 1, n0, n0 + 1, n0 + 12, n0 + 30, n0 + n1 - 2, n0 + n1 - 1, n0 + n1, n0 + n1 + 1, 0,
                 n0, total, 0xFFFFFFFFu},
                "cross-shard");

    // Cache hits: the same rows again must come from the row cache (zero new reads).
    const auto before = rd.snapshot();
    check_batch({n0 - 2, n0, n0 + 12, n0 + n1 - 1, n0 + n1, 0}, "cached rows");
    const auto after = rd.snapshot();
    CHECK(after.cache_hits >= before.cache_hits + 6, "cache hits: %llu -> %llu",
          (unsigned long long) before.cache_hits, (unsigned long long) after.cache_hits);
    CHECK(after.reads == before.reads, "cached rows issued new reads: %llu -> %llu",
          (unsigned long long) before.reads, (unsigned long long) after.reads);

    // Large prefill-shaped ticket on the multi-shard table.
    std::mt19937 rng(17);
    std::vector<uint32_t> bulk(4096);
    for (auto& r : bulk) r = rng() % total;
    check_batch(bulk, "bulk");
    CHECK(rd.cache_size() <= rd.cache_capacity(), "cache bounded");
    rd.close();
    CHECK(!rd.is_open(), "close");

    // A single plain extent through open_sharded_table behaves like open_table.
    ng::PleReader one;
    CHECK(ng::open_sharded_table(one, {{p1, off0, 0, n0, false}}, kRb, o, err), "single extent: %s", err.c_str());
    {
        std::vector<uint8_t> out(3 * kRb);
        const uint32_t rows[3] = {0, 1, n0 - 1};
        const auto tk = one.issue(rows, 3, out.data());
        CHECK(one.collect(tk, err), "single extent collect: %s", err.c_str());
        std::vector<uint8_t> want(kRb);
        for (int i = 0; i < 3; ++i) {
            e4m3_row(rows[i], want.data());
            CHECK(std::memcmp(want.data(), out.data() + i * kRb, kRb) == 0, "single extent row %d", i);
        }
    }
    one.close();

    // Native BF16 preservation (~0 KLD default for Hy4.1-flash Engram: 96 BF16 elements = 192 bytes/row, zero narrowing).
    constexpr uint32_t kBf16RowBytes = kRb * 2;
    const std::string pb0 = (dir / "bf16_native_0.bin").string();
    const std::string pb1 = (dir / "bf16_native_1.bin").string();
    const uint32_t bn0 = 53, bn1 = 61;
    std::vector<uint8_t> braw0((size_t) bn0 * kBf16RowBytes);
    for (uint32_t i = 0; i < bn0; ++i) {
        uint16_t row[kRb];
        bf16_row(i, row);
        std::memcpy(braw0.data() + (size_t) i * kBf16RowBytes, row, sizeof row);
    }
    std::vector<uint8_t> braw1((size_t) bn1 * kBf16RowBytes);
    for (uint32_t i = 0; i < bn1; ++i) {
        uint16_t row[kRb];
        bf16_row(bn0 + i, row);
        std::memcpy(braw1.data() + (size_t) i * kBf16RowBytes, row, sizeof row);
    }
    write_file_prefix(pb0, 19, braw0.data(), braw0.size(), 0x11);
    write_file_prefix(pb1, 4096 - 11, braw1.data(), braw1.size(), 0x22);

    std::vector<ng::PleShardExtent> bext = {
        {pb0, 19, 0, bn0, false, ng::PleRowFormat::NativeBytes},
        {pb1, 4096 - 11, bn0, bn1, false, ng::PleRowFormat::NativeBytes},
    };
    for (bool ram_mode : {false, true}) {
        ng::PleOpenOptions bo;
        bo.ram = ram_mode;
        bo.max_inflight = 16;
        bo.cache_rows = 256;
        ng::PleReader brd;
        CHECK(ng::open_sharded_table(brd, bext, kBf16RowBytes, bo, err), "bf16 native open (ram=%d): %s",
              (int) ram_mode, err.c_str());
        CHECK(brd.row_bytes() == kBf16RowBytes, "bf16 native row_bytes");
        std::vector<uint32_t> brows = {0, 1, bn0 - 1, bn0, bn0 + 17, bn0 + bn1 - 1, bn0 + bn1};
        std::vector<uint8_t> bout(brows.size() * kBf16RowBytes, 0xEE);
        const auto tk = brd.issue(brows.data(), brows.size(), bout.data());
        CHECK(brd.collect(tk, err), "bf16 native collect (ram=%d): %s", (int) ram_mode, err.c_str());
        for (size_t i = 0; i < brows.size(); ++i) {
            uint16_t want[kRb] = {};
            if (brows[i] < bn0 + bn1) bf16_row(brows[i], want);
            CHECK(std::memcmp(want, bout.data() + i * kBf16RowBytes, kBf16RowBytes) == 0,
                  "bf16 native bit-exact mismatch (ram=%d, row=%u)", (int) ram_mode, brows[i]);
        }
        brd.close();
    }
}

}  // namespace

int main() {
    const auto tag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("moengine_ple_sharded_" + tag);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create %s: %s\n", dir.string().c_str(), ec.message().c_str());
        return 2;
    }
    test_sharded(dir);
    std::filesystem::remove_all(dir, ec);
    if (g_fail == 0) std::printf("ple_sharded_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
