// src/dense/lora.cpp - Runtime LoRA adapter loader (PEFT .safetensors and GGUF LoRA binary) for dense::Model.
#include "moengine/core/on_device.hpp"
#include "moengine/dense/lora.hpp"
#include "moengine/dense/model.hpp"
#include "moengine/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace moengine::dense {

namespace {

namespace fs = std::filesystem;
constexpr uint32_t kBinAdapterMagic = 0x46554747u;  // "GGUF"

// ------------------------------------------------------------------ small JSON helpers

struct JVal {
    enum Kind { kNull, kBool, kNum, kStr, kArr, kObj } kind = kNull;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JVal> a;
    std::map<std::string, JVal> o;
    const JVal* get(const std::string& k) const {
        if (kind != kObj) return nullptr;
        auto it = o.find(k);
        return it == o.end() ? nullptr : &it->second;
    }
};

class JParser {
public:
    explicit JParser(const std::string& s) : s_(s) {}
    bool parse(JVal& out) { skip(); return val(out) && (skip(), p_ == s_.size()); }

private:
    void skip() { while (p_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_; }
    bool val(JVal& o) {
        skip();
        if (p_ >= s_.size()) return false;
        char c = s_[p_];
        if (c == '"') { o.kind = JVal::kStr; return str(o.s); }
        if (c == '{') return obj(o);
        if (c == '[') return arr(o);
        if (s_.compare(p_, 4, "true") == 0) { p_ += 4; o.kind = JVal::kBool; o.b = true; return true; }
        if (s_.compare(p_, 5, "false") == 0) { p_ += 5; o.kind = JVal::kBool; o.b = false; return true; }
        if (s_.compare(p_, 4, "null") == 0) { p_ += 4; o.kind = JVal::kNull; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return num(o);
        return false;
    }
    bool str(std::string& out) {
        if (p_ >= s_.size() || s_[p_] != '"') return false;
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\' && p_ < s_.size()) {
                char e = s_[p_++];
                if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool num(JVal& o) {
        size_t st = p_;
        if (s_[p_] == '-') ++p_;
        while (p_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[p_])) || s_[p_] == '.' ||
                                  s_[p_] == 'e' || s_[p_] == 'E' || s_[p_] == '+' || s_[p_] == '-')) {
            if ((s_[p_] == '+' || s_[p_] == '-') && p_ > st && s_[p_ - 1] != 'e' && s_[p_ - 1] != 'E') break;
            ++p_;
        }
        try { o.kind = JVal::kNum; o.n = std::stod(s_.substr(st, p_ - st)); return true; } catch (...) { return false; }
    }
    bool arr(JVal& o) {
        ++p_; o.kind = JVal::kArr; skip();
        if (p_ < s_.size() && s_[p_] == ']') { ++p_; return true; }
        while (p_ < s_.size()) {
            JVal e;
            if (!val(e)) return false;
            o.a.push_back(std::move(e));
            skip();
            if (p_ < s_.size() && s_[p_] == ']') { ++p_; return true; }
            if (p_ >= s_.size() || s_[p_] != ',') return false;
            ++p_;
        }
        return false;
    }
    bool obj(JVal& o) {
        ++p_; o.kind = JVal::kObj; skip();
        if (p_ < s_.size() && s_[p_] == '}') { ++p_; return true; }
        while (p_ < s_.size()) {
            skip();
            std::string k;
            if (!str(k)) return false;
            skip();
            if (p_ >= s_.size() || s_[p_] != ':') return false;
            ++p_;
            JVal v;
            if (!val(v)) return false;
            o.o.emplace(std::move(k), std::move(v));
            skip();
            if (p_ < s_.size() && s_[p_] == '}') { ++p_; return true; }
            if (p_ >= s_.size() || s_[p_] != ',') return false;
            ++p_;
        }
        return false;
    }
    const std::string& s_;
    size_t p_ = 0;
};

bool rd_u32(std::istream& in, uint32_t& v) {
    uint8_t b[4];
    if (!in.read(reinterpret_cast<char*>(b), 4)) return false;
    v = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
        (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    return true;
}
bool rd_u64(std::istream& in, uint64_t& v) {
    uint32_t lo = 0, hi = 0;
    if (!rd_u32(in, lo) || !rd_u32(in, hi)) return false;
    v = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    return true;
}
bool rd_f32(std::istream& in, float& v) {
    uint32_t u = 0;
    if (!rd_u32(in, u)) return false;
    std::memcpy(&v, &u, 4);
    return true;
}
bool rd_str(std::istream& in, std::string& out) {
    uint64_t n = 0;
    if (!rd_u64(in, n) || n > (16ull << 20)) return false;
    out.resize(static_cast<size_t>(n));
    return n == 0 || static_cast<bool>(in.read(out.data(), static_cast<std::streamsize>(n)));
}
bool skip_meta_val(std::istream& in, uint32_t vt, float* f32_out = nullptr, uint64_t* u64_out = nullptr) {
    static const size_t kSz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (vt < 13 && kSz[vt] != 0) {
        if (vt == 6 && f32_out != nullptr) return rd_f32(in, *f32_out);
        uint8_t b[8] = {};
        if (!in.read(reinterpret_cast<char*>(b), static_cast<std::streamsize>(kSz[vt]))) return false;
        if (u64_out) {
            uint64_t v = 0;
            for (size_t i = 0; i < kSz[vt]; ++i) v |= static_cast<uint64_t>(b[i]) << (8 * i);
            *u64_out = v;
        }
        return true;
    }
    if (vt == 8) { std::string s; return rd_str(in, s); }
    if (vt == 9) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!rd_u32(in, et) || !rd_u64(in, cnt)) return false;
        if (et < 13 && kSz[et] != 0) {
            in.seekg(static_cast<std::streamoff>(kSz[et] * cnt), std::ios::cur);
            return static_cast<bool>(in);
        }
        for (uint64_t i = 0; i < cnt; ++i) if (!skip_meta_val(in, et)) return false;
        return true;
    }
    return false;
}

float f16_to_f32(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1fu;
    uint32_t mant = bits & 0x3ffu;
    uint32_t fb = 0;
    if (exp == 0) {
        if (mant == 0) fb = sign;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3ffu;
            fb = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) fb = sign | 0x7f800000u | (mant << 13);
    else fb = sign | ((exp + 112) << 23) | (mant << 13);
    float f = 0.0f;
    std::memcpy(&f, &fb, 4);
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    // Round-to-nearest-even to BF16
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void convert_to_bf16(const uint8_t* src, uint32_t dtype, size_t n, uint16_t* dst) {
    if (dtype == 30) {
        std::memcpy(dst, src, n * 2u);
    } else if (dtype == 0) {
        const auto* fp = reinterpret_cast<const float*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(fp[i]);
    } else if (dtype == 1) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(f16_to_f32(hp[i]));
    }
}

// Permute BF16 rows [rows, rank] from GGUF interleaved layout back to MoEngine NeoX rotate_half layout.
void permute_interleaved_to_neox(uint16_t* buf, int64_t rows, int64_t rank, int32_t n_heads) {
    if (n_heads <= 0 || rows <= 0 || (rows % n_heads) != 0) return;
    const int64_t hd = rows / n_heads;
    if ((hd & 1) != 0) return;
    const int64_t half = hd / 2;
    std::vector<uint16_t> tmp(static_cast<size_t>(rows) * static_cast<size_t>(rank));
    const size_t rb = static_cast<size_t>(rank) * sizeof(uint16_t);
    for (int32_t h = 0; h < n_heads; ++h) {
        for (int64_t k = 0; k < half; ++k) {
            std::memcpy(tmp.data() + static_cast<size_t>(h * hd + k) * rank,
                        buf + static_cast<size_t>(h * hd + 2 * k) * rank, rb);
            std::memcpy(tmp.data() + static_cast<size_t>(h * hd + half + k) * rank,
                        buf + static_cast<size_t>(h * hd + 2 * k + 1) * rank, rb);
        }
    }
    std::memcpy(buf, tmp.data(), tmp.size() * sizeof(uint16_t));
}

// Map projection name (either HF or GGUF) -> (layer, slot).
// slot: 0=q, 1=k, 2=v, 3=o, 4=attn_gate, 5=gate, 6=up, 7=down.
bool parse_target_proj(const std::string& base_name, int& layer_out, int& slot_out) {
    if (base_name == "lm_head" || base_name == "output" || base_name == "output.weight") {
        layer_out = -1;
        slot_out = 0;
        return true;
    }
    // GGUF style: blk.<L>.<proj>.weight
    if (base_name.rfind("blk.", 0) == 0) {
        const size_t dot = base_name.find('.', 4);
        if (dot == std::string::npos) return false;
        try { layer_out = std::stoi(base_name.substr(4, dot - 4)); } catch (...) { return false; }
        std::string tail = base_name.substr(dot + 1);
        if (tail.size() > 7 && tail.compare(tail.size() - 7, 7, ".weight") == 0) tail.resize(tail.size() - 7);
        if (tail == "attn_q") { slot_out = 0; return true; }
        if (tail == "attn_k") { slot_out = 1; return true; }
        if (tail == "attn_v") { slot_out = 2; return true; }
        if (tail == "attn_output") { slot_out = 3; return true; }
        if (tail == "attn_gate") { slot_out = 4; return true; }
        if (tail == "ffn_gate") { slot_out = 5; return true; }
        if (tail == "ffn_up") { slot_out = 6; return true; }
        if (tail == "ffn_down") { slot_out = 7; return true; }
        return false;
    }
    // HF/PEFT style: ...layers.<L>.<subproj>
    const size_t lp = base_name.find("layers.");
    if (lp != std::string::npos) {
        const size_t st = lp + 7;
        const size_t dot = base_name.find('.', st);
        if (dot == std::string::npos) return false;
        try { layer_out = std::stoi(base_name.substr(st, dot - st)); } catch (...) { return false; }
        const std::string tail = base_name.substr(dot + 1);
        if (tail == "self_attn.q_proj") { slot_out = 0; return true; }
        if (tail == "self_attn.k_proj") { slot_out = 1; return true; }
        if (tail == "self_attn.v_proj") { slot_out = 2; return true; }
        if (tail == "self_attn.o_proj") { slot_out = 3; return true; }
        if (tail == "self_attn.gate_proj") { slot_out = 4; return true; }
        if (tail == "mlp.gate_proj") { slot_out = 5; return true; }
        if (tail == "mlp.up_proj") { slot_out = 6; return true; }
        if (tail == "mlp.down_proj") { slot_out = 7; return true; }
    }
    return false;
}

Linear* linear_for_slot(Weights& w, int layer, int slot) {
    if (layer == -1) return &w.head;
    if (layer < 0 || static_cast<size_t>(layer) >= w.layers.size()) return nullptr;
    Layer& L = w.layers[static_cast<size_t>(layer)];
    switch (slot) {
    case 0: return &L.q;
    case 1: return &L.k;
    case 2: return &L.v;
    case 3: return &L.o;
    case 4: return &L.attn_gate;
    case 5: return &L.gate;
    case 6: return &L.up;
    case 7: return &L.down;
    default: return nullptr;
    }
}

struct ParsedPair {
    int layer = -1;
    int slot = 0;
    int32_t rank = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    float alpha = 0.0f;
    bool from_gguf = false;
    std::string file_path;
    uint32_t a_dtype = 0, b_dtype = 0;
    uint64_t a_off = 0, a_bytes = 0;
    uint64_t b_off = 0, b_bytes = 0;
};

bool scan_lora_source(const std::string& path, std::vector<ParsedPair>& out, bool& use_rslora, std::string& err) {
    out.clear();
    use_rslora = false;
    fs::path p(path);
    if (fs::is_directory(p)) {
        // PEFT directory: adapter_config.json + adapter_model.safetensors
        const fs::path cfg_p = p / "adapter_config.json";
        const fs::path st_p = p / "adapter_model.safetensors";
        if (!fs::is_regular_file(st_p)) {
            err = "PEFT LoRA directory missing adapter_model.safetensors: " + path;
            return false;
        }
        float cfg_alpha = 0.0f;
        int32_t cfg_r = 0;
        if (fs::is_regular_file(cfg_p)) {
            std::ifstream cf(cfg_p);
            std::ostringstream ss;
            ss << cf.rdbuf();
            JVal jcfg;
            if (!JParser(ss.str()).parse(jcfg)) { err = "invalid JSON in " + cfg_p.string(); return false; }
            if (const JVal* v = jcfg.get("lora_alpha")) cfg_alpha = static_cast<float>(v->n);
            if (const JVal* v = jcfg.get("r")) cfg_r = static_cast<int32_t>(v->n);
            if (const JVal* v = jcfg.get("use_rslora")) use_rslora = v->b;
        }
        std::ifstream sf(st_p, std::ios::binary);
        if (!sf) { err = "cannot open " + st_p.string(); return false; }
        uint64_t hlen = 0;
        if (!rd_u64(sf, hlen) || hlen == 0 || hlen > (128ull << 20)) { err = "bad safetensors header in " + st_p.string(); return false; }
        std::string hstr(static_cast<size_t>(hlen), '\0');
        if (!sf.read(hstr.data(), static_cast<std::streamsize>(hlen))) { err = "truncated safetensors header"; return false; }
        JVal hdr;
        if (!JParser(hstr).parse(hdr) || hdr.kind != JVal::kObj) { err = "invalid safetensors JSON header"; return false; }
        const uint64_t data_base = 8u + hlen;

        std::map<std::pair<int, int>, ParsedPair> by_key;
        const std::string suf_a = ".lora_A.weight";
        const std::string suf_b = ".lora_B.weight";
        for (const auto& kv : hdr.o) {
            if (kv.first == "__metadata__" || kv.second.kind != JVal::kObj) continue;
            bool is_a = false;
            std::string base;
            if (kv.first.size() > suf_a.size() && kv.first.compare(kv.first.size() - suf_a.size(), suf_a.size(), suf_a) == 0) {
                is_a = true; base = kv.first.substr(0, kv.first.size() - suf_a.size());
            } else if (kv.first.size() > suf_b.size() && kv.first.compare(kv.first.size() - suf_b.size(), suf_b.size(), suf_b) == 0) {
                base = kv.first.substr(0, kv.first.size() - suf_b.size());
            } else {
                continue;
            }
            int layer = -1, slot = 0;
            if (!parse_target_proj(base, layer, slot)) continue;
            const std::string dt_s = kv.second.get("dtype") ? kv.second.get("dtype")->s : "";
            uint32_t dt = 0;
            if (dt_s == "F32") dt = 0;
            else if (dt_s == "F16") dt = 1;
            else if (dt_s == "BF16") dt = 30;
            else continue;
            const JVal* sh = kv.second.get("shape");
            const JVal* offs = kv.second.get("data_offsets");
            if (!sh || sh->a.size() != 2 || !offs || offs->a.size() != 2) continue;
            auto& rec = by_key[{layer, slot}];
            rec.layer = layer;
            rec.slot = slot;
            rec.file_path = st_p.string();
            rec.from_gguf = false;
            if (offs->a[0].n < 0 || offs->a[1].n < offs->a[0].n || sh->a[0].n <= 0 || sh->a[1].n <= 0) {
                err = "invalid LoRA tensor bounds/shape in PEFT dir " + path;
                return false;
            }
            const size_t esz = (dt == 0) ? 4u : 2u;
            const uint64_t o0 = static_cast<uint64_t>(offs->a[0].n);
            const uint64_t o1 = static_cast<uint64_t>(offs->a[1].n);
            const uint64_t d0 = static_cast<uint64_t>(sh->a[0].n);
            const uint64_t d1 = static_cast<uint64_t>(sh->a[1].n);
            if (d0 * d1 * esz != o1 - o0) {
                err = "LoRA tensor byte size mismatch in PEFT dir " + path;
                return false;
            }
            if (is_a) {
                if (rec.b_bytes > 0 && rec.rank != static_cast<int32_t>(d0)) {
                    err = "LoRA A/B rank mismatch in PEFT dir " + path;
                    return false;
                }
                rec.rank = static_cast<int32_t>(d0);
                rec.cols = static_cast<int64_t>(d1);
                rec.a_dtype = dt;
                rec.a_off = data_base + o0;
                rec.a_bytes = o1 - o0;
            } else {
                if (rec.a_bytes > 0 && rec.rank != static_cast<int32_t>(d1)) {
                    err = "LoRA A/B rank mismatch in PEFT dir " + path;
                    return false;
                }
                rec.rows = static_cast<int64_t>(d0);
                rec.rank = static_cast<int32_t>(d1);
                rec.b_dtype = dt;
                rec.b_off = data_base + o0;
                rec.b_bytes = o1 - o0;
            }
            rec.alpha = cfg_alpha > 0.0f ? cfg_alpha : static_cast<float>(cfg_r > 0 ? cfg_r : rec.rank);
        }
        for (auto& kv : by_key) {
            if (kv.second.a_bytes > 0 && kv.second.b_bytes > 0 && kv.second.rank > 0) {
                out.push_back(std::move(kv.second));
            }
        }
        if (out.empty()) { err = "no LoRA A/B pairs found in PEFT dir " + path; return false; }
        return true;
    }

    // Standalone binary LoRA file (GGUF adapter format)
    std::ifstream in(p, std::ios::binary);
    if (!in) { err = "cannot open LoRA file " + path; return false; }
    uint32_t magic = 0, ver = 0;
    uint64_t nt = 0, nkv = 0;
    if (!rd_u32(in, magic) || magic != kBinAdapterMagic || !rd_u32(in, ver) || (ver != 2 && ver != 3) ||
        !rd_u64(in, nt) || !rd_u64(in, nkv)) {
        err = "LoRA path is neither a PEFT directory nor a GGUF LoRA file: " + path;
        return false;
    }
    float adapter_alpha = 0.0f;
    uint32_t alignment = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k;
        uint32_t vt = 0;
        if (!rd_str(in, k) || !rd_u32(in, vt)) { err = "corrupt LoRA KV metadata"; return false; }
        float fv = 0.0f;
        uint64_t uv = 0;
        if (!skip_meta_val(in, vt, &fv, &uv)) { err = "corrupt LoRA KV value"; return false; }
        if (k == "adapter.lora.alpha" && vt == 6) adapter_alpha = fv;
        else if (k == "general.alignment" && uv >= 1 && uv <= 4096) alignment = static_cast<uint32_t>(uv);
    }
    struct RawT {
        std::string name;
        int64_t d0 = 0, d1 = 0;
        uint32_t dt = 0;
        uint64_t off = 0;
    };
    if (nt > (1ull << 20)) { err = "corrupt LoRA tensor count"; return false; }
    std::vector<RawT> raws;
    raws.reserve(static_cast<size_t>(nt));
    for (uint64_t i = 0; i < nt; ++i) {
        RawT t;
        uint32_t nd = 0;
        if (!rd_str(in, t.name) || !rd_u32(in, nd) || nd > 4) { err = "corrupt LoRA tensor header"; return false; }
        for (uint32_t d = 0; d < nd; ++d) {
            uint64_t dv = 0;
            if (!rd_u64(in, dv)) { err = "corrupt LoRA dim"; return false; }
            if (d == 0) t.d0 = static_cast<int64_t>(dv);
            else if (d == 1) t.d1 = static_cast<int64_t>(dv);
        }
        if (!rd_u32(in, t.dt) || !rd_u64(in, t.off)) { err = "corrupt LoRA tensor tail"; return false; }
        raws.push_back(std::move(t));
    }
    const std::streamoff tell_pos = in.tellg();
    if (tell_pos < 0) { err = "corrupt LoRA stream position"; return false; }
    const uint64_t pos = static_cast<uint64_t>(tell_pos);
    const uint64_t data_base = ((pos + alignment - 1) / alignment) * alignment;

    std::map<std::pair<int, int>, ParsedPair> by_key;
    const std::string suf_a = ".lora_a";
    const std::string suf_b = ".lora_b";
    for (const auto& t : raws) {
        bool is_a = false;
        std::string base;
        if (t.name.size() > suf_a.size() && t.name.compare(t.name.size() - suf_a.size(), suf_a.size(), suf_a) == 0) {
            is_a = true; base = t.name.substr(0, t.name.size() - suf_a.size());
        } else if (t.name.size() > suf_b.size() && t.name.compare(t.name.size() - suf_b.size(), suf_b.size(), suf_b) == 0) {
            base = t.name.substr(0, t.name.size() - suf_b.size());
        } else {
            continue;
        }
        int layer = -1, slot = 0;
        if (!parse_target_proj(base, layer, slot)) continue;
        const size_t esz = (t.dt == 0) ? 4u : ((t.dt == 1 || t.dt == 30) ? 2u : 0u);
        if (esz == 0) continue;
        auto& rec = by_key[{layer, slot}];
        rec.layer = layer;
        rec.slot = slot;
        rec.file_path = p.string();
        rec.from_gguf = true;
        if (t.d0 <= 0 || t.d1 <= 0) {
            err = "invalid LoRA tensor dims in " + path;
            return false;
        }
        if (is_a) {
            // GGUF lora_a dims = (cols, rank) -> row-major [rank, cols]
            if (rec.b_bytes > 0 && rec.rank != static_cast<int32_t>(t.d1)) {
                err = "LoRA A/B rank mismatch in " + path;
                return false;
            }
            rec.cols = t.d0;
            rec.rank = static_cast<int32_t>(t.d1);
            rec.a_dtype = t.dt;
            rec.a_off = data_base + t.off;
            rec.a_bytes = static_cast<uint64_t>(t.d0) * static_cast<uint64_t>(t.d1) * esz;
        } else {
            // GGUF lora_b dims = (rank, rows) -> row-major [rows, rank]
            if (rec.a_bytes > 0 && rec.rank != static_cast<int32_t>(t.d0)) {
                err = "LoRA A/B rank mismatch in " + path;
                return false;
            }
            rec.rank = static_cast<int32_t>(t.d0);
            rec.rows = t.d1;
            rec.b_dtype = t.dt;
            rec.b_off = data_base + t.off;
            rec.b_bytes = static_cast<uint64_t>(t.d0) * static_cast<uint64_t>(t.d1) * esz;
        }
        rec.alpha = adapter_alpha > 0.0f ? adapter_alpha : static_cast<float>(rec.rank);
    }
    for (auto& kv : by_key) {
        if (kv.second.a_bytes > 0 && kv.second.b_bytes > 0 && kv.second.rank > 0) {
            out.push_back(std::move(kv.second));
        }
    }
    if (out.empty()) { err = "no LoRA A/B pairs found in " + path; return false; }
    return true;
}

std::mutex g_lora_dev_mu;
std::unordered_map<const LoraOverlay*, int> g_lora_dev;

int lora_get_dev(const LoraOverlay* self) {
    const std::lock_guard<std::mutex> lk(g_lora_dev_mu);
    auto it = g_lora_dev.find(self);
    return it == g_lora_dev.end() ? -1 : it->second;
}

void lora_set_dev(const LoraOverlay* self, int dev) {
    const std::lock_guard<std::mutex> lk(g_lora_dev_mu);
    if (dev < 0) g_lora_dev.erase(self);
    else g_lora_dev[self] = dev;
}

}  // namespace

LoraOverlay::~LoraOverlay() { release(); }

void LoraOverlay::release() {
    const int dev = lora_get_dev(this);
    if (dev >= 0) {
        const core::OnDevice on(dev);
        if (d_slab_) { cudaFree(d_slab_); d_slab_ = nullptr; }
        if (d_scratch_) { cudaFree(d_scratch_); d_scratch_ = nullptr; }
    } else {
        if (d_slab_) { cudaFree(d_slab_); d_slab_ = nullptr; }
        if (d_scratch_) { cudaFree(d_scratch_); d_scratch_ = nullptr; }
    }
    lora_set_dev(this, -1);
    slab_bytes_ = 0;
    scratch_bytes_ = 0;
    max_rank_ = 0;
    host_slab_.clear();
    host_slab_.shrink_to_fit();
    entries_.clear();
}

bool LoraOverlay::estimate_vram_bytes(const std::string& path, size_t& out_bytes, std::string& err) {
    out_bytes = 0;
    if (path.empty()) return true;
    std::vector<ParsedPair> pairs;
    bool rslora = false;
    if (!scan_lora_source(path, pairs, rslora, err)) return false;
    size_t total = 0;
    int32_t mr = 0;
    for (const auto& pp : pairs) {
        const size_t ab = ((static_cast<size_t>(pp.rank) * static_cast<size_t>(pp.cols) * 2u) + 255u) & ~255u;
        const size_t bb = ((static_cast<size_t>(pp.rows) * static_cast<size_t>(pp.rank) * 2u) + 255u) & ~255u;
        total += ab + bb;
        if (pp.rank > mr) mr = pp.rank;
    }
    const size_t scratch = (static_cast<size_t>(64) * static_cast<size_t>(std::max<int32_t>(mr, 64)) * sizeof(float) + 255u) & ~255u;
    out_bytes = total + scratch;
    return true;
}

void LoraOverlay::rebind_weights(Weights& w) const {
    const auto* base = static_cast<const uint8_t*>(d_slab_);
    for (const auto& e : entries_) {
        Linear* L = linear_for_slot(w, e.layer, e.slot);
        if (L == nullptr) continue;
        L->lora.a_bf16 = base != nullptr ? (base + e.a_off) : nullptr;
        L->lora.b_bf16 = base != nullptr ? (base + e.b_off) : nullptr;
        L->lora.rank = base != nullptr ? e.rank : 0;
        L->lora.scale = base != nullptr ? e.scale : 0.0f;
    }
}

bool LoraOverlay::load(const std::string& path, float user_scale, const Geometry& g, Weights& w, std::string& err) {
    release();
    if (path.empty()) return true;

    std::vector<ParsedPair> pairs;
    bool use_rslora = false;
    if (!scan_lora_source(path, pairs, use_rslora, err)) return false;

    // Filter to pairs that match actual model projections & shapes
    std::vector<ParsedPair> valid;
    size_t total = 0;
    for (const auto& pp : pairs) {
        Linear* L = linear_for_slot(w, pp.layer, pp.slot);
        if (L == nullptr || L->w == nullptr) continue;
        if (L->rows != pp.rows || L->cols != pp.cols) {
            err = "LoRA shape mismatch at layer " + std::to_string(pp.layer) + " slot " + std::to_string(pp.slot);
            return false;
        }
        const size_t ab = ((static_cast<size_t>(pp.rank) * static_cast<size_t>(pp.cols) * 2u) + 255u) & ~255u;
        const size_t bb = ((static_cast<size_t>(pp.rows) * static_cast<size_t>(pp.rank) * 2u) + 255u) & ~255u;
        total += ab + bb;
        if (pp.rank > max_rank_) max_rank_ = pp.rank;
        valid.push_back(pp);
    }
    if (valid.empty()) {
        err = "LoRA adapter matched 0 projections on this model: " + path;
        return false;
    }

    host_slab_.assign(total, 0u);
    entries_.reserve(valid.size());
    std::ifstream in(valid[0].file_path, std::ios::binary);
    if (!in) { err = "cannot open LoRA weights file " + valid[0].file_path; return false; }

    std::vector<uint8_t> raw;
    size_t cur = 0;
    for (const auto& pp : valid) {
        const size_t a_elems = static_cast<size_t>(pp.rank) * static_cast<size_t>(pp.cols);
        const size_t b_elems = static_cast<size_t>(pp.rows) * static_cast<size_t>(pp.rank);
        const size_t a_aligned = ((a_elems * 2u) + 255u) & ~255u;
        const size_t b_aligned = ((b_elems * 2u) + 255u) & ~255u;

        // Read & convert A
        raw.resize(static_cast<size_t>(pp.a_bytes));
        in.seekg(static_cast<std::streamoff>(pp.a_off), std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(pp.a_bytes))) {
            err = "truncated read for LoRA A";
            return false;
        }
        auto* a_dst = reinterpret_cast<uint16_t*>(host_slab_.data() + cur);
        convert_to_bf16(raw.data(), pp.a_dtype, a_elems, a_dst);
        const size_t a_off = cur;
        cur += a_aligned;

        // Read & convert B
        raw.resize(static_cast<size_t>(pp.b_bytes));
        in.seekg(static_cast<std::streamoff>(pp.b_off), std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(pp.b_bytes))) {
            err = "truncated read for LoRA B";
            return false;
        }
        auto* b_dst = reinterpret_cast<uint16_t*>(host_slab_.data() + cur);
        convert_to_bf16(raw.data(), pp.b_dtype, b_elems, b_dst);

        // GGUF LoRA stores sliding-window Q/K lora_b in interleaved RoPE order: Bit-exact repack to NeoX.
        if (pp.from_gguf && pp.layer >= 0 && (pp.slot == 0 || pp.slot == 1)) {
            const bool is_sliding = (static_cast<size_t>(pp.layer) >= g.no_rope.size()) || !g.no_rope[static_cast<size_t>(pp.layer)];
            if (is_sliding) {
                const int32_t nh = (pp.slot == 0) ? g.n_head : g.n_kv;
                permute_interleaved_to_neox(b_dst, pp.rows, pp.rank, nh);
            }
        }
        const size_t b_off = cur;
        cur += b_aligned;

        BoundEntry e;
        e.layer = pp.layer;
        e.slot = pp.slot;
        e.a_off = a_off;
        e.b_off = b_off;
        e.rank = pp.rank;
        const float denom = use_rslora ? std::sqrt(static_cast<float>(pp.rank)) : static_cast<float>(pp.rank);
        e.scale = (pp.alpha / denom) * user_scale;
        entries_.push_back(e);
    }

    int dev = -1;
    (void) cudaGetDevice(&dev);
    lora_set_dev(this, dev);
    const core::OnDevice on(dev);
    slab_bytes_ = total;
    scratch_bytes_ = (static_cast<size_t>(4096) * static_cast<size_t>(std::max<int32_t>(max_rank_, 64)) * sizeof(float) + 255u) & ~255u;
    if (cudaMalloc(&d_slab_, slab_bytes_) != cudaSuccess || cudaMalloc(&d_scratch_, scratch_bytes_) != cudaSuccess) {
        release();
        err = "CUDA malloc failed for LoRA adapter (" + std::to_string(slab_bytes_ >> 20) + " MiB)";
        return false;
    }
    if (cudaMemcpy(d_slab_, host_slab_.data(), slab_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: model load
        release();
        err = "CUDA H2D failed for LoRA adapter";
        return false;
    }
    rebind_weights(w);
    moengine::log::info("moengine lora", "loaded %zu adapters (max_rank=%d, %.1f MiB BF16 in VRAM) from %s",
                        entries_.size(), max_rank_, static_cast<double>(slab_bytes_) / (1024.0 * 1024.0), path.c_str());
    return true;
}

void LoraOverlay::apply(const LoraWeight& lw, int64_t rows, int64_t cols, const float* x_f32, float* y_f32,
                        int32_t n_tokens, cudaStream_t stream) const {
    if (lw.rank <= 0 || d_scratch_ == nullptr) return;
    (void) lora_add_f32_gpu(lw, rows, cols, x_f32, y_f32, n_tokens, d_scratch_, stream, 4096);
}

bool LoraOverlay::sleep(std::string& /*err*/) {
    const int dev = lora_get_dev(this);
    if (dev >= 0) {
        const core::OnDevice on(dev);
        if (d_slab_) { cudaFree(d_slab_); d_slab_ = nullptr; }
        if (d_scratch_) { cudaFree(d_scratch_); d_scratch_ = nullptr; }
    } else {
        if (d_slab_) { cudaFree(d_slab_); d_slab_ = nullptr; }
        if (d_scratch_) { cudaFree(d_scratch_); d_scratch_ = nullptr; }
    }
    return true;
}

bool LoraOverlay::wake(Weights& w, std::string& err) {
    if (entries_.empty() || d_slab_ != nullptr) return true;
    const int dev = lora_get_dev(this);
    const core::OnDevice on(dev);
    if (cudaMalloc(&d_slab_, slab_bytes_) != cudaSuccess || cudaMalloc(&d_scratch_, scratch_bytes_) != cudaSuccess) {
        err = "CUDA malloc failed waking LoRA adapter";
        return false;
    }
    if (cudaMemcpy(d_slab_, host_slab_.data(), slab_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: WAKE reload
        err = "CUDA H2D failed waking LoRA adapter";
        return false;
    }
    rebind_weights(w);
    return true;
}

}  // namespace moengine::dense
