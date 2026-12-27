// src/models/qwen4exp/kv_hybrid.cpp - the `--kv-hybrid` spec's parser and its byte budget.
#include "moengine/models/qwen4exp/kv_hybrid.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>

namespace moengine::models::qwen4exp {
namespace {

std::string trimmed(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (unsigned char) s[b] <= ' ') ++b;
    while (e > b && (unsigned char) s[e - 1] <= ' ') --e;
    return s.substr(b, e - b);
}

std::string lowered(const std::string& s) {
    std::string r = s;
    for (char& c : r) c = (char) std::tolower((unsigned char) c);
    return r;
}

/// One `int64` at `pos`, with an optional sign (a leading `-` is a negative layer ordinal, not a separator).
bool read_int(const std::string& t, size_t& pos, int64_t& v) {
    size_t i = pos;
    bool neg = false;
    if (i < t.size() && (t[i] == '+' || t[i] == '-')) { neg = t[i] == '-'; ++i; }
    const size_t digits = i;
    int64_t n = 0;
    while (i < t.size() && t[i] >= '0' && t[i] <= '9') {
        if (n > (INT64_MAX - 9) / 10) return false;
        n = n * 10 + (t[i] - '0');
        ++i;
    }
    if (i == digits) return false;
    v = neg ? -n : n;
    pos = i;
    return true;
}

bool parse_format(const std::string& word, KvPrecision& p) {
    const std::string w = lowered(trimmed(word));
    if (w == "bf16" || w == "b16") p = KvPrecision::Bf16;
    else if (w == "fp16" || w == "f16") p = KvPrecision::Fp16;
    else if (w == "int8" || w == "i8") p = KvPrecision::Int8;
    else if (w == "nvfp4" || w == "fp4") p = KvPrecision::Nvfp4;
    else return false;
    return true;
}

/// Resolve a range token against `n` layers into inclusive ordinals [lo, hi].  `-1` is the last layer, `*` every layer.
bool parse_range(const std::string& tok, int64_t n, int64_t& lo, int64_t& hi, std::string& err) {
    if (tok == "*") {
        lo = 0;
        hi = n - 1;
        return true;
    }
    size_t pos = 0;
    int64_t a = 0;
    if (!read_int(tok, pos, a)) {
        err = "--kv-hybrid: `" + tok + "` is not an attention layer, a range or `*`";
        return false;
    }
    int64_t b = a;
    if (pos < tok.size()) {
        if (tok.compare(pos, 2, "..") == 0) pos += 2;
        else if (tok[pos] == '-') ++pos;
        else {
            err = "--kv-hybrid: `" + tok + "`: junk after the layer number";
            return false;
        }
        if (!read_int(tok, pos, b)) {
            err = "--kv-hybrid: `" + tok + "`: a range needs a layer on both sides of its separator";
            return false;
        }
    }
    if (pos != tok.size()) {
        err = "--kv-hybrid: `" + tok + "`: junk after the range";
        return false;
    }
    // attention-layer ordinals, negative from the end
    auto resolve = [n](int64_t v, int64_t& out) {
        out = v < 0 ? n + v : v;
        return out >= 0 && out < n;
    };
    if (!resolve(a, lo) || !resolve(b, hi)) {
        err = "--kv-hybrid: `" + tok + "` names an attention layer this model does not have (" + std::to_string(n) +
              " attention layers, 0.." + std::to_string(n - 1) + " or -1..-" + std::to_string(n) + ")";
        return false;
    }
    if (lo > hi) {
        err = "--kv-hybrid: `" + tok + "` counts backwards; write the range ascending (" + std::to_string(hi) + "-" +
              std::to_string(lo) + ")";
        return false;
    }
    return true;
}

}  // namespace

bool parse_kv_precision_flag(const std::string& kv, KvPrecision& out, std::string& err) {
    if (kv.empty() || kv == "auto" || kv == "bf16" || kv == "b16") {
        out = KvPrecision::Bf16;
        return true;
    }
    if (kv == "fp16" || kv == "f16") {
        out = KvPrecision::Fp16;
        return true;
    }
    if (kv == "int8" || kv == "i8") {
        out = KvPrecision::Int8;
        return true;
    }
    if (kv == "nvfp4" || kv == "fp4" || kv == "q4_0" || kv == "q4") {
        out = KvPrecision::Nvfp4;
        return true;
    }
    err = "--kv-hybrid: unsupported base --kv-cache-dtype '" + kv + "' (supported: auto, bf16, fp16, int8, nvfp4)";
    return false;
}

KvPrecision kv_precision_of_flag(const std::string& kv) {
    KvPrecision out = KvPrecision::Bf16;
    std::string ignored;
    (void) parse_kv_precision_flag(kv, out, ignored);
    return out;
}

const char* kv_precision_name(KvPrecision p) {
    switch (p) {
        case KvPrecision::Bf16: return "bf16";
        case KvPrecision::Int8: return "int8";
        case KvPrecision::Nvfp4: return "nvfp4";
        case KvPrecision::Fp16: break;
    }
    return "fp16";
}

int64_t KvHybridPolicy::count(KvPrecision p) const {
    return (int64_t) std::count(layers.begin(), layers.end(), p);
}

int64_t KvHybridPolicy::distinct() const {
    int64_t n = 0;
    for (KvPrecision p : {KvPrecision::Bf16, KvPrecision::Fp16, KvPrecision::Int8, KvPrecision::Nvfp4})
        if (std::find(layers.begin(), layers.end(), p) != layers.end()) ++n;
    return n;
}

bool parse_kv_hybrid(const std::string& spec_in, int64_t n_qsa_layers, KvPrecision base, KvHybridPolicy& out,
                     std::string& err) {
    out = KvHybridPolicy{};
    const std::string spec = trimmed(spec_in);
    out.spec = spec.empty() ? "off" : spec;
    if (n_qsa_layers <= 0) {
        err = "--kv-hybrid needs a model with full-attention layers";
        return false;
    }
    const std::string head = lowered(spec);
    if (head.empty() || head == "off") return true;   // off: the plan holds no layers, every layer takes `--kv`
    if (head == "auto") {
        // the first two and the last two attention layers INT8, the bulk NVFP4 (a model with fewer than four attention
        // layers gets as many INT8 edges as it has, and NVFP4 for the rest - the rule never reaches past the model)
        const int64_t edges = std::min<int64_t>(2, n_qsa_layers);
        out.layers.assign((size_t) n_qsa_layers, KvPrecision::Nvfp4);
        for (int64_t j = 0; j < edges; ++j) {
            out.layers[(size_t) j] = KvPrecision::Int8;
            out.layers[(size_t) (n_qsa_layers - 1 - j)] = KvPrecision::Int8;
        }
        return true;
    }
    // A `*` rule is the DEFAULT for every layer no rule names, wherever it stands (`0-1,-2--1:int8;*:nvfp4` is the
    // spelling of `auto`); an explicit rule fills the layers it names, in the order written, a later one winning an
    // overlap.  A layer no rule names at all keeps `--kv`'s format.
    std::vector<KvPrecision> layers((size_t) n_qsa_layers, base);
    std::vector<uint8_t> named((size_t) n_qsa_layers, 0);
    KvPrecision star = base;
    bool have_star = false;
    for (size_t at = 0; at <= spec.size();) {   // (a trailing ';' leaves an empty rule, which is skipped)
        const size_t end = std::min(spec.find(';', at), spec.size());
        const std::string rule = trimmed(spec.substr(at, end - at));
        at = end + 1;
        if (rule.empty()) continue;
        const size_t colon = rule.rfind(':');
        if (colon == std::string::npos) {
            err = "--kv-hybrid: `" + rule + "` names no format (fp16, int8 or nvfp4)";
            return false;
        }
        const std::string range = trimmed(rule.substr(0, colon));
        const std::string format = trimmed(rule.substr(colon + 1));
        KvPrecision p = KvPrecision::Fp16;
        if (format.empty() || !parse_format(format, p)) {
            err = "--kv-hybrid: `" + format + "` is not a KV format (fp16, int8 or nvfp4)";
            return false;
        }
        // a rule's ranges may be listed with commas (`0-1,-2--1:int8`), each resolved against the model
        for (size_t r = 0; r <= range.size();) {
            const size_t rend = std::min(range.find(',', r), range.size());
            const std::string one = trimmed(range.substr(r, rend - r));
            r = rend + 1;
            if (one.empty()) {
                err = "--kv-hybrid: `" + range + "` has an empty range";
                return false;
            }
            if (one == "*") {   // the default: every layer not named by an explicit rule
                star = p;
                have_star = true;
                continue;
            }
            int64_t lo = 0, hi = 0;
            if (!parse_range(one, n_qsa_layers, lo, hi, err)) return false;
            for (int64_t j = lo; j <= hi; ++j) {
                layers[(size_t) j] = p;
                named[(size_t) j] = 1;
            }
        }
    }
    if (have_star)
        for (int64_t j = 0; j < n_qsa_layers; ++j)
            if (!named[(size_t) j]) layers[(size_t) j] = star;
    out.layers = std::move(layers);
    return true;
}

uint64_t kv_precision_bytes_per_cell(const moengine::kernels::QsaShapes& s, KvPrecision p) {
    switch (p) {
        case KvPrecision::Int8: return moengine::kernels::kv_q8_bytes_per_cell(s);
        case KvPrecision::Nvfp4: return moengine::kernels::kv_q4_bytes_per_cell(s);
        case KvPrecision::Bf16:
        case KvPrecision::Fp16: break;
    }
    return (uint64_t) s.n_head_kv * (uint64_t) s.head_dim * 2 * 2;
}

uint64_t kv_hybrid_bytes_per_cell(const moengine::kernels::QsaShapes& s, const KvHybridPolicy& policy) {
    uint64_t b = 0;
    for (KvPrecision p : policy.layers) b += kv_precision_bytes_per_cell(s, p);
    return b;
}

uint64_t kv_uniform_bytes_per_cell(const moengine::kernels::QsaShapes& s, int64_t n_qsa_layers, KvPrecision p) {
    return n_qsa_layers > 0 ? (uint64_t) n_qsa_layers * kv_precision_bytes_per_cell(s, p) : 0;
}

uint64_t kv_hybrid_pool_bytes_for(const moengine::kernels::QsaShapes& s, const KvHybridPolicy& policy, int64_t cells) {
    const int64_t page = std::max<int64_t>(s.page_size, 1);
    const int64_t pages = cells > 0 ? (cells + page - 1) / page : 0;
    uint64_t b = 0;
    for (KvPrecision p : policy.layers)
        b += (uint64_t) pages * (uint64_t) page * kv_precision_bytes_per_cell(s, p) + 64;   // + the pool header
    return b;
}

std::string kv_hybrid_summary(const moengine::kernels::QsaShapes& s, const KvHybridPolicy& policy) {
    if (policy.off()) return "off (--kv's format on every attention layer)";
    std::string counts;
    for (KvPrecision p : {KvPrecision::Bf16, KvPrecision::Fp16, KvPrecision::Int8, KvPrecision::Nvfp4}) {
        const int64_t n = policy.count(p);
        if (n == 0) continue;
        if (!counts.empty()) counts += ", ";
        counts += std::to_string(n) + " " + kv_precision_name(p);
    }
    const int64_t n = (int64_t) policy.layers.size();
    return policy.spec + ": " + std::to_string(n) + " attention layers (" + counts + "), " +
           std::to_string(kv_hybrid_bytes_per_cell(s, policy)) + " B/cell vs fp16 " +
           std::to_string(kv_uniform_bytes_per_cell(s, n, KvPrecision::Fp16)) + " and int8 " +
           std::to_string(kv_uniform_bytes_per_cell(s, n, KvPrecision::Int8));
}

}  // namespace moengine::models::qwen4exp
