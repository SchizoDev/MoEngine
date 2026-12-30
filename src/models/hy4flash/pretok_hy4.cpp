// src/models/hy4flash/pretok_hy4.cpp - Exact 3-stage Split(Isolated) pre-tokenizer for Hy4.1-flash.
#include "models/hy4flash/pretok_hy4.hpp"

#include "program/tokenizer/unicode_flags.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace moengine::models::hy4flash {
namespace {

using moengine::program::tokenizer::cpt_flag_table;
using moengine::program::tokenizer::DecodedCp;
using moengine::program::tokenizer::is_ascii_letter;
using moengine::program::tokenizer::kLetter;
using moengine::program::tokenizer::kMark;
using moengine::program::tokenizer::kNumber;
using moengine::program::tokenizer::kOutOfRange;
using moengine::program::tokenizer::kPunctuation;
using moengine::program::tokenizer::kSymbol;
using moengine::program::tokenizer::kWhitespace;
using moengine::program::tokenizer::peek_cp;

inline bool is_cjk_kana(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FA5u) ||
           (cp >= 0x3040u && cp <= 0x309Fu) ||
           (cp >= 0x30A0u && cp <= 0x30FFu);
}

inline bool is_ascii_punct_set(uint32_t cp) {
    // [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]
    return (cp >= 0x21u && cp <= 0x2Fu) ||
           (cp >= 0x3Au && cp <= 0x40u) ||
           (cp >= 0x5Bu && cp <= 0x60u) ||
           (cp >= 0x7Bu && cp <= 0x7Eu);
}

inline bool is_letter(uint16_t fl) { return (fl & kLetter) != 0; }
inline bool is_mark(uint16_t fl) { return (fl & kMark) != 0; }
inline bool is_number(uint16_t fl) { return (fl & kNumber) != 0; }
inline bool is_punct_or_sym(uint16_t fl) { return (fl & (kPunctuation | kSymbol)) != 0; }
inline bool is_ws(uint16_t fl) { return (fl & kWhitespace) != 0; }
inline bool is_rn(uint32_t cp) { return cp == '\r' || cp == '\n'; }

struct Span {
    size_t beg;
    size_t end;
    bool isolated;  // true if produced as a match of an earlier Split(Isolated) stage
};

// Stage 1: Split(Isolated) on \p{N}{1,3}
void stage1_digits(const uint8_t* s, size_t size, const uint16_t* tbl, std::vector<Span>& out) {
    size_t i = 0;
    size_t plain_start = 0;
    while (i < size) {
        const DecodedCp d = peek_cp(s, size, tbl, i);
        if (is_number(d.fl)) {
            if (i > plain_start) out.push_back({plain_start, i, false});
            size_t m_end = d.next;
            int cnt = 1;
            while (cnt < 3 && m_end < size) {
                const DecodedCp d2 = peek_cp(s, size, tbl, m_end);
                if (!is_number(d2.fl)) break;
                m_end = d2.next;
                ++cnt;
            }
            out.push_back({i, m_end, true});
            i = m_end;
            plain_start = i;
        } else {
            i = d.next;
        }
    }
    if (plain_start < size) out.push_back({plain_start, size, false});
}

// Stage 2: Split(Isolated) on [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+
void stage2_cjk(const uint8_t* s, const uint16_t* tbl, const std::vector<Span>& in, std::vector<Span>& out) {
    for (const Span& sp : in) {
        if (sp.isolated) {
            out.push_back(sp);
            continue;
        }
        size_t i = sp.beg;
        size_t plain_start = sp.beg;
        while (i < sp.end) {
            const DecodedCp d = peek_cp(s, sp.end, tbl, i);
            if (is_cjk_kana(d.cp)) {
                if (i > plain_start) out.push_back({plain_start, i, false});
                size_t m_end = d.next;
                while (m_end < sp.end) {
                    const DecodedCp d2 = peek_cp(s, sp.end, tbl, m_end);
                    if (!is_cjk_kana(d2.cp)) break;
                    m_end = d2.next;
                }
                out.push_back({i, m_end, true});
                i = m_end;
                plain_start = i;
            } else {
                i = d.next;
            }
        }
        if (plain_start < sp.end) out.push_back({plain_start, sp.end, false});
    }
}

// Stage 3: Split(Isolated) on:
//   [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
//   |[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//   | ?[\p{P}\p{S}]+[\r\n]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
size_t match_stage3(const uint8_t* s, size_t end, const uint16_t* tbl, size_t i) {
    const DecodedCp c0 = peek_cp(s, end, tbl, i);
    if (c0.cp == kOutOfRange) return i;

    // Alt 1: [ascii_punct][A-Za-z]+
    if (is_ascii_punct_set(c0.cp) && c0.next < end) {
        const DecodedCp c1 = peek_cp(s, end, tbl, c0.next);
        if (is_ascii_letter(c1.cp)) {
            size_t p = c1.next;
            while (p < end) {
                const DecodedCp cn = peek_cp(s, end, tbl, p);
                if (!is_ascii_letter(cn.cp)) break;
                p = cn.next;
            }
            return p;
        }
    }

    // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    {
        size_t p = i;
        bool ok = false;
        if (!is_rn(c0.cp) && !is_letter(c0.fl) && !is_punct_or_sym(c0.fl)) {
            if (c0.next < end) {
                const DecodedCp c1 = peek_cp(s, end, tbl, c0.next);
                if (is_letter(c1.fl) || is_mark(c1.fl)) {
                    p = c1.next;
                    ok = true;
                }
            }
        }
        if (!ok && (is_letter(c0.fl) || is_mark(c0.fl))) {
            p = c0.next;
            ok = true;
        }
        if (ok) {
            while (p < end) {
                const DecodedCp cn = peek_cp(s, end, tbl, p);
                if (!is_letter(cn.fl) && !is_mark(cn.fl)) break;
                p = cn.next;
            }
            return p;
        }
    }

    // Alt 3:  ?[\p{P}\p{S}]+[\r\n]*
    {
        size_t p = i;
        DecodedCp cur = c0;
        if (cur.cp == ' ' && cur.next < end) {
            const DecodedCp nxt = peek_cp(s, end, tbl, cur.next);
            if (is_punct_or_sym(nxt.fl)) {
                p = nxt.next;
                while (p < end) {
                    const DecodedCp cn = peek_cp(s, end, tbl, p);
                    if (!is_punct_or_sym(cn.fl)) break;
                    p = cn.next;
                }
                while (p < end) {
                    const DecodedCp cn = peek_cp(s, end, tbl, p);
                    if (!is_rn(cn.cp)) break;
                    p = cn.next;
                }
                return p;
            }
        }
        if (is_punct_or_sym(cur.fl)) {
            p = cur.next;
            while (p < end) {
                const DecodedCp cn = peek_cp(s, end, tbl, p);
                if (!is_punct_or_sym(cn.fl)) break;
                p = cn.next;
            }
            while (p < end) {
                const DecodedCp cn = peek_cp(s, end, tbl, p);
                if (!is_rn(cn.cp)) break;
                p = cn.next;
            }
            return p;
        }
    }

    // Alt 4/5/6: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (is_ws(c0.fl)) {
        // Scan maximal whitespace run, remembering last \r/\n position
        size_t p = i;
        size_t last_rn_end = 0;
        size_t prev_end = i;
        while (p < end) {
            const DecodedCp cn = peek_cp(s, end, tbl, p);
            if (!is_ws(cn.fl)) break;
            if (is_rn(cn.cp)) last_rn_end = cn.next;
            prev_end = p;
            p = cn.next;
        }
        // Alt 4: \s*[\r\n]+
        if (last_rn_end > i) return last_rn_end;
        // Alt 5: \s+(?!\S) (only if followed by non-whitespace and run length >= 2, leave last space)
        if (p < end && prev_end > i) return prev_end;
        // Alt 6: \s+
        return p;
    }

    return i;
}

}  // namespace

void pretok_hy4(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    if (size == 0) return;
    const auto* s = reinterpret_cast<const uint8_t*>(text);
    const uint16_t* tbl = cpt_flag_table();

    std::vector<Span> s1, s2;
    stage1_digits(s, size, tbl, s1);
    stage2_cjk(s, tbl, s1, s2);

    for (const Span& sp : s2) {
        if (sp.isolated) {
            ends.push_back(sp.end);
            continue;
        }
        size_t i = sp.beg;
        size_t unmatched_start = sp.beg;
        while (i < sp.end) {
            const size_t m_end = match_stage3(s, sp.end, tbl, i);
            if (m_end > i) {
                if (i > unmatched_start) ends.push_back(i);
                ends.push_back(m_end);
                i = m_end;
                unmatched_start = i;
            } else {
                const DecodedCp d = peek_cp(s, sp.end, tbl, i);
                i = d.next;
            }
        }
        if (unmatched_start < sp.end) ends.push_back(sp.end);
    }
}

}  // namespace moengine::models::hy4flash
