// tests/models/nemochonk/pretok_nemochonk_test.cpp - the NemoChonk (Tekken v15) pre-tokenizer on strings whose pieces
// the exact `config.pattern` fixes. The expected pieces come from Python's `regex` module running:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
//   | ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
// (no contractions, digit runs grouped in threes from the end).
#include "models/nemochonk/pretok_nemochonk.hpp"
#include "program/tokenizer/pretok_cased.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* name;
    const char* text;
    std::vector<std::string> pieces;
};

const Case kCases[] = {
        {"empty", "", {}},
        {"nemochonk", "NemoChonk", {"Nemo", "Chonk"}},
        {"moengine", "MoEngine", {"Mo", "Engine"}},
        {"toolcall", "ToolCall", {"Tool", "Call"}},
        {"gpu100", "GPU100", {"GPU", "100"}},
        {"getelementbyid", "getElementById", {"get", "Element", "By", "Id"}},
        {"words_basic", "Hello world, hello! 42", {"Hello", " world", ",", " hello", "!", " ", "42"}},
        {"camel_pascal_acronym", "NemoChonk MoEngine ToolCall getElementById GPU100 HTTPServer2Go", {"Nemo", "Chonk", " Mo", "Engine", " Tool", "Call", " get", "Element", "By", "Id", " GPU", "100", " HTTPServer", "2", "Go"}},
        {"cased_edges", "ABCdef AbC aBC aBc HTTPServer XMLHttpRequest IOError x1Y2", {"ABCdef", " Ab", "C", " a", "BC", " a", "Bc", " HTTPServer", " XMLHttp", "Request", " IOError", " x", "1", "Y", "2"}},
        {"leading_space_punctuation", " ( \" { [ -- / \342\200\224", {" (", " \"", " {", " [", " --", " /", " \342\200\224"}},
        {"space_before_punct_sentence", "foo (bar) \"baz\" {a: [1, 2]} -- done / end \342\200\224 ok", {"foo", " (", "bar", ")", " \"", "baz", "\"", " {", "a", ":", " [", "1", ",", " ", "2", "]}", " --", " done", " /", " end", " \342\200\224", " ok"}},
        {"punctuation_standalone", " (", {" ("}},
        {"punctuation_quote", " \"", {" \""}},
        {"punctuation_brace", " {", {" {"}},
        {"punctuation_bracket", " [", {" ["}},
        {"punctuation_dashes", " --", {" --"}},
        {"punctuation_slash", " /", {" /"}},
        {"punctuation_emdash", " \342\200\224", {" \342\200\224"}},
        {"shell_script", "#!/bin/bash\nset -euo pipefail\nfor f in \"$@\"; do\n  if [ -f \"$f\" ]; then grep -nE 'foo|bar' -- \"$f\" | head -n 10; fi\ndone\n", {"#!/", "bin", "/bash", "\n", "set", " -", "euo", " pipefail", "\n", "for", " f", " in", " \"$@\";", " do", "\n", " ", " if", " [", " -", "f", " \"$", "f", "\"", " ];", " then", " grep", " -", "n", "E", " '", "foo", "|bar", "'", " --", " \"$", "f", "\"", " |", " head", " -", "n", " ", "10", ";", " fi", "\n", "done", "\n"}},
        {"shell_continuation", "echo \"a\" \\\n  && ls -la /tmp/x 2>&1\n", {"echo", " \"", "a", "\"", " \\\n", " ", " &&", " ls", " -", "la", " /", "tmp", "/x", " ", "2", ">&", "1", "\n"}},
        {"json_schema", "{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\",\"description\":\"City name\"},\"days\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":14}},\"required\":[\"location\"]}", {"{\"", "type", "\":\"", "object", "\",\"", "properties", "\":{\"", "location", "\":{\"", "type", "\":\"", "string", "\",\"", "description", "\":\"", "City", " name", "\"},\"", "days", "\":{\"", "type", "\":\"", "integer", "\",\"", "minimum", "\":", "1", ",\"", "maximum", "\":", "14", "}},\"", "required", "\":[\"", "location", "\"]}"}},
        {"json_tool_call", "[TOOL_CALLS]get_weather[ARGS]{\"location\":\"Paris, France\",\"days\":1234,\"units\":\"metric\"}", {"[TOOL", "_CALLS", "]get", "_weather", "[ARGS", "]{\"", "location", "\":\"", "Paris", ",", " France", "\",\"", "days", "\":", "1", "234", ",\"", "units", "\":\"", "metric", "\"}"}},
        {"assistant_special", "[/INST][THINK]Checking (the) file[TOOL_CALLS]read[ARGS]{\"path\":\"a.py\"}[/THINK]", {"[/", "INST", "][", "THINK", "]Checking", " (", "the", ")", " file", "[TOOL", "_CALLS", "]read", "[ARGS", "]{\"", "path", "\":\"", "a", ".py", "\"}[/", "THINK", "]"}},
        {"combining_marks", "e\314\201 Cafe\314\201 combining", {"e\314\201", " Cafe\314\201", " combining"}},
        {"combining_marks_prefix", "  \314\266 strikethrough", {" ", " \314\266", " strikethrough"}},
        {"combining_marks_between", "a\314\266b \314\266", {"a\314\266b", " \314\266"}},
        {"combining_mark_only", "\314\266", {"\314\266"}},
        {"space_combining_mark", " \314\266", {" \314\266"}},
        {"space_space_combining_mark", "  \314\266", {" ", " \314\266"}},
        {"numbers_lengths", "1 12 123 1234 12345 123456 1234567 1234567890", {"1", " ", "12", " ", "123", " ", "1", "234", " ", "12", "345", " ", "123", "456", " ", "1", "234", "567", " ", "1", "234", "567", "890"}},
        {"numbers_embedded", "id=1234567 x12345y 3.14159 007 1000000", {"id", "=", "1", "234", "567", " x", "12", "345", "y", " ", "3", ".", "14", "159", " ", "007", " ", "1", "000", "000"}},
        {"numbers_long", "12345678901234567890", {"12", "345", "678", "901", "234", "567", "890"}},
        {"crlf_mixed", "a\r\nb\r\n\r\nc\rd\n\ne", {"a", "\r\n", "b", "\r\n\r\n", "c", "\r", "d", "\n\n", "e"}},
        {"crlf_whitespace", " \t \r\n \t x  \r\n  y", {" \t \r\n", " \t", " x", "  \r\n", " ", " y"}},
        {"whitespace_leading_trailing", "  leading\n\n  trailing  ", {" ", " leading", "\n\n", " ", " trailing", "  "}},
        {"spaces", "a  b   c    ", {"a", " ", " b", "  ", " c", "    "}},
        {"tabs_spaces", "tabs\tand\tspaces   ", {"tabs", "\tand", "\tspaces", "   "}},
        {"newline_space", "a \n b\r\n c\t\n d", {"a", " \n", " b", "\r\n", " c", "\t\n", " d"}},
        {"contractions_off", "it's we're I'll they'd I'M WE'VE won't", {"it", "'s", " we", "'re", " I", "'ll", " they", "'d", " I", "'M", " WE", "'VE", " won", "'t"}},
        {"apostrophe_cases", "a'B A'b A'B foo'bar", {"a", "'B", " A", "'b", " A", "'B", " foo", "'bar"}},
        {"unicode_cased", "Gr\303\274\303\237e aus M\303\274nchen \316\221\316\230\316\227\316\235\316\221 \316\221\316\270\316\256\316\275\316\261 \320\237\321\200\320\270\320\262\320\265\321\202 \320\274\320\270\321\200", {"Gr\303\274\303\237e", " aus", " M\303\274nchen", " \316\221\316\230\316\227\316\235\316\221", " \316\221\316\270\316\256\316\275\316\261", " \320\237\321\200\320\270\320\262\320\265\321\202", " \320\274\320\270\321\200"}},
        {"unicode_cjk", "\344\275\240\345\245\275\357\274\214\344\270\226\347\225\214\357\274\201 \343\201\202\343\203\263\343\203\211\343\203\255\343\202\244\343\203\211", {"\344\275\240\345\245\275", "\357\274\214\344\270\226\347\225\214", "\357\274\201", " \343\201\202\343\203\263\343\203\211\343\203\255\343\202\244\343\203\211"}},
        {"unicode_rtl", "\331\205\330\261\330\255\330\250\330\247 \330\250\330\247\331\204\330\271\330\247\331\204\331\205", {"\331\205\330\261\330\255\330\250\330\247", " \330\250\330\247\331\204\330\271\330\247\331\204\331\205"}},
        {"unicode_titlecase", "\307\205ungla \307\204 \307\206 D\305\276 d\305\276 D\305\275", {"\307\205ungla", " \307\204", " \307\206", " D\305\276", " d\305\276", " D\305\275"}},
        {"paths", "path/to/file.txt /a/b//c\r\n/d", {"path", "/to", "/file", ".txt", " /", "a", "/b", "//", "c", "\r\n", "/d"}},
        {"url", "http://example.com/path?q=1&x=2#frag", {"http", "://", "example", ".com", "/path", "?q", "=", "1", "&x", "=", "2", "#frag"}},
        {"punct_runs", "<|tag|> !!! ??? ... -- //\r\n", {"<|", "tag", "|>", " !!!", " ???", " ...", " --", " //\r\n"}},
        {"punct_trailing_slash_crlf", "foo//\r\nbar!. \nnext", {"foo", "//\r\n", "bar", "!.", " \n", "next"}},
        {"space_punct_newline", " (foo)\r\n [bar] /baz\r\n", {" (", "foo", ")\r\n", " [", "bar", "]", " /", "baz", "\r\n"}},
        {"prefix_punct_letter", "(A [B {C \"D 'E -F /G", {"(A", " [", "B", " {", "C", " \"", "D", " '", "E", " -", "F", " /", "G"}},
        {"digit_letter_mix", "123abc abc123 A1 1A 1a a1", {"123", "abc", " abc", "123", " A", "1", " ", "1", "A", " ", "1", "a", " a", "1"}},
        {"space_letter", " a  A 1 (", {" a", " ", " A", " ", "1", " ("}},
        {"tab_and_newline_punct", "\t(\r(\n( /(", {"\t", "(\r", "(\n", "(", " /("}},
        {"control_and_del", "\001\037\177abc", {"\001\037\177", "abc"}},
        {"nbsp_unicode_space", "\302\240nbsp\302\240 \342\200\203em\342\200\203 \342\200\250sep\342\200\251", {"\302\240nbsp", "\302\240 ", "\342\200\203em", "\342\200\203 ", "\342\200\250sep", "\342\200\251"}},
        {"only_crlf", "\r\n\r\n", {"\r\n\r\n"}},
        {"single_space", " ", {" "}},
        {"trailing_newline", "line\n", {"line", "\n"}},
        {"whitespace_before_eof", "a   ", {"a", "   "}},
};

int failures = 0;

void check_case(const Case& c) {
    const std::string input(c.text);
    std::vector<size_t> ends;
    moengine::models::nemochonk::pretok_nemochonk(input.data(), input.size(), ends);

    std::vector<std::string> got;
    size_t prev = 0;
    bool shape_ok = true;
    for (size_t end : ends) {
        if (end <= prev || end > input.size()) {
            shape_ok = false;
            break;
        }
        got.push_back(input.substr(prev, end - prev));
        prev = end;
    }
    if (input.empty() ? !ends.empty() : (!shape_ok || ends.back() != input.size())) shape_ok = false;

    std::vector<size_t> direct;
    moengine::program::tokenizer::pretok_cased(input.data(), input.size(), direct, {false, true});
    const bool same_as_cased = direct == ends;

    if (!shape_ok || got != c.pieces || !same_as_cased) {
        ++failures;
        std::fprintf(stderr, "FAIL %s: input='%s'\n  got (%zu):", c.name, input.c_str(), got.size());
        for (const std::string& p : got) std::fprintf(stderr, " [%s]", p.c_str());
        std::fprintf(stderr, "\n  want(%zu):", c.pieces.size());
        for (const std::string& p : c.pieces) std::fprintf(stderr, " [%s]", p.c_str());
        std::fprintf(stderr, "\n  shape_ok=%d same_as_cased=%d\n", (int) shape_ok, (int) same_as_cased);
    }
}

}  // namespace

int main() {
    for (const Case& c : kCases) check_case(c);
    if (failures == 0) {
        std::printf("nemochonk_pretok_test: %zu cases ok\n", sizeof(kCases) / sizeof(kCases[0]));
        return 0;
    }
    std::printf("nemochonk_pretok_test: %d failures\n", failures);
    return 1;
}
