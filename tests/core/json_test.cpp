// tests/core/json_test.cpp - unit tests for unified moengine::Json parser, serializer, and forward scanner.
#include "moengine/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg);                  \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

int main() {
    using moengine::Json;
    std::string err;

    // 1. Round-trip all JSON types, UTF-16 surrogate pairs, and exact 64-bit signed/unsigned ints.
    {
        Json v;
        const std::string src =
            R"({"msg":"hi\n\"world\" \u0041 \uD83D\uDE00","neg":-9223372036854775808,"u64":18446744073709551615,"f":1.5,"ok":true,"nil":null,"arr":[1,2,3]})";
        CHECK(moengine::parse_json(src, v, err), err.c_str());
        CHECK(v.is_object(), "root object");
        CHECK(v.get("msg") && v.get("msg")->s == "hi\n\"world\" A \xF0\x9F\x98\x80", "utf8 surrogate");
        CHECK(v.get("neg") && v.get("neg")->is_int() && v.get("neg")->i64() == std::numeric_limits<int64_t>::min(), "int64 min");
        CHECK(v.get("u64") && v.get("u64")->is_int() && !v.get("u64")->neg && v.get("u64")->u64() == std::numeric_limits<uint64_t>::max(), "uint64 max");
        CHECK(v.get("f") && v.get("f")->is_float() && std::fabs(v.get("f")->as_double() - 1.5) < 1e-12, "float");
        CHECK(v.get("ok") && v.get("ok")->is_true(), "bool true");
        CHECK(v.get("nil") && v.get("nil")->is_null(), "null");
        CHECK(v.get("arr") && v.get("arr")->is_array() && v.get("arr")->items.size() == 3 && v.get("arr")->count == 3, "array");

        const std::string dumped = moengine::dump_json(v);
        Json rt;
        CHECK(moengine::parse_json(dumped, rt, err), "round-trip parse");
        CHECK(rt.get("msg")->s == v.get("msg")->s, "round-trip msg");
        CHECK(rt.get("u64")->u64() == v.get("u64")->u64(), "round-trip u64");
    }

    // 2. Insertion-order preservation for JSON Schema generation.
    {
        Json obj;
        CHECK(moengine::parse_json(R"({"z":1,"a":2,"m":3})", obj, err), "ordered object parse");
        const auto keys = obj.ordered_keys();
        CHECK(keys.size() == 3 && keys[0] == "z" && keys[1] == "a" && keys[2] == "m", "ordered keys");
        CHECK(obj.dump(/*preserve_order=*/true, /*canonical_numbers=*/true) == R"({"z":1,"a":2,"m":3})", "ordered dump");
    }

    // 3. Bounded vs unbounded array capture.
    {
        std::string big = "[";
        for (int i = 0; i < 120; ++i) {
            if (i) big += ",";
            big += std::to_string(i);
        }
        big += "]";
        Json unbounded, bounded;
        CHECK(moengine::parse_json(big, unbounded, err), "unbounded parse");
        CHECK(unbounded.items.size() == 120 && unbounded.count == 120 && unbounded.items[119].i64() == 119, "unbounded len");
        CHECK(moengine::parse_json(big, bounded, err, {.max_array_items = Json::kJsonArrayKeep}), "bounded parse");
        CHECK(bounded.items.size() == Json::kJsonArrayKeep && bounded.count == 120, "bounded cap + full count");
    }

    // 4. Error handling: trailing data, nesting limit, strict surrogates, unescaped control chars.
    {
        Json bad;
        CHECK(!moengine::parse_json("{\"a\":1} trailing", bad, err), "reject trailing");
        CHECK(!moengine::parse_json("{\"a\":\"\x01\"}", bad, err), "reject control char");
        CHECK(!moengine::parse_json(R"("\uD83D")", bad, err, {.strict_surrogates = true}), "reject unpaired high surrogate");
        CHECK(!moengine::parse_json(R"("\uDC00")", bad, err, {.strict_surrogates = true}), "reject unpaired low surrogate");
        Json repl_hi, repl_lo;
        CHECK(moengine::parse_json(R"("\uD83D")", repl_hi, err, {.strict_surrogates = false}) &&
                  repl_hi.is_string() && repl_hi.s == "\xEF\xBF\xBD",
              "non-strict unpaired high surrogate -> U+FFFD");
        CHECK(moengine::parse_json(R"("\uDC00")", repl_lo, err, {.strict_surrogates = false}) &&
                  repl_lo.is_string() && repl_lo.s == "\xEF\xBF\xBD",
              "non-strict unpaired low surrogate -> U+FFFD");
        std::string deep(300, '[');
        deep.append(300, ']');
        CHECK(!moengine::parse_json(deep, bad, err, {.max_depth = 64}), "reject deep nesting");
    }

    // 5. Forward scanner and UTF-8 helpers.
    {
        moengine::json::Scan sc{R"({"hello\u0021": 42})"};
        std::string k;
        int64_t n = 0;
        CHECK(sc.eat('{') && sc.str(k) && k == "hello!" && sc.eat(':') && sc.integer(n) && n == 42 && sc.eat('}'),
              "Scan round-trip");
        std::string utf;
        moengine::json::put_utf8(utf, 0x1F600u);
        size_t idx = 0;
        CHECK(moengine::json::next_cp(utf, idx) == 0x1F600u && idx == utf.size(), "UTF-8 round-trip");
    }

    std::printf("moengine_json tests: PASS\n");
    return 0;
}
