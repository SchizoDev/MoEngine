// tests/program/serve_cpp_test.cpp - CPU unit & integration tests for Issue #202 pure C++ serve frontend.
#include "config.hpp"
#include "dialect.hpp"
#include "engine_client.hpp"
#include "http_server.hpp"
#include "hub.hpp"
#include "moengine/json.hpp"
#include "multimodal.hpp"
#include "router.hpp"
#include "security.hpp"

#include "moengine/platform/net.hpp"
#include "moengine/platform/system.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("FAIL (%s:%d): ", __FILE__, __LINE__);                 \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

using namespace moengine::program::serve_cpp;

struct RawHttpReply {
    int status = 0;
    std::string headers;
    std::string body;
};

RawHttpReply http_exchange(uint16_t port, const std::string& raw_req) {
    RawHttpReply rep;
    moengine::platform::TcpConn conn;
    std::string err;
    if (!moengine::platform::tcp_connect("127.0.0.1", port, conn, err)) {
        return rep;
    }
    (void) moengine::platform::tcp_write_all(conn.fd, raw_req.data(), raw_req.size());
    std::string full;
    char buf[4096];
    for (;;) {
        const int64_t n = moengine::platform::tcp_read(conn.fd, buf, sizeof(buf), 15000);
        if (n <= 0) break;
        full.append(buf, static_cast<size_t>(n));
    }
    moengine::platform::tcp_close(conn.fd);
    const size_t sep = full.find("\r\n\r\n");
    if (sep == std::string::npos) return rep;
    rep.headers = full.substr(0, sep);
    rep.body = full.substr(sep + 4);
    std::istringstream is(rep.headers);
    std::string http_ver;
    is >> http_ver >> rep.status;
    return rep;
}

void test_json() {
    std::string err;
    moengine::Json v;
    const std::string src = R"({"msg":"hi\n\"world\" \u0041 \uD83D\uDE00","n":42,"f":1.5,"ok":true,"arr":[1,2,3]})";
    CHECK(moengine::parse_json(src, v, err), "parse_json_value failed: %s", err.c_str());
    CHECK(v.is_object(), "root object");
    CHECK(v.get("n") && v.get("n")->is_int() && v.get("n")->i64() == 42, "int field");
    CHECK(v.get("ok") && v.get("ok")->is_bool() && v.get("ok")->b, "bool field");
    CHECK(v.get("msg") && v.get("msg")->s == "hi\n\"world\" A \xF0\x9F\x98\x80", "utf8 surrogate decode");

    // Verify unbounded arrays (> 100 items).
    std::string big_arr = "[";
    for (int i = 0; i < 120; ++i) {
        if (i > 0) big_arr += ",";
        big_arr += std::to_string(i);
    }
    big_arr += "]";
    moengine::Json av;
    CHECK(moengine::parse_json(big_arr, av, err), "parse big array failed: %s", err.c_str());
    CHECK(av.is_array() && av.items.size() == 120 && av.items[119].i64() == 119, "unbounded array len");

    const std::string dumped = dump_json(v);
    moengine::Json rt;
    CHECK(moengine::parse_json(dumped, rt, err), "round-trip json failed: %s", err.c_str());
    CHECK(rt.get("msg")->s == v.get("msg")->s, "round-trip string parity");
    std::printf("serve_cpp json tests: PASS\n");
}

void test_security() {
    CHECK(!exposed_without_key("127.0.0.1", ""), "loopback without key allowed");
    CHECK(!exposed_without_key("localhost", ""), "localhost without key allowed");
    CHECK(!exposed_without_key("::1", ""), "ipv6 loopback without key allowed");
    CHECK(exposed_without_key("0.0.0.0", ""), "0.0.0.0 without key refused");
    CHECK(!exposed_without_key("0.0.0.0", "secret"), "0.0.0.0 with key allowed");
    CHECK(key_matches("abc123", "abc123"), "exact key match");
    CHECK(!key_matches("abc124", "abc123"), "wrong key mismatch");
    CHECK(auth_matches("Bearer secret123", "", "secret123"), "Bearer auth");
    CHECK(auth_matches("", "secret123", "secret123"), "x-api-key auth");
    CHECK(!auth_matches("Bearer wrong", "", "secret123"), "wrong Bearer rejected");

    SecurityPolicy pol;
    std::string err;
    CHECK(build_security_policy("127.0.0.1", "", {".internal.lan"}, {"https://ui.example.com"}, pol, err),
          "build_security_policy: %s", err.c_str());
    CHECK(host_allowed("localhost:8080", pol), "localhost allowed");
    CHECK(host_allowed("api.internal.lan:8080", pol), "wildcard suffix host allowed");
    CHECK(!host_allowed("192.168.1.25:8080", pol), "non-loopback IP rejected on loopback bind");
    CHECK(!host_allowed("evil.example.com", pol), "unknown host rejected");
    CHECK(origin_allowed("https://ui.example.com", "localhost:8080", pol), "listed CORS origin allowed");
    CHECK(!origin_allowed("https://evil.example.com", "localhost:8080", pol), "foreign origin rejected");

    SecurityPolicy lan_pol;
    CHECK(build_security_policy("0.0.0.0", "secret", {}, {}, lan_pol, err), "build lan policy: %s", err.c_str());
    CHECK(host_allowed("192.168.1.25:8080", lan_pol), "LAN IPv4 allowed on 0.0.0.0 bind");
    CHECK(host_allowed("[fe80::1]:8080", lan_pol), "LAN IPv6 allowed on 0.0.0.0 bind");
    CHECK(!host_allowed("evil.example.com:8080", lan_pol), "unknown hostname still rejected on 0.0.0.0 bind");
    CHECK(!host_allowed("::::", lan_pol), "malformed IPv6 rejected on 0.0.0.0 bind");
    std::printf("serve_cpp security tests: PASS\n");
}

void test_http_and_mock_engine() {
    // Write a tiny deterministic Python mock engine speaking the exact `moengine --serve` line protocol.
    const std::string mock_path = "/tmp/moengine_serve_cpp_mock_engine.py";
    const std::string stop_flag_path = "/tmp/moengine_serve_cpp_stop_seen.txt";
    (void) std::remove(stop_flag_path.c_str());
    {
        std::ofstream mf(mock_path);
        mf << R"PY(
import sys, time

sys.stdout.write("INFO context=4096 batch_slots=1 text_prompt=1 eos_ids=0\n")
sys.stdout.write("READY 4096\n")
sys.stdout.flush()

stop_file = sys.argv[1]

while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.rstrip("\r\n")
    if line == "QUIT":
        break
    if line == "STOP":
        with open(stop_file, "w") as f:
            f.write("STOP\n")
        continue
    if line.startswith("GENT "):
        parts = line.split()
        max_new = int(parts[1])
        nbytes = int(parts[-1])
        prompt = sys.stdin.read(nbytes)
        if "SLOW_STREAM" in prompt:
            # Emit slowly and watch stdin for STOP.
            import select
            for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                r, _, _ = select.select([sys.stdin], [], [], 0.08)
                if r:
                    ctl = sys.stdin.readline().strip()
                    if ctl == "STOP":
                        with open(stop_file, "w") as f:
                            f.write("STOP\n")
                        break
                sys.stdout.write(f"TOK {ord(ch)}\n")
                sys.stdout.flush()
            sys.stdout.write("DONE 5 10 1.0 10.0 stop\n")
            sys.stdout.flush()
            continue
        reply = "Hello from C++ serve!"
        out = reply[:max_new]
        for ch in out:
            sys.stdout.write(f"TOK {ord(ch)}\n")
        sys.stdout.write(f"DONE {len(out)} {max(1, len(prompt)//4)} 1.2 2.4 {'length' if len(reply) > max_new else 'stop'}\n")
        sys.stdout.flush()
    else:
        sys.stdout.write("ERR unknown command\n")
        sys.stdout.flush()
)PY";
    }

    EngineStartOptions eopts;
    eopts.served_model_name = "mock-stage1";
    eopts.max_queued = 1;
    eopts.override_argv = {"/usr/bin/python3", "-u", mock_path, stop_flag_path};

    EngineClient engine;
    std::string err;
    if (!engine.start(eopts, err, 15000)) {
        CHECK(false, "EngineClient::start failed: %s", err.c_str());
        return;
    }
    CHECK(engine.ready() && engine.alive(), "engine ready");
    CHECK(engine.info().context == 4096 && engine.info().text_prompt, "engine info parsed");

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;  // ephemeral
    hcfg.max_body_bytes = 4096;
    CHECK(build_security_policy("127.0.0.1", "test-secret", {}, {"https://ok.local"}, hcfg.security, err),
          "build policy: %s", err.c_str());

    HttpServer server(engine, hcfg);
    if (!server.start(err)) {
        CHECK(false, "HttpServer::start failed: %s", err.c_str());
        return;
    }
    const uint16_t port = server.bound_port();
    CHECK(port > 0, "ephemeral port bound");

    // 1. GET /health (unauthenticated)
    {
        auto r = http_exchange(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r.status == 200, "GET /health expected 200, got %d", r.status);
        moengine::Json j;
        CHECK(moengine::parse_json(r.body, j, err) && j.get("status")->s == "ok", "health body: %s", r.body.c_str());
    }

    // 2. Auth enforcement on /v1/models
    {
        auto r = http_exchange(port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r.status == 401, "unauth /v1/models expected 401, got %d", r.status);
    }
    {
        auto r = http_exchange(port,
                               "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-secret\r\n\r\n");
        CHECK(r.status == 200, "auth /v1/models expected 200, got %d", r.status);
        moengine::Json j;
        CHECK(moengine::parse_json(r.body, j, err) && j.get("data")->items[0].get("id")->s == "mock-stage1",
              "models body: %s", r.body.c_str());
    }

    // 3. Method / unimplemented family / validation / payload-limit checks
    {
        auto r = http_exchange(
            port, "GET /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-secret\r\n\r\n");
        CHECK(r.status == 405, "GET /v1/chat/completions expected 405, got %d", r.status);
    }
    {
        auto r = http_exchange(
            port, "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-secret\r\nContent-Length: 2\r\n\r\n{}");
        CHECK(r.status == 501, "POST /v1/embeddings expected 501, got %d", r.status);
    }
    {
        const std::string body = R"({"messages":[{"role":"user","content":"hi"}],"n":2})";
        auto r = http_exchange(
            port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-secret\r\n"
                  "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
        CHECK(r.status == 400, "n=2 expected 400, got %d", r.status);
    }
    {
        const std::string big(5000, 'a');
        auto r = http_exchange(
            port, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-secret\r\n"
                  "Content-Length: " +
                      std::to_string(big.size()) + "\r\n\r\n" + big);
        CHECK(r.status == 413, "oversized body expected 413, got %d", r.status);
    }

    // 4. POST /v1/completions (non-streaming, chunked transfer-encoding)
    {
        const std::string body = R"({"prompt":"say hello","max_tokens":64})";
        std::ostringstream hex;
        hex << std::hex << body.size();
        auto r = http_exchange(
            port, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-secret\r\n"
                  "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n" +
                      hex.str() + "\r\n" + body + "\r\n0\r\n\r\n");
        CHECK(r.status == 200, "chunked /v1/completions expected 200, got %d", r.status);
        moengine::Json j;
        CHECK(moengine::parse_json(r.body, j, err) && j.get("choices")->items[0].get("text")->s == "Hello from C++ serve!",
              "completions body: %s", r.body.c_str());
    }

    // 5. POST /v1/chat/completions (non-streaming + stop string)
    {
        const std::string body = R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":64,"stop":["C++"]})";
        auto r = http_exchange(
            port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-secret\r\n"
                  "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
        CHECK(r.status == 200, "chat non-stream expected 200, got %d", r.status);
        moengine::Json j;
        CHECK(moengine::parse_json(r.body, j, err) &&
                  j.get("choices")->items[0].get("message")->get("content")->s == "Hello from ",
              "chat stop body: %s", r.body.c_str());
    }

    // 6. POST /v1/chat/completions (streaming SSE + include_usage)
    {
        const std::string body =
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}})";
        auto r = http_exchange(
            port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-secret\r\n"
                  "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
        CHECK(r.status == 200, "chat SSE expected 200, got %d", r.status);
        CHECK(r.headers.find("text/event-stream") != std::string::npos, "SSE content-type");
        CHECK(r.body.find("data: [DONE]") != std::string::npos, "SSE [DONE] terminator");
        CHECK(r.body.find("\"prompt_tokens\"") != std::string::npos, "SSE include_usage chunk");
        std::string assembled;
        std::istringstream is(r.body);
        for (std::string ln; std::getline(is, ln);) {
            if (ln.rfind("data: ", 0) == 0 && ln != "data: [DONE]") {
                moengine::Json cj;
                if (moengine::parse_json(ln.substr(6), cj, err) && cj.get("choices") && !cj.get("choices")->items.empty()) {
                    const moengine::Json* d = cj.get("choices")->items[0].get("delta");
                    if (d && d->get("content") && d->get("content")->is_string()) {
                        assembled += d->get("content")->s;
                    }
                }
            }
        }
        CHECK(assembled == "Hello from C++ serve!", "SSE assembled text mismatch: '%s'", assembled.c_str());
    }

    // 7. Client disconnect cancellation during slow stream -> mock child must receive STOP.
    {
        moengine::platform::TcpConn conn;
        CHECK(moengine::platform::tcp_connect("127.0.0.1", port, conn, err), "connect slow stream");
        const std::string body = R"({"prompt":"SLOW_STREAM","max_tokens":64,"stream":true})";
        const std::string req =
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-secret\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        (void) moengine::platform::tcp_write_all(conn.fd, req.data(), req.size());
        char first[256];
        const int64_t nr = moengine::platform::tcp_read(conn.fd, first, sizeof(first), 5000);
        CHECK(nr > 0, "received initial SSE bytes before disconnect");
        moengine::platform::tcp_close(conn.fd);  // abrupt disconnect!

        bool stop_seen = false;
        for (int i = 0; i < 40; ++i) {
            std::ifstream sf(stop_flag_path);
            if (sf.good()) {
                stop_seen = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        CHECK(stop_seen, "engine child did not receive STOP after client disconnect");
    }

    // 8. Server stays healthy after disconnect cancel.
    {
        const std::string body = R"({"prompt":"after cancel","max_tokens":5})";
        auto r = http_exchange(
            port, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test-secret\r\n"
                  "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
        CHECK(r.status == 200, "post-cancel /v1/completions expected 200, got %d", r.status);
        moengine::Json j;
        CHECK(moengine::parse_json(r.body, j, err) && j.get("choices")->items[0].get("text")->s == "Hello" &&
                  j.get("choices")->items[0].get("finish_reason")->s == "length",
              "post-cancel body: %s", r.body.c_str());
    }

    server.stop();
    engine.stop();
    (void) std::remove(mock_path.c_str());
    (void) std::remove(stop_flag_path.c_str());
    std::printf("serve_cpp HTTP + mock engine + SSE + disconnect cancel tests: PASS\n");
}

void test_stage2_multislot_batching() {
    // Mock multi-slot engine (`batch_slots=4`) speaking exact BGENT/TOK/DONE/BADM/BT/BDONE/BSTOP/BWAIT protocol.
    const std::string mock_path = "/tmp/moengine_serve_cpp_batch_mock.py";
    const std::string bstop_flag_path = "/tmp/moengine_serve_cpp_bstop_seen.txt";
    (void) std::remove(bstop_flag_path.c_str());
    {
        std::ofstream mf(mock_path);
        mf << R"PY(
import select, sys, time

sys.stdout.write("INFO context=8192 batch_slots=4 text_prompt=1 eos_ids=0\n")
sys.stdout.write("READY 8192\n")
sys.stdout.flush()

bstop_file = sys.argv[1]
slots = {}  # slot -> {"rem": list[str], "produced": int, "slow": bool, "max_new": int}
bwait_done = False

def read_line_nonblock(timeout):
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    if not r:
        return None
    ln = sys.stdin.readline()
    return "" if ln == "" else ln.rstrip("\r\n")

while True:
    timeout = 0.02 if slots else 1.0
    line = read_line_nonblock(timeout)
    if line == "":
        break
    if line is not None:
        if line == "QUIT":
            break
        if line.startswith("BSTOP "):
            b = int(line.split()[1])
            with open(bstop_file, "a") as f:
                f.write(f"BSTOP {b}\n")
            if b in slots:
                st = slots.pop(b)
                sys.stdout.write(f"BDONE {b} {st['produced']} cancel 5.0 0 0 1 0 0 0\n")
                sys.stdout.flush()
            continue
        if line == "STOP":
            with open(bstop_file, "a") as f:
                f.write("STOP\n")
            continue
        if line.startswith("BGENT "):
            parts = line.split()
            slot = int(parts[1])
            max_new = int(parts[2])
            nbytes = int(parts[-1])
            prompt = sys.stdin.read(nbytes)
            if "TRIGGER_BWAIT" in prompt and not bwait_done and slots:
                bwait_done = True
                sys.stdout.write(f"BWAIT {slot}\n")
                sys.stdout.flush()
                continue
            tag = "OK"
            for tok in prompt.split():
                if tok.startswith("TAG="):
                    tag = tok[4:]
                    break
            slow = ("SLOW_BATCH" in prompt)
            reply = f"REPLY:{tag}" if not slow else ("ABCDEFGHIJKLMNOPQRST" + tag)
            out = reply[:max_new]
            if len(out) <= 1:
                if out:
                    sys.stdout.write(f"TOK {ord(out[0])}\n")
                sys.stdout.write(f"DONE {len(out)} 4 1.0 1.0 {'length' if len(reply) > max_new else 'stop'}\n")
                sys.stdout.write(f"BADM {slot} 0\n")
                sys.stdout.flush()
            else:
                sys.stdout.write(f"TOK {ord(out[0])}\n")
                sys.stdout.write("DONE 1 4 1.0 1.0 length\n")
                sys.stdout.write(f"BADM {slot} 1\n")
                sys.stdout.flush()
                slots[slot] = {
                    "rem": list(out[1:]),
                    "produced": 1,
                    "slow": slow,
                    "fin": "length" if len(reply) > max_new else "stop",
                }
            continue

    # Advance one batch round across all active slots simultaneously!
    if slots:
        done_slots = []
        for b in sorted(list(slots.keys())):
            st = slots[b]
            if st["rem"]:
                ch = st["rem"].pop(0)
                st["produced"] += 1
                sys.stdout.write(f"BT {b} {ord(ch)}\n")
            if not st["rem"]:
                done_slots.append(b)
        sys.stdout.flush()
        for b in done_slots:
            st = slots.pop(b)
            sys.stdout.write(f"BDONE {b} {st['produced']} {st['fin']} 4.0 0 0 2 0 0 0\n")
        if done_slots:
            sys.stdout.flush()
        if any(s["slow"] for s in slots.values()):
            time.sleep(0.05)
)PY";
    }

    EngineStartOptions eopts;
    eopts.served_model_name = "mock-stage2-batch";
    eopts.max_queued = 16;
    eopts.override_argv = {"/usr/bin/python3", "-u", mock_path, bstop_flag_path};

    EngineClient engine;
    std::string err;
    if (!engine.start(eopts, err, 15000)) {
        CHECK(false, "Stage 2 EngineClient::start failed: %s", err.c_str());
        return;
    }
    CHECK(engine.batch_slots() == 4, "expected batch_slots=4, got %d", engine.batch_slots());

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "build policy");

    HttpServer server(engine, hcfg);
    if (!server.start(err)) {
        CHECK(false, "Stage 2 HttpServer::start failed: %s", err.c_str());
        return;
    }
    const uint16_t port = server.bound_port();

    // 1. /health reports Stage 6 + batch_slots=4
    {
        auto r = http_exchange(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r.status == 200, "stage2 /health expected 200, got %d", r.status);
        moengine::Json j;
        CHECK(moengine::parse_json(r.body, j, err) && j.get("frontend")->s == "cpp" &&
                  j.get("batch_slots")->i64() == 4,
              "stage2 health body: %s", r.body.c_str());
    }

    // 2. Four concurrent requests run across batch slots 0..3 simultaneously
    {
        std::vector<std::thread> threads;
        std::vector<std::string> results(4);
        std::vector<int> statuses(4, 0);
        for (int i = 0; i < 4; ++i) {
            threads.emplace_back([&, i] {
                const std::string body =
                    R"({"prompt":"TAG=REQ)" + std::to_string(i) + R"(","max_tokens":32})";
                auto r = http_exchange(
                    port, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body);
                statuses[i] = r.status;
                moengine::Json j;
                std::string jerr;
                if (moengine::parse_json(r.body, j, jerr) && j.get("choices") && !j.get("choices")->items.empty()) {
                    results[i] = j.get("choices")->items[0].get("text")->s;
                }
            });
        }
        for (auto& t : threads) t.join();
        for (int i = 0; i < 4; ++i) {
            CHECK(statuses[i] == 200, "batch req %d status=%d", i, statuses[i]);
            CHECK(results[i] == "REPLY:REQ" + std::to_string(i), "batch req %d got '%s'", i, results[i].c_str());
        }
    }

    // 3. Per-slot BSTOP isolation: disconnect client A while client B completes cleanly!
    {
        std::string b_text;
        int b_status = 0;
        std::thread client_b([&] {
            const std::string body = R"({"prompt":"SLOW_BATCH TAG=SURVIVOR","max_tokens":64})";
            auto r = http_exchange(
                port, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body);
            b_status = r.status;
            moengine::Json j;
            std::string jerr;
            if (moengine::parse_json(r.body, j, jerr) && j.get("choices") && !j.get("choices")->items.empty()) {
                b_text = j.get("choices")->items[0].get("text")->s;
            }
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        moengine::platform::TcpConn conn_a;
        CHECK(moengine::platform::tcp_connect("127.0.0.1", port, conn_a, err), "connect client A");
        const std::string body_a = R"({"prompt":"SLOW_BATCH TAG=VICTIM","max_tokens":64,"stream":true})";
        const std::string req_a =
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body_a.size()) + "\r\n\r\n" + body_a;
        (void) moengine::platform::tcp_write_all(conn_a.fd, req_a.data(), req_a.size());
        std::string got_a;
        char chunk_a[256];
        for (int tries = 0; tries < 50 && got_a.find("\"text\":\"B\"") == std::string::npos; ++tries) {
            const int64_t nr = moengine::platform::tcp_read(conn_a.fd, chunk_a, sizeof(chunk_a), 200);
            if (nr > 0) got_a.append(chunk_a, static_cast<size_t>(nr));
        }
        CHECK(got_a.find("\"text\":\"B\"") != std::string::npos, "client A did not reach batch streaming before disconnect");
        moengine::platform::tcp_close(conn_a.fd);  // abrupt disconnect -> must send BSTOP for A's slot only!

        client_b.join();
        CHECK(b_status == 200, "sibling client B status=%d", b_status);
        CHECK(b_text == "ABCDEFGHIJKLMNOPQRSTSURVIVOR", "sibling client B corrupted: '%s'", b_text.c_str());

        bool bstop_seen = false;
        for (int i = 0; i < 40; ++i) {
            std::ifstream bf(bstop_flag_path);
            std::stringstream ss;
            if (bf) {
                ss << bf.rdbuf();
                if (ss.str().find("BSTOP ") != std::string::npos) {
                    bstop_seen = true;
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        CHECK(bstop_seen, "engine did not receive per-slot BSTOP on batch client disconnect");
    }

    // 4. BWAIT retry: sibling occupies slot while TRIGGER_BWAIT receives BWAIT, then automatically retries after BDONE.
    {
        std::thread holder([&] {
            const std::string body = R"({"prompt":"SLOW_BATCH TAG=HOLD","max_tokens":10})";
            (void) http_exchange(
                port, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        const std::string body = R"({"prompt":"TRIGGER_BWAIT TAG=RETRIED","max_tokens":32})";
        auto r = http_exchange(
            port, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
        holder.join();
        CHECK(r.status == 200, "BWAIT retried req expected 200, got %d", r.status);
        moengine::Json j;
        CHECK(moengine::parse_json(r.body, j, err) && j.get("choices")->items[0].get("text")->s == "REPLY:RETRIED",
              "BWAIT retried body: %s", r.body.c_str());
    }

    server.stop();
    engine.stop();
    (void) std::remove(mock_path.c_str());
    (void) std::remove(bstop_flag_path.c_str());
    std::printf("serve_cpp Stage 2 multi-slot batch + BSTOP isolation + BWAIT retry tests: PASS\n");
}

void test_stage3_dialects_tools_reasoning_guided() {
    // 1. Incremental 1-byte streaming parse tests across all 4 built-in dialects (ChatML, Nemochonk, Muse, Hy4).
    auto run_1byte = [](DialectKind kind, const std::string& raw, std::string& out_reason, std::string& out_content,
                        std::vector<ParsedToolCall>& out_tools) {
        out_reason.clear();
        out_content.clear();
        out_tools.clear();
        StreamParser p(kind, true, true);
        std::vector<StreamEvent> evs;
        for (size_t i = 0; i < raw.size(); ++i) {
            evs.clear();
            p.feed(raw.substr(i, 1), evs);
            for (auto& e : evs) {
                if (e.kind == StreamEvent::Kind::Reasoning) out_reason += e.text;
                else if (e.kind == StreamEvent::Kind::Content) out_content += e.text;
                else if (e.kind == StreamEvent::Kind::ToolCall) out_tools.push_back(std::move(e.tool_call));
            }
        }
        evs.clear();
        p.finish(evs);
        for (auto& e : evs) {
            if (e.kind == StreamEvent::Kind::Reasoning) out_reason += e.text;
            else if (e.kind == StreamEvent::Kind::Content) out_content += e.text;
            else if (e.kind == StreamEvent::Kind::ToolCall) out_tools.push_back(std::move(e.tool_call));
        }
    };

    {
        std::string r, c;
        std::vector<ParsedToolCall> t;
        run_1byte(DialectKind::InstBracket,
                  "[THINK]plan step[/THINK]Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Tokyo\"}[TOOL_CALLS]ping[ARGS]{}",
                  r, c, t);
        CHECK(r == "plan step", "inst_bracket reasoning: '%s'", r.c_str());
        CHECK(c == "Checking.", "inst_bracket content: '%s'", c.c_str());
        CHECK(t.size() == 2 && t[0].name == "get_weather" && t[1].name == "ping", "inst_bracket tool count=%zu", t.size());
    }
    {
        std::string r, c;
        std::vector<ParsedToolCall> t;
        run_1byte(DialectKind::AddressedAtem,
                  " to=self<|message|>thinking deep<|eom|><|start|>assistant to=tool<|message|>"
                  "<atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"n\">42</atem:parameter>"
                  "</atem:invoke></atem:function_calls><|eom|><|start|>assistant to=user<|message|>Done!<|eot|>",
                  r, c, t);
        CHECK(r == "thinking deep", "addressed_atem reasoning: '%s'", r.c_str());
        CHECK(c == "Done!", "addressed_atem content: '%s'", c.c_str());
        CHECK(t.size() == 1 && t[0].name == "lookup" && t[0].arguments_json.find("42") != std::string::npos,
              "addressed_atem tool: '%s'", t.empty() ? "" : t[0].arguments_json.c_str());
    }
    {
        std::string r, c;
        std::vector<ParsedToolCall> t;
        run_1byte(DialectKind::OpensourceXml,
                  "<think:opensource>xml thought</think:opensource>Answer.<tool_calls:opensource>"
                  "<tool_call:opensource>calc<arg_key:opensource>x</arg_key:opensource><arg_value:opensource>7</arg_value:opensource>"
                  "</tool_call:opensource></tool_calls:opensource>",
                  r, c, t);
        CHECK(r == "xml thought", "opensource_xml reasoning: '%s'", r.c_str());
        CHECK(c == "Answer.", "opensource_xml content: '%s'", c.c_str());
        CHECK(t.size() == 1 && t[0].name == "calc" && t[0].arguments_json.find("7") != std::string::npos, "opensource_xml tool");
    }
    {
        std::string r, c;
        std::vector<ParsedToolCall> t;
        run_1byte(DialectKind::ChatML,
                  "<think>chatml thought</think>\nHi!<tool_call>{\"name\":\"search\",\"arguments\":{\"q\":\"moengine\"}}</tool_call>",
                  r, c, t);
        CHECK(r == "chatml thought", "chatml reasoning: '%s'", r.c_str());
        CHECK(c == "Hi!", "chatml content: '%s'", c.c_str());
        CHECK(t.size() == 1 && t[0].name == "search", "chatml tool");
    }
    {
        std::string r, c;
        std::vector<ParsedToolCall> t;
        run_1byte(DialectKind::MessageBlock,
                  "<|message_model|><|content_thinking|>plan step<|end_message|>"
                  "<|message_model|>get_weather<|content_invoke_tool_json|>"
                  "{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\",\"unit\":\"c\"}}<|end_message|>"
                  "<|message_model|>ping<|content_invoke_tool_json|>"
                  "{\"name\":\"ping\",\"args\":{}}<|end_message|>"
                  "<|message_model|><|content_text|>Checking SF.<|end_message|>"
                  "<|content_model_end_sampling|>",
                  r, c, t);
        CHECK(r == "plan step", "message_block reasoning: '%s'", r.c_str());
        CHECK(c == "Checking SF.", "message_block content: '%s'", c.c_str());
        CHECK(t.size() == 2 && t[0].name == "get_weather" && t[1].name == "ping", "message_block tool count=%zu", t.size());
        CHECK(t[0].arguments_json.find("\"city\"") != std::string::npos &&
                  t[0].arguments_json.find("\"name\"") == std::string::npos,
              "message_block carved args: '%s'", t[0].arguments_json.c_str());
        CHECK(detect_dialect("<|message_user|><|content_text|>hi<|end_message|>") == DialectKind::MessageBlock,
              "detect_dialect message_block");
        CHECK(dialect_image_pad_token(DialectKind::MessageBlock) == "<|unused_200054|>", "message_block image pad");
        CHECK(prompt_ends_in_thinking(DialectKind::MessageBlock, "<|message_model|><|content_thinking|>"),
              "message_block prompt_ends_in_thinking true");
        CHECK(!prompt_ends_in_thinking(DialectKind::MessageBlock, "<|message_user|><|content_text|>hi<|end_message|>"),
              "message_block prompt_ends_in_thinking false");
    }

    // 2. Grammar, guided_choice, guided_regex, and logit_bias encoding checks
    {
        std::string wire, err;
        moengine::Json body;
        CHECK(moengine::parse_json(R"({"guided_choice":["yes","no"]})", body, err), "parse guided_choice");
        CHECK(build_grammar_wire(body, true, wire, err) && wire.find("\\u0020") != std::string::npos &&
                  wire.find(' ') == std::string::npos,
              "guided_choice grammar wire: '%s'", wire.c_str());

        CHECK(moengine::parse_json(R"({"guided_regex":"^[a-z]{2,4}\\d+$"})", body, err), "parse guided_regex");
        CHECK(build_grammar_wire(body, true, wire, err) && wire.find("\"kind\":\"gbnf\"") != std::string::npos,
              "guided_regex wire: '%s'", wire.c_str());

        CHECK(moengine::parse_json(R"({"guided_choice":["a"],"guided_regex":"a"})", body, err), "parse conflict");
        CHECK(!build_grammar_wire(body, true, wire, err), "conflicting guided fields must fail");

        moengine::Json lb;
        CHECK(moengine::parse_json(R"({"42":-100,"7":1.5})", lb, err), "parse logit_bias");
        CHECK(build_logit_bias_wire(lb, wire, err) && wire.find("42:-100") != std::string::npos &&
                  wire.find("7:1.5") != std::string::npos,
              "logit_bias wire: '%s'", wire.c_str());
    }

    // 3. End-to-end HTTP/SSE test with reasoning + tool calls + logprobs + /v1/answer_now
    const std::string mock_path = "/tmp/moengine_serve_cpp_stage3_mock.py";
    {
        std::ofstream mf(mock_path);
        mf << R"PY(
import sys

sys.stdout.write("INFO context=4096 batch_slots=1 text_prompt=1 grammar=1 dialect=inst_bracket eos_ids=0\n")
sys.stdout.write("READY 4096\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.rstrip("\r\n")
    if line == "QUIT":
        break
    if line == "STOP":
        continue
    if line.startswith("GENT "):
        parts = line.split()
        want_lp = any(p.startswith("logprobs=") for p in parts)
        has_gram = any(p.startswith("grammar=") for p in parts)
        nbytes = int(parts[-1])
        prompt = sys.stdin.read(nbytes)
        if "WANT_TOOL" in prompt:
            out = '[THINK]need weather[/THINK][TOOL_CALLS]weather[ARGS]{"city":"Oslo"}'
        elif has_gram:
            out = '{"ok":true}'
        else:
            out = '[THINK]easy[/THINK]42'
        for ch in out:
            if want_lp:
                sys.stdout.write(f"P {ord(ch)} -0.100000 {ord(ch)}:-0.100000 65:-2.300000\n")
            sys.stdout.write(f"TOK {ord(ch)}\n")
        sys.stdout.write(f"DONE {len(out)} 8 1.0 2.0 stop\n")
        sys.stdout.flush()
)PY";
    }

    EngineStartOptions eopts;
    eopts.served_model_name = "mock-stage3";
    eopts.override_argv = {"/usr/bin/python3", "-u", mock_path};
    EngineClient engine;
    std::string err;
    CHECK(engine.start(eopts, err, 15000), "stage3 engine start: %s", err.c_str());
    CHECK(engine.dialect() == DialectKind::InstBracket, "stage3 dialect detected");

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "stage3 policy");
    HttpServer server(engine, hcfg);
    CHECK(server.start(err), "stage3 server start: %s", err.c_str());
    const uint16_t port = server.bound_port();

    // Non-streaming reasoning + tool_calls + finish_reason="tool_calls" + logprobs
    {
        const std::string body =
            R"({"messages":[{"role":"user","content":"WANT_TOOL"}],"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],"logprobs":true,"top_logprobs":2})";
        auto r = http_exchange(
            port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
        CHECK(r.status == 200, "stage3 tool call expected 200, got %d (%s)", r.status, r.body.c_str());
        moengine::Json j;
        CHECK(moengine::parse_json(r.body, j, err), "parse stage3 tool resp");
        const moengine::Json& ch = j.get("choices")->items[0];
        CHECK(ch.get("finish_reason")->s == "tool_calls", "finish_reason expected tool_calls, got %s",
              ch.get("finish_reason")->s.c_str());
        CHECK(ch.get("message")->get("reasoning_content")->s == "need weather", "reasoning_content mismatch");
        CHECK(ch.get("message")->get("tool_calls")->items.size() == 1 &&
                  ch.get("message")->get("tool_calls")->items[0].get("function")->get("name")->s == "weather",
              "tool_calls mismatch: %s", r.body.c_str());
        CHECK(ch.get("logprobs") && ch.get("logprobs")->get("content") &&
                  !ch.get("logprobs")->get("content")->items.empty(),
              "logprobs missing in stage3 response");
    }

    // Streaming SSE reasoning_content + tool_calls + finish_reason="tool_calls"
    {
        const std::string body =
            R"({"messages":[{"role":"user","content":"WANT_TOOL"}],"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],"stream":true})";
        auto r = http_exchange(
            port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
        CHECK(r.status == 200, "stage3 SSE tool expected 200, got %d", r.status);
        CHECK(r.body.find("\"reasoning_content\":\"need weather\"") != std::string::npos ||
                  r.body.find("\"reasoning_content\"") != std::string::npos,
              "stage3 SSE reasoning_content missing");
        CHECK(r.body.find("\"tool_calls\"") != std::string::npos, "stage3 SSE tool_calls missing");
        CHECK(r.body.find("\"finish_reason\":\"tool_calls\"") != std::string::npos,
              "stage3 SSE finish_reason=tool_calls missing");
    }

    // POST /v1/answer_now returns 200 ok
    {
        auto r = http_exchange(
            port, "POST /v1/answer_now HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}");
        CHECK(r.status == 200 && r.body.find("\"status\":\"ok\"") != std::string::npos,
              "POST /v1/answer_now failed: %d %s", r.status, r.body.c_str());
    }

    server.stop();
    engine.stop();
    (void) std::remove(mock_path.c_str());
    std::printf("serve_cpp Stage 3 dialects + tools + reasoning + guided + logprobs tests: PASS\n");
}

void test_stage4_routes_responses_and_controls() {
    const std::string mock_path = "/tmp/moengine_serve_cpp_stage4_mock.py";
    {
        std::ofstream mf(mock_path);
        mf << R"PY(
import sys

sys.stdout.write("INFO context=4096 batch_slots=1 text_prompt=1 grammar=1 dialect=chatml eos_ids=0\n")
sys.stdout.write("READY 4096\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.rstrip("\r\n")
    if line == "QUIT":
        break
    if line == "STOP":
        continue
    if line == "CACHE CLEAR":
        sys.stdout.write("CACHE conversations=2 ram_mib=64 prefix_mib=16\n")
        sys.stdout.flush()
        continue
    if line.startswith("VRAM"):
        sys.stdout.write("VRAM vram_free_mib=12000 expert_slots=3200\n")
        sys.stdout.flush()
        continue
    if line == "TRACE":
        sys.stdout.write("TRACE path=/tmp/mock_trace.json\n")
        sys.stdout.flush()
        continue
    if line.startswith("SLEEP"):
        sys.stdout.write("VRAM vram_free_mib=22000 expert_slots=0\n")
        sys.stdout.flush()
        continue
    if line == "WAKE":
        sys.stdout.write("VRAM vram_free_mib=8000 expert_slots=3200\n")
        sys.stdout.flush()
        continue
    if line.startswith("GENT "):
        parts = line.split()
        nbytes = int(parts[-1])
        prompt = sys.stdin.read(nbytes)
        out = "<think>hmm</think>\nHello Responses!"
        for ch in out:
            sys.stdout.write(f"TOK {ord(ch)}\n")
        sys.stdout.write(f"DONE {len(out)} 6 1.0 2.0 stop\n")
        sys.stdout.flush()
)PY";
    }

    EngineStartOptions eopts;
    eopts.served_model_name = "mock-stage4";
    eopts.override_argv = {"/usr/bin/python3", "-u", mock_path};
    EngineClient engine;
    std::string err;
    CHECK(engine.start(eopts, err, 15000), "stage4 engine start: %s", err.c_str());

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "stage4 policy");
    HttpServer server(engine, hcfg);
    CHECK(server.start(err), "stage4 server start: %s", err.c_str());
    const uint16_t port = server.bound_port();

    auto post_json = [&](const std::string& path, const std::string& body) {
        return http_exchange(
            port, "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
    };

    // 1. Model retrieve (200 + 404) + /props + /slots + /status + /v1/status + /api/health
    {
        auto r = http_exchange(port, "GET /v1/models/mock-stage4 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r.status == 200 && r.body.find("\"id\":\"mock-stage4\"") != std::string::npos, "GET /v1/models/{id}");
        auto r404 = http_exchange(port, "GET /v1/models/nonexistent HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r404.status == 404, "unknown model 404");
        auto rp = http_exchange(port, "GET /props HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(rp.status == 200 && rp.body.find("\"total_slots\":1") != std::string::npos, "GET /props");
        auto rs = http_exchange(port, "GET /slots HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(rs.status == 200 && rs.body.find("\"is_processing\":false") != std::string::npos, "GET /slots");
        auto rst = http_exchange(port, "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(rst.status == 200 && rst.body.find("\"frontend\":\"cpp\"") != std::string::npos, "GET /v1/status");
        auto rah = http_exchange(port, "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(rah.status == 200, "GET /api/health");
    }

    // 2. /tokenize + /detokenize + /apply-template
    {
        auto rt = post_json("/tokenize", R"({"content":"ABC"})");
        CHECK(rt.status == 200 && rt.body.find("[65,66,67]") != std::string::npos, "POST /tokenize: %s", rt.body.c_str());
        auto rd = post_json("/detokenize", R"({"tokens":[65,66,67]})");
        CHECK(rd.status == 200 && rd.body.find("\"content\":\"ABC\"") != std::string::npos, "POST /detokenize: %s", rd.body.c_str());
        auto ra = post_json("/apply-template", R"({"messages":[{"role":"user","content":"hi"}]})");
        CHECK(ra.status == 200 && ra.body.find("<|im_start|>user") != std::string::npos, "POST /apply-template: %s", ra.body.c_str());
    }

    // 2b. Issue #3 regression: real BPE Tokenizer directory loaded by EngineClient must NOT segfault on POST /tokenize,
    //     and single-file model paths with --vision-dir must resolve tokenizer + chat_template from vision_dir.
    {
        const std::string tdir = "/tmp/moengine_issue3_tok_dir";
        const std::string tmock = "/tmp/moengine_issue3_mock.py";
        std::error_code ec;
        std::filesystem::remove_all(tdir, ec);
        std::filesystem::create_directories(tdir, ec);
        {
            std::ofstream cf(tdir + "/config.json");
            cf << R"({"vocab_size":258})";
        }
        {
            // Minimal valid HF BPE tokenizer.json with full 256 byte-level alphabet + special tokens
            std::ofstream tf(tdir + "/tokenizer.json");
            tf << R"({"version":"1.0","added_tokens":[{"id":256,"content":"<|start|>","special":true},{"id":257,"content":"<|message|>","special":true}],"model":{"type":"BPE","vocab":{)";
            auto byte_char = [](int b) -> std::string {
                auto put_u = [](uint32_t cp) -> std::string {
                    std::string out;
                    if (cp < 0x80) out.push_back(static_cast<char>(cp));
                    else {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    return out;
                };
                static const auto tbl = [] {
                    std::vector<uint32_t> m(256);
                    uint32_t next = 256;
                    for (int i = 0; i < 256; ++i) {
                        const bool plain = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
                        m[static_cast<size_t>(i)] = plain ? static_cast<uint32_t>(i) : next++;
                    }
                    return m;
                }();
                std::string s = put_u(tbl[static_cast<size_t>(b)]);
                std::string esc;
                for (char ch : s) {
                    if (ch == '"' || ch == '\\') esc.push_back('\\');
                    esc.push_back(ch);
                }
                return esc;
            };
            for (int b = 0; b < 256; ++b) {
                if (b > 0) tf << ",";
                tf << "\"" << byte_char(b) << "\":" << b;
            }
            tf << R"(,"<|start|>":256,"<|message|>":257},"merges":[]}})";
        }
        {
            std::ofstream jf(tdir + "/chat_template.jinja");
            jf << "<|start|>user<|message|>{{ messages[0].content }}<|start|>assistant";
        }
        {
            std::ofstream mf(tmock);
            mf << "import sys\nsys.stdout.write('INFO context=4096 batch_slots=1 text_prompt=1\\nREADY 4096\\n')\nsys.stdout.flush()\n"
                  "for line in sys.stdin:\n    if line.strip() == 'QUIT': break\n";
        }
        EngineStartOptions topts;
        topts.served_model_name = "mock-real-bpe";
        topts.model_path = "/tmp/nonexistent-single-file-model.gguf";
        topts.extra_engine_args = {"--vision-dir", tdir};
        topts.override_argv = {"/usr/bin/python3", "-u", tmock};
        EngineClient tok_eng;
        std::string terr;
        CHECK(tok_eng.start(topts, terr, 10000), "real-bpe EngineClient::start: %s", terr.c_str());
        CHECK(tok_eng.dialect() == DialectKind::AddressedAtem, "single-file --vision-dir dialect detected as addressed_atem");
        std::vector<int32_t> ids;
        CHECK(tok_eng.encode_text("<|start|>hello world", true, ids, terr) && !ids.empty() && ids[0] == 256,
              "real-bpe encode_text succeeds with special token + BPE without SIGSEGV: %s", terr.c_str());
        HttpServerConfig thcfg;
        thcfg.host = "127.0.0.1";
        thcfg.port = 0;
        CHECK(build_security_policy("127.0.0.1", "", {}, {}, thcfg.security, terr), "real-bpe policy");
        HttpServer tsrv(tok_eng, thcfg);
        CHECK(tsrv.start(terr), "real-bpe server start: %s", terr.c_str());
        const std::string tbody = R"({"content":"<|start|>hello world"})";
        auto tr = http_exchange(tsrv.bound_port(),
                                "POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                    std::to_string(tbody.size()) + "\r\n\r\n" + tbody);
        CHECK(tr.status == 200 && tr.body.find("[256,") != std::string::npos,
              "HTTP POST /tokenize with real BPE tokenizer: status=%d body=%s", tr.status, tr.body.c_str());
        tsrv.stop();
        tok_eng.stop();
        (void) std::remove(tmock.c_str());
        std::filesystem::remove_all(tdir, ec);
    }

    // 3. POST /v1/responses (non-streaming + SSE + stateless errors)
    {
        auto bad = post_json("/v1/responses", R"({"input":"hi","previous_response_id":"resp_0"})");
        CHECK(bad.status == 400 && bad.body.find("unsupported_parameter") != std::string::npos, "stateless 400");
        auto nf = http_exchange(port, "GET /v1/responses/resp_1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(nf.status == 404, "stateless GET /v1/responses/{id} 404");

        auto r = post_json("/v1/responses", R"({"instructions":"be brief","input":"hello"})");
        CHECK(r.status == 200, "POST /v1/responses expected 200, got %d (%s)", r.status, r.body.c_str());
        moengine::Json j;
        CHECK(moengine::parse_json(r.body, j, err) && j.get("object")->s == "response" &&
                  j.get("status")->s == "completed" && j.get("output_text")->s == "Hello Responses!",
              "responses body: %s", r.body.c_str());

        auto rs = post_json("/v1/responses", R"({"input":"hello","stream":true})");
        CHECK(rs.status == 200 && rs.body.find("event: response.created") != std::string::npos &&
                  rs.body.find("event: response.output_text.delta") != std::string::npos &&
                  rs.body.find("event: response.completed") != std::string::npos,
              "responses SSE: %s", rs.body.c_str());
    }

    // 4. GET /metrics (Prometheus text format)
    {
        auto rm = http_exchange(port, "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(rm.status == 200 && rm.body.find("moengine_up 1") != std::string::npos &&
                  rm.body.find("moengine_requests_total 2") != std::string::npos,
              "GET /metrics: %s", rm.body.c_str());
    }

    // 5. Control routes: /v1/cache/clear, /v1/vram, /v1/trace, /sleep, /wake, /api/pricing, /api/totals-reset, /api/monitor/clear, /unload -> /load
    {
        auto rc = post_json("/v1/cache/clear", "{}");
        CHECK(rc.status == 200 && rc.body.find("\"ram_mib\":64") != std::string::npos, "POST /v1/cache/clear: %s", rc.body.c_str());
        auto rv = post_json("/v1/vram", R"({"reserve_mib":1024})");
        CHECK(rv.status == 200 && rv.body.find("\"vram_free_mib\":12000") != std::string::npos, "POST /v1/vram: %s", rv.body.c_str());
        auto rt = post_json("/v1/trace", "{}");
        CHECK(rt.status == 200 && rt.body.find("/tmp/mock_trace.json") != std::string::npos, "POST /v1/trace: %s", rt.body.c_str());
        auto rsl = post_json("/sleep", R"({"ram_keep_mib":4096})");
        CHECK(rsl.status == 200 && rsl.body.find("\"asleep\":true") != std::string::npos, "POST /sleep: %s", rsl.body.c_str());
        auto rwk = post_json("/wake", "{}");
        CHECK(rwk.status == 200 && rwk.body.find("\"asleep\":false") != std::string::npos, "POST /wake: %s", rwk.body.c_str());
        auto rpr = post_json("/api/pricing", R"({"in":0.5,"out":1.5})");
        CHECK(rpr.status == 200 && rpr.body.find("\"status\":\"ok\"") != std::string::npos, "POST /api/pricing");
        auto rtr = post_json("/api/totals-reset", "{}");
        CHECK(rtr.status == 200, "POST /api/totals-reset");
        auto rmc = post_json("/api/monitor/clear", "{}");
        CHECK(rmc.status == 200, "POST /api/monitor/clear");
        auto rmg = http_exchange(port, "GET /api/monitor HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(rmg.status == 200 && rmg.body.find("\"records\":[]") != std::string::npos, "GET /api/monitor cleared");
        auto runl = post_json("/unload", "{}");
        CHECK(runl.status == 200 && runl.body.find("\"status\":\"unloaded\"") != std::string::npos, "POST /unload");
        auto rld = post_json("/load", "{}");
        CHECK(rld.status == 200 && rld.body.find("\"status\":\"loaded\"") != std::string::npos, "POST /load");
    }

    server.stop();
    engine.stop();
    (void) std::remove(mock_path.c_str());
    std::printf("serve_cpp Stage 4 Responses API + llama.cpp + Prometheus + control routes tests: PASS\n");
}

void test_stage5_config_router_and_ram_parking() {
    // 1. Config v2 + v1 migration + unsupported vLLM flag rejection
    {
        ServeConfig cfg;
        std::string err;
        const std::string v2 = R"({
            "version": 2,
            "host": "127.0.0.1",
            "port": 8099,
            "ram-utilization": 0.90,
            "engine": {"gpu-memory-utilization": 0.95, "max-running": 4},
            "models": [
                {"model": "/tmp/m-alpha", "served-model-name": "alpha", "alias": ["a1"], "decay-tau-s": 1800},
                {"model": "/tmp/m-beta", "name": "beta", "park": true, "park-ram-mib": 2048}
            ]
        })";
        CHECK(parse_serve_config_json(v2, "/tmp", cfg, err), "parse v2 config: %s", err.c_str());
        CHECK(cfg.version == 2 && cfg.port == 8099 && cfg.models.size() == 2 &&
                  cfg.models[0].served_name == "alpha" && cfg.models[1].served_name == "beta" &&
                  cfg.models[1].park_ram_mib == 2048 && cfg.models[0].decay_tau_s == 1800,
              "v2 config fields");
        bool decay_forwarded = false;
        for (const auto& arg : cfg.models[0].engine_args) {
            if (arg == "--decay-tau-s") decay_forwarded = true;
        }
        CHECK(!decay_forwarded, "decay-tau-s is consumed by ServeConfig, not forwarded to the engine");

        ServeConfig auth;
        const std::string key_name = "moengine_auth_key_" + std::to_string(moengine::platform::process_id()) + ".txt";
        const std::string key_path = "/tmp/" + key_name;
        { std::ofstream key_file(key_path); key_file << "secret\n"; }
        const std::string auth_json = R"({"version": 2, "server": {"api-key": "config-secret", "api-key-file": ")" + key_name + R"("}, "models": [{"model": "/tmp/m-auth"}]})";
        CHECK(parse_serve_config_json(auth_json, "/tmp", auth, err) &&
                  auth.api_key == "config-secret" && auth.api_key_file == key_path,
              "native config accepts api-key and api-key-file with config-relative paths");
        (void) std::remove(key_path.c_str());
        finalize_ram_budgets(cfg, 65536);
        CHECK(cfg.ram_floor_mib > 6000 && cfg.model_cache_mib > 50000, "ram-utilization budgets finalized");

        // v1 single-model migration
        ServeConfig v1cfg;
        const std::string v1 = R"({"version": 1, "model": "/tmp/legacy-model", "max-queue": 12, "context": 8192})";
        CHECK(parse_serve_config_json(v1, "/tmp", v1cfg, err), "parse v1 config: %s", err.c_str());
        CHECK(v1cfg.models.size() == 1 && v1cfg.max_queued == 12, "v1 migrated");

        // Unsupported vLLM flag must fail fast
        ServeConfig bad;
        const std::string bad_json = R"({"version": 2, "engine": {"tensor-parallel-size": 2}, "models": [{"model": "/tmp/a"}]})";
        CHECK(!parse_serve_config_json(bad_json, "/tmp", bad, err) && err.find("tensor-parallel-size") != std::string::npos,
              "unsupported vLLM flag must be rejected");
    }

    // 2. Multi-model router swap + SLEEP parking + WAKE restore + guard_once() KV-last CACHE TRIM
    const std::string mock_path = "/tmp/moengine_serve_cpp_stage5_mock.py";
    const std::string events_path = "/tmp/moengine_serve_cpp_stage5_events.txt";
    (void) std::remove(events_path.c_str());
    {
        std::ofstream mf(mock_path);
        mf << R"PY(
import sys

tag = sys.argv[1]
ev_file = sys.argv[2]

def log(msg):
    with open(ev_file, "a") as f:
        f.write(f"{tag}:{msg}\n")

log("START")
sys.stdout.write("INFO context=4096 batch_slots=1 text_prompt=1 dialect=chatml eos_ids=0\n")
sys.stdout.write("READY 4096\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.rstrip("\r\n")
    if line == "QUIT":
        log("QUIT")
        break
    if line.startswith("SLEEP"):
        log("SLEEP")
        sys.stdout.write("VRAM vram_free_mib=22000 expert_slots=0 parked_mib=2048\n")
        sys.stdout.flush()
        continue
    if line == "WAKE":
        log("WAKE")
        sys.stdout.write("VRAM vram_free_mib=8000 expert_slots=2000\n")
        sys.stdout.flush()
        continue
    if line.startswith("CACHE TRIM"):
        log("CACHE_TRIM")
        sys.stdout.write("CACHE conversations=1 ram_mib=2048 prefix_mib=0\n")
        sys.stdout.flush()
        continue
    if line.startswith("GENT "):
        parts = line.split()
        nbytes = int(parts[-1])
        _ = sys.stdin.read(nbytes)
        out = f"FROM:{tag}"
        for ch in out:
            sys.stdout.write(f"TOK {ord(ch)}\n")
        sys.stdout.write(f"DONE {len(out)} 4 1.0 1.0 stop\n")
        sys.stdout.flush()
)PY";
    }

    ServeConfig rcfg;
    rcfg.host = "127.0.0.1";
    rcfg.port = 0;
    rcfg.ram_floor_mib = 4096;
    rcfg.model_cache_mib = 16384;
    {
        ModelEntryConfig a;
        a.model_path = "/tmp/alpha";
        a.served_name = "alpha";
        a.aliases = {"a-alias"};
        a.park = true;
        a.override_argv = {"/usr/bin/python3", "-u", mock_path, "alpha", events_path};
        rcfg.models.push_back(std::move(a));

        ModelEntryConfig b;
        b.model_path = "/tmp/beta";
        b.served_name = "beta";
        b.park = true;
        b.override_argv = {"/usr/bin/python3", "-u", mock_path, "beta", events_path};
        rcfg.models.push_back(std::move(b));
    }

    std::atomic<int64_t> sim_avail_ram{32768};
    ModelRouter router(rcfg);
    router.set_avail_ram_fn([&] { return sim_avail_ram.load(); });
    std::string err;
    CHECK(router.start_default(err), "router start_default: %s", err.c_str());

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "stage5 policy");
    HttpServer server(router, hcfg);
    CHECK(server.start(err), "stage5 server start: %s", err.c_str());
    const uint16_t port = server.bound_port();

    auto post_chat = [&](const std::string& model) {
        const std::string body = R"({"model":")" + model + R"(","messages":[{"role":"user","content":"hi"}]})";
        return http_exchange(
            port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
    };

    // Lists both models
    {
        auto r = http_exchange(port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r.status == 200 && r.body.find("\"id\":\"alpha\"") != std::string::npos &&
                  r.body.find("\"id\":\"beta\"") != std::string::npos,
              "GET /v1/models multi-model: %s", r.body.c_str());
    }

    // 1. Request alpha (via alias)
    {
        auto r = post_chat("a-alias");
        CHECK(r.status == 200 && r.body.find("FROM:alpha") != std::string::npos, "alpha req: %s", r.body.c_str());
    }
    // 2. Request beta -> parks alpha via SLEEP and loads beta!
    {
        auto r = post_chat("beta");
        CHECK(r.status == 200 && r.body.find("FROM:beta") != std::string::npos, "beta swap: %s", r.body.c_str());
        CHECK(router.parked_count() == 1, "expected 1 parked model after swap, got %zu", router.parked_count());
    }
    // 3. Request alpha again -> parks beta via SLEEP and wakes alpha via WAKE (no second START)!
    {
        auto r = post_chat("alpha");
        CHECK(r.status == 200 && r.body.find("FROM:alpha") != std::string::npos, "alpha wake: %s", r.body.c_str());
        CHECK(router.parked_count() == 1, "expected beta parked after wake");
    }
    // 4. Simulate RAM dip below floor -> guard_once() issues CACHE TRIM on active alpha first without evicting beta!
    {
        sim_avail_ram.store(3000);  // below 4096 floor, above 2048 evict_floor
        router.guard_once();
        CHECK(router.parked_count() == 1, "beta should stay parked when above evict_floor");
        sim_avail_ram.store(1000);  // critically low below evict_floor -> evicts parked beta!
        router.guard_once();
        CHECK(router.parked_count() == 0, "beta should be evicted below evict_floor");
    }

    server.stop();
    router.stop_all();

    {
        std::ifstream ef(events_path);
        std::stringstream ss;
        ss << ef.rdbuf();
        const std::string ev = ss.str();
        CHECK(ev.find("alpha:SLEEP") != std::string::npos, "expected alpha:SLEEP in events:\n%s", ev.c_str());
        CHECK(ev.find("alpha:WAKE") != std::string::npos, "expected alpha:WAKE in events:\n%s", ev.c_str());
        CHECK(ev.find("beta:SLEEP") != std::string::npos, "expected beta:SLEEP in events:\n%s", ev.c_str());
        CHECK(ev.find("alpha:CACHE_TRIM") != std::string::npos, "expected alpha:CACHE_TRIM in events:\n%s", ev.c_str());
    }

    (void) std::remove(mock_path.c_str());
    (void) std::remove(events_path.c_str());
    std::printf("serve_cpp Stage 5 config v2/v1 + multi-model router + SLEEP/WAKE parking + RAM guard tests: PASS\n");
}

void test_stage6_multimodal_webui_and_hub() {
    std::string err;

    // 1. Native Hub URI/path precedence tests (parity with serve/hub.py)
    {
        const std::string tmp_root = "/tmp/moengine_stage6_hub_test";
        std::error_code ec;
        std::filesystem::remove_all(tmp_root, ec);
        std::filesystem::create_directories(tmp_root + "/models--org--demo/snapshots/rev1", ec);
        std::ofstream(tmp_root + "/models--org--demo/snapshots/rev1/config.json") << "{}";
        std::ofstream(tmp_root + "/models--org--demo/snapshots/rev1/model.safetensors") << "ST";

        ModelReference r1;
        CHECK(parse_model_reference("file:///tmp/my%20model", "hf", "", r1, err) &&
                  r1.provider == HubProvider::Local && r1.local_path == "/tmp/my model",
              "file:// URI parse");

        ModelReference r2;
        CHECK(parse_model_reference("hf://org/demo?rev=rev1", "hf", "", r2, err) &&
                  r2.provider == HubProvider::HuggingFace && r2.repo_id == "org/demo" && r2.revision == "rev1",
              "hf:// ?rev= parse");

        ModelReference r3;
        CHECK(parse_model_reference("hugging_face://org/demo@v2", "hf", "", r3, err) &&
                  r3.provider == HubProvider::HuggingFace && r3.repo_id == "org/demo" && r3.revision == "v2",
              "hugging_face:// @rev parse");

        ModelReference r4;
        CHECK(parse_model_reference("modelscope://org/demo", "hf", "main", r4, err) &&
                  r4.provider == HubProvider::ModelScope && r4.repo_id == "org/demo",
              "modelscope:// parse");

        std::string cached;
        CHECK(resolve_cached_model_path(r2, tmp_root, cached, err) &&
                  validate_safetensors_checkpoint(cached, err),
              "resolve cached HF snapshot + validate .safetensors: %s", err.c_str());

        std::filesystem::remove_all(tmp_root, ec);
    }

    // 2. Multimodal base64 (PNG + WebP parity + inline text document) & image-dir confinement
    {
        DecodedAttachment att1, att2, doc;
        // Minimal valid 1x1 lossless WebP (38 bytes, valid for both VP8L parser and libwebp).
        static const char* kTinyWebpB64 = "UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAfQ//73v/+BiOh/AAA=";
        CHECK(parse_data_uri(std::string("data:image/webp;base64,") + kTinyWebpB64, att1, err) &&
                  att1.is_image && att1.mime == "image/webp" && att1.content_hash != 0,
              "WebP data URI parity: %s", err.c_str());
        CHECK(parse_data_uri(std::string("data:image/webp;base64,") + kTinyWebpB64, att2, err) &&
                  att1.content_hash == att2.content_hash,
              "image hash dedup deterministic");
        // "hello doc" base64 = "aGVsbG8gZG9j"
        CHECK(parse_data_uri("data:text/plain;base64,aGVsbG8gZG9j", doc, err) &&
                  doc.is_document && doc.text_extracted == "hello doc",
              "inline document extraction: %s", err.c_str());

        const std::string img_dir = "/tmp/moengine_stage6_img_dir";
        std::error_code ec;
        std::filesystem::remove_all(img_dir, ec);
        std::filesystem::create_directories(img_dir, ec);
        {
            std::ofstream ofs(img_dir + "/pic.webp", std::ios::binary);
            ofs.write(att1.bytes.data(), static_cast<std::streamsize>(att1.bytes.size()));
        }
        DecodedAttachment local_img;
        CHECK(load_confined_image_file("pic.webp", img_dir, local_img, err) && local_img.is_image,
              "confined local webp load: %s", err.c_str());
        CHECK(!load_confined_image_file("../etc/passwd", img_dir, local_img, err),
              "image-dir traversal must be rejected");
        std::filesystem::remove_all(img_dir, ec);
    }

    // 3. WebUI static assets + traversal guard + /api/logs + /api/logs/stream + /api/state/stream + /api/slots/tail + multimodal chat prompt
    const std::string web_dir = "/tmp/moengine_stage6_web";
    const std::string mock_path = "/tmp/moengine_serve_cpp_stage6_mock.py";
    std::error_code ec;
    std::filesystem::remove_all(web_dir, ec);
    std::filesystem::create_directories(web_dir + "/fonts", ec);
    std::ofstream(web_dir + "/index.html") << "<!doctype html><title>MoEngine</title>";
    std::ofstream(web_dir + "/app.js") << "console.log('moengine');";
    {
        std::ofstream mf(mock_path);
        mf << R"PY(
import os, struct, sys
sys.stdout.write("INFO context=4096 batch_slots=1 text_prompt=1 vision=1 vision_in_engine=1 dialect=chatml eos_ids=0\n")
sys.stdout.write("READY 4096\n")
sys.stdout.flush()
for line in sys.stdin:
    line = line.rstrip("\r\n")
    if line == "QUIT": break
    if line.startswith("ENC "):
        _, in_p, out_p = line.split()
        hdr = struct.pack("<iiiii", 0x31455653, 2, 1, 2, 4)
        with open(out_p, "wb") as f:
            f.write(hdr + struct.pack("<" + "f" * 8, *([0.0] * 8)))
        sys.stdout.write("ENC OK 2 1 2 1\n")
        sys.stdout.flush()
    elif line.startswith("GENIT ") or line.startswith("GENT "):
        parts = line.split()
        nbytes = int(parts[-1])
        prompt = sys.stdin.read(nbytes)
        ok_img = ("<|image_pad|><|image_pad|>" in prompt) and (not line.startswith("GENIT ") or os.path.exists(parts[-2]))
        ok_doc = "hello doc" in prompt
        out = f"IMG={int(ok_img)},DOC={int(ok_doc)}"
        for ch in out:
            sys.stdout.write(f"TOK {ord(ch)}\n")
        sys.stdout.write(f"DONE {len(out)} 8 1.0 1.0 stop\n")
        sys.stdout.flush()
)PY";
    }

    EngineStartOptions eopts;
    eopts.served_model_name = "mock-stage6";
    eopts.override_argv = {"/usr/bin/python3", "-u", mock_path};
    EngineClient engine;
    CHECK(engine.start(eopts, err, 15000), "stage6 engine start: %s", err.c_str());

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    hcfg.web_dir = web_dir;
    CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "stage6 policy");
    HttpServer server(engine, hcfg);
    CHECK(server.start(err), "stage6 server start: %s", err.c_str());
    const uint16_t port = server.bound_port();
    server.push_log("boot line 1");
    server.push_log("boot line 2");

    // Static assets & traversal refusal
    {
        auto r1 = http_exchange(port, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r1.status == 200 && r1.body.find("MoEngine") != std::string::npos, "GET / index.html");
        auto r2 = http_exchange(port, "GET /web/app.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r2.status == 200 && r2.body.find("console.log") != std::string::npos, "GET /web/app.js");
        auto r3 = http_exchange(port, "GET /web/../secret.txt HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r3.status == 403, "traversal must return 403, got %d", r3.status);
    }

    // Multimodal chat request (WebP image + inline text doc) + /api/slots/tail
    {
        const std::string body =
            R"({"messages":[{"role":"user","content":[)"
            R"({"type":"text","text":"inspect "},)"
            R"({"type":"image_url","image_url":{"url":"data:image/webp;base64,UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAfQ//73v/+BiOh/AAA="}},)"
            R"({"type":"input_file","file_data":"data:text/plain;base64,aGVsbG8gZG9j"})"
            R"(]}]})";
        auto r = http_exchange(
            port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
        CHECK(r.status == 200 && r.body.find("IMG=1,DOC=1") != std::string::npos,
              "multimodal chat failed: %d %s", r.status, r.body.c_str());

        auto rt = http_exchange(port, "GET /api/slots/tail HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(rt.status == 200 && rt.body.find("IMG=1,DOC=1") != std::string::npos,
              "GET /api/slots/tail: %s", rt.body.c_str());
    }

    // /api/logs + /api/logs/stream SSE + /api/state/stream SSE
    {
        auto rl = http_exchange(port, "GET /api/logs?after=0&limit=10 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(rl.status == 200 && rl.body.find("boot line 1") != std::string::npos &&
                  rl.body.find("boot line 2") != std::string::npos,
              "GET /api/logs: %s", rl.body.c_str());

        // Read first SSE event from /api/state/stream then disconnect cleanly
        moengine::platform::TcpConn cs;
        CHECK(moengine::platform::tcp_connect("127.0.0.1", port, cs, err), "connect /api/state/stream");
        const std::string sreq = "GET /api/state/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        (void) moengine::platform::tcp_write_all(cs.fd, sreq.data(), sreq.size());
        std::string sbuf;
        char tmp[1024];
        for (int i = 0; i < 20 && sbuf.find("event: state") == std::string::npos; ++i) {
            const int64_t nr = moengine::platform::tcp_read(cs.fd, tmp, sizeof(tmp), 200);
            if (nr > 0) sbuf.append(tmp, static_cast<size_t>(nr));
        }
        moengine::platform::tcp_close(cs.fd);
        CHECK(sbuf.find("event: state") != std::string::npos && sbuf.find("\"frontend\":\"cpp\"") != std::string::npos,
              "GET /api/state/stream: %s", sbuf.c_str());

        // Read first SSE event from /api/logs/stream then disconnect cleanly
        moengine::platform::TcpConn cl;
        CHECK(moengine::platform::tcp_connect("127.0.0.1", port, cl, err), "connect /api/logs/stream");
        const std::string lreq = "GET /api/logs/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        (void) moengine::platform::tcp_write_all(cl.fd, lreq.data(), lreq.size());
        std::string lbuf;
        for (int i = 0; i < 20 && lbuf.find("boot line 1") == std::string::npos; ++i) {
            const int64_t nr = moengine::platform::tcp_read(cl.fd, tmp, sizeof(tmp), 200);
            if (nr > 0) lbuf.append(tmp, static_cast<size_t>(nr));
        }
        moengine::platform::tcp_close(cl.fd);
        CHECK(lbuf.find("boot line 1") != std::string::npos, "GET /api/logs/stream: %s", lbuf.c_str());
    }

    server.stop();
    engine.stop();
    std::filesystem::remove_all(web_dir, ec);
    (void) std::remove(mock_path.c_str());
    std::printf("serve_cpp Stage 6 multimodal + WebUI dashboard SSE + native Hub URI tests: PASS\n");
}

void test_real_hardware_config_and_dialect_parity() {
    std::string err;

    // 1. v2 config `"server"` block, `"vision": "dynamic"` -> bare `--vision`, `"fit-max-tokens"` frontend-only,
    //    per-model override deduplication (`max-num-seqs`), and `steering-alias` parsing.
    {
        const std::string cfg_json = R"JSON({
            "version": 2,
            "server": { "host": "0.0.0.0", "port": 9090, "dashboard-insecure": true },
            "engine": {
                "max-num-seqs": 4,
                "ram-utilization": 0.95,
                "fit-max-tokens": true,
                "vision": "dynamic"
            },
            "models": [
                {
                    "served-model-name": "m-primary",
                    "model": "/models/a",
                    "steering-alias": ["m-primary-steered=uncensored@1.0"],
                    "steering-profile": ["uncensored=/steer/a.safetensors:project"]
                },
                {
                    "served-model-name": "m-secondary",
                    "model": "/models/b",
                    "max-num-seqs": 1,
                    "vision": "off"
                }
            ]
        })JSON";
        ServeConfig cfg;
        CHECK(parse_serve_config_json(cfg_json, "", cfg, err), "v2 server-section config parse: %s", err.c_str());
        CHECK(cfg.host == "0.0.0.0" && cfg.port == 9090 && cfg.dashboard_insecure,
              "v2 server section parsed: host=%s port=%d", cfg.host.c_str(), cfg.port);
        CHECK(cfg.models.size() == 2, "2 models parsed");
        CHECK(cfg.models[0].fit_max_tokens, "fit-max-tokens inherited");
        CHECK(cfg.models[0].steering_aliases.size() == 1 &&
                  cfg.models[0].steering_aliases[0].alias == "m-primary-steered" &&
                  cfg.models[0].steering_aliases[0].profile == "uncensored",
              "steering-alias parsed");
        auto count_flag = [](const std::vector<std::string>& args, const std::string& f) {
            int n = 0;
            for (const auto& a : args) if (a == f) ++n;
            return n;
        };
        CHECK(count_flag(cfg.models[0].engine_args, "--fit-max-tokens") == 0,
              "fit-max-tokens must not be passed to engine");
        CHECK(count_flag(cfg.models[0].engine_args, "--vision") == 1 &&
                  count_flag(cfg.models[0].engine_args, "dynamic") == 0,
              "vision=dynamic must map to bare --vision");
        CHECK(count_flag(cfg.models[1].engine_args, "--vision") == 0, "vision=off must omit --vision");
        CHECK(count_flag(cfg.models[1].engine_args, "--max-num-seqs") == 1,
              "per-model max-num-seqs must override shared engine default without duplicating");
        bool found_seq1 = false;
        for (size_t i = 0; i + 1 < cfg.models[1].engine_args.size(); ++i) {
            if (cfg.models[1].engine_args[i] == "--max-num-seqs" && cfg.models[1].engine_args[i + 1] == "1") {
                found_seq1 = true;
            }
        }
        CHECK(found_seq1, "per-model max-num-seqs value should be 1");
    }

    // 2. AddressedAtem incremental streaming when `<|message|>` special token is preserved.
    {
        StreamParser sp(DialectKind::AddressedAtem, true, true);
        const std::vector<std::string> pieces = {
            " to", "=self", "<|message|>", "We ", "think.", "<|eom|>",
            "<|start|>", "assistant", " to", "=user", "<|message|>", "4", "<|eot|>", "trailing_ignored",
        };
        std::string r, c;
        bool streamed_before_eof = false;
        for (const auto& p : pieces) {
            std::vector<StreamEvent> evs;
            sp.feed(p, evs);
            for (const auto& ev : evs) {
                if (ev.kind == StreamEvent::Kind::Reasoning) {
                    r += ev.text;
                    streamed_before_eof = true;
                } else if (ev.kind == StreamEvent::Kind::Content) {
                    c += ev.text;
                }
            }
        }
        std::vector<StreamEvent> tail;
        sp.finish(tail);
        for (const auto& ev : tail) {
            if (ev.kind == StreamEvent::Kind::Reasoning) r += ev.text;
            else if (ev.kind == StreamEvent::Kind::Content) c += ev.text;
        }
        CHECK(streamed_before_eof, "addressed_atem must stream reasoning incrementally before EOF");
        CHECK(r == "We think.", "addressed_atem reasoning mismatch: '%s'", r.c_str());
        CHECK(c == "4", "addressed_atem content mismatch: '%s'", c.c_str());
    }

    // 3. OpensourceXml pre-opened `<think:opensource>` streaming (prompt opens think tag before decode).
    {
        StreamParser sp(DialectKind::OpensourceXml, true, true);
        std::string r, c;
        const std::string raw = "Plan A.</think:opensource>\nFinal 42<｜hy_end:opensource｜>ignored";
        for (size_t i = 0; i < raw.size(); ++i) {
            std::vector<StreamEvent> evs;
            sp.feed(raw.substr(i, 1), evs);
            for (const auto& ev : evs) {
                if (ev.kind == StreamEvent::Kind::Reasoning) r += ev.text;
                else if (ev.kind == StreamEvent::Kind::Content) c += ev.text;
            }
        }
        std::vector<StreamEvent> tail;
        sp.finish(tail);
        for (const auto& ev : tail) {
            if (ev.kind == StreamEvent::Kind::Reasoning) r += ev.text;
            else if (ev.kind == StreamEvent::Kind::Content) c += ev.text;
        }
        CHECK(r == "Plan A.", "opensource_xml pre-opened reasoning mismatch: '%s'", r.c_str());
        CHECK(c == "Final 42", "opensource_xml content mismatch: '%s'", c.c_str());
    }

    // 4. Issue #1 regressions: thinking must never leak into content across all 4 dialects.
    {
        auto parse_1byte = [](StreamParser& sp, const std::string& raw, std::string& r, std::string& c,
                              std::vector<ParsedToolCall>& t) {
            r.clear();
            c.clear();
            t.clear();
            std::vector<StreamEvent> evs;
            for (size_t i = 0; i < raw.size(); ++i) {
                evs.clear();
                sp.feed(raw.substr(i, 1), evs);
                for (auto& ev : evs) {
                    if (ev.kind == StreamEvent::Kind::Reasoning) r += ev.text;
                    else if (ev.kind == StreamEvent::Kind::Content) c += ev.text;
                    else if (ev.kind == StreamEvent::Kind::ToolCall) t.push_back(std::move(ev.tool_call));
                }
            }
            evs.clear();
            sp.finish(evs);
            for (auto& ev : evs) {
                if (ev.kind == StreamEvent::Kind::Reasoning) r += ev.text;
                else if (ev.kind == StreamEvent::Kind::Content) c += ev.text;
                else if (ev.kind == StreamEvent::Kind::ToolCall) t.push_back(std::move(ev.tool_call));
            }
        };

        // 4a. AddressedAtem (Muse Glimmer) with allow_thinking=false (with and without tools) must keep to=self in Reasoning.
        for (bool tools_on : {false, true}) {
            StreamParser sp(DialectKind::AddressedAtem, /*allow_thinking=*/false, tools_on, false);
            std::string r, c;
            std::vector<ParsedToolCall> t;
            parse_1byte(sp,
                        " to=self<|message|>private thought<|eom|><|start|>assistant to=user<|message|>391<|eot|>",
                        r, c, t);
            CHECK(r == "private thought", "addressed_atem allow_thinking=false tools=%d reasoning: '%s'", (int) tools_on, r.c_str());
            CHECK(c == "391", "addressed_atem allow_thinking=false tools=%d content: '%s'", (int) tools_on, c.c_str());
            CHECK(t.empty(), "addressed_atem allow_thinking=false tools=%d unexpected tools=%zu", (int) tools_on, t.size());
        }

        // 4b. AddressedAtem header without `<|start|>` (`assistant to=self<|message|>`) must not leak into content.
        {
            StreamParser sp(DialectKind::AddressedAtem, true, false, false);
            std::string r, c;
            std::vector<ParsedToolCall> t;
            parse_1byte(sp, "assistant to=self<|message|>step 1<|eom|>assistant to=user<|message|>ok<|eot|>", r, c, t);
            CHECK(r == "step 1" && c == "ok", "addressed_atem bare assistant header: r='%s' c='%s'", r.c_str(), c.c_str());
        }

        // 4c. InstBracket (NemoChonk) with allow_thinking=false still separates [THINK]...[/THINK] and strips leading newline.
        {
            StreamParser sp(DialectKind::InstBracket, /*allow_thinking=*/false, false, false);
            std::string r, c;
            std::vector<ParsedToolCall> t;
            parse_1byte(sp, "[THINK]calc 17*23[/THINK]\n391</s>", r, c, t);
            CHECK(r == "calc 17*23", "inst_bracket allow_thinking=false reasoning: '%s'", r.c_str());
            CHECK(c == "391", "inst_bracket allow_thinking=false content: '%s'", c.c_str());
        }

        // 4d. ChatML / Qwen4 prompt ending in `<think>` starts in Reasoning and strips `</think>` cleanly.
        {
            const std::string q4_prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>";
            CHECK(prompt_ends_in_thinking(DialectKind::ChatML, q4_prompt), "prompt_ends_in_thinking detects ChatML <think>");
            CHECK(!prompt_ends_in_thinking(DialectKind::ChatML, q4_prompt + "</think>\n"),
                  "prompt_ends_in_thinking false for closed <think></think>");
            StreamParser sp(DialectKind::ChatML, true, false, prompt_ends_in_thinking(DialectKind::ChatML, q4_prompt));
            std::string r, c;
            std::vector<ParsedToolCall> t;
            parse_1byte(sp, "qwen4 thought</think>\n42<|im_end|>", r, c, t);
            CHECK(r == "qwen4 thought", "chatml prompt-opened reasoning: '%s'", r.c_str());
            CHECK(c == "42", "chatml prompt-opened content: '%s'", c.c_str());
        }

        // 4e. OpensourceXml (Hy4.1-flash) with closed `<think:opensource></think:opensource>` in prompt (no_think)
        // must start in Content so the answer is not swallowed into reasoning_content.
        {
            const std::string hy_off = "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>";
            const std::string hy_on = "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>";
            CHECK(!prompt_ends_in_thinking(DialectKind::OpensourceXml, hy_off), "prompt_ends_in_thinking false for closed hy4 think");
            CHECK(prompt_ends_in_thinking(DialectKind::OpensourceXml, hy_on), "prompt_ends_in_thinking true for open hy4 think");
            StreamParser sp(DialectKind::OpensourceXml, true, false,
                            prompt_ends_in_thinking(DialectKind::OpensourceXml, hy_off));
            std::string r, c;
            std::vector<ParsedToolCall> t;
            parse_1byte(sp, "391<｜hy_end:opensource｜>", r, c, t);
            CHECK(r.empty() && c == "391", "hy4 closed think prompt must emit content='391': r='%s' c='%s'", r.c_str(), c.c_str());
        }
    }

    std::printf("serve_cpp real-hardware config & dialect parity tests: PASS\n");
}

bool is_valid_utf8_str(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            ++i;
            continue;
        }
        size_t need = 0;
        if ((c & 0xE0u) == 0xC0u) need = 2;
        else if ((c & 0xF0u) == 0xE0u) need = 3;
        else if ((c & 0xF8u) == 0xF0u) need = 4;
        else return false;
        if (i + need > s.size()) return false;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0u) != 0x80u) return false;
        }
        i += need;
    }
    return true;
}

void test_utf8_stop_boundary_and_webui_schema() {
    std::string err;
    const std::string mock_path = "/tmp/moengine_serve_cpp_utf8_webui_mock.py";
    // Contains 3-byte UTF-8 punctuation (’, …, —) and 4-byte emoji (🎉) across varied byte alignments mod 4.
    const std::string expected_text =
        "I\xE2\x80\x99ll audit 2f071ae\xE2\x80\xA6 \xE2\x80\x94 stripping\xE2\x80\x94" "1,447 files \xF0\x9F\x8E\x89 done.";
    {
        std::ofstream mf(mock_path);
        mf << R"PY(
import sys
sys.stdout.write("INFO context=65536 batch_slots=1 text_prompt=1 dialect=inst_bracket eos_ids=0\n")
sys.stdout.write("READY 65536\n")
sys.stdout.flush()
payload = "I\u2019ll audit 2f071ae\u2026 \u2014 stripping\u20141,447 files \U0001f389 done.".encode("utf-8")
for line in sys.stdin:
    line = line.rstrip("\r\n")
    if line == "QUIT": break
    if line.startswith("GENT "):
        nbytes = int(line.split()[-1])
        _ = sys.stdin.read(nbytes)
        for b in payload:
            sys.stdout.write(f"TOK {b}\n")
        sys.stdout.write(f"DONE {len(payload)} 128 12.5 25.0 stop 3 4 96\n")
        sys.stdout.flush()
)PY";
    }

    EngineStartOptions eopts;
    eopts.served_model_name = "mock-utf8-webui";
    eopts.override_argv = {"/usr/bin/python3", "-u", mock_path};
    EngineClient engine;
    CHECK(engine.start(eopts, err, 15000), "utf8/webui mock engine start: %s", err.c_str());

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "utf8/webui policy");
    HttpServer server(engine, hcfg);
    CHECK(server.start(err), "utf8/webui server start: %s", err.c_str());
    const uint16_t port = server.bound_port();

    // 1. Streaming /v1/chat/completions with inst_bracket stop="</s>": every SSE chunk must be valid UTF-8,
    //    reassembled content must be exact (zero U+FFFD), and usage must include cached_tokens=96.
    {
        const std::string body =
            R"({"model":"mock-utf8-webui","stream":true,"stream_options":{"include_usage":true},)"
            R"("messages":[{"role":"user","content":"hi"}]})";
        auto r = http_exchange(
            port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
        CHECK(r.status == 200, "utf8 streaming status=%d", r.status);
        std::string assembled;
        bool saw_cached_96 = false;
        size_t pos = 0;
        while (pos < r.body.size()) {
            const size_t nl = r.body.find('\n', pos);
            std::string line = (nl == std::string::npos) ? r.body.substr(pos) : r.body.substr(pos, nl - pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            pos = (nl == std::string::npos) ? r.body.size() : nl + 1;
            if (line.rfind("data: ", 0) != 0) continue;
            const std::string payload = line.substr(6);
            if (payload == "[DONE]") break;
            moengine::Json chunk;
            std::string jerr;
            CHECK(moengine::parse_json(payload, chunk, jerr), "parse SSE chunk JSON: %s", jerr.c_str());
            if (const moengine::Json* chs = chunk.get("choices"); chs && chs->is_array() && !chs->items.empty()) {
                if (const moengine::Json* d = chs->items[0].get("delta"); d && d->is_object()) {
                    if (const moengine::Json* c = d->get("content"); c && c->is_string() && !c->s.empty()) {
                        CHECK(is_valid_utf8_str(c->s), "every SSE delta.content chunk must be complete valid UTF-8");
                        CHECK(c->s.find("\xEF\xBF\xBD") == std::string::npos, "no U+FFFD in SSE delta.content");
                        assembled += c->s;
                    }
                }
            }
            if (const moengine::Json* u = chunk.get("usage"); u && u->is_object()) {
                if (const moengine::Json* ptd = u->get("prompt_tokens_details"); ptd && ptd->is_object()) {
                    if (const moengine::Json* ct = ptd->get("cached_tokens"); ct && ct->is_int() && ct->i64() == 96) {
                        saw_cached_96 = true;
                    }
                }
            }
        }
        CHECK(assembled == expected_text, "reassembled UTF-8 mismatch: got '%s'", assembled.c_str());
        CHECK(saw_cached_96, "streaming usage must expose prompt_tokens_details.cached_tokens=96");
    }

    // 2. WebUI /api/state/stream must include models[], engine.model, live.state, slots[], totals.reused, requests[], hardware.
    {
        moengine::platform::TcpConn cs;
        CHECK(moengine::platform::tcp_connect("127.0.0.1", port, cs, err), "connect /api/state/stream");
        const std::string sreq = "GET /api/state/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        (void) moengine::platform::tcp_write_all(cs.fd, sreq.data(), sreq.size());
        std::string sbuf;
        char tmp[4096];
        for (int i = 0; i < 20 && sbuf.find("\n\n") == std::string::npos; ++i) {
            const int64_t nr = moengine::platform::tcp_read(cs.fd, tmp, sizeof(tmp), 200);
            if (nr > 0) sbuf.append(tmp, static_cast<size_t>(nr));
        }
        moengine::platform::tcp_close(cs.fd);
        const size_t dp = sbuf.find("data: ");
        CHECK(dp != std::string::npos, "state SSE missing data frame");
        if (dp != std::string::npos) {
            const size_t de = sbuf.find('\n', dp + 6);
            const std::string js = sbuf.substr(dp + 6, de == std::string::npos ? std::string::npos : de - (dp + 6));
            moengine::Json st;
            std::string jerr;
            CHECK(moengine::parse_json(js, st, jerr) && st.is_object(), "parse state SSE JSON: %s", jerr.c_str());
            const moengine::Json* models = st.get("models");
            CHECK(models && models->is_array() && !models->items.empty() &&
                      models->items[0].get("id") && models->items[0].get("id")->s == "mock-utf8-webui" &&
                      models->items[0].get("status") && models->items[0].get("status")->get("value") &&
                      models->items[0].get("status")->get("value")->s == "loaded",
                  "state SSE models[] must mark active model loaded");
            const moengine::Json* eng = st.get("engine");
            CHECK(eng && eng->is_object() && eng->get("model") && eng->get("model")->s == "mock-utf8-webui",
                  "state SSE engine.model present");
            const moengine::Json* live = st.get("live");
            CHECK(live && live->is_object() && live->get("state") && live->get("state")->s == "idle",
                  "state SSE live.state=idle");
            const moengine::Json* totals = st.get("totals");
            CHECK(totals && totals->is_object() && totals->get("reused") && totals->get("reused")->i64() == 96 &&
                      totals->get("prompt") && totals->get("prompt")->i64() == 128,
                  "state SSE totals.prompt/reused populated");
            const moengine::Json* reqs = st.get("requests");
            CHECK(reqs && reqs->is_array() && !reqs->items.empty(), "state SSE requests[] populated");
        }
    }

    // 3. WebUI /api/logs/stream must emit event: logs with {instance_id, lines: [{msg, ...}], next, reset}.
    {
        moengine::platform::TcpConn cl;
        CHECK(moengine::platform::tcp_connect("127.0.0.1", port, cl, err), "connect /api/logs/stream");
        const std::string lreq = "GET /api/logs/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        (void) moengine::platform::tcp_write_all(cl.fd, lreq.data(), lreq.size());
        std::string lbuf;
        char tmp[4096];
        for (int i = 0; i < 20 && lbuf.find("event: logs") == std::string::npos; ++i) {
            const int64_t nr = moengine::platform::tcp_read(cl.fd, tmp, sizeof(tmp), 200);
            if (nr > 0) lbuf.append(tmp, static_cast<size_t>(nr));
        }
        moengine::platform::tcp_close(cl.fd);
        const size_t dp = lbuf.find("data: ");
        CHECK(lbuf.find("event: logs") != std::string::npos && dp != std::string::npos, "logs SSE event: logs");
        if (dp != std::string::npos) {
            const size_t de = lbuf.find('\n', dp + 6);
            const std::string js = lbuf.substr(dp + 6, de == std::string::npos ? std::string::npos : de - (dp + 6));
            moengine::Json lg;
            std::string jerr;
            CHECK(moengine::parse_json(js, lg, jerr) && lg.is_object(), "parse logs SSE JSON: %s", jerr.c_str());
            CHECK(lg.get("instance_id") && lg.get("instance_id")->is_string() &&
                      lg.get("next") && lg.get("next")->is_int() &&
                      lg.get("lines") && lg.get("lines")->is_array() && !lg.get("lines")->items.empty() &&
                      lg.get("lines")->items[0].get("msg") && lg.get("lines")->items[0].get("msg")->is_string(),
                  "logs SSE matches WebUI {instance_id, lines:[{msg}], next, reset} schema");
        }
    }

    server.stop();
    engine.stop();
    (void) std::remove(mock_path.c_str());
    std::printf("serve_cpp UTF-8 stop-boundary + cached_tokens + WebUI SSE schema tests: PASS\n");
}

void test_webui_full_telemetry_safetensors_and_modals() {
    std::string err;
    const std::string model_dir = "/tmp/moengine_webui_sf_model";
    const std::string mock_path = "/tmp/moengine_webui_full_mock.py";
    std::error_code ec;
    std::filesystem::remove_all(model_dir, ec);
    std::filesystem::create_directories(model_dir, ec);

    // Build a valid minimal .safetensors directory with config.json + 1 shard containing NVFP4 + MXFP4 + BF16 headers.
    {
        std::ofstream cf(model_dir + "/config.json");
        cf << R"({"architectures":["NemochonkForCausalLM"],"num_hidden_layers":72,"torch_dtype":"bfloat16"})";
    }
    {
        const std::string hdr =
            R"({)"
            R"("layers.0.experts.0.w1.weight":{"dtype":"U8","shape":[1024,512],"data_offsets":[0,524288]},)"
            R"("layers.0.experts.0.w1.weight_scale":{"dtype":"U8","shape":[1024,16],"data_offsets":[524288,540672]},)"
            R"("layers.0.attn.q_proj.weight":{"dtype":"U8","shape":[512,512],"data_offsets":[540672,802816]},)"
            R"("layers.0.attn.q_proj.weight_scale":{"dtype":"F8_E4M3","shape":[512,32],"data_offsets":[802816,819200]},)"
            R"("layers.0.input_layernorm.weight":{"dtype":"BF16","shape":[1024],"data_offsets":[819200,821248]})"
            R"(})";
        const uint64_t hlen = hdr.size();
        std::ofstream sf(model_dir + "/model-00001-of-00001.safetensors", std::ios::binary);
        unsigned char le[8];
        for (int i = 0; i < 8; ++i) le[i] = static_cast<unsigned char>((hlen >> (8 * i)) & 0xFFu);
        sf.write(reinterpret_cast<const char*>(le), 8);
        sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    }

    // Mock engine that emits full memory/VRAM/RAM INFO lines + cards + XSLOT + thinking + answer.
    {
        std::ofstream mf(mock_path);
        mf << R"PY(
import sys
sys.stdout.write("INFO context=1048576 batch_slots=2 text_prompt=1 dialect=inst_bracket eos_ids=0 "
                 "kv=fp8_ds_mla spill_total=14848 expert_slots=3995 expert_cache_mib=12740 "
                 "gpu_weight_mib=6946 ram_experts_mib=32768 host_embedding_mib=1024 host_vision_mib=3180 "
                 "ram_pinned=1\n")
sys.stdout.write("INFO cards=0000:01:00.0/3995/25.4/12740/2048\n")
sys.stdout.write("CONVERSATION parked=2 bytes=5242880 evictions=1\n")
sys.stdout.write("READY 1048576\n")
sys.stdout.flush()
payload = "[THINK]Checking telemetry.[/THINK]All green!".encode("utf-8")
for line in sys.stdin:
    line = line.rstrip("\r\n")
    if line == "QUIT": break
    if line.startswith("BGENT "):
        parts = line.split()
        slot = int(parts[1])
        nbytes = int(parts[-1])
        _ = sys.stdin.read(nbytes)
        sys.stdout.write(f"DONE 0 256 40.0 0.0 continue 0 0 128\n")
        sys.stdout.write(f"BADM {slot} 1\n")
        sys.stdout.write(f"XSLOT {slot} 5 20 800 1000 10 0 15/20\n")
        for b in payload:
            sys.stdout.write(f"BT {slot} {b}\n")
        sys.stdout.write(f"BDONE {slot} {len(payload)} stop 200.0\n")
        sys.stdout.flush()
)PY";
    }

    EngineStartOptions eopts;
    eopts.model_path = model_dir;
    eopts.served_model_name = "mock-nemochonk-webui";
    eopts.override_argv = {"/usr/bin/python3", "-u", mock_path};
    EngineClient engine;
    CHECK(engine.start(eopts, err, 15000), "webui full engine start: %s", err.c_str());

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    hcfg.dashboard_insecure = true;
    CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "webui full policy");
    HttpServer server(engine, hcfg);
    CHECK(server.start(err), "webui full server start: %s", err.c_str());
    const uint16_t port = server.bound_port();

    // 1. Run one chat request with an offered tool to populate monitor, history, leaderboard, and slot tail.
    {
        const std::string body =
            R"({"model":"mock-nemochonk-webui","stream":false,)"
            R"("tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}],)"
            R"("messages":[{"role":"user","content":"status check"}]})";
        auto r = http_exchange(
            port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
        CHECK(r.status == 200 && r.body.find("All green!") != std::string::npos,
              "webui full chat failed: %d %s", r.status, r.body.c_str());
    }

    // 2. Verify /status carries full VRAM/RAM breakdown, expert counts, safetensors metadata, leaderboard, and history.
    {
        auto rs = http_exchange(port, "GET /status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(rs.status == 200, "GET /status code=%d", rs.status);
        moengine::Json st;
        std::string jerr;
        CHECK(moengine::parse_json(rs.body, st, jerr) && st.is_object(), "parse /status JSON: %s", jerr.c_str());

        const moengine::Json* eng = st.get("engine");
        CHECK(eng && eng->is_object() &&
                  eng->get("kv") && eng->get("kv")->s == "fp8_ds_mla" &&
                  eng->get("expert_total") && eng->get("expert_total")->i64() == 14848 &&
                  eng->get("expert_slots") && eng->get("expert_slots")->i64() == 3995 &&
                  eng->get("gpu_weight_bytes") && eng->get("gpu_weight_bytes")->i64() == (6946LL << 20) &&
                  eng->get("vram_experts_bytes") && eng->get("vram_experts_bytes")->i64() == (12740LL << 20) &&
                  eng->get("vram_kv_bytes") && eng->get("vram_kv_bytes")->i64() == (2048LL << 20),
              "engine VRAM/expert split fields present");

        const moengine::Json* hw = st.get("hardware");
        const moengine::Json* rp = hw ? hw->get("ram_parts") : nullptr;
        CHECK(rp && rp->is_object() &&
                  rp->get("experts") && rp->get("experts")->i64() > 0 &&
                  rp->get("embeddings") && rp->get("embeddings")->i64() == (1024LL << 20) &&
                  rp->get("vision") && rp->get("vision")->i64() == (3180LL << 20) &&
                  rp->get("conversation") && rp->get("conversation")->i64() == 5242880 &&
                  rp->get("pinned") && rp->get("pinned")->is_true(),
              "hardware.ram_parts populated");

        const moengine::Json* models = st.get("models");
        const moengine::Json* sf = (models && models->is_array() && !models->items.empty())
                                       ? models->items[0].get("safetensors")
                                       : nullptr;
        CHECK(sf && sf->is_object() &&
                  sf->get("arch") && sf->get("arch")->s == "NemochonkForCausalLM" &&
                  sf->get("layers") && sf->get("layers")->i64() == 72 &&
                  sf->get("shards") && sf->get("shards")->i64() == 1 &&
                  sf->get("dtype") && sf->get("dtype")->s == "MXFP4" &&
                  sf->get("layer_quants") && sf->get("layer_quants")->is_array() &&
                  sf->get("layer_quants")->items.size() == 3,
              "models[0].safetensors populated with MXFP4/NVFP4/BF16 layer_quants");

        const moengine::Json* lb = st.get("leaderboard");
        CHECK(lb && lb->is_array() && !lb->items.empty() &&
                  lb->items[0].get("requests") && lb->items[0].get("requests")->i64() == 1 &&
                  lb->items[0].get("reused") && lb->items[0].get("reused")->i64() == 128 &&
                  lb->items[0].get("safetensors") && lb->items[0].get("safetensors")->is_object(),
              "leaderboard populated with per-model totals and safetensors");

        const moengine::Json* hist = st.get("history");
        CHECK(hist && hist->is_object() &&
                  hist->get("tok_s") && hist->get("tok_s")->is_array() && !hist->get("tok_s")->items.empty() &&
                  hist->get("prefill") && hist->get("prefill")->is_array() && !hist->get("prefill")->items.empty(),
              "history.tok_s and history.prefill populated");
    }

    // 3. Verify GET /api/monitor?id=chatcmpl-1 returns single transcript object (and 404 on unknown id).
    {
        auto rm = http_exchange(port, "GET /api/monitor?id=chatcmpl-1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(rm.status == 200, "GET /api/monitor?id=chatcmpl-1 status=%d", rm.status);
        moengine::Json rec;
        std::string jerr;
        CHECK(moengine::parse_json(rm.body, rec, jerr) && rec.is_object() &&
                  rec.get("reasoning") && rec.get("reasoning")->s == "Checking telemetry." &&
                  rec.get("output") && rec.get("output")->s == "All green!" &&
                  rec.get("tools") && rec.get("tools")->is_array() && !rec.get("tools")->items.empty(),
              "GET /api/monitor?id=chatcmpl-1 transcript detail: %s", rm.body.c_str());

        auto r404 = http_exchange(port, "GET /api/monitor?id=missing-id HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r404.status == 404, "GET /api/monitor?id=missing-id must return 404, got %d", r404.status);
    }

    // 4. Verify GET /api/slots/tail?id=0 returns single slot tail object.
    {
        auto rst = http_exchange(port, "GET /api/slots/tail?id=0 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(rst.status == 200 && rst.body.find("\"tail\"") != std::string::npos &&
                  rst.body.find("\"state\"") != std::string::npos,
              "GET /api/slots/tail?id=0: %s", rst.body.c_str());
    }

    server.stop();
    engine.stop();
    std::filesystem::remove_all(model_dir, ec);
    (void) std::remove(mock_path.c_str());
    std::printf("serve_cpp WebUI full telemetry + safetensors + monitor/slot modals tests: PASS\n");
}

void test_1hz_oscilloscope_graphs_and_live_prefill() {
    std::string err;
    const std::string mock_path = "/tmp/moengine_mock_oscilloscope_engine.py";
    {
        std::ofstream mf(mock_path);
        mf << R"PY(
import sys, time
sys.stdout.write("INFO engine=moengine context=65536 batch_slots=2 text_prompt=1 grammar=1 kv=fp8_ds_mla\n")
sys.stdout.write("CONV parked=3 bytes=1048576 evictions=1\n")
sys.stdout.write("READY 65536\n")
sys.stdout.flush()
payload = b"Streaming decode oscilloscope tokens!"
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    if line == "STATS": continue
    if line == "QUIT": break
    if line.startswith("BGENT "):
        parts = line.split()
        slot = int(parts[1])
        nbytes = int(parts[-1])
        _ = sys.stdin.read(nbytes)
        sys.stdout.write("PT 2048 32\n")
        sys.stdout.write("RESUME 512\n")
        sys.stdout.write("PP 1024 2048 125.0 8192.0\n")
        sys.stdout.flush()
        time.sleep(0.35)
        sys.stdout.write("DONE 0 2048 250.0 0.0 continue 0 0 512\n")
        sys.stdout.write(f"BADM {slot} 1\n")
        sys.stdout.flush()
        for b in payload:
            sys.stdout.write(f"BT {slot} {b}\n")
            sys.stdout.flush()
            time.sleep(0.015)
        sys.stdout.write(f"BDONE {slot} {len(payload)} stop 550.0\n")
        sys.stdout.flush()
)PY";
    }

    EngineStartOptions eopts;
    eopts.served_model_name = "mock-oscilloscope";
    eopts.override_argv = {"/usr/bin/python3", "-u", mock_path};
    EngineClient engine;
    CHECK(engine.start(eopts, err, 15000), "oscilloscope engine start: %s", err.c_str());

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    hcfg.dashboard_insecure = true;
    hcfg.telemetry_interval_ms = 80;
    CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "oscilloscope policy");
    HttpServer server(engine, hcfg);
    CHECK(server.start(err), "oscilloscope server start: %s", err.c_str());
    const uint16_t port = server.bound_port();

    auto fetch_status = [&]() -> moengine::Json {
        auto r = http_exchange(port, "GET /status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        moengine::Json j;
        std::string jerr;
        if (r.status == 200) (void) moengine::parse_json(r.body, j, jerr);
        return j;
    };

    // 1. Pre-seeded 60-sample zero baseline + CONV protocol parsing.
    {
        moengine::Json st = fetch_status();
        const moengine::Json* hist = st.get("history");
        CHECK(hist && hist->get("tok_s") && hist->get("tok_s")->items.size() == 60 &&
                  hist->get("prefill") && hist->get("prefill")->items.size() == 60 &&
                  hist->get("prefill_tok_s_mean") && hist->get("prefill_tok_s_mean")->items.size() == 60,
              "history series pre-seeded to 60 samples");
        const moengine::Json* conv = st.get("conversation");
        CHECK(conv && conv->get("parked") && conv->get("parked")->i64() == 3 &&
                  conv->get("bytes") && conv->get("bytes")->i64() == 1048576 &&
                  conv->get("evictions") && conv->get("evictions")->i64() == 1,
              "CONV protocol line parsed into conversation stats");
    }

    // 2. Launch request on background thread and inspect mid-prefill + mid-decode live telemetry.
    std::atomic<int> req_status{0};
    std::thread req_thr([&] {
        const std::string body =
            R"({"model":"mock-oscilloscope","stream":false,"messages":[{"role":"user","content":"oscilloscope"}]})";
        auto r = http_exchange(
            port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
        req_status.store(r.status);
    });

    bool saw_live_prefill = false;
    bool saw_live_decode = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (std::chrono::steady_clock::now() < deadline && req_status.load() == 0) {
        moengine::Json st = fetch_status();
        const moengine::Json* live = st.get("live");
        const moengine::Json* slots = st.get("slots");
        if (live && live->is_object() && slots && slots->is_array() && !slots->items.empty()) {
            const moengine::Json& s0 = slots->items[0];
            if (live->get("state") && live->get("state")->s == "reading" &&
                live->get("prefill_tok_s_mean") && live->get("prefill_tok_s_mean")->as_double() >= 8000.0 &&
                s0.get("state") && s0.get("state")->s == "prefill" &&
                s0.get("prefill_done") && s0.get("prefill_done")->i64() == 1024 &&
                s0.get("progress") && std::abs(s0.get("progress")->as_double() - 0.5) < 0.05 &&
                s0.get("reused") && s0.get("reused")->i64() == 512) {
                saw_live_prefill = true;
            }
            if (live->get("state") && live->get("state")->s == "generating" &&
                live->get("tok_s") && live->get("tok_s")->is_number() && live->get("tok_s")->as_double() > 5.0 &&
                s0.get("state") && s0.get("state")->s == "decoding" &&
                s0.get("tok_s") && s0.get("tok_s")->as_double() > 5.0) {
                saw_live_decode = true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    req_thr.join();
    CHECK(req_status.load() == 200, "oscilloscope request status=%d", req_status.load());
    CHECK(saw_live_prefill, "observed live PP prefill progress (50%%) and live.prefill_tok_s_mean");
    CHECK(saw_live_decode, "observed live sliding-window decode tok/s");

    // 3. Wait several idle telemetry ticks and verify 60-sample scrolling ring buffer records non-zero activity
    //    followed by trailing 0.0 idle ticks (oscilloscope scrolls right-to-left).
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    {
        moengine::Json st = fetch_status();
        const moengine::Json* hist = st.get("history");
        const moengine::Json* dec = hist ? hist->get("tok_s") : nullptr;
        const moengine::Json* pre = hist ? hist->get("prefill_tok_s_mean") : nullptr;
        CHECK(dec && dec->is_array() && dec->items.size() == 60, "history.tok_s keeps 60 samples");
        CHECK(pre && pre->is_array() && pre->items.size() == 60, "history.prefill_tok_s_mean keeps 60 samples");
        bool any_dec_pos = false;
        bool any_pre_pos = false;
        for (const auto& v : dec->items) {
            if (v.as_double() > 0.0) any_dec_pos = true;
        }
        for (const auto& v : pre->items) {
            if (v.as_double() >= 6000.0) any_pre_pos = true;
        }
        CHECK(any_dec_pos, "history.tok_s recorded non-zero live decode bars");
        CHECK(any_pre_pos, "history.prefill_tok_s_mean recorded non-zero PP/latched prefill bars");
        CHECK(dec->items.back().as_double() == 0.0, "idle ticks scroll trailing 0.0 into history.tok_s");
    }

    server.stop();
    engine.stop();
    (void) std::remove(mock_path.c_str());
    std::printf("serve_cpp 1 Hz oscilloscope + live PP prefill + sliding-window decode tests: PASS\n");
}

void test_slot_affinity_selection() {
    // Shared 512-byte system prompt + distinct 512-byte conversation bodies.
    const std::string sys(512, 'S');
    const std::string conv_a = sys + std::string(512, 'A');
    const std::string conv_b = sys + std::string(512, 'B');
    const std::string conv_a_turn2 = conv_a + std::string(300, 'x');
    const std::string conv_c_fresh = std::string(512, 'C');

    std::vector<bool> busy(4, false);
    std::vector<SlotAffinity> aff(4);

    // 1. Fresh unused slots: picks lowest unused slot (0).
    const auto h_a = hash_prompt_chunks(conv_a);
    CHECK(select_affinity_slot(busy, aff, h_a, "", 1.0, "", 0.0) == 0, "fresh picks slot 0");

    // Populate slots 0..2 with conv_a (seq 10), conv_b (seq 20), conv_a_older_sys (seq 30).
    aff[0] = SlotAffinity{hash_prompt_chunks(conv_a), 10, "", 1.0, "", 0.0};
    aff[1] = SlotAffinity{hash_prompt_chunks(conv_b), 20, "", 1.0, "", 0.0};
    aff[2] = SlotAffinity{hash_prompt_chunks(sys), 30, "", 1.0, "", 0.0};

    // 2. Returning conv_a_turn2 matches slot 0 (4 chunks) over slot 1/2 (2 shared sys chunks).
    const auto h_a2 = hash_prompt_chunks(conv_a_turn2);
    CHECK(select_affinity_slot(busy, aff, h_a2, "", 1.0, "", 0.0) == 0,
          "longest prefix match selects slot 0 over shorter shared system prompt");

    // 3. Modifier mismatch (steering profile differs) does NOT match slot 0; picks unused slot 3.
    CHECK(select_affinity_slot(busy, aff, h_a2, "", 1.0, "uncensored", 1.0) == 3,
          "modifier mismatch avoids slot 0 and picks unused slot 3");

    // 4. Unrelated prompt picks unused slot 3 before evicting any cached slot.
    const auto h_c = hash_prompt_chunks(conv_c_fresh);
    CHECK(select_affinity_slot(busy, aff, h_c, "", 1.0, "", 0.0) == 3,
          "unrelated prompt picks unused slot 3");

    // 5. Once all slots are populated, unrelated prompt picks LRU slot (slot 0, seq 10).
    aff[3] = SlotAffinity{h_c, 40, "", 1.0, "", 0.0};
    const auto h_d = hash_prompt_chunks(std::string(512, 'D'));
    CHECK(select_affinity_slot(busy, aff, h_d, "", 1.0, "", 0.0) == 0,
          "all slots populated: unrelated prompt picks LRU slot 0");

    // 6. Busy slot 0 is skipped even though it has the longest prefix match; falls back to slot 2 (more recent 2-chunk sys match).
    busy[0] = true;
    CHECK(select_affinity_slot(busy, aff, h_a2, "", 1.0, "", 0.0) == 2,
          "busy slot skipped; tie-breaks 2-chunk sys match on most recent seq (slot 2)");

    // 7. All busy returns -1.
    busy.assign(4, true);
    CHECK(select_affinity_slot(busy, aff, h_a2, "", 1.0, "", 0.0) == -1, "all busy returns -1");

    // 8. Config auto-scaling for max-queued when max-num-seqs > 8 and startup-timeout-ms parsing (Issue #281).
    {
        ServeConfig scfg;
        std::string cerr;
        const std::string cfg_json = R"({
            "version": 2,
            "server": { "host": "127.0.0.1", "port": 8080, "startup-timeout-ms": 600000 },
            "engine": { "max-num-seqs": 16 },
            "models": [
                { "served-model-name": "m1", "model": "/tmp/m1" },
                { "served-model-name": "m2", "model": "/tmp/m2", "max-queued": 20 }
            ]
        })";
        CHECK(parse_serve_config_json(cfg_json, "/tmp", scfg, cerr), "parse_serve_config_json failed: %s", cerr.c_str());
        CHECK(scfg.startup_timeout_ms == 600000, "startup-timeout-ms parsed");
        CHECK(scfg.models.size() == 2, "two models parsed");
        CHECK(scfg.models[0].max_queued == 128, "m1 auto-scaled max_queued = max(64, 16*8) = 128, got %d", scfg.models[0].max_queued);
        CHECK(scfg.models[1].max_queued == 20, "m2 explicit max-queued=20 preserved, got %d", scfg.models[1].max_queued);
    }
    std::printf("serve_cpp slot affinity & config scaling tests: PASS\n");
}

void test_issue4_http_openai_parity() {
    const std::string mock_path = "/tmp/moengine_issue4_mock.py";
    {
        std::ofstream mf(mock_path);
        mf << R"PY(
import sys

sys.stdout.write("INFO context=4096 batch_slots=1 text_prompt=1 grammar=1 dialect=chatml eos_ids=0\n")
sys.stdout.write("READY 4096\n")
sys.stdout.flush()

while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.rstrip("\r\n")
    if line == "QUIT":
        break
    if line == "STOP":
        continue
    if line.startswith("GENT "):
        parts = line.split()
        max_new = int(parts[1])
        has_grammar = any(p.startswith("grammar=") for p in parts[2:-1])
        nbytes = int(parts[-1])
        prompt = sys.stdin.read(nbytes)
        if "GRAMMAR_ERR" in prompt:
            sys.stdout.write("DONE 0 4 1.0 1.0 error\n")
            sys.stdout.flush()
            continue
        if "LONG_THINK" in prompt:
            reply = "<think>abcdefghijklmnopqrstuvwxyz0123456789</think>Answer"
            for ch in reply:
                sys.stdout.write(f"TOK {ord(ch)}\n")
                sys.stdout.flush()
            sys.stdout.write(f"DONE {len(reply)} 4 1.0 1.0 stop\n")
            sys.stdout.flush()
            continue
        if "TOOL_RESP" in prompt:
            reply = "<think>plan</think><tool_call>{\"name\":\"ping\",\"arguments\":{\"g\":" + ("true" if has_grammar else "false") + "}}</tool_call>"
            for ch in reply:
                sys.stdout.write(f"TOK {ord(ch)}\n")
            sys.stdout.write(f"DONE {len(reply)} 4 1.0 1.0 stop\n")
            sys.stdout.flush()
            continue
        reply = f"max_new={max_new}"
        for ch in reply:
            sys.stdout.write(f"TOK {ord(ch)}\n")
        sys.stdout.write(f"DONE {len(reply)} 4 1.0 1.0 stop\n")
        sys.stdout.flush()
)PY";
    }

    EngineStartOptions eopts;
    eopts.served_model_name = "mock-issue4";
    eopts.override_argv = {"/usr/bin/python3", "-u", mock_path};
    EngineClient engine;
    std::string err;
    if (!engine.start(eopts, err, 15000)) {
        CHECK(false, "issue4 mock start failed: %s", err.c_str());
        return;
    }
    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "issue4 policy");
    HttpServer server(engine, hcfg);
    if (!server.start(err)) {
        CHECK(false, "issue4 server start failed: %s", err.c_str());
        return;
    }
    const uint16_t port = server.bound_port();
    auto post_json = [&](const std::string& path, const std::string& body) {
        return http_exchange(port, "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                       std::to_string(body.size()) + "\r\n\r\n" + body);
    };

    // 1. HEAD /health and HEAD /v1/models return 200 with empty body and non-zero Content-Length
    {
        auto hh = http_exchange(port, "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(hh.status == 200 && hh.body.empty() && hh.headers.find("Content-Length:") != std::string::npos,
              "HEAD /health: status=%d body_len=%zu", hh.status, hh.body.size());
        auto hm = http_exchange(port, "HEAD /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(hm.status == 200 && hm.body.empty() && hm.headers.find("Content-Length:") != std::string::npos,
              "HEAD /v1/models: status=%d body_len=%zu", hm.status, hm.body.size());
    }

    // 2. Expect: 100-continue sends HTTP/1.1 100 Continue before reading body
    {
        moengine::platform::TcpConn conn;
        CHECK(moengine::platform::tcp_connect("127.0.0.1", port, conn, err), "100-continue connect");
        const std::string body = R"({"messages":[{"role":"user","content":"hi"}]})";
        const std::string hdr =
            "POST /apply-template HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            "Expect: 100-continue\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n";
        (void) moengine::platform::tcp_write_all(conn.fd, hdr.data(), hdr.size());
        char buf[256] = {};
        const int64_t n = moengine::platform::tcp_read(conn.fd, buf, sizeof(buf) - 1, 2000);
        CHECK(n > 0 && std::string(buf, static_cast<size_t>(n)).find("100 Continue") != std::string::npos,
              "Expect 100-continue interim response received");
        (void) moengine::platform::tcp_write_all(conn.fd, body.data(), body.size());
        std::string rest;
        for (;;) {
            const int64_t r = moengine::platform::tcp_read(conn.fd, buf, sizeof(buf), 5000);
            if (r <= 0) break;
            rest.append(buf, static_cast<size_t>(r));
        }
        moengine::platform::tcp_close(conn.fd);
        CHECK(rest.find("200 OK") != std::string::npos && rest.find("\"prompt\"") != std::string::npos,
              "Expect 100-continue final 200 OK");
    }

    // 3. max_completion_tokens takes precedence over deprecated max_tokens
    {
        auto r = post_json("/v1/chat/completions",
                           R"({"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":16,"max_tokens":200})");
        CHECK(r.status == 200 && r.body.find("max_new=16") != std::string::npos,
              "max_completion_tokens precedence: %s", r.body.c_str());
    }

    // 4. reasoning_budget_tokens closes SSE cleanly with HTTP/1.1, finish_reason=length, usage, and [DONE]
    {
        auto r = post_json("/v1/chat/completions",
                           R"({"messages":[{"role":"user","content":"LONG_THINK"}],"reasoning_budget_tokens":2,"stream":true})");
        CHECK(r.status == 200 && r.headers.find("HTTP/1.1 200 OK") != std::string::npos &&
                  r.headers.find("Connection: close") != std::string::npos,
              "SSE uses HTTP/1.1 + Connection: close");
        CHECK(r.body.find("\"finish_reason\":\"length\"") != std::string::npos &&
                  r.body.find("data: [DONE]") != std::string::npos,
              "reasoning_budget_tokens SSE closes cleanly with finish_reason=length and [DONE]: %s", r.body.c_str());
    }

    // 5. finish_reason="error" is preserved rather than rewritten to "stop"
    {
        auto r = post_json("/v1/chat/completions",
                           R"({"messages":[{"role":"user","content":"GRAMMAR_ERR"}]})");
        CHECK(r.status == 200 && r.body.find("\"finish_reason\":\"error\"") != std::string::npos,
              "finish_reason=error preserved: %s", r.body.c_str());
    }

    // 6. /v1/responses forwards tools grammar wire and emits streaming function_call item events
    {
        auto r = post_json("/v1/responses",
                           R"({"input":"TOOL_RESP","stream":true,"tools":[{"type":"function","name":"ping","parameters":{"type":"object"}}]})");
        CHECK(r.status == 200 &&
                  r.body.find("event: response.output_item.added") != std::string::npos &&
                  r.body.find("event: response.function_call_arguments.delta") != std::string::npos &&
                  r.body.find("event: response.output_item.done") != std::string::npos &&
                  r.body.find("\\\"g\\\":true") != std::string::npos,
              "/v1/responses streaming tool events + grammar wire: %s", r.body.c_str());
    }

    server.stop();
    engine.stop();
    std::printf("serve_cpp Issue #4 HTTP/OpenAI parity tests: PASS\n");
}

void test_issue5_multimodal_vision_pipeline() {
    namespace fs = std::filesystem;
    const std::string dir = (fs::temp_directory_path() / "moengine_serve_cpp_issue5").string();
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const std::string mock_path = dir + "/mock_vision_engine.py";
    const std::string state_path = dir + "/vision_state.json";
    {
        std::ofstream f(mock_path);
        f << R"PY(
import json, os, struct, sys

state_path = sys.argv[1]
state = {"enc_count": 0, "emb_paths": [], "last_prompt": "", "last_cmd": "", "last_magic": 0, "last_rows": 0}
def save():
    with open(state_path, "w") as sf:
        json.dump(state, sf)

sys.stdout.write("INFO context=4096 batch_slots=2 text_prompt=1 vision=1 vision_in_engine=1 dialect=addressed_atem\n")
sys.stdout.write("READY 4096 stop\n")
sys.stdout.flush()

stdin = sys.stdin.buffer
while True:
    raw = stdin.readline()
    if not raw:
        break
    line = raw.decode("utf-8", errors="replace").strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("ENC "):
        parts = line.split()
        in_p, out_p = parts[1], parts[2]
        with open(in_p, "rb") as f:
            img = f.read()
        if not img.startswith(b"\x89PNG"):
            sys.stdout.write("ENC ERR not a PNG\n")
            sys.stdout.flush()
            continue
        state["enc_count"] += 1
        n_rows = 4
        nx, ny, width = 2, 2, 8
        hdr = struct.pack("<iiiii", 0x31455653, n_rows, nx, ny, width)
        payload = struct.pack("<" + "f" * (n_rows * width), *([0.25] * (n_rows * width)))
        with open(out_p, "wb") as f:
            f.write(hdr + payload)
        save()
        sys.stdout.write(f"ENC OK {n_rows} {nx} {ny} 1\n")
        sys.stdout.flush()
        continue
    if line.startswith("BGENIT "):
        parts = line.split()
        slot = int(parts[1])
        emb_p = parts[-2]
        nbytes = int(parts[-1])
        prompt = stdin.read(nbytes).decode("utf-8", errors="replace")
        state["last_cmd"] = line
        state["last_prompt"] = prompt
        state["emb_paths"].append(emb_p)
        if os.path.exists(emb_p):
            with open(emb_p, "rb") as f:
                hdr = f.read(20)
            if len(hdr) == 20:
                magic, rows, _, _, _ = struct.unpack("<iiiii", hdr)
                state["last_magic"] = magic
                state["last_rows"] = rows
        save()
        pads = prompt.count("<|patch|>")
        reply = f"VISION_OK pads={pads} rows={state['last_rows']} enc={state['enc_count']}"
        sys.stdout.write(f"BADM {slot} {len(prompt)} 0 1.0\n")
        for ch in reply:
            sys.stdout.write(f"BT {slot} {ord(ch)}\n")
        sys.stdout.write(f"BDONE {slot} {len(reply)} 1.0 stop\n")
        sys.stdout.flush()
)PY";
    }

    // Two distinct valid 1x1 PNGs (base64 data URIs).
    const std::string png1_b64 =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    const std::string png2_b64 =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYPgPAAEDAQAIicLsAAAAASUVORK5CYII=";

    EngineStartOptions eopts;
    eopts.served_model_name = "mock-vision";
    eopts.override_argv = {"/usr/bin/python3", "-u", mock_path, state_path};
    EngineClient engine;
    std::string err;
    if (!engine.start(eopts, err, 15000)) {
        CHECK(false, "issue5 vision mock start failed: %s", err.c_str());
        return;
    }
    CHECK(engine.info().vision && engine.vision_in_engine(), "EngineInfo parsed vision=1 vision_in_engine=1");

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "issue5 policy");
    HttpServer server(engine, hcfg);
    if (!server.start(err)) {
        CHECK(false, "issue5 server start failed: %s", err.c_str());
        return;
    }
    const uint16_t port = server.bound_port();
    auto post_json = [&](const std::string& path, const std::string& body) {
        return http_exchange(port, "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                       std::to_string(body.size()) + "\r\n\r\n" + body);
    };

    // 1. First image request encodes via ENC and dispatches BGENIT with 4 expanded <|patch|> tokens
    {
        const std::string body =
            R"({"messages":[{"role":"user","content":[{"type":"text","text":"What color is this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,)" +
            png1_b64 + R"("}}]}],"max_tokens":32})";
        auto r = post_json("/v1/chat/completions", body);
        CHECK(r.status == 200 && r.body.find("VISION_OK pads=4 rows=4 enc=1") != std::string::npos,
              "issue5 first vision chat request: status=%d body=%s", r.status, r.body.c_str());
    }

    // 2. Second request with the SAME image hits the RAM content-hash dedup cache (enc_count stays 1)
    {
        const std::string body =
            R"({"messages":[{"role":"user","content":[{"type":"text","text":"Describe again"},{"type":"image_url","image_url":{"url":"data:image/png;base64,)" +
            png1_b64 + R"("}}]}],"max_tokens":32})";
        auto r = post_json("/v1/chat/completions", body);
        CHECK(r.status == 200 && r.body.find("VISION_OK pads=4 rows=4 enc=1") != std::string::npos,
              "issue5 cached vision chat request (no re-encode): status=%d body=%s", r.status, r.body.c_str());
    }

    // 3. /v1/responses with a distinct input_image triggers a 2nd ENC call and expands pads
    {
        const std::string body =
            R"({"input":[{"role":"user","content":[{"type":"input_text","text":"Inspect"},{"type":"input_image","image_url":"data:image/png;base64,)" +
            png2_b64 + R"("}]}],"max_output_tokens":32})";
        auto r = post_json("/v1/responses", body);
        CHECK(r.status == 200 && r.body.find("VISION_OK pads=4 rows=4 enc=2") != std::string::npos,
              "issue5 /v1/responses input_image: status=%d body=%s", r.status, r.body.c_str());
    }

    // 4. Verify magic header, prompt pad expansion, and zero leaked temp .emb files
    {
        std::ifstream sf(state_path);
        std::ostringstream ss;
        ss << sf.rdbuf();
        moengine::Json st;
        std::string jerr;
        CHECK(moengine::parse_json(ss.str(), st, jerr) && st.is_object(), "parse vision_state.json");
        CHECK(st.get("enc_count") && st.get("enc_count")->i64() == 2, "exactly 2 ENC calls total");
        CHECK(st.get("last_magic") && st.get("last_magic")->i64() == 0x31455653, "valid kEmbeddingsMagic header");
        CHECK(st.get("last_prompt") &&
                  st.get("last_prompt")->s.find("<|image_start|><|patch|><|patch|><|patch|><|patch|><|image_end|>") != std::string::npos,
              "prompt contains 4 expanded <|patch|> tokens");
        const moengine::Json* paths = st.get("emb_paths");
        CHECK(paths && paths->is_array() && paths->items.size() == 3, "3 request emb_paths recorded");
        if (paths && paths->is_array()) {
            for (const auto& p : paths->items) {
                CHECK(!fs::exists(p.s, ec), "temp emb file cleaned up: %s", p.s.c_str());
            }
        }
    }

    server.stop();
    engine.stop();

    // 5. Non-vision engine refuses image requests with explicit 400 (never silently drops image)
    const std::string novis_path = dir + "/mock_novision_engine.py";
    {
        std::ofstream f(novis_path);
        f << R"PY(
import sys
sys.stdout.write("INFO context=4096 batch_slots=1 text_prompt=1 vision=0 vision_in_engine=0 dialect=chatml\n")
sys.stdout.write("READY 4096 stop\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
)PY";
    }
    EngineStartOptions nvopts;
    nvopts.served_model_name = "mock-novision";
    nvopts.override_argv = {"/usr/bin/python3", "-u", novis_path};
    EngineClient nv_engine;
    if (!nv_engine.start(nvopts, err, 15000)) {
        CHECK(false, "issue5 novision mock start failed: %s", err.c_str());
        return;
    }
    HttpServer nv_server(nv_engine, hcfg);
    if (!nv_server.start(err)) {
        CHECK(false, "issue5 novision server start failed: %s", err.c_str());
        return;
    }
    {
        const std::string body =
            R"({"messages":[{"role":"user","content":[{"type":"text","text":"See this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,)" +
            png1_b64 + R"("}}]}]})";
        auto r = http_exchange(nv_server.bound_port(),
                               "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                   std::to_string(body.size()) + "\r\n\r\n" + body);
        CHECK(r.status == 400 && r.body.find("vision") != std::string::npos,
              "non-vision engine rejects image with 400: status=%d body=%s", r.status, r.body.c_str());
    }
    nv_server.stop();
    nv_engine.stop();
    fs::remove_all(dir, ec);
    std::printf("serve_cpp Issue #5 multimodal vision pipeline tests: PASS\n");
}

void test_issue16_swap_drain_lease_and_resilience() {
    const std::string mock_path = "/tmp/moengine_issue16_mock.py";
    const std::string events_path = "/tmp/moengine_issue16_events.log";
    (void) std::remove(events_path.c_str());
    {
        std::ofstream mf(mock_path);
        mf << R"PY(
import sys, time
name = sys.argv[1]
ev = sys.argv[2]
def log(msg):
    with open(ev, "a") as f:
        f.write(f"{name}:{msg}\n")
log("START")
sys.stdout.write("INFO context=4096 batch_slots=1 text_prompt=1 dialect=chatml eos_ids=0 ram_experts_bytes=4294967296 host_kv_budget_mib=2399\n")
sys.stdout.write("READY 4096\n")
sys.stdout.flush()
for line in sys.stdin:
    s = line.rstrip("\r\n")
    if s == "QUIT":
        log("QUIT")
        break
    elif s.startswith("SLEEP"):
        log("SLEEP")
        sys.stdout.write("VRAM vram_free_mib=22000 expert_slots=0 parked_mib=4096\n")
        sys.stdout.flush()
    elif s == "WAKE":
        log("WAKE")
        sys.stdout.write("VRAM vram_free_mib=18000 expert_slots=100\n")
        sys.stdout.flush()
    elif s.startswith("CACHE TRIM"):
        log("CACHE_TRIM")
        sys.stdout.write("CACHE conversations=0 ram_mib=0 prefix_mib=0\n")
        sys.stdout.flush()
    elif s.startswith("CACHE BUDGET"):
        parts = s.split()
        mib = parts[2] if len(parts) >= 3 else "0"
        log(f"CACHE_BUDGET:{mib}")
        sys.stdout.write(f"CACHE budget_mib={mib}\n")
        sys.stdout.flush()
    elif s.startswith("GENT "):
        parts = s.split()
        nbytes = int(parts[-1])
        prompt = sys.stdin.read(nbytes)
        if "SLOW" in prompt:
            time.sleep(0.25)
        out = f"FROM:{name}"
        for ch in out:
            sys.stdout.write(f"TOK {ord(ch)}\n")
        sys.stdout.write(f"DONE {len(out)} 4 1.0 1.0 stop\n")
        sys.stdout.flush()
)PY";
    }

    // 1. Bounded drain succeeds when an in-flight request finishes within swap_drain_timeout_ms.
    {
        ServeConfig rcfg;
        rcfg.host = "127.0.0.1";
        rcfg.port = 0;
        rcfg.ram_floor_mib = 4096;
        rcfg.model_cache_mib = 16384;
        rcfg.swap_drain_timeout_ms = 2000;
        {
            ModelEntryConfig a;
            a.model_path = "/tmp/alpha16";
            a.served_name = "alpha";
            a.park = true;
            a.override_argv = {"/usr/bin/python3", "-u", mock_path, "alpha", events_path};
            rcfg.models.push_back(std::move(a));

            ModelEntryConfig b;
            b.model_path = "/tmp/beta16";
            b.served_name = "beta";
            b.park = true;
            b.override_argv = {"/usr/bin/python3", "-u", mock_path, "beta", events_path};
            rcfg.models.push_back(std::move(b));

            ModelEntryConfig broken;
            broken.model_path = "/tmp/broken16";
            broken.served_name = "broken";
            broken.park = false;
            broken.override_argv = {"/usr/bin/python3", "-c", "import sys; sys.exit(2)"};
            rcfg.models.push_back(std::move(broken));
        }

        std::atomic<int64_t> sim_avail_ram{32768};
        ModelRouter router(rcfg);
        router.set_avail_ram_fn([&] { return sim_avail_ram.load(); });
        std::string err;
        CHECK(router.start_default(err), "issue16 start_default: %s", err.c_str());

        HttpServerConfig hcfg;
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "issue16 policy");
        HttpServer server(router, hcfg);
        CHECK(server.start(err), "issue16 server start: %s", err.c_str());
        const uint16_t port = server.bound_port();

        auto post_chat = [&](const std::string& model, const std::string& content) {
            const std::string body = R"({"model":")" + model + R"(","messages":[{"role":"user","content":")" + content + R"("}]})";
            return http_exchange(
                port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body);
        };

        // Fire a 250ms request on alpha, then immediately request beta -> swap must drain and succeed!
        RawHttpReply slow_r, swap_r;
        std::thread t_slow([&] { slow_r = post_chat("alpha", "SLOW"); });
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        std::thread t_swap([&] { swap_r = post_chat("beta", "fast"); });
        t_slow.join();
        t_swap.join();
        CHECK(slow_r.status == 200 && slow_r.body.find("FROM:alpha") != std::string::npos,
              "issue16 slow alpha req failed: status=%d body=%s", slow_r.status, slow_r.body.c_str());
        CHECK(swap_r.status == 200 && swap_r.body.find("FROM:beta") != std::string::npos,
              "issue16 drained swap to beta failed: status=%d body=%s", swap_r.status, swap_r.body.c_str());
        CHECK(router.parked_count() == 1, "issue16 expected alpha parked after swap, got %zu", router.parked_count());

        // 2. While beta holds an active ModelLease (pre-generate/ENC), busy RAM guard evicts parked alpha at ram_floor_mib
        //    and defers CACHE BUDGET recompute until beta is idle (even once avail RAM recovers above ram_floor_mib).
        {
            ModelLease lease;
            std::string lerr;
            CHECK(router.acquire_model("beta", lease, lerr) && lease, "issue16 acquire beta lease: %s", lerr.c_str());
            sim_avail_ram.store(3500);  // below 4096 floor, above 2048 idle evict_floor
            router.guard_once();
            CHECK(router.parked_count() == 0,
                  "issue16 expected parked alpha evicted immediately while beta is busy below ram_floor_mib");
            // Simulate RAM reclaimed by evicting alpha while beta is still leased: still must not send CACHE BUDGET yet.
            sim_avail_ram.store(20000);
            router.guard_once();
        }
        // Now beta is idle and avail RAM is comfortably above ram_floor_mib: next guard_once() must flush the deferred
        // CACHE BUDGET recompute (min(20000 - 4096, model_cache_mib=16384) = 15904 MiB).
        router.guard_once();
        {
            std::ifstream ef(events_path);
            std::stringstream ss;
            ss << ef.rdbuf();
            const std::string ev = ss.str();
            CHECK(ev.find("beta:CACHE_BUDGET:15904") != std::string::npos,
                  "expected deferred beta:CACHE_BUDGET:15904 after busy eviction -> idle transition, got:\n%s",
                  ev.c_str());
        }
        sim_avail_ram.store(32768);

        // 3. Failed swap to broken child must NEVER force-shutdown multi-model supervisor (`should_keep_running()`).
        {
            auto r = post_chat("broken", "hi");
            CHECK(r.status == 503, "issue16 broken model should return 503, got %d", r.status);
            CHECK(router.should_keep_running(), "issue16 multi-model router must stay alive after failed model load");
        }

        // 4. Re-load alpha cleanly after failed swap.
        {
            auto r = post_chat("alpha", "recovered");
            CHECK(r.status == 200 && r.body.find("FROM:alpha") != std::string::npos,
                  "issue16 recovery to alpha after broken swap: status=%d body=%s", r.status, r.body.c_str());
        }

        server.stop();
        router.stop_all();
    }

    // 5. Drain timeout returns 409 Conflict + Retry-After and leaves outgoing model untouched (no dual-GPU load).
    {
        ServeConfig rcfg;
        rcfg.host = "127.0.0.1";
        rcfg.port = 0;
        rcfg.ram_floor_mib = 4096;
        rcfg.model_cache_mib = 16384;
        rcfg.swap_drain_timeout_ms = 120;
        {
            ModelEntryConfig a;
            a.model_path = "/tmp/alpha16b";
            a.served_name = "alpha";
            a.park = true;
            a.override_argv = {"/usr/bin/python3", "-u", mock_path, "alpha", events_path};
            rcfg.models.push_back(std::move(a));

            ModelEntryConfig b;
            b.model_path = "/tmp/beta16b";
            b.served_name = "beta";
            b.park = true;
            b.override_argv = {"/usr/bin/python3", "-u", mock_path, "beta", events_path};
            rcfg.models.push_back(std::move(b));
        }

        ModelRouter router(rcfg);
        std::string err;
        CHECK(router.start_default(err), "issue16 timeout start_default: %s", err.c_str());

        HttpServerConfig hcfg;
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        CHECK(build_security_policy("127.0.0.1", "", {}, {}, hcfg.security, err), "issue16 timeout policy");
        HttpServer server(router, hcfg);
        CHECK(server.start(err), "issue16 timeout server start: %s", err.c_str());
        const uint16_t port = server.bound_port();

        ModelLease pin;
        CHECK(router.acquire_model("alpha", pin, err) && pin, "issue16 pin alpha lease: %s", err.c_str());

        // Swap via /v1/chat/completions while alpha lease is pinned -> 409 Conflict + Retry-After: 2
        {
            const std::string body = R"({"model":"beta","messages":[{"role":"user","content":"hi"}]})";
            auto r = http_exchange(
                port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body);
            CHECK(r.status == 409 && r.body.find("is busy") != std::string::npos,
                  "issue16 busy chat swap expected 409, got status=%d body=%s", r.status, r.body.c_str());
            CHECK(r.headers.find("Retry-After: 2") != std::string::npos,
                  "issue16 busy chat swap missing Retry-After header: %s", r.headers.c_str());
        }
        // Swap via /models/load while alpha lease is pinned -> 409 Conflict + beta never started!
        {
            const std::string body = R"({"model":"beta"})";
            auto r = http_exchange(
                port, "POST /models/load HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body);
            CHECK(r.status == 409 && r.body.find("is busy") != std::string::npos,
                  "issue16 busy /models/load expected 409, got status=%d body=%s", r.status, r.body.c_str());
            EngineClient* beta = router.find_engine("beta");
            CHECK(beta && !beta->alive(), "issue16 beta must NOT have started while alpha is busy");
            EngineClient* alpha = router.find_engine("alpha");
            CHECK(alpha && alpha->alive() && !alpha->asleep(), "issue16 alpha must stay active and awake on drain timeout");
        }

        pin.release();
        server.stop();
        router.stop_all();
    }

    (void) std::remove(mock_path.c_str());
    (void) std::remove(events_path.c_str());
    std::printf("serve_cpp Issue #16 swap drain, ModelLease, and lifecycle resilience tests: PASS\n");
}

}  // namespace

int main() {
    test_json();
    test_security();
    test_http_and_mock_engine();
    test_stage2_multislot_batching();
    test_stage3_dialects_tools_reasoning_guided();
    test_stage4_routes_responses_and_controls();
    test_stage5_config_router_and_ram_parking();
    test_stage6_multimodal_webui_and_hub();
    test_real_hardware_config_and_dialect_parity();
    test_utf8_stop_boundary_and_webui_schema();
    test_webui_full_telemetry_safetensors_and_modals();
    test_1hz_oscilloscope_graphs_and_live_prefill();
    test_slot_affinity_selection();
    test_issue4_http_openai_parity();
    test_issue5_multimodal_vision_pipeline();
    test_issue16_swap_drain_lease_and_resilience();
    if (g_fail == 0) {
        std::printf("serve_cpp_test: ALL PASSED\n");
        return 0;
    }
    std::printf("serve_cpp_test: %d FAILURES\n", g_fail);
    return 1;
}
