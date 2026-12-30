// src/program/server/http_transport.cpp - HTTP/1.x framing, SSE helpers, disconnect watch, and routing dispatch.
#include "http_server.hpp"
#include "http_internal.hpp"

#include "dialect.hpp"
#include "moengine/json.hpp"
#include "moengine/log.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace moengine::program::serve_cpp {

namespace {

bool has_header_ctl_chars(std::string_view s) {
    for (unsigned char c : s) {
        if (c == '\r' || c == '\n' || c == '\0' || (c < 0x20 && c != '\t') || c == 0x7f) return true;
    }
    return false;
}

std::string safe_header_val(const std::string& v) {
    return has_header_ctl_chars(v) ? std::string{} : v;
}

bool is_loopback_ip(std::string_view ip) {
    if (ip == "127.0.0.1" || ip == "::1" || ip == "::ffff:127.0.0.1" || ip == "localhost") return true;
    if (ip.rfind("127.", 0) == 0 || ip.rfind("::ffff:127.", 0) == 0) return true;
    return false;
}

}  // namespace

HttpServer::HttpServer(EngineClient& engine, HttpServerConfig cfg)
    : owned_router_(std::make_unique<ModelRouter>(engine)),
      router_(owned_router_.get()),
      cfg_(std::move(cfg)),
      started_at_(unix_now_s()),
      instance_id_("srv-" + std::to_string(started_at_) + "-" +
                   std::to_string(reinterpret_cast<uintptr_t>(this) & 0xFFFFu)),
      hist_decode_(60, 0.0),
      hist_prefill_(60, 0.0) {}

HttpServer::HttpServer(ModelRouter& router, HttpServerConfig cfg)
    : router_(&router),
      cfg_(std::move(cfg)),
      started_at_(unix_now_s()),
      instance_id_("srv-" + std::to_string(started_at_) + "-" +
                   std::to_string(reinterpret_cast<uintptr_t>(this) & 0xFFFFu)),
      hist_decode_(60, 0.0),
      hist_prefill_(60, 0.0) {}

EngineClient& HttpServer::active_engine_ref() const {
    EngineClient* eng = router_ ? router_->active_engine() : nullptr;
    if (!eng) {
        moengine::log::error("moengine serve", "active_engine_ref called with no engine registered");
        throw std::runtime_error("active_engine_ref called with no engine registered");
    }
    return *eng;
}

HttpServer::~HttpServer() {
    stop();
}

bool HttpServer::start(std::string& err) {
    if (running_.load()) return true;
    moengine::platform::ignore_broken_pipe();
    if (!moengine::platform::wake_pipe_create(watch_wake_, err)) {
        return false;
    }
    if (!moengine::platform::tcp_listen(cfg_.host, cfg_.port, 128, listener_, err)) {
        moengine::platform::wake_pipe_close(watch_wake_);
        return false;
    }
    running_.store(true);
    disconnect_thread_ = std::thread(&HttpServer::disconnect_loop, this);
    telemetry_thread_ = std::thread(&HttpServer::telemetry_loop, this);
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    return true;
}

void HttpServer::reap_finished_handlers() {
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lk(conns_mu_);
        to_join.swap(finished_threads_);
    }
    for (auto& t : to_join) {
        if (t.joinable()) t.join();
    }
}

bool HttpServer::dashboard_inspection_allowed(const HttpRequest& req) const {
    if (cfg_.dashboard_insecure) return true;
    if (!req.peer_ip.empty()) return is_loopback_ip(req.peer_ip);
    return is_loopback_ip(host_name(cfg_.host));
}

void HttpServer::stop() {
    if (!running_.exchange(false)) return;
    moengine::platform::tcp_close(listener_.fd);
    if (accept_thread_.joinable()) accept_thread_.join();

    // Shutdown all active client sockets so blocked readers/writers wake immediately.
    {
        std::lock_guard<std::mutex> lk(conns_mu_);
        for (int fd : active_fds_) {
            moengine::platform::tcp_shutdown(fd);
        }
    }
    moengine::platform::wake_pipe_signal(watch_wake_);
    log_cv_.notify_all();
    telemetry_cv_.notify_all();

    // Join every connection handler thread before stopping telemetry/disconnect or destroying state.
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lk(conns_mu_);
        for (auto& [_, t] : active_threads_) {
            to_join.push_back(std::move(t));
        }
        active_threads_.clear();
        for (auto& t : finished_threads_) {
            to_join.push_back(std::move(t));
        }
        finished_threads_.clear();
    }
    for (auto& t : to_join) {
        if (t.joinable()) t.join();
    }

    if (telemetry_thread_.joinable()) telemetry_thread_.join();
    if (disconnect_thread_.joinable()) disconnect_thread_.join();
    moengine::platform::wake_pipe_close(watch_wake_);
}

void HttpServer::watch_disconnect(int fd, std::function<void()> on_disconnect) {
    if (fd < 0) return;
    {
        std::lock_guard<std::mutex> lk(watch_mu_);
        disconnect_cbs_[fd] = std::move(on_disconnect);
    }
    moengine::platform::wake_pipe_signal(watch_wake_);
}

void HttpServer::unwatch_disconnect(int fd) {
    if (fd < 0) return;
    bool removed = false;
    {
        std::unique_lock<std::mutex> lk(watch_mu_);
        removed = (disconnect_cbs_.erase(fd) > 0);
        watch_cv_.wait(lk, [&] { return firing_disconnect_fds_.count(fd) == 0; });
    }
    if (removed) moengine::platform::wake_pipe_signal(watch_wake_);
}

void HttpServer::disconnect_loop() {
    std::vector<moengine::platform::FdWatch> watches;
    while (running_.load()) {
        watches.clear();
        {
            std::lock_guard<std::mutex> lk(watch_mu_);
            watches.reserve(disconnect_cbs_.size());
            for (const auto& [fd, _] : disconnect_cbs_) {
                watches.push_back(moengine::platform::FdWatch{fd, false});
            }
        }
        const int dead = moengine::platform::tcp_poll_disconnects(watches, watch_wake_.rfd, 1000);
        moengine::platform::wake_pipe_drain(watch_wake_);
        if (dead <= 0) continue;

        std::vector<std::pair<int, std::function<void()>>> to_fire;
        {
            std::lock_guard<std::mutex> lk(watch_mu_);
            for (const auto& w : watches) {
                if (!w.disconnected) continue;
                auto it = disconnect_cbs_.find(w.fd);
                if (it != disconnect_cbs_.end()) {
                    firing_disconnect_fds_.insert(w.fd);
                    to_fire.emplace_back(w.fd, std::move(it->second));
                    disconnect_cbs_.erase(it);
                }
            }
        }
        for (auto& [dfd, cb] : to_fire) {
            if (cb) cb();
            {
                std::lock_guard<std::mutex> lk(watch_mu_);
                firing_disconnect_fds_.erase(dfd);
            }
            watch_cv_.notify_all();
        }
    }
}

int HttpServer::parse_http_request(int fd, size_t max_body_bytes, int timeout_ms,
                                   HttpRequest& out, std::string& err_msg) {
    out = {};
    constexpr size_t kMaxHeaderBytes = 64u << 10;
    std::string buf;
    buf.reserve(4096);
    size_t hdr_end = std::string::npos;
    char tmp[4096];

    while (hdr_end == std::string::npos) {
        const int64_t n = moengine::platform::tcp_read(fd, tmp, sizeof(tmp), timeout_ms);
        if (n == -2) {
            err_msg = "request header timed out";
            return 408;
        }
        if (n <= 0) {
            err_msg = "connection closed";
            return -1;
        }
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end != std::string::npos) {
            if (hdr_end > kMaxHeaderBytes) {
                err_msg = "request headers too large";
                return 431;
            }
            break;
        }
        if (buf.size() > kMaxHeaderBytes) {
            err_msg = "request headers too large";
            return 431;
        }
    }

    const std::string header_block = buf.substr(0, hdr_end);
    std::string body_rem = buf.substr(hdr_end + 4);

    size_t line_end = header_block.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? header_block : header_block.substr(0, line_end);
    if (has_header_ctl_chars(req_line)) {
        err_msg = "malformed HTTP request line";
        return 400;
    }
    {
        std::istringstream is(req_line);
        std::string extra;
        if (!(is >> out.method >> out.target >> out.version) || (is >> extra)) {
            err_msg = "malformed HTTP request line";
            return 400;
        }
        if (out.version != "HTTP/1.0" && out.version != "HTTP/1.1") {
            err_msg = "invalid HTTP version";
            return 400;
        }
        out.path = normalize_path(out.target);
    }

    bool has_cl = false;
    bool has_te = false;
    if (line_end != std::string::npos) {
        size_t p = line_end + 2;
        while (p < header_block.size()) {
            size_t nxt = header_block.find("\r\n", p);
            const std::string hline =
                (nxt == std::string::npos) ? header_block.substr(p) : header_block.substr(p, nxt - p);
            if (has_header_ctl_chars(hline)) {
                err_msg = "malformed HTTP header";
                return 400;
            }
            const size_t colon = hline.find(':');
            if (colon == std::string::npos || colon == 0) {
                err_msg = "malformed HTTP header";
                return 400;
            }
            const std::string name = to_lower(trim_ws(std::string_view(hline).substr(0, colon)));
            if (name.empty()) {
                err_msg = "malformed HTTP header";
                return 400;
            }
            const std::string val = trim_ws(std::string_view(hline).substr(colon + 1));
            if (name == "content-length") {
                if (has_cl) {
                    err_msg = "duplicate Content-Length header";
                    return 400;
                }
                has_cl = true;
            } else if (name == "transfer-encoding") {
                if (has_te) {
                    err_msg = "duplicate Transfer-Encoding header";
                    return 400;
                }
                has_te = true;
            } else if (name == "host" || name == "authorization" || name == "x-api-key" ||
                       name == "origin" || name == "expect" || name == "content-type") {
                if (out.headers.count(name) > 0) {
                    err_msg = "duplicate singleton header: " + name;
                    return 400;
                }
            }
            out.headers[name] = val;
            if (nxt == std::string::npos) break;
            p = nxt + 2;
        }
    }

    if (has_te && has_cl) {
        err_msg = "ambiguous Transfer-Encoding and Content-Length";
        return 400;
    }

    bool chunked = false;
    if (has_te) {
        const std::string te = to_lower(trim_ws(out.header("transfer-encoding")));
        if (te != "chunked") {
            err_msg = "unsupported Transfer-Encoding";
            return 400;
        }
        chunked = true;
    }

    auto read_more = [&](std::string& dst) -> int {
        const int64_t n = moengine::platform::tcp_read(fd, tmp, sizeof(tmp), timeout_ms);
        if (n == -2) {
            err_msg = "request body timed out";
            return 408;
        }
        if (n <= 0) {
            err_msg = "the request body ended early";
            return 400;
        }
        dst.append(tmp, static_cast<size_t>(n));
        return 0;
    };

    if (chunked) {
        if (out.version == "HTTP/1.1" && to_lower(trim_ws(out.header("expect"))) == "100-continue" && body_rem.empty()) {
            static constexpr std::string_view kContinue = "HTTP/1.1 100 Continue\r\n\r\n";
            (void) moengine::platform::tcp_write_all(fd, kContinue.data(), kContinue.size());
        }
        std::string raw = std::move(body_rem);
        out.body.clear();
        for (;;) {
            size_t crlf = std::string::npos;
            while ((crlf = raw.find("\r\n")) == std::string::npos) {
                if (raw.size() > 8192) {
                    err_msg = "malformed chunk size line";
                    return 400;
                }
                if (int rc = read_more(raw); rc != 0) return rc;
            }
            std::string size_str = raw.substr(0, crlf);
            if (has_header_ctl_chars(size_str)) {
                err_msg = "malformed chunk size line";
                return 400;
            }
            const size_t semi = size_str.find(';');
            if (semi != std::string::npos) size_str.resize(semi);
            size_str = trim_ws(size_str);
            if (size_str.empty()) {
                err_msg = "malformed chunk size";
                return 400;
            }
            for (unsigned char c : size_str) {
                if (!std::isxdigit(c)) {
                    err_msg = "malformed chunk size";
                    return 400;
                }
            }
            errno = 0;
            char* endp = nullptr;
            const unsigned long long csz_ull = std::strtoull(size_str.c_str(), &endp, 16);
            if (errno == ERANGE || !endp || *endp != '\0') {
                err_msg = "malformed chunk size";
                return 400;
            }
            if (csz_ull > std::numeric_limits<size_t>::max() - 2u) {
                err_msg = "request body exceeds size limit";
                return 413;
            }
            const size_t csz = static_cast<size_t>(csz_ull);
            raw.erase(0, crlf + 2);
            if (csz == 0) {
                // Consume optional trailer headers followed by terminating CRLF.
                size_t trailer_bytes = 0;
                constexpr size_t kMaxTrailerBytes = 8192;
                for (;;) {
                    size_t tr_crlf = std::string::npos;
                    while ((tr_crlf = raw.find("\r\n")) == std::string::npos) {
                        if (trailer_bytes + raw.size() > kMaxTrailerBytes) {
                            err_msg = "malformed chunk trailer";
                            return 400;
                        }
                        if (int rc = read_more(raw); rc != 0) return rc;
                    }
                    if (tr_crlf == 0) {
                        raw.erase(0, 2);
                        break;
                    }
                    const std::string tline = raw.substr(0, tr_crlf);
                    if (has_header_ctl_chars(tline)) {
                        err_msg = "malformed chunk trailer";
                        return 400;
                    }
                    const size_t colon = tline.find(':');
                    if (colon == std::string::npos || colon == 0) {
                        err_msg = "malformed chunk trailer";
                        return 400;
                    }
                    trailer_bytes += tr_crlf + 2;
                    if (trailer_bytes > kMaxTrailerBytes) {
                        err_msg = "malformed chunk trailer";
                        return 400;
                    }
                    raw.erase(0, tr_crlf + 2);
                }
                break;
            }
            if (out.body.size() > max_body_bytes || csz > max_body_bytes - out.body.size()) {
                err_msg = "request body exceeds size limit";
                return 413;
            }
            while (raw.size() < csz + 2) {
                if (int rc = read_more(raw); rc != 0) return rc;
            }
            out.body.append(raw, 0, csz);
            if (raw[csz] != '\r' || raw[csz + 1] != '\n') {
                err_msg = "malformed chunk terminator";
                return 400;
            }
            raw.erase(0, csz + 2);
        }
        return 0;
    }

    if (has_cl) {
        const std::string cl_str = out.header("content-length");
        if (cl_str.empty()) {
            err_msg = "invalid Content-Length";
            return 400;
        }
        for (unsigned char c : cl_str) {
            if (!std::isdigit(c)) {
                err_msg = "invalid Content-Length";
                return 400;
            }
        }
        errno = 0;
        char* endp = nullptr;
        const unsigned long long cl_ull = std::strtoull(cl_str.c_str(), &endp, 10);
        if (errno == ERANGE || !endp || *endp != '\0') {
            err_msg = "invalid Content-Length";
            return 400;
        }
        if (cl_ull > max_body_bytes) {
            err_msg = "request body exceeds size limit";
            return 413;
        }
        const size_t cl = static_cast<size_t>(cl_ull);
        out.body = std::move(body_rem);
        if (out.version == "HTTP/1.1" && to_lower(trim_ws(out.header("expect"))) == "100-continue" && out.body.size() < cl) {
            static constexpr std::string_view kContinue = "HTTP/1.1 100 Continue\r\n\r\n";
            (void) moengine::platform::tcp_write_all(fd, kContinue.data(), kContinue.size());
        }
        while (out.body.size() < cl) {
            if (int rc = read_more(out.body); rc != 0) return rc;
        }
        out.body.resize(cl);
    }
    return 0;
}

void HttpServer::send_json(int fd, int status, const std::string& reason, const std::string& json_body,
                           const std::string& cors_origin, const std::string& extra_headers, bool head_only) {
    std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
    resp += "Content-Type: application/json\r\n";
    resp += "Content-Length: " + std::to_string(json_body.size()) + "\r\n";
    resp += "Cache-Control: no-store\r\n";
    resp += "X-Content-Type-Options: nosniff\r\n";
    resp += "Connection: close\r\n";
    const std::string safe_cors = safe_header_val(cors_origin);
    if (!safe_cors.empty()) {
        resp += "Access-Control-Allow-Origin: " + safe_cors + "\r\n";
        resp += "Vary: Origin\r\n";
    }
    if (!extra_headers.empty()) resp += extra_headers;
    resp += "\r\n";
    if (!head_only) resp += json_body;
    (void) moengine::platform::tcp_write_all(fd, resp.data(), resp.size());
}

void HttpServer::send_text(int fd, int status, const std::string& reason, const std::string& content_type,
                           const std::string& body, const std::string& cors_origin) {
    std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
    resp += "Content-Type: " + content_type + "\r\n";
    resp += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    resp += "Cache-Control: no-store\r\n";
    resp += "X-Content-Type-Options: nosniff\r\n";
    resp += "Connection: close\r\n";
    const std::string safe_cors = safe_header_val(cors_origin);
    if (!safe_cors.empty()) {
        resp += "Access-Control-Allow-Origin: " + safe_cors + "\r\n";
        resp += "Vary: Origin\r\n";
    }
    resp += "\r\n";
    resp += body;
    (void) moengine::platform::tcp_write_all(fd, resp.data(), resp.size());
}

void HttpServer::send_error(int fd, int status, const std::string& reason, const std::string& type,
                            const std::string& message, const std::string& cors_origin,
                            const std::string& extra_headers) {
    moengine::Json err_obj = moengine::Json::make_object({
        {"type", moengine::Json::make_string(type)},
        {"message", moengine::Json::make_string(message)},
    });
    moengine::Json root = moengine::Json::make_object({{"error", std::move(err_obj)}});
    send_json(fd, status, reason, dump_json(root), cors_origin, extra_headers);
}

bool HttpServer::send_sse_headers(int fd, const std::string& cors_origin) {
    std::string resp = "HTTP/1.1 200 OK\r\n";
    resp += "Content-Type: text/event-stream\r\n";
    resp += "Cache-Control: no-store\r\n";
    resp += "X-Content-Type-Options: nosniff\r\n";
    resp += "X-Accel-Buffering: no\r\n";
    resp += "Connection: close\r\n";
    const std::string safe_cors = safe_header_val(cors_origin);
    if (!safe_cors.empty()) {
        resp += "Access-Control-Allow-Origin: " + safe_cors + "\r\n";
        resp += "Vary: Origin\r\n";
    }
    resp += "\r\n";
    return moengine::platform::tcp_write_all(fd, resp.data(), resp.size());
}

bool HttpServer::send_sse_data(int fd, const std::string& payload) {
    std::string frame = "data: " + payload + "\n\n";
    return moengine::platform::tcp_write_all(fd, frame.data(), frame.size());
}

bool HttpServer::send_sse_event(int fd, const std::string& event_name, const std::string& payload) {
    std::string frame = "event: " + event_name + "\ndata: " + payload + "\n\n";
    return moengine::platform::tcp_write_all(fd, frame.data(), frame.size());
}

void HttpServer::accept_loop() {
    while (running_.load()) {
        reap_finished_handlers();
        moengine::platform::TcpConn conn;
        std::string aerr;
        const int r = moengine::platform::tcp_accept(listener_, 200, conn, aerr);
        if (r == 0) continue;
        if (r < 0) {
            if (running_.load()) {
                moengine::log::warn("moengine serve", "accept failed: %s", aerr.c_str());
            }
            continue;
        }
        static constexpr int kMaxConcurrentHandlers = 256;
        if (active_handlers_.load() >= kMaxConcurrentHandlers) {
            send_error(conn.fd, 503, "Service Unavailable", "server_error", "too many concurrent connections", "");
            moengine::platform::tcp_close(conn.fd);
            continue;
        }
        active_handlers_.fetch_add(1);
        std::lock_guard<std::mutex> lk(conns_mu_);
        const uint64_t hid = next_handler_id_++;
        const int cfd = conn.fd;
        active_fds_.insert(cfd);
        active_threads_.emplace(hid, std::thread([this, hid, cfd, conn = std::move(conn)]() mutable {
            handle_connection(std::move(conn));
            active_handlers_.fetch_sub(1);
            std::lock_guard<std::mutex> lk2(conns_mu_);
            active_fds_.erase(cfd);
            auto it = active_threads_.find(hid);
            if (it != active_threads_.end()) {
                finished_threads_.push_back(std::move(it->second));
                active_threads_.erase(it);
            }
        }));
    }
}

void HttpServer::handle_connection(moengine::platform::TcpConn conn) {
    int fd = conn.fd;
    const std::string peer_ip = conn.peer_ip;
    struct CloseGuard {
        HttpServer* srv;
        int& fd;
        ~CloseGuard() {
            {
                std::lock_guard<std::mutex> lk(srv->conns_mu_);
                srv->active_fds_.erase(fd);
            }
            moengine::platform::tcp_close(fd);
        }
    } guard{this, fd};

    HttpRequest req;
    std::string perr;
    const int prc = parse_http_request(fd, cfg_.max_body_bytes, cfg_.read_timeout_ms, req, perr);
    if (prc < 0) return;
    if (prc != 0) {
        const std::string reason = (prc == 413) ? "Payload Too Large"
                                   : (prc == 408) ? "Request Timeout"
                                   : (prc == 431) ? "Request Header Fields Too Large"
                                                  : "Bad Request";
        send_error(fd, prc, reason, "invalid_request_error", perr);
        return;
    }
    req.peer_ip = peer_ip;

    const std::string host = req.header("host");
    const std::string origin = req.header("origin");
    std::string cors;
    if (!origin.empty() && origin_allowed(origin, host, cfg_.security)) {
        cors = safe_header_val(origin);
    }

    // DNS-rebinding Host check.
    // HTTP/1.1 requires a valid Host header; reject missing/empty or disallowed Host.
    if (!host_allowed(host, cfg_.security)) {
        const bool missing = host.empty();
        send_error(fd, missing ? 400 : 403, missing ? "Bad Request" : "Forbidden",
                   missing ? "invalid_request_error" : "forbidden",
                   missing ? "missing Host header"
                           : ("Host header '" + host + "' is not allowed (pass --allowed-host)"),
                   cors);
        return;
    }

    // CORS preflight.
    if (req.method == "OPTIONS") {
        std::string hdrs = "HTTP/1.1 204 No Content\r\n";
        const std::string safe_cors = safe_header_val(cors);
        if (!safe_cors.empty()) {
            hdrs += "Access-Control-Allow-Origin: " + safe_cors + "\r\n";
            hdrs += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
            hdrs += "Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key\r\n";
            hdrs += "Vary: Origin\r\n";
        }
        hdrs += "Content-Length: 0\r\nConnection: close\r\n\r\n";
        (void) moengine::platform::tcp_write_all(fd, hdrs.data(), hdrs.size());
        return;
    }

    // Health probe and static WebUI assets are unauthenticated.
    if ((req.path == "/health" || req.path == "/api/health") && (req.method == "GET" || req.method == "HEAD")) {
        handle_health(fd, req, cors);
        return;
    }
    if (req.method == "GET") {
        if (req.path == "/" || req.path.empty()) {
            handle_static_asset(fd, req, cors, "index.html");
            return;
        }
        if (req.path == "/favicon.ico") {
            handle_static_asset(fd, req, cors, "favicon.svg");
            return;
        }
        if (req.path.rfind("/web/", 0) == 0) {
            handle_static_asset(fd, req, cors, req.path.substr(5));
            return;
        }
        if (req.path.rfind("/fonts/", 0) == 0) {
            handle_static_asset(fd, req, cors, req.path.substr(1));
            return;
        }
    }

    // API key authentication when configured.
    if (!cfg_.security.api_key.empty()) {
        if (!auth_matches(req.header("authorization"), req.header("x-api-key"), cfg_.security.api_key)) {
            send_error(fd, 401, "Unauthorized", "authentication_error", "Invalid or missing API key", cors);
            return;
        }
    }

    // Unauthenticated cross-origin POST guard.
    if (req.method == "POST" && cfg_.security.api_key.empty() && !origin.empty()) {
        if (!origin_allowed(origin, host, cfg_.security)) {
            send_error(fd, 403, "Forbidden", "forbidden",
                       "web pages of " + origin + " may not use this server without an API key", cors);
            return;
        }
        const std::string ct = to_lower(req.header("content-type"));
        if (!req.body.empty() && ct.rfind("application/json", 0) != 0) {
            send_error(fd, 415, "Unsupported Media Type", "invalid_request_error", "send application/json", cors);
            return;
        }
    }

    // Fail closed with 503 instead of dereferencing a null engine pointer in downstream routes.
    if (!router_ || !router_->active_engine()) {
        send_error(fd, 503, "Service Unavailable", "server_error", "no engine registered", cors);
        return;
    }

    // GET / HEAD routes
    if (req.path == "/v1/models" || req.path == "/models") {
        if (req.method != "GET" && req.method != "HEAD") {
            send_error(fd, 405, "Method Not Allowed", "invalid_request_error", "GET required", cors);
            return;
        }
        handle_models(fd, req, cors);
        return;
    }
    if (req.path.rfind("/v1/models/", 0) == 0 || req.path.rfind("/models/", 0) == 0) {
        if (req.path == "/models/load" || req.path == "/models/unload") {
            if (req.method != "POST") {
                send_error(fd, 405, "Method Not Allowed", "invalid_request_error", "POST required", cors);
                return;
            }
            handle_load_unload(fd, req, cors, req.path == "/models/load");
            return;
        }
        if (req.method != "GET") {
            send_error(fd, 405, "Method Not Allowed", "invalid_request_error", "GET required", cors);
            return;
        }
        const size_t pos = req.path.find("/models/");
        handle_one_model(fd, req, cors, req.path.substr(pos + 8));
        return;
    }
    if (req.path == "/props" && req.method == "GET") { handle_props(fd, req, cors); return; }
    if (req.path == "/slots" && req.method == "GET") { handle_slots(fd, req, cors); return; }
    if ((req.path == "/status" || req.path == "/v1/status") && req.method == "GET") {
        handle_status(fd, req, cors);
        return;
    }
    if (req.path == "/metrics" && req.method == "GET") { handle_metrics(fd, req, cors); return; }
    if (req.path == "/api/monitor" && req.method == "GET") { handle_monitor_get(fd, req, cors); return; }
    if (req.path == "/api/logs" && req.method == "GET") { handle_logs_get(fd, req, cors); return; }
    if (req.path == "/api/logs/stream" && req.method == "GET") { handle_logs_stream(fd, req, cors); return; }
    if (req.path == "/api/state/stream" && req.method == "GET") { handle_state_stream(fd, req, cors); return; }
    if (req.path == "/api/slots/tail" && req.method == "GET") { handle_slots_tail(fd, req, cors); return; }

    // Stateless Responses API subpaths (GET/POST /v1/responses/{id}...) -> 404 not_found
    if (req.path.rfind("/v1/responses/", 0) == 0) {
        moengine::Json err_obj = moengine::Json::make_object({
            {"type", moengine::Json::make_string("invalid_request_error")},
            {"code", moengine::Json::make_string("not_found")},
            {"message", moengine::Json::make_string(
                            "this server is stateless and stores no responses; send the whole conversation to POST /v1/responses")},
        });
        send_json(fd, 404, "Not Found", dump_json(moengine::Json::make_object({{"error", std::move(err_obj)}})), cors);
        return;
    }

    // POST inference & helper routes
    if (req.path == "/v1/chat/completions") {
        if (req.method != "POST") {
            send_error(fd, 405, "Method Not Allowed", "invalid_request_error", "POST required for /v1/chat/completions", cors);
            return;
        }
        handle_completions(fd, req, cors, /*is_chat=*/true);
        return;
    }
    if (req.path == "/v1/completions") {
        if (req.method != "POST") {
            send_error(fd, 405, "Method Not Allowed", "invalid_request_error", "POST required for /v1/completions", cors);
            return;
        }
        handle_completions(fd, req, cors, /*is_chat=*/false);
        return;
    }
    if (req.path == "/v1/responses") {
        if (req.method != "POST") {
            send_error(fd, 405, "Method Not Allowed", "invalid_request_error", "POST required for /v1/responses", cors);
            return;
        }
        handle_responses(fd, req, cors);
        return;
    }
    if (req.path == "/tokenize" && req.method == "POST") { handle_tokenize(fd, req, cors); return; }
    if (req.path == "/detokenize" && req.method == "POST") { handle_detokenize(fd, req, cors); return; }
    if (req.path == "/apply-template" && req.method == "POST") { handle_apply_template(fd, req, cors); return; }
    if (req.path == "/v1/answer_now" && req.method == "POST") { handle_answer_now(fd, req, cors); return; }

    // Runtime control routes
    if (req.path == "/v1/cache/clear" && req.method == "POST") { handle_cache_clear(fd, req, cors); return; }
    if (req.path == "/v1/vram" && req.method == "POST") { handle_vram(fd, req, cors); return; }
    if (req.path == "/v1/trace" && req.method == "POST") { handle_trace(fd, req, cors); return; }
    if ((req.path == "/sleep" || req.path == "/wake") && req.method == "POST") {
        handle_sleep_wake(fd, req, cors, req.path == "/wake");
        return;
    }
    if ((req.path == "/load" || req.path == "/unload" || req.path == "/v1/load" || req.path == "/v1/unload") &&
        req.method == "POST") {
        handle_load_unload(fd, req, cors, req.path == "/load" || req.path == "/v1/load");
        return;
    }
    if (req.path == "/api/pricing" && req.method == "POST") { handle_pricing(fd, req, cors); return; }
    if (req.path == "/api/totals-reset" && req.method == "POST") { handle_totals_reset(fd, req, cors); return; }
    if (req.path == "/api/monitor/clear" && req.method == "POST") { handle_monitor_clear(fd, req, cors); return; }

    if (is_post_only_path(req.path) && req.method != "POST") {
        send_error(fd, 405, "Method Not Allowed", "invalid_request_error", "POST required", cors);
        return;
    }
    if (is_unimplemented_openai_family(req.path)) {
        send_error(fd, 501, "Not Implemented", "not_implemented_error",
                   "endpoint " + req.path + " is not implemented by this server", cors);
        return;
    }
    send_error(fd, 404, "Not Found", "not_found_error", "unknown route: " + req.path, cors);
}


}  // namespace moengine::program::serve_cpp
