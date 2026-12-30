// src/program/server/http_server.hpp - native C++ OpenAI HTTP/SSE server over EngineClient.
#pragma once

#include "engine_client.hpp"
#include "router.hpp"
#include "security.hpp"

#include "moengine/platform/net.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace moengine::program::serve_cpp {

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    size_t max_body_bytes = 32ull << 20;
    int read_timeout_ms = 60000;
    std::string web_dir;
    std::string image_dir;
    bool dashboard_insecure = false;
    int telemetry_interval_ms = 1000;
    SecurityPolicy security;
};

struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string version;
    std::map<std::string, std::string> headers;  // lowercase keys
    std::string body;
    std::string peer_ip;

    std::string header(const std::string& lower_name) const {
        auto it = headers.find(lower_name);
        return it == headers.end() ? std::string{} : it->second;
    }
};

/// Pure C++ HTTP/1.x + SSE server exposing multi-model OpenAI/Responses/llama.cpp/control routes over ModelRouter.
class HttpServer {
public:
    HttpServer(EngineClient& engine, HttpServerConfig cfg);
    HttpServer(ModelRouter& router, HttpServerConfig cfg);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    /// Binds the listening socket and starts the accept loop thread.
    bool start(std::string& err);

    /// Stops accepting new connections and waits for active handlers to drain.
    void stop();

    uint16_t bound_port() const { return listener_.port; }
    bool running() const { return running_.load(); }

    /// Appends a line to the dashboard log ring buffer (waking `/api/logs/stream` SSE subscribers).
    void push_log(const std::string& line, const std::string& src = "srv", const std::string& lvl = "info");

    /// Exposed for unit testing HTTP framing (Content-Length + chunked + limits).
    static int parse_http_request(int fd, size_t max_body_bytes, int timeout_ms,
                                  HttpRequest& out, std::string& err_msg);

private:
    void accept_loop();
    void disconnect_loop();
    void telemetry_loop();
    void sample_telemetry_once();
    void watch_disconnect(int fd, std::function<void()> on_disconnect);
    void unwatch_disconnect(int fd);
    void handle_connection(moengine::platform::TcpConn conn);
    void reap_finished_handlers();
    bool dashboard_inspection_allowed(const HttpRequest& req) const;

    void send_json(int fd, int status, const std::string& reason, const std::string& json_body,
                   const std::string& cors_origin = {}, const std::string& extra_headers = {},
                   bool head_only = false);
    void send_text(int fd, int status, const std::string& reason, const std::string& content_type,
                   const std::string& body, const std::string& cors_origin = {});
    void send_error(int fd, int status, const std::string& reason, const std::string& type,
                    const std::string& message, const std::string& cors_origin = {},
                    const std::string& extra_headers = {});
    bool send_sse_headers(int fd, const std::string& cors_origin);
    bool send_sse_data(int fd, const std::string& payload);
    bool send_sse_event(int fd, const std::string& event_name, const std::string& payload);

    void handle_health(int fd, const HttpRequest& req, const std::string& cors);
    void handle_models(int fd, const HttpRequest& req, const std::string& cors);
    void handle_one_model(int fd, const HttpRequest& req, const std::string& cors, const std::string& model_id);
    void handle_props(int fd, const HttpRequest& req, const std::string& cors);
    void handle_slots(int fd, const HttpRequest& req, const std::string& cors);
    void handle_status(int fd, const HttpRequest& req, const std::string& cors);
    void handle_metrics(int fd, const HttpRequest& req, const std::string& cors);
    void handle_tokenize(int fd, const HttpRequest& req, const std::string& cors);
    void handle_detokenize(int fd, const HttpRequest& req, const std::string& cors);
    void handle_apply_template(int fd, const HttpRequest& req, const std::string& cors);
    void handle_responses(int fd, const HttpRequest& req, const std::string& cors);
    void handle_answer_now(int fd, const HttpRequest& req, const std::string& cors);
    void handle_cache_clear(int fd, const HttpRequest& req, const std::string& cors);
    void handle_vram(int fd, const HttpRequest& req, const std::string& cors);
    void handle_trace(int fd, const HttpRequest& req, const std::string& cors);
    void handle_sleep_wake(int fd, const HttpRequest& req, const std::string& cors, bool wake);
    void handle_load_unload(int fd, const HttpRequest& req, const std::string& cors, bool load);
    void handle_pricing(int fd, const HttpRequest& req, const std::string& cors);
    void handle_totals_reset(int fd, const HttpRequest& req, const std::string& cors);
    void handle_monitor_get(int fd, const HttpRequest& req, const std::string& cors);
    void handle_monitor_clear(int fd, const HttpRequest& req, const std::string& cors);
    void handle_static_asset(int fd, const HttpRequest& req, const std::string& cors, const std::string& rel_path);
    void handle_logs_get(int fd, const HttpRequest& req, const std::string& cors);
    void handle_logs_stream(int fd, const HttpRequest& req, const std::string& cors);
    void handle_state_stream(int fd, const HttpRequest& req, const std::string& cors);
    void handle_slots_tail(int fd, const HttpRequest& req, const std::string& cors);
    void handle_completions(int fd, const HttpRequest& req, const std::string& cors, bool is_chat);
    struct MonitorToolCall {
        std::string id;
        std::string name;
        std::string arguments;
    };
    struct MonitorDetail {
        std::string model;
        std::string input;
        std::string reasoning;
        std::string output;
        std::vector<MonitorToolCall> tool_calls;
        std::vector<std::string> tools;
        int http_status = 200;
    };
    void record_monitor(const std::string& id, const std::string& path, int64_t prompt_toks,
                        int64_t comp_toks, const std::string& finish_reason,
                        int64_t cached_toks = 0, double prompt_ms = 0.0, double decode_ms = 0.0,
                        const MonitorDetail* detail = nullptr);
    void append_slot_tail(const std::string& req_id, const std::string& piece);
    moengine::Json build_status_json();
    moengine::Json safetensors_summary_json(const std::string& model_path);

    struct GpuSnapshot {
        int index = 0;
        std::string name;
        std::string bus_id;
        int64_t mem_used = 0;
        int64_t mem_total = 0;
        double util = 0.0;
        double temp = 0.0;
        double power = 0.0;
        double power_limit = 0.0;
    };
    std::vector<GpuSnapshot> poll_gpu_snapshots();

    struct BestRecord {
        double tok_s = 0.0;
        std::string id;
        int64_t time = 0;
        int64_t output_tokens = 0;
    };
    struct ModelTotals {
        int64_t requests = 0;
        int64_t prompt = 0;
        int64_t reused = 0;
        int64_t written = 0;
        double prompt_ms = 0.0;
        double decode_ms = 0.0;
        double peak_dec = 0.0;
        double peak_pre = 0.0;
    };
    struct PricingConfig {
        double in_per_m = 0.0;
        double out_per_m = 0.0;
        double cache_write_per_m = 0.0;
        double cache_hit_per_m = 0.0;
    };
    struct MonitorRecord {
        std::string id;
        std::string path;
        std::string model;
        int64_t created = 0;
        int64_t prompt_tokens = 0;
        int64_t cached_tokens = 0;
        int64_t completion_tokens = 0;
        double prompt_ms = 0.0;
        double decode_ms = 0.0;
        std::string finish_reason;
        int http_status = 200;
        std::string input;
        std::string reasoning;
        std::string output;
        std::vector<MonitorToolCall> tool_calls;
        std::vector<std::string> tools;
    };
    struct LogEntry {
        uint64_t id = 0;
        double ts = 0.0;
        std::string src = "srv";
        std::string lvl = "info";
        std::string line;
    };

    std::unique_ptr<ModelRouter> owned_router_;
    ModelRouter* router_ = nullptr;
    EngineClient& active_engine_ref() const;
    HttpServerConfig cfg_;
    moengine::platform::TcpListener listener_;
    moengine::platform::WakePipe watch_wake_;
    std::mutex watch_mu_;
    std::condition_variable watch_cv_;
    std::unordered_map<int, std::function<void()>> disconnect_cbs_;
    std::unordered_set<int> firing_disconnect_fds_;
    std::mutex conns_mu_;
    std::unordered_set<int> active_fds_;
    std::unordered_map<uint64_t, std::thread> active_threads_;
    std::vector<std::thread> finished_threads_;
    uint64_t next_handler_id_ = 1;
    std::mutex stats_mu_;
    int64_t started_at_ = 0;
    std::string instance_id_;
    PricingConfig pricing_;
    std::vector<MonitorRecord> monitor_ring_;
    std::map<std::string, std::string> slot_tails_;
    std::map<std::string, ModelTotals> model_totals_;
    std::vector<double> hist_decode_;
    std::vector<double> hist_prefill_;
    std::mutex telemetry_mu_;
    std::condition_variable telemetry_cv_;
    std::thread telemetry_thread_;
    int64_t vram_reserve_mib_ = -1;
    double total_prompt_ms_ = 0.0;
    double total_decode_ms_ = 0.0;
    BestRecord best_decode_;
    BestRecord best_prefill_;
    std::string last_active_model_id_;
    std::mutex sf_mu_;
    std::map<std::string, moengine::Json> safetensors_cache_;
    std::mutex gpu_mu_;
    std::chrono::steady_clock::time_point gpu_last_poll_{};
    bool gpu_poll_attempted_ = false;
    bool gpu_unavailable_ = false;
    std::vector<GpuSnapshot> gpu_cache_;
    std::mutex log_mu_;
    std::condition_variable log_cv_;
    std::vector<LogEntry> log_ring_;
    uint64_t next_log_id_ = 1;
    std::atomic<int64_t> total_requests_{0};
    std::atomic<int64_t> total_prompt_tokens_{0};
    std::atomic<int64_t> total_cached_tokens_{0};
    std::atomic<int64_t> total_completion_tokens_{0};
    std::atomic<bool> running_{false};
    std::atomic<int> active_handlers_{0};
    std::atomic<uint64_t> next_req_id_{1};
    std::atomic<uint64_t> answer_now_epoch_{0};
    std::thread accept_thread_;
    std::thread disconnect_thread_;
};

}  // namespace moengine::program::serve_cpp
