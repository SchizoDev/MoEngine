// include/moengine/platform/net.hpp - minimal TCP socket primitives for the C++ HTTP server and tests.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace moengine::platform {

struct TcpListener {
    int fd = -1;
    uint16_t port = 0;
};

struct TcpConn {
    int fd = -1;
    std::string peer_ip;
};

struct WakePipe {
    int rfd = -1;
    int wfd = -1;
};

struct FdWatch {
    int fd = -1;
    bool disconnected = false;
};

/// Creates a non-blocking close-on-exec wakeup pipe for event-driven poll loops.
bool wake_pipe_create(WakePipe& out, std::string& err);

/// Signals a wakeup pipe (non-blocking 1-byte write).
void wake_pipe_signal(const WakePipe& wp);

/// Drains any pending wakeup bytes from the pipe.
void wake_pipe_drain(const WakePipe& wp);

/// Closes both ends of a wakeup pipe.
void wake_pipe_close(WakePipe& wp);

/// Event-driven poll over client sockets + an optional wakeup_fd. Sets `disconnected = true` on any socket whose
/// peer closed/reset/errored. Returns the number of disconnected sockets (>= 0), or -1 on fatal poll error.
int tcp_poll_disconnects(std::vector<FdWatch>& watches, int wakeup_fd, int timeout_ms);

/// Binds and listens on `host:port` (IPv4 or IPv6, `port == 0` picks an ephemeral port).
bool tcp_listen(const std::string& host, uint16_t port, int backlog, TcpListener& out, std::string& err);

/// Waits up to `timeout_ms` for a connection on `listener`. Returns 1 if accepted (`out` populated), 0 on timeout, -1 on error.
int tcp_accept(const TcpListener& listener, int timeout_ms, TcpConn& out, std::string& err);

/// Connects to `host:port` (used by unit tests).
bool tcp_connect(const std::string& host, uint16_t port, TcpConn& out, std::string& err);

/// Reads up to `n` bytes with a per-read timeout (`timeout_ms < 0` blocks). Returns >0 bytes read, 0 on EOF, -2 on timeout, -1 on error.
int64_t tcp_read(int fd, void* dst, size_t n, int timeout_ms);

/// Writes all `n` bytes with a per-write timeout. False on error, disconnect, or timeout.
bool tcp_write_all(int fd, const void* data, size_t n, int timeout_ms = 30000);

/// Non-blocking check whether the peer has closed/reset the connection (MSG_PEEK == 0 or POLLHUP/POLLERR).
bool tcp_peer_disconnected(int fd);

/// Half-closes a socket descriptor (`SHUT_RDWR`) to wake blocked readers/writers without closing the fd.
void tcp_shutdown(int fd);

/// Closes a socket descriptor (no-op if `< 0`).
void tcp_close(int& fd);

/// Hostname of this machine (lowercase), or empty on failure.
std::string host_machine_name();

/// True when `s` is a syntactically valid IPv6 literal (validated via `inet_pton`).
bool is_valid_ipv6_literal(std::string_view s);

}  // namespace moengine::platform
