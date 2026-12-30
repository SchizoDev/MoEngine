// src/platform/net.cpp - Linux POSIX TCP socket primitives.
#include "moengine/platform/net.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>

namespace moengine::platform {

namespace {

std::string format_peer(const sockaddr_storage& ss) {
    char buf[INET6_ADDRSTRLEN] = {};
    if (ss.ss_family == AF_INET) {
        const auto* a = reinterpret_cast<const sockaddr_in*>(&ss);
        if (inet_ntop(AF_INET, &a->sin_addr, buf, sizeof(buf))) return buf;
    } else if (ss.ss_family == AF_INET6) {
        const auto* a = reinterpret_cast<const sockaddr_in6*>(&ss);
        if (inet_ntop(AF_INET6, &a->sin6_addr, buf, sizeof(buf))) return buf;
    }
    return {};
}

void set_nodelay(int fd) {
    int one = 1;
    (void) setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

}  // namespace

bool tcp_listen(const std::string& host, uint16_t port, int backlog, TcpListener& out, std::string& err) {
    out = {};
    addrinfo hints{};
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    hints.ai_family = AF_UNSPEC;

    const std::string port_s = std::to_string(port);
    const char* node = host.empty() ? "127.0.0.1" : host.c_str();
    addrinfo* res = nullptr;
    const int gai = getaddrinfo(node, port_s.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        err = std::string("getaddrinfo(") + node + ":" + port_s + "): " + gai_strerror(gai);
        return false;
    }

    int fd = -1;
    int last_err = 0;
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype | SOCK_CLOEXEC, p->ai_protocol);
        if (fd < 0) {
            last_err = errno;
            continue;
        }
        int one = 1;
        (void) setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (p->ai_family == AF_INET6 && host == "::") {
            int zero = 0;
            (void) setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &zero, sizeof(zero));
        }
        if (bind(fd, p->ai_addr, p->ai_addrlen) == 0 && listen(fd, std::max(1, backlog)) == 0) {
            sockaddr_storage bound{};
            socklen_t blen = sizeof(bound);
            if (getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
                if (bound.ss_family == AF_INET) {
                    out.port = ntohs(reinterpret_cast<const sockaddr_in*>(&bound)->sin_port);
                } else if (bound.ss_family == AF_INET6) {
                    out.port = ntohs(reinterpret_cast<const sockaddr_in6*>(&bound)->sin6_port);
                }
            }
            out.fd = fd;
            freeaddrinfo(res);
            return true;
        }
        last_err = errno;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    err = std::string("listen(") + node + ":" + port_s + "): " + std::strerror(last_err);
    return false;
}

int tcp_accept(const TcpListener& listener, int timeout_ms, TcpConn& out, std::string& err) {
    out = {};
    if (listener.fd < 0) {
        err = "listener closed";
        return -1;
    }
    pollfd pfd{listener.fd, POLLIN, 0};
    int pr = 0;
    do {
        pr = poll(&pfd, 1, timeout_ms);
    } while (pr < 0 && errno == EINTR);
    if (pr == 0) return 0;
    if (pr < 0) {
        err = std::strerror(errno);
        return -1;
    }
    if (pfd.revents & (POLLERR | POLLNVAL)) {
        err = "listener socket error";
        return -1;
    }
    sockaddr_storage ss{};
    socklen_t slen = sizeof(ss);
    int cfd = -1;
    do {
        cfd = accept4(listener.fd, reinterpret_cast<sockaddr*>(&ss), &slen, SOCK_CLOEXEC);
    } while (cfd < 0 && errno == EINTR);
    if (cfd < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
        err = std::strerror(errno);
        return -1;
    }
    set_nodelay(cfd);
    out.fd = cfd;
    out.peer_ip = format_peer(ss);
    return 1;
}

bool tcp_connect(const std::string& host, uint16_t port, TcpConn& out, std::string& err) {
    out = {};
    addrinfo hints{};
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family = AF_UNSPEC;
    const std::string port_s = std::to_string(port);
    addrinfo* res = nullptr;
    const int gai = getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        err = std::string("getaddrinfo: ") + gai_strerror(gai);
        return false;
    }
    int last_err = 0;
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        const int fd = socket(p->ai_family, p->ai_socktype | SOCK_CLOEXEC, p->ai_protocol);
        if (fd < 0) {
            last_err = errno;
            continue;
        }
        int rc = 0;
        do {
            rc = connect(fd, p->ai_addr, p->ai_addrlen);
        } while (rc < 0 && errno == EINTR);
        if (rc == 0) {
            set_nodelay(fd);
            out.fd = fd;
            out.peer_ip = host;
            freeaddrinfo(res);
            return true;
        }
        last_err = errno;
        close(fd);
    }
    freeaddrinfo(res);
    err = std::strerror(last_err);
    return false;
}

int64_t tcp_read(int fd, void* dst, size_t n, int timeout_ms) {
    if (fd < 0) return -1;
    if (n == 0) return 0;
    if (timeout_ms >= 0) {
        pollfd pfd{fd, POLLIN, 0};
        int pr = 0;
        do {
            pr = poll(&pfd, 1, timeout_ms);
        } while (pr < 0 && errno == EINTR);
        if (pr == 0) return -2;
        if (pr < 0) return -1;
    }
    ssize_t r = 0;
    do {
        r = recv(fd, dst, n, 0);
    } while (r < 0 && errno == EINTR);
    return static_cast<int64_t>(r);
}

bool tcp_write_all(int fd, const void* data, size_t n, int timeout_ms) {
    if (fd < 0) return false;
    const auto* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < n) {
        if (timeout_ms >= 0) {
            pollfd pfd{fd, POLLOUT, 0};
            int pr = 0;
            do {
                pr = poll(&pfd, 1, timeout_ms);
            } while (pr < 0 && errno == EINTR);
            if (pr <= 0) return false;
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        }
        ssize_t w = 0;
        do {
            w = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        } while (w < 0 && errno == EINTR);
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

bool tcp_peer_disconnected(int fd) {
    if (fd < 0) return true;
    pollfd pfd{fd, POLLIN | POLLRDHUP, 0};
    int pr = 0;
    do {
        pr = poll(&pfd, 1, 0);
    } while (pr < 0 && errno == EINTR);
    if (pr <= 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char b = 0;
        const ssize_t r = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (r == 0) return true;
        if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

bool wake_pipe_create(WakePipe& out, std::string& err) {
    out = {};
    int fds[2] = {-1, -1};
    if (pipe2(fds, O_NONBLOCK | O_CLOEXEC) != 0) {
        err = std::string("pipe2: ") + std::strerror(errno);
        return false;
    }
    out.rfd = fds[0];
    out.wfd = fds[1];
    return true;
}

void wake_pipe_signal(const WakePipe& wp) {
    if (wp.wfd < 0) return;
    const char b = 1;
    ssize_t r = 0;
    do {
        r = write(wp.wfd, &b, 1);
    } while (r < 0 && errno == EINTR);
    (void) r;
}

void wake_pipe_drain(const WakePipe& wp) {
    if (wp.rfd < 0) return;
    char buf[64];
    for (;;) {
        const ssize_t r = read(wp.rfd, buf, sizeof(buf));
        if (r > 0) continue;
        if (r < 0 && errno == EINTR) continue;
        break;
    }
}

void wake_pipe_close(WakePipe& wp) {
    if (wp.rfd >= 0) {
        close(wp.rfd);
        wp.rfd = -1;
    }
    if (wp.wfd >= 0) {
        close(wp.wfd);
        wp.wfd = -1;
    }
}

int tcp_poll_disconnects(std::vector<FdWatch>& watches, int wakeup_fd, int timeout_ms) {
    std::vector<pollfd> pfds;
    pfds.reserve(watches.size() + (wakeup_fd >= 0 ? 1u : 0u));
    const size_t base = (wakeup_fd >= 0) ? 1u : 0u;
    if (wakeup_fd >= 0) {
        pfds.push_back(pollfd{wakeup_fd, POLLIN, 0});
    }
    for (auto& w : watches) {
        w.disconnected = false;
        pfds.push_back(pollfd{w.fd, POLLIN | POLLRDHUP, 0});
    }
    if (pfds.empty()) return 0;

    int pr = 0;
    do {
        pr = poll(pfds.data(), static_cast<nfds_t>(pfds.size()), timeout_ms);
    } while (pr < 0 && errno == EINTR);
    if (pr < 0) return -1;
    if (pr == 0) return 0;

    int dead = 0;
    for (size_t i = 0; i < watches.size(); ++i) {
        const short rev = pfds[base + i].revents;
        if (rev == 0) continue;
        if (rev & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)) {
            watches[i].disconnected = true;
            ++dead;
            continue;
        }
        if (rev & POLLIN) {
            char b = 0;
            const ssize_t r = recv(watches[i].fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
            if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                watches[i].disconnected = true;
                ++dead;
            }
        }
    }
    return dead;
}

void tcp_shutdown(int fd) {
    if (fd >= 0) {
        (void) shutdown(fd, SHUT_RDWR);
    }
}

void tcp_close(int& fd) {
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
}

std::string host_machine_name() {
    char buf[256] = {};
    if (gethostname(buf, sizeof(buf) - 1) != 0) return {};
    std::string s(buf);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool is_valid_ipv6_literal(std::string_view s) {
    if (s.empty() || s.size() > 64) return false;
    std::string tmp(s);
    unsigned char buf[16];
    return ::inet_pton(AF_INET6, tmp.c_str(), buf) == 1;
}

}  // namespace moengine::platform
