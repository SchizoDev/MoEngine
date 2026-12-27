// src/program/server/security.cpp - HTTP auth, Host/Origin validation, and exposure guards.
#include "security.hpp"

#include "moengine/platform/net.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>

namespace moengine::program::serve_cpp {

namespace {

std::string trim_copy(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return std::string(s.substr(a, b - a));
}

std::string lower_copy(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool has_ctl_chars(std::string_view s) {
    for (unsigned char c : s) {
        if (c < 0x20 || c == 0x7f) return true;
    }
    return false;
}

bool is_loopback_name(std::string_view h) {
    return h == "localhost" || h == "127.0.0.1" || h == "::1";
}

bool is_ipv4(std::string_view s) {
    int parts = 0;
    size_t i = 0;
    while (i < s.size()) {
        if (parts >= 4) return false;
        size_t start = i;
        int val = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            val = val * 10 + (s[i] - '0');
            if (val > 255) return false;
            ++i;
        }
        if (i == start || (i - start > 1 && s[start] == '0')) return false;
        ++parts;
        if (i < s.size()) {
            if (s[i] != '.') return false;
            ++i;
            if (i == s.size()) return false;
        }
    }
    return parts == 4;
}

bool is_ipv6(std::string_view s) {
    if (s.find(':') == std::string_view::npos) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F') || c == ':' || c == '.';
        if (!ok) return false;
    }
    return true;
}

bool name_in(std::string_view name, const std::set<std::string>& names) {
    if (names.count(std::string(name)) > 0) return true;
    for (const std::string& n : names) {
        if (!n.empty() && n[0] == '.') {
            if (name == std::string_view(n).substr(1)) return true;
            if (name.size() > n.size() && name.substr(name.size() - n.size()) == n) return true;
        }
    }
    return false;
}

}  // namespace

bool exposed_without_key(std::string_view bind_host, std::string_view api_key) {
    return !is_loopback_name(host_name(bind_host)) && api_key.empty();
}

bool key_matches(std::string_view given, std::string_view key) {
    if (key.empty() || given.size() != key.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < key.size(); ++i) {
        diff |= static_cast<unsigned char>(given[i]) ^ static_cast<unsigned char>(key[i]);
    }
    return diff == 0;
}

bool auth_matches(std::string_view auth_header, std::string_view x_api_key, std::string_view key) {
    if (key.empty()) return true;
    const std::string ah = trim_copy(auth_header);
    if (ah.size() > 7) {
        const std::string pfx = lower_copy(std::string_view(ah).substr(0, 7));
        if (pfx == "bearer " && key_matches(trim_copy(std::string_view(ah).substr(7)), key)) {
            return true;
        }
    }
    if (!x_api_key.empty() && key_matches(trim_copy(x_api_key), key)) return true;
    return false;
}

bool api_key_from_file(const std::string& path, std::string& out_key, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "--api-key-file " + path + ": cannot open file";
        return false;
    }
    std::string line;
    std::getline(in, line);
    out_key = trim_copy(line);
    if (out_key.empty()) {
        err = "--api-key-file " + path + ": no key in its first line";
        return false;
    }
    return true;
}

std::string host_name(std::string_view value) {
    std::string v = lower_copy(trim_copy(value));
    if (v.empty()) return {};
    if (v[0] == '[') {
        const size_t rb = v.find(']');
        if (rb == std::string::npos) return {};
        const std::string name = v.substr(1, rb - 1);
        const std::string rest = v.substr(rb + 1);
        if (!rest.empty()) {
            if (rest[0] != ':' || rest.size() == 1) return {};
            for (size_t k = 1; k < rest.size(); ++k) {
                if (rest[k] < '0' || rest[k] > '9') return {};
            }
        }
        return name;
    }
    const size_t first_c = v.find(':');
    const size_t last_c = v.rfind(':');
    if (first_c != std::string::npos && first_c == last_c) {
        const std::string port = v.substr(first_c + 1);
        if (port.empty()) return {};
        for (char c : port) {
            if (c < '0' || c > '9') return {};
        }
        v = v.substr(0, first_c);
    } else if (first_c != std::string::npos) {
        return v;  // bare IPv6
    }
    while (!v.empty() && v.back() == '.') v.pop_back();
    if (v.empty()) return {};
    for (char c : v) {
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '.' || c == '_';
        if (!ok) return {};
    }
    return v;
}

bool is_ip(std::string_view name) {
    return is_ipv4(name) || is_ipv6(name);
}

bool build_security_policy(const std::string& bind_host, const std::string& api_key,
                           const std::vector<std::string>& allowed_hosts,
                           const std::vector<std::string>& cors_origins,
                           SecurityPolicy& out, std::string& err) {
    out = {};
    out.bind_host = bind_host.empty() ? "127.0.0.1" : bind_host;
    out.api_key = trim_copy(api_key);
    if (!api_key.empty() && out.api_key.empty()) {
        err = "an API key was given but it is empty";
        return false;
    }
    out.host_names.insert("localhost");
    out.host_names.insert("127.0.0.1");
    out.host_names.insert("::1");
    const std::string bind = host_name(out.bind_host);
    if (!bind.empty() && bind != "0.0.0.0" && bind != "::") {
        out.host_names.insert(bind);
    }
    if (!is_loopback_name(bind)) {
        const std::string pc = moengine::platform::host_machine_name();
        if (!pc.empty()) {
            out.host_names.insert(pc);
            out.host_names.insert(pc + ".local");
        }
        out.host_names.insert("host.docker.internal");
    }
    for (const std::string& raw : allowed_hosts) {
        std::string x = lower_copy(trim_copy(raw));
        if (x == "*") {
            out.any_host = true;
            continue;
        }
        const size_t sep = x.find("://");
        if (sep != std::string::npos) x = x.substr(sep + 3);
        const size_t slash = x.find('/');
        if (slash != std::string::npos) x = x.substr(0, slash);
        const bool dot = !x.empty() && x[0] == '.';
        const std::string hn = host_name(dot ? x.substr(1) : x);
        if (hn.empty()) {
            err = "allowed_hosts: invalid host name '" + raw + "'";
            return false;
        }
        out.host_names.insert(dot ? ("." + hn) : hn);
    }
    for (const std::string& o : cors_origins) {
        std::string c = trim_copy(o);
        while (!c.empty() && c.back() == '/') c.pop_back();
        if (!c.empty()) out.cors_origins.push_back(c);
    }
    return true;
}

bool host_allowed(std::string_view host, const SecurityPolicy& policy) {
    if (has_ctl_chars(host)) return false;
    const std::string trimmed = trim_copy(host);
    if (trimmed.empty()) return false;
    if (policy.any_host) return true;
    const std::string name = host_name(trimmed);
    if (name.empty()) return false;
    if (is_ip(name) || name == "localhost") return true;
    const std::string_view suffix = ".localhost";
    if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        return true;
    }
    return name_in(name, policy.host_names);
}

bool origin_allowed(std::string_view origin, std::string_view host, const SecurityPolicy& policy) {
    if (has_ctl_chars(origin)) return false;
    std::string o = trim_copy(origin);
    while (!o.empty() && o.back() == '/') o.pop_back();
    if (o.empty()) return false;
    const std::string o_low = lower_copy(o);
    const size_t sep = o_low.find("://");
    if (sep == std::string::npos || sep == 0) return false;
    const std::string scheme = o_low.substr(0, sep);
    const std::string rest = o_low.substr(sep + 3);
    if (scheme != "http" && scheme != "https") return false;
    if (rest.empty() || rest.find_first_of("/?#@ \t") != std::string::npos) return false;
    const std::string name = host_name(rest);
    if (name.empty()) return false;
    for (const std::string& allowed : policy.cors_origins) {
        if (allowed == "*" || lower_copy(allowed) == o_low) return true;
    }
    const std::string h_low = lower_copy(trim_copy(host));
    if (!h_low.empty() && rest == h_low) return true;
    const std::string_view suffix = ".localhost";
    if (is_loopback_name(name) ||
        (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)) {
        return true;
    }
    return name_in(name, policy.host_names);
}

}  // namespace moengine::program::serve_cpp
