// src/program/server/security.hpp - HTTP auth, Host/Origin validation, and exposure guards.
#pragma once

#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace moengine::program::serve_cpp {

struct SecurityPolicy {
    std::string bind_host = "127.0.0.1";
    std::string api_key;
    bool any_host = false;
    std::set<std::string> host_names;
    std::vector<std::string> cors_origins;
};

/// True when the server listens beyond loopback without an API key (fail-closed refusal).
bool exposed_without_key(std::string_view bind_host, std::string_view api_key);

/// Constant-time comparison of client-supplied key against configured API key.
bool key_matches(std::string_view given, std::string_view key);

/// Extracts Bearer token from `Authorization` header or raw key from `x-api-key`, matching `key`.
bool auth_matches(std::string_view auth_header, std::string_view x_api_key, std::string_view key);

/// Reads the first line of `path` as an API key; false with `err` if unreadable or blank.
bool api_key_from_file(const std::string& path, std::string& out_key, std::string& err);

/// Lowercase host name stripped of `:port` and IPv6 brackets (`[::1]:8080` -> `::1`); empty if malformed.
std::string host_name(std::string_view value);

/// True if `name` is an IPv4 or IPv6 address literal.
bool is_ip(std::string_view name);

/// Builds the full SecurityPolicy from bind host, API key, --allowed-host list, and --cors-origin list.
bool build_security_policy(const std::string& bind_host, const std::string& api_key,
                           const std::vector<std::string>& allowed_hosts,
                           const std::vector<std::string>& cors_origins,
                           SecurityPolicy& out, std::string& err);

/// DNS-rebinding Host header check.
bool host_allowed(std::string_view host, const SecurityPolicy& policy);

/// Browser Origin check for unauthenticated cross-origin POST protection.
bool origin_allowed(std::string_view origin, std::string_view host, const SecurityPolicy& policy);

}  // namespace moengine::program::serve_cpp
