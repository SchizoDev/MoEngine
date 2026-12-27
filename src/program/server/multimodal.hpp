// src/program/server/multimodal.hpp - Base64/data-URI, SSRF-safe remote image, WebP & inline document decoder (Stage 7).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace moengine::program::serve_cpp {

struct DecodedAttachment {
    bool is_image = false;
    bool is_document = false;
    std::string mime;
    std::string bytes;
    uint64_t content_hash = 0;
    std::string text_extracted;
    int width = 0;
    int height = 0;
};

/// Fast 64-bit FNV-1a content hash for `image_hash_dedup: "v1"`.
uint64_t fnv1a_hash64(std::string_view bytes);

/// Decodes standard RFC 4648 base64 (ignoring ASCII whitespace).
bool decode_base64(std::string_view b64, std::string& out, std::string& err);

/// Returns true iff `ip_literal` (IPv4 or IPv6) is a public unicast address (rejects loopback, RFC1918, link-local,
/// CGNAT, ULA, multicast, unspecified, and IPv4-mapped private IPv6).
bool is_public_ip_literal(const std::string& ip_literal);

/// Parses a `data:<mime>[;base64],<payload>` URI supporting PNG, JPEG, WebP, GIF images and inline text/JSON/Markdown
/// documents (WebP validated/decoded via libwebp when built with `MOENGINE_HAS_WEBP`).
bool parse_data_uri(std::string_view uri, DecodedAttachment& out, std::string& err);

/// Safely loads a local image or `file://` URI confined strictly inside `allowed_dir` (rejects path traversal).
bool load_confined_image_file(const std::string& path_or_uri, const std::string& allowed_dir,
                              DecodedAttachment& out, std::string& err);

/// SSRF-safe HTTP/HTTPS remote image fetcher: resolves DNS first, rejects all private/loopback/link-local CIDRs,
/// pins the resolved IP via `CURLOPT_RESOLVE` (no DNS-rebinding TOCTOU), disables redirects, caps size at 32 MiB.
bool fetch_remote_image(const std::string& url, DecodedAttachment& out, std::string& err);

}  // namespace moengine::program::serve_cpp
