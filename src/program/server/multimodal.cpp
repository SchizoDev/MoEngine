// src/program/server/multimodal.cpp - Base64/data-URI, SSRF-safe remote image, WebP & inline document decoder.
#include "multimodal.hpp"

#ifdef MOENGINE_HAS_CURL
#include <curl/curl.h>
#endif
#ifdef MOENGINE_HAS_WEBP
#include <webp/decode.h>
#endif

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace moengine::program::serve_cpp {

namespace {

constexpr size_t kMaxRemoteImageBytes = 32 * 1024 * 1024;
constexpr int kMaxImageDim = 8192;
constexpr uint64_t kMaxImagePixels = 33554432ull;  // 32M pixels

std::string to_lower_copy(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool is_supported_image_mime(const std::string& mime) {
    return mime == "image/png" || mime == "image/jpeg" || mime == "image/jpg" ||
           mime == "image/webp" || mime == "image/gif";
}

bool is_supported_text_mime(const std::string& mime) {
    return mime.rfind("text/", 0) == 0 || mime == "application/json" || mime == "application/xml" ||
           mime == "application/x-yaml" || mime == "application/javascript";
}

std::string mime_from_ext(const std::string& ext_raw) {
    const std::string ext = to_lower_copy(ext_raw);
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".webp") return "image/webp";
    if (ext == ".gif") return "image/gif";
    return {};
}

std::string sniff_image_mime(std::string_view b) {
    if (b.size() >= 8 && std::memcmp(b.data(), "\x89PNG\r\n\x1a\n", 8) == 0) return "image/png";
    if (b.size() >= 3 && static_cast<unsigned char>(b[0]) == 0xFF &&
        static_cast<unsigned char>(b[1]) == 0xD8 && static_cast<unsigned char>(b[2]) == 0xFF) return "image/jpeg";
    if (b.size() >= 12 && b.substr(0, 4) == "RIFF" && b.substr(8, 4) == "WEBP") return "image/webp";
    if (b.size() >= 6 && (b.substr(0, 6) == "GIF87a" || b.substr(0, 6) == "GIF89a")) return "image/gif";
    return {};
}

bool extract_png_dims(const uint8_t* d, size_t n, int& w, int& h) {
    if (n < 24 || std::memcmp(d, "\x89PNG\r\n\x1a\n", 8) != 0 || std::memcmp(d + 12, "IHDR", 4) != 0) return false;
    const uint32_t wu = (uint32_t(d[16]) << 24) | (uint32_t(d[17]) << 16) | (uint32_t(d[18]) << 8) | uint32_t(d[19]);
    const uint32_t hu = (uint32_t(d[20]) << 24) | (uint32_t(d[21]) << 16) | (uint32_t(d[22]) << 8) | uint32_t(d[23]);
    if (wu == 0 || hu == 0 || wu > static_cast<uint32_t>(INT32_MAX) || hu > static_cast<uint32_t>(INT32_MAX)) return false;
    w = static_cast<int>(wu);
    h = static_cast<int>(hu);
    return true;
}

bool extract_gif_dims(const uint8_t* d, size_t n, int& w, int& h) {
    if (n < 10 || (std::memcmp(d, "GIF87a", 6) != 0 && std::memcmp(d, "GIF89a", 6) != 0)) return false;
    w = static_cast<int>(uint16_t(d[6]) | (uint16_t(d[7]) << 8));
    h = static_cast<int>(uint16_t(d[8]) | (uint16_t(d[9]) << 8));
    return w > 0 && h > 0;
}

bool extract_jpeg_dims(const uint8_t* d, size_t n, int& w, int& h) {
    if (n < 4 || d[0] != 0xFF || d[1] != 0xD8) return false;
    size_t i = 2;
    while (i + 1 < n) {
        if (d[i] != 0xFF) { ++i; continue; }
        while (i < n && d[i] == 0xFF) ++i;
        if (i >= n) break;
        const uint8_t marker = d[i++];
        if (marker == 0xD9 || marker == 0xDA) break;  // EOI or SOS
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;  // standalone markers
        if (i + 2 > n) return false;
        const uint16_t seg_len = static_cast<uint16_t>((uint16_t(d[i]) << 8) | uint16_t(d[i + 1]));
        if (seg_len < 2 || i + seg_len > n) return false;
        const bool is_sof = (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC);
        if (is_sof) {
            if (seg_len < 7) return false;
            h = static_cast<int>((uint16_t(d[i + 3]) << 8) | uint16_t(d[i + 4]));
            w = static_cast<int>((uint16_t(d[i + 5]) << 8) | uint16_t(d[i + 6]));
            return w > 0 && h > 0;
        }
        i += seg_len;
    }
    return false;
}

bool extract_webp_dims(const uint8_t* d, size_t n, int& w, int& h) {
#ifdef MOENGINE_HAS_WEBP
    if (WebPGetInfo(d, n, &w, &h) && w > 0 && h > 0) return true;
    return false;
#else
    if (n < 25 || std::memcmp(d, "RIFF", 4) != 0 || std::memcmp(d + 8, "WEBP", 4) != 0) return false;
    if (std::memcmp(d + 12, "VP8X", 4) == 0 && n >= 30) {
        w = 1 + static_cast<int>(uint32_t(d[24]) | (uint32_t(d[25]) << 8) | (uint32_t(d[26]) << 16));
        h = 1 + static_cast<int>(uint32_t(d[27]) | (uint32_t(d[28]) << 8) | (uint32_t(d[29]) << 16));
        return w > 0 && h > 0;
    }
    if (std::memcmp(d + 12, "VP8 ", 4) == 0 && n >= 30 && d[23] == 0x9D && d[24] == 0x01 && d[25] == 0x2A) {
        w = static_cast<int>((uint16_t(d[26]) | (uint16_t(d[27]) << 8)) & 0x3FFFu);
        h = static_cast<int>((uint16_t(d[28]) | (uint16_t(d[29]) << 8)) & 0x3FFFu);
        return w > 0 && h > 0;
    }
    if (std::memcmp(d + 12, "VP8L", 4) == 0 && n >= 25 && d[20] == 0x2F) {
        const uint32_t bits = uint32_t(d[21]) | (uint32_t(d[22]) << 8) | (uint32_t(d[23]) << 16) | (uint32_t(d[24]) << 24);
        w = 1 + static_cast<int>(bits & 0x3FFFu);
        h = 1 + static_cast<int>((bits >> 14) & 0x3FFFu);
        return w > 0 && h > 0;
    }
    return false;
#endif
}

bool validate_image_payload(DecodedAttachment& att, std::string& err) {
    const auto* d = reinterpret_cast<const uint8_t*>(att.bytes.data());
    const size_t n = att.bytes.size();
    int w = 0, h = 0;
    bool got = false;
    if (att.mime == "image/png") got = extract_png_dims(d, n, w, h);
    else if (att.mime == "image/jpeg" || att.mime == "image/jpg") got = extract_jpeg_dims(d, n, w, h);
    else if (att.mime == "image/gif") got = extract_gif_dims(d, n, w, h);
    else if (att.mime == "image/webp") {
        got = extract_webp_dims(d, n, w, h);
#ifdef MOENGINE_HAS_WEBP
        if (!got) {
            err = "invalid WebP image payload";
            return false;
        }
#endif
    }
    if (!got) {
        err = "unable to parse image dimensions for MIME type '" + att.mime + "'";
        return false;
    }
    if (got) {
        if (w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim) {
            err = "image dimensions exceed limit (" + std::to_string(kMaxImageDim) + "x" + std::to_string(kMaxImageDim) + ")";
            return false;
        }
        const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
        if (pixels > kMaxImagePixels) {
            err = "image pixel count exceeds limit (" + std::to_string(kMaxImagePixels) + ")";
            return false;
        }
        att.width = w;
        att.height = h;
    }
    return true;
}

bool is_public_ipv4(uint32_t host_ip) {
    const uint8_t a = static_cast<uint8_t>((host_ip >> 24) & 0xFFu);
    const uint8_t b = static_cast<uint8_t>((host_ip >> 16) & 0xFFu);
    const uint8_t c = static_cast<uint8_t>((host_ip >> 8) & 0xFFu);
    if (a == 0) return false;                                     // 0.0.0.0/8
    if (a == 10) return false;                                    // 10.0.0.0/8
    if (a == 100 && (b >= 64 && b <= 127)) return false;          // 100.64.0.0/10 CGNAT
    if (a == 127) return false;                                   // 127.0.0.0/8 loopback
    if (a == 169 && b == 254) return false;                       // 169.254.0.0/16 link-local / cloud metadata
    if (a == 172 && (b >= 16 && b <= 31)) return false;           // 172.16.0.0/12
    if (a == 192 && b == 0 && c == 0) return false;               // 192.0.0.0/24 IETF protocol
    if (a == 192 && b == 0 && c == 2) return false;               // 192.0.2.0/24 TEST-NET-1
    if (a == 192 && b == 88 && c == 99) return false;             // 192.88.99.0/24 6to4 relay
    if (a == 192 && b == 168) return false;                       // 192.168.0.0/16
    if (a == 198 && (b == 18 || b == 19)) return false;           // 198.18.0.0/15 benchmark
    if (a == 198 && b == 51 && c == 100) return false;            // 198.51.100.0/24 TEST-NET-2
    if (a == 203 && b == 0 && c == 113) return false;             // 203.0.113.0/24 TEST-NET-3
    if (a >= 224) return false;                                   // 224.0.0.0/4 multicast + 240.0.0.0/4 reserved
    return true;
}

bool is_public_ipv6(const in6_addr& a6) {
    const uint8_t* p = a6.s6_addr;
    // ::/96 covers unspecified (::), loopback (::1), and deprecated IPv4-compatible (::a.b.c.d).
    bool first12_zero = true;
    for (int i = 0; i < 12; ++i) {
        if (p[i] != 0) { first12_zero = false; break; }
    }
    if (first12_zero) return false;

    // IPv4-mapped ::ffff:a.b.c.d
    bool first10_zero = true;
    for (int i = 0; i < 10; ++i) if (p[i] != 0) first10_zero = false;
    if (first10_zero && p[10] == 0xFFu && p[11] == 0xFFu) {
        const uint32_t v4 = (static_cast<uint32_t>(p[12]) << 24) | (static_cast<uint32_t>(p[13]) << 16) |
                            (static_cast<uint32_t>(p[14]) << 8) | static_cast<uint32_t>(p[15]);
        return is_public_ipv4(v4);
    }

    // Only allow Global Unicast 2000::/3 (fail closed on ULA, link-local, site-local, multicast, NAT64 64:ff9b::,
    // discard 100::/64, IPv4-translated ::ffff:0:0:0/96, etc.).
    if ((p[0] & 0xE0u) != 0x20u) return false;

    // Special-use ranges inside 2000::/3:
    // 2001::/32 (Teredo), 2001:2::/48 (benchmark), 2001:10::/28 & 2001:20::/28 (ORCHID), 2001:db8::/32 (documentation)
    if (p[0] == 0x20u && p[1] == 0x01u) {
        if (p[2] == 0x00u && p[3] == 0x00u) return false;                          // 2001::/32 Teredo
        if (p[2] == 0x00u && p[3] == 0x02u && p[4] == 0x00u && p[5] == 0x00u) return false;  // 2001:2::/48
        if (p[2] == 0x00u && (p[3] & 0xF0u) == 0x10u) return false;                // 2001:10::/28
        if (p[2] == 0x00u && (p[3] & 0xF0u) == 0x20u) return false;                // 2001:20::/28
        if (p[2] == 0x0du && p[3] == 0xb8u) return false;                          // 2001:db8::/32 documentation
    }
    // 2002::/16 (6to4) embeds an IPv4 address in bytes 2..5; reject if embedded IPv4 is non-public.
    if (p[0] == 0x20u && p[1] == 0x02u) {
        const uint32_t v4 = (static_cast<uint32_t>(p[2]) << 24) | (static_cast<uint32_t>(p[3]) << 16) |
                            (static_cast<uint32_t>(p[4]) << 8) | static_cast<uint32_t>(p[5]);
        return is_public_ipv4(v4);
    }
    return true;
}

#ifdef MOENGINE_HAS_CURL
size_t curl_image_write(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* out = static_cast<std::string*>(userdata);
    const size_t bytes = size * nmemb;
    if (out->size() + bytes > kMaxRemoteImageBytes) return 0;
    out->append(ptr, bytes);
    return bytes;
}
#endif

}  // namespace

uint64_t fnv1a_hash64(std::string_view bytes) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char b : bytes) {
        h ^= b;
        h *= 1099511628211ull;
    }
    return h;
}

bool is_public_ip_literal(const std::string& ip_literal) {
    in_addr v4{};
    if (inet_pton(AF_INET, ip_literal.c_str(), &v4) == 1) {
        return is_public_ipv4(ntohl(v4.s_addr));
    }
    in6_addr v6{};
    if (inet_pton(AF_INET6, ip_literal.c_str(), &v6) == 1) {
        return is_public_ipv6(v6);
    }
    return false;
}

bool decode_base64(std::string_view b64, std::string& out, std::string& err) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((b64.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    bool pad_seen = false;
    for (unsigned char c : b64) {
        if (std::isspace(c)) continue;
        const int8_t v = kDec[c];
        if (v == -2) {
            pad_seen = true;
            continue;
        }
        if (v < 0 || pad_seen) {
            err = "invalid base64 data";
            out.clear();
            return false;
        }
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

bool parse_data_uri(std::string_view uri, DecodedAttachment& out, std::string& err) {
    out = {};
    if (uri.rfind("data:", 0) != 0) {
        err = "expected a data: URI";
        return false;
    }
    const size_t comma = uri.find(',', 5);
    if (comma == std::string_view::npos) {
        err = "malformed data: URI (missing comma)";
        return false;
    }
    const std::string meta = to_lower_copy(uri.substr(5, comma - 5));
    const std::string_view payload = uri.substr(comma + 1);
    static constexpr size_t kMaxDataUriPayloadBytes = 64u << 20;
    if (payload.size() > kMaxDataUriPayloadBytes) {
        err = "data: URI payload exceeds size limit";
        return false;
    }
    const bool is_b64 = (meta.size() >= 7 && meta.compare(meta.size() - 7, 7, ";base64") == 0);
    std::string mime = meta;
    if (const size_t semi = mime.find(';'); semi != std::string::npos) mime.resize(semi);
    if (mime.empty()) mime = "text/plain";

    std::string decoded;
    if (is_b64) {
        if (!decode_base64(payload, decoded, err)) return false;
    } else {
        decoded.assign(payload.data(), payload.size());
    }

    out.mime = mime;
    out.content_hash = fnv1a_hash64(decoded);
    if (is_supported_image_mime(mime)) {
        out.is_image = true;
        out.bytes = std::move(decoded);
        return validate_image_payload(out, err);
    }
    if (is_supported_text_mime(mime)) {
        out.is_document = true;
        out.text_extracted = std::move(decoded);
        return true;
    }
    err = "unsupported attachment MIME type '" + mime + "'";
    return false;
}

bool load_confined_image_file(const std::string& path_or_uri, const std::string& allowed_dir,
                              DecodedAttachment& out, std::string& err) {
    out = {};
    if (allowed_dir.empty()) {
        err = "local image files require --image-dir";
        return false;
    }
    std::string rel = path_or_uri;
    if (rel.rfind("file://", 0) == 0) rel.erase(0, 7);

    std::error_code ec;
    const std::filesystem::path base = std::filesystem::weakly_canonical(allowed_dir, ec);
    if (ec || !std::filesystem::is_directory(base, ec)) {
        err = "configured --image-dir does not exist";
        return false;
    }
    std::filesystem::path target(rel);
    if (!target.is_absolute()) target = base / target;
    target = std::filesystem::weakly_canonical(target, ec);
    if (ec) {
        err = "cannot resolve image file path";
        return false;
    }

    const std::string base_s = base.string();
    const std::string tgt_s = target.string();
    if (tgt_s.rfind(base_s, 0) != 0 || (tgt_s.size() > base_s.size() && tgt_s[base_s.size()] != '/')) {
        err = "image path escapes configured --image-dir";
        return false;
    }
    const std::string mime = mime_from_ext(target.extension().string());
    if (mime.empty()) {
        err = "unsupported image file extension (use png/jpg/webp/gif)";
        return false;
    }
    if (!std::filesystem::is_regular_file(target, ec) || ec) {
        err = "image path is not a regular file";
        return false;
    }
    const uintmax_t fsz = std::filesystem::file_size(target, ec);
    if (ec || fsz > kMaxRemoteImageBytes) {
        err = "image file exceeds size limit";
        return false;
    }
    std::ifstream ifs(target, std::ios::binary);
    if (!ifs) {
        err = "cannot open image file";
        return false;
    }
    std::string buf;
    buf.reserve(static_cast<size_t>(std::min<uintmax_t>(fsz, kMaxRemoteImageBytes)));
    char chunk[16384];
    while (ifs) {
        ifs.read(chunk, sizeof(chunk));
        const std::streamsize got = ifs.gcount();
        if (got <= 0) break;
        if (buf.size() + static_cast<size_t>(got) > kMaxRemoteImageBytes) {
            err = "image file exceeds size limit";
            return false;
        }
        buf.append(chunk, static_cast<size_t>(got));
    }
    out.is_image = true;
    out.mime = mime;
    out.bytes = std::move(buf);
    out.content_hash = fnv1a_hash64(out.bytes);
    return validate_image_payload(out, err);
}

bool fetch_remote_image(const std::string& url, DecodedAttachment& out, std::string& err) {
    out = {};
    for (unsigned char c : url) {
        if (c <= 0x20 || c == 0x7f) {
            err = "remote image URL contains invalid characters";
            return false;
        }
    }
    const bool is_https = url.rfind("https://", 0) == 0;
    const bool is_http = url.rfind("http://", 0) == 0;
    if (!is_https && !is_http) {
        err = "remote image URL must use http:// or https://";
        return false;
    }
    const size_t host_start = is_https ? 8 : 7;
    const size_t auth_end = url.find_first_of("/?#", host_start);
    const std::string authority = (auth_end == std::string::npos)
                                      ? url.substr(host_start)
                                      : url.substr(host_start, auth_end - host_start);
    if (authority.empty() || authority.find('@') != std::string::npos) {
        err = "remote image URL has invalid authority";
        return false;
    }
    auto parse_port = [](std::string_view ps, int& out_port) -> bool {
        if (ps.empty() || ps.size() > 5) return false;
        for (unsigned char c : ps) {
            if (!std::isdigit(c)) return false;
        }
        errno = 0;
        char* ep = nullptr;
        const std::string tmp(ps);
        const long v = std::strtol(tmp.c_str(), &ep, 10);
        if (errno == ERANGE || !ep || *ep != '\0' || v < 1 || v > 65535) return false;
        out_port = static_cast<int>(v);
        return true;
    };
    std::string host = authority;
    int port = is_https ? 443 : 80;
    if (!host.empty() && host.front() == '[') {
        const size_t rb = host.find(']');
        if (rb == std::string::npos) {
            err = "malformed IPv6 host in image URL";
            return false;
        }
        if (rb + 1 < host.size()) {
            if (host[rb + 1] != ':' || !parse_port(std::string_view(host).substr(rb + 2), port)) {
                err = "invalid port in image URL";
                return false;
            }
        }
        host = host.substr(1, rb - 1);
    } else if (const size_t colon = host.rfind(':'); colon != std::string::npos) {
        if (!parse_port(std::string_view(host).substr(colon + 1), port)) {
            err = "invalid port in image URL";
            return false;
        }
        host.resize(colon);
    }
    if (host.empty() || port <= 0 || port > 65535) {
        err = "invalid host or port in image URL";
        return false;
    }
    const std::string low_host = to_lower_copy(host);
    if (low_host == "localhost" || (low_host.size() > 10 && low_host.compare(low_host.size() - 10, 10, ".localhost") == 0)) {
        err = "remote image URL blocked by SSRF policy (loopback host)";
        return false;
    }

    // Resolve DNS upfront and verify EVERY returned address is public (SSRF protection).
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) {
        err = "cannot resolve remote image host '" + host + "'";
        return false;
    }
    std::string pinned_ip;
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        char ipbuf[INET6_ADDRSTRLEN] = {};
        if (p->ai_family == AF_INET) {
            const auto* sa = reinterpret_cast<const sockaddr_in*>(p->ai_addr);
            if (!is_public_ipv4(ntohl(sa->sin_addr.s_addr))) {
                freeaddrinfo(res);
                err = "remote image URL blocked by SSRF policy (private/loopback/link-local address)";
                return false;
            }
            if (pinned_ip.empty() && inet_ntop(AF_INET, &sa->sin_addr, ipbuf, sizeof ipbuf)) {
                pinned_ip = ipbuf;
            }
        } else if (p->ai_family == AF_INET6) {
            const auto* sa6 = reinterpret_cast<const sockaddr_in6*>(p->ai_addr);
            if (!is_public_ipv6(sa6->sin6_addr)) {
                freeaddrinfo(res);
                err = "remote image URL blocked by SSRF policy (private/loopback/link-local IPv6 address)";
                return false;
            }
            if (pinned_ip.empty() && inet_ntop(AF_INET6, &sa6->sin6_addr, ipbuf, sizeof ipbuf)) {
                pinned_ip = "[" + std::string(ipbuf) + "]";
            }
        }
    }
    freeaddrinfo(res);
    if (pinned_ip.empty()) {
        err = "no usable public IP address resolved for '" + host + "'";
        return false;
    }

#ifndef MOENGINE_HAS_CURL
    err = "remote image fetching requires libcurl";
    return false;
#else
    CURL* curl = curl_easy_init();
    if (!curl) {
        err = "curl_easy_init failed";
        return false;
    }
    std::string body;
    const std::string resolve_entry = host + ":" + std::to_string(port) + ":" + pinned_ip;
    struct curl_slist* resolve_list = curl_slist_append(nullptr, resolve_entry.c_str());
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_RESOLVE, resolve_list);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);  // never follow redirects to private IPs
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 2L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 15L);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "moengine/1.0");
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_image_write);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &body);
    const CURLcode rc = curl_easy_perform(curl);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_slist_free_all(resolve_list);
    curl_easy_cleanup(curl);
    if (rc != CURLE_OK || status < 200 || status >= 300) {
        err = "remote image fetch failed (HTTP " + std::to_string(status) + ", " + curl_easy_strerror(rc) + ")";
        return false;
    }
    const std::string mime = sniff_image_mime(body);
    if (mime.empty()) {
        err = "remote image payload is not a supported image format (png/jpeg/webp/gif)";
        return false;
    }
    out.is_image = true;
    out.mime = mime;
    out.bytes = std::move(body);
    out.content_hash = fnv1a_hash64(out.bytes);
    return validate_image_payload(out, err);
#endif
}

}  // namespace moengine::program::serve_cpp
