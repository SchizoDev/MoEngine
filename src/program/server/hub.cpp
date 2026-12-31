// src/program/server/hub.cpp - Native URI/path resolver, .safetensors validator, and libcurl Hub downloader.
#include "hub.hpp"

#include "moengine/json.hpp"
#include "moengine/log.hpp"

#ifdef MOENGINE_HAS_CURL
#include <curl/curl.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include "moengine/platform/file.hpp"
#include <vector>

namespace moengine::program::serve_cpp {

namespace {

std::string to_lower_str(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string percent_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() &&
            std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            char hex[3] = {s[i + 1], s[i + 2], '\0'};
            out.push_back(static_cast<char>(std::strtol(hex, nullptr, 16)));
            i += 2;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

bool valid_repo_segment(std::string_view seg) {
    if (seg.empty() || seg == "." || seg == "..") return false;
    for (char c : seg) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (!(std::isalnum(u) || c == '-' || c == '_' || c == '.')) return false;
    }
    return true;
}

bool parse_repo_and_rev(std::string rest, const std::string& default_rev,
                        std::string& out_repo, std::string& out_rev, std::string& err) {
    out_rev = default_rev;
    if (const size_t q = rest.find('?'); q != std::string::npos) {
        const std::string qs = rest.substr(q + 1);
        rest.resize(q);
        size_t p = 0;
        while (p < qs.size()) {
            const size_t amp = qs.find('&', p);
            const std::string kv = (amp == std::string::npos) ? qs.substr(p) : qs.substr(p, amp - p);
            const size_t eq = kv.find('=');
            if (eq != std::string::npos) {
                const std::string k = kv.substr(0, eq);
                const std::string v = percent_decode(kv.substr(eq + 1));
                if ((k == "rev" || k == "revision") && !v.empty()) out_rev = v;
            }
            if (amp == std::string::npos) break;
            p = amp + 1;
        }
    }
    while (!rest.empty() && rest.back() == '/') rest.pop_back();
    if (const size_t at = rest.find('@'); at != std::string::npos) {
        const std::string r = rest.substr(at + 1);
        if (!r.empty()) out_rev = r;
        rest.resize(at);
    }
    const size_t slash = rest.find('/');
    if (slash == std::string::npos || rest.find('/', slash + 1) != std::string::npos) {
        err = "expected repository id 'owner/repo', got '" + rest + "'";
        return false;
    }
    const std::string_view owner(rest.data(), slash);
    const std::string_view repo(rest.data() + slash + 1, rest.size() - slash - 1);
    if (!valid_repo_segment(owner) || !valid_repo_segment(repo)) {
        err = "invalid repository id '" + rest + "'";
        return false;
    }
    if (!out_rev.empty()) {
        if (out_rev.size() > 256 || out_rev.front() == '/' || out_rev.back() == '/' ||
            out_rev.find("..") != std::string::npos || out_rev.find("//") != std::string::npos ||
            out_rev.find('\\') != std::string::npos) {
            err = "invalid revision '" + out_rev + "'";
            return false;
        }
        for (unsigned char c : out_rev) {
            const bool ok = std::isalnum(c) || c == '.' || c == '_' || c == '-' || c == '/';
            if (!ok) {
                err = "invalid revision '" + out_rev + "'";
                return false;
            }
        }
        // Reject "." or ".." path segments.
        size_t p = 0;
        while (p < out_rev.size()) {
            const size_t nxt = out_rev.find('/', p);
            const std::string_view seg = (nxt == std::string::npos)
                                             ? std::string_view(out_rev).substr(p)
                                             : std::string_view(out_rev).substr(p, nxt - p);
            if (seg.empty() || seg == "." || seg == "..") {
                err = "invalid revision '" + out_rev + "'";
                return false;
            }
            if (nxt == std::string::npos) break;
            p = nxt + 1;
        }
    }
    out_repo = rest;
    return true;
}

#ifdef MOENGINE_HAS_CURL

bool is_wanted_hub_file(const std::string& rel) {
    if (rel.empty() || rel.find("..") != std::string::npos || rel[0] == '/' ||
        rel.find('\\') != std::string::npos) return false;
    if (rel.rfind(".git/", 0) == 0) return false;
    const std::string low = to_lower_str(rel);
    auto ends = [&](std::string_view suf) {
        return low.size() >= suf.size() && low.compare(low.size() - suf.size(), suf.size(), suf) == 0;
    };
    return ends(".safetensors") || ends(".json") || ends(".jinja") || ends(".model") ||
           ends(".tiktoken") || ends(".prof") || low == "merges.txt" || low == "vocab.txt" ||
           ends("/merges.txt") || ends("/vocab.txt");
}

size_t curl_string_write(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* out = static_cast<std::string*>(userdata);
    const size_t bytes = size * nmemb;
    if (out->size() + bytes > 64 * 1024 * 1024) return 0;  // 64 MiB JSON cap
    out->append(ptr, bytes);
    return bytes;
}

size_t curl_file_write(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* fp = static_cast<std::FILE*>(userdata);
    return std::fwrite(ptr, size, nmemb, fp);
}

std::string hub_auth_token(HubProvider prov) {
    if (prov == HubProvider::HuggingFace) {
        if (const char* t = std::getenv("HF_TOKEN"); t && t[0] != '\0') return t;  // env-ok: Hub API auth token
        if (const char* t = std::getenv("HUGGING_FACE_HUB_TOKEN"); t && t[0] != '\0') return t;  // env-ok: Hub API auth token
    } else if (prov == HubProvider::ModelScope) {
        if (const char* t = std::getenv("MODELSCOPE_API_TOKEN"); t && t[0] != '\0') return t;  // env-ok: Hub API auth token
    }
    return {};
}

bool curl_get_json(const std::string& url, const std::string& token, std::string& out_body, std::string& err) {
    CURL* curl = curl_easy_init();
    if (!curl) {
        err = "curl_easy_init failed";
        return false;
    }
    struct curl_slist* hdrs = nullptr;
    hdrs = curl_slist_append(hdrs, "User-Agent: moengine/1.0");
    if (!token.empty()) {
        const std::string auth = "Authorization: Bearer " + token;
        hdrs = curl_slist_append(hdrs, auth.c_str());
    }
    out_body.clear();
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 5L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 2L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 20L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_string_write);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &out_body);
    const CURLcode rc = curl_easy_perform(curl);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_slist_free_all(hdrs);
    curl_easy_cleanup(curl);
    if (rc != CURLE_OK) {
        err = std::string("Hub API request failed: ") + curl_easy_strerror(rc);
        return false;
    }
    if (status < 200 || status >= 300) {
        err = "Hub API HTTP " + std::to_string(status) + " for " + url;
        return false;
    }
    return true;
}

bool curl_download_file_atomic(const std::string& url, const std::string& token,
                               const std::filesystem::path& dst, int64_t expected_size, std::string& err) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(dst, ec)) {
        if (expected_size <= 0 || static_cast<int64_t>(std::filesystem::file_size(dst, ec)) == expected_size) {
            return true;
        }
    }
    std::filesystem::create_directories(dst.parent_path(), ec);
    if (ec) {
        err = "cannot create directory for " + dst.string() + ": " + ec.message();
        return false;
    }
    const std::filesystem::path part = dst.string() + ".part";
    const std::filesystem::path lock_path = dst.string() + ".part.lock";
    struct PartLockGuard {
        int fd = -1;
        ~PartLockGuard() { moengine::platform::close_lock_file(fd); }
    } part_lock;
    part_lock.fd = moengine::platform::open_lock_file_exclusive(lock_path.string());
    if (part_lock.fd < 0) {
        err = "cannot acquire download lock " + lock_path.string();
        return false;
    }
    // Re-check dst after acquiring the lock in case another worker finished downloading it.
    if (std::filesystem::is_regular_file(dst, ec)) {
        if (expected_size <= 0 || static_cast<int64_t>(std::filesystem::file_size(dst, ec)) == expected_size) {
            return true;
        }
    }
    int64_t resume_from = 0;
    if (std::filesystem::is_regular_file(part, ec)) {
        resume_from = static_cast<int64_t>(std::filesystem::file_size(part, ec));
        if (expected_size > 0 && resume_from > expected_size) {
            std::filesystem::remove(part, ec);
            resume_from = 0;
        }
    }

    std::FILE* fp = std::fopen(part.c_str(), resume_from > 0 ? "ab" : "wb");
    if (!fp) {
        err = "cannot open temp file " + part.string();
        return false;
    }

    CURL* curl = curl_easy_init();
    if (!curl) {
        std::fclose(fp);
        err = "curl_easy_init failed";
        return false;
    }
    struct curl_slist* hdrs = nullptr;
    hdrs = curl_slist_append(hdrs, "User-Agent: moengine/1.0");
    if (!token.empty()) {
        const std::string auth = "Authorization: Bearer " + token;
        hdrs = curl_slist_append(hdrs, auth.c_str());
    }
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 8L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 2L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_file_write);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, fp);
    if (resume_from > 0) {
        curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE, static_cast<curl_off_t>(resume_from));
    }

    const CURLcode rc = curl_easy_perform(curl);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_slist_free_all(hdrs);
    curl_easy_cleanup(curl);
    std::fflush(fp);
    std::fclose(fp);

    const bool status_ok = (resume_from > 0) ? (status == 206) : (status == 200);
    if (rc != CURLE_OK || !status_ok) {
        if (status == 416 || (resume_from > 0 && status == 200)) {
            std::filesystem::remove(part, ec);
        }
        err = "download failed (" + std::to_string(status) + ", " + curl_easy_strerror(rc) + ") for " + url;
        return false;
    }
    if (expected_size > 0) {
        const uintmax_t actual = std::filesystem::file_size(part, ec);
        if (ec || actual != static_cast<uintmax_t>(expected_size)) {
            std::filesystem::remove(part, ec);
            err = "incomplete download for " + dst.string() + " (got " + std::to_string(actual) +
                  ", expected " + std::to_string(expected_size) + ")";
            return false;
        }
    }
    std::filesystem::rename(part, dst, ec);
    if (ec) {
        err = "atomic rename failed for " + dst.string() + ": " + ec.message();
        return false;
    }
    return true;
}

#endif  // MOENGINE_HAS_CURL

}  // namespace

const char* hub_provider_name(HubProvider p) {
    switch (p) {
        case HubProvider::HuggingFace: return "hf";
        case HubProvider::ModelScope: return "modelscope";
        case HubProvider::Local:
        default: return "local";
    }
}

bool parse_model_reference(const std::string& ref, const std::string& default_hub,
                           const std::string& default_revision, ModelReference& out, std::string& err) {
    out = {};
    out.raw = ref;
    if (ref.empty()) {
        err = "empty model reference";
        return false;
    }

    if (ref.rfind("file://", 0) == 0) {
        std::string path = percent_decode(std::string_view(ref).substr(7));
        if (path.rfind("localhost/", 0) == 0) path.erase(0, 9);
        if (path.empty()) {
            err = "file:// URI has empty path";
            return false;
        }
        out.provider = HubProvider::Local;
        out.local_path = path;
        return true;
    }

    {
        std::error_code ec;
        if (std::filesystem::exists(ref, ec)) {
            out.provider = HubProvider::Local;
            out.local_path = ref;
            return true;
        }
    }

    const std::string low = to_lower_str(ref);
    auto strip_prefix = [&](const char* pfx, HubProvider prov) -> bool {
        const size_t n = std::char_traits<char>::length(pfx);
        if (low.rfind(pfx, 0) != 0) return false;
        out.provider = prov;
        return parse_repo_and_rev(ref.substr(n), default_revision, out.repo_id, out.revision, err);
    };
    if (low.rfind("hf://", 0) == 0) return strip_prefix("hf://", HubProvider::HuggingFace);
    if (low.rfind("huggingface://", 0) == 0) return strip_prefix("huggingface://", HubProvider::HuggingFace);
    if (low.rfind("hugging_face://", 0) == 0) return strip_prefix("hugging_face://", HubProvider::HuggingFace);
    if (low.rfind("https://huggingface.co/", 0) == 0) return strip_prefix("https://huggingface.co/", HubProvider::HuggingFace);
    if (low.rfind("http://huggingface.co/", 0) == 0) return strip_prefix("http://huggingface.co/", HubProvider::HuggingFace);
    if (low.rfind("modelscope://", 0) == 0) return strip_prefix("modelscope://", HubProvider::ModelScope);
    if (low.rfind("ms://", 0) == 0) return strip_prefix("ms://", HubProvider::ModelScope);
    if (low.rfind("https://modelscope.cn/models/", 0) == 0) {
        return strip_prefix("https://modelscope.cn/models/", HubProvider::ModelScope);
    }

    if (ref[0] != '/' && ref[0] != '.' && ref[0] != '~' && ref.find("://") == std::string::npos) {
        std::string repo, rev, rerr;
        if (parse_repo_and_rev(ref, default_revision, repo, rev, rerr)) {
            const std::string dh = to_lower_str(default_hub);
            out.provider = (dh == "modelscope" || dh == "ms") ? HubProvider::ModelScope : HubProvider::HuggingFace;
            out.repo_id = std::move(repo);
            out.revision = std::move(rev);
            return true;
        }
        if (ref.find('@') != std::string::npos || rerr.rfind("invalid revision", 0) == 0) {
            err = rerr.empty() ? "invalid model revision" : rerr;
            return false;
        }
    }

    out.provider = HubProvider::Local;
    out.local_path = ref;
    return true;
}

bool validate_safetensors_checkpoint(const std::string& dir, std::string& err) {
    std::error_code ec;
    const std::filesystem::path p(dir);
    if (!std::filesystem::exists(p, ec)) {
        err = "checkpoint path does not exist: " + dir;
        return false;
    }
    if (std::filesystem::is_regular_file(p, ec)) {
        if (p.extension() == ".safetensors") return true;
        err = "checkpoint file is not a .safetensors file: " + dir;
        return false;
    }
    if (!std::filesystem::is_directory(p, ec)) {
        err = "checkpoint path is neither a directory nor a file: " + dir;
        return false;
    }
    const bool has_cfg = std::filesystem::is_regular_file(p / "config.json", ec) ||
                         std::filesystem::is_regular_file(p / "params.json", ec);
    if (!has_cfg) {
        err = "checkpoint directory missing config.json (or params.json): " + dir;
        return false;
    }
    bool has_st = false;
    for (const auto& entry : std::filesystem::directory_iterator(p, ec)) {
        if (entry.is_regular_file(ec) && entry.path().extension() == ".safetensors") {
            has_st = true;
            break;
        }
    }
    if (!has_st) {
        err = "checkpoint directory has no .safetensors weight files: " + dir;
        return false;
    }
    return true;
}

bool resolve_cached_model_path(const ModelReference& ref, const std::string& download_dir,
                               std::string& out_path, std::string& err) {
    out_path.clear();
    if (ref.provider == HubProvider::Local) {
        out_path = ref.local_path;
        return true;
    }
    if (download_dir.empty()) {
        err = "remote model '" + ref.repo_id + "' requires a local prefetched checkpoint or --download-dir";
        return false;
    }
    const std::filesystem::path base(download_dir);
    std::error_code ec;

    const std::filesystem::path direct = base / ref.repo_id;
    if (std::filesystem::is_directory(direct, ec)) {
        out_path = direct.string();
        return true;
    }

    std::string slug = "models--" + ref.repo_id;
    if (const size_t sl = ref.repo_id.find('/'); sl != std::string::npos) {
        slug = "models--" + ref.repo_id.substr(0, sl) + "--" + ref.repo_id.substr(sl + 1);
    }
    const std::filesystem::path cache_root = base / slug;
    const std::filesystem::path snaps = cache_root / "snapshots";
    auto is_confined_subpath = [](const std::filesystem::path& root, const std::filesystem::path& candidate) -> bool {
        std::error_code ec2;
        const std::filesystem::path croot = std::filesystem::weakly_canonical(root, ec2);
        if (ec2) return false;
        const std::filesystem::path ccand = std::filesystem::weakly_canonical(candidate, ec2);
        if (ec2) return false;
        const std::string rs = croot.string();
        const std::string cs = ccand.string();
        return cs.size() > rs.size() && cs.rfind(rs, 0) == 0 && cs[rs.size()] == '/';
    };
    auto valid_rel_ref = [](std::string_view r) -> bool {
        if (r.empty() || r.size() > 256 || r.front() == '/' || r.back() == '/' ||
            r.find("..") != std::string_view::npos || r.find('\\') != std::string_view::npos) {
            return false;
        }
        for (unsigned char c : r) {
            if (!(std::isalnum(c) || c == '.' || c == '_' || c == '-' || c == '/')) return false;
        }
        return true;
    };
    if (std::filesystem::is_directory(snaps, ec)) {
        const std::string rev_name = ref.revision.empty() ? "main" : ref.revision;
        if (!valid_rel_ref(rev_name)) {
            err = "invalid Hub revision '" + rev_name + "'";
            return false;
        }
        const std::filesystem::path ref_path = cache_root / "refs" / rev_name;
        if (is_confined_subpath(cache_root / "refs", ref_path)) {
            std::ifstream rf(ref_path);
            if (rf) {
                std::string commit_hash;
                std::getline(rf, commit_hash);
                while (!commit_hash.empty() && (commit_hash.back() == '\r' || commit_hash.back() == '\n')) {
                    commit_hash.pop_back();
                }
                if (valid_rel_ref(commit_hash)) {
                    const std::filesystem::path snap_commit = snaps / commit_hash;
                    if (is_confined_subpath(snaps, snap_commit) && std::filesystem::is_directory(snap_commit, ec)) {
                        out_path = snap_commit.string();
                        return true;
                    }
                }
            }
        }
        const std::filesystem::path snap_rev = snaps / rev_name;
        if (is_confined_subpath(snaps, snap_rev) && std::filesystem::is_directory(snap_rev, ec)) {
            out_path = snap_rev.string();
            return true;
        }
        for (const auto& entry : std::filesystem::directory_iterator(snaps, ec)) {
            if (entry.is_directory(ec) && is_confined_subpath(snaps, entry.path())) {
                out_path = entry.path().string();
                return true;
            }
        }
    }

    err = "remote model '" + ref.repo_id + "' not found in cache directory '" + download_dir + "'";
    return false;
}

bool download_hub_model(const ModelReference& ref, const std::string& download_dir,
                        std::string& out_local_path, std::string& err) {
    out_local_path.clear();
    if (ref.provider == HubProvider::Local) {
        out_local_path = ref.local_path;
        return true;
    }
    if (download_dir.empty()) {
        err = "downloading remote model '" + ref.repo_id + "' requires --download-dir";
        return false;
    }
    std::string cached_err;
    if (resolve_cached_model_path(ref, download_dir, out_local_path, cached_err)) {
        std::string verr;
        if (validate_safetensors_checkpoint(out_local_path, verr)) return true;
    }
#ifndef MOENGINE_HAS_CURL
    err = "native Hub download requires libcurl (rebuild with libcurl4-openssl-dev)";
    return false;
#else
    const std::string rev = ref.revision.empty() ? "main" : ref.revision;
    const std::string token = hub_auth_token(ref.provider);
    const std::filesystem::path target_dir = std::filesystem::path(download_dir) / ref.repo_id;
    auto url_encode_path = [](const std::string& s, bool encode_slash) {
        std::string out;
        out.reserve(s.size());
        static const char* kHex = "0123456789ABCDEF";
        for (unsigned char c : s) {
            const bool safe = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                              c == '-' || c == '_' || c == '.' || c == '~' || (!encode_slash && c == '/');
            if (safe) out.push_back(static_cast<char>(c));
            else {
                out.push_back('%');
                out.push_back(kHex[(c >> 4) & 0xFu]);
                out.push_back(kHex[c & 0xFu]);
            }
        }
        return out;
    };

    struct HubFile {
        std::string rel_path;
        int64_t size = 0;
    };
    std::vector<HubFile> files;
    std::string api_body;

    if (ref.provider == HubProvider::HuggingFace) {
        const std::string api_url =
            "https://huggingface.co/api/models/" + ref.repo_id + "/tree/" + url_encode_path(rev, true) + "?recursive=true";
        if (!curl_get_json(api_url, token, api_body, err)) return false;
        moengine::Json tree;
        std::string jerr;
        if (!moengine::parse_json(api_body, tree, jerr) || !tree.is_array()) {
            err = "unexpected Hugging Face tree JSON: " + jerr;
            return false;
        }
        for (const auto& item : tree.items) {
            if (!item.is_object()) continue;
            const auto* tp = item.get("type");
            const auto* pp = item.get("path");
            if (!tp || !tp->is_string() || tp->s != "file" || !pp || !pp->is_string()) continue;
            if (!is_wanted_hub_file(pp->s)) continue;
            int64_t sz = 0;
            if (const auto* sp = item.get("size"); sp && sp->is_int()) sz = sp->i64();
            files.push_back(HubFile{pp->s, sz});
        }
    } else if (ref.provider == HubProvider::ModelScope) {
        const std::string api_url =
            "https://modelscope.cn/api/v1/models/" + ref.repo_id + "/repo/files?Revision=" +
            url_encode_path(rev, true) + "&Recursive=True";
        if (!curl_get_json(api_url, token, api_body, err)) return false;
        moengine::Json root;
        std::string jerr;
        if (!moengine::parse_json(api_body, root, jerr) || !root.is_object()) {
            err = "unexpected ModelScope files JSON: " + jerr;
            return false;
        }
        const moengine::Json* data = root.get("Data");
        const moengine::Json* flist = (data && data->is_object()) ? data->get("Files") : nullptr;
        if (!flist || !flist->is_array()) {
            err = "ModelScope API response missing Data.Files";
            return false;
        }
        for (const auto& item : flist->items) {
            if (!item.is_object()) continue;
            const auto* tp = item.get("Type");
            const auto* pp = item.get("Path");
            if (!tp || !tp->is_string() || tp->s != "blob" || !pp || !pp->is_string()) continue;
            if (!is_wanted_hub_file(pp->s)) continue;
            int64_t sz = 0;
            if (const auto* sp = item.get("Size"); sp && sp->is_int()) sz = sp->i64();
            files.push_back(HubFile{pp->s, sz});
        }
    }

    if (files.empty()) {
        err = "no downloadable checkpoint files found in " + ref.repo_id + "@" + rev;
        return false;
    }

    moengine::log::info("moengine serve", "downloading %zu files for %s@%s (%s) into %s",
                        files.size(), ref.repo_id.c_str(), rev.c_str(),
                        hub_provider_name(ref.provider), target_dir.c_str());

    std::error_code ec;
    const std::filesystem::path base_dir = std::filesystem::weakly_canonical(target_dir, ec);
    if (ec) {
        err = "cannot resolve target directory '" + target_dir.string() + "': " + ec.message();
        return false;
    }
    for (const auto& f : files) {
        const std::filesystem::path dst = std::filesystem::weakly_canonical(target_dir / f.rel_path, ec);
        if (ec) {
            err = "cannot resolve hub file path '" + f.rel_path + "': " + ec.message();
            return false;
        }
        const std::string base_s = base_dir.string();
        const std::string dst_s = dst.string();
        if (dst_s.size() <= base_s.size() || dst_s.compare(0, base_s.size(), base_s) != 0 ||
            dst_s[base_s.size()] != std::filesystem::path::preferred_separator) {
            err = "refusing hub file outside target directory: " + f.rel_path;
            return false;
        }
        std::string dl_url;
        if (ref.provider == HubProvider::HuggingFace) {
            dl_url = "https://huggingface.co/" + ref.repo_id + "/resolve/" + url_encode_path(rev, true) + "/" +
                     url_encode_path(f.rel_path, false);
        } else {
            dl_url = "https://modelscope.cn/api/v1/models/" + ref.repo_id + "/repo?Revision=" +
                     url_encode_path(rev, true) + "&FilePath=" + url_encode_path(f.rel_path, true);
        }
        if (!curl_download_file_atomic(dl_url, token, dst, f.size, err)) {
            return false;
        }
    }

    out_local_path = target_dir.string();
    return validate_safetensors_checkpoint(out_local_path, err);
#endif
}

}  // namespace moengine::program::serve_cpp
