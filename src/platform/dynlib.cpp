// src/platform/dynlib.cpp - see include/moengine/platform/dynlib.hpp.
#include "moengine/platform/dynlib.hpp"

#include <algorithm>
#include <string>
#include <vector>

#include "moengine/platform/file.hpp"

#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>

namespace moengine::platform {

DynLib DynLib::open_nvml() {
    DynLib lib;
    lib.h_ = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    return lib;
}

DynLib DynLib::open_app(const std::string& file) { return open_app(file, std::string()); }

DynLib DynLib::open_app(const std::string& file, const std::string& prefer_dir) {
    DynLib lib;
    if (!prefer_dir.empty() && prefer_dir[0] == '/') {
        const std::string full = prefer_dir + (prefer_dir.back() == '/' ? "" : "/") + file;
        lib.h_ = dlopen(full.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (lib.h_ != nullptr) return lib;
    }
    lib.h_ = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    return lib;
}

DynLib DynLib::open_path(const std::string& path, std::string& err) {
    err.clear();
    DynLib lib;
    if (path.empty()) {
        err = "plugin path is empty";
        return lib;
    }
    if (path.find('/') == std::string::npos) {
        err = "plugin path '" + path + "' must be an explicit path containing '/' (no LD_LIBRARY_PATH lookup)";
        return lib;
    }
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) {
        err = "plugin path '" + path + "' does not exist or cannot be stat'd";
        return lib;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "plugin path '" + path + "' is not a regular file";
        return lib;
    }
    (void) dlerror();
    lib.h_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (lib.h_ == nullptr) {
        const char* dl = dlerror();
        err = "failed to load '" + path + "': " + (dl != nullptr ? std::string(dl) : std::string("unknown dlopen error"));
    }
    return lib;
}

std::string DynLib::versioned_name(const char* name, int major) { return "lib" + std::string(name) + ".so." + std::to_string(major); }

std::string DynLib::path() const {
    struct link_map* lm = nullptr;
    if (h_ == nullptr || dlinfo(h_, RTLD_DI_LINKMAP, &lm) != 0 || lm == nullptr || lm->l_name == nullptr) return std::string();
    return lm->l_name;
}

void* DynLib::address(const char* name) const { return h_ == nullptr ? nullptr : dlsym(h_, name); }

void DynLib::reset() { h_ = nullptr; }   // never dlclosed, as before: the management library stays loaded

}  // namespace moengine::platform
