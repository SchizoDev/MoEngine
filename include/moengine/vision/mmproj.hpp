// moengine/vision/mmproj.hpp - the vision projector file (GGUF, architecture "clip"): hyper-parameters and tensors.
//
// Opened read-only and mapped; tensor data stays in the mapping.  Only the layout the Qwen3-VL style encoder uses
// is checked, and a file that does not match is refused with the reason.
#pragma once

#include "moengine/core/model_file.hpp"
#include "moengine/platform/mapped_file.hpp"

#include <climits>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace moengine::vision {

struct TensorRef {
    std::string name;
    uint32_t type = 0;               ///< ggml type id: 0 F32, 1 F16, 8 Q8_0, 30 BF16
    std::vector<int64_t> ne;         ///< ggml order: ne[0] is the contiguous axis
    const void* data = nullptr;
    size_t bytes = 0;
    int64_t elems() const {
        int64_t n = 1;
        for (int64_t d : ne) {
            if (d <= 0 || n > INT64_MAX / d) return 0;
            n *= d;
        }
        return n;
    }
};

struct Hparams {
    int image_size = 0, patch = 0, embd = 0, ffn = 0, layers = 0, heads = 0, merge = 0, proj = 0;
    int min_pixels = 0;   ///< smallest input area in pixels, when the file states one
    float eps = 0.f;
    float rope_theta = 0.f;   ///< the rotary base, when the file states one (clip.vision.rope.freq_base)
    float mean[3] = {0, 0, 0}, std[3] = {1, 1, 1};
};

class Mmproj {
public:
    Mmproj() = default;
    ~Mmproj();
    Mmproj(const Mmproj&) = delete;
    Mmproj& operator=(const Mmproj&) = delete;

    /// Reads the projector GGUF at `range` in place (a whole file, the `vision/mmproj` section of a model pack, or a
    /// `FileRange::of_memory` span sliced directly from host memory with no file I/O; a file is mapped when the file
    /// system refuses unbuffered reads), parses the header and checks it is the `projector` type.  False with `err`
    /// otherwise.
    bool open(const core::FileRange& range, std::string& err, const char* projector = "qwen3vl_merger");

    /// Drops the file's bytes: tensor pointers are invalid afterwards, hp() stays.  For callers that copied the weights.
    void release();

    const Hparams& hp() const { return hp_; }
    /// The `projector` the file was opened as (the name its model asked for).
    const std::string& projector() const { return projector_; }
    /// A tensor by name; null when absent.
    const TensorRef* find(const std::string& name) const;
    /// A required tensor of the given type and element count (ne product); null with `err` set otherwise.
    const TensorRef* need(const std::string& name, uint32_t type, int64_t elems, std::string& err) const;

private:
    void* map_ = nullptr;
    platform::MappedFile mapping_;   ///< the file's view, when `map_` is one
    bool mapped_ = false;   ///< `map_` is a file mapping (else allocated memory the file was read into)
    const uint8_t* borrowed_ = nullptr;   ///< a `FileRange::of_memory` span (caller-owned; never freed here)
    size_t borrowed_bytes_ = 0;
    size_t size_ = 0;
    Hparams hp_;
    std::string projector_;
    std::map<std::string, TensorRef> tensors_;
};

}  // namespace moengine::vision
