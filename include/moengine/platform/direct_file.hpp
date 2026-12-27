// include/moengine/platform/direct_file.hpp - unbuffered asynchronous file reads.
//
// The n-gram table (26.8 GiB) stays on the SSD and out of the process's memory. A memory map cannot promise that;
// a positional read can. On Linux with liburing one io_uring ring per open file carries the reads (`submit` stages
// an SQE, a blocking eventfd read wakes a waiter), and a pool of blocking O_DIRECT preads stands in when the ring is
// unavailable or refused; either way many reads are in flight and the OS file cache never holds the file.
//
// Contract of every read: offset, length and buffer address are multiples of `alignment()` (4096 here).
// Reads past end of file return the bytes that exist; `Completion::bytes` says how many.
#pragma once

#include <cstdint>
#include <string>

namespace moengine::platform {

struct Completion {
    uint64_t tag = 0;      ///< the caller's tag from `submit`
    uint32_t bytes = 0;    ///< bytes transferred (short only at end of file)
    bool ok = false;
};

class DirectFile {
public:
    /// Which POSIX backend the reads run on. `Auto` takes the io_uring ring when this build and this kernel have
    /// one and leaves the file on the blocking pread pool otherwise; `IoUring` refuses the open when the ring is
    /// unavailable, so a test can tell the two apart and drive both over one file.
    enum class Backend { Auto, ThreadPool, IoUring };

    DirectFile();
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    /// `workers` is 0 for the platform default, or 1..256 issuing threads (the ring's depth is its own). On Linux,
    /// if the file system rejects `O_DIRECT` with `EINVAL` (such as `tmpfs`, `FUSE`, or some `ZFS`/`overlayfs`
    /// mounts), `open` falls back to buffered reads and `bypasses_cache()` returns false.
    /// `mapped_elsewhere`: the process also maps the file or reads it through the file cache. The alignment contract
    /// does not change.
    bool open(const std::string& path, std::string& err, int workers = 0, bool mapped_elsewhere = false,
              Backend backend = Backend::Auto);
    void close();
    bool is_open() const;
    /// Whether the open file is read around the file cache. False when Linux fell back to buffered reads after
    /// `O_DIRECT` returned `EINVAL`.
    bool bypasses_cache() const;
    uint64_t size() const;
    static constexpr uint32_t alignment() { return 4096; }

    /// Queue one read. Returns false (and sets `err`) if the request could not be queued; a queued request
    /// always produces exactly one completion.
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);

    /// Wait for up to `max` completions; returns how many were written to `out`. `timeout_ms` < 0 waits
    /// forever; 0 polls. A `wake()` shows up as one completion with tag `WAKE_TAG`. A read the backend could not
    /// keep in flight completes as `ok == false` with 0 bytes, so a request that was accepted always answers.
    int wait(Completion* out, int max, int timeout_ms);

    /// Make a thread blocked in `wait` return (thread-safe). Hands it newly queued work.
    static constexpr uint64_t WAKE_TAG = ~0ull;
    void wake();

    /// Allocation helpers for aligned read buffers (page-aligned, never touched by the cache manager).
    static void* alloc_aligned(size_t bytes);
    static void free_aligned(void* p);

private:
    bool finish_open(const std::string& path, std::string& err, int workers);
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Monotonic time in microseconds, for latency accounting.
double now_us();

}  // namespace moengine::platform
