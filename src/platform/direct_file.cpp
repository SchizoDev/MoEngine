// src/platform/direct_file.cpp - see include/moengine/platform/direct_file.hpp.
#include "moengine/platform/direct_file.hpp"

#include "moengine/platform/file.hpp"
#include "moengine/log.hpp"

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(MOENGINE_HAVE_IO_URING)
#include <atomic>
#include <cstdint>
#include <liburing.h>
#include <sys/eventfd.h>
#endif

namespace moengine::platform {

double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

void* DirectFile::alloc_aligned(size_t bytes) {
    void* p = nullptr;
    return posix_memalign(&p, alignment(), bytes) == 0 ? p : nullptr;
}

void DirectFile::free_aligned(void* p) {
    if (p == nullptr) return;
    std::free(p);
}

namespace {
/// A queued read: `submit` only queues it; the pool's threads issue it .  One thread
/// issuing every read would limit the n-gram table's prompt reads to the kernel time per read, while an NVMe
/// drive serves several times that at depth.
struct Pending {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
};

bool valid_workers(int workers, std::string& err) {
    if (workers >= 0 && workers <= 256) return true;
    err = "DirectFile: workers must be 0 (default) or 1..256";
    return false;
}
}  // namespace

// ------------------------------------------------------------------------------------------------ POSIX
// A pool of threads, each doing blocking O_DIRECT preads, so reads run in parallel (the thread count is the queue
// depth). On Linux with liburing the same contract is served by one io_uring ring per open file instead: `submit`
// stages an SQE, a blocking eventfd read is the wake a waiter ends on, and the completions land in the same deque
// the pool fills. `Backend` lets a test drive both over one file and compare their bytes.
struct DirectFile::Impl {
    int fd = -1;
    bool no_buffering = false;
    uint64_t size = 0;
    int pool_workers = 0;                 // what an open starts, or what the pool default is
    Backend backend = Backend::Auto;      // which backend `open` was asked for

#if defined(MOENGINE_HAVE_IO_URING)
    static constexpr uint64_t kWakeData = ~0ull;          // SQE data of the eventfd read a wake() completes
    static constexpr uint64_t kCancelData = ~0ull - 1;    // SQE data of a cancel request's own answer
    static constexpr uint32_t kNoSlot = 0xFFFFFFFFu;      // `staged` entry of the eventfd read
    static constexpr unsigned kRingEntries = 1024;
    static constexpr unsigned kCqEntries = 2048;
    static constexpr unsigned kFlushThreshold = 64;       // staged reads that make submit flush
    static constexpr int kFlushSpins = 64;                // submits that may make no progress before it is broken
    static constexpr int kArmSpins = 1000;                // waits that may look for room to arm before it is broken
    static constexpr int kDrainMs = 5000;                 // a close waits this long for a cancelled read at most

    /// One request in flight. The slot index is the SQE's user_data, so a completion finds it back.
    struct UringSlot {
        uint64_t tag = 0;
        uint64_t offset = 0;
        uint8_t* buffer = nullptr;
        uint32_t length = 0;
        uint32_t total = 0;
        uint32_t retries = 0;
        bool active = false;
    };

    std::atomic<bool> use_uring{false};
    std::mutex efd_mu;                              // guards `efd`: a wake() writes it, a close closes it
    int efd = -1;
    struct io_uring ring{};
    bool ring_ok = false;                           // the ring is initialized and not yet released
    int ring_error = 0;                             // the first non-recoverable submit or wait error
    uint64_t efd_buf = 0;
    bool efd_armed = false;
    bool closing = false;                           // the ring is being released; no new work, no re-arm
    int blocked_waiters = 0;                        // threads inside a kernel wait, with `uring_mu` released
    std::condition_variable cv_ring_idle;           // ... a close waits here until they are back
    std::atomic<uint64_t> pending_wakes{0};
    std::mutex uring_mu;                            // guards every ring field above except the atomics
    std::vector<UringSlot> slots;
    std::vector<uint32_t> free_slots;
    std::deque<uint32_t> staged;                    // one entry per SQE in the SQ ring, oldest first
    std::deque<Completion> ready;                   // completions waiting for a wait()
    bool in_reap = false;                           // a batch of CQEs is being handled: never re-enter
#endif

    // The blocking pread pool: what a Linux build without the ring runs, and the fallback when it is refused.
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    bool stop = false;
    bool pool_running = false;
    std::vector<std::thread> pool;

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            uint32_t total = 0;
            bool ok = true;
            auto* dst = static_cast<uint8_t*>(p.buffer);
            while (total < p.length) {
                const ssize_t got = pread(fd, dst + total, p.length - total, (off_t) (p.offset + total));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    total = 0;
                    break;
                }
                if (got == 0) break;   // end of file
                total += (uint32_t) got;
                if (no_buffering && (total % DirectFile::alignment()) != 0) break;   // unaligned short O_DIRECT read is EOF
            }
            lk.lock();
            // only a waiter that found the list empty is blocked, so only the first completion needs to wake it
            const bool was_empty = done.empty();
            done.push_back(Completion{p.tag, total, ok});
            if (was_empty) cv_done.notify_all();
        }
    }

    bool start_pool(std::string& err) {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (pool_running) return true;
        }
        const int n = pool_workers == 0 ? 256 : pool_workers;   // one blocking read per thread: a drive's rate needs depth
        std::vector<std::thread> started;
        try {
            started.reserve((size_t) n);
            for (int i = 0; i < n; ++i) started.emplace_back([this] { worker(); });
        } catch (const std::exception& e) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (std::thread& t : started) t.join();
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = false;
            }
            err = "DirectFile: cannot start issuing threads: " + std::string(e.what());
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        for (std::thread& t : started) pool.push_back(std::move(t));
        pool_running = true;
        return true;
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread& t : pool) t.join();
        std::lock_guard<std::mutex> lk(mu);
        pool.clear();
        stop = false;
        pool_running = false;
    }

#if defined(MOENGINE_HAVE_IO_URING)
    /// Rings the eventfd: the call is the only thing a wake() does, and it never meets a closed (`-1`) or a reused
    /// descriptor because the close of it holds the same mutex.
    void nudge() {
        std::lock_guard<std::mutex> lk(efd_mu);
        if (efd < 0) return;
        const uint64_t one = 1;
        const ssize_t r = ::write(efd, &one, sizeof one);
        (void) r;
    }

    static struct __kernel_timespec slice_of(std::chrono::nanoseconds d) {
        struct __kernel_timespec ts{};
        ts.tv_sec = (long long) (d.count() / 1000000000LL);
        ts.tv_nsec = (long) (d.count() % 1000000000LL);
        return ts;
    }

    /// The next free SQE, after one submit and one reap of what already finished: the ring only refuses work when
    /// it cannot advance at all.
    struct io_uring_sqe* take_sqe_locked() {
        if (struct io_uring_sqe* sqe = get_sqe_locked()) return sqe;
        reap_locked();
        return get_sqe_locked();
    }

    struct io_uring_sqe* get_sqe_locked() {
        if (ring_error != 0) return nullptr;
        if (struct io_uring_sqe* sqe = io_uring_get_sqe(&ring)) return sqe;
        if (!flush_sq_locked()) return nullptr;
        return io_uring_get_sqe(&ring);
    }

    /// Submits every staged entry. io_uring_sq_ready is the count of what is left, so a partial submit keeps the
    /// rest queued and a failed one never claims them as issued.
    bool flush_sq_locked() {
        if (!ring_ok) return false;
        int stalled = 0;
        while (io_uring_sq_ready(&ring) > 0) {
            const unsigned before = io_uring_sq_ready(&ring);
            const int r = io_uring_submit(&ring);
            if (r < 0) {
                if (r == -EINTR) continue;
                if ((r == -EAGAIN || r == -ENOBUFS || r == -EBUSY) && stalled < kFlushSpins) {
                    ++stalled;
                    reap_locked();   // a full completion queue is what stops a submit; reaping frees it
                    continue;
                }
                ring_error = r;
                return false;
            }
            for (int i = 0; i < r && !staged.empty(); ++i) staged.pop_front();
            if (io_uring_sq_ready(&ring) >= before && ++stalled > kFlushSpins) {
                ring_error = -ENOBUFS;   // no entry moved: waiting longer cannot help
                return false;
            }
        }
        return true;
    }

    /// Takes every completion the ring holds, without waiting. A handler that stages another read must not start a
    /// second batch: the outer batch's pointers are still in use.
    void reap_locked() {
        if (in_reap) return;
        in_reap = true;
        struct io_uring_cqe* cqes[64];
        for (;;) {
            const unsigned got = io_uring_peek_batch_cqe(&ring, cqes, 64);
            if (got == 0) break;
            for (unsigned i = 0; i < got; ++i) handle_cqe_locked(cqes[i]);
        }
        in_reap = false;
    }

    /// Hands the slot its one completion and frees it.
    void finish_locked(uint32_t sidx, uint32_t bytes, bool ok) {
        UringSlot& s = slots[(size_t) sidx];
        const uint64_t tag = s.tag;
        s.active = false;
        free_slots.push_back(sidx);
        ready.push_back(Completion{tag, bytes, ok});
    }

    /// Stages the slot's next read; false when the ring cannot take it (the caller answers the request).
    bool submit_slot_locked(uint32_t sidx) {
        UringSlot& s = slots[(size_t) sidx];
        struct io_uring_sqe* sqe = take_sqe_locked();
        if (sqe == nullptr) return false;
        io_uring_prep_read(sqe, fd, s.buffer + s.total, s.length - s.total, (off_t) (s.offset + s.total));
        io_uring_sqe_set_data64(sqe, (uint64_t) sidx);
        staged.push_back(sidx);
        return true;
    }

    /// Stages the eventfd read a wake() completes. False when the ring has no room for it: a waiter must then not
    /// sleep, or a wake would go unnoticed.
    bool arm_efd_locked() {
        if (efd_armed) return true;
        if (!ring_ok || closing) return false;
        int fd_efd = -1;
        {
            std::lock_guard<std::mutex> lk(efd_mu);
            fd_efd = efd;
        }
        if (fd_efd < 0) return false;
        struct io_uring_sqe* sqe = take_sqe_locked();
        if (sqe == nullptr) return false;
        // Blocking (no EFD_NONBLOCK): the read parks in the kernel until a write, so it neither spins on -EAGAIN nor
        // costs a completion per poll.
        io_uring_prep_read(sqe, fd_efd, &efd_buf, sizeof efd_buf, 0);
        io_uring_sqe_set_data64(sqe, kWakeData);
        staged.push_back(kNoSlot);
        efd_armed = true;
        return true;
    }

    void handle_cqe_locked(struct io_uring_cqe* cqe) {
        const uint64_t data = io_uring_cqe_get_data64(cqe);
        const int res = cqe->res;
        io_uring_cqe_seen(&ring, cqe);
        if (data == kWakeData) {
            efd_armed = false;
            if (closing) return;
            // The eventfd read blocks, so only the wake channel itself can fail it.
            if (res < 0) ring_error = res;
            else (void) arm_efd_locked();   // a full queue is flushed at the top of the wait
            return;
        }
        if (data == kCancelData) return;   // an answer about a cancel, not a request
        const uint32_t sidx = (uint32_t) data;
        if (sidx >= slots.size() || !slots[(size_t) sidx].active) return;
        UringSlot& s = slots[(size_t) sidx];
        if (res == -EINTR || res == -EAGAIN) {
            if (closing || ++s.retries > kFlushSpins || !submit_slot_locked(sidx)) finish_locked(sidx, 0, false);
            return;
        }
        if (res < 0) {
            finish_locked(sidx, 0, false);
            return;
        }
        if (res == 0) {   // end of file
            finish_locked(sidx, s.total, true);
            return;
        }
        s.total += (uint32_t) res;
        if (s.total >= s.length || (no_buffering && (s.total % DirectFile::alignment()) != 0)) {
            finish_locked(sidx, s.total, true);
        } else if (closing || !submit_slot_locked(sidx)) {
            finish_locked(sidx, 0, false);
        }
    }

    bool has_active_locked() const {
        for (const UringSlot& s : slots)
            if (s.active) return true;
        return false;
    }

    /// Fails the slots whose SQE never reached the kernel: nothing will ever answer them.
    void fail_staged_locked() {
        bool wake_dropped = false;
        for (const uint32_t id : staged) {
            if (id == kNoSlot) {
                wake_dropped = true;   // the eventfd read never reached the kernel either
            } else if (id < slots.size() && slots[(size_t) id].active) {
                finish_locked(id, 0, false);
            }
        }
        staged.clear();   // those entries are dropped with the ring; io_uring_queue_exit never submits them
        if (wake_dropped) efd_armed = false;
    }

    /// Cancels what the kernel holds and reaps until every request is answered, so no read can still be writing
    /// into a caller's buffer when the ring is released. Bounded: a read the device never answers must not hang a
    /// close, and the slots left are reported as failed.
    void drain_locked() {
        if (!flush_sq_locked()) fail_staged_locked();
        if (io_uring_sq_ready(&ring) == 0) {
            for (uint32_t i = 0; i < slots.size(); ++i) {
                if (!slots[i].active) continue;
                struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                if (sqe == nullptr) break;
                io_uring_prep_cancel(sqe, (void*) (uintptr_t) (uint64_t) i, 0);
                io_uring_sqe_set_data64(sqe, kCancelData);
            }
            (void) io_uring_submit(&ring);   // a cancel that did not land is a read that runs on, which the deadline allows
        }
        nudge();   // the armed eventfd read answers a write, so teardown never leaves one parked in the kernel
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kDrainMs);
        while (has_active_locked() || efd_armed) {
            struct io_uring_cqe* cqe = nullptr;
            struct __kernel_timespec ts = slice_of(std::chrono::milliseconds(50));
            const int r = io_uring_wait_cqe_timeout(&ring, &cqe, &ts);
            if (r == 0 && cqe != nullptr) {
                handle_cqe_locked(cqe);
                (void) flush_sq_locked();
                continue;
            }
            if (r == -EINTR || r == -ETIME) {
                if (std::chrono::steady_clock::now() >= deadline) break;
                continue;
            }
            break;
        }
        size_t left = 0;
        for (const UringSlot& s : slots)
            if (s.active) ++left;
        if (left > 0 || efd_armed)
            moengine::log::error("moengine platform", "DirectFile: %zu read(s) did not answer a cancel in %d ms", left, kDrainMs);
        for (uint32_t i = 0; i < slots.size(); ++i)
            if (slots[i].active) finish_locked(i, 0, false);
    }

    /// Releases the ring's kernel resources. `ready` keeps the completions it already holds.
    void teardown_locked() {
        if (ring_ok) io_uring_queue_exit(&ring);
        ring_ok = false;
        {
            std::lock_guard<std::mutex> lk(efd_mu);
            if (efd >= 0) ::close(efd);
            efd = -1;
        }
        efd_armed = false;
        closing = false;
        ring_error = 0;
        pending_wakes.store(0, std::memory_order_relaxed);
        slots.clear();
        free_slots.clear();
        staged.clear();
        use_uring.store(false, std::memory_order_release);
    }

    /// The ring cannot be used any more: no waiter is left in the kernel, every request is answered (cancelled or
    /// failed), then the ring is released. Called with the lock; leaves `use_uring` false.
    void retire_locked(std::unique_lock<std::mutex>& lk) {
        if (!ring_ok) {
            use_uring.store(false, std::memory_order_release);
            return;
        }
        const int error = ring_error;
        closing = true;
        nudge();                                       // a waiter blocked on the eventfd read answers at once
        cv_ring_idle.wait(lk, [&] { return blocked_waiters == 0; });
        drain_locked();
        teardown_locked();
        if (error != 0)
            moengine::log::warn("moengine platform", "DirectFile: the io_uring ring failed (%d); this file now refuses reads", error);
    }

    /// Opens the ring and its eventfd. False when this kernel or its sandbox refuses io_uring; the caller then
    /// leaves the file on the thread pool.
    bool init_uring() {
        const int fd_efd = ::eventfd(0, EFD_CLOEXEC);
        if (fd_efd < 0) return false;
        struct io_uring_params params{};
        params.flags = IORING_SETUP_CQSIZE;
        params.cq_entries = kCqEntries;
        int r = io_uring_queue_init_params(kRingEntries, &ring, &params);
        if (r == -EINVAL || r == -ENOSYS) r = io_uring_queue_init(kRingEntries, &ring, 0);   // no CQSIZE here
        if (r < 0) {
            ::close(fd_efd);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(efd_mu);
            efd = fd_efd;
        }
        ring_ok = true;
        ring_error = 0;
        efd_armed = false;
        closing = false;
        pending_wakes.store(0, std::memory_order_relaxed);
        slots.clear();
        free_slots.clear();
        staged.clear();
        ready.clear();
        std::unique_lock<std::mutex> lk(uring_mu);
        if (!arm_efd_locked() || !flush_sq_locked()) {
            teardown_locked();
            return false;
        }
        use_uring.store(true, std::memory_order_release);
        return true;
    }

    /// Stages one read of `length` bytes. False when the ring could not take it, so the request was never queued.
    bool submit_uring(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
        std::unique_lock<std::mutex> lk(uring_mu);
        if (!use_uring.load(std::memory_order_relaxed) || closing) {
            err = "DirectFile: the io ring is closed";
            return false;
        }
        uint32_t sidx;
        if (!free_slots.empty()) {
            sidx = free_slots.back();
            free_slots.pop_back();
        } else {
            sidx = (uint32_t) slots.size();
            slots.emplace_back();
        }
        UringSlot& s = slots[(size_t) sidx];
        s = UringSlot{tag, offset, static_cast<uint8_t*>(buffer), length, 0, 0, true};
        struct io_uring_sqe* sqe = take_sqe_locked();
        if (sqe != nullptr) {
            io_uring_prep_read(sqe, fd, s.buffer, s.length, (off_t) s.offset);
            io_uring_sqe_set_data64(sqe, (uint64_t) sidx);
            staged.push_back(sidx);
            if (io_uring_sq_ready(&ring) >= kFlushThreshold && !flush_sq_locked()) sqe = nullptr;
        }
        if (sqe == nullptr) {
            s.active = false;
            free_slots.push_back(sidx);
            if (ring_error != 0) {
                err = "DirectFile: the io ring cannot take another read (" + std::to_string(ring_error) + ")";
                retire_locked(lk);   // its staged reads never left the process; the ring goes away
            } else {
                err = "DirectFile: the submission queue is full";
            }
            return false;
        }
        return true;
    }

    /// Moves finished reads and wakes into `out`.
    int take_ready_locked(Completion* out, int max) {
        int n = 0;
        while (n < max && !ready.empty()) {
            out[n++] = ready.front();
            ready.pop_front();
        }
        while (n < max) {
            uint64_t w = pending_wakes.load(std::memory_order_acquire);
            if (w == 0) break;
            if (pending_wakes.compare_exchange_weak(w, w - 1, std::memory_order_acq_rel)) out[n++] = Completion{WAKE_TAG, 0, true};
        }
        return n;
    }

    /// Waits for up to `max` completions. The kernel wait runs with `uring_mu` released (a waiter counts itself in
    /// `blocked_waiters`, which a close waits out), and an unarmed wait never sleeps longer than a slice: a wake
    /// that cannot be armed must not go unnoticed.
    int wait_uring(Completion* out, int max, int timeout_ms) {
        using clock = std::chrono::steady_clock;
        const bool timed = timeout_ms >= 0;
        const clock::time_point deadline = timed ? clock::now() + std::chrono::milliseconds(timeout_ms) : clock::time_point{};
        int stalls = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(uring_mu);
            if (closing || !ring_ok) return 0;   // a retire took the ring while this thread waited for it
            reap_locked();
            const bool flushed = flush_sq_locked();
            const int n = take_ready_locked(out, max);
            if (n > 0) return n;
            if (!flushed) {
                retire_locked(lk);
                return take_ready_locked(out, max);
            }
            if (timeout_ms == 0) return 0;
            const bool armed = arm_efd_locked() && io_uring_sq_ready(&ring) == 0;
            if (armed) {
                stalls = 0;
            } else if (++stalls > kArmSpins) {
                ring_error = -ENOBUFS;   // the ring cannot even take the wake read: it has to go
                retire_locked(lk);
                return take_ready_locked(out, max);
            }
            std::chrono::nanoseconds slice = std::chrono::milliseconds(1);
            if (timed) {
                const auto left = deadline - clock::now();
                if (left <= clock::duration::zero()) return 0;
                if (armed && left > slice) slice = std::chrono::duration_cast<std::chrono::nanoseconds>(left);
            } else if (armed) {
                slice = std::chrono::nanoseconds::max();   // armed: a wake, a cancel or a close ends it
            }
            ++blocked_waiters;
            lk.unlock();
            struct io_uring_cqe* cqe = nullptr;
            int r;
            if (slice == std::chrono::nanoseconds::max()) {
                r = io_uring_wait_cqe(&ring, &cqe);
            } else {
                struct __kernel_timespec ts = slice_of(slice);
                r = io_uring_wait_cqe_timeout(&ring, &cqe, &ts);
            }
            lk.lock();
            if (--blocked_waiters == 0) cv_ring_idle.notify_all();
            if (closing) return 0;
            if (r == 0) {
                if (cqe != nullptr) handle_cqe_locked(cqe);
                continue;
            }
            if (r == -ETIME || r == -EINTR || r == -EAGAIN) continue;   // a timeout is not a failure
            ring_error = r;   // anything else is the ring failing, not the deadline
            retire_locked(lk);
            return take_ready_locked(out, max);
        }
    }
#endif

    /// Stops the ring, if one is open; called before the file is closed, since its reads still need the fd.
    void close_uring() {
#if defined(MOENGINE_HAVE_IO_URING)
        std::unique_lock<std::mutex> lk(uring_mu);
        if (!use_uring.load(std::memory_order_acquire)) return;
        closing = true;
        nudge();
        cv_ring_idle.wait(lk, [&] { return blocked_waiters == 0; });
        drain_locked();
        teardown_locked();
        ready.clear();
#endif
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { close(); delete impl_; }

bool DirectFile::open(const std::string& path, std::string& err, int workers, bool mapped_elsewhere, Backend backend) {
    close();
    if (!valid_workers(workers, err)) return false;
    (void) mapped_elsewhere;   // a mapping of the file does not hold up O_DIRECT reads of it here
    impl_->backend = backend;
    impl_->pool_workers = workers;
    impl_->no_buffering = true;
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (impl_->fd < 0 && errno == EINVAL) {
        // File systems without O_DIRECT (such as tmpfs, FUSE, or some ZFS/overlayfs mounts) return EINVAL: fall back
        // to buffered reads and report bypasses_cache() == false.
        impl_->no_buffering = false;
        impl_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (impl_->fd < 0) {
        impl_->no_buffering = false;
        err = "DirectFile: cannot open " + path;
        return false;
    }
    return finish_open(path, err, workers);
}

bool DirectFile::finish_open(const std::string& path, std::string& err, int workers) {
    struct stat st;
    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size = (uint64_t) st.st_size;
    impl_->pool_workers = workers == 0 ? 256 : workers;   // one blocking read per thread: a drive's full rate needs depth
#if defined(MOENGINE_HAVE_IO_URING)
    if (impl_->backend != Backend::ThreadPool && impl_->init_uring()) return true;
#endif
    if (impl_->backend == Backend::IoUring) {
        err = "DirectFile: io_uring is unavailable for " + path;
        close();
        return false;
    }
    if (!impl_->start_pool(err)) {
        close();
        return false;
    }
    return true;
}

void DirectFile::close() {
    impl_->close_uring();   // before the fd goes: its reads still need it
    impl_->stop_pool();
    if (impl_->fd >= 0) ::close(impl_->fd);
    impl_->fd = -1;
    impl_->no_buffering = false;
    impl_->size = 0;
    impl_->backend = Backend::Auto;
#if defined(MOENGINE_HAVE_IO_URING)
    impl_->ready.clear();
    impl_->pending_wakes.store(0, std::memory_order_relaxed);
#endif
    impl_->done.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->fd >= 0; }
bool DirectFile::bypasses_cache() const { return is_open() && impl_->no_buffering; }
uint64_t DirectFile::size() const { return impl_->size; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    if (offset % alignment() || length % alignment() || ((uintptr_t) buffer) % alignment() || length == 0) {
        err = "DirectFile: unaligned request";
        return false;
    }
#if defined(MOENGINE_HAVE_IO_URING)
    if (impl_->use_uring.load(std::memory_order_acquire)) return impl_->submit_uring(offset, buffer, length, tag, err);
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (!impl_->pool_running) {   // the ring failed: no reader is left to answer a queued request
            err = "DirectFile: the reads of this file have stopped";
            return false;
        }
        impl_->queue.push_back(Pending{offset, buffer, length, tag});
    }
    impl_->cv_work.notify_one();
    return true;
}

void DirectFile::wake() {
#if defined(MOENGINE_HAVE_IO_URING)
    if (impl_->use_uring.load(std::memory_order_acquire)) {
        impl_->pending_wakes.fetch_add(1, std::memory_order_release);
        impl_->nudge();   // the eventfd, under its own lock: never a closed or a reused descriptor
        return;
    }
#endif
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->pool_running) return;
    impl_->done.push_back(Completion{WAKE_TAG, 0, true});
    impl_->cv_done.notify_all();
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (max <= 0 || !is_open()) return 0;
#if defined(MOENGINE_HAVE_IO_URING)
    if (impl_->use_uring.load(std::memory_order_acquire)) return impl_->wait_uring(out, max, timeout_ms);
    {   // a ring that retired left its answers behind: hand them out before the pool (which has none) is asked
        std::lock_guard<std::mutex> lk(impl_->uring_mu);
        const int left = impl_->take_ready_locked(out, max);
        if (left > 0) return left;
    }
#endif
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->done.empty() && timeout_ms != 0 && impl_->pool_running) {
        auto ready = [&] { return !impl_->done.empty(); };
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    while (n < max && !impl_->done.empty()) {
        out[n++] = impl_->done.front();
        impl_->done.pop_front();
    }
    return n;
}

}  // namespace moengine::platform
