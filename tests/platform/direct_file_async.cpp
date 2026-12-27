#include "moengine/platform/direct_file.hpp"
#include "moengine/platform/file.hpp"
#include "moengine/platform/mapped_file.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <unistd.h>
using moengine::platform::DirectFile;
using moengine::platform::Completion;

static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
struct FileCloser { void operator()(std::FILE* f) const { std::fclose(f); } };

/// Reports a call that names its own failure. Handing `error.c_str()` straight to `check` would read the string
/// before the call that fills it, and that write can move the buffer, so the message is taken after it returned.
static void call_ok(bool ok, const std::string& error, const char* what) {
    if (!ok) throw std::runtime_error(error.empty() ? std::string(what) + ": failed" : error);
}

/// A path no other run of this test holds. mkstemp is POSIX; a name unique to this process and this call is what
/// the test needs. The build directory is where CMake points it, since a temporary directory is not always
/// writable for a test run from a build tree.
static std::string temp_path() {
#if defined(MOENGINE_TEST_TMPDIR)
    const std::string base = MOENGINE_TEST_TMPDIR;
#else
    const std::string base = "/tmp";
#endif
    const unsigned long owner = (unsigned long) getpid();
    static std::atomic<unsigned> seq{0};
    return base + "/moengine-direct-test-" + std::to_string(owner) + "-" + std::to_string(seq++) + ".bin";
}

/// A test file of `page_count` alignment-sized pages and an aligned buffer with spare pages for reads that start
/// past the end of it. Both are released whichever way the test leaves.
struct Fixture {
    static constexpr unsigned spare = 8;
    std::string name;
    void* memory = nullptr;
    unsigned page_count = 0;

    Fixture(unsigned pages, char value) : page_count(pages) {
        const uint32_t page = DirectFile::alignment();
        name = temp_path();
        std::ofstream f(name, std::ios::binary);
        const std::string content((size_t) page_count * page, value);
        f.write(content.data(), (std::streamsize) content.size());
        check(f.is_open() && (bool) f, ("cannot write the test file to " + name).c_str());
        memory = DirectFile::alloc_aligned((size_t) (page_count + spare) * page);
        check(memory != nullptr, "buffer allocation");
    }
    ~Fixture() {
        DirectFile::free_aligned(memory);
        std::remove(name.c_str());
    }
    /// Page `i` of the buffer. Pages at or past `page_count` are scratch for reads beyond the end of the file, so
    /// a write that belongs to no completion cannot be mistaken for the data a real read must have left.
    char* at(size_t i) const { return static_cast<char*>(memory) + i * DirectFile::alignment(); }
};

/// Two opens of one file with a bounded issuing pool: reads stay positional, stay on the open that queued them,
/// and a close leaves neither an in-flight read nor a completion behind.
static void test_bounded_opens() {
    using namespace moengine::platform;
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 12;
    Fixture fx(pages, 0);
    {
        std::ofstream output(fx.name, std::ios::binary | std::ios::trunc);
        for (unsigned i = 0; i < pages; ++i) {
            const std::string content(page, (char) ('a' + i));
            output.write(content.data(), content.size());
        }
        check((bool) output, "cannot write the test contents");
    }
    DirectFile first, second;
    std::string error;
    call_ok(first.open(fx.name, error, 1), error, "open with one worker");
    call_ok(second.open(fx.name, error, 2), error, "open with two workers");
    check(first.size() == (uint64_t) pages * page && second.size() == first.size(), "size mismatch");
    // More outstanding requests than either pool has workers, at descending offsets: an open that shared a file
    // position shows up as the data of another tag, a pool that serialized as a completion that never comes.
    for (unsigned i = 0; i < pages; ++i) {
        DirectFile& f = i % 2 ? second : first;
        call_ok(f.submit((uint64_t) (pages - 1 - i) * page, fx.at(i), page, i, error), error, "submit");
    }
    std::vector<bool> seen(pages, false);
    for (DirectFile* f : {&first, &second}) {
        unsigned received = 0;
        while (received < pages / 2) {
            Completion batch[3];
            const int n = f->wait(batch, 3, 5000);
            check(n > 0, "completion timed out");
            for (int j = 0; j < n; ++j) {
                const auto& c = batch[j];
                check(c.tag < pages && !seen[c.tag], "completion repeated or wrong");
                check(c.ok && c.bytes == page, "completion failed");
                check((c.tag % 2 == 0) == (f == &first), "completion reached the wrong open");
                seen[c.tag] = true;
                ++received;
                for (unsigned k = 0; k < page; ++k)
                    check(fx.at(c.tag)[k] == (char) ('a' + pages - 1 - c.tag), "data mismatch");
            }
        }
    }
    // The expert source reads the pack through its own handle at the same time; these reads must not move it.
    std::unique_ptr<std::FILE, FileCloser> plain(open_file_utf8(fx.name, "rb"));
    check(plain != nullptr, "cannot open the file for positional reads");
    check(fseek64(plain.get(), page + 23) == 0, "cannot position the positional reader");
    call_ok(first.submit(0, fx.at(0), page, 100, error), error, "submit beside a positional reader");
    Completion c;
    check(first.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 100 && c.bytes == page && fx.at(0)[0] == 'a',
          "read beside a positional reader failed");
    check(std::ftell(plain.get()) == (long) page + 23, "the reads moved the positional reader");
    plain.reset();
    call_ok(second.submit(0, fx.at(1), page, 101, error), error, "read after the other handle closed");
    check(second.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 101 && c.bytes == page && fx.at(1)[0] == 'a',
          "closing the other handle invalidated this open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(second.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit before drain");
    second.close();
    std::memset(fx.memory, 0, (size_t) pages * page);
    call_ok(second.open(fx.name, error, 1), error, "reopen");
    check(second.wait(&c, 1, 0) == 0, "close left stale completions");
    call_ok(second.submit((pages - 1) * page, fx.at(0), page, 200, error), error, "reopened submit");
    check(second.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 200 && c.bytes == page && fx.at(0)[0] == 'l',
          "reopened read returned incorrect data");
    second.close();
    check(!second.submit(0, fx.at(0), page, 0, error), "closed file accepted a read that cannot complete");
    check(!second.open("moengine-direct-test-no-such-file.bin", error, 1) && !second.is_open(),
          "open of a missing file accepted");
    check(!second.open(fx.name, error, -1) && !second.is_open(), "negative worker count accepted");
    check(!second.open(fx.name, error, 257) && !second.is_open(), "excessive worker count accepted");
}

/// A file the process also maps and reads through a cached descriptor, read with either open: every read completes
/// once with the file's bytes, including the short last page and reads past the end.
static void test_mapped_elsewhere() {
    using namespace moengine::platform;
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 40, tail = 123, past_end = 4;
    Fixture fx(pages + 1, 0);
    {
        std::ofstream output(fx.name, std::ios::binary | std::ios::trunc);
        for (unsigned i = 0; i < pages; ++i) {
            const std::string content(page, (char) ('A' + i % 26));
            output.write(content.data(), content.size());
        }
        const std::string last(tail, 'z');
        output.write(last.data(), last.size());
        check((bool) output, "cannot write the test contents");
    }
    const uint64_t file_bytes = (uint64_t) pages * page + tail;
    // The other users: a view whose pages are touched, and a cached descriptor that has read and stays open.
    std::string why;
    std::optional<MappedFile> view = MappedFile::open_ro(fx.name, &why);
    check(view.has_value() && view->size() == file_bytes, "cannot map the test file");
    unsigned sum = 0;
    for (uint64_t i = 0; i < file_bytes; i += page) sum += view->data()[i];
    check(sum > 0, "the mapped view reads as zeros");
    struct Fd { int fd; ~Fd() { close_fd(fd); } } cached{open_fd_utf8(fx.name)};
    check(cached.fd >= 0, "cannot open a cached descriptor");
    char head[64];
    check(pread_all(cached.fd, head, sizeof head, page + 5) && head[0] == 'B', "the cached read failed");
    for (bool mapped : {false, true}) {
        DirectFile f;
        std::string error;
        call_ok(f.open(fx.name, error, 2, mapped), error, "open beside a mapping");
        check(f.size() == file_bytes, "size mismatch beside a mapping");
        const unsigned reads = pages + 1 + past_end;   // the short last page, whole pages, then past the end
        std::memset(fx.memory, 0, (size_t) reads * page);
        for (unsigned i = 0; i < reads; ++i) {
            const unsigned at = i <= pages ? pages - i : pages + 1 + (i - pages);
            call_ok(f.submit((uint64_t) at * page, fx.at(i), page, i, error), error, "submit beside a mapping");
        }
        std::vector<bool> seen(reads, false);
        unsigned received = 0;
        while (received < reads) {
            Completion batch[8];
            const int n = f.wait(batch, 8, 5000);
            check(n > 0, "completion timed out beside a mapping");
            for (int j = 0; j < n; ++j) {
                const Completion& c = batch[j];
                check(c.tag < reads && !seen[c.tag], "completion repeated or wrong beside a mapping");
                seen[c.tag] = true;
                ++received;
                check(c.ok, "read failed beside a mapping");
                if (c.tag == 0) {
                    check(c.bytes == tail && fx.at(0)[0] == 'z' && fx.at(0)[tail - 1] == 'z', "short last page wrong");
                } else if (c.tag <= pages) {
                    const char want = (char) ('A' + (pages - c.tag) % 26);
                    check(c.bytes == page && fx.at(c.tag)[0] == want && fx.at(c.tag)[page - 1] == want,
                          "page data wrong beside a mapping");
                } else {
                    check(c.bytes == 0, "a read past the end returned bytes");
                }
            }
        }
        Completion extra;
        check(f.wait(&extra, 1, 0) == 0, "extra completion beside a mapping");
        f.close();
    }
    check(view->data()[file_bytes - 1] == 'z', "the view changed under the reads");
}

/// `close` must not return while a read can still write: a caller that abandons a prefill releases its buffers as
/// soon as close returns. No read here is ever waited on, so all of them are still queued or in flight when close
/// runs.
static void test_close_with_reads_in_flight() {
    const uint32_t page = DirectFile::alignment();
    const unsigned pages = 128;   // more than the issuers can have finished by the time close runs
    Fixture fx(pages, 'x');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit");
    f.close();
    check(!f.is_open(), "close left the file open");
    // No write, late completion or otherwise, may land in the caller's buffer once close has returned.
    std::memset(fx.memory, 0, (size_t) pages * page);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    for (unsigned i = 0; i < pages; ++i)
        check(fx.at(i)[0] == 0 && fx.at(i)[page - 1] == 0, "a read wrote into the buffer after close");
    // close() reaped the requests back into the free list, so these cycles reuse them: a request handed out
    // twice would put two reads on one OVERLAPPED and lose or repeat a completion.
    for (int cycle = 0; cycle < 3; ++cycle) {
        call_ok(f.open(fx.name, error), error, "reopen");
        for (unsigned i = 0; i < pages; ++i)
            call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit after reopen");
        std::vector<bool> seen(pages, false);
        unsigned got = 0;
        while (got < pages) {
            Completion c[16];
            const int n = f.wait(c, 16, 1000);
            check(n > 0, "completion timeout after reopen");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < pages && !seen[c[i].tag], "wrong or repeated completion after reopen");
                seen[c[i].tag] = true; ++got;
                check(c[i].ok && c[i].bytes == page, "incorrect completion after reopen");
                check(fx.at(c[i].tag)[0] == 'x' && fx.at(c[i].tag)[page - 1] == 'x', "read data mismatch after reopen");
            }
        }
        f.close();
        Completion extra;
        check(f.wait(&extra, 1, 0) == 0, "stale completion after close");
    }
}

/// Hand the completions of a mixed workload through an array of `max` slots followed by guard slots: nothing may
/// be written outside the slots, every completion arrives exactly once, and the caller sees only the wakes it
/// asked for, never the nudge left behind by a read that finished inside the backend.
static void test_wait_bounds_and_wakes(unsigned max) {
    const uint32_t page = DirectFile::alignment();
    const unsigned pages = 24, past_end = Fixture::spare, wakes = 3;
    Fixture fx(pages, 'y');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit");
    // Reads starting past the end of the file finish inside the backend rather than as a packet of their own, and
    // each still owes exactly one completion.
    const uint64_t eof_tag = 900;
    for (unsigned i = 0; i < past_end; ++i)
        call_ok(f.submit((uint64_t) (pages + 4 + i) * page, fx.at(pages + i), page, eof_tag + i, error),
                error, "submit past the end of the file");
    for (unsigned i = 0; i < wakes; ++i) f.wake();

    constexpr unsigned slots = 32;
    Completion buf[slots];
    std::vector<bool> seen(pages, false), seen_end(past_end, false);
    unsigned real = 0, ended = 0, woken = 0, empty = 0;
    while (real < pages || ended < past_end || woken < wakes) {
        for (unsigned i = 0; i < slots; ++i) buf[i] = Completion{};
        const int n = f.wait(buf, (int) max, 1000);
        check(n >= 0 && n <= (int) max, "wait returned more completions than max");
        for (unsigned i = max; i < slots; ++i)
            check(buf[i].tag == 0 && buf[i].bytes == 0 && !buf[i].ok, "wait wrote past max");
        if (n == 0) ++empty; else empty = 0;
        check(empty < 10, "wait stopped making progress");
        for (int i = 0; i < n; ++i) {
            if (buf[i].tag == DirectFile::WAKE_TAG) {
                check(buf[i].ok && buf[i].bytes == 0, "a wake completion is wrong");
                ++woken;
                continue;
            }
            if (buf[i].tag >= eof_tag && buf[i].tag < eof_tag + past_end) {
                check(!seen_end[buf[i].tag - eof_tag], "a read past the end completed twice");
                seen_end[buf[i].tag - eof_tag] = true; ++ended;
                continue;
            }
            check(buf[i].tag < pages && !seen[buf[i].tag], "wrong or repeated completion");
            seen[buf[i].tag] = true; ++real;
            check(buf[i].ok && buf[i].bytes == page, "incorrect read completion");
            check(fx.at(buf[i].tag)[0] == 'y' && fx.at(buf[i].tag)[page - 1] == 'y', "read data mismatch");
        }
    }
    check(woken == wakes, "a wake was lost or an internal nudge reached the caller");
    check(ended == past_end, "a read past the end of the file did not complete exactly once");
    Completion extra;
    check(f.wait(&extra, 1, 0) == 0, "extra completion after every one was returned");
    f.close();
}

// --------------------------------------------------------------------------------- Linux stress tests
/// Runs `body` on its own thread and fails the run when it has not returned within `seconds`: a backend that
/// strands a request, or a wake that never arrives, must fail the test instead of hanging CI.
static void run_with_watchdog(const char* what, int seconds, const std::function<void()>& body) {
    std::exception_ptr failure;
    std::atomic<bool> done{false};
    std::thread t([&] {
        try {
            body();
        } catch (...) {
            failure = std::current_exception();
        }
        done.store(true, std::memory_order_release);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!done.load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            std::cout << "direct_file_async: " << what << " did not finish within " << seconds << " s\n";
            std::cout.flush();
            std::_Exit(1);   // wedged: joining the thread would wait for good
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    t.join();
    if (failure) std::rethrow_exception(failure);
}

/// close() while reads are still queued or in flight: the ring cancels what it holds (a cancelled read is one of the
/// backend's error CQEs) and reaps every answer before returning, so no read writes into the caller's buffer after
/// close, a closed file takes no work, and a reopen serves reads again.
static void test_close_under_active_reads() {
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 512;
    Fixture fx(pages, 'c');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit");
    f.close();
    check(!f.is_open(), "close left the file open");
    // No write, late completion or otherwise, may land in the caller's buffer once close has returned.
    std::memset(fx.memory, 0, (size_t) pages * page);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    for (unsigned i = 0; i < pages; ++i)
        check(fx.at(i)[0] == 0 && fx.at(i)[page - 1] == 0, "a read wrote into the buffer after close");
    check(!f.submit(0, fx.at(0), page, 0, error), "a closed file accepted a read");
    Completion c;
    check(f.wait(&c, 1, 0) == 0, "a closed file answered a wait");
    for (int cycle = 0; cycle < 2; ++cycle) {
        call_ok(f.open(fx.name, error), error, "reopen");
        call_ok(f.submit((uint64_t) (pages - 1) * page, fx.at(0), page, 7, error), error, "submit after reopen");
        check(f.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 7 && c.bytes == page && fx.at(0)[0] == 'c',
              "a read after reopen failed");
        f.close();
    }
}

/// A burst of reads submitted without a single wait in between: more requests are outstanding than the ring holds
/// entries, so the backend has to flush, reuse slots and keep every request accounted for while it goes.
static void test_burst_of_reads() {
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 1024;
    Fixture fx(pages, 'b');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit");
    std::vector<bool> seen(pages, false);
    unsigned got = 0;
    while (got < pages) {
        Completion batch[64];
        const int n = f.wait(batch, 64, 5000);
        check(n > 0, "a read of the burst never completed");
        for (int i = 0; i < n; ++i) {
            const Completion& c = batch[i];
            check(c.tag < pages && !seen[c.tag], "wrong or repeated completion in the burst");
            seen[c.tag] = true;
            ++got;
            check(c.ok && c.bytes == page, "incorrect completion in the burst");
            check(fx.at(c.tag)[0] == 'b' && fx.at(c.tag)[page - 1] == 'b', "burst read data mismatch");
        }
    }
    Completion extra;
    check(f.wait(&extra, 1, 0) == 0, "a burst completion was repeated");
    f.close();
}

/// More requests in flight than the ring and its completion queue hold, with nothing reaped while they go out: the
/// backlog has to drain, the completions must not be dropped, and the watchdog fails the run rather than hang it.
static void test_ring_overflow() {
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 2560;   // past both the ring's 1024 entries and its 2048 completions
    Fixture fx(pages, 'o');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit");
    std::vector<bool> seen(pages, false);
    unsigned got = 0;
    while (got < pages) {
        Completion batch[128];
        const int n = f.wait(batch, 128, 5000);
        check(n > 0, "the ring never drained its backlog");
        for (int i = 0; i < n; ++i) {
            const Completion& c = batch[i];
            check(c.tag < pages && !seen[c.tag], "wrong or repeated completion past the queue depth");
            seen[c.tag] = true;
            ++got;
            check(c.ok && c.bytes == page, "incorrect completion past the queue depth");
            check(fx.at(c.tag)[0] == 'o' && fx.at(c.tag)[page - 1] == 'o', "backlog read data mismatch");
        }
    }
    Completion extra;
    check(f.wait(&extra, 1, 0) == 0, "a backlog completion was repeated");
    f.close();
}

/// A storm of wake() from several threads while one thread waits with max = 1, polling and timing out in turn: every
/// wake arrives exactly once, no read completion is lost or invented, and wait never writes past its single slot.
static void test_wake_storm() {
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 8, wakers = 4, per_thread = 250;
    constexpr unsigned wakes = wakers * per_thread;
    Fixture fx(pages, 'k');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit");
    std::vector<std::thread> threads;
    for (unsigned w = 0; w < wakers; ++w)
        threads.emplace_back([&] {
            for (unsigned i = 0; i < per_thread; ++i) f.wake();
        });
    std::vector<bool> seen(pages, false);
    unsigned reads = 0, woken = 0, polls = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (reads < pages || woken < wakes) {
        Completion c;   // one slot: a wait that wrote a second completion would show here or in the guard
        const int n = f.wait(&c, 1, (polls++ & 1) ? 0 : 20);
        check(n >= 0 && n <= 1, "wait returned more completions than max");
        if (n == 0) {
            check(std::chrono::steady_clock::now() < deadline, "the wake storm made no progress");
            continue;
        }
        if (c.tag == DirectFile::WAKE_TAG) {
            check(c.ok && c.bytes == 0, "a wake completion is wrong");
            ++woken;
            continue;
        }
        check(c.tag < pages && !seen[c.tag], "wrong or repeated read completion in the wake storm");
        seen[c.tag] = true;
        ++reads;
        check(c.ok && c.bytes == page && fx.at(c.tag)[0] == 'k', "read data mismatch in the wake storm");
    }
    for (auto& t : threads) t.join();
    check(woken == wakes, "a wake was lost or one arrived twice");
    Completion extra;
    check(f.wait(&extra, 1, 0) == 0, "an extra completion followed the wake storm");
    f.close();
}

/// One read's answer as a test compares it between backends.
struct BackendRead {
    uint64_t tag = 0;
    uint32_t bytes = 0;
    bool ok = false;
    std::string data;

    bool operator==(const BackendRead& o) const {
        return tag == o.tag && bytes == o.bytes && ok == o.ok && data == o.data;
    }
};

/// Reads one file with `backend`: `reads` alignment-sized requests at every page from 0 up, so the last two are the
/// short final page and a read past the end. False when this build or kernel does not offer the backend.
static bool read_with_backend(DirectFile::Backend backend, const std::string& path, void* scratch, unsigned reads,
                              uint32_t page, std::vector<BackendRead>& out) {
    DirectFile f;
    std::string error;
    if (!f.open(path, error, 0, false, backend)) return false;
    std::memset(scratch, 0, (size_t) reads * page);
    for (unsigned i = 0; i < reads; ++i)
        call_ok(f.submit((uint64_t) i * page, static_cast<char*>(scratch) + (size_t) i * page, page, i, error),
                error, "submit");
    out.assign(reads, BackendRead{});
    std::vector<bool> seen(reads, false);
    unsigned got = 0;
    while (got < reads) {
        Completion batch[8];
        const int n = f.wait(batch, 8, 5000);
        check(n > 0, "a backend's read never completed");
        for (int j = 0; j < n; ++j) {
            const Completion& c = batch[j];
            check(c.tag < reads && !seen[c.tag], "wrong or repeated completion in a backend");
            seen[c.tag] = true;
            ++got;
            BackendRead r;
            r.tag = c.tag;
            r.bytes = c.bytes;
            r.ok = c.ok;
            r.data.assign(static_cast<const char*>(scratch) + (size_t) c.tag * page, c.bytes);
            out[c.tag] = r;
        }
    }
    f.close();
    return true;
}

/// Both Linux backends over the same file, byte for byte: the blocking pread pool and the io_uring ring answer the
/// same requests with the same bytes, including the short final page and the read past the end. The ring half is
/// skipped when this build or this kernel has none.
static void test_backends_match() {
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 24, tail = 77;
    Fixture fx(pages + 1, 0);
    {
        std::ofstream out(fx.name, std::ios::binary | std::ios::trunc);
        for (unsigned i = 0; i < pages; ++i) {
            const std::string chunk(page, (char) ('A' + i % 26));
            out.write(chunk.data(), (std::streamsize) chunk.size());
        }
        const std::string last(tail, 'z');
        out.write(last.data(), (std::streamsize) last.size());
        check((bool) out, "cannot write the test contents");
    }
    const unsigned reads = pages + 2;   // the whole pages, the short final page, then past the end
    std::vector<BackendRead> pool, ring;
    check(read_with_backend(DirectFile::Backend::ThreadPool, fx.name, fx.memory, reads, page, pool),
          "the blocking pool backend did not open");
    if (!read_with_backend(DirectFile::Backend::IoUring, fx.name, fx.memory, reads, page, ring)) {
        std::cout << "direct_file_async: io_uring backend unavailable, both-backend comparison skipped\n";
        return;
    }
    check(pool.size() == ring.size(), "the backends returned a different number of completions");
    for (unsigned i = 0; i < reads; ++i) check(pool[i] == ring[i], "the backends returned different bytes");
    check(pool[pages].bytes == tail && pool[pages + 1].bytes == 0, "a backend misread the end of the file");
    std::cout << "direct_file_async: passed both Linux backends over one file, byte for byte\n";
}

/// On file systems that reject O_DIRECT with EINVAL (such as tmpfs under /dev/shm), DirectFile falls back to buffered
/// reads, reports bypasses_cache() == false, and preserves the exact read / short-EOF / past-EOF contract.
static void test_buffered_fallback_on_tmpfs() {
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 4, tail = 29;
    const std::string path = "/dev/shm/moengine-direct-tmpfs-test-" + std::to_string((unsigned long) getpid()) + ".bin";
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) return;   // /dev/shm unavailable or read-only in this environment
        for (unsigned i = 0; i < pages; ++i) {
            const std::string chunk(page, (char) ('a' + i));
            out.write(chunk.data(), (std::streamsize) chunk.size());
        }
        const std::string last(tail, 'Z');
        out.write(last.data(), (std::streamsize) last.size());
        if (!out) {
            std::remove(path.c_str());
            return;
        }
    }
    struct Cleanup {
        std::string p;
        void* mem = nullptr;
        ~Cleanup() {
            DirectFile::free_aligned(mem);
            std::remove(p.c_str());
        }
    } cleanup{path, DirectFile::alloc_aligned((size_t) (pages + 2) * page)};
    check(cleanup.mem != nullptr, "tmpfs fallback buffer allocation");
    // Only assert bypasses_cache() == false when this mount actually rejects O_DIRECT.
    const int probe = moengine::platform::open_unbuffered(path);
    const bool rejects_direct = probe < 0;
    if (probe >= 0) moengine::platform::close_fd(probe);

    DirectFile f;
    std::string error;
    call_ok(f.open(path, error, 2), error, "open on /dev/shm tmpfs");
    check(f.is_open(), "tmpfs DirectFile not open");
    check(f.size() == (uint64_t) pages * page + tail, "tmpfs DirectFile size mismatch");
    if (rejects_direct) check(!f.bypasses_cache(), "tmpfs buffered fallback reported bypasses_cache() == true");

    const unsigned reads = pages + 2;   // full pages, short last page, and one past EOF
    std::memset(cleanup.mem, 0, (size_t) reads * page);
    for (unsigned i = 0; i < reads; ++i)
        call_ok(f.submit((uint64_t) i * page, static_cast<char*>(cleanup.mem) + (size_t) i * page, page, i, error),
                error, "tmpfs submit");
    std::vector<bool> seen(reads, false);
    unsigned got = 0;
    while (got < reads) {
        Completion batch[8];
        const int n = f.wait(batch, 8, 5000);
        check(n > 0, "tmpfs completion timeout");
        for (int i = 0; i < n; ++i) {
            const Completion& c = batch[i];
            check(c.tag < reads && !seen[c.tag], "tmpfs wrong or repeated completion");
            seen[c.tag] = true;
            ++got;
            check(c.ok, "tmpfs read failed");
            const char* p = static_cast<const char*>(cleanup.mem) + (size_t) c.tag * page;
            if (c.tag < pages) {
                const char want = (char) ('a' + c.tag);
                check(c.bytes == page && p[0] == want && p[page - 1] == want, "tmpfs page data mismatch");
            } else if (c.tag == pages) {
                check(c.bytes == tail && p[0] == 'Z' && p[tail - 1] == 'Z', "tmpfs short EOF mismatch");
            } else {
                check(c.bytes == 0, "tmpfs past-EOF read returned bytes");
            }
        }
    }
    f.close();
    check(!f.is_open() && !f.bypasses_cache(), "tmpfs close left state dirty");
    std::cout << "direct_file_async: passed Linux /dev/shm buffered fallback (rejects_direct="
              << (rejects_direct ? "true" : "false") << ")\n";
}

int main() {
    const std::string name = temp_path();
    void* memory = DirectFile::alloc_aligned(4096 * 18);
    try {
        check(memory != nullptr, "buffer allocation");
        {
            std::ofstream f(name, std::ios::binary);
            const std::string bytes(4096 * 16 + 17, 'x');
            f.write(bytes.data(), (std::streamsize) bytes.size());
            check(f.is_open() && (bool) f, ("cannot write the test file to " + name).c_str());
        }
        DirectFile f;
        std::string error;
        call_ok(f.open(name, error), error, "open");
        check(!f.submit(1, memory, 4096, 0, error), "unaligned request accepted");
        for (unsigned i = 0; i < 17; ++i)
            call_ok(f.submit(i * 4096, static_cast<char*>(memory) + i * 4096, 4096, i, error), error, "submit");
        std::vector<bool> seen(17);
        unsigned count = 0;
        while (count < 17) {
            Completion c[17]; int n = f.wait(c, 17, 5000);
            check(n > 0, "completion timeout");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < 17 && !seen[c[i].tag], "wrong or repeated completion");
                seen[c[i].tag] = true; ++count;
                check(c[i].ok && c[i].bytes == (c[i].tag == 16 ? 17u : 4096u), "incorrect full/EOF completion");
                check(static_cast<char*>(memory)[c[i].tag * 4096] == 'x', "read data mismatch");
            }
        }
        std::jthread waker([&] { f.wake(); });
        Completion c; check(f.wait(&c, 1, 5000) == 1 && c.tag == DirectFile::WAKE_TAG, "wake lost");
        waker.join();
        call_ok(f.submit(0, memory, 4096, 99, error), error, "submit before close");
        f.close(); // Must drain outstanding buffer writes before returning.
        std::memset(memory, 0, 4096);
        call_ok(f.open(name, error), error, "reopen");
        check(f.wait(&c, 1, 0) == 0, "stale completion on reopen");
        call_ok(f.submit(0, memory, 4096, 100, error), error, "submit after reopen");
        check(f.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 100, "reopened read failed");
        f.close();
        test_bounded_opens();
        test_mapped_elsewhere();
        run_with_watchdog("close under active reads", 30, test_close_under_active_reads);
        run_with_watchdog("burst of reads", 60, test_burst_of_reads);
        run_with_watchdog("ring overflow", 60, test_ring_overflow);
        run_with_watchdog("wake storm", 60, test_wake_storm);
        test_backends_match();
        test_buffered_fallback_on_tmpfs();
        test_close_with_reads_in_flight();
        const unsigned maxes[] = {1u, 2u, 3u, 7u, 17u};   // one slot and a batch across the boundary
        for (unsigned max : maxes) test_wait_bounds_and_wakes(max);
        std::cout << "direct_file_async: passed close with reads in flight, waits bounded by max\n";
        DirectFile::free_aligned(memory); std::remove(name.c_str());
        std::cout << "direct_file_async: passed queued reads, short EOF, wake, close drain, reopen, beside a view\n";
        return 0;
    } catch (const std::exception& e) {
        DirectFile::free_aligned(memory); std::remove(name.c_str());
        std::cerr << e.what() << '\n'; return 1;
    }
}
