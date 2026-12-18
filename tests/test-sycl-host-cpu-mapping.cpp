// The raw wrapper of the HOST_CPU tier (llama.cpp-th32 T1, docs/design/sycl-storage-tier-lazy-tables.md §3.1).
//
// Links ggml-sycl/host-cpu-mapping.cpp alone: no SYCL header, no device, no model. It checks the one sizing function,
// the typed refusal under RLIMIT_MEMLOCK = 1 page (host-cpu-lock-failed, naming errno, the bytes and the limit, and
// nothing left mapped), the success path (locked in full, advised MADV_HUGEPAGE, writable, one munmap at release) and
// the argument and map refusals. A disposable child probes on-fault clear and rollback with mixed HOST_CPU owners
// (llama.cpp-m23v). A second checks reader exclusion and refusal on a dense reset (llama.cpp-lzsf).
// Only the test changes lock mode, never the production wrapper.
//
// Exits 77 where the process may lock without limit (CAP_IPC_LOCK), because then the refusal arm cannot be reached.
// One skipped arm makes the whole binary read as a ctest "skipped" (exit 77) even though every other arm ran and
// passed: under root or CAP_IPC_LOCK the refusal arm skips, so a green run there is "skipped", not "passed". A failing
// arm still returns 1 ahead of that.

#include "../ggml/src/ggml-sycl/host-cpu-mapping.hpp"

#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>

using namespace ggml_sycl;

// The build is -DNDEBUG, so assert() would compile away and the test would pass vacuously.
#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, msg); \
            return 1;                                                           \
        }                                                                       \
    } while (0)

static const size_t MiB = 1024 * 1024;

struct vma_stats {
    std::string flags;
    long        rss_kb    = -1;
    long        locked_kb = -1;
    long        huge_kb   = -1;
    uintptr_t   start     = 0;
    uintptr_t   end       = 0;

    // Adjacent mappings can merge. Do not attribute the VMA totals to just one owner in that case.
    bool exact(const host_cpu_mapping & m) const { return start == (uintptr_t) m.ptr && end - start == m.mapped_bytes; }
};

static vma_stats smaps_at(const void * p) {
    vma_stats       stats;
    const uintptr_t target = (uintptr_t) p;
    std::ifstream   smaps("/proc/self/smaps");
    std::string     line;
    bool            in_vma = false;
    while (std::getline(smaps, line)) {
        uintptr_t beg = 0, end = 0;
        if (std::sscanf(line.c_str(), "%" SCNxPTR "-%" SCNxPTR " ", &beg, &end) == 2 &&
            line.find(':') > line.find(' ')) {
            if (in_vma) {
                break;
            }
            in_vma = target >= beg && target < end;
            if (in_vma) {
                stats.start = beg;
                stats.end   = end;
            }
        } else if (in_vma) {
            std::sscanf(line.c_str(), "Rss: %ld kB", &stats.rss_kb);
            std::sscanf(line.c_str(), "Locked: %ld kB", &stats.locked_kb);
            std::sscanf(line.c_str(), "AnonHugePages: %ld kB", &stats.huge_kb);
            if (line.rfind("VmFlags:", 0) == 0) {
                stats.flags = line.substr(8) + " ";
            }
        }
    }
    return stats;
}

static bool vma_exists(const void * p) {
    const uintptr_t target = (uintptr_t) p;
    std::ifstream   maps("/proc/self/maps");
    std::string     line;
    while (std::getline(maps, line)) {
        uintptr_t beg = 0, end = 0;
        if (std::sscanf(line.c_str(), "%" SCNxPTR "-%" SCNxPTR " ", &beg, &end) == 2 && target >= beg && target < end) {
            return true;
        }
    }
    return false;
}

static int test_sizing() {
    CHECK(host_cpu_mapped_size(0) == 0, "a zero request must size to 0 (refused by the wrapper)");
    CHECK(host_cpu_mapped_size(1) == 2 * MiB, "one byte is not one huge page");
    CHECK(host_cpu_mapped_size(2 * MiB) == 2 * MiB, "exactly one huge page is not one huge page");
    CHECK(host_cpu_mapped_size(2 * MiB + 1) == 4 * MiB, "a byte past a huge page is not two");
    CHECK(host_cpu_mapped_size((size_t) 50 * 1024 * MiB + 17) % (2 * MiB) == 0, "a large size is not whole huge pages");
    CHECK(host_cpu_mapped_size(SIZE_MAX) == 0, "an overflowing request must size to 0");
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    CHECK((2 * MiB) % page == 0, "the huge page is not whole pages on this host");
    return 0;
}

static int test_argument_and_map_refusals() {
    host_cpu_mapping m;
    CHECK(unified_cache_raw_alloc_host_cpu(0, &m) == host_cpu_status::INVALID_ARGUMENT, "a zero request was accepted");
    CHECK(host_cpu_refusal_text(host_cpu_status::INVALID_ARGUMENT, m).find("errno") == std::string::npos,
          "the refusal text prints an errno for a refusal that made no syscall");
    CHECK(unified_cache_raw_alloc_host_cpu(SIZE_MAX, &m) == host_cpu_status::INVALID_ARGUMENT,
          "an overflowing request was accepted");
    CHECK(unified_cache_raw_alloc_host_cpu(4096, nullptr) == host_cpu_status::INVALID_ARGUMENT,
          "a null out was accepted");
    // the largest request that does not overflow the sizing: no address space and no overcommit policy can map it
    const host_cpu_status st = unified_cache_raw_alloc_host_cpu(SIZE_MAX - 2 * MiB, &m);
    CHECK(st == host_cpu_status::MMAP_FAILED, "an unmappable request was not refused as a map failure");
    CHECK(m.ptr == nullptr && m.err != 0, "a map refusal left a pointer or no errno");
    const std::string text = host_cpu_refusal_text(st, m);
    CHECK(text.find("host-cpu-map-failed") != std::string::npos, "the map refusal text does not carry its name");
    CHECK(text.find("errno=") != std::string::npos, "the map refusal text does not name errno");
    return 0;
}

static int test_lock_refusal_under_a_one_page_limit() {
    struct rlimit saved = {};
    CHECK(getrlimit(RLIMIT_MEMLOCK, &saved) == 0, "getrlimit");
    const size_t  page = (size_t) sysconf(_SC_PAGESIZE);
    struct rlimit tiny = { page, saved.rlim_max };
    if (saved.rlim_max != RLIM_INFINITY && saved.rlim_max < page) {
        std::fprintf(stderr, "SKIP: the hard RLIMIT_MEMLOCK is below one page\n");
        return 77;
    }
    CHECK(setrlimit(RLIMIT_MEMLOCK, &tiny) == 0, "could not lower RLIMIT_MEMLOCK");

    const uint64_t        munmaps_before = unified_cache_host_cpu_munmap_count_for_test();
    host_cpu_mapping      m;
    const host_cpu_status st = unified_cache_raw_alloc_host_cpu(4096, &m);
    // restoring only the soft limit: the hard limit was never lowered, so this cannot be refused
    CHECK(setrlimit(RLIMIT_MEMLOCK, &saved) == 0, "could not restore RLIMIT_MEMLOCK");
    if (st == host_cpu_status::OK) {
        unified_cache_raw_free_host_cpu(m.ptr, m.mapped_bytes);
        std::fprintf(stderr, "SKIP: mlock succeeded over a one-page RLIMIT_MEMLOCK (CAP_IPC_LOCK?)\n");
        return 77;
    }
    CHECK(st == host_cpu_status::LOCK_FAILED, "the over-limit request was not refused as a lock failure");
    CHECK(m.ptr == nullptr, "a lock refusal left a pointer");
    CHECK(m.err != 0, "a lock refusal carries no errno");
    CHECK(m.requested_bytes == 4096 && m.mapped_bytes == 2 * MiB, "the refusal does not name the bytes");
    CHECK(m.rlimit_memlock == page, "the refusal does not name the limit in force");
    CHECK(unified_cache_host_cpu_munmap_count_for_test() == munmaps_before + 1,
          "a lock refusal did not unmap exactly once");
    const std::string text = host_cpu_refusal_text(st, m);
    char              want_errno[32];
    std::snprintf(want_errno, sizeof(want_errno), "errno=%d", m.err);
    CHECK(text.find("host-cpu-lock-failed") != std::string::npos, "the text does not carry the typed name");
    CHECK(text.find(want_errno) != std::string::npos, "the text does not name errno");
    CHECK(text.find("2097152") != std::string::npos && text.find("4096") != std::string::npos,
          "the text does not name the mapped and requested bytes");
    CHECK(text.find("RLIMIT_MEMLOCK=" + std::to_string(page)) != std::string::npos, "the text omits the limit");
    return 0;
}

static int test_success_is_locked_hugepage_advised_and_released_once() {
    struct rlimit rl = {};
    CHECK(getrlimit(RLIMIT_MEMLOCK, &rl) == 0, "getrlimit");
    if (rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < 2 * MiB) {
        std::fprintf(stderr, "SKIP: RLIMIT_MEMLOCK is below one huge page\n");
        return 77;
    }
    const uint64_t   munmaps_before = unified_cache_host_cpu_munmap_count_for_test();
    host_cpu_mapping m;
    CHECK(unified_cache_raw_alloc_host_cpu(4096, &m) == host_cpu_status::OK, "a valid request was refused");
    CHECK(m.ptr != nullptr && m.mapped_bytes == 2 * MiB && m.requested_bytes == 4096, "the mapping is not as sized");
    CHECK(m.huge_advised, "MADV_HUGEPAGE was refused");

    // writable, and zero-filled as anonymous memory is
    unsigned char * p = (unsigned char *) m.ptr;
    CHECK(p[0] == 0 && p[m.mapped_bytes - 1] == 0, "anonymous memory is not zero");
    std::memset(p, 0xa5, m.mapped_bytes);

    // the kernel's own record: locked (lo) and huge-page advised (hg)
    const auto   stats = smaps_at(m.ptr);
    const auto & flags = stats.flags;
    CHECK(!flags.empty(), "no VmFlags line for the mapping");
    CHECK(flags.find(" lo ") != std::string::npos, "the mapping is not VM_LOCKED");
    std::ifstream thp("/sys/kernel/mm/transparent_hugepage/enabled");
    std::string   thp_mode;
    std::getline(thp, thp_mode);
    if (thp_mode.find("[never]") == std::string::npos) {
        CHECK(flags.find(" hg ") != std::string::npos, "the mapping is not VM_HUGEPAGE although THP is available");
        // Even an aligned mapping may get base pages under fragmentation. The source gate checks advice order;
        // what must not vary with backing size is the eager lock of every page.
        CHECK(stats.huge_kb >= 0, "no AnonHugePages line for the mapping");
    }
    if (stats.exact(m)) {
        CHECK(stats.rss_kb == 2048 && stats.locked_kb == 2048, "the mapping is not fully resident and locked");
    }

    void * const base = m.ptr;
    unified_cache_raw_free_host_cpu(m.ptr, m.mapped_bytes);
    CHECK(unified_cache_host_cpu_munmap_count_for_test() == munmaps_before + 1, "the release was not one munmap");
    CHECK(!vma_exists(base), "the mapping survived its release");
    return 0;
}

static int in_child(int (*test)()) {
    const pid_t pid = fork();
    CHECK(pid >= 0, "fork");
    if (pid == 0) {
        _exit(test());
    }
    int   status = 0;
    pid_t result;
    do {
        result = waitpid(pid, &status, 0);
    } while (result == -1 && errno == EINTR);
    CHECK(result == pid && WIFEXITED(status), "mapping test child did not exit normally");
    return WEXITSTATUS(status);
}

static long vm_lck_kb() {
    std::ifstream status("/proc/self/status");
    std::string   line;
    long          kb;
    while (std::getline(status, line)) {
        if (std::sscanf(line.c_str(), "VmLck: %ld kB", &kb) == 1) {
            return kb;
        }
    }
    return -1;
}

static bool all_bytes(const host_cpu_mapping & m, unsigned char value) {
    const auto * p = static_cast<const unsigned char *>(m.ptr);
    return std::all_of(p, p + m.mapped_bytes, [value](unsigned char b) { return b == value; });
}

// lzsf: a host-only proof with two real owners enclosed in one lifetime and access domain. A raw pointer
// outside this domain (including today's ggml tensor->data) would defeat it. Not a buffer implementation.
struct clear_context {
    std::shared_mutex gate;
    host_cpu_mapping  k, v;
    unsigned          head     = 7;
    bool              prefault = false;

    ~clear_context() {
        unified_cache_raw_free_host_cpu(k.ptr, k.mapped_bytes);
        unified_cache_raw_free_host_cpu(v.ptr, v.mapped_bytes);
    }

    bool init() {
        return unified_cache_raw_alloc_host_cpu(1, &k) == host_cpu_status::OK &&
               unified_cache_raw_alloc_host_cpu(4097, &v) == host_cpu_status::OK;
    }

    bool matches(unsigned char value, unsigned expected_head) const {
        return head == expected_head && all_bytes(k, value) && all_bytes(v, value);
    }

    bool try_clear(unsigned char value) {
        // Acquire once for the entire context, *before* the first change. Make even a sparse range
        // dense before committing. This preserves bytes on refusal, not the original RSS; it saves no
        // memory on success. No discard or allocation between the first write and publication.
        std::unique_lock<std::shared_mutex> lock(gate, std::try_to_lock);
        if (!lock || !k || !v) {
            return false;
        }
#if defined(MADV_POPULATE_WRITE)
        if (prefault && (madvise(k.ptr, k.mapped_bytes, MADV_POPULATE_WRITE) != 0 ||
                         madvise(v.ptr, v.mapped_bytes, MADV_POPULATE_WRITE) != 0)) {
            return false;
        }
#endif
        std::memset(k.ptr, value, k.mapped_bytes);
        std::memset(v.ptr, value, v.mapped_bytes);
        head = 0;
        return true;
    }
};

static int test_fenced_clear() {
    struct rlimit rl = {};
    CHECK(getrlimit(RLIMIT_MEMLOCK, &rl) == 0, "getrlimit");
    if (rl.rlim_cur < 8 * MiB) {
        std::fprintf(stderr, "SKIP: two contexts need an 8 MiB RLIMIT_MEMLOCK\n");
        return 77;
    }
    rl.rlim_cur = 8 * MiB;
    CHECK(setrlimit(RLIMIT_MEMLOCK, &rl) == 0, "limit child memlock");
    const auto releases = unified_cache_host_cpu_munmap_count_for_test();
    auto       live     = std::make_shared<clear_context>();
    auto       peer     = std::make_shared<clear_context>();
    CHECK(live->init() && peer->init() && vm_lck_kb() == 8192, "two contexts did not lock all four owners");
#if defined(MADV_POPULATE_WRITE)
    live->prefault = madvise(live->k.ptr, live->k.mapped_bytes, MADV_POPULATE_WRITE) == 0;
    CHECK(live->prefault || errno == EINVAL, "unexpected write-prefault failure");
#    if defined(MLOCK_ONFAULT) && defined(MADV_DONTNEED_LOCKED)
    // Before publishing either owner, start with a sparse private mapping if supported. Never
    // unlock, and never discard a byte that a caller has used. Test the fallback even at the limit.
    if (live->prefault && madvise(live->k.ptr, 0, MADV_DONTNEED_LOCKED) == 0) {
        for (const auto & m : { live->k, live->v }) {
            CHECK(mlock2(m.ptr, m.mapped_bytes, MLOCK_ONFAULT) == 0, "could not switch lock mode in place");
            CHECK(madvise(m.ptr, m.mapped_bytes, MADV_DONTNEED_LOCKED) == 0, "initial locked discard");
            unsigned char page = 0;
            CHECK(mincore(m.ptr, 1, &page) == 0 && (page & 1u) == 0 && vm_lck_kb() == 8192,
                  "first page still resident or lost charge before publication");
        }
        std::fprintf(stderr, "lzsf: dense fallback starting from locked on-fault mappings\n");
    }
#    endif
#endif
    CHECK(live->try_clear(0xa5) && live->matches(0xa5, 0), "nonzero clear missed padding");
    live->head = 7;

    // Synchronize both observations even in the negative control: no data race and no sleeps.
    std::promise<void> entered;
    std::promise<void> resume;
    bool               before = false;
    bool               after  = false;
    std::thread        reader([live, &entered, &resume, &before, &after] {
        std::shared_lock<std::shared_mutex> lock(live->gate);
        before = live->matches(0xa5, 7);
        entered.set_value();
        resume.get_future().wait();
        after = live->matches(0xa5, 7);
    });
    entered.get_future().wait();
    const bool busy     = !live->try_clear(0);
    const bool isolated = peer->try_clear(0x5a) && peer->matches(0x5a, 0);
    resume.set_value();
    reader.join();
    CHECK(busy && before && after && live->matches(0xa5, 7), "reader did not exclude reset of all bytes and metadata");
    CHECK(isolated && vm_lck_kb() == 8192, "busy context disturbed another context");
#if defined(MADV_POPULATE_WRITE)
    // A failed write-prefault of the *second* owner must not leave the first one zeroed. Inject a
    // protection error, not an OOM: the latter can kill a process instead of returning an errno.
    if (live->prefault) {
        CHECK(mprotect(live->v.ptr, live->v.mapped_bytes, PROT_READ) == 0, "protect second owner");
        CHECK(!live->try_clear(0) && errno == EINVAL, "late write-prefault failure not propagated");
        CHECK(live->matches(0xa5, 7) && peer->matches(0x5a, 0) && vm_lck_kb() == 8192,
              "failed preflight changed a live owner, metadata or lock");
        CHECK(mprotect(live->v.ptr, live->v.mapped_bytes, PROT_READ | PROT_WRITE) == 0, "restore second owner");
    }
#endif
    CHECK(live->try_clear(0) && live->matches(0, 0), "clear after last reader failed");
    CHECK(live->try_clear(0xcc) && live->matches(0xcc, 0), "refill failed");
    CHECK(live->try_clear(0) && live->matches(0, 0) && vm_lck_kb() == 8192, "reuse lost a lock or left stale bytes");

    // The worker must own the lifetime independently of the caller. Hold an actual writer through
    // caller teardown, with both a competing reset and a new reader refused until its last access.
    std::promise<void> writing;
    std::promise<void> finish;
    bool               retained = false;
    std::thread        writer([live, &writing, &finish, &retained] {
        std::unique_lock<std::shared_mutex> lock(live->gate);
        std::memset(live->k.ptr, 0x33, live->k.mapped_bytes);
        writing.set_value();
        finish.get_future().wait();
        std::memset(live->v.ptr, 0x33, live->v.mapped_bytes);
        retained = live->matches(0x33, 0) && vm_lck_kb() == 8192;
    });
    writing.get_future().wait();
    const bool excluded = !live->try_clear(0) && !std::shared_lock<std::shared_mutex>(live->gate, std::try_to_lock);
    live.reset();
    finish.set_value();
    writer.join();
    CHECK(excluded && retained, "writer lost its mapping or exposed partial state");
    CHECK(peer->matches(0x5a, 0) && vm_lck_kb() == 4096, "context release disturbed its peer");

    // Missing final owner: even if the first owner is writable, reject before changing one byte or the head.
    auto partial = std::make_shared<clear_context>();
    CHECK(unified_cache_raw_alloc_host_cpu(1, &partial->k) == host_cpu_status::OK, "partial context refused");
    std::memset(partial->k.ptr, 0xa5, partial->k.mapped_bytes);
    CHECK(!partial->try_clear(0) && partial->head == 7 && all_bytes(partial->k, 0xa5) && vm_lck_kb() == 6144,
          "failed preflight touched a preceding owner or metadata");
    partial.reset();
    peer.reset();
    CHECK(vm_lck_kb() == 0 && unified_cache_host_cpu_munmap_count_for_test() == releases + 5, "wrong owner releases");
    std::fprintf(stderr, "lzsf: dense reset fenced; reader, writer and incomplete batch refused; peer intact\n");
    return 0;
}

#if defined(MLOCK_ONFAULT)
static bool discard(const host_cpu_mapping & m) {
    return munlock(m.ptr, m.mapped_bytes) == 0 && madvise(m.ptr, m.mapped_bytes, MADV_DONTNEED) == 0;
}

static bool empty_and_locked(const host_cpu_mapping & m) {
    const auto stats = smaps_at(m.ptr);
    return stats.exact(m) && stats.rss_kb == 0 && stats.locked_kb == 0 && stats.flags.find(" lo ") != std::string::npos;
}

// One allowed interleaving, without racing a reader: the same eager request that fails while KV is locked
// succeeds between unlock and relock. All three allocations and releases use the actual HOST_CPU wrapper.
static int test_mixed_owner_clear() {
    struct rlimit rl = {};
    CHECK(getrlimit(RLIMIT_MEMLOCK, &rl) == 0, "getrlimit");
    if (rl.rlim_cur < 8 * MiB) {
        std::fprintf(stderr, "SKIP: mixed owners need an 8 MiB RLIMIT_MEMLOCK\n");
        return 77;
    }
    rl.rlim_cur = 8 * MiB;
    CHECK(setrlimit(RLIMIT_MEMLOCK, &rl) == 0, "limit child memlock");
    const uint64_t   releases = unified_cache_host_cpu_munmap_count_for_test();
    host_cpu_mapping kv, peer, extra;
    CHECK(unified_cache_raw_alloc_host_cpu(4 * MiB + 1, &kv) == host_cpu_status::OK, "KV candidate refused");
    CHECK(kv.mapped_bytes == 6 * MiB, "unexpected rounding of KV candidate");
    const auto before = smaps_at(kv.ptr);
    CHECK(before.exact(kv), "cannot attribute initial smaps totals to the KV candidate");
    std::fprintf(stderr, "A0 before touch (KiB): Rss=%ld Locked=%ld VmLck=%ld\n", before.rss_kb, before.locked_kb,
                 vm_lck_kb());
    CHECK(before.rss_kb == 6144 && before.locked_kb == 6144 && vm_lck_kb() == 6144, "production lock not eager");

    // Start the trial with an empty private range, not an already populated one with a new flag.
    CHECK(discard(kv), "initial discard");
    if (mlock2(kv.ptr, kv.mapped_bytes, MLOCK_ONFAULT) != 0) {
        CHECK(errno == ENOSYS, "initial on-fault lock failed");
        unified_cache_raw_free_host_cpu(kv.ptr, kv.mapped_bytes);
        std::fprintf(stderr, "SKIP: kernel lacks mlock2\n");
        return 77;
    }
    CHECK(unified_cache_raw_alloc_host_cpu(1, &peer) == host_cpu_status::OK, "eager peer refused");
    const auto eager = smaps_at(peer.ptr);
    CHECK(eager.exact(peer) && eager.rss_kb == 2048 && eager.locked_kb == 2048, "peer lost eager backing");
    std::memset(peer.ptr, 0x5a, peer.mapped_bytes);
    CHECK(empty_and_locked(kv) && vm_lck_kb() == 8192, "empty KV should still consume full lock headroom");

    // Reads may use shared zero pages. Sample them separately, then write in two different huge pages.
    auto * const p = static_cast<volatile unsigned char *>(kv.ptr);
    CHECK(p[0] == 0, "fresh page is not zero");
    const auto read = smaps_at(kv.ptr);
    CHECK(read.exact(kv) && read.rss_kb >= 0 && read.locked_kb >= 0 && read.rss_kb <= 2048, "unexpected read backing");
    p[0]             = 1;
    const auto first = smaps_at(kv.ptr);
    CHECK(p[4 * MiB] == 0, "distant page is not zero");
    const auto distant = smaps_at(kv.ptr);
    p[4 * MiB]         = 2;
    const auto both    = smaps_at(kv.ptr);
    std::fprintf(stderr, "A0 Rss/Locked (KiB): read=%ld/%ld write=%ld/%ld far read=%ld/%ld write=%ld/%ld VmLck=%ld\n",
                 read.rss_kb, read.locked_kb, first.rss_kb, first.locked_kb, distant.rss_kb, distant.locked_kb,
                 both.rss_kb, both.locked_kb, vm_lck_kb());
    CHECK(first.exact(kv) && first.rss_kb == first.locked_kb && first.locked_kb > 0 && first.locked_kb <= 2048,
          "first write not locked or overcommitted");
    CHECK(distant.exact(kv) && distant.rss_kb >= first.rss_kb && distant.locked_kb >= first.locked_kb,
          "distant read lost backing");
    CHECK(both.exact(kv) && both.rss_kb == both.locked_kb && both.locked_kb > first.locked_kb && both.rss_kb <= 4096,
          "second write did not grow sparse locked backing");

    // A failed allocation *before* discard unwinds only the new mapping. No resident discount on the limit.
    const auto status = unified_cache_raw_alloc_host_cpu(1, &extra);
    if (status == host_cpu_status::OK) {
        unified_cache_raw_free_host_cpu(extra.ptr, extra.mapped_bytes);
        unified_cache_raw_free_host_cpu(peer.ptr, peer.mapped_bytes);
        unified_cache_raw_free_host_cpu(kv.ptr, kv.mapped_bytes);
        std::fprintf(stderr, "SKIP: mixed owners can exceed RLIMIT_MEMLOCK (CAP_IPC_LOCK?)\n");
        return 77;
    }
    CHECK(status == host_cpu_status::LOCK_FAILED && !extra, "expected an over-limit HOST_CPU refusal");
    CHECK(extra.err == ENOMEM && extra.rlimit_memlock == rl.rlim_cur, "wrong error or limit on peer refusal");
    CHECK(unified_cache_host_cpu_munmap_count_for_test() == releases + 1, "refusal did not unwind exactly once");
    CHECK(vm_lck_kb() == 8192 && p[0] == 1 && p[4 * MiB] == 2 && all_bytes(peer, 0x5a), "refusal disturbed owners");

    // Include dirty padding. A nonzero fill must still write; a zero reset must not simply skip a reused range.
    std::memset(kv.ptr, 0xa5, kv.mapped_bytes);
    CHECK(all_bytes(kv, 0xa5) && smaps_at(kv.ptr).locked_kb == 6144, "nonzero fill did not commit the range");
    CHECK(discard(kv) && mlock2(kv.ptr, kv.mapped_bytes, MLOCK_ONFAULT) == 0, "uncontended clear failed");
    CHECK(empty_and_locked(kv) && vm_lck_kb() == 8192, "clear did not release pages and restore the lock");
    CHECK(all_bytes(kv, 0) && all_bytes(peer, 0x5a), "clear left stale padding or damaged the eager peer");
    p[4 * MiB] = 3;
    CHECK(smaps_at(kv.ptr).locked_kb > 0 && p[4 * MiB] == 3, "refill was not locked");

    // Ordinary discard without unlocking is refused; this path leaves the previous contents intact.
    CHECK(madvise(kv.ptr, kv.mapped_bytes, MADV_DONTNEED) == -1 && errno == EINVAL, "locked DONTNEED not refused");
    CHECK(vm_lck_kb() == 8192 && p[4 * MiB] == 3 && all_bytes(peer, 0x5a), "failed discard disturbed owners");
    CHECK(discard(kv) && vm_lck_kb() == 2048, "contended discard");
    CHECK(unified_cache_raw_alloc_host_cpu(1, &extra) == host_cpu_status::OK, "released headroom not reusable");
    std::memset(extra.ptr, 0xcc, extra.mapped_bytes);
    CHECK(mlock2(kv.ptr, kv.mapped_bytes, MLOCK_ONFAULT) == -1 && errno == ENOMEM, "expected relock refusal");
    const auto failed = smaps_at(kv.ptr);
    CHECK(failed.exact(kv) && failed.rss_kb == 0 && failed.locked_kb == 0 &&
              failed.flags.find(" lo ") == std::string::npos,
          "failed relock did not leave a discarded, unlocked mapping");
    CHECK(vm_lck_kb() == 4096 && all_bytes(peer, 0x5a) && all_bytes(extra, 0xcc), "relock disturbed eager owners");
    unified_cache_raw_free_host_cpu(extra.ptr, extra.mapped_bytes);
    CHECK(!vma_exists(extra.ptr) && vm_lck_kb() == 2048, "competitor leaked");
    // Only now can we attribute the peer's smaps: both eager allocations could have shared one VMA.
    const auto survivor = smaps_at(peer.ptr);
    CHECK(survivor.exact(peer) && survivor.rss_kb == eager.rss_kb && survivor.locked_kb == eager.locked_kb,
          "eager peer lost backing");

    // Counterexample to rollback: even a successful retry restores the lock, NOT the old bytes.
    CHECK(mlock2(kv.ptr, kv.mapped_bytes, MLOCK_ONFAULT) == 0, "retry after competitor release");
    CHECK(empty_and_locked(kv) && vm_lck_kb() == 8192, "retry did not restore the lock");
    CHECK(p[4 * MiB] == 0, "discarded sentinel survived relock");
    std::fprintf(stderr, "A0 relock: ENOMEM; retry restored the lock but not the sentinel\n");

#    if defined(MADV_DONTNEED_LOCKED)
    // Optional Linux control: discard without giving up the lock. No promise about other kernels or live readers.
    p[4 * MiB] = 4;
    if (madvise(kv.ptr, kv.mapped_bytes, MADV_DONTNEED_LOCKED) == 0) {
        CHECK(empty_and_locked(kv) && vm_lck_kb() == 8192 && p[4 * MiB] == 0, "locked discard lost lock or data reset");
        p[4 * MiB] = 5;
        CHECK(smaps_at(kv.ptr).locked_kb > 0 && vm_lck_kb() == 8192 && p[4 * MiB] == 5, "locked discard broke refill");
        std::fprintf(stderr, "A0 MADV_DONTNEED_LOCKED retained full lock charge across discard and refill\n");

        // Negative control (lzsf), still in the disposable A0 mapping. Locked discard is not transactional:
        // let a prefix succeed, then force a bad alignment on the next call. Even with the entire lock
        // charge intact, the old bytes of the first range are gone. No retry can recover them.
        p[0] = 6;
        CHECK(madvise(kv.ptr, 2 * MiB, MADV_DONTNEED_LOCKED) == 0, "locked prefix discard");
        auto * const tail = static_cast<unsigned char *>(kv.ptr) + 2 * MiB;
        CHECK(madvise(tail + 1, 4 * MiB - 1, MADV_DONTNEED_LOCKED) == -1 && errno == EINVAL,
              "misaligned second discard was not refused");
        CHECK(p[0] == 0 && p[4 * MiB] == 5 && vm_lck_kb() == 8192 && all_bytes(peer, 0x5a),
              "expected a partial reset under full lock charge with the peer intact");
#        if defined(MADV_POPULATE_WRITE)
        // Force a *recoverable* write-prefault refusal after discard. A real store fault under memory
        // pressure need not be recoverable at all; a memset after an error is not a rollback protocol.
        CHECK(madvise(tail, 2 * MiB, MADV_POPULATE_WRITE) == 0, "no working write prefault control");
        CHECK(mprotect(kv.ptr, 2 * MiB, PROT_READ) == 0, "protect discarded prefix");
        CHECK(madvise(kv.ptr, 2 * MiB, MADV_POPULATE_WRITE) == -1 && errno == EINVAL,
              "write prefault unexpectedly succeeded on read-only prefix");
        CHECK(mprotect(kv.ptr, 2 * MiB, PROT_READ | PROT_WRITE) == 0, "restore prefix protection");
        CHECK(vm_lck_kb() == 8192 && p[0] == 0 && p[4 * MiB] == 5, "prefault refusal changed data or lock");
        std::fprintf(stderr, "lzsf: locked prefix lost; tail discard and write prefault refused; VmLck=8192 KiB\n");
#        endif
    } else {
        CHECK(errno == EINVAL && p[4 * MiB] == 4 && vm_lck_kb() == 8192, "unexpected locked discard refusal");
        std::fprintf(stderr, "note: kernel lacks MADV_DONTNEED_LOCKED\n");
    }
#    endif

    unified_cache_raw_free_host_cpu(kv.ptr, kv.mapped_bytes);
    CHECK(!vma_exists(kv.ptr) && vm_lck_kb() == 2048 && all_bytes(peer, 0x5a), "KV release disturbed peer");
    unified_cache_raw_free_host_cpu(peer.ptr, peer.mapped_bytes);
    CHECK(!vma_exists(peer.ptr) && vm_lck_kb() == 0, "eager peer leaked");
    CHECK(unified_cache_host_cpu_munmap_count_for_test() == releases + 4, "expected one unwind and three releases");
    return 0;
}
#else
static int test_mixed_owner_clear() {
    std::fprintf(stderr, "SKIP: no MLOCK_ONFAULT in the build headers\n");
    return 77;
}
#endif

int main() {
    int  rc      = 0;
    int  skipped = 0;
    auto run     = [&](int r) {
        if (r == 77) {
            ++skipped;
        } else {
            rc |= r;
        }
    };
    run(test_sizing());
    run(test_argument_and_map_refusals());
    run(in_child(test_lock_refusal_under_a_one_page_limit));
    run(test_success_is_locked_hugepage_advised_and_released_once());
    run(in_child(test_mixed_owner_clear));
    run(in_child(test_fenced_clear));
    if (rc != 0) {
        return 1;
    }
    if (skipped != 0) {
        return 77;
    }
    std::printf("PASS: test-sycl-host-cpu-mapping\n");
    return 0;
}
