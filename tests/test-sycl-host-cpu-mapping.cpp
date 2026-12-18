// The raw wrapper of the HOST_CPU tier (llama.cpp-th32 T1, docs/design/sycl-storage-tier-lazy-tables.md §3.1).
//
// Links ggml-sycl/host-cpu-mapping.cpp alone: no SYCL header, no device, no model. It checks the one sizing function,
// the typed refusal under RLIMIT_MEMLOCK = 1 page (host-cpu-lock-failed, naming errno, the bytes and the limit, and
// nothing left mapped), the success path (locked in full, advised MADV_HUGEPAGE, writable, one munmap at release) and
// the argument and map refusals. A disposable child probes on-fault clear and rollback with mixed HOST_CPU owners
// (llama.cpp-m23v). Only the test changes lock mode, never the production wrapper.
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
#include <string>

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
        // the advice must precede the lock: mlock faults every page in, so advice given after it sets VM_HUGEPAGE
        // (the flag above) but leaves small pages. The kernel's own count of huge-page-backed bytes tells the two
        // orders apart. A base that is not 2 MiB aligned (a kernel before 6.7 does not align large anonymous maps)
        // cannot hold the whole range in huge pages, so only the aligned case is asserted.
        if (((uintptr_t) m.ptr) % (2 * MiB) == 0) {
            const long huge_kb = stats.huge_kb;
            CHECK(huge_kb >= 0, "no AnonHugePages line for the mapping");
            CHECK((size_t) huge_kb * 1024 >= m.mapped_bytes,
                  "the mapping is not backed by huge pages: MADV_HUGEPAGE came after the lock");
        } else {
            std::fprintf(stderr, "note: the mapping is not 2 MiB aligned; the huge-page backing is not asserted\n");
        }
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

#if defined(MLOCK_ONFAULT)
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
    if (rc != 0) {
        return 1;
    }
    if (skipped != 0) {
        return 77;
    }
    std::printf("PASS: test-sycl-host-cpu-mapping\n");
    return 0;
}
