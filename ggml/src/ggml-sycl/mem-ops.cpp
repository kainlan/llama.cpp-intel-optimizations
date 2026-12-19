#include "mem-ops.hpp"

#include "common.hpp"
#include "ggml-impl.h"
#include "scratch-test-mutant.hpp"
#include "stage-trace-sampling.hpp"
#include "sycl-kernel-profiler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_set>

namespace ggml_sycl {

#if defined(GGML_SYCL_PRIVATE_TESTING)
static std::atomic<uint64_t> g_mem_fill_profile_error_after_submit_count{ 0 };
static std::atomic<bool>     g_mem_fill_profile_error_after_submit{ false };

uint64_t mem_fill_test_profile_error_after_submit_count() {
    return g_mem_fill_profile_error_after_submit_count.load(std::memory_order_relaxed);
}

void mem_fill_set_profile_error_after_submit_for_test(bool enabled) {
    g_mem_fill_profile_error_after_submit.store(enabled, std::memory_order_release);
}

static void mem_fill_test_profile_error_after_submit() {
    if (g_mem_fill_profile_error_after_submit.load(std::memory_order_acquire)) {
        g_mem_fill_profile_error_after_submit_count.fetch_add(1, std::memory_order_relaxed);
        throw std::bad_alloc{};
    }
}
#define GGML_SYCL_MEM_FILL_TEST_CHECK() mem_fill_test_profile_error_after_submit()
#else
#define GGML_SYCL_MEM_FILL_TEST_CHECK() ((void) 0)
#endif

static bool resolved_range_contains(const resolved_ptr & resolved, size_t offset, size_t size) {
    if (!resolved.ptr) {
        return false;
    }
    if (size == 0) {
        return offset == 0 || (resolved.extent != 0 && offset <= resolved.extent);
    }
    return resolved.extent != 0 && offset <= resolved.extent && size <= resolved.extent - offset;
}

static void require_resolved_range(const char * operation,
                                   const char * endpoint,
                                   const resolved_ptr & resolved,
                                   size_t offset,
                                   size_t size) {
    if (!resolved_range_contains(resolved, offset, size)) {
        GGML_ABORT("[MEM-OPS] %s %s range rejected: ptr=%p extent=%zu offset=%zu size=%zu",
                   operation, endpoint, resolved.ptr, resolved.extent, offset, size);
    }
}

static void add_deps(sycl::handler & cgh, const std::vector<sycl::event> & deps) {
    if (!deps.empty()) {
        cgh.depends_on(deps);
    }
}

static bool queues_share_context(sycl::queue & a, sycl::queue & b) {
    try {
        return a.get_context() == b.get_context();
    } catch (...) {
        return false;
    }
}

static int queue_device_or_host(sycl::queue & queue) {
    try {
        return ggml_sycl_get_device_id_from_queue(queue);
    } catch (...) {
        return mem_handle::HOST_DEVICE;
    }
}

static ggml_sycl_profile_label make_memcpy_profile_label(sycl::queue & queue,
                                                         const char *  name,
                                                         const char *  metadata,
                                                         const char *  queue_kind,
                                                         size_t        bytes) {
    ggml_sycl_profile_label label{};
    label.name       = name;
    label.category   = "memory";
    label.queue_kind = queue_kind;
    label.metadata   = metadata;
    label.device     = queue_device_or_host(queue);
    label.bytes      = bytes;
    return label;
}

template <typename SubmitFn>
static sycl::event ggml_sycl_memcpy_profile_submit(sycl::queue & queue,
                                                   const char *  name,
                                                   const char *  metadata,
                                                   const char *  queue_kind,
                                                   size_t        bytes,
                                                   SubmitFn &&   submit_fn,
                                                   const char *  file     = __builtin_FILE(),
                                                   int           line     = __builtin_LINE(),
                                                   const char *  function = __builtin_FUNCTION()) {
    if (!ggml_sycl_kernel_profile_enabled()) {
        return submit_fn(queue);
    }

    ggml_sycl_profile_label label = make_memcpy_profile_label(queue, name, metadata, queue_kind, bytes);
    return ggml_sycl_profile_submit(queue, label, static_cast<SubmitFn &&>(submit_fn), file, line, function);
}

static sycl::queue & queue_for_device_or_fallback(int device, sycl::queue & fallback) {
    if (device >= 0) {
        if (unified_cache * cache = get_unified_cache_for_device(device)) {
            return cache->get_queue();
        }
        if (sycl::queue * q = get_shared_context_queue(device)) {
            return *q;
        }
        return ggml_sycl_get_device(device).default_queue();
    }
    return fallback;
}

static bool host_ptr_is_usm_accessible(const void * ptr) {
    const sycl::usm::alloc alloc = ggml_sycl_get_alloc_type(ptr);
    return alloc == sycl::usm::alloc::host || alloc == sycl::usm::alloc::shared;
}

// Whether a copy endpoint's owner, by its provenance alone, is host USM in the
// context of its device's cache queue. Only one provenance qualifies: a runtime
// stage (role STAGING or EXPERT_STAGING), expert-path buffer (category
// EXPERT_CACHE) or pinned-pool weight (role WEIGHT, tier HOST_PINNED) that is a
// host-pinned slice of a device cache's host zone.
//   - A host-zone slice comes from that cache's pinned arena, allocated on the
//     cache's own queue, so its context is the one queue_for_device_or_fallback()
//     names for its device. A standalone pinned base (require_host_usm_base) is
//     allocated on the requesting queue, whose context the owner does not
//     record, so it does not qualify. Nor does a pinned-pool allocation made
//     before the host zones are configured: its metadata cannot be told from a
//     standalone base's, so it keeps the registry answer.
//   - SYCL device buffers' owners with roles KV and COMPUTE never qualify,
//     even when the buffer fell back to host-pinned memory. A SYCL_Host
//     buffer's tensors' copies pass views without an owner, so they keep the
//     registry answer. The exception is the loader's SYCL_Host chunk of a model
//     load (role WEIGHT, tier HOST_PINNED, lifetime MODEL): a host expert
//     S1-PRELOAD serves from it in place leases the chunk's owner, so the
//     prefill expert ring's copies from that lease qualify as a pinned-pool
//     weight's do, below.
//   - A pinned-pool weight qualifies because host-planned experts are the
//     prefill expert ring's copy source (llama.cpp-36j0): staged, every ring
//     copy would hold the submitting thread on a host memcpy and a wait. A
//     weight is written only while the model loads, so a direct copy reading
//     it when the DMA runs sees what a staged copy would have snapshotted. A
//     SYCL device buffer that fell back to host-pinned weight memory is in
//     scope too: its set and get copies are host to host, and an async copy
//     into it is complete only once the caller synchronises, as the backend
//     API requires. HOST_MMAP and unregistered memory stay out: they are
//     pageable, and the early return refuses them.
static bool host_endpoint_owner_in_scope(const alloc_metadata & owner) {
    if (owner.tier != alloc_tier::HOST_PINNED || owner.host_zone == host_zone_id::COUNT || owner.device < 0) {
        return false;
    }
    return owner.role == alloc_role::STAGING || owner.role == alloc_role::EXPERT_STAGING ||
           owner.category == runtime_category::EXPERT_CACHE ||
           (owner.tier == alloc_tier::HOST_PINNED && owner.role == alloc_role::WEIGHT);
}

// Whether the host endpoint `h` of a copy on `copy_queue` can be read or written
// by the device directly, so the copy needs no host bounce. The handle's retained
// owner answers first: pinned-pool and host-zone memory is host USM but never
// enters the pointer registry, so asking the registry alone sends every copy to
// or from it down the synchronous staged path. The owner's answer is taken only
// in scope (above) and when the owner device's cache queue shares a context with
// copy_queue, because pinned memory is USM only in the context that allocated
// it, and Level Zero may fault importing an interior pinned slice into another
// device's copy (the require_host_usm_base note in unified_alloc). While any
// thread records a command graph the owner is not asked: a recorded copy keeps
// the endpoint's pointer for every replay, and an in-scope endpoint is a
// host-zone slice the zone may reclaim between replays, so recorded copies keep
// the registry answer and the branch they took before. Everything else falls
// back to the registry, which still calls mmap and external host memory unknown
// and keeps it staged.
static bool host_endpoint_is_usm_accessible(const mem_handle & h, const void * ptr, sycl::queue & copy_queue) {
    alloc_metadata owner{};
    if (!ggml_sycl_graph_recording_active() && h.owner_metadata(&owner) && host_endpoint_owner_in_scope(owner) &&
        queues_share_context(copy_queue, queue_for_device_or_fallback(owner.device, copy_queue))) {
        return true;
    }
    return host_ptr_is_usm_accessible(ptr);
}

static bool mem_copy_trace_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_SYCL_MEM_COPY_TRACE");
        return v && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
}

static const char * alloc_type_name(alloc_type type) {
    switch (type) {
        case alloc_type::DEVICE:      return "device";
        case alloc_type::HOST_PINNED: return "host_pinned";
        case alloc_type::SHARED:      return "shared";
        case alloc_type::HOST_MALLOC:
            return "host_malloc";
        case alloc_type::HOST_OWNED_ELSEWHERE:
            return "host_owned_elsewhere";
        case alloc_type::FILE_MAPPED:
            return "file_mapped";
        case alloc_type::HOST_CPU:
            return "host_cpu";
        case alloc_type::UNKNOWN:     return "unknown";
    }
    return "unknown";
}

static const char * usm_alloc_name(sycl::usm::alloc type) {
    switch (type) {
        case sycl::usm::alloc::host:    return "host";
        case sycl::usm::alloc::device:  return "device";
        case sycl::usm::alloc::shared:  return "shared";
        case sycl::usm::alloc::unknown: return "unknown";
    }
    return "unknown";
}

static sycl::usm::alloc probe_pointer_type_in_queue_context(const void * ptr, sycl::queue & queue) {
    if (!ptr) {
        return sycl::usm::alloc::unknown;
    }
    try {
        return sycl::get_pointer_type(ptr, queue.get_context());
    } catch (...) {
        return sycl::usm::alloc::unknown;
    }
}

static void trace_mem_copy_endpoint(const char * label,
                                    const char * endpoint,
                                    const mem_handle & handle,
                                    size_t offset,
                                    sycl::queue & queue) {
    if (!mem_copy_trace_enabled()) {
        return;
    }

    const int          queue_device = queue_device_or_host(queue);
    const resolved_ptr r            = handle.resolve(queue_device);
    const void *       ptr          = r ? static_cast<const char *>(r.ptr) + offset : nullptr;
    const auto *       reg          = ggml_sycl::alloc_registry::instance().lookup(ptr);
    const sycl::usm::alloc fast     = ptr ? ggml_sycl_get_alloc_type(ptr) : sycl::usm::alloc::unknown;
    const sycl::usm::alloc probed   = probe_pointer_type_in_queue_context(ptr, queue);

    std::fprintf(stderr,
                 "[MEM-COPY] %s %s queue_dev=%d handle_dev=%d on_dev=%d base=%p ptr=%p off=%zu "
                 "reg=%s reg_dev=%d reg_base=%p reg_size=%zu fast=%s probed=%s\n",
                 label,
                 endpoint,
                 queue_device,
                 handle.device(),
                 r.on_device ? 1 : 0,
                 r.ptr,
                 ptr,
                 offset,
                 reg ? alloc_type_name(reg->type) : "none",
                 reg ? reg->device_id : -99,
                 reg ? reinterpret_cast<void *>(reg->base) : nullptr,
                 reg ? reg->size : size_t(0),
                 usm_alloc_name(fast),
                 usm_alloc_name(probed));
}

static void trace_mem_copy_submit(const char * label,
                                  const mem_handle & dst,
                                  size_t dst_offset,
                                  const mem_handle & src,
                                  size_t src_offset,
                                  size_t size,
                                  sycl::queue & queue) {
    if (!mem_copy_trace_enabled()) {
        return;
    }
    const int queue_device = queue_device_or_host(queue);
    std::fprintf(stderr, "[MEM-COPY] %s submit queue_dev=%d size=%zu deps=?\n", label, queue_device, size);
    trace_mem_copy_endpoint(label, "dst", dst, dst_offset, queue);
    trace_mem_copy_endpoint(label, "src", src, src_offset, queue);
}

static void wait_deps(const std::vector<sycl::event> & deps) {
    for (const sycl::event & dep : deps) {
        const_cast<sycl::event &>(dep).wait_and_throw();
    }
}

// ---------------------------------------------------------------------------
// Pinned-staging occupancy trace (llama.cpp-480a), off unless
// GGML_SYCL_STAGE_TRACE=1.
//
// mem-ops.cpp:393 aborts on a 32-BYTE pinned staging allocation with ~192 GB of
// host free, so the pool is exhausted rather than the host.  Two causes fit that
// symptom and they need opposite fixes:
//
//   monotonic growth  -> a real leak; enlarging the pool only moves the abort
//   high-water bursts -> sizing / drain cadence; the pool is simply too small
//                        for the concurrent retention between drains
//
// The counters below separate them.  `retained` counts staging handles handed to
// retain_handles_until_event(), which are released only at graph-boundary drains
// (mem-handle.hpp:735); `waited` counts the ones released at scope exit instead.
// The h2d path retains, its d2h sibling waits inline -- so if zone_used tracks
// `retained` rather than concurrent copies, the retention path is the answer.
static bool stage_trace_enabled() {
    static int enabled = -1;
    if (enabled >= 0) {
        return enabled != 0;
    }
    const char * env = std::getenv("GGML_SYCL_STAGE_TRACE");
    enabled          = (env && std::atoi(env) != 0) ? 1 : 0;
    return enabled != 0;
}

static std::atomic<uint64_t> g_stage_alloc_ok{ 0 };
static std::atomic<uint64_t> g_stage_alloc_fail{ 0 };
// Non-terminal failures only: the ordinal stage_alloc_failure_line_due samples their lines by.
static std::atomic<uint64_t> g_stage_alloc_nonterminal_fail{ 0 };
static std::atomic<uint64_t> g_stage_retained{ 0 };
static std::atomic<uint64_t> g_stage_waited{ 0 };
static std::atomic<size_t>   g_stage_zone_peak{ 0 };
// Lines that saw each graph-recording predicate true, printed on every line so a
// run in which the flags never move is SELF-DIAGNOSING rather than silently void.
// graph_self=1 implies graph_any=1, so (any_n - self_n) is the divergence count.
static std::atomic<uint64_t> g_stage_graph_any_seen{ 0 };
static std::atomic<uint64_t> g_stage_graph_self_seen{ 0 };

// Sample the STAGING zone and print one line.  With tracing off a success
// returns at once, and a failure is passed here only when
// stage_alloc_failure_line_due picks it: every attempt of a terminal staging
// request, whose caller aborts or fails the operation next -- the one event
// where the occupancy at the moment of failure is the whole story, and losing
// it costs a GPU run to recover -- and a sample of the non-terminal ones, which
// the caller answers itself and which can repeat once per copy.
// RE-AIMED (llama.cpp-480a, round 2).  Round 1 read
// unified_cache_host_zone_used(STAGING) and printed 0 on all 76,441 lines while
// 65,635 staging allocations SUCCEEDED -- the empty-probe trap in pure form.
//
// The fault is in the accessor, not the pool: unified_cache::host_zone_used()
// returns 0 outright when `!host_arena_ || !host_arena_->zones_configured()`
// (unified-cache.cpp:16702-16706).  Host zones are configured during model load,
// and test-backend-ops never loads a model -- so under the census that number is
// STRUCTURALLY zero and could never have moved, whatever the pool did.
//
// pinned_pool_committed() (= host_arena_->allocated()) carries no such
// precondition: it reports bytes committed in chunks whenever the arena exists.
// That is the reservoir a staging allocation actually draws from when zones are
// absent, so it is what the trace now reads, and what `peak` now tracks.
//
// zone_cap is printed beside zone_used so a zero is SELF-DIAGNOSING: zone_cap=0
// means the zone does not exist and zone_used=0 says nothing, rather than being
// misreadable as "the pool is empty".  And `committed == 0` while alloc_ok
// climbs is flagged inline as RESERVOIR-UNMAPPED -- the in-band positive
// control, printed on every line so the next reader cannot repeat round 1's
// mistake silently.
// WHICH ZONE THE REQUEST ACTUALLY USED (llama.cpp-13u6).  zone_used/zone_cap
// sample STAGING, but every request traced here carries role == EXPERT_STAGING,
// and unified_alloc_host_zone() routes that role to SCRATCH before the WEIGHT/STAGING
// disjuncts are even consulted (unified-cache.cpp, "role decides before
// category").  So zone_used has been reporting occupancy of a zone these
// allocations never touch: a zone that is FULL and a zone that is untouched
// print the same 0 here, which is round 1's fault in a new place -- the number
// was well-formed and about the wrong object.  scratch_used/scratch_cap are the
// zone the request lands in.  Both are printed rather than one substituted for
// the other: a KV-role or kv_spill request routes elsewhere again, so a reader
// needs to see that SCRATCH is not universal either.
// WHICH PATH SATISFIED THE REQUEST (llama.cpp-480a, round 3).
//
// Wall 5 is nondeterministic: census 6 aborted on a 32-byte staging allocation,
// censuses 5 and 7 completed, and census 7 proved the committed curve is flat --
// there is no leak, so the pool is not what varies.  What varies is which path a
// request of the SAME size takes.  require_host_usm_base makes the allocation a
// standalone host-USM base instead of a slice of an existing chunk, and at the
// aborting call site (the host->device path below) the PARAMETER is a literal
// false -- so the only thing that can flip it there is the graph-recording
// predicate.  These three fields let a traced run read that off directly.
//
// graph_self / graph_any are the two predicates, printed separately on purpose.
// ggml_sycl_graph_recording_active() (graph_any) ORs a thread_local flag with a
// PROCESS-WIDE atomic depth, so it is true on threads holding no graph at all,
// while ggml_sycl_graph_recording_this_thread() (graph_self) is not.  common.hpp
// :329-343 records that the wide predicate is the wrong question for "will the
// allocation I am about to make be captured into a graph?" and names llama.cpp-
// f9tg, where that exact substitution was the defect.  This allocation asks that
// question with the wide one.  Whether that is wall 5's trigger is what the run
// decides -- a failure carrying graph_any=1 graph_self=0 says yes and points at
// a one-predicate fix; graph_any never reaching 1 kills the candidate outright.
// Decode allocation_error so the trace does not ship yet another number the
// next reader has to go look up.  A code printed without its name is a field
// that only helps whoever already knows the answer.
static const char * stage_alloc_error_name(int code) {
    switch (static_cast<allocation_error>(code)) {
        case allocation_error::NONE:
            return "none";
        case allocation_error::INVALID_REQUEST:
            return "invalid_request";
        case allocation_error::CONTROL_ALLOCATION_FAILED:
            return "control_alloc_failed";
        case allocation_error::PHYSICAL_ALLOCATION_FAILED:
            return "physical_alloc_failed";
        case allocation_error::METADATA_PUBLICATION_FAILED:
            return "metadata_publication_failed";
        case allocation_error::LEGACY_OWNERSHIP_MISMATCH:
            return "legacy_ownership_mismatch";
        case allocation_error::RELEASE_RETAINED:
            return "release_retained";
    }
    return "?";
}

static void stage_trace_sample(const char * where,
                               const char * cohort,
                               size_t       bytes,
                               bool         ok,
                               int          device,
                               int          usm_param          = -1,
                               int          graph_self         = -1,
                               int          graph_any          = -1,
                               int          alloc_err          = -1,
                               uint64_t     nonterminal_fail_n = 0) {
    // GATE THE ACCOUNTING, NOT ONLY THE PRINT.
    //
    // Everything below -- the cache lookup (a shared_mutex read lock), five
    // pinned-pool/zone accessors, and the peak compare-exchange -- used to run
    // on EVERY staging allocation whether tracing was on or off.  That is 65k+
    // times per census and once per production MoE staging copy, which made the
    // "diagnostics-only" claim on this trace false as written.
    //
    // The condition is HOISTED rather than wrapped around the fprintf, because
    // on the !ok path the accounting must still run BEFORE the print: the
    // failure line's whole value is the reservoir state at the instant it
    // failed, and a print with unpopulated fields would be worse than no print.
    // A failure the caller's sampling skips never gets here, so it pays for none
    // of it either.
    // Emit when (!ok || enabled); so return early on its negation, (ok && !enabled).
    if (ok && !stage_trace_enabled()) {
        return;
    }

    // peak, graph_any_n and graph_self_n accumulate HERE, so gating the body
    // makes them discontinuous when tracing is off: they then cover failure
    // samples only.  `peak` is the dangerous one -- it would equal `committed`
    // and read as "the pool never grew", a false all-clear on the one line
    // anybody reads.  Say so in band rather than let a reader trust a number
    // that is no longer a high-water mark.  alloc_ok/alloc_fail/retained/waited
    // are incremented by the callers and stay continuous either way.
    const bool cumulative_continuous = stage_trace_enabled();

    unified_cache * cache = device >= 0 ? get_unified_cache_for_device(device) : nullptr;
    if (!cache) {
        cache = get_unified_cache_for_device(0);
    }
    const size_t committed    = cache ? cache->pinned_pool_committed() : 0;
    const size_t budget       = cache ? cache->pinned_pool_budget() : 0;
    const size_t chunks       = cache ? cache->pinned_pool_chunk_count() : 0;
    const size_t zone_used    = cache ? cache->host_zone_used(host_zone_id::STAGING) : 0;
    const size_t zone_cap     = cache ? cache->host_zone_capacity(host_zone_id::STAGING) : 0;
    const size_t scratch_used = cache ? cache->host_zone_used(host_zone_id::SCRATCH) : 0;
    const size_t scratch_cap  = cache ? cache->host_zone_capacity(host_zone_id::SCRATCH) : 0;

    size_t peak = g_stage_zone_peak.load(std::memory_order_relaxed);
    while (committed > peak && !g_stage_zone_peak.compare_exchange_weak(peak, committed, std::memory_order_relaxed)) {
    }

    if (graph_any > 0) {
        g_stage_graph_any_seen.fetch_add(1, std::memory_order_relaxed);
    }
    if (graph_self > 0) {
        g_stage_graph_self_seen.fetch_add(1, std::memory_order_relaxed);
    }
    const int usm_eff = (usm_param < 0 || graph_any < 0) ? -1 : ((usm_param || graph_any) ? 1 : 0);

    // A sampled failure line ends with its ordinal among the non-terminal
    // failures, so a reader sees that lines were skipped and how many: the
    // ordinals of two consecutive sampled lines differ by one more than the
    // number of non-terminal failures skipped between them.
    char sampled[48] = "";
    if (nonterminal_fail_n != 0) {
        snprintf(sampled, sizeof(sampled), " nonterminal_fail_n=%llu", (unsigned long long) nonterminal_fail_n);
    }

    const unsigned long long allocs = g_stage_alloc_ok.load(std::memory_order_relaxed);
    fprintf(stderr,
            "[STAGE-TRACE] where=%s cohort=%s bytes=%zu ok=%d dev=%d alloc_ok=%llu alloc_fail=%llu "
            "retained=%llu waited=%llu committed=%zu peak=%zu budget=%zu chunks=%zu zone_used=%zu "
            "zone_cap=%zu scratch_used=%zu scratch_cap=%zu alloc_err=%d(%s) usm_param=%d graph_self=%d "
            "graph_any=%d usm_eff=%d graph_any_n=%llu graph_self_n=%llu%s%s%s\n",
            where, cohort ? cohort : "?", bytes, ok ? 1 : 0, device, allocs,
            (unsigned long long) g_stage_alloc_fail.load(std::memory_order_relaxed),
            (unsigned long long) g_stage_retained.load(std::memory_order_relaxed),
            (unsigned long long) g_stage_waited.load(std::memory_order_relaxed), committed,
            g_stage_zone_peak.load(std::memory_order_relaxed), budget, chunks, zone_used, zone_cap, scratch_used,
            scratch_cap, alloc_err, alloc_err < 0 ? "n/a" : stage_alloc_error_name(alloc_err), usm_param, graph_self,
            graph_any, usm_eff, (unsigned long long) g_stage_graph_any_seen.load(std::memory_order_relaxed),
            (unsigned long long) g_stage_graph_self_seen.load(std::memory_order_relaxed),
            (committed == 0 && allocs > 0) ? " RESERVOIR-UNMAPPED" : "",
            cumulative_continuous ? "" : " CUMULATIVE-GATED", sampled);
}

void stage_trace_mark(const char * tag) {
    if (!stage_trace_enabled()) {
        return;
    }
    stage_trace_sample("mark", tag, 0, true, /*device=*/-1);
}

// Bounded retry for a TERMINAL staging attempt (llama.cpp-480a).
//
// Wall 5 is a 32-BYTE pinned allocation failing with ~192 GB host free, so what
// runs out is the driver's pinned/locked budget, not memory -- a condition
// another process can create and then release.  Three hypotheses are refuted
// (pool leak, growth refusal, constrained-path selection) and the surviving one
// is external host pressure: census 6, the only run that ever aborted, was the
// only one that ran while other worktrees were building.  An immediate abort
// turns that transient state into a dead run.
//
// Deliberately NO forced drain, reap or eviction between attempts.  Retained
// staging handles are released at graph-boundary drains, and reclaiming memory
// that still has a live handle is forbidden outright by the unified-cache
// ownership contract.  So this recovers from EXTERNAL pressure only -- exactly
// the surviving hypothesis.  If the pressure is internal the retries change
// nothing and the abort still fires, with the trace showing every attempt.
//
// The request is built once and reused across attempts: re-reading the graph
// predicates mid-retry would mean a later attempt asked for a different
// allocation shape than the one the trace line describes.
static constexpr int k_stage_alloc_retries  = 4;
static constexpr int k_stage_alloc_retry_us = 2000;

static bool alloc_pinned_stage_handle(size_t              size,
                                      sycl::queue &       queue,
                                      int                 device,
                                      const char *        cohort_id,
                                      bool                require_host_usm_base,
                                      mem_handle *        out,
                                      stage_alloc_attempt attempt_class,
                                      int                 retries = 0) {
    // Read both predicates ONCE: recording state is dynamic, so sampling it a
    // second time for the trace could report a value the request never used.
    const bool graph_self = ggml_sycl_graph_recording_this_thread();
    const bool graph_any  = ggml_sycl_graph_recording_active();

    alloc_request req{};
    req.queue                               = &queue;
    req.device                              = device;
    req.size                                = size;
    // The returned mem_handle may be retained by an async copy event.  Use the
    // scoped staging role so unified_free() releases this allocation
    // individually instead of relying on a reset-scoped host STAGING zone.
    req.intent.role                         = alloc_role::EXPERT_STAGING;
    req.intent.category                     = runtime_category::STAGING;
    req.intent.cohort_id                    = cohort_id ? cohort_id : "mem-copy-stage";
    req.intent.constraints.must_host_pinned = true;
    req.intent.constraints.use_pinned_pool  = true;
    // A command graph captures the staging pointer in its memcpy node and may
    // replay it after graph-boundary host-zone resets.  Keep graph-recorded
    // staging allocations as standalone unified-cache-owned host USM bases
    // rather than reset-scoped SCRATCH/STAGING zone slices.
    req.intent.constraints.require_host_usm_base = require_host_usm_base || graph_any;

    for (int attempt = 0;; ++attempt) {
        // unified_allocate() is exactly this pair, minus the error code, which it
        // drops on the floor.  That dropped byte is the whole reason wall 5 has
        // been unattributable: EVERY failure path between here and the physical
        // allocator reports itself ONLY through this enum -- four of them return
        // silently (unified-cache.cpp: INVALID_REQUEST, absent coordinator,
        // CONTROL_ALLOCATION_FAILED, METADATA_PUBLICATION_FAILED) and log
        // nothing at all.  So a run could show 102 staging failures and zero
        // allocator log lines, which is precisely what the -v prediction run
        // showed (llama.cpp-13u6).  Keep the code and print it.
        allocation_result allocation = unified_allocate_owner(req);
        const int         alloc_err  = static_cast<int>(allocation.error);
        if (allocation) {
            *out = mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
        } else {
            *out = {};
        }
        if (out->valid()) {
            g_stage_alloc_ok.fetch_add(1, std::memory_order_relaxed);
            stage_trace_sample("alloc", cohort_id, size, /*ok=*/true, device, require_host_usm_base ? 1 : 0,
                               graph_self ? 1 : 0, graph_any ? 1 : 0, alloc_err);
            return true;
        }
        // Every failure is counted; whether it prints is stage_alloc_failure_line_due's
        // answer, asked before the line is built so a skipped one costs no lookup.
        // A terminal attempt prints every time, tracing off or not: the whole value
        // of its line is the reservoir state at the instant it failed, and a retry
        // that succeeds would otherwise erase the evidence that the pressure was
        // ever there.  A non-terminal one, which the caller answers itself and can
        // repeat once per copy, takes the next ordinal whether tracing is on or
        // not.  With tracing off it prints when that ordinal is sampled, and the
        // line ends with it so a reader can count the skipped ones; with tracing
        // on every one prints, nothing is skipped, and the line leaves it out.
        g_stage_alloc_fail.fetch_add(1, std::memory_order_relaxed);
        const bool     trace   = stage_trace_enabled();
        const uint64_t ordinal = attempt_class == stage_alloc_attempt::TERMINAL ?
                                     0 :
                                     g_stage_alloc_nonterminal_fail.fetch_add(1, std::memory_order_relaxed) + 1;
        if (stage_alloc_failure_line_due(attempt_class, trace, ordinal)) {
            stage_trace_sample("alloc", cohort_id, size, /*ok=*/false, device, require_host_usm_base ? 1 : 0,
                               graph_self ? 1 : 0, graph_any ? 1 : 0, alloc_err, trace ? 0 : ordinal);
        }
        if (attempt >= retries) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(k_stage_alloc_retry_us));
    }
}

bool alloc_pinned_stage_handle_terminal(size_t        size,
                                        sycl::queue & queue,
                                        int           device,
                                        const char *  cohort_id,
                                        bool          require_host_usm_base,
                                        mem_handle *  out) {
    return alloc_pinned_stage_handle(size, queue, device, cohort_id, require_host_usm_base, out,
                                     stage_alloc_attempt::TERMINAL, k_stage_alloc_retries);
}

// llama.cpp-th86: opt-in census of every copy that reaches
// mem_copy_direct_submit, keyed by the CALLER's file:line (forwarded from the
// public mem_copy_async/mem_copy/mem_copy_from_file_mapping_async/
// mem_copy_from_file_mapping_staged_async defaults),
// direction and profile path. The kernel profiler's sycl.memcpy.mem_ops row
// carries no site, so this is what attributes those launches to the code that
// issued them.
//
// Off unless GGML_SYCL_MEMCPY_SITE_CENSUS is set to a non-zero integer; when
// off, a copy pays one static bool read. The table is a fixed array of host
// memory under a mutex: recording a copy allocates nothing and cannot throw,
// so the census never changes what a copy does. It stores the caller's
// __builtin_FILE/__builtin_FUNCTION literals and the profile-name literal, and
// no allocation pointer. A site that does not fit counts into the overflow
// totals, which the table prints, so a full table under-attributes visibly
// rather than silently.
enum class mem_copy_site_dir : uint8_t {
    H2D,
    D2H,
    D2D,
    H2H,  // the host-host std::memcpy branch: never submitted, never profiled
};

static const char * mem_copy_site_dir_name(mem_copy_site_dir dir) {
    switch (dir) {
        case mem_copy_site_dir::H2D:
            return "H2D";
        case mem_copy_site_dir::D2H:
            return "D2H";
        case mem_copy_site_dir::D2D:
            return "D2D";
        case mem_copy_site_dir::H2H:
            return "H2H";
    }
    return "?";
}

static bool mem_copy_site_census_enabled() {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_SYCL_MEMCPY_SITE_CENSUS");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return enabled;
}

struct mem_copy_site_entry {
    const char *      file;      // caller's __builtin_FILE() literal; nullptr = free slot
    const char *      function;  // caller's __builtin_FUNCTION() literal
    const char *      path;      // profile name literal (sycl.memcpy.mem_ops / sycl.memcpy.cross_device)
    int               line;
    mem_copy_site_dir dir;
    uint64_t          calls;
    uint64_t          bytes;
};

static constexpr size_t k_mem_copy_site_slots = 4096;  // power of two; a few hundred sites exist

struct mem_copy_site_census_state {
    std::mutex          mutex;
    mem_copy_site_entry entries[k_mem_copy_site_slots];
    size_t              used;
    uint64_t            total_calls;
    uint64_t            total_bytes;
    uint64_t            overflow_calls;
    uint64_t            overflow_bytes;
    uint64_t            calls_at_last_print;
};

static mem_copy_site_census_state & mem_copy_site_census() {
    static mem_copy_site_census_state state{};
    return state;
}

// The same call site can reach here with different string addresses (an inline
// header function expands in several TUs), so slots match on the text.
static size_t mem_copy_site_hash(const char * file, int line, mem_copy_site_dir dir) {
    uint64_t h = 1469598103934665603ull;
    for (const char * p = file; *p != '\0'; ++p) {
        h = (h ^ static_cast<unsigned char>(*p)) * 1099511628211ull;
    }
    h = (h ^ static_cast<uint64_t>(line)) * 1099511628211ull;
    h = (h ^ static_cast<uint64_t>(dir)) * 1099511628211ull;
    return static_cast<size_t>(h);
}

static bool mem_copy_site_matches(const mem_copy_site_entry & e,
                                  const char *                path,
                                  mem_copy_site_dir           dir,
                                  const char *                file,
                                  int                         line) {
    return e.line == line && e.dir == dir && (e.path == path || std::strcmp(e.path, path) == 0) &&
           (e.file == file || std::strcmp(e.file, file) == 0);
}

// Trim a __builtin_FILE() path to its repo-relative tail ("ggml/src/..."), or
// to its basename when it has none.
//
// With icpx 2026.1.1 the census prints bare basenames ("site=mem-ops.cpp:758"),
// and it is the basename branch below that runs, returning the string whole.
// The compile commands do carry a path (ninja passes the absolute source path,
// which ccache's base_dir turns into "../ggml/src/..."), and __FILE__ keeps it,
// but this compiler's __builtin_FILE() yields only the basename of the presumed
// file, with or without -fsycl and for header call sites too (checked
// 2026-10-15 by compiling probes and reading the literal from .rodata). So the
// "ggml/src/" branch never matches here; it is kept for a toolchain whose
// __builtin_FILE() returns a path. Rows are keyed on that string, so two files
// with the same basename and the same line would share a row; the fn= column
// tells them apart.
static const char * mem_copy_site_short_file(const char * file) {
    const char * best = nullptr;
    for (const char * p = std::strstr(file, "ggml/src/"); p != nullptr; p = std::strstr(p + 1, "ggml/src/")) {
        best = p;
    }
    if (best != nullptr) {
        return best;
    }
    const char * slash = std::strrchr(file, '/');
    return slash != nullptr ? slash + 1 : file;
}

void mem_copy_site_census_flush(const char * reason) {
    if (!mem_copy_site_census_enabled()) {
        return;
    }
    mem_copy_site_census_state & st = mem_copy_site_census();
    std::lock_guard<std::mutex>  lock(st.mutex);

    static uint16_t order[k_mem_copy_site_slots];  // flush runs under st.mutex
    static_assert(k_mem_copy_site_slots <= 65536, "order[] holds slot indices as uint16_t");
    size_t   n            = 0;
    uint64_t mem_ops_dev  = 0;
    uint64_t mem_ops_host = 0;
    for (size_t i = 0; i < k_mem_copy_site_slots; ++i) {
        const mem_copy_site_entry & e = st.entries[i];
        if (e.file == nullptr) {
            continue;
        }
        order[n++] = static_cast<uint16_t>(i);
        if (std::strcmp(e.path, "sycl.memcpy.mem_ops") == 0) {
            (e.dir == mem_copy_site_dir::H2H ? mem_ops_host : mem_ops_dev) += e.calls;
        }
    }
    std::sort(order, order + n, [&st](uint16_t a, uint16_t b) {
        const mem_copy_site_entry & ea = st.entries[a];
        const mem_copy_site_entry & eb = st.entries[b];
        return ea.calls != eb.calls ? ea.calls > eb.calls : ea.bytes > eb.bytes;
    });

    // mem_ops_device_calls is the figure to set against the kernel profiler's
    // sycl.memcpy.mem_ops launches, which in its CSV are count + failed_timestamps:
    // the count column leaves out launches whose timestamps could not be read.
    // H2H copies never reach the profiler.
    std::fprintf(stderr,
                 "[SYCL-MEMCPY-SITE-CENSUS] %s: sites=%zu calls=%" PRIu64 " bytes=%" PRIu64
                 " mem_ops_device_calls=%" PRIu64 " mem_ops_host_calls=%" PRIu64 " overflow_calls=%" PRIu64
                 " overflow_bytes=%" PRIu64 "\n",
                 reason != nullptr ? reason : "flush", n, st.total_calls, st.total_bytes, mem_ops_dev, mem_ops_host,
                 st.overflow_calls, st.overflow_bytes);
    for (size_t r = 0; r < n; ++r) {
        const mem_copy_site_entry & e = st.entries[order[r]];
        std::fprintf(stderr,
                     "[SYCL-MEMCPY-SITE-CENSUS] rank=%zu calls=%" PRIu64 " bytes=%" PRIu64
                     " dir=%s path=%s site=%s:%d fn=%s\n",
                     r + 1, e.calls, e.bytes, mem_copy_site_dir_name(e.dir), e.path, mem_copy_site_short_file(e.file),
                     e.line, e.function != nullptr ? e.function : "?");
    }
    std::fflush(stderr);
    st.calls_at_last_print = st.total_calls;
}

static void mem_copy_site_census_print_at_exit() {
    mem_copy_site_census_state & st = mem_copy_site_census();
    bool                         unprinted;
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        unprinted = st.total_calls != st.calls_at_last_print;
    }
    if (unprinted) {
        mem_copy_site_census_flush("exit");
    }
}

// Level 5 joins resolved copy legs to host waits by submitting thread and steady-clock time.
static bool q4r_copy_trace_enabled() {
    static const bool enabled = [] {
        const char * trace = std::getenv("GGML_SYCL_MOE_IDS_COPY_TRACE");
        return trace && std::atoi(trace) >= 5 && mem_copy_site_census_enabled();
    }();
    return enabled;
}

static size_t q4r_thread_id() {
    return std::hash<std::thread::id>{}(std::this_thread::get_id());
}

static long long q4r_ns(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

static void mem_copy_site_census_record(const char *      path,
                                        mem_copy_site_dir dir,
                                        size_t            bytes,
                                        const char *      file,
                                        int               line,
                                        const char *      function) {
    if (q4r_copy_trace_enabled()) {
        std::fprintf(stderr, "[Q4R-LEG] thread=%zu ns=%lld dir=%s bytes=%zu site=%s:%d path=%s\n", q4r_thread_id(),
                     q4r_ns(std::chrono::steady_clock::now()), mem_copy_site_dir_name(dir), bytes,
                     mem_copy_site_short_file(file), line, path);
    }

    // Registered after the state exists, so it runs before the state's own
    // static teardown.
    mem_copy_site_census_state & st         = mem_copy_site_census();
    static const bool            registered = std::atexit(mem_copy_site_census_print_at_exit) == 0;
    (void) registered;

    std::lock_guard<std::mutex> lock(st.mutex);
    st.total_calls += 1;
    st.total_bytes += bytes;
    size_t slot = mem_copy_site_hash(file, line, dir) & (k_mem_copy_site_slots - 1);
    for (size_t probe = 0; probe < k_mem_copy_site_slots; ++probe) {
        mem_copy_site_entry & e = st.entries[slot];
        if (e.file == nullptr) {
            if (st.used * 2 >= k_mem_copy_site_slots) {
                break;  // keep probes short; the rest counts as overflow
            }
            e.file     = file;
            e.function = function;
            e.path     = path;
            e.line     = line;
            e.dir      = dir;
            st.used += 1;
        }
        if (mem_copy_site_matches(e, path, dir, file, line)) {
            e.calls += 1;
            e.bytes += bytes;
            return;
        }
        slot = (slot + 1) & (k_mem_copy_site_slots - 1);
    }
    st.overflow_calls += 1;
    st.overflow_bytes += bytes;
}

// One census per thread (llama.cpp-qwn5): a wait is counted on the thread it held, and only the submitting thread
// prints and resets its own.
mem_copy_staged_wait_census & mem_copy_staged_wait_census_this_thread() {
    static thread_local mem_copy_staged_wait_census census;
    return census;
}

static const char * mem_copy_staged_wait_kind_name(int kind) {
    switch (kind) {
        case MEM_COPY_STAGED_WAIT_KIND_H2D_DEPS:
            return "h2d_deps";
        case MEM_COPY_STAGED_WAIT_KIND_H2D_CHUNK:
            return "h2d_chunk";
        case MEM_COPY_STAGED_WAIT_KIND_H2D_FINAL:
            return "h2d_final";
        case MEM_COPY_STAGED_WAIT_KIND_D2H:
            return "d2h";
        case MEM_COPY_STAGED_WAIT_KIND_H2H_DEPS:
            return "h2h_deps";
        case MEM_COPY_STAGED_WAIT_KIND_CROSS:
            return "cross";
    }
    return "?";
}

// Called only under the trace. The table matches a site on its text, as mem_copy_site_matches does, since one call
// site can reach here with different string addresses.
static void staged_wait_record(mem_copy_staged_wait_kind kind, const char * file, int line, double us) {
    mem_copy_staged_wait_census & c = mem_copy_staged_wait_census_this_thread();
    c.count[kind] += 1;
    c.us[kind] += us;
    file = file != nullptr ? file : "?";
    for (mem_copy_staged_wait_site & s : c.sites) {
        if (s.file == nullptr) {
            s.file = file;
            s.line = line;
            s.kind = kind;
        }
        if (s.line == line && s.kind == kind && (s.file == file || std::strcmp(s.file, file) == 0)) {
            s.count += 1;
            s.us += us;
            return;
        }
    }
    c.overflow_count += 1;
    c.overflow_us += us;
}

static void q4r_wait_record(std::chrono::steady_clock::time_point t0,
                            std::chrono::steady_clock::time_point t1,
                            const char *                          file,
                            int                                   line,
                            const char *                          kind) {
    file               = file != nullptr ? file : "?";
    const char * slash = std::strrchr(file, '/');
    std::fprintf(stderr, "[Q4R-WAIT] thread=%zu begin_ns=%lld end_ns=%lld site=%s:%d kind=%s\n", q4r_thread_id(),
                 q4r_ns(t0), q4r_ns(t1), slash ? slash + 1 : file, line, kind);
}

// mem_copy_submit's synchronous wait on one event, counted by kind and by the copy's caller under the trace.
static void staged_wait_event(sycl::event & event, mem_copy_staged_wait_kind kind, const char * file, int line) {
    if (!ggml_sycl_cpu_expert_trace_enabled()) {
        event.wait_and_throw();
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    event.wait_and_throw();
    const auto t1 = std::chrono::steady_clock::now();
    staged_wait_record(kind, file, line, std::chrono::duration<double, std::micro>(t1 - t0).count());
    if (q4r_copy_trace_enabled()) {
        q4r_wait_record(t0, t1, file, line, mem_copy_staged_wait_kind_name(kind));
    }
}

// mem_copy_submit's synchronous wait on a copy's deps, counted the same way. An empty list does not wait.
static void staged_wait_deps(const std::vector<sycl::event> & deps,
                             mem_copy_staged_wait_kind        kind,
                             const char *                     file,
                             int                              line) {
    if (deps.empty()) {
        return;
    }
    if (!ggml_sycl_cpu_expert_trace_enabled()) {
        wait_deps(deps);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    wait_deps(deps);
    const auto t1 = std::chrono::steady_clock::now();
    staged_wait_record(kind, file, line, std::chrono::duration<double, std::micro>(t1 - t0).count());
    if (q4r_copy_trace_enabled()) {
        q4r_wait_record(t0, t1, file, line, mem_copy_staged_wait_kind_name(kind));
    }
}

// A copy that took a staged branch, by direction. Unlike the waits above this counts with the trace off: a staged
// copy is a fact callers act on (the H2D probe refuses to keep a rate measured through one, and every user runs
// untraced), and the cost is one thread_local increment. The census is per thread, and a copy is noted on the thread
// that submits it, so a caller that reads staged_h2d on its own thread before and after its own copies sees exactly
// those copies in the difference. Only the wait timing and the site table, which read a clock, stay under the trace.
static void staged_copy_note(bool device_to_host) {
    mem_copy_staged_wait_census & c = mem_copy_staged_wait_census_this_thread();
    if (device_to_host) {
        c.staged_d2h += 1;
    } else {
        c.staged_h2d += 1;
    }
}

void mem_copy_staged_wait_census_format(const mem_copy_staged_wait_census & census, mem_copy_staged_wait_text & out) {
    std::snprintf(out.copies, sizeof(out.copies), "d2h:%" PRIu64 ",h2d:%" PRIu64, census.staged_d2h, census.staged_h2d);

    int at = 0;
    for (int kind = 0; kind < MEM_COPY_STAGED_WAIT_KIND_COUNT; ++kind) {
        if (census.count[kind] == 0 || at >= (int) sizeof(out.waits)) {
            continue;
        }
        at += std::snprintf(out.waits + at, sizeof(out.waits) - at, "%s%s:%" PRIu64 "/%.0fus", at > 0 ? "," : "",
                            mem_copy_staged_wait_kind_name(kind), census.count[kind], census.us[kind]);
    }
    if (at == 0) {
        std::snprintf(out.waits, sizeof(out.waits), "none");
    }

    at = 0;
    for (const mem_copy_staged_wait_site & s : census.sites) {
        if (s.file == nullptr || s.count == 0 || at >= (int) sizeof(out.sites)) {
            continue;
        }
        at += std::snprintf(out.sites + at, sizeof(out.sites) - at, "%s%s:%d:%s=%" PRIu64 "/%.0fus", at > 0 ? "," : "",
                            mem_copy_site_short_file(s.file), s.line, mem_copy_staged_wait_kind_name(s.kind), s.count,
                            s.us);
    }
    if (census.overflow_count != 0 && at < (int) sizeof(out.sites)) {
        at += std::snprintf(out.sites + at, sizeof(out.sites) - at, "%soverflow=%" PRIu64 "/%.0fus", at > 0 ? "," : "",
                            census.overflow_count, census.overflow_us);
    }
    if (at == 0) {
        std::snprintf(out.sites, sizeof(out.sites), "none");
    }
}

static sycl::event mem_copy_direct_submit(const mem_handle &               dst,
                                          size_t                           dst_offset,
                                          const mem_handle &               src,
                                          size_t                           src_offset,
                                          size_t                           size,
                                          sycl::queue &                    queue,
                                          const std::vector<sycl::event> & deps,
                                          const char *                     profile_name,
                                          const char *                     profile_metadata,
                                          const char *                     profile_queue_kind,
                                          const char *                     file,
                                          int                              line,
                                          const char *                     function) {
    // llama.cpp-dyi3 round 3b: census of copies that reach this NON-graph-
    // capturable path (profile label "sycl.memcpy.mem_ops", as opposed to
    // ggml_sycl_graph_safe_memcpy's "sycl.memcpy.graph_safe") while a SYCL
    // command-graph recording is in progress. Per the lead's static read of
    // the suspect list (rope.cpp:20, getrows.cpp:123/365/380/410/595/645/
    // 2288/2312, set_rows.cpp:493, fattn.cpp:1047), a copy issued here
    // during recording executes ONCE at record time and is never re-issued
    // on replay -- if its destination is read by any replayed kernel, that
    // kernel sees the record-time value forever. Warn once per call site
    // (file:line is the caller of the public mem_copy_async/mem_copy, whose
    // __builtin defaults capture it and mem_copy_submit forwards it here, or of
    // mem_copy_from_file_mapping_staged_async, which forwards its own or the
    // one mem_copy_from_file_mapping_async hands it; this function
    // takes it with no default, so no copy can name mem-ops.cpp) so
    // this census does not have to be re-derived by hand; this does not fix
    // anything by itself, it only names the suspects for round 3c to check
    // individually.
    // llama.cpp-dyi3 round 7: this census used to fire unconditionally, so any
    // model whose SYCL command graph engages at all printed it in ordinary
    // runs. Gate it behind an explicit opt-in -- it stays a WARN once enabled,
    // since a non-capturable copy during recording is still a real hazard for
    // whoever asked to look.
    static const bool census_enabled = [] {
        const char * env = std::getenv("GGML_SYCL_GRAPH_CENSUS");
        return env != nullptr && std::atoi(env) != 0;
    }();
    if (census_enabled && ggml_sycl_graph_recording_active()) {
        static std::unordered_set<std::string> warned_sites;
        static std::mutex                      warned_sites_mutex;
        char                                   site[256];
        snprintf(site, sizeof(site), "%s:%d", file, line);
        std::lock_guard<std::mutex> lock(warned_sites_mutex);
        if (warned_sites.insert(site).second) {
            GGML_LOG_WARN(
                "[SYCL-GRAPH-CENSUS] mem_copy_direct_submit (non-capturable) called during recording at %s "
                "(%s), size=%zu -- this copy's destination will be stale on every replay unless it is refreshed "
                "some other way\n",
                site, function, size);
        }
    }

    const int    queue_device = queue_device_or_host(queue);
    resolved_ptr d            = dst.resolve(queue_device);
    resolved_ptr s            = src.resolve(queue_device);
    require_resolved_range("mem_copy", "destination", d, dst_offset, size);
    require_resolved_range("mem_copy", "source", s, src_offset, size);

    void *       dst_ptr = static_cast<char *>(d.ptr) + dst_offset;
    const void * src_ptr = static_cast<const char *>(s.ptr) + src_offset;

    if (!d.on_device && !s.on_device) {
        if (mem_copy_site_census_enabled()) {
            mem_copy_site_census_record(profile_name, mem_copy_site_dir::H2H, size, file, line, function);
        }
        staged_wait_deps(deps, MEM_COPY_STAGED_WAIT_KIND_H2H_DEPS, file, line);
        std::memcpy(dst_ptr, src_ptr, size);
        return sycl::event{};
    }

    if (mem_copy_site_census_enabled()) {
        const mem_copy_site_dir dir =
            d.on_device ? (s.on_device ? mem_copy_site_dir::D2D : mem_copy_site_dir::H2D) : mem_copy_site_dir::D2H;
        mem_copy_site_census_record(profile_name, dir, size, file, line, function);
    }

    return ggml_sycl_memcpy_profile_submit(
        queue, profile_name, profile_metadata, profile_queue_kind, size, [&](sycl::queue & profiled_q) {
            return profiled_q.submit([&](sycl::handler & cgh) {
                add_deps(cgh, deps);
                cgh.memcpy(dst_ptr, src_ptr, size);
            });
        }, file, line, function);
}

static sycl::event mem_copy_submit(const mem_handle &               dst,
                                   size_t                           dst_offset,
                                   const mem_handle &               src,
                                   size_t                           src_offset,
                                   size_t                           size,
                                   sycl::queue &                    queue,
                                   const std::vector<sycl::event> & deps,
                                   bool                             retain_until_event,
                                   const char *                     file,
                                   int                              line,
                                   const char *                     function) {
    auto         publish_ticket = retain_until_event ? begin_retained_handle_publish() : retained_handle_publish_ticket{};
    resolved_ptr d              = dst.resolve();
    resolved_ptr s = src.resolve();
    require_resolved_range("mem_copy", "destination", d, dst_offset, size);
    require_resolved_range("mem_copy", "source", s, src_offset, size);
    // A host source copied to a device: noted when the source is file-mapped (docs/design/sycl-mmap-host-tier.md §5.3
    // "Gates"). mem_copy, mem_copy_async and unified_cache::copy_to_device_async all arrive here, once per copy.
    if (d.on_device && !s.on_device) {
        unified_cache_file_mapped_device_copy_note(static_cast<const char *>(s.ptr) + src_offset);
    }

    const int dst_device = d.on_device ? dst.device() : mem_handle::HOST_DEVICE;
    const int src_device = s.on_device ? src.device() : mem_handle::HOST_DEVICE;

    if (d.on_device && s.on_device && dst_device >= 0 && src_device >= 0 && dst_device != src_device) {
        sycl::queue & src_queue = queue_for_device_or_fallback(src_device, queue);
        sycl::queue & dst_queue = queue_for_device_or_fallback(dst_device, queue);

        mem_handle src_stage;
        const int fallback_device = queue_device_or_host(queue);
        if (!alloc_pinned_stage_handle(size, src_queue, src_device, "mem-copy-cross-device",
                                       /*require_host_usm_base=*/true, &src_stage, stage_alloc_attempt::NONTERMINAL) &&
            !alloc_pinned_stage_handle(size, dst_queue, dst_device, "mem-copy-cross-device",
                                       /*require_host_usm_base=*/true, &src_stage, stage_alloc_attempt::NONTERMINAL) &&
            // Only the LAST attempt retries and is terminal: the earlier two fall
            // through to another device, which is a better answer to pressure than
            // waiting, and the abort follows only the last.
            !alloc_pinned_stage_handle(size, queue, fallback_device, "mem-copy-cross-device",
                                       /*require_host_usm_base=*/true, &src_stage, stage_alloc_attempt::TERMINAL,
                                       k_stage_alloc_retries)) {
            GGML_ABORT("[MEM-OPS] failed to allocate %zu byte host-pinned staging buffer for device %d -> %d copy",
                       size, src_device, dst_device);
        }

        trace_mem_copy_submit("cross-d2h", src_stage, 0, src, src_offset, size, src_queue);
        sycl::event d2h =
            mem_copy_direct_submit(src_stage, 0, src, src_offset, size, src_queue, deps, "sycl.memcpy.cross_device",
                                   "role=memcpy;path=cross_device", "copy", file, line, function);

        if (queues_share_context(src_queue, dst_queue)) {
            std::vector<sycl::event> h2d_deps;
            h2d_deps.push_back(d2h);
            trace_mem_copy_submit("cross-h2d", dst, dst_offset, src_stage, 0, size, dst_queue);
            sycl::event h2d = mem_copy_direct_submit(dst, dst_offset, src_stage, 0, size, dst_queue, h2d_deps,
                                                     "sycl.memcpy.cross_device", "role=memcpy;path=cross_device",
                                                     "copy", file, line, function);
            if (retain_until_event) {
                retain_handles_until_event({ dst, src, src_stage }, h2d, std::move(publish_ticket));
            } else {
                staged_wait_event(h2d, MEM_COPY_STAGED_WAIT_KIND_CROSS, file, line);
            }
            return h2d;
        }

        staged_wait_event(d2h, MEM_COPY_STAGED_WAIT_KIND_CROSS, file, line);

        mem_handle dst_stage;
        if (!alloc_pinned_stage_handle(size, dst_queue, dst_device, "mem-copy-cross-device-dst",
                                       /*require_host_usm_base=*/true, &dst_stage, stage_alloc_attempt::NONTERMINAL) &&
            !alloc_pinned_stage_handle(size, queue, fallback_device, "mem-copy-cross-device-dst",
                                       /*require_host_usm_base=*/true, &dst_stage, stage_alloc_attempt::TERMINAL,
                                       k_stage_alloc_retries)) {
            GGML_ABORT("[MEM-OPS] failed to allocate %zu byte destination host-pinned staging buffer for device %d -> %d copy",
                       size, src_device, dst_device);
        }
        resolved_ptr src_stage_ptr = src_stage.resolve();
        resolved_ptr dst_stage_ptr = dst_stage.resolve();
        GGML_ASSERT(src_stage_ptr && dst_stage_ptr && !src_stage_ptr.on_device && !dst_stage_ptr.on_device);
        std::memcpy(dst_stage_ptr.ptr, src_stage_ptr.ptr, size);

        trace_mem_copy_submit("cross-h2d", dst, dst_offset, dst_stage, 0, size, dst_queue);
        sycl::event h2d =
            mem_copy_direct_submit(dst, dst_offset, dst_stage, 0, size, dst_queue, {}, "sycl.memcpy.cross_device",
                                   "role=memcpy;path=cross_device", "copy", file, line, function);
        if (retain_until_event) {
            retain_handles_until_event({ dst, src, src_stage, dst_stage }, h2d, std::move(publish_ticket));
        } else {
            staged_wait_event(h2d, MEM_COPY_STAGED_WAIT_KIND_CROSS, file, line);
        }
        return h2d;
    }

    sycl::queue * copy_queue = &queue;
    const int     requested_queue_device = queue_device_or_host(queue);
    if (s.on_device && src_device >= 0 && !d.on_device) {
        copy_queue = requested_queue_device == src_device ? &queue : &queue_for_device_or_fallback(src_device, queue);
    } else if (d.on_device && dst_device >= 0 && !s.on_device) {
        copy_queue = requested_queue_device == dst_device ? &queue : &queue_for_device_or_fallback(dst_device, queue);
    } else if (d.on_device && s.on_device && dst_device >= 0 && dst_device == src_device) {
        copy_queue = requested_queue_device == dst_device ? &queue : &queue_for_device_or_fallback(dst_device, queue);
    }

    if (d.on_device && !s.on_device && !host_endpoint_is_usm_accessible(src, s.ptr, *copy_queue)) {
        staged_copy_note(/*device_to_host=*/false);
        constexpr size_t max_stage_bytes = 64ull * 1024ull * 1024ull;
        const size_t     stage_bytes     = std::min(size, max_stage_bytes);
        mem_handle stage;
        if (!alloc_pinned_stage_handle(stage_bytes, *copy_queue, dst_device, "mem-copy-host-to-device",
                                       /*require_host_usm_base=*/false, &stage, stage_alloc_attempt::TERMINAL,
                                       k_stage_alloc_retries)) {
            GGML_ABORT("[MEM-OPS] failed to allocate %zu byte host-pinned staging buffer for host -> device %d copy",
                       stage_bytes, dst_device);
        }
        staged_wait_deps(deps, MEM_COPY_STAGED_WAIT_KIND_H2D_DEPS, file, line);
        resolved_ptr stage_ptr = stage.resolve();
        GGML_ASSERT(stage_ptr && !stage_ptr.on_device);
        sycl::event event;
        size_t      copied = 0;
        while (copied < size) {
            if (copied != 0) {
                staged_wait_event(event, MEM_COPY_STAGED_WAIT_KIND_H2D_CHUNK, file, line);
            }
            const size_t cur = std::min(stage_bytes, size - copied);
            std::memcpy(stage_ptr.ptr, static_cast<const char *>(s.ptr) + src_offset + copied, cur);
            event =
                mem_copy_direct_submit(dst, dst_offset + copied, stage, 0, cur, *copy_queue, {}, "sycl.memcpy.mem_ops",
                                       "role=memcpy;path=mem_ops", "copy", file, line, function);
            copied += cur;
        }
        if (retain_until_event) {
            // Released only at a graph-boundary drain, not when this copy ends.
            g_stage_retained.fetch_add(1, std::memory_order_relaxed);
            retain_handles_until_event({ dst, src, stage }, event, std::move(publish_ticket));
        } else {
            g_stage_waited.fetch_add(1, std::memory_order_relaxed);
            staged_wait_event(event, MEM_COPY_STAGED_WAIT_KIND_H2D_FINAL, file, line);
        }
        return event;
    }

    if (!d.on_device && s.on_device && !host_endpoint_is_usm_accessible(dst, d.ptr, *copy_queue)) {
        staged_copy_note(/*device_to_host=*/true);
        constexpr size_t max_stage_bytes = 64ull * 1024ull * 1024ull;
        const size_t     stage_bytes     = std::min(size, max_stage_bytes);
        mem_handle stage;
        if (!alloc_pinned_stage_handle(stage_bytes, *copy_queue, src_device, "mem-copy-device-to-host",
                                       /*require_host_usm_base=*/false, &stage, stage_alloc_attempt::TERMINAL,
                                       k_stage_alloc_retries)) {
            GGML_ABORT("[MEM-OPS] failed to allocate %zu byte host-pinned staging buffer for device %d -> host copy",
                       stage_bytes, src_device);
        }
        resolved_ptr stage_ptr = stage.resolve();
        GGML_ASSERT(stage_ptr && !stage_ptr.on_device);
        size_t copied = 0;
        while (copied < size) {
            const size_t cur = std::min(stage_bytes, size - copied);
            sycl::event  event = mem_copy_direct_submit(
                stage, 0, src, src_offset + copied, cur, *copy_queue, copied == 0 ? deps : std::vector<sycl::event>{},
                "sycl.memcpy.mem_ops", "role=memcpy;path=mem_ops", "copy", file, line, function);
            staged_wait_event(event, MEM_COPY_STAGED_WAIT_KIND_D2H, file, line);
            std::memcpy(static_cast<char *>(d.ptr) + dst_offset + copied, stage_ptr.ptr, cur);
            copied += cur;
        }
        return sycl::event{};
    }

    sycl::event event =
        mem_copy_direct_submit(dst, dst_offset, src, src_offset, size, *copy_queue, deps, "sycl.memcpy.mem_ops",
                               "role=memcpy;path=mem_ops", "copy", file, line, function);
    if (retain_until_event) {
        retain_handles_until_event({ dst, src }, event, std::move(publish_ticket));
    }
    return event;
}

static sycl::event mem_copy_submit(const mem_handle &               dst,
                                   const mem_handle &               src,
                                   size_t                           size,
                                   sycl::queue &                    queue,
                                   const std::vector<sycl::event> & deps,
                                   bool                             retain_until_event,
                                   const char *                     file,
                                   int                              line,
                                   const char *                     function) {
    return mem_copy_submit(dst, 0, src, 0, size, queue, deps, retain_until_event, file, line, function);
}

static sycl::event mem_fill_direct_submit(const mem_handle &               h,
                                          size_t                           offset,
                                          int                              value,
                                          size_t                           size,
                                          sycl::queue &                    queue,
                                          const std::vector<sycl::event> & deps,
                                          const char *                     file     = __builtin_FILE(),
                                          int                              line     = __builtin_LINE(),
                                          const char *                     function = __builtin_FUNCTION()) {
    const int    queue_device = queue_device_or_host(queue);
    resolved_ptr r            = h.resolve(queue_device);
    require_resolved_range("mem_fill", "destination", r, offset, size);

    void * ptr = static_cast<char *>(r.ptr) + offset;
    if (!r.on_device) {
        for (const sycl::event & dep : deps) {
            const_cast<sycl::event &>(dep).wait_and_throw();
        }
        std::memset(ptr, value, size);
        return sycl::event{};
    }

    const bool profile_enabled = ggml_sycl_kernel_profile_enabled();
    const ggml_sycl_profile_label profile_label =
        make_memcpy_profile_label(queue, "sycl.memcpy.mem_fill", "role=memfill;path=mem_ops", "copy", size);
    const uint64_t host_submit_begin_us =
        profile_enabled ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                    std::chrono::steady_clock::now().time_since_epoch())
                                                    .count()) :
                          0;
    const sycl_timeline_callsite callsite{ file, line, function };
    sycl::event event = queue.submit([&](sycl::handler & cgh) {
        add_deps(cgh, deps);
        cgh.memset(ptr, value, size);
    });
    const uint64_t host_submit_end_us =
        profile_enabled ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                    std::chrono::steady_clock::now().time_since_epoch())
                                                    .count()) :
                          0;
    try {
        GGML_SYCL_MEM_FILL_TEST_CHECK();
        if (profile_enabled) {
            ggml_sycl_kernel_profile_record_event(
                profile_label, event, callsite, host_submit_begin_us, host_submit_end_us);
        }
    } catch (...) {
        GGML_LOG_WARN("[SYCL] mem_fill profiler bookkeeping failed after accepted submit\n");
    }
    return event;
}

static sycl::event mem_fill_submit(const mem_handle &               h,
                                   size_t                           offset,
                                   int                              value,
                                   size_t                           size,
                                   sycl::queue &                    queue,
                                   const std::vector<sycl::event> & deps,
                                   bool                             retain_until_event) {
    auto         publish_ticket = retain_until_event ? begin_retained_handle_publish() : retained_handle_publish_ticket{};
    resolved_ptr r              = h.resolve();
    require_resolved_range("mem_fill", "destination", r, offset, size);

    sycl::queue * fill_queue = &queue;
    if (r.on_device && h.device() >= 0) {
        const int requested_queue_device = queue_device_or_host(queue);
        fill_queue = requested_queue_device == h.device() ? &queue : &queue_for_device_or_fallback(h.device(), queue);
    }

    sycl::event event = mem_fill_direct_submit(h, offset, value, size, *fill_queue, deps);

    if (retain_until_event) {
        retain_handles_until_event({ h }, event, std::move(publish_ticket));
    }
    return event;
}

sycl::event mem_copy_async(const mem_handle &               dst,
                           const mem_handle &               src,
                           size_t                           size,
                           sycl::queue &                    queue,
                           const std::vector<sycl::event> & deps,
                           const char *                     file,
                           int                              line,
                           const char *                     function) {
    return mem_copy_submit(dst, src, size, queue, deps, true, file, line, function);
}

sycl::event mem_copy_async(const mem_handle &               dst,
                           size_t                           dst_offset,
                           const mem_handle &               src,
                           size_t                           src_offset,
                           size_t                           size,
                           sycl::queue &                    queue,
                           const std::vector<sycl::event> & deps,
                           const char *                     file,
                           int                              line,
                           const char *                     function) {
    return mem_copy_submit(dst, dst_offset, src, src_offset, size, queue, deps, true, file, line, function);
}

namespace {

// The owners a submitted copy reads or writes, held from just before its submission. A publication that succeeds
// takes them all for the retained store, which releases them after the copy's event. A submission or a publication
// that throws leaves them here (retain_handles_until_event_or_keep takes nothing then) while the copy may be running,
// so they are kept: keep_handles_after_failed_wait parks them, or leaks them when they cannot be parked. Only when
// that allocation fails too are they released with the vector, which the destructor reports at ERROR. Nothing here
// waits.
struct mem_copy_owners_hold {
    std::vector<mem_handle> owners;

    mem_copy_owners_hold()                                         = default;
    mem_copy_owners_hold(const mem_copy_owners_hold &)             = delete;
    mem_copy_owners_hold & operator=(const mem_copy_owners_hold &) = delete;

    ~mem_copy_owners_hold() {
#if defined(GGML_SYCL_SCRATCH_MUTANTS)
        // The hold as a plain struct: a throw's owners go with it while the queued copy may still read them.
        if (scratch_test_mutant_on(scratch_test_mutant::HOLD_PARKS_NOTHING)) {
            return;
        }
#endif
        if (!owners.empty() && !keep_handles_after_failed_wait(owners)) {
            GGML_LOG_ERROR(
                "[MEM-OPS] %zu owners of a submitted copy could not be kept after a throw; they are released\n",
                owners.size());
        }
    }
};

// The queue mem_copy_submit copies a host source on: the caller's when it is on the destination's device.
sycl::queue & file_mapping_copy_queue(int dst_device, sycl::queue & queue) {
    return (dst_device < 0 || queue_device_or_host(queue) == dst_device) ?
               queue :
               queue_for_device_or_fallback(dst_device, queue);
}

}  // namespace

bool mem_copy_file_mapping_stage_alloc(int dst_device, size_t size, sycl::queue & queue, mem_handle * stage) {
    GGML_ASSERT(stage != nullptr && size != 0);
    // One stage of the whole size, asked for once. mem_copy_submit's staged branch caps its stage at 64 MiB, waits for
    // each chunk before it refills the stage, and sleeps between its retries; a refusal here leaves the caller to skip
    // or defer the copy instead, so the attempt is non-terminal and a refusal repeated per copy prints a sample.
    return alloc_pinned_stage_handle(size, file_mapping_copy_queue(dst_device, queue), dst_device,
                                     "mem-copy-file-mapping", /*require_host_usm_base=*/false, stage,
                                     stage_alloc_attempt::NONTERMINAL);
}

sycl::event mem_copy_from_file_mapping_staged_async(const mem_handle &               dst,
                                                    size_t                           dst_offset,
                                                    const mem_handle &               src,
                                                    size_t                           src_offset,
                                                    size_t                           size,
                                                    const mem_handle &               stage,
                                                    size_t                           stage_offset,
                                                    sycl::queue &                    queue,
                                                    const std::vector<sycl::event> & deps,
                                                    const char *                     file,
                                                    int                              line,
                                                    const char *                     function) {
    // Held to the return, so a graph-boundary drain does not report clear while the read fills the stage (a drain on
    // another thread waits that read out), nor between the submission and the publication.
    auto               publish_ticket = begin_retained_handle_publish();
    const resolved_ptr d              = dst.resolve();
    const resolved_ptr s              = src.resolve();
    const resolved_ptr stage_ptr      = stage.resolve();
    require_resolved_range("mem_copy_from_file_mapping", "destination", d, dst_offset, size);
    require_resolved_range("mem_copy_from_file_mapping", "source", s, src_offset, size);
    require_resolved_range("mem_copy_from_file_mapping", "stage", stage_ptr, stage_offset, size);
    // The caller's contract, asserted rather than refused: bytes to copy, a device destination, a host source whose
    // retained owner is a file mapping, and a host stage whose retained owner is pinned memory of the destination's
    // device. Pinned, so the device reads it with a plain copy-engine transfer and the hold below keeps it alive; of
    // the destination's device, because pinned memory is USM only in the context that allocated it, and another
    // device's slice may fault the copy (host_endpoint_is_usm_accessible). And a runtime stage, since the read writes
    // it: a host-pinned weight, KV, compute or cache entry is never one. The owners answer; no pointer is kept.
    alloc_metadata src_owner{};
    alloc_metadata stage_owner{};
    GGML_ASSERT(size != 0 && d.on_device && !s.on_device && src.owner_metadata(&src_owner) &&
                src_owner.tier == alloc_tier::FILE_MAPPED && !stage_ptr.on_device &&
                stage.owner_metadata(&stage_owner) && stage_owner.tier == alloc_tier::HOST_PINNED &&
                stage_owner.device == dst.device() &&
                (stage_owner.role == alloc_role::STAGING || stage_owner.role == alloc_role::EXPERT_STAGING));
    sycl::queue & copy_queue = file_mapping_copy_queue(dst.device(), queue);

    // Noted where the read is made: this path does not reach mem_copy_submit, whose entry notes the rest.
    unified_cache_file_mapped_device_copy_note(static_cast<const char *>(s.ptr) + src_offset);
    // The mapping's segments are read-only, so nothing on the host orders this read; `deps` order only the device's
    // write into `dst`.
    std::memcpy(static_cast<char *>(stage_ptr.ptr) + stage_offset, static_cast<const char *>(s.ptr) + src_offset, size);

    mem_copy_owners_hold hold;
    hold.owners = { dst, src, stage };
    // A profiler row of its own (the metadata is part of a row's key), so a profile tells the bounce from other copies.
    const sycl::event event =
        mem_copy_direct_submit(dst, dst_offset, stage, stage_offset, size, copy_queue, deps, "sycl.memcpy.mem_ops",
                               "role=memcpy;path=file_mapping", "copy", file, line, function);
    retain_handles_until_event_or_keep(hold.owners, event);
    g_stage_retained.fetch_add(1, std::memory_order_relaxed);
    return event;
}

sycl::event mem_copy_from_file_mapping_async(const mem_handle &               dst,
                                             size_t                           dst_offset,
                                             const mem_handle &               src,
                                             size_t                           src_offset,
                                             size_t                           size,
                                             sycl::queue &                    queue,
                                             const std::vector<sycl::event> & deps,
                                             bool *                           refused,
                                             const char *                     file,
                                             int                              line,
                                             const char *                     function) {
    // Taken before the stage exists and held to the return, so a graph-boundary drain does not report clear while
    // the stage is allocated and not yet published, the read into it included (a drain on another thread waits that
    // read out), nor between the submission and the publication.
    auto               publish_ticket = begin_retained_handle_publish();
    const resolved_ptr d              = dst.resolve();
    const resolved_ptr s              = src.resolve();
    require_resolved_range("mem_copy_from_file_mapping", "destination", d, dst_offset, size);
    require_resolved_range("mem_copy_from_file_mapping", "source", s, src_offset, size);
    // The caller's contract, asserted rather than refused, and before the stage is asked for, so a broken contract
    // stops the process instead of reading as a refusal: somewhere to report a refusal, bytes to copy, a device
    // destination, and a host source whose retained owner is a file mapping.
    alloc_metadata src_owner{};
    GGML_ASSERT(refused != nullptr && size != 0 && d.on_device && !s.on_device && src.owner_metadata(&src_owner) &&
                src_owner.tier == alloc_tier::FILE_MAPPED);
    *refused = false;

    mem_handle stage;
    if (!mem_copy_file_mapping_stage_alloc(dst.device(), size, queue, &stage)) {
        *refused = true;
#if defined(GGML_SYCL_SCRATCH_MUTANTS)
        // A refusal the caller is not told of: it takes the empty event for its copy's.
        if (scratch_test_mutant_on(scratch_test_mutant::REFUSAL_UNREPORTED)) {
            *refused = false;
        }
#endif
        return sycl::event{};
    }
    return mem_copy_from_file_mapping_staged_async(dst, dst_offset, src, src_offset, size, stage, 0, queue, deps, file,
                                                   line, function);
}

sycl::event mem_fill_async(const mem_handle &               h,
                           int                              value,
                           size_t                           size,
                           sycl::queue &                    queue,
                           const std::vector<sycl::event> & deps) {
    return mem_fill_submit(h, 0, value, size, queue, deps, true);
}

sycl::event mem_fill_async(const mem_handle &               h,
                           size_t                           offset,
                           int                              value,
                           size_t                           size,
                           sycl::queue &                    queue,
                           const std::vector<sycl::event> & deps) {
    return mem_fill_submit(h, offset, value, size, queue, deps, true);
}

sycl::event mem_copy_ptr_async(void *                           dst,
                               const void *                     src,
                               size_t                           size,
                               sycl::queue &                    queue,
                               const std::vector<sycl::event> & deps) {
    // The pointer chokepoint of the outside-materialization counter (§5.3 "Gates"): a copy of file-mapped bytes to a
    // registered device allocation is noted. The note asks about the destination itself, after its cheaper checks.
    unified_cache_file_mapped_device_copy_note(src, dst);
    if (deps.empty()) {
        return queue.memcpy(dst, src, size);
    }
    return queue.submit([&](sycl::handler & cgh) {
        cgh.depends_on(deps);
        cgh.memcpy(dst, src, size);
    });
}

// Submission can itself block on staged waits. Only time the returned event here.
static void mem_copy_sync_wait(sycl::event & event, const char * file, int line) {
    if (!q4r_copy_trace_enabled()) {
        event.wait_and_throw();
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    event.wait_and_throw();
    const auto t1 = std::chrono::steady_clock::now();
    q4r_wait_record(t0, t1, file, line, "sync");
}

void mem_copy(const mem_handle &               dst,
              const mem_handle &               src,
              size_t                           size,
              sycl::queue &                    queue,
              const std::vector<sycl::event> & deps,
              const char *                     file,
              int                              line,
              const char *                     function) {
    auto event = mem_copy_submit(dst, src, size, queue, deps, false, file, line, function);
    mem_copy_sync_wait(event, file, line);
}

void mem_copy(const mem_handle &               dst,
              size_t                           dst_offset,
              const mem_handle &               src,
              size_t                           src_offset,
              size_t                           size,
              sycl::queue &                    queue,
              const std::vector<sycl::event> & deps,
              const char *                     file,
              int                              line,
              const char *                     function) {
    auto event = mem_copy_submit(dst, dst_offset, src, src_offset, size, queue, deps, false, file, line, function);
    mem_copy_sync_wait(event, file, line);
}

void mem_fill(const mem_handle &               h,
              int                              value,
              size_t                           size,
              sycl::queue &                    queue,
              const std::vector<sycl::event> & deps) {
    mem_fill_submit(h, 0, value, size, queue, deps, false).wait_and_throw();
}

void mem_fill(const mem_handle &               h,
              size_t                           offset,
              int                              value,
              size_t                           size,
              sycl::queue &                    queue,
              const std::vector<sycl::event> & deps) {
    mem_fill_submit(h, offset, value, size, queue, deps, false).wait_and_throw();
}

}  // namespace ggml_sycl
