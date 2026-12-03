//
// mem_copy of a mapped source takes the bounce, mem_copy_from_file_mapping_async copies one through its own stage with
// no staged branch, reports a stage it cannot mint with nothing copied or parked, and keeps the copy's owners when a
// publication throws after the copy is queued, mem_copy_from_file_mapping_staged_async copies one through a stage its
// caller minted, at the caller's offset, and the outside-materialization counter counts a device-bound copy of mapped
// bytes at each named chokepoint outside a materialization and none inside one
// (docs/design/sycl-mmap-host-tier.md §5.3 "Gates", §7 C4 test-sycl-file-mapped-bounce).
//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//
// Each case maps a fixture file through the FILE_MAPPED front door on device 0's cache and copies the mapping into a
// device RUNTIME buffer.
// - "bounce": mem_copy. A mapped page is not USM (host_ptr_is_usm_accessible is false for it), so the copy takes the
//   staged host->device branch: the submitting thread's staged-copy census rises by exactly one, and the device buffer
//   reads back the file's bytes.
// - "inside-materialization": the same mem_copy with a file_mapped_materialization_scope open on this thread moves
//   the counter by 0.
// - "outside": one copy through each chokepoint, with no scope open and no load transaction, moves the counter by
//   exactly 1: mem_copy, mem_copy_async, mem_copy_ptr_async, unified_cache::copy_to_device_async,
//   mem_copy_from_file_mapping_async and mem_copy_from_file_mapping_staged_async. stream_dma refuses a mapped source
//   before it copies, so its chokepoint moves the counter by 0 here. Then the `[FILE-MAPPED] counters:` line prints,
//   and its two fields read the two counters.
// - "from-file-mapping": mem_copy_from_file_mapping_async copies a range of the mapping that starts and ends inside a
//   page into an offset of the filled device buffer, with a materialization scope open. The buffer reads back the
//   file's bytes in the range and the fill outside it, the submitting thread's staged-copy census does not move (the
//   copy takes no staged branch, and "bounce" shows the census counting one), and neither does the counter.
// - "from-file-mapping-staged": mem_copy_file_mapping_stage_alloc mints a stage one page and three bytes longer than
//   the range, whose head the case fills, and mem_copy_from_file_mapping_staged_async copies the same range as
//   "from-file-mapping" through it at that offset, with a materialization scope open. The device buffer reads back as
//   in "from-file-mapping", the stage's head still holds the case's fill (the read went to the offset), and neither
//   the census nor the counter moves.
// - "refused": the same range as "from-file-mapping", behind a host task that holds the queue, with the host ledger's
//   COORDINATOR_NULL point failing the test thread's owner requests, so the stage is refused at its one attempt.
//   mem_copy_from_file_mapping_async sets *refused, the point fired once, the event it returns is complete while the
//   host task still holds the queue (a default event; a copy behind the held queue could not be), no handle is parked,
//   and once the host task is let go and the queue drained the filled buffer still holds the fill in every byte.
// - "publication-throws": the same range as "from-file-mapping", with the next retained-handle publication made to
//   throw. The copy is submitted before the publication, so the call throws std::bad_alloc after its copy is queued;
//   the hold that keeps the copy's owners parks the destination, the source and the stage, so the parked count rises
//   by exactly 3, and after the queue drains the buffer reads back the file's bytes in the range and the fill outside
//   it: the queued copy ran on live memory.
// Two mutants, runtime seams in mem-ops.cpp, each a registration of its own that passes only on its case's FAIL line:
// - hold-parks-nothing: the owner hold keeps nothing a throw left, so "publication-throws" sees the parked count rise
//   by 0. The one owner it releases for good is the stage, which goes back to the pinned pool, whose chunk stays
//   mapped until the cache goes: the copy still queued reads mapped memory, and the case reaches its FAIL line.
// - refusal-unreported: a refused stage leaves *refused false, so "refused" reports it unset.

#include "../mem-ops.hpp"
#include "file-mapped-test-common.hpp"

#include <atomic>
#include <new>
#include <thread>

using namespace ggml_sycl;
using scratch_return_test::checks;

namespace {

struct bounce_fixture {
    unified_cache *                cache = nullptr;
    file_mapped_test::fixture_file file{ 16 };
    mem_handle                     mapping;
    void *                         mapped = nullptr;
    mem_handle                     dst;
    void *                         dst_ptr = nullptr;
};

// The mapping and a device buffer of its size. False, with the case VOID, when any of them is missing.
bool bounce_open(checks & c, bounce_fixture & f) {
    if (!file_mapped_test::entry_ok(c)) {
        return false;
    }
    if (ggml_backend_sycl_init(0) == nullptr) {
        c.void_case("ggml_backend_sycl_init(0) failed");
        return false;
    }
    f.cache = get_unified_cache_for_device(0);
    if (f.cache == nullptr) {
        c.void_case("device 0 has no unified cache");
        return false;
    }
    if (!f.file.ok) {
        c.void_case("the fixture file could not be written");
        return false;
    }
    f.mapping = file_mapped_test::map_whole(c, f.file, 0);
    if (!f.mapping.valid()) {
        return false;
    }
    const resolved_ptr view = f.mapping.resolve();
    if (!view || view.on_device || !alloc_registry::instance().is_file_mapped(view.ptr)) {
        c.void_case("the mapping did not resolve to a host pointer the registry names FILE_MAPPED");
        return false;
    }
    f.mapped = view.ptr;

    alloc_request req{};
    req.queue                                     = &f.cache->get_queue();
    req.device                                    = 0;
    req.size                                      = f.file.size;
    req.intent.role                               = alloc_role::STAGING;
    req.intent.category                           = runtime_category::STAGING;
    req.intent.constraints.must_device            = true;
    req.intent.constraints.prefer_vram_zone       = vram_zone_id::RUNTIME;
    req.intent.constraints.forbid_vram_zone_spill = true;
    f.dst                                         = unified_allocate(req);
    const resolved_ptr dst_view                   = f.dst.valid() ? f.dst.resolve() : resolved_ptr{};
    if (!dst_view || !dst_view.on_device) {
        c.void_case("the RUNTIME zone refused the device buffer");
        return false;
    }
    f.dst_ptr = dst_view.ptr;
    return true;
}

int run_bounce(checks & c) {
    bounce_fixture f;
    if (!bounce_open(c, f)) {
        return c.status();
    }
    sycl::queue &  q      = f.cache->get_queue();
    const uint64_t before = mem_copy_staged_wait_census_this_thread().staged_h2d;
    mem_copy(f.dst, f.mapping, f.file.size, q);
    const uint64_t after = mem_copy_staged_wait_census_this_thread().staged_h2d;
    c.expect(after == before + 1, "mem_copy of a FILE_MAPPED source took " + std::to_string(after - before) +
                                      " staged host->device branch(es), expected 1: the bounce was not taken");

    std::vector<uint8_t> out(f.file.size, 0);
    mem_copy(mem_handle::from_direct(out.data(), GGML_LAYOUT_AOS, false, mem_handle::HOST_DEVICE, f.file.size), f.dst,
             f.file.size, q);
    for (size_t i = 0; i < f.file.size; ++i) {
        if (out[i] != file_mapped_test::pattern(i)) {
            c.fail("the device buffer reads byte " + std::to_string(i) + " back wrong after the bounce");
            break;
        }
    }
    fprintf(stderr, "[FILE-MAPPED-BOUNCE] staged h2d %llu -> %llu\n", static_cast<unsigned long long>(before),
            static_cast<unsigned long long>(after));
    return c.status();
}

int run_inside(checks & c) {
    bounce_fixture f;
    if (!bounce_open(c, f)) {
        return c.status();
    }
    const uint64_t before = unified_cache_file_mapped_device_copies_outside_materialization();
    {
        file_mapped_materialization_scope materialization;
        mem_copy(f.dst, f.mapping, f.file.size, f.cache->get_queue());
    }
    const uint64_t after = unified_cache_file_mapped_device_copies_outside_materialization();
    c.expect(after == before, "mem_copy inside a materialization moved the outside-materialization counter by " +
                                  std::to_string(after - before) + ", expected 0");
    return c.status();
}

int run_outside(checks & c) {
    bounce_fixture f;
    if (!bounce_open(c, f)) {
        return c.status();
    }
    sycl::queue &  q     = f.cache->get_queue();
    const size_t   bytes = f.file.size;
    const uint64_t start = unified_cache_file_mapped_device_copies_outside_materialization();

    struct chokepoint {
        const char * name;
        uint64_t     expected;
    };

    auto copy_through = [&](const char * name) {
        if (std::strcmp(name, "mem_copy") == 0) {
            mem_copy(f.dst, f.mapping, bytes, q);
        } else if (std::strcmp(name, "mem_copy_async") == 0) {
            mem_copy_async(f.dst, f.mapping, bytes, q).wait_and_throw();
        } else if (std::strcmp(name, "mem_copy_ptr_async") == 0) {
            mem_copy_ptr_async(f.dst_ptr, f.mapped, bytes, q).wait_and_throw();
        } else if (std::strcmp(name, "copy_to_device_async") == 0) {
            f.cache->copy_to_device_async_for_testing(f.dst_ptr, f.mapped, bytes).wait_and_throw();
        } else if (std::strcmp(name, "mem_copy_from_file_mapping_async") == 0) {
            bool        refused = true;
            sycl::event copied  = mem_copy_from_file_mapping_async(f.dst, 0, f.mapping, 0, bytes, q, {}, &refused);
            c.expect(!refused, "mem_copy_from_file_mapping_async found no pinned stage");
            if (!refused) {
                copied.wait_and_throw();
            }
        } else if (std::strcmp(name, "mem_copy_from_file_mapping_staged_async") == 0) {
            mem_handle stage;
            const bool minted = mem_copy_file_mapping_stage_alloc(f.dst.device(), bytes, q, &stage);
            c.expect(minted, "mem_copy_file_mapping_stage_alloc found no pinned stage");
            if (minted) {
                mem_copy_from_file_mapping_staged_async(f.dst, 0, f.mapping, 0, bytes, stage, 0, q, {})
                    .wait_and_throw();
            }
        } else {
            cache_ptr_view src{};
            src.ptr      = f.mapped;
            src.size     = bytes;
            src.location = cache_location::HOST_MMAP;
            const unified_cache::dma_stream_result r =
                f.cache->stream_dma(src, bytes, 0, 0,
                                    [](sycl::queue &, void *, size_t, size_t, const void *,
                                       const std::vector<sycl::event> &) { return sycl::event{}; },
                                    nullptr, {});
            c.expect(r.refused_file_mapped, "stream_dma did not refuse the FILE_MAPPED source");
        }
    };
    const chokepoint points[] = {
        { "mem_copy",                                1 },
        { "mem_copy_async",                          1 },
        { "mem_copy_ptr_async",                      1 },
        { "copy_to_device_async",                    1 },
        { "mem_copy_from_file_mapping_async",        1 },
        { "mem_copy_from_file_mapping_staged_async", 1 },
        { "stream_dma",                              0 },
    };
    for (const chokepoint & p : points) {
        const uint64_t before = unified_cache_file_mapped_device_copies_outside_materialization();
        copy_through(p.name);
        const uint64_t after = unified_cache_file_mapped_device_copies_outside_materialization();
        c.expect(after - before == p.expected, std::string(p.name) +
                                                   " of a FILE_MAPPED source outside a materialization moved the "
                                                   "counter by " +
                                                   std::to_string(after - before) + ", expected " +
                                                   std::to_string(p.expected));
    }
    const uint64_t copies   = unified_cache_file_mapped_device_copies_outside_materialization();
    const uint64_t refusals = unified_cache_stream_dma_file_mapped_refusals();

    unified_cache_file_mapped_counters_log();
    const std::vector<std::string> lines = host_ledger_test_harness::log_lines_containing("[FILE-MAPPED] counters:");
    if (lines.empty()) {
        c.fail("no [FILE-MAPPED] counters: line");
        return c.status();
    }
    const std::string & line = lines.back();
    c.expect(host_ledger_test_harness::printed(line, "stream_dma_refusals") == refusals,
             "the counters line's stream_dma_refusals does not read the refusal counter " + std::to_string(refusals));
    c.expect(host_ledger_test_harness::printed(line, "device_copies_outside_materialization") == copies,
             "the counters line's device_copies_outside_materialization does not read the counter " +
                 std::to_string(copies));
    fprintf(stderr, "[FILE-MAPPED-BOUNCE] outside-materialization counter %llu -> %llu\n",
            static_cast<unsigned long long>(start), static_cast<unsigned long long>(copies));
    return c.status();
}

// The range "from-file-mapping" copies, which the staged, the refused and the publication-throws cases copy too: it
// starts and ends inside a page of the 16-page mapping and lands one page into the destination.
struct copy_range {
    size_t page;
    size_t src_offset;
    size_t dst_offset;
    size_t bytes;
};

copy_range copy_range_inside_pages(const bounce_fixture & f) {
    const size_t page = f.file.size / 16;
    return { page, 3 * page + 5, page, 8 * page + 11 };
}

// The byte those cases fill the destination with before they copy; outside the range it reads back unchanged.
constexpr int k_dst_fill = 0x5a;

// The filled buffer reads back the file's bytes in the range when `copied`, and the fill in every other byte. One
// FAIL line, at the first byte that differs.
void expect_readback(checks & c, bounce_fixture & f, sycl::queue & q, const copy_range & r, bool copied) {
    std::vector<uint8_t> out(f.file.size, 0);
    mem_copy(mem_handle::from_direct(out.data(), GGML_LAYOUT_AOS, false, mem_handle::HOST_DEVICE, f.file.size), f.dst,
             f.file.size, q);
    for (size_t i = 0; i < f.file.size; ++i) {
        const bool          in_range = copied && i >= r.dst_offset && i < r.dst_offset + r.bytes;
        const unsigned char want     = in_range ? file_mapped_test::pattern(r.src_offset + (i - r.dst_offset)) :
                                                  static_cast<unsigned char>(k_dst_fill);
        if (out[i] != want) {
            c.fail("the device buffer reads byte " + std::to_string(i) + " back as " + std::to_string(out[i]) +
                   ", expected " + std::to_string(want) + (in_range ? " (the file's)" : " (the fill)"));
            return;
        }
    }
}

int run_from_file_mapping(checks & c) {
    bounce_fixture f;
    if (!bounce_open(c, f)) {
        return c.status();
    }
    sycl::queue &    q = f.cache->get_queue();
    const copy_range r = copy_range_inside_pages(f);
    mem_fill(f.dst, k_dst_fill, f.file.size, q);

    const uint64_t staged_before  = mem_copy_staged_wait_census_this_thread().staged_h2d;
    const uint64_t counter_before = unified_cache_file_mapped_device_copies_outside_materialization();
    bool           refused        = true;
    sycl::event    copied;
    {
        file_mapped_materialization_scope materialization;
        copied =
            mem_copy_from_file_mapping_async(f.dst, r.dst_offset, f.mapping, r.src_offset, r.bytes, q, {}, &refused);
    }
    const uint64_t staged  = mem_copy_staged_wait_census_this_thread().staged_h2d - staged_before;
    const uint64_t counted = unified_cache_file_mapped_device_copies_outside_materialization() - counter_before;
    if (refused) {
        c.void_case("mem_copy_from_file_mapping_async found no pinned stage of " + std::to_string(r.bytes) + " bytes");
        return c.status();
    }
    copied.wait_and_throw();
    c.expect(staged == 0, "mem_copy_from_file_mapping_async took " + std::to_string(staged) +
                              " staged host->device branch(es), expected 0");
    c.expect(counted == 0, "mem_copy_from_file_mapping_async inside a materialization moved the counter by " +
                               std::to_string(counted) + ", expected 0");

    expect_readback(c, f, q, r, /*copied=*/true);
    fprintf(stderr, "[FILE-MAPPED-BOUNCE] from-file-mapping bytes=%zu staged_h2d_delta=%llu counter_delta=%llu\n",
            r.bytes, static_cast<unsigned long long>(staged), static_cast<unsigned long long>(counted));
    return c.status();
}

int run_from_file_mapping_staged(checks & c) {
    bounce_fixture f;
    if (!bounce_open(c, f)) {
        return c.status();
    }
    sycl::queue &    q            = f.cache->get_queue();
    const copy_range r            = copy_range_inside_pages(f);
    const size_t     stage_offset = r.page + 3;
    constexpr int    head_fill    = 0xa5;
    mem_fill(f.dst, k_dst_fill, f.file.size, q);

    mem_handle stage;
    if (!mem_copy_file_mapping_stage_alloc(f.dst.device(), stage_offset + r.bytes, q, &stage)) {
        c.void_case("mem_copy_file_mapping_stage_alloc found no pinned stage of " +
                    std::to_string(stage_offset + r.bytes) + " bytes");
        return c.status();
    }
    const resolved_ptr stage_view = stage.resolve();
    if (!stage_view || stage_view.on_device) {
        c.fail("the minted stage does not resolve on the host");
        return c.status();
    }
    std::memset(stage_view.ptr, head_fill, stage_offset);

    const uint64_t staged_before  = mem_copy_staged_wait_census_this_thread().staged_h2d;
    const uint64_t counter_before = unified_cache_file_mapped_device_copies_outside_materialization();
    sycl::event    copied;
    {
        file_mapped_materialization_scope materialization;
        copied = mem_copy_from_file_mapping_staged_async(f.dst, r.dst_offset, f.mapping, r.src_offset, r.bytes, stage,
                                                         stage_offset, q, {});
    }
    const uint64_t staged  = mem_copy_staged_wait_census_this_thread().staged_h2d - staged_before;
    const uint64_t counted = unified_cache_file_mapped_device_copies_outside_materialization() - counter_before;
    copied.wait_and_throw();
    c.expect(staged == 0, "mem_copy_from_file_mapping_staged_async took " + std::to_string(staged) +
                              " staged host->device branch(es), expected 0");
    c.expect(counted == 0, "mem_copy_from_file_mapping_staged_async inside a materialization moved the counter by " +
                               std::to_string(counted) + ", expected 0");

    // The copy is done, so the stage is the case's again.
    const unsigned char * head = static_cast<const unsigned char *>(stage.resolve().ptr);
    for (size_t i = 0; i < stage_offset; ++i) {
        if (head[i] != static_cast<unsigned char>(head_fill)) {
            c.fail("the stage's head byte " + std::to_string(i) + " reads " + std::to_string(head[i]) +
                   ", expected the case's fill: the read did not go to the stage offset");
            break;
        }
    }

    expect_readback(c, f, q, r, /*copied=*/true);
    fprintf(stderr,
            "[FILE-MAPPED-BOUNCE] from-file-mapping-staged bytes=%zu stage_offset=%zu staged_h2d_delta=%llu "
            "counter_delta=%llu\n",
            r.bytes, stage_offset, static_cast<unsigned long long>(staged), static_cast<unsigned long long>(counted));
    return c.status();
}

// The COORDINATOR_NULL point fails an owner request at its coordinator lookup. A stage request is pinned, not
// HOST_CPU, so it takes no ledger charge, and that lookup is the first hook it passes: the refusal comes from the
// stage and from nothing before it. Only the test thread's requests fire, so a backend worker's allocation is not
// refused and does not move the count.
std::thread::id  g_refuse_thread;
std::atomic<int> g_refuse_fired{ 0 };

int32_t refuse_stage_hook(int32_t point, int32_t /*arg*/) {
    if (point != GGML_SYCL_TEST_HOST_LEDGER_POINT_COORDINATOR_NULL || std::this_thread::get_id() != g_refuse_thread) {
        return 0;
    }
    g_refuse_fired.fetch_add(1, std::memory_order_acq_rel);
    return 1;
}

// Read by the host task that holds the queue. A global, so a task that runs after the case returned still reads live
// memory.
std::atomic<bool> g_queue_hold_open{ false };

// Lets the holding host task go and takes the hook off, on every exit of the case.
struct refuse_scope {
    refuse_scope() {
        g_refuse_thread = std::this_thread::get_id();
        g_refuse_fired.store(0, std::memory_order_release);
        g_queue_hold_open.store(false, std::memory_order_release);
    }

    refuse_scope(const refuse_scope &)             = delete;
    refuse_scope & operator=(const refuse_scope &) = delete;

    ~refuse_scope() {
        disarm();
        release();
    }

    void arm() {
        (void) ggml_sycl_test_host_ledger_hook(GGML_SYCL_TEST_HOST_LEDGER_POINT_COORDINATOR_NULL, refuse_stage_hook);
    }

    void disarm() {
        (void) ggml_sycl_test_host_ledger_hook(GGML_SYCL_TEST_HOST_LEDGER_POINT_COORDINATOR_NULL, nullptr);
    }

    void release() { g_queue_hold_open.store(true, std::memory_order_release); }
};

int run_refused(checks & c) {
    bounce_fixture f;
    if (!bounce_open(c, f)) {
        return c.status();
    }
    sycl::queue &    q = f.cache->get_queue();
    const copy_range r = copy_range_inside_pages(f);
    mem_fill(f.dst, k_dst_fill, f.file.size, q);

    refuse_scope      scope;
    // A copy submitted behind this task cannot complete before the case lets it go, so an event that reads complete
    // while it holds the queue is no copy's.
    const sycl::event held = q.submit([](sycl::handler & cgh) {
        cgh.host_task([] {
            while (!g_queue_hold_open.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        });
    });

    const size_t retained_before = graph_retained_handle_count();
    bool         refused         = false;
    scope.arm();
    const sycl::event copied =
        mem_copy_from_file_mapping_async(f.dst, r.dst_offset, f.mapping, r.src_offset, r.bytes, q, { held }, &refused);
    scope.disarm();
    const bool complete_while_held =
        copied.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
    const size_t retained_after = graph_retained_handle_count();
    const int    fired          = g_refuse_fired.load(std::memory_order_acquire);
    scope.release();
    q.wait();

    c.expect(refused, "mem_copy_from_file_mapping_async did not set *refused when its stage was refused");
    c.expect(fired == 1, "the COORDINATOR_NULL point fired " + std::to_string(fired) +
                             " time(s) on the test thread, expected 1: one stage, asked once");
    c.expect(complete_while_held,
             "the refusal returned an event not complete while the queue is held: no default event");
    c.expect(retained_after == retained_before, "the refusal moved the parked-handle count from " +
                                                    std::to_string(retained_before) + " to " +
                                                    std::to_string(retained_after) + ", expected no change");
    expect_readback(c, f, q, r, /*copied=*/false);
    fprintf(stderr, "[FILE-MAPPED-BOUNCE] refused bytes=%zu refused=%d fired=%d parked %zu -> %zu\n", r.bytes,
            refused ? 1 : 0, fired, retained_before, retained_after);
    return c.status();
}

int run_publication_throws(checks & c) {
    bounce_fixture f;
    if (!bounce_open(c, f)) {
        return c.status();
    }
    sycl::queue &    q = f.cache->get_queue();
    const copy_range r = copy_range_inside_pages(f);
    mem_fill(f.dst, k_dst_fill, f.file.size, q);

    const size_t retained_before = graph_retained_handle_count();
    bool         refused         = false;
    bool         threw           = false;
    fail_next_retained_handle_publication_for_test();
    try {
        (void) mem_copy_from_file_mapping_async(f.dst, r.dst_offset, f.mapping, r.src_offset, r.bytes, q, {}, &refused);
    } catch (const std::bad_alloc &) {
        threw = true;
    }
    const size_t retained_after = graph_retained_handle_count();
    if (!threw && refused) {
        c.void_case("mem_copy_from_file_mapping_async found no pinned stage of " + std::to_string(r.bytes) +
                    " bytes, so it published nothing that could throw");
        return c.status();
    }
    c.expect(threw, "mem_copy_from_file_mapping_async did not throw when its retained-handle publication failed");
    c.expect(retained_after == retained_before + 3,
             "the parked-handle count rose by " + std::to_string(retained_after - retained_before) +
                 " after the publication threw, expected 3: the destination, the source and the stage");
    q.wait();
    expect_readback(c, f, q, r, /*copied=*/true);
    fprintf(stderr, "[FILE-MAPPED-BOUNCE] publication-throws bytes=%zu threw=%d parked %zu -> %zu\n", r.bytes,
            threw ? 1 : 0, retained_before, retained_after);
    // The copy is done, so the parked owners may go, and nothing else in this child would let them go: left parked,
    // they keep the destination, the mapping and the stage live after the fixture releases its own handles.
    release_graph_retained_handles();
    return c.status();
}

int run_case(const scratch_return_test::child_args & a) {
    if (!scratch_return_test::child_begin(a)) {
        return 2;
    }
    checks c{ a.case_name.c_str() };
    if (a.case_name == "bounce") {
        return run_bounce(c);
    }
    if (a.case_name == "inside-materialization") {
        return run_inside(c);
    }
    if (a.case_name == "outside") {
        return run_outside(c);
    }
    if (a.case_name == "from-file-mapping") {
        return run_from_file_mapping(c);
    }
    if (a.case_name == "from-file-mapping-staged") {
        return run_from_file_mapping_staged(c);
    }
    if (a.case_name == "refused") {
        return run_refused(c);
    }
    if (a.case_name == "publication-throws") {
        return run_publication_throws(c);
    }
    fprintf(stderr, "unknown case '%s'\n", a.case_name.c_str());
    return 2;
}

}  // namespace

int main(int argc, char ** argv) {
    static const std::vector<const char *> all = {
        "bounce",  "inside-materialization", "outside", "from-file-mapping", "from-file-mapping-staged",
        "refused", "publication-throws"
    };
    return file_mapped_test::gated_main(argc, argv, all, run_case, std::chrono::minutes(2));
}
