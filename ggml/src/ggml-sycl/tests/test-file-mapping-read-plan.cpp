// Host tests of file-mapping-read-plan.hpp: the decisions of a mapped window's read on a file-mapping read pool.
//
// What this proves: a window's spans are accepted only in ascending, disjoint, non-empty order inside the stage; the
// rows of a read, split into any chunks, visit every byte of every item exactly once and no gap byte; a refusal's line
// prints at the first refusal of its reason and at each power of two; and the copy queue's recycle point frees the
// later of a pending and a closed flush only after a wait that returned. What it does not prove: that
// mem_copy_from_file_mapping_window_async and the copy queue's recycle point call these (the source contract
// test-sycl-file-mapping-window-source.py pins that), nor anything a device shows (test-sycl-file-mapped-bounce).

#include "file-mapping-read-plan.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using ggml_sycl::copy_job_signal_flushes;
using ggml_sycl::cpu_job_signal_mark;
using ggml_sycl::cpu_job_signal_ring;
using ggml_sycl::file_mapping_read_span;
using ggml_sycl::mem_copy_window_refusal;

static int g_failures = 0;

static void expect(bool cond, const char * what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

static bool valid(const std::vector<file_mapping_read_span> & s, size_t stage_size) {
    return ggml_sycl::file_mapping_read_spans_valid(s.data(), s.size(), stage_size);
}

static void case_spans_valid() {
    const std::vector<file_mapping_read_span> good = {
        { 0,    4096, 100  },
        { 256,  0,    5000 },
        { 5376, 77,   1    },
    };
    expect(valid(good, 5377), "ascending disjoint spans inside the stage are refused");
    expect(!valid(good, 5376), "a span that ends past the stage is accepted");
    expect(!valid({}, 4096), "an empty window is accepted");
    expect(!valid(
               {
                   { 0, 0, 0 }
    },
               4096),
           "a span with no bytes is accepted");
    expect(!valid(
               {
                   { 0,   0, 300 },
                   { 256, 0, 10  }
    },
               4096),
           "overlapping spans are accepted");
    expect(!valid(
               {
                   { 512, 0, 10 },
                   { 0,   0, 10 }
    },
               4096),
           "spans out of stage order are accepted");
    expect(!valid(
               {
                   { SIZE_MAX - 4, 0, 10 }
    },
               SIZE_MAX),
           "a span whose end overflows is accepted");
    expect(!valid(
               {
                   { 0, SIZE_MAX - 4, 10 }
    },
               4096),
           "a span whose source end overflows is accepted");

    // A read's rows are the int CpuRowWorkers::run takes, so INT_MAX rows is the largest window a read can serve.
    const size_t                 int_rows = static_cast<size_t>(INT_MAX) * ggml_sycl::FILE_MAPPING_READ_ROW_BYTES;
    const file_mapping_read_span largest{ 0, 0, int_rows };
    const file_mapping_read_span too_many{ 0, 0, int_rows + 1 };
    expect(ggml_sycl::file_mapping_read_rows(int_rows) == INT_MAX, "a read of INT_MAX pages is not INT_MAX rows");
    expect(ggml_sycl::file_mapping_read_spans_valid(&largest, 1, SIZE_MAX), "a window of INT_MAX rows is refused");
    expect(!ggml_sycl::file_mapping_read_spans_valid(&too_many, 1, SIZE_MAX),
           "a window of more than INT_MAX rows is accepted");
}

static void case_rows() {
    expect(ggml_sycl::file_mapping_read_rows(0) == 0, "a read of no bytes has rows");
    expect(ggml_sycl::file_mapping_read_rows(1) == 1, "a read of one byte is not one row");
    expect(ggml_sycl::file_mapping_read_rows(4096) == 1, "a read of one page is not one row");
    expect(ggml_sycl::file_mapping_read_rows(4097) == 2, "a read one byte past a page is not two rows");
    // The median window of the Qwen3.8 prompt measurement: 68 experts of 921600 bytes, each start rounded up to 256.
    std::vector<file_mapping_read_span> window;
    size_t                              at = 0;
    for (int i = 0; i < 68; ++i) {
        window.push_back({ at, static_cast<size_t>(i) * 921600, 921600 });
        at = (at + 921600 + 255) / 256 * 256;
    }
    const size_t extent = ggml_sycl::file_mapping_read_extent(window.data(), window.size());
    expect(extent == 68u * 921600u, "the extent of a window of 68 experts is not their bytes");
    expect(ggml_sycl::file_mapping_read_rows(extent) == 15300, "a window of 68 experts is not 15300 rows");
    expect(valid(window, extent), "the window of 68 experts is refused");
}

// Every byte of every item exactly once and no gap byte, for the rows split into chunks of `chunk_rows` rows.
static void check_visit(const std::vector<file_mapping_read_span> & spans, int chunk_rows, const char * what) {
    // The extent from the spans themselves, so the bookkeeping below does not depend on the header under test.
    const size_t               extent = spans.back().stage_offset + spans.back().size;
    const int                  rows   = ggml_sycl::file_mapping_read_rows(extent);
    std::vector<int>           seen(extent, 0);
    std::vector<unsigned char> is_item(extent, 0);
    for (const file_mapping_read_span & s : spans) {
        for (size_t b = 0; b < s.size; ++b) {
            is_item[s.stage_offset + b] = 1;
        }
    }
    bool source_ok = true;
    for (int r = 0; r < rows; r += chunk_rows) {
        const size_t lo = static_cast<size_t>(r) * ggml_sycl::FILE_MAPPING_READ_ROW_BYTES;
        const size_t hi =
            std::min(extent, static_cast<size_t>(r + chunk_rows) * ggml_sycl::FILE_MAPPING_READ_ROW_BYTES);
        ggml_sycl::file_mapping_read_visit(spans.data(), spans.size(), lo, hi,
                                           [&](size_t item, size_t offset, size_t bytes) {
                                               const file_mapping_read_span & s = spans[item];
                                               if (offset + bytes > s.size) {
                                                   source_ok = false;
                                                   return;
                                               }
                                               for (size_t b = 0; b < bytes; ++b) {
                                                   ++seen[s.stage_offset + offset + b];
                                               }
                                           });
    }
    bool exact = source_ok;
    for (size_t b = 0; b < extent; ++b) {
        exact = exact && seen[b] == (is_item[b] ? 1 : 0);
    }
    expect(exact, what);
}

static void case_visit() {
    const std::vector<file_mapping_read_span> spans = {
        { 0,     0,   10            }, // smaller than a row
        { 256,   100, 3 * 4096 + 17 }, // several rows, ends inside one
        { 13056, 0,   1             }, // one byte, inside the row the last ended in
        { 20480, 9,   70000         }, // starts on a row, spans a chunk boundary
    };
    check_visit(spans, 1, "rows of one row each do not cover every item byte exactly once");
    check_visit(spans, 3, "rows of three rows each do not cover every item byte exactly once");
    check_visit(spans, 64, "chunks of 64 rows do not cover every item byte exactly once");
    check_visit(
        {
            { 0, 0, 4096 }
    },
        1, "a one-page item is not covered exactly once");

    size_t calls = 0;
    ggml_sycl::file_mapping_read_visit(spans.data(), spans.size(), 10, 256, [&](size_t, size_t, size_t) { ++calls; });
    expect(calls == 0, "a range inside the gap between two items visits an item");
}

static void case_refusal_lines() {
    for (int r = 0; r < static_cast<int>(mem_copy_window_refusal::COUNT); ++r) {
        const char * name = ggml_sycl::mem_copy_window_refusal_name(static_cast<mem_copy_window_refusal>(r));
        expect(name != nullptr && name[0] != '\0' && std::string(name) != "unknown", "a refusal has no name");
        for (int q = 0; q < r; ++q) {
            expect(
                std::string(name) != ggml_sycl::mem_copy_window_refusal_name(static_cast<mem_copy_window_refusal>(q)),
                "two refusals share a name");
        }
    }
    for (uint64_t ordinal : { 1ull, 2ull, 4ull, 8ull, 1024ull, 1ull << 40 }) {
        expect(ggml_sycl::mem_copy_window_refusal_line_due(ordinal),
               "a refusal whose ordinal is a power of two is quiet");
    }
    for (uint64_t ordinal : { 0ull, 3ull, 5ull, 6ull, 7ull, 9ull, 1023ull, 1025ull }) {
        expect(!ggml_sycl::mem_copy_window_refusal_line_due(ordinal), "a refusal off the powers of two prints");
    }
}

static cpu_job_signal_mark mark(const std::shared_ptr<cpu_job_signal_ring> & ring, uint64_t serial, uint64_t gate) {
    cpu_job_signal_mark m;
    m.ring        = ring;
    m.serial      = serial;
    m.gate_serial = gate;
    return m;
}

static void case_flushes() {
    // The ring is only named, never used: a pointer the no-op deleter never frees.
    static int                                 storage = 0;
    const std::shared_ptr<cpu_job_signal_ring> ring(reinterpret_cast<cpu_job_signal_ring *>(&storage),
                                                    [](cpu_job_signal_ring *) {});
    copy_job_signal_flushes                    f;

    f.open                            = mark(ring, 3, 30);
    const cpu_job_signal_mark closed3 = ggml_sycl::copy_job_signal_flushes_close(f);
    expect(!f.open, "closing leaves the open flush for the next window to join");
    expect(closed3.serial == 3 && closed3.gate_serial == 30, "closing does not return the open flush");

    cpu_job_signal_mark recycle = ggml_sycl::copy_job_signal_flushes_settle(f, closed3, /*waited=*/true);
    expect(recycle.serial == 3 && recycle.gate_serial == 30 && !f.pending, "a clean wait does not free its flush");

    f.open                            = mark(ring, 4, 41);
    const cpu_job_signal_mark closed4 = ggml_sycl::copy_job_signal_flushes_close(f);
    recycle                           = ggml_sycl::copy_job_signal_flushes_settle(f, closed4, /*waited=*/false);
    expect(!recycle, "a wait that threw frees a flush");
    expect(f.pending.serial == 4 && f.pending.gate_serial == 41, "a wait that threw does not keep its flush pending");

    // A window joins a new open flush between a close and its settle; it is not the closed one.
    f.open                            = mark(ring, 5, 52);
    const cpu_job_signal_mark closed5 = ggml_sycl::copy_job_signal_flushes_close(f);
    f.open                            = mark(ring, 6, 60);
    recycle                           = ggml_sycl::copy_job_signal_flushes_settle(f, closed5, /*waited=*/true);
    expect(recycle.serial == 5 && recycle.gate_serial == 52,
           "a clean wait does not free the later of pending and closed");
    expect(!f.pending, "a clean wait leaves a flush pending");
    expect(f.open.serial == 6, "a settle touches the flush a window opened after the close");

    // Two waits that threw in a row keep the later flush.
    f.open                            = cpu_job_signal_mark{};
    const cpu_job_signal_mark closed7 = mark(ring, 7, 70);
    const cpu_job_signal_mark closed8 = mark(ring, 8, 80);
    (void) ggml_sycl::copy_job_signal_flushes_settle(f, closed7, false);
    (void) ggml_sycl::copy_job_signal_flushes_settle(f, closed8, false);
    expect(f.pending.serial == 8 && f.pending.gate_serial == 80, "two waits that threw do not keep the later flush");
    recycle = ggml_sycl::copy_job_signal_flushes_settle(f, cpu_job_signal_mark{}, true);
    expect(recycle.serial == 8 && !f.pending, "a clean wait with nothing closed does not free the pending flush");

    expect(!ggml_sycl::copy_job_signal_flushes_settle(f, cpu_job_signal_mark{}, true),
           "a clean wait with no flush frees one");
    const cpu_job_signal_mark later = ggml_sycl::cpu_job_signal_mark_later(mark(ring, 9, 95), mark(ring, 10, 90));
    expect(later.serial == 10 && later.gate_serial == 95, "the later mark does not carry the larger gate serial");
}

int main() {
    case_spans_valid();
    case_rows();
    case_visit();
    case_refusal_lines();
    case_flushes();
    if (g_failures != 0) {
        std::fprintf(stderr, "test-file-mapping-read-plan: %d failure(s)\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "test-file-mapping-read-plan: OK\n");
    return 0;
}
