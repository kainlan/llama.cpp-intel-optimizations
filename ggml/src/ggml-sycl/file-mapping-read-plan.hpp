// The pure decisions of a mapped window's read on a file-mapping read pool (mem_copy_from_file_mapping_window_async,
// mem-ops.cpp): where a window's items lie in its stage, which items a range of the read's rows covers, which refusals
// print a line, and which flush the copy queue's recycle point frees.
//
// Names only the standard library and cpu-job-signal.hpp, which names only the standard library, so a host-only test
// compiles every decision without a device.

#pragma once

#include "cpu-job-signal.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>

namespace ggml_sycl {

// The readers of one window: the read pool's own thread and FILE_MAPPING_READ_THREADS - 1 row workers. One reader
// moved a 4 MiB chunk of a mapped file in about 405 to 412 us (about 10 GB/s) against the chunk's 158 to 161 us on the
// link, so three readers keep up with the copy engine on a warm read. The device case's throughput arm measures 3
// against 4.
constexpr int FILE_MAPPING_READ_THREADS = 3;

// How long a row worker keeps polling after a window's last chunk before it blocks (CpuRowWorkers: every poll pauses
// and then yields the core). The windows of one layer arrive about 2 ms apart and a window's read takes about as long
// on three readers, so within a layer a reader is found reading or polling; at a layer change the gap is about ten
// times longer, the readers block, and the layer's first window pays one wake.
constexpr int FILE_MAPPING_READ_SPIN_US = 2000;

// The unit of a window's read that the readers claim in chunks (CpuRowWorkers takes at least 64 rows a chunk, so a
// chunk is at least 256 KiB). A page, so every chunk but a window's last starts and ends on a page of the stage.
constexpr size_t FILE_MAPPING_READ_ROW_BYTES = 4096;

// One item of a window: its `size` bytes at `src_offset` of its mapping go to `stage_offset` of the window's stage.
struct file_mapping_read_span {
    size_t stage_offset = 0;
    size_t src_offset   = 0;
    size_t size         = 0;
};

// Whether `n` spans describe a window a read can serve: at least one span, each with bytes, in ascending stage order
// with no overlap, the last ending inside a stage of `stage_size` bytes, with no sum overflowing and a row count that
// fits the int CpuRowWorkers takes.
inline bool file_mapping_read_spans_valid(const file_mapping_read_span * spans, size_t n, size_t stage_size) {
    if (spans == nullptr || n == 0) {
        return false;
    }
    size_t end = 0;
    for (size_t i = 0; i < n; ++i) {
        const file_mapping_read_span & s = spans[i];
        if (s.size == 0 || s.stage_offset < end || s.stage_offset > SIZE_MAX - s.size ||
            s.src_offset > SIZE_MAX - s.size) {
            return false;
        }
        end = s.stage_offset + s.size;
    }
    // end is at least 1 here, so (end - 1) / FILE_MAPPING_READ_ROW_BYTES is one less than file_mapping_read_rows(end):
    // a window of exactly INT_MAX rows fits.
    return end <= stage_size && (end - 1) / FILE_MAPPING_READ_ROW_BYTES < static_cast<size_t>(INT_MAX);
}

// The stage bytes a read covers: from 0 to the last span's end. A gap between two spans is covered and read by no one.
inline size_t file_mapping_read_extent(const file_mapping_read_span * spans, size_t n) {
    return n == 0 ? 0 : spans[n - 1].stage_offset + spans[n - 1].size;
}

// The rows of a read over `extent` stage bytes: the last row is short when `extent` is not a whole number of rows.
// `extent` is that of spans file_mapping_read_spans_valid accepts, whose rows it checked fit an int.
inline int file_mapping_read_rows(size_t extent) {
    return static_cast<int>((extent + FILE_MAPPING_READ_ROW_BYTES - 1) / FILE_MAPPING_READ_ROW_BYTES);
}

// Calls fn(item, offset, bytes) for each piece of an item that lies in stage bytes [lo, hi), in stage order. `offset`
// is where the piece starts inside its item, so the piece reads `bytes` from src_offset + offset of the item's mapping
// and writes them at stage_offset + offset. The spans must be valid (file_mapping_read_spans_valid). Allocates nothing
// and throws nothing, so a reader may call it inside CpuRowWorkers::run.
template <typename F>
inline void file_mapping_read_visit(const file_mapping_read_span * spans, size_t n, size_t lo, size_t hi, F && fn) {
    // The first span that ends past lo: spans are in stage order, so their ends ascend.
    size_t first = 0;
    size_t last  = n;
    while (first < last) {
        const size_t mid = first + (last - first) / 2;
        if (spans[mid].stage_offset + spans[mid].size <= lo) {
            first = mid + 1;
        } else {
            last = mid;
        }
    }
    for (size_t i = first; i < n && spans[i].stage_offset < hi; ++i) {
        const size_t begin = std::max(lo, spans[i].stage_offset);
        const size_t end   = std::min(hi, spans[i].stage_offset + spans[i].size);
        if (begin < end) {
            fn(i, begin - spans[i].stage_offset, end - begin);
        }
    }
}

// Why mem_copy_from_file_mapping_window_async refused a window. A refused window queued, read, retained and noted
// nothing, so its caller may copy the same items another way with the same stage.
enum class mem_copy_window_refusal {
    NONE,           // not refused
    RECORDING,      // a command graph is recording: the copy queue's recycle point is skipped until it ends
    POOL_INACTIVE,  // the read pool is not started, or is stopping
    NO_RING,        // the copy queue is no cache's copy queue, or that cache could not make its ring
    RING_FULL,      // the copy queue's ring had no free entry and could not grow
    WRAP_FAILED,    // the entry could not be made into a device event (an ended ring, a failed driver call)
    COUNT,
};

inline const char * mem_copy_window_refusal_name(mem_copy_window_refusal r) {
    switch (r) {
        case mem_copy_window_refusal::NONE:
            return "none";
        case mem_copy_window_refusal::RECORDING:
            return "recording";
        case mem_copy_window_refusal::POOL_INACTIVE:
            return "pool-inactive";
        case mem_copy_window_refusal::NO_RING:
            return "no-ring";
        case mem_copy_window_refusal::RING_FULL:
            return "ring-full";
        case mem_copy_window_refusal::WRAP_FAILED:
            return "wrap-failed";
        case mem_copy_window_refusal::COUNT:
            break;
    }
    return "unknown";
}

// Whether the `ordinal`-th refusal (1-based) of one reason prints its line: the first and every power of two after it,
// so a refusal that repeats per window prints a number of lines logarithmic in its count, and the count itself is in
// each line. 0 is no refusal and prints nothing.
inline bool mem_copy_window_refusal_line_due(uint64_t ordinal) {
    return ordinal != 0 && (ordinal & (ordinal - 1)) == 0;
}

// The flushes of one cache's copy queue, kept under that cache's flush mutex. The windows' entries join `open`; a
// recycle point closes it. `pending` is a closed flush whose wait threw, which the next wait that returns frees.
struct copy_job_signal_flushes {
    cpu_job_signal_mark open;
    cpu_job_signal_mark pending;
};

// The later of two marks of one ring. Serials grow with each flush and a recycle frees every entry of the flushes up to
// its serial, so recycling the later mark frees the earlier one's entries too; its gate serial is the larger of the two
// for the same reason.
inline cpu_job_signal_mark cpu_job_signal_mark_later(const cpu_job_signal_mark & a, const cpu_job_signal_mark & b) {
    if (!a) {
        return b;
    }
    if (!b) {
        return a;
    }
    cpu_job_signal_mark later = a.serial >= b.serial ? a : b;
    later.gate_serial         = std::max(a.gate_serial, b.gate_serial);
    return later;
}

// At a recycle point, under the flush mutex: returns the open flush and leaves an empty one, which the next window's
// first wrap gives a later serial. Every entry of the returned flush was wrapped, and the copy that waits on it
// submitted, under the same mutex, so before the caller's wait on the copy queue begins.
inline cpu_job_signal_mark copy_job_signal_flushes_close(copy_job_signal_flushes & f) {
    cpu_job_signal_mark closed = f.open;
    f.open                     = cpu_job_signal_mark{};
    return closed;
}

// After the recycle point's wait on the copy queue, under the flush mutex. When the wait returned (`waited`), returns
// the mark to recycle, the later of the pending and the closed flush, and clears the pending one: the in-order queue's
// wait completed after every copy of both. When it threw, the copies may still run, so it frees nothing: it keeps the
// later of the two as pending and returns an empty mark.
inline cpu_job_signal_mark copy_job_signal_flushes_settle(copy_job_signal_flushes &   f,
                                                          const cpu_job_signal_mark & closed,
                                                          bool                        waited) {
    const cpu_job_signal_mark later = cpu_job_signal_mark_later(f.pending, closed);
    if (!waited) {
        f.pending = later;
        return cpu_job_signal_mark{};
    }
    f.pending = cpu_job_signal_mark{};
    return later;
}

}  // namespace ggml_sycl
