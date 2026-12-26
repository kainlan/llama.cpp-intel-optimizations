#pragma once

// Per-path census of MUL_MAT_ID entries for GGML_SYCL_MOE_IDS_COPY_TRACE (level 1 and above), ggml-sycl.cpp
// ggml_sycl_mul_mat_id. Every entry (a node's first pass) is accounted exactly once, under the path that finished it,
// and an entry that throws or returns early is still counted. The rows and the entry total are bumped together, so
// they cannot disagree; what can show a miscount is the graphs' own node count and an unclassified entry (consistent()).
// Decode (one token: src1->ne[2] == 1) and prompt entries are kept in separate tables.
//
// Nothing here waits, fences or reads a device clock: the host wall time of an entry is two steady_clock reads taken
// by the caller, and the recorded waits and the gate sleeps are deltas of the counters the wait census already keeps.
//
// SYCL-free so tests/test-sycl-moe-hybrid-record.cpp runs it without a device.

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace ggml_sycl {

// The path that finished an entry. UNCLASSIFIED is an entry no marker claimed, a gap in the markers and never a path.
enum moe_decode_census_path : int {
    MOE_DECODE_CENSUS_UNCLASSIFIED = 0,
    MOE_DECODE_CENSUS_BF16,              // BF16 grouped or direct route
    MOE_DECODE_CENSUS_NVFP4_RESIDENT,    // NVFP4 resident decode route
    MOE_DECODE_CENSUS_DEVICE_SCHED,      // GGML_SYCL_MMID_SCHED device scheduler
    MOE_DECODE_CENSUS_DIRECT_RESIDENT,   // MMVQ over the resident ids, "[MOE-ROUTE] decode direct"
    MOE_DECODE_CENSUS_HYBRID_CHAINED,    // early event-chained hybrid route that returned true
    MOE_DECODE_CENSUS_PAIR_GLU,          // fused pair-GLU decode block, a one-row pass or a pass of a few rows
    MOE_DECODE_CENSUS_PRECOMPUTED_SKIP,  // prompt node a precomputed island already answered
    MOE_DECODE_CENSUS_RETAINED,          // the main body: ids to host, host job or per-expert dispatch
    MOE_DECODE_CENSUS_REENTRY_DEFERRED,  // first pass that asked for the direct re-entry; its second pass is not counted.
                                         // It asks from the main body, so it takes precedence over RETAINED
    MOE_DECODE_CENSUS_EXCEPTION,  // the entry unwound with an exception (the resource-exhaustion fallback may follow)
    MOE_DECODE_CENSUS_PATH_COUNT
};

inline const char * moe_decode_census_path_name(int p) {
    static const char * const names[MOE_DECODE_CENSUS_PATH_COUNT] = {
        "unclassified",   "bf16",     "nvfp4_resident",   "device_sched", "direct_resident",
        "hybrid_chained", "pair_glu", "precomputed_skip", "retained",     "reentry_deferred",
        "exception",
    };
    return p >= 0 && p < MOE_DECODE_CENSUS_PATH_COUNT ? names[p] : "?";
}

// What one entry saw. The caller fills it through the thread-local current-entry pointer while the entry runs.
struct moe_decode_census_entry {
    int      path             = MOE_DECODE_CENSUS_UNCLASSIFIED;
    bool     decode           = false;  // src1->ne[2] == 1
    bool     graph_recording  = false;  // the entry ran inside a graph capture
    bool     graph_disabled   = false;  // the entry turned graph replay off for the context
    bool     ids_probed       = false;  // the resident-ids lookup ran
    bool     ids_device_hit   = false;  // ... and found device-resident ids
    bool     host_job         = false;  // a CPU expert job was submitted
    uint32_t sync_d2h         = 0;      // blocking ids copies to the host
    uint32_t async_d2h        = 0;      // ids copies queued without a wait
    int64_t  wall_ns          = 0;      // host time from entry to return
    int64_t  recorded_wait_ns = 0;      // time the wait census recorded inside the entry
    int64_t  gate_sleep_ns    = 0;      // time blocked on expert jobs (gate sleeps) inside the entry
};

struct moe_decode_census_row {
    uint64_t entries          = 0;
    uint64_t graph_recording  = 0;
    uint64_t graph_disabled   = 0;
    uint64_t ids_probed       = 0;
    uint64_t ids_device_hit   = 0;
    uint64_t host_jobs        = 0;
    uint64_t sync_d2h         = 0;
    uint64_t async_d2h        = 0;
    int64_t  wall_ns          = 0;
    int64_t  recorded_wait_ns = 0;
    int64_t  gate_sleep_ns    = 0;
};

struct moe_decode_census {
    // [0] decode, [1] prompt
    moe_decode_census_row rows[2][MOE_DECODE_CENSUS_PATH_COUNT] = {};
    uint64_t              entries[2]                            = {};
    // Joins of expert jobs back into the stream, and the ones whose job had not finished when the join was made.
    uint64_t              joins                                 = 0;
    uint64_t              exposed_joins                         = 0;
    // Every wait the wait census recorded and every gate sleep, entry or not, so a join's cost outside an entry shows.
    int64_t               wait_ns_total                         = 0;
    int64_t               gate_sleep_ns_total                   = 0;
    // Replays that ran (segment slot, segments, block graphs).
    uint64_t              replays                               = 0;
    // MUL_MAT_ID nodes of every decode graph handed to the backend, replayed or not, counted before the graph runs. A
    // replay still dispatches its boundary nodes one by one, so only this total less the entries shows what was skipped.
    uint64_t              graph_moe_nodes                       = 0;
    // Entries (both phases) and graph nodes the last printed block covered.
    uint64_t              printed_entries                       = 0;
    uint64_t              printed_graph_moe_nodes               = 0;

    uint64_t total_entries() const { return entries[0] + entries[1]; }

    // A periodic block is due every `every` entries; the closing block is due whenever entries or graph nodes
    // came in since the last block, so a short run, or one that ends in replays without entries, still prints.
    bool periodic_due(uint64_t every) const { return every != 0 && total_entries() - printed_entries >= every; }

    bool final_due() const { return total_entries() != printed_entries || graph_moe_nodes != printed_graph_moe_nodes; }

    void mark_printed() {
        printed_entries         = total_entries();
        printed_graph_moe_nodes = graph_moe_nodes;
    }

    void record(const moe_decode_census_entry & e) {
        const int ph = e.decode ? 0 : 1;
        const int p  = e.path >= 0 && e.path < MOE_DECODE_CENSUS_PATH_COUNT ? e.path : MOE_DECODE_CENSUS_UNCLASSIFIED;
        moe_decode_census_row & r = rows[ph][p];
        entries[ph]++;
        r.entries++;
        r.graph_recording += e.graph_recording;
        r.graph_disabled += e.graph_disabled;
        r.ids_probed += e.ids_probed;
        r.ids_device_hit += e.ids_device_hit;
        r.host_jobs += e.host_job;
        r.sync_d2h += e.sync_d2h;
        r.async_d2h += e.async_d2h;
        r.wall_ns += e.wall_ns;
        r.recorded_wait_ns += e.recorded_wait_ns;
        r.gate_sleep_ns += e.gate_sleep_ns;
    }

    // Decode entries beyond the decode graphs' own nodes: a node counted twice, or an entry outside any graph.
    uint64_t entries_without_node() const { return entries[0] > graph_moe_nodes ? entries[0] - graph_moe_nodes : 0; }

    uint64_t unclassified() const {
        return rows[0][MOE_DECODE_CENSUS_UNCLASSIFIED].entries + rows[1][MOE_DECODE_CENSUS_UNCLASSIFIED].entries;
    }

    // False when a decode node was counted twice or an entry of either phase ended on a path no marker claims. A node
    // that was never counted is not a fault by itself (a replay runs nodes without an entry): nodes_without_entry.
    bool consistent() const { return entries_without_node() == 0 && unclassified() == 0; }

    // Decode nodes no entry accounts for: a recorded graph or another node's fused dispatch ran them. Exact in the
    // closing block; a periodic block printed inside a graph also counts that graph's nodes still to come.
    uint64_t moe_nodes_without_entry() const { return graph_moe_nodes > entries[0] ? graph_moe_nodes - entries[0] : 0; }

    // One line for a phase and path, "[MOE-DECODE-CENSUS] <phase> <path> ..." into buf; returns the length of the
    // text for row (ph, p) or 0 when the row is empty. Host time inside submissions is wall minus the recorded waits;
    // the time blocked on expert jobs is the gate sleep.
    int format_row(char * buf, size_t n, int ph, int p, bool final_line) const {
        const moe_decode_census_row & r = rows[ph][p];
        if (r.entries == 0) {
            return 0;
        }
        const long long submit_ns = r.wall_ns - r.recorded_wait_ns;
        return std::snprintf(
            buf, n,
            "[MOE-DECODE-CENSUS]%s %s %s entries=%llu graph_rec=%llu graph_off=%llu ids_probed=%llu ids_dev_hit=%llu "
            "host_jobs=%llu d2h_sync=%llu d2h_async=%llu submit_us=%lld wait_us=%lld job_block_us=%lld",
            final_line ? " final" : "", ph == 0 ? "decode" : "prompt", moe_decode_census_path_name(p),
            (unsigned long long) r.entries, (unsigned long long) r.graph_recording,
            (unsigned long long) r.graph_disabled, (unsigned long long) r.ids_probed,
            (unsigned long long) r.ids_device_hit, (unsigned long long) r.host_jobs, (unsigned long long) r.sync_d2h,
            (unsigned long long) r.async_d2h, submit_ns / 1000, (long long) r.recorded_wait_ns / 1000,
            (long long) r.gate_sleep_ns / 1000);
    }

    // The totals line: entries per phase, joins, replays, and the two ways entries and graph nodes can differ.
    int format_total(char * buf, size_t n, bool final_line) const {
        return std::snprintf(
            buf, n,
            "[MOE-DECODE-CENSUS]%s total decode=%llu prompt=%llu unclassified=%llu joins=%llu exposed_joins=%llu "
            "replays=%llu graph_moe_nodes=%llu nodes_without_entry=%llu entries_without_node=%llu wait_total_us=%lld "
            "gate_sleep_total_us=%lld consistent=%d",
            final_line ? " final" : "", (unsigned long long) entries[0], (unsigned long long) entries[1],
            (unsigned long long) unclassified(), (unsigned long long) joins, (unsigned long long) exposed_joins,
            (unsigned long long) replays, (unsigned long long) graph_moe_nodes,
            (unsigned long long) moe_nodes_without_entry(), (unsigned long long) entries_without_node(),
            (long long) wait_ns_total / 1000, (long long) gate_sleep_ns_total / 1000, consistent() ? 1 : 0);
    }
};

}  // namespace ggml_sycl
