#pragma once

#include <array>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

// The outcome of resolving the auto fused ops (flash attention, flash attention over K/V rows,
// the DeepSeek V4 HC ops, the top-k mask, depthwise convolution), and the pure functions that print it.
//
// A MEASURE resolves into a scratch cparams copy, so the lines `resolve_fused_ops` used to
// log at the point of resolution would repeat once per measure and describe tenants nobody
// publishes. The resolution is therefore carried as a record and printed once per resolution,
// at the publish attempt that applies it. These helpers touch no context, scheduler or log:
// tests/test-fused-resolution-report.cpp executes them on the host.
//
//   fused_resolution               the record, in resolution order;
//   fused_resolution_emit()        renders the present entries and hands each to a sink, with
//                                  a per-entry printed mark so a retry never prints one twice;
//   fused_resolution_unwind_guard  reports a record only while an exception is leaving a scope.

enum fused_resolution_entry : int {
    FUSED_RESOLUTION_ENTRY_FA,          // the flash attention probe (no header)
    FUSED_RESOLUTION_ENTRY_KV_ROWS,     // flash attention over the K/V rows of a unified cache (no header)
    FUSED_RESOLUTION_ENTRY_HC_HEADER,   // "resolving fused DeepSeek V4 HC support:"
    FUSED_RESOLUTION_ENTRY_HC_PRE,
    FUSED_RESOLUTION_ENTRY_HC_COMB,
    FUSED_RESOLUTION_ENTRY_HC_POST,
    FUSED_RESOLUTION_ENTRY_TKM_HEADER,  // "resolving fused top-k mask support:"
    FUSED_RESOLUTION_ENTRY_TKM,
    FUSED_RESOLUTION_ENTRY_CONV_2D_DW,
    FUSED_RESOLUTION_N_ENTRIES,
};

enum fused_resolution_level : int {
    FUSED_RESOLUTION_LEVEL_INFO,
    FUSED_RESOLUTION_LEVEL_WARN,
};

// One entry. A header entry carries the group's header text in `header`. A probe entry is the
// probe's whole group: whether it resolved to enabled, the device mismatch that stopped it, and
// the layers it executes on the CPU. Names are copied as strings, so a record holds nothing that
// points into the scheduler a measure built.
struct fused_resolution_entry_data {
    bool        present = false;
    std::string header;

    std::string probe_name;
    bool        enabled        = false;
    bool        mismatch       = false;
    int         mismatch_layer = -1;
    std::string mismatch_layer_dev;
    std::string mismatch_probe_dev;
    uint32_t    n_cpu_landings    = 0;
    int         cpu_landing_layer = -1;
    std::string cpu_landing_dev;
    // CPU landings the layer's device could not have executed: a capability gap, not a placement
    // (llama_fused_cpu_landing_is_placement). Counted apart from n_cpu_landings and printed as its own WARN.
    uint32_t    n_cpu_gaps    = 0;
    int         cpu_gap_layer = -1;
    std::string cpu_gap_dev;

    // The K/V rows entry outside the k-pool models asks for both shapes the context runs the op at: one token for each
    // sequence (decode) and a prompt-size batch. Whether the device takes it at each, and the tokens asked for.
    bool     takes_decode    = false;
    bool     takes_prompt    = false;
    uint32_t n_tokens_decode = 0;
    uint32_t n_tokens_prompt = 0;

    // A refused entry after fused_resolution_against_plain(): whether the lists stayed on, the attention nodes the
    // plain form leaves on the CPU at each shape, and whether one of its probes landed on another device.
    bool     rows_kept          = false;
    uint32_t n_plain_cpu_decode = 0;
    uint32_t n_plain_cpu_prompt = 0;
    bool     plain_mismatch     = false;
};

// Whether the device takes a probed op: no capability gap and no landing on another device. A placement landing is no
// refusal, the CPU runs that layer where its data is.
inline bool fused_resolution_takes(const fused_resolution_entry_data & e) {
    return !e.mismatch && e.n_cpu_gaps == 0;
}

// The K/V rows entry from its two shapes (llama.cpp-gvfm). The op is taken only if the device takes it at both: left
// on for a shape it does not take, the row lists put attention on the CPU, while plain flash attention over the whole
// cache runs on the device (fused_resolution_against_plain checks that it does). The record is the refused shape's, so
// that its counts name what was refused.
inline fused_resolution_entry_data fused_resolution_combine_shapes(const fused_resolution_entry_data & decode,
                                                                   uint32_t                            n_tokens_decode,
                                                                   const fused_resolution_entry_data & prompt,
                                                                   uint32_t n_tokens_prompt) {
    const bool takes_decode = fused_resolution_takes(decode);
    const bool takes_prompt = fused_resolution_takes(prompt);

    fused_resolution_entry_data e = takes_decode && !takes_prompt ? prompt : decode;

    e.enabled         = takes_decode && takes_prompt;
    e.takes_decode    = takes_decode;
    e.takes_prompt    = takes_prompt;
    e.n_tokens_decode = n_tokens_decode;
    e.n_tokens_prompt = n_tokens_prompt;
    return e;
}

// The attention nodes a probe found on the CPU although their layer is on a device: capability gaps and placements. A
// CPU layer's node on the CPU is not among them, no probe records it.
inline uint32_t fused_resolution_on_cpu(const fused_resolution_entry_data & e) {
    return e.n_cpu_gaps + e.n_cpu_landings;
}

// The K/V rows entry the device refused, against the plain form's two probes. The op stays off only if the plain form
// leaves fewer attention nodes on the CPU than the row lists did (`n_rows_on_cpu`, over both shapes): off moves those to
// the device. Else the lists stay, which read fewer cells than the whole cache. A probe that stopped at a node on another
// device has counted only part of the graph, so it cannot say that the plain form is better.
inline void fused_resolution_against_plain(fused_resolution_entry_data &       e,
                                           uint32_t                            n_rows_on_cpu,
                                           const fused_resolution_entry_data & plain_decode,
                                           const fused_resolution_entry_data & plain_prompt) {
    e.n_plain_cpu_decode = fused_resolution_on_cpu(plain_decode);
    e.n_plain_cpu_prompt = fused_resolution_on_cpu(plain_prompt);
    e.plain_mismatch     = plain_decode.mismatch || plain_prompt.mismatch;
    e.rows_kept          = e.plain_mismatch || e.n_plain_cpu_decode + e.n_plain_cpu_prompt >= n_rows_on_cpu;
    e.enabled            = e.rows_kept;
}

struct fused_resolution {
    std::array<fused_resolution_entry_data, FUSED_RESOLUTION_N_ENTRIES> entry;

    bool kv_cells_shareable = false;

    bool empty() const {
        for (const auto & e : entry) {
            if (e.present) {
                return false;
            }
        }
        return true;
    }
};

struct fused_resolution_line {
    fused_resolution_level level;
    std::string            text;  // no trailing newline
};

// LLAMA_QWEN4_PLE_OVERLAP: on unless the value is exactly "0".
inline bool ple_overlap_enabled(const char * value) {
    return !(value != nullptr && std::string(value) == "0");
}

// The lines of one present entry, at upstream's text and levels. `prefix` stands where upstream's
// `func` stood.
inline std::vector<fused_resolution_line> fused_resolution_render(const fused_resolution_entry_data & e,
                                                                  const std::string &                 prefix) {
    std::vector<fused_resolution_line> lines;

    if (!e.header.empty()) {
        lines.push_back({ FUSED_RESOLUTION_LEVEL_INFO, prefix + ": " + e.header });
        return lines;
    }

    if (e.mismatch) {
        lines.push_back({ FUSED_RESOLUTION_LEVEL_WARN,
                          prefix + ": layer " + std::to_string(e.mismatch_layer) + " is assigned to device " +
                              e.mismatch_layer_dev + " but " + e.probe_name + " is assigned to device " +
                              e.mismatch_probe_dev + " (usually due to missing support)" });
    }

    // the two shapes' answers, where they differ
    auto by_shape_line = [&]() {
        auto verdict = [](bool takes) {
            return std::string(takes ? "supported" : "not supported");
        };
        if (e.takes_decode != e.takes_prompt) {
            lines.push_back({ FUSED_RESOLUTION_LEVEL_WARN,
                              prefix + ": " + e.probe_name + " by shape: decode (" + std::to_string(e.n_tokens_decode) +
                                  " tokens) " + verdict(e.takes_decode) + ", prompt (" +
                                  std::to_string(e.n_tokens_prompt) + " tokens) " + verdict(e.takes_prompt) });
        }
    };

    // what the plain form leaves on the CPU, at each shape
    auto plain_counts = [&]() {
        return " (" + std::to_string(e.n_plain_cpu_decode) + " at decode, " + std::to_string(e.n_plain_cpu_prompt) +
               " at prompt)";
    };

    if (!e.enabled) {
        // switched off for a capability gap (the K/V rows entry): say what runs instead
        if (!e.mismatch && e.n_cpu_gaps > 0) {
            lines.push_back({ FUSED_RESOLUTION_LEVEL_WARN,
                              prefix + ": " + e.probe_name + " not supported by " + e.cpu_gap_dev + " for " +
                                  std::to_string(e.n_cpu_gaps) + " layer(s) (e.g. layer " +
                                  std::to_string(e.cpu_gap_layer) +
                                  "), set to disabled: attention runs over the whole unified KV cache with its mask" });
        } else {
            lines.push_back(
                { FUSED_RESOLUTION_LEVEL_WARN, prefix + ": " + e.probe_name + " not supported, set to disabled" });
        }
        by_shape_line();
        if (e.n_plain_cpu_decode > 0 || e.n_plain_cpu_prompt > 0) {
            lines.push_back({ FUSED_RESOLUTION_LEVEL_WARN,
                              prefix + ": " + e.probe_name +
                                  " off, and plain flash attention still leaves layers on the CPU" + plain_counts() });
        }
        return lines;
    }

    if (e.n_cpu_landings > 0) {
        lines.push_back(
            { FUSED_RESOLUTION_LEVEL_WARN, prefix + ": " + e.probe_name + " executes on " + e.cpu_landing_dev +
                                               " for " + std::to_string(e.n_cpu_landings) + " layer(s) (e.g. layer " +
                                               std::to_string(e.cpu_landing_layer) +
                                               ") -- the executor follows data placement, not a capability gap" });
    }
    if (e.n_cpu_gaps > 0) {
        lines.push_back({ FUSED_RESOLUTION_LEVEL_WARN, prefix + ": " + e.probe_name + " executes on CPU for " +
                                                           std::to_string(e.n_cpu_gaps) + " layer(s) (e.g. layer " +
                                                           std::to_string(e.cpu_gap_layer) + ") because " +
                                                           e.cpu_gap_dev + " does not support it" });
    }
    if (e.rows_kept) {
        by_shape_line();
        lines.push_back({ FUSED_RESOLUTION_LEVEL_WARN,
                          prefix + ": " + e.probe_name + " kept: plain flash attention " +
                              (e.plain_mismatch ? std::string("does not stay on its layer's device") :
                                                  "leaves no fewer layers on the CPU" + plain_counts()) });
    }
    lines.push_back({ FUSED_RESOLUTION_LEVEL_INFO, prefix + ": " + e.probe_name + " enabled" });
    return lines;
}

typedef void (*fused_resolution_sink_fn)(fused_resolution_level level, const char * text);

// The marker a reprinted entry's lines carry.
#define FUSED_RESOLUTION_REPRINT_MARK " (re-resolved)"

// Prints the present entries of `rec`, in id order, through `sink`. `printed[i]` is the text entry i
// last printed (empty: never). An empty mark passes the entry's lines to the sink; a mark equal to
// the rendering passes nothing; a mark that differs passes the lines again, each with the reprint
// marker. A mark is set only after the sink has taken the entry's lines, to the rendering. An absent
// entry is neither printed nor marked, so an empty record marks nothing and a partial one marks what
// it printed. The marks outlive one call: they belong to the context.
inline void fused_resolution_emit(const fused_resolution & rec,
                                  std::string (&printed)[FUSED_RESOLUTION_N_ENTRIES],
                                  const char *             prefix,
                                  fused_resolution_sink_fn sink) {
    for (int i = 0; i < FUSED_RESOLUTION_N_ENTRIES; ++i) {
        const fused_resolution_entry_data & e = rec.entry[i];
        if (!e.present) {
            continue;
        }

        const std::vector<fused_resolution_line> lines = fused_resolution_render(e, prefix);

        std::string rendering;
        for (const auto & line : lines) {
            rendering += line.text;
            rendering += '\n';
        }

        if (printed[i] == rendering) {
            continue;
        }

        const bool reprint = !printed[i].empty();
        for (const auto & line : lines) {
            sink(line.level, reprint ? (line.text + FUSED_RESOLUTION_REPRINT_MARK).c_str() : line.text.c_str());
        }
        printed[i] = rendering;
    }
}

// Calls `report` from its destructor only when an exception has begun to leave the scope since the
// guard was constructed: a normal return is silent, so the lines are printed at the publish attempt
// and nowhere else. A throw out of a destructor during unwinding is std::terminate and the report
// renders strings, so a throwing report is caught and handed to `lost`, which must not throw.
class fused_resolution_unwind_guard {
  public:
    typedef void (*report_fn)(void * arg);
    typedef void (*lost_fn)(void * arg) noexcept;

    fused_resolution_unwind_guard(report_fn report, lost_fn lost, void * arg) :
        report_(report),
        lost_(lost),
        arg_(arg),
        n_at_construction_(std::uncaught_exceptions()) {}

    ~fused_resolution_unwind_guard() {
        if (std::uncaught_exceptions() > n_at_construction_) {
            try {
                report_(arg_);
            } catch (...) {
                lost_(arg_);
            }
        }
    }

    fused_resolution_unwind_guard(const fused_resolution_unwind_guard &)             = delete;
    fused_resolution_unwind_guard & operator=(const fused_resolution_unwind_guard &) = delete;

  private:
    report_fn report_;
    lost_fn   lost_;
    void *    arg_;
    int       n_at_construction_;
};
