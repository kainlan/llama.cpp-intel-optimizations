// H5r (zhcn C7f): the fused-op resolution report. Pure host: it links only
// src/llama-fused-resolution.h, so no model, no device and no scheduler are involved.
//
// Cases:
//   (1) empty: an empty record makes no sink call and sets no mark;
//   (2) partial: a record holding the entries before a throw prints and marks exactly those, and a
//       later, fuller record prints only the entries still unmarked;
//   (3) the same resolution reported twice prints once;
//   (4) a changed resolution reprints once, every line marked, and the new resolution is then silent;
//   (5) A, B, B prints A, then B marked, then nothing;
//   (6) the lines of each kind, at upstream's text and levels, in id order;
//   (7) the unwind guard: silent on a normal return, reports once while an exception leaves its
//       scope, and a report that throws is handed to the lost callback without a terminate;
//   (8) llama.cpp-gvfm: the K/V rows entry from its two probed shapes (on only if the device takes
//       both, both facts kept), the lines of a switch-off for a capability gap, and the refused entry
//       against the plain form's probes (off only if that leaves fewer layers on the CPU);
//   (9) llama.cpp-u1qn: LLAMA_QWEN4_PLE_OVERLAP is on unless it is "0".

#include "../src/llama-fused-resolution.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static int n_failed = 0;

#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            n_failed++;                                                       \
            fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                                     \
            fprintf(stderr, "\n");                                            \
        }                                                                     \
    } while (0)

struct sunk_line {
    fused_resolution_level level;
    std::string            text;
};

static std::vector<sunk_line> g_sunk;

static void recording_sink(fused_resolution_level level, const char * text) {
    g_sunk.push_back({ level, text });
}

using marks_t = std::string[FUSED_RESOLUTION_N_ENTRIES];

static bool marks_clear(const marks_t & marks) {
    for (int i = 0; i < FUSED_RESOLUTION_N_ENTRIES; ++i) {
        if (!marks[i].empty()) {
            return false;
        }
    }
    return true;
}

static void set_header(fused_resolution & rec, fused_resolution_entry id, const char * text) {
    rec.entry[id].present = true;
    rec.entry[id].header  = text;
}

static void set_probe(fused_resolution & rec, fused_resolution_entry id, const char * name, bool enabled) {
    auto & e     = rec.entry[id];
    e            = {};
    e.present    = true;
    e.probe_name = name;
    e.enabled    = enabled;
}

static void emit(const fused_resolution & rec, marks_t & marks) {
    fused_resolution_emit(rec, marks, "resolve_fused_ops", recording_sink);
}

static void case_1_empty() {
    marks_t          marks;
    fused_resolution rec;
    g_sunk.clear();
    emit(rec, marks);
    CHECK(g_sunk.empty(), "an empty record made %zu sink calls", g_sunk.size());
    CHECK(marks_clear(marks), "an empty record set a mark");
}

static void case_2_partial() {
    marks_t          marks;
    fused_resolution rec;
    set_header(rec, FUSED_RESOLUTION_ENTRY_HC_HEADER, "resolving fused DeepSeek V4 HC support:");
    set_probe(rec, FUSED_RESOLUTION_ENTRY_HC_PRE, "fused DeepSeek V4 HC pre", true);
    // the comb probe threw before it completed: absent

    g_sunk.clear();
    emit(rec, marks);
    CHECK(g_sunk.size() == 2, "the partial record printed %zu lines, want 2 (header, pre enabled)", g_sunk.size());
    CHECK(!marks[FUSED_RESOLUTION_ENTRY_HC_HEADER].empty() && !marks[FUSED_RESOLUTION_ENTRY_HC_PRE].empty(),
          "the printed entries are not marked");
    CHECK(marks[FUSED_RESOLUTION_ENTRY_HC_COMB].empty() && marks[FUSED_RESOLUTION_ENTRY_FA].empty(),
          "an absent entry was marked");

    // the retry resolves further: only the entry still unmarked prints
    set_probe(rec, FUSED_RESOLUTION_ENTRY_HC_COMB, "fused DeepSeek V4 HC comb", true);
    g_sunk.clear();
    emit(rec, marks);
    CHECK(g_sunk.size() == 1, "the fuller record printed %zu lines, want only the comb probe's", g_sunk.size());
    CHECK(g_sunk.size() == 1 && g_sunk[0].text == "resolve_fused_ops: fused DeepSeek V4 HC comb enabled",
          "wrong line for the comb probe");
}

static void case_3_same_twice() {
    marks_t          marks;
    fused_resolution rec;
    set_probe(rec, FUSED_RESOLUTION_ENTRY_FA, "Flash Attention", true);
    g_sunk.clear();
    emit(rec, marks);
    emit(rec, marks);
    CHECK(g_sunk.size() == 1, "the same resolution printed %zu times, want once", g_sunk.size());
}

static bool all_marked(size_t from) {
    for (size_t i = from; i < g_sunk.size(); ++i) {
        const std::string & t = g_sunk[i].text;
        const std::string   m = FUSED_RESOLUTION_REPRINT_MARK;
        if (t.size() < m.size() || t.compare(t.size() - m.size(), m.size(), m) != 0) {
            return false;
        }
    }
    return true;
}

static void case_4_changed() {
    marks_t          marks;
    fused_resolution a;
    set_probe(a, FUSED_RESOLUTION_ENTRY_FA, "Flash Attention", true);
    fused_resolution b;
    set_probe(b, FUSED_RESOLUTION_ENTRY_FA, "Flash Attention", false);

    g_sunk.clear();
    emit(a, marks);
    CHECK(g_sunk.size() == 1 && all_marked(0) == false, "the first print is not a reprint");
    const size_t first = g_sunk.size();
    emit(b, marks);
    CHECK(g_sunk.size() == first + 1, "the changed resolution printed %zu lines, want 1", g_sunk.size() - first);
    CHECK(g_sunk.size() > first && all_marked(first), "the reprint is not marked");
    CHECK(g_sunk.size() > first && g_sunk.back().text.find("not supported, set to disabled") != std::string::npos,
          "the reprint is not the new resolution");
    emit(b, marks);
    CHECK(g_sunk.size() == first + 1, "the new resolution printed again");
}

static void case_5_a_b_b() {
    marks_t          marks;
    fused_resolution a;
    set_probe(a, FUSED_RESOLUTION_ENTRY_KV_ROWS, "Flash Attention over K/V rows", true);
    fused_resolution b;
    set_probe(b, FUSED_RESOLUTION_ENTRY_KV_ROWS, "Flash Attention over K/V rows", false);

    g_sunk.clear();
    emit(a, marks);
    emit(b, marks);
    emit(b, marks);
    CHECK(g_sunk.size() == 2, "A, B, B printed %zu lines, want A once and B once", g_sunk.size());
    CHECK(g_sunk.size() == 2 && !all_marked(0) && all_marked(1), "A is plain and B is marked");
}

static void case_6_text() {
    marks_t          marks;
    fused_resolution rec;

    set_probe(rec, FUSED_RESOLUTION_ENTRY_FA, "Flash Attention", false);
    rec.entry[FUSED_RESOLUTION_ENTRY_FA].mismatch           = true;
    rec.entry[FUSED_RESOLUTION_ENTRY_FA].mismatch_layer     = 3;
    rec.entry[FUSED_RESOLUTION_ENTRY_FA].mismatch_layer_dev = "SYCL0";
    rec.entry[FUSED_RESOLUTION_ENTRY_FA].mismatch_probe_dev = "SYCL1";

    set_header(rec, FUSED_RESOLUTION_ENTRY_HC_HEADER, "resolving fused DeepSeek V4 HC support:");
    set_probe(rec, FUSED_RESOLUTION_ENTRY_HC_PRE, "fused DeepSeek V4 HC pre", true);
    rec.entry[FUSED_RESOLUTION_ENTRY_HC_PRE].n_cpu_landings    = 2;
    rec.entry[FUSED_RESOLUTION_ENTRY_HC_PRE].cpu_landing_layer = 7;
    rec.entry[FUSED_RESOLUTION_ENTRY_HC_PRE].cpu_landing_dev   = "CPU";

    g_sunk.clear();
    emit(rec, marks);

    const std::vector<sunk_line> want = {
        { FUSED_RESOLUTION_LEVEL_WARN,
         "resolve_fused_ops: layer 3 is assigned to device SYCL0 but Flash Attention is assigned to device SYCL1 "
          "(usually due to missing support)"                                                               },
        { FUSED_RESOLUTION_LEVEL_WARN, "resolve_fused_ops: Flash Attention not supported, set to disabled" },
        { FUSED_RESOLUTION_LEVEL_INFO, "resolve_fused_ops: resolving fused DeepSeek V4 HC support:"       },
        { FUSED_RESOLUTION_LEVEL_WARN,
         "resolve_fused_ops: fused DeepSeek V4 HC pre executes on CPU for 2 layer(s) (e.g. layer 7) -- "
          "the executor follows data placement, not a capability gap"                                      },
        { FUSED_RESOLUTION_LEVEL_INFO, "resolve_fused_ops: fused DeepSeek V4 HC pre enabled" },
    };
    CHECK(g_sunk.size() == want.size(), "printed %zu lines, want %zu", g_sunk.size(), want.size());
    for (size_t i = 0; i < want.size() && i < g_sunk.size(); ++i) {
        CHECK(g_sunk[i].level == want[i].level && g_sunk[i].text == want[i].text, "line %zu: got [%d] %s", i,
              (int) g_sunk[i].level, g_sunk[i].text.c_str());
    }
}

struct guard_probe {
    int  reported      = 0;
    int  lost          = 0;
    bool report_throws = false;
};

static void guard_report(void * arg) {
    auto * p = static_cast<guard_probe *>(arg);
    p->reported++;
    if (p->report_throws) {
        throw std::runtime_error("the report threw");
    }
}

static void guard_lost(void * arg) noexcept {
    static_cast<guard_probe *>(arg)->lost++;
}

static void case_7_guard() {
    // a normal return is silent
    {
        guard_probe p;
        {
            fused_resolution_unwind_guard guard(guard_report, guard_lost, &p);
        }
        CHECK(p.reported == 0 && p.lost == 0, "a normal return reported %d, lost %d", p.reported, p.lost);
    }

    // an exception leaving the scope reports once and still propagates
    {
        guard_probe p;
        bool        propagated = false;
        try {
            fused_resolution_unwind_guard guard(guard_report, guard_lost, &p);
            throw std::runtime_error("from inside the scope");
        } catch (const std::runtime_error &) {
            propagated = true;
        }
        CHECK(propagated, "the exception did not propagate");
        CHECK(p.reported == 1 && p.lost == 0, "an unwind reported %d, lost %d, want 1, 0", p.reported, p.lost);
    }

    // a report that throws during unwinding is lost, not a terminate, and the original still propagates
    {
        guard_probe p;
        p.report_throws = true;
        bool propagated = false;
        try {
            fused_resolution_unwind_guard guard(guard_report, guard_lost, &p);
            throw std::runtime_error("original");
        } catch (const std::runtime_error & err) {
            propagated = std::string(err.what()) == "original";
        }
        CHECK(propagated, "the original exception was replaced");
        CHECK(p.reported == 1 && p.lost == 1, "a throwing report: reported %d, lost %d, want 1, 1", p.reported, p.lost);
    }

    // a guard constructed while another exception is already unwinding is silent until a NEW one leaves
    {
        guard_probe p;

        struct nested {
            guard_probe * p;

            ~nested() { fused_resolution_unwind_guard guard(guard_report, guard_lost, p); }
        };

        try {
            nested n{ &p };
            throw std::runtime_error("outer");
        } catch (const std::runtime_error &) {
        }
        CHECK(p.reported == 0, "a guard built during an unwind reported for the exception already in flight");
    }
}

// what one probe of the K/V rows op records: `n_gaps` layers without a kernel, `n_placed` layers placed on the CPU
static fused_resolution_entry_data probed(uint32_t n_gaps, uint32_t n_placed) {
    fused_resolution_entry_data e;
    e.present    = true;
    e.probe_name = "Flash Attention over K/V rows";
    e.enabled    = true;
    if (n_gaps > 0) {
        e.n_cpu_gaps    = n_gaps;
        e.cpu_gap_layer = 5;
        e.cpu_gap_dev   = "SYCL0";
    }
    if (n_placed > 0) {
        e.n_cpu_landings    = n_placed;
        e.cpu_landing_layer = 2;
        e.cpu_landing_dev   = "CPU";
    }
    return e;
}

static std::vector<sunk_line> lines_of(const fused_resolution_entry_data & e) {
    marks_t          marks;
    fused_resolution rec;
    rec.entry[FUSED_RESOLUTION_ENTRY_KV_ROWS] = e;
    g_sunk.clear();
    emit(rec, marks);
    return g_sunk;
}

static void check_lines(const char * what, const fused_resolution_entry_data & e, const std::vector<sunk_line> & want) {
    const std::vector<sunk_line> got = lines_of(e);
    CHECK(got.size() == want.size(), "%s: printed %zu lines, want %zu", what, got.size(), want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
        CHECK(got[i].level == want[i].level && got[i].text == want[i].text, "%s: line %zu: got [%d] %s", what, i,
              (int) got[i].level, got[i].text.c_str());
    }
}

static void check_facts(const char *                        what,
                        const fused_resolution_entry_data & e,
                        bool                                enabled,
                        bool                                decode,
                        bool                                prompt) {
    CHECK(e.enabled == enabled && e.takes_decode == decode && e.takes_prompt == prompt,
          "%s: enabled %d, decode %d, prompt %d, want %d, %d, %d", what, (int) e.enabled, (int) e.takes_decode,
          (int) e.takes_prompt, (int) enabled, (int) decode, (int) prompt);
    CHECK(e.n_tokens_decode == 4 && e.n_tokens_prompt == 512, "%s: tokens %u and %u, want 4 and 512", what,
          e.n_tokens_decode, e.n_tokens_prompt);
}

static sunk_line kv_rows_line(fused_resolution_level level, const std::string & text) {
    return { level, "resolve_fused_ops: Flash Attention over K/V rows " + text };
}

static void case_8_kv_rows_shapes() {
    const auto warn = FUSED_RESOLUTION_LEVEL_WARN;

    const sunk_line off = kv_rows_line(warn,
                                       "not supported by SYCL0 for 3 layer(s) (e.g. layer 5), set to disabled: "
                                       "attention runs over the whole unified KV cache with its mask");
    const sunk_line no_prompt =
        kv_rows_line(warn, "by shape: decode (4 tokens) supported, prompt (512 tokens) not supported");
    const sunk_line no_decode =
        kv_rows_line(warn, "by shape: decode (4 tokens) not supported, prompt (512 tokens) supported");
    const sunk_line placed_line  = kv_rows_line(warn,
                                                "executes on CPU for 2 layer(s) (e.g. layer 2) -- the executor "
                                                 "follows data placement, not a capability gap");
    const sunk_line enabled_line = kv_rows_line(FUSED_RESOLUTION_LEVEL_INFO, "enabled");

    // no kernel at either shape: off, one line, which does not say that the op runs on the CPU
    const auto none = fused_resolution_combine_shapes(probed(3, 0), 4, probed(3, 0), 512);
    check_facts("gap at both", none, false, false, false);
    check_lines("gap at both", none, { off });

    // decode yes, prompt no (a kernel for a few query rows): both facts are right and the op is off
    const auto decode_only = fused_resolution_combine_shapes(probed(0, 0), 4, probed(3, 0), 512);
    check_facts("decode only", decode_only, false, true, false);
    check_lines("decode only", decode_only, { off, no_prompt });

    // the other way round
    const auto prompt_only = fused_resolution_combine_shapes(probed(3, 0), 4, probed(0, 0), 512);
    check_facts("prompt only", prompt_only, false, false, true);
    check_lines("prompt only", prompt_only, { off, no_decode });

    // placement landings alone refuse nothing: on, and the line says that placement put them there
    const auto placed = fused_resolution_combine_shapes(probed(0, 2), 4, probed(0, 2), 512);
    check_facts("placement only", placed, true, true, true);
    check_lines("placement only", placed, { placed_line, enabled_line });

    // gaps beside placement landings: off, the same switch-off line
    const auto both = fused_resolution_combine_shapes(probed(3, 2), 4, probed(3, 2), 512);
    check_facts("gap and placement", both, false, false, false);
    check_lines("gap and placement", both, { off });

    // no kernel for the plain form either: the lists stay, the layers run on the CPU and the line says why
    const sunk_line cpu_line = kv_rows_line(warn,
                                            "executes on CPU for 3 layer(s) (e.g. layer 5) because SYCL0 does not "
                                            "support it");

    const auto kept_line = [&](uint32_t decode, uint32_t prompt) {
        return kv_rows_line(warn, "kept: plain flash attention leaves no fewer layers on the CPU (" +
                                      std::to_string(decode) + " at decode, " + std::to_string(prompt) + " at prompt)");
    };
    const auto still_line = [&](uint32_t decode, uint32_t prompt) {
        return kv_rows_line(warn, "off, and plain flash attention still leaves layers on the CPU (" +
                                      std::to_string(decode) + " at decode, " + std::to_string(prompt) + " at prompt)");
    };

    // the refused entry against the plain form's two probes; `rows` is what the row lists left on the CPU
    auto against = [](fused_resolution_entry_data e, uint32_t rows, const fused_resolution_entry_data & plain_decode,
                      const fused_resolution_entry_data & plain_prompt) {
        fused_resolution_against_plain(e, rows, plain_decode, plain_prompt);
        return e;
    };

    // the plain form leaves as many on the CPU: the lists stay
    const auto kept = against(none, 6, probed(3, 0), probed(3, 0));
    check_facts("kept", kept, true, false, false);
    check_lines("kept", kept, { cpu_line, kept_line(3, 3), enabled_line });

    const auto kept_decode_only = against(decode_only, 3, probed(0, 0), probed(3, 0));
    check_facts("kept, decode only", kept_decode_only, true, true, false);
    check_lines("kept, decode only", kept_decode_only, { cpu_line, no_prompt, kept_line(0, 3), enabled_line });

    // a node the plain form leaves on the CPU counts whether a gap or placement put it there
    const auto kept_placed = against(none, 6, probed(0, 3), probed(0, 3));
    check_facts("kept, placed", kept_placed, true, false, false);
    check_lines("kept, placed", kept_placed, { cpu_line, kept_line(3, 3), enabled_line });

    // fewer: off, and what stays on the CPU is said
    const auto off_some = against(none, 6, probed(0, 0), probed(3, 0));
    check_facts("off, some left", off_some, false, false, false);
    check_lines("off, some left", off_some, { off, still_line(0, 3) });

    const auto off_all = against(none, 6, probed(0, 0), probed(0, 0));
    check_facts("off, none left", off_all, false, false, false);
    check_lines("off, none left", off_all, { off });

    // a plain probe that lands on another device counts nothing, so it cannot say the plain form is better
    auto moved     = probed(0, 0);
    moved.mismatch = true;

    const auto kept_moved = against(none, 6, moved, probed(0, 0));
    check_facts("kept, mismatch", kept_moved, true, false, false);
    check_lines("kept, mismatch", kept_moved,
                { cpu_line, kv_rows_line(warn, "kept: plain flash attention does not stay on its layer's device"),
                  enabled_line });
}

// (9) LLAMA_QWEN4_PLE_OVERLAP is off only for "0"
static void case_9_ple_overlap() {
    CHECK(ple_overlap_enabled(nullptr) && ple_overlap_enabled("") && ple_overlap_enabled("1"), "overlap on");
    CHECK(!ple_overlap_enabled("0"), "overlap off");
}

int main() {
    case_1_empty();
    case_2_partial();
    case_3_same_twice();
    case_4_changed();
    case_5_a_b_b();
    case_6_text();
    case_7_guard();
    case_8_kv_rows_shapes();
    case_9_ple_overlap();

    if (n_failed != 0) {
        fprintf(stderr, "%d check(s) failed\n", n_failed);
        return 1;
    }
    fprintf(stderr, "OK: the fused-op resolution report\n");
    return 0;
}
