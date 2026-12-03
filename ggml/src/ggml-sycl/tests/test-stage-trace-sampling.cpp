// Host tests of stage_alloc_failure_line_due (stage-trace-sampling.hpp), which decides whether a failed pinned staging
// attempt prints its [STAGE-TRACE] line.
//
// What this proves: a terminal attempt always prints, any attempt prints with the stage trace on, and with it off a
// non-terminal failure prints when it is one of the process's first 8 or its ordinal is a power of two. What it does
// not prove: that alloc_pinned_stage_handle asks this function before it builds the line, counts every failure and
// passes each caller's class (the source contract test-sycl-stage-trace-sampling-source.py pins that).

#include "stage-trace-sampling.hpp"

#include <cstdint>
#include <cstdio>
#include <initializer_list>

using ggml_sycl::stage_alloc_attempt;
using ggml_sycl::stage_alloc_failure_line_due;

static int g_failures = 0;

static void expect(bool cond, const char * what, uint64_t ordinal) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s (ordinal %llu)\n", what, (unsigned long long) ordinal);
        ++g_failures;
    }
}

static bool nonterminal_due(uint64_t ordinal) {
    return stage_alloc_failure_line_due(stage_alloc_attempt::NONTERMINAL, /*trace_enabled=*/false, ordinal);
}

static void case_terminal_always_prints() {
    for (uint64_t ordinal : { 0ull, 1ull, 9ull, 12ull, 1000ull }) {
        expect(stage_alloc_failure_line_due(stage_alloc_attempt::TERMINAL, false, ordinal),
               "a terminal failure with the trace off does not print", ordinal);
        expect(stage_alloc_failure_line_due(stage_alloc_attempt::TERMINAL, true, ordinal),
               "a terminal failure with the trace on does not print", ordinal);
    }
}

static void case_trace_on_always_prints() {
    for (uint64_t ordinal : { 1ull, 9ull, 10ull, 12ull, 15ull, 1000ull }) {
        expect(stage_alloc_failure_line_due(stage_alloc_attempt::NONTERMINAL, true, ordinal),
               "a non-terminal failure with the trace on does not print", ordinal);
    }
}

static void case_first_eight_print() {
    for (uint64_t ordinal = 1; ordinal <= 8; ++ordinal) {
        expect(nonterminal_due(ordinal), "one of the first 8 non-terminal failures does not print", ordinal);
    }
}

static void case_later_failures_are_sampled() {
    for (uint64_t ordinal : { 9ull, 10ull, 12ull, 15ull, 17ull, 31ull, 33ull, 1023ull, 1025ull }) {
        expect(!nonterminal_due(ordinal), "a non-terminal failure past the 8th that is no power of two prints",
               ordinal);
    }
    for (uint64_t ordinal : { 16ull, 32ull, 64ull, 1024ull, 1ull << 40, 1ull << 63 }) {
        expect(nonterminal_due(ordinal), "a non-terminal failure whose ordinal is a power of two does not print",
               ordinal);
    }
    // The top of the range: one past the largest power of two a uint64_t holds, the largest ordinal, and one whose
    // low 32 bits alone are a power of two. A check that truncates the ordinal to 32 bits, or overflows while it
    // computes a power of two, prints one of them.
    for (uint64_t ordinal : { (1ull << 63) + 1, ~0ull, (1ull << 40) + 16 }) {
        expect(!nonterminal_due(ordinal), "a non-terminal failure past the 8th that is no power of two prints",
               ordinal);
    }
}

// The ordinal is the counter's value after its increment, so a non-terminal failure never carries 0; a 0 is no
// failure and prints nothing.
static void case_ordinal_zero_does_not_print() {
    expect(!nonterminal_due(0), "a non-terminal failure with ordinal 0 prints", 0);
}

int main() {
    case_terminal_always_prints();
    case_trace_on_always_prints();
    case_first_eight_print();
    case_later_failures_are_sampled();
    case_ordinal_zero_does_not_print();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("stage trace sampling: all cases passed\n");
    return 0;
}
