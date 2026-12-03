// Which failed pinned staging attempts print their [STAGE-TRACE] line (alloc_pinned_stage_handle, mem-ops.cpp).
//
// SYCL-free, so a host-only test compiles the decision on its own.

#pragma once

#include <cstdint>

namespace ggml_sycl {

// What a failed staging attempt leaves its caller. A TERMINAL attempt is the caller's last: it has no further fallback,
// retries, and when it still fails the caller aborts or fails the operation, so each of its lines is the record of the
// pool at that failure. A NONTERMINAL attempt is one the caller answers itself: it tries another device next, or
// refuses and lets its own caller skip or defer the copy, so its failure can repeat once per copy.
enum class stage_alloc_attempt {
    TERMINAL,
    NONTERMINAL,
};

// Non-terminal failures that always print before sampling starts.
constexpr uint64_t STAGE_ALLOC_FAILURE_LINES_FIRST = 8;

// Whether a failed attempt prints its line. `nonterminal_ordinal` is the attempt's 1-based place among the process's
// non-terminal failures; a terminal attempt passes 0.
//
// A terminal attempt always prints, and so does every attempt with the stage trace on. Otherwise a non-terminal
// failure prints when it is one of the first STAGE_ALLOC_FAILURE_LINES_FIRST or its ordinal is a power of two: a
// refusal that repeats per copy then prints a number of lines logarithmic in its count, and a short burst still prints
// whole. An ordinal of 0 is no failure and prints nothing.
inline bool stage_alloc_failure_line_due(stage_alloc_attempt attempt,
                                         bool                trace_enabled,
                                         uint64_t            nonterminal_ordinal) {
    if (attempt == stage_alloc_attempt::TERMINAL || trace_enabled) {
        return true;
    }
    if (nonterminal_ordinal == 0) {
        return false;
    }
    return nonterminal_ordinal <= STAGE_ALLOC_FAILURE_LINES_FIRST ||
           (nonterminal_ordinal & (nonterminal_ordinal - 1)) == 0;
}

}  // namespace ggml_sycl
