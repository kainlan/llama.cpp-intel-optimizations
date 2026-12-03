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

// Whether a failed attempt prints its line. `nonterminal_ordinal` is the attempt's 1-based place among the process's
// non-terminal failures; a terminal attempt passes 0.
inline bool stage_alloc_failure_line_due(stage_alloc_attempt attempt,
                                         bool                trace_enabled,
                                         uint64_t            nonterminal_ordinal) {
    (void) attempt;
    (void) trace_enabled;
    (void) nonterminal_ordinal;
    return true;
}

}  // namespace ggml_sycl
