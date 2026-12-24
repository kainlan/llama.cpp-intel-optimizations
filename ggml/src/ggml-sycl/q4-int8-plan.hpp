#pragma once

// Host decision for the 8-bit FFN product (q4-int8-prompt.hpp): where the two int8 activation buffers go.
// No SYCL or ggml here: the backend gathers plain addresses from the group it has already planned, this header
// turns them into one verdict, and tests/test-sycl-q4-int8-plan.cpp exercises every refusal.
// Nothing here writes: a refusal leaves the graph and every buffer untouched, and the group runs exact.
//
// The memory plan allocates nothing. The exact FFN group leaves two F32 graph outputs of 512 x 19968 dead (the
// gate and up projections, used as prefix scratch); only the down output escapes. The int8 activations are
// carved out of those two dead buffers, around the down output (the allocator may have put it inside one of
// them), the half activation and the half side buffer. A batch of fewer rows (q4-prompt-split.hpp) has dead
// buffers and activations that are smaller by the same factor.

#include "q4-prompt-split.hpp"

#include <cstddef>
#include <cstdint>

constexpr int ggml_sycl_q4_int8_rows   = q4_prompt_rows_max;  // rows of the full batch and row stride of d
constexpr int ggml_sycl_q4_int8_k_up   = 6656;                // K of gate and up, N of down
constexpr int ggml_sycl_q4_int8_k_down = 19968;               // N of gate and up, K of down

// int8 [rows][k] then float [k / 256][512]: one scale per 256 columns of a row, at a row stride of 512 whatever
// `rows` is. Both multiples of 64.
constexpr size_t ggml_sycl_q4_int8_act_q_bytes(int k, int rows) {
    return size_t(rows) * k;
}

constexpr size_t ggml_sycl_q4_int8_act_d_bytes(int k) {
    return size_t(k / 256) * ggml_sycl_q4_int8_rows * sizeof(float);
}

constexpr size_t ggml_sycl_q4_int8_act_bytes(int k, int rows) {
    return ggml_sycl_q4_int8_act_q_bytes(k, rows) + ggml_sycl_q4_int8_act_d_bytes(k);
}

// What one dead buffer must hold at least: the F32 result of gate or up.
constexpr size_t ggml_sycl_q4_int8_dead_bytes(int rows) {
    return size_t(rows) * ggml_sycl_q4_int8_k_down * sizeof(float);
}

// GGML_SYCL_PP_FFN_INT8: the 8-bit product is the default. Unset, empty and 1 are on; 0 turns it off (the exact FP16
// path); any other value is off too, and the caller says so once, naming the value: a mistyped "off" must not leave
// the approximate path on.
enum ggml_sycl_q4_int8_switch {
    GGML_SYCL_Q4_INT8_SWITCH_OFF = 0,  // "0"
    GGML_SYCL_Q4_INT8_SWITCH_ON,       // unset, empty or "1"
    GGML_SYCL_Q4_INT8_SWITCH_BAD,      // anything else: off, with a warning
};

inline ggml_sycl_q4_int8_switch ggml_sycl_q4_int8_parse_switch(const char * value) {
    if (!value || !value[0]) {
        return GGML_SYCL_Q4_INT8_SWITCH_ON;
    }
    if (!value[1]) {
        if (value[0] == '1') {
            return GGML_SYCL_Q4_INT8_SWITCH_ON;
        }
        if (value[0] == '0') {
            return GGML_SYCL_Q4_INT8_SWITCH_OFF;
        }
    }
    return GGML_SYCL_Q4_INT8_SWITCH_BAD;
}

enum ggml_sycl_q4_int8_decline {
    GGML_SYCL_Q4_INT8_OK = 0,
    GGML_SYCL_Q4_INT8_ROWS,          // a row count the path does not take
    GGML_SYCL_Q4_INT8_UNRESOLVED,    // a dead buffer without a device address
    GGML_SYCL_Q4_INT8_DEAD_SHORT,    // a dead buffer smaller than rows x 19968 F32
    GGML_SYCL_Q4_INT8_DEAD_ALIGN,    // a dead buffer not 64-byte aligned
    GGML_SYCL_Q4_INT8_DEAD_OVERLAP,  // the two dead buffers overlap each other
    GGML_SYCL_Q4_INT8_NO_ROOM,       // after the carve-out the two activations do not fit
    GGML_SYCL_Q4_INT8_COUNT,
};

inline const char * ggml_sycl_q4_int8_decline_name(ggml_sycl_q4_int8_decline d) {
    static const char * const names[GGML_SYCL_Q4_INT8_COUNT] = {
        "ok", "rows", "unresolved", "dead buffer short", "dead buffer unaligned", "dead buffers overlap", "no room"
    };
    return d >= 0 && d < GGML_SYCL_Q4_INT8_COUNT ? names[d] : "?";
}

struct ggml_sycl_q4_int8_span {
    uint64_t lo    = 0;  // device address
    uint64_t bytes = 0;
};

struct ggml_sycl_q4_int8_facts {
    int                    rows = 0;  // rows of the batch, q4_prompt_rows_floor to 512
    ggml_sycl_q4_int8_span dead[2];   // the gate and up outputs (F32, rows x 19968)
    ggml_sycl_q4_int8_span keep[3];   // down output, half activation, half side buffer: untouched by the plan
};

struct ggml_sycl_q4_int8_plan {
    ggml_sycl_q4_int8_decline reason   = GGML_SYCL_Q4_INT8_OK;
    const char *              detail   = "";  // which condition, a string literal
    uint64_t                  up_act   = 0;   // the quantised half activation read by gate and up (K 6656)
    uint64_t                  down_act = 0;   // the quantised SwiGLU product read by down (K 19968)
};

namespace ggml_sycl_q4_int8_detail {

constexpr uint64_t align_up(uint64_t x) {
    return (x + 63) & ~uint64_t(63);
}

// The free pieces: each dead buffer less every keep span, cursor = where the next placement starts.
struct pieces {
    static constexpr int max = 16;
    uint64_t             lo[max];
    uint64_t             hi[max];
    int                  n = 0;

    void add(uint64_t a, uint64_t b) {
        if (a < b && n < max) {
            lo[n] = a;
            hi[n] = b;
            ++n;
        }
    }

    void subtract(const ggml_sycl_q4_int8_span & s) {
        if (!s.bytes) {
            return;
        }
        const uint64_t slo = s.lo, shi = s.lo + s.bytes;
        const int      m = n;
        n                = 0;
        for (int i = 0; i < m; ++i) {
            const uint64_t a = lo[i], b = hi[i];
            if (shi <= a || b <= slo) {
                add(a, b);
                continue;
            }
            add(a, slo);
            add(shi, b);
        }
    }

    // First fit with a 64-byte aligned start, consuming the piece from the front. 0 when nothing fits.
    uint64_t take(uint64_t bytes) {
        for (int i = 0; i < n; ++i) {
            const uint64_t start = align_up(lo[i]);
            if (start < hi[i] && hi[i] - start >= bytes) {
                lo[i] = start + bytes;
                return start;
            }
        }
        return 0;
    }
};

}  // namespace ggml_sycl_q4_int8_detail

inline ggml_sycl_q4_int8_plan ggml_sycl_q4_int8_decide(const ggml_sycl_q4_int8_facts & f) {
    ggml_sycl_q4_int8_plan p;
    const auto             refuse = [&](ggml_sycl_q4_int8_decline r, const char * detail) {
        p.reason = r;
        p.detail = detail;
        return p;
    };
    if (!q4_prompt_rows_ok(f.rows)) {
        return refuse(GGML_SYCL_Q4_INT8_ROWS, "the row count is outside the range of the path");
    }
    for (int i = 0; i < 2; ++i) {
        if (!f.dead[i].lo) {
            return refuse(GGML_SYCL_Q4_INT8_UNRESOLVED, i ? "the second dead buffer has no device address" :
                                                            "the first dead buffer has no device address");
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (f.dead[i].bytes < ggml_sycl_q4_int8_dead_bytes(f.rows)) {
            return refuse(GGML_SYCL_Q4_INT8_DEAD_SHORT, i ? "the second dead buffer is below rows x 19968 F32" :
                                                            "the first dead buffer is below rows x 19968 F32");
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (f.dead[i].lo & 63) {
            return refuse(GGML_SYCL_Q4_INT8_DEAD_ALIGN, i ? "the second dead buffer is not 64-byte aligned" :
                                                            "the first dead buffer is not 64-byte aligned");
        }
    }
    if (f.dead[0].lo < f.dead[1].lo + f.dead[1].bytes && f.dead[1].lo < f.dead[0].lo + f.dead[0].bytes) {
        return refuse(GGML_SYCL_Q4_INT8_DEAD_OVERLAP, "the gate and up outputs overlap each other");
    }
    ggml_sycl_q4_int8_detail::pieces free_room;
    for (int i = 0; i < 2; ++i) {
        free_room.add(f.dead[i].lo, f.dead[i].lo + f.dead[i].bytes);
    }
    for (int i = 0; i < 3; ++i) {
        free_room.subtract(f.keep[i]);
    }
    // The larger buffer first: it needs the longer piece.
    p.down_act = free_room.take(ggml_sycl_q4_int8_act_bytes(ggml_sycl_q4_int8_k_down, f.rows));
    if (!p.down_act) {
        return refuse(GGML_SYCL_Q4_INT8_NO_ROOM, "the down activation fits in no free piece of the dead buffers");
    }
    p.up_act = free_room.take(ggml_sycl_q4_int8_act_bytes(ggml_sycl_q4_int8_k_up, f.rows));
    if (!p.up_act) {
        p.down_act = 0;
        return refuse(GGML_SYCL_Q4_INT8_NO_ROOM,
                      "the gate and up activation fits in no free piece of the dead buffers");
    }
    return p;
}
