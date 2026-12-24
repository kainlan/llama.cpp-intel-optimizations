#pragma once

// Host decision for the fused "post norm + residual + pre norm + half cast" kernel (norm.hpp).
// No SYCL or ggml here: the caller gathers plain facts from the graph and the resolved device
// ranges, this header turns them into ONE verdict, and check-norm.cpp exercises every refusal.
// Nothing here writes: a refusal leaves the graph and every buffer untouched.

#include <cmath>
#include <cstdint>
#include <initializer_list>

// Only the PP512 B70 shape is planned. The kernel itself needs cols % 32 == 0 and cols <= 7168.
constexpr int glimmer_norm_cols = 6656;
constexpr int glimmer_norm_rows = 512;

enum glimmer_norm_decline {
    GLIMMER_NORM_OK = 0,
    GLIMMER_NORM_OBSERVER,    // a diagnostic, recording or trace wants the intermediates
    GLIMMER_NORM_CHAIN,       // not RMS_NORM,MUL,ADD,RMS_NORM,MUL, each fed by the previous one (cvec, adapter)
    GLIMMER_NORM_CONSUMER,    // a dead intermediate has a reader outside the chain and the group, or is an output
    GLIMMER_NORM_SHAPE,       // not 6656 x 512 (gather before the last layer, other batch), weight not one row
    GLIMMER_NORM_TYPE,        // not F32
    GLIMMER_NORM_STRIDE,      // a view, or not contiguous
    GLIMMER_NORM_EPS,         // an epsilon that is not finite and positive
    GLIMMER_NORM_UNRESOLVED,  // an operand without a device address, or a misaligned one
    GLIMMER_NORM_ALIAS,       // a write overlaps another operand at a different offset or an unsafe identical one
    GLIMMER_NORM_SCRATCH,     // the planned half buffer is missing, short or misaligned
    GLIMMER_NORM_GROUP,       // the Glimmer group that consumes the half would decline
    GLIMMER_NORM_COUNT,
};

inline const char * glimmer_norm_decline_name(glimmer_norm_decline d) {
    static const char * const names[GLIMMER_NORM_COUNT] = { "ok",         "observer", "chain",   "consumer",
                                                            "shape",      "type",     "stride",  "eps",
                                                            "unresolved", "alias",    "scratch", "group" };
    return d >= 0 && d < GLIMMER_NORM_COUNT ? names[d] : "?";
}

struct glimmer_norm_tensor {
    bool     f32        = false;
    bool     view       = false;
    bool     contiguous = false;
    int64_t  ne0        = 0;
    int64_t  ne1        = 0;
    int64_t  rows       = 0;  // product of ne1..ne3
    uint64_t lo         = 0;  // resolved device address, 0 when unresolved
    uint64_t bytes      = 0;
};

// Node order is n0 RMS_NORM(x), n1 MUL(w_post), n2 ADD(res) = r, n3 RMS_NORM(r), n4 MUL(w_pre) = a.
struct glimmer_norm_facts {
    bool observers        = false;
    bool chain            = false;  // ops, order, edges and COMPUTE flags verified by the caller, no view_src
    // uses[j]: every reader of node j in the graph. chain_uses[j]: readers among n[j+1..4].
    int  uses[5]          = {};
    int  chain_uses[5]    = {};
    bool output[5]        = {};
    int  group_reads_of_a = 0;  // nodes of the Glimmer group that read a

    glimmer_norm_tensor x, w_post, res, r, w_pre, a;
    float               eps_post = 0.f;
    float               eps_pre  = 0.f;

    uint64_t half_lo = 0, half_bytes = 0;  // planned src1 of the group (written by the fused kernel)
    uint64_t side_lo = 0, side_bytes = 0;  // the group's own scratch, must stay disjoint from half
    bool     group_ok = false;             // the group's own plan (same function the group runs) accepted
};

struct glimmer_norm_plan {
    glimmer_norm_decline reason     = GLIMMER_NORM_OK;
    float                eps_post   = 0.f;  // first reduction: before the weight and residual
    float                eps_pre    = 0.f;  // second reduction: of the residual
    int                  cols       = glimmer_norm_cols;
    int                  rows       = glimmer_norm_rows;
    uint64_t             half_bytes = 0;
};

struct glimmer_norm_range {
    uint64_t lo, bytes;
    bool     in_place_ok;  // the kernel reads this element before it writes the same element of an identical output
};

// Mirrors ggml_sycl_fusion_alias_classify: disjoint, or the identical range where both sides allow it.
inline bool glimmer_norm_range_safe(const glimmer_norm_range & a, const glimmer_norm_range & b) {
    if (!a.bytes || !b.bytes) {
        return true;
    }
    if (a.lo + a.bytes <= b.lo || b.lo + b.bytes <= a.lo) {
        return true;
    }
    return a.lo == b.lo && a.bytes == b.bytes && a.in_place_ok && b.in_place_ok;
}

// Only what the kernel writes is a write: r and the half scratch. Intermediates are never materialised.
// A work-group owns one row, reads x, res and writes r over its own columns, so only an identical x or res
// range is admitted as r; the half scratch and every weight must be disjoint from everything.
inline bool glimmer_norm_alias_safe(const glimmer_norm_facts & f) {
    const glimmer_norm_range writes[2] = {
        { f.r.lo,    f.r.bytes,    true  },
        { f.half_lo, f.half_bytes, false },
    };
    const glimmer_norm_range reads[4] = {
        { f.x.lo,      f.x.bytes,      true  },
        { f.res.lo,    f.res.bytes,    true  },
        { f.w_post.lo, f.w_post.bytes, false },
        { f.w_pre.lo,  f.w_pre.bytes,  false },
    };
    const glimmer_norm_range side = { f.side_lo, f.side_bytes, false };
    if (!glimmer_norm_range_safe(writes[0], writes[1])) {
        return false;
    }
    for (const auto & w : writes) {
        for (const auto & rd : reads) {
            if (!glimmer_norm_range_safe(w, rd)) {
                return false;
            }
        }
        if (!glimmer_norm_range_safe(w, side)) {
            return false;
        }
    }
    return true;
}

inline bool glimmer_norm_matrix_ok(const glimmer_norm_tensor & t) {
    return t.ne0 == glimmer_norm_cols && t.ne1 == glimmer_norm_rows && t.rows == glimmer_norm_rows;
}

inline bool glimmer_norm_weight_ok(const glimmer_norm_tensor & t) {
    return t.ne0 == glimmer_norm_cols && t.ne1 == 1 && t.rows == 1;
}

inline glimmer_norm_plan glimmer_norm_decide(const glimmer_norm_facts & f) {
    glimmer_norm_plan p;
    const auto        refuse = [&](glimmer_norm_decline why) {
        p.reason = why;
        return p;
    };
    if (f.observers) {
        return refuse(GLIMMER_NORM_OBSERVER);
    }
    if (!f.chain) {
        return refuse(GLIMMER_NORM_CHAIN);
    }
    // n0, n1 and n3 are dead after the chain. n4 (a) is dead except for the group, which reads the half copy.
    // r (n2) is the one value that escapes, and it is always written.
    for (int j = 0; j < 5; ++j) {
        if (j == 2) {
            continue;
        }
        const int allowed = j == 4 ? f.group_reads_of_a : f.chain_uses[j];
        if (f.output[j] || f.uses[j] != allowed || allowed < 1) {
            return refuse(GLIMMER_NORM_CONSUMER);
        }
    }
    if (f.uses[2] < f.chain_uses[2] || f.chain_uses[2] < 1) {
        return refuse(GLIMMER_NORM_CONSUMER);
    }
    const glimmer_norm_tensor * all[6] = { &f.x, &f.w_post, &f.res, &f.r, &f.w_pre, &f.a };
    for (const auto * t : all) {
        if (!t->f32) {
            return refuse(GLIMMER_NORM_TYPE);
        }
    }
    for (const auto * t : { &f.x, &f.res, &f.r, &f.a }) {
        if (!glimmer_norm_matrix_ok(*t)) {
            return refuse(GLIMMER_NORM_SHAPE);
        }
    }
    for (const auto * t : { &f.w_post, &f.w_pre }) {
        if (!glimmer_norm_weight_ok(*t)) {
            return refuse(GLIMMER_NORM_SHAPE);
        }
    }
    for (const auto * t : all) {
        if (t->view || !t->contiguous) {
            return refuse(GLIMMER_NORM_STRIDE);
        }
    }
    if (!std::isfinite(f.eps_post) || !std::isfinite(f.eps_pre) || f.eps_post <= 0.f || f.eps_pre <= 0.f) {
        return refuse(GLIMMER_NORM_EPS);
    }
    const uint64_t matrix = uint64_t(glimmer_norm_cols) * glimmer_norm_rows * 4;
    const uint64_t row    = uint64_t(glimmer_norm_cols) * 4;
    for (const auto * t : { &f.x, &f.res, &f.r }) {
        if (!t->lo || t->lo % 4 || t->bytes != matrix) {
            return refuse(GLIMMER_NORM_UNRESOLVED);
        }
    }
    for (const auto * t : { &f.w_post, &f.w_pre }) {
        if (!t->lo || t->lo % 4 || t->bytes != row) {
            return refuse(GLIMMER_NORM_UNRESOLVED);
        }
    }
    const uint64_t half_need = uint64_t(glimmer_norm_cols) * glimmer_norm_rows * 2;
    if (!f.half_lo || f.half_lo % 64 || f.half_bytes < half_need) {
        return refuse(GLIMMER_NORM_SCRATCH);
    }
    if (!glimmer_norm_alias_safe(f)) {
        return refuse(GLIMMER_NORM_ALIAS);
    }
    if (!f.group_ok) {
        return refuse(GLIMMER_NORM_GROUP);
    }
    p.eps_post   = f.eps_post;
    p.eps_pre    = f.eps_pre;
    p.half_bytes = half_need;
    return p;
}
