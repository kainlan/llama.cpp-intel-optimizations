#pragma once

// Host decision for the fused "post norm + residual + pre norm + half cast" kernel (norm-prompt.hpp).
// No SYCL or ggml here: the backend gathers plain facts from the graph and the resolved device ranges, this
// header turns them into ONE verdict, and tests/test-sycl-norm-prompt-plan.cpp exercises every refusal.
// Nothing here writes: a refusal leaves the graph and every buffer untouched.

#include "q4-prompt-split.hpp"

#include <cmath>
#include <cstdint>
#include <initializer_list>

// Only the Glimmer width on the B70 is planned, at any row count the Q4_K prompt path takes (q4-prompt-split.hpp).
// The kernel itself needs cols % 32 == 0 and cols <= 7168.
constexpr int ggml_sycl_norm_cols = 6656;

enum ggml_sycl_norm_decline {
    GGML_SYCL_NORM_OK = 0,
    GGML_SYCL_NORM_OBSERVER,    // a diagnostic, recording or trace wants the intermediates
    GGML_SYCL_NORM_CHAIN,       // not RMS_NORM,MUL,ADD,RMS_NORM,MUL, each fed by the previous one (cvec, adapter)
    GGML_SYCL_NORM_CONSUMER,    // a dead intermediate has a reader outside the chain and the group, or is an output
    GGML_SYCL_NORM_SHAPE,       // not 6656 x rows (gather before the last layer, other batch), rows out of range,
                                // weight not one row
    GGML_SYCL_NORM_TYPE,        // not F32
    GGML_SYCL_NORM_STRIDE,      // a view, or not contiguous
    GGML_SYCL_NORM_EPS,         // an epsilon that is not finite and positive
    GGML_SYCL_NORM_UNRESOLVED,  // an operand without a device address, or a misaligned one
    GGML_SYCL_NORM_ALIAS,       // a write overlaps another operand at a different offset or an unsafe identical one
    GGML_SYCL_NORM_SCRATCH,     // the planned half buffer is missing, short or misaligned
    GGML_SYCL_NORM_GROUP,       // the projection group that consumes the half would decline
    GGML_SYCL_NORM_COUNT,
};

inline const char * ggml_sycl_norm_decline_name(ggml_sycl_norm_decline d) {
    static const char * const names[GGML_SYCL_NORM_COUNT] = { "ok",         "observer", "chain",   "consumer",
                                                              "shape",      "type",     "stride",  "eps",
                                                              "unresolved", "alias",    "scratch", "group" };
    return d >= 0 && d < GGML_SYCL_NORM_COUNT ? names[d] : "?";
}

struct ggml_sycl_norm_tensor {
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
struct ggml_sycl_norm_facts {
    int          rows             = 0;      // rows of the batch: every matrix of the chain has this many
    bool         observers        = false;
    bool         chain            = false;  // ops, order, edges and COMPUTE flags verified by the caller, no view_src
    // When chain is false: the caller's own text for the first mismatch (a string literal), else a generic one.
    const char * chain_detail     = nullptr;
    // uses[j]: every reader of node j in the graph. chain_uses[j]: readers among n[j+1..4].
    int          uses[5]          = {};
    int          chain_uses[5]    = {};
    bool         output[5]        = {};
    int          group_reads_of_a = 0;  // nodes of the projection group that read a

    ggml_sycl_norm_tensor x, w_post, res, r, w_pre, a;
    float                 eps_post = 0.f;
    float                 eps_pre  = 0.f;

    uint64_t half_lo = 0, half_bytes = 0;  // planned src1 of the group (written by the fused kernel)
    uint64_t side_lo = 0, side_bytes = 0;  // the group's own scratch, must stay disjoint from half
    bool     group_ok = false;             // the group's own plan (same function the group runs) accepted
};

struct ggml_sycl_norm_plan {
    ggml_sycl_norm_decline reason     = GGML_SYCL_NORM_OK;
    const char *           detail     = "";   // which tensor and which condition, a string literal
    float                  eps_post   = 0.f;  // first reduction: before the weight and residual
    float                  eps_pre    = 0.f;  // second reduction: of the residual
    int                    cols       = ggml_sycl_norm_cols;
    int                    rows       = 0;
    uint64_t               half_bytes = 0;
};

struct ggml_sycl_norm_range {
    uint64_t lo, bytes;
    bool     in_place_ok;  // the kernel reads this element before it writes the same element of an identical output
};

// Mirrors ggml_sycl_fusion_alias_classify: disjoint, or the identical range where both sides allow it.
inline bool ggml_sycl_norm_range_safe(const ggml_sycl_norm_range & a, const ggml_sycl_norm_range & b) {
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
inline const char * ggml_sycl_norm_alias_conflict(const ggml_sycl_norm_facts & f) {
    const ggml_sycl_norm_range writes[2] = {
        { f.r.lo,    f.r.bytes,    true  },
        { f.half_lo, f.half_bytes, false },
    };
    const ggml_sycl_norm_range reads[4] = {
        { f.x.lo,      f.x.bytes,      true  },
        { f.res.lo,    f.res.bytes,    true  },
        { f.w_post.lo, f.w_post.bytes, false },
        { f.w_pre.lo,  f.w_pre.bytes,  false },
    };
    const ggml_sycl_norm_range side = { f.side_lo, f.side_bytes, false };
    if (!ggml_sycl_norm_range_safe(writes[0], writes[1])) {
        return "r overlaps the half scratch";
    }
    for (int w = 0; w < 2; ++w) {
        for (int rd = 0; rd < 4; ++rd) {
            if (!ggml_sycl_norm_range_safe(writes[w], reads[rd])) {
                return w == 0 ? (rd == 0 ? "r overlaps x at a different offset" :
                                 rd == 1 ? "r overlaps res at a different offset" :
                                 rd == 2 ? "r overlaps w_post" :
                                           "r overlaps w_pre") :
                                (rd == 0 ? "half scratch overlaps x" :
                                 rd == 1 ? "half scratch overlaps res" :
                                 rd == 2 ? "half scratch overlaps w_post" :
                                           "half scratch overlaps w_pre");
            }
        }
        if (!ggml_sycl_norm_range_safe(writes[w], side)) {
            return w == 0 ? "r overlaps the group scratch" : "half scratch overlaps the group scratch";
        }
    }
    return nullptr;
}

inline bool ggml_sycl_norm_matrix_ok(const ggml_sycl_norm_tensor & t, int rows) {
    return t.ne0 == ggml_sycl_norm_cols && t.ne1 == rows && t.rows == rows;
}

inline bool ggml_sycl_norm_weight_ok(const ggml_sycl_norm_tensor & t) {
    return t.ne0 == ggml_sycl_norm_cols && t.ne1 == 1 && t.rows == 1;
}

inline ggml_sycl_norm_plan ggml_sycl_norm_decide(const ggml_sycl_norm_facts & f) {
    ggml_sycl_norm_plan p;
    const auto          refuse = [&](ggml_sycl_norm_decline why, const char * detail) {
        p.reason = why;
        p.detail = detail;
        return p;
    };
    if (f.observers) {
        return refuse(GGML_SYCL_NORM_OBSERVER, "a graph observer, trace or recording wants the intermediates");
    }
    if (!f.chain) {
        return refuse(GGML_SYCL_NORM_CHAIN, f.chain_detail ?
                                                f.chain_detail :
                                                "not RMS_NORM,MUL,ADD,RMS_NORM,MUL fed edge to edge with COMPUTE set");
    }
    // n0, n1 and n3 are dead after the chain. n4 (a) is dead except for the group, which reads the half copy.
    // r (n2) is the one value that escapes, and it is always written.
    static const char * const dead_names[5] = {
        "first norm output has a reader outside the chain or is an output",
        "post-norm weight product has a reader outside the chain or is an output",
        "",
        "second norm output has a reader outside the chain or is an output",
        "pre-norm product a has a reader outside the projection group or is an output",
    };
    for (int j = 0; j < 5; ++j) {
        if (j == 2) {
            continue;
        }
        const int allowed = j == 4 ? f.group_reads_of_a : f.chain_uses[j];
        if (f.output[j] || f.uses[j] != allowed || allowed < 1) {
            return refuse(GGML_SYCL_NORM_CONSUMER, dead_names[j]);
        }
    }
    if (f.uses[2] < f.chain_uses[2] || f.chain_uses[2] < 1) {
        return refuse(GGML_SYCL_NORM_CONSUMER, "residual sum r has fewer readers than the chain needs");
    }

    struct named {
        const ggml_sycl_norm_tensor * t;
        const char *                  name;
    };

    const named all[6] = {
        { &f.x,      "x"      },
        { &f.w_post, "w_post" },
        { &f.res,    "res"    },
        { &f.r,      "r"      },
        { &f.w_pre,  "w_pre"  },
        { &f.a,      "a"      },
    };
    for (const auto & n : all) {
        if (!n.t->f32) {
            static const char * const text[6] = { "x is not F32", "w_post is not F32", "res is not F32",
                                                  "r is not F32", "w_pre is not F32",  "a is not F32" };
            return refuse(GGML_SYCL_NORM_TYPE, text[&n - all]);
        }
    }
    if (!q4_prompt_rows_ok(f.rows)) {
        return refuse(GGML_SYCL_NORM_SHAPE, "the row count is outside the range of the path");
    }
    static const char * const matrix_text[6] = { "x is not 6656 x rows", "", "res is not 6656 x rows",
                                                 "r is not 6656 x rows", "", "a is not 6656 x rows" };
    for (const int j : { 0, 2, 3, 5 }) {
        if (!ggml_sycl_norm_matrix_ok(*all[j].t, f.rows)) {
            return refuse(GGML_SYCL_NORM_SHAPE, matrix_text[j]);
        }
    }
    if (!ggml_sycl_norm_weight_ok(f.w_post)) {
        return refuse(GGML_SYCL_NORM_SHAPE, "w_post is not one row of 6656");
    }
    if (!ggml_sycl_norm_weight_ok(f.w_pre)) {
        return refuse(GGML_SYCL_NORM_SHAPE, "w_pre is not one row of 6656");
    }
    static const char * const stride_text[6] = {
        "x is a view or not contiguous", "w_post is a view or not contiguous", "res is a view or not contiguous",
        "r is a view or not contiguous", "w_pre is a view or not contiguous",  "a is a view or not contiguous"
    };
    for (int j = 0; j < 6; ++j) {
        if (all[j].t->view || !all[j].t->contiguous) {
            return refuse(GGML_SYCL_NORM_STRIDE, stride_text[j]);
        }
    }
    if (!std::isfinite(f.eps_post) || f.eps_post <= 0.f) {
        return refuse(GGML_SYCL_NORM_EPS, "post-norm epsilon is not finite and positive");
    }
    if (!std::isfinite(f.eps_pre) || f.eps_pre <= 0.f) {
        return refuse(GGML_SYCL_NORM_EPS, "pre-norm epsilon is not finite and positive");
    }
    const uint64_t            matrix             = uint64_t(ggml_sycl_norm_cols) * f.rows * 4;
    const uint64_t            row                = uint64_t(ggml_sycl_norm_cols) * 4;
    static const char * const unresolved_text[3] = { "x has no device address, is misaligned or has the wrong size",
                                                     "res has no device address, is misaligned or has the wrong size",
                                                     "r has no device address, is misaligned or has the wrong size" };
    const ggml_sycl_norm_tensor * const mats[3]  = { &f.x, &f.res, &f.r };
    for (int j = 0; j < 3; ++j) {
        if (!mats[j]->lo || mats[j]->lo % 4 || mats[j]->bytes != matrix) {
            return refuse(GGML_SYCL_NORM_UNRESOLVED, unresolved_text[j]);
        }
    }
    if (!f.w_post.lo || f.w_post.lo % 4 || f.w_post.bytes != row) {
        return refuse(GGML_SYCL_NORM_UNRESOLVED, "w_post has no device address, is misaligned or has the wrong size");
    }
    if (!f.w_pre.lo || f.w_pre.lo % 4 || f.w_pre.bytes != row) {
        return refuse(GGML_SYCL_NORM_UNRESOLVED, "w_pre has no device address, is misaligned or has the wrong size");
    }
    const uint64_t half_need = uint64_t(ggml_sycl_norm_cols) * f.rows * 2;
    if (!f.half_lo) {
        return refuse(GGML_SYCL_NORM_SCRATCH, "the planned half buffer has no device address");
    }
    if (f.half_lo % 64) {
        return refuse(GGML_SYCL_NORM_SCRATCH, "the planned half buffer is not 64-byte aligned");
    }
    if (f.half_bytes < half_need) {
        return refuse(GGML_SYCL_NORM_SCRATCH, "the planned half buffer is shorter than rows x 6656 halves");
    }
    if (const char * why = ggml_sycl_norm_alias_conflict(f)) {
        return refuse(GGML_SYCL_NORM_ALIAS, why);
    }
    if (!f.group_ok) {
        return refuse(GGML_SYCL_NORM_GROUP, "the projection group that reads the half would decline");
    }
    p.rows       = f.rows;
    p.eps_post   = f.eps_post;
    p.eps_pre    = f.eps_pre;
    p.half_bytes = half_need;
    return p;
}
