#pragma once

// The routes a dense MUL_MAT can take, in the order they are asked, and for each what it accepts and what it needs
// (llama.cpp-17wy). No SYCL here, so tests/test-sycl-dense-route.cpp walks every route on the host. The dispatcher,
// the fusions and the zone planner ask this header and nothing else.
//
// The first route that accepts a product takes it. The last one, ORDINARY, is the router's own selection and accepts
// everything, so a product no earlier route knows behaves as it did.
//
// The cheap facts of a product are in ggml_sycl_dense_route_facts. The questions that cost something are asked of a
// probe, only once the cheap facts accept:
//
//     bool             serves(ggml_sycl_dense_route, int64_t rows)  switches, device and the executor's own
//                                                                   admission of the route at this row count
//     ggml_layout_mode layout()                                     the layout the weight is in, or will be stored in
//     bool             f16_claim()                                  mmq_dequant_f16_plan_claims for this weight
//     bool             ordinary_f16(int64_t rows)                   the router's own f16 arm may read this weight

#include "ggml.h"
#include "q4-int4-plan.hpp"
#include "q4-prompt-split.hpp"
#include "unified-types.hpp"
#include "zone-sizing.hpp"

#include <cstdint>
#include <cstring>
#include <string>

enum ggml_sycl_dense_route : uint8_t {
    GGML_SYCL_DENSE_ROUTE_INT4_ROWS,    // few rows of a Q4_K weight, int4 kernels (q4-int4-rows.hpp)
    GGML_SYCL_DENSE_ROUTE_PROMPT_INT8,  // a Q4_K FFN group at prompt batch, 8-bit (q4-int8-prompt.hpp)
    GGML_SYCL_DENSE_ROUTE_PROMPT_F16,   // a Q4_K FFN or attention group at prompt batch (q4-prompt.hpp)
    GGML_SYCL_DENSE_ROUTE_WOQ_ROWS,     // few rows of a Q8_0 weight on the oneDNN weights-only arm
    GGML_SYCL_DENSE_ROUTE_MMVQ_ROWS,    // few rows of a Q4_0 or Q4_K weight on the MMVQ kernels
    GGML_SYCL_DENSE_ROUTE_F16_ARM,      // the weight unpacked to F16, oneDNN's product
    GGML_SYCL_DENSE_ROUTE_ORDINARY,     // whatever the router picks
    GGML_SYCL_DENSE_ROUTE_COUNT,
};

enum ggml_sycl_dense_scratch : uint8_t {
    GGML_SYCL_DENSE_SCRATCH_NONE,
    GGML_SYCL_DENSE_SCRATCH_Q8,   // the planned Q8_1 activation buffer
    GGML_SYCL_DENSE_SCRATCH_F16,  // the context's two planned dequant slots
};

struct ggml_sycl_dense_route_info {
    const char *            name;
    bool                    int8_activations;  // false: the activations are not rounded to 8 bits
    bool                    recordable;        // may go into a command graph
    bool                    may_decline;       // can still refuse when it runs: a later route then takes the product
    ggml_sycl_dense_scratch scratch;
};

inline const ggml_sycl_dense_route_info & ggml_sycl_dense_route_info_of(ggml_sycl_dense_route route) {
    static const ggml_sycl_dense_route_info info[GGML_SYCL_DENSE_ROUTE_COUNT] = {
        // name           int8   recordable  may_decline  scratch
        { "int4-rows",   true,  true,  true,  GGML_SYCL_DENSE_SCRATCH_Q8   },
        { "prompt-int8", true,  false, true,  GGML_SYCL_DENSE_SCRATCH_F16  },
        { "prompt-f16",  false, false, true,  GGML_SYCL_DENSE_SCRATCH_F16  },
        { "woq-rows",    false, false, false, GGML_SYCL_DENSE_SCRATCH_NONE },
        { "mmvq-rows",   true,  true,  false, GGML_SYCL_DENSE_SCRATCH_Q8   },
        { "f16-arm",     false, false, true,  GGML_SYCL_DENSE_SCRATCH_F16  },
        { "ordinary",    true,  true,  false, GGML_SYCL_DENSE_SCRATCH_Q8   },
    };
    return info[route < GGML_SYCL_DENSE_ROUTE_COUNT ? route : GGML_SYCL_DENSE_ROUTE_ORDINARY];
}

inline const char * ggml_sycl_dense_route_name(ggml_sycl_dense_route route) {
    return ggml_sycl_dense_route_info_of(route).name;
}

struct ggml_sycl_dense_route_facts {
    ggml_type wtype = GGML_TYPE_COUNT;
    ggml_type atype = GGML_TYPE_F32;  // activations
    ggml_type dtype = GGML_TYPE_F32;  // result
    int64_t   k     = 0;              // weight ne[0]
    int64_t   n     = 0;              // weight ne[1]
    int64_t   rows  = 0;              // activations ne[1]

    bool dense_mul_mat     = false;   // a MUL_MAT with this weight as source 0
    bool plain_2d          = false;   // one weight matrix and one batch of rows
    bool contiguous_weight = false;
    bool dense_operands    = false;   // activations and result contiguous, no view, of k x rows and n x rows
    bool whole_weight      = false;   // not in a row-split or tensor-parallel buffer
    bool resident          = false;   // loaded whole on the device: not lazy, reordered or planned on the host
    bool default_precision = false;   // no accumulator precision asked for
    bool has_scale         = false;   // the MUL_MAT carries a scale
    bool recordable_graph  = false;   // the graph holding the product may go into a command graph
    bool one_scale         = false;   // one scale and minimum per 256 columns of the whole weight (read at upload)
    bool kernel_forced     = false;   // GGML_SYCL_FORCE_KERNEL or GGML_SYCL_FORCE_MMQ: no few-row rule replaces it

    int64_t      mmvq_max_rows = 0;   // the few-row bound of the weight's type, 0 for a type with none
    const char * name          = "";  // the weight's
    uint32_t     off           = 0;   // bit per route the debug variable turns off
};

// The shape a prompt group's matrix has. The group (which matrices share one activation) is the walk's question.
enum ggml_sycl_dense_prompt_shape : uint8_t {
    GGML_SYCL_DENSE_PROMPT_NONE,
    GGML_SYCL_DENSE_PROMPT_FFN_UP,   // gate or up
    GGML_SYCL_DENSE_PROMPT_FFN_DOWN,
    GGML_SYCL_DENSE_PROMPT_ATTN_IN,  // q, k or v
    GGML_SYCL_DENSE_PROMPT_ATTN_OUT,
};

inline ggml_sycl_dense_prompt_shape ggml_sycl_dense_prompt_shape_of(int64_t k, int64_t n, const char * name) {
    const bool ffn  = name && std::strstr(name, ".ffn_");
    const bool attn = name && std::strstr(name, ".attn_");
    if (ffn && k == 6656 && n == 19968) {
        return GGML_SYCL_DENSE_PROMPT_FFN_UP;
    }
    if (ffn && k == 19968 && n == 6656) {
        return GGML_SYCL_DENSE_PROMPT_FFN_DOWN;
    }
    if (attn && k == 6656 && (n == 4096 || n == 256)) {
        return GGML_SYCL_DENSE_PROMPT_ATTN_IN;
    }
    return attn && k == 4096 && n == 6656 ? GGML_SYCL_DENSE_PROMPT_ATTN_OUT : GGML_SYCL_DENSE_PROMPT_NONE;
}

template <typename probe_t>
bool ggml_sycl_dense_route_accepts(ggml_sycl_dense_route               route,
                                   const ggml_sycl_dense_route_facts & f,
                                   probe_t &&                          probe) {
    if (route != GGML_SYCL_DENSE_ROUTE_ORDINARY && (f.off >> route & 1u)) {
        return false;
    }
    switch (route) {
        case GGML_SYCL_DENSE_ROUTE_INT4_ROWS:
            return f.wtype == GGML_TYPE_Q4_K && f.atype == GGML_TYPE_F32 && f.dtype == GGML_TYPE_F32 &&
                   f.k % ggml_sycl_q4_int4_qk == 0 && f.n % 16 == 0 && f.k <= INT32_MAX && f.n <= INT32_MAX &&
                   f.rows >= ggml_sycl_q4_int4_rows_min && f.rows <= ggml_sycl_q4_int4_rows_max && f.dense_mul_mat &&
                   f.plain_2d && f.dense_operands && !f.has_scale && f.default_precision && f.one_scale &&
                   f.whole_weight && f.resident && probe.serves(route, f.rows) && probe.layout() == GGML_LAYOUT_AOS;
        case GGML_SYCL_DENSE_ROUTE_PROMPT_INT8:
        case GGML_SYCL_DENSE_ROUTE_PROMPT_F16:
            {
                const ggml_sycl_dense_prompt_shape shape = ggml_sycl_dense_prompt_shape_of(f.k, f.n, f.name);
                const bool ffn = shape == GGML_SYCL_DENSE_PROMPT_FFN_UP || shape == GGML_SYCL_DENSE_PROMPT_FFN_DOWN;
                return f.wtype == GGML_TYPE_Q4_K && f.atype == GGML_TYPE_F32 && f.dtype == GGML_TYPE_F32 &&
                       q4_prompt_rows_ok(f.rows) && shape != GGML_SYCL_DENSE_PROMPT_NONE &&
                       (route != GGML_SYCL_DENSE_ROUTE_PROMPT_INT8 || ffn) && f.dense_mul_mat && f.plain_2d &&
                       f.dense_operands && !f.has_scale && f.default_precision && probe.serves(route, f.rows);
            }
        case GGML_SYCL_DENSE_ROUTE_WOQ_ROWS:
            {
                ggml_sycl::zone_q8_0_woq_rows_facts woq;
                woq.rows              = f.rows;
                woq.q8_0_weight       = f.wtype == GGML_TYPE_Q8_0;
                woq.contiguous_weight = f.contiguous_weight;
                woq.whole_weight      = f.whole_weight;
                woq.f32_activations   = f.atype == GGML_TYPE_F32;
                woq.default_precision = f.default_precision;
                woq.dense_mul_mat     = f.dense_mul_mat;
                woq.recordable_graph  = f.recordable_graph;
                return !f.kernel_forced &&
                       ggml_sycl::zone_q8_0_woq_takes_rows(woq, [&] { return probe.serves(route, f.rows); });
            }
        case GGML_SYCL_DENSE_ROUTE_MMVQ_ROWS:
            {
                ggml_sycl::zone_mmvq_rows_facts rows;
                rows.rows          = f.rows;
                rows.max_rows      = f.mmvq_max_rows;
                rows.rows_type     = f.wtype == GGML_TYPE_Q4_0 || f.wtype == GGML_TYPE_Q4_K;
                rows.plain_2d      = f.plain_2d;
                rows.whole_weight  = f.whole_weight;
                rows.f32_operands  = f.atype == GGML_TYPE_F32 && f.dtype == GGML_TYPE_F32;
                rows.dense_mul_mat = f.dense_mul_mat;
                // Decode and every other weight type stop here, without a look at where the weight is.
                rows.rows_layout   = true;
                if (f.kernel_forced || !ggml_sycl::zone_mmvq_takes_rows(rows) || !probe.serves(route, f.rows)) {
                    return false;
                }
                return probe.layout() == (f.wtype == GGML_TYPE_Q4_K ? GGML_LAYOUT_AOS : GGML_LAYOUT_SOA);
            }
        case GGML_SYCL_DENSE_ROUTE_F16_ARM:
            return ggml_sycl::dense_pp_route_prefers_f16_dequant_arm(f.wtype) && f.default_precision &&
                   f.whole_weight && probe.f16_claim() && probe.serves(route, f.rows);
        case GGML_SYCL_DENSE_ROUTE_ORDINARY:
        case GGML_SYCL_DENSE_ROUTE_COUNT:
            break;
    }
    return route == GGML_SYCL_DENSE_ROUTE_ORDINARY;
}

template <typename probe_t>
ggml_sycl_dense_route ggml_sycl_dense_route_pick(const ggml_sycl_dense_route_facts & f, probe_t && probe) {
    for (int r = 0; r < GGML_SYCL_DENSE_ROUTE_ORDINARY; ++r) {
        if (ggml_sycl_dense_route_accepts(ggml_sycl_dense_route(r), f, probe)) {
            return ggml_sycl_dense_route(r);
        }
    }
    return GGML_SYCL_DENSE_ROUTE_ORDINARY;
}

// The scratch a product of f.rows rows may use, a bit per ggml_sycl_dense_scratch: the picked route's and, while the
// route that has it may decline, that of the next route that accepts.
template <typename probe_t>
uint32_t ggml_sycl_dense_route_scratch_bits(const ggml_sycl_dense_route_facts & f, probe_t && probe) {
    uint32_t bits = 0;
    for (int r = 0; r < GGML_SYCL_DENSE_ROUTE_COUNT; ++r) {
        const ggml_sycl_dense_route route = ggml_sycl_dense_route(r);
        if (!ggml_sycl_dense_route_accepts(route, f, probe)) {
            continue;
        }
        const ggml_sycl_dense_route_info & info = ggml_sycl_dense_route_info_of(route);
        if (info.scratch != GGML_SYCL_DENSE_SCRATCH_NONE) {
            bits |= 1u << info.scratch;
        }
        if (route == GGML_SYCL_DENSE_ROUTE_ORDINARY && probe.ordinary_f16(f.rows)) {
            bits |= 1u << GGML_SYCL_DENSE_SCRATCH_F16;
        }
        if (!info.may_decline) {
            break;
        }
    }
    return bits;
}

// The fewest rows, of 1 to max_rows, at which a product of this weight may read the f16 dequant slots, or 0 if none
// does. max_rows is the context's n_ubatch: no product has more.
template <typename probe_t>
int64_t ggml_sycl_dense_route_f16_from_rows(ggml_sycl_dense_route_facts f, probe_t && probe, int64_t max_rows) {
    for (f.rows = 1; f.rows <= max_rows; ++f.rows) {
        if (ggml_sycl_dense_route_scratch_bits(f, probe) >> GGML_SYCL_DENSE_SCRATCH_F16 & 1u) {
            return f.rows;
        }
    }
    return 0;
}

// The most rows one product can have under a micro-batch of n_ubatch; an inventory that names none is read at
// llama.cpp's default.
inline int64_t ggml_sycl_dense_planned_max_rows(uint32_t n_ubatch) {
    return n_ubatch != 0 ? n_ubatch : 512;
}

// What the zone plan knows of a weight. It has no graph node, so the facts a node answers are taken as those of the
// common product: F32 in and out, dense operands, the default precision, the weight whole on the device.
struct ggml_sycl_dense_planned_weight {
    ggml_type    wtype = GGML_TYPE_COUNT;
    int64_t      k     = 0;
    int64_t      n     = 0;
    const char * name  = "";

    bool     plain_2d     = false;
    bool     mmq_admitted = false;  // the oneDNN PP admission for the MMQ types
    bool     f16_claim    = false;  // mmq_dequant_f16_plan_claims
    bool     ordinary_f16 = false;  // the router's own f16 arm reads it: the unified kernel's and the AOS claim
    uint32_t off          = 0;      // as in ggml_sycl_dense_route_facts
};

// Only the routes that read the f16 slots answer yes: any other may turn out not to serve on this device or in this
// graph, and then the slots are read after all.
struct ggml_sycl_dense_planned_probe {
    const ggml_sycl_dense_planned_weight & w;
    int64_t                                min_rows;  // the oneDNN PP batch floor, or 1 to leave it out

    bool serves(ggml_sycl_dense_route route, int64_t rows) const {
        const bool f16_route = route == GGML_SYCL_DENSE_ROUTE_PROMPT_INT8 ||
                               route == GGML_SYCL_DENSE_ROUTE_PROMPT_F16 || route == GGML_SYCL_DENSE_ROUTE_F16_ARM;
        return f16_route && w.mmq_admitted && rows >= min_rows;
    }

    ggml_layout_mode layout() const { return GGML_LAYOUT_AOS; }

    bool f16_claim() const { return w.f16_claim; }

    bool ordinary_f16(int64_t /*rows*/) const { return w.ordinary_f16; }
};

// The fewest rows at which a product of the weight may read the f16 dequant slots, of 1 to max_rows, or 0 if none does.
inline int64_t ggml_sycl_dense_planned_f16_from_rows(const ggml_sycl_dense_planned_weight & w,
                                                     int64_t                                max_rows,
                                                     int64_t                                min_rows) {
    ggml_sycl_dense_route_facts f;
    f.wtype             = w.wtype;
    f.k                 = w.k;
    f.n                 = w.n;
    f.name              = w.name;
    f.plain_2d          = w.plain_2d;
    f.dense_mul_mat     = true;
    f.contiguous_weight = true;
    f.dense_operands    = true;
    f.whole_weight      = true;
    f.resident          = true;
    f.default_precision = true;
    f.off               = w.off;
    return ggml_sycl_dense_route_f16_from_rows(f, ggml_sycl_dense_planned_probe{ w, min_rows }, max_rows);
}

// The route picked at each row count of 1 to max_rows, as "1 ordinary, 2-15 mmvq-rows, 16-512 f16-arm".
template <typename probe_t>
std::string ggml_sycl_dense_route_describe(ggml_sycl_dense_route_facts f, probe_t && probe, int64_t max_rows) {
    std::string           text;
    int64_t               first = 1;
    ggml_sycl_dense_route last  = GGML_SYCL_DENSE_ROUTE_COUNT;
    for (int64_t rows = 1; rows <= max_rows + 1; ++rows) {
        ggml_sycl_dense_route route = GGML_SYCL_DENSE_ROUTE_COUNT;
        if (rows <= max_rows) {
            f.rows = rows;
            route  = ggml_sycl_dense_route_pick(f, probe);
        }
        if (rows > 1 && route != last) {
            text += text.empty() ? "" : ", ";
            text += std::to_string(first);
            if (rows - 1 > first) {
                text += "-" + std::to_string(rows - 1);
            }
            text += " ";
            text += ggml_sycl_dense_route_name(last);
            first = rows;
        }
        last = route;
    }
    return text;
}

// The debug variable's value, route names separated by commas, as a bit per route. A name that is no route, or
// "ordinary" (there is nothing behind it), goes to *bad.
inline uint32_t ggml_sycl_dense_route_parse_off(const char * value, std::string * bad) {
    uint32_t off = 0;
    for (const char * p = value; p && *p;) {
        const char * comma = std::strchr(p, ',');
        const size_t len   = comma ? size_t(comma - p) : std::strlen(p);
        int          route = 0;
        while (route < GGML_SYCL_DENSE_ROUTE_ORDINARY) {
            const char * name = ggml_sycl_dense_route_name(ggml_sycl_dense_route(route));
            if (std::strlen(name) == len && std::strncmp(name, p, len) == 0) {
                break;
            }
            ++route;
        }
        if (route < GGML_SYCL_DENSE_ROUTE_ORDINARY) {
            off |= 1u << route;
        } else if (len && bad) {
            *bad += bad->empty() ? "" : ",";
            bad->append(p, len);
        }
        p += len + (comma ? 1 : 0);
    }
    return off;
}
