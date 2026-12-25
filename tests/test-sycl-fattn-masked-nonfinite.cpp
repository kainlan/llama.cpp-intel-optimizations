// GPU numerics guard: a flash-attention KV position whose mask is -inf must not
// influence the output, whatever bytes its K and V rows hold.
//
// WHY: llama.cpp keeps freed and stale KV cells inside the n_kv window and hides
// them from attention with a -inf mask. The CPU oracle never reads such a cell
// (ggml-cpu/ops.cpp, flash_attn_ext_f16_one_chunk: `if (mv == -INFINITY)
// continue;`), so a non-finite value left in one stale cell is harmless there.
// A kernel that instead multiplies a masked V row by softmax weight 0, or adds
// the -inf mask to a NaN QK^T score, turns that one cell into NaN for every
// query row that shares the tile. Behind an `isfinite(val) ? val : 0` output
// write this surfaces as an all-zero attention row: finite, invisible to any
// NaN probe, and wrong.
//
// WHAT: every case builds one GGML_OP_FLASH_ATTN_EXT op, runs it on the SYCL
// backend and on the CPU backend in reference mode, and compares. Each case runs
// in three variants:
//   clean  -- the dead cells hold ordinary finite values (positive control: it
//             must pass on any correct kernel, so a failure in the poisoned
//             variants is attributable to the poison, not to the harness);
//   k_poison / v_poison -- NaN, +Inf and -Inf written into whole K (resp. V)
//             rows at cells whose mask is -inf for EVERY query row. Poisoning K
//             and V separately tells a QK^T-side defect from a P*V-side one.
// Dead cells are both interleaved with visible ones and in the tail pad
// (n_kv=256 with only 72 cells in use, the shape of a short prompt).
//
// Two PARTIAL variants, k_partial / v_partial, put NaN in the whole K (resp.
// V) row of one cell that the causal mask hides from the first half of the
// query rows and shows to the second half. The CPU writes NaN rows for the
// second half and finite rows for the first. A kernel must not hide the visible
// NaN (a finite SYCL row where the CPU row is non-finite fails), and the finite
// rows are scored as usual. With a single query row the cell is simply visible,
// so the decode cases run them too: that is the only place a decode kernel
// meets a non-finite K in a VISIBLE cell, where a NaN score must propagate
// rather than be flushed to weight 0.
//   Documented deviation: the XMX v1 and v2 tile kernels multiply a whole V
// tile on the matrix engine, and "dead" is decided per work-group tile, so a
// cell visible to any row of the tile keeps its V and 0 * NaN reaches the rows
// of that tile that mask it. For those kernels, and for the V variants only
// (v_partial, and v_underflow and neginf_qk below), a SYCL-non-finite row
// where the CPU row is finite is reported and allowed.
// This differs from the CPU there, and it is acceptable: the NaN is a genuine
// non-finite visible input, so the batch already reports NaN for the rows that
// see it; zeroing it instead would hide it from those rows as well. K needs no
// such allowance, because the mask is a per-element select that runs before
// the softmax.
//
// Every case except the fully masked set also runs v_underflow: NaN in the V
// row of the same cell, which the rows that see it see through a finite mask
// of -60000 instead of 0. Its softmax weight underflows to exactly 0, but the
// cell is VISIBLE, so the CPU still adds 0 * V and reports NaN for those rows.
// A kernel that skips a cell because its weight is 0, rather than because its
// mask is -inf, hides that NaN (hidden_rows > 0). Only a -inf mask means the
// cell does not exist. The XMX tile allowance above applies here too.
//
// neginf_qk is the same test reached through K instead of the mask: the cell's
// K row holds -Inf in element 0, every Q row is made positive there, so QK^T
// is exactly -inf for each row that sees the cell, and its V row is NaN. The
// mask is 0 there, so the cell is visible, and the CPU still adds its V (0 * V,
// or NaN * V when it comes first) and reports NaN. A kernel that treats a -inf
// SCORE as a dead cell, rather than a -inf MASK, hides that NaN.
//
// The CPU backend runs with use_ref: its tiled multi-query path adds the mask to
// the score and multiplies masked V by 0 exactly like the kernels under test, so
// it is only an oracle in reference mode.
//
// A case fails on any of: SYCL non-finite values, an all-zero SYCL row where the
// CPU row is non-zero (the sanitizer signature), a row left holding the dst
// sentinel (an unwritten row), or NMSE above test-backend-ops' FLASH_ATTN_EXT
// bound (reported but not gated for the nondeterministic XMX v1 kernel). The
// CPU output must itself be finite for clean and k_poison / v_poison; for the
// row-wise variants it must be non-finite exactly in the rows that see the
// poisoned cell. Otherwise the case is void.
//
// KERNEL COVERAGE: the kernel is chosen by the dispatcher from the shape and
// the environment. The test sets GGML_SYCL_FA_DISPATCH_DEBUG (unless already
// set), captures the dispatcher's "[SYCL] fattn selected" line for every
// compute, prints it as kernel=<name>, and fails a case that printed no
// dispatch line. It also fails a case whose last dispatch line is a
// "*_rejected" one: a rejected forced path falls back to a tile kernel
// without printing a second line, so the name would claim coverage of a
// kernel that never ran.
//
// ARMS. Each arm is an environment that reaches a different set of kernels.
// GGML_SYCL_FATTN_TEST_EXPECT=<arm> makes the test verify the arm's
// environment, run only the cases the arm covers, and FAIL any case whose
// kernel differs from the arm's table (expected_kernels below), so a routing
// change cannot silently drop coverage. Without it every case runs and the
// kernel is printed, not asserted.
//   default                    no FA overrides (oneDNN PP, ESIMD decode)
//   noonednn                   GGML_SYCL_FA_ONEDNN=0 (native XMX v2 for PP)
//   v1pp                       GGML_SYCL_FA_ONEDNN=0 GGML_SYCL_FA_XMX_V1_PP=1
//   noesimd                    GGML_SYCL_FA_ESIMD=0 (VEC decode, tile_d512); skips
//                              the cases oneDNN still routes
//   force-v2-decode            GGML_SYCL_FA_FORCE_PATH=xmx-v2-decode (m1n64)
//   force-v2-gqa               GGML_SYCL_FA_FORCE_PATH=xmx-v2-gqa
//   force-v2-gqa-split-packed  GGML_SYCL_FA_FORCE_PATH=xmx-v2-gqa-split-packed
//                              (split first pass plus the merge kernel)
//   force-tile                 GGML_SYCL_FA_FORCE_PATH=tile (tile_f16_ncols8)
// The XMX v2 decode kernels are reachable only through their force paths and
// only at D=64 with one query row, which is the d64_sinks_decode shape.
//
// TWO INKLING-SHAPED CASES guard the XMX v2 prompt kernel that multiplies the
// softmax weights by V on the matrix engine (xmx_v2_f16_ncols32_large_f32sv,
// _v8 when the K/V rows are 16-byte aligned and it copies them in vectors):
//   d128_sinks_window  an Inkling-2-Mini prompt layer: GQA 3, one mask per query
//                      head (a sliding window plus a finite per-head relative
//                      bias, FA_MASK_KIND_WINDOW_BIAS), attention sinks and a ragged
//                      179-row micro-batch. The window leaves the 32-key tiles
//                      before it dead for every row of a query block. All
//                      variants.
//   d128_tail_mass     a long tail of keys whose softmax weight is a half
//                      subnormal (FA_MASK_KIND_TAIL_MASS). Clean only. It
//                      guards the kernel's 2^15 pre-scale of those weights; it
//                      cannot fail on the shipped kernel and has no positive
//                      control on Xe2 (see TAIL_MASS_MASK).
// Both run under noonednn (XMX v2) and force-tile (the tile kernel, which keeps
// its weights in float: the control).
//   d128_pp72_kv_unaligned  d128_pp72 with K and V views that start 8 bytes
//                      into their buffers, so no row is 16-byte aligned and the
//                      same kernel takes its scalar copy (no _v8). All variants,
//                      under the same two arms. The inputs are d128_pp72's, and
//                      the two copies put the same halves into the same SLM
//                      cells, so wherever d128_pp72 ran <name>_v8 and this case
//                      ran <name>, the two outputs must agree bit for bit (two
//                      NaNs count as equal): a difference is a copy defect.
// LEAF COVERAGE of that kernel, clean only: d256_pp72, d128_pp72_softcap and
// d256_pp72_softcap under noonednn, d64_sinks_pp32 and d64_sinks_pp32_softcap
// under noesimd (D=64 reaches it only below the 64-row XMX-v2 PP batch with
// ESIMD off), all with F16 Q, and each under force-tile as the control. The
// kernel's F32-Q leaves are test-backend-ops' FLASH_ATTN_EXT cases, which
// build Q as F32 and cannot make it F16.
//
// NOT COVERED, by construction: the FP8 K/V branches of XMX v1/v2 and ESIMD.
// ggml_sycl_type_is_fp8_e4m3() returns false for every type, GGML_TYPE_F8_E4M3
// included, so the SYCL backend declines FP8 K/V and no FLASH_ATTN_EXT graph
// can reach them. They are verified by code reading only. The paged
// V loads belong to the opt-in paged v2 path and are out of scope here.
//
// Exit 77 when no SYCL device is present. GPU test: never run it in a loop.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;

// Written into dst before the SYCL compute; a row still holding it was never
// written by the kernel.
static constexpr float DST_SENTINEL = 12345.0f;

// test-backend-ops' test_flash_attn_ext::max_nmse_err().
static constexpr double NMSE_MAX = 5e-4;

enum poison_kind {
    POISON_NONE,
    POISON_K,
    POISON_V,
    POISON_K_PARTIAL,
    POISON_V_PARTIAL,
    POISON_V_UNDERFLOW,
    POISON_NEGINF_QK,
};

// The finite mask value the v_underflow variant gives its visible cell: large
// enough that exp(score - max) is exactly 0 in f32, still representable in f16.
static constexpr float UNDERFLOW_MASK = -60000.0f;

// FA_MASK_KIND_TAIL_MASS: Q is zero, so every score is its mask value. Cell 0
// has mask 0 and V = 0; cells 1 .. n_used-1 have this mask and V = 1. Their
// weight exp(-10) = 4.54e-5 is below the smallest normal half (6.10e-5), and
// 4096 of them carry 0.186 of cell 0's weight, so every output element is
// 0.05-0.12 (the head's sink sets where).
// What it guards: removing the XMX-v2 prompt kernel's 2^15 pre-scale of the
// weights it hands to the matrix engine as halves (XMX_V2_F32SV_P_SCALE), on
// hardware whose half conversion or matrix engine flushes half subnormals.
// Such a kernel loses the whole tail: an all-zero row and an NMSE of 1.
// Rounding a kept subnormal costs at most 2^-25 / 4.54e-5 = 6.6e-4 of the
// tail, an NMSE far below the bound.
// What it cannot do: fail on the shipped kernel, whose pre-scale makes this
// weight 1.49, a normal half; or show the flush on Xe2. Whether the B50 and
// B70 flush half subnormals in that conversion or in DPAS has not been
// measured, so on these cards the case has no positive control: a kernel
// without the pre-scale may pass it too.
static constexpr float TAIL_MASS_MASK = -10.0f;

static const char * poison_name(poison_kind p) {
    switch (p) {
        case POISON_NONE:
            return "clean";
        case POISON_K:
            return "k_poison";
        case POISON_V:
            return "v_poison";
        case POISON_K_PARTIAL:
            return "k_partial";
        case POISON_V_PARTIAL:
            return "v_partial";
        case POISON_V_UNDERFLOW:
            return "v_underflow";
        case POISON_NEGINF_QK:
            return "neginf_qk";
    }
    return "?";
}

// How build_mask fills a case's mask.
enum fa_mask_kind {
    // One mask for every head: row r sees the live cells up to its own position,
    // except the interleaved dead cells.
    FA_MASK_KIND_CAUSAL,
    // One mask per query head (ne32 = H_q), Inkling-shaped: row r sees the last
    // `window` cells up to its own position, except the interleaved dead cells,
    // each with a finite per-head relative-position bias (window_bias).
    FA_MASK_KIND_WINDOW_BIAS,
    // The subnormal-weight tail of TAIL_MASS_MASK, one mask for every head.
    FA_MASK_KIND_TAIL_MASS,
};

struct fa_case {
    const char * name;
    int          D;
    int          H_q;
    int          H_kv;
    int          ne01;
    int          n_kv;
    int          n_used;            // cells [0, n_used) are live; [n_used, n_kv) are the tail pad
    bool         sinks;
    bool         q_f32;             // D=512 routes require F32 Q; elsewhere F16 matches production
    bool         fully_masked_row;  // row 1 (or the only row) masked everywhere
    fa_mask_kind mask_kind = FA_MASK_KIND_CAUSAL;
    int          window    = 0;     // FA_MASK_KIND_WINDOW_BIAS: cells each row sees, ending at its own position
    int          kv_offset = 0;     // halves the K and V views start into their buffers (0: plain tensors)
    float        softcap   = 0.0f;  // logit softcap (0: none)
};

// The mask's head count: per query head for FA_MASK_KIND_WINDOW_BIAS, else one
// broadcast over all heads.
static int mask_heads(const fa_case & c) {
    return c.mask_kind == FA_MASK_KIND_WINDOW_BIAS ? c.H_q : 1;
}

// A finite relative-position bias that differs per head, the way Inkling adds
// its per-head bias table to the window mask: 0 at distance 0, down to
// -(0.5 + 0.25 * head).
static float window_bias(int head, int distance) {
    return -(0.5f + 0.25f * (float) head) * (float) (distance % 37) / 37.0f;
}

// Interleaved dead cells inside the live window: masked for every query row, the
// way another sequence's cells or a freed cell look to this ubatch.
static bool is_interleaved_dead(int cell, int n_used) {
    return cell < n_used && cell % 12 == 5;
}

// Cells that receive NaN/+Inf/-Inf in the poisoned variants. All are dead for
// every query row: two interleaved dead cells, the seven cells right after the
// live window (a previous request's decode cells), and two deep in the pad.
static std::vector<int> poison_cells(int n_kv, int n_used) {
    std::vector<int> cells;
    for (int c : { 17, 41 }) {  // both are 5 mod 12: interleaved dead cells
        if (c < n_used) {
            cells.push_back(c);
        }
    }
    for (int c = n_used; c < std::min(n_kv, n_used + 7); ++c) {
        cells.push_back(c);
    }
    if (n_kv > n_used + 60) {
        cells.push_back(n_used + 58);
    }
    cells.push_back(n_kv - 1);
    return cells;
}

// The cell the partial variants poison: visible to query rows >= ne01 / 2 and
// masked for the rows before them (see build_mask). If a shape ever made it an
// interleaved dead cell, the CPU output would be finite and the case VOID.
static int partial_cell(const fa_case & c) {
    return c.n_used - c.ne01 + c.ne01 / 2;
}

static bool poison_is_partial(poison_kind p) {
    return p == POISON_K_PARTIAL || p == POISON_V_PARTIAL;
}

// Variants whose CPU output has NaN rows by design, scored row by row.
static bool poison_is_rowwise(poison_kind p) {
    return poison_is_partial(p) || p == POISON_V_UNDERFLOW || p == POISON_NEGINF_QK;
}

// Variants that put NaN in the V row of a cell visible to some rows.
static bool poison_has_visible_nan_v(poison_kind p) {
    return p == POISON_V_PARTIAL || p == POISON_V_UNDERFLOW || p == POISON_NEGINF_QK;
}

static float poison_value(size_t i) {
    switch (i % 3) {
        case 0:
            return NAN;
        case 1:
            return INFINITY;
        default:
            return -INFINITY;
    }
}

// Query row r is the r-th of the last ne01 positions of the live window and sees
// every live cell up to and including its own position (only the last `window`
// of them for FA_MASK_KIND_WINDOW_BIAS), except the interleaved dead cells. With
// fully_masked_row, one row sees nothing at all. The mask is [mask_heads][ne01]
// [n_kv]; a visible cell holds 0, or the head's window_bias.
static void build_mask(const fa_case & c, std::vector<ggml_fp16_t> & mask) {
    const int heads = mask_heads(c);
    mask.assign((size_t) heads * c.ne01 * c.n_kv, ggml_fp32_to_fp16(-INFINITY));
    if (c.mask_kind == FA_MASK_KIND_TAIL_MASS) {
        for (int r = 0; r < c.ne01; ++r) {
            for (int t = 0; t < c.n_used; ++t) {
                mask[(size_t) r * c.n_kv + t] = ggml_fp32_to_fp16(t == 0 ? 0.0f : TAIL_MASS_MASK);
            }
        }
        return;
    }
    const int fully_masked = c.fully_masked_row ? (c.ne01 > 1 ? 1 : 0) : -1;
    for (int h = 0; h < heads; ++h) {
        for (int r = 0; r < c.ne01; ++r) {
            if (r == fully_masked) {
                continue;
            }
            const int last_visible  = c.n_used - c.ne01 + r;
            const int first_visible = c.window > 0 ? std::max(0, last_visible - c.window + 1) : 0;
            for (int t = first_visible; t <= last_visible; ++t) {
                if (!is_interleaved_dead(t, c.n_used)) {
                    const float m = c.mask_kind == FA_MASK_KIND_WINDOW_BIAS ? window_bias(h, last_visible - t) : 0.0f;
                    mask[((size_t) h * c.ne01 + r) * c.n_kv + t] = ggml_fp32_to_fp16(m);
                }
            }
        }
    }
}

static void fill_f16(std::vector<ggml_fp16_t> & out, size_t n, std::mt19937 & rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    out.resize(n);
    for (ggml_fp16_t & v : out) {
        v = ggml_fp32_to_fp16(dist(rng));
    }
}

static void fill_f32(std::vector<float> & out, size_t n, std::mt19937 & rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    out.resize(n);
    for (float & v : out) {
        v = dist(rng);
    }
}

struct fa_inputs {
    std::vector<float>       q_f32;
    std::vector<ggml_fp16_t> q_f16;
    std::vector<ggml_fp16_t> k;
    std::vector<ggml_fp16_t> v;
    std::vector<ggml_fp16_t> mask;
    std::vector<float>       sinks;
};

static fa_inputs make_inputs(const fa_case & c, poison_kind poison) {
    fa_inputs    in;
    std::mt19937 rng(0xdd82u ^ ((unsigned) c.D * 2654435761u) ^ ((unsigned) c.ne01 * 40503u) ^
                     ((unsigned) c.H_q * 0x9e3779b9u));
    const size_t n_q  = (size_t) c.D * c.ne01 * c.H_q;
    const size_t n_kv = (size_t) c.D * c.n_kv * c.H_kv;
    if (c.q_f32) {
        fill_f32(in.q_f32, n_q, rng, -1.0f, 1.0f);
    } else {
        fill_f16(in.q_f16, n_q, rng, -1.0f, 1.0f);
    }
    fill_f16(in.k, n_kv, rng, -1.0f, 1.0f);
    fill_f16(in.v, n_kv, rng, -1.0f, 1.0f);
    build_mask(c, in.mask);
    if (c.sinks) {
        fill_f32(in.sinks, (size_t) c.H_q, rng, -1.0f, 1.0f);
    }
    if (c.mask_kind == FA_MASK_KIND_TAIL_MASS) {
        // Zero Q makes every score its mask value; V is 0 at cell 0 and 1 in the
        // live tail, so the tail's weight is the whole output (see TAIL_MASS_MASK).
        std::fill(in.q_f16.begin(), in.q_f16.end(), ggml_fp32_to_fp16(0.0f));
        std::fill(in.q_f32.begin(), in.q_f32.end(), 0.0f);
        for (int h = 0; h < c.H_kv; ++h) {
            for (int t = 0; t < c.n_used; ++t) {
                for (int d = 0; d < c.D; ++d) {
                    in.v[((size_t) h * c.n_kv + t) * c.D + d] = ggml_fp32_to_fp16(t == 0 ? 0.0f : 1.0f);
                }
            }
        }
    }

    if (poison != POISON_NONE) {
        const bool                 is_k    = poison == POISON_K || poison == POISON_K_PARTIAL;
        const bool                 rowwise = poison_is_rowwise(poison);
        std::vector<ggml_fp16_t> & dst     = is_k ? in.k : in.v;
        const std::vector<int> cells = rowwise ? std::vector<int>{ partial_cell(c) } : poison_cells(c.n_kv, c.n_used);
        if (poison == POISON_V_UNDERFLOW) {
            // Every visible entry of the cell (0, or a head's finite bias).
            for (int h = 0; h < mask_heads(c); ++h) {
                for (int r = 0; r < c.ne01; ++r) {
                    ggml_fp16_t & m = in.mask[((size_t) h * c.ne01 + r) * c.n_kv + cells[0]];
                    if (std::isfinite(ggml_fp16_to_fp32(m))) {
                        m = ggml_fp32_to_fp16(UNDERFLOW_MASK);
                    }
                }
            }
        }
        if (poison == POISON_NEGINF_QK) {
            // Q[0] > 0 everywhere and K[cell][0] = -Inf make QK^T = -inf.
            for (size_t row = 0; row < (size_t) c.ne01 * c.H_q; ++row) {
                if (c.q_f32) {
                    float & q = in.q_f32[row * c.D];
                    q         = std::max(std::fabs(q), 0.25f);
                } else {
                    ggml_fp16_t & q = in.q_f16[row * c.D];
                    q               = ggml_fp32_to_fp16(std::max(std::fabs(ggml_fp16_to_fp32(q)), 0.25f));
                }
            }
            for (int h = 0; h < c.H_kv; ++h) {
                in.k[((size_t) h * c.n_kv + cells[0]) * c.D] = ggml_fp32_to_fp16(-INFINITY);
            }
        }
        for (size_t i = 0; i < cells.size(); ++i) {
            const ggml_fp16_t val = ggml_fp32_to_fp16(rowwise ? NAN : poison_value(i));
            for (int h = 0; h < c.H_kv; ++h) {
                for (int d = 0; d < c.D; ++d) {
                    dst[((size_t) h * c.n_kv + cells[i]) * c.D + d] = val;
                }
            }
        }
    }
    return in;
}

struct fa_graph {
    ggml_context * ctx   = nullptr;
    ggml_tensor *  q     = nullptr;
    ggml_tensor *  k     = nullptr;
    ggml_tensor *  v     = nullptr;
    ggml_tensor *  mask  = nullptr;
    ggml_tensor *  sinks = nullptr;
    ggml_tensor *  out   = nullptr;
    ggml_cgraph *  graph = nullptr;
};

static bool build_graph(const fa_case & c, fa_graph & g) {
    ggml_init_params params = { 16 * 1024 * 1024, nullptr, /*no_alloc=*/true };
    g.ctx                   = ggml_init(params);
    if (!g.ctx) {
        return false;
    }
    g.q = ggml_new_tensor_4d(g.ctx, c.q_f32 ? GGML_TYPE_F32 : GGML_TYPE_F16, c.D, c.ne01, c.H_q, 1);
    if (c.kv_offset > 0) {
        // Views that start kv_offset halves into a larger buffer, the way a K/V
        // cache view can start anywhere: same strides, shifted rows.
        const int64_t n_elems = (int64_t) c.D * c.n_kv * c.H_kv;
        const size_t  row     = (size_t) c.D * sizeof(ggml_fp16_t);
        const size_t  offs    = (size_t) c.kv_offset * sizeof(ggml_fp16_t);
        ggml_tensor * k_buf   = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F16, n_elems + c.kv_offset);
        ggml_tensor * v_buf   = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F16, n_elems + c.kv_offset);
        ggml_set_name(k_buf, "masked_nonfinite_k_buf");
        ggml_set_name(v_buf, "masked_nonfinite_v_buf");
        g.k = ggml_view_4d(g.ctx, k_buf, c.D, c.n_kv, c.H_kv, 1, row, row * c.n_kv, row * c.n_kv * c.H_kv, offs);
        g.v = ggml_view_4d(g.ctx, v_buf, c.D, c.n_kv, c.H_kv, 1, row, row * c.n_kv, row * c.n_kv * c.H_kv, offs);
    } else {
        g.k = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, c.D, c.n_kv, c.H_kv, 1);
        g.v = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, c.D, c.n_kv, c.H_kv, 1);
    }
    g.mask = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, c.n_kv, c.ne01, mask_heads(c), 1);
    ggml_set_name(g.q, "masked_nonfinite_q");
    ggml_set_name(g.k, "masked_nonfinite_k");
    ggml_set_name(g.v, "masked_nonfinite_v");
    ggml_set_name(g.mask, "masked_nonfinite_mask");

    const float scale = 1.0f / std::sqrt((float) c.D);
    g.out             = ggml_flash_attn_ext(g.ctx, g.q, g.k, g.v, g.mask, scale, /*max_bias=*/0.0f, c.softcap);
    if (c.sinks) {
        g.sinks = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, c.H_q);
        ggml_set_name(g.sinks, "masked_nonfinite_sinks");
        ggml_flash_attn_ext_add_sinks(g.out, g.sinks);
    }
    // llama-graph pins every FA op to an F32 accumulator; the dispatcher picks the
    // accumulator variant from it, so match production. A refused precision would
    // run a different variant than the one under test.
    if (!ggml_prec_set_acc(g.out, GGML_PREC_F32)) {
        ggml_free(g.ctx);
        g.ctx = nullptr;
        return false;
    }
    ggml_set_name(g.out, "masked_nonfinite_out");
    g.graph = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.graph, g.out);
    return true;
}

static void upload_inputs(const fa_case & c, const fa_graph & g, const fa_inputs & in) {
    if (c.q_f32) {
        ggml_backend_tensor_set(g.q, in.q_f32.data(), 0, in.q_f32.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(g.q, in.q_f16.data(), 0, in.q_f16.size() * sizeof(ggml_fp16_t));
    }
    ggml_backend_tensor_set(g.k, in.k.data(), 0, in.k.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(g.v, in.v.data(), 0, in.v.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(g.mask, in.mask.data(), 0, in.mask.size() * sizeof(ggml_fp16_t));
    if (g.sinks) {
        ggml_backend_tensor_set(g.sinks, in.sinks.data(), 0, in.sinks.size() * sizeof(float));
    }
}

static bool run_cpu(ggml_backend_t cpu, const fa_case & c, const fa_inputs & in, std::vector<float> & out) {
    fa_graph g;
    if (!build_graph(c, g)) {
        return false;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g.ctx, cpu);
    if (!buf) {
        ggml_free(g.ctx);
        return false;
    }
    upload_inputs(c, g, in);
    const bool ok = ggml_backend_graph_compute(cpu, g.graph) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.resize((size_t) ggml_nelements(g.out));
        ggml_backend_tensor_get(g.out, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(g.ctx);
    return ok;
}

// Redirects fd 2 into a temporary file for the duration of one SYCL compute so
// the dispatcher's "[SYCL] fattn selected" lines can be read back. Everything
// captured is replayed to the real stderr afterwards.
struct stderr_capture {
    FILE * tmp   = nullptr;
    int    saved = -1;

    bool begin() {
        std::fflush(stderr);
        tmp = std::tmpfile();
        if (!tmp) {
            return false;
        }
        saved = dup(STDERR_FILENO);
        if (saved < 0 || dup2(fileno(tmp), STDERR_FILENO) < 0) {
            if (saved >= 0) {
                close(saved);
                saved = -1;
            }
            std::fclose(tmp);
            tmp = nullptr;
            return false;
        }
        return true;
    }

    std::string end() {
        std::string text;
        if (!tmp) {
            return text;
        }
        std::fflush(stderr);
        dup2(saved, STDERR_FILENO);
        close(saved);
        std::rewind(tmp);
        char   chunk[4096];
        size_t n = 0;
        while ((n = std::fread(chunk, 1, sizeof(chunk), tmp)) > 0) {
            text.append(chunk, n);
        }
        std::fclose(tmp);
        tmp = nullptr;
        std::fputs(text.c_str(), stderr);
        return text;
    }
};

// The last kernel the dispatcher reported: "[SYCL] fattn selected [N/L] <name> ..."
// or "[SYCL] fattn selected [d512] <name> ...". The small-multiquery D=128 guard
// reports itself and then the tile kernel it hands over to, so the last line wins.
static std::string last_selected_kernel(const std::string & text) {
    static const char * tag = "fattn selected [";
    std::string         kernel;
    size_t              pos = 0;
    while ((pos = text.find(tag, pos)) != std::string::npos) {
        const size_t close = text.find("] ", pos);
        if (close == std::string::npos) {
            break;
        }
        const size_t start = close + 2;
        const size_t stop  = text.find_first_of(" \n", start);
        kernel             = text.substr(start, stop == std::string::npos ? std::string::npos : stop - start);
        pos                = start;
    }
    return kernel;
}

static ggml_backend_buffer_t alloc_tensor_buffer(ggml_backend_buffer_type_t buft, ggml_tensor * tensor) {
    const size_t          size   = ggml_backend_buft_get_alloc_size(buft, tensor);
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, size);
    if (!buffer) {
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    ggml_backend_tensor_alloc(buffer, tensor, ggml_backend_buffer_get_base(buffer));
    return buffer;
}

static bool run_sycl(ggml_backend_t       sycl,
                     const fa_case &      c,
                     const fa_inputs &    in,
                     std::vector<float> & out,
                     std::string &        kernel,
                     std::string &        why) {
    fa_graph g;
    if (!build_graph(c, g)) {
        why = "graph build failed";
        return false;
    }
    // One buffer per tensor that owns storage. A K/V view (kv_offset > 0) owns
    // none, and ggml_backend_tensor_alloc refuses a view: its parent gets the
    // buffer, and the view is initialised in it, view_offs bytes past the base.
    ggml_backend_buffer_type_t         buft    = ggml_backend_get_default_buffer_type(sycl);
    ggml_tensor *                      k_store = g.k->view_src ? g.k->view_src : g.k;
    ggml_tensor *                      v_store = g.v->view_src ? g.v->view_src : g.v;
    ggml_tensor *                      owned[] = { g.q, k_store, v_store, g.mask, g.sinks, g.out };
    ggml_tensor *                      views[] = { g.k, g.v };
    std::vector<ggml_backend_buffer_t> bufs;
    bool                               ok = true;
    for (ggml_tensor * t : owned) {
        if (!t) {
            continue;
        }
        ggml_backend_buffer_t b = alloc_tensor_buffer(buft, t);
        if (!b) {
            why = std::string("buffer allocation failed for ") + t->name;
            ok  = false;
            break;
        }
        bufs.push_back(b);
    }
    for (ggml_tensor * t : views) {
        if (ok && t->view_src && ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
            why = std::string("view init failed for ") + t->name;
            ok  = false;
        }
    }
    // An offset case tests the scalar copy only if the 16-byte predicate fails
    // on it. Its strides are whole rows of D halves (multiples of 16 bytes), so
    // the start addresses must be off a 16-byte bound. SYCL buffer bases are
    // 128-byte aligned, so an offset of 4 halves leaves them 8 bytes off.
    if (ok && c.kv_offset > 0) {
        const size_t k_mis = (size_t) ((uintptr_t) g.k->data % 16);
        const size_t v_mis = (size_t) ((uintptr_t) g.v->data % 16);
        if (k_mis == 0 || v_mis == 0) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "K/V views start on a 16-byte bound (K %% 16 = %zu, V %% 16 = %zu): the scalar copy would "
                          "not run",
                          k_mis, v_mis);
            why = msg;
            ok  = false;
        }
    }

    if (ok) {
        upload_inputs(c, g, in);
        std::vector<float> sentinel((size_t) ggml_nelements(g.out), DST_SENTINEL);
        ggml_backend_tensor_set(g.out, sentinel.data(), 0, sentinel.size() * sizeof(float));

        stderr_capture cap;
        const bool     capturing = cap.begin();
        ok                       = ggml_backend_graph_compute(sycl, g.graph) == GGML_STATUS_SUCCESS;
        ggml_backend_synchronize(sycl);
        if (capturing) {
            kernel = last_selected_kernel(cap.end());
        }
        if (!ok) {
            why = "SYCL compute failed";
        }
        if (ok) {
            out.resize((size_t) ggml_nelements(g.out));
            ggml_backend_tensor_get(g.out, out.data(), 0, out.size() * sizeof(float));
        }
    }
    for (ggml_backend_buffer_t b : bufs) {
        ggml_backend_buffer_free(b);
    }
    ggml_free(g.ctx);
    return ok;
}

// An arm's required environment; nullptr means the variable must be unset.
struct expect_arm {
    const char * name;
    const char * fa_onednn;
    const char * fa_xmx_v1_pp;
    const char * fa_esimd;
    const char * fa_force_path;
    bool         inherit_default;  // cases absent from the arm's rows use the default arm's
};

static const expect_arm expect_arms[] = {
    { "default",                   nullptr, nullptr, nullptr, nullptr,                   false },
    { "noonednn",                  "0",     nullptr, nullptr, nullptr,                   true  },
    { "v1pp",                      "0",     "1",     nullptr, nullptr,                   true  },
    { "noesimd",                   nullptr, nullptr, "0",     nullptr,                   false },
    { "force-v2-decode",           nullptr, nullptr, nullptr, "xmx-v2-decode",           false },
    { "force-v2-gqa",              nullptr, nullptr, nullptr, "xmx-v2-gqa",              false },
    { "force-v2-gqa-split-packed", nullptr, nullptr, nullptr, "xmx-v2-gqa-split-packed", false },
    { "force-tile",                nullptr, nullptr, nullptr, "tile",                    false },
};

struct expect_kernel {
    const char * arm;
    const char * case_name;
    const char * kernel;
};

// The kernel each arm must reach per case. A case missing from an arm (after
// inheritance) is not run under that arm. Where each row comes from: every
// noonednn, noesimd and force-tile row was observed by name on the B70 at
// 0ad930f0eb (Task 23 S2, S3 and S2b), and those three arms passed on the B50
// at the same commit; a pass checks every row's kernel, but the B50's per-case
// log was not kept. Before that, the noonednn and force-tile rows of the cases
// that existed at d135812c1 were observed on the B50 and B70 there. The other
// arms' rows were observed on the B50 and B70 when they were written.
// The default arm's d128_mq4, d128_mq4_row1_masked and d512_mq4 rows follow
// llama.cpp-l7tz and have not been observed: that arm is registered DISABLED.
static const expect_kernel expected_kernels[] = {
    { "default",                   "d128_decode",                 "esimd_f16"                            },
    { "default",                   "d128_pp72",                   "onednn"                               },
    { "default",                   "d128_mq4",                    "onednn"                               },
    { "default",                   "d64_sinks_decode",            "esimd_f16"                            },
    { "default",                   "d64_sinks_mq4",               "esimd_f16_batched"                    },
    { "default",                   "d64_sinks_pp72",              "xmx_v2_f16_pp_ncols32"                },
    { "default",                   "d256_pp16",                   "onednn"                               },
    { "default",                   "d512_decode",                 "esimd_partitioned"                    },
    { "default",                   "d512_mq4",                    "onednn"                               },
    { "default",                   "d128_decode_all_masked",      "esimd_f16"                            },
    { "default",                   "d64_sinks_decode_all_masked", "esimd_f16"                            },
    { "default",                   "d512_decode_all_masked",      "esimd_partitioned"                    },
    { "default",                   "d128_pp72_row1_masked",       "onednn"                               },
    { "default",                   "d128_mq4_row1_masked",        "onednn"                               },
    { "default",                   "d64_sinks_mq4_row1_masked",   "esimd_f16_batched"                    },
    { "default",                   "d64_sinks_pp72_row1_masked",  "xmx_v2_f16_pp_ncols32"                },

    // ne01 > 16 under PREC_F32: the F32-accumulator leaf with S*V on the matrix
    // engine (Task 23). These four ran as _f32sv at d135812c1. Their K/V rows
    // are 16-byte aligned, so from S2 on the leaf copies them to SLM in 16-byte
    // vectors (_v8), and from S3 on a work-group takes 32 query rows (ncols32),
    // as every row of this leaf below does. Observed: B70, 0ad930f0eb.
    { "noonednn",                  "d128_pp72",                   "xmx_v2_f16_ncols32_large_f32sv_v8"    },
    { "noonednn",                  "d128_pp72_row1_masked",       "xmx_v2_f16_ncols32_large_f32sv_v8"    },
    { "noonednn",                  "d128_sinks_window",           "xmx_v2_f16_ncols32_large_f32sv_v8"    },
    { "noonednn",                  "d128_tail_mass",              "xmx_v2_f16_ncols32_large_f32sv_v8"    },
    // Rows that start 8 bytes off a 16-byte bound take the scalar copy, and its
    // output is d128_pp72's bit for bit. Observed: B70, 0ad930f0eb.
    { "noonednn",                  "d128_pp72_kv_unaligned",      "xmx_v2_f16_ncols32_large_f32sv"       },
    // The same leaf at D=256 and with a logit softcap (F16 Q). Observed: B70,
    // 0ad930f0eb.
    { "noonednn",                  "d256_pp72",                   "xmx_v2_f16_ncols32_large_f32sv_v8"    },
    { "noonednn",                  "d128_pp72_softcap",           "xmx_v2_f16_ncols32_large_f32sv_v8"    },
    { "noonednn",                  "d256_pp72_softcap",           "xmx_v2_f16_ncols32_large_f32sv_v8"    },
    { "noonednn",                  "d256_pp16",                   "xmx_v2_f16_ncols16"                   },
    // With oneDNN off, a few query rows stay on the tile kernels (the default arm's rows name oneDNN).
    { "noonednn",                  "d128_mq4",                    "tile_f16_ncols4"                      },
    { "noonednn",                  "d128_mq4_row1_masked",        "tile_f16_ncols4"                      },
    { "noonednn",                  "d512_mq4",                    "tile_d512"                            },

    { "v1pp",                      "d128_pp72",                   "xmx_v1_f16_ncols8_large_kv"           },
    { "v1pp",                      "d128_pp72_row1_masked",       "xmx_v1_f16_ncols8_large_kv"           },
    { "v1pp",                      "d256_pp16",                   "xmx_v2_f16_ncols16"                   },
    { "v1pp",                      "d128_mq4",                    "tile_f16_ncols4"                      },
    { "v1pp",                      "d128_mq4_row1_masked",        "tile_f16_ncols4"                      },
    { "v1pp",                      "d512_mq4",                    "tile_d512"                            },

    // noesimd leaves out d128_pp72, d256_pp16, d128_pp72_row1_masked, and since the
    // oneDNN floor is 2 rows also d128_mq4, d128_mq4_row1_masked and d512_mq4:
    // oneDNN routes them under this arm, and they stay red until llama.cpp-t0f4.
    // noonednn and v1pp cover their native kernels.
    { "noesimd",                   "d128_decode",                 "vec_f16"                              },
    { "noesimd",                   "d64_sinks_decode",            "vec_f16"                              },
    { "noesimd",                   "d128_decode_all_masked",      "vec_f16"                              },
    { "noesimd",                   "d64_sinks_decode_all_masked", "vec_f16"                              },
    { "noesimd",                   "d512_decode",                 "tile_d512"                            },
    { "noesimd",                   "d512_decode_all_masked",      "tile_d512"                            },
    { "noesimd",                   "d64_sinks_mq4",               "xmx_v2_f16_ncols8"                    },
    { "noesimd",                   "d64_sinks_mq4_row1_masked",   "xmx_v2_f16_ncols8"                    },
    { "noesimd",                   "d64_sinks_pp72",              "xmx_v2_f16_pp_ncols32"                },
    { "noesimd",                   "d64_sinks_pp72_row1_masked",  "xmx_v2_f16_pp_ncols32"                },
    // D=64 below the 64-row XMX-v2 PP batch, with ESIMD off and the sinks
    // keeping oneDNN out, reaches the F32-accumulator leaf of Task 23.
    // Observed: B70, 0ad930f0eb.
    { "noesimd",                   "d64_sinks_pp32",              "xmx_v2_f16_ncols32_large_f32sv_v8"    },
    { "noesimd",                   "d64_sinks_pp32_softcap",      "xmx_v2_f16_ncols32_large_f32sv_v8"    },

    { "force-v2-decode",           "d64_sinks_decode",            "force_xmx_v2_decode_m1n64"            },
    { "force-v2-decode",           "d64_sinks_decode_all_masked", "force_xmx_v2_decode_m1n64"            },

    { "force-v2-gqa",              "d64_sinks_decode",            "force_xmx_v2_decode_gqa"              },
    { "force-v2-gqa",              "d64_sinks_decode_all_masked", "force_xmx_v2_decode_gqa"              },

    { "force-v2-gqa-split-packed", "d64_sinks_decode",            "force_xmx_v2_decode_gqa_split_packed" },
    { "force-v2-gqa-split-packed", "d64_sinks_decode_all_masked", "force_xmx_v2_decode_gqa_split_packed" },

    // The forced tile path does not apply to the separate D=512 dispatcher.
    { "force-tile",                "d128_decode",                 "force_tile_f16"                       },
    { "force-tile",                "d128_pp72",                   "force_tile_f16"                       },
    { "force-tile",                "d128_mq4",                    "force_tile_f16"                       },
    { "force-tile",                "d64_sinks_decode",            "force_tile_f16"                       },
    { "force-tile",                "d64_sinks_mq4",               "force_tile_f16"                       },
    { "force-tile",                "d64_sinks_pp72",              "force_tile_f16"                       },
    { "force-tile",                "d256_pp16",                   "force_tile_f16"                       },
    { "force-tile",                "d128_decode_all_masked",      "force_tile_f16"                       },
    { "force-tile",                "d64_sinks_decode_all_masked", "force_tile_f16"                       },
    { "force-tile",                "d128_pp72_row1_masked",       "force_tile_f16"                       },
    { "force-tile",                "d128_mq4_row1_masked",        "force_tile_f16"                       },
    { "force-tile",                "d64_sinks_mq4_row1_masked",   "force_tile_f16"                       },
    { "force-tile",                "d64_sinks_pp72_row1_masked",  "force_tile_f16"                       },
    { "force-tile",                "d128_sinks_window",           "force_tile_f16"                       },
    { "force-tile",                "d128_tail_mass",              "force_tile_f16"                       },
    // The controls of the cases added after d135812c1. Observed: B70,
    // 0ad930f0eb.
    { "force-tile",                "d128_pp72_kv_unaligned",      "force_tile_f16"                       },
    { "force-tile",                "d256_pp72",                   "force_tile_f16"                       },
    { "force-tile",                "d128_pp72_softcap",           "force_tile_f16"                       },
    { "force-tile",                "d256_pp72_softcap",           "force_tile_f16"                       },
    { "force-tile",                "d64_sinks_pp32",              "force_tile_f16"                       },
    { "force-tile",                "d64_sinks_pp32_softcap",      "force_tile_f16"                       },
};

static const char * lookup_expected(const char * arm, const char * case_name) {
    for (const expect_kernel & e : expected_kernels) {
        if (std::strcmp(e.arm, arm) == 0 && std::strcmp(e.case_name, case_name) == 0) {
            return e.kernel;
        }
    }
    return nullptr;
}

// The selected arm (nullptr: routing is printed but not asserted).
static const expect_arm * g_arm = nullptr;

// The kernel case_name must reach under the selected arm, or nullptr when the
// arm does not cover it. Only meaningful when g_arm is set.
static const char * expected_kernel_for(const char * case_name) {
    const char * k = lookup_expected(g_arm->name, case_name);
    if (!k && g_arm->inherit_default) {
        k = lookup_expected("default", case_name);
    }
    return k;
}

static bool env_matches(const char * name, const char * required) {
    const char * val = std::getenv(name);
    if (!required) {
        return val == nullptr;
    }
    return val != nullptr && std::strcmp(val, required) == 0;
}

// Selects the arm named by GGML_SYCL_FATTN_TEST_EXPECT and checks that the
// environment is the one the arm's table was observed under.
static bool select_arm() {
    const char * name = std::getenv("GGML_SYCL_FATTN_TEST_EXPECT");
    if (!name) {
        std::printf("expect: GGML_SYCL_FATTN_TEST_EXPECT unset, kernel routing is printed but not asserted\n");
        return true;
    }
    for (const expect_arm & a : expect_arms) {
        if (std::strcmp(a.name, name) != 0) {
            continue;
        }

        struct {
            const char * var;
            const char * required;
        } const checks[] = {
            { "GGML_SYCL_FA_ONEDNN",     a.fa_onednn     },
            { "GGML_SYCL_FA_XMX_V1_PP",  a.fa_xmx_v1_pp  },
            { "GGML_SYCL_FA_ESIMD",      a.fa_esimd      },
            { "GGML_SYCL_FA_FORCE_PATH", a.fa_force_path },
        };

        bool ok = true;
        for (const auto & chk : checks) {
            if (!env_matches(chk.var, chk.required)) {
                std::printf("FAIL: arm %s requires %s=%s\n", a.name, chk.var, chk.required ? chk.required : "(unset)");
                ok = false;
            }
        }
        g_arm = &a;
        std::printf("expect: arm %s\n", a.name);
        return ok;
    }
    std::printf("FAIL: unknown GGML_SYCL_FATTN_TEST_EXPECT=%s\n", name);
    return false;
}

static bool starts_with(const std::string & s, const char * prefix) {
    return s.rfind(prefix, 0) == 0;
}

static bool ends_with(const std::string & s, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

// sycl_out and kernel_out, when given, receive the SYCL output and the kernel
// name, for a comparison between cases (see check_v8_bit_identical).
static void run_case(ggml_backend_t       sycl,
                     ggml_backend_t       cpu,
                     const fa_case &      c,
                     poison_kind          poison,
                     const char *         expected,
                     std::vector<float> * sycl_out   = nullptr,
                     std::string *        kernel_out = nullptr) {
    char label[160];
    std::snprintf(label, sizeof(label), "%s %s D=%d H_q=%d H_kv=%d ne01=%d n_kv=%d used=%d sinks=%d", c.name,
                  poison_name(poison), c.D, c.H_q, c.H_kv, c.ne01, c.n_kv, c.n_used, (int) c.sinks);

    const fa_inputs    in = make_inputs(c, poison);
    std::vector<float> ref;
    std::vector<float> got;
    std::string        kernel;
    std::string        why;

    if (!run_cpu(cpu, c, in, ref)) {
        std::printf("FAIL [%s]: CPU reference compute failed\n", label);
        ++g_failures;
        return;
    }
    if (!run_sycl(sycl, c, in, got, kernel, why)) {
        std::printf("FAIL [%s] kernel=%s: %s\n", label, kernel.empty() ? "?" : kernel.c_str(), why.c_str());
        ++g_failures;
        return;
    }
    if (got.size() != ref.size()) {
        std::printf("FAIL [%s]: output size mismatch (sycl=%zu cpu=%zu)\n", label, got.size(), ref.size());
        ++g_failures;
        return;
    }
    if (sycl_out) {
        *sycl_out = got;
    }
    if (kernel_out) {
        *kernel_out = kernel;
    }

    // dst is [D, H_q, ne01]: one row per (query, head).
    const bool   rowwise       = poison_is_rowwise(poison);
    const size_t n_rows        = ref.size() / (size_t) c.D;
    size_t       cpu_nonfinite = 0;
    size_t       gpu_nonfinite = 0;
    size_t       cpu_nf_rows   = 0;  // rows the CPU reports non-finite
    size_t       hidden_rows   = 0;  // SYCL finite where the CPU row is not: a visible NaN hidden
    size_t       spill_rows    = 0;  // SYCL non-finite where the CPU row is finite
    size_t       zeroed_rows   = 0;  // SYCL all-zero where CPU is not
    size_t       stray_rows    = 0;  // SYCL non-zero where CPU is all-zero (fully masked row)
    size_t       sentinel_rows = 0;
    size_t       compared_rows = 0;  // rows finite on both sides, the only rows the NMSE can see
    double       mse_diff      = 0.0;
    double       mse_ref       = 0.0;
    double       max_diff      = 0.0;
    double       cmp_diff      = 0.0;  // row-wise variants: over rows finite on both sides
    double       cmp_ref       = 0.0;
    double       cmp_max_diff  = 0.0;
    for (size_t r = 0; r < n_rows; ++r) {
        bool   ref_zero     = true;
        bool   got_zero     = true;
        bool   sentinel     = false;
        bool   ref_finite   = true;
        bool   got_finite   = true;
        double row_diff     = 0.0;
        double row_ref      = 0.0;
        double row_max_diff = 0.0;
        for (int d = 0; d < c.D; ++d) {
            const float a = ref[r * c.D + d];
            const float b = got[r * c.D + d];
            cpu_nonfinite += std::isfinite(a) ? 0 : 1;
            gpu_nonfinite += std::isfinite(b) ? 0 : 1;
            ref_finite = ref_finite && std::isfinite(a);
            got_finite = got_finite && std::isfinite(b);
            ref_zero   = ref_zero && a == 0.0f;
            got_zero   = got_zero && b == 0.0f;
            sentinel   = sentinel || b == DST_SENTINEL;
            // The reference norm must not depend on the SYCL values: summing
            // it only where both sides are finite made a fully non-finite
            // SYCL result look like an all-zero oracle.
            if (std::isfinite(a)) {
                mse_ref += (double) a * (double) a;
                row_ref += (double) a * (double) a;
            }
            if (std::isfinite(a) && std::isfinite(b)) {
                const double diff = (double) b - (double) a;
                mse_diff += diff * diff;
                row_diff += diff * diff;
                max_diff     = std::max(max_diff, std::fabs(diff));
                row_max_diff = std::max(row_max_diff, std::fabs(diff));
            }
        }
        cpu_nf_rows += ref_finite ? 0 : 1;
        hidden_rows += (!ref_finite && got_finite) ? 1 : 0;
        spill_rows += (ref_finite && !got_finite) ? 1 : 0;
        zeroed_rows += (got_zero && !ref_zero) ? 1 : 0;
        stray_rows += (ref_zero && !got_zero && !sentinel) ? 1 : 0;
        sentinel_rows += sentinel ? 1 : 0;
        if (ref_finite && got_finite) {
            ++compared_rows;
            cmp_diff += row_diff;
            cmp_ref += row_ref;
            cmp_max_diff = std::max(cmp_max_diff, row_max_diff);
        }
    }
    // A non-finite SYCL value has no finite distance to the reference, so it
    // must never be summarised as a small error. The row-wise variants expect
    // non-finite rows, check them row by row above, and measure the error over
    // the rows both sides report finite.
    double nmse = 0.0;
    if (rowwise) {
        max_diff = cmp_max_diff;
        if (cmp_ref > 0.0) {
            nmse = cmp_diff / cmp_ref;
        } else if (cmp_diff > 0.0) {
            nmse = INFINITY;
        }
    } else if (gpu_nonfinite > 0) {
        nmse     = INFINITY;
        max_diff = INFINITY;
    } else if (mse_ref > 0.0) {
        nmse = mse_diff / mse_ref;
    } else if (mse_diff > 0.0) {
        nmse = INFINITY;
    }

    // XMX v1 is nondeterministic: bit-identical inputs give a different dst on
    // every call, and its clean control lands at the NMSE bound on its own. Its
    // error magnitude therefore cannot tell poison from noise, so for v1 only
    // the structural signatures of this defect gate (non-finite values, zeroed
    // rows, unwritten rows); the NMSE is still printed.
    const bool nmse_gated = !starts_with(kernel, "xmx_v1");

    // The documented tile-kernel deviation (see the file header): a V cell
    // visible to some rows of an XMX work-group tile reaches the rows of that
    // tile that mask it.
    const bool xmx_tile = starts_with(kernel, "xmx_v1") || starts_with(kernel, "xmx_v2_f16_ncols") ||
                          starts_with(kernel, "xmx_v2_f16_pp_ncols");
    const bool spill_allowed = poison_has_visible_nan_v(poison) && xmx_tile;

    // With no visible cell at all the CPU output is legitimately all zero. A
    // row-wise variant needs NaN rows (the cell is visible somewhere), and with
    // several query rows also finite rows (it is masked somewhere), or it tests
    // nothing.
    const bool expect_all_zero = c.n_used == 0;
    const bool rowwise_oracle =
        cpu_nf_rows > 0 && (cpu_nf_rows == n_rows || mse_ref > 0.0) && (c.ne01 == 1 || cpu_nf_rows < n_rows);
    const bool oracle_ok =
        rowwise ? rowwise_oracle : (cpu_nonfinite == 0 && (expect_all_zero ? mse_ref == 0.0 : mse_ref > 0.0));
    const bool finite_ok  = rowwise ? (hidden_rows == 0 && (spill_rows == 0 || spill_allowed)) : gpu_nonfinite == 0;
    // A rejected forced path runs a fallback without naming it.
    const bool rejected   = ends_with(kernel, "_rejected");
    const bool routing_ok = !kernel.empty() && !rejected && (!expected || kernel == expected);
    const bool ok = oracle_ok && routing_ok && finite_ok && zeroed_rows == 0 && stray_rows == 0 && sentinel_rows == 0 &&
                    (!nmse_gated || nmse <= NMSE_MAX);
    // A pass that relies on the documented XMX tile deviation says so.
    const char * status = !ok ? "FAIL" : (spill_rows > 0 ? "OK-DEVIATION" : "OK");

    std::printf(
        "%s [%s] kernel=%s nmse=%.3e (max %.1e%s) max_diff=%.3e compared_rows=%zu/%zu sycl_nonfinite=%zu "
        "zeroed_rows=%zu/%zu stray_rows=%zu sentinel_rows=%zu cpu_nonfinite=%zu\n",
        status, label, kernel.empty() ? "<none: no dispatch line captured>" : kernel.c_str(), nmse, NMSE_MAX,
        nmse_gated ? "" : ", not gated", max_diff, compared_rows, n_rows, gpu_nonfinite, zeroed_rows, n_rows,
        stray_rows, sentinel_rows, cpu_nonfinite);
    if (ok && compared_rows == 0 && !expect_all_zero) {
        // Every row is non-finite on one side, so the NMSE above compared
        // nothing; the pass rests on the row-level checks alone.
        std::printf("  NOTE [%s]: compared_rows=0, no numeric comparison was made; this pass is structural only\n",
                    label);
    }
    if (rejected) {
        std::printf(
            "  REJECTED [%s]: the dispatcher refused %s and fell back without naming the fallback, so this run "
            "proves nothing about %s\n",
            label, kernel.c_str(), kernel.c_str());
    }
    if (expected && !kernel.empty() && kernel != expected) {
        std::printf("  ROUTING [%s]: arm %s expects kernel=%s\n", label, g_arm->name, expected);
    }
    if (rowwise) {
        std::printf("  rows [%s]: cpu_nonfinite_rows=%zu hidden_rows=%zu spill_rows=%zu%s\n", label, cpu_nf_rows,
                    hidden_rows, spill_rows,
                    spill_rows == 0 ? "" : (spill_allowed ? " (allowed: XMX tile deviation)" : " (not allowed)"));
    }
    if (!oracle_ok) {
        if (rowwise) {
            std::printf(
                "  VOID [%s]: the CPU reference has no non-finite row, or (with several query rows) no finite one, "
                "so the poisoned cell is not visible where this variant needs it and the case proves nothing\n",
                label);
        } else {
            std::printf(
                "  VOID [%s]: the CPU reference is non-finite or has the wrong all-zero state, so this case proves "
                "nothing\n",
                label);
        }
    }
    if (!ok) {
        ++g_failures;
    }
}

// The 16-byte K/V copy of a kernel (name suffix _v8) against its scalar copy:
// d128_pp72 and d128_pp72_kv_unaligned share their inputs, and the two copies
// move the same halves into the same SLM cells, so the outputs must agree bit
// for bit (two NaNs count as equal whatever their payloads). Compared only when
// the aligned run named <name>_v8 and the unaligned run <name>; any other pair
// (force-tile's, or a routing failure, which run_case already fails) is not.
static void check_v8_bit_identical(poison_kind                poison,
                                   const std::string &        k_aligned,
                                   const std::vector<float> & aligned,
                                   const std::string &        k_unaligned,
                                   const std::vector<float> & unaligned) {
    if (k_unaligned.empty() || k_aligned != k_unaligned + "_v8") {
        std::printf("  -- v8 bit identity [%s]: not compared, kernels %s and %s are not a <name>_v8 / <name> pair\n",
                    poison_name(poison), k_aligned.empty() ? "<none>" : k_aligned.c_str(),
                    k_unaligned.empty() ? "<none>" : k_unaligned.c_str());
        return;
    }
    size_t n_diff = 0;
    size_t first  = 0;
    if (aligned.size() == unaligned.size()) {
        for (size_t i = 0; i < aligned.size(); ++i) {
            uint32_t a = 0;
            uint32_t b = 0;
            std::memcpy(&a, &aligned[i], sizeof(a));
            std::memcpy(&b, &unaligned[i], sizeof(b));
            if (a != b && !(std::isnan(aligned[i]) && std::isnan(unaligned[i]))) {
                first = n_diff == 0 ? i : first;
                ++n_diff;
            }
        }
    }
    const bool same_size = aligned.size() == unaligned.size();
    const bool ok        = same_size && n_diff == 0;
    std::printf("%s [v8 bit identity %s] kernel=%s vs %s: %zu of %zu values differ%s\n", ok ? "OK" : "FAIL",
                poison_name(poison), k_aligned.c_str(), k_unaligned.c_str(), n_diff, aligned.size(),
                same_size ? "" : ", and the output sizes differ");
    if (n_diff > 0) {
        std::printf("  first difference at %zu: %s %.9g, %s %.9g; the 16-byte copy must be bit-identical\n", first,
                    k_aligned.c_str(), aligned[first], k_unaligned.c_str(), unaligned[first]);
    }
    if (!ok) {
        ++g_failures;
    }
}

int main(int, char ** argv) {
    // First statement: it may re-exec the process (see sycl-selector-fallback.hpp).
    sycl_test_selector_fallback(argv, "level_zero:1");

    // The dispatcher writes to stderr while results go to stdout; when both
    // land in one file a block-buffered stdout is flushed mid-line and the
    // result lines are torn. Line buffering makes each result one write.
    // Nothing has been written to stdout yet (the fallback reports on stderr).
    setvbuf(stdout, nullptr, _IOLBF, 1 << 16);

    // The kernel line is the proof of which path ran; without it a pass is vacuous.
    if (!std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
        setenv("GGML_SYCL_FA_DISPATCH_DEBUG", "1", 1);
    }
    if (!std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG_LIMIT")) {
        setenv("GGML_SYCL_FA_DISPATCH_DEBUG_LIMIT", "1000000", 1);
    }

    if (ggml_backend_sycl_get_device_count() <= 0) {
        std::printf("SKIP: no SYCL GPU device available\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    ggml_backend_t sycl = ggml_backend_sycl_init(0);
    if (!sycl) {
        std::printf("SKIP: no SYCL GPU device available\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        std::printf("FAIL: CPU backend init failed\n");
        ggml_backend_free(sycl);
        return 1;
    }
    ggml_backend_cpu_set_use_ref(cpu, true);

    static const char * env_names[] = { "ONEAPI_DEVICE_SELECTOR", "GGML_SYCL_FA_ONEDNN", "GGML_SYCL_FA_XMX_V1_PP",
                                        "GGML_SYCL_FA_ESIMD", "GGML_SYCL_FA_FORCE_PATH" };
    for (const char * name : env_names) {
        const char * val = std::getenv(name);
        std::printf("env %s=%s\n", name, val ? val : "(unset)");
    }
    if (!select_arm()) {
        ggml_backend_free(cpu);
        ggml_backend_free(sycl);
        return 1;
    }
    int n_run = 0;

    // name, D, H_q, H_kv, ne01, n_kv, n_used, sinks, q_f32, fully_masked_row, mask_kind, window,
    // kv_offset, softcap (the last four default to the causal mask, 0, 0 and 0)
    const fa_case cases[] = {
        // Decode on a Mistral-shaped layer (ESIMD by default, VEC under GGML_SYCL_FA_ESIMD=0).
        { "d128_decode",       128, 32, 8, 1,   256,  72,   false, false, false, FA_MASK_KIND_CAUSAL,      0   },
        // Prefill of a 72-token prompt into a 256-cell window (oneDNN by default,
        // XMX v2 under GGML_SYCL_FA_ONEDNN=0, XMX v1 with GGML_SYCL_FA_XMX_V1_PP=1).
        { "d128_pp72",         128, 32, 8, 72,  256,  72,   false, false, false, FA_MASK_KIND_CAUSAL,      0   },
        // Small multi-query batch: oneDNN by default; with GGML_SYCL_FA_ONEDNN=0 the
        // D=128 guard sends it to the tile kernel.
        { "d128_mq4",          128, 32, 8, 4,   256,  72,   false, false, false, FA_MASK_KIND_CAUSAL,      0   },
        // GPT-OSS-shaped layers with attention sinks.
        { "d64_sinks_decode",  64,  64, 8, 1,   256,  72,   true,  false, false, FA_MASK_KIND_CAUSAL,      0   },
        { "d64_sinks_mq4",     64,  64, 8, 4,   256,  72,   true,  false, false, FA_MASK_KIND_CAUSAL,      0   },
        { "d64_sinks_pp72",    64,  64, 8, 72,  256,  72,   true,  false, false, FA_MASK_KIND_CAUSAL,      0   },
        { "d256_pp16",         256, 16, 4, 16,  256,  72,   false, false, false, FA_MASK_KIND_CAUSAL,      0   },
        // gemma4-shaped global layers. By default one row is ESIMD decode and several
        // are oneDNN; tile_d512 otherwise.
        { "d512_decode",       512, 8,  2, 1,   256,  72,   false, true,  false, FA_MASK_KIND_CAUSAL,      0   },
        { "d512_mq4",          512, 8,  2, 4,   256,  72,   false, true,  false, FA_MASK_KIND_CAUSAL,      0   },
        // Inkling-2-Mini-shaped prompt layer (GQA 3, per-head window-plus-bias
        // mask, sinks, ragged 179 rows). Row r sees cells 810+r .. 1321+r, so
        // the 25 tiles below cell 800 are dead for every row; 1500..1535 is pad.
        { "d128_sinks_window", 128, 6,  2, 179, 1536, 1500, true,  false, false, FA_MASK_KIND_WINDOW_BIAS, 512 },
    };
    const poison_kind variants[] = { POISON_NONE,      POISON_K,           POISON_V,        POISON_K_PARTIAL,
                                     POISON_V_PARTIAL, POISON_V_UNDERFLOW, POISON_NEGINF_QK };
    constexpr size_t  N_VARIANTS = sizeof(variants) / sizeof(variants[0]);

    // d128_pp72's SYCL outputs and kernels, per variant, for the bit-identity
    // check of d128_pp72_kv_unaligned.
    std::vector<float> pp72_out[N_VARIANTS];
    std::string        pp72_kernel[N_VARIANTS];

    for (const fa_case & c : cases) {
        const char * expected = g_arm ? expected_kernel_for(c.name) : nullptr;
        if (g_arm && !expected) {
            std::printf("== %s == (not covered by arm %s)\n", c.name, g_arm->name);
            continue;
        }
        std::printf("== %s ==\n", c.name);
        ++n_run;
        const bool keep = std::strcmp(c.name, "d128_pp72") == 0;
        for (size_t v = 0; v < N_VARIANTS; ++v) {
            run_case(sycl, cpu, c, variants[v], expected, keep ? &pp72_out[v] : nullptr,
                     keep ? &pp72_kernel[v] : nullptr);
        }
    }

    // A query row with every cell masked: the CPU writes 0 (S == 0 guard), or
    // 0 / S when a sink supplies the whole denominator, and so must every
    // kernel. Kept apart from the poisoned cases so a failure here is not
    // mistaken for a poison failure. Clean K/V only.
    std::printf("== fully masked rows ==\n");
    const fa_case fully_masked[] = {
        { "d128_decode_all_masked",      128, 32, 8, 1,  256, 0,  false, false, false },
        // A sink supplies the whole denominator: 0 / S.
        { "d64_sinks_decode_all_masked", 64,  64, 8, 1,  256, 0,  true,  false, false },
        { "d512_decode_all_masked",      512, 8,  2, 1,  256, 0,  false, true,  false },
        { "d128_pp72_row1_masked",       128, 32, 8, 72, 256, 72, false, false, true  },
        { "d128_mq4_row1_masked",        128, 32, 8, 4,  256, 72, false, false, true  },
        { "d64_sinks_mq4_row1_masked",   64,  64, 8, 4,  256, 72, true,  false, true  },
        { "d64_sinks_pp72_row1_masked",  64,  64, 8, 72, 256, 72, true,  false, true  },
    };
    for (const fa_case & c : fully_masked) {
        const char * expected = g_arm ? expected_kernel_for(c.name) : nullptr;
        if (g_arm && !expected) {
            std::printf("-- %s (not covered by arm %s)\n", c.name, g_arm->name);
            continue;
        }
        ++n_run;
        run_case(sycl, cpu, c, POISON_NONE, expected);
    }

    // Softmax weights that are half subnormals (see TAIL_MASS_MASK). Clean K/V
    // only: the case is about precision, not about dead cells.
    std::printf("== subnormal-weight tail ==\n");
    const fa_case tail_mass[] = {
        { "d128_tail_mass", 128, 4, 2, 32, 4160, 4097, true, false, false, FA_MASK_KIND_TAIL_MASS, 0 },
    };
    for (const fa_case & c : tail_mass) {
        const char * expected = g_arm ? expected_kernel_for(c.name) : nullptr;
        if (g_arm && !expected) {
            std::printf("-- %s (not covered by arm %s)\n", c.name, g_arm->name);
            continue;
        }
        ++n_run;
        run_case(sycl, cpu, c, POISON_NONE, expected);
    }

    // K/V rows off a 16-byte bound: a kernel that copies rows in 16-byte vectors
    // must take its scalar copy instead, and give d128_pp72's bits (see
    // check_v8_bit_identical). Every variant, as for d128_pp72.
    std::printf("== unaligned K/V rows ==\n");
    const fa_case unaligned[] = {
        { "d128_pp72_kv_unaligned", 128, 32, 8, 72, 256, 72, false, false, false, FA_MASK_KIND_CAUSAL, 0, 4 },
    };
    for (const fa_case & c : unaligned) {
        const char * expected = g_arm ? expected_kernel_for(c.name) : nullptr;
        if (g_arm && !expected) {
            std::printf("-- %s (not covered by arm %s)\n", c.name, g_arm->name);
            continue;
        }
        ++n_run;
        for (size_t v = 0; v < N_VARIANTS; ++v) {
            std::vector<float> out;
            std::string        kernel;
            run_case(sycl, cpu, c, variants[v], expected, &out, &kernel);
            check_v8_bit_identical(variants[v], pp72_kernel[v], pp72_out[v], kernel, out);
        }
    }

    // More leaves of the F32-accumulator XMX-v2 prompt kernel (see LEAF
    // COVERAGE above). Clean K/V only: the poison variants exercise the copy
    // and the mask, which these leaves share with d128_pp72. A softcap of 0.5
    // keeps the tanh out of its linear range: with Q and K uniform in [-1, 1],
    // x = q.k * scale / softcap has a standard deviation of about 0.67 at every
    // D here, where tanh(x) is already 13% below x.
    std::printf("== leaf coverage ==\n");
    const fa_case leaves[] = {
        { "d256_pp72",              256, 16, 4, 72, 256, 72, false, false, false, FA_MASK_KIND_CAUSAL, 0, 0, 0.0f },
        { "d128_pp72_softcap",      128, 32, 8, 72, 256, 72, false, false, false, FA_MASK_KIND_CAUSAL, 0, 0, 0.5f },
        { "d256_pp72_softcap",      256, 16, 4, 72, 256, 72, false, false, false, FA_MASK_KIND_CAUSAL, 0, 0, 0.5f },
        { "d64_sinks_pp32",         64,  64, 8, 32, 256, 72, true,  false, false, FA_MASK_KIND_CAUSAL, 0, 0, 0.0f },
        { "d64_sinks_pp32_softcap", 64,  64, 8, 32, 256, 72, true,  false, false, FA_MASK_KIND_CAUSAL, 0, 0, 0.5f },
    };
    for (const fa_case & c : leaves) {
        const char * expected = g_arm ? expected_kernel_for(c.name) : nullptr;
        if (g_arm && !expected) {
            std::printf("-- %s (not covered by arm %s)\n", c.name, g_arm->name);
            continue;
        }
        ++n_run;
        run_case(sycl, cpu, c, POISON_NONE, expected);
    }

    ggml_backend_free(cpu);
    ggml_backend_free(sycl);

    if (n_run == 0) {
        std::printf("FAIL: no case ran, so this run proves nothing\n");
        return 1;
    }
    if (g_failures) {
        std::printf("FAILED: %d case(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: masked non-finite K/V cells do not reach the flash-attention output\n");
    return 0;
}
