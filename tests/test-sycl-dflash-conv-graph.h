// The op chain of llama_model_dflash::build_dflash2_conv (src/models/dflash2.cpp), rebuilt here so the matcher and
// device tests can make it alone, in every shape, and break it in one place at a time. Keep it in step with the
// builder: test-sycl-dflash-conv-plan also matches the builder's own chain inside a whole drafter graph.

#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstdint>

// what a near miss changes in the chain
enum dflash_conv_break {
    DFLASH_CONV_WHOLE,               // the builder's chain
    DFLASH_CONV_SECOND_READER_WALL,  // something else reads the tap weights
    DFLASH_CONV_SECOND_READER_TERM,  // something else reads the first product
    DFLASH_CONV_SECOND_READER_CONT,  // something else reads the coefficient copy
    DFLASH_CONV_REGROUPED,           // half the group size over twice the groups: another coefficient per column
    DFLASH_CONV_PAIRED_COEFFS,       // the coefficients are repeated two at a time: the same weight shape
    DFLASH_CONV_STRIDED_COEFFS,      // the coefficient view has another stride between taps
    DFLASH_CONV_PAD_AFTER,           // the second tap is padded after the rows, not before
    DFLASH_CONV_SAME_TAP,            // the second tap reads the first tap's weights
    DFLASH_CONV_WEIGHT_FIRST,        // the products take the weights as their first operand: the same values
};

struct dflash_conv_graph {
    ggml_tensor * result     = nullptr;
    // the copy of this side's coefficients, the chain's first computed node
    ggml_tensor * coeff_copy = nullptr;
    // the extra reader of a second-reader near miss, to be expanded after result
    ggml_tensor * extra      = nullptr;
};

// hidden: F32 {cols, rows}; dynamic: F32 {2 * kernel * cols / group_size, rows}; base: F32 {cols, kernel, 2}
static inline dflash_conv_graph dflash_conv_build(ggml_context *    ctx,
                                                  ggml_tensor *     hidden,
                                                  ggml_tensor *     dynamic,
                                                  ggml_tensor *     base,
                                                  int               side,
                                                  int64_t           n_blocks,
                                                  int64_t           group_size,
                                                  dflash_conv_break broken = DFLASH_CONV_WHOLE) {
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t kernel_size = base->ne[1];
    const int64_t n_groups    = hidden_size / group_size;
    const int64_t block_size  = n_tokens / n_blocks;

    dflash_conv_graph out;

    ggml_tensor * blocks = ggml_reshape_3d(ctx, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx, dynamic, n_groups, kernel_size, 2, n_tokens);

    // STRIDED_COEFFS steps over the sides where the builder steps over the taps: the same shape, other bytes
    ggml_tensor * coeffs_side = ggml_view_3d(ctx, coeffs, n_groups, kernel_size, n_tokens,
                                             coeffs->nb[broken == DFLASH_CONV_STRIDED_COEFFS ? 2 : 1], coeffs->nb[3],
                                             (broken == DFLASH_CONV_STRIDED_COEFFS ? 0 : side) * coeffs->nb[2]);

    ggml_tensor * coeff_all = ggml_cont(ctx, coeffs_side);
    out.coeff_copy          = coeff_all;
    if (broken == DFLASH_CONV_SECOND_READER_CONT) {
        out.extra = ggml_sum(ctx, coeff_all);
    }

    const int64_t g = broken == DFLASH_CONV_REGROUPED ? group_size / 2 : group_size;
    const int64_t G = hidden_size / g;

    const int64_t paired = broken == DFLASH_CONV_PAIRED_COEFFS ? 2 : 1;
    coeff_all            = ggml_reshape_4d(ctx, coeff_all, paired, n_groups / paired, kernel_size, n_tokens);
    coeff_all            = ggml_repeat_4d(ctx, coeff_all, g, G, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(
        ctx, ggml_view_1d(ctx, base, hidden_size * kernel_size, side * base->nb[2]), g, G, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx, coeff_all, base_side);
    if (broken == DFLASH_CONV_SECOND_READER_WALL) {
        out.extra = ggml_sum(ctx, weight_all);
    }

    const int64_t n_taps = std::min(kernel_size, block_size);

    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous =
                ggml_view_3d(ctx, blocks, hidden_size, block_size - tap, n_blocks, blocks->nb[1], blocks->nb[2], 0);
            values = broken == DFLASH_CONV_PAD_AFTER ? ggml_pad_ext(ctx, previous, 0, 0, 0, (int) tap, 0, 0, 0, 0) :
                                                       ggml_pad_ext(ctx, previous, 0, 0, (int) tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx, values, hidden_size, n_tokens);

        const int64_t weight_tap = broken == DFLASH_CONV_SAME_TAP ? 0 : tap;
        ggml_tensor * weight     = ggml_reshape_2d(
            ctx,
            ggml_cont(ctx, ggml_view_4d(ctx, weight_all, g, G, 1, n_tokens, weight_all->nb[1], weight_all->nb[2],
                                            weight_all->nb[3], weight_tap * weight_all->nb[2])),
            hidden_size, n_tokens);

        ggml_tensor * term =
            broken == DFLASH_CONV_WEIGHT_FIRST ? ggml_mul(ctx, weight, values) : ggml_mul(ctx, values, weight);
        if (broken == DFLASH_CONV_SECOND_READER_TERM && tap == 0) {
            out.extra = ggml_sum(ctx, term);
        }
        out.result = out.result ? ggml_add(ctx, out.result, term) : term;
    }
    return out;
}

// PAD over a source with gaps and without, for the SYCL PAD's reads through its source's strides. The view starts one
// row into its parent where that leaves a row to skip. A transposed case hands the PAD the view's transpose.
struct dflash_pad_case {
    const char * name;
    int64_t      parent[4];
    int64_t      view[4];
    int          pad[8];
    bool         transposed;
};

static const dflash_pad_case dflash_pad_cases[] = {
    { "contiguous",               { 8, 5, 3, 2 },   { 8, 5, 3, 2 },   { 1, 2, 3, 1, 2, 1, 1, 2 }, false },
    { "gaps between rows",        { 8, 5, 3, 2 },   { 5, 5, 3, 2 },   { 0, 1, 1, 0, 0, 0, 0, 0 }, false },
    { "gaps between planes",      { 16, 8, 4, 1 },  { 16, 7, 4, 1 },  { 0, 0, 1, 0, 0, 0, 0, 0 }, false },
    { "gaps in every dimension",  { 11, 22, 5, 3 }, { 6, 11, 3, 2 },  { 1, 2, 3, 4, 1, 2, 3, 1 }, false },
    { "rows over one work group", { 600, 4, 3, 1 }, { 513, 3, 3, 1 }, { 2, 1, 1, 0, 0, 0, 0, 0 }, false },
    // one column whose stride along dimension 0 is a whole parent row
    { "one column, transposed",   { 7, 2, 1, 1 },   { 5, 1, 1, 1 },   { 1, 2, 1, 0, 0, 0, 0, 0 }, true  },
};

struct dflash_pad_graph {
    ggml_tensor * parent = nullptr;  // F32, to be filled
    ggml_tensor * view   = nullptr;  // the PAD's source
    ggml_tensor * out    = nullptr;
};

static inline dflash_pad_graph dflash_pad_build(ggml_context * ctx, const dflash_pad_case & c) {
    dflash_pad_graph g;
    g.parent            = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, c.parent);
    const size_t offset = c.view[1] < c.parent[1] ? g.parent->nb[1] : 0;
    g.view = ggml_view_4d(ctx, g.parent, c.view[0], c.view[1], c.view[2], c.view[3], g.parent->nb[1], g.parent->nb[2],
                          g.parent->nb[3], offset);
    if (c.transposed) {
        g.view = ggml_transpose(ctx, g.view);
    }
    g.out = ggml_pad_ext(ctx, g.view, c.pad[0], c.pad[1], c.pad[2], c.pad[3], c.pad[4], c.pad[5], c.pad[6], c.pad[7]);
    return g;
}
