#pragma once

#include "ggml-impl.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>

// The DFlash-2 grouped convolution (build_dflash2_conv, src/models/dflash2.cpp) as the graph walk finds it: about
// ten ops that compute, for row t of a block and column ch in group ch / group_size,
//   w_k        = coeff[t][k][ch / group_size] + base[k][ch]
//   term_k     = hidden[t - k][ch] * w_k          (hidden reads as +0.0 before the block's first row)
//   result     = term_0 + term_1                  (result = term_0 with one tap)
// and one kernel does in one launch (dflash-conv.cpp).
//
// The match is by structure only (ops, shapes, view strides and offsets, who reads each middle result), never by
// tensor names. It uses ggml alone, so the host test runs it on graphs that gallocr laid out.

struct ggml_sycl_dflash_conv {
    ggml_tensor * hidden;   // F32 {cols, rows}
    ggml_tensor * dynamic;  // F32 {2 * kernel * groups, rows}, the per-row coefficients of both sides
    ggml_tensor * base;     // F32 {cols, kernel, 2}, the weight
    ggml_tensor * result;   // the chain's last node: the ADD (two taps) or the MUL (one tap)
    ggml_tensor * term[2];  // the per-tap products; term[1] is null with one tap
    int64_t       cols;
    int64_t       rows;
    int64_t       block_size;
    int64_t       group_size;
    int64_t       groups;
    int64_t       kernel;
    int64_t       coeff_offset;  // elements of dynamic where this side starts in a row
    int64_t       base_offset;   // elements of base where this side starts
    int           n_taps;
    int           first;         // graph index of the chain's first computed node (the CONT of the coefficients)
    int           last;          // graph index of result
};

namespace ggml_sycl_dflash_conv_detail {

// the nodes a match may span: the two-tap chain is 22 of them, views included
static constexpr int window    = 32;
static constexpr int max_nodes = 32;

struct chain {
    const ggml_tensor * node[max_nodes];
    int                 reads[max_nodes];  // how often the chain itself reads the node
    int                 count;

    void add(const ggml_tensor * t, int n_reads) {
        if (count < max_nodes) {
            node[count]    = t;
            reads[count++] = n_reads;
        }
    }

    // -1 for a node that is not of the chain
    int reads_of(const ggml_tensor * t) const {
        for (int i = 0; i < count; ++i) {
            if (node[i] == t) {
                return reads[i];
            }
        }
        return -1;
    }
};

static inline bool shape(const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    return t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == ne3;
}

static inline bool f32(const ggml_tensor * t, ggml_op op) {
    return t && t->type == GGML_TYPE_F32 && t->op == op;
}

// the tensor that owns a view's bytes and the view's byte offset in it
static inline const ggml_tensor * root(const ggml_tensor * t) {
    return t->view_src ? t->view_src : t;
}

static inline size_t offset(const ggml_tensor * t) {
    return t->view_src ? t->view_offs : 0;
}

// A reshape of src: the same bytes read contiguously with other dimensions.
static inline bool reshape_of(const ggml_tensor * t, const ggml_tensor * src) {
    return f32(t, GGML_OP_RESHAPE) && t->src[0] == src && root(t) == root(src) && offset(t) == offset(src) &&
           ggml_is_contiguous(src) && ggml_is_contiguous(t);
}

struct expect {
    const ggml_tensor * t;
    int                 reads;
};

}  // namespace ggml_sycl_dflash_conv_detail

// Matches the chain that ends at graph node `last` and starts at node `first`, the CONT of the coefficient view.
// On success every node in [first, last] belongs to the chain, so the walk may run one kernel at `first` in their
// place: nothing else runs between them, and no node reads a middle result, in this graph or (by the use counts a
// scheduler's split shares with the whole graph) after it.
static inline bool ggml_sycl_dflash_conv_match_at(ggml_cgraph *           graph,
                                                  int                     first,
                                                  int                     last,
                                                  ggml_sycl_dflash_conv & out) {
    using namespace ggml_sycl_dflash_conv_detail;

    ggml_tensor * result = ggml_graph_node(graph, last);
    ggml_tensor * term[2]{};
    int           n_taps = 0;
    if (f32(result, GGML_OP_ADD)) {
        term[0] = result->src[0];
        term[1] = result->src[1];
        n_taps  = 2;
    } else {
        term[0] = result;
        n_taps  = 1;
    }
    for (int k = 0; k < n_taps; ++k) {
        if (!f32(term[k], GGML_OP_MUL) || !f32(term[k]->src[0], GGML_OP_RESHAPE) ||
            !f32(term[k]->src[1], GGML_OP_RESHAPE)) {
            return false;
        }
    }

    // the weight of tap 0 leads to the coefficient chain
    ggml_tensor * cont0 = term[0]->src[1]->src[0];
    if (!f32(cont0, GGML_OP_CONT) || !f32(cont0->src[0], GGML_OP_VIEW)) {
        return false;
    }
    ggml_tensor * weight_all = cont0->src[0]->src[0];
    if (!f32(weight_all, GGML_OP_ADD) || weight_all->view_src || !ggml_is_contiguous(weight_all)) {
        return false;
    }
    const int64_t group_size = weight_all->ne[0];
    const int64_t groups     = weight_all->ne[1];
    const int64_t kernel     = weight_all->ne[2];
    const int64_t rows       = weight_all->ne[3];
    const int64_t cols       = group_size * groups;
    if (n_taps > kernel) {
        return false;
    }

    ggml_tensor * coeff_all = weight_all->src[0];
    ggml_tensor * base_side = weight_all->src[1];
    if (!f32(coeff_all, GGML_OP_REPEAT) || !shape(coeff_all, group_size, groups, kernel, rows) ||
        !f32(base_side, GGML_OP_RESHAPE) || !shape(base_side, group_size, groups, kernel, 1)) {
        return false;
    }
    ggml_tensor * ones = coeff_all->src[0];
    if (!ones || !shape(ones, 1, groups, kernel, rows) || !ones->src[0]) {
        return false;
    }
    ggml_tensor * coeff_cont = ones->src[0];
    if (!reshape_of(ones, coeff_cont) || !f32(coeff_cont, GGML_OP_CONT) ||
        !shape(coeff_cont, groups, kernel, rows, 1) || !f32(coeff_cont->src[0], GGML_OP_VIEW)) {
        return false;
    }
    ggml_tensor * coeff_view = coeff_cont->src[0];
    ggml_tensor * coeffs     = coeff_view->src[0];
    if (!shape(coeff_view, groups, kernel, rows, 1) || !f32(coeffs, GGML_OP_RESHAPE) || !coeffs->src[0] ||
        coeffs->ne[0] != groups || coeffs->ne[1] != kernel || coeffs->ne[2] != 2 || coeffs->ne[3] != rows) {
        return false;
    }
    ggml_tensor * dynamic = coeffs->src[0];
    if (dynamic->type != GGML_TYPE_F32 || !reshape_of(coeffs, dynamic) ||
        !shape(dynamic, 2 * kernel * groups, rows, 1, 1) || root(coeff_view) != root(coeffs) ||
        coeff_view->nb[1] != coeffs->nb[1] || coeff_view->nb[2] != coeffs->nb[3] ||
        offset(coeff_view) < offset(coeffs)) {
        return false;
    }
    const size_t coeff_bytes = offset(coeff_view) - offset(coeffs);
    if (coeff_bytes != 0 && coeff_bytes != coeffs->nb[2]) {
        return false;
    }

    ggml_tensor * base_view = base_side->src[0];
    if (!f32(base_view, GGML_OP_VIEW) || !reshape_of(base_side, base_view) ||
        !shape(base_view, cols * kernel, 1, 1, 1)) {
        return false;
    }
    ggml_tensor * base = base_view->src[0];
    if (!base || base->type != GGML_TYPE_F32 || !shape(base, cols, kernel, 2, 1) || !ggml_is_contiguous(base) ||
        root(base_view) != root(base) || offset(base_view) < offset(base)) {
        return false;
    }
    const size_t base_bytes = offset(base_view) - offset(base);
    if (base_bytes != 0 && base_bytes != base->nb[2]) {
        return false;
    }

    // tap k: cont of the k-th slice of weight_all, times the hidden rows k back
    ggml_tensor * values[2]{};
    ggml_tensor * weight_view[2]{};
    ggml_tensor * weight_cont[2]{};
    for (int k = 0; k < n_taps; ++k) {
        ggml_tensor * weight = term[k]->src[1];
        values[k]            = term[k]->src[0];
        weight_cont[k]       = weight->src[0];
        if (!shape(weight, cols, rows, 1, 1) || !f32(weight_cont[k], GGML_OP_CONT) ||
            !reshape_of(weight, weight_cont[k]) || !shape(weight_cont[k], group_size, groups, 1, rows) ||
            !f32(weight_cont[k]->src[0], GGML_OP_VIEW) || !shape(term[k], cols, rows, 1, 1)) {
            return false;
        }
        weight_view[k] = weight_cont[k]->src[0];
        if (weight_view[k]->src[0] != weight_all || !shape(weight_view[k], group_size, groups, 1, rows) ||
            weight_view[k]->view_src != weight_all || weight_view[k]->view_offs != size_t(k) * weight_all->nb[2] ||
            weight_view[k]->nb[1] != weight_all->nb[1] || weight_view[k]->nb[2] != weight_all->nb[2] ||
            weight_view[k]->nb[3] != weight_all->nb[3]) {
            return false;
        }
        if (!shape(values[k], cols, rows, 1, 1)) {
            return false;
        }
    }

    // tap 0 reads the hidden rows themselves, through blocks of block_size rows
    ggml_tensor * blocks = values[0]->src[0];
    if (!blocks || !reshape_of(values[0], blocks) || !f32(blocks, GGML_OP_RESHAPE) || !blocks->src[0]) {
        return false;
    }
    const int64_t block_size = blocks->ne[1];
    ggml_tensor * hidden     = blocks->src[0];
    if (!shape(blocks, cols, block_size, blocks->ne[2], 1) || block_size * blocks->ne[2] != rows ||
        hidden->type != GGML_TYPE_F32 || !reshape_of(blocks, hidden) || !shape(hidden, cols, rows, 1, 1)) {
        return false;
    }

    // tap 1 reads them one row back, with a row of zeros at the start of each block
    ggml_tensor * pad  = nullptr;
    ggml_tensor * prev = nullptr;
    if (n_taps == 2) {
        pad = values[1]->src[0];
        if (!pad || !reshape_of(values[1], pad) || !f32(pad, GGML_OP_PAD) ||
            !shape(pad, cols, block_size, blocks->ne[2], 1)) {
            return false;
        }
        for (int p = 0; p < 9; ++p) {
            // lp0 rp0 lp1 rp1 lp2 rp2 lp3 rp3 circular: one row before dimension 1
            if (ggml_get_op_params_i32(pad, p) != (p == 2 ? 1 : 0)) {
                return false;
            }
        }
        prev = pad->src[0];
        if (!f32(prev, GGML_OP_VIEW) || block_size < 2 || prev->src[0] != blocks ||
            !shape(prev, cols, block_size - 1, blocks->ne[2], 1) || root(prev) != root(blocks) ||
            offset(prev) != offset(blocks) || prev->nb[1] != blocks->nb[1] || prev->nb[2] != blocks->nb[2]) {
            return false;
        }
    }

    // Who reads what: a middle result with a second reader must be written, so the chain does not match.
    chain        c{};
    const expect middle[] = {
        { coeffs,                              1      },
        { coeff_view,                          1      },
        { coeff_cont,                          1      },
        { ones,                                1      },
        { coeff_all,                           1      },
        { base_view,                           1      },
        { base_side,                           1      },
        { weight_all,                          n_taps },
        { blocks,                              n_taps },
        { weight_view[0],                      1      },
        { weight_cont[0],                      1      },
        { term[0]->src[1],                     1      },
        { values[0],                           1      },
        { weight_view[1],                      1      },
        { weight_cont[1],                      1      },
        { term[1] ? term[1]->src[1] : nullptr, 1      },
        { values[1],                           1      },
        { prev,                                1      },
        { pad,                                 1      },
        { term[1],                             1      },
    };
    for (const expect & e : middle) {
        if (!e.t) {
            continue;
        }
        if ((e.t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        c.add(e.t, e.reads);
    }
    if (n_taps == 2) {
        if ((term[0]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        c.add(term[0], 1);
    }
    c.add(result, 0);

    // The chain is what runs from `first` to `last`, with no other node between. The structure above proves the reads
    // inside the chain. The use count is the whole graph's, so a higher one is a reader outside the chain, in this
    // graph or in a later split of it. A node of the chain ahead of `first` is a view of an input, or a PAD that has
    // already run, so another reader of one does no harm.
    if (ggml_graph_node(graph, first) != coeff_cont) {
        return false;
    }
    for (int i = first; i <= last; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        const int           want = c.reads_of(node);
        if (want < 0 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (node != result && ggml_node_get_use_count(graph, i) != want)) {
            return false;
        }
    }

    out.hidden       = hidden;
    out.dynamic      = dynamic;
    out.base         = base;
    out.result       = result;
    out.term[0]      = term[0];
    out.term[1]      = term[1];
    out.cols         = cols;
    out.rows         = rows;
    out.block_size   = block_size;
    out.group_size   = group_size;
    out.groups       = groups;
    out.kernel       = kernel;
    out.coeff_offset = int64_t(coeff_bytes / sizeof(float));
    out.base_offset  = int64_t(base_bytes / sizeof(float));
    out.n_taps       = n_taps;
    out.first        = first;
    out.last         = last;
    return true;
}

// Whether a chain starts at graph node `index`, and which.
static inline bool ggml_sycl_dflash_conv_match(ggml_cgraph * graph, int index, ggml_sycl_dflash_conv & out) {
    using namespace ggml_sycl_dflash_conv_detail;

    const ggml_tensor * node = ggml_graph_node(graph, index);
    if (!f32(node, GGML_OP_CONT) || !f32(node->src[0], GGML_OP_VIEW) || !f32(node->src[0]->src[0], GGML_OP_RESHAPE)) {
        return false;
    }
    const int end = ggml_graph_n_nodes(graph) < index + window ? ggml_graph_n_nodes(graph) : index + window;
    for (int last = index + 1; last < end; ++last) {
        const ggml_tensor * t = ggml_graph_node(graph, last);
        if ((t->op == GGML_OP_ADD || t->op == GGML_OP_MUL) && ggml_sycl_dflash_conv_match_at(graph, index, last, out)) {
            return true;
        }
    }
    return false;
}

// The final ADD feeds an RMS_NORM. The walk runs that pair as one kernel (ADD + RMS_NORM, fusion bit 5), and the
// norm's arithmetic and its MUL and ADD follow from that. So the conv kernel then writes the two terms and leaves
// the ADD to the walk, which runs exactly what it ran before.
static inline bool ggml_sycl_dflash_conv_leaves_add(ggml_cgraph * graph, const ggml_sycl_dflash_conv & c) {
    if (c.n_taps != 2 || c.last + 1 >= ggml_graph_n_nodes(graph)) {
        return false;
    }
    const ggml_tensor * next = ggml_graph_node(graph, c.last + 1);
    return next->op == GGML_OP_RMS_NORM && next->src[0] == c.result && (next->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
}

// With one row and one tap, the walk fuses the final MUL with an ADD of a row vector that reads it (fusion bit 6),
// into one fused multiply-add. Taking the MUL away would round that pair twice, so the site declines.
static inline bool ggml_sycl_dflash_conv_feeds_mul_add(ggml_cgraph * graph, const ggml_sycl_dflash_conv & c) {
    if (c.n_taps != 1 || c.rows != 1 || c.last + 1 >= ggml_graph_n_nodes(graph)) {
        return false;
    }
    const ggml_tensor * next = ggml_graph_node(graph, c.last + 1);
    return next->op == GGML_OP_ADD && (next->src[0] == c.result || next->src[1] == c.result);
}

// The first input the outputs overlap, or null. The kernel reads hidden rows t and t - 1 and the coefficients of
// row t while other work-items write other rows, so no output may share a byte with an input, in place included.
// The inputs are read at `first`, earlier in the graph than the ops the kernel stands for read them, and gallocr may
// place a result over an input it saw die before that result was allocated.
static inline const ggml_tensor * ggml_sycl_dflash_conv_overlap(const ggml_sycl_dflash_conv & c, bool leaves_add) {
    const ggml_tensor * outputs[2] = { leaves_add ? c.term[0] : c.result, leaves_add ? c.term[1] : nullptr };
    const ggml_tensor * inputs[3]  = { c.hidden, c.dynamic, c.base };
    for (const ggml_tensor * o : outputs) {
        for (const ggml_tensor * in : inputs) {
            if (!o) {
                continue;
            }
            const auto a = reinterpret_cast<uintptr_t>(o->data);
            const auto b = reinterpret_cast<uintptr_t>(in->data);
            if (a < b + ggml_nbytes(in) && b < a + ggml_nbytes(o)) {
                return in;
            }
        }
    }
    return nullptr;
}

// Why the site leaves a matched chain to the ops.
enum ggml_sycl_dflash_conv_reason {
    GGML_SYCL_DFLASH_CONV_ADMIT,
    GGML_SYCL_DFLASH_CONV_OVERLAP,  // an output lies over an input, `over`
    GGML_SYCL_DFLASH_CONV_MUL_ADD,  // ggml_sycl_dflash_conv_feeds_mul_add()
};

static inline ggml_sycl_dflash_conv_reason ggml_sycl_dflash_conv_decide(ggml_cgraph *                 graph,
                                                                        const ggml_sycl_dflash_conv & c,
                                                                        bool                          leaves_add,
                                                                        const ggml_tensor **          over) {
    *over = ggml_sycl_dflash_conv_overlap(c, leaves_add);
    if (*over) {
        return GGML_SYCL_DFLASH_CONV_OVERLAP;
    }
    return ggml_sycl_dflash_conv_feeds_mul_add(graph, c) ? GGML_SYCL_DFLASH_CONV_MUL_ADD : GGML_SYCL_DFLASH_CONV_ADMIT;
}

// With one row in each block both declines above are expected: gallocr computes the one-tap product in place over the
// hidden rows, and a one-row product is one the walk fuses with the ADD after it. No draft call has such a block, so
// these are counted and do not warn.
static inline bool ggml_sycl_dflash_conv_decline_expected(const ggml_sycl_dflash_conv & c) {
    return c.block_size < 2;
}
