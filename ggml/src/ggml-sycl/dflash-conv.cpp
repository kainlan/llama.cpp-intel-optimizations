// The DFlash-2 grouped convolution in one launch (dflash-conv.hpp).
//
// Bit identity with the ops it replaces: every value takes the same IEEE operations in the same order. The ops round
// after each one (the ADD of the tap weights, each tap's MUL, the final ADD), so no multiply and add may be contracted
// into a fused multiply-add here. The file is compiled with -fp-model=precise -ffp-contract=off (CMakeLists.txt), and
// each operation is a statement of its own. The zeros before a block are multiplied like any other value, as PAD's
// zeros are, so their signs come out the same.

#include "dflash-conv.hpp"

#include "ggml-impl.h"
#include "sycl-kernel-profiler.hpp"

#include <atomic>
#include <cstdio>

namespace {

struct dflash_conv_args {
    const float * hidden;  // [rows][cols]
    const float * coeffs;  // row t's tap k, group g: coeffs[t * coeff_stride + k * groups + g]
    const float * base;    // tap k, column ch: base[k * cols + ch]
    float *       out0;    // the result, or the first product
    float *       out1;    // the second product when the ADD is left to the walk, else null
    size_t        coeff_stride;
    size_t        cols;
    // 32-bit, for the division and the remainder below: the card has no 64-bit divide and runs one as a long loop
    uint32_t      block_size;
    uint32_t      group_size;
    size_t        groups;
    int           taps;

    void operator()(sycl::item<2> it) const {
#pragma clang fp contract(off)
        const uint32_t t      = uint32_t(it.get_id(0));
        const uint32_t ch     = uint32_t(it.get_id(1));
        const float *  row    = coeffs + t * coeff_stride;
        const uint32_t g      = ch / group_size;
        const float    w0     = row[g] + base[ch];
        const float    term0  = w0 * hidden[t * cols + ch];
        float          term1  = 0.f;
        float          result = term0;
        if (taps == 2) {
            const float w1 = row[groups + g] + base[cols + ch];
            const float v1 = t % block_size != 0 ? hidden[(t - 1) * cols + ch] : 0.f;
            term1          = w1 * v1;
            result         = term0 + term1;
        }
        if (out1) {
            out0[t * cols + ch] = term0;
            out1[t * cols + ch] = term1;
        } else {
            out0[t * cols + ch] = result;
        }
    }
};

enum dflash_conv_decline {
    DFLASH_CONV_FUSED_ALREADY,
    DFLASH_CONV_MUL_ADD,
    DFLASH_CONV_OVERLAP,
    DFLASH_CONV_UNBOUND,
    DFLASH_CONV_DECLINES,
};

std::atomic<uint64_t> g_fused{ 0 };
std::atomic<uint64_t> g_declined{ 0 };

// Every decline is counted. The first unexpected one of each reason prints at WARN; GGML_SYCL_GRAPH_DIAG=1 prints every
// decline, the expected ones too.
int decline(dflash_conv_decline why, const char * detail, const char * node, bool expected, bool diag) {
    static const char * const    names[DFLASH_CONV_DECLINES] = { "fused-already", "mul-add", "overlap", "unbound" };
    static std::atomic<unsigned> counts[DFLASH_CONV_DECLINES];
    static std::atomic<bool>     warned[DFLASH_CONV_DECLINES];
    const unsigned               n = counts[why].fetch_add(1, std::memory_order_relaxed) + 1;
    g_declined.fetch_add(1, std::memory_order_relaxed);
    if (!expected && !warned[why].exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("dflash grouped convolution declined (%s): %s (first at %s)\n", names[why], detail, node);
    }
    if (diag) {
        fprintf(stderr, "[SYCL-GRAPH] dflash conv declined (%s) at %s: %s n=%u\n", names[why], node, detail, n);
    }
    return -1;
}

}  // namespace

int ggml_sycl_dflash_conv_dispatch(sycl::queue &                                   q,
                                   ggml_cgraph *                                   graph,
                                   int                                             index,
                                   const std::unordered_set<const ggml_tensor *> & fused,
                                   const ggml_sycl_dflash_conv_hooks &             hooks,
                                   bool                                            diag,
                                   sycl::event &                                   done) {
    ggml_sycl_dflash_conv c{};
    if (!ggml_sycl_dflash_conv_match(graph, index, c)) {
        return 0;
    }
    const char * const name = c.result->name;
    for (int i = index; i <= c.last; ++i) {
        if (fused.count(ggml_graph_node(graph, i))) {
            return decline(DFLASH_CONV_FUSED_ALREADY, "a node of the chain is already fused", name, false, diag);
        }
    }
    const bool          leaves_add = ggml_sycl_dflash_conv_leaves_add(graph, c);
    const ggml_tensor * over       = nullptr;
    const auto          reason     = ggml_sycl_dflash_conv_decide(graph, c, leaves_add, &over);
    const bool          expected   = ggml_sycl_dflash_conv_decline_expected(c);
    if (reason == GGML_SYCL_DFLASH_CONV_OVERLAP) {
        char detail[3 * GGML_MAX_NAME];
        snprintf(detail, sizeof(detail), "an output lies over the input %s (%s)",
                 over == c.hidden  ? "hidden" :
                 over == c.dynamic ? "coefficients" :
                                     "base",
                 over->name);
        return decline(DFLASH_CONV_OVERLAP, detail, name, expected, diag);
    }
    if (reason == GGML_SYCL_DFLASH_CONV_MUL_ADD) {
        return decline(DFLASH_CONV_MUL_ADD, "the MUL of one row is fused with the ADD that reads it", name, expected,
                       diag);
    }

    const char * unbound = nullptr;
    // a view (a reshape of another op's result) is bound through the tensor that owns the bytes
    const auto   read    = [&](const ggml_tensor * t, const char * what) -> const float * {
        const ggml_tensor * owner = t->view_src ? t->view_src : t;
        const float *       p     = hooks.compute(hooks.self, owner);
        if (!p) {
            unbound = what;
            return nullptr;
        }
        return p + (t->view_src ? t->view_offs / sizeof(float) : 0);
    };
    const auto write = [&](const ggml_tensor * t, const char * what) -> float * {
        float * p = hooks.compute(hooks.self, t);
        if (!p) {
            unbound = what;
        }
        return p;
    };

    dflash_conv_args a{};
    a.hidden              = read(c.hidden, "hidden");
    const float * dynamic = unbound ? nullptr : read(c.dynamic, "coefficients");
    const float * base    = unbound ? nullptr : static_cast<const float *>(hooks.weight_aos(hooks.self, c.base));
    if (!unbound && !base) {
        unbound = "base";
    }
    if (!unbound) {
        a.out0 = write(leaves_add ? c.term[0] : c.result, leaves_add ? "first product" : "result");
    }
    if (!unbound && leaves_add) {
        a.out1 = write(c.term[1], "second product");
    }
    if (unbound) {
        char detail[256];
        snprintf(detail, sizeof(detail), "%s: %s", unbound, hooks.why(hooks.self));
        return decline(DFLASH_CONV_UNBOUND, detail, name, false, diag);
    }
    a.coeffs       = dynamic + c.coeff_offset;
    a.base         = base + c.base_offset;
    a.coeff_stride = size_t(2 * c.kernel * c.groups);
    a.cols         = size_t(c.cols);
    a.block_size   = uint32_t(c.block_size);
    a.group_size   = uint32_t(c.group_size);
    a.groups       = size_t(c.groups);
    a.taps         = c.n_taps;

    hooks.before_submit();
    const sycl::range<2> items(size_t(c.rows), size_t(c.cols));
    done = ggml_sycl_profile_op(q, "sycl.dflash.group_conv", [&] { return q.parallel_for(items, a); });

    const uint64_t n = g_fused.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1) {
        GGML_LOG_WARN("dflash grouped convolution in one launch: path active (first at %s)\n", name);
    }
    return c.last - index + (leaves_add ? 0 : 1);
}

void ggml_sycl_dflash_conv_report(int fused, int declined) {
    if (fused != 0 || declined != 0) {
        fprintf(stderr, "[SYCL-GRAPH] dflash conv: graph fused=%d declined=%d\n", fused, declined);
    }
}

void ggml_sycl_dflash_conv_totals(uint64_t * fused, uint64_t * declined) {
    *fused    = g_fused.load(std::memory_order_relaxed);
    *declined = g_declined.load(std::memory_order_relaxed);
}
