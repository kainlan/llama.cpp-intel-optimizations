#ifndef GGML_SYCL_TOP_K_ROWS_KERNEL_HPP
#define GGML_SYCL_TOP_K_ROWS_KERNEL_HPP

// The kernel of the internal op "ggml_internal_top_k_rows": the cells a decode step's kept picks select, as a list per
// query row for the row-list flash attention.
//
// Header-only and free of every backend header on purpose: the launcher takes a plain sycl::queue and raw pointers, so
// tests/test-sycl-top-k-rows compiles the SAME kernel. top-k-rows.cpp is the only production caller. The kernel is
// one parallel_for over the per-entry rule in top-k-rows-rule.hpp. Nothing is allocated and nothing blocks the host:
// the launcher submits one kernel on the caller's in-order queue, so it is recordable into a SYCL graph.

#include "sycl-kernel-profiler.hpp"
#include "top-k-rows-rule.hpp"

#include <sycl/sycl.hpp>

namespace ggml_sycl_top_k_rows {

constexpr int TOP_K_ROWS_SG = 32;

// The kernel's event, or a default (complete) event when there is nothing to write and nothing is submitted.
//
// One work item an entry, one sub-group a work-group. A row's first groups write the blocks of its picks,
// ceil(n_blk / 32) groups a pick, and the rest write its tail. The lanes of a group share the pick, so they read the
// pick list 32 picks at a time and add up its rank. A decode step waits for this kernel twice an attention layer: with one
// work item a pick, which copied its 64 cells one after the other, it took 58 us on the B70, more than the row-list
// attention saves (llama.cpp-i7kf).
inline sycl::event top_k_rows_launch(sycl::queue & q, const top_k_rows_args & a) {
    const int64_t n_rows = a.ne1 * a.ne2 * a.ne3;
    if (n_rows <= 0 || a.n_res <= 0) {
        return sycl::event{};
    }
    const int64_t blk_groups  = (a.n_blk + TOP_K_ROWS_SG - 1) / TOP_K_ROWS_SG;
    const int64_t pick_groups = a.n_top * blk_groups;
    const int64_t n_tail      = top_k_rows_tail(a);
    const int64_t row_groups  = pick_groups + (n_tail + TOP_K_ROWS_SG - 1) / TOP_K_ROWS_SG;

    return ggml_sycl_profile_op(q, "sycl.top_k_rows", [&] {
        return q.parallel_for(sycl::nd_range<1>(n_rows * row_groups * TOP_K_ROWS_SG, TOP_K_ROWS_SG),
                              [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(TOP_K_ROWS_SG)]] {
                                  const int64_t        g    = item.get_group(0);
                                  const int64_t        lane = item.get_local_id(0);
                                  const int64_t        rg   = g % row_groups;
                                  const top_k_rows_row r    = top_k_rows_row_at(a, g / row_groups);

                                  if (rg >= pick_groups) {
                                      const int64_t t = (rg - pick_groups) * TOP_K_ROWS_SG + lane;
                                      if (t < n_tail) {
                                          top_k_rows_put_tail(a, r, t);
                                      }
                                      return;
                                  }

                                  const int64_t w    = rg / blk_groups;
                                  const int32_t p    = top_k_rows_pick(a, r, w);
                                  int32_t       mine = 0;
                                  for (int64_t j = lane; j < a.n_top; j += TOP_K_ROWS_SG) {
                                      mine += top_k_rows_before(top_k_rows_pick(a, r, j), j, p, w);
                                  }
                                  const int32_t rank =
                                      sycl::reduce_over_group(item.get_group(), mine, sycl::plus<int32_t>());

                                  const int64_t k = (rg % blk_groups) * TOP_K_ROWS_SG + lane;
                                  if (k < a.n_blk) {
                                      top_k_rows_put_cell(a, r, p, rank, k);
                                  }
                              });
    });
}

}  // namespace ggml_sycl_top_k_rows

#endif  // GGML_SYCL_TOP_K_ROWS_KERNEL_HPP
