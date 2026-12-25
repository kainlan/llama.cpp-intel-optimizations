#ifndef GGML_SYCL_TOP_K_ROWS_KERNEL_HPP
#define GGML_SYCL_TOP_K_ROWS_KERNEL_HPP

// The kernel of the internal op "ggml_internal_top_k_rows": the cells a decode step's kept picks select, as a list per
// query row for the row-list flash attention.
//
// Header-only and free of every backend header on purpose: the launcher takes a plain sycl::queue and raw pointers, so
// tests/test-sycl-top-k-rows compiles the SAME kernel. top-k-rows.cpp is the only production caller. The kernel is
// one parallel_for over the per-item rule in top-k-rows-rule.hpp. Nothing is allocated and nothing blocks the host:
// the launcher submits one kernel on the caller's in-order queue, so it is recordable into a SYCL graph.

#include "sycl-kernel-profiler.hpp"
#include "top-k-rows-rule.hpp"

#include <sycl/sycl.hpp>

namespace ggml_sycl_top_k_rows {

// The kernel's event, or a default (complete) event when there is nothing to write and nothing is submitted.
inline sycl::event top_k_rows_launch(sycl::queue & q, const top_k_rows_args & a) {
    const int64_t n_rows  = a.ne1 * a.ne2 * a.ne3;
    const int64_t per_row = top_k_rows_items_per_row(a);
    if (n_rows <= 0 || per_row <= 0) {
        return sycl::event{};
    }
    return ggml_sycl_profile_op(q, "sycl.top_k_rows", [&] {
        return q.parallel_for(sycl::range<1>(n_rows * per_row), [=](sycl::id<1> id) {
            const int64_t i = id[0];
            top_k_rows_item(a, i / per_row, i % per_row);
        });
    });
}

}  // namespace ggml_sycl_top_k_rows

#endif  // GGML_SYCL_TOP_K_ROWS_KERNEL_HPP
