#ifndef GGML_SYCL_TOP_K_ROWS_HPP
#define GGML_SYCL_TOP_K_ROWS_HPP

#include "common.hpp"
#include "top-k-rows-rule.hpp"

// The internal op "ggml_internal_top_k_rows". The predicate (top-k-rows-rule.hpp, pure ggml so a host test runs it) is
// the one statement of which nodes the kernel implements: ggml_backend_sycl_device_supports_op asks it and the executor
// asserts the same one, so supports_op cannot admit a node the executor aborts on. The kernel is in
// top-k-rows-kernel.hpp.
inline bool ggml_sycl_top_k_rows_supported(const ggml_tensor * op) {
    return ggml_sycl_top_k_rows::op_supported(op);
}

void ggml_sycl_op_top_k_rows(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst);

#endif  // GGML_SYCL_TOP_K_ROWS_HPP
