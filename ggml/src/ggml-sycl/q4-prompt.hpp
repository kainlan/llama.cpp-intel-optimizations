#pragma once

#include <sycl/sycl.hpp>

// Q4_K prompt projections for up to 512 rows on the B70 (Battlemage G31): ESIMD kernels whose reduction order is
// the one oneDNN's deterministic matmul uses for these shapes at 512 rows, so they match it in bits there
// (q4-prompt.cpp; other row counts: q4-prompt-split.hpp).
//
// Every entry only submits to the in-order queue and returns the kernel's event; it checks nothing on the
// device. The caller (the backend's graph walk) has already established the G31 arch, the shapes, the AOS
// Q4_K layout of every weight, and the 64-byte alignment of every pointer, and keeps every binding alive until
// the returned event completes.
//
// Weights are Q4_K in the AOS layout (144 bytes per 256 values). Activations are F16 with `rows` rows. Outputs
// are F32 with `rows` rows unless said otherwise. `rows` is in q4_prompt_rows_floor..q4_prompt_rows_max
// (q4-prompt-split.hpp); nothing is read past the last row of an activation or written past the last row of an
// output. The scratch sizes below are those of 512 rows whatever `rows` is.

// Gate and up projection with the SwiGLU product, K 6656, N 19968. `w` is the gate weight and `wu` the up
// weight. The F16 SwiGLU result (rows x 19968) goes to `down_input`. `prefix` and `up_prefix` (F32,
// rows x 19968 each) hold the part of the reduction before a cut and are scratch: their contents on return are
// not a result.
sycl::event ggml_sycl_q4_prompt_joint(sycl::queue & q,
                                      const void *  w,
                                      const void *  wu,
                                      const void *  a,
                                      float *       prefix,
                                      float *       up_prefix,
                                      void *        down_input,
                                      int           rows);

// One projection, rows x n out of k: (k 19968, n 6656) is the FFN down projection and (k 4096, n 6656) the
// attention output projection. Any other shape is outside the contract: this library links no ggml and cannot abort the
// backend, so the host passes only these two.
sycl::event
ggml_sycl_q4_prompt_project(sycl::queue & q, const void * w, const void * a, float * out, int k, int n, int rows);

// The query and the attention gate projection together, k 6656, n 4096, with the weight hinted six K256 panels
// ahead. Same result as ggml_sycl_q4_prompt_project would give for that shape, in bits.
sycl::event ggml_sycl_q4_prompt_project_hint(sycl::queue & q, const void * w, const void * a, float * out, int rows);

// K or V: k 6656, n 256 as 8 leaves of K832 (4 column tiles each) summed by a fixed fold. `leaves` is F32
// scratch of ggml_sycl_q4_prompt_leaf_bytes. The returned event is the fold's.
constexpr size_t ggml_sycl_q4_prompt_leaf_bytes = size_t(8) * 512 * 256 * sizeof(float);

sycl::event ggml_sycl_q4_prompt_project_kv(sycl::queue & q,
                                           const void *  w,
                                           const void *  a,
                                           void *        leaves,
                                           float *       out,
                                           int           rows);

// Negative control for the device test, not a production path: the (k 19968, n 6656) projection with no cut, at
// 512 rows.
sycl::event ggml_sycl_q4_prompt_project_uncut(sycl::queue & q, const void * w, const void * a, float * out);
