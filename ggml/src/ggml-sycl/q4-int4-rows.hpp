#pragma once

// The Q4_K int4 few-row product (GGML_SYCL_Q4_K_INT4_ROWS=1, llama.cpp-54rz): 1 to 63 rows of F32 activations (the
// route asks for 2 or more, ggml_sycl_q4_int4_rows_min) times a stored AOS Q4_K weight that has one scale and one
// minimum per 256 columns (q4-int4-plan.hpp states the arithmetic, q4-int4-tile.hpp the thread program). For
// Battlemage (G31 and G21) with XMX. Kernels: q4-int4-rows.cpp.
//
// Same contract as q4-prompt.hpp: every entry only submits to the in-order queue and returns the last kernel's event;
// it checks nothing on the device and throws nothing of its own. The caller has already established the arch, the
// shapes, the weight's AOS layout and uniform scales and the 64-byte alignment of the weight, the output and the
// scratch, and keeps every binding alive until the returned event completes.
//
// The bits of a row of the result depend on that row of activations and on the weight alone: not on how many rows share
// the call.

#include <cstdint>
#include <sycl/sycl.hpp>

// Rounds x [rows][k] (k a multiple of 256) into the scratch of ggml_sycl_q4_int4_scratch_layout(k, rows) at `scratch`.
sycl::event ggml_sycl_q4_int4_round(sycl::queue & q, const float * x, int k, int rows, void * scratch);

// out [rows][n] = w [n][k] times the rounded activations in `scratch`. n a multiple of 16.
sycl::event
ggml_sycl_q4_int4_product(sycl::queue & q, const void * w, const void * scratch, float * out, int k, int n, int rows);
