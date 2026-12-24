#pragma once

#include <sycl/sycl.hpp>

// Fused post norm, residual add, pre norm and F32 -> F16 cast for the 6656-column Glimmer prompt, up to 512 rows,
// on the B70 (Battlemage G31), in one kernel (norm-prompt.cpp):
//   r        = rms_norm(x, eps_post) * w_post + res     (the backend's rms_norm_mul_add_f32_slm_cached)
//   half_out = half(rms_norm(r, eps_pre) * w_pre)       (rms_norm_mul_f32_slm_cached, then the F32 -> F16 cast)
// r stays F32 because the next layer reads it. The F32 pre-norm product is never written: its readers take
// half_out. The results are bit for bit those of the backend's own ops (norm-prompt.cpp says how).
//
// The entry only submits to the in-order queue and returns the kernel's event; it checks nothing on the device.
// The caller (the backend's graph walk) has already planned the chain (norm-prompt-plan.hpp): the shape, F32
// contiguous operands, 4-byte aligned pointers, no overlap but r identical to x or to res, and keeps every
// binding alive until the returned event completes. This library links no ggml, so the entry takes plain pointers.
sycl::event ggml_sycl_norm_prompt(sycl::queue & q,
                                  const float * x,
                                  const float * w_post,
                                  const float * res,
                                  const float * w_pre,
                                  float *       r,
                                  sycl::half *  half_out,
                                  float         eps_post,
                                  float         eps_pre,
                                  int           rows);
