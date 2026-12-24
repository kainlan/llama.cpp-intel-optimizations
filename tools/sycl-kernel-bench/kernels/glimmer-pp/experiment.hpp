#pragma once

#include <sycl/sycl.hpp>

// Host ABI for the isolated graph experiment only. The caller retains
// all bindings through the last submission on the same in-order queue.
extern "C" void glimmer_joint_swiglu(void *, const void *, const void *, const void *, float *, float *, void *);
// Same submission as glimmer_joint_swiglu, but returns the joint kernel's own event (profiling timestamps).
sycl::event     glimmer_joint(void *, const void *, const void *, const void *, float *, float *, void *);
sycl::event     glimmer_project(sycl::queue &, const void *, const void *, float *, int, int);
sycl::event     glimmer_project_kv(sycl::queue &, const void *, const void *, void *, float *);

// Capture builds with trace.patch only. The label and name describe the work submitted after this call.
extern "C" void glimmer_mark(void * queue, const char * label, const char * name);

// Hint the packed weights `ahead` K256 panels early (2, 4 or 6). Same operands, launch count and logical counters
// as the control (glimmer_project, or glimmer_joint with `joint`); the library also counts it as hinted (QHINT).
// The overlay uses ahead 6 for the q shape (k 6656, n 4096) under GLIMMER_QHINT. A library built without
// GLIMMER_HINTS exports a stub that throws: ask glimmer_hints_built() first.
extern "C" int glimmer_hints_built();

sycl::event glimmer_project_hint(sycl::queue &,
                                 int          ahead,
                                 bool         joint,
                                 const void * wu,
                                 const void * w,
                                 const void * a,
                                 float *      up_prefix,
                                 float *      out,
                                 void *       down_input,
                                 int          k,
                                 int          n);

// Fused 512 x 6656 post norm, residual add, pre norm and F32 -> F16 cast (norm.hpp). Writes r (F32) and
// half_out (64-byte aligned, 512 * 6656 halves). The caller owns every binding until the event completes.
sycl::event glimmer_norm(sycl::queue &,
                         const float * x,
                         const float * w_post,
                         const float * res,
                         const float * w_pre,
                         float *       r,
                         void *        half_out,
                         float         eps_post,
                         float         eps_pre);

// Offline trials. The FFN down projection (K 19968, N 6656) as two launches: the prefix reduces panels
// 0..mark-1 of each tile in `tiles` and leaves its FP32 accumulator in `out`, and the rest launch finishes the
// tiles in `table`, continuing the ones flagged `1 << 16 | tile` from that accumulator. `ahead` 0 is the control
// feed (2, 4 and 6 need GLIMMER_HINTS). `restart` runs the negative control: a continuation from zero, added after.
sycl::event glimmer_down_prefix(sycl::queue &,
                                int          ahead,
                                const void * w,
                                const void * a,
                                float *      out,
                                const int *  tiles,
                                int          groups,
                                int          mark);
sycl::event glimmer_down_rest(sycl::queue &,
                              int          ahead,
                              bool         restart,
                              const void * w,
                              const void * a,
                              float *      out,
                              const int *  table,
                              int          groups,
                              int          mark);

// Offline trials built with GLIMMER_HINTS: glimmer_project_kv with the weights hinted `ahead` panels early.
sycl::event glimmer_project_kv_hint(sycl::queue &,
                                    int          ahead,
                                    const void * w,
                                    const void * a,
                                    void *       scratch,
                                    float *      out);
