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

// Offline trials built with GLIMMER_HINTS. Hint the packed weights `ahead` K256 panels early (2, 4 or 6).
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
