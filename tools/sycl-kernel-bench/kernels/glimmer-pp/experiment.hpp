#pragma once

#include <sycl/sycl.hpp>

// Host ABI for the isolated graph experiment only. The caller retains
// all bindings through the last submission on the same in-order queue.
extern "C" void glimmer_joint_swiglu(void *, const void *, const void *, const void *, float *, float *, void *);
sycl::event     glimmer_project(sycl::queue &, const void *, const void *, float *, int, int);
sycl::event     glimmer_project_kv(sycl::queue &, const void *, const void *, void *, float *);

// Capture builds with trace.patch only. The label and name describe the work submitted after this call.
extern "C" void glimmer_mark(void * queue, const char * label, const char * name);
