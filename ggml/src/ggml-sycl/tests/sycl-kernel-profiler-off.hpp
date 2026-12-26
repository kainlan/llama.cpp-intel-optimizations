#pragma once

// A kernel header labels its command with ggml_sycl_profile_op (sycl-kernel-profiler.hpp), which refers to three
// symbols of the backend library. A test that compiles such a header without linking the backend includes this file,
// in exactly one translation unit, to define them with profiling off.

#include "../sycl-kernel-profiler.hpp"

#include <cstdio>
#include <cstdlib>

bool ggml_sycl_kernel_profile_enabled() {
    return false;
}

int ggml_sycl_get_device_id_from_queue(sycl::queue & /*queue*/) {
    return -1;
}

void ggml_sycl_kernel_profile_record_event(const ggml_sycl_profile_label & /*label*/,
                                           const sycl::event & /*event*/,
                                           ggml_sycl::sycl_timeline_callsite /*callsite*/,
                                           uint64_t /*host_submit_begin_us*/,
                                           uint64_t /*host_submit_end_us*/) {
    fprintf(stderr, "sycl-kernel-profiler-off.hpp: an event was recorded with profiling off\n");
    abort();
}
