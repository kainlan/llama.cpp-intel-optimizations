//
// The exception an op throws while a command graph records, when a source it reads has no form a recorded kernel may
// bake: host memory with no staged device copy. Three ops throw it.
//   bin-broadcast, and top-k mask through ggml_sycl_graph_input_recordable_ptr, throw before they submit their own
//   kernel, so no kernel of theirs is in the graph. Either may have done work for its sources first: resolving them
//   can stage the source it throws for or another of its sources (ggml_sycl_get_data_ptr_slow), a copy on the
//   device's default queue outside tensor-parallel mode; bin-broadcast may also submit a barrier on its stream that
//   orders a source's ready event (ggml_sycl_chain_ready_event_if_needed).
//   The scale epilogue of a scaled MUL_MAT or MUL_MAT_ID (ggml_sycl_mul_mat_scale_epilogue) throws when it would stage
//   scale_a or the ids through host memory, or scale a host dst with a host task. It runs after its node's matmul, so
//   that node's matmul kernels may already be in the recording, and so may the ready-event barriers the epilogue
//   submitted for dst and the scale before it threw.
// Whatever of that went to a stream being recorded is a node of the recording, which the recorder that catches the
// error does not run. What runs instead is up to that recorder:
//   whole graph, first recording: the graph runs directly, and the context records no more graphs;
//   whole graph, re-recording:    the graph runs directly and the active graph is dropped, so the next decode call
//                                 records again through the first-recording arm;
//   MoE segments:                 each segment runs as soon as it is recorded, so the ones before the failing segment
//                                 have run; the split then runs again, through block graphlets, or directly with the
//                                 graph shape whose segments failed remembered for the context;
//   keyed segment slot:           that segment runs directly;
//   MoE block graphlets:          the gaps between recorded spans run directly while it records, so the ones before
//                                 the failing span have run, and run again with the split; block graphlets stay off
//                                 for the context, and the caller runs the split without them: directly, or through
//                                 the MoE segment recorders when it tried block graphlets ahead of those;
//   MoE descriptor graph:         that MoE node runs directly;
//   dense block range:            once a range has run there is no direct path, so the error fails the graph, and
//                                 range graphs stay off for the context.
//
// A type of its own, so the whole-graph recorders can catch it without catching std::exception: that would also take
// ggml_sycl_fallback_error, which must reach graph_compute's handler, and errors that are not about recording at all.
// SYCL-free, so a host-only test could throw and catch it (none does yet; the fallback source gate keeps it SYCL-free).
// common.hpp includes it.
//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//

#pragma once

#include <stdexcept>
#include <string>

// The message names the op and the source, for the log line of the handler that catches it.
class ggml_sycl_graph_unrecordable_error final : public std::runtime_error {
  public:
    explicit ggml_sycl_graph_unrecordable_error(const std::string & what) : std::runtime_error(what) {}
};
