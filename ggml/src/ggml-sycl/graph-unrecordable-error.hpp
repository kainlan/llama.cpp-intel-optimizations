//
// The exception an op throws while a command graph records, when a source it reads has no form a recorded kernel may
// bake: host memory with no staged device copy. The op throws before it submits its own kernel, so no kernel of it is
// in the graph, but bin-broadcast may have done work for its sources first: resolving them can stage one of them
// (ggml_sycl_get_data_ptr_slow), and it may submit a barrier on its stream that orders a source's ready event
// (ggml_sycl_chain_ready_event_if_needed). Whatever of that went to a stream being recorded is a node of the
// recording, which the recorder that catches the error does not run. What runs instead is up to that recorder:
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
