//
// The exception an op throws while a command graph records, when a source it reads has no form a recorded kernel may
// bake: host memory with no staged device copy. The op throws before it submits anything, so nothing of it is in the
// graph, and the recorder that catches it runs the work directly instead. The whole-graph recorders run the whole
// graph and turn graphs off for the context; the segment, keyed-slot, block-graphlet and MoE descriptor recorders run
// their segment.
//
// A type of its own, so the whole-graph recorders can catch it without catching std::exception: that would also take
// ggml_sycl_fallback_error, which must reach graph_compute's handler, and errors that are not about recording at all.
// SYCL-free so a host-only test can throw and catch it. common.hpp includes it.
//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//

#pragma once

#include <stdexcept>
#include <string>

// The message names the op and the source, and is printed by the recorder that falls back.
class ggml_sycl_graph_unrecordable_error final : public std::runtime_error {
  public:
    explicit ggml_sycl_graph_unrecordable_error(const std::string & what) : std::runtime_error(what) {}
};
