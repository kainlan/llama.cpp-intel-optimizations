#pragma once

// The structural half of a graph's replay key: every node's op, type, flags, shapes, strides, view offset, op params
// and the type, shapes and strides of its sources. A recorded segment serves only a graph whose hash it was recorded
// with, so two graphs that differ in their row count must not share it (tests/test-sycl-graph-phase.cpp pins that).
//
// SYCL-free so that test can run it on synthetic ggml graphs without a device.

#include "ggml.h"

#include <cstdint>

namespace ggml_sycl {

inline uint64_t graph_structure_signature(ggml_tensor * const * nodes, int n_nodes, int n_leafs) {
    uint64_t h   = 1469598103934665603ULL;  // FNV-1a offset basis
    auto     mix = [&h](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    auto hash_shape = [&mix](const ggml_tensor * t) {
        if (!t) {
            mix(0);
            return;
        }
        // A pointer outside user space is a corrupt source: hash it as absent instead of reading it.
        const uintptr_t ptr_val = reinterpret_cast<uintptr_t>(t);
        if (ptr_val < 0x1000 || ptr_val > 0x7FFFFFFFFFFF) {
            mix(0);
            return;
        }
        mix(static_cast<uint64_t>(t->type));
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            mix(static_cast<uint64_t>(t->ne[i]));
            mix(static_cast<uint64_t>(t->nb[i]));
        }
    };
    mix(static_cast<uint64_t>(n_nodes));

    mix(static_cast<uint64_t>(n_leafs));
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = nodes[i];
        if (!node) {
            mix(0);
            continue;
        }
        mix(static_cast<uint64_t>(node->op));
        mix(static_cast<uint64_t>(node->type));
        mix(static_cast<uint64_t>(node->flags));
        mix(static_cast<uint64_t>(node->view_offs));
        for (int j = 0; j < GGML_MAX_DIMS; ++j) {
            mix(static_cast<uint64_t>(node->ne[j]));
            mix(static_cast<uint64_t>(node->nb[j]));
        }
        for (int j = 0; j < GGML_MAX_OP_PARAMS / (int) sizeof(node->op_params[0]); ++j) {
            mix(static_cast<uint64_t>(node->op_params[j]));
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            hash_shape(node->src[j]);
        }
    }
    return h;
}

}  // namespace ggml_sycl
