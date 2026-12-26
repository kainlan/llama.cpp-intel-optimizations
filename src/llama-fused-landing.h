#pragma once

// Header-only and free of llama.cpp internals on purpose: tests/test-llama-fused-landing.cpp compiles this same
// function against fake devices, buffers and tensors.

#include "ggml-backend.h"
#include "ggml.h"

// A backend's capability-only supports_op: true when it has a kernel for the node, whether or not the data is
// planned onto that device. The SYCL backend exports it as "ggml_backend_sycl_supports_op_capability".
typedef bool (*llama_fused_capability_fn)(ggml_backend_dev_t dev, const ggml_tensor * op);

// A persistent operand planned in host memory: what it views is in a host buffer that is not compute scratch.
static inline bool llama_fused_operand_is_host(const ggml_tensor * src) {
    // an F32 cache reaches the op through a cast (build_attn_mha): the data is the cast's source
    if (src->op == GGML_OP_CPY && !src->view_src && src->src[0]) {
        src = src->src[0];
    }
    const ggml_tensor * data = src->view_src ? src->view_src : src;
    return data->buffer && ggml_backend_buffer_is_host(data->buffer) &&
           ggml_backend_buffer_get_usage(data->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

// A fused op landed on the CPU although its layer is assigned to `dev_layer`: is that PLACEMENT (the designed
// outcome -- the data lives where the CPU runs it) or a CAPABILITY gap (the layer's device has no kernel for it)?
// The two read the same in the scheduler's output and need opposite remedies, so the log must say which happened.
//
// With `capability` the answer is exact: a device that has the kernel was declined for placement, and one that
// lacks it has a gap. supports_op() cannot answer this -- backends also decline an op for placement (host-demoted
// KV, planner-on-host weights), so its "false" covers both.
//
// Without it (a backend that exports no capability query) the best available evidence is used: the device
// supporting the node, or a persistent operand (llama_fused_operand_is_host) already living in host memory, both mean
// placement. Compute scratch says nothing about where the data was planned, so it never counts. This path cannot see
// a planner decision that moved a weight into a device-owned host tier (that operand's buffer is not a host buffer),
// which is why a backend that has the capability query should export it.
//
// `host_kv_is_placement` is for the two forms of flash attention that resolve_fused_ops() compares for the K/V rows
// switch (llama.cpp-gvfm): where K (src[1]) is in host memory the CPU is the wanted executor, so the landing is no
// reason to switch the lists off. A backend with no row-list kernel would answer "gap" for it. The switch is one per
// context: a gap on another layer can turn the lists off for this one too.
static inline bool llama_fused_cpu_landing_is_placement(ggml_backend_dev_t        dev_layer,
                                                        const ggml_tensor *       node,
                                                        llama_fused_capability_fn capability,
                                                        bool                      host_kv_is_placement = false) {
    if (!dev_layer) {
        return true;
    }

    if (host_kv_is_placement && node->src[1] && llama_fused_operand_is_host(node->src[1])) {
        return true;
    }

    if (capability) {
        return capability(dev_layer, node);
    }

    if (ggml_backend_dev_supports_op(dev_layer, node)) {
        return true;
    }

    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i] && llama_fused_operand_is_host(node->src[i])) {
            return true;
        }
    }

    return false;
}
