#pragma once

#include "dflash-conv-plan.hpp"

#include <cstdint>
#include <sycl/sycl.hpp>
#include <unordered_set>

// The DFlash-2 drafter's grouped convolution in one launch instead of about ten (llama.cpp-c0a4; dflash-conv-plan.hpp
// says what the chain is and how it is matched). Bit for bit the ops it replaces: the graph walk runs it under fusion
// bit 11 of GGML_SYCL_FUSION_MASK, and with that bit cleared runs the ops.

// How the walk gives the site its operands, bound and leased as the backend binds its own.
struct ggml_sycl_dflash_conv_hooks {
    void * self;
    // a compute tensor that owns its bytes (not a view), or null
    float * (*compute)(void * self, const ggml_tensor * t);
    // a device-resident AOS weight, or null
    const void * (*weight_aos)(void * self, const ggml_tensor * w);
    // the check that made the last of those return null
    const char * (*why)(void * self);
    // called before the launch, once everything is decided
    void (*before_submit)();
};

// Runs the chain that starts at graph node `index` as one launch on the in-order queue q.
//   > 0  the number of graph nodes the launch stood for, which the walk skips; done is its event, and the caller keeps
//        the bound operands alive until it completes
//     0  no chain starts here
//    -1  a chain starts here and was declined, so the walk runs its ops
// When the chain's final ADD feeds an RMS_NORM the launch writes the two products and leaves the ADD to the walk.
int ggml_sycl_dflash_conv_dispatch(sycl::queue &                                   q,
                                   ggml_cgraph *                                   graph,
                                   int                                             index,
                                   const std::unordered_set<const ggml_tensor *> & fused,
                                   const ggml_sycl_dflash_conv_hooks &             hooks,
                                   bool                                            diag,
                                   sycl::event &                                   done);

// The graph's line under GGML_SYCL_GRAPH_DIAG=1; silent for a graph without a chain.
void ggml_sycl_dflash_conv_report(int fused, int declined);

// Chains run and declined by this process (for the device test).
void ggml_sycl_dflash_conv_totals(uint64_t * fused, uint64_t * declined);
