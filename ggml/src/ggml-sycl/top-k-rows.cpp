#include "top-k-rows.hpp"

#include "graph-input-staged.hpp"
#include "top-k-rows-kernel.hpp"

#include <vector>

// The kpool member cells and tail cells (blocks, extra) are graph inputs llama writes on the host each ubatch, so every
// source resolves through the pre-stage's copy while recording (ggml_sycl_graph_input_src_ptr).
void ggml_sycl_op_top_k_rows(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst.raw(), /*num_src=*/4);
    GGML_ASSERT(ggml_sycl_top_k_rows_supported(dst.raw()));

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    // every source resolves, and may throw, before the kernel is submitted
    std::vector<ggml_sycl::mem_handle>    owners;
    ggml_sycl_top_k_rows::top_k_rows_args args = ggml_sycl_top_k_rows::top_k_rows_shape(dst.raw());
    args.top_k  = ggml_sycl_graph_input_src_ptr<const int32_t>(ctx, dst.src(0), owners, "top-k rows");
    args.score  = ggml_sycl_graph_input_src_ptr<const float>(ctx, dst.src(1), owners, "top-k rows");
    args.blocks = ggml_sycl_graph_input_src_ptr<const int32_t>(ctx, dst.src(2), owners, "top-k rows");
    args.extra  = ggml_sycl_graph_input_src_ptr<const int32_t>(ctx, dst.src(3), owners, "top-k rows");
    args.dst    = dst.resolve_as<void>();

    // A recorded kernel can read a staged copy for the recording's lifetime, a direct run until its event completes;
    // the ticket keeps the staging handles that long.
    auto              ticket = ggml_sycl::terminal_retention_ticket::prepare({}, std::move(owners));
    const sycl::event done   = ggml_sycl_top_k_rows::top_k_rows_launch(*ctx.stream(), args);
    ticket.mark_submitted(*ctx.stream());
    ticket.commit(done);
}
