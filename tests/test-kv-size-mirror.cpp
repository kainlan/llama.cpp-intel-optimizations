// The SYCL load planner computes the cells of a sliding-window K/V layer itself (ggml cannot include libllama), and so
// does llama_kv_cache_iswa, which allocates them. When the two differ, the planner reserves a region of the wrong size
// (llama.cpp-t2kv). This compares them over a grid of context shapes.
//
// Arithmetic on two inline functions: no model, no device.

#include "../ggml/src/ggml-sycl/kv-runtime-demotion.hpp"
#include "../src/llama-kv-cache-iswa.h"

#include <cstdio>

int main() {
    const uint32_t n_ctx_seqs[] = { 256, 512, 1024, 4096, 8192, 65536, 262144 };
    const uint32_t n_swas[]     = { 1, 8, 128, 512, 1000, 1024, 2048, 8192, 131072 };
    const uint32_t n_ubatches[] = { 1, 8, 32, 63, 64, 65, 128, 512, 1024, 2048, 4096 };
    const uint32_t n_seqs[]     = { 1, 2, 3, 4, 8, 16, 64, 256 };

    int n_compared = 0;
    int n_differ   = 0;

    for (const uint32_t n_ctx_seq : n_ctx_seqs) {
        for (const uint32_t n_swa : n_swas) {
            for (const uint32_t n_ubatch : n_ubatches) {
                for (const uint32_t n_seq : n_seqs) {
                    for (const bool unified : { false, true }) {
                        // llama_context's shape: one stream of the whole context, or a stream of n_ctx_seq cells each
                        const uint32_t n_stream = unified ? 1 : n_seq;
                        const uint32_t n_ctx    = n_ctx_seq * n_stream;

                        const size_t allocated =
                            (size_t) llama_kv_cache_iswa_size_swa(n_ctx_seq, n_swa, n_seq, unified, n_ubatch) *
                            n_stream;
                        const size_t planned = ggml_sycl::kv_layer_cells(ggml_sycl::KV_CELLS_SWA, n_ctx, n_ubatch,
                                                                         n_seq, unified, /*swa_full=*/false, n_swa);

                        n_compared++;
                        if (planned != allocated && n_differ++ < 8) {
                            fprintf(
                                stderr,
                                "FAIL n_ctx_seq %u, n_swa %u, n_ubatch %u, n_seq %u, unified %d: planned %zu cells, "
                                "allocated %zu\n",
                                n_ctx_seq, n_swa, n_ubatch, n_seq, unified, planned, allocated);
                        }
                    }
                }
            }
        }
    }

    printf("%d shapes compared, %d differ\n", n_compared, n_differ);

    return n_differ == 0 && n_compared > 0 ? 0 : 1;
}
