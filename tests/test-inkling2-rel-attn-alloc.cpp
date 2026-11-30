// Inkling's relative-position bias at the training context: the compute buffer the attention of one full-attention
// layer needs, measured by gallocr. Measure only: no tensor is computed and no device is touched. The layer's K/V
// cache and its bias weight sit in an address range that is reserved and never backed (PROT_NONE, MAP_NORESERVE),
// so gallocr treats them as external, as it treats the real cache and weights.
//
// Inkling Task 30a (llama.cpp-jhl5). Shapes: n_kv 1,048,576 (a full-attention layer at the default context), 512 tokens (one ubatch),
// 24 Q heads over 8 KV heads, D 128, n_rel 16, extent 1024 plus the zero column.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <sys/mman.h>

// a PROT_NONE private mapping commits nothing, so the flag only matters where it exists
#ifndef MAP_NORESERVE
#    define MAP_NORESERVE 0
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

static constexpr int64_t N_KV      = 1048576;
static constexpr int64_t N_TOK     = 512;
static constexpr int64_t N_HEAD    = 24;
static constexpr int64_t N_HEAD_KV = 8;
static constexpr int64_t D         = 128;
static constexpr int64_t N_REL     = 16;
static constexpr int64_t N_EXTENT  = 1024;
static constexpr double  MIB       = 1024.0 * 1024.0;

// one F32 [n_kv, n_tok, n_head] tensor: the unit the gathered bias is counted in (48 GiB)
static constexpr size_t BIAS_BYTES = (size_t) N_KV * N_TOK * N_HEAD * sizeof(float);

struct layer_weights {
    ggml_tensor * k;         // F16 [D, n_kv, n_head_kv, 1], the cache view FA reads
    ggml_tensor * v;         // F16 [D, n_kv, n_head_kv, 1]
    ggml_tensor * rel_bias;  // F32 [n_rel, n_extent]
};

static ggml_tensor * input(ggml_tensor * t, const char * name) {
    ggml_set_input(t);
    ggml_set_name(t, name);
    return t;
}

// The graph at db401488b3: inkling2.cpp:364-375, the rel build_attn (llama-graph.cpp:4460-4469), and build_attn_mha's
// FA branch (llama-graph.cpp:3200-3212).
static ggml_tensor * build_dense(ggml_context * ctx, const layer_weights & w) {
    ggml_tensor * q       = input(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N_TOK, N_HEAD, 1), "q");
    ggml_tensor * r       = input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_REL, N_HEAD, N_TOK), "r");
    ggml_tensor * t_sink  = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_HEAD, N_TOK), "sink_logit");
    ggml_tensor * mask    = input(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, N_KV, N_TOK, 1, 1), "attn_inp_kq_mask");
    ggml_tensor * rel_pos = input(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_KV, N_TOK), "attn_inp_rel_pos");
    ggml_tensor * sinks   = input(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_HEAD), "sinks");

    ggml_tensor * table = ggml_mul_mat(ctx, ggml_pad(ctx, w.rel_bias, 0, 1, 0, 0), r);
    table               = ggml_sub(ctx, table, ggml_reshape_3d(ctx, t_sink, 1, N_HEAD, N_TOK));
    table               = ggml_cont(ctx, ggml_permute(ctx, table, 1, 0, 2, 3));

    ggml_tensor * kq_b = ggml_set_name(ggml_get_rows(ctx, table, rel_pos), "kq_b_rows");
    kq_b               = ggml_reshape_4d(ctx, kq_b, N_HEAD, N_KV, N_TOK, 1);
    kq_b               = ggml_set_name(ggml_cont(ctx, ggml_permute(ctx, kq_b, 2, 0, 1, 3)), "kq_b");

    ggml_tensor * kq_mask = ggml_set_name(ggml_cast(ctx, mask, GGML_TYPE_F32), "kq_mask_f32");
    kq_mask               = ggml_set_name(ggml_add(ctx, kq_b, kq_mask), "kq_mask_biased");
    kq_mask               = ggml_set_name(ggml_cast(ctx, kq_mask, GGML_TYPE_F16), "kq_mask_f16");

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, w.k, w.v, kq_mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, sinks);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}

// The graph after Inkling Task 30i (llama.cpp-akc9): the table goes into flash attention
// (ggml_flash_attn_ext_set_rel_bias), the mask is the raw F16 one, and the positions are two small inputs.
static ggml_tensor * build_fused(ggml_context * ctx, const layer_weights & w) {
    ggml_tensor * q      = input(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N_TOK, N_HEAD, 1), "q");
    ggml_tensor * r      = input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_REL, N_HEAD, N_TOK), "r");
    ggml_tensor * t_sink = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_HEAD, N_TOK), "sink_logit");
    ggml_tensor * mask   = input(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, N_KV, N_TOK, 1, 1), "attn_inp_kq_mask");
    ggml_tensor * q_pos  = input(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_TOK, 1), "attn_inp_q_pos");
    ggml_tensor * kv_pos = input(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_KV, 1), "attn_inp_kv_pos");
    ggml_tensor * sinks  = input(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_HEAD), "sinks");

    ggml_tensor * table = ggml_mul_mat(ctx, ggml_pad(ctx, w.rel_bias, 0, 1, 0, 0), r);
    table               = ggml_sub(ctx, table, ggml_reshape_3d(ctx, t_sink, 1, N_HEAD, N_TOK));
    table               = ggml_reshape_4d(ctx, table, N_EXTENT + 1, N_HEAD, N_TOK, 1);

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, w.k, w.v, mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, sinks);
    ggml_flash_attn_ext_set_rel_bias(out, table, q_pos, kv_pos);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}

// The compute buffer gallocr would allocate for the graph ending at the builder's output. Prints every node of at
// least 1 GiB that owns its memory, so the report names which tensors are live. A view (reshape, permute) owns no
// memory and is not printed.
static size_t measure(ggml_tensor * (*build)(ggml_context *, const layer_weights &),
                      const layer_weights & w,
                      const char *          label) {
    const ggml_init_params ip  = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context *         ctx = ggml_init(ip);
    ggml_tensor *          out = build(ctx, w);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    size_t         size   = 0;
    ggml_gallocr_reserve_n_size(galloc, gf, nullptr, nullptr, &size);

    std::printf("%s: compute buffer %.1f MiB\n", label, size / MIB);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * n = ggml_graph_node(gf, i);
        if (n->view_src == nullptr && ggml_nbytes(n) >= (size_t) 1024 * 1024 * 1024) {
            std::printf("  node %2d %-10s %-24s %10.1f MiB\n", i, ggml_op_desc(n), n->name, ggml_nbytes(n) / MIB);
        }
    }
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return size;
}

int main() {
    if (sizeof(size_t) < 8) {
        std::fprintf(stderr, "SKIP: needs a 64-bit size_t\n");
        return 77;
    }
    const ggml_init_params wp   = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context *         wctx = ggml_init(wp);
    layer_weights          w;
    w.k        = ggml_new_tensor_4d(wctx, GGML_TYPE_F16, D, N_KV, N_HEAD_KV, 1);
    w.v        = ggml_new_tensor_4d(wctx, GGML_TYPE_F16, D, N_KV, N_HEAD_KV, 1);
    w.rel_bias = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, N_REL, N_EXTENT);

    const size_t bytes = ggml_nbytes(w.k) + ggml_nbytes(w.v) + ggml_nbytes(w.rel_bias) + 3 * 4096;
    void *       base  = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (base == MAP_FAILED) {
        std::fprintf(stderr, "SKIP: cannot reserve %zu bytes of address space\n", bytes);
        ggml_free(wctx);
        return 77;
    }
    ggml_backend_buffer_t ext    = ggml_backend_cpu_buffer_from_ptr(base, bytes);
    ggml_tallocr          talloc = ggml_tallocr_new(ext);
    CHECK(ggml_tallocr_alloc(&talloc, w.k) == GGML_STATUS_SUCCESS);
    CHECK(ggml_tallocr_alloc(&talloc, w.v) == GGML_STATUS_SUCCESS);
    CHECK(ggml_tallocr_alloc(&talloc, w.rel_bias) == GGML_STATUS_SUCCESS);

    const size_t dense  = measure(build_dense, w, "dense (db401488b3)");
    const size_t inputs = (size_t) N_KV * N_TOK * (sizeof(ggml_fp16_t) + sizeof(int32_t));  // mask + rel_pos
    std::printf("dense: %.2f gathered-bias copies of %.1f MiB at the peak, beside %.1f MiB of mask and rel_pos\n",
                (double) (dense - inputs) / BIAS_BYTES, BIAS_BYTES / MIB, inputs / MIB);
    // the gather and its contiguous copy are live together at least once, and no third copy is
    CHECK(dense >= 2 * BIAS_BYTES);
    CHECK(dense < 3 * BIAS_BYTES);

    const size_t fused = measure(build_fused, w, "fused (llama.cpp-akc9)");
    std::printf("fused: %.1f MiB, %.1fx smaller than dense\n", fused / MIB, (double) dense / fused);
    // the raw F16 mask (1 GiB) is the largest tensor left; the table (src[6]) is live beside it at the op
    CHECK(fused >=
          (size_t) N_KV * N_TOK * sizeof(ggml_fp16_t) + (size_t) (N_EXTENT + 1) * N_HEAD * N_TOK * sizeof(float));
    CHECK(fused < (size_t) 2 * 1024 * 1024 * 1024);

    ggml_backend_buffer_free(ext);
    munmap(base, bytes);
    ggml_free(wctx);
    return g_fail == 0 ? 0 : 1;
}
