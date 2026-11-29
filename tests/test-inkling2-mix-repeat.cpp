#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "llama-graph.h"
#include "models.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct test_inkling2_graph : public llama_model_inkling2::graph {
    explicit test_inkling2_graph(const llm_graph_params & params)
        : llama_model_inkling2::graph(params, no_build{}) {}
    using llama_model_inkling2::graph::mix;
};

struct mix_test_case {
    const char * name;
    int64_t      n_embd;
    int64_t      n_tokens;
    int64_t      n_blocks;
    int64_t      q_rows;
    bool         query_is_1d;
    ggml_type    query_type;
    bool         query_non_contig;
    int          expected_repeat_nodes;
};

static std::vector<float> make_pattern(size_t count, float scale, uint32_t seed) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        const int32_t v = static_cast<int32_t>((i * 37u + seed) % 97u) - 48;
        out[i] = static_cast<float>(v) * scale;
    }
    return out;
}

static void init_test_model(llama_model_inkling2 & model, int64_t n_embd) {
    model.hparams.n_layer_all        = 1;
    model.hparams.n_embd             = static_cast<uint32_t>(n_embd);
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    model.hparams.n_ff_arr.fill(static_cast<uint32_t>(n_embd));
    model.hparams.n_ff_exp_arr.fill(0);
    model.hparams.n_expert_used_arr.fill(0);
    model.hparams.n_embd_head_k_full = static_cast<uint32_t>(n_embd);
    model.hparams.n_embd_head_v_full = static_cast<uint32_t>(n_embd);
    model.hparams.n_rot_full         = static_cast<uint32_t>(n_embd);
    model.hparams.f_norm_rms_eps     = 1e-6f;
    model.hparams.f_norm_eps         = 1e-6f;
}

static llm_graph_params make_graph_params(
        const llama_model & model,
        ggml_backend_t      cpu_backend,
        llm_graph_result *  res,
        int64_t             n_tokens) {
    llm_graph_params gp = {};
    gp.model                 = &model;
    gp.cparams.n_ctx         = 16;
    gp.cparams.pooling_type  = LLAMA_POOLING_TYPE_NONE;
    gp.ubatch.n_tokens       = static_cast<uint32_t>(n_tokens);
    gp.backend_cpu           = cpu_backend;
    gp.res                   = res;
    return gp;
}

static ggml_tensor * make_query_tensor(
        ggml_context * ctx,
        int64_t        n_embd,
        int64_t        q_rows,
        bool           query_is_1d,
        ggml_type      query_type,
        bool           query_non_contig,
        ggml_tensor ** out_backing) {
    if (query_non_contig) {
        const int64_t pad_embd = n_embd + 8;
        ggml_tensor * base = ggml_new_tensor_2d(ctx, query_type, pad_embd, q_rows);
        ggml_set_input(base);
        *out_backing = base;
        return ggml_view_2d(ctx, base, n_embd, q_rows, pad_embd * ggml_type_size(query_type), 0);
    }

    ggml_tensor * query = query_is_1d
        ? ggml_new_tensor_1d(ctx, query_type, n_embd)
        : ggml_new_tensor_2d(ctx, query_type, n_embd, q_rows);
    ggml_set_input(query);
    *out_backing = query;
    return query;
}

static void populate_query_tensor(
        ggml_tensor *              backing,
        const std::vector<float> & q_vals,
        int64_t                    n_embd,
        int64_t                    q_rows,
        ggml_type                  query_type,
        bool                       query_non_contig) {
    const int64_t stride_embd = query_non_contig ? (n_embd + 8) : n_embd;
    std::vector<float> padded(static_cast<size_t>(stride_embd * q_rows), 0.0f);
    for (int64_t r = 0; r < q_rows; ++r) {
        std::memcpy(
            padded.data() + static_cast<size_t>(r * stride_embd),
            q_vals.data() + static_cast<size_t>(r * n_embd),
            static_cast<size_t>(n_embd) * sizeof(float));
    }

    if (query_type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(backing, padded.data(), 0, ggml_nbytes(backing));
    } else if (query_type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> f16(padded.size());
        for (size_t i = 0; i < padded.size(); ++i) {
            f16[i] = ggml_fp32_to_fp16(padded[i]);
        }
        ggml_backend_tensor_set(backing, f16.data(), 0, ggml_nbytes(backing));
    }
}

static int count_nodes_with_op(ggml_cgraph * gf, enum ggml_op op) {
    int count = 0;
    const int n = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n; ++i) {
        if (ggml_graph_node(gf, i)->op == op) {
            ++count;
        }
    }
    return count;
}

static ggml_tensor * reference_mix(
        ggml_context *                     ctx0,
        int64_t                            n_embd,
        int64_t                            n_tokens,
        const std::vector<ggml_tensor *> & blocks,
        ggml_tensor *                      cur,
        ggml_tensor *                      query) {
    ggml_tensor * states = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
    for (ggml_tensor * block : blocks) {
        states = ggml_concat(ctx0, ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens), states, 1);
    }
    states = ggml_rms_norm(ctx0, states, 1e-6f);

    ggml_tensor * queries = ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f / sqrtf(static_cast<float>(n_embd)), 0.0f);

    return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
}

static bool run_case(const mix_test_case & tc, ggml_backend_t cpu_backend) {
    llama_model_inkling2 model(llama_model_default_params());
    init_test_model(model, tc.n_embd);

    const std::vector<float> cur_vals = make_pattern(static_cast<size_t>(tc.n_embd * tc.n_tokens), 0.03f, 11u);
    std::vector<std::vector<float>> block_vals;
    for (int64_t b = 0; b < tc.n_blocks; ++b) {
        block_vals.push_back(make_pattern(static_cast<size_t>(tc.n_embd * tc.n_tokens), 0.025f, static_cast<uint32_t>(29 + b * 17)));
    }
    const std::vector<float> q_vals = make_pattern(static_cast<size_t>(tc.n_embd * tc.q_rows), 0.04f, 73u);

    // 1. Production graph via llama_model_inkling2::graph::mix
    llm_graph_result prod_res(256);
    const llm_graph_params prod_gp = make_graph_params(model, cpu_backend, &prod_res, tc.n_tokens);
    test_inkling2_graph prod_graph(prod_gp);

    ggml_tensor * prod_cur = ggml_new_tensor_2d(prod_graph.ctx0, GGML_TYPE_F32, tc.n_embd, tc.n_tokens);
    ggml_set_input(prod_cur);

    std::vector<ggml_tensor *> prod_blocks;
    for (int64_t b = 0; b < tc.n_blocks; ++b) {
        ggml_tensor * blk = ggml_new_tensor_2d(prod_graph.ctx0, GGML_TYPE_F32, tc.n_embd, tc.n_tokens);
        ggml_set_input(blk);
        prod_blocks.push_back(blk);
    }

    ggml_tensor * prod_q_backing = nullptr;
    ggml_tensor * prod_query     = make_query_tensor(
        prod_graph.ctx0, tc.n_embd, tc.q_rows, tc.query_is_1d, tc.query_type, tc.query_non_contig, &prod_q_backing);

    ggml_tensor * prod_out = prod_graph.mix(prod_blocks, prod_cur, prod_query);
    ggml_set_output(prod_out);
    ggml_build_forward_expand(prod_graph.gf, prod_out);

    const int prod_repeat_nodes = count_nodes_with_op(prod_graph.gf, GGML_OP_REPEAT);
    const int prod_mul_mat_nodes = count_nodes_with_op(prod_graph.gf, GGML_OP_MUL_MAT);
    if (prod_mul_mat_nodes < 2) {
        std::fprintf(stderr, "FAIL [%s]: expected >= 2 GGML_OP_MUL_MAT nodes, got %d\n", tc.name, prod_mul_mat_nodes);
        return false;
    }
    if (prod_repeat_nodes != tc.expected_repeat_nodes) {
        std::fprintf(stderr, "FAIL [%s]: expected %d GGML_OP_REPEAT nodes, got %d\n",
                     tc.name, tc.expected_repeat_nodes, prod_repeat_nodes);
        return false;
    }

    ggml_gallocr_t prod_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_backend));
    if (!ggml_gallocr_alloc_graph(prod_alloc, prod_graph.gf)) {
        std::fprintf(stderr, "FAIL [%s]: ggml_gallocr_alloc_graph(prod) failed\n", tc.name);
        ggml_gallocr_free(prod_alloc);
        return false;
    }
    ggml_backend_tensor_set(prod_cur, cur_vals.data(), 0, ggml_nbytes(prod_cur));
    for (int64_t b = 0; b < tc.n_blocks; ++b) {
        ggml_backend_tensor_set(prod_blocks[b], block_vals[b].data(), 0, ggml_nbytes(prod_blocks[b]));
    }
    populate_query_tensor(prod_q_backing, q_vals, tc.n_embd, tc.q_rows, tc.query_type, tc.query_non_contig);

    if (ggml_backend_graph_compute(cpu_backend, prod_graph.gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL [%s]: prod graph compute failed\n", tc.name);
        ggml_gallocr_free(prod_alloc);
        return false;
    }

    std::vector<float> prod_data(static_cast<size_t>(ggml_nelements(prod_out)));
    ggml_backend_tensor_get(prod_out, prod_data.data(), 0, ggml_nbytes(prod_out));
    ggml_gallocr_free(prod_alloc);

    // 2. Reference graph retaining explicit ggml_repeat
    llm_graph_result ref_res(256);
    const llm_graph_params ref_gp = make_graph_params(model, cpu_backend, &ref_res, tc.n_tokens);
    test_inkling2_graph ref_graph(ref_gp);

    ggml_tensor * ref_cur = ggml_new_tensor_2d(ref_graph.ctx0, GGML_TYPE_F32, tc.n_embd, tc.n_tokens);
    ggml_set_input(ref_cur);

    std::vector<ggml_tensor *> ref_blocks;
    for (int64_t b = 0; b < tc.n_blocks; ++b) {
        ggml_tensor * blk = ggml_new_tensor_2d(ref_graph.ctx0, GGML_TYPE_F32, tc.n_embd, tc.n_tokens);
        ggml_set_input(blk);
        ref_blocks.push_back(blk);
    }

    ggml_tensor * ref_q_backing = nullptr;
    ggml_tensor * ref_query     = make_query_tensor(
        ref_graph.ctx0, tc.n_embd, tc.q_rows, tc.query_is_1d, tc.query_type, tc.query_non_contig, &ref_q_backing);

    ggml_tensor * ref_out = reference_mix(ref_graph.ctx0, tc.n_embd, tc.n_tokens, ref_blocks, ref_cur, ref_query);
    ggml_set_output(ref_out);
    ggml_build_forward_expand(ref_graph.gf, ref_out);

    if (count_nodes_with_op(ref_graph.gf, GGML_OP_REPEAT) != 1) {
        std::fprintf(stderr, "FAIL [%s]: reference graph unexpectedly lacked GGML_OP_REPEAT\n", tc.name);
        return false;
    }

    ggml_gallocr_t ref_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_backend));
    if (!ggml_gallocr_alloc_graph(ref_alloc, ref_graph.gf)) {
        std::fprintf(stderr, "FAIL [%s]: ggml_gallocr_alloc_graph(ref) failed\n", tc.name);
        ggml_gallocr_free(ref_alloc);
        return false;
    }
    ggml_backend_tensor_set(ref_cur, cur_vals.data(), 0, ggml_nbytes(ref_cur));
    for (int64_t b = 0; b < tc.n_blocks; ++b) {
        ggml_backend_tensor_set(ref_blocks[b], block_vals[b].data(), 0, ggml_nbytes(ref_blocks[b]));
    }
    populate_query_tensor(ref_q_backing, q_vals, tc.n_embd, tc.q_rows, tc.query_type, tc.query_non_contig);

    if (ggml_backend_graph_compute(cpu_backend, ref_graph.gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL [%s]: ref graph compute failed\n", tc.name);
        ggml_gallocr_free(ref_alloc);
        return false;
    }

    std::vector<float> ref_data(static_cast<size_t>(ggml_nelements(ref_out)));
    ggml_backend_tensor_get(ref_out, ref_data.data(), 0, ggml_nbytes(ref_out));
    ggml_gallocr_free(ref_alloc);

    if (prod_data.size() != ref_data.size() || prod_data.empty()) {
        std::fprintf(stderr, "FAIL [%s]: output size mismatch (%zu vs %zu)\n", tc.name, prod_data.size(), ref_data.size());
        return false;
    }

    for (size_t i = 0; i < prod_data.size(); ++i) {
        if (!std::isfinite(prod_data[i])) {
            std::fprintf(stderr, "FAIL [%s]: non-finite output at index %zu\n", tc.name, i);
            return false;
        }
        uint32_t prod_bits = 0;
        uint32_t ref_bits  = 0;
        std::memcpy(&prod_bits, &prod_data[i], sizeof(prod_bits));
        std::memcpy(&ref_bits, &ref_data[i], sizeof(ref_bits));
        if (prod_bits != ref_bits) {
            std::fprintf(stderr, "FAIL [%s]: bit mismatch at index %zu: prod=%.9g (0x%08x) ref=%.9g (0x%08x)\n",
                         tc.name, i, prod_data[i], prod_bits, ref_data[i], ref_bits);
            return false;
        }
    }

    std::printf("PASS [%s]: repeat_nodes=%d, checked %zu output elements bit-identical\n",
                tc.name, prod_repeat_nodes, prod_data.size());
    return true;
}

} // namespace

int main() {
    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    if (cpu_backend == nullptr) {
        std::fprintf(stderr, "FAIL: ggml_backend_cpu_init() returned null\n");
        return 1;
    }

    const mix_test_case cases[] = {
        // n_tokens == 1, contiguous F32 queries matching all inkling2/inkling2-loop callers -> repeat elided
        { "n_tokens1_1d_zero_blocks",  64, 1, 0, 1, true,  GGML_TYPE_F32, false, 0 },
        { "n_tokens1_1d_three_blocks", 64, 1, 3, 1, true,  GGML_TYPE_F32, false, 0 },
        { "n_tokens1_2d_q3_attn_res",  64, 1, 2, 3, false, GGML_TYPE_F32, false, 0 },
        { "n_tokens1_2d_q4_msg_query", 64, 1, 4, 4, false, GGML_TYPE_F32, false, 0 },
        // Guard checks -> ggml_repeat MUST remain emitted
        { "n_tokens4_batch_repeat",    64, 4, 2, 3, false, GGML_TYPE_F32, false, 1 },
        { "n_tokens1_f16_query",       64, 1, 2, 3, false, GGML_TYPE_F16, false, 1 },
        { "n_tokens1_noncontig_query", 64, 1, 2, 3, false, GGML_TYPE_F32, true,  1 },
    };

    int passed = 0;
    const int total = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
    for (const auto & tc : cases) {
        if (!run_case(tc, cpu_backend)) {
            ggml_backend_free(cpu_backend);
            return 1;
        }
        ++passed;
    }

    ggml_backend_free(cpu_backend);
    std::printf("ALL PASSED (%d/%d)\n", passed, total);
    return 0;
}
