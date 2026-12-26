// Decode/prompt classification of a backend-scheduler split. A split is
// classified from its batch evidence: a dense MUL_MAT's src1 rows or a
// MUL_MAT_ID's routed-token count, unless llama marked the graph as a check
// batch, which is decode at any row count. The graph's replay key is here too,
// because a check batch and a one-token decode must never share a recording.
// ggml-sycl/graph-phase.hpp and graph-signature.hpp are SYCL-free, so this
// builds synthetic graphs on a no-alloc ggml context and needs no device.
#include "../src/llama-check-batch.h"
#include "ggml-sycl/graph-phase.hpp"
#include "ggml-sycl/graph-signature.hpp"

#include <cstdio>
#include <stdexcept>

#define CHECK(cond, msg)                      \
    do {                                      \
        if (!(cond)) {                        \
            std::printf("FAILED: %s\n", msg); \
            return 1;                         \
        }                                     \
    } while (0)

namespace {

struct graph_fixture {
    ggml_context * ctx   = nullptr;
    ggml_cgraph *  graph = nullptr;

    graph_fixture() {
        ggml_init_params params = {};
        params.mem_size         = 16 * 1024 * 1024;
        params.no_alloc         = true;
        ctx                     = ggml_init(params);
        graph                   = ggml_new_graph(ctx);
    }

    ~graph_fixture() { ggml_free(ctx); }

    // A dense projection of n_tokens rows.
    void add_dense(int64_t n_tokens) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 32);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, n_tokens);
        ggml_build_forward_expand(graph, ggml_mul_mat(ctx, w, x));
    }

    // A routed expert projection: 8 experts, 2 used per token, n_tokens tokens.
    void add_moe(int64_t n_tokens) {
        ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 32, 8);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, n_tokens);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, n_tokens);
        ggml_build_forward_expand(graph, ggml_mul_mat_id(ctx, w, x, ids));
    }

    // A per-token lookup: rows gathered from a leaf 2-D table (a token embedding) by a 1-D index vector.
    void add_lookup(int64_t n_rows) {
        ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1000);
        ggml_tensor * rows  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rows);
        ggml_build_forward_expand(graph, ggml_rms_norm(ctx, ggml_get_rows(ctx, table, rows), 1e-6f));
    }

    // A recurrent-state gather: rows of a reshaped (view) state cache, one per sequence, not per token.
    void add_state_gather(int64_t n_seqs) {
        ggml_tensor * cache  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64 * 8);
        ggml_tensor * states = ggml_reshape_2d(ctx, cache, 64, 8);
        ggml_tensor * rows   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        ggml_build_forward_expand(graph, ggml_get_rows(ctx, states, rows));
    }

    // A MoE weight gather: routing probabilities [1, n_expert, n_tokens] picked by ids [n_used, n_tokens].
    void add_moe_weight_gather(int64_t n_tokens) {
        ggml_tensor * probs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, n_tokens);
        ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, n_tokens);
        ggml_build_forward_expand(graph, ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 8, n_tokens), ids));
    }

    // Neither kind of matmul: a norm and an add over n_tokens rows.
    void add_elementwise(int64_t n_tokens) {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, n_tokens);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, n_tokens);
        ggml_build_forward_expand(graph, ggml_add(ctx, ggml_rms_norm(ctx, a, 1e-6f), b));
    }

    bool is_decode(bool previous, bool check_batch = false) const {
        ggml_tensor * nodes[64];
        const int     n = ggml_graph_n_nodes(graph);
        if (n > 64) {
            return !previous;  // the fixture never builds this many nodes; make it visible
        }
        for (int i = 0; i < n; ++i) {
            nodes[i] = ggml_graph_node(graph, i);
        }
        return ggml_sycl::graph_phase_is_decode(nodes, n, previous, check_batch);
    }

    uint64_t signature() const {
        ggml_tensor * nodes[64];
        const int     n = ggml_graph_n_nodes(graph);
        for (int i = 0; i < n && i < 64; ++i) {
            nodes[i] = ggml_graph_node(graph, i);
        }
        return n <= 64 ? ggml_sycl::graph_structure_signature(nodes, n, 0) : 0;
    }
};

int test_dense_evidence() {
    {
        graph_fixture g;
        g.add_elementwise(1);
        g.add_dense(1);
        CHECK(g.is_decode(false), "a split whose dense MUL_MAT has one row is decode, whatever came before");
    }
    {
        graph_fixture g;
        g.add_dense(7);
        CHECK(!g.is_decode(true), "a split whose dense MUL_MAT has several rows is a prompt, whatever came before");
    }
    return 0;
}

int test_moe_evidence() {
    {
        graph_fixture g;
        g.add_elementwise(1);
        g.add_moe(1);
        CHECK(g.is_decode(false), "a split with only a batch-1 MUL_MAT_ID is decode");
    }
    {
        graph_fixture g;
        g.add_moe(5);
        CHECK(!g.is_decode(true), "a split with only a MUL_MAT_ID routing several tokens is a prompt");
    }
    return 0;
}

int test_first_evidence_decides() {
    graph_fixture g;
    g.add_moe(1);
    g.add_dense(1);
    CHECK(g.is_decode(false), "the first matmul in node order decides (MUL_MAT_ID first, decode)");
    return 0;
}

int test_no_evidence_keeps_phase() {
    {
        graph_fixture g;
        g.add_elementwise(1);
        CHECK(g.is_decode(true), "a split with no matmul keeps the decode phase it was in");
    }
    {
        graph_fixture g;
        g.add_elementwise(9);
        CHECK(!g.is_decode(false), "a split with no matmul keeps the prompt phase it was in");
    }
    {
        graph_fixture g;
        CHECK(g.is_decode(true), "an empty split keeps the decode phase it was in");
    }
    return 0;
}

int test_lookup_evidence() {
    {
        graph_fixture g;
        g.add_lookup(6);
        CHECK(!g.is_decode(true), "a matmul-free split looking up several token rows is a prompt, even after decode");
    }
    {
        graph_fixture g;
        g.add_lookup(1);
        CHECK(g.is_decode(false), "a matmul-free split looking up one token row is decode");
    }
    {
        graph_fixture g;
        g.add_lookup(1);
        g.add_dense(5);
        CHECK(!g.is_decode(true), "a matmul in the split outranks a lookup");
    }
    return 0;
}

int test_non_token_gathers_are_not_evidence() {
    {
        graph_fixture g;
        g.add_state_gather(1);
        CHECK(!g.is_decode(false), "a per-sequence state gather (a view table) does not make a prompt split decode");
    }
    {
        graph_fixture g;
        g.add_moe_weight_gather(1);
        CHECK(!g.is_decode(false), "a MoE weight gather (3-D view table, 2-D ids) is not evidence");
    }
    {
        graph_fixture g;
        g.add_moe_weight_gather(7);
        CHECK(g.is_decode(true), "a MoE weight gather over several tokens is not evidence either");
    }
    return 0;
}

int test_marked_check_batch_is_decode() {
    for (int64_t rows = 2; rows <= 4; ++rows) {
        graph_fixture moe;
        moe.add_moe(rows);
        CHECK(moe.is_decode(false, true), "a marked split routing 2 to 4 tokens is decode");
        CHECK(!moe.is_decode(true, false), "the same split unmarked is a prompt");

        graph_fixture dense;
        dense.add_dense(rows);
        CHECK(dense.is_decode(false, true), "a marked split with a dense MUL_MAT of 2 to 4 rows is decode");

        graph_fixture tail;
        tail.add_elementwise(rows);
        CHECK(tail.is_decode(false, true), "a marked split with no matmul is decode");
    }
    return 0;
}

int test_signature_separates_row_counts() {
    uint64_t seen[4] = {};
    for (int rows = 1; rows <= 4; ++rows) {
        graph_fixture g;
        g.add_moe(rows);
        g.add_dense(rows);
        seen[rows - 1] = g.signature();

        graph_fixture same;
        same.add_moe(rows);
        same.add_dense(rows);
        CHECK(same.signature() == seen[rows - 1], "two graphs of one structure share a replay key");
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            CHECK(seen[i] != seen[j], "graphs that differ in row count have different replay keys");
        }
    }
    return 0;
}

int test_check_batch_rule() {
    // (batch tokens, batch outputs, ubatch tokens, ubatch sequences, causal, embeddings, token tree, experts)
    for (uint32_t n = 2; n <= 4; ++n) {
        CHECK(llama_is_check_batch(n, n, n, 1, true, false, false, true),
              "2 to 4 tokens of one sequence, every one with an output, are a check batch");
    }
    CHECK(llama_is_check_batch(4, 4, 2, 1, true, false, false, true),
          "a ubatch of a check batch split in two is still one");
    CHECK(!llama_is_check_batch(1, 1, 1, 1, true, false, false, true), "one token is plain decode, not a check batch");
    CHECK(!llama_is_check_batch(5, 5, 5, 1, true, false, false, true), "five tokens are a prompt");
    CHECK(!llama_is_check_batch(515, 1, 3, 1, true, false, false, true),
          "a 3-token prompt remainder stays on the prompt path");
    CHECK(!llama_is_check_batch(3, 1, 3, 1, true, false, false, true), "a 3-token prompt with one output is a prompt");
    CHECK(!llama_is_check_batch(4, 4, 4, 4, true, false, false, true),
          "four sequences decoding one token each are not marked");
    CHECK(!llama_is_check_batch(3, 3, 3, 1, true, true, false, true), "an embedding batch is not marked");
    CHECK(!llama_is_check_batch(3, 3, 3, 1, false, false, false, true), "a non-causal batch is not marked");
    for (uint32_t n = 2; n <= 4; ++n) {
        CHECK(!llama_is_check_batch(n, n, n, 1, true, false, true, true), "a token tree is not marked at any size");
    }
    for (uint32_t n = 2; n <= 4; ++n) {
        CHECK(!llama_is_check_batch(n, n, n, 1, true, false, false, false),
              "a model without experts is not marked, its few rows stay on the prompt path");
    }
    return 0;
}

// The first split of a qwen4exp draft call projects 4 rows per token.
int test_draft_call_rule() {
    graph_fixture g;
    g.add_dense(4);
    CHECK(!g.is_decode(true, false), "4 rows of one draft token read as a prompt without the mark");
    CHECK(g.is_decode(true, llama_is_draft_call(true, 1, 1)), "a one-token draft step is decode");
    for (uint32_t n = 2; n <= 4; n++) {
        CHECK(llama_is_draft_call(true, n, 1), "a draft context's catch-up on a checked batch is decode");
        CHECK(!llama_is_draft_call(false, n, 1), "a target's few tokens are not a draft call");
    }
    CHECK(!llama_is_draft_call(true, 5, 1), "five tokens in a draft context are a prompt");
    CHECK(!llama_is_draft_call(true, 4, 2), "several sequences of several tokens are not marked");
    CHECK(!llama_is_draft_call(false, 1, 1), "a target context's token is classified by its graph");
    return 0;
}

// The mark ends with its ubatch, also when the computation throws.
int test_mark_is_scoped() {
    bool       marked = false;
    const auto set    = [&](bool on) {
        marked = on;
    };
    bool seen = false;
    {
        const llama_check_batch_mark mark(set, true);
        seen = marked;
    }
    CHECK(seen && !marked, "the mark holds inside its scope and is off after it");
    seen = false;
    try {
        const llama_check_batch_mark mark(set, true);
        seen = marked;
        throw std::runtime_error("compute");
    } catch (const std::runtime_error &) {
    }
    CHECK(seen && !marked, "a throw takes the mark off");
    return 0;
}

}  // namespace

int main() {
    int rc = 0;
    rc |= test_dense_evidence();
    rc |= test_moe_evidence();
    rc |= test_first_evidence_decides();
    rc |= test_no_evidence_keeps_phase();
    rc |= test_lookup_evidence();
    rc |= test_non_token_gathers_are_not_evidence();
    rc |= test_marked_check_batch_is_decode();
    rc |= test_signature_separates_row_counts();
    rc |= test_check_batch_rule();
    rc |= test_draft_call_rule();
    rc |= test_mark_is_scoped();
    if (rc == 0) {
        std::printf("test-sycl-graph-phase: all checks passed\n");
    }
    return rc;
}
