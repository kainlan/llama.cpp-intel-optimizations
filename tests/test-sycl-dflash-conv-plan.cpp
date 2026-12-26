// The match of the DFlash-2 grouped convolution (ggml/src/ggml-sycl/dflash-conv-plan.hpp, llama.cpp-c0a4). CPU only.
//
// First the builder's own chains inside a whole drafter graph: a DFlash-2 draft with the shapes of Muse Glimmer's
// (5 layers, 6656 wide), metadata only (no_alloc: no weight is allocated or read), its block graph built by the model
// and laid out by gallocr with the SYCL buffer alignment. Every layer must give four chains, and no output of a
// chain may lie over one of its inputs, or the walk would decline in the real drafter while the tests below fuse.
//
// Then the chain alone, in every shape the builder can give it, and broken in one place at a time.

#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-sycl/dflash-conv-plan.hpp"
#include "../ggml/src/ggml-sycl/pad-plan.hpp"
#include "../src/llama-context.h"
#include "../src/llama-memory.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "test-sycl-dflash-conv-graph.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int n_failed = 0;
static int n_checks = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        ++n_checks;                                              \
        if (!(cond)) {                                           \
            ++n_failed;                                          \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
        }                                                        \
    } while (0)

// GGML_SYCL_BUFFER_BASE_ALIGNMENT: gallocr's choice of free blocks depends on it
static size_t sycl_alignment(ggml_backend_buffer_type_t) {
    return 128;
}

struct host_alloc {
    ggml_backend_buffer_type buft;
    ggml_gallocr_t           galloc = nullptr;
    // leaves of a no_alloc model have a buffer and no address; gallocr needs an address for their views
    uintptr_t                fake   = uintptr_t(1) << 46;

    host_alloc() {
        buft                     = *ggml_backend_cpu_buffer_type();
        buft.iface.get_alignment = sycl_alignment;
        galloc                   = ggml_gallocr_new(&buft);
    }

    ~host_alloc() { ggml_gallocr_free(galloc); }

    void place_leaf(ggml_tensor * t) {
        if (!t) {
            return;
        }
        if (t->view_src) {
            place_leaf(t->view_src);
        } else if (t->buffer && !t->data) {
            t->data = reinterpret_cast<void *>(fake);
            fake += uintptr_t(1) << 32;
        }
    }

    bool alloc(ggml_cgraph * graph) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_tensor * node = ggml_graph_node(graph, i);
            for (ggml_tensor * src : node->src) {
                place_leaf(src);
            }
            place_leaf(node->view_src);
        }
        return ggml_gallocr_alloc_graph(galloc, graph);
    }
};

// ---- the drafter graph --------------------------------------------------------------------------------------------

static constexpr int     n_layer   = 5;
static constexpr int64_t n_embd    = 6656;
static constexpr int64_t n_ff      = 19968;
static constexpr int     n_vocab   = 202048;
static constexpr int     group     = 16;
static constexpr int     block_max = 16;

static llama_model * load_drafter() {
    ggml_init_params params = { 64 * 1024 * 1024, nullptr, /*no_alloc*/ true };
    ggml_context_ptr ctx(ggml_init(params));
    gguf_context_ptr gguf(gguf_init_empty());
    gguf_context *   g = gguf.get();

    gguf_set_val_str(g, "general.architecture", "dflash");
    gguf_set_val_u32(g, "dflash.vocab_size", n_vocab);
    gguf_set_val_u32(g, "dflash.context_length", 1048576);
    gguf_set_val_u32(g, "dflash.embedding_length", n_embd);
    gguf_set_val_u32(g, "dflash.feed_forward_length", n_ff);
    gguf_set_val_u32(g, "dflash.block_count", n_layer);
    gguf_set_val_u32(g, "dflash.attention.head_count", 32);
    gguf_set_val_u32(g, "dflash.attention.head_count_kv", 8);
    gguf_set_val_u32(g, "dflash.attention.key_length", 128);
    gguf_set_val_u32(g, "dflash.attention.value_length", 128);
    gguf_set_val_bool(g, "dflash.attention.causal", false);
    gguf_set_val_f32(g, "dflash.rope.freq_base", 500000.0f);
    gguf_set_val_f32(g, "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g, "dflash.attention.sliding_window", 2048);
    const bool pattern[n_layer] = { true, true, true, true, true };
    gguf_set_arr_data(g, "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, pattern, n_layer);
    const int32_t target_layers[] = { 2, 14, 26, 38, 50 };
    gguf_set_arr_data(g, "dflash.target_layers", GGUF_TYPE_INT32, target_layers, 5);
    gguf_set_val_u32(g, "dflash.block_size", block_max);
    gguf_set_val_u32(g, "dflash.conv_kernel_size", 2);
    gguf_set_val_u32(g, "dflash.conv_group_size", group);
    gguf_set_val_u32(g, "dflash.selector_rank", 256);
    gguf_set_val_u32(g, "dflash.selector_top_k", 16);

    std::vector<std::string>  names(n_vocab);
    std::vector<const char *> list(n_vocab);
    std::vector<float>        scores(n_vocab, 0.0f);
    for (int i = 0; i < n_vocab; ++i) {
        names[i] = "tok_" + std::to_string(i);
        list[i]  = names[i].c_str();
    }
    gguf_set_val_str(g, "tokenizer.ggml.model", "test");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", list.data(), n_vocab);
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.mask_token_id", 201818);

    const auto add = [&](const std::string & name, ggml_type type, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) {
        const int64_t ne[3] = { ne0, ne1, ne2 };
        ggml_tensor * t     = ggml_new_tensor(ctx.get(), type, ne2 > 1 ? 3 : ne1 > 1 ? 2 : 1, ne);
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };

    // the drafter's own embedding and head (the file's are the target's), so the context needs no target
    add("token_embd.weight", GGML_TYPE_Q4_0, n_embd, n_vocab);
    add("output.weight", GGML_TYPE_Q4_0, n_embd, n_vocab);
    add("fc.weight", GGML_TYPE_Q4_0, 5 * n_embd, n_embd);
    add("enc.output_norm.weight", GGML_TYPE_F32, n_embd);
    add("output_norm.weight", GGML_TYPE_F32, n_embd);
    add("selector_predecessor.weight", GGML_TYPE_Q4_0, 256, n_vocab);
    add("selector_successor.weight", GGML_TYPE_Q4_0, 256, n_vocab);
    add("selector_hidden.weight", GGML_TYPE_Q4_0, n_embd, 256);
    for (int il = 0; il < n_layer; ++il) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        add(blk + "attn_norm.weight", GGML_TYPE_F32, n_embd);
        add(blk + "attn_q.weight", GGML_TYPE_Q4_0, n_embd, 4096);
        add(blk + "attn_k.weight", GGML_TYPE_Q4_0, n_embd, 1024);
        add(blk + "attn_v.weight", GGML_TYPE_Q4_0, n_embd, 1024);
        add(blk + "attn_output.weight", GGML_TYPE_Q4_0, 4096, n_embd);
        add(blk + "attn_q_norm.weight", GGML_TYPE_F32, 128);
        add(blk + "attn_k_norm.weight", GGML_TYPE_F32, 128);
        add(blk + "ffn_norm.weight", GGML_TYPE_F32, n_embd);
        add(blk + "ffn_gate.weight", GGML_TYPE_Q4_0, n_embd, n_ff);
        add(blk + "ffn_up.weight", GGML_TYPE_Q4_0, n_embd, n_ff);
        add(blk + "ffn_down.weight", GGML_TYPE_Q4_0, n_ff, n_embd);
        for (const char * side : { "attn", "ffn" }) {
            add(blk + side + "_conv_base", GGML_TYPE_F32, n_embd, 2, 2);
            add(blk + side + "_conv_proj.weight", GGML_TYPE_Q4_0, n_embd, 2 * 2 * (n_embd / group));
        }
    }

    static ggml_backend_dev_t no_devices[] = { nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.devices            = no_devices;
    mparams.n_gpu_layers       = 0;
    mparams.load_mode          = LLAMA_LOAD_MODE_NONE;
    mparams.no_alloc           = true;

    // The variant is chosen by which tensors exist, and llama_model_init_from_user() registers none, so the drafter
    // goes through a file: the header alone, extended sparsely to the length its tensor offsets ask for.
    const std::string path = "test-sycl-dflash-conv-plan.gguf";
    if (!gguf_write_to_file(g, path.c_str(), /*only_meta*/ true)) {
        return nullptr;
    }
    size_t size = gguf_get_meta_size(g);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        size += GGML_PAD(gguf_get_tensor_size(g, i), gguf_get_alignment(g));
    }
    std::filesystem::resize_file(path, size);
    llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    std::remove(path.c_str());
    return model;
}

static void check_drafter_graph(llama_model * model, uint32_t n_ctx, uint32_t n_tokens, uint32_t n_seqs) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx                = n_ctx;
    cparams.n_batch              = 512;
    cparams.n_ubatch             = 512;
    cparams.n_seq_max            = n_seqs;
    cparams.kv_unified           = true;
    cparams.flash_attn_type      = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr lctx(llama_init_from_model(model, cparams));
    CHECK(lctx != nullptr, "no context for n_ctx %u", n_ctx);
    if (!lctx) {
        return;
    }

    llama_memory_context_ptr mctx  = llama_get_memory(lctx.get())->init_full();
    ggml_cgraph *            graph = lctx->graph_reserve(n_tokens, n_seqs, n_tokens, mctx.get(), /*split_only*/ true);
    CHECK(graph != nullptr, "no graph");
    if (!graph) {
        return;
    }
    host_alloc alloc;
    CHECK(alloc.alloc(graph), "gallocr failed");

    // The second tap's PAD reads a view of all rows of a block but the last, which has gaps between two blocks.
    // A PAD the backend refuses goes to the CPU and cuts its chain in two before the graph walk sees it.
    int strided = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_PAD) {
            continue;
        }
        strided += !ggml_is_contiguous(node->src[0]);
        CHECK(ggml_sycl_pad_supported(node), "rows %u slots %u: PAD %s is refused", n_tokens, n_seqs, node->name);
    }
    // one block has no gap, whatever its stride says, so only two slots or more make such a view
    CHECK(strided == (n_seqs > 1 ? 4 * n_layer : 0), "rows %u slots %u: %d PADs read a source with gaps", n_tokens,
          n_seqs, strided);

    const int64_t block    = n_tokens / n_seqs;
    int           chains   = 0;
    int           admitted = 0;
    int           overlaps = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_sycl_dflash_conv c{};
        if (!ggml_sycl_dflash_conv_match(graph, i, c)) {
            continue;
        }
        ++chains;
        CHECK(c.cols == n_embd && c.group_size == group && c.kernel == 2 && c.rows == n_tokens && c.block_size == block,
              "chain %d: cols %lld group %lld kernel %lld rows %lld block %lld", chains, (long long) c.cols,
              (long long) c.group_size, (long long) c.kernel, (long long) c.rows, (long long) c.block_size);
        CHECK(c.n_taps == (block < 2 ? 1 : 2), "chain %d has %d taps", chains, c.n_taps);
        // sides in the order the layer runs them: attention in and out, FFN in and out
        const int side = (chains - 1) % 2;
        CHECK(c.coeff_offset == side * 2 * c.groups && c.base_offset == side * 2 * c.cols,
              "chain %d: coefficient offset %lld, base offset %lld for side %d", chains, (long long) c.coeff_offset,
              (long long) c.base_offset, side);
        const bool keeps_add = ggml_sycl_dflash_conv_leaves_add(graph, c);
        CHECK(!keeps_add, "chain %d: this drafter has no post norms, so no conv result feeds a norm", chains);
        // with one row, the two "out" results feed a residual ADD of one row, which the walk runs as a MUL + ADD
        const bool feeds = ggml_sycl_dflash_conv_feeds_mul_add(graph, c);
        CHECK(feeds == (n_tokens == 1 && side == 1), "rows %u chain %d: feeds a MUL + ADD pair: %d", n_tokens, chains,
              (int) feeds);
        // At one row per block gallocr computes the one-tap product in place over the hidden rows, and the site
        // declines. The draft call has a whole block of rows, where no output may lie over an input.
        const ggml_tensor * over   = nullptr;
        const auto          reason = ggml_sycl_dflash_conv_decide(graph, c, keeps_add, &over);
        admitted += reason == GGML_SYCL_DFLASH_CONV_ADMIT;
        overlaps += reason == GGML_SYCL_DFLASH_CONV_OVERLAP;
        CHECK(ggml_sycl_dflash_conv_decline_expected(c) == (block < 2), "rows %u chain %d: a decline is expected: %d",
              n_tokens, chains, (int) ggml_sycl_dflash_conv_decline_expected(c));
        CHECK(over == (block < 2 ? c.hidden : nullptr),
              "n_ctx %u rows %u chain %d: the output %s lies over %s (hidden %s, coefficients %s)", n_ctx, n_tokens,
              chains, c.result->name, over ? over->name : "nothing", c.hidden->name, c.dynamic->name);
        i = c.last;
    }
    // the host time one walk spends in the match, the shortest of many: the walk asks at every node that could start one
    int64_t shortest = INT64_MAX;
    for (int repeat = 0; repeat < 200; ++repeat) {
        int           found = 0;
        const int64_t start = ggml_time_us();
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_sycl_dflash_conv c{};
            if (ggml_sycl_dflash_conv_match(graph, i, c)) {
                ++found;
                i = c.last;
            }
        }
        shortest = std::min(shortest, ggml_time_us() - start);
        CHECK(found == chains, "a repeated walk found %d chains, not %d", found, chains);
    }
    printf("match time: n_ctx %4u, rows %2u, slots %u: %lld us a walk\n", n_ctx, n_tokens, n_seqs,
           (long long) shortest);
    printf("drafter graph: n_ctx %4u, rows %2u, slots %u: %d chains, %d admitted, %d over an input (%d nodes)\n", n_ctx,
           n_tokens, n_seqs, chains, admitted, overlaps, ggml_graph_n_nodes(graph));
    CHECK(admitted == (block < 2 ? 0 : 4 * n_layer) && overlaps == (block < 2 ? 4 * n_layer : 0),
          "n_ctx %u rows %u slots %u: %d admitted and %d over an input", n_ctx, n_tokens, n_seqs, admitted, overlaps);
    CHECK(chains == 4 * n_layer, "n_ctx %u rows %u slots %u: %d chains, want %d", n_ctx, n_tokens, n_seqs, chains,
          4 * n_layer);
}

// ---- PAD ----------------------------------------------------------------------------------------------------------

// The SYCL PAD's indexing, run here as its kernel runs it, against the CPU backend's PAD: a contiguous source, views
// with gaps between rows, planes and volumes, and the drafter's second tap over two blocks. Then what it must refuse.
static void check_pad() {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    for (const auto & c : dflash_pad_cases) {
        ggml_init_params params = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, /*no_alloc*/ true };
        ggml_context_ptr ctx(ggml_init(params));
        const dflash_pad_graph built  = dflash_pad_build(ctx.get(), c);
        ggml_tensor *          parent = built.parent;
        ggml_tensor *          view   = built.view;
        ggml_tensor *          out    = built.out;
        ggml_cgraph *          gf     = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        CHECK(buf != nullptr, "%s: no buffer", c.name);
        if (!buf) {
            continue;
        }
        float * values = static_cast<float *>(parent->data);
        for (int64_t i = 0; i < ggml_nelements(parent); ++i) {
            values[i] = float(i + 1);
        }
        CHECK(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS, "%s: compute", c.name);
        CHECK(ggml_sycl_pad_supported(out), "%s: refused", c.name);

        const ggml_sycl_pad_source source = ggml_sycl_pad_source_of(out, view->data);
        const float *              want   = static_cast<const float *>(out->data);
        int64_t                    differ = 0;
        int64_t                    i      = 0;
        for (int64_t i3 = 0; i3 < out->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < out->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < out->ne[1]; ++i1) {
                    for (int64_t i0 = 0; i0 < out->ne[0]; ++i0, ++i) {
                        const float got = source.at(i0, i1, i2, i3);
                        differ += std::memcmp(&got, &want[i], sizeof(float)) != 0;
                    }
                }
            }
        }
        CHECK(differ == 0, "%s: %lld of %lld elements differ from the CPU backend", c.name, (long long) differ,
              (long long) i);
    }

    ggml_init_params params = { ggml_tensor_overhead() * 8, nullptr, /*no_alloc*/ true };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor *    f32 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4);
    ggml_tensor *    i32 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 8, 4);
    CHECK(!ggml_sycl_pad_supported(ggml_pad_ext_circular(ctx.get(), f32, 1, 0, 0, 0, 0, 0, 0, 0)), "circular");
    CHECK(!ggml_sycl_pad_supported(ggml_pad(ctx.get(), ggml_transpose(ctx.get(), f32), 1, 0, 0, 0)),
          "a source whose rows are not contiguous");
    CHECK(!ggml_sycl_pad_supported(ggml_pad(ctx.get(), i32, 1, 0, 0, 0)), "a type other than F32");
}

// ---- the chain alone ----------------------------------------------------------------------------------------------

enum around {
    AROUND_PLAIN,
    AROUND_NORM_AFTER,    // the result feeds an RMS_NORM
    AROUND_ADD_AFTER,     // the result feeds an ADD of a row vector
    AROUND_COEFFS_FIRST,  // the coefficient copy is ordered before the hidden rows are computed
};

struct alone {
    ggml_context_ptr ctx;
    ggml_cgraph *    graph = nullptr;
    host_alloc       alloc;
    ggml_tensor *    base    = nullptr;
    ggml_tensor *    dynamic = nullptr;
    ggml_tensor *    result  = nullptr;

    int                   chains = 0;
    ggml_sycl_dflash_conv conv{};

    alone(int64_t           n_blocks,
          int64_t           block,
          int               side,
          dflash_conv_break broken = DFLASH_CONV_WHOLE,
          around            where  = AROUND_PLAIN,
          int64_t           kernel = 2) {
        const int64_t cols = 64;
        const int64_t g    = 16;
        const int64_t rows = n_blocks * block;

        ggml_init_params params = { 4 * 1024 * 1024, nullptr, /*no_alloc*/ true };
        ctx.reset(ggml_init(params));
        graph = ggml_new_graph(ctx.get());

        ggml_tensor * x    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, cols, rows);
        ggml_tensor * proj = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, cols, 2 * kernel * cols / g);
        base               = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, cols, kernel, 2);
        ggml_set_input(x);
        ggml_set_input(proj);
        ggml_set_input(base);

        ggml_tensor * hidden = ggml_scale(ctx.get(), x, 2.0f);
        dynamic              = ggml_mul_mat(ctx.get(), proj, where == AROUND_COEFFS_FIRST ? x : hidden);

        const dflash_conv_graph built = dflash_conv_build(ctx.get(), hidden, dynamic, base, side, n_blocks, g, broken);
        result                        = built.result;
        ggml_tensor * out             = result;
        if (where == AROUND_NORM_AFTER) {
            out = ggml_rms_norm(ctx.get(), result, 1e-5f);
        } else if (where == AROUND_ADD_AFTER) {
            ggml_tensor * vec = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, cols);
            ggml_set_input(vec);
            out = ggml_add(ctx.get(), result, vec);
        }
        ggml_set_output(out);
        // The weight and the coefficients outlive the chain here. The real weight is in a buffer of its own, and gallocr
        // may give a result the place of either (seen over the coefficients at 3 blocks of 2 rows); check_followers()
        // holds that the overlap check sees it.
        ggml_set_output(base);
        ggml_set_output(dynamic);
        if (where == AROUND_COEFFS_FIRST) {
            ggml_build_forward_expand(graph, built.coeff_copy);
        }
        ggml_build_forward_expand(graph, out);
        if (built.extra) {
            ggml_set_output(built.extra);
            ggml_build_forward_expand(graph, built.extra);
        }
        CHECK(alloc.alloc(graph), "gallocr failed");

        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_sycl_dflash_conv c{};
            if (ggml_sycl_dflash_conv_match(graph, i, c)) {
                ++chains;
                conv = c;
                i    = c.last;
            }
        }
    }
};

static void check_shapes() {
    for (int64_t n_blocks : { 1, 2, 3 }) {
        for (int64_t block : { 1, 2, 8 }) {
            for (int side : { 0, 1 }) {
                alone a(n_blocks, block, side);
                CHECK(a.chains == 1, "blocks %lld of %lld side %d: %d chains", (long long) n_blocks, (long long) block,
                      side, a.chains);
                if (a.chains != 1) {
                    continue;
                }
                const ggml_sycl_dflash_conv & c = a.conv;
                CHECK(c.n_taps == (block < 2 ? 1 : 2), "block %lld: %d taps", (long long) block, c.n_taps);
                CHECK(c.block_size == block && c.rows == n_blocks * block && c.cols == 64 && c.group_size == 16 &&
                          c.groups == 4 && c.kernel == 2,
                      "shape of blocks %lld of %lld", (long long) n_blocks, (long long) block);
                CHECK(c.coeff_offset == side * 8 && c.base_offset == side * 128, "offsets %lld %lld of side %d",
                      (long long) c.coeff_offset, (long long) c.base_offset, side);
                CHECK(c.dynamic == a.dynamic && c.base == a.base && c.result == a.result, "the chain's ends");
                CHECK(!ggml_sycl_dflash_conv_leaves_add(a.graph, c), "nothing follows the result");
                // with one tap gallocr computes the product in place over the hidden rows, and the site declines
                const ggml_tensor * over = ggml_sycl_dflash_conv_overlap(c, false);
                CHECK(over == (block < 2 ? c.hidden : nullptr), "blocks %lld of %lld side %d: the result lies over %s",
                      (long long) n_blocks, (long long) block, side, over ? over->name : "nothing");
            }
        }
    }
    // a three-tap kernel with three rows to reach back over is not this kernel's chain
    CHECK(alone(1, 8, 0, DFLASH_CONV_WHOLE, AROUND_PLAIN, 3).chains == 0, "three taps matched");
    // three taps declared and only one row in a block: the builder reads one tap, and so does the match
    CHECK(alone(2, 1, 0, DFLASH_CONV_WHOLE, AROUND_PLAIN, 3).chains == 1, "one tap of three did not match");
}

static void check_near_misses() {
    const struct {
        dflash_conv_break broken;
        const char *      name;
    } cases[] = {
        { DFLASH_CONV_SECOND_READER_WALL, "a second reader of the tap weights"         },
        { DFLASH_CONV_SECOND_READER_TERM, "a second reader of a product"               },
        { DFLASH_CONV_SECOND_READER_CONT, "a second reader of the coefficient copy"    },
        { DFLASH_CONV_REGROUPED,          "a wrong group size"                         },
        { DFLASH_CONV_PAIRED_COEFFS,      "coefficients repeated two at a time"        },
        { DFLASH_CONV_STRIDED_COEFFS,     "a coefficient view with another stride"     },
        { DFLASH_CONV_PAD_AFTER,          "a second tap padded after the rows"         },
        { DFLASH_CONV_SAME_TAP,           "both taps reading the first tap's weights"  },
        { DFLASH_CONV_WEIGHT_FIRST,       "the weights as the products' first operand" },
    };

    for (const auto & c : cases) {
        for (int side : { 0, 1 }) {
            CHECK(alone(1, 8, side, c.broken).chains == 0, "%s matched (side %d)", c.name, side);
        }
    }
    {
        // the reader is outside the graph the walk sees: a scheduler's split shares the whole graph's use counts
        alone a(1, 8, 0, DFLASH_CONV_SECOND_READER_WALL);
        int   last = 0;
        while (last < ggml_graph_n_nodes(a.graph) && ggml_graph_node(a.graph, last) != a.result) {
            ++last;
        }
        ggml_cgraph split = ggml_graph_view(a.graph, 0, last + 1);
        int         found = 0;
        for (int i = 0; i < ggml_graph_n_nodes(&split); ++i) {
            ggml_sycl_dflash_conv c{};
            found += ggml_sycl_dflash_conv_match(&split, i, c);
        }
        CHECK(found == 0, "a chain whose tap weights a later split reads matched");
    }
    // what computes the hidden rows lands inside the chain: the builder's order with the weights first did that
    CHECK(alone(1, 8, 0, DFLASH_CONV_WHOLE, AROUND_COEFFS_FIRST).chains == 0,
          "a chain with a node of another computation inside it matched");
}

static void check_followers() {
    {
        // An output that shares one byte with any input is reported, and one that only touches it is not. The check
        // compares addresses and reads nothing, so the tensors get made-up places far apart.
        alone a(1, 8, 0);
        CHECK(a.chains == 1, "no chain");
        if (a.chains == 1) {
            ggml_tensor * const tensors[] = { a.conv.hidden, a.conv.dynamic, a.conv.base, a.conv.result };
            void *              data[4];
            for (int i = 0; i < 4; ++i) {
                data[i]          = tensors[i]->data;
                tensors[i]->data = reinterpret_cast<void *>((uintptr_t(1) << 40) + uintptr_t(i) * (1 << 20));
            }
            ggml_tensor * const out = a.conv.result;
            for (int i = 0; i < 3; ++i) {
                const ggml_tensor * const input = tensors[i];
                char * const              at    = static_cast<char *>(input->data);
                const auto                over  = [&](char * place) {
                    out->data = place;
                    return ggml_sycl_dflash_conv_overlap(a.conv, false);
                };
                CHECK(over(at) == input, "an output at %s was not reported", input->name);
                CHECK(over(at + ggml_nbytes(input) - 1) == input, "an output over the last byte of %s", input->name);
                CHECK(over(at - ggml_nbytes(out) + 1) == input, "an output ending in the first byte of %s",
                      input->name);
                CHECK(over(at + ggml_nbytes(input)) == nullptr, "an output right after %s was reported", input->name);
                CHECK(over(at - ggml_nbytes(out)) == nullptr, "an output right before %s was reported", input->name);
            }
            for (int i = 0; i < 4; ++i) {
                tensors[i]->data = data[i];
            }
        }
    }
    {
        alone a(1, 8, 1, DFLASH_CONV_WHOLE, AROUND_NORM_AFTER);
        CHECK(a.chains == 1 && ggml_sycl_dflash_conv_leaves_add(a.graph, a.conv),
              "a result that feeds an RMS_NORM must leave its ADD to the walk");
        CHECK(ggml_sycl_dflash_conv_overlap(a.conv, true) == nullptr, "a product lies over an input");
    }
    {
        // one tap: nothing to leave
        alone a(1, 1, 1, DFLASH_CONV_WHOLE, AROUND_NORM_AFTER);
        CHECK(a.chains == 1 && !ggml_sycl_dflash_conv_leaves_add(a.graph, a.conv), "one tap has no ADD to leave");
    }
    {
        alone a(1, 1, 0, DFLASH_CONV_WHOLE, AROUND_ADD_AFTER);
        CHECK(a.chains == 1 && ggml_sycl_dflash_conv_feeds_mul_add(a.graph, a.conv),
              "one row, one tap, then an ADD: the walk's MUL + ADD pair");
        alone b(2, 1, 0, DFLASH_CONV_WHOLE, AROUND_ADD_AFTER);
        CHECK(b.chains == 1 && !ggml_sycl_dflash_conv_feeds_mul_add(b.graph, b.conv), "two rows are not a row vector");
    }
    {
        // the overlap check names the input it finds, in place included
        alone      a(1, 8, 1);
        const bool two_taps = a.chains == 1 && a.conv.term[1];
        CHECK(two_taps, "no chain of two taps");
        if (two_taps) {
            a.conv.result->data = a.conv.dynamic->data;
            CHECK(ggml_sycl_dflash_conv_overlap(a.conv, false) == a.conv.dynamic, "overlap with the coefficients");
            a.conv.result->data = static_cast<char *>(a.conv.hidden->data) + ggml_nbytes(a.conv.hidden) - 4;
            CHECK(ggml_sycl_dflash_conv_overlap(a.conv, false) == a.conv.hidden, "overlap with the last hidden value");
            a.conv.term[1]->data = a.conv.hidden->data;
            CHECK(ggml_sycl_dflash_conv_overlap(a.conv, true) == a.conv.hidden, "overlap of the second product");
        }
    }
}

int main() {
    ggml_backend_load_all();
    llama_log_set(
        [](ggml_log_level level, const char * text, void *) {
            if (level >= GGML_LOG_LEVEL_ERROR && level != GGML_LOG_LEVEL_CONT) {
                fputs(text, stderr);
            }
        },
        nullptr);

    check_shapes();
    check_near_misses();
    check_followers();
    check_pad();

    llama_model_ptr model(load_drafter());
    CHECK(model != nullptr, "the synthetic drafter did not load");
    if (model) {
        // the server's draft call is one slot and 8 rows; then the longest block, short ones, more slots, and a
        // context with less history in front of the block
        check_drafter_graph(model.get(), 4096, 8, 1);
        check_drafter_graph(model.get(), 4096, 16, 1);
        check_drafter_graph(model.get(), 4096, 2, 1);
        check_drafter_graph(model.get(), 4096, 1, 1);
        check_drafter_graph(model.get(), 512, 8, 1);
        check_drafter_graph(model.get(), 4096, 16, 2);
        check_drafter_graph(model.get(), 4096, 32, 4);
    }

    printf("test-sycl-dflash-conv-plan: %d checks, %d failed\n", n_checks, n_failed);
    return n_failed == 0 ? 0 : 1;
}
