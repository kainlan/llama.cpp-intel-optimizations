// A draft that reads its target (a DFlash or EAGLE-3 draft without its own token embedding or output) cannot have a
// context before the target is loaded, so the draft announcement measures its weights and context memory without one
// (common_measure_model_memory, llama.cpp-wr5u). The draft GGUFs are written here (32 wide, one layer), so no model
// file is needed. Without arguments only the CPU is used, and the ctest registration pins
// ONEAPI_DEVICE_SELECTOR=opencl:cpu, so no GPU is touched: the backend registers no SYCL device under that selector, so
// what one binds is given to the figure rule (common_measure_memory_figure) as values here.
//
// --sycl measures the same drafts on a real SYCL device, so the figure rule reads the buffer types that device binds. A
// no_alloc load allocates no weight. Registered apart (test-llama-draft-memory-sycl), pinned to level_zero:0; it exits
// 77 without a SYCL device.

#include "../src/llama-ext.h"
#include "common.h"
#include "fit.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "test-skip.h"

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int n_failed = 0;

#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); \
            n_failed++;                                                  \
        }                                                                \
    } while (0)

static const int64_t n_embd  = 32;  // a quantized K or V row is 32 wide
static const int64_t n_head  = 2;
static const int64_t n_ff    = 32;
static const int64_t n_vocab = 32;

// a DFlash draft of one layer; self_contained adds the token embedding and the output, so it needs no target
static bool write_draft(const char * path, bool self_contained) {
    ggml_init_params params_ggml = {
        /*.mem_size   =*/ 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx  = ggml_init(params_ggml);
    gguf_context * gguf = gguf_init_empty();

    gguf_set_val_str(gguf, "general.architecture", "dflash");
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "none");
    gguf_set_val_u32(gguf, "dflash.vocab_size", n_vocab);
    gguf_set_val_u32(gguf, "dflash.context_length", 4096);
    gguf_set_val_u32(gguf, "dflash.embedding_length", n_embd);
    gguf_set_val_u32(gguf, "dflash.feed_forward_length", n_ff);
    gguf_set_val_u32(gguf, "dflash.block_count", 1);
    gguf_set_val_u32(gguf, "dflash.attention.head_count", n_head);
    gguf_set_val_f32(gguf, "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    const int32_t target_layers[] = { 1 };
    gguf_set_arr_data(gguf, "dflash.target_layers", GGUF_TYPE_INT32, target_layers, 1);

    // ne1 == 0 is a vector
    const auto add = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t =
            ne1 == 0 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(gguf, t);
    };

    add("fc.weight", n_embd, n_embd);
    add("enc.output_norm.weight", n_embd, 0);
    add("output_norm.weight", n_embd, 0);
    add("blk.0.attn_norm.weight", n_embd, 0);
    add("blk.0.attn_q.weight", n_embd, n_embd);
    add("blk.0.attn_k.weight", n_embd, n_embd);
    add("blk.0.attn_v.weight", n_embd, n_embd);
    add("blk.0.attn_output.weight", n_embd, n_embd);
    add("blk.0.ffn_norm.weight", n_embd, 0);
    add("blk.0.ffn_gate.weight", n_embd, n_ff);
    add("blk.0.ffn_down.weight", n_ff, n_embd);
    add("blk.0.ffn_up.weight", n_embd, n_ff);
    if (self_contained) {
        add("token_embd.weight", n_embd, n_vocab);
        add("output.weight", n_embd, n_vocab);
    }

    const bool ok = gguf_write_to_file(gguf, path, false);
    gguf_free(gguf);
    ggml_free(ctx);
    return ok;
}

// a load on the CPU: an empty device list
static llama_model_params draft_mparams(bool no_alloc) {
    static ggml_backend_dev_t no_devices[] = { nullptr };
    llama_model_params        mparams      = llama_model_default_params();
    mparams.devices                        = no_devices;
    mparams.n_gpu_layers                   = 0;
    mparams.no_alloc                       = no_alloc;
    mparams.load_mode                      = LLAMA_LOAD_MODE_NONE;
    return mparams;
}

static llama_context_params draft_cparams(uint32_t n_ctx, uint32_t n_seq_max, bool kv_unified) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx                = n_ctx;
    cparams.n_seq_max            = n_seq_max;
    cparams.kv_unified           = kv_unified;
    return cparams;
}

static size_t sum(const std::vector<size_t> & bytes) {
    size_t total = 0;
    for (const size_t b : bytes) {
        total += b;
    }
    return total;
}

// the bytes common_measure_model_memory gives, 0 after a throw (the reason is printed)
static size_t measure(const char *                      path,
                      const llama_context_params &      cparams,
                      std::vector<ggml_backend_dev_t> & devs,
                      std::vector<size_t> &             bytes) {
    const llama_model_params mparams = draft_mparams(false);
    try {
        bytes = common_measure_model_memory({ path }, &mparams, &cparams, devs, GGML_LOG_LEVEL_ERROR);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "measure of %s threw: %s\n", path, e.what());
        return 0;
    }
    return sum(bytes);
}

// the model and context bytes of llama_model_measure_memory_breakdown, and the context share alone
static bool measure_breakdown(const char *                 path,
                              const llama_context_params & cparams,
                              size_t &                     total,
                              size_t &                     context) {
    llama_model_ptr model(llama_model_load_from_file(path, draft_mparams(true)));
    if (!model) {
        return false;
    }
    total   = 0;
    context = 0;
    for (const auto & [buft, mb] : llama_model_measure_memory_breakdown(model.get(), cparams)) {
        total += mb.model + mb.context;
        context += mb.context;
    }
    return true;
}

// the model and context bytes of a real no_alloc context, 0 if there is none
static size_t context_bytes(const char * path, const llama_context_params & cparams) {
    llama_model_ptr model(llama_model_load_from_file(path, draft_mparams(true)));
    if (!model) {
        return 0;
    }
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    if (!ctx) {
        return 0;
    }
    size_t total = 0;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx.get())) {
        total += mb.model + mb.context;
    }
    return total;
}

// Which figure a buffer type's bytes count in. The buffer types are what the rule reads of them: whether the host sees
// them and which device they belong to. The devices are only compared, so they need not exist.
static void test_memory_figure() {
    const auto dev = [](uintptr_t id) {
        return reinterpret_cast<ggml_backend_dev_t>(id);
    };
    const ggml_backend_dev_t gpu    = dev(0x10);
    const ggml_backend_dev_t second = dev(0x20);
    const ggml_backend_dev_t cpu    = dev(0x30);
    const ggml_backend_dev_t other  = dev(0x40);

    const std::vector<ggml_backend_dev_t> devs = { gpu, second };
    const int                             host = 2;

    struct buffer_type {
        bool               is_host;
        ggml_backend_dev_t device;
    };

    const buffer_type sycl_mapped = { true, gpu };   // SYCL_Mapped and SYCL_Host: a weight the card holds
    const buffer_type device      = { false, gpu };  // the device's own
    const buffer_type kv_host     = { true, gpu };   // SYCL_KV_Host
    const buffer_type cpu_mapped  = { true, cpu };   // CPU and CPU_Mapped
    const buffer_type cpu_repack  = { false, cpu };  // CPU_REPACK says it is not host memory

    const auto figure = [&](bool weights, const buffer_type & buft) {
        return common_measure_memory_figure(weights, buft.is_host, buft.device, devs, cpu);
    };

    CHECK(figure(true, sycl_mapped) == 0);
    CHECK(figure(true, { true, second }) == 1);
    CHECK(figure(true, device) == 0);
    CHECK(figure(false, device) == 0);
    CHECK(figure(false, kv_host) == host);
    CHECK(figure(false, { true, second }) == host);
    CHECK(figure(true, cpu_mapped) == host);
    CHECK(figure(false, cpu_mapped) == host);
    CHECK(figure(true, cpu_repack) == host);
    CHECK(figure(false, cpu_repack) == host);
    // a device the model does not use: host memory where the host sees it, else no figure
    CHECK(figure(true, { true, other }) == host);
    CHECK(figure(true, { false, other }) == -1);
    CHECK(figure(false, { false, other }) == -1);
}

static bool make_file(char * path) {
    const int fd = mkstemps(path, 5);
    if (fd < 0) {
        std::perror("mkstemps");
        return false;
    }
    close(fd);
    return true;
}

// the two drafts, one that reads its target and one with its own token embedding and output
static bool write_drafts(char * path_reading, char * path_own) {
    if (!make_file(path_reading) || !make_file(path_own) || !write_draft(path_reading, false) ||
        !write_draft(path_own, true)) {
        std::fprintf(stderr, "FAIL: could not write the draft GGUFs\n");
        return false;
    }
    return true;
}

static ggml_backend_dev_t sycl_gpu() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) {
            continue;  // a disabled device slot reads back as null
        }
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "SYCL") == 0) {
            return dev;
        }
    }
    return nullptr;
}

// weights and context memory of one measure with the card `gpu`, as the announcement gets them
struct card_figures {
    size_t card_weights = 0;
    size_t card_context = 0;
    size_t host_weights = 0;
    size_t host_context = 0;
};

static card_figures measure_on_card(const char * path, ggml_backend_dev_t gpu, int n_gpu_layers) {
    ggml_backend_dev_t devices[] = { gpu, nullptr };
    llama_model_params mparams   = llama_model_default_params();
    mparams.devices              = devices;
    mparams.n_gpu_layers         = n_gpu_layers;
    mparams.load_mode            = LLAMA_LOAD_MODE_NONE;

    const llama_context_params      cparams = draft_cparams(256, 1, false);
    std::vector<ggml_backend_dev_t> devs;
    std::vector<size_t>             context;
    card_figures                    figures;
    try {
        const std::vector<size_t> bytes = common_measure_model_memory({ path }, &mparams, &cparams, devs,
                                                                      GGML_LOG_LEVEL_ERROR, nullptr, nullptr, &context);
        CHECK(devs.size() == 1 && devs[0] == gpu && bytes.size() == 2 && context.size() == 2);
        if (bytes.size() == 2 && context.size() == 2) {
            figures = { bytes[0] - context[0], context[0], bytes[1] - context[1], context[1] };
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "measure of %s threw: %s\n", path, e.what());
        n_failed++;
    }
    std::fprintf(stderr, "n_gpu_layers %d: card weights %zu context %zu, host weights %zu context %zu\n", n_gpu_layers,
                 figures.card_weights, figures.card_context, figures.host_weights, figures.host_context);
    return figures;
}

// `bytes` is `raw` bytes of `n_tensors` tensors, each padded to the buffer type's alignment
static bool is_padded(size_t bytes, size_t raw, size_t n_tensors) {
    return bytes >= raw && bytes < raw + n_tensors * 512;
}

static int check_on_sycl_device() {
    const ggml_backend_dev_t gpu = sycl_gpu();
    if (gpu == nullptr) {
        std::fprintf(stderr, "SKIP: no SYCL GPU device\n");
        return LLAMA_TEST_EXIT_SKIP;
    }

    char path_reading[] = "/tmp/llama-draft-reading-XXXXXX.gguf";
    char path_own[]     = "/tmp/llama-draft-own-XXXXXX.gguf";
    if (!write_drafts(path_reading, path_own)) {
        return 1;
    }

    // the raw bytes of write_draft()'s F32 tensors: the block's 2 vectors and 7 matrices, the output layer's fc and 2
    // norms, and the vocabulary tables
    const size_t matrix = n_embd * n_embd * sizeof(float);
    const size_t vector = n_embd * sizeof(float);
    const size_t block  = 7 * matrix + 2 * vector;
    const size_t output = matrix + 2 * vector;
    const size_t vocab  = n_embd * n_vocab * sizeof(float);

    // every layer on the card: all weights and the context's KV count on it
    const card_figures all = measure_on_card(path_reading, gpu, 99);
    CHECK(is_padded(all.card_weights, block + output, 12) && all.host_weights == 0);
    CHECK(all.card_context > 0 && all.host_context == 0);

    // a draft with its own tables: the output table is on the card, the token table on the CPU as the load keeps it
    const card_figures own = measure_on_card(path_own, gpu, 99);
    CHECK(is_padded(own.card_weights, block + output + vocab, 13));
    CHECK(is_padded(own.host_weights, vocab, 1));

    // -ngl 1: the output layer on the card, the block and its KV on the CPU
    const card_figures cpu_block = measure_on_card(path_reading, gpu, 1);
    CHECK(is_padded(cpu_block.card_weights, output, 3));
    CHECK(is_padded(cpu_block.host_weights, block, 9));
    CHECK(cpu_block.card_context == 0 && cpu_block.host_context > 0);

    unlink(path_reading);
    unlink(path_own);
    return 0;
}

int main(int argc, char ** argv) {
    llama_backend_init();

    if (argc > 1) {
        if (argc != 2 || std::strcmp(argv[1], "--sycl") != 0) {
            std::fprintf(stderr, "usage: %s [--sycl]\n", argv[0]);
            return 1;
        }
        const int rc = check_on_sycl_device();
        llama_backend_free();
        if (rc != 0) {
            return rc;
        }
        std::fprintf(stderr, "%s (%d failed)\n", n_failed == 0 ? "PASS" : "FAIL", n_failed);
        return n_failed == 0 ? 0 : 1;
    }

    test_memory_figure();

    char path_reading[] = "/tmp/llama-draft-reading-XXXXXX.gguf";
    char path_own[]     = "/tmp/llama-draft-own-XXXXXX.gguf";
    if (!write_drafts(path_reading, path_own)) {
        return 1;
    }

    // the token embedding and the output of the self-contained draft, F32
    const size_t bytes_vocab = 2 * n_embd * n_vocab * sizeof(float);

    // the reading draft has no context of its own
    {
        llama_model_ptr model(llama_model_load_from_file(path_reading, draft_mparams(true)));
        CHECK(model != nullptr);
        if (model) {
            llama_context_ptr ctx(llama_init_from_model(model.get(), draft_cparams(256, 1, false)));
            CHECK(ctx == nullptr);
        }
    }

    // padded to 256, split among the sequences and rounded down to a multiple of their number
    const llama_context_params layouts[] = {
        draft_cparams(256, 1, false),
        draft_cparams(300, 1, false),
        draft_cparams(1000, 3, false),
        draft_cparams(1000, 2, true),
    };
    size_t context_first = 0;
    for (const llama_context_params & cparams : layouts) {
        std::fprintf(stderr, "layout: n_ctx %u, n_seq_max %u, kv_unified %d\n", cparams.n_ctx, cparams.n_seq_max,
                     (int) cparams.kv_unified);

        const size_t of_context = context_bytes(path_own, cparams);
        CHECK(of_context > 0);

        size_t total_own   = 0;
        size_t context_own = 0;
        CHECK(measure_breakdown(path_own, cparams, total_own, context_own));
        CHECK(total_own == of_context);
        CHECK(context_own > 0);

        size_t total_reading   = 0;
        size_t context_reading = 0;
        CHECK(measure_breakdown(path_reading, cparams, total_reading, context_reading));
        CHECK(context_reading == context_own);
        CHECK(total_reading + bytes_vocab == total_own);

        // what the announcement calls: one figure per device, then the host
        std::vector<ggml_backend_dev_t> devs;
        std::vector<size_t>             bytes;
        CHECK(measure(path_own, cparams, devs, bytes) == of_context);
        CHECK(measure(path_reading, cparams, devs, bytes) + bytes_vocab == of_context);
        CHECK(devs.empty() && bytes.size() == 1);

        // the context memory grows with the context
        if (context_first == 0) {
            context_first = context_own;
        } else {
            CHECK(context_own > context_first);
        }
    }

    // What the announcement measures of the draft model of a run's params. The planner that places a draft charges its
    // KV as F16 whatever type it is given (kv_layer_bytes_for_kind), so a draft with -ctkd q8_0 -ctvd q8_0 is announced
    // as large as with F16.
    {
        common_params params;
        params.speculative.draft.mparams.path = path_own;
        params.speculative.draft.devices      = { nullptr };
        params.speculative.draft.n_gpu_layers = 0;

        const llama_context_params cparams_tgt = draft_cparams(1000, 1, false);
        const auto                 announced   = [&]() {
            return common_draft_model_measure(params, draft_mparams(false), cparams_tgt, GGML_LOG_LEVEL_ERROR);
        };
        try {
            const common_draft_measure f16        = announced();
            params.speculative.draft.cache_type_k = GGML_TYPE_Q8_0;
            params.speculative.draft.cache_type_v = GGML_TYPE_Q8_0;
            const common_draft_measure q8         = announced();
            CHECK(sum(f16.bytes) > 0 && sum(q8.bytes) == sum(f16.bytes));
            CHECK(f16.n_layer == 1 && f16.n_weights == 14);

            // control: the two types do differ in a context of their own
            llama_context_params typed     = cparams_tgt;
            size_t               total_f16 = 0;
            size_t               total_q8  = 0;
            size_t               context   = 0;
            CHECK(measure_breakdown(path_own, typed, total_f16, context));
            typed.type_k = GGML_TYPE_Q8_0;
            typed.type_v = GGML_TYPE_Q8_0;
            CHECK(measure_breakdown(path_own, typed, total_q8, context));
            CHECK(total_q8 < total_f16);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "the announcement's measure threw: %s\n", e.what());
            n_failed++;
        }
    }

    // a failure names the error the load logged
    {
        const llama_model_params        mparams = draft_mparams(false);
        const llama_context_params      cparams = draft_cparams(256, 1, false);
        std::vector<ggml_backend_dev_t> devs;
        std::string                     what;
        try {
            common_measure_model_memory({ "/nonexistent/draft.gguf" }, &mparams, &cparams, devs, GGML_LOG_LEVEL_ERROR);
        } catch (const std::exception & e) {
            what = e.what();
        }
        CHECK(what.rfind("failed to load model: ", 0) == 0);
    }

    unlink(path_reading);
    unlink(path_own);
    llama_backend_free();

    std::fprintf(stderr, "%s (%d failed)\n", n_failed == 0 ? "PASS" : "FAIL", n_failed);
    return n_failed == 0 ? 0 : 1;
}
