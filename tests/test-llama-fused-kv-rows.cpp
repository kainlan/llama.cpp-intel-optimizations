// llama.cpp-gvfm: a unified KV cache attends through K/V row lists (ggml_flash_attn_ext_rows). A device that has no
// kernel for that op must not leave every attention layer on the CPU: llama_context switches the op off, and plain
// flash attention over the whole cache, with its mask, runs on the device.
//
// This runs resolve_fused_ops() as llama_context runs it, on tiny synthetic models and a fake "FAKE" GPU device whose
// kernels are the CPU's and which takes the row-list op only up to a chosen number of query rows. No GPU is used.
//
// The context probes the two shapes it runs the op at, one token for each sequence (decode) and a prompt-size batch,
// and keeps the op only if the device takes both. Checked here:
//   - a device without the op: off, as many graph splits and as many device bytes as with LLAMA_KV_ROWS_DISABLE=1 (the
//     probes leave nothing behind), and logits equal to a CPU-only context;
//   - a device with it: on;
//   - a device that takes it for decode only: off, with both facts recorded and printed;
//   - a device without plain flash attention either: on, the lists stay, and the log says why; with the plain kernel
//     for one shape or for one layer of two: off, and the log says what stays on the CPU;
//   - two slots may share KV cells with the op off too, and their logits are then those of slots with their own
//     copies; flash attention off and a graph with plain attention layers (DeepSeek V4) keep them apart;
//   - a placement landing (the KV in host memory): on, as before. The fake device has no capability query (llama_context
//     takes one only from the SYCL registry), so here the classifier's fallback calls a host K placement by itself; the
//     rule a backend with a query needs is checked by test-llama-fused-landing and its wiring by
//     test-llama-context-fused-landing-source.py;
//   - some layers on the CPU and some on the device: off without the kernel, and the same logits; on with it, although
//     op offload moves the CPU layer's attention to the device at a prompt's size;
//   - a k-pool model (Qwen4): unchanged, its row lists stay;
//   - LLAMA_KV_ROWS_DISABLE: nothing probed;
//   - NVFP4 K and V in host memory with the layers on the device: every rotation by a K or V matrix runs on the
//     device, and on the CPU in a CPU-only context;
//   - NVFP4 K and V in a device's own KV buffer type: the rotation matrices are not allocated in that type.

#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-context.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-model.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "test-tiny-model.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int n_failed = 0;

#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            n_failed++;                                                       \
            fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                                     \
            fprintf(stderr, "\n");                                            \
        }                                                                     \
    } while (0)

// ---- the fake device ------------------------------------------------------------------------------------------------

// the most query rows (over all streams) the fake device takes the row-list op with; -1: any number
static int64_t g_rows_max   = -1;
// the same for the plain op, over the whole cache
static int64_t g_plain_max  = -1;
// the K tensor of a layer the fake device has no plain kernel for, by its name; nullptr: none
static const char * g_plain_refused_layer = nullptr;
// bytes of the live buffers of the fake buffer type
static size_t  g_live_bytes = 0;

static ggml_backend_device      g_dev  = {};
static ggml_backend_reg         g_reg  = {};
static ggml_backend_buffer_type g_buft = {};

// a second registry entry, named as the SYCL one, that offers a buffer type of its own for KV cells. The device belongs
// to it while case_quantized_device_kv builds its cache. The registry keeps the name an entry was registered with, so
// g_reg cannot change its own.
static ggml_backend_reg         g_sycl_reg  = {};
static ggml_backend_buffer_type g_kv_buft   = {};
static int                      g_kv_allocs = 0;

static const char * fake_buft_name(ggml_backend_buffer_type_t buft) {
    return buft == &g_kv_buft ? "FAKE_KV" : "FAKE";
}

static void (*g_cpu_free_buffer)(ggml_backend_buffer_t) = nullptr;

static void fake_free_buffer(ggml_backend_buffer_t buffer) {
    g_live_bytes -= buffer->size;
    g_cpu_free_buffer(buffer);
}

// host memory that does not say so: the scheduler then treats it as a device's own memory
static ggml_backend_buffer_t fake_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (buffer != nullptr) {
        buffer->buft              = buft;
        g_cpu_free_buffer         = buffer->iface.free_buffer;
        buffer->iface.free_buffer = fake_free_buffer;
        g_live_bytes += buffer->size;
        g_kv_allocs += buft == &g_kv_buft;
    }
    return buffer;
}

static size_t fake_buft_alignment(ggml_backend_buffer_type_t) {
    return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
}

static size_t fake_buft_max_size(ggml_backend_buffer_type_t) {
    return ggml_backend_buft_get_max_size(ggml_backend_cpu_buffer_type());
}

static bool fake_buft_is_host(ggml_backend_buffer_type_t) {
    return false;
}

static const char * fake_backend_name(ggml_backend_t) {
    return "FAKE";
}

static void fake_backend_free(ggml_backend_t backend) {
    ggml_backend_free(static_cast<ggml_backend_t>(backend->context));
    delete backend;
}

static enum ggml_status fake_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    ggml_backend_t cpu = static_cast<ggml_backend_t>(backend->context);
    return cpu->iface.graph_compute(cpu, graph);
}

static const char * fake_dev_name(ggml_backend_dev_t) {
    return "FAKE";
}

static const char * fake_dev_description(ggml_backend_dev_t) {
    return "host test device";
}

static void fake_dev_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free  = size_t(1) << 36;
    *total = size_t(1) << 36;
}

static enum ggml_backend_dev_type fake_dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void fake_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props             = {};
    props->name        = fake_dev_name(dev);
    props->description = fake_dev_description(dev);
    props->type        = fake_dev_type(dev);
    fake_dev_memory(dev, &props->memory_free, &props->memory_total);
}

static ggml_backend_t fake_dev_init(ggml_backend_dev_t dev, const char *) {
    auto * backend               = new ggml_backend{};
    backend->iface.get_name      = fake_backend_name;
    backend->iface.free          = fake_backend_free;
    backend->iface.graph_compute = fake_graph_compute;
    backend->device              = dev;
    backend->context             = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    return backend;
}

static ggml_backend_buffer_type_t fake_dev_buft(ggml_backend_dev_t) {
    return &g_buft;
}

// the CPU's kernels, minus what SYCL lacks too: the k-pool's internal ops, and either form of flash attention past its
// limit of query rows
static bool fake_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    if (op->op == GGML_OP_CUSTOM) {
        return false;
    }
    if (op->op == GGML_OP_FLASH_ATTN_EXT) {
        const int64_t rows_max = op->src[5] != nullptr ? g_rows_max : g_plain_max;
        if (rows_max >= 0 && op->src[0]->ne[1] * op->src[0]->ne[3] > rows_max) {
            return false;
        }
    }
    // Matched on the name: after the split a copy stands in for the view of the KV tensor, and the landing is classified
    // on that node. Its name still holds the source's.
    if (op->op == GGML_OP_FLASH_ATTN_EXT && op->src[5] == nullptr && g_plain_refused_layer != nullptr &&
        strstr(op->src[1]->name, g_plain_refused_layer) != nullptr) {
        return false;
    }
    return ggml_backend_dev_supports_op(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), op);
}

static bool fake_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &g_buft || buft == &g_kv_buft;
}

// op offload as CUDA does it: a MUL_MAT of a batch with its weights in host memory goes to the device, and the nodes
// around it can follow
static bool fake_dev_offload_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return op->op == GGML_OP_MUL_MAT && op->ne[1] >= 32;
}

static const char * fake_reg_name(ggml_backend_reg_t) {
    return "FAKE";
}

static size_t fake_reg_dev_count(ggml_backend_reg_t) {
    return 1;
}

static ggml_backend_dev_t fake_reg_dev(ggml_backend_reg_t, size_t) {
    return &g_dev;
}

static ggml_backend_buffer_type_t fake_kv_buft_from_dev(ggml_backend_dev_t) {
    return &g_kv_buft;
}

static void * fake_reg_proc(ggml_backend_reg_t, const char *) {
    return nullptr;
}

static const char * fake_sycl_reg_name(ggml_backend_reg_t) {
    return "SYCL";
}

static size_t fake_sycl_reg_dev_count(ggml_backend_reg_t) {
    return 0;
}

static void * fake_sycl_reg_proc(ggml_backend_reg_t, const char * name) {
    if (strcmp(name, "ggml_backend_sycl_kv_buffer_type_from_dev") == 0) {
        return reinterpret_cast<void *>(fake_kv_buft_from_dev);
    }
    return nullptr;
}

static void init_fake_device() {
    g_reg.api_version            = GGML_BACKEND_API_VERSION;
    g_reg.iface.get_name         = fake_reg_name;
    g_reg.iface.get_device_count = fake_reg_dev_count;
    g_reg.iface.get_device       = fake_reg_dev;
    g_reg.iface.get_proc_address = fake_reg_proc;

    g_buft.iface.get_name      = fake_buft_name;
    g_buft.iface.alloc_buffer  = fake_alloc_buffer;
    g_buft.iface.get_alignment = fake_buft_alignment;
    g_buft.iface.get_max_size  = fake_buft_max_size;
    g_buft.iface.is_host       = fake_buft_is_host;
    g_buft.device              = &g_dev;
    g_kv_buft                  = g_buft;

    g_dev.iface.get_name        = fake_dev_name;
    g_dev.iface.get_description = fake_dev_description;
    g_dev.iface.get_memory      = fake_dev_memory;
    g_dev.iface.get_type        = fake_dev_type;
    g_dev.iface.get_props       = fake_dev_props;
    g_dev.iface.init_backend    = fake_dev_init;
    g_dev.iface.get_buffer_type = fake_dev_buft;
    g_dev.iface.supports_op     = fake_dev_supports_op;
    g_dev.iface.supports_buft   = fake_dev_supports_buft;
    g_dev.iface.offload_op      = fake_dev_offload_op;
    g_dev.reg                   = &g_reg;

    // the registry admits allocations only on a device it knows (or one with no reg, which llama_context needs)
    ggml_backend_register(&g_reg);

    g_sycl_reg                        = g_reg;
    g_sycl_reg.iface.get_name         = fake_sycl_reg_name;
    g_sycl_reg.iface.get_device_count = fake_sycl_reg_dev_count;
    g_sycl_reg.iface.get_proc_address = fake_sycl_reg_proc;
    ggml_backend_register(&g_sycl_reg);
}

// ---- models and contexts --------------------------------------------------------------------------------------------

static std::string g_log;

static void capture_log(ggml_log_level, const char * text, void *) {
    g_log += text;
}

static bool log_has(const char * needle) {
    return g_log.find(needle) != std::string::npos;
}

// the splits of the reserved graph, as sched_reserve prints them; "a / b" when pp and tg differ
static std::string log_splits() {
    const std::string key = "splits = ";
    const size_t      at  = g_log.rfind(key);
    if (at == std::string::npos) {
        return "none";
    }
    const size_t from = at + key.size();
    return g_log.substr(from, g_log.find(',', from) - from);
}

static ggml_backend_dev_t g_devices_fake[2] = { &g_dev, nullptr };
static ggml_backend_dev_t g_devices_none[1] = { nullptr };

// n_gpu_layers = 0: a CPU-only model, the reference
static llama_model_ptr build_model(llm_arch arch, int n_gpu_layers) {
    gguf_context_ptr gguf = get_gguf_ctx(arch, moe_mandatory(arch));

    llama_model_params mp = llama_model_default_params();
    mp.progress_callback  = silent_model_load_progress;
    mp.devices            = n_gpu_layers == 0 ? g_devices_none : g_devices_fake;
    mp.n_gpu_layers       = n_gpu_layers;
    mp.load_mode          = LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts    = false;

    tensor_data_params tp = { 1234, 0.1f };
    g_log.clear();
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &tp, mp));
    CHECK(model != nullptr, "%s: the model did not build:\n%s", llm_arch_name(arch), g_log.c_str());
    return model;
}

static const uint32_t k_n_seqs   = 4;
static const uint32_t k_n_ubatch = 64;

struct context_case {
    uint32_t  n_seq_max  = k_n_seqs;
    bool      offload_kv = true;
    bool      kv_unified = true;
    bool      flash_attn = true;
    ggml_type type_kv    = GGML_TYPE_F16;

    ggml_backend_sched_eval_callback cb_eval = nullptr;
};

static llama_context_ptr build_context(llama_model * model, const context_case & cc) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                = 256;
    cp.n_batch              = k_n_ubatch;
    cp.n_ubatch             = k_n_ubatch;
    cp.n_seq_max            = cc.n_seq_max;
    cp.kv_unified           = cc.kv_unified;
    cp.offload_kqv          = cc.offload_kv;
    cp.flash_attn_type      = cc.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.n_threads            = 2;
    cp.n_threads_batch      = 2;
    cp.type_k               = cc.type_kv;
    cp.type_v               = cc.type_kv;
    cp.cb_eval              = cc.cb_eval;

    g_log.clear();
    llama_context_ptr ctx;
    try {
        ctx.reset(llama_init_from_model(model, cp));
    } catch (const std::exception & e) {
        CHECK(false, "the context did not build: %s", e.what());
    }
    CHECK(ctx != nullptr, "no context");
    return ctx;
}

// a batch that keeps the logits it asked for, in order
struct session {
    llama_context *      ctx;
    int32_t              n_vocab;
    llama_batch_ext_ptr  batch;
    std::vector<int32_t> outputs;  // the entries of the batch that ask for logits
    std::vector<float>   logits;

    explicit session(llama_context * ctx) :
        ctx(ctx),
        n_vocab(llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)))),
        batch(llama_batch_ext_init(ctx)) {}

    void add(int token, llama_pos pos, llama_seq_id seq_id, bool output) {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), seq_id, (llama_token) (token % n_vocab));
        CHECK(idx >= 0, "the batch took no entry: %d", idx);
        llama_batch_ext_set_pos(batch.get(), idx, &pos);
        llama_batch_ext_set_output_logits(batch.get(), idx, output);
        if (output) {
            outputs.push_back(idx);
        }
    }

    void decode() {
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        CHECK(rc == 0, "llama_process returned %d", rc);
        for (size_t i = 0; rc == 0 && i < outputs.size(); ++i) {
            const float * row = llama_get_logits_ith(ctx, outputs[i]);
            logits.insert(logits.end(), row, row + n_vocab);
        }
        outputs.clear();
        llama_batch_ext_clear(batch.get());
    }
};

// a prompt for every sequence, one sequence's cells shared with another, then a few decode steps; the logits of
// every output, in order
static std::vector<float> run(llama_context * ctx, uint32_t n_seqs, bool share) {
    session ses(ctx);

    const int n_prompt = 6;
    for (uint32_t s = 0; s < (share ? 1 : n_seqs); ++s) {
        for (int p = 0; p < n_prompt; ++p) {
            ses.add(7 * s + 3 * p + 1, p, s, p == n_prompt - 1);
        }
    }
    ses.decode();
    if (share) {
        for (uint32_t s = 1; s < n_seqs; ++s) {
            llama_memory_seq_cp(llama_get_memory(ctx), 0, s, -1, -1);
        }
    }
    for (int step = 0; step < 3; ++step) {
        for (uint32_t s = 0; s < n_seqs; ++s) {
            ses.add(11 * s + 5 * step + 2, n_prompt + step, s, true);
        }
        ses.decode();
    }
    return ses.logits;
}

// Two slots with a common start, as llama-server runs them: one set of cells for it (share) or a copy each. Each goes
// its own way, then slot `gone` drops its cells and takes new ones while the other goes on. `drop_start` takes the
// common start from the other slot too.
static std::vector<float> run_two_slots(llama_context * ctx, bool share, llama_seq_id gone, bool drop_start) {
    session            ses(ctx);
    llama_memory_t     mem  = llama_get_memory(ctx);
    const llama_seq_id left = 1 - gone;

    const int n_prompt = 6;
    for (llama_seq_id s = 0; s < (share ? 1 : 2); ++s) {
        for (int p = 0; p < n_prompt; ++p) {
            ses.add(3 * p + 1, p, s, s == 0 && p == n_prompt - 1);
        }
    }
    ses.decode();
    if (share) {
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
    }
    for (int step = 0; step < 2; ++step) {
        for (llama_seq_id s = 0; s < 2; ++s) {
            ses.add(11 * s + 5 * step + 2, n_prompt + step, s, true);
        }
        ses.decode();
    }
    llama_memory_seq_rm(mem, gone, -1, -1);
    if (drop_start) {
        llama_memory_seq_rm(mem, left, 0, n_prompt);
    }
    for (int step = 0; step < 3; ++step) {
        ses.add(13 * step + 4, step, gone, true);
        ses.add(5 * step + 9, n_prompt + 2 + step, left, true);
        ses.decode();
    }
    return ses.logits;
}

// the largest difference of the two, relative to the largest logit of `want`; a length mismatch is a large one
static float logits_diff(const std::vector<float> & got, const std::vector<float> & want) {
    if (got.size() != want.size() || want.empty()) {
        return 1e30f;
    }
    float scale = 0.0f;
    float diff  = 0.0f;
    for (size_t i = 0; i < want.size(); ++i) {
        scale = std::max(scale, std::fabs(want[i]));
        diff  = std::max(diff, std::fabs(got[i] - want[i]));
    }
    return scale > 0.0f ? diff / scale : 1e30f;
}

static void check_same_logits(const char * what, const std::vector<float> & got, const std::vector<float> & want) {
    const float diff = logits_diff(got, want);
    CHECK(diff <= 1e-3f, "%s: %zu logits, the reference has %zu, relative difference %g", what, got.size(), want.size(),
          diff);
}

struct flags {
    bool on;
    bool decode;
    bool prompt;
    bool share;  // llama_can_share_kv_cells, the server's gate for prompt sharing
};

static flags flags_of(const llama_context * ctx) {
    const llama_cparams & cparams = ctx->get_cparams();
    return { cparams.fused_kv_rows, cparams.fused_kv_rows_decode, cparams.fused_kv_rows_prompt,
             llama_can_share_kv_cells(ctx) };
}

static void check_flags(const char * what, const llama_context * ctx, flags want) {
    const flags got = flags_of(ctx);
    CHECK(got.on == want.on && got.decode == want.decode && got.prompt == want.prompt && got.share == want.share,
          "%s: on/decode/prompt/share = %d/%d/%d/%d, want %d/%d/%d/%d", what, got.on, got.decode, got.prompt, got.share,
          want.on, want.decode, want.prompt, want.share);
}

static const char * const k_line_off = "set to disabled: attention runs over the whole unified KV cache with its mask";
static const char * const k_line_on_cpu = "Flash Attention over K/V rows executes on CPU";

// ---- cases ----------------------------------------------------------------------------------------------------------

struct reference {
    std::vector<float> logits;
    std::vector<float> logits_shared;
};

static reference cpu_reference() {
    reference       ref;
    llama_model_ptr model = build_model(LLM_ARCH_LLAMA, 0);
    for (const bool share : { false, true }) {
        llama_context_ptr ctx = build_context(model.get(), {});
        if (ctx) {
            (share ? ref.logits_shared : ref.logits) = run(ctx.get(), k_n_seqs, share);
        }
    }
    return ref;
}

static void check_results(const char * what, llama_model * model, const context_case & cc, const reference & ref) {
    for (const bool share : { false, true }) {
        llama_context_ptr ctx = build_context(model, cc);
        if (ctx) {
            check_same_logits(what, run(ctx.get(), k_n_seqs, share), share ? ref.logits_shared : ref.logits);
        }
    }
}

// what the same context reserves when nothing was probed: LLAMA_KV_ROWS_DISABLE
struct rows_disabled {
    std::string splits;
    size_t      bytes = 0;
};

static rows_disabled reserve_disabled(llama_model * model, const context_case & cc) {
    rows_disabled res;
    setenv("LLAMA_KV_ROWS_DISABLE", "1", 1);
    const size_t      before = g_live_bytes;
    llama_context_ptr ctx    = build_context(model, cc);
    if (ctx) {
        res.splits = log_splits();
        res.bytes  = g_live_bytes - before;
        check_flags("LLAMA_KV_ROWS_DISABLE", ctx.get(), { false, false, false, false });
        CHECK(!log_has("Flash Attention over K/V rows"), "LLAMA_KV_ROWS_DISABLE probed the op:\n%s", g_log.c_str());
    }
    unsetenv("LLAMA_KV_ROWS_DISABLE");
    return res;
}

// a case where the op must end up off: the splits and the buffer bytes of a context that never probed
static void check_off(const char *         what,
                      llama_model *        model,
                      int64_t              rows_max,
                      const context_case & cc,
                      bool                 decode,
                      bool                 prompt) {
    g_rows_max                 = rows_max;
    const rows_disabled plain  = reserve_disabled(model, cc);
    const size_t        before = g_live_bytes;
    llama_context_ptr   ctx    = build_context(model, cc);
    if (!ctx) {
        return;
    }
    check_flags(what, ctx.get(), { false, decode, prompt, true });
    CHECK(log_has(k_line_off), "%s: the switch-off is not printed:\n%s", what, g_log.c_str());
    CHECK(!log_has(k_line_on_cpu), "%s: printed as running on the CPU:\n%s", what, g_log.c_str());
    CHECK(log_splits() == plain.splits, "%s: splits = %s, without row lists %s", what, log_splits().c_str(),
          plain.splits.c_str());
    CHECK(g_live_bytes - before == plain.bytes, "%s: the context holds %zu device bytes, without row lists %zu", what,
          g_live_bytes - before, plain.bytes);
}

static void case_gap(const reference & ref) {
    llama_model_ptr model = build_model(LLM_ARCH_LLAMA, 99);
    if (!model) {
        return;
    }
    check_off("no kernel", model.get(), 0, {}, false, false);
    CHECK(!log_has("still leaves layers on the CPU"), "no kernel: the plain form is all on the device:\n%s",
          g_log.c_str());
    check_results("no kernel", model.get(), {}, ref);
    // a later context of the same model, a draft context for one, resolves for itself
    check_off("no kernel, one slot", model.get(), 0, { 1, true, true }, false, false);
}

static void case_supported(const reference & ref) {
    llama_model_ptr model = build_model(LLM_ARCH_LLAMA, 99);
    if (!model) {
        return;
    }
    g_rows_max                = -1;
    const rows_disabled plain = reserve_disabled(model.get(), {});
    llama_context_ptr   ctx   = build_context(model.get(), {});
    if (ctx) {
        check_flags("kernel", ctx.get(), { true, true, true, true });
        CHECK(log_has("Flash Attention over K/V rows enabled") && !log_has(k_line_off) && !log_has(k_line_on_cpu),
              "kernel: wrong lines:\n%s", g_log.c_str());
        CHECK(log_splits() == plain.splits, "kernel: splits = %s, without row lists %s", log_splits().c_str(),
              plain.splits.c_str());
    }
    check_results("kernel", model.get(), {}, ref);
}

static void case_decode_only(const reference & ref) {
    llama_model_ptr model = build_model(LLM_ARCH_LLAMA, 99);
    if (!model) {
        return;
    }
    // 4 sequences of one token are 4 query rows; the prompt-size batch has k_n_ubatch
    check_off("decode only", model.get(), k_n_seqs, {}, true, false);
    CHECK(log_has("decode (4 tokens) supported, prompt (64 tokens) not supported"),
          "decode only: the two shapes are not printed:\n%s", g_log.c_str());
    check_results("decode only", model.get(), {}, ref);
}

static void case_landing_only(const reference & ref) {
    llama_model_ptr model = build_model(LLM_ARCH_LLAMA, 99);
    if (!model) {
        return;
    }
    // the KV in host memory: attention over the lists runs there, so they stay (the plain op could go to the device,
    // with K/V copied there for every pass)
    g_rows_max                  = 0;
    const context_case      cc  = { k_n_seqs, false, true };
    const llama_context_ptr ctx = build_context(model.get(), cc);
    if (ctx) {
        check_flags("host KV", ctx.get(), { true, true, true, true });
        CHECK(log_has("Flash Attention over K/V rows executes on CPU for 2 layer(s)") &&
                  log_has("the executor follows data placement, not a capability gap") && !log_has(k_line_off),
              "host KV: wrong lines:\n%s", g_log.c_str());
    }
    check_results("host KV", model.get(), cc, ref);
}

static void case_mixed(const reference & ref) {
    // layer 0 and its KV stay on the CPU, layer 1 is on the device
    llama_model_ptr model = build_model(LLM_ARCH_LLAMA, 2);
    if (!model) {
        return;
    }
    check_off("mixed layers", model.get(), 0, {}, false, false);
    check_results("mixed layers", model.get(), {}, ref);

    // the kernel exists: op offload moving the CPU layer's attention to the device at a prompt's size is no refusal
    g_rows_max            = -1;
    llama_context_ptr ctx = build_context(model.get(), {});
    if (ctx) {
        check_flags("mixed layers, kernel", ctx.get(), { true, true, true, true });
        CHECK(!log_has(k_line_off), "mixed layers, kernel: switched off:\n%s", g_log.c_str());
    }
    check_results("mixed layers, kernel", model.get(), {}, ref);

    // 32 slots: the decode shape is at the offload limit too, so the CPU layer's plain attention moves to the device
    // there, which is no refusal of the plain form
    const context_case many = { 32, true, true };
    check_off("mixed layers, 32 slots", model.get(), 0, many, false, false);
    check_results("mixed layers, 32 slots", model.get(), many, ref);
}

// The device has no kernel for plain flash attention either: switching the op off would move nothing to it, so the
// lists stay. Where it has the plain kernel for one shape, or for one layer of two, off moves those to the device.
static void case_no_plain_form(const reference & ref) {
    llama_model_ptr model = build_model(LLM_ARCH_LLAMA, 99);
    if (!model) {
        return;
    }
    g_rows_max  = 0;
    g_plain_max = 0;
    {
        llama_context_ptr ctx = build_context(model.get(), {});
        if (ctx) {
            check_flags("no plain form", ctx.get(), { true, false, false, true });
            CHECK(log_has("Flash Attention over K/V rows executes on CPU for 2 layer(s)") &&
                      log_has("plain flash attention leaves no fewer layers on the CPU (2 at decode, 2 at prompt)") &&
                      !log_has(k_line_off),
                  "no plain form: wrong lines:\n%s", g_log.c_str());
        }
        check_results("no plain form", model.get(), {}, ref);
    }

    // a plain kernel for the decode shape only: off leaves the prompt on the CPU and moves decode to the device
    g_plain_max = k_n_seqs;
    check_off("plain for decode only", model.get(), 0, {}, false, false);
    CHECK(log_has("plain flash attention still leaves layers on the CPU (0 at decode, 2 at prompt)"),
          "plain for decode only: what stays on the CPU is not printed:\n%s", g_log.c_str());
    check_results("plain for decode only", model.get(), {}, ref);
    g_plain_max = -1;

    // a plain kernel for one layer of two
    g_plain_refused_layer = "cache_k_l1";
    check_off("plain for one layer", model.get(), 0, {}, false, false);
    CHECK(log_has("plain flash attention still leaves layers on the CPU (1 at decode, 1 at prompt)"),
          "plain for one layer: what stays on the CPU is not printed:\n%s", g_log.c_str());
    check_results("plain for one layer", model.get(), {}, ref);
    g_plain_refused_layer = nullptr;
}

// Over the whole cache with its mask, a slot that shares the cells of a common start reads what a slot with its own copy
// reads, also after the other slot has dropped its cells. The plain form on the CPU (the lists switched off by hand) and
// on a device without the row-list kernel.
static void case_shared_cells() {
    for (const bool on_device : { false, true }) {
        llama_model_ptr model = build_model(LLM_ARCH_LLAMA, on_device ? 99 : 0);
        if (!model) {
            continue;
        }
        g_rows_max = 0;
        if (!on_device) {
            setenv("LLAMA_KV_ROWS_DISABLE", "1", 1);
        }
        for (const llama_seq_id gone : { 0, 1 }) {
            auto slots = [&](bool share, bool drop_start) {
                llama_context_ptr ctx = build_context(model.get(), {});
                if (!ctx) {
                    return std::vector<float>();
                }
                CHECK(!ctx->get_cparams().fused_kv_rows, "shared cells: the row lists are on");
                return run_two_slots(ctx.get(), share, gone, drop_start);
            };
            const std::vector<float> own = slots(false, false);
            check_same_logits("shared cells", slots(true, false), own);
            // the control: without the common start the slot that goes on must read differently
            const float lost = logits_diff(slots(true, true), own);
            CHECK(lost > 1e-2f && lost < 1e30f, "shared cells: dropping the common start changes nothing (%g)", lost);
        }
        unsetenv("LLAMA_KV_ROWS_DISABLE");
    }
}

// What still keeps two slots from sharing cells: flash attention switched off, and a graph whose attention layers read
// the K/V without row lists (DeepSeek V4 builds none), whatever the device runs.
static void case_no_sharing() {
    g_rows_max            = -1;
    llama_model_ptr model = build_model(LLM_ARCH_LLAMA, 99);
    if (model) {
        llama_context_ptr ctx = build_context(model.get(), { k_n_seqs, true, true, false });
        if (ctx) {
            check_flags("flash attention off", ctx.get(), { false, false, false, false });
        }
    }
    llama_model_ptr v4 = build_model(LLM_ARCH_DEEPSEEK4, 99);
    if (v4) {
        llama_context_ptr ctx = build_context(v4.get(), {});
        if (ctx) {
            check_flags("plain layers", ctx.get(), { true, true, true, false });
        }
    }
}

static void case_kpool() {
    llama_model_ptr model = build_model(LLM_ARCH_QWEN4EXP, 99);
    if (!model) {
        return;
    }
    g_rows_max = 0;
    // one slot without a unified cache is the k-pool's own way in; four slots come in through the unified cache
    for (const context_case & cc : {
             context_case{ 1, true, false },
             context_case{}
    }) {
        llama_context_ptr ctx = build_context(model.get(), cc);
        if (!ctx) {
            continue;
        }
        const flags got = flags_of(ctx.get());
        CHECK(got.on && got.decode && got.prompt, "k-pool, %u slot(s): on/decode/prompt = %d/%d/%d, want 1/1/1",
              cc.n_seq_max, got.on, got.decode, got.prompt);
        CHECK(log_has("because FAKE does not support it") && log_has("Flash Attention over K/V rows enabled") &&
                  !log_has(k_line_off) && !log_has("tokens) not supported"),
              "k-pool, %u slot(s): the lines changed:\n%s", cc.n_seq_max, g_log.c_str());
    }
}

// the multiplications by a K or V rotation matrix that the graphs computed, and how many of them the device ran
static int g_rotations        = 0;
static int g_rotations_on_dev = 0;

static bool count_rotations(ggml_tensor * t, bool ask, void *) {
    if (ask && t->op == GGML_OP_MUL_MAT && strstr(t->src[0]->name, "_rot") != nullptr) {
        g_rotations++;
        g_rotations_on_dev += ggml_backend_buffer_get_type(t->buffer) == &g_buft;
    }
    return false;
}

static void case_quantized_host_kv() {
    for (const int n_gpu_layers : { 99, 0 }) {
        llama_model_ptr model = build_model(LLM_ARCH_LLAMA, n_gpu_layers);
        if (!model) {
            return;
        }
        context_case cc;
        cc.offload_kv = false;
        cc.type_kv    = GGML_TYPE_NVFP4;
        cc.cb_eval    = count_rotations;

        llama_context_ptr ctx = build_context(model.get(), cc);
        if (!ctx) {
            return;
        }
        g_rotations = g_rotations_on_dev = 0;
        run(ctx.get(), cc.n_seq_max, false);
        CHECK(g_rotations > 0, "quantized host K/V, %d GPU layers: the graphs rotate nothing", n_gpu_layers);
        CHECK(g_rotations_on_dev == (n_gpu_layers == 0 ? 0 : g_rotations),
              "quantized host K/V, %d GPU layers: the device ran %d of %d rotations", n_gpu_layers, g_rotations_on_dev,
              g_rotations);
    }
}

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
// The SYCL backend sizes a buffer of its KV type by the layers' cells, so nothing else may be allocated in it: the
// rotation matrices go to the device's ordinary type. Only the cache is built: a context whose device says it is SYCL
// calls the real backend.
static void case_quantized_device_kv() {
    llama_model_ptr model = build_model(LLM_ARCH_LLAMA, 99);
    if (!model) {
        return;
    }
    g_log.clear();
    g_kv_allocs = 0;
    g_dev.reg   = &g_sycl_reg;
    try {
        llama_kv_cache kv(*model, /*no_alloc =*/false, model->hparams, GGML_TYPE_NVFP4, GGML_TYPE_NVFP4,
                          /*v_trans =*/false, /*offload =*/true, /*unified =*/true, /*kv_size =*/256,
                          /*n_seq_max =*/1, /*n_swa =*/0, LLAMA_SWA_TYPE_NONE, /*mem_other =*/nullptr, nullptr, nullptr,
                          nullptr);
    } catch (const std::exception & e) {
        CHECK(false, "quantized device K/V: the cache did not build: %s", e.what());
    }
    g_dev.reg = &g_reg;
    CHECK(log_has("rotation buffer size"), "quantized device K/V: no rotation matrices");
    CHECK(g_kv_allocs == 1, "quantized device K/V: %d allocations in the KV buffer type, want the cells' one",
          g_kv_allocs);
}
#endif

int main() {
    ggml_time_init();
    init_fake_device();
    llama_log_set(capture_log, nullptr);

    const reference ref = cpu_reference();
    case_gap(ref);
    case_supported(ref);
    case_decode_only(ref);
    case_landing_only(ref);
    case_mixed(ref);
    case_no_plain_form(ref);
    case_shared_cells();
    case_no_sharing();
    case_kpool();
    case_quantized_host_kv();
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    case_quantized_device_kv();
#endif

    if (n_failed != 0) {
        fprintf(stderr, "%d check(s) failed\n", n_failed);
        return 1;
    }
    fprintf(stderr, "OK: flash attention over K/V rows\n");
    return 0;
}
