// Host only. Exercise the real scheduler copy cut and, separately, run the arithmetic on CPU.
#include "../ggml/src/ggml-impl.h"
#include "../src/llama-sched-copies.h"
#include "../src/models/qwen4-kpool.h"
#include "../src/models/qwen4-qsa-rows.h"
#include "dummy-sched-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static constexpr int width = 128;

static void check_split(bool cut, bool reserve) {
    auto gpu                   = dummy_sched_backend::make(1 << 27);
    auto cpu                   = dummy_sched_backend::make(1 << 27);
    gpu->device.iface.get_type = [](ggml_backend_dev_t) {
        return GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    ggml_backend_t             backends[] = { &gpu->backend, &cpu->backend };
    ggml_backend_buffer_type_t types[]    = { &gpu->buffer_type, &cpu->buffer_type };
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(backends, types, 2, 64, false, false));
    int                        replans = 0;
    ggml_backend_sched_set_realloc_callback(
        sched.get(), [](ggml_backend_sched_t, ggml_cgraph *, bool, bool, void * p) { ++*static_cast<int *>(p); },
        &replans);
    size_t allocations = 0;
    for (int count : { 512, 129, 1, 130, 58 }) {
        ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
        auto *           graph = ggml_new_graph_custom(ctx.get(), 64, false);
        auto *           keys  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width, 4 * count);
        auto *           ids   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4 * count);
        auto *           rows  = ggml_get_rows(ctx.get(), keys, ids);
        auto *           mean  = qwen4_kpool_mean(ctx.get(), rows, 4);
        ggml_build_forward_expand(graph, mean);
        // Pin only the two endpoints, not the intermediates whose placement we are testing.
        for (auto * t : { keys, ids, rows }) {
            ggml_backend_sched_set_tensor_backend(sched.get(), t, backends[cut ? 1 : 0]);
        }
        ggml_backend_sched_set_tensor_backend(sched.get(), mean, backends[0]);
        if (reserve && count == 512) {
            // A large regroup uses a reshape. Smaller batches may need an allocating CONT.
            GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
            allocations = gpu->requests.size() + cpu->requests.size();
            ggml_backend_sched_reset(sched.get());
            continue;
        }
        std::vector<ggml_tensor *> before;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            for (auto * src : node->src) {
                before.push_back(src);
            }
        }
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
        GGML_ASSERT(ggml_backend_sched_get_n_splits(sched.get()) == (cut ? 2 : 1));
        size_t inputs = 0, bytes = 0, index = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            for (auto * src : node->src) {
                auto * orig = before[index++];
                if (src != orig) {
                    GGML_ASSERT(orig->view_src == rows);
                    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), node) == backends[0]);
                    GGML_ASSERT(ggml_nbytes(orig) == ggml_nbytes(src));
                    ++inputs;
                    bytes += ggml_nbytes(src);
                }
            }
        }
        const size_t row  = width * sizeof(float);
        size_t       peak = 0, limit = 0;
        GGML_ASSERT(ggml_backend_sched_get_reserved_chunk_peaks(sched.get(), backends[0], &peak, 1, &limit) == 1);
        std::fprintf(stderr, "cut=%d count=%d inputs=%zu bytes=%zu peak=%zu replans=%d\n", cut, count, inputs, bytes,
                     peak, replans);
        GGML_ASSERT(peak > 0 && peak <= ggml_backend_sched_get_buffer_size(sched.get(), backends[0]));
        GGML_ASSERT(!reserve || allocations == gpu->requests.size() + cpu->requests.size());
        GGML_ASSERT(inputs == (cut ? 4u : 0u));
        GGML_ASSERT(bytes == (cut ? 4 * row * (4 * count - 3) : 0u));
        ggml_backend_sched_reset(sched.get());
    }
}

// A graph input, a view of a KV tensor and another tensor, each on the backend other than their reader's: one copy
// of each kind. With all of them on the reader's backend, no copy.
static void check_sched_copies(bool split) {
    auto gpu                   = dummy_sched_backend::make(1 << 27);
    auto cpu                   = dummy_sched_backend::make(1 << 27);
    gpu->device.iface.get_type = [](ggml_backend_dev_t) {
        return GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    ggml_backend_t             backends[] = { &gpu->backend, &cpu->backend };
    ggml_backend_buffer_type_t types[]    = { &gpu->buffer_type, &cpu->buffer_type };
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(backends, types, 2, 64, false, false));

    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    auto *           graph = ggml_new_graph_custom(ctx.get(), 64, false);
    auto *           inp   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width, 8);
    auto *           kv    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width, 64);
    auto *           other = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width, 8);
    ggml_set_input(inp);
    ggml_set_name(inp, "inp_rows");
    ggml_set_name(kv, "cache_k_l0");
    ggml_set_name(other, "leaf_other");
    auto * view = ggml_view_2d(ctx.get(), kv, width, 8, kv->nb[1], 0);
    auto * sum  = ggml_add(ctx.get(), ggml_add(ctx.get(), inp, view), other);
    ggml_build_forward_expand(graph, sum);
    for (auto * t : { inp, kv, other }) {
        ggml_backend_sched_set_tensor_backend(sched.get(), t, backends[split ? 1 : 0]);
    }
    ggml_backend_sched_set_tensor_backend(sched.get(), sum->src[0], backends[0]);
    ggml_backend_sched_set_tensor_backend(sched.get(), sum, backends[0]);

    const auto before = llama_sched_copies_sources(graph);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    const llama_sched_copies res = llama_sched_copies_count(graph, before);
    std::fprintf(stderr, "sched copies split=%d input=%zu kv=%zu other=%zu names=%s\n", split, res.n_input, res.n_kv,
                 res.n_other, res.names.c_str());

    GGML_ASSERT(res.n_input == (split ? 1u : 0u));
    GGML_ASSERT(res.n_kv == (split ? 1u : 0u));
    GGML_ASSERT(res.n_other == (split ? 1u : 0u));
    const std::string bytes = std::to_string(ggml_nbytes(inp));
    GGML_ASSERT(res.names ==
                (split ? " " + std::string(inp->name) + ":" + bytes + " cache_k_l0:" + bytes + " leaf_other:" + bytes :
                         std::string()));
}

// Pin the slice order too: swapping the first two operands can pass a numeric comparison.
static void check_layout(ggml_type type, int dim, int members) {
    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    auto *           rows = ggml_new_tensor_2d(ctx.get(), type, dim, members * 58);
    auto *           mean = qwen4_kpool_mean(ctx.get(), rows, members);
    GGML_ASSERT(mean->op == GGML_OP_SCALE);
    auto * sum = mean->src[0];
    for (int i = members - 1; i >= 0; --i) {
        GGML_ASSERT(sum->op == (i ? GGML_OP_ADD : GGML_OP_CONT));
        auto * slice = sum->src[i ? 1 : 0];
        GGML_ASSERT(slice->op == GGML_OP_VIEW && slice->view_offs == i * rows->nb[1]);
        GGML_ASSERT(slice->nb[1] == members * rows->nb[1]);
        auto * groups = slice->src[0];
        GGML_ASSERT(groups->op == GGML_OP_RESHAPE && groups->src[0] == rows);
        sum = sum->src[0];
    }
}

static void check_math(int count, int members) {
    ggml_context_ptr ctx(ggml_init({ 16 << 20, nullptr, false }));
    auto *           graph  = ggml_new_graph_custom(ctx.get(), 64, false);
    const int        n      = members * count;
    auto *           keys   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 2 * width, n);
    auto *           ids    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n);
    auto *           raw    = ggml_view_2d(ctx.get(), keys, width, n, keys->nb[1], 0);
    auto *           rows   = ggml_get_rows(ctx.get(), raw, ids);
    auto *           mean   = qwen4_kpool_mean(ctx.get(), rows, members);
    ggml_build_forward_expand(graph, mean);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < n; ++i) {
            static_cast<int32_t *>(ids->data)[i] = pass ? n - 1 - i : i;
            for (int j = 0; j < 2 * width; ++j) {
                const float values[] = { 32768.f, 0.0001f, -32768.f, float(i + pass + 1) };
                const float value    = j >= width ? -99.f : values[(i + j) % 4];
                static_cast<ggml_fp16_t *>(keys->data)[2 * width * i + j] = ggml_fp32_to_fp16(value);
            }
        }
        GGML_ASSERT(ggml_graph_compute_with_ctx(ctx.get(), graph, 2) == GGML_STATUS_SUCCESS);
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < width; ++j) {
                float sum = 0;
                for (int k = 0; k < members; ++k) {
                    const int id = static_cast<int32_t *>(ids->data)[members * i + k];
                    sum += ggml_fp16_to_fp32(static_cast<ggml_fp16_t *>(keys->data)[2 * width * id + j]);
                }
                GGML_ASSERT(static_cast<float *>(mean->data)[width * i + j] == sum / members);
            }
        }
    }
}

// A stand-in for the device: its own buffer type, so the scheduler must copy between it and the host, and it runs
// the ops on the CPU kernels in order. Like the SYCL backend it declines an op that reads or writes a tensor of a host
// buffer other than a compute buffer (a host tier cache), so that op goes to the CPU backend.
struct sim_gpu {
    ggml_backend_t                     exec         = nullptr;
    ggml_backend_buffer_i              buffer_iface = {};
    ggml_backend_device                device       = {};
    ggml_backend                       backend      = {};
    ggml_backend_buffer_type           buffer_type  = {};
    ggml_backend_buffer_type           host_type    = {};  // a host buffer type of the same kind, for the CPU side
    std::vector<ggml_backend_buffer_t> live;               // every buffer of both types
    // A device runs its graphs when it is synchronized, not when they are submitted, so a reader that skips the
    // synchronization sees the data of the previous step.
    bool                               lazy = false;
    bool                     zero_copy      = false;  // the device accepts the host buffer type, so no input is copied
    std::vector<ggml_cgraph> pending;

    void drain() {
        for (ggml_cgraph & graph : pending) {
            GGML_ASSERT(ggml_backend_graph_compute(exec, &graph) == GGML_STATUS_SUCCESS);
        }
        pending.clear();
    }

    static sim_gpu * of(void * ctx) { return (sim_gpu *) ctx; }

    // Fill every compute buffer with noise: a result that reads memory its graph never wrote then changes with the seed.
    size_t poisoned = 0;  // bytes the last call filled, the positive control of the noise runs

    void poison(uint32_t seed) {
        poisoned = 0;
        for (ggml_backend_buffer_t b : live) {
            if (ggml_backend_buffer_get_usage(b) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
                continue;
            }
            poisoned += b->size;
            uint32_t   r = seed * 2654435761u + 1;
            uint32_t * w = (uint32_t *) b->context;
            for (size_t i = 0; i < b->size / 4; ++i) {
                r    = r * 1664525u + 1013904223u;
                w[i] = r;
            }
        }
    }

    static bool in_host_tier(const ggml_tensor * t) {
        if (t == nullptr) {
            return false;
        }
        ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        return buf != nullptr && ggml_backend_buffer_is_host(buf) &&
               ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_ANY;
    }

    static std::unique_ptr<sim_gpu> make() {
        auto g  = std::make_unique<sim_gpu>();
        g->exec = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(g->exec, 2);

        g->buffer_iface.free_buffer = [](ggml_backend_buffer_t b) {
            auto & live = of(b->buft->context)->live;
            live.erase(std::remove(live.begin(), live.end(), b), live.end());
            free(b->context);
        };
        g->buffer_iface.get_base = [](ggml_backend_buffer_t b) {
            return b->context;
        };
        g->buffer_iface.set_tensor = [](ggml_backend_buffer_t, ggml_tensor * t, const void * d, size_t o, size_t n) {
            memcpy((char *) t->data + o, d, n);
        };
        g->buffer_iface.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * t, void * d, size_t o, size_t n) {
            memcpy(d, (const char *) t->data + o, n);
        };
        g->buffer_iface.clear = [](ggml_backend_buffer_t b, uint8_t v) {
            memset(b->context, v, b->size);
        };

        g->device.context        = g.get();
        g->device.iface.get_type = [](ggml_backend_dev_t) {
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        g->device.iface.get_props = [](ggml_backend_dev_t, ggml_backend_dev_props * props) {
            *props      = {};
            props->type = GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        g->device.iface.supports_buft = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
            // like the SYCL backend, which reads and writes its host pinned buffers in place
            return buft->context == dev->context &&
                   (of(dev->context)->zero_copy || buft == &of(dev->context)->buffer_type);
        };
        g->device.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor * op) {
            if (op->op == GGML_OP_CUSTOM || in_host_tier(op)) {
                return false;
            }
            for (const ggml_tensor * src : op->src) {
                if (in_host_tier(src)) {
                    return false;
                }
            }
            return true;
        };

        g->backend.context        = g.get();
        g->backend.device         = &g->device;
        g->backend.iface.get_name = [](ggml_backend_t) {
            return "sim_gpu";
        };
        g->backend.iface.free = [](ggml_backend_t) {
        };
        g->backend.iface.graph_compute = [](ggml_backend_t b, ggml_cgraph * graph) {
            sim_gpu * self = of(b->context);
            if (self->lazy) {
                self->pending.push_back(*graph);
                return GGML_STATUS_SUCCESS;
            }
            return ggml_backend_graph_compute(self->exec, graph);
        };
        g->backend.iface.synchronize = [](ggml_backend_t b) {
            of(b->context)->drain();
        };

        g->buffer_type.device         = &g->device;
        g->buffer_type.context        = g.get();
        g->buffer_type.iface.get_name = [](ggml_backend_buffer_type_t) {
            return "sim_gpu_buffer";
        };
        g->buffer_type.iface.get_alignment = [](ggml_backend_buffer_type_t) {
            return (size_t) 64;
        };
        g->buffer_type.iface.get_max_size = [](ggml_backend_buffer_type_t) {
            return SIZE_MAX;
        };
        g->buffer_type.iface.is_host = [](ggml_backend_buffer_type_t) {
            return false;
        };
        auto alloc = [](ggml_backend_buffer_type_t buft, size_t size) {
            void * mem = aligned_alloc(64, (size + 63) / 64 * 64 + 64);
            memset(mem, 0xA5, size);
            ggml_backend_buffer_t buf = ggml_backend_buffer_init(buft, of(buft->context)->buffer_iface, mem, size);
            of(buft->context)->live.push_back(buf);
            return buf;
        };
        g->buffer_type.iface.alloc_buffer = alloc;

        g->host_type                = g->buffer_type;
        g->host_type.device         = ggml_backend_get_device(g->exec);
        g->host_type.iface.get_name = [](ggml_backend_buffer_type_t) {
            return "sim_host_buffer";
        };
        g->host_type.iface.is_host = [](ggml_backend_buffer_type_t) {
            return true;
        };
        return g;
    }

    ~sim_gpu() { ggml_backend_free(exec); }
};

// the row list op of qwen4exp.cpp (qsa_top_k_rows), decode shape: one row per group
static ggml_tensor * sim_top_k_rows(ggml_context * ctx,
                                    ggml_tensor *  top_k,
                                    ggml_tensor *  score,
                                    ggml_tensor *  blocks,
                                    ggml_tensor *  extra,
                                    int64_t        n_kv,
                                    int64_t        n_res,
                                    ggml_type      type) {
    ggml_tensor * args[] = { top_k, score, blocks, extra };
    ggml_tensor * res    = ggml_custom_4d(ctx, type, n_res, top_k->ne[1], top_k->ne[2], top_k->ne[3], args, 4, nullptr,
                                          GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[2] = { (int32_t) n_kv, 1 };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
    return res;
}

static uint32_t sim_rand(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
}

static uint64_t sim_hash(uint64_t h, const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}

// One QSA layer of Qwen4Exp on a host tier K cache, as build_qsa_sel builds it: the raw key write, the pooling of the
// new blocks, the scatter of the pooled keys and the gather of all of them for the score. Per decode step the graph
// is rebuilt only when the padded pool count or n_kv changes, like llm_graph_input_kpool::can_reuse.
struct sim_step {
    int64_t p;       // position of the decoded token
    int64_t n_pool;  // padded pool count of the graph
    int64_t n_kv;
};

struct sim_result {
    std::vector<uint64_t>    out;    // per step, a hash of the scores
    std::vector<uint64_t>    cache;  // per step, a hash of the whole K cache of every layer
    std::vector<int>         replans;
    std::vector<int>         rebuilt;
    std::vector<int64_t>     live_cells;  // per step, the cells the row list of layer 0 attends to
    std::vector<std::string> placement;  // per step, the executor of the pooling chain of layer 0, only when rebuilt
};

static int64_t sim_pad(int64_t n, int64_t m) {
    return (n + m - 1) / m * m;
}

static sim_result run_decode(int64_t  first_step,
                             int64_t  last_step,
                             int      n_layer,
                             uint32_t poison    = 0,
                             bool     lazy      = false,
                             bool     zero_copy = false,
                             bool     control   = false,
                             bool     kpool_cpu = false) {
    constexpr int64_t n_cells     = 2304;
    constexpr int64_t n_embd      = 64;
    constexpr int64_t kpool       = 4;
    constexpr int64_t p0          = 1765;  // the last token of the prompt
    constexpr int64_t n_idx_h     = 4;
    constexpr int64_t dk          = 64;    // attention head size, n_head query heads over n_head_kv key heads
    constexpr int64_t n_head      = 4;
    constexpr int64_t n_head_kv   = 2;
    constexpr int64_t top_k_pools = 2048 / kpool;  // indexer_top_k of the model

    auto gpu           = sim_gpu::make();
    gpu->lazy          = lazy;
    gpu->zero_copy     = zero_copy;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    ggml_backend_t             backends[] = { &gpu->backend, cpu };
    ggml_backend_buffer_type_t types[]    = { &gpu->buffer_type, &gpu->host_type };
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(backends, types, 2, 4096, false, false));
    int                        replans = 0;
    ggml_backend_sched_set_realloc_callback(
        sched.get(), [](ggml_backend_sched_t, ggml_cgraph *, bool, bool, void * p) { ++*static_cast<int *>(p); },
        &replans);

    // persistent state: the K caches on the host, the weights on the device
    ggml_context_ptr           state_ctx(ggml_init({ 1 << 20, nullptr, true }));
    std::vector<ggml_tensor *> kc(n_layer), kk(n_layer), kv(n_layer);
    for (int l = 0; l < n_layer; ++l) {
        kc[l] = ggml_new_tensor_2d(state_ctx.get(), GGML_TYPE_F16, 2 * width, n_cells);
        kk[l] = ggml_new_tensor_2d(state_ctx.get(), GGML_TYPE_F16, dk * n_head_kv, n_cells);
        kv[l] = ggml_new_tensor_2d(state_ctx.get(), GGML_TYPE_F16, dk * n_head_kv, n_cells);
    }
    ggml_backend_buffer_ptr cache_buf(ggml_backend_alloc_ctx_tensors_from_buft(state_ctx.get(), &gpu->host_type));
    (void) cache_buf;
    // the weights go to the device buffer, the caches stay in the host one
    ggml_context_ptr           wctx(ggml_init({ 1 << 20, nullptr, true }));
    std::vector<ggml_tensor *> wk2(n_layer), wn2(n_layer);
    for (int l = 0; l < n_layer; ++l) {
        wk2[l] = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, n_embd, width);
        wn2[l] = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, width);
    }
    ggml_backend_buffer_ptr weight_buf(ggml_backend_alloc_ctx_tensors_from_buft(wctx.get(), &gpu->buffer_type));
    ggml_backend_buffer_set_usage(weight_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    uint32_t rng = 12345;
    for (int l = 0; l < n_layer; ++l) {
        std::vector<float> w(n_embd * width), n(width);
        for (auto & v : w) {
            v = ((int) (sim_rand(rng) % 2001) - 1000) / 8000.0f;
        }
        for (auto & v : n) {
            v = 0.5f + (sim_rand(rng) % 1000) / 1000.0f;
        }
        ggml_backend_tensor_set(wk2[l], w.data(), 0, ggml_nbytes(wk2[l]));
        ggml_backend_tensor_set(wn2[l], n.data(), 0, ggml_nbytes(wn2[l]));

        // the prompt: raw keys of every token, pooled keys in the rep rows of the complete pools
        std::vector<ggml_fp16_t> cache(2 * width * n_cells, ggml_fp32_to_fp16(0.0f));
        for (int64_t c = 0; c <= p0; ++c) {
            for (int j = 0; j < 2 * width; ++j) {
                if (j < width || (c % kpool == kpool - 1 && c / kpool < (p0 + 1) / kpool)) {
                    cache[2 * width * c + j] = ggml_fp32_to_fp16(((int) (sim_rand(rng) % 2001) - 1000) / 500.0f);
                }
            }
        }
        ggml_backend_tensor_set(kc[l], cache.data(), 0, ggml_nbytes(kc[l]));
        std::vector<ggml_fp16_t> att(dk * n_head_kv * n_cells, ggml_fp32_to_fp16(0.0f));
        for (int64_t c = 0; c <= p0; ++c) {
            for (int j = 0; j < dk * n_head_kv; ++j) {
                att[dk * n_head_kv * c + j] = ggml_fp32_to_fp16(((int) (sim_rand(rng) % 2001) - 1000) / 700.0f);
            }
        }
        ggml_backend_tensor_set(kk[l], att.data(), 0, ggml_nbytes(kk[l]));
        for (auto & v : att) {
            v = ggml_fp32_to_fp16(((int) (sim_rand(rng) % 2001) - 1000) / 700.0f);
        }
        ggml_backend_tensor_set(kv[l], att.data(), 0, ggml_nbytes(kv[l]));
    }

    auto build = [&](ggml_context * ctx, ggml_cgraph * graph, int64_t n_pool, int64_t n_new, int64_t n_kv, bool decode,
                     std::vector<ggml_tensor *> & in, std::vector<ggml_tensor *> & chain,
                     std::vector<ggml_tensor *> & outs) {
        (void) decode;
        auto * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
        auto * q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, n_idx_h, 1);
        auto * pmask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_pool, 1);
        auto * pidx  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool);
        auto * tidx  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool - 1, 1);
        auto * aq    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dk, 1, n_head, 1);
        auto * ak    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dk * n_head_kv, 1);
        auto * av    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dk * n_head_kv, 1);
        auto * k_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        auto * nidx  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_new);
        auto * nrep  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_new);
        auto * npos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_new);
        auto * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
        auto * mask  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_kv);
        for (auto * t : { cur, q, k_idx, nidx, nrep, npos, cells, mask, pmask, pidx, tidx, aq, ak, av }) {
            ggml_set_input(t);
            ggml_build_forward_expand(graph, t);
        }
        auto * flat = ggml_reshape_1d(ctx, nidx, kpool * n_new);
        in          = { cur, q, k_idx, nidx, nrep, npos, cells, mask, pmask, pidx, tidx, aq, ak, av };
        for (int l = 0; l < n_layer; ++l) {
            auto * k_raw  = ggml_mul_mat(ctx, wk2[l], cur);
            auto * pzero  = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1), 0.0f);
            auto * packed = ggml_concat(ctx, k_raw, pzero, 0);
            ggml_build_forward_expand(graph, ggml_set_rows(ctx, kc[l], packed, k_idx));

            auto * key_gate = ggml_view_2d(ctx, kc[l], width, n_cells, kc[l]->nb[1], 0);
            auto * pooled_v = ggml_view_2d(ctx, kc[l], width, n_cells, kc[l]->nb[1], ggml_row_size(kc[l]->type, width));
            auto * rows     = ggml_get_rows(ctx, key_gate, flat);
            if (control && rows->ne[1] / kpool <= 129) {
                // the positive control of the re-plan counter: a node the reserve lacks that nothing reads, built only
                // up to 129 pools, so the node set changes with the step
                ggml_build_forward_expand(graph, ggml_cont_3d(ctx, rows, width, kpool, rows->ne[1] / kpool));
            }
            // the production reduction; the pin is what build_qsa_sel does, here to the CPU backend of the scheduler
            auto * mean       = qwen4_kpool_reduce(ctx, rows, kpool, kpool_cpu, [&](ggml_tensor * t) {
                ggml_backend_sched_set_tensor_backend(sched.get(), t, cpu);
            });
            auto * normed   = ggml_mul(ctx, ggml_rms_norm(ctx, mean, 1e-6f), wn2[l]);
            auto * rot      = ggml_reshape_3d(ctx, normed, width, 1, n_new);
            rot = ggml_rope_ext(ctx, rot, npos, nullptr, width, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f,
                                0.0f, 0.0f);
            auto * pooled_new = ggml_reshape_2d(ctx, rot, width, n_new);
            auto * scatter    = ggml_set_rows(ctx, pooled_v, pooled_new, nrep);
            ggml_build_forward_expand(graph, scatter);
            auto *        gathered = ggml_get_rows(ctx, pooled_v, cells);
            auto *        pooled3  = ggml_reshape_3d(ctx, gathered, width, 1, n_pool);
            auto *        weights  = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_idx_h, 1), 0.0883883f);
            auto *        score    = ggml_lightning_indexer(ctx, q, pooled3, weights, pmask);
            const int64_t n_top    = std::min<int64_t>(n_pool, top_k_pools);
            auto *        top      = ggml_top_k(ctx, score, n_top);
            const int64_t n_sel    = kpool * n_top + (kpool - 1);
            auto *        lists = sim_top_k_rows(ctx, top, score, pidx, tidx, n_kv, sim_pad(n_sel, 256), GGML_TYPE_I32);
            auto *        masks = sim_top_k_rows(ctx, top, score, pidx, tidx, n_kv, sim_pad(n_sel, 256), GGML_TYPE_F16);
            // the attention over the listed cells of the host tier K and V, as build_attn_qsa does at decode
            ggml_build_forward_expand(graph, ggml_set_rows(ctx, kk[l], ak, k_idx));
            ggml_build_forward_expand(graph, ggml_set_rows(ctx, kv[l], av, k_idx));
            auto * k3 =
                ggml_view_3d(ctx, kk[l], dk, n_cells, n_head_kv, kk[l]->nb[1], dk * ggml_element_size(kk[l]), 0);
            auto * v3 =
                ggml_view_3d(ctx, kv[l], dk, n_cells, n_head_kv, kv[l]->nb[1], dk * ggml_element_size(kv[l]), 0);
            auto * fa = ggml_flash_attn_ext_rows(ctx, aq, k3, v3, ggml_reshape_4d(ctx, masks, masks->ne[0], 1, 1, 1),
                                                 ggml_reshape_2d(ctx, lists, lists->ne[0], 1), 0.125f, 0.0f, 0.0f);
            ggml_prec_set_acc(fa, GGML_PREC_F32);
            auto * guard = ggml_sum(ctx, mask);
            auto * out   = ggml_add(ctx, ggml_sum_rows(ctx, score), guard);
            for (auto * t : { out, lists, masks, fa }) {
                ggml_set_output(t);
                ggml_build_forward_expand(graph, t);
                outs.push_back(t);
            }
            if (l == 0) {
                chain = { rows, mean, normed, rot, scatter, gathered, score, top, lists };
            }
        }
    };

    // the reserve at the worst case, many more pools than any decode step touches
    {
        ggml_context_ptr           ctx(ggml_init({ 64 << 20, nullptr, true }));
        auto *                     graph = ggml_new_graph_custom(ctx.get(), 4096, false);
        std::vector<ggml_tensor *> in, chain, outs;
        build(ctx.get(), graph, 576, 560, n_cells, false, in, chain, outs);
        GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
    }
    replans = 0;

    sim_result                 res;
    ggml_context_ptr           ctx;
    ggml_cgraph *              graph = nullptr;
    std::vector<ggml_tensor *> in, chain, outs;
    int64_t                    cur_n_pool = -1, cur_n_kv = -1;
    for (int64_t s = first_step; s <= last_step; ++s) {
        const int64_t p       = p0 + s;
        const int64_t n_real  = (p + 1) / kpool;
        const int64_t n_pool  = std::max<int64_t>(64, sim_pad(n_real + 1, 64));
        const int64_t n_kv    = sim_pad(p + 1, 256);
        const bool    done    = (p + 1) % kpool == 0;
        bool          rebuilt = false;
        if (graph == nullptr || n_pool != cur_n_pool || n_kv != cur_n_kv) {
            ggml_backend_sched_reset(sched.get());
            in.clear();
            chain.clear();
            outs.clear();
            ctx.reset(ggml_init({ 64 << 20, nullptr, true }));
            graph = ggml_new_graph_custom(ctx.get(), 4096, false);
            build(ctx.get(), graph, n_pool, 1, n_kv, true, in, chain, outs);
            GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
            cur_n_pool = n_pool;
            cur_n_kv   = n_kv;
            rebuilt    = true;
        }
        if (poison != 0) {
            gpu->poison(poison + (uint32_t) s);
            GGML_ASSERT(gpu->poisoned > 0);
        }
        // inputs
        std::vector<float> cur(n_embd), q(width * n_idx_h);
        uint32_t           r = 777 + (uint32_t) s;
        for (auto & v : cur) {
            v = ((int) (sim_rand(r) % 2001) - 1000) / 500.0f;
        }
        for (auto & v : q) {
            v = ((int) (sim_rand(r) % 2001) - 1000) / 500.0f;
        }
        const int64_t k_idx = p;
        // a completed pool re-pools its own members, else one padded entry re-pools a cell that is not a rep
        int32_t       nidx[kpool];
        int64_t       nrep;
        int32_t       npos;
        if (done) {
            const int64_t j = n_real - 1;
            for (int k = 0; k < kpool; ++k) {
                nidx[k] = (int32_t) (kpool * j + k);
            }
            nrep = kpool * j + kpool - 1;
            npos = (int32_t) (kpool * j);
        } else {
            for (int k = 0; k < kpool; ++k) {
                nidx[k] = 0;
            }
            nrep = 0;
            npos = 0;
        }
        std::vector<int32_t> cells(n_pool);
        for (int64_t i = 0; i < n_pool; ++i) {
            cells[i] = i < n_real ? (int32_t) (kpool * i + kpool - 1) : (int32_t) p;
        }
        std::vector<float>       mask(n_kv, 1.0f);
        // the pool mask: a pool is visible when it is complete, the member cells of each pool, the tail cells
        std::vector<ggml_fp16_t> pmask(n_pool);
        std::vector<int32_t>     pidx(kpool * n_pool);
        for (int64_t i = 0; i < n_pool; ++i) {
            pmask[i] = ggml_fp32_to_fp16(i < n_real ? 0.0f : -INFINITY);
            for (int64_t k = 0; k < kpool; ++k) {
                pidx[kpool * i + k] = i < n_real ? (int32_t) (kpool * i + k) : (int32_t) n_kv;
            }
        }
        int32_t tidx[kpool - 1];
        for (int64_t k = 0; k < kpool - 1; ++k) {
            const int64_t cell = kpool * n_real + k;
            tidx[k]            = cell <= p ? (int32_t) cell : (int32_t) n_kv;
        }
        ggml_backend_tensor_set(in[0], cur.data(), 0, ggml_nbytes(in[0]));
        ggml_backend_tensor_set(in[1], q.data(), 0, ggml_nbytes(in[1]));
        ggml_backend_tensor_set(in[2], &k_idx, 0, sizeof(k_idx));
        ggml_backend_tensor_set(in[3], nidx, 0, sizeof(nidx));
        ggml_backend_tensor_set(in[4], &nrep, 0, sizeof(nrep));
        ggml_backend_tensor_set(in[5], &npos, 0, sizeof(npos));
        ggml_backend_tensor_set(in[6], cells.data(), 0, ggml_nbytes(in[6]));
        ggml_backend_tensor_set(in[7], mask.data(), 0, ggml_nbytes(in[7]));
        ggml_backend_tensor_set(in[8], pmask.data(), 0, ggml_nbytes(in[8]));
        ggml_backend_tensor_set(in[9], pidx.data(), 0, ggml_nbytes(in[9]));
        ggml_backend_tensor_set(in[10], tidx, 0, sizeof(tidx));
        std::vector<float> aq(dk * n_head), ak(dk * n_head_kv), av(dk * n_head_kv);
        for (auto & v : aq) {
            v = ((int) (sim_rand(r) % 2001) - 1000) / 400.0f;
        }
        for (auto & v : ak) {
            v = ((int) (sim_rand(r) % 2001) - 1000) / 700.0f;
        }
        for (auto & v : av) {
            v = ((int) (sim_rand(r) % 2001) - 1000) / 700.0f;
        }
        ggml_backend_tensor_set(in[11], aq.data(), 0, ggml_nbytes(in[11]));
        ggml_backend_tensor_set(in[12], ak.data(), 0, ggml_nbytes(in[12]));
        ggml_backend_tensor_set(in[13], av.data(), 0, ggml_nbytes(in[13]));

        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);

        uint64_t h = 1469598103934665603ull;
        for (auto * out : outs) {
            std::vector<uint8_t> bytes(ggml_nbytes(out));
            ggml_backend_tensor_get(out, bytes.data(), 0, bytes.size());
            h = sim_hash(h, bytes.data(), bytes.size());
        }
        res.out.push_back(h);
        {
            // outs holds the score sum, the row list, its mask and the attention output of each layer
            ggml_tensor *        lists = outs[1];
            std::vector<int32_t> cells_attended(ggml_nelements(lists));
            ggml_backend_tensor_get(lists, cells_attended.data(), 0, ggml_nbytes(lists));
            res.live_cells.push_back(
                std::count_if(cells_attended.begin(), cells_attended.end(), [](int32_t c) { return c >= 0; }));
        }
        uint64_t hc = 1469598103934665603ull;
        for (int l = 0; l < n_layer; ++l) {
            for (ggml_tensor * t : { kc[l], kk[l], kv[l] }) {
                std::vector<uint8_t> bytes(ggml_nbytes(t));
                ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
                hc = sim_hash(hc, bytes.data(), bytes.size());
            }
        }
        res.cache.push_back(hc);
        res.replans.push_back(replans);
        res.rebuilt.push_back(rebuilt);
        std::string where;
        if (rebuilt) {
            for (auto * t : chain) {
                auto * b = ggml_backend_sched_get_tensor_backend(sched.get(), t);
                where += std::string(ggml_op_name(t->op)) + (b == backends[0] ? ":gpu " : ":cpu ");
            }
        }
        res.placement.push_back(where);
    }
    ggml_backend_free(cpu);
    return res;
}

// Once the indexer keeps every complete pool, the value of a pooled key decides nothing: a NaN key scores 0 (the ReLU
// of lightning_indexer drops it), so its pool stays in the row list. Only the mask drops a pool. A pooled key of any
// value, written or not, then cannot change the logits of a step on this indexer, which is the CPU one on the host tier
// layers of the Qwen4 run: the logits of a run that re-plans changed through something else the re-plan moved.
static void check_pooled_key_value_decides_nothing() {
    constexpr int    n_pool = 8, members = 4;
    ggml_context_ptr ctx(ggml_init({ 16 << 20, nullptr, false }));
    auto *           graph  = ggml_new_graph_custom(ctx.get(), 64, false);
    auto *           q      = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 4, 1);
    auto *           pooled = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 1, n_pool);
    auto *           w      = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 1);
    auto *           mask   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_pool, 1);
    auto *           blocks = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, members, n_pool);
    auto *           extra  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, members - 1, 1);
    auto *           score  = ggml_lightning_indexer(ctx.get(), q, pooled, w, mask);
    auto *           top    = ggml_top_k(ctx.get(), score, n_pool);
    auto * lists = sim_top_k_rows(ctx.get(), top, score, blocks, extra, members * n_pool + 8, 64, GGML_TYPE_I32);
    ggml_build_forward_expand(graph, lists);
    for (int variant = 0; variant < 3; ++variant) {  // plain keys, a NaN key, a huge key
        for (int64_t i = 0; i < ggml_nelements(q); ++i) {
            static_cast<float *>(q->data)[i] = 0.25f + 0.01f * (i % 7);
        }
        for (int64_t i = 0; i < ggml_nelements(pooled); ++i) {
            static_cast<float *>(pooled->data)[i] = 0.5f + 0.001f * (i % 11);
        }
        for (int j = 0; j < width; ++j) {
            static_cast<float *>(pooled->data)[width * 3 + j] = variant == 1 ? std::nanf("") :
                                                                variant == 2 ? 3e38f :
                                                                               0.5f;
        }
        for (int i = 0; i < 4; ++i) {
            static_cast<float *>(w->data)[i] = 0.1f;
        }
        for (int i = 0; i < n_pool; ++i) {
            static_cast<ggml_fp16_t *>(mask->data)[i] = ggml_fp32_to_fp16(i < 7 ? 0.0f : -INFINITY);
        }
        for (int i = 0; i < members * n_pool; ++i) {
            static_cast<int32_t *>(blocks->data)[i] = i;
        }
        for (int i = 0; i < members - 1; ++i) {
            static_cast<int32_t *>(extra->data)[i] = members * n_pool + i;
        }
        GGML_ASSERT(ggml_graph_compute_with_ctx(ctx.get(), graph, 2) == GGML_STATUS_SUCCESS);
        int live = 0;
        for (int i = 0; i < 64; ++i) {
            live += static_cast<int32_t *>(lists->data)[i] >= 0;
        }
        GGML_ASSERT(live == members * 7 + members - 1);  // 7 visible pools and the tail, whatever pool 3 holds
    }
}

// Positive control of the noise runs: a graph that reads an input nobody set must change with the noise, else the
// runs above prove nothing.
static void check_noise_control() {
    auto                       gpu        = sim_gpu::make();
    ggml_backend_t             cpu        = ggml_backend_cpu_init();
    ggml_backend_t             backends[] = { &gpu->backend, cpu };
    ggml_backend_buffer_type_t types[]    = { &gpu->buffer_type, &gpu->host_type };
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(backends, types, 2, 64, false, false));
    ggml_context_ptr           ctx(ggml_init({ 1 << 20, nullptr, true }));
    auto *                     graph = ggml_new_graph_custom(ctx.get(), 64, false);
    auto *                     x     = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 64);
    ggml_set_input(x);
    auto * y = ggml_scale(ctx.get(), x, 1.0f);
    ggml_set_output(y);
    ggml_build_forward_expand(graph, y);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    std::vector<float> a(64), b(64);
    for (uint32_t seed : { 1u, 2u }) {
        gpu->poison(seed);
        GGML_ASSERT(gpu->poisoned > 0);
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, seed == 1 ? a.data() : b.data(), 0, ggml_nbytes(y));
    }
    GGML_ASSERT(memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0);
    ggml_backend_free(cpu);
}

static void check_decode_growth(int n_layer) {
    // 1,766 prompt tokens, then decode steps 1..40: the pool count pads from 448 to 512 at the 26th step (1,792
    // tokens) and pools complete at steps 2, 6, ... 22, 26, 30, 34, 38
    const auto off = run_decode(1, 40, n_layer);

    // Past 1,024 tokens the indexer keeps every complete pool (indexer_top_k 2,048 is 512 pools), so each step attends
    // to every cell, and a pooled key only decides whether its pool is kept (a score that is NaN or -inf drops it).
    // A pooled key of no importance in value but a dropped pool changes the logits, which is the effect to look for.
    for (size_t i = 0; i < off.live_cells.size(); ++i) {
        GGML_ASSERT(off.live_cells[i] == 1766 + (int64_t) i + 1);
    }

    // The graph is the one the reserve planned: it never re-plans.
    for (size_t i = 0; i < off.out.size(); ++i) {
        GGML_ASSERT(off.replans[i] == 0);
    }

    // The positive control of the re-plan counter: a node the reserve lacks, built up to 129 pools, re-plans on the
    // first decode graph and again when the pool count or n_kv grow its tensors (the re-plans that move every tensor of
    // the decode graph on the device, see docs/backend/data/qwen4-b70-roofline.md). Its bytes are the plain ones.
    const auto control = run_decode(1, 40, n_layer, 0, false, false, true);
    for (size_t i = 0; i < off.out.size(); ++i) {
        const int before = i ? control.replans[i - 1] : 0;
        GGML_ASSERT(control.replans[i] == before || control.rebuilt[i]);
        GGML_ASSERT(control.out[i] == off.out[i] && control.cache[i] == off.cache[i]);
    }
    GGML_ASSERT(control.replans[0] == 1 && control.replans[25] == 2 && control.replans[26] == 3 &&
                control.replans.back() == 3);

    // The CPU reduction: the caches are host data, so the reduction runs on the CPU backend. The nodes are the
    // plain graph's, so it never re-plans, at any pool count (the pad steps from 448 to 512 at the 26th step), and the
    // bytes are the plain run's.
    int        bad     = 0;
    const auto cpu_run = run_decode(1, 40, n_layer, 0, false, false, false, true);
    for (size_t i = 0; i < off.out.size(); ++i) {
        GGML_ASSERT(cpu_run.replans[i] == 0);
        if (cpu_run.out[i] != off.out[i] || cpu_run.cache[i] != off.cache[i]) {
            std::fprintf(stderr, "kpool_cpu step %zu: scores %s cache %s\n", i + 1,
                         cpu_run.out[i] == off.out[i] ? "same" : "DIFFER",
                         cpu_run.cache[i] == off.cache[i] ? "same" : "DIFFER");
            ++bad;
        }
    }
    // the reduction of layer 0 sits on the CPU: the cont, the adds and the scale. Without the pin the scheduler
    // leaves the scale on the device, the control that says the pin does something
    GGML_ASSERT(cpu_run.placement[0].find("SCALE:cpu") != std::string::npos);
    GGML_ASSERT(off.placement[0].find("SCALE:gpu") != std::string::npos);
    GGML_ASSERT(bad == 0 && "the reduction on the CPU changed the bytes of a decode step");

    // the same with the compute buffers filled with noise before every step: a step that reads memory its graph did
    // not write changes with the noise
    for (uint32_t seed : { 1u, 2u }) {
        const auto noisy = run_decode(1, 40, n_layer, seed);
        for (size_t i = 0; i < off.out.size(); ++i) {
            if (noisy.out[i] != off.out[i] || noisy.cache[i] != off.cache[i]) {
                std::fprintf(stderr, "noise=%u step %zu: scores %s cache %s\n", seed, i + 1,
                             noisy.out[i] == off.out[i] ? "same" : "DIFFER",
                             noisy.cache[i] == off.cache[i] ? "same" : "DIFFER");
                ++bad;
            }
        }
    }
    GGML_ASSERT(bad == 0 && "a decode step reads memory its graph did not write");

    for (bool zero_copy : { false, true }) {
        const auto lazy = run_decode(1, 40, n_layer, 0, true, zero_copy);
        for (size_t i = 0; i < off.out.size(); ++i) {
            if (lazy.out[i] != off.out[i] || lazy.cache[i] != off.cache[i]) {
                std::fprintf(stderr, "zero_copy=%d lazy device step %zu: scores %s cache %s\n", zero_copy, i + 1,
                             lazy.out[i] == off.out[i] ? "same" : "DIFFER",
                             lazy.cache[i] == off.cache[i] ? "same" : "DIFFER");
                ++bad;
            }
        }
    }
    GGML_ASSERT(bad == 0 && "a decode step reads a device result before the device ran it");
}

// The reduction the CPU default pins, on the real CPU kernels, against a scalar left-to-right sum and against the plain
// chain: the same IEEE operations in the same order give the same bits for subnormals, large and mixed-sign values.
// The rows are gathered from a cache tensor in a CPU buffer, which is what makes them host data.
static void check_kpool_cpu_math(ggml_type type, int count, int members) {
    const int n = members * count;

    ggml_context_ptr        cache_ctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
    auto *                  keys = ggml_new_tensor_2d(cache_ctx.get(), type, 2 * width, n);
    auto *                  ids  = ggml_new_tensor_1d(cache_ctx.get(), GGML_TYPE_I32, n);
    ggml_backend_buffer_ptr cache_buf(
        ggml_backend_alloc_ctx_tensors_from_buft(cache_ctx.get(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(cache_buf);

    ggml_context_ptr ctx(ggml_init({ 16 << 20, nullptr, false }));
    auto *           graph = ggml_new_graph_custom(ctx.get(), 64, false);
    auto *           raw   = ggml_view_2d(ctx.get(), keys, width, n, keys->nb[1], 0);
    auto *           rows  = ggml_get_rows(ctx.get(), raw, ids);
    GGML_ASSERT(qwen4_kpool_rows_on_host(rows));

    std::vector<ggml_tensor *> pinned;
    auto *                     plain = qwen4_kpool_mean(ctx.get(), rows, members);
    auto * cpu = qwen4_kpool_reduce(ctx.get(), rows, members, true, [&](ggml_tensor * t) { pinned.push_back(t); });
    // five single operations for four members, and nothing else: the first slice's copy, one addition per further
    // member, the scale
    GGML_ASSERT(pinned.size() == (size_t) members + 1);
    GGML_ASSERT(pinned.front() == cpu && cpu->op == GGML_OP_SCALE);
    GGML_ASSERT(pinned.back()->op == GGML_OP_CONT);
    for (size_t i = 1; i + 1 < pinned.size(); ++i) {
        GGML_ASSERT(pinned[i]->op == GGML_OP_ADD);
    }
    ggml_build_forward_expand(graph, plain);
    ggml_build_forward_expand(graph, cpu);

    // large values of both signs, subnormals of both signs (a float16 cache has its own, smaller ones) and fractions
    const float tiny   = type == GGML_TYPE_F16 ? 6.0e-8f : 1.0e-40f;
    const float vals[] = { 32768.f, tiny, -32768.f, -tiny, 0.1f, -0.3f, 65504.f, 1.0f };
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<uint8_t> data(ggml_nbytes(keys));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < 2 * width; ++j) {
                const float v = j >= width ? -99.f : vals[(i * 3 + j + pass) % 8] * (((i + j) % 5 == 4) ? 0.5f : 1.0f);
                if (type == GGML_TYPE_F16) {
                    reinterpret_cast<ggml_fp16_t *>(data.data())[2 * width * i + j] = ggml_fp32_to_fp16(v);
                } else {
                    reinterpret_cast<float *>(data.data())[2 * width * i + j] = v;
                }
            }
        }
        ggml_backend_tensor_set(keys, data.data(), 0, data.size());
        std::vector<int32_t> order(n);
        for (int i = 0; i < n; ++i) {
            order[i] = pass ? n - 1 - i : i;
        }
        ggml_backend_tensor_set(ids, order.data(), 0, ggml_nbytes(ids));
        GGML_ASSERT(ggml_graph_compute_with_ctx(ctx.get(), graph, 2) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(std::memcmp(plain->data, cpu->data, ggml_nbytes(plain)) == 0);

        auto value = [&](int id, int j) {
            return type == GGML_TYPE_F16 ?
                       ggml_fp16_to_fp32(reinterpret_cast<ggml_fp16_t *>(data.data())[2 * width * id + j]) :
                       reinterpret_cast<float *>(data.data())[2 * width * id + j];
        };
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < width; ++j) {
                float sum = value(order[members * i], j);
                for (int k = 1; k < members; ++k) {
                    sum += value(order[members * i + k], j);
                }
                const float want = sum * (1.0f / (float) members);
                GGML_ASSERT(std::memcmp(&want, static_cast<float *>(cpu->data) + width * i + j, sizeof(float)) == 0);
            }
        }
    }
}

// The node sequence below a reduction: ops, shapes, strides, view offsets and where each source comes from. The rows
// are named by identity, everything else by what it computes.
static std::string kpool_chain_signature(const ggml_tensor * t, const ggml_tensor * rows) {
    if (t == rows) {
        return "rows";
    }
    std::string s = std::string(ggml_op_name(t->op)) + "<" + ggml_type_name(t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        s += " " + std::to_string(t->ne[d]) + "/" + std::to_string(t->nb[d]);
    }
    s += " |";
    for (auto op_param : t->op_params) {
        s += " " + std::to_string(op_param);
    }
    s += ">(";
    for (const ggml_tensor * src : t->src) {
        if (src != nullptr) {
            s += kpool_chain_signature(src, rows) + ",";
        }
    }
    return s + ")";
}

// With the CPU reduction off, or on a layer whose rows are not host data, the graph is the plain reduction node for node,
// and nothing is pinned; with it on over host data the nodes are still the same, the pin is all that differs.
static void check_kpool_reduce_graph() {
    ggml_context_ptr        cache_ctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
    auto *                  host_keys = ggml_new_tensor_2d(cache_ctx.get(), GGML_TYPE_F32, 2 * width, 64);
    ggml_backend_buffer_ptr host_buf(
        ggml_backend_alloc_ctx_tensors_from_buft(cache_ctx.get(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(host_buf);
    // a buffer type that says it is not host memory, over the same allocation interface
    ggml_backend_buffer_type dev_type = *ggml_backend_cpu_buffer_type();
    dev_type.iface.is_host            = [](ggml_backend_buffer_type_t) {
        return false;
    };
    ggml_context_ptr        dev_ctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
    auto *                  dev_keys = ggml_new_tensor_2d(dev_ctx.get(), GGML_TYPE_F32, 2 * width, 64);
    ggml_backend_buffer_ptr dev_buf(ggml_backend_alloc_ctx_tensors_from_buft(dev_ctx.get(), &dev_type));
    GGML_ASSERT(dev_buf);
    // a cache that has no buffer yet is not host data
    ggml_context_ptr bare_ctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
    auto *           bare_keys = ggml_new_tensor_2d(bare_ctx.get(), GGML_TYPE_F32, 2 * width, 64);

    struct layer {
        ggml_tensor * keys;
        const char *  name;
        bool          host;
    };

    for (int pool : { 1, 3, 16 }) {
        for (const layer & l : {
                 layer{ host_keys, "host",      true  },
                 layer{ dev_keys,  "device",    false },
                 layer{ bare_keys, "no buffer", false }
        }) {
            for (bool cpu : { false, true }) {
                ggml_context_ptr ctx(ggml_init({ 16 << 20, nullptr, true }));
                auto *           ids    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4 * pool);
                auto *           raw    = ggml_view_2d(ctx.get(), l.keys, width, 64, l.keys->nb[1], 0);
                auto *           rows   = ggml_get_rows(ctx.get(), raw, ids);
                int              n_pin  = 0;
                auto *           got    = qwen4_kpool_reduce(ctx.get(), rows, 4, cpu, [&](ggml_tensor *) { ++n_pin; });
                const bool       pinned = cpu && l.host;
                GGML_ASSERT(qwen4_kpool_rows_on_host(rows) == l.host);
                GGML_ASSERT(n_pin == (pinned ? 5 : 0));
                // the graph of the plain reduction at every pool count, pinned or not, so nothing re-plans
                auto * want = qwen4_kpool_mean(ctx.get(), rows, 4);
                if (kpool_chain_signature(got, rows) != kpool_chain_signature(want, rows)) {
                    std::fprintf(stderr, "reduction differs: layer=%s pool=%d cpu=%d\n", l.name, pool, cpu);
                    GGML_ABORT("the reduction is not the graph of today");
                }
            }
        }
    }
}

// The CPU reduction is the default; only "0" turns it off.
static void check_kpool_cpu_default() {
    GGML_ASSERT(qwen4_kpool_cpu_enabled(nullptr) && "the CPU reduction is off when the variable is unset");
    GGML_ASSERT(!qwen4_kpool_cpu_enabled("0"));
    GGML_ASSERT(qwen4_kpool_cpu_enabled("1"));
}

// The load measure sizes the compute buffers with ggml_backend_sched_reserve_size, the context reserves them with
// ggml_backend_sched_reserve: with the reduction pinned both must see the same split, and the device needs less.
static void check_kpool_measure_reserve() {
    struct sizes_t {
        size_t measured[2];
        size_t reserved[2];
    };

    auto run = [](bool cpu_reduce) {
        auto gpu                   = dummy_sched_backend::make(1 << 28);
        auto cpu                   = dummy_sched_backend::make(1 << 28);
        gpu->device.iface.get_type = [](ggml_backend_dev_t) {
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        ggml_backend_t             backends[] = { &gpu->backend, &cpu->backend };
        ggml_backend_buffer_type_t types[]    = { &gpu->buffer_type, &cpu->buffer_type };

        ggml_context_ptr        host_ctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
        auto *                  keys = ggml_new_tensor_2d(host_ctx.get(), GGML_TYPE_F32, width, 4 * 512);
        ggml_backend_buffer_ptr host_buf(ggml_backend_alloc_ctx_tensors_from_buft(host_ctx.get(), &cpu->buffer_type));
        GGML_ASSERT(host_buf);
        ggml_context_ptr        dev_ctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
        auto *                  weight = ggml_new_tensor_2d(dev_ctx.get(), GGML_TYPE_F32, width, width);
        ggml_backend_buffer_ptr dev_buf(ggml_backend_alloc_ctx_tensors_from_buft(dev_ctx.get(), &gpu->buffer_type));
        GGML_ASSERT(dev_buf);
        // a weight keeps its product on the device, like the norm after the reduction
        ggml_backend_buffer_set_usage(dev_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        sizes_t res = {};
        for (bool measure : { true, false }) {
            ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, types, 2, 512, false, false));
            ggml_context_ptr       ctx(ggml_init({ 16 << 20, nullptr, true }));
            auto *                 ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4 * 512);
            ggml_set_input(ids);
            auto * rows  = ggml_get_rows(ctx.get(), keys, ids);
            auto * mean  = qwen4_kpool_reduce(ctx.get(), rows, 4, cpu_reduce, [&](ggml_tensor * t) {
                ggml_backend_sched_set_tensor_backend(sched.get(), t, backends[1]);
            });
            auto * graph = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph, ggml_mul_mat(ctx.get(), weight, mean));
            if (measure) {
                ggml_backend_sched_reserve_size(sched.get(), graph, res.measured);
            } else {
                GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
                for (int i = 0; i < 2; ++i) {
                    res.reserved[i] = ggml_backend_sched_get_buffer_size(sched.get(), backends[i]);
                }
            }
        }
        return res;
    };

    const sizes_t on  = run(true);
    const sizes_t off = run(false);
    std::fprintf(stderr, "kpool measure: cpu measured %zu/%zu reserved %zu/%zu, device measured %zu/%zu\n",
                 on.measured[0], on.measured[1], on.reserved[0], on.reserved[1], off.measured[0], off.measured[1]);
    GGML_ASSERT(on.measured[0] == on.reserved[0] && on.measured[1] == on.reserved[1] &&
                "the measured sizes are not the reserved sizes");
    GGML_ASSERT(on.measured[0] < off.measured[0]);
}

// Edge census of one QSA attention layer of one decode step, the scoping probe of llama.cpp-h2gj. The graph has the
// shape of the layer in the archived decode (ple-replay 8d264ae8b0): twelve scheduler input copies per layer, eight
// of them on the host tier. Every op is pinned to the backend it has in the archive (the SYCL ops to the device, the
// host cache ops to the CPU), except the k-pool reduction, which is left to the scheduler like the real graph (the
// scheduler puts it on the device because the norm after it is a device weight). The probe only counts: it runs no
// kernel, so it says which copies the scheduler makes, never whether the numbers stay the same.
struct edge_opts {
    bool kpool_cpu = false;  // the production reduction, pinned to the CPU where its rows are host data
    bool kv_pack  = false;  // the three host cache write sources packed on the device, one transfer, one CPU cont
    bool reorder = false;  // the pooled key gather expanded before the indexer query, so no split is left without input
    bool idx_cpu =
        false;  // the indexer, its top-k and its mask on the CPU, where the pooled keys are: no keys up, no mask down
    bool kv_dev = false;  // the caches live in device memory (a device-KV layer): every cache op runs on the device
    bool room   = false;  // a decode step in the decode room: no op and no list is pinned to the host
};

struct edge_census {
    size_t                   inputs  = 0;  // copies the scheduler made for this layer
    size_t                   bytes   = 0;
    int                      splits  = 0;
    int                      replans = 0;  // re-plans of the decode graph after a reserve at count_reserve pools
    std::vector<std::string> names;
};

static edge_census run_edge_census(const edge_opts & mode, int count, int count_reserve) {
    auto gpu                   = dummy_sched_backend::make(1 << 28);
    auto cpu                   = dummy_sched_backend::make(1 << 28);
    gpu->device.iface.get_type = [](ggml_backend_dev_t) {
        return GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    ggml_backend_t             backends[] = { &gpu->backend, &cpu->backend };
    ggml_backend_buffer_type_t types[]    = { &gpu->buffer_type, &cpu->buffer_type };
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(backends, types, 2, 512, false, false));
    edge_census                res;
    ggml_backend_sched_set_realloc_callback(
        sched.get(), [](ggml_backend_sched_t, ggml_cgraph *, bool, bool, void * p) { ++*static_cast<int *>(p); },
        &res.replans);

    constexpr int64_t n_cells = 2304, n_embd = 64, kv_dim = 512;
    ggml_backend_t    dev = backends[0], host = backends[1];

    // The caches own a buffer, like the real ones, so the production host check reads a buffer type and not a flag:
    // host memory for a host-KV layer, a buffer type that is not host for a device-KV layer. The dummy backends
    // answer is_host for both of their buffer types, so the device one is a copy that says no.
    ggml_backend_buffer_type dev_buft = gpu->buffer_type;
    dev_buft.iface.is_host            = [](ggml_backend_buffer_type_t) {
        return false;
    };
    ggml_backend_t          cache_be = mode.kv_dev ? dev : host;
    ggml_context_ptr        cache_ctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
    auto *                  cidx = ggml_new_tensor_2d(cache_ctx.get(), GGML_TYPE_F16, 2 * width, n_cells);
    auto *                  ck   = ggml_new_tensor_2d(cache_ctx.get(), GGML_TYPE_F16, kv_dim, n_cells);
    auto *                  cv   = ggml_new_tensor_2d(cache_ctx.get(), GGML_TYPE_F16, kv_dim, n_cells);
    ggml_backend_buffer_ptr cache_buf(
        ggml_backend_alloc_ctx_tensors_from_buft(cache_ctx.get(), mode.kv_dev ? &dev_buft : &cpu->buffer_type));
    GGML_ASSERT(cache_buf);
    GGML_ASSERT(ggml_backend_buffer_is_host(cidx->buffer) == !mode.kv_dev);

    auto build = [&](ggml_context * ctx, ggml_cgraph * graph, int n_pools, std::vector<ggml_tensor *> & before_nodes) {
        auto pin = [&](ggml_tensor * t, ggml_backend_t b) {
            // in the room the scheduler places what the plain layer pins to the host, from the buffers alone
            if (!(mode.room && b == host)) {
                ggml_backend_sched_set_tensor_backend(sched.get(), t, b);
            }
            return t;
        };
        // device: the block input and the weights. host: the caches and the index lists the host computes
        auto * cur   = pin(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1), dev);
        auto * wk    = pin(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, width), dev);
        auto * wK    = pin(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, kv_dim), dev);
        auto * wV    = pin(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, kv_dim), dev);
        auto * wq    = pin(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, kv_dim), dev);
        auto * wn    = pin(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width), dev);
        pin(cidx, cache_be);
        pin(ck, cache_be);
        pin(cv, cache_be);
        auto * idx   = pin(ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1), host);
        auto * ids   = pin(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_pools), host);
        auto * rep   = pin(ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_pools), host);
        auto * cells = pin(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 448), host);
        for (auto * t : { cur, wk, wK, wV, wq, wn, cidx, ck, cv, idx, ids, rep, cells }) {
            before_nodes.push_back(t);
        }
        const bool kv_pack  = mode.kv_pack;

        // device: the raw indexer key row, the attention key and value of the token
        auto * k_raw  = pin(ggml_mul_mat(ctx, wk, cur), dev);
        auto * pzero  = pin(ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1), 0.0f), dev);
        auto * packed = pin(ggml_concat(ctx, k_raw, pzero, 0), dev);  // [256, 1]: one cache row
        auto * kcur   = pin(ggml_mul_mat(ctx, wK, cur), dev);         // [512, 1]
        auto * vcur   = pin(ggml_mul_mat(ctx, wV, cur), dev);
        auto * qcur   = pin(ggml_mul_mat(ctx, wq, cur), dev);
        auto * wiq    = pin(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, width), dev);
        before_nodes.push_back(wiq);

        ggml_tensor * w_idx = packed;
        ggml_tensor * w_k   = kcur;
        ggml_tensor * w_v   = vcur;
        if (kv_pack) {
            // one dense source on the device, one transfer, one CPU copy that the three writers read through views
            auto * kv      = pin(ggml_concat(ctx, kcur, vcur, 0), dev);
            auto * all     = pin(ggml_concat(ctx, packed, kv, 0), dev);  // [256 + 1024, 1]
            auto * hostall = pin(ggml_cont(ctx, all), host);
            w_idx          = ggml_view_2d(ctx, hostall, 2 * width, 1, hostall->nb[1], 0);
            w_k = ggml_view_2d(ctx, hostall, kv_dim, 1, hostall->nb[1], ggml_row_size(GGML_TYPE_F32, 2 * width));
            w_v =
                ggml_view_2d(ctx, hostall, kv_dim, 1, hostall->nb[1], ggml_row_size(GGML_TYPE_F32, 2 * width + kv_dim));
        }
        auto build_k_write = [&]() {
            auto * a = pin(ggml_set_rows(ctx, ck, ggml_reshape_3d(ctx, w_k, kv_dim, 1, 1), idx), cache_be);
            auto * b = pin(ggml_set_rows(ctx, cv, ggml_reshape_3d(ctx, w_v, kv_dim, 1, 1), idx), cache_be);
            ggml_build_forward_expand(graph, a);
            ggml_build_forward_expand(graph, b);
            return std::make_pair(a, b);
        };
        // the raw key write, then the pooled key chain, as build_qsa_sel does
        auto * wr = pin(ggml_set_rows(ctx, cidx, ggml_reshape_3d(ctx, w_idx, 2 * width, 1, 1), idx), cache_be);
        ggml_build_forward_expand(graph, wr);

        auto *        key_gate = ggml_view_2d(ctx, cidx, width, n_cells, cidx->nb[1], 0);
        auto *        pooled_v = ggml_view_2d(ctx, cidx, width, n_cells, cidx->nb[1], ggml_row_size(cidx->type, width));
        auto *        rows     = pin(ggml_get_rows(ctx, key_gate, ids), cache_be);
        // the production reduction: the helper decides from the buffer of the cache, the pin is the scheduler's
        ggml_tensor * mean   = qwen4_kpool_reduce(ctx, rows, 4, mode.kpool_cpu, [&](ggml_tensor * t) { pin(t, host); });
        auto * normed = pin(ggml_mul(ctx, pin(ggml_rms_norm(ctx, mean, 1e-6f), dev), wn), dev);
        // the pool positions are one graph input of the step shared by every layer (leaf_98 in the archive): on the device here
        auto * npos   = pin(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pools), dev);
        before_nodes.push_back(npos);
        auto * rot = pin(ggml_rope_ext(ctx, ggml_reshape_3d(ctx, normed, width, 1, n_pools), npos, nullptr, width,
                                       GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f),
                         dev);
        auto * pooled_new = ggml_reshape_2d(ctx, rot, width, n_pools);
        auto * scat       = pin(ggml_set_rows(ctx, pooled_v, pooled_new, rep), cache_be);
        ggml_build_forward_expand(graph, scat);
        auto * gathered = pin(ggml_get_rows(ctx, pooled_v, cells), cache_be);  // the indexer keys, 448 pools

        if (mode.reorder) {
            ggml_build_forward_expand(graph, gathered);
        }
        // the indexer query is computed on the device from the block input, its consumer reads it before the keys
        auto * iq = pin(ggml_mul_mat(ctx, wiq, cur), dev);
        auto * score =
            pin(ggml_mul_mat(ctx, iq, ggml_reshape_2d(ctx, gathered, width, 448)), mode.idx_cpu ? host : dev);
        auto * mask = pin(ggml_cast(ctx, score, GGML_TYPE_F16), mode.idx_cpu ? host : dev);

        auto   kv_writes = build_k_write();
        // the attention on the host tier: reads both caches after their writes, the query and the mask
        auto * s_k       = pin(ggml_sum(ctx, kv_writes.first), cache_be);
        auto * s_v       = pin(ggml_sum(ctx, kv_writes.second), cache_be);
        auto * s_q       = pin(ggml_sum(ctx, qcur), host);
        auto * s_m       = pin(ggml_sum(ctx, mask), host);
        auto * att  = pin(ggml_add(ctx, pin(ggml_add(ctx, s_k, s_v), host), pin(ggml_add(ctx, s_q, s_m), host)), host);
        auto * gate = pin(ggml_sum(ctx, qcur), dev);
        auto * out  = pin(ggml_add(ctx, att, gate), dev);  // the gated output on the device
        ggml_build_forward_expand(graph, out);
        (void) out;
    };

    std::vector<ggml_tensor *> before_dummy;
    // reserve at the large pool count, then plan the decode graph
    {
        ggml_context_ptr ctx(ggml_init({ 64 << 20, nullptr, true }));
        auto *           graph = ggml_new_graph_custom(ctx.get(), 512, false);
        build(ctx.get(), graph, count_reserve, before_dummy);
        GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
        ggml_backend_sched_reset(sched.get());
    }
    res.replans = 0;
    ggml_context_ptr           ctx(ggml_init({ 64 << 20, nullptr, true }));
    auto *                     graph = ggml_new_graph_custom(ctx.get(), 512, false);
    std::vector<ggml_tensor *> unused;
    build(ctx.get(), graph, count, unused);
    std::vector<ggml_tensor *> before;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        for (auto * src : ggml_graph_node(graph, i)->src) {
            before.push_back(src);
        }
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    res.splits = ggml_backend_sched_get_n_splits(sched.get());
    std::vector<ggml_tensor *> seen;
    size_t                     index = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        for (auto * src : ggml_graph_node(graph, i)->src) {
            auto * orig = before[index++];
            if (src != orig && std::find(seen.begin(), seen.end(), src) == seen.end()) {
                seen.push_back(src);
                res.bytes += ggml_nbytes(src);
                res.names.push_back(std::string(orig->name) + ":" + std::to_string(ggml_nbytes(src)));
            }
        }
    }
    res.inputs = seen.size();
    return res;
}

// The counts of docs/backend/data/qwen4-decode-edges.md, section 3, one attention layer of one decode step: twelve
// copies in the archive, nine with the reduction on the CPU, ten with the three host cache writers
// packed, seven with both and the pooled key gather first, eleven with the indexer on the CPU, six with all of them.
// The splits are those of this skeleton, not of the model.
static void check_edge_census() {
    struct want {
        edge_opts    opts;
        const char * name;
        size_t       inputs;
    };

    const want cases[] = {
        { {},                            "plain",                     12 },
        { { true },                      "kpool_cpu",                 9  },
        { { false, true },               "kv_pack",                   10 },
        { { false, false, true },        "reorder",                   12 },
        { { true, true, true },          "kpool_cpu+kv_pack+reorder", 7  },
        { { false, false, false, true }, "idx_cpu",                   11 },
        { { true, true, true, true },    "all four",                  6  },
    };
    const auto base = run_edge_census({}, 1, 512);
    for (const auto & w : cases) {
        for (int count : { 1, 129, 512 }) {
            const auto r = run_edge_census(w.opts, count, 512);
            std::fprintf(stderr, "census mode=%s count=%d inputs=%zu bytes=%zu splits=%d replans=%d\n", w.name, count,
                         r.inputs, r.bytes, r.splits, r.replans);
            GGML_ASSERT(r.inputs == w.inputs);
            // every mode keeps the node set of the reserve at any pool count, so none re-plans
            GGML_ASSERT(r.replans == 0);
            if (w.opts.kpool_cpu) {
                // one copy of the mean, not four strided views of the rows
                const auto plain = run_edge_census({}, count, 512);
                GGML_ASSERT(count == 1 || r.bytes < plain.bytes);
                GGML_ASSERT(count != 512 || r.bytes * 5 < plain.bytes);
            }
            if (w.opts.idx_cpu) {
                // the pooled keys never cross: the indexer_k copy (229,376 B at 448 pools) and the mask are gone
                GGML_ASSERT(count != 1 || r.bytes + 200000 < base.bytes);
            }
            if (w.opts.kv_pack || w.opts.reorder) {
                GGML_ASSERT(r.splits < base.splits);
            }
        }
    }
}

// A layer whose caches are device memory has nothing to gain from a reduction on the CPU: with the opt-in set it builds
// the graph of today, the same copies of the same bytes and the same splits.
static void check_edge_census_device_kv() {
    for (int count : { 1, 129, 512 }) {
        edge_opts off;
        off.kv_dev   = true;
        edge_opts on = off;
        on.kpool_cpu = true;
        const auto a = run_edge_census(off, count, 512);
        const auto b = run_edge_census(on, count, 512);
        std::fprintf(stderr, "census device-kv count=%d inputs=%zu/%zu bytes=%zu/%zu splits=%d/%d\n", count, a.inputs,
                     b.inputs, a.bytes, b.bytes, a.splits, b.splits);
        GGML_ASSERT(a.inputs == b.inputs);
        GGML_ASSERT(a.bytes == b.bytes);
        GGML_ASSERT(a.splits == b.splits);
        GGML_ASSERT(a.names == b.names);
        GGML_ASSERT(a.replans == b.replans);
    }
}

// A decode step in the decode room: the indexer rows, K and V are one device layer's memory, so the layer has no copy
// and the graph one split. The same graph with the caches left in host memory must show copies, or the count is blind.
static void check_edge_census_room() {
    for (int count : { 1, 129, 512 }) {
        edge_opts room;
        room.room       = true;
        room.kv_dev     = true;
        edge_opts stale = room;
        stale.kv_dev    = false;
        const auto a    = run_edge_census(room, count, 512);
        const auto b    = run_edge_census(stale, count, 512);
        std::fprintf(stderr, "census room count=%d inputs=%zu bytes=%zu splits=%d replans=%d, host caches inputs=%zu\n",
                     count, a.inputs, a.bytes, a.splits, a.replans, b.inputs);
        for (const auto & name : a.names) {
            std::fprintf(stderr, "census room copy: %s\n", name.c_str());
        }
        GGML_ASSERT(a.inputs == 0);
        GGML_ASSERT(a.splits == 1);
        GGML_ASSERT(a.replans == 0);
        GGML_ASSERT(b.inputs > 0);
    }
}

static void check_qsa_sel_group() {
    // no lists: the mask, in either form
    GGML_ASSERT(qwen4_qsa_sel_group(false, false, 1, 1) == 0);
    GGML_ASSERT(qwen4_qsa_sel_group(false, true, 1, 1) == 0);
    // the decode room: a list per token for a step of up to 4 tokens, the mask past that
    GGML_ASSERT(qwen4_qsa_sel_group(true, true, 1, 1) == 1);
    GGML_ASSERT(qwen4_qsa_sel_group(true, true, 4, 4) == 1);
    GGML_ASSERT(qwen4_qsa_sel_group(true, true, 5, 5) == 0);
    GGML_ASSERT(qwen4_qsa_sel_group(true, true, 8, 1) == 0);
    // the host K and V: a list per token at few tokens per sequence, per 8 tokens for a prompt
    GGML_ASSERT(qwen4_qsa_sel_group(true, false, 1, 1) == 1);
    GGML_ASSERT(qwen4_qsa_sel_group(true, false, 8, 1) == 1);
    GGML_ASSERT(qwen4_qsa_sel_group(true, false, 9, 1) == 8);
    GGML_ASSERT(qwen4_qsa_sel_group(true, false, 64, 8) == 1);
    GGML_ASSERT(qwen4_qsa_sel_group(true, false, 72, 9) == 8);
    GGML_ASSERT(qwen4_qsa_sel_group(true, false, 512, 1) == 8);
}

// the scores come from the GPU: the list and mask ops follow them there unless the K they index is host memory
static void check_qsa_rows_pin() {
    enum { HOST_K_UNPINNED, HOST_K, DEVICE_K };

    for (int mode : { HOST_K_UNPINNED, HOST_K, DEVICE_K }) {
        auto gpu                   = dummy_sched_backend::make(1 << 27);
        auto cpu                   = dummy_sched_backend::make(1 << 27);
        gpu->device.iface.get_type = [](ggml_backend_dev_t) {
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        gpu->buffer_type.iface.is_host = [](ggml_backend_buffer_type_t) {
            return false;
        };
        ggml_backend_t             backends[] = { &gpu->backend, &cpu->backend };
        ggml_backend_buffer_type_t types[]    = { &gpu->buffer_type, &cpu->buffer_type };

        ggml_context_ptr        k_ctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
        auto *                  cache = ggml_new_tensor_2d(k_ctx.get(), GGML_TYPE_F16, width, 64);
        ggml_backend_buffer_ptr k_buf(ggml_backend_alloc_ctx_tensors_from_buft(
            k_ctx.get(), mode == DEVICE_K ? &gpu->buffer_type : &cpu->buffer_type));
        GGML_ASSERT(k_buf);

        ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, types, 2, 64, false, false));
        ggml_context_ptr       ctx(ggml_init({ 1 << 20, nullptr, true }));
        auto *                 graph  = ggml_new_graph_custom(ctx.get(), 64, false);
        auto *                 logits = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 16, 1);
        auto *                 blocks = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 4, 16);
        auto *                 extra  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 3, 1);
        ggml_set_input(blocks);
        ggml_set_input(extra);
        auto * score    = ggml_scale(ctx.get(), logits, 1.0f);
        auto * top_k    = ggml_top_k(ctx.get(), score, 4);
        auto * sel_rows = sim_top_k_rows(ctx.get(), top_k, score, blocks, extra, 64, 32, GGML_TYPE_I32);
        auto * sel      = sim_top_k_rows(ctx.get(), top_k, score, blocks, extra, 64, 32, GGML_TYPE_F16);
        ggml_build_forward_expand(graph, sel_rows);
        ggml_build_forward_expand(graph, sel);
        ggml_backend_sched_set_tensor_backend(sched.get(), score, backends[0]);

        auto * k = ggml_view_2d(ctx.get(), cache, width, 8, cache->nb[1], 0);
        if (mode != HOST_K_UNPINNED) {
            qwen4_qsa_rows_pin(k, sel_rows, sel, [&](ggml_tensor * t) {
                ggml_backend_sched_set_tensor_backend(sched.get(), t, backends[1]);
            });
        }
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
        for (auto * t : { sel_rows, sel }) {
            const bool on_cpu = ggml_backend_sched_get_tensor_backend(sched.get(), t) == backends[1];
            std::fprintf(stderr, "qsa rows pin mode=%d on_cpu=%d\n", mode, on_cpu);
            GGML_ASSERT(on_cpu == (mode == HOST_K));
        }
    }
}

int main() {
    check_qsa_sel_group();
    check_qsa_rows_pin();
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        for (int count : { 1, 7, 130 }) {
            check_kpool_cpu_math(type, count, 4);
        }
    }
    check_kpool_cpu_math(GGML_TYPE_F32, 5, 2);
    check_kpool_reduce_graph();
    check_kpool_cpu_default();
    check_kpool_measure_reserve();
    check_edge_census();
    check_edge_census_device_kv();
    check_edge_census_room();
    check_split(true, false);
    check_split(false, true);
    check_split(true, true);
    check_sched_copies(true);
    check_sched_copies(false);
    for (int count : { 1, 58, 129, 130 }) {
        check_math(count, 4);
    }
    check_layout(GGML_TYPE_F32, width, 4);
    check_layout(GGML_TYPE_F32, width / 2, 4);
    check_layout(GGML_TYPE_F32, width, 2);
    check_layout(GGML_TYPE_F16, width, 4);
    check_math(58, 2);
    check_pooled_key_value_decides_nothing();
    check_noise_control();
    check_decode_growth(3);
    return 0;
}
