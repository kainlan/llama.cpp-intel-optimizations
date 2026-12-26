#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

//
// The decode room (llama_kv_room): a memory with a room and a twin without one take the same operations, and every
// way to see the bytes agrees. A CPU buffer type stands for the room.
//

static constexpr uint32_t ROOM_KV_SIZE = 512;
static constexpr uint32_t ROOM_CELLS   = 256;  // the padded KV length of a short sequence
static constexpr uint32_t ROOM_N_LAYER = 2;
static constexpr uint32_t ROOM_POOLED  = 4;    // indexer_head_size: the pooled key at the end of an indexer row

// the K and V type of the room cases, which run once with each; the indexer is F16
static ggml_type room_type = GGML_TYPE_F16;

struct room_io_write : llama_io_write_i {
    std::vector<uint8_t> data;

    void write(const void * src, size_t size) override {
        const uint8_t * p = (const uint8_t *) src;
        data.insert(data.end(), p, p + size);
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t at = data.size();
        data.resize(at + size);
        ggml_backend_tensor_get(tensor, data.data() + at, offset, size);
    }

    size_t n_bytes() override { return data.size(); }
};

struct room_io_read : llama_io_read_i {
    const std::vector<uint8_t> & data;
    size_t                       at = 0;

    explicit room_io_read(const std::vector<uint8_t> & data) : data(data) {}

    void read(void * dst, size_t size) override {
        GGML_ASSERT(at + size <= data.size());
        memcpy(dst, data.data() + at, size);
        at += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        GGML_ASSERT(at + size <= data.size());
        ggml_backend_tensor_set(tensor, data.data() + at, offset, size);
        at += size;
    }

    size_t n_bytes() override { return at; }
};

// tokens of one sequence at consecutive positions
struct room_ubatch {
    std::vector<llama_token>    token;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id *> seq_id;
    std::vector<int32_t>        seq_idx;
    std::vector<int8_t>         output;
    llama_seq_id                seq;

    llama_ubatch ubatch = {};

    room_ubatch(llama_seq_id seq, llama_pos p0, uint32_t n) :
        token(n, 1),
        pos(n),
        n_seq_id(n, 1),
        seq_id(n, nullptr),
        seq_idx(LLAMA_MAX_SEQ, -1),
        output(n, 1),
        seq(seq) {
        std::iota(pos.begin(), pos.end(), p0);
        std::fill(seq_id.begin(), seq_id.end(), &this->seq);
        seq_idx[seq] = 0;

        ubatch.b_equal_seqs = true;
        ubatch.n_tokens     = n;
        ubatch.n_seq_tokens = n;
        ubatch.n_seqs       = 1;
        ubatch.n_seqs_unq   = 1;
        ubatch.n_pos        = 1;
        ubatch.token        = token.data();
        ubatch.pos          = pos.data();
        ubatch.n_seq_id     = n_seq_id.data();
        ubatch.seq_id       = seq_id.data();
        ubatch.seq_id_unq   = &this->seq;
        ubatch.seq_idx      = seq_idx.data();
        ubatch.output       = output.data();
    }
};

static std::unique_ptr<llama_memory_hybrid_idx> room_memory(const llama_model & model, bool with_room) {
    const llama_memory_hybrid::layer_filter_cb all = [](int32_t) {
        return true;
    };
    const llama_memory_hybrid::layer_filter_cb none = [](int32_t) {
        return false;
    };

    auto mem = std::make_unique<llama_memory_hybrid_idx>(model, false, room_type, room_type, false, ROOM_KV_SIZE, 0,
                                                         LLAMA_SWA_TYPE_NONE, GGML_TYPE_F16, GGML_TYPE_F16, 2, 2, 0,
                                                         false, false, true, all, none, all);
    if (with_room) {
        GGML_ASSERT(mem->room_create(ggml_backend_cpu_buffer_type(), ROOM_CELLS));
    }
    return mem;
}

// bytes that name what wrote them
static std::vector<uint8_t> room_pattern(uint32_t salt, uint32_t il, uint32_t kind, uint32_t cell, size_t size) {
    std::vector<uint8_t> res(size);
    for (size_t i = 0; i < size; ++i) {
        res[i] = (uint8_t) (salt * 31 + il * 7 + kind * 13 + cell * 3 + i + 1);
    }
    return res;
}

// a device queue: what it is given runs later, in order
struct room_queue {
    std::vector<std::function<void()>> ops;
    uint32_t                           n_waits = 0;

    void run() {
        for (const auto & op : ops) {
            op();
        }
        ops.clear();
    }

    bool wait() {
        ++n_waits;
        run();
        return true;
    }
};

static ggml_tensor * room_storage(ggml_tensor * t) {
    if (t->view_src) {
        GGML_ASSERT(t->view_offs == 0);
        return t->view_src;
    }
    return t;
}

// the K and V a graph of the current form names: attention K, attention V and indexer K of each layer
static std::vector<ggml_tensor *> room_graph_tensors(ggml_context *                 ctx,
                                                     const llama_kv_cache_context * attn,
                                                     const llama_kv_cache_context * idx) {
    std::vector<ggml_tensor *> res;
    for (uint32_t il = 0; il < ROOM_N_LAYER; ++il) {
        res.push_back(room_storage(attn->get_k(ctx, il)));
        res.push_back(room_storage(attn->get_v(ctx, il)));
        res.push_back(room_storage(idx->get_k(ctx, il)));
    }
    return res;
}

struct room_step_res {
    bool                       ok        = false;
    bool                       host_busy = false;  // the host graph wrote while the queue had work
    llama_kv_form              form      = LLAMA_KV_FORM_HOST;
    std::vector<ggml_tensor *> graph;              // what the step's graph names, valid while ctx lives
    ggml_context_ptr           ctx;
};

// One ubatch through the memory as its graph would see it: apply, then each token's rows and the pooled keys go into
// the tensors of the form. With `write` off the graph never ran. With a queue, a room graph runs on it.
static room_step_res room_step(llama_memory_hybrid_idx & mem,
                               llama_seq_id              seq,
                               llama_pos                 p0,
                               uint32_t                  n,
                               uint32_t                  salt,
                               bool                      write = true,
                               room_queue *              queue = nullptr) {
    room_ubatch ub(seq, p0, n);

    mem.get_mem_recr()->prepare({ ub.ubatch });
    const auto sinfos = mem.get_mem_attn()->prepare({ ub.ubatch });
    GGML_ASSERT(!sinfos.empty());

    llama_memory_hybrid_idx_context mctx(&mem, sinfos, sinfos, { ub.ubatch });

    room_step_res res;
    res.ok = mctx.apply();
    if (!res.ok) {
        return res;
    }
    res.form = mctx.get_kv_form();

    const llama_kv_cache_context * attn = mctx.get_attn();
    const llama_kv_cache_context * idx  = mctx.get_idx();

    ggml_context_ptr ctx_inp(ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true }));

    const uint32_t kpool  = mem.get_kpool();
    const uint32_t n_pool = mctx.get_n_kpool();
    const uint32_t n_new  = mctx.get_n_kpool_new();

    ggml_tensor *           k_idxs        = ggml_new_tensor_1d(ctx_inp.get(), GGML_TYPE_I64, n);
    ggml_tensor *           pool_cells    = ggml_new_tensor_1d(ctx_inp.get(), GGML_TYPE_I32, n_pool);
    ggml_tensor *           pool_idxs     = ggml_new_tensor_2d(ctx_inp.get(), GGML_TYPE_I32, kpool, n_pool);
    ggml_tensor *           pool_mask     = ggml_new_tensor_2d(ctx_inp.get(), GGML_TYPE_F16, n_pool, n);
    ggml_tensor *           tail_idxs     = ggml_new_tensor_2d(ctx_inp.get(), GGML_TYPE_I32, kpool - 1, n);
    ggml_tensor *           new_pool_idxs = ggml_new_tensor_2d(ctx_inp.get(), GGML_TYPE_I32, kpool, n_new);
    ggml_tensor *           new_pool_rep  = ggml_new_tensor_1d(ctx_inp.get(), GGML_TYPE_I64, n_new);
    ggml_backend_buffer_ptr buf(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx_inp.get(), ggml_backend_cpu_buffer_type()));

    attn->set_input_k_idxs(k_idxs, &ub.ubatch);
    mctx.set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep, &ub.ubatch);

    res.ctx.reset(ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true }));
    res.graph = room_graph_tensors(res.ctx.get(), attn, idx);

    if (write) {
        const int64_t * cells = (const int64_t *) k_idxs->data;
        const int64_t * reps  = (const int64_t *) new_pool_rep->data;

        auto set = [&](ggml_tensor * t, const std::vector<uint8_t> & data, size_t offset) {
            auto run = [t, data, offset]() {
                ggml_backend_tensor_set(t, data.data(), offset, data.size());
            };
            if (queue != nullptr && res.form == LLAMA_KV_FORM_ROOM) {
                queue->ops.push_back(run);
            } else {
                res.host_busy = res.host_busy || (queue != nullptr && !queue->ops.empty());
                run();
            }
        };

        for (uint32_t il = 0; il < ROOM_N_LAYER; ++il) {
            for (uint32_t kind = 0; kind < 3; ++kind) {
                ggml_tensor * t = res.graph[3 * il + kind];

                const size_t row = ggml_row_size(t->type, t->ne[0]);

                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t cell = (uint32_t) cells[i];
                    const auto     data = room_pattern(salt, il, kind, cell, row);
                    set(t, data, cell * t->nb[1]);
                }
            }

            // the pooled key of each re-pooled block, in the tail of the indexer row of its representative cell
            ggml_tensor * t      = res.graph[3 * il + 2];
            const size_t  pooled = ggml_row_size(t->type, ROOM_POOLED);
            for (uint32_t i = 0; i < n_new; ++i) {
                const uint32_t cell = (uint32_t) reps[i];
                const auto     data = room_pattern(salt + 101, il, 3, cell, pooled);
                set(t, data, cell * t->nb[1] + ggml_row_size(t->type, t->ne[0]) - pooled);
            }
        }
    }

    return res;
}

static void room_expect(bool ok, const char * what, const char * name) {
    if (!ok) {
        fprintf(stderr, "decode room, %s: %s\n", name, what);
        GGML_ABORT("decode room");
    }
}

static std::vector<uint8_t> room_state(const llama_memory_hybrid_idx & mem) {
    room_io_write io;
    mem.state_write(io);
    return io.data;
}

// copies like the room's own, failing once `budget` copies are spent; with a queue, they run on it
static llama_kv_room::copy_t room_copy_limited(const int * budget, int * used, room_queue * queue = nullptr) {
    return [budget, used, queue](const ggml_tensor * src, ggml_tensor * dst, size_t offset, size_t size) {
        if (*used >= *budget) {
            return false;
        }
        ++*used;
        auto run = [src, dst, offset, size]() {
            std::vector<uint8_t> tmp(size);
            ggml_backend_tensor_get(src, tmp.data(), offset, size);
            ggml_backend_tensor_set(dst, tmp.data(), offset, size);
        };
        if (queue != nullptr) {
            queue->ops.push_back(run);
        } else {
            run();
        }
        return true;
    };
}

struct room_pair {
    const char * name;

    std::unique_ptr<llama_memory_hybrid_idx> dev;   // with a room
    std::unique_ptr<llama_memory_hybrid_idx> host;  // without

    uint32_t  salt     = 0;
    llama_pos next[2]  = { 0, 0 };
    bool      may_fail = false;    // apply() may fail for the memory with the room
    uint32_t  n_failed = 0;        // the times it did

    room_queue * queue = nullptr;  // runs the room's copies and graphs, when set

    room_pair(const llama_model & model, const char * name) :
        name(name),
        dev(room_memory(model, true)),
        host(room_memory(model, false)) {}

    // the room's copies and graphs go through `q`, the copies failing once `budget` are spent
    void use_queue(room_queue * q, const int * budget, int * used) {
        queue = q;
        dev->get_room()->set_copy(room_copy_limited(budget, used, q), [q]() { return q->wait(); });
    }

    // the same ubatch through both; then the tensors the two graphs name hold the same rows in every used cell
    llama_kv_form step(uint32_t n = 1, llama_seq_id seq = 0, bool write = true) {
        ++salt;
        const room_step_res d = room_step(*dev, seq, next[seq], n, salt, write, queue);
        // a graph that the memory with the room could not build did not run in the twin either
        const room_step_res h = room_step(*host, seq, next[seq], n, salt, write && d.ok);
        room_expect((d.ok || may_fail) && h.ok, "apply() failed", name);
        room_expect(h.form == LLAMA_KV_FORM_HOST, "a memory without a room left the host form", name);
        room_expect(!d.host_busy, "the host graph wrote while the queue had work", name);
        // the device gets to the room step on its own
        if (queue != nullptr && d.form == LLAMA_KV_FORM_ROOM) {
            queue->run();
        }
        // as llama_context does after a failed step
        if (!d.ok) {
            ++n_failed;
            seq_rm(seq, next[seq], -1);
            return LLAMA_KV_FORM_HOST;
        }
        next[seq] += n;

        const int64_t used = host->get_mem_attn()->get_cells(seq).used_max_p1();
        for (size_t t = 0; t < d.graph.size(); ++t) {
            const size_t         row = ggml_row_size(d.graph[t]->type, d.graph[t]->ne[0]);
            std::vector<uint8_t> a(row);
            std::vector<uint8_t> b(row);
            for (int64_t cell = 0; cell < std::min(used, d.graph[t]->ne[1]); ++cell) {
                ggml_backend_tensor_get(d.graph[t], a.data(), cell * d.graph[t]->nb[1], row);
                ggml_backend_tensor_get(h.graph[t], b.data(), cell * h.graph[t]->nb[1], row);
                if (a != b) {
                    fprintf(stderr, "tensor %s, cell %d, token %u\n", d.graph[t]->name, (int) cell, salt);
                    room_expect(false, "the graph of the step reads other bytes than the host twin", name);
                }
            }
        }

        return d.form;
    }

    // A check of a draft: n tokens under the caller's mark, of which all but the first n_keep are then dropped.
    llama_kv_form check(uint32_t n, uint32_t n_keep, llama_seq_id seq = 0, bool write = true) {
        const llama_pos end = next[seq] + n_keep;
        dev->get_room()->set_check_batch(true);
        const llama_kv_form form = step(n, seq, write);
        dev->get_room()->set_check_batch(false);
        // a failed step kept nothing
        if (next[seq] >= end) {
            if (n_keep < n) {
                seq_rm(seq, end, -1);
            }
            next[seq] = end;
        }
        return form;
    }

    // one-token steps that each run in the room
    void room_steps(int n, llama_seq_id seq = 0) {
        for (int i = 0; i < n; ++i) {
            room_expect(step(1, seq) == LLAMA_KV_FORM_ROOM, "a decode step is not in the room", name);
        }
    }

    // room steps enough that the stay is long: the first one-token batch after the next move back moves in again
    void long_stay(llama_seq_id seq = 0) { room_steps(llama_kv_room_stay::MIN_STAY, seq); }

    // what a state save sees, which first copies back what only the room holds
    void check_state() const {
        room_expect(room_state(*dev) == room_state(*host), "the saved state differs from the host twin's", name);
    }

    void seq_rm(llama_seq_id seq, llama_pos p0, llama_pos p1) {
        room_expect(dev->seq_rm(seq, p0, p1) == host->seq_rm(seq, p0, p1), "seq_rm differs", name);
    }

    // only a whole sequence copies, into one that holds nothing
    void seq_cp(llama_seq_id src, llama_seq_id dst) {
        seq_rm(dst, -1, -1);
        dev->seq_cp(src, dst, -1, -1);
        host->seq_cp(src, dst, -1, -1);
        next[dst] = next[src];
    }

    // of the two sequences, `seq` stays
    void seq_keep(llama_seq_id seq) {
        dev->seq_keep(seq);
        host->seq_keep(seq);
        next[1 - seq] = 0;
    }
};

// the CPU buffer type, with room for `room_buffers_left` buffers
static int room_buffers_left = 0;

static ggml_backend_buffer_t room_alloc_limited(ggml_backend_buffer_type_t, size_t size) {
    if (room_buffers_left <= 0) {
        return nullptr;
    }
    --room_buffers_left;

    return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
}

// the CPU buffer type, counting the buffers it freed
static int room_buffers_freed                       = 0;
static void (*room_free_cpu)(ggml_backend_buffer_t) = nullptr;

static void room_free_counted(ggml_backend_buffer_t buffer) {
    ++room_buffers_freed;
    room_free_cpu(buffer);
}

static ggml_backend_buffer_t room_alloc_counted(ggml_backend_buffer_type_t, size_t size) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (buffer != nullptr) {
        room_free_cpu             = buffer->iface.free_buffer;
        buffer->iface.free_buffer = room_free_counted;
    }
    return buffer;
}

// sets an environment variable, or clears it when value is null
static void room_set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// a room holds one buffer a layer, and one more for the rotation matrices that a quantized type turns on
static int room_buffers_expected() {
    return (int) ROOM_N_LAYER + (ggml_is_quantized(room_type) ? 1 : 0);
}

static void test_decode_room() {
    // a room reads its hooks when it is made: a caller's environment must not change what is tested here
    room_set_env("LLAMA_ATTN_ROT_DISABLE", nullptr);
    room_set_env("GGML_SYCL_KV_DECODE_ROOM_HOST", nullptr);
    room_set_env("GGML_SYCL_KV_DECODE_ROOM_MOVE_EVERY", nullptr);
    room_set_env("GGML_SYCL_KV_DECODE_ROOM_SHADOW", nullptr);

    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
    init_model(*model, ROOM_N_LAYER);
    // a head of a quantized type is a whole number of blocks
    model->hparams.n_embd_head_k_full = model->hparams.n_embd_head_v_full = ggml_blck_size(room_type) > 1 ? 64 : 4;
    model->hparams.indexer_head_size = ROOM_POOLED;
    model->hparams.indexer_kpool     = 2;
    model->hparams.indexer_kpool_row = 2;

    // a prompt in host form, decode steps in the room, the state save reads what the room wrote
    {
        room_pair m(*model, "write in the room, save the state");
        room_expect(m.step(5) == LLAMA_KV_FORM_HOST, "a prompt ubatch is not host form", m.name);
        m.long_stay();
        m.check_state();
        // the records are cleared by the copies, the next steps are still complete
        m.room_steps(3);
        m.check_state();
    }

    // the control arm: the room is held but every step runs in host form, so no cell is copied
    {
        room_queue q;  // outlives the memory
        const int  budget = INT_MAX;
        int        used   = 0;
        room_set_env("GGML_SYCL_KV_DECODE_ROOM_HOST", "1");
        room_pair m(*model, "host-only control");
        room_set_env("GGML_SYCL_KV_DECODE_ROOM_HOST", nullptr);
        m.use_queue(&q, &budget, &used);

        m.step(5);
        for (int i = 0; i < 4; ++i) {
            room_expect(m.step() == LLAMA_KV_FORM_HOST, "a decode step is not host form", m.name);
        }
        m.check_state();
        room_expect(used == 0, "a cell was copied", m.name);
    }

    // a state read writes host bytes the room must pick up
    {
        room_pair m(*model, "state read");
        m.step(5);
        const std::vector<uint8_t> saved = room_state(*m.host);
        const llama_pos            end   = m.next[0];
        m.long_stay();
        for (llama_memory_hybrid_idx * mem : { m.dev.get(), m.host.get() }) {
            room_io_read io(saved);
            mem->state_read(io);
        }
        m.next[0] = end;
        room_expect(m.step() == LLAMA_KV_FORM_ROOM, "a decode step is not in the room", m.name);
        m.check_state();
    }

    // a sequence state read writes host cells of which the room holds newer bytes: the full read above clears the
    // cache first, which records every cell, so only this one needs the record of the read itself
    {
        room_pair m(*model, "sequence state read");
        m.step(3, 0);
        m.step(2, 1);
        m.step(1, 0);
        room_io_write saved;
        m.host->state_write(saved, 0, 0);
        const llama_pos end = m.next[0];
        // other bytes go into the cells the sequence held, in the room
        m.seq_rm(0, 0, -1);
        m.next[0] = 0;
        m.room_steps(4);
        // steps of the other sequence, which keep the cells above, so that the step after the read moves in at once
        m.long_stay(1);
        for (llama_memory_hybrid_idx * mem : { m.dev.get(), m.host.get() }) {
            room_io_read io(saved.data);
            mem->state_read(io, 0, 0);
        }
        m.next[0] = end;
        room_expect(m.step(1, 0) == LLAMA_KV_FORM_ROOM, "a decode step is not in the room", m.name);
        m.check_state();
    }

    // clear zeroes the host bytes, the room must not keep the old ones
    {
        room_pair m(*model, "clear");
        m.step(9);
        m.long_stay();
        m.dev->clear(true);
        m.host->clear(true);
        m.next[0] = 0;
        m.step(3);
        m.room_steps(1);
        m.check_state();
    }

    // removed cells are refilled by later steps
    {
        room_pair m(*model, "seq_rm and refill");
        m.step(8);
        m.step();
        m.step();
        m.seq_rm(0, 4, -1);
        m.next[0] = 4;
        for (int i = 0; i < 5; ++i) {
            m.step();
        }
        m.check_state();
    }

    // a removed middle range stales the pools above it: a step then writes the pooled key of a block whose
    // representative cell is below the cells it appends
    {
        room_pair m(*model, "pooled row below the frontier");
        m.step(10);
        m.step();
        m.long_stay(1);  // of the other sequence, so that the pools of the first one stay as they are
        m.check_state();
        m.seq_rm(0, 2, 4);
        room_expect(m.step() == LLAMA_KV_FORM_ROOM, "a decode step is not in the room", m.name);
        m.step();
        m.check_state();
    }

    // drafts of 1 to 3 tokens checked in the room, rejected at each position; the next step is a room step, or a move
    // back and a host step, which write over the rejected cells
    for (const bool to_host : { false, true }) {
        room_pair m(*model, to_host ? "check batches, moves between" : "check batches");
        int       budget = INT_MAX;
        int       used   = 0;
        m.dev->get_room()->set_copy(room_copy_limited(&budget, &used));
        m.step(5);
        for (uint32_t n = 2; n <= 4; ++n) {
            for (uint32_t n_keep = 0; n_keep <= n; ++n_keep) {
                m.long_stay();
                room_expect(m.check(n, n_keep) == LLAMA_KV_FORM_ROOM, "a check batch is not in the room", m.name);
                if (to_host) {
                    m.check_state();
                    // a host write gives the move in a cell to copy
                    m.dev->get_room()->mark(LLAMA_KV_FORM_HOST, 0);
                    budget = used;
                    room_expect(m.step() == LLAMA_KV_FORM_HOST, "a move in with no copies passed", m.name);
                    budget = INT_MAX;
                }
                m.long_stay();
                // a batch of as many rows without the mark is a prompt's
                room_expect(m.step(n) == LLAMA_KV_FORM_HOST, "an unmarked batch is not host form", m.name);
                m.seq_rm(0, 5, -1);
                m.next[0] = 5;
            }
        }
        m.check_state();
    }

    // a step that applied but never ran leaves the bytes as they were
    {
        room_pair m(*model, "failed step");
        m.step(6);
        m.step();
        m.step(1, 0, false);
        m.next[0] -= 1;
        m.seq_rm(0, m.next[0], -1);
        m.check_state();
    }

    // a copy that fails leaves the call repeatable: before the room is used, and before a host reader
    {
        room_pair m(*model, "failed copies");
        int       budget = 1000000;
        int       used   = 0;
        m.dev->get_room()->set_copy(room_copy_limited(&budget, &used));

        m.step(5);
        // every point a move into the room can fail at, one copy later each time: the step falls back to the host
        // tensors, and the failed move is repeated in full
        int n_failed = 0;
        for (;; ++n_failed) {
            budget = used + n_failed;
            if (m.step() == LLAMA_KV_FORM_ROOM) {
                break;
            }
            room_expect(n_failed < 100, "no move into the room succeeds", m.name);
        }
        room_expect(n_failed > 1, "a move into the room with no copies to spend passed", m.name);
        budget = 1000000;
        m.step();
        m.step();

        // and every point a move back can fail at, for a host-form step: apply() fails and can be repeated
        budget                     = used;
        const room_step_res failed = room_step(*m.dev, 0, m.next[0] + 100, 2, m.salt, false);
        room_expect(!failed.ok, "apply() passed although the room's cells could not be copied back", m.name);
        budget                   = used + 1;
        const room_step_res half = room_step(*m.dev, 0, m.next[0] + 200, 2, m.salt, false);
        room_expect(!half.ok, "apply() passed after a part of the room's cells was copied back", m.name);
        budget     = used;
        bool threw = false;
        try {
            room_state(*m.dev);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        room_expect(threw, "a state save passed although the room's cells could not be copied back", m.name);
        budget = 1000000;
        m.seq_rm(0, m.next[0], -1);
        m.check_state();
    }

    // a sequence state read and a state clear that cannot take the room's cells back change nothing
    {
        room_pair m(*model, "failed take back before a host write");
        int       budget = INT_MAX;
        int       used   = 0;
        m.dev->get_room()->set_copy(room_copy_limited(&budget, &used));

        m.step(3, 0);
        m.step(2, 1);
        room_io_write saved;
        m.host->state_write(saved, 0, 0);
        m.seq_rm(0, 0, -1);
        m.next[0] = 0;
        // one cell more than was saved, so a read that stops half way shows in the cells
        for (int i = 0; i < 4; ++i) {
            m.step();
        }
        m.long_stay(1);  // of the other sequence, so that the step after the failed read moves in at once

        budget     = used;
        bool threw = false;
        try {
            room_io_read io(saved.data);
            m.dev->state_read(io, 0, 0);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        room_expect(threw, "a sequence state read passed although the room's cells could not be copied back", m.name);
        budget = INT_MAX;
        m.check_state();
        m.room_steps(1);

        budget = used;
        threw  = false;
        try {
            m.dev->get_mem_attn()->state_clear(0);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        room_expect(threw, "a state clear passed although the room's cells could not be copied back", m.name);
        budget = INT_MAX;
        m.check_state();
        m.step();
        m.check_state();
    }

    // a clear that cannot take the room's cells back drops them: the memory works on while copies keep failing
    {
        room_pair m(*model, "clear with failing copies");
        int       budget = INT_MAX;
        int       used   = 0;
        m.dev->get_room()->set_copy(room_copy_limited(&budget, &used));

        m.step(5);
        m.long_stay();
        budget = used;
        m.dev->clear(true);
        m.host->clear(true);
        m.next[0] = 0;
        m.step(3);
        budget = INT_MAX;
        m.room_steps(1);
        m.check_state();
    }

    // a room that not every layer gets a buffer for is not made
    {
        struct ggml_backend_buffer_type buft = *ggml_backend_cpu_buffer_type();
        buft.iface.alloc_buffer              = room_alloc_limited;

        auto mem          = room_memory(*model, false);
        room_buffers_left = room_buffers_expected() - 1;
        room_expect(!mem->room_create(&buft, ROOM_CELLS) && mem->get_room() == nullptr,
                    "a room came up without a buffer for every layer", "too few buffers");
        room_buffers_left = room_buffers_expected();
        room_expect(mem->room_create(&buft, ROOM_CELLS), "no room with a buffer for every layer", "too few buffers");
    }

    // past the room's cells the steps run on the host tensors, with the room's cells copied back
    {
        room_pair m(*model, "step past the room");
        m.step(ROOM_CELLS - 3);
        for (uint32_t i = 0; i < 6; ++i) {
            const llama_kv_form expected = i < 3 ? LLAMA_KV_FORM_ROOM : LLAMA_KV_FORM_HOST;
            room_expect(m.step() == expected, "wrong form at the room's last cell", m.name);
        }
        m.check_state();
    }

    // queued copies and room graphs: no wait to move in, one wait to move back, before the host touches the KV
    {
        room_queue q;  // outlives the memory
        int        budget = INT_MAX;
        int        used   = 0;
        room_pair  m(*model, "queued moves");
        m.use_queue(&q, &budget, &used);

        m.step(5);
        m.long_stay();
        room_expect(q.n_waits == 0, "a move into the room or a room step waited", m.name);
        m.step(2);
        room_expect(q.n_waits == 1, "a move back did not wait once", m.name);
        m.room_steps(3);
        m.check_state();
        room_expect(q.n_waits == 2, "a state save did not wait once for the room", m.name);
    }

    // a move into the room that fails part way has queued copies that read the host: the host step waits for them
    {
        room_queue q;
        int        budget = INT_MAX;
        int        used   = 0;
        room_pair  m(*model, "queued move in that fails");
        m.use_queue(&q, &budget, &used);

        m.step(5);
        budget = used + 1;
        room_expect(m.step() == LLAMA_KV_FORM_HOST, "a step ran in the room after a failed move in", m.name);
        room_expect(q.n_waits == 1, "the host step did not wait for the queued copies", m.name);
        budget = INT_MAX;
        room_expect(m.step() == LLAMA_KV_FORM_ROOM, "a decode step is not in the room", m.name);
        m.check_state();
    }

    // a move back that fails part way waits for what it queued, so nothing writes the host later
    {
        room_queue q;
        int        budget = INT_MAX;
        int        used   = 0;
        room_pair  m(*model, "queued move back that fails");
        m.use_queue(&q, &budget, &used);

        m.step(5);
        m.step();
        m.step();
        budget     = used + 1;
        bool threw = false;
        try {
            room_state(*m.dev);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        room_expect(threw, "a state save passed although the room's cells could not be copied back", m.name);
        room_expect(q.n_waits == 1 && q.ops.empty(), "a failed move back left copies queued", m.name);
        budget = INT_MAX;
        m.check_state();
    }

    // the room's buffers go only after the queued room steps, one that needed no copy too
    {
        room_queue q;
        int        budget = INT_MAX;
        int        used   = 0;
        room_pair  m(*model, "destroy with a queued step");
        m.use_queue(&q, &budget, &used);

        m.step(5);
        m.long_stay();
        m.check_state();  // the room now has every cell
        const int           copies = used;
        const room_step_res last   = room_step(*m.dev, 0, m.next[0], 1, ++m.salt, true, &q);
        room_expect(last.ok && last.form == LLAMA_KV_FORM_ROOM, "a decode step is not in the room", m.name);
        room_expect(used == copies && !q.ops.empty(), "the step was not queued alone", m.name);
        const uint32_t n_waits = q.n_waits;
        m.dev.reset();
        room_expect(q.n_waits == n_waits + 1, "the room's buffers went without waiting for the queued step", m.name);
    }

    // a release drops the recordings once, after the queued steps and before the buffers go, and copies nothing back:
    // by the destructor alone, and by a release before it
    for (const bool release_first : { false, true }) {
        struct ggml_backend_buffer_type buft = *ggml_backend_cpu_buffer_type();
        buft.iface.alloc_buffer              = room_alloc_counted;

        room_queue q;  // outlives the memory
        int        budget  = INT_MAX;
        int        used    = 0;
        uint32_t   n_drops = 0;
        room_pair  m(*model, release_first ? "release, then destroy" : "destroy with recordings");
        m.dev = room_memory(*model, false);
        room_expect(m.dev->room_create(&buft, ROOM_CELLS), "no room", m.name);
        m.use_queue(&q, &budget, &used);
        room_buffers_freed = 0;
        m.dev->get_room()->set_drop_recordings([&]() {
            ++n_drops;
            room_expect(q.ops.empty(), "the recordings were dropped while a step was queued", m.name);
            room_expect(room_buffers_freed == 0, "the recordings were dropped after a buffer of the room", m.name);
        });

        m.step(5);
        m.step();
        const int           copies = used;
        const room_step_res last   = room_step(*m.dev, 0, m.next[0], 1, ++m.salt, true, &q);
        room_expect(last.ok && last.form == LLAMA_KV_FORM_ROOM && !q.ops.empty(), "no room step is queued", m.name);
        if (release_first) {
            m.dev->get_room()->drop_recordings();
            room_expect(n_drops == 1, "a release did not drop the recordings", m.name);
        }
        m.dev.reset();
        room_expect(n_drops == 1, "the recordings were not dropped exactly once", m.name);
        room_expect(room_buffers_freed == room_buffers_expected(), "not every buffer of the room was freed", m.name);
        room_expect(used == copies, "a release copied cells back", m.name);
    }

    // random prompts, decode steps, edits, state saves and restores and failures of two sequences, with queued copies
    // that fail in either direction
    uint32_t n_refused_steps = 0;
    uint32_t n_refused_reads = 0;
    uint32_t n_copies_of_seq = 0;
    uint32_t n_keeps         = 0;
    uint32_t n_room_checks   = 0;
    for (uint32_t seed = 1; seed <= 20; ++seed) {
        room_queue q;  // outlives the memory
        room_pair  m(*model, "random");
        uint32_t   rng  = seed;
        auto       rand = [&](uint32_t n) {
            rng = rng * 1664525u + 1013904223u;
            return (rng >> 16) % n;
        };
        int budget = INT_MAX;
        int used   = 0;
        m.use_queue(&q, &budget, &used);
        m.may_fail = true;
        // the next copy, or one a few copies later, fails
        auto limit = [&]() {
            budget = used + rand(8);
        };

        std::vector<uint8_t> saved;
        llama_pos            saved_next[2] = { 0, 0 };
        std::vector<uint8_t> saved_seq;
        llama_pos            saved_seq_next = 0;
        uint32_t             n_room         = 0;

        m.step(2, 0);
        m.step(2, 1);
        for (int op = 0; op < 120; ++op) {
            const llama_seq_id seq = rand(2);
            budget                 = INT_MAX;
            // every one-token step may move in: the run compares bytes, the stay rule has its own test
            m.dev->get_room()->get_stay() = llama_kv_room_stay{};
            switch (rand(26)) {
                case 0:
                    m.step(2 + rand(6), seq);
                    break;
                case 1:
                    {
                        const llama_pos p0 = rand(m.next[seq] + 1);
                        m.seq_rm(seq, p0, -1);
                        m.next[seq] = p0;
                    }
                    break;
                case 2:
                    {
                        // a middle range: fails for nothing, stales the pools from p0
                        const llama_pos p0 = rand(m.next[seq] + 1);
                        m.seq_rm(seq, p0, p0 + 1 + rand(3));
                    }
                    break;
                case 3:
                    m.check_state();
                    break;
                case 4:
                    saved = room_state(*m.host);
                    std::copy(m.next, m.next + 2, saved_next);
                    break;
                case 5:
                    if (!saved.empty()) {
                        limit();
                        {
                            room_io_read io(saved);
                            m.dev->state_read(io);
                        }
                        room_io_read io(saved);
                        m.host->state_read(io);
                        std::copy(saved_next, saved_next + 2, m.next);
                    }
                    break;
                case 6:
                    limit();
                    m.dev->clear(true);
                    m.host->clear(true);
                    m.next[0] = 0;
                    m.next[1] = 0;
                    break;
                case 7:
                    {
                        room_io_write io;
                        m.host->state_write(io, seq, 0);
                        saved_seq      = io.data;
                        saved_seq_next = m.next[seq];
                    }
                    break;
                case 8:
                case 9:
                    // one sequence's state, into either sequence
                    if (saved_seq_next > 0) {
                        if (rand(2) == 0) {
                            limit();
                        }
                        try {
                            room_io_read io(saved_seq);
                            m.dev->state_read(io, seq, 0);
                        } catch (const std::runtime_error & err) {
                            room_expect(strstr(err.what(), "decode room") != nullptr,
                                        "a sequence state read failed for another reason", m.name);
                            ++n_refused_reads;
                            break;
                        }
                        room_io_read io(saved_seq);
                        m.host->state_read(io, seq, 0);
                        m.next[seq] = saved_seq_next;
                    }
                    break;
                case 10:
                    // a step that applied but never ran
                    {
                        const llama_pos p0 = m.next[seq];
                        m.step(1 + rand(2), seq, false);
                        m.seq_rm(seq, p0, -1);
                        m.next[seq] = p0;
                    }
                    break;
                case 11:
                case 12:
                    limit();
                    m.step(rand(3) == 0 ? 2 : 1, seq);
                    break;
                case 13:
                    limit();
                    try {
                        room_state(*m.dev);
                    } catch (const std::runtime_error &) {
                    }
                    break;
                case 14:
                    // the two sequences then share cells and pooled rows
                    m.seq_cp(seq, 1 - seq);
                    ++n_copies_of_seq;
                    break;
                case 15:
                    m.seq_keep(seq);
                    ++n_keeps;
                    break;
                case 16:
                case 17:
                case 18:
                    // a check batch, its draft rejected anywhere; a copy may fail, or the graph never run
                    {
                        if (rand(3) == 0) {
                            limit();
                        }
                        const uint32_t n      = 2 + rand(3);
                        const bool     ran    = rand(6) != 0;
                        const uint32_t n_keep = ran ? rand(n + 1) : 0;
                        n_room_checks += m.check(n, n_keep, seq, ran) == LLAMA_KV_FORM_ROOM;
                    }
                    break;
                default:
                    n_room += m.step(1, seq) == LLAMA_KV_FORM_ROOM;
                    break;
            }
        }
        budget = INT_MAX;
        m.check_state();
        room_expect(n_room > 0, "no step of the run was in the room", m.name);
        n_refused_steps += m.n_failed;
    }
    room_expect(n_refused_steps > 0 && n_refused_reads > 0, "no copy of the run failed a step and a state read",
                "random");
    room_expect(n_room_checks > 0, "no check batch of the run was in the room", "random");
    room_expect(n_copies_of_seq > 0 && n_keeps > 0, "the run copied or kept no sequence", "random");
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    llama_backend_init();

    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_NVFP4 }) {
        room_type = type;
        fprintf(stderr, "decode room with %s K and V\n", ggml_type_name(type));
        test_decode_room();
    }
    room_type = GGML_TYPE_F16;

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0, LLAMA_KV_INTENT_HOST_BYTES) ==
                            source.get_k_storage(2, LLAMA_KV_INTENT_HOST_BYTES));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // a KV type no backend can write into the layer's buffer is refused when the cache is built, by name, instead of
    // reaching the scheduler's pre-allocated-tensor abort at the first graph (llama.cpp-ol6a)
    {
        ggml_backend_dev_t         cpu      = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        GGML_ASSERT(cpu != nullptr);

        // the CPU writes every cache type it has a from_float for; the IQ2/IQ3/IQ1 types it does not
        for (ggml_backend_dev_t dev : { cpu, (ggml_backend_dev_t) nullptr }) {
            for (ggml_type type :
                 { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0,
                   GGML_TYPE_Q4_1, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_NVFP4 }) {
                GGML_ASSERT(llama_kv_cache_type_writable(dev, cpu_buft, type));
            }
            GGML_ASSERT(!llama_kv_cache_type_writable(dev, cpu_buft, GGML_TYPE_IQ2_XXS));
        }

        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        // K alone, V alone, and both: one refusal that names every unwritable cache and, since the CPU writes F16,
        // the F16 hint for each in both of its spellings
        const std::string hint_k = "-ctk f16 (type_k = GGML_TYPE_F16)";
        const std::string hint_v = "-ctv f16 (type_v = GGML_TYPE_F16)";
        for (int bad = 1; bad <= 3; ++bad) {
            const bool      bad_k  = bad & 1;
            const bool      bad_v  = bad & 2;
            const ggml_type type_k = bad_k ? GGML_TYPE_IQ2_XXS : GGML_TYPE_F16;
            const ggml_type type_v = bad_v ? GGML_TYPE_IQ2_XXS : GGML_TYPE_F16;
            std::string     what;
            try {
                llama_kv_cache kv(*model, false, model->hparams, type_k, type_v, false, false, true, 32, 1, 0,
                                  LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            } catch (const std::runtime_error & err) {
                what = err.what();
            }
            std::string named;
            std::string hints;
            if (bad_k) {
                named = "iq2_xxs for K";
                hints = hint_k;
            }
            if (bad_v) {
                named += std::string(bad_k ? " and " : "") + "iq2_xxs for V";
                hints += std::string(bad_k ? " and " : "") + hint_v;
            }
            const std::string expected = "KV cache type " + named +
                                         " cannot be written on CPU (buffer CPU): no backend runs SET_ROWS into " +
                                         (bad_k && bad_v ? "those types" : "that type") + " there; use " + hints;
            if (what != expected) {
                fprintf(stderr, "refusal mismatch:\n  got:      %s\n  expected: %s\n", what.c_str(), expected.c_str());
                GGML_ABORT("KV cache type refusal text");
            }
        }
        // The branch that drops the "; use ..." hint when F16 itself is not writable is not reachable here, since
        // the CPU always writes F16; it is untested.
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    llama_backend_free();
    return 0;
}
