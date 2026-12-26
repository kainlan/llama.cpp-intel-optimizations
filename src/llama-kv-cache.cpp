#include "llama-kv-cache.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
#    include "ggml-sycl.h"
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
struct llama_kv_cache_sycl_hooks {
    decltype(&ggml_backend_sycl_kv_buffer_type_from_dev)       kv_buft            = nullptr;
    decltype(&ggml_backend_sycl_push_kv_layer_mask_from_dev)   push_mask          = nullptr;
    decltype(&ggml_backend_sycl_cancel_kv_layer_mask_from_dev) cancel_mask        = nullptr;
    decltype(&ggml_backend_sycl_kv_host_buffer_type)           kv_host_buft       = nullptr;
    decltype(&ggml_backend_sycl_kv_layer_on_device_from_dev)   kv_layer_on_device = nullptr;
};

// Fork-local constraint (llama.cpp-y36c): a pushed KV layer mask is staged for
// exactly one buffer allocation and must not outlive it. The allocation below
// can throw, and a mask that survives would be applied to whichever model
// allocates next on that device. This guard closes the handoff window on every
// exit path, including the throwing one, so the SYCL side never has to guess
// whether a staged mask is still wanted. It is scoped to the SYCL hook and adds
// nothing to the non-SYCL path.
struct llama_kv_cache_sycl_mask_handoff {
    llama_kv_cache_sycl_hooks hooks;
    ggml_backend_dev_t        dev        = nullptr;
    uint64_t                  handoff_id = 0;

    // Non-copyable (owns a handoff id): a copy would carry the same id and
    // cancel it twice. That is currently absorbed by the callee -- a second
    // cancel finds nothing to erase -- but relying on that makes the
    // single-cancel invariant an accident of the callee rather than a property
    // of this type. Deleting copy also suppresses the implicit move.
    llama_kv_cache_sycl_mask_handoff(const llama_kv_cache_sycl_mask_handoff &)             = delete;
    llama_kv_cache_sycl_mask_handoff & operator=(const llama_kv_cache_sycl_mask_handoff &) = delete;

    ~llama_kv_cache_sycl_mask_handoff() {
        if (hooks.cancel_mask && handoff_id != 0) {
            hooks.cancel_mask(dev, handoff_id);
        }
    }
};

static llama_kv_cache_sycl_hooks llama_kv_cache_sycl_hooks_for(ggml_backend_dev_t dev) {
    llama_kv_cache_sycl_hooks hooks;
    if (ggml_backend_device_backends_disabled() || !dev) {
        return hooks;
    }
    auto * reg = ggml_backend_dev_backend_reg(dev);
    if (!reg || std::strcmp(ggml_backend_reg_name(reg), "SYCL") != 0) {
        return hooks;
    }
    hooks.kv_buft = reinterpret_cast<decltype(hooks.kv_buft)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_kv_buffer_type_from_dev"));
    hooks.push_mask = reinterpret_cast<decltype(hooks.push_mask)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_push_kv_layer_mask_from_dev"));
    hooks.cancel_mask = reinterpret_cast<decltype(hooks.cancel_mask)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_cancel_kv_layer_mask_from_dev"));
    hooks.kv_host_buft = reinterpret_cast<decltype(hooks.kv_host_buft)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_kv_host_buffer_type"));
    hooks.kv_layer_on_device = reinterpret_cast<decltype(hooks.kv_layer_on_device)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_kv_layer_on_device_from_dev"));
    return hooks;
}

static bool llama_kv_cache_dev_is_sycl(ggml_backend_dev_t dev) {
    return llama_kv_cache_sycl_hooks_for(dev).kv_buft != nullptr;
}
#endif

static thread_local llama_kv_residency_tally * g_kv_residency_tally = nullptr;

llama_kv_residency_tally_scope::llama_kv_residency_tally_scope(llama_kv_residency_tally & tally) :
    prev_(g_kv_residency_tally) {
    g_kv_residency_tally = &tally;
}

llama_kv_residency_tally_scope::~llama_kv_residency_tally_scope() {
    g_kv_residency_tally = prev_;
}

void llama_kv_residency_tally_scope::add(const llama_kv_residency_tally & cache) {
    if (g_kv_residency_tally != nullptr) {
        llama_kv_residency_merge(*g_kv_residency_tally, cache);
    }
}

// Fork-local (llama.cpp-ol6a): see the declaration in llama-kv-cache.h.
bool llama_kv_cache_type_writable(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft, ggml_type type) {
    ggml_init_params params = {
        /*.mem_size   =*/4 * ggml_tensor_overhead(),
        /*.mem_buffer =*/NULL,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx{ ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error("failed to create ggml context for the kv cache type probe");
    }

    // one block of one row: the question is the type and the buffer, not the shape. The source rows are F32 and the
    // indices I64, as the graphs feed cpy_k/cpy_v today (build_input_k_idxs/build_input_v_idxs make I64 indices); if a
    // model ever appends F16 or BF16 rows, this probe must ask with that source type too.
    const int64_t n = ggml_blck_size(type);

    ggml_tensor * cache = ggml_new_tensor_2d(ctx.get(), type, n, 1);
    ggml_tensor * cur   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, 1);
    ggml_tensor * idxs  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 1);
    ggml_tensor * op    = ggml_set_rows(ctx.get(), cache, cur, idxs);

    // the cache tensor sits in `buft`, as the real one will, so a backend that keys on the KV buffer type sees it.
    // A size-0 buffer is only a wrapper (ggml_backend_buft_alloc_buffer returns before the buft's allocator). A device
    // that admits no buffer at all leaves the tensor unplaced: the allocation that follows reports that failure.
    ggml_backend_buffer_ptr buf{ ggml_backend_buft_alloc_buffer(buft, 0) };
    if (buf) {
        cache->buffer = buf.get();
    }

    for (ggml_backend_dev_t cand : { dev, ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) }) {
        if (cand != nullptr && ggml_backend_dev_supports_buft(cand, buft) && ggml_backend_dev_supports_op(cand, op)) {
            return true;
        }
    }
    return false;
}

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

//
// kv_layer
//

void llama_kv_cache::kv_layer::take_back() const {
    if (room && !room->take_back()) {
        throw std::runtime_error(format("the KV of layer %u could not be copied back from the decode room", il));
    }
}

ggml_tensor * llama_kv_cache::kv_layer::get(ggml_tensor * host, ggml_tensor * copy, llama_kv_intent intent) const {
    if (intent == LLAMA_KV_INTENT_HOST_BYTES) {
        take_back();
        return host;
    }

    return copy && room->get_form() == LLAMA_KV_FORM_ROOM ? copy : host;
}

//
// llama_kv_room_stay
//

bool llama_kv_room_stay::count_batch(bool decode_step) {
    n_run = decode_step ? std::min(n_run + 1, MIN_STAY) : 0;

    return decode_step && (n_steps > 0 || n_run >= n_need);
}

void llama_kv_room_stay::count_step() {
    n_steps = std::min(n_steps + 1, MIN_STAY);
}

void llama_kv_room_stay::end() {
    if (n_steps == 0) {
        return;
    }

    n_need  = n_steps < MIN_STAY ? MIN_STAY : 1;
    n_run   = 0;
    n_steps = 0;
}

//
// llama_kv_room
//

// a positive count from the environment; 0 when unset, and with a warning when it is anything else
static uint32_t llama_kv_room_env_count(const char * name) {
    const char * text = std::getenv(name);
    if (text == nullptr) {
        return 0;
    }
    char *     end   = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 || value > INT32_MAX) {
        LLAMA_LOG_WARN("llama_kv_room: %s=%s is not a positive count: ignored\n", name, text);
        return 0;
    }
    LLAMA_LOG_WARN("llama_kv_room: %s=%ld\n", name, value);
    return value;
}

llama_kv_room::llama_kv_room(uint32_t n_cells) : n_cells(n_cells), bufs(/* no_alloc */ false) {
    copy = [](const ggml_tensor * src, ggml_tensor * dst, size_t offset, size_t size) {
        std::vector<uint8_t> bounce(std::min(size, (size_t) 4 * 1024 * 1024));
        try {
            for (size_t done = 0; done < size; done += bounce.size()) {
                const size_t n = std::min(bounce.size(), size - done);
                ggml_backend_tensor_get(src, bounce.data(), offset + done, n);
                ggml_backend_tensor_set(dst, bounce.data(), offset + done, n);
            }
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("llama_kv_room: copy failed: %s\n", err.what());
            return false;
        }
        return true;
    };
}

llama_kv_room::~llama_kv_room() {
    drop_recordings();

    // what the run's decode steps did, a line per form that had any
    for (const llama_kv_form value : { LLAMA_KV_FORM_ROOM, LLAMA_KV_FORM_HOST }) {
        const llama_kv_room_steps & s = steps[value];
        if (s.n_steps == 0) {
            continue;
        }
        const std::string submits =
            submit_count ? std::to_string(s.n_submits) + ", max " + std::to_string(s.max_submits) + " a step" :
                           "not counted";
        LLAMA_LOG_WARN(
            "llama_kv_room: decode steps in %s form: %u, max splits %d, max copies a step input %zu kv %zu other %zu, "
            "command graphs submitted %s\n",
            value == LLAMA_KV_FORM_ROOM ? "room" : "host", s.n_steps, s.max_splits, s.max_input, s.max_kv, s.max_other,
            submits.c_str());
    }
    if (steps[LLAMA_KV_FORM_ROOM].n_steps + steps[LLAMA_KV_FORM_HOST].n_steps > 0) {
        const auto by_rows = [this](llama_kv_form value) {
            std::string res;
            for (uint32_t r = 0; r < llama_kv_room_steps::MAX_ROWS; ++r) {
                res += (r > 0 ? " " : "") + std::to_string(r + 1) + ":" + std::to_string(steps[value].n_by_rows[r]);
            }
            return res;
        };
        LLAMA_LOG_WARN("llama_kv_room: decode steps by rows: room %s, host %s\n", by_rows(LLAMA_KV_FORM_ROOM).c_str(),
                       by_rows(LLAMA_KV_FORM_HOST).c_str());
    }

    if (move_every > 0) {
        LLAMA_LOG_WARN("llama_kv_room: forced moves done: %u, one every %u steps\n", n_forced, move_every);
    }
    if (n_in_room < shadow_at) {
        LLAMA_LOG_WARN("llama_kv_room: shadow: not run, %u of %u steps in room form\n", n_in_room, shadow_at);
    }
}

void llama_kv_room::note_step(uint32_t n_rows, int n_splits, const llama_sched_copies & copies, uint64_t submits) {
    GGML_ASSERT(n_rows >= 1 && n_rows <= llama_kv_room_steps::MAX_ROWS);

    llama_kv_room_steps & s = steps[form];

    const bool first    = form == LLAMA_KV_FORM_ROOM && s.n_steps == 0;
    const bool first_kv = form == LLAMA_KV_FORM_ROOM && s.max_kv == 0 && copies.n_kv > 0;

    s.n_steps++;
    s.n_by_rows[n_rows - 1]++;
    s.max_splits = std::max(s.max_splits, n_splits);
    s.max_input  = std::max(s.max_input, copies.n_input);
    s.max_kv     = std::max(s.max_kv, copies.n_kv);
    s.max_other  = std::max(s.max_other, copies.n_other);
    s.n_submits += submits;
    s.max_submits = std::max(s.max_submits, submits);

    if (first || first_kv) {
        const std::string n_submits = submit_count ? std::to_string(submits) : "not counted";
        LLAMA_LOG_WARN(
            "llama_kv_room: a decode step in the room: splits %d, copies input %zu kv %zu other %zu, command graphs "
            "submitted %s, "
            "copied:%s\n",
            n_splits, copies.n_input, copies.n_kv, copies.n_other, n_submits.c_str(),
            copies.names.empty() ? " nothing" : copies.names.c_str());
    }
}

void llama_kv_room::drop_recordings() {
    // the queued steps and copies still use the buffers
    try {
        if (!sync()) {
            LLAMA_LOG_ERROR("%s: the queued steps and copies of the decode room may not have run\n", __func__);
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: waiting for the decode room failed: %s\n", __func__, err.what());
    }
    // once: the hook is taken before it runs, so a second release finds none
    std::function<void()> hook;
    hook.swap(drop);
    if (!hook) {
        return;
    }
    try {
        hook();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: dropping the graph recordings failed: %s\n", __func__, err.what());
    }
}

// A SYCL room copies on the device queue its steps run on, and waits for that queue. False: the buffer is SYCL's but
// the backend lacks these procs, and a copy that is not ordered with the steps could race them. `buffer` is one of the
// room's and names it to the backend.
static bool llama_kv_room_use_queue(llama_kv_room & room, ggml_backend_buffer_t buffer) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg || std::strcmp(ggml_backend_reg_name(reg), "SYCL") != 0) {
        return true;
    }

    using copy_fn_t = bool (*)(const ggml_tensor *, ggml_tensor *, size_t, size_t);
    using wait_fn_t = bool (*)(ggml_backend_buffer_t);

    auto copy = reinterpret_cast<copy_fn_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_kv_room_copy"));
    auto wait = reinterpret_cast<wait_fn_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_kv_room_wait"));
    if (!copy || !wait) {
        return false;
    }

    room.set_copy(copy, [wait, buffer]() { return wait(buffer); });

    return true;
}

std::unique_ptr<llama_kv_room> llama_kv_room::create(ggml_backend_buffer_type_t            buft,
                                                     uint32_t                              n_cells,
                                                     const std::vector<llama_kv_cache *> & caches) {
    if (!buft || n_cells == 0) {
        return nullptr;
    }

    // the host layers of every cache, grouped by model layer: one buffer each
    std::map<uint32_t, std::vector<std::pair<llama_kv_cache *, llama_kv_cache::kv_layer *>>> by_layer;

    for (llama_kv_cache * cache : caches) {
        // the copies are made cell by cell over one stream of untransposed rows, of the types the layer has
        if (cache->n_stream != 1 || cache->v_trans) {
            return nullptr;
        }

        n_cells = std::min(n_cells, cache->get_size());

        for (auto & layer : cache->layers) {
            // the row-list attention takes K and V of one type, F16 or NVFP4; an indexer cache has no V and F16 K
            const bool types_ok = layer.has_v() ?
                                      layer.type_k() == layer.type_v() &&
                                          (layer.type_k() == GGML_TYPE_F16 || layer.type_k() == GGML_TYPE_NVFP4) :
                                      layer.type_k() == GGML_TYPE_F16;
            if (layer.shared || !types_ok) {
                return nullptr;
            }

            if (!layer.k_host->buffer || !ggml_backend_buffer_is_host(layer.k_host->buffer)) {
                continue;
            }

            by_layer[layer.il].push_back({ cache, &layer });
        }
    }

    if (by_layer.empty()) {
        return nullptr;
    }

    std::unique_ptr<llama_kv_room> res(new llama_kv_room(n_cells));

    struct attached {
        llama_kv_cache *           cache;
        llama_kv_cache::kv_layer * layer;
        ggml_tensor *              k;
        ggml_tensor *              v;
        ggml_tensor *              k_rot;
        ggml_tensor *              v_rot;
    };

    std::vector<attached> layers;

    for (auto & [il, group] : by_layer) {
        ggml_init_params params = { 2 * group.size() * ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return nullptr;
        }

        for (auto & [cache, layer] : group) {
            // named after the host tensor: the attention code looks for cache_k and cache_v in a name
            ggml_tensor * k = ggml_new_tensor_3d(ctx.get(), layer->type_k(), layer->k_host->ne[0], res->n_cells, 1);
            ggml_format_name(k, "cache_k_room_%s", layer->k_host->name);
            res->twins.push_back({ layer->k_host, k });

            ggml_tensor * v = nullptr;
            if (layer->has_v()) {
                v = ggml_new_tensor_3d(ctx.get(), layer->type_v(), layer->v_host->ne[0], res->n_cells, 1);
                ggml_format_name(v, "cache_v_room_%s", layer->v_host->name);
                res->twins.push_back({ layer->v_host, v });
            }

            layers.push_back({ cache, layer, k, v, nullptr, nullptr });
        }

        try {
            res->bufs.emplace(std::move(ctx), buft, "decode room");
        } catch (const std::runtime_error & err) {
            LLAMA_LOG_WARN("%s: layer %u: %s\n", __func__, il, err.what());
            return nullptr;
        }
    }

    // A quantized type such as NVFP4 has a rotation, which sits beside the host K and V. A graph in room form runs on the
    // device and needs it there. A room slot is sized for rows, so these small matrices get a buffer of their own.
    ggml_init_params rot_params = { 2 * layers.size() * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr rot_ctx(ggml_init(rot_params));
    if (!rot_ctx) {
        return nullptr;
    }

    bool       has_rot = false;
    const auto add_rot = [&](const ggml_tensor * host, const char * what) -> ggml_tensor * {
        if (!host) {
            return nullptr;
        }
        ggml_tensor * t = ggml_dup_tensor(rot_ctx.get(), host);
        ggml_format_name(t, "%s_room_%s", what, host->name);
        has_rot = true;
        return t;
    };
    for (attached & a : layers) {
        a.k_rot = add_rot(a.layer->k_rot, "cache_k");
        a.v_rot = add_rot(a.layer->v_rot, "cache_v");
    }

    if (has_rot) {
        const ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        try {
            auto * buf = res->bufs.emplace(std::move(rot_ctx), dev ? ggml_backend_dev_buffer_type(dev) : buft,
                                           "decode room rotation");
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        } catch (const std::runtime_error & err) {
            LLAMA_LOG_WARN("%s: %s\n", __func__, err.what());
            return nullptr;
        }
        for (const attached & a : layers) {
            for (ggml_tensor * t : { a.k_rot, a.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, a.cache->attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }

    if (!llama_kv_room_use_queue(*res, layers.front().k->buffer)) {
        LLAMA_LOG_WARN("%s: the backend cannot order the room's copies with its graphs\n", __func__);
        return nullptr;
    }

    // attach only once every layer has its buffer
    for (const attached & a : layers) {
        a.layer->room   = res.get();
        a.layer->k_room = a.k;
        a.layer->v_room = a.v;

        a.layer->k_rot_room = a.k_rot;
        a.layer->v_rot_room = a.v_rot;
    }
    for (llama_kv_cache * cache : caches) {
        cache->room = res.get();
    }

    const char * host_env = std::getenv("GGML_SYCL_KV_DECODE_ROOM_HOST");
    if (host_env != nullptr && std::strcmp(host_env, "1") == 0) {
        res->host_only = true;
        LLAMA_LOG_WARN("%s: GGML_SYCL_KV_DECODE_ROOM_HOST=1: the decode room is held, every step runs in host form\n",
                       __func__);
    }

    res->move_every = llama_kv_room_env_count("GGML_SYCL_KV_DECODE_ROOM_MOVE_EVERY");
    res->shadow_at  = llama_kv_room_env_count("GGML_SYCL_KV_DECODE_ROOM_SHADOW");

    res->reset_host();

    return res;
}

void llama_kv_room::retire() {
    if (!take_back()) {
        throw std::runtime_error("the KV could not be copied back from the decode room");
    }
    retired = true;
}

bool llama_kv_room::move(const std::set<uint32_t> & marks, bool to_room) {
    // The copies run in order after the steps and copies queued before them, so neither direction waits first. The
    // room's slots stay claimed while its buffers live.

    // one copy for each run of cells and tensor
    for (auto it = marks.begin(); it != marks.end();) {
        const uint32_t first = *it;

        uint32_t n = 0;
        for (; it != marks.end() && *it == first + n; ++it) {
            ++n;
        }

        for (const twin & t : twins) {
            const ggml_tensor * src = to_room ? t.host : t.room;
            ggml_tensor *       dst = to_room ? t.room : t.host;

            queued = true;
            if (!copy(src, dst, first * t.host->nb[1], n * t.host->nb[1])) {
                return false;
            }
        }
    }

    return true;
}

bool llama_kv_room::move_in() {
    if (!move(host_marks, /* to_room */ true)) {
        return false;
    }
    host_marks.clear();
    return true;
}

bool llama_kv_room::sync() {
    if (queued && wait && !wait()) {
        return false;
    }
    queued = false;
    return true;
}

bool llama_kv_room::copy_back() {
    // a move back that failed still waits: the copies it queued must not write the host later
    const bool moved  = move(room_marks, /* to_room */ false);
    const bool synced = sync();
    if (!moved || !synced) {
        return false;
    }
    room_marks.clear();
    return true;
}

bool llama_kv_room::take_back() {
    if (!copy_back()) {
        return false;
    }
    stay.end();
    return true;
}

bool llama_kv_room::force_move(llama_kv_form side) {
    if (move_every == 0 || ++n_to_move < move_every) {
        return true;
    }
    n_to_move = 0;

    // the room takes what only the host has, so that each of its cells can go back
    if (!move_in()) {
        return false;
    }
    for (uint32_t i = 0; i < n_cells; ++i) {
        mark(LLAMA_KV_FORM_ROOM, i);
    }
    if (!copy_back()) {
        return false;
    }

    if (side == LLAMA_KV_FORM_ROOM) {
        for (uint32_t i = 0; i < n_cells; ++i) {
            mark(LLAMA_KV_FORM_HOST, i);
        }
        if (!move_in()) {
            return false;
        }
    }

    n_forced++;
    return true;
}

void llama_kv_room::mark(llama_kv_form side, uint32_t cell) {
    // a step in the room is queued: the host and the buffers wait for it
    queued = queued || side == LLAMA_KV_FORM_ROOM;

    // the room never holds a cell past its size
    if (cell < n_cells) {
        // a side writes only after the other side's newer cells have moved, so no cell is newer on both
        GGML_ASSERT((side == LLAMA_KV_FORM_ROOM ? host_marks : room_marks).count(cell) == 0);
        (side == LLAMA_KV_FORM_ROOM ? room_marks : host_marks).insert(cell);
    }
}

void llama_kv_room::reset_host() {
    room_marks.clear();
    stay.end();
    for (uint32_t i = 0; i < n_cells; ++i) {
        host_marks.insert(i);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_room::memory_breakdown() const {
    return bufs.memory_breakdown();
}

ggml_backend_buffer_type_t llama_kv_room_buffer_type_from_dev(ggml_backend_dev_t dev, uint32_t * n_cells) {
    *n_cells = 0;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    if (ggml_backend_device_backends_disabled() || !dev) {
        return nullptr;
    }
    auto * reg = ggml_backend_dev_backend_reg(dev);
    if (!reg || std::strcmp(ggml_backend_reg_name(reg), "SYCL") != 0) {
        return nullptr;
    }
    using get_t = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, uint32_t *);
    auto get    = reinterpret_cast<get_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_kv_room_buffer_type_from_dev"));
    return get ? get(dev, n_cells) : nullptr;
#else
    GGML_UNUSED(dev);
    return nullptr;
#endif
}

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
               const char * name_tag,
                     bool   is_indexer) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer), offload(offload),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    std::map<ggml_backend_buffer_type_t, std::vector<uint8_t>, ggml_backend_buft_comparator> sycl_kv_layer_masks;
#endif

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    v_trees.resize(seq_to_stream.size());
    v_rollback.resize(seq_to_stream.size());

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    llama_kv_residency_tally residency;

    std::map<std::tuple<ggml_backend_dev_t, ggml_backend_buffer_type_t, ggml_type>, bool> writable_memo;

    for (uint32_t il = 0; il < n_layer; il++) {
        // the one decision for this layer, shared with llama_kv_layer_shapes() (llama-layer-shapes.h)
        const llama_kv_layer_decision dec =
            llama_kv_layer_decide(hparams, il, v_trans, filter, share, other != nullptr);

        if (dec.role == LLAMA_KV_LAYER_NO_KV) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (dec.role == LLAMA_KV_LAYER_FILTERED) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (dec.role == LLAMA_KV_LAYER_SHARED) {
            const int32_t il_share = dec.il_share;

            const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

            LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                           layer_share.k(LLAMA_KV_INTENT_GRAPH)->data, layer_share.v(LLAMA_KV_INTENT_GRAPH)->data);

            map_layer_ids[il] = layers.size();

            layers.push_back(layer_share);
            layers.back().il     = il;
            layers.back().shared = true;

            // this cache writes the same host tensors and cannot record it in the room of the other one
            if (llama_kv_room * other_room = layers.back().get_room()) {
                other_room->retire();
                layers.back().detach_room();
            }

            continue;
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa = dec.shape.n_embd_k_gqa;
        const uint32_t n_embd_v_gqa = dec.shape.n_embd_v_gqa;

        const char * dev_name = "CPU";
        const char * kv_dev   = nullptr;  // the layer's device for the residency tally; null for a CPU layer

        ggml_backend_buffer_type_t buft          = ggml_backend_cpu_buffer_type();
        bool                       kv_host_layer = false;
        ggml_backend_dev_t         layer_dev     = nullptr;  // null: the layer is not offloaded

        if (offload) {
            auto * dev = model.dev_layer(il);
            layer_dev  = dev;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
            const auto hooks = llama_kv_cache_sycl_hooks_for(dev);
            if (hooks.kv_buft) {
                // Placement decides the executor (owner ruling 2026-08-16):
                // host-tier KV must be ALLOCATED in host memory so the CPU,
                // not GPU-streaming, runs that layer's attention. This hook
                // is only asked about layers with KV in this cache (the
                // has_kv/filter/share continues above skipped the rest), so
                // false here always means "not device-resident", never "no
                // KV at all" (llama.cpp-uize).
                if (hooks.kv_host_buft && hooks.kv_layer_on_device && !hooks.kv_layer_on_device(dev, (int32_t) il)) {
                    buft          = hooks.kv_host_buft();
                    kv_host_layer = true;
                } else {
                    buft = hooks.kv_buft(dev);
                }
            } else {
                buft = ggml_backend_dev_buffer_type(dev);
            }
#else
            buft = ggml_backend_dev_buffer_type(dev);
#endif

            // ggml_backend_buft_name(buft) derefs buft; safe unguarded here
            // because kv_host_layer is only ever set in the branch above
            // that just assigned buft = hooks.kv_host_buft(), so buft is
            // never null on this path.
            dev_name = kv_host_layer ? ggml_backend_buft_name(buft) : ggml_backend_dev_name(dev);
            kv_dev   = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        // Fork-local (llama.cpp-ol6a). A cache no backend can write into this buffer would abort the first graph in
        // the scheduler ("pre-allocated tensor ... cannot run the operation (SET_ROWS)"); refuse it here, by name.
        // The answer depends only on the device, the buffer type and the cache type, so it is asked once for each.
        // V is checked even for sub-caches whose V may never receive a SET_ROWS (dsa/dsv4 kv_lid, dsv4 kv_csa/kv_hca,
        // msa kv_idx, the hybrid-idx cache): their V tensor is still allocated in `type_v`, so the refusal is
        // conservative there, never a missed abort.
        {
            const auto writable = [&](ggml_type type) {
                const auto key = std::make_tuple(layer_dev, buft, type);
                auto       it  = writable_memo.find(key);
                if (it == writable_memo.end()) {
                    it = writable_memo.emplace(key, llama_kv_cache_type_writable(layer_dev, buft, type)).first;
                }
                return it->second;
            };
            const bool k_ok = writable(type_k);
            const bool v_ok = is_mla || writable(type_v);
            if (!k_ok || !v_ok) {
                std::string named;
                if (!k_ok) {
                    named = format("%s for K", ggml_type_name(type_k));
                }
                if (!v_ok) {
                    named += format("%s%s for V", k_ok ? "" : " and ", ggml_type_name(type_v));
                }
                // name the fix only where the fix is itself writable on this device and buffer
                std::string hint;
                if (writable(GGML_TYPE_F16)) {
                    hint = format("; use %s%s%s", k_ok ? "" : "-ctk f16 (type_k = GGML_TYPE_F16)",
                                  !k_ok && !v_ok ? " and " : "", v_ok ? "" : "-ctv f16 (type_v = GGML_TYPE_F16)");
                }
                throw std::runtime_error(format(
                    "KV cache type %s cannot be written on %s (buffer %s): no backend runs SET_ROWS into %s there%s",
                    named.c_str(), layer_dev ? ggml_backend_dev_name(layer_dev) : "CPU", ggml_backend_buft_name(buft),
                    !k_ok && !v_ok ? "those types" : "that type", hint.c_str()));
            }
        }

        llama_kv_residency_count(residency, kv_dev, kv_host_layer);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        // The KV-host buft never gets a layer mask: masks are consumed only by
        // the tiered SYCL buft's allocator to slice per-layer regions. The
        // KV-host buft clone inherits .device = SYCL dev 0 from the generic
        // host buft it is built from (ggml-sycl.cpp:38550-38551), so it WILL
        // pass the is_sycl check below -- that is exactly why !kv_host_layer
        // is a separate, load-bearing condition rather than implied by it.
        ggml_backend_dev_t buft_dev = ggml_backend_buft_get_device(buft);
        if (!kv_host_layer && llama_kv_cache_dev_is_sycl(buft_dev)) {
            auto & mask = sycl_kv_layer_masks[buft];
            if (mask.empty()) {
                mask.assign(hparams.n_layer(), 0);
            }
            if (il < mask.size()) {
                mask[il] = 1;
            }
        }
#endif

        const bool has_k = true;
        const bool has_v = !is_mla;

        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
        has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        map_layer_ids[il] = layers.size();

        layers.emplace_back(il, k, v, model.layers[il].k_cache_s, model.layers[il].v_cache_s, k_stream, v_stream);
    }

    // llama.cpp-p6i0: where this cache's KV layers went, for the compute trace and for the admitted fold, which judges
    // a compute term above the probe bound by whether this residency moved (llama_admitted_check_fold). The SYCL
    // planner can demote a layer's KV to the host-tier buffer, which moves that layer's attention to the CPU and adds
    // graph splits.
    LLAMA_LOG_INFO("%s: [LOAD-PLAN] kv residency: %u layer(s) on device, %u on the host KV tier, %u on CPU%s\n",
                   __func__, residency.n_device, residency.n_host, residency.n_cpu,
                   ctxs_bufs.no_alloc ? " (no_alloc)" : "");
    llama_kv_residency_tally_scope::add(residency);

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        ggml_backend_dev_t buft_dev   = ggml_backend_buft_get_device(buft);
        auto               mask_it    = sycl_kv_layer_masks.find(buft);
        const auto         sycl_hooks = llama_kv_cache_sycl_hooks_for(buft_dev);

        // Lives until the end of this iteration, i.e. past the allocation below, so the mask is cancelled whether
        // that allocation consumes it, ignores it, or throws. A no_alloc cache allocates nothing and hands no mask.
        llama_kv_cache_sycl_mask_handoff sycl_mask_handoff{ sycl_hooks, buft_dev, 0 };
        if (!ctxs_bufs.no_alloc && sycl_hooks.kv_buft && sycl_hooks.push_mask && mask_it != sycl_kv_layer_masks.end() &&
            !mask_it->second.empty()) {
            sycl_mask_handoff.handoff_id = sycl_hooks.push_mask(buft_dev, mask_it->second.data(),
                                                                static_cast<uint32_t>(mask_it->second.size()));
        }
#endif
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        bool attn_rot_k =
            !attn_rot_disable &&
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for lightning indexer keys
        if (model.lid_k_hdmd() && hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !attn_rot_disable &&
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        if (attn_rot_k) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all % (2*n_rot_k) == 0) {
                n_rot_k *= 2;
            }
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k(LLAMA_KV_INTENT_GRAPH) : layer.v(LLAMA_KV_INTENT_GRAPH);
            if (!n_rot || !cache) {
                continue;
            }

            const auto buft = ggml_backend_buffer_get_type(cache->buffer);
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
            ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & layer : layers) {
            for (auto * t : { layer.k_rot, layer.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    for (auto & tree : v_trees) {
        tree.clear();
    }

    std::fill(v_rollback.begin(), v_rollback.end(), seq_rollback{});

    if (data) {
        // the other caches of the room keep their data, so their newer cells have to reach the host first
        // if that fails, dropping the newer cells is right: the contents are being cleared
        if (room && !room->take_back()) {
            LLAMA_LOG_ERROR("%s: the decode room's KV could not be copied back and is dropped\n", __func__);
        }

        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }

        if (room) {
            room->reset_host();
        }
    }
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    const bool to_end = p1 < 0;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // the sequences that lose rows at their end, for warn_window_lost()
    std::bitset<LLAMA_MAX_SEQ> loses_end;

    if (to_end) {
        for (llama_seq_id s = 0; s < (llama_seq_id) v_rollback.size(); ++s) {
            if ((seq_id == -1 || seq_id == s) && v_cells[seq_to_stream[s]].seq_pos_max(s) >= p0) {
                loses_end.set(s);
            }
        }
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    for (llama_seq_id s = 0; s < (llama_seq_id) v_rollback.size(); ++s) {
        if (loses_end[s]) {
            warn_window_lost(s, p0);
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        // the record of the destination is replaced below, so a tree of its own could no longer be committed
        // by cell: a position shift can have moved the tree away from the positions of the record
        if (seq_tree_pending(seq_id_dst)) {
            const auto & tree = v_trees[seq_id_dst];
            auto       & head = v_heads[s1];

            for (size_t i = 1; i < tree.size(); ++i) {
                const uint32_t cell = tree[i].cell;
                if (cells.seq_has(cell, seq_id_dst) && cells.seq_rm(cell, seq_id_dst) && cell < head) {
                    head = cell;
                }
            }
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        // a copy of a pending tree is pending as well, and an old record of the destination ends here
        v_trees[seq_id_dst]    = v_trees[seq_id_src];
        v_rollback[seq_id_dst] = v_rollback[seq_id_src];

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    v_trees[seq_id_dst]    = v_trees[seq_id_src];
    v_rollback[seq_id_dst] = v_rollback[seq_id_src];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;

    auto & rollback = v_rollback[seq_id];

    if (rollback.first >= p0 && rollback.first < p1) {
        rollback.first += shift;

        // shifted below zero: the entry was removed, and a negative position would keep every cell
        if (rollback.first < 0) {
            rollback = {};
        }
    }
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }

    auto & rollback = v_rollback[seq_id];

    if (rollback.first >= p0 && rollback.first < p1) {
        rollback.first /= d;
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

llama_pos llama_kv_cache::get_pos_next_min(const llama_kv_cells & cells, llama_seq_id seq_id) const {
    const llama_pos res = cells.seq_pos_max(seq_id) + 1;

    const auto & rollback = v_rollback[seq_id];

    return rollback.held ? std::min(res, rollback.first + 1) : res;
}

void llama_kv_cache::set_rollback(const std::vector<llama_ubatch> & ubatches) {
    // the rows of a sequence in the whole llama_decode(): a draft can be split over micro-batches
    uint32_t n_rows[LLAMA_MAX_SEQ] = {};

    std::bitset<LLAMA_MAX_SEQ> has_tree;

    for (const auto & ubatch : ubatches) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            const llama_pos pos = ubatch.pos[i];

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
                const llama_seq_id seq_id = ubatch.seq_id[i][s];

                auto & rollback = v_rollback[seq_id];

                rollback.first = n_rows[seq_id] == 0 ? pos : std::min(rollback.first, pos);
                n_rows[seq_id]++;

                if (ubatch.parent && ubatch.parent[i] >= 0) {
                    has_tree.set(seq_id);
                }
            }
        }
    }

    for (size_t s = 0; s < v_rollback.size(); ++s) {
        if (n_rows[s] > 0) {
            v_rollback[s].n_rows = n_rows[s];
            v_rollback[s].held   = has_tree[s] || (n_rows[s] > 1 && n_rows[s] <= 1 + LLAMA_KV_N_DRAFT_MAX);
        }
    }
}

// rows were removed from the end of a sequence, from p0 on. if they belonged to a decode that was not held, cells of the
// window before p0 can have been reused already
void llama_kv_cache::warn_window_lost(llama_seq_id seq_id, llama_pos p0) const {
    const auto & rollback = v_rollback[seq_id];

    if (rollback.held || rollback.first < 0 || p0 <= rollback.first) {
        return;
    }

    const llama_pos pos_min = v_cells[seq_to_stream[seq_id]].seq_pos_min(seq_id);

    // the position below the lowest one that is left is outside the window: nothing is missing
    if (pos_min == 0 || (pos_min > 0 && llama_hparams::is_masked_swa(n_swa, swa_type, pos_min - 1, p0))) {
        return;
    }

    LLAMA_LOG_WARN(
        "%s: sequence %d: the sliding window before position %d was not kept, the logits from there on "
        "will be wrong. only a decode of up to %u rows of a sequence can be taken back, use a shorter draft\n",
        __func__, seq_id, p0, 1 + LLAMA_KV_N_DRAFT_MAX);
}

bool llama_kv_cache::get_can_tree() const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    return other == nullptr;
}

bool llama_kv_cache::seq_tree_pending(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_tree_pending(seq_id);
    }

    if (seq_id < 0 || (size_t) seq_id >= v_trees.size() || v_trees[seq_id].empty()) {
        return false;
    }

    // the entries of a tree can also be removed until no position is held twice
    llama_pos last = -1;

    for (const auto & [pos, cell] : v_cells[seq_to_stream[seq_id]].seq_pos_get(seq_id)) {
        if (pos == last) {
            return true;
        }
        last = pos;
    }

    return false;
}

bool llama_kv_cache::seq_can_commit_path(llama_seq_id seq_id, llama_pos pos_next, int32_t leaf) const {
    if (other || seq_id < 0 || (size_t) seq_id >= v_trees.size() || leaf < 0) {
        return false;
    }

    const auto & tree  = v_trees[seq_id];
    const auto & cells = v_cells[seq_to_stream[seq_id]];

    // llama_memory_seq_add() or _div() moved an entry: a commit by this record would leave a moved one behind
    for (const auto & entry : tree) {
        if (cells.seq_has(entry.cell, seq_id) && cells.pos_get(entry.cell) != entry.pos) {
            return false;
        }
    }

    // the entries are in batch order and a parent is before its children: walk up in one pass from the back
    int32_t idx = leaf;

    for (auto it = tree.rbegin(); it != tree.rend(); ++it) {
        if (it->idx != idx) {
            continue;
        }

        if (idx == leaf && it->pos + 1 != pos_next) {
            return false;
        }

        if (!cells.seq_has(it->cell, seq_id) || cells.pos_get(it->cell) != it->pos) {
            return false;
        }

        idx = it->parent;
    }

    // every entry of the path was found, up to the root
    return idx == -1;
}

bool llama_kv_cache::seq_commit_path(llama_seq_id seq_id, llama_pos pos_next, int32_t leaf) {
    if (!seq_can_commit_path(seq_id, pos_next, leaf)) {
        return false;
    }

    auto & tree  = v_trees[seq_id];
    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    int32_t idx = leaf;

    for (auto it = tree.rbegin(); it != tree.rend(); ++it) {
        if (it->idx == idx) {
            idx = it->parent;
            continue;
        }

        // an entry off the path, unless it is gone already
        if (cells.seq_has(it->cell, seq_id) && cells.pos_get(it->cell) == it->pos) {
            if (cells.seq_rm(it->cell, seq_id) && it->cell < head) {
                head = it->cell;
            }
        }
    }

    tree.clear();

    // a tree of more rows than can be taken back was held for its commit only
    if (v_rollback[seq_id].n_rows > 1 + LLAMA_KV_N_DRAFT_MAX) {
        v_rollback[seq_id].held = false;
    }

    return true;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto ret = ctxs_bufs.memory_breakdown();

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_reserve(uint32_t n_streams) {
    return std::make_unique<llama_kv_cache_context>(this, n_streams);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch

        std::vector<std::vector<tree_entry>> v_trees; // the trees before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    // in force while the rows are placed. kept if they all find room
    const std::vector<seq_rollback> v_rollback_old = v_rollback;

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (!other && swa_type != LLAMA_SWA_TYPE_NONE) {
        set_rollback(ubatches);
    }

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {}, v_trees };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[sinfo.strm[s]];
        }

        v_trees = it->v_trees;
    }

    if (!success) {
        v_rollback = v_rollback_old;

        return {};
    }

    return res;
}

llama_memory_update_result llama_kv_cache::update(
        llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return LLAMA_MEMORY_UPDATE_DONE;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream(ssrc), layer.k_stream(sdst));

                if (layer.v_stream(ssrc)) {
                    ggml_backend_tensor_copy(layer.v_stream(ssrc), layer.v_stream(sdst));
                }
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // the shift rewrites the host keys of every cell
        if (room) {
            if (!room->take_back()) {
                LLAMA_LOG_ERROR("%s: failed to copy the decode room's KV back for the K-shift\n", __func__);
                return LLAMA_MEMORY_UPDATE_FAILED;
            }
            room->reset_host();
        }

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            // through the context: an allocation on its scheduler is a compute allocation (llama_context::sched_alloc_graph)
            if (!lctx->sched_alloc_graph(gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return LLAMA_MEMORY_UPDATE_FAILED;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return LLAMA_MEMORY_UPDATE_FAILED;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated ? LLAMA_MEMORY_UPDATE_DONE : LLAMA_MEMORY_UPDATE_NONE;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                //  - the cell is shared by several sequences (e.g. after llama_memory_seq_cp in a unified cache):
                //    - mask SWA, the cell must be masked for all of its sequences
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        const llama_pos pos_min = get_pos_next_min(cells, seq_id_cell);
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, pos_min)) {
                            can_use = true;
                        }
                    }
                } else if (!can_use && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    // SWA mask
                    can_use = true;

                    for (uint32_t seq_id_cell = 0; seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (seq_set.test(seq_id_cell) &&
                            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell,
                                                          get_pos_next_min(cells, seq_id_cell))) {
                            can_use = false;
                            break;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                // the cell can be shared by several sequences (see find_slot)
                const auto &    seq_set = cells.seq_get_all(idx);
                const llama_pos pos     = cells.pos_get(idx);

                for (uint32_t seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
                    if (seq_set.test(seq_id)) {
                        seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
                    }
                }

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // a decode of a sequence ends the tree of its previous one. this ubatch can store a new tree
    for (uint32_t u = 0; u < ubatch.n_seqs_unq; ++u) {
        v_trees[ubatch.seq_id_unq[u]].clear();
    }

    if (ubatch.parent) {
        const auto entry = [&](int32_t i) {
            const uint32_t s  = i/sinfo.size();
            const uint32_t ii = i%sinfo.size();

            const int32_t p = ubatch.parent[i];

            return tree_entry {
                /*.idx    =*/ ubatch.data->batch_idxs[i],
                /*.parent =*/ p < 0 ? -1 : ubatch.data->batch_idxs[p],
                /*.cell   =*/ sinfo.idxs[s][ii],
                /*.pos    =*/ ubatch.pos[i],
            };
        };

        for (int32_t i = 0; i < (int32_t) ubatch.n_tokens; ++i) {
            if (ubatch.parent[i] < 0) {
                continue;
            }

            auto & tree = v_trees[ubatch.seq_id[i][0]];

            if (tree.empty()) {
                int32_t root = i;
                while (ubatch.parent[root] >= 0) {
                    root = ubatch.parent[root];
                }
                tree.push_back(entry(root));
            }

            tree.push_back(entry(i));
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

void llama_kv_cache::get_shift_caches(std::vector<const llama_kv_cache *> & caches) const {
    if (other == nullptr && get_can_shift() && hparams.rope_type != LLAMA_ROPE_TYPE_NONE) {
        caches.push_back(this);
    }
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].type_k();
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].type_v();
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il, llama_kv_intent intent) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k(intent);
}

ggml_backend_dev_t llama_kv_cache::get_room_device() const {
    ggml_backend_dev_t dev = nullptr;

    // a layer that was asked to stay off the device keeps its KV off it
    if (!offload) {
        return nullptr;
    }

    for (const auto & layer : layers) {
        const ggml_tensor * k = layer.k(LLAMA_KV_INTENT_GRAPH);
        if (!k->buffer || !ggml_backend_buffer_is_host(k->buffer)) {
            continue;
        }

        // The load plans one slot for each of the model's own layers. The MTP draft context holds the layers after
        // them, so it asks for no room: it would take a slot that the target context's room needs.
        if (layer.il >= model.hparams.n_layer()) {
            return nullptr;
        }

        ggml_backend_dev_t layer_dev = model.dev_layer(layer.il);
        if (dev && dev != layer_dev) {
            return nullptr;
        }
        dev = layer_dev;
    }

    return dev;
}

void llama_kv_cache::mark_host_cells(const slot_info & sinfo) const {
    if (!room || n_stream > 1) {
        return;
    }

    // take back first: a copy that fails has to leave the marks as they are
    if (!room->take_back()) {
        throw std::runtime_error("the KV could not be copied back from the decode room");
    }

    for (const uint32_t cell : sinfo.idxs[0]) {
        room->mark(LLAMA_KV_FORM_HOST, cell);
    }
}

bool llama_kv_cache::get_layer_tensors(int32_t il, const ggml_tensor ** k, const ggml_tensor ** v) const {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return false;
    }

    const kv_layer & layer = layers[it->second];
    if (layer.il != (uint32_t) il || layer.shared) {
        return false;
    }

    *k = layer.k(LLAMA_KV_INTENT_HOST_BYTES);
    *v = layer.v(LLAMA_KV_INTENT_HOST_BYTES);
    return true;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad = 256;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
static std::vector<llama_kv_rows_slice> get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return res;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    const auto & cells = v_cells[0];

    const uint32_t n_pad_cur = 256;

    uint32_t n_max = 0;

    const auto slices = get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type);

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // pad like n_kv so that the graph can be reused
    // never 0, it means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k(LLAMA_KV_INTENT_GRAPH);

    const uint64_t kv_size      = k->ne[1];
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v(LLAMA_KV_INTENT_GRAPH);

    // the transposed V has its rows the other way around, and never has a room
    const uint64_t kv_size      = v_trans ? get_size() : v->ne[1];
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    if (!ggml_needs_scale(type_k())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k_scale;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    if (!ggml_needs_scale(type_v())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v_scale;
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k(LLAMA_KV_INTENT_GRAPH);

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v(LLAMA_KV_INTENT_GRAPH);

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot_graph();
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot_graph();
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;

    // token trees: the ubatch entry that a cell of a stream holds, [n_cells*n_stream], -1 for every other cell
    // and for the entries of sequences without a tree. nullptr if the ubatch has no tree
    const int32_t * cell_entry;
    int64_t         n_cells;
};

// true if a is b or an ancestor of b, a parent is before its child
static bool is_tree_path(const int32_t * parent, int32_t a, int32_t b) {
    while (b > a) {
        b = parent[b];
    }

    return b == a;
}

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
                uint32_t c = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        c = idxs[jj];
                    }
                }

                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) c;

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(c);
                        }
                    }
                }

                // of the entries of its own tree, a token sees its ancestors and itself
                if (args.cell_entry) {
                    const int32_t k = args.cell_entry[s*args.n_cells + j];
                    if (k >= 0 && !is_tree_path(ubatch->parent, k, iq)) {
                        goto skip;
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

void llama_kv_cache::set_input_attn_mask(
        const llm_attn_mask & attn_mask,
        const llama_ubatch  * ubatch,
        bool                  causal_attn,
        const slot_info     * sinfo) const {
    // fill the cell rows of each slice
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        cells.get_seq_cells(get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type), data, n_rows);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    if (attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        const uint32_t n_tokens = ubatch->n_tokens;

        const int64_t n_kv     = dst->ne[0];
        const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        if (rows) {
            GGML_ASSERT(attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream);
        }

        GGML_ASSERT(n_tokens%n_stream == 0);

        // n_tps == n_tokens_per_stream
        const int64_t n_tps = n_tokens/n_stream;

        // see llama_non_causal_type
        // only the SWA cache (or the SWA layers of a single cache) become non-causal
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
            causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
        }
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
            causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
        }

        //const int64_t t_start = ggml_time_us();

        std::vector<int32_t> cell_entry;
        const int64_t n_cells = get_size();

        if (ubatch->parent) {
            // the slices of the mask are not the KV streams: a unified cache has one stream and can have several slices
            GGML_ASSERT(sinfo && sinfo->n_stream()*sinfo->size() == n_tokens);

            std::bitset<LLAMA_MAX_SEQ> seq_tree;
            for (uint32_t i = 0; i < n_tokens; ++i) {
                if (ubatch->parent[i] >= 0) {
                    seq_tree.set(ubatch->seq_id[i][0]);
                }
            }

            cell_entry.assign(n_cells*n_stream, -1);
            for (uint32_t i = 0; i < n_tokens; ++i) {
                if (seq_tree.test(ubatch->seq_id[i][0])) {
                    const int64_t s = i/n_tps;
                    cell_entry[s*n_cells + sinfo->idxs[i/sinfo->size()][i%sinfo->size()]] = i;
                }
            }
        }

        const args_set_input_attn_mask args = {
            /*.hparams          =*/ hparams,
            /*.ubatch           =*/ ubatch,
            /*.v_cells          =*/ v_cells,
            /*.seq_to_stream    =*/ seq_to_stream,
            /*.n_swa            =*/ n_swa,
            /*.swa_type         =*/ swa_type,
            /*.n_kv             =*/ n_kv,
            /*.n_stream         =*/ n_stream,
            /*.n_tps            =*/ n_tps,
            /*.rows             =*/ rows,
            /*.block_uniform    =*/ attn_mask.block_uniform,
            /*.cell_entry       =*/ cell_entry.empty() ? nullptr : cell_entry.data(),
            /*.n_cells          =*/ n_cells,
        };

        if (dst->type == GGML_TYPE_F16) {
            set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
        } else {
            set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
        }

        //const int64_t t_end = ggml_time_us();

        //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(pool_idxs->ne[0] == kpool && tail_idxs->ne[0] == kpool);
    GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens);

    const auto & cells = v_cells[0];

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_pool   = pool_idxs->ne[1];
    const uint32_t n_planes = hparams.n_pos_per_embd();
    GGML_ASSERT(pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size());

    // one pool per kpool consecutive tokens of each sequence of the ubatch, in sequence order
    // the order is the position, then the cell: the tokens of an image share their position with M-RoPE
    // sequences that share a prefix share its pools, a lone sequence has nothing to share
    std::vector<int32_t> idxs;
    std::vector<int32_t> first;
    std::map<std::vector<int32_t>, int32_t> pool_of;
    const bool dedup = ubatch->n_seqs_unq > 1;

    // the pool of each group of each sequence
    std::vector<std::vector<int32_t>> seq_pools(ubatch->n_seqs_unq);

    // the cells of each sequence in order, and the rank of each cell in its sequence
    std::vector<std::vector<int32_t>> order(ubatch->n_seqs_unq);
    std::vector<std::vector<int32_t>> rank (ubatch->n_seqs_unq);

    std::vector<std::pair<llama_pos, int32_t>> seq_cells;
    std::vector<int32_t> members(kpool);
    for (uint32_t s = 0; s < ubatch->n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id_unq[s];

        seq_cells.clear();
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                seq_cells.emplace_back(cells.pos_get(j), (int32_t) j);
            }
        }
        if (!std::is_sorted(seq_cells.begin(), seq_cells.end())) {
            std::sort(seq_cells.begin(), seq_cells.end());
        }

        auto & ord = order[s];
        auto & rnk = rank[s];
        ord.resize(seq_cells.size());
        rnk.assign(n_kv, -1);
        for (size_t r = 0; r < seq_cells.size(); ++r) {
            ord[r] = seq_cells[r].second;
            rnk[ord[r]] = (int32_t) r;
        }

        for (int32_t g = 0; (size_t) (g + 1)*kpool <= ord.size(); ++g) {
            const auto beg = ord.begin() + g*kpool;
            const auto end = beg + kpool;
            int32_t k = (int32_t) first.size();
            if (dedup) {
                members.assign(beg, end);
                k = pool_of.try_emplace(members, k).first->second;
            }
            if (k == (int32_t) first.size()) {
                idxs.insert(idxs.end(), beg, end);
                first.push_back(*beg);
            }
            seq_pools[s].push_back(k);
        }
    }

    if ((int64_t) first.size() > n_pool) {
        GGML_ABORT("the ubatch has %zu pools, the graph has room for %lld", first.size(), (long long) n_pool);
    }

    // an unused pool is never picked, its score is -inf, but its members are still gathered: any cell does
    std::vector<int32_t> pool_idxs_data(kpool*n_pool, 0);
    std::copy(idxs.begin(), idxs.end(), pool_idxs_data.begin());

    // the pooled key is rotated at the position of its first member, the M-RoPE planes are t, y, x, t
    std::vector<int32_t> pool_pos_data(n_pool*n_planes, 0);
    for (size_t k = 0; k < first.size(); ++k) {
        const llama_pos t = cells.pos_get(first[k]);
        pool_pos_data[k] = t;
        if (n_planes == 4) {
            const auto & e = cells.ext_get(first[k]);
            pool_pos_data[1*n_pool + k] = e.y;
            pool_pos_data[2*n_pool + k] = e.x;
            pool_pos_data[3*n_pool + k] = t;
        }
    }

    std::vector<ggml_fp16_t> pool_mask_data(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t>     tail_idxs_data(kpool*n_tokens, 0);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // a token shared by several sequences has the same history in each, so its first one stands for all
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     s      = ubatch->seq_idx[seq_id];
        const int32_t      r      = rank[s][sinfo.idxs[0][i]];
        GGML_ASSERT(r >= 0);
        const int32_t      group  = r/kpool;

        // the token sees the full pools of its sequence before its own
        for (int32_t g = 0; g < group; ++g) {
            pool_mask_data[i*n_pool + seq_pools[s][g]] = zero;
        }

        // the token's own pool, up to the token itself, the token's cell again for the members it does not have yet
        for (int32_t m = 0; m < (int32_t) kpool; ++m) {
            const int32_t rm = group*(int32_t) kpool + m;
            tail_idxs_data[i*kpool + m] = rm <= r ? order[s][rm] : (int32_t) sinfo.idxs[0][i];
        }
    }

    ggml_backend_tensor_set(pool_idxs, pool_idxs_data.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(pool_pos,  pool_pos_data.data(),  0, ggml_nbytes(pool_pos));
    ggml_backend_tensor_set(pool_mask, pool_mask_data.data(), 0, ggml_nbytes(pool_mask));
    ggml_backend_tensor_set(tail_idxs, tail_idxs_data.data(), 0, ggml_nbytes(tail_idxs));
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

// the position of each cell of the K/V view per stream, -1 for an empty cell; a stream reads the cells of its first
// token's sequence (every token of a stream is in the same KV stream; set_input_attn_mask looks them up per token)
void llama_kv_cache::set_input_kv_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv     = dst->ne[0];
    const int64_t n_stream = dst->ne[1];
    GGML_ASSERT(ubatch->n_tokens % n_stream == 0);
    const int64_t n_tps = ubatch->n_tokens / n_stream;

    std::vector<int32_t> data(n_kv * n_stream);
    for (int64_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[s * n_tps][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            data[s * n_kv + j] = cells.is_empty(j) ? -1 : (int32_t) cells.pos_get(j);
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

void llama_kv_cache::get_cells_in_pos_range(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const {
    res.clear();
    if (p0 >= p1) {
        return;
    }

    const auto & cells = v_cells.at(seq_to_stream[seq_id]);
    const uint32_t lim = std::min<uint32_t>(n_kv, cells.size());

    for (uint32_t c = 0; c < lim; ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= p0 && p < p1) {
            res.push_back(c);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += layer.nbytes_k();
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.nbytes_v();
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    if (!ggml_is_quantized(k->type) && !ggml_needs_scale(k->type) && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        ggml_tensor * cur =
            build_rope_shift(cparams, ctx, layer.k(LLAMA_KV_INTENT_HOST_BYTES), inp->k_shift, layer.k_rot, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // the saved state has no record of a pending tree, restored it would pass for an ordinary sequence
    for (llama_seq_id s = 0; s < (llama_seq_id) v_trees.size(); ++s) {
        if ((seq_id == -1 || seq_id == s) && seq_tree_pending(s)) {
            throw std::runtime_error(format("sequence %d holds an uncommitted token tree", s));
        }
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    io.write(&n_stream, sizeof(n_stream));

    if (io.layout_only()) {
        io.write(&n_swa, sizeof(n_swa));
        io.write(&swa_type, sizeof(swa_type));
        state_write_data(io, { 0, {} });
        return;
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // check the cell is not SWA-masked
            if (add_cell && seq_id != -1) {
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream(cr.strm);

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream(cr.strm);
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream(cr.strm);
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        // the loaded rows come from no decode of this memory
        v_rollback[dest_seq_id] = {};

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

// The type a state was saved with is the type it restores into, so the refusal names both and the option that sets it.
static void llama_kv_state_type_mismatch(const char * what,
                                         const char * option,
                                         ggml_type    have,
                                         int32_t      saved,
                                         uint32_t     il) {
    const char * name = saved >= 0 && saved < GGML_TYPE_COUNT ? ggml_type_name((ggml_type) saved) : nullptr;
    LLAMA_LOG_ERROR("%s: mismatched %s type (layer %u): the state has %s, this context %s; restore it with %s %s\n",
                    __func__, what, il, name ? name : "an unknown type", ggml_type_name(have), option,
                    name ? name : "<type>");
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    mark_host_cells(sinfo);

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    struct cell_run { uint32_t from; uint32_t to; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            while (i1 < cell_count && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
            i0 = i1;
        }
    }

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    // A quantized type turns the rotation on, so the rotations are compared after the types: a type mismatch has to be
    // refused with the option that fixes it.
    const auto rot_matches = [](const char * what, uint32_t saved, uint32_t have) {
        if (saved != have) {
            LLAMA_LOG_ERROR("%s: incompatible %s rotation (%u instead of %u, see LLAMA_ATTN_ROT_DISABLE)\n",
                            "state_read_data", what, saved, have);
        }
        return saved == have;
    };

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream(strm);

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            llama_kv_state_type_mismatch("key", "-ctk", k->type, k_type_i_ref, il);
            return false;
        }
        if (!rot_matches("key", n_rot_k_ref, n_rot_k)) {
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream(strm);
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                llama_kv_state_type_mismatch("value", "-ctv", v->type, v_type_i_ref, il);
                return false;
            }
            if (!rot_matches("value", n_rot_v_ref, n_rot_v)) {
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream(strm);
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                llama_kv_state_type_mismatch("value", "-ctv", v->type, v_type_i_ref, il);
                return false;
            }
            if (!rot_matches("value", n_rot_v_ref, n_rot_v)) {
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    const bool has_data = !sinfo.empty() && sinfo.size() != 0;

    // before seq_rm: if the take back of the room fails, nothing has changed yet
    if (has_data) {
        mark_host_cells(sinfo);
    }

    seq_rm(seq_id, -1, -1);

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (!has_data) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream(strm);

        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);

        if (is_contiguous) {
            ggml_backend_tensor_memset(k, 0, sinfo.head() * k_size_row, cell_count * k_size_row);
        } else {
            for (uint32_t i = 0; i < cell_count; ++i) {
                ggml_backend_tensor_memset(k, 0, sinfo.idxs[0][i] * k_size_row, k_size_row);
            }
        }
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream(strm);
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

            if (is_contiguous) {
                ggml_backend_tensor_memset(v, 0, sinfo.head() * v_size_row, cell_count * v_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    ggml_backend_tensor_memset(v, 0, sinfo.idxs[0][i] * v_size_row, v_size_row);
                }
            }
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            if (is_contiguous) {
                const uint32_t h = sinfo.head();

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    ggml_backend_tensor_memset(v, 0, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                }
            } else {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        ggml_backend_tensor_memset(v, 0, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

// the full-cache context is the reserve context over every stream, by construction
llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : llama_kv_cache_context(kv, kv->get_n_stream()) {
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        uint32_t n_streams) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size();

    GGML_ASSERT(n_streams >= 1 && n_streams <= kv->get_n_stream());

    // worst case for graph reservation, only a unified cache splits into per-sequence lists
    n_kv_rows = kv->get_n_stream() == 1 ? n_kv : 0;

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph. It spans n_streams
    // streams, which is what a ubatch of n_streams sequences gets: the K/V views take their stream count from the
    // slot info and the mask from the ubatch
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_streams - 1;
    sinfos[0].idxs.resize(n_streams);
    for (uint32_t s = 0; s < n_streams; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        return kv->update(lctx, do_shift, sc_info) != LLAMA_MEMORY_UPDATE_FAILED;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv      = kv->get_n_kv(sinfos[i_cur]);
    n_kv_rows = kv->get_n_kv_rows(ubatches[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

void llama_kv_cache_context::cap_reserve(uint32_t n_cells) {
    n_kv      = std::min(n_kv, (int32_t) std::min<uint32_t>(n_cells, INT32_MAX));
    n_kv_rows = std::min(n_kv_rows, n_cells);
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    return n_kv_rows;
}

const llama_kv_cache::slot_info * llama_kv_cache_context::get_sinfo() const {
    return i_cur < sinfos.size() ? &sinfos[i_cur] : nullptr;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_k_scale(int32_t il) const {
    return kv->get_k_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_v_scale(int32_t il) const {
    return kv->get_v_scale(il);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn, &sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    kv->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, sinfos[i_cur], kpool, n_kv);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent);
}

void llama_kv_cache_context::set_input_kv_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_kv_pos(dst, ubatch);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}
