#include "llama-context.h"

#include "ggml-backend.h"
#include "ggml.h"
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
#    include "ggml-sycl.h"
#endif
#include "llama-arch.h"
#include "llama-auto-ubatch.h"
#include "llama-batch.h"
#include "llama-check-batch.h"
#include "llama-context-tenant.h"
#include "llama-ext.h"
#include "llama-fused-landing.h"
#include "llama-fused-resolution.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache.h"
#include "llama-load-measure.h"
#include "llama-measure-plan.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-residency-fixpoint.h"
#include "llama-sampler.h"
#include "llama.h"
#include "models/qwen4-kpool.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (moe_cache != nullptr) {
            for (const ggml_tensor * cached : moe_cache->get_experts_all(w)) {
                forward.emplace(cached, t);
            }
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static bool llama_context_sycl_hooks_enabled() {
    return !ggml_backend_device_backends_disabled();
}

static ggml_backend_reg_t llama_context_sycl_reg_from_dev(ggml_backend_dev_t dev) {
    if (!llama_context_sycl_hooks_enabled() || dev == nullptr) {
        return nullptr;
    }
    auto * reg = ggml_backend_dev_backend_reg(dev);
    return reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "SYCL") == 0 ? reg : nullptr;
}

static bool llama_context_dev_is_sycl(ggml_backend_dev_t dev) {
    return llama_context_sycl_reg_from_dev(dev) != nullptr;
}

// llama.cpp-xojq (quality round 1 Q4): the null-dev and null-reg checks
// below were duplicated verbatim across six proc-address lookups (the two
// pre-existing ones, runtime_proc/recheck_proc, folded into this helper in
// the same edit that added the four new ones for Task 4b). Every lookup is
// now one reinterpret_cast wrapping this call with its own symbol name and
// return type -- no template, since each caller's decltype differs.
static void * llama_context_sycl_proc_addr(ggml_backend_dev_t dev, const char * name) {
    if (!dev) {
        return nullptr;
    }
    auto * reg = llama_context_sycl_reg_from_dev(dev);
    if (!reg) {
        return nullptr;
    }
    return ggml_backend_reg_get_proc_address(reg, name);
}

// the decode room of the KV, only the hybrid memory with the indexer has one
static llama_kv_room * llama_context_kv_room(llama_memory_t memory) {
    const auto * mem = dynamic_cast<const llama_memory_hybrid_idx *>(memory);
    return mem != nullptr ? mem->get_room() : nullptr;
}

// what a graph updates in place besides the KV: the recurrent states
static std::vector<ggml_tensor *> llama_context_recurrent_state(llama_memory_t memory) {
    std::vector<ggml_tensor *> res;
    if (const auto * mem = dynamic_cast<const llama_memory_hybrid *>(memory)) {
        const llama_memory_recurrent * recr = mem->get_mem_recr();
        for (const auto * list : { &recr->r_l, &recr->s_l, &recr->p_l, &recr->spk_l, &recr->spv_l, &recr->spgb_l }) {
            std::copy_if(list->begin(), list->end(), std::back_inserter(res), [](ggml_tensor * t) { return t; });
        }
    }
    return res;
}

// The graph recordings of the SYCL backends name the decode room's tensors: its release drops them.
static void llama_context_wire_kv_room(llama_memory_t memory, const std::vector<ggml_backend_ptr> & backends) {
    llama_kv_room * room = llama_context_kv_room(memory);
    if (room == nullptr) {
        return;
    }
    using invalidate_t = void (*)(ggml_backend_t, const char *);
    std::vector<std::pair<ggml_backend_t, invalidate_t>> recorders;
    for (const auto & backend : backends) {
        auto invalidate = reinterpret_cast<invalidate_t>(
            llama_context_sycl_proc_addr(ggml_backend_get_device(backend.get()), "ggml_backend_sycl_graph_invalidate"));
        if (invalidate != nullptr) {
            recorders.emplace_back(backend.get(), invalidate);
        }
    }
    room->set_drop_recordings([recorders]() {
        for (const auto & [backend, invalidate] : recorders) {
            invalidate(backend, "kv-decode-room-release");
        }
    });

    // the count of one library, for the graphs that the thread of the decode submits
    using submits_t = uint64_t (*)();
    for (const auto & backend : backends) {
        auto submits = reinterpret_cast<submits_t>(llama_context_sycl_proc_addr(
            ggml_backend_get_device(backend.get()), "ggml_backend_sycl_graph_exec_submits"));
        if (submits != nullptr) {
            room->set_submit_count(submits);
            break;
        }
    }
}

llama_context::kv_room_release::~kv_room_release() {
    if (llama_kv_room * room = llama_context_kv_room(memory.get())) {
        room->drop_recordings();
    }
}

static bool llama_context_backend_is_sycl(ggml_backend_t backend) {
    return backend != nullptr && llama_context_dev_is_sycl(ggml_backend_get_device(backend));
}

// The host SCRATCH entries of the SYCL backend on `dev` (llama_context_sycl_host_hooks), by proc name in every link
// mode. A SYCL library without the notify leaves host SCRATCH ungrown, which is said once, here (§4.4 "On NULL").
static llama_context_sycl_host_hooks llama_context_sycl_host_procs(ggml_backend_dev_t dev) {
    llama_context_sycl_host_hooks hooks;
    auto *                        reg = llama_context_sycl_reg_from_dev(dev);
    if (!reg) {
        return hooks;
    }
    hooks.notify_host_buffer_sizes = reinterpret_cast<decltype(hooks.notify_host_buffer_sizes)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_notify_host_buffer_sizes"));
    hooks.begin_host_holders = reinterpret_cast<decltype(hooks.begin_host_holders)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_begin_host_holders"));
    hooks.plan_host_holders = reinterpret_cast<decltype(hooks.plan_host_holders)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_plan_host_holders"));
    hooks.commit_host_holders = reinterpret_cast<decltype(hooks.commit_host_holders)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_commit_host_holders"));
    hooks.host_scratch_trial = reinterpret_cast<decltype(hooks.host_scratch_trial)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_host_scratch_trial"));
    if (!hooks.host_scratch_trial) {
        hooks.host_scratch_trial = llama_context_sycl_trial_none;
    }
    if (!hooks.notify_host_buffer_sizes) {
        LLAMA_LOG_WARN("SYCL backend has no ggml_backend_sycl_notify_host_buffer_sizes; host SCRATCH is not grown\n");
    }
    return hooks;
}

// The host SCRATCH entries resolve from model.devices[0] alone (§4.4), so when it is not SYCL a SYCL device later in
// the list gets no notify, holder plan or SCRATCH transaction from this context. Said once per context, naming the
// list; nothing else changes.
static void llama_context_sycl_warn_dev0(const std::vector<llama_device> & devices) {
    if (devices.empty() || llama_context_dev_is_sycl(devices[0].dev)) {
        return;
    }
    bool        any_sycl = false;
    std::string names;
    for (const llama_device & d : devices) {
        any_sycl = any_sycl || llama_context_dev_is_sycl(d.dev);
        names += std::string(names.empty() ? "" : ", ") + ggml_backend_dev_name(d.dev);
    }
    if (any_sycl) {
        LLAMA_LOG_WARN(
            "host SCRATCH entries resolve from model.devices[0], which is not SYCL: the SYCL devices in "
            "[%s] get no host SCRATCH notify, holder plan or transaction from this context\n",
            names.c_str());
    }
}

// The backend of `dev` among `backends` when `dev` is SYCL, else nullptr. model.devices[0]'s is the one the notify
// and the SCRATCH transaction go through: its device's host buft is the one the CPU backend computes in (§4.4).
static ggml_backend_t llama_context_sycl_backend_of(const std::vector<ggml_backend_ptr> & backends,
                                                    ggml_backend_dev_t                    dev) {
    if (!llama_context_dev_is_sycl(dev)) {
        return nullptr;
    }
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

// The notify's answer (§4.4 "It returns bool"): false when host SCRATCH could not grow to cover this context's
// demand. The allocation goes ahead and takes the miss path, which the SCRATCH criterion names.
static void llama_context_sycl_notify_checked(bool grown, size_t host_compute_bytes, size_t host_output_bytes) {
    if (!grown) {
        LLAMA_LOG_WARN("host SCRATCH could not grow to %.1f MB for this context\n",
                       (host_compute_bytes + host_output_bytes) / 1024.0 / 1024.0);
    }
}

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
static int llama_context_sycl_device_index(ggml_backend_dev_t dev, int fallback) {
    const char * name = ggml_backend_dev_name(dev);
    if (name != nullptr && std::strncmp(name, GGML_SYCL_NAME, std::strlen(GGML_SYCL_NAME)) == 0) {
        const char * p = name + std::strlen(GGML_SYCL_NAME);
        if (*p >= '0' && *p <= '9') {
            return std::atoi(p);
        }
    }
    return fallback;
}

static bool llama_context_has_sycl_backend(const std::vector<ggml_backend_ptr> & backends) {
    for (const auto & backend : backends) {
        if (llama_context_backend_is_sycl(backend.get())) {
            return true;
        }
    }
    return false;
}

#    ifdef GGML_USE_SYCL
static void llama_context_sycl_attach_sched_plan(ggml_backend_sched_t sched,
                                                 const std::vector<ggml_backend_ptr> & backends) {
    if (llama_context_sycl_hooks_enabled() && sched != nullptr && llama_context_has_sycl_backend(backends)) {
        ggml_backend_sycl_set_sched_placement_plan(sched);
    }
}
#    endif

struct llama_context_sycl_exec_hooks {
    decltype(&ggml_backend_sycl_execution_context_create)               create        = nullptr;
    decltype(&ggml_backend_sycl_execution_context_bind_backend)         bind          = nullptr;
    decltype(&ggml_backend_sycl_execution_context_close_if_idle)        close_if_idle = nullptr;
    // Owner-targeted teardown sequence. A SYCL DSO older than llama.cpp-o6jx
    // exports none of these, and teardown then falls back to close_if_idle.
    decltype(&ggml_backend_sycl_execution_context_drain_terminal_events)       drain_terminal = nullptr;
    decltype(&ggml_backend_sycl_execution_context_begin_drain)                 begin_drain    = nullptr;
    decltype(&ggml_backend_sycl_execution_context_extract_control_host_allocs) extract_allocs = nullptr;
    decltype(&ggml_backend_sycl_execution_context_release_control_host_allocs) release_allocs = nullptr;
    decltype(&ggml_backend_sycl_execution_context_finish_drain)                finish_drain   = nullptr;

    bool has_drain_sequence() const {
        return drain_terminal && begin_drain && extract_allocs && release_allocs && finish_drain;
    }
};

#    ifdef GGML_USE_SYCL
static llama_context_sycl_exec_hooks llama_context_sycl_exec_procs(ggml_backend_dev_t /*dev*/) {
    llama_context_sycl_exec_hooks hooks;
    hooks.create         = &ggml_backend_sycl_execution_context_create;
    hooks.bind           = &ggml_backend_sycl_execution_context_bind_backend;
    hooks.close_if_idle  = &ggml_backend_sycl_execution_context_close_if_idle;
    hooks.drain_terminal = &ggml_backend_sycl_execution_context_drain_terminal_events;
    hooks.begin_drain    = &ggml_backend_sycl_execution_context_begin_drain;
    hooks.extract_allocs = &ggml_backend_sycl_execution_context_extract_control_host_allocs;
    hooks.release_allocs = &ggml_backend_sycl_execution_context_release_control_host_allocs;
    hooks.finish_drain   = &ggml_backend_sycl_execution_context_finish_drain;
    return hooks;
}
#    endif

// Owner-targeted context teardown (canonical §12.4/§12.8, llama.cpp-o6jx).
//
// The call order is mandatory: quiesce this exact context, take its drain
// ticket, wait again for its terminal events with the ticket held, extract the
// control-host batch, destroy that batch with no lock held, then finish the
// drain. Calling close_if_idle() on a context that ran graphs reports
// GGML_SYCL_EXECUTION_DEVICE_BUSY (result=4) because its per-device execution
// token is still owned; that path stays only as the fallback for a SYCL DSO too
// old to export the sequence.
static void llama_context_sycl_exec_drain_and_close(const char *                          func,
                                                    const llama_context_sycl_exec_hooks & hooks,
                                                    ggml_sycl_exec_context_id             context) {
    if (context.value == 0) {
        return;
    }

    if (!hooks.has_drain_sequence()) {
        if (hooks.close_if_idle) {
            const auto close_rc = hooks.close_if_idle(context);
            if (close_rc != GGML_SYCL_EXECUTION_OK && close_rc != GGML_SYCL_EXECUTION_STALE) {
                LLAMA_LOG_ERROR("%s: failed to close SYCL execution context: result=%d\n", func, (int) close_rc);
            }
        }
        return;
    }

    // A context nobody else knows about is already gone: STALE here is the
    // idempotent repeat, not a failure, and it must not fall back to a sweep.
    const auto quiesce_rc = hooks.drain_terminal(context);
    if (quiesce_rc != GGML_SYCL_EXECUTION_OK) {
        if (quiesce_rc != GGML_SYCL_EXECUTION_STALE) {
            LLAMA_LOG_ERROR("%s: failed to quiesce SYCL execution context: result=%d\n", func, (int) quiesce_rc);
        }
        return;
    }

    ggml_sycl_exec_drain_ticket ticket   = {};
    const auto                  begin_rc = hooks.begin_drain(context, &ticket);
    if (begin_rc != GGML_SYCL_EXECUTION_OK) {
        if (begin_rc != GGML_SYCL_EXECUTION_STALE) {
            LLAMA_LOG_ERROR("%s: failed to begin SYCL execution drain: result=%d\n", func, (int) begin_rc);
        }
        return;
    }

    // With the ticket held no new session or graph epoch can start, so this is
    // the wait that actually proves quiescence. It runs outside every backend
    // lock.
    const auto wait_rc = hooks.drain_terminal(context);
    if (wait_rc != GGML_SYCL_EXECUTION_OK) {
        LLAMA_LOG_ERROR("%s: failed to drain SYCL execution context: result=%d\n", func, (int) wait_rc);
    }

    ggml_sycl_exec_control_host_alloc_batch batch      = {};
    const auto                              extract_rc = hooks.extract_allocs(&ticket, &batch);
    if (extract_rc != GGML_SYCL_EXECUTION_OK) {
        // Deliberate: returning here strands the registry entry in DRAINING for
        // the process lifetime, because finish_drain is its only exit and also
        // the only path that erases it. Accepted rather than papered over -- the
        // terminal drain above has already cleared this context's device owners
        // (quarantining when the terminal is unprovable), so nothing device-side
        // is held, and every mem_handle is released independently of registry
        // state. A rollback counterpart is registry work owned by 1q72:
        // llama.cpp-34hr.
        LLAMA_LOG_ERROR("%s: failed to extract SYCL control-host allocations: result=%d\n", func, (int) extract_rc);
        return;
    }

    // Final mem_handle destruction, outside every lock, before the drain ends.
    const auto release_rc = hooks.release_allocs(ticket, &batch);
    if (release_rc != GGML_SYCL_EXECUTION_OK) {
        LLAMA_LOG_ERROR("%s: failed to release SYCL control-host allocations: result=%d\n", func, (int) release_rc);
    }

    const auto finish_rc = hooks.finish_drain(ticket, &batch);
    if (finish_rc != GGML_SYCL_EXECUTION_OK) {
        // Same deliberate tradeoff as the extract failure above, and the reason
        // this one should be unreachable: finish_drain's only non-identity
        // refusal is DEVICE_BUSY, which requires a live invocation on one of
        // this context's devices -- exactly what the two terminal drains have
        // already released. Recovery needs a registry rollback (llama.cpp-34hr).
        LLAMA_LOG_ERROR("%s: failed to finish SYCL execution drain: result=%d\n", func, (int) finish_rc);
    }
}
#else
// No SYCL backend can be present in a build with neither macro, so the shared callers (the measure-scope
// requirement in sched_reserve_impl) stay unguarded and compile everywhere (llama.cpp-txho).
static bool llama_context_has_sycl_backend(const std::vector<ggml_backend_ptr> &) {
    return false;
}
#endif

#if defined(GGML_BACKEND_DL) && !defined(GGML_USE_SYCL)
struct llama_context_sycl_dl_compute_hooks {
    decltype(&ggml_backend_sycl_host_compute_buffer_type)         host_compute    = nullptr;
    decltype(&ggml_backend_sycl_cpu_offload_compute_buffer_type)  cpu_compute     = nullptr;
    decltype(&ggml_backend_sycl_cpu_offload_available)            cpu_available   = nullptr;
    decltype(&ggml_backend_sycl_has_active_placement_plan)        has_active_plan = nullptr;
    int                                                           device_index    = -1;
};

static llama_context_sycl_dl_compute_hooks llama_context_sycl_compute_procs(ggml_backend_dev_t dev) {
    llama_context_sycl_dl_compute_hooks hooks;
    if (!dev) {
        return hooks;
    }
    auto * reg = llama_context_sycl_reg_from_dev(dev);
    if (!reg) {
        return hooks;
    }
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        if (ggml_backend_reg_dev_get(reg, i) == dev) {
            hooks.device_index = static_cast<int>(i);
            break;
        }
    }
    if (hooks.device_index < 0) {
        return {};
    }
    hooks.host_compute = reinterpret_cast<decltype(hooks.host_compute)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_host_compute_buffer_type"));
    hooks.cpu_compute = reinterpret_cast<decltype(hooks.cpu_compute)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_cpu_offload_compute_buffer_type"));
    hooks.cpu_available = reinterpret_cast<decltype(hooks.cpu_available)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_cpu_offload_available"));
    hooks.has_active_plan = reinterpret_cast<decltype(hooks.has_active_plan)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_has_active_placement_plan"));
    return hooks;
}

static llama_context_sycl_exec_hooks llama_context_sycl_exec_procs(ggml_backend_dev_t dev) {
    llama_context_sycl_exec_hooks hooks;
    if (!dev) {
        return hooks;
    }
    auto * reg = llama_context_sycl_reg_from_dev(dev);
    if (!reg) {
        return hooks;
    }
    hooks.create = reinterpret_cast<decltype(hooks.create)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_execution_context_create"));
    hooks.bind = reinterpret_cast<decltype(hooks.bind)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_execution_context_bind_backend"));
    hooks.close_if_idle = reinterpret_cast<decltype(hooks.close_if_idle)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_execution_context_close_if_idle"));
    hooks.drain_terminal = reinterpret_cast<decltype(hooks.drain_terminal)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_execution_context_drain_terminal_events"));
    hooks.begin_drain = reinterpret_cast<decltype(hooks.begin_drain)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_execution_context_begin_drain"));
    hooks.extract_allocs = reinterpret_cast<decltype(hooks.extract_allocs)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_execution_context_extract_control_host_allocs"));
    hooks.release_allocs = reinterpret_cast<decltype(hooks.release_allocs)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_execution_context_release_control_host_allocs"));
    hooks.finish_drain = reinterpret_cast<decltype(hooks.finish_drain)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_execution_context_finish_drain"));
    return hooks;
}

static decltype(&ggml_backend_sycl_set_runtime_context_for_model) llama_context_sycl_runtime_proc(
    ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_set_runtime_context_for_model)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_set_runtime_context_for_model"));
}

// llama.cpp-oyfl: lookup for the NARROW flash-attn-only re-check,
// mirroring llama_context_sycl_runtime_proc() above but for
// ggml_backend_sycl_recheck_runtime_context_flash_attn() (see that
// declaration's comment, ggml-sycl.h, for why it is a separate entry point
// rather than a second call into the full transaction).
static decltype(&ggml_backend_sycl_recheck_runtime_context_flash_attn) llama_context_sycl_recheck_proc(
    ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_recheck_runtime_context_flash_attn)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_recheck_runtime_context_flash_attn"));
}

// llama.cpp-xojq (nphx Task 4b): proc-address lookups for the auto
// micro-batch trial's three SYCL entry points, mirroring
// llama_context_sycl_runtime_proc()/llama_context_sycl_recheck_proc() above.
// A GGML_BACKEND_DL build whose SYCL DSO predates llama.cpp-tsfl (the probe
// and fallback counter) or this task (auto_ubatch_enabled's registration)
// exports none of these; sycl_select_auto_ubatch() treats a nullptr proc the
// same way every other caller in this file already does for
// llama_context_sycl_runtime_proc() -- as "unavailable", never dereferenced.
static decltype(&ggml_backend_sycl_probe_runtime_context_for_model) llama_context_sycl_probe_proc(
    ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_probe_runtime_context_for_model)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_probe_runtime_context_for_model"));
}

static decltype(&ggml_backend_sycl_compute_buffer_host_fallbacks) llama_context_sycl_fallbacks_proc(
    ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_compute_buffer_host_fallbacks)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_compute_buffer_host_fallbacks"));
}

// llama.cpp-kpjw: the per-rung hold-spill check (see ggml_backend_sycl_planned_hold_spill_fits in ggml-sycl.h). A SYCL
// DSO that predates it exports nothing; the trial then skips the check, never dereferences a null.
static decltype(&ggml_backend_sycl_planned_hold_spill_fits) llama_context_sycl_hold_spill_proc(ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_planned_hold_spill_fits)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_planned_hold_spill_fits"));
}

// llama.cpp-wr5u: the per-rung question about the draft model's room (see ggml_backend_sycl_planned_draft_room_fits in
// ggml-sycl.h). A SYCL DSO that predates it exports nothing and the trial does not ask.
static decltype(&ggml_backend_sycl_planned_draft_room_fits) llama_context_sycl_draft_room_proc(ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_planned_draft_room_fits)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_planned_draft_room_fits"));
}

// llama.cpp-mmi1: the by-name text for a refused scheduler compute buffer (see ggml_backend_sycl_compute_refusal_advice
// in ggml-sycl.h). A SYCL DSO that predates it exports nothing and the refusal carries no extra text.
static decltype(&ggml_backend_sycl_compute_refusal_advice) llama_context_sycl_compute_refusal_proc(
    ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_compute_refusal_advice)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_compute_refusal_advice"));
}

// llama.cpp-kpjw: re-reads the KV room a pinned -ub's hold epoch is judged with (ggml_backend_sycl_planned_hold_epoch_refresh
// in ggml-sycl.h). A SYCL DSO that predates it exports nothing and is skipped.
static decltype(&ggml_backend_sycl_planned_hold_epoch_refresh) llama_context_sycl_hold_epoch_refresh_proc(
    ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_planned_hold_epoch_refresh)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_planned_hold_epoch_refresh"));
}

static decltype(&ggml_backend_sycl_auto_ubatch_enabled) llama_context_sycl_auto_ubatch_enabled_proc(
    ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_auto_ubatch_enabled)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_auto_ubatch_enabled"));
}

// llama.cpp-7n6n (wires nphx Task 5): proc-address lookups for the
// persisted auto n_ubatch tuning cache's four entry points, mirroring the
// four lookups just above. A GGML_BACKEND_DL build whose SYCL DSO predates
// this task exports none of these; sycl_select_auto_ubatch() treats a
// nullptr proc as "cache unavailable" -- it skips the lookup/store and
// runs the ladder exactly as it did before this task, never dereferencing
// a null function pointer.
static decltype(&ggml_backend_sycl_ubatch_cache_enabled) llama_context_sycl_ubatch_cache_enabled_proc(
    ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_ubatch_cache_enabled)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_ubatch_cache_enabled"));
}

static decltype(&ggml_backend_sycl_ubatch_cache_path) llama_context_sycl_ubatch_cache_path_proc(
    ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_ubatch_cache_path)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_ubatch_cache_path"));
}

static decltype(&ggml_backend_sycl_ubatch_cache_lookup_layout1) llama_context_sycl_ubatch_cache_lookup_proc(
    ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_ubatch_cache_lookup_layout1)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_ubatch_cache_lookup_layout1"));
}

static decltype(&ggml_backend_sycl_ubatch_cache_store_layout1) llama_context_sycl_ubatch_cache_store_proc(
    ggml_backend_dev_t dev) {
    return reinterpret_cast<decltype(&ggml_backend_sycl_ubatch_cache_store_layout1)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_ubatch_cache_store_layout1"));
}
#endif

// The SYCL backend's capability-only supports_op (see ggml_backend_sycl_supports_op_capability in ggml-sycl.h), or
// nullptr when the device is not SYCL or the loaded SYCL DSO predates it; resolve_fused_ops() then falls back to
// the operand heuristic in llama-fused-landing.h.
static llama_fused_capability_fn llama_context_sycl_capability_proc(ggml_backend_dev_t dev) {
#if defined(GGML_USE_SYCL)
    return llama_context_dev_is_sycl(dev) ? &ggml_backend_sycl_supports_op_capability : nullptr;
#elif defined(GGML_BACKEND_DL)
    return reinterpret_cast<llama_fused_capability_fn>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_supports_op_capability"));
#else
    GGML_UNUSED(dev);
    return nullptr;
#endif
}

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
// llama.cpp-kpjw (r7 I3): a pinned -ub publishes its plan ONCE, before the memory module (the KV cache, the recurrent
// state) exists, so the KV room its hold epoch began with predates both. This re-reads it once they exist, before the
// compute buffers are reserved, so the context-init check judges with the room the rung actually had. (What the rung
// does not own is not snapshotted: it is every raw row but the rung's scheduler compute rows, read when asked.)
static void llama_context_sycl_hold_epoch_refresh(const std::vector<ggml_backend_ptr> & backends) {
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (!llama_context_dev_is_sycl(dev)) {
            continue;
        }
#    ifdef GGML_USE_SYCL
        auto refresh_fn = &ggml_backend_sycl_planned_hold_epoch_refresh;
#    else
        auto refresh_fn = llama_context_sycl_hold_epoch_refresh_proc(dev);
        if (!refresh_fn) {
            continue;
        }
#    endif
        refresh_fn(backend.get());
    }
}

// llama.cpp-wr5u: says once, after the context's final reserve, that the room kept for a draft model is gone. The trial
// asks only about rungs above the default, so a pinned -ub and the default rung can take it. This only logs.
static void llama_context_sycl_note_draft_room(const std::vector<ggml_backend_ptr> & backends, uint32_t n_ubatch) {
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (!llama_context_dev_is_sycl(dev)) {
            continue;
        }
#    ifdef GGML_USE_SYCL
        auto draft_room_fn = &ggml_backend_sycl_planned_draft_room_fits;
#    else
        auto draft_room_fn = llama_context_sycl_draft_room_proc(dev);
        if (!draft_room_fn) {
            continue;
        }
#    endif
        if (!draft_room_fn(backend.get())) {
            LLAMA_LOG_WARN(
                "[SYCL-PLAN] with n_ubatch=%u the KV zone no longer holds the room kept for the draft model: "
                "part of the draft may load in host memory and run slower\n",
                n_ubatch);
            return;
        }
    }
}

// llama.cpp-kpjw: the realized hold-spill check over every SYCL backend of a context, for a reserve that ran at
// `n_ubatch` (see ggml_backend_sycl_planned_hold_spill_fits in ggml-sycl.h). False when ANY backend's compute buffers
// the planned dense scratch kept out of the RUNTIME zone spilled outside the arena and left its card under the driver
// headroom; `*largest_ub` is then the smallest -ub the refusing backends say still fits (0: none known to). A SYCL
// DSO that predates the entry exports nothing and is skipped, never dereferenced.
static bool llama_context_sycl_hold_spill_fits(const std::vector<ggml_backend_ptr> & backends,
                                               uint32_t                              n_ubatch,
                                               uint32_t *                            largest_ub) {
    if (largest_ub) {
        *largest_ub = 0;
    }
    bool fits = true;
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (!llama_context_dev_is_sycl(dev)) {
            continue;
        }
#    ifdef GGML_USE_SYCL
        auto hold_spill_fn = &ggml_backend_sycl_planned_hold_spill_fits;
#    else
        auto hold_spill_fn = llama_context_sycl_hold_spill_proc(dev);
        if (!hold_spill_fn) {
            continue;
        }
#    endif
        uint32_t backend_largest = 0;
        if (!hold_spill_fn(backend.get(), n_ubatch, &backend_largest)) {
            if (largest_ub) {
                *largest_ub = fits ? backend_largest : std::min(*largest_ub, backend_largest);
            }
            fits = false;
        }
    }
    return fits;
}

// What a named refusal of a context appends when the constructor's publish lowered its -ub: the default the publish
// was refused at and why, so the -ub the error names is not read as the one that was asked for. Empty when the
// constructor did not lower it.
static std::string llama_context_sycl_ctor_lowered_note(uint32_t ctor_lowered_from, const std::string & cause) {
    if (ctor_lowered_from == 0) {
        return "";
    }
    return format("; auto n_ubatch was lowered from %u because %s", ctor_lowered_from, cause.c_str());
}
#endif

// llama.cpp-mmi1: the text a "failed to allocate compute ... buffers" refusal appends when a SYCL backend could not
// place the scheduler compute buffer: what was asked, the room each tier had, the largest -ub that fits and the
// GGML_SYCL_VRAM_BUDGET_PCT that would free enough (never a smaller -c; KV is placed, not shrunk). Empty when no SYCL
// backend recorded such a refusal, so a failure of another cause says nothing wrong, and with no SYCL backend or a
// SYCL DSO that predates the entry. `n_ubatch` is the shape the reserve ran at.
static std::string llama_context_sycl_compute_refusal_text(const std::vector<ggml_backend_ptr> & backends,
                                                           uint32_t                              n_ubatch) {
    std::string text;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (!llama_context_dev_is_sycl(dev)) {
            continue;
        }
#    ifdef GGML_USE_SYCL
        auto advice_fn = &ggml_backend_sycl_compute_refusal_advice;
#    else
        auto advice_fn = llama_context_sycl_compute_refusal_proc(dev);
        if (!advice_fn) {
            continue;
        }
#    endif
        char buf[2048];
        if (advice_fn(backend.get(), n_ubatch, buf, sizeof(buf)) > 0) {
            text += text.empty() ? ": " : "; ";
            text += buf;
        }
    }
#else
    GGML_UNUSED(backends);
    GGML_UNUSED(n_ubatch);
#endif
    return text;
}

// llama.cpp-kpjw: opens one of the SYCL backend's allocation scopes for its lifetime: the scheduler-compute scope (see
// llama_context::sycl_compute_scope_fn) or the next-n rows' scope (llama_context::h_nextn_dev_alloc). A null function
// (no SYCL backend, or a library without the export) opens nothing.
struct sycl_compute_scope_guard {
    void (*fn)(bool);

    explicit sycl_compute_scope_guard(void (*f)(bool)) : fn(f) {
        if (fn) {
            fn(true);
        }
    }

    ~sycl_compute_scope_guard() {
        if (fn) {
            fn(false);
        }
    }

    sycl_compute_scope_guard(const sycl_compute_scope_guard &)             = delete;
    sycl_compute_scope_guard & operator=(const sycl_compute_scope_guard &) = delete;
};

llama_context::sycl_compute_scope_fn_t llama_context::sycl_compute_scope_fn() {
    if (!sycl_compute_scope_resolved) {
        sycl_compute_scope_resolved = true;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            if (!llama_context_dev_is_sycl(dev)) {
                continue;
            }
#    ifdef GGML_USE_SYCL
            sycl_compute_scope_cached = &ggml_backend_sycl_compute_alloc_scope;
#    else
            sycl_compute_scope_cached = reinterpret_cast<sycl_compute_scope_fn_t>(
                llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_compute_alloc_scope"));
#    endif
            break;
        }
#endif
    }
    return sycl_compute_scope_cached;
}

// llama.cpp-kpjw: the ONLY two places a graph is allocated on this context's scheduler. A buffer the SYCL backend
// places while the scope is open is positively a scheduler compute buffer (it asks for the KV-zone-first placement,
// and feeds the per-rung request record the hold-spill fit judges from); one it places outside the scope is an ordinary
// request of the RUNTIME zone that nothing plans for or counts. Every allocation on the scheduler is a compute
// allocation, whoever asks (the decode graph, the reserve, the K-shift graph llama_kv_cache::update builds), so none
// goes to ggml_backend_sched_alloc_graph / ggml_backend_sched_reserve bare: a source gate pins that.
bool llama_context::sched_alloc_graph(ggml_cgraph * gf) {
    sycl_compute_scope_guard sycl_scope(sycl_compute_scope_fn());
    return ggml_backend_sched_alloc_graph(sched.get(), gf);
}

bool llama_context::sched_reserve_graph(ggml_cgraph * gf) {
    sycl_compute_scope_guard sycl_scope(sycl_compute_scope_fn());
    return ggml_backend_sched_reserve(sched.get(), gf);
}

// llama.cpp-38af: the compute-buffer buft for the CPU backend when the first
// device is a SYCL device. It is the generic host buft's pinned memory under a
// distinct identity that the SYCL backend never reports as supported, so
// ggml-backend-sched copies every CPU-produced activation into the SYCL
// backend's device compute buffer instead of a SYCL op reading pinned host
// memory in place. Returns nullptr for a non-SYCL device, or a SYCL module that
// predates the export; the caller then keeps the device's generic host buft.
static ggml_backend_buffer_type_t llama_context_sycl_cpu_activation_buft(ggml_backend_dev_t dev) {
#if defined(GGML_USE_SYCL)
    return llama_context_dev_is_sycl(dev) ? ggml_backend_sycl_cpu_activation_buffer_type() : nullptr;
#elif defined(GGML_BACKEND_DL)
    auto proc = reinterpret_cast<decltype(&ggml_backend_sycl_cpu_activation_buffer_type)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_cpu_activation_buffer_type"));
    return proc ? proc() : nullptr;
#else
    GGML_UNUSED(dev);
    return nullptr;
#endif
}

// llama.cpp-38af: the backend's own answer to "will the CPU execute any part of
// this graph", read from its published placement plan (host-planned dense layer,
// host-planned KV, a dense weight whose type has no device MUL_MAT kernel, a
// host-planned dense weight, or a fully host-planned expert tensor). False for a non-SYCL
// device, no active plan, or a SYCL module that predates the export, in which
// case the caller keeps the generic host buft.
static bool llama_context_sycl_plan_has_cpu_work(ggml_backend_dev_t dev) {
#if defined(GGML_USE_SYCL)
    return llama_context_dev_is_sycl(dev) && ggml_backend_sycl_plan_has_cpu_work(dev);
#elif defined(GGML_BACKEND_DL)
    auto proc = reinterpret_cast<decltype(&ggml_backend_sycl_plan_has_cpu_work)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_plan_has_cpu_work"));
    return proc && proc(dev);
#else
    GGML_UNUSED(dev);
    return false;
#endif
}

// llama.cpp-c6g7, llama.cpp-lx7v: whether the CPU backend runs the GET_ROWS of any table this context's graph gathers
// rows from: the scheduler's own rule, the first device that supports both the table's buffer and the op, over every
// device the scheduler is given (this model's and `ctx_other`'s). The tables are this model's, and `ctx_other`'s token
// table where the graph reads that one: this model has none (a DFlash or Eagle3 draft reads its target's) or never
// reads its own (the Gemma 4 assistant gathers its input rows from its target's). The last published plan does not
// answer this: a load that maps no file leaves a host table out of the final plan, and a draft's plan never names its
// target's table. Gather-only tables are meant to go to the host before a layer does, a DFlash-2 selector's candidate
// tables among them (llama.cpp-76pj), so a short load meets this case first.
static bool llama_context_gather_table_read_on_cpu(const llama_model & model, const llama_context * ctx_other) {
    std::vector<ggml_tensor *> tables  = model.gather_tables;
    std::vector<llama_device>  devices = model.devices;
    if (ctx_other != nullptr) {
        const llama_model & model_other = ctx_other->get_model();
        devices.insert(devices.end(), model_other.devices.begin(), model_other.devices.end());
        if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            tables.erase(std::remove(tables.begin(), tables.end(), model.tok_embd), tables.end());
        }
        if (model.tok_embd == nullptr || model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            tables.push_back(model_other.tok_embd);
        }
    }

    for (ggml_tensor * table : tables) {
        if (table == nullptr || table->buffer == nullptr) {
            continue;
        }

        ggml_init_params params = {
            /*.mem_size   =*/ 2 * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            throw std::runtime_error("failed to create the ggml context of the gather table probe");
        }
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, table->ne[2]);
        ggml_tensor * rows = ggml_get_rows(ctx.get(), table, ids);

        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(table->buffer);
        const bool on_device            = std::any_of(devices.begin(), devices.end(), [&](const llama_device & dev) {
            return ggml_backend_dev_supports_buft(dev.dev, buft) && ggml_backend_dev_supports_op(dev.dev, rows);
        });
        if (!on_device) {
            return true;
        }
    }
    return false;
}

// llama.cpp-38af: the compute-buffer buft for the CPU backend. `buft` is the
// backend's default. The first device's host buft is used for faster transfer of
// the intermediate state; when the CPU will actually produce activations a SYCL
// op consumes -- the backend's plan has CPU work, a table the graph gathers from
// is read on the CPU, or this is a partial offload
// (n_gpu_layers does not cover every layer and the output) -- it gets the
// dedicated activation buft instead, so the scheduler copies those activations to
// the device. With no CPU work the host buft stays: the dedicated identity would
// add split-copy names to the graph (the dkw0 replay-futility detector disables
// command-graph replay on a '#' name). The SYCL split then reads the CPU inputs
// from the host buft in place, and the SYCL graph pre-stage stages each one to the
// device. An in-place SYCL op never takes such an input's memory (ggml-alloc keeps
// a node in the buffer it was assigned). If the CPU still runs an op the SYCL
// backend does not support, the scheduler makes no copy of its output either. The
// pre-stage stages that output too, but the staged lookup takes only flagged graph
// inputs, so bin-broadcast or the top-k mask reading it while a command graph
// records finds no copy it may bake and throws. A whole-graph first recording then
// runs the graph directly and records no more graphs, and a dense block range
// recording fails the graph; the other recorders each fall back in their own way
// (graph-unrecordable-error.hpp in the SYCL backend lists them).
//
// The answer depends on the placement plan, which the auto-ubatch resyncs
// re-publish after the constructor enumerates the backends, so sched_reserve()
// calls this again right before it builds each scheduler.
static ggml_backend_buffer_type_t llama_context_cpu_compute_buft(const llama_model &        model,
                                                                 const llama_context *      ctx_other,
                                                                 ggml_backend_buffer_type_t buft,
                                                                 bool                       log) {
    if (model.devices.empty()) {
        return buft;
    }
    const auto & dev = model.devices[0];
    if (auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev)) {
        buft = host_buft;
    }
    const bool plan_cpu_work   = llama_context_sycl_plan_has_cpu_work(dev.dev);
    const bool partial_offload = model.n_gpu_layers() <= model.hparams.n_layer_all;
    const bool gather_table_cpu = llama_context_gather_table_read_on_cpu(model, ctx_other);
    if (plan_cpu_work || partial_offload || gather_table_cpu) {
        if (auto * activation_buft = llama_context_sycl_cpu_activation_buft(dev.dev)) {
            buft = activation_buft;
        }
    }
    // One line per selection; the backend logs which plan clause fired just above it.
    if (!log) {
        return buft;
    }
    LLAMA_LOG_DEBUG("[SYCL-CPU-ACT] CPU compute buft '%s': plan_cpu_work=%d partial_offload=%d gather_table_cpu=%d\n",
                    ggml_backend_buft_name(buft), plan_cpu_work, partial_offload, gather_table_cpu);
    return buft;
}

// llama.cpp-38af: re-select the CPU backend's compute buft against the placement plan as it stands NOW.
// The auto-ubatch candidate and settle resyncs re-plan after the constructor chose it, and no plan
// mutation happens between a reserve's call here and its scheduler's construction (the narrow flash-attn
// recheck in resolve_fused_ops() runs with allow_replan=false), so this is the final answer for that
// scheduler; the pipeline-parallel retry reuses it. The MEASURE and the ALLOC of one reserve both call it
// so they plan against the same buft.
static void llama_context_cpu_compute_buft_reselect(const llama_model &                       model,
                                                    const llama_context *                     ctx_other,
                                                    const std::vector<ggml_backend_t> &       backend_ptrs,
                                                    std::vector<ggml_backend_buffer_type_t> & backend_buft,
                                                    bool                                      log) {
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        if (!model.devices.empty() &&
            ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i])) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            backend_buft[i] = llama_context_cpu_compute_buft(
                model, ctx_other, ggml_backend_get_default_buffer_type(backend_ptrs[i]), log);
        }
    }
}

// The index in backend_ptrs of the CPU backend when it computes in model.devices[0]'s SYCL host buft or that buft's
// activation twin, the buffer the notify's host_compute_bytes covers (the predicate measure_tenant_caps reads); -1
// when model.devices[0] is not SYCL or the CPU backend computes elsewhere.
static int llama_context_sycl_host_compute_index(const llama_model &                             model,
                                                 const std::vector<ggml_backend_t> &             backend_ptrs,
                                                 const std::vector<ggml_backend_buffer_type_t> & backend_buft) {
    if (model.devices.empty() || !llama_context_dev_is_sycl(model.devices[0].dev)) {
        return -1;
    }
    ggml_backend_buffer_type_t host_buft       = ggml_backend_dev_host_buffer_type(model.devices[0].dev);
    ggml_backend_buffer_type_t activation_buft = llama_context_sycl_cpu_activation_buft(model.devices[0].dev);
    for (size_t i = 0; i < backend_ptrs.size() && i < backend_buft.size(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i])) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        if (backend_buft[i] && (backend_buft[i] == host_buft || backend_buft[i] == activation_buft)) {
            return (int) i;
        }
    }
    return -1;
}

// The host compute buffer `sched` allocated in that buft: the witness compares it with the notified figure, and the
// commit's re-notify records it (§4.4 "The same fact for the notify's measure").
static size_t llama_context_sycl_host_compute_allocated(const llama_model &                             model,
                                                        ggml_backend_sched_t                            sched,
                                                        const std::vector<ggml_backend_t> &             backend_ptrs,
                                                        const std::vector<ggml_backend_buffer_type_t> & backend_buft) {
    const int host_index = llama_context_sycl_host_compute_index(model, backend_ptrs, backend_buft);
    return sched && host_index >= 0 ? ggml_backend_sched_get_buffer_size(sched, backend_ptrs[host_index]) : 0;
}

// Resets a flag to false when the scope that set it ends, on every return and every exception.
struct llama_context_flag_reset {
    bool & flag;

    explicit llama_context_flag_reset(bool & f) : flag(f) {}

    ~llama_context_flag_reset() { flag = false; }

    llama_context_flag_reset(const llama_context_flag_reset &)             = delete;
    llama_context_flag_reset & operator=(const llama_context_flag_reset &) = delete;
};

// llama.cpp-7n6n (wires nphx Task 5): a cheap, deterministic FNV-1a hash
// over every loaded tensor's (name, byte size) -- a proxy for "this exact
// set of quantized weights", used only to invalidate the persisted auto
// n_ubatch cache entry when the model file underneath changes (re-quantised,
// replaced) even though its GGUF general.name and total byte count
// (llama_model::size()) might coincidentally still match. Not a general
// model-identity primitive: it does not need to be collision-resistant or
// order-independent across different loaders, only reproducible for the
// SAME loader loading the SAME file (tensors_by_name's iteration order is
// the load order, which is deterministic for one GGUF).
static uint64_t llama_context_sycl_model_tensor_hash(const llama_model & model) {
    uint64_t h         = 0xcbf29ce484222325ULL;  // FNV-1a 64-bit offset basis
    auto     mix_bytes = [&h](const void * data, size_t n) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 0x100000001b3ULL;  // FNV-1a 64-bit prime
        }
    };
    for (const auto & nt : model.tensors_by_name) {
        mix_bytes(nt.first.data(), nt.first.size());
        const size_t nbytes = ggml_nbytes(nt.second);
        mix_bytes(&nbytes, sizeof(nbytes));
    }
    return h;
}

// llama.cpp-oyfl: name the specific ggml_sycl_lifecycle_result the narrow
// re-check can return, so a thrown exception distinguishes the guard's own
// PLAN_REJECTED (whose arithmetic and remediation are already printed by
// ggml_sycl_check_nonfa_attn_scratch() to the [SYCL-PLAN] log) from every
// other result, which are argument-validation/identity failures this call
// should not normally see at all. Guarded by the SAME broad condition as
// the block at lines 87-233 above (GGML_USE_SYCL || GGML_BACKEND_DL) --
// NOT the narrower GGML_BACKEND_DL-without-GGML_USE_SYCL condition the
// proc-lookup helpers immediately above this comment need. This function
// only needs the enum ggml-sycl.h declares under that broader condition
// (see the #include near the top of this file), and its caller
// (sycl_recheck_runtime_context_flash_attn(), far below) is reachable in
// a direct GGML_USE_SYCL build too, where that narrower block never
// compiles at all. (Previously defined inside that narrower block by
// mistake, which left it undeclared in a direct GGML_USE_SYCL build --
// build-oyfl-6 caught this.)
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
static const char * sycl_recheck_lifecycle_result_name(ggml_sycl_lifecycle_result rc) {
    switch (rc) {
        case GGML_SYCL_LIFECYCLE_OK:
            return "OK";
        case GGML_SYCL_LIFECYCLE_NULL_OUTPUT:
            return "NULL_OUTPUT (invalid backend or context)";
        case GGML_SYCL_LIFECYCLE_FOREIGN_BACKEND:
            return "FOREIGN_BACKEND (not a SYCL device)";
        case GGML_SYCL_LIFECYCLE_STALE_IDENTITY:
            return "STALE_IDENTITY (no plan is currently published, the model token no longer matches "
                   "the published plan, or the plan snapshot changed under the lock)";
        case GGML_SYCL_LIFECYCLE_BUSY:
            return "BUSY (module admission refused -- shutdown in progress)";
        case GGML_SYCL_LIFECYCLE_PLAN_REJECTED:
            return "PLAN_REJECTED (the non-FA attention scratch guard refused this shape -- see the "
                   "[SYCL-PLAN] log lines above for the arithmetic and remediation)";
        default:
            return "unrecognized ggml_sycl_lifecycle_result";
    }
}
#endif

// The backend's plan-scope entry points. A SYCL DSO that does not export them leaves
// every proc null; a planned context cannot exist without them, because the copy that
// owns the scopes is acquired through the same table.
struct llama_context_sycl_plan_procs {
    decltype(&ggml_backend_sycl_plan_scope_open)              scope_open              = nullptr;
    decltype(&ggml_backend_sycl_plan_scope_open_load_measure) scope_open_load_measure = nullptr;
    decltype(&ggml_backend_sycl_plan_scope_failure)           scope_failure           = nullptr;
    decltype(&ggml_backend_sycl_plan_scope_close)             scope_close             = nullptr;
};

static llama_context_sycl_plan_procs llama_context_sycl_plan_procs_for(const std::vector<ggml_backend_ptr> & backends) {
    llama_context_sycl_plan_procs procs;
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (!llama_context_dev_is_sycl(dev)) {
            continue;
        }
#ifdef GGML_USE_SYCL
        procs.scope_open              = &ggml_backend_sycl_plan_scope_open;
        procs.scope_open_load_measure = &ggml_backend_sycl_plan_scope_open_load_measure;
        procs.scope_failure           = &ggml_backend_sycl_plan_scope_failure;
        procs.scope_close             = &ggml_backend_sycl_plan_scope_close;
#elif defined(GGML_BACKEND_DL)
        procs.scope_open = reinterpret_cast<decltype(procs.scope_open)>(
            llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_plan_scope_open"));
        procs.scope_open_load_measure = reinterpret_cast<decltype(procs.scope_open_load_measure)>(
            llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_plan_scope_open_load_measure"));
        procs.scope_failure = reinterpret_cast<decltype(procs.scope_failure)>(
            llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_plan_scope_failure"));
        procs.scope_close = reinterpret_cast<decltype(procs.scope_close)>(
            llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_plan_scope_close"));
#endif
        break;
    }
    return procs;
}

// The L4 entry points (the tenant publish, coverage query, load-time late check and residency probe), the load's
// compute-term record and compute reservation, and the state term's reservation, record and late check
// (llama.cpp-p6i0). The backend declares them in ggml-sycl.h; a backend that does not define
// them answers a null proc address and the readers in llama-context-tenant.h then fail closed. Every link mode
// resolves them the same way, through the SYCL reg's proc address by the names ggml-sycl-l4-procs.h pins, from the
// first SYCL backend of the context. No weak reference, no direct reference: one path.
[[maybe_unused]] static llama_sycl_l4_procs llama_context_sycl_l4_procs_for_dev(ggml_backend_dev_t dev) {
    llama_sycl_l4_procs procs;
    if (!llama_context_dev_is_sycl(dev)) {
        return procs;
    }
    procs.publish = reinterpret_cast<decltype(procs.publish)>(
        llama_context_sycl_proc_addr(dev, GGML_SYCL_PROC_SET_RUNTIME_CONTEXT_DESC));
    procs.coverage =
        reinterpret_cast<decltype(procs.coverage)>(llama_context_sycl_proc_addr(dev, GGML_SYCL_PROC_TENANT_COVERAGE));
    procs.late_check =
        reinterpret_cast<decltype(procs.late_check)>(llama_context_sycl_proc_addr(dev, GGML_SYCL_PROC_LOAD_LATE_CHECK));
    procs.probe_residency = reinterpret_cast<decltype(procs.probe_residency)>(
        llama_context_sycl_proc_addr(dev, GGML_SYCL_PROC_PROBE_RESIDENCY));
    procs.record_term = reinterpret_cast<decltype(procs.record_term)>(
        llama_context_sycl_proc_addr(dev, GGML_SYCL_PROC_LOAD_RECORD_COMPUTE_TERM));
    procs.reserve_term = reinterpret_cast<decltype(procs.reserve_term)>(
        llama_context_sycl_proc_addr(dev, GGML_SYCL_PROC_LOAD_RESERVE_COMPUTE_TERM));
    procs.term_bytes = reinterpret_cast<decltype(procs.term_bytes)>(
        llama_context_sycl_proc_addr(dev, GGML_SYCL_PROC_LOAD_COMPUTE_TERM_BYTES));
    procs.reserve_state = reinterpret_cast<decltype(procs.reserve_state)>(
        llama_context_sycl_proc_addr(dev, GGML_SYCL_PROC_LOAD_RESERVE_STATE_TERM));
    procs.record_state = reinterpret_cast<decltype(procs.record_state)>(
        llama_context_sycl_proc_addr(dev, GGML_SYCL_PROC_LOAD_RECORD_STATE_TERM));
    procs.late_check_state = reinterpret_cast<decltype(procs.late_check_state)>(
        llama_context_sycl_proc_addr(dev, GGML_SYCL_PROC_LOAD_LATE_CHECK_STATE));
    procs.planned_state = reinterpret_cast<decltype(procs.planned_state)>(
        llama_context_sycl_proc_addr(dev, GGML_SYCL_PROC_PLANNED_STATE_TERM));
    return procs;
}

[[maybe_unused]] static llama_sycl_l4_procs llama_context_sycl_l4_procs_for(
    const std::vector<ggml_backend_ptr> & backends) {
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (llama_context_dev_is_sycl(dev)) {
            return llama_context_sycl_l4_procs_for_dev(dev);
        }
    }
    return {};
}

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
// llama.cpp-p6i0: the context-init comparison of each SYCL device's recurrent state with the load's planned state term.
// The state sits in the device's plain buffer type (the KV cache has its own), which is the device's compute buft, so
// the memory's bytes for backend_buft[i] are that device's state, the quantity the load's probe measured and reserved.
// The load measured it at n_seq_max 1; a context with more sequences allocates more, and
// llama_context_state_excess_text names the excess at WARN. Never a refusal: the context stays as the user asked.
static void llama_context_sycl_warn_state_excess(
    const llama_sycl_l4_procs &                          procs,
    const std::vector<ggml_backend_t> &                  backend_ptrs,
    const std::vector<ggml_backend_buffer_type_t> &      backend_buft,
    const std::map<ggml_backend_buffer_type_t, size_t> & memory_bytes,
    uint32_t                                             n_seq_max) {
    for (size_t i = 0, sycl_ordinal = 0; i < backend_ptrs.size() && i < backend_buft.size(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
        if (!llama_context_dev_is_sycl(dev)) {
            continue;
        }
        const int32_t device  = llama_context_sycl_device_index(dev, (int) sycl_ordinal++);
        const auto    state   = memory_bytes.find(backend_buft[i]);
        const size_t  real    = state != memory_bytes.end() ? state->second : 0;
        uint64_t      planned = 0;
        if (real == 0 || !llama_sycl_l4_planned_state_term(procs, device, &planned)) {
            continue;
        }
        const std::string warn = llama_context_state_excess_text(device, n_seq_max, planned, real);
        if (!warn.empty()) {
            LLAMA_LOG_WARN("%s: %s\n", __func__, warn.c_str());
        }
    }
}
#endif

// llama.cpp-7gno: what the constructor's planned-reserve decision reads. The chunk-cap copy's two procs come the way the
// scope's own do (the symbols in a direct build, the reg's proc address under GGML_BACKEND_DL), from the first SYCL backend
// of the context. `plan_active` is the process-global active-plan predicate at construction.
struct llama_context_sycl_plan_caps_procs {
    decltype(&ggml_backend_sycl_plan_caps_new)  caps_new    = nullptr;
    decltype(&ggml_backend_sycl_plan_caps_free) caps_free   = nullptr;
    bool                                        plan_active = false;
};

[[maybe_unused]] static llama_context_sycl_plan_caps_procs llama_context_sycl_plan_caps_procs_for(
    const std::vector<ggml_backend_ptr> & backends) {
    llama_context_sycl_plan_caps_procs procs;
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (!llama_context_dev_is_sycl(dev)) {
            continue;
        }
#ifdef GGML_USE_SYCL
        procs.caps_new    = &ggml_backend_sycl_plan_caps_new;
        procs.caps_free   = &ggml_backend_sycl_plan_caps_free;
        procs.plan_active = llama_context_sycl_hooks_enabled() && ggml_backend_sycl_has_active_placement_plan();
#elif defined(GGML_BACKEND_DL)
        procs.caps_new = reinterpret_cast<decltype(procs.caps_new)>(
            llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_plan_caps_new"));
        procs.caps_free = reinterpret_cast<decltype(procs.caps_free)>(
            llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_plan_caps_free"));
        const auto hooks  = llama_context_sycl_compute_procs(dev);
        procs.plan_active = hooks.has_active_plan && hooks.has_active_plan();
#endif
        break;
    }
    return procs;
}

// llama.cpp-7gno: whether the L4 surface the planned reserve needs is all there. moua's three procs
// (llama_sycl_l4_procs::available()) are not enough by themselves: the residency fixpoint also needs the tenant-aware
// residency probe, which L4 does not define yet. Until that probe is looked up here, and this flag flips with it, no
// context is planned whatever the backend exports, so the three procs landing cannot turn the legacy publish path
// into a construction failure.
// This flag is an interim latch, not a second source of truth: the eventual single source of "the probe is wired" is
// the probe proc's presence in llama_sycl_l4_procs::available(). llama.cpp-hdpd names the proc, adds it to available()
// and deletes this constant in the same commit (llama_context_l4_ready then asks the proc, not the constant).
static constexpr bool llama_context_residency_probe_wired = false;

[[maybe_unused]] static bool llama_context_l4_ready(const std::vector<ggml_backend_ptr> & backends) {
    return llama_context_residency_probe_wired && llama_context_sycl_l4_procs_for(backends).available();
}

// A plan scope open on the calling thread for one MEASURE or ALLOC of one context,
// closed when it leaves scope. While it is open the compute bufts' get_max_size answer
// from the context's chunk-cap copy. It opens only for a context that owns that copy
// (`caps` non-null): for any other it stays closed, and the caller does not ask.
struct llama_plan_scope {
    llama_plan_scope(const llama_context_sycl_plan_procs & procs,
                     uint32_t                              context_id,
                     enum ggml_sycl_plan_scope_mode        mode,
                     ggml_backend_sycl_plan_caps_t         caps) :
        failure_fn(procs.scope_failure),
        close_fn(procs.scope_close) {
        if (caps != nullptr && procs.scope_open != nullptr && close_fn != nullptr) {
            scope = procs.scope_open(context_id, mode, caps);
        }
    }

    // The load-time measure's scope: it holds no copy and freezes nothing, and reads the plan override
    // the measure function installed.
    llama_plan_scope(const llama_context_sycl_plan_procs & procs, enum ggml_sycl_measure_stage stage) :
        failure_fn(procs.scope_failure),
        close_fn(procs.scope_close) {
        if (procs.scope_open_load_measure != nullptr && close_fn != nullptr) {
            scope = procs.scope_open_load_measure(stage);
        }
    }

    ~llama_plan_scope() {
        if (scope != nullptr) {
            close_fn(scope);
        }
    }

    llama_plan_scope(const llama_plan_scope &)             = delete;
    llama_plan_scope & operator=(const llama_plan_scope &) = delete;

    bool is_open() const { return scope != nullptr; }

    // The first failed read in the scope (a cap the copy could not answer), or null.
    const char * failure() const { return scope != nullptr && failure_fn != nullptr ? failure_fn(scope) : nullptr; }

  private:
    decltype(&ggml_backend_sycl_plan_scope_failure) failure_fn = nullptr;
    decltype(&ggml_backend_sycl_plan_scope_close)   close_fn   = nullptr;
    void *                                          scope      = nullptr;
};

// The sink the resolution report prints through, and the trampolines the unwind guard calls.
static void fused_resolution_sink(fused_resolution_level level, const char * text) {
    if (level == FUSED_RESOLUTION_LEVEL_WARN) {
        LLAMA_LOG_WARN("%s\n", text);
    } else {
        LLAMA_LOG_INFO("%s\n", text);
    }
}

struct fused_resolution_guard_arg {
    llama_context *          ctx;
    const fused_resolution * record;
};

static void fused_resolution_report_trampoline(void * arg) {
    auto * a = static_cast<fused_resolution_guard_arg *>(arg);
    a->ctx->fused_resolution_report(*a->record);
}

static void fused_resolution_lost_trampoline(void * arg) noexcept {
    static_cast<fused_resolution_guard_arg *>(arg)->ctx->fused_resolution_report_lost();
}

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_conv_2d_dw_probe = {
    /*.op               =*/ LLM_FUSED_OP_CONV_2D_DW,
    /*.name             =*/ "direct depthwise conv",
    /*.n_tokens_per_seq =*/ 1,
};

static bool llama_model_reads_target_features(const llama_model & model) {
    return model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH;
}

// A context's n_ctx before it is padded and split: 0 asks for the model's training context.
static void llama_cparams_set_n_ctx(llama_cparams &              cparams,
                                    const llama_context_params & params,
                                    const llama_hparams &        hparams) {
    cparams.n_ctx = params.n_ctx == 0 ? hparams.n_ctx_train : params.n_ctx;
}

// The sequence layout of a context from its n_ctx, n_seq_max and kv_unified: n_ctx padded to 256, and n_ctx_seq, the
// share of it one sequence gets. Returns false if n_ctx was rounded to a multiple of n_seq_max.
static bool llama_cparams_set_sequence_layout(llama_cparams & cparams) {
    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
        return true;
    }

    cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
    cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

    if (cparams.n_ctx_seq == 0) {
        throw std::runtime_error("n_ctx_seq == 0");
    }

    if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
        cparams.n_ctx = cparams.n_ctx_seq * cparams.n_seq_max;
        return false;
    }
    return true;
}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params,
              llama_measure_context_args * measure) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    measure_only = measure != nullptr;
    if (measure_only) {
        measure_log_quiet.emplace();
    }

    // A model the measure cannot walk is refused by name, before anything is built. llama_load_measure
    // asks the same question first and returns it as `unsupported`; this is the constructor's own guard.
    if (measure_only) {
        const std::string unsupported = llama_measure_unsupported_reason(model);
        if (!unsupported.empty()) {
            throw llama_measure_unsupported(unsupported);
        }
    }

    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    if (!measure_only) {
        LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);
    }

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        if (!measure_only) {
            LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                            __func__, cparams.n_rs_seq);
        }
        cparams.n_rs_seq = 0;
    }

    // TODO: consider a dedicated llm_arch_supports_rs_replay helper for the delta-net architecture list
    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE || model.arch == LLM_ARCH_NEMOCHONK ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev  = false;
    cparams.embeddings_layer_inp_attn = false;
    cparams.embeddings_nextn_dev      = false;
    cparams.ctx_state_src             = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    llama_cparams_set_n_ctx(cparams, params, hparams);
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // kept for every architecture, cparams.ctx_other only for the ones that read the parent's state
    ctx_parent = params.ctx_other;

    if (llama_model_needs_ctx_other(model)) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (llama_model_reads_target_features(model)) {
        if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }

        // draft reads the concatenated target layer features
        if (params.ctx_other) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;

            for (const auto id : model.target_layer_ids) {
                if (id < 0 || (uint32_t) id > hparams_tgt.n_layer()) {
                    throw std::runtime_error(format("%s target layer id %d is out of range [0, %u]",
                                                    model.arch_name().c_str(), id, hparams_tgt.n_layer()));
                }
            }

            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd;
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(model.arch_name() + " encoder width mismatch: draft " +
                                         std::to_string(hparams.n_embd_inp_enc()) + " != target " + std::to_string(n_embd_inp_enc));
            }
        }
    }

    // older DFlash GGUFs for M-RoPE targets have no rope sections
    // NeoX rope == degenerate M-RoPE [n_rot/2, 0, 0, 0], so switch the draft to M-RoPE to follow the target positions
    if (model.arch == LLM_ARCH_DFLASH && params.ctx_other != nullptr &&
            params.ctx_other->get_model().hparams.n_pos_per_embd() > 1 &&
            hparams.rope_type == LLAMA_ROPE_TYPE_NEOX && model.layers[0].rope_freqs == nullptr) {
        if (!measure_only) {
            LLAMA_LOG_WARN("%s: DFlash draft has no rope sections but the target uses M-RoPE, using [%u, 0, 0, 0]\n", __func__, hparams.n_rot_full / 2);
        }
        auto & hparams_mut = const_cast<llama_model &>(model).hparams;
        hparams_mut.rope_sections = { (int) hparams.n_rot_full / 2, 0, 0, 0 };
        hparams_mut.rope_type     = llama_model_rope_type(&model);
        GGML_ASSERT(hparams.rope_type == LLAMA_ROPE_TYPE_MROPE);
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT);
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // a model that needs ctx_other follows its flash attention setting instead of resolving it here. The assistant
    // shares ctx_other's KV cache, and the probe disables flash attention when the layers and the shared KV are on
    // different devices, which breaks a quantized V cache. A draft that borrows ctx_other's embeddings or output
    // follows it as well.
    if (llama_model_needs_ctx_other(model)) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!measure_only && !cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // The CPU reduction pins five ops of a layer whose key cache is host data; the layer decides, not the sequence count.
    if (model.arch == LLM_ARCH_QWEN4EXP) {
        cparams.qwen4_kpool_cpu = qwen4_kpool_cpu_enabled(getenv("LLAMA_QWEN4_KPOOL_CPU"));
    }

    // only the PLE conv uses it, skip the probe for the other models
    cparams.fused_conv_2d_dw = true;
    cparams.auto_fcdw        = hparams.ple_conv_kernel > 0;
    // Select the pre-fusion PLE graph before both placement measurement and runtime reservation.
    if (model.arch == LLM_ARCH_QWEN4EXP && cparams.auto_fcdw) {
        const char * im2col = getenv("LLAMA_QWEN4_PLE_IM2COL");
        if (im2col && strcmp(im2col, "1") == 0) {
            cparams.fused_conv_2d_dw = false;
            cparams.auto_fcdw        = false;
            if (!measure_only) {
                LLAMA_LOG_INFO("%s: LLAMA_QWEN4_PLE_IM2COL=1, using im2col for PLE convolution\n", __func__);
            }
        }
    }

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    // An encoder pass returns a row for every token, so a model with an encoder keeps n_batch. A DFlash drafter injects its
    // features with a decode that asks for no output rows, so its context holds only the rows that were asked for; an
    // explicit encode() grows the output buffer in output_reserve(). With embeddings on every token is an output, so that
    // context keeps n_batch too.
    const bool full_outputs = llama_model_has_encoder(&model) && (model.arch != LLM_ARCH_DFLASH || cparams.embeddings);
    cparams.n_outputs_max   = params.n_outputs_max == 0 || full_outputs ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    // (a measure-only context sizes no sampling graph)
    if (!measure_only && params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                if (!measure_only) {
                    LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
                }
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.swa_full       = params.swa_full;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        if (!measure_only) {
            LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__,
                           llm_arch_name(model.arch));
        }
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows        = false;
        cparams.fused_kv_rows_decode = false;
        cparams.fused_kv_rows_prompt = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            // a unified cache attends to the cells of each sequence only
            // the k-pool (QSA) selection attends through row lists whenever the cache has a single stream
            cparams.auto_fkvr = (cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK) ||
                                (hparams.indexer_kpool > 0 && cparams.n_seq_max == 1);
        } else {
            if (!measure_only) {
                LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            }
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            if (!measure_only) {
                LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
            }
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (!measure_only && cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    if (!llama_cparams_set_sequence_layout(cparams) && !measure_only) {
        LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
    }

    if (!measure_only) {
        LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
        LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
        LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
        LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
        LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
        LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
        LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
        LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
        LLAMA_LOG_INFO("%s: swa_full              = %s\n",   __func__, cparams.swa_full ? "true" : "false");
        LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
        LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
        LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
        LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
        LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
        LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);
    }

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        if (!measure_only) {
            LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                    __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
        }
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        if (!measure_only) {
            LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                    __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
        }
    }

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    auto sycl_exec_close_if_idle = [&](ggml_backend_dev_t dev) {
        if (!dev || sycl_exec_context.value == 0) {
            return;
        }
        // Construction unwind: no graph has run, so the context is genuinely
        // idle and close_if_idle is the exact operation. Teardown of a context
        // that ran graphs uses llama_context_sycl_exec_drain_and_close instead.
        auto exec_hooks = llama_context_sycl_exec_procs(dev);
        if (exec_hooks.close_if_idle) {
            (void) exec_hooks.close_if_idle(sycl_exec_context);
        }
        sycl_exec_context = {};
    };

    struct sycl_exec_context_scope {
        decltype(sycl_exec_close_if_idle) & close_fn;
        ggml_backend_dev_t                 dev = nullptr;
        bool                               armed = false;

        ~sycl_exec_context_scope() {
            if (armed) {
                close_fn(dev);
            }
        }
    } sycl_exec_scope{ sycl_exec_close_if_idle, nullptr, false };
#endif

    if (!hparams.vocab_only && measure_only) {
        // The measure backends are the caller's: no device init, no execution context, no threadpool
        // and no output buffer. The CPU backend is the last of them.
        measure_stage = measure->stage;
        backends      = std::move(measure->backends);
        if (backends.empty()) {
            throw std::runtime_error("a measure-only context needs its backends");
        }
        backend_cpu = backends.back().get();
        if (ggml_backend_dev_type(ggml_backend_get_device(backend_cpu)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            throw std::runtime_error("the last backend of a measure-only context must be the CPU backend");
        }
    }

    if (!hparams.vocab_only && !measure_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        bool sycl_exec_created = false;
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            if (!llama_context_dev_is_sycl(dev)) {
                continue;
            }
            sycl_exec_scope.dev = dev;
            // the SYCL KV planner counts this context's K and V types from its first publish on
            auto set_kv_types   = reinterpret_cast<void (*)(ggml_backend_t, ggml_type, ggml_type)>(
                llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_set_context_kv_types"));
            if (set_kv_types) {
                set_kv_types(backend.get(), params.type_k, params.type_v);
            }
            auto exec_hooks = llama_context_sycl_exec_procs(dev);
            if (!exec_hooks.create || !exec_hooks.bind || !exec_hooks.close_if_idle) {
                throw std::runtime_error(format("missing SYCL execution lifecycle procedures for %s backend", ggml_backend_dev_name(dev)));
            }
            auto create_exec = exec_hooks.create;
            auto bind_exec   = exec_hooks.bind;
            if (!create_exec || !bind_exec) {
                continue;
            }
            if (!sycl_exec_created) {
                const auto exec_rc = create_exec(&sycl_exec_context);
                if (exec_rc != GGML_SYCL_EXECUTION_OK) {
                    throw std::runtime_error(format("failed to allocate SYCL execution context: result=%d", (int) exec_rc));
                }
                sycl_exec_created = true;
                sycl_exec_scope.armed = true;
            }
            const auto bind_rc = bind_exec(backend.get(), sycl_exec_context);
            if (bind_rc != GGML_SYCL_EXECUTION_OK) {
                sycl_exec_close_if_idle(dev);
                throw std::runtime_error(format("failed to bind SYCL execution context: result=%d", (int) bind_rc));
            }
            sycl_exec_context_bound = true;
        }
#endif
    }

    // The auto n_ubatch trial's decision, made before the constructor's publish below: a publish refused for fit walks
    // -ub down only on a context the trial runs for. It reads the params, cparams and the GPU backends, which all exist
    // here.
    bool sycl_auto_ubatch_trial = false;
    if (!hparams.vocab_only && !measure_only) {
        // llama.cpp-xojq (nphx Task 4b, c-wgxn): run the SYCL auto
        // micro-batch selection trial IN PLACE OF the unconditional
        // sched_reserve() below, when all four conditions hold: the caller
        // did not pin -ub explicitly (n_ubatch_auto), this context has a
        // SYCL backend, GGML_SYCL_AUTO_UBATCH allows it, and the model is
        // causal (comment c-dcct: a non-causal model's n_ubatch == n_batch
        // semantics must never be shrunk by the trial). Any condition false
        // falls through to today's single sched_reserve() call, unchanged.
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        const bool sycl_backend_present     = llama_context_has_sycl_backend(backends);
        bool       sycl_auto_ubatch_enabled = false;
        // The accessor is consulted only once the cheap conditions hold, so an
        // older SYCL DSO's proc lookup does not run for a pinned -ub or a
        // non-causal model.
        if (params.n_ubatch_auto && cparams.causal_attn && sycl_backend_present) {
#    ifdef GGML_USE_SYCL
            sycl_auto_ubatch_enabled = ggml_backend_sycl_auto_ubatch_enabled();
#    else
            ggml_backend_dev_t sycl_dev = nullptr;
            for (auto & backend : backends) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
                if (llama_context_dev_is_sycl(dev)) {
                    sycl_dev = dev;
                    break;
                }
            }
            auto auto_ubatch_enabled_fn = llama_context_sycl_auto_ubatch_enabled_proc(sycl_dev);
            sycl_auto_ubatch_enabled    = auto_ubatch_enabled_fn && auto_ubatch_enabled_fn();
#    endif
        }
        sycl_auto_ubatch_trial = llama_auto_ubatch_trial_runs(params.n_ubatch_auto, cparams.causal_attn,
                                                              sycl_backend_present, sycl_auto_ubatch_enabled);
#endif
    }

    if (!hparams.vocab_only && !measure_only) {
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        // The constructor's publish, before the memory module: the KV cache is created with the residency of the
        // publish that stands. A refusal fails the context, unless it is a fit verdict on a context the trial runs for
        // (llama_auto_ubatch_ctor_walks_down): -ub then walks down from the default by the trial's own descent rule
        // until a publish stands, and the trial starts from that rung and asks nothing above it, or takes its single
        // reserve there when no ladder rung lies between that rung and its cap (sycl_auto_ubatch_prepare). A refusal
        // on the walk that is no fit verdict ends it, as it ends the trial's.
        {
            const uint32_t       asked_ubatch = cparams.n_ubatch;
            std::string          walked;
            sched_reserve_result first_refusal{ sched_reserve_status::OK, "" };
            sched_reserve_result last_refusal{ sched_reserve_status::OK, "" };

            // One publish site for the default and every rung of the walk: true when the publish stood.
            auto publish_at = [&](uint32_t ub) {
                cparams.n_ubatch = ub;
                walked.append(walked.empty() ? "" : ",").append(std::to_string(ub));
                const sched_reserve_result published = sycl_publish_runtime_context(cparams.flash_attn);
                if (published.status == sched_reserve_status::OK) {
                    return true;
                }
                if (first_refusal.status == sched_reserve_status::OK) {
                    first_refusal = published;
                }
                last_refusal = published;
                return false;
            };
            if (!publish_at(asked_ubatch)) {
                if (!llama_auto_ubatch_ctor_walks_down(sycl_auto_ubatch_trial, first_refusal.fit_refusal)) {
                    throw std::runtime_error(first_refusal.reason);
                }
                // A default under twice the descent floor has no rung under it, so nothing is walked and its own
                // refusal is the answer, as it is for a context that does not walk.
                if (llama_auto_ubatch_next_lower(asked_ubatch) == 0) {
                    throw std::runtime_error(first_refusal.reason);
                }
                // Each rung under the default, largest first (the default is the walk's cap: nothing above it is
                // asked), until one stands or a refusal is no fit verdict.
                bool           walk_aborted = false;
                const uint32_t stood        = llama_auto_ubatch_descend(asked_ubatch, asked_ubatch, [&](uint32_t c) {
                    if (publish_at(c)) {
                        return true;
                    }
                    walk_aborted = !last_refusal.fit_refusal;
                    return walk_aborted;
                });
                if (stood == 0 || walk_aborted) {
                    // The last refusal is named only when it says something the first does not.
                    const std::string last_note = last_refusal.reason == first_refusal.reason ?
                                                      std::string() :
                                                      format("; the last refusal: %s", last_refusal.reason.c_str());
                    throw std::runtime_error(
                        format("%s (auto n_ubatch: the constructor's publish walked -ub down through %s and none "
                               "stood%s)",
                               first_refusal.reason.c_str(), walked.c_str(), last_note.c_str()));
                }
                sycl_ctor_lowered_from  = asked_ubatch;
                sycl_ctor_lowered_cause = format("the constructor's publish at %u was refused (%s)", asked_ubatch,
                                                 first_refusal.reason.c_str());
            }
        }
#endif

        // add ACCEL backends (such as BLAS)
        const size_t backend_dev_count = ggml_backend_dev_count();
        for (size_t i = 0; i < backend_dev_count; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
                auto set_check_batch_fn =
                    (set_check_batch_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_set_check_batch");
                if (set_check_batch_fn) {
                    set_check_batch_fns.emplace_back(backend.get(), set_check_batch_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // The host SCRATCH entries, before the first notify: the output buffer's, right below.
        sycl_host_hooks = llama_context_sycl_host_procs(model.devices.empty() ? nullptr : model.devices[0].dev);
        llama_context_sycl_warn_dev0(model.devices);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            if (!measure_only) {
                LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buffer_name    (buf_output.get()),
                        ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
            }
        }
    }

    // init backends
    // The backend enumeration and the pipeline-parallel decision read the model, cparams and the backends, never
    // the memory module, so they run first: whatever measures the compute buffers during construction needs the
    // bufts and the final pipeline_parallel flag.
    if (!hparams.vocab_only) {
        if (!measure_only) {
            LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);
        }

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

#ifdef GGML_USE_SYCL
        int sycl_gpu_idx = 0;
#endif
        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto * dev = ggml_backend_get_device(backend.get());
            auto backend_type = ggml_backend_dev_type(dev);

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                // (llama.cpp-38af: or its activation twin when the CPU produces activations; re-selected in
                // sched_reserve() once the placement plan is final)
                buft = llama_context_cpu_compute_buft(model, cparams.ctx_other, buft, !measure_only);
            }
#ifdef GGML_USE_SYCL
            else if (backend_type == GGML_BACKEND_DEVICE_TYPE_GPU && llama_context_dev_is_sycl(dev)) {
                const int sycl_dev = llama_context_sycl_device_index(dev, sycl_gpu_idx);

                const bool plan_active =
                    llama_context_sycl_hooks_enabled() && ggml_backend_sycl_has_active_placement_plan();

                if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
                    if (plan_active) {
                        // Its alloc_buffer takes a direct host-pinned allocation before any scope
                        // check: an unscoped GPU compute buffer in host memory.
                        throw std::runtime_error(
                            "tensor-split host compute buffer under an active SYCL placement plan");
                    }
                    buft = ggml_backend_sycl_host_compute_buffer_type(sycl_dev);
                    if (!measure_only) {
                        LLAMA_LOG_DEBUG("%s: using SYCL host compute buffer for GPU %d in tensor split mode\n",
                                        __func__, sycl_dev);
                    }
                } else {
                    bool use_host_compute = false;
                    const char * env_host_compute = std::getenv("GGML_SYCL_HOST_COMPUTE");
                    if (env_host_compute != nullptr) {
                        use_host_compute = std::atoi(env_host_compute) != 0;
                    } else {
                        const char * env_cpu_offload = std::getenv("GGML_SYCL_CPU_OFFLOAD");
                        if (env_cpu_offload != nullptr && std::atoi(env_cpu_offload) != 0) {
                            if (!ggml_backend_sycl_cpu_offload_available()) {
                                static bool warned_cpu_offload_unavailable = false;
                                if (!warned_cpu_offload_unavailable) {
                                    if (!measure_only) {
                                        LLAMA_LOG_WARN("%s: GGML_SYCL_CPU_OFFLOAD=1 but no SYCL CPU device is available; "
                                                       "keeping GPU compute buffers device-local\n", __func__);
                                    }
                                    warned_cpu_offload_unavailable = true;
                                }
                            } else {
                                static bool warned_host_compute_opt_in = false;
                                if (!warned_host_compute_opt_in) {
                                    if (!measure_only) {
                                        LLAMA_LOG_INFO("%s: GGML_SYCL_CPU_OFFLOAD=1 active; host-pinned compute buffers "
                                                       "remain opt-in (set GGML_SYCL_HOST_COMPUTE=1 to force)\n", __func__);
                                    }
                                    warned_host_compute_opt_in = true;
                                }
                            }
                        }
                    }
                    if (use_host_compute && plan_active) {
                        // D12: a GPU op's compute buffer in host memory is the forbidden GPU
                        // zero-copy read of host memory, so the device buft stays.
                        static bool warned_host_compute_plan = false;
                        if (!warned_host_compute_plan) {
                            if (!measure_only) {
                                LLAMA_LOG_WARN(
                                    "%s: GGML_SYCL_HOST_COMPUTE=1 is not honoured under an active SYCL "
                                    "placement plan: a GPU op's compute buffer in host memory is a GPU "
                                    "zero-copy read of host memory; keeping the device compute buffer\n",
                                    __func__);
                            }
                            warned_host_compute_plan = true;
                        }
                        use_host_compute = false;
                    }
                    if (use_host_compute) {
                        buft = ggml_backend_sycl_cpu_offload_compute_buffer_type(sycl_dev);
                        if (!measure_only) {
                            LLAMA_LOG_INFO("%s: using SYCL host-pinned compute buffer for GPU %d\n", __func__, sycl_dev);
                        }
                    }
                }

                sycl_gpu_idx++;
            }
#elif defined(GGML_BACKEND_DL)
            else if (backend_type == GGML_BACKEND_DEVICE_TYPE_GPU) {
                const auto hooks = llama_context_sycl_compute_procs(dev);
                if (hooks.host_compute && hooks.cpu_compute && hooks.cpu_available) {
                    const int sycl_dev = hooks.device_index;
                    const bool plan_active = hooks.has_active_plan && hooks.has_active_plan();
                    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
                        if (plan_active) {
                            throw std::runtime_error(
                                "tensor-split host compute buffer under an active SYCL placement plan");
                        }
                        buft = hooks.host_compute(sycl_dev);
                    } else if (const char * env = std::getenv("GGML_SYCL_HOST_COMPUTE"); env && std::atoi(env) != 0) {
                        if (plan_active) {
                            static bool warned_host_compute_plan = false;
                            if (!warned_host_compute_plan) {
                                if (!measure_only) {
                                    LLAMA_LOG_WARN(
                                        "%s: GGML_SYCL_HOST_COMPUTE=1 is not honoured under an active SYCL "
                                        "placement plan: a GPU op's compute buffer in host memory is a GPU "
                                        "zero-copy read of host memory; keeping the device compute buffer\n",
                                        __func__);
                                }
                                warned_host_compute_plan = true;
                            }
                        } else {
                            buft = hooks.cpu_compute(sycl_dev);
                        }
                    } else if (const char * env = std::getenv("GGML_SYCL_CPU_OFFLOAD"); env && std::atoi(env) != 0) {
                        (void) hooks.cpu_available();
                    }
                }
            }
#endif

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        if (!measure_only) {
            LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());
        }

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

#ifdef GGML_USE_SYCL
        if (pipeline_parallel && llama_context_sycl_hooks_enabled() && ggml_backend_sycl_has_active_placement_plan()) {
            pipeline_parallel = false;
        }
#elif defined(GGML_BACKEND_DL)
        if (pipeline_parallel) {
            for (const auto & backend : backends) {
                const auto hooks = llama_context_sycl_compute_procs(ggml_backend_get_device(backend.get()));
                if (hooks.has_active_plan && hooks.has_active_plan()) {
                    pipeline_parallel = false;
                    break;
                }
            }
        }
#endif

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            if (!measure_only) {
                LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
            }
        }
    }

    // Everything the planned ladder's rung set depends on is made here, before the memory module exists
    // (sycl_auto_ubatch_prepare), from the trial decision made before the constructor's publish; the reserve below
    // runs the trial on it.
    if (!hparams.vocab_only && !measure_only) {
        if (sycl_auto_ubatch_trial) {
            sycl_auto_ubatch_prepare(params.type_k, params.type_v);
        }
        // A -ub the constructor's publish lowered is announced by the trial, with whatever the trial does to it after;
        // a trial that takes its single reserve (an empty prep) announces nothing, so it is announced here.
        if (sycl_ctor_lowered_from != 0 && !auto_ubatch_prep) {
            sycl_announce_ctor_lowered_ubatch();
        }

        // llama.cpp-7gno: a context under an active SYCL placement plan owns a chunk-cap copy and runs the residency
        // fixpoint before its memory module exists. Production-unreachable until the residency probe is wired
        // (llama_context_l4_ready): every context stays unplanned and takes the legacy publish path. The copy is
        // acquired straight into the member, so a fixpoint refusal frees it while the constructor unwinds.
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        // The proc lookups are made only once L4 is ready: decide() answers UNPLANNED before it reads them otherwise, so
        // until then a SYCL context pays for none of them.
        const bool                               plan_l4_ready = llama_context_l4_ready(backends);
        const llama_context_sycl_plan_caps_procs plan_procs =
            plan_l4_ready ? llama_context_sycl_plan_caps_procs_for(backends) : llama_context_sycl_plan_caps_procs{};
        const llama_plan_caps_decision plan_decision =
            llama_plan_caps_decide(llama_context_has_sycl_backend(backends), plan_procs.plan_active,
                                   plan_procs.caps_new != nullptr, plan_procs.caps_free != nullptr, plan_l4_ready);
        if (plan_decision == LLAMA_PLAN_CAPS_REFUSE_NO_PROCS) {
            throw std::runtime_error(llama_plan_caps_missing_procs_reason());
        }
        if (plan_decision == LLAMA_PLAN_CAPS_ACQUIRE) {
            plan_caps = llama_plan_caps_ptr(plan_procs.caps_new(), llama_plan_caps_deleter{ plan_procs.caps_free });
            if (!plan_caps) {
                throw std::runtime_error("ggml_backend_sycl_plan_caps_new failed to create the chunk-cap copy");
            }
            sched_residency_fixpoint();
        }
#endif
    }

    // init the memory module
    if (!hparams.vocab_only) {
        memory_auto_fa = cparams.auto_fa;
        params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        // a measure-only context's memory sits on dummy buffers too, whatever the model's no_alloc
        memory.reset(model.create_memory(params_mem, cparams, measure_only));

        // llama.cpp-p6i0: the state this context's memory allocated against the state term the load planned. A
        // measure-only context is the measure itself and allocates nothing.
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        if (!measure_only && memory && llama_context_has_sycl_backend(backends)) {
            llama_context_sycl_warn_state_excess(llama_context_sycl_l4_procs_for(backends), backend_ptrs, backend_buft,
                                                 memory->memory_breakdown(), cparams.n_seq_max);
        }
#endif
        llama_context_wire_kv_room(memory.get(), backends);
    }

    // the measure-only context's one MEASURE, on a scheduler of its own: no ALLOC, no ladder, no publish
    if (!hparams.vocab_only && measure_only) {
        if (cparams.pipeline_parallel) {
            measure_status = { sched_reserve_status::FAILED,
                               "pipeline parallelism is on for the measured placement (no plan override is active)" };
        } else {
            sched_measure_storage storage(cparams);
            sched_reserve_state   measure_state = storage.state();

            measure_status = sched_reserve_impl(sched_reserve_mode::MEASURE, measure_state);
            if (measure_status.status == sched_reserve_status::OK && !storage.cparams.flash_attn &&
                ggml_is_quantized(params.type_v)) {
                measure_status = { sched_reserve_status::REFUSED,
                                   "quantized V cache was requested, but this requires Flash Attention" };
            }
            measure_plan = std::move(storage.plan);
        }
    }

    // reserve the compute buffers
    if (!hparams.vocab_only && !measure_only) {
        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft,
                                                          cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        } else if (llama_moe_cache::required(model)) {
            throw std::runtime_error("the experts that are not in host memory need a MoE cache (moe_cache_size > 0)");
        }

        // A pinned -ub publishes its plan once, before the memory module exists: re-read the KV room that epoch is
        // judged with now that the KV cache and the recurrent state do. (The ladder publishes per rung, after them, and
        // begins its own epochs; refreshing the construction-time one first changes nothing for it.)
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        if (llama_context_has_sycl_backend(backends)) {
            llama_context_sycl_hold_epoch_refresh(backends);
        }
#endif
        if (sycl_auto_ubatch_trial) {
            sycl_select_auto_ubatch();
        } else {
            sched_reserve();
        }
        auto_ubatch_prep.reset();
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        if (llama_context_has_sycl_backend(backends)) {
            llama_context_sycl_note_draft_room(backends, cparams.n_ubatch);
        }
#endif

        // llama.cpp-kpjw: the realized hold-spill check, for the reserve that is final whichever way it was made. The
        // ladder asks it per rung (try_candidate); a pinned -ub, or a ladder that never ran, reserves once with nobody
        // asking, and a compute buffer the planned dense scratch's hold kept out of the RUNTIME zone that then lives
        // outside the arena can leave the card under the driver headroom the arena expects (B50, Qwen, -ub 1024: a
        // 461 MB buffer, flash attention out of resources at the first graph and a hang). Refuse the context here,
        // by name, with the -ub that fits, instead.
        //
        // The gap, not covered here: a lazy re-reserve LATER (sched_need_reserve set by an adapter change, a changed
        // backend sampler, a toggled embeddings or causal mode) makes new compute buffers this check never sees. The
        // hold-induced spill of those is checked by nobody until the next context-init; tracked separately, not handled
        // here.
        //
        // Skipped when the trial just passed the same check for this very sched (sycl_hold_spill_validated_ub): the
        // two readings of the live free memory can differ at the margin, and the ladder's winner must not be
        // overturned by a re-read.
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        if (llama_context_has_sycl_backend(backends) && sycl_hold_spill_validated_ub != cparams.n_ubatch) {
            uint32_t largest_ub = 0;
            if (!llama_context_sycl_hold_spill_fits(backends, cparams.n_ubatch, &largest_ub)) {
                throw std::runtime_error(format(
                    "compute buffers held out of the SYCL RUNTIME zone for the planned dense scratch spilled outside "
                    "the VRAM arena and left a card under the driver headroom the arena expects (n_ubatch=%u); %s%s",
                    cparams.n_ubatch,
                    largest_ub != 0 ?
                        format("the largest -ub that fits is about %u, a power of two, estimated by scaling the "
                               "measured compute buffers (or free VRAM on the card)",
                               largest_ub)
                            .c_str() :
                        "no -ub is known to fit: free VRAM on the card",
                    llama_context_sycl_ctor_lowered_note(sycl_ctor_lowered_from, sycl_ctor_lowered_cause).c_str()));
            }
        }
#endif

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    if (!measure_only) {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // registered last, so that a constructor that throws leaves no dangling child in the parent
    if (sched_child) {
        ctx_parent->ctx_children.push_back(this);
    }
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    sycl_exec_scope.armed = false;
#endif
}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    llama_context(model, params, nullptr) {
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // the MoE cache reads its counters from the devices
    moe_cache.reset();

    // the children allocate their graphs in the compute buffers of this context, they must be freed first
    GGML_ASSERT(ctx_children.empty());

    if (sched_child) {
        auto & children = ctx_parent->ctx_children;
        children.erase(std::remove(children.begin(), children.end(), this), children.end());
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    // (a measure-only context ran no ALLOC and has nothing to compare)
    if (!measure_only && !model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if ((sched_child || !ctx_children.empty()) && size_act > size_exp) {
                // shared compute buffers also fit the graphs of the parent or child contexts
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, shared with the parent or child contexts, expectation %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                if (!measure_only) {
                    LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                        __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
                }
            }
        }
    }
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    if (!measure_only && sycl_exec_context_bound && sycl_exec_context.value != 0) {
        try {
            synchronize();
        } catch (const std::exception & e) {
            if (!measure_only) {
                LLAMA_LOG_ERROR("%s: failed to synchronize before SYCL execution drain: %s\n", __func__, e.what());
            }
        } catch (...) {
            if (!measure_only) {
                LLAMA_LOG_ERROR("%s: failed to synchronize before SYCL execution drain\n", __func__);
            }
        }
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            if (!llama_context_dev_is_sycl(dev)) {
                continue;
            }
            llama_context_sycl_exec_drain_and_close(__func__, llama_context_sycl_exec_procs(dev), sycl_exec_context);
            break;
        }
    }
#endif
    ggml_opt_free(opt_ctx);
}

// The publish: the FULL runtime-context transaction (KV replan, MoE MMID
// reaccount/materialize, plan republish) on every SYCL backend this context
// has, since this is where n_ctx/n_ubatch are established for the context in
// the first place. It returns what happened instead of throwing, and it never
// waits: a result that is not OK is mapped by value, not retried.
//   - every non-OK result is a REFUSED naming the result code, BUSY included;
//     BUSY is also named a [CONTEXT-PLAN-BUG], since under the replan scope
//     the backend answers a non-ACTIVE module with PLAN_REJECTED instead.
// sycl_resync_runtime_context_flash_attn() below is the throwing form for the
// callers that still run before a reserve of their own.
sched_reserve_result llama_context::sycl_publish_runtime_context(bool flash_attn) {
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
#    ifdef GGML_USE_SYCL
        auto runtime_context_fn =
            llama_context_dev_is_sycl(dev) ? &ggml_backend_sycl_set_runtime_context_for_model : nullptr;
#    else
        auto runtime_context_fn = llama_context_sycl_runtime_proc(dev);
#    endif
        if (runtime_context_fn) {
            const auto & owner = model.get_sycl_model_token();
            if (owner.model_id == 0 || owner.load_txn_id == 0) {
                continue;
            }
            const ggml_sycl_model_token token = { owner.model_id, owner.load_txn_id, owner.slot,
                                                  owner.slot_generation };
            // llama.cpp-3aos: cparams.kv_unified threaded the
            // same way cparams.n_seq_max already is -- SYCL's KV planner
            // needs it to pick the right SWA sizing mode (see
            // ggml_backend_sycl_set_runtime_context_for_model()'s
            // declaration comment, ggml-sycl.h). llama.cpp-uajm:
            // cparams.swa_full likewise -- with it set llama_kv_cache_iswa
            // allocates SWA layers at full n_ctx and the planner must too.
            const auto rc = runtime_context_fn(backend.get(), token, cparams.n_ctx, cparams.n_ubatch, cparams.n_seq_max,
                                               cparams.kv_unified, cparams.swa_full, flash_attn);
            // Under the process-global replan scope (L0) the backend's module
            // guard is the single emission site for "the module is not
            // ACTIVE": it logs, aborts under strict and answers PLAN_REJECTED,
            // never BUSY. A BUSY that still reaches this call means the guard
            // drifted, so say so; the REFUSED below carries the result code.
            if (rc == GGML_SYCL_LIFECYCLE_BUSY) {
                LLAMA_LOG_ERROR(
                    "[CONTEXT-PLAN-BUG] publish answered BUSY under the replan scope: module guard drifted\n");
            }
            // Not OK is mapped by value and never waited on. The caller (sched_reserve_nothrow) leaves
            // sched_need_reserve set, so the next decode or encode runs the whole transaction again,
            // this publish included; until one succeeds no graph is computed (decode and encode return -2).
            if (rc != GGML_SYCL_LIFECYCLE_OK) {
                // A plan the transaction refused is a fit verdict on the rung; BUSY, a stale identity or any other
                // lifecycle result is not, and the ladder must not lower -ub for it.
                return { sched_reserve_status::REFUSED,
                         format("failed to activate exact SYCL model plan: result=%d", (int) rc),
                         rc == GGML_SYCL_LIFECYCLE_PLAN_REJECTED };
            }
        }
    }
#endif
    return { sched_reserve_status::OK, "" };
}

// The throwing form of the full publish, for the trial's candidate and settle
// publishes. The constructor's own publish, right after model activation and
// before any auto flash_attn_type is resolved, calls
// sycl_publish_runtime_context() directly instead: it reads a refusal's fit
// verdict to walk -ub down. See the declaration in
// llama-context.h. resolve_fused_ops() does NOT call this: once an AUTO
// flash_attn_type resolves, only flash_attn_enabled has changed, so it calls
// the narrow sycl_recheck_runtime_context_flash_attn() below instead, rather
// than re-running this whole transaction for no reason.
void llama_context::sycl_resync_runtime_context_flash_attn() {
    const sched_reserve_result result = sycl_publish_runtime_context(cparams.flash_attn);
    if (result.status != sched_reserve_status::OK) {
        throw std::runtime_error(result.reason);
    }
}

// llama.cpp-oyfl: the narrow re-check, called ONLY by resolve_fused_ops()
// once an AUTO flash_attn_type resolves. Calls
// ggml_backend_sycl_recheck_runtime_context_flash_attn() (see its own
// comment for why this is a separate, minimal entry point rather than a
// second call into the full transaction above, and for why it is NOT
// read-only: it takes the same module-admission guard and tensor-inventory
// lock the full transaction does) -- no BUSY retry here: BUSY from this
// call means the module admission guard refused because a shutdown is in
// progress, which a second try would not change.
void llama_context::sycl_recheck_runtime_context_flash_attn() {
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
#    ifdef GGML_USE_SYCL
        auto recheck_fn =
            llama_context_dev_is_sycl(dev) ? &ggml_backend_sycl_recheck_runtime_context_flash_attn : nullptr;
#    else
        auto recheck_fn = llama_context_sycl_recheck_proc(dev);
#    endif
        if (recheck_fn) {
            const auto & owner = model.get_sycl_model_token();
            if (owner.model_id == 0 || owner.load_txn_id == 0) {
                continue;
            }
            const ggml_sycl_model_token token = { owner.model_id, owner.load_txn_id, owner.slot,
                                                  owner.slot_generation };
            const auto                  rc    = recheck_fn(backend.get(), token, cparams.flash_attn);
            if (rc != GGML_SYCL_LIFECYCLE_OK) {
                const std::string what = format(
                    "non-FA attention scratch guard re-check failed for the resolved flash-attention "
                    "state: %s",
                    sycl_recheck_lifecycle_result_name(rc));
                // A plan the transaction refused is a fit verdict on the rung; BUSY, a stale identity or any other
                // lifecycle result is not, and the trial must not lower -ub for it.
                if (rc == GGML_SYCL_LIFECYCLE_PLAN_REJECTED) {
                    throw llama_auto_ubatch_fit_refusal(what);
                }
                throw std::runtime_error(what);
            }
        }
    }
#endif
}

void llama_context::resolve_fused_ops(sched_reserve_state &          state,
                                      const llama_memory_context_i * mctx,
                                      uint32_t                       n_seqs) {
    GGML_ASSERT(state.resolution != nullptr);
    fused_resolution & resolution = *state.resolution;

    // one probe graph, split and not allocated: the fused nodes of `probe.op` it holds and where each of them landed.
    // `offload_ok`: the shape is a prompt's, at which op offload may move a CPU layer's node to a device.
    auto probe_at = [&](const llm_fused_op_probe & probe, uint32_t n_tokens_probe, uint32_t n_outputs_probe,
                        bool host_kv_is_placement, bool offload_ok) {
        auto * gf = graph_reserve(state, n_tokens_probe, n_seqs, n_outputs_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        fused_resolution_entry_data entry;
        entry.present    = true;
        entry.probe_name = probe.name;

        ggml_backend_dev_t cpu_landing_dev = nullptr;
        // the device of the landings the layer's device could not have executed (see
        // llama_fused_cpu_landing_is_placement); their count and layer are entry.n_cpu_gaps / cpu_gap_layer
        ggml_backend_dev_t cpu_gap_dev     = nullptr;
        // the capability query of each layer device, looked up once (a reg-proc lookup in DL builds), not per node
        std::map<ggml_backend_dev_t, llama_fused_capability_fn> capability_procs;

        for (const auto & node : static_cast<llm_graph_result *>(state.gf_res_reserve.get())->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t     backend_fused = ggml_backend_sched_get_tensor_backend(state.sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                // A fused op landing on the CPU backend is not evidence the op is
                // unsupported: CPU is the reference implementation for every fused op.
                // For the SYCL backend's tiered-KV placement this CPU landing is the
                // DESIGNED outcome for a host-demoted layer's attention op (owner ruling:
                // placement decides the executor -- docs/backend/sycl-memory-design.md).
                // Disabling FA globally on that mismatch is strictly worse than leaving it
                // fused: it forces EVERY layer, not just the demoted one, onto the unfused
                // KQ path, whose materialized [n_kv, n_tokens, n_head] intermediate can
                // exceed available memory at a large n_ctx (llama.cpp-7nzm: a 17.3GB SYCL0
                // compute-buffer request at n_ctx=131072 on GPT-OSS 20B traced to exactly
                // this codepath).
                if (!device_fused || ggml_backend_dev_type(device_fused) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // Op offload at a prompt's size moves the attention of a layer on the CPU to a device that has the
                    // kernel. That is no refusal, so the prompt-size probe lets it through; the decode probe keeps the
                    // rule every fused op has.
                    if (offload_ok && device_fused && device_layer &&
                        ggml_backend_dev_type(device_layer) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                        continue;
                    }
                    entry.mismatch           = true;
                    entry.mismatch_layer     = node.il;
                    entry.mismatch_layer_dev = device_layer ? ggml_backend_dev_name(device_layer) : "none";
                    entry.mismatch_probe_dev = device_fused ? ggml_backend_dev_name(device_fused) : "none";
                    break;
                }

                auto capability = capability_procs.find(device_layer);
                if (capability == capability_procs.end()) {
                    capability =
                        capability_procs.emplace(device_layer, llama_context_sycl_capability_proc(device_layer)).first;
                }

                if (llama_fused_cpu_landing_is_placement(device_layer, node.tensor, capability->second,
                                                         host_kv_is_placement)) {
                    entry.n_cpu_landings++;
                    entry.cpu_landing_layer = node.il;
                    cpu_landing_dev         = device_fused;
                } else {
                    entry.n_cpu_gaps++;
                    entry.cpu_gap_layer = node.il;
                    cpu_gap_dev         = device_layer;
                }
            }
        }

        entry.enabled         = !entry.mismatch;
        entry.cpu_landing_dev = cpu_landing_dev ? ggml_backend_dev_name(cpu_landing_dev) : "CPU";
        entry.cpu_gap_dev     = cpu_gap_dev ? ggml_backend_dev_name(cpu_gap_dev) : "none";
        return entry;
    };

    // whether the graph probed last has row lists and no plain flash attention node
    auto only_row_lists = [&]() {
        bool res = false;
        for (const auto & node : state.gf_res_reserve->get_fused_nodes()) {
            if (node.op == LLM_FUSED_OP_FLASH_ATTN) {
                return false;
            }
            res = res || node.op == LLM_FUSED_OP_FLASH_ATTN_KV_ROWS;
        }
        return res;
    };
    // the answer for the graph of the K/V rows probes, taken before the plain form is probed
    bool rows_graph_only_row_lists = false;

    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled, fused_resolution_entry id) {
        if (!enabled) {
            return fused_resolution_entry_data();
        }

        // Flash attention over K/V row lists has a plain form to fall back on, the whole unified cache with its mask,
        // so a device without the kernel switches it off (llama.cpp-gvfm). The k-pool models keep their lists,
        // whatever lands on the CPU: see llm_graph_input_kpool::sel_group in models/qwen4exp.cpp.
        const bool kv_rows  = probe.op == LLM_FUSED_OP_FLASH_ATTN_KV_ROWS;
        const bool by_shape = kv_rows && model.hparams.indexer_kpool == 0;

        const uint32_t n_tokens_probe   = probe.n_tokens_per_seq * n_seqs;
        const uint32_t n_tokens_prompt  = std::min(state.cparams.n_ctx, state.cparams.n_ubatch);
        const uint32_t n_outputs_prompt = std::min(n_tokens_prompt, state.cparams.n_outputs_max);

        fused_resolution_entry_data entry = probe_at(probe, n_tokens_probe, n_tokens_probe, by_shape, false);

        // the attention nodes the probed form leaves on the CPU, over both shapes
        uint32_t n_on_cpu = fused_resolution_on_cpu(entry);
        if (by_shape) {
            // a backend can have the op for a few query rows only, so ask for a prompt-size batch too
            const fused_resolution_entry_data prompt =
                probe_at(probe, n_tokens_prompt, n_outputs_prompt, by_shape, true);
            n_on_cpu += fused_resolution_on_cpu(prompt);
            entry = fused_resolution_combine_shapes(entry, n_tokens_probe, prompt, n_tokens_prompt);
        } else if (kv_rows) {
            entry.takes_decode = entry.enabled;
            entry.takes_prompt = entry.enabled;
        }

        if (kv_rows) {
            rows_graph_only_row_lists = only_row_lists();
        }

        if (by_shape && !entry.enabled && !entry.mismatch) {
            // Off helps only where the plain form leaves fewer attention nodes on the CPU, over both shapes. Where it does
            // not (a head size or a cache type the device has no kernel for) the lists read fewer cells there.
            const llm_fused_op_probe & plain = llm_fused_op_flash_attn_probe;

            enabled = false;  // build the plain form
            // With one token for each slot the decode shape can reach the offload limit too, and offload is no refusal
            // of the plain form at either shape.
            const fused_resolution_entry_data plain_decode =
                probe_at(plain, n_tokens_probe, n_tokens_probe, by_shape, true);
            const fused_resolution_entry_data plain_prompt =
                probe_at(plain, n_tokens_prompt, n_outputs_prompt, by_shape, true);
            fused_resolution_against_plain(entry, n_on_cpu, plain_decode, plain_prompt);
        }

        enabled              = entry.enabled;
        resolution.entry[id] = entry;
        return entry;
    };

    // A group's header is recorded when its group starts, so a throw in the group's first probe
    // still has it.
    auto start_group = [&](fused_resolution_entry id, const char * header) {
        resolution.entry[id].present = true;
        resolution.entry[id].header  = header;
    };

    if (state.cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, state.cparams.flash_attn, FUSED_RESOLUTION_ENTRY_FA);
        state.cparams.auto_fa = false;

        // llama.cpp-oyfl: state.cparams.flash_attn just went from "not yet
        // resolved" (defaulted true for AUTO, see its init above) to its
        // real, hardware-resolved value. The SYCL non-FA attention scratch
        // guard threaded through the constructor's runtime-context call saw
        // the pre-resolution value and would have skipped the check for an
        // AUTO context that just resolved to OFF. Re-check it now that the
        // real value is known -- still inside sched_reserve(), called from
        // the constructor, so a refusal here is still a clean exception,
        // not a mid-prefill abort. Narrow re-check only: n_ctx/n_ubatch
        // have not changed, only flash_attn_enabled has, so this does not
        // need the full runtime-context transaction.
        // A MEASURE publishes nothing, so there is nothing for the re-check to check.
        if (state.measure == nullptr) {
            sycl_recheck_runtime_context_flash_attn();
        }
    }

    // switched off, attention goes over the whole unified cache with a dense mask
    if (state.cparams.auto_fkvr) {
        state.cparams.fused_kv_rows = state.cparams.flash_attn;
        const fused_resolution_entry_data rows =
            resolve(llm_fused_op_flash_attn_kv_rows_probe, state.cparams.fused_kv_rows, FUSED_RESOLUTION_ENTRY_KV_ROWS);
        state.cparams.fused_kv_rows_decode = rows.takes_decode;
        state.cparams.fused_kv_rows_prompt = rows.takes_prompt;
        // Whether two slots may share the cells of a unified cache: every attention layer of the graph has the row-list
        // form. That holds for the plain form too, which stands in where the device has no row-list kernel, so it is
        // asked of the row lists' probe graph and not of the device.
        if (rows.present && state.cparams.kv_unified) {
            resolution.kv_cells_shareable = rows_graph_only_row_lists;
        }
        state.cparams.auto_fkvr = false;
    }

    if (state.cparams.auto_fhc) {
        start_group(FUSED_RESOLUTION_ENTRY_HC_HEADER, "resolving fused DeepSeek V4 HC support:");
        resolve(llm_fused_op_dsv4_hc_pre_probe, state.cparams.fused_dsv4_hc_pre, FUSED_RESOLUTION_ENTRY_HC_PRE);
        resolve(llm_fused_op_dsv4_hc_comb_probe, state.cparams.fused_dsv4_hc_comb, FUSED_RESOLUTION_ENTRY_HC_COMB);
        resolve(llm_fused_op_dsv4_hc_post_probe, state.cparams.fused_dsv4_hc_post, FUSED_RESOLUTION_ENTRY_HC_POST);
        state.cparams.auto_fhc = false;
    }

    if (state.cparams.auto_ftkm) {
        start_group(FUSED_RESOLUTION_ENTRY_TKM_HEADER, "resolving fused top-k mask support:");
        resolve(llm_fused_op_top_k_mask_probe, state.cparams.fused_top_k_mask, FUSED_RESOLUTION_ENTRY_TKM);
        state.cparams.auto_ftkm = false;
    }

    if (state.cparams.auto_fcdw) {
        resolve(llm_fused_op_conv_2d_dw_probe, state.cparams.fused_conv_2d_dw, FUSED_RESOLUTION_ENTRY_CONV_2D_DW);
        state.cparams.auto_fcdw = false;
    }
}

// llama.cpp-7gno: the trial's hoisted block, run by the constructor before the memory module exists. It makes every
// decision the planned ladder's rung set depends on (the SYCL backends and procs, the cap and its MoE ceiling, the
// tuning-cache lookup and the rung set) once, and stores what sycl_select_auto_ubatch() needs afterwards in
// `auto_ubatch_prep`; the ladder does not look any of it up again. A condition that makes the trial take its single
// reserve (no SYCL backend, a DSO without the trial's entry points, a cap under the first rung, a model with no token,
// a -ub the constructor lowered with no ladder rung between it and the cap) leaves `auto_ubatch_prep` empty and does
// the lookup nowhere. Nothing here prints: the
// `[SYCL-PLAN] tuning cache` WARN and the outcome WARN stay at their sites in sycl_select_auto_ubatch(), whose text
// this move does not touch. `tenant_rung_set` is written here, so the host hold's set exists before the memory
// module.
void llama_context::sycl_auto_ubatch_prepare(ggml_type type_k, ggml_type type_v) {
    auto_ubatch_prep.reset();
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    auto prep = std::make_unique<sycl_auto_ubatch_prep>();

    auto & sycl_backends = prep->backends;
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (llama_context_dev_is_sycl(dev)) {
            sycl_backends.push_back(
                { backend.get(), llama_context_sycl_device_index(dev, (int) sycl_backends.size()) });
        }
    }
    if (sycl_backends.empty()) {
        // The caller's own gate (llama_context_has_sycl_backend()) already
        // checked this before calling us; defensive only.
        return;
    }

#    ifdef GGML_USE_SYCL
    auto probe_fn      = &ggml_backend_sycl_probe_runtime_context_for_model;
    auto fallback_fn   = &ggml_backend_sycl_compute_buffer_host_fallbacks;
    auto hold_spill_fn = &ggml_backend_sycl_planned_hold_spill_fits;
    auto draft_room_fn = &ggml_backend_sycl_planned_draft_room_fits;
#    else
    ggml_backend_dev_t first_dev   = ggml_backend_get_device(sycl_backends.front().backend);
    auto               probe_fn    = llama_context_sycl_probe_proc(first_dev);
    auto               fallback_fn = llama_context_sycl_fallbacks_proc(first_dev);
    auto               hold_spill_fn = llama_context_sycl_hold_spill_proc(first_dev);
    auto               draft_room_fn = llama_context_sycl_draft_room_proc(first_dev);
    if (!probe_fn || !fallback_fn) {
        // A SYCL DSO too old to export the trial's own entry points --
        // ggml_backend_sycl_auto_ubatch_enabled() should already have kept
        // the caller from reaching here for the same reason; this is the
        // defensive mirror. Fall back to today's single reserve.
        return;
    }
#    endif

    const auto & ladder = llama_auto_ubatch_ladder;

    // The MoE ceiling is the picker's own constant, the same in a direct and a DL build. A dense model never
    // consults it. It is always available: a constant cannot be absent the way a backend export could, and
    // llama_auto_ubatch_cap keeps the flag in its signature (test-auto-ubatch-ladder still covers the false case).
    const uint32_t moe_cap           = model.hparams.n_expert > 0 ? llama_auto_ubatch_moe_ceiling : 0;
    const bool     moe_cap_available = true;
    // The MoE ceiling is the binding cap whenever it does not exceed the
    // batch/ctx cap, not only when it strictly narrows it -- a context whose
    // batch/ctx cap already equals moe_cap is bound by the ceiling exactly as
    // much as one where moe_cap is smaller, so "ladder exhausted" would
    // misreport why the ladder stopped.
    bool           moe_bound = false;
    // The SWA cache is built after this block, for the n_ubatch of now, and keeps its size whatever rung wins
    // (llama.cpp-k6ch).
    uint32_t       swa_ceiling       = 0;
    if (model.hparams.swa_type != LLAMA_SWA_TYPE_NONE && !cparams.swa_full) {
        const uint32_t n_swa    = model.hparams.n_swa;
        const uint32_t size_swa = llama_kv_cache_iswa_size_swa(cparams.n_ctx_seq, n_swa, cparams.n_seq_max,
                                                               cparams.kv_unified, cparams.n_ubatch);
        swa_ceiling             = llama_auto_ubatch_swa_ceiling(
            cparams.n_ctx_seq, size_swa, llama_kv_cache_iswa_n_live(n_swa, cparams.n_seq_max, cparams.kv_unified));
    }
    const uint32_t cap = llama_auto_ubatch_cap(cparams.n_batch, cparams.n_ctx, model.hparams.n_expert, moe_cap,
                                               moe_cap_available, swa_ceiling, &moe_bound);

    // llama.cpp-xojq (quality round 1 Q2a): the smallest ladder rung does
    // not fit at all -- any -c below 512, or llama-bench's own pp128/tg128
    // rows -- so the trial cannot try a single candidate. Take exactly the
    // pre-trial path (one reserve at whatever n_ubatch the constructor's
    // own clamp already resolved, or lowered under it by the constructor's
    // publish) with no outcome WARN: one would report an empty `tried` list
    // against a ladder that never got a chance to run, and the outcome WARN
    // is reserved for "the trial actually ran". A lowering is still
    // announced, by the constructor, once this returns with no prep.
    if (cap < ladder[0]) {
        return;
    }

    const auto & owner = model.get_sycl_model_token();
    // llama.cpp-xojq (quality round 1 Q7): the same zero-token guard
    // sycl_resync_runtime_context_flash_attn()/sycl_recheck_runtime_context_
    // flash_attn() apply per backend before building a token -- a model
    // that never had a SYCL token published is not "not the published
    // model" (GGML_SYCL_LIFECYCLE_STALE_IDENTITY); it simply has nothing
    // for the probe to evaluate against. Same pre-trial fallback, with no
    // outcome WARN, as the cap check above.
    if (owner.model_id == 0 || owner.load_txn_id == 0) {
        return;
    }
    // llama.cpp-7n6n (wires nphx Task 5): the persisted auto n_ubatch cache's
    // four entry points, mirroring probe_fn/fallback_fn's own
    // direct-vs-DL resolution just above.
#    ifdef GGML_USE_SYCL
    auto cache_enabled_fn = &ggml_backend_sycl_ubatch_cache_enabled;
    auto cache_path_fn    = &ggml_backend_sycl_ubatch_cache_path;
    auto cache_lookup_fn  = &ggml_backend_sycl_ubatch_cache_lookup_layout1;
    auto cache_store_fn   = &ggml_backend_sycl_ubatch_cache_store_layout1;
#    else
    auto cache_enabled_fn = llama_context_sycl_ubatch_cache_enabled_proc(first_dev);
    auto cache_path_fn    = llama_context_sycl_ubatch_cache_path_proc(first_dev);
    auto cache_lookup_fn  = llama_context_sycl_ubatch_cache_lookup_proc(first_dev);
    auto cache_store_fn   = llama_context_sycl_ubatch_cache_store_proc(first_dev);
#    endif
    const bool have_cache_accessors = cache_enabled_fn && cache_path_fn && cache_lookup_fn && cache_store_fn;

    // The ORDERED dev_index of every SYCL backend this context has. This is
    // not the whole participating set: a collapsed multi-GPU run has one
    // backend here while the planner also uses a hidden GPU, so the backend
    // extends it (see ggml_sycl_ubatch_cache_key's comment, ggml-sycl.h).
    std::vector<int> & cache_devices = prep->cache_devices;
    cache_devices.reserve(sycl_backends.size());
    for (auto & sb : sycl_backends) {
        cache_devices.push_back(sb.dev_index);
    }

    ggml_sycl_ubatch_cache_key & cache_key = prep->cache_key;
    cache_key.devices    = cache_devices.data();
    cache_key.n_devices  = static_cast<uint32_t>(cache_devices.size());
    cache_key.model_name = model.name.c_str();
    cache_key.model_size = model.size();
    cache_key.model_hash = llama_context_sycl_model_tensor_hash(model);
    cache_key.n_ctx      = cparams.n_ctx;
    cache_key.n_batch    = cparams.n_batch;
    cache_key.flash_attn = cparams.flash_attn;
    // llama.cpp-3aos: two contexts differing only in kv_unified need
    // different auto n_ubatch candidates once KV sizing depends on it
    // (kv_layer_bytes_for_kind(), unified-cache.hpp) -- must not share a
    // cache entry (CACHE_VERSION 3, ggml-sycl.h's struct comment).
    cache_key.kv_unified = cparams.kv_unified;
    // llama.cpp-uajm: swa_full changes every SWA layer's KV bytes (sized as
    // FULL when set), so a CLI run (false) and a raw-API context (true)
    // must not share one cache entry either (CACHE_VERSION 4).
    cache_key.swa_full   = cparams.swa_full;
    cache_key.n_seq_max  = cparams.n_seq_max;
    cache_key.type_k     = static_cast<int32_t>(type_k);
    cache_key.type_v     = static_cast<int32_t>(type_v);

    // llama.cpp-7n6n: the sentinel below is the ONLY
    // arm that can reach the tuning-cache WARN with an empty parenthetical
    // -- ggml_backend_sycl_ubatch_cache_path() is never called when the
    // accessors are unavailable (an old GGML_BACKEND_DL SYCL DSO), and an
    // empty buffer used to print a bare "()" there. The
    // accessor's own return is now checked too -- a call that fails (an
    // out-of-range device, or a path too long for this buffer) leaves
    // cache_path_buf at its ORIGINAL sentinel value, not a partially-written
    // one, since the accessor itself never touches the buffer on failure.
    char (&cache_path_buf)[sizeof(prep->cache_path_buf)] = prep->cache_path_buf;
    std::strncpy(cache_path_buf, "(no cache accessor in this backend build)", sizeof(cache_path_buf) - 1);
    if (have_cache_accessors && !cache_path_fn(cache_devices.front(), cache_path_buf, sizeof(cache_path_buf))) {
        std::strncpy(cache_path_buf, "(cache path unavailable)", sizeof(cache_path_buf) - 1);
        cache_path_buf[sizeof(cache_path_buf) - 1] = '\0';
    }

    // Already clamped to n_batch by the constructor's own `cparams.n_ubatch = std::min(cparams.n_batch, ...)`
    // assignment, above, or lowered under it by the constructor's publish: the floor of the rung set, and the rung the
    // context runs at when nothing climbs and the trial's descent does not go under it.
    const uint32_t fallback_ubatch = cparams.n_ubatch;

    // The constructor's publish was refused for fit at every rung from the default down to the one above this, and
    // stood at this one: nothing above it is asked again, by the cache or by the ladder.
    const bool ctor_lowered = sycl_ctor_lowered_from != 0;

    // With no ladder rung in [fallback_ubatch, cap], the trial's no-candidate exit would take a lowered context and
    // return before the trial's lowered WARN. Leaving the prep empty makes the trial reserve once, and the constructor
    // then announces the lowering itself.
    if (llama_auto_ubatch_ctor_lowered_skips_trial(ctor_lowered, ladder, llama_auto_ubatch_ladder_size, fallback_ubatch,
                                                   cap)) {
        return;
    }

    const bool cache_available = have_cache_accessors && cache_enabled_fn();

    // The one tuning-cache lookup, which a lowered context does not make. A
    // cached value below fallback_ubatch must not win either (the "never
    // silently shrink" contract applies to a cached hit exactly as much as to
    // a fresh ladder rung), so the value counts only when
    // llama_auto_ubatch_cached_valid accepts it; that same value feeds the
    // rung set, so a cache candidate is always a member of it.
    uint32_t   cached_ubatch         = 0;
    char       cached_reason_buf[64] = { 0 };
    const bool cache_found           = !ctor_lowered && cache_available &&
                             cache_lookup_fn(&cache_key, &cached_ubatch, cached_reason_buf, sizeof(cached_reason_buf));
    const bool     cache_usable = cache_found && llama_auto_ubatch_cached_valid(ladder, llama_auto_ubatch_ladder_size,
                                                                                cached_ubatch, fallback_ubatch, cap);
    const uint32_t cache_set_value = cache_usable ? cached_ubatch : 0;

    // The candidates the trial may try at or above fallback_ubatch:
    // fallback_ubatch, the ladder rungs in [fallback_ubatch, cap] and the
    // usable cached value, ascending. The rungs the descent may try under
    // fallback_ubatch are not in the set (the host hold's note below says why
    // that is harmless). The trial's ladder loop iterates the set's ladder
    // members, so it carries no bound checks of its own -- a rung outside
    // [fallback_ubatch, cap] is not in the set. A lowered context's set and
    // ladder are cut to its one rung below.
    uint32_t     rung_set[llama_auto_ubatch_rung_set_capacity];
    uint32_t     rungs[llama_auto_ubatch_rung_set_capacity];
    const size_t n_rung_set_full =
        llama_auto_ubatch_rung_set(ladder, llama_auto_ubatch_ladder_size, fallback_ubatch, cap, cache_set_value,
                                   rung_set, llama_auto_ubatch_rung_set_capacity);
    // A context the constructor lowered climbs nothing: its set is the rung its publish stood at alone,
    // fallback_ubatch, which the guard above leaves at or under the cap, so it is in the full set and its smallest
    // member.
    const size_t n_rung_set = ctor_lowered ? 1 : n_rung_set_full;
    const size_t n_rungs = llama_auto_ubatch_ladder_members(rung_set, n_rung_set, ladder, llama_auto_ubatch_ladder_size,
                                                            rungs, llama_auto_ubatch_rung_set_capacity);
    std::vector<uint32_t> rung_ladder(rungs, rungs + n_rungs);
    // The ladder is handed that rung directly, whether or not it is a ladder member: a fit loss there descends from
    // it as a loss at the default does.
    if (ctor_lowered) {
        rung_ladder.assign(1, fallback_ubatch);
    }
    // The set is the host hold's: R_h is folded over every rung of it, at the context's first planned transaction. The
    // descent's rungs under fallback_ubatch are not in it, and need not be: the publish applies R_h as a maximum
    // (llama_tenant_section_add keeps the larger of two slot sizes), so a descent rung's section keeps its own measured
    // host slot wherever that exceeds R_h.
    tenant_rung_set.assign(rung_set, rung_set + n_rung_set);

    prep->probe_fn             = probe_fn;
    prep->fallback_fn          = fallback_fn;
    prep->hold_spill_fn        = hold_spill_fn;
    prep->draft_room_fn        = draft_room_fn;
    prep->cache_enabled_fn     = cache_enabled_fn;
    prep->cache_store_fn       = cache_store_fn;
    prep->have_cache_accessors = have_cache_accessors;
    prep->cache_available      = cache_available;
    prep->cap                  = cap;
    prep->fallback_ubatch      = fallback_ubatch;
    prep->moe_bound            = moe_bound;
    prep->cached_ubatch        = cached_ubatch;
    std::memcpy(prep->cached_reason_buf, cached_reason_buf, sizeof(prep->cached_reason_buf));
    prep->cache_usable = cache_usable;
    prep->rung_ladder  = rung_ladder;
    auto_ubatch_prep   = std::move(prep);
#else
    GGML_UNUSED(type_k);
    GGML_UNUSED(type_v);
#endif
}

// llama.cpp-xojq (nphx Task 4b, comment c-wgxn): the auto micro-batch
// selection trial. See its declaration in llama-context.h and the
// constructor's own gate right above its one call site for when this runs.
//
// Tries the ladder {512, 1024, 2048, 4096} ascending, each candidate capped
// by min(n_batch, n_ctx) and, for a MoE model (model.hparams.n_expert > 0),
// additionally by the picker's MoE ceiling
// (llama_auto_ubatch_moe_ceiling, src/llama-auto-ubatch.h) until wider MoE
// widths are measured against it. A lowered context the hoisted
// block built a prep for tries that rung as its only candidate, and the
// descent below it when it loses for fit; a lowered context whose prep is
// empty reserves once at its rung, as every empty prep does. Per candidate, on every
// SYCL backend this context has: Task 2's non-publishing probe
// (ggml_backend_sycl_probe_runtime_context_for_model) must accept it without
// demoting KV (a BUSY answer is not retried: the candidate loses with
// "transaction busy"); only then is it
// published (sycl_resync_runtime_context_flash_attn(), which every SYCL
// backend's probe already accepted) and given a full sched_reserve() cycle
// -- a fresh sched+galloc every call (sched_reserve() builds it in sched_new(), whose
// sched.reset(ggml_backend_sched_new(...)) destroys the whole scheduler and
// its buffers on every call, so a losing candidate's oversized buffers are
// freed by that reset, not left behind). A candidate whose reserve lands any
// compute buffer host-pinned (ggml_backend_sycl_compute_buffer_host_
// fallbacks() > 0, read AFTER the publish that resets it) also loses. The
// last candidate that clears all three checks wins; if none do, the result is
// the first rung under the floor that fits when the floor lost for fit, and
// otherwise the floor: the pre-trial -ub (clamped to n_batch by the constructor's own
// `cparams.n_ubatch = std::min(cparams.n_batch, ...)` assignment, or lowered
// under it by the constructor's publish, both before this function is
// entered). The settle step
// re-publishes and re-reserves at the winner whenever the published
// plan/sched do not already describe it (a losing final candidate's demand
// must not be left live) -- see c-wgxn's own safety analysis for why a
// settle-down transaction cannot introduce a new KV demotion (its demand is
// never larger than one already accepted).
//
// At most FOUR GGML_LOG_WARN lines report the outcome (llama.cpp-7n6n,
// Task 5, wires the persisted auto n_ubatch cache into this trial). The
// first, `[SYCL-PLAN] tuning cache %s: n_ubatch=%u (%s)`, reports the CACHE
// lookup's own outcome (hit/miss/disabled; a lowered context the hoisted block
// built a prep for asks the cache nothing, and reads as a miss when the cache
// is enabled) before the ladder decision below it. The
// second, `[SYCL-PLAN] tuning cache store failed: %s`, is emitted
// only when the cache store below actually runs and returns false --
// not on every start. The third, `[SYCL-PLAN] auto n_ubatch lowered from %u to
// %u: ...` (llama.cpp-kpjw), is emitted only when the result ended up under the
// rung that was asked for: the constructor's publish lowered -ub, or the
// default lost for fit and the downward continuation found a smaller rung that
// fits. The settle never lowers: a refused settle fails the context by name.
// A lowered context whose prep is empty (this function then reserves once at
// its rung, unannounced) is announced by the constructor instead. The fourth
// (the pre-existing one) is
// `[SYCL-PLAN] auto n_ubatch=...`, with one of these eleven stop reasons:
// "ladder exhausted" (no candidate lost -- either the cap stopped the ladder or
// all four rungs were accepted), "MoE GPU routing ceiling" (the MoE cap bound,
// whether it narrowed a larger batch/ctx cap or merely matched it),
// "transaction refused", "transaction busy" (BUSY: the probe is not retried),
// "not the published model" (GGML_SYCL_LIFECYCLE_STALE_IDENTITY -- a second
// model published after this one loaded), "KV would be demoted", "compute
// buffer fell back to host", "hold spill left no headroom" (the rung's own
// compute buffers were kept out of the RUNTIME zone by the planned dense
// scratch's hold, spilled, and left a card under the driver headroom; checked
// after sched_reserve() returns, because only then do the buffers exist),
// "the draft model's room" (a rung above the default whose compute buffers,
// spilled into the KV zone, took the room kept for a draft model),
// "compute buffers did not fit" (the in-loop
// candidate's own sched_reserve() threw -- e.g. its host-pinned retry inside
// graph_reserve() also failed -- caught like the candidate publish;
// non-terminal, so a later start can still resume the ladder above the cached
// rung), or "cached" (a persisted value passed the same per-candidate
// validation a ladder rung uses, so the ladder never ran). A context whose -ub
// the constructor's publish lowered reached neither ceiling: it reports that
// publish's refusal instead of the first two, until a rung of its own loses.
// Candidate refusals inside the probe itself log at GGML_LOG_INFO, not ERROR
// (Task 2), so a multi-candidate trial does not print one scary refusal per
// losing candidate.
void llama_context::sycl_select_auto_ubatch() {
    sycl_hold_spill_validated_ub = 0;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    // llama.cpp-7gno: the decisions below the SYCL backend enumeration (the procs, the cap, the cache lookup and the
    // rung set) were made by the constructor's hoisted block (sycl_auto_ubatch_prepare); an empty prep is the
    // single-reserve exit every one of them used to take here, and the one a lowered context with no ladder rung up
    // to the cap takes (the constructor has announced that lowering already).
    if (!auto_ubatch_prep) {
        sched_reserve();
        return;
    }
    const sycl_auto_ubatch_prep & prep = *auto_ubatch_prep;

    const auto & sycl_backends = prep.backends;
    auto         probe_fn      = prep.probe_fn;
    auto         fallback_fn   = prep.fallback_fn;
    auto         hold_spill_fn = prep.hold_spill_fn;
    auto         draft_room_fn = prep.draft_room_fn;

    const auto &   ladder    = llama_auto_ubatch_ladder;
    const uint32_t cap       = prep.cap;
    const bool     moe_bound = prep.moe_bound;
    const char *   stop      = moe_bound ? "MoE GPU routing ceiling" : "ladder exhausted";

    // The zero-token guard (a model that never had a SYCL token published has nothing for the probe to evaluate
    // against) is the hoisted block's: a model without one never reaches here with a prep.
    const auto & owner = model.get_sycl_model_token();
    const ggml_sycl_model_token token = { owner.model_id, owner.load_txn_id, owner.slot, owner.slot_generation };

    // The floor the hoisted block built the rung set over, read back: one source for it, not a second read of
    // cparams.n_ubatch after the residency fixpoint's measures have run. "The default" below is this value: the
    // pre-trial -ub, or for a context the constructor lowered, the rung its walk stood at. "The rung that was asked
    // for" is the -ub before any lowering.
    const uint32_t fallback_ubatch         = prep.fallback_ubatch;
    uint32_t       last_good               = 0;
    uint32_t       hold_spill_validated_ub = 0;  // the rung try_candidate last passed the realized hold-spill check for
    uint32_t       lowered_from            = 0;  // the -ub the result was lowered from (0: it was not lowered)
    bool           fallback_tried          = false;  // the default itself was a rung the ladder asked about
    bool           descent_ran             = false;  // the downward continuation ran (and may have found nothing)
    bool           rung_fit_refused        = false;  // the rung try_candidate last lost was a real fit refusal
    uint32_t       lowest_refused          = 0;      // the smallest rung this start asked and lost (0: none yet)
    const char *   last_stop            = nullptr;   // the stop reason of the last rung asked (named errors report it)
    uint32_t       cache_refused_ub     = 0;         // a cached rung that failed its revalidation by a fit refusal
    const char *   cache_refused_reason = nullptr;
    std::string    lowered_cause;                    // why the result is under the rung that was asked for
    bool           sched_matches_last_good = false;
    bool           published_any           = false;
    bool           publish_dirty           = false;  // a candidate publish threw, possibly after landing somewhere
    std::string    tried;

    // A -ub the constructor's publish lowered (the hoisted block made it this trial's only rung) is a lowered result
    // from the start: announced from the -ub it was lowered from, and stored, by the rules of one the walk below
    // lowers.
    lowered_from  = sycl_ctor_lowered_from;
    lowered_cause = sycl_ctor_lowered_cause;
    // Nor did it reach a ceiling of this ladder: until a rung of its own loses, the outcome (and a named error's last
    // stop) names the refusal that lowered it.
    if (sycl_ctor_lowered_from != 0) {
        stop = sycl_ctor_lowered_cause.c_str();
    }

    // A rung that lost: the reason is the last one a named error reports, and the rung lowers the bound the -ub a
    // refusal names is capped under (the advice never names a rung this start already lost).
    auto note_loss = [&](uint32_t c, const char * reason) {
        last_stop      = reason;
        lowest_refused = lowest_refused == 0 ? c : std::min(lowest_refused, c);
    };

    // llama.cpp-kpjw: release the previous rung's compute buffers. They are still alive after a rung (sched_reserve()
    // only replaces them when the next one reserves), and the ones a rung placed in the arena's KV zone sit in exactly
    // the room a runtime-context transaction measures its KV headroom against (ggml_sycl_kv_capacity_live reads the
    // zone's free bytes), while the ones it placed outside the arena are raw bytes the ledger holds against the card.
    // A rung that already lost, or a smaller winner, would depress the next transaction's capacity and refuse it for
    // room it is about to be given back. So BOTH transactions run after this: every rung's (try_candidate) and the
    // settle's republish of the winner, whose F3 must judge the card the realized check judged (the winner's own
    // buffers, not a loser's) or the two verdicts differ on one rung. The sched is re-reserved afterwards whenever
    // this rung does not end up the winner (sched_matches_last_good is false from here until a reserve succeeds), which
    // costs one extra reserve when a rung loses at its probe and nothing otherwise: a rung that reserves replaces the
    // sched anyway, and the settle re-reserves unconditionally.
    auto release_rung_buffers = [&]() {
        synchronize();
        for (auto & res : gf_res_prev) {
            res.reset();
        }
        gf_res_reserve.reset();
        gf_res_prev_active = nullptr;
        sched.reset();
        sched_need_reserve      = true;
        sched_matches_last_good = false;
        hold_spill_validated_ub = 0;
    };

    // llama.cpp-7n6n: ONE per-candidate validator,
    // shared by the cache-hit revalidation below and the ladder loop -- the
    // two call sites used to carry independently-maintained copies of this
    // exact sequence (probe, a BUSY losing the candidate -> publish in a try/catch ->
    // sched_reserve -> host-fallback check), which is also where a bug used
    // to live: the cache copy wrote a losing reason into the SAME `stop`
    // variable the ladder's own vocabulary owns, so a cache miss could leave
    // a stale reason in `stop` for a ladder that went on to finish cleanly.
    // Returning the reason instead of assigning it anywhere fixes both: the
    // ladder call site is the only one that ever writes it into `stop`; the
    // cache call site puts it in its own separate WARN parenthetical
    // (below). Returns nullptr on a full pass (accepted, published,
    // reserved, and no host-pinned fallback); otherwise the stop-reason
    // string that lost. Mutates `cparams.n_ubatch`, `published_any`, and
    // `sched_matches_last_good` exactly as the two pre-refactor copies each
    // did inline, and additionally sets `publish_dirty` when the publish
    // throws -- callers must not assume `cparams.n_ubatch` is unchanged
    // after a losing call, since the probe stage can already have set it
    // via the publish before the host-fallback stage fails.
    auto try_candidate = [&](uint32_t c) -> const char * {
        rung_fit_refused = false;
        release_rung_buffers();

        for (auto & sb : sycl_backends) {
            ggml_sycl_runtime_context_probe probe{};
            // llama.cpp-3aos: cparams.kv_unified -- the probe
            // must be given the SAME kv_unified the candidate would
            // actually publish with, or its accept/reject answer is for the
            // wrong KV shape (ggml-sycl.h, this probe's declaration).
            // llama.cpp-uajm: and the same swa_full, for the same reason.
            const auto rc = probe_fn(sb.backend, token, cparams.n_ctx, c, cparams.n_seq_max, cparams.kv_unified,
                                     cparams.swa_full, cparams.flash_attn, &probe);

            // BUSY is the module-admission refusal, not lock contention, so the probe is not retried: the
            // candidate simply loses. A plan the transaction refused, reported as PLAN_REJECTED or as OK with
            // accepted == false, is the probe's verdict that the rung does not fit; any other lifecycle result is
            // no such verdict.
            switch (llama_auto_ubatch_probe_classify(rc == GGML_SYCL_LIFECYCLE_OK, rc == GGML_SYCL_LIFECYCLE_BUSY,
                                                     rc == GGML_SYCL_LIFECYCLE_STALE_IDENTITY,
                                                     rc == GGML_SYCL_LIFECYCLE_PLAN_REJECTED, probe.accepted)) {
                case llama_auto_ubatch_probe_outcome::LLAMA_AUTO_UBATCH_PROBE_BUSY:
                    return "transaction busy";
                case llama_auto_ubatch_probe_outcome::LLAMA_AUTO_UBATCH_PROBE_STALE:
                    return "not the published model";
                case llama_auto_ubatch_probe_outcome::LLAMA_AUTO_UBATCH_PROBE_LIFECYCLE:
                    return "transaction refused";
                case llama_auto_ubatch_probe_outcome::LLAMA_AUTO_UBATCH_PROBE_FIT:
                    rung_fit_refused = true;
                    return "transaction refused";
                case llama_auto_ubatch_probe_outcome::LLAMA_AUTO_UBATCH_PROBE_ACCEPTED:
                    break;
            }
            if (probe.would_demote_kv) {
                return "KV would be demoted";
            }
        }

        cparams.n_ubatch = c;
        // llama.cpp-xojq (nphx Task 4b, Task 2 final review addendum): an
        // accepted probe does NOT guarantee this publish succeeds -- the
        // probe's own exit branch returns before the publication-ID check,
        // MMID workspace materialization, and the CAS
        // (ggml_sycl_run_runtime_context_transaction), all of which still
        // run for a real publish and can still refuse (a race against
        // another live update). sycl_resync_runtime_context_flash_attn()
        // throws on that refusal; for a CANDIDATE publish (unlike the
        // settle publish below) that must be treated as an ordinary
        // "transaction refused" stop, not an escaped exception. This
        // publish also runs strictly BEFORE the sched_reserve() call right
        // below, so the narrow flash-attn re-check
        // (sycl_recheck_runtime_context_flash_attn(), invoked from
        // resolve_fused_ops() inside sched_reserve()) evaluates this
        // candidate's own just-published plan, not a stale one. On a
        // caught refusal below: sycl_resync_runtime_context_flash_attn()
        // walks every SYCL backend this context has in order and can
        // throw partway through (e.g. device 0 published this losing
        // candidate before device 1 refused), so the published plan can
        // no longer be trusted to describe last_good on ANY device --
        // marking sched_matches_last_good false forces the settle step
        // below to re-reserve last_good, and setting publish_dirty forces
        // it to re-publish last_good on every device: any publish attempt
        // that may have partially landed forces that republish, whatever
        // candidate was tried last. Nothing new is logged here at WARN or
        // above -- the transaction's own publish path already logged its
        // ERROR for the refusal.
        try {
            sycl_resync_runtime_context_flash_attn();
        } catch (const std::exception &) {
            sched_matches_last_good = false;
            publish_dirty           = true;
            return "transaction refused";
        }
        // llama.cpp-xojq (quality round 1 Q2b): this publish just took
        // effect on every SYCL backend (the try above did not throw), so
        // device state may now differ from fallback_ubatch even if this
        // candidate goes on to lose the host-fallback check below -- the
        // settle step's own publish gate reads this flag to know whether
        // it must correct that state back.
        published_any      = true;
        sched_need_reserve = true;
        // The candidate's SCRATCH growth is charged to it from here (§M75): OPEN before its reserve, RETURN on each
        // loss below, KEEP beside its commit on a win. While the candidate runs, sched_reserve leaves the commit and
        // the KEEP to it, since only after the host-fallback and hold-spill checks is the candidate known to win.
        ggml_backend_t sycl_dev0 =
            model.devices.empty() ? nullptr : llama_context_sycl_backend_of(backends, model.devices[0].dev);
        sycl_ubatch_trial_active = true;
        const llama_context_flag_reset trial_active_reset(sycl_ubatch_trial_active);
        sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_OPEN, c);
        // Guarded like the candidate publish right above it: sched_reserve()
        // throws "failed to allocate compute pp/tg buffers" when
        // graph_reserve() fails even after its own host-pinned-retry fallback
        // (ggml-sycl.cpp's ggml_backend_sycl_buffer_type_alloc_buffer path),
        // and can also throw from inside resolve_fused_ops()'s call to
        // sycl_recheck_runtime_context_flash_attn(). A candidate the probe
        // accepted but whose reserve throws must lose like any other candidate,
        // not abort context creation outright -- the pre-trial fallback_ubatch
        // path would otherwise have succeeded. The settle step below still
        // recovers to last_good; the settle's OWN reserve stays unguarded,
        // matching today's behaviour for a context that does not fit at all.
        //
        // sched_reserve()'s own pipeline-parallel fallback (its "retrying
        // without pipeline parallelism" branch below) sets
        // cparams.pipeline_parallel = false PERMANENTLY the moment a reserve
        // needs it, win or lose. Save it here, immediately before the call that
        // can flip it, and restore it on every path where THIS candidate goes
        // on to lose -- so a losing candidate's fallback never leaves pipeline
        // parallelism disabled for last_good, which may never have needed it.
        const bool pipeline_parallel_before_reserve = cparams.pipeline_parallel;
        try {
            sched_reserve();
        } catch (const std::exception & e) {
            // One stop reason covers every throw from this reserve
            // (graph_reserve failure, a flash-attn/non-FA scratch recheck
            // refusal, memory-module init), and the outcome WARN carries
            // only that reason, so name the actual cause here -- at INFO
            // because the loss is recoverable. Swallowing a recheck refusal
            // is safe only because published_any is already true, which
            // forces the settle's full publish.
            LLAMA_LOG_INFO("[SYCL-PLAN] auto n_ubatch candidate %u: compute buffer reserve failed: %s\n", c, e.what());
            sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_RETURN, c);
            cparams.pipeline_parallel = pipeline_parallel_before_reserve;
            sched_matches_last_good   = false;
            // Only a fit verdict (the compute buffers, or the plan the recheck refused) starts or continues the
            // descent; a lifecycle failure or a memory module that would not initialize is no verdict on the rung.
            rung_fit_refused          = dynamic_cast<const llama_auto_ubatch_fit_refusal *>(&e) != nullptr;
            return "compute buffers did not fit";
        }
        sched_matches_last_good = true;

        for (auto & sb : sycl_backends) {
            if (fallback_fn(sb.dev_index) > 0) {
                sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_RETURN, c);
                cparams.pipeline_parallel = pipeline_parallel_before_reserve;
                sched_matches_last_good   = false;
                return "compute buffer fell back to host";
            }
        }
        // llama.cpp-kpjw: every buffer of this rung exists now, so the compute buffers the planned dense scratch's
        // hold kept out of the RUNTIME zone are known exactly. A rung whose spill pushed a card under the driver
        // headroom the arena expects outside itself would exhaust it at its first graph (B50, Qwen PPL at
        // auto-ub1024): it loses here, for every rung, every flash-attention mode and the cached rung, and the
        // ladder lands lower. The recheck inside sched_reserve() cannot do this: it runs after a 1-token probe
        // reserve, before the worst-case reserves, and only for the first rung under auto_fa.
        for (auto & sb : sycl_backends) {
            uint32_t rung_largest_ub = 0;
            if (hold_spill_fn && !hold_spill_fn(sb.backend, c, &rung_largest_ub)) {
                LLAMA_LOG_INFO(
                    "[SYCL-PLAN] auto n_ubatch candidate %u: hold spill left no headroom (the largest -ub that fits is "
                    "about %u)\n",
                    c, rung_largest_ub);
                sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_RETURN, c);
                cparams.pipeline_parallel = pipeline_parallel_before_reserve;
                sched_matches_last_good   = false;
                rung_fit_refused          = true;
                return "hold spill left no headroom";
            }
        }
        // llama.cpp-wr5u: a compute buffer the RUNTIME zone cannot hold spills into the KV zone, where the room kept for
        // a draft model is. A rung above the default loses when that room is gone, so the ladder lands lower; the
        // default rung is never asked, so this costs no context. No fit refusal: the rung would fit without a draft.
        if (draft_room_fn && c > fallback_ubatch) {
            for (auto & sb : sycl_backends) {
                if (!draft_room_fn(sb.backend)) {
                    sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_RETURN, c);
                    cparams.pipeline_parallel = pipeline_parallel_before_reserve;
                    sched_matches_last_good   = false;
                    return "the draft model's room";
                }
            }
        }
        // The candidate won: its plans are committed, the host compute size it allocated is re-notified, and its
        // SCRATCH growth is kept, in that order (§4.4 "The same fact for the notify's measure", §M75).
        for (auto & sb : sycl_backends) {
            if (sycl_host_hooks.commit_host_holders) {
                sycl_host_hooks.commit_host_holders(sb.backend);
            }
        }
        if (!measure_only && sycl_dev0 && sycl_host_hooks.notify_host_buffer_sizes && !model.no_alloc()) {
            sycl_host_compute_bytes =
                llama_context_sycl_host_compute_allocated(model, sched.get(), backend_ptrs, backend_buft);
            llama_context_sycl_notify_checked(
                sycl_host_hooks.notify_host_buffer_sizes(sycl_dev0, sycl_host_compute_bytes, sycl_host_output_bytes),
                sycl_host_compute_bytes, sycl_host_output_bytes);
        }
        sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_KEEP, c);
        // The check ran for every backend only when the hook exists (a backend-DL SYCL library that predates it
        // leaves nothing validated, and the constructor's check, which has no hook either, skips it the same way).
        hold_spill_validated_ub = hold_spill_fn ? c : 0;
        return nullptr;
    };

    // llama.cpp-7n6n (wires nphx Task 5): the persisted auto n_ubatch cache's entry points and key, resolved and
    // built by the hoisted block together with the lookup.
    auto cache_enabled_fn = prep.cache_enabled_fn;
    auto cache_store_fn   = prep.cache_store_fn;

    const bool                         have_cache_accessors = prep.have_cache_accessors;
    const ggml_sycl_ubatch_cache_key & cache_key            = prep.cache_key;
    const char *                       cache_path_buf       = prep.cache_path_buf;

    // Try the cache BEFORE running the ladder. A hit is revalidated through
    // try_candidate() -- the EXACT same per-candidate steps the ladder below
    // uses -- so this is not a shortcut around that validation, only around
    // re-discovering the value from scratch. `stop` is untouched by every
    // arm below: a failed revalidation's reason is reported only in this
    // cache block's own WARN, never left behind for the ladder's outcome
    // line to inherit.
    //
    // llama.cpp-7n6n: a hit's STORED REASON decides
    // what happens next, not just whether it validates. "ladder exhausted"
    // and "MoE GPU routing ceiling" are TERMINAL -- nothing above the
    // cached value was ever going to fit anyway (the ladder ran to the cap,
    // or the MoE ceiling was already the binding constraint), so a hit on
    // either still skips the ladder entirely, exactly as before this
    // finding. Any OTHER stored reason means the ladder previously stopped
    // SHORT of the cap for a reason that may no longer hold (a transient
    // probe/publish/host-fallback loss) -- accepting the cached rung and
    // then RESUMING the ladder from the next rung above it (the
    // `c <= cache_resume_above` skip in the loop below) gives a value that
    // pinned itself low on a bad day a chance to climb back up on a later
    // one, which is what this header's own "at worst one extra
    // revalidation, never a wrong choice" contract (docs/backend/
    // sycl-env-vars.md) actually promises -- a hit alone did not deliver
    // that promise before this fix.
    bool         ladder_needed       = true;
    const bool   cache_available     = prep.cache_available;
    const char * cache_state         = "disabled";
    uint32_t     cache_report_ubatch = 0;
    std::string  cache_paren         = cache_path_buf;
    uint32_t     cache_resume_above  = 0;  // ladder rungs at or below this are skipped (0 = skip none)
    bool         cache_resumed       = false;
    uint32_t     cache_resume_ubatch = 0;  // the validated value the resume started from
    std::string  cache_resume_reason;      // its stored reason, for the "unchanged outcome" compare at the store gate

    // The one tuning-cache lookup was made by the hoisted block (a lowered context made none: its answer is no usable
    // value); its answer and the rungs the ladder loop tries (the ladder members of the rung set, ascending, or a
    // lowered context's one rung) are read here.
    const uint32_t                cached_ubatch    = prep.cached_ubatch;
    const char *                  cached_reason_buf = prep.cached_reason_buf;
    const bool                    cache_usable     = prep.cache_usable;
    const std::vector<uint32_t> & rung_ladder      = prep.rung_ladder;

    if (cache_available) {
        if (!cache_usable) {
            cache_state = "miss";
        } else {
            // The cached candidate was actually validated here (whether it
            // passed or lost) -- name it in `tried` so the final outcome
            // WARN's "(tried %s; %s)" is never empty for a hit, and so a
            // lost cache candidate that falls through to the ladder is
            // still visible in the trail even though it is not itself a
            // ladder rung.
            tried += (tried.empty() ? "" : ",") + std::to_string(cached_ubatch);

            const char * cache_reason = try_candidate(cached_ubatch);
            if (cache_reason == nullptr) {
                last_good           = cached_ubatch;
                cache_report_ubatch = cached_ubatch;
                cache_state         = "hit";
                const bool terminal = std::strcmp(cached_reason_buf, "ladder exhausted") == 0 ||
                                      std::strcmp(cached_reason_buf, "MoE GPU routing ceiling") == 0;
                if (terminal) {
                    stop          = "cached";
                    ladder_needed = false;
                    cache_paren   = "cached, terminal";
                } else {
                    cache_paren         = "cached, resuming ladder above " + std::to_string(cached_ubatch);
                    cache_resume_above  = cached_ubatch;
                    cache_resumed       = true;
                    cache_resume_ubatch = cached_ubatch;
                    cache_resume_reason = cached_reason_buf;
                    // `stop` stays at its pre-cache value ("ladder
                    // exhausted" or "MoE GPU routing ceiling", set before
                    // this block ran; a lowered context, whose seed sets
                    // another, has no usable cached value and never gets
                    // here) -- if the resumed ladder finds
                    // nothing better above the cached rung, that value is
                    // exactly the correct reason to report, matching a
                    // normal from-scratch run that reached the same result.
                }
            } else {
                cache_state = "miss";
                cache_paren = "cached " + std::to_string(cached_ubatch) + " refused: " + cache_reason;
                note_loss(cached_ubatch, cache_reason);
                // A fit refusal is a loss this start now knows: the ladder stops AT that rung instead of paying for
                // it again. (A lifecycle anomaly or a race is no verdict on the rung, and the ladder asks it afresh.)
                if (rung_fit_refused) {
                    cache_refused_ub     = cached_ubatch;
                    cache_refused_reason = cache_reason;
                    // The default was asked (as the cached rung), and lost.
                    fallback_tried       = fallback_tried || cached_ubatch == fallback_ubatch;
                }
            }
        }
    }

    // One format string, one call site -- hit/miss/disabled is an argument,
    // not three separately-literal WARN calls that could drift out of sync
    // with each other or with the format string above them.
    LLAMA_LOG_WARN("[SYCL-PLAN] tuning cache %s: n_ubatch=%u (%s)\n", cache_state, cache_report_ubatch,
                   cache_paren.c_str());

    // The general form of the cap < ladder[0] early exit above. The loop below
    // skips every rung under fallback_ubatch and stops at the first rung over
    // cap, so with no rung in [fallback_ubatch, cap] it tries nothing, and the
    // [SYCL-PLAN] auto n_ubatch= WARN would report an empty `tried` list and a
    // stop reason for a ladder that never ran, then persist that reason as a
    // terminal cache entry. Two ordinary shapes reach this with fallback_ubatch
    // well under the largest rung: n_batch=1000 with n_ubatch=600 (512 is under
    // the floor, 1024 over the cap), and a MoE model whose routing ceiling
    // narrows cap below an explicit n_ubatch (nothing clamps fallback_ubatch to
    // that ceiling). Placed AFTER the cache lookup so a persisted value at or
    // above the floor can still be revalidated and reported; gated on
    // tried.empty() so a cache attempt this trial (a hit, or a lost cache
    // candidate) still gets its normal outcome WARN and store logic. Skips only
    // the [SYCL-PLAN] auto n_ubatch= WARN and the cache store: the tuning cache
    // WARN above has already printed its miss/disabled line, unlike the earlier
    // pre-trial exits, which all return before the cache lookup. A context the
    // constructor lowered never reaches it: this exit returns before the
    // lowered WARN, so the hoisted block left such a context no prep
    // (llama_auto_ubatch_ctor_lowered_skips_trial) and the constructor
    // announced the lowering.
    if (tried.empty() &&
        !llama_auto_ubatch_ladder_has_candidate(ladder, llama_auto_ubatch_ladder_size, fallback_ubatch, cap)) {
        sched_reserve();
        return;
    }

    // Never let the ladder pick something SMALLER than the caller's own
    // explicit n_ubatch (fallback_ubatch, or the rung the constructor's walk
    // lowered it to) -- a raw-API caller can set
    // llama_context_params.n_ubatch above the ladder's first rung together
    // with n_ubatch_auto=true, and the "never silently shrink" gotcha
    // (docs/plans/2026-09-10-auto-ubatch.md) applies to that value too, not
    // only to a rung the trial itself already accepted. rung_ladder holds no
    // rung under fallback_ubatch or over cap, so a rung the ladder never tries
    // can never become last_good; if nothing wins, last_good falls through to
    // fallback_ubatch itself below (unless the descent finds a smaller rung),
    // the -ub the constructor's own publish stood at.
    for (uint32_t c : rung_ladder) {
        if (!ladder_needed) {
            break;
        }
        // llama.cpp-7n6n: a non-terminal cache hit
        // already validated `cache_resume_above` (0 when there was no such
        // hit) -- do not re-try rungs at or below it.
        if (c <= cache_resume_above) {
            continue;
        }
        // The cached rung that failed its revalidation by a fit refusal: the ascending ladder ends at the first loss,
        // and this one is already known.
        if (cache_refused_ub != 0 && c >= cache_refused_ub) {
            stop      = cache_refused_reason;
            last_stop = cache_refused_reason;
            break;
        }
        if (c == fallback_ubatch) {
            fallback_tried = true;
        }
        tried += (tried.empty() ? "" : ",") + std::to_string(c);

        const char * reason = try_candidate(c);
        if (reason != nullptr) {
            stop = reason;
            note_loss(c, reason);
            break;
        }
        last_good = c;
    }

    // A pure race is no shape limit; everything else that ends the ladder is one (this is read again below).
    const bool stop_is_pure_race =
        std::strcmp(stop, "transaction busy") == 0 || std::strcmp(stop, "not the published model") == 0;

    // llama.cpp-kpjw: the default rung itself lost, so nothing at or above it won. When that loss was a real fit
    // refusal (the probe's own verdict, compute buffers that did not fit, the hold spill) the trial must not turn a
    // loadable model into an init failure: a smaller -ub is not a smaller context (n_ctx and the KV placement are
    // unchanged). It continues DOWNWARD (256, 128, 64 from a default of 512) and settles on the first rung that fits,
    // announced loud. A loss that is no fit refusal (a lifecycle failure, a publish that threw or raced, a KV that
    // would be demoted, a host fallback) never lowers -ub, here or at any rung of the walk: the walk ends at the first
    // such loss. Only when the default was itself tried (an unlowered default that is not a rung was never asked, so
    // lowering past it would skip the one value that was always safe to reserve; a lowered context's default is its
    // only candidate, asked whether or not it is a rung). A pinned -ub never reaches this function.
    if (last_good == 0 && ladder_needed && fallback_tried && rung_fit_refused) {
        descent_ran                    = true;
        // A rung below the default is about to be published, so the ring is sized for it whatever happens: the settle
        // republishes the rung it keeps.
        publish_dirty                  = true;
        bool           descent_aborted = false;
        const uint32_t ended           = llama_auto_ubatch_descend(fallback_ubatch, cap, [&](uint32_t c) {
            tried.append(tried.empty() ? "" : ",").append(std::to_string(c));
            const char * rung_reason = try_candidate(c);
            if (rung_reason == nullptr) {
                return true;
            }
            note_loss(c, rung_reason);
            descent_aborted = !rung_fit_refused;
            return descent_aborted;
        });
        if (ended != 0 && !descent_aborted) {
            last_good = ended;
            // A rung the constructor already lowered keeps the origin it was lowered from, and the cause grows.
            if (lowered_from == 0) {
                lowered_from  = fallback_ubatch;
                lowered_cause = format("the default did not fit (%s)", stop);
            } else {
                lowered_cause += format("; %u did not fit either (%s)", fallback_ubatch, stop);
            }
        }
    }

    if (last_good == 0) {
        last_good               = fallback_ubatch;
        sched_matches_last_good = false;
    }

    // Settle: the RESERVE must always run here when this trial has not
    // already reserved a sched matching last_good -- a context that skips
    // this entirely (e.g. the very first candidate's probe refused) would
    // otherwise end up with NO compute buffers at all, since this function
    // replaces the constructor's own unconditional sched_reserve() call.
    // The PUBLISH inside it is narrower, and follows one invariant: any
    // candidate publish attempt that may have landed on any device -- one that
    // took effect (published_any) or one that threw partway through the
    // backends (publish_dirty) -- forces a republish of last_good on every
    // device, whatever candidate was tried last. It is skipped only when no
    // such attempt happened -- the plan the constructor's own earlier publish
    // already put in place is then still correct, and republishing the same
    // value would be a redundant runtime-context transaction with no state
    // change. The flags already cover a changed cparams.n_ubatch:
    // try_candidate() writes it only immediately before a publish attempt,
    // which always sets one of them. The helper's own n_ubatch !=
    // fallback_ubatch term is a defensive backstop for a future writer that
    // skips the publish, not a case this call site can reach today.
    //
    // The first rung tried is the smallest rung >= fallback_ubatch (the loop
    // skips rungs under the floor), so it equals fallback_ubatch only when
    // fallback_ubatch is itself a rung, or when the constructor lowered -ub:
    // the lowered rung is then the only one tried, rung or not, and counts
    // here as one that is. In that case a first-rung loss on the
    // host-fallback check leaves last_good == fallback_ubatch == the rung that
    // just lost (the "last_good == 0" branch above), so this gate still fires
    // (sched_matches_last_good is false) and re-publishes/re-reserves the
    // identical value -- one wasted transaction+reserve cycle, not a wrong one.
    // When an unlowered fallback_ubatch sits between rungs, that losing rung
    // was published above it, so the same cycle is needed to put
    // fallback_ubatch back. This
    // is deliberately NOT narrowed to also skip whenever cparams.n_ubatch ==
    // last_good: sched_matches_last_good is also set false by a partial
    // multi-device publish failure (a losing candidate's publish can throw
    // after already succeeding on an earlier device -- see try_candidate()'s
    // own comment on that), and in that case cparams.n_ubatch can
    // coincidentally equal last_good while the sched genuinely does NOT
    // describe it consistently across every backend. The value alone cannot
    // distinguish those two cases without also carrying which reason set the
    // flag false, so this gate stays conservative and only skips when
    // sched_matches_last_good is actually true -- the settle-skipped condition
    // must still imply the ring and plan describe the winner.
    //
    // The ring's state after a probe whose rollback failed is ARITHMETIC, not
    // something this gate has to know about structurally. The ascending phase
    // tries only candidates >= fallback_ubatch (the cache lookup rejects a
    // smaller value and the loop skips rungs below it; a lowered context asks
    // the cache nothing and tries fallback_ubatch alone), so a rollback failure
    // there leaves the ring sized for a value >= fallback_ubatch. The downward
    // continuation is the one place a rung BELOW fallback_ubatch is published,
    // and it sets publish_dirty before its first rung, so whatever it leaves
    // (a rung that won, or every rung lost and the ring sized for the smallest
    // one it published) is republished at last_good: the rung it kept, or
    // fallback_ubatch when none did. need_publish is true whenever any candidate
    // publish took effect (published_any) or threw (publish_dirty -- it may
    // have landed on some devices before one refused), and then the settle
    // republishes and re-plans last_good on every device. Otherwise every
    // candidate lost at its probe, before cparams.n_ubatch was ever written, so
    // no candidate won, last_good is fallback_ubatch, cparams.n_ubatch still
    // equals it, and no device plan changed. Without a republish the settle only
    // re-reserves fallback_ubatch: the ring is exact when the failed candidate
    // was fallback_ubatch and oversized, never undersized, otherwise. The
    // settle's own publish gate never inspects the ring directly -- it does not
    // need to.
    // The sched the constructor is left with is the validated one only when the settle below does not re-reserve.
    sycl_hold_spill_validated_ub =
        (sched_matches_last_good && cparams.n_ubatch == last_good) ? hold_spill_validated_ub : 0;
    if (!sched_matches_last_good || cparams.n_ubatch != last_good) {
        const bool need_publish =
            llama_auto_ubatch_settle_needs_publish(published_any, publish_dirty, cparams.n_ubatch, fallback_ubatch);
        cparams.n_ubatch = last_good;
        // The previous rung's compute buffers are released BEFORE the settle's publish, exactly as before every rung's
        // transaction (release_rung_buffers): a loser's buffers still alive here are raw bytes the ledger holds
        // against the card and KV-zone room the transaction measures against, so the settle's F3 would judge a card
        // the realized check, which accepted this rung with them credited back, did not.
        release_rung_buffers();
        // The settle's publish is a fit check of its own (the transaction-time spill bound, against a card the winner's
        // reserve has since been released from). A refusal of it is a refusal of this rung, and the context fails by
        // name; there is no second walk down the ladder from here. The ONE hold-spill fit function (the entry the
        // realized check asks) decides what the refusal is: when it accepts the rung, the settle was refused for some
        // other reason (a race, a model that went away) and the refusal leaves as it came; when it refuses, the error
        // names the -ub that function accepts, capped under every rung this start already lost, and the stop reason of
        // the last rung that was asked.
        std::exception_ptr settle_error;
        std::string        settle_refusal;
        if (need_publish) {
            try {
                sycl_resync_runtime_context_flash_attn();
            } catch (const std::exception & e) {
                settle_error   = std::current_exception();
                settle_refusal = e.what();
            }
        }
        if (settle_error) {
            uint32_t largest_ub = 0;
            if (llama_context_sycl_hold_spill_fits(backends, last_good, &largest_ub)) {
                std::rethrow_exception(settle_error);
            }
            const uint32_t advice = llama_auto_ubatch_advice(largest_ub, lowest_refused);
            throw std::runtime_error(format(
                "auto n_ubatch: %s (tried %s; last stop: %s), and the settle at %u was refused (%s); %s%s",
                descent_ran ? format("no -ub from %u down to %u fits this context", fallback_ubatch,
                                     llama_auto_ubatch_descent_floor)
                                  .c_str() :
                              format("%u does not fit this context", last_good).c_str(),
                tried.c_str(), last_stop != nullptr ? last_stop : stop, last_good, settle_refusal.c_str(),
                advice != 0 ? format("the largest -ub that fits is about %u, a power of two, estimated by scaling the "
                                     "measured compute buffers (or free VRAM on the card)",
                                     advice)
                                  .c_str() :
                              "no -ub is known to fit: free VRAM on the card",
                llama_context_sycl_ctor_lowered_note(sycl_ctor_lowered_from, sycl_ctor_lowered_cause).c_str()));
        } else {
            sched_need_reserve = true;
            sched_reserve();
        }
    }

    // llama.cpp-7n6n: persist whatever the ladder
    // (fresh or resumed) just chose. NEVER after a cache hit that skipped
    // the ladder entirely (`!ladder_needed`, i.e. a TERMINAL hit) -- the
    // entry it validated is already the one on disk. NEVER for a pure race
    // ("transaction busy"/"not the published model") -- persisting a
    // transient contention outcome as if it were a real shape limit would
    // be exactly the sticky-hit bug this finding fixes, just moved one
    // level up. NEVER when a RESUMED hit's ladder run reproduced the exact
    // same (last_good, reason) it started from -- an identical outcome is
    // not worth a rewrite. Otherwise, store the REAL reason (`stop`), not a
    // fixed "ladder" literal -- this is what lets a future lookup on this
    // entry tell a terminal outcome from a transient one (see the cache
    // block above). The store's own return is now checked -- a false
    // (e.g. an unwritable cache directory) logs exactly one WARN; it is
    // still never fatal to this trial's own outcome either way.
    const bool resumed_outcome_unchanged =
        cache_resumed && last_good == cache_resume_ubatch && cache_resume_reason == stop;
    // A LOWERED result is not worth storing for itself: it could only ever be a miss (the lookup refuses any value
    // under the default, and a context the constructor lowers asks the cache nothing), and the next start
    // runs the ladder, or the constructor's walk, again. It IS stored when a cached rung was just refused, which only
    // an unlowered context's lookup can produce: the entry that rung came from would otherwise sit there and be paid
    // for on every start, and the lowered value overwrites it as the miss it is. A walk that ran and found nothing
    // stores nothing: last_good is then the default, which did not fit.
    const bool store_outcome = lowered_from == 0 ? !descent_ran : cache_refused_ub != 0;
    if (ladder_needed && !stop_is_pure_race && store_outcome && !resumed_outcome_unchanged && have_cache_accessors &&
        cache_enabled_fn()) {
        if (!cache_store_fn(&cache_key, last_good, stop)) {
            LLAMA_LOG_WARN("[SYCL-PLAN] tuning cache store failed: %s\n", cache_path_buf);
        }
    }

    // One announcement for every way the result ended up under the rung that was asked for: the constructor's publish
    // lowered it, or the default lost for fit and the descent found a smaller rung (a refused settle fails the context
    // by name instead). A lowered context whose prep is empty (this function then reserves once at its rung,
    // unannounced) is announced by the constructor.
    if (lowered_from != 0) {
        LLAMA_LOG_WARN(
            "[SYCL-PLAN] auto n_ubatch lowered from %u to %u: %s; a smaller -ub is not a smaller context; "
            "pass -ub N to override\n",
            lowered_from, last_good, lowered_cause.c_str());
    }

    LLAMA_LOG_WARN("[SYCL-PLAN] auto n_ubatch=%u for n_ctx=%u n_batch=%u (tried %s; %s); pass -ub N to override\n",
                   cparams.n_ubatch, cparams.n_ctx, cparams.n_batch, tried.c_str(), stop);
    // Names the value this line supersedes, rather than leaving the reader to infer it: the constructor's own
    // "n_ubatch = ..." INFO line, which prints the -ub as asked, before the constructor's publish can lower it. For a
    // lowered context that is the origin, not fallback_ubatch.
    LLAMA_LOG_INFO("%s: n_ubatch = %u (auto, was %u)\n", __func__, cparams.n_ubatch,
                   sycl_ctor_lowered_from != 0 ? sycl_ctor_lowered_from : fallback_ubatch);
#else
    sched_reserve();
#endif
}

// `log` is false for a measure-only context, which prints nothing
static int llama_graph_n_input_tensors(ggml_cgraph * gf, bool log) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    if (!log) {
        return (int) users.size();
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

// The trial's lowered announcement, in its wording, for a -ub the constructor's publish lowered on a context whose
// trial then takes its single reserve: that trial announces nothing, and a lowered -ub is never silent. It is not one
// of the trial's own outcome lines, so it lives outside the trial.
void llama_context::sycl_announce_ctor_lowered_ubatch() const {
    LLAMA_LOG_WARN(
        "[SYCL-PLAN] auto n_ubatch lowered from %u to %u: %s; a smaller -ub is not a smaller context; "
        "pass -ub N to override\n",
        sycl_ctor_lowered_from, cparams.n_ubatch, sycl_ctor_lowered_cause.c_str());
}

// Readies a graph result for a reserve with max_nodes: the instance already there is reused (its meta buffer is
// resized only when it grows), a missing one is created.
static void llama_context_graph_result_prepare(llm_graph_result_ptr & res, size_t max_nodes) {
    if (!res) {
        res.reset(new llm_graph_result(max_nodes));
        return;
    }
    res->set_max_nodes(max_nodes);
    res->reset();
}

sched_reserve_state llama_context::member_reserve_state() {
    return { sched, gf_res_prev, gf_res_reserve, gf_res_prev_active, n_outputs, n_input_tensors, cparams };
}

void llama_context::sched_new(sched_reserve_state & state, const sched_params & params) {
    // The allocator reads frozen chunk caps at construction. A SYCL reserve and a MEASURE each
    // need a fresh scheduler, and neither may use another context's compute buffers.
    const bool reusable = !state.measure && !llama_context_has_sycl_backend(backends);
    if (reusable && state.sched && sched_params_cur.can_reuse(params)) {
        return;
    }

    llama_context * parent = reusable && !state.sched ? sched_shared_parent() : nullptr;
    GGML_ASSERT(!state.sched || state.measure || (ctx_children.empty() && !sched_child));
    if (parent) {
        GGML_ASSERT(!params.parallel);
        state.sched.reset(ggml_backend_sched_new_child(parent->sched.get(), backend_ptrs.data(), backend_buft.data(),
                                                       backend_ptrs.size(), params.max_nodes, false, params.op_offload));
    } else {
        state.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                                                 params.max_nodes, params.parallel, params.op_offload));
    }

    ggml_backend_sched_set_copy_callback(state.sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(state.sched.get(), sched_graph_realloc, this);

    if (parent != nullptr) {
        sched_child = true;

        if (!measure_only) {
            LLAMA_LOG_INFO("%s: sharing the compute buffers of the parent context\n", __func__);
        }

        // the first reservation can grow the shared compute buffers
        sched_sync_family();
    }

    if (!state.measure) {
        sched_params_cur = params;
    }
}

std::vector<std::pair<ggml_backend_t, size_t>> llama_context::moe_cache_borrow_reserve(const llama_memory_context_i * mctx) {
    std::vector<std::pair<ggml_backend_t, size_t>> res;

    const std::vector<ggml_backend_t> backends = moe_cache->borrow_backends();
    if (backends.empty()) {
        return res;
    }

    // a decode step (one token per sequence) must be a small ubatch
    const uint32_t n_tokens = moe_cache->borrow_n_tokens();
    if (n_tokens == 0) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: every ubatch copies the host experts to the device\n", __func__);
        return res;
    }
    if (std::min(cparams.n_ctx, cparams.n_ubatch) <= n_tokens || cparams.n_seq_max > n_tokens) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: needs n_ubatch > %u and n_seq_max <= %u\n", __func__, n_tokens, n_tokens);
        return res;
    }

    // the buffers of the new scheduler are still empty, so this reserve gives the size that the small ubatches need
    // a ubatch of all the sequences works with a unified KV cache and with a stream per sequence, the size grows about linearly with its tokens
    const uint32_t n_seqs     = cparams.n_seq_max;
    const uint32_t n_measured = n_tokens/n_seqs*n_seqs;
    // without allocations, the reserve gives the sizes that the buffers would have
    std::vector<size_t> sizes(backend_ptrs.size(), 0);
    if (!graph_reserve(n_measured, n_seqs, std::min(n_measured, cparams.n_outputs_max), mctx, model.no_alloc(), model.no_alloc() ? sizes.data() : nullptr)) {
        LLAMA_LOG_WARN("%s: the MoE cache does not use the compute buffer: failed to reserve a small ubatch graph\n", __func__);
        return res;
    }
    for (ggml_backend_t backend : backends) {
        const size_t ib   = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t size = model.no_alloc() ? sizes[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        res.emplace_back(backend, (size_t) ((uint64_t) size*n_tokens/n_measured));
    }
    return res;
}

// what sched_shared_parent needs of each of the two contexts
bool llama_context::sched_shareable() const {
    if (measure_only || llama_context_has_sycl_backend(backends)) {
        return false;
    }

    // also without allocations, where the MoE cache only tells what it would keep in the compute buffers
    if (moe_cache && moe_cache->borrow_size(nullptr) > 0) {
        return false;
    }

    {
        const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
        if (env && atoi(env) == 0) {
            return false;
        }
    }

    // pipeline parallelism keeps several copies of the split inputs in flight
    return !cparams.pipeline_parallel;
}

// a context with a parent (the target of a draft context: MTP, DFlash, Eagle3, a draft model) never computes at the same
// time as it, so it can allocate its graphs in the compute buffers of the parent
llama_context * llama_context::sched_shared_parent() const {
    llama_context * parent = ctx_parent;
    if (parent == nullptr) {
        return nullptr;
    }

    // a draft graph can overwrite the experts that the parent keeps between decode steps
    if (parent->moe_cache && parent->moe_cache->borrow_active()) {
        if (!measure_only) {
            LLAMA_LOG_INFO("%s: the MoE cache uses the parent compute buffers, not sharing them\n", __func__);
        }
        return nullptr;
    }

    if (!sched_shareable() || !parent->sched_shareable()) {
        return nullptr;
    }

    // the meta backend (split mode tensor) keeps the per-device tensors of a graph in the compute buffer and recycles them
    // when it builds another graph, so every allocation in a shared buffer would force both contexts to rebuild their graphs
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || parent->get_model().split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (!measure_only) {
            LLAMA_LOG_INFO("%s: split mode tensor, not sharing the parent compute buffers\n", __func__);
        }
        return nullptr;
    }

    bool ok = parent->sched != nullptr && parent->backend_ptrs.size() == backend_ptrs.size();

    for (size_t i = 0; ok && i < backend_ptrs.size(); i++) {
        ok = ggml_backend_get_device(backend_ptrs[i]) == ggml_backend_get_device(parent->backend_ptrs[i]) &&
            backend_buft[i] == parent->backend_buft[i];
    }

    if (!ok) {
        if (!measure_only) {
            LLAMA_LOG_INFO("%s: the parent context uses other backends, not sharing its compute buffers\n", __func__);
        }
        return nullptr;
    }

    return parent;
}

void llama_context::sched_sync_family() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        ggml_backend_sched_synchronize(root->sched.get());
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            ggml_backend_sched_synchronize(child->sched.get());
        }
    }
}

void llama_context::sched_reserve() {
    // the contexts that share the compute buffers must be done with them, before this context uses or grows them
    sched_sync_family();

    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    // A reserve that throws, the transaction itself or for its refused result, RETURNs every SCRATCH chunk of the open
    // transaction (§4.4 "The transaction", §M75): under the auto-n_ubatch trial, all it grew since the trial's OPEN;
    // otherwise all since this reserve's first MARK, the allocating reserves' miss-path grows included. Only
    // RETURN_TO_MARK stops at the MARK.
    ggml_backend_t sycl_dev0 =
        model.devices.empty() ? nullptr : llama_context_sycl_backend_of(backends, model.devices[0].dev);
    try {
        const sched_reserve_result result = sched_reserve_transaction();
        if (result.status != sched_reserve_status::OK) {
            if (result.fit_refusal) {
                throw llama_auto_ubatch_fit_refusal(result.reason);
            }
            throw std::runtime_error(result.reason);
        }
    } catch (...) {
        sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_RETURN, cparams.n_ubatch);
        throw;
    }

    // The reserve's plans are committed, the host compute size it allocated is re-notified, and its SCRATCH growth is
    // kept, in that order (§4.4 "The same fact for the notify's measure"). The auto-n_ubatch trial does all three in
    // try_candidate instead, after its host-fallback and hold-spill checks, so a losing rung keeps nothing (§M75).
    if (!sycl_ubatch_trial_active) {
        for (auto & backend : backends) {
            if (sycl_host_hooks.commit_host_holders && llama_context_backend_is_sycl(backend.get())) {
                sycl_host_hooks.commit_host_holders(backend.get());
            }
        }
        if (!measure_only && sycl_dev0 && sycl_host_hooks.notify_host_buffer_sizes && !model.no_alloc()) {
            sycl_host_compute_bytes =
                llama_context_sycl_host_compute_allocated(model, sched.get(), backend_ptrs, backend_buft);
            llama_context_sycl_notify_checked(
                sycl_host_hooks.notify_host_buffer_sizes(sycl_dev0, sycl_host_compute_bytes, sycl_host_output_bytes),
                sycl_host_compute_bytes, sycl_host_output_bytes);
        }
        sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_KEEP, cparams.n_ubatch);
    }
}

bool llama_context::sched_reserve_nothrow() {
    sched_sync_family();

    if (!sched_need_reserve) {
        return true;
    }

    sched_need_reserve = false;

    ggml_backend_t sycl_dev0 =
        model.devices.empty() ? nullptr : llama_context_sycl_backend_of(backends, model.devices[0].dev);
    try {
        const sched_reserve_result result = sched_reserve_transaction();
        if (result.status == sched_reserve_status::OK) {
            // As sched_reserve's success: commit, re-notify, KEEP (§4.4 "The same fact for the notify's measure").
            if (!sycl_ubatch_trial_active) {
                for (auto & backend : backends) {
                    if (sycl_host_hooks.commit_host_holders && llama_context_backend_is_sycl(backend.get())) {
                        sycl_host_hooks.commit_host_holders(backend.get());
                    }
                }
                if (!measure_only && sycl_dev0 && sycl_host_hooks.notify_host_buffer_sizes && !model.no_alloc()) {
                    sycl_host_compute_bytes =
                        llama_context_sycl_host_compute_allocated(model, sched.get(), backend_ptrs, backend_buft);
                    llama_context_sycl_notify_checked(sycl_host_hooks.notify_host_buffer_sizes(
                                                          sycl_dev0, sycl_host_compute_bytes, sycl_host_output_bytes),
                                                      sycl_host_compute_bytes, sycl_host_output_bytes);
                }
                sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_KEEP, cparams.n_ubatch);
            }
            return true;
        }
        LLAMA_LOG_ERROR("%s: %s\n", __func__, result.reason.c_str());
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, err.what());
    } catch (...) {
        LLAMA_LOG_ERROR("%s: unknown exception\n", __func__);
    }

    // Every way out but OK RETURNs every SCRATCH chunk of the open transaction (§4.4 "The transaction", §M75): under
    // the auto-n_ubatch trial, all since the trial's OPEN; otherwise all since this reserve's first MARK. The scheduler
    // is no longer reserved for the graphs decode builds, so the next decode or encode reserves again from the start.
    sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_RETURN, cparams.n_ubatch);
    sched_need_reserve = true;
    return false;
}

void llama_context::fused_resolution_report(const fused_resolution & record) {
    if (!measure_only) {
        fused_resolution_emit(record, fused_resolution_printed, "resolve_fused_ops", fused_resolution_sink);
    }
}

void llama_context::fused_resolution_report_lost() noexcept {
    if (!measure_only) {
        LLAMA_LOG_WARN("resolve_fused_ops: resolution lines lost: exception while unwinding\n");
    }
}

// llama.cpp-7gno: the constructor's residency fixpoint (design 2.7), reached only by a context that acquired its
// chunk-cap copy, which needs the residency probe (llama_context_l4_ready). The pure iteration is
// llama_residency_fixpoint (llama-residency-fixpoint.h); what is missing is the backend's tenant-aware probe, which L4
// does not define yet, so this refuses by name instead of publishing a plan nobody checked.
//
// The call that replaces this stub (llama.cpp-hdpd) owes two things the pure iteration cannot do for it. The probe it
// passes returns a llama_residency_probe_answer, and the adapter from ggml_backend_sycl_probe_residency maps OK to OK
// and every other status (GEOMETRY_NOT_WIRED, NOT_ANSWERED, any value it does not know) to a status other than OK,
// never to an all-zero residency. A null proc address (the backend does not export it) maps to NOT_ANSWERED, and
// host_resident is read only when the ggml status is OK. REFUSED and NOT_ANSWERED behave the same in the fixpoint and
// differ only in the reason. And the call throws llama_residency_fixpoint_refusal_text(result) for every result for
// which llama_residency_fixpoint_refused(result.status) holds, so a PROBE_FAILED fixpoint is a named construction
// failure and never an acquired plan (llama.cpp-71hq).
void llama_context::sched_residency_fixpoint() {
    throw std::runtime_error(
        "the SYCL residency fixpoint has no tenant-aware residency probe to run (llama.cpp-7gno, moua L4 step 3)");
}

// The reserve transaction. A planned context measures first, publishes what the measure
// resolved, and only then allocates; any other context allocates, as it always has. The
// measure's resolved fused-op flags reach the context's own cparams only after the publish
// has succeeded, so a refused publish leaves the context as it found it.
sched_reserve_result llama_context::sched_reserve_transaction() {
    if (plan_caps) {
        sched_measure_storage storage(cparams);
        sched_reserve_state   measure_state = storage.state();

        const sched_reserve_result measured = sched_reserve_impl(sched_reserve_mode::MEASURE, measure_state);
        if (measured.status != sched_reserve_status::OK) {
            return measured;
        }

        // the tenant section: the measured compute caps, per tier
        const std::vector<llama_tenant_buft_caps> tenant_caps = measure_tenant_caps(storage.plan);
        std::string                               tenant_reason;
        if (!llama_tenant_section_from_caps(tenant_caps, tenant_section, tenant_reason)) {
            // Not a fit verdict: the builder refuses only a plan inconsistency (a device compute buft with no device
            // index), never a capacity shortfall, so lowering -ub must not hide it. A capacity refusal arrives from the
            // publish below (PLAN_REJECTED) and carries the fit flag there.
            return { sched_reserve_status::REFUSED, tenant_reason };
        }
        // The host tier is held at R_h, the largest any rung of the ladder's set needs, so the section carries it
        // from the first publish on and a rung of the set never grows a host slot.
        if (!tenant_host_hold_ready) {
            tenant_host_hold_measure_and_fold(tenant_section);
        }
        llama_tenant_section_apply_host_hold(tenant_section, tenant_host_hold);

        tenant_key = llama_tenant_key_digest(tenant_section);
        tenant_plan_report(storage.plan, storage.cparams.n_ubatch);

        // the resolution is printed at the publish attempt, whether it commits or is refused
        fused_resolution_report(storage.resolution);

        const sched_reserve_result published = sycl_publish_runtime_context(storage.cparams.flash_attn);
        if (published.status != sched_reserve_status::OK) {
            return published;
        }

        if (cparams.auto_fkvr) {
            kv_cells_shareable = storage.resolution.kv_cells_shareable;
        }
        cparams.flash_attn         = storage.cparams.flash_attn;
        cparams.auto_fa            = storage.cparams.auto_fa;
        cparams.fused_kv_rows      = storage.cparams.fused_kv_rows;
        cparams.auto_fkvr          = storage.cparams.auto_fkvr;

        cparams.fused_kv_rows_decode = storage.cparams.fused_kv_rows_decode;
        cparams.fused_kv_rows_prompt = storage.cparams.fused_kv_rows_prompt;
        cparams.fused_dsv4_hc_pre  = storage.cparams.fused_dsv4_hc_pre;
        cparams.fused_dsv4_hc_comb = storage.cparams.fused_dsv4_hc_comb;
        cparams.fused_dsv4_hc_post = storage.cparams.fused_dsv4_hc_post;
        cparams.auto_fhc           = storage.cparams.auto_fhc;
        cparams.fused_top_k_mask   = storage.cparams.fused_top_k_mask;
        cparams.auto_ftkm          = storage.cparams.auto_ftkm;
        cparams.fused_conv_2d_dw   = storage.cparams.fused_conv_2d_dw;
        cparams.auto_fcdw          = storage.cparams.auto_fcdw;
    }

    sched_reserve_state state = member_reserve_state();
    fused_resolution    resolution;
    state.resolution = &resolution;
    return sched_reserve_impl(sched_reserve_mode::ALLOC, state);
}

void llama_context::tenant_host_hold_measure_and_fold(const std::vector<ggml_sycl_context_tenant_desc> & current) {
    llama_tenant_host_hold hold;
    llama_tenant_host_hold_fold(hold, current);

    // the set is ascending and holds the rung the context runs at now; that rung is `current`.
    // A rung that is skipped here and measures fine when the ladder later tries it can carry a host slot above
    // R_h; the publish applies R_h as a maximum (llama_tenant_section_apply_host_hold), so the section it
    // publishes still holds the larger slot and stays correct.
    for (const uint32_t rung : tenant_rung_set) {
        if (rung == cparams.n_ubatch) {
            continue;
        }
        // A rung that cannot be measured is left out of the hold, whether its MEASURE refuses or throws: it must
        // not fail the transaction of the rung the context is running at.
        try {
            sched_measure_storage storage(cparams);
            storage.cparams.n_ubatch  = rung;
            sched_reserve_state state = storage.state();

            const sched_reserve_result measured = sched_reserve_impl(sched_reserve_mode::MEASURE, state);
            if (measured.status != sched_reserve_status::OK) {
                LLAMA_LOG_DEBUG("%s: rung %u left out of the host hold: %s\n", __func__, rung, measured.reason.c_str());
                continue;
            }

            std::vector<ggml_sycl_context_tenant_desc> rung_section;
            std::string                                reason;
            if (!llama_tenant_section_from_caps(measure_tenant_caps(storage.plan), rung_section, reason)) {
                LLAMA_LOG_DEBUG("%s: rung %u left out of the host hold: %s\n", __func__, rung, reason.c_str());
                continue;
            }
            llama_tenant_host_hold_fold(hold, rung_section);
        } catch (const std::exception & err) {
            LLAMA_LOG_WARN("%s: rung %u left out of the host hold: %s\n", __func__, rung, err.what());
        }
    }

    // Not recorded, and not ready, before the loop completes. What is recorded after it is the hold of the rungs
    // that could be measured: a hold missing the skipped rungs.
    tenant_host_hold       = hold;
    tenant_host_hold_ready = true;

    if (!measure_only) {
        LLAMA_LOG_INFO("%s\n", llama_tenant_host_hold_line(tenant_host_hold).c_str());
    }
}

std::vector<llama_tenant_buft_caps> llama_context::measure_tenant_caps(const sched_measure_plan & plan) const {
    std::vector<llama_tenant_buft_caps> out;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    // llama.cpp-p6i0: the context memory each buffer type holds (a hybrid or recurrent model's state sits in the plain
    // device buffer type, which is also the device's compute buft). In a measure-only context the memory is no_alloc,
    // so this is the size its buffers will have, summed per buffer type.
    std::map<ggml_backend_buffer_type_t, size_t> memory_bytes;
    if (memory) {
        memory_bytes = memory->memory_breakdown();
    }
    for (const auto & entry : plan.bufts) {
        for (size_t i = 0, sycl_ordinal = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
            if (llama_context_dev_is_sycl(dev)) {
                // the device index its name carries; the position among SYCL backends is the fallback
                if (entry.buft == backend_buft[i]) {
                    llama_tenant_buft_caps c;
                    c.device = llama_context_sycl_device_index(dev, (int) sycl_ordinal);
                    c.host   = false;
                    c.cap    = entry.cap;
                    c.max_chunk_size = entry.max_chunk_size;
                    llama_tenant_caps_set_peaks(c, entry.peaks);
                    const auto state = memory_bytes.find(entry.buft);
                    c.state_bytes    = state != memory_bytes.end() ? state->second : 0;
                    out.push_back(c);
                    break;
                }
                sycl_ordinal++;
                continue;
            }
            // The CPU backend computes in the host buffer type of the first model device, or in that
            // buffer's activation twin when the CPU produces activations a SYCL op consumes
            // (llama_context_cpu_compute_buft): the same pinned host memory under two identities.
            if (entry.buft == backend_buft[i] && !model.devices.empty() &&
                llama_context_dev_is_sycl(model.devices[0].dev) &&
                (entry.buft == ggml_backend_dev_host_buffer_type(model.devices[0].dev) ||
                 entry.buft == llama_context_sycl_cpu_activation_buft(model.devices[0].dev))) {
                llama_tenant_buft_caps c;
                c.device = -1;
                c.host   = true;
                c.cap    = entry.cap;
                c.max_chunk_size = entry.max_chunk_size;
                llama_tenant_caps_set_peaks(c, entry.peaks);
                out.push_back(c);
                break;
            }
        }
    }
#else
    GGML_UNUSED(plan);
#endif
    return out;
}

void llama_context::tenant_plan_report(const sched_measure_plan & plan, uint32_t n_ubatch) {
    // the devices the section names a compute slot on, in section order
    std::vector<int32_t> devices;
    for (const auto & e : tenant_section) {
        if (e.cohort == GGML_SYCL_CONTEXT_COHORT_COMPUTE &&
            std::find(devices.begin(), devices.end(), e.device) == devices.end()) {
            devices.push_back(e.device);
        }
    }
    for (const int32_t dev : devices) {
        llama_tenant_plan_line_fields f;
        f.ctx_id     = (uint32_t) sycl_exec_context.value;
        f.device     = dev;
        f.n_ubatch   = n_ubatch;
        f.n_measured = plan.n_measured;
        f.measure_ms = plan.measure_ms;
        f.republish  = tenant_republish;
        f.covered    = tenant_covered;
        for (const auto & e : tenant_section) {
            if (e.cohort == GGML_SYCL_CONTEXT_COHORT_COMPUTE && e.device == dev) {
                f.compute_load += e.slot_bytes;
                if (e.slot_index == 0) {
                    f.cap0 = e.slot_bytes;
                }
            }
        }
        f.compute_delta          = (int64_t) f.compute_load - (int64_t) tenant_compute_load[dev];
        tenant_compute_load[dev] = f.compute_load;
        LLAMA_LOG_INFO("%s\n", llama_tenant_plan_line(f).c_str());
    }
}

// llama.cpp-p6i0: the compute trace, one line per compute buffer type and graph, in one format for the load-time
// measure (side=measure) and the allocating reserve (side=reserve), so the measured term and the real compute buffer
// can be compared chunk by chunk. A difference in the shape line is the caller's -ub, which does not reach the
// measures (they run at ubatch 512; the load reads -ub only as the n_ubatch hint, to place the PP MoE ring; fkpg), or
// a context other than the one the load was asked for (its -c reaches the measures as the n_ctx hint); a difference
// at the same shape is the placement.
static const char * llama_compute_trace_kind_name(llama_measure_kind kind) {
    switch (kind) {
        case LLAMA_MEASURE_KIND_PP:
            return "pp";
        case LLAMA_MEASURE_KIND_TG:
            return "tg";
        case LLAMA_MEASURE_KIND_PP_AGAIN:
            return "pp_again";
        case LLAMA_MEASURE_KIND_STREAM:
            return "stream";
        case LLAMA_MEASURE_KIND_SHIFT:
            return "shift";
    }
    return "unknown";
}

static std::string llama_compute_trace_mib_list(const std::vector<size_t> & bytes) {
    std::string out = "[";
    size_t      sum = 0;
    for (size_t c = 0; c < bytes.size(); ++c) {
        out += format("%s%.1f", c == 0 ? "" : ", ", bytes[c] / 1024.0 / 1024.0);
        sum += bytes[c];
    }
    return out + format("] MiB, total %.1f MiB", sum / 1024.0 / 1024.0);
}

static std::string llama_compute_trace_line(const char *                side,
                                            const char *                stage,
                                            const char *                buft,
                                            size_t                      gi,
                                            const llama_measure_graph & g,
                                            int                         n_splits,
                                            const std::vector<size_t> & peaks) {
    return format(
        "[LOAD-PLAN] compute trace side=%s stage=%s buft=%s graph=%zu kind=%s n_tokens=%u n_seqs=%u "
        "n_outputs=%u n_streams=%u splits=%d chunks=%s",
        side, stage, buft, gi, llama_compute_trace_kind_name(g.kind), g.n_tokens, g.n_seqs, g.n_outputs, g.n_streams,
        n_splits, llama_compute_trace_mib_list(peaks).c_str());
}

// The allocating reserve's side: the graph just reserved, read from the scheduler as the measure reads it.
static void llama_compute_trace_reserve(ggml_backend_sched_t                            sched,
                                        const std::vector<ggml_backend_t> &             backends,
                                        const std::vector<ggml_backend_buffer_type_t> & bufts,
                                        size_t                                          gi,
                                        const llama_measure_graph &                     g) {
    const int                               max_chunks = ggml_gallocr_max_chunks();
    std::vector<size_t>                     peak(max_chunks, 0);
    std::vector<ggml_backend_buffer_type_t> seen;
    const int                               n_splits = ggml_backend_sched_get_n_splits(sched);
    for (size_t i = 0; i < backends.size(); ++i) {
        if (std::find(seen.begin(), seen.end(), bufts[i]) != seen.end()) {
            continue;
        }
        seen.push_back(bufts[i]);
        size_t    max_chunk_size = 0;
        const int n_chunks =
            ggml_backend_sched_get_reserved_chunk_peaks(sched, backends[i], peak.data(), max_chunks, &max_chunk_size);
        const std::vector<size_t> peaks(peak.begin(), peak.begin() + std::max(0, std::min(n_chunks, max_chunks)));
        LLAMA_LOG_INFO(
            "%s: %s\n", "sched_reserve",
            llama_compute_trace_line("reserve", "alloc", ggml_backend_buft_name(bufts[i]), gi, g, n_splits, peaks)
                .c_str());
    }
}

sched_reserve_result llama_context::sched_reserve_impl(sched_reserve_mode mode, sched_reserve_state & state) {
    // An exception leaving this reserve (a throw inside resolve_fused_ops, say) still prints what the
    // record holds; a normal return prints nothing here.
    GGML_ASSERT(state.resolution != nullptr);
    fused_resolution_guard_arg    guard_arg = { this, state.resolution };
    fused_resolution_unwind_guard unwind_guard(fused_resolution_report_trampoline, fused_resolution_lost_trampoline,
                                               &guard_arg);

    if (mode == sched_reserve_mode::MEASURE) {
        return sched_measure_impl(state);
    }

    LLAMA_LOG_INFO("%s: reserving ...\n", "sched_reserve");

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs   = state.cparams.n_seq_max;
    const uint32_t n_tokens = std::min(state.cparams.n_ctx, state.cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", "sched_reserve", max_nodes);

    // reuse the graph result instances across reserves; a state that has none yet (the first reserve, or a MEASURE on
    // storage of its own) gets new ones
    state.gf_res_prev_active = nullptr;
    llama_context_graph_result_prepare(state.gf_res_reserve, max_nodes);
    for (auto & res : state.gf_res_prev) {
        llama_context_graph_result_prepare(res, max_nodes);
    }

    // llama.cpp-38af: the CPU compute buft as the plan stands now (see the helper).
    llama_context_cpu_compute_buft_reselect(model, state.cparams.ctx_other, backend_ptrs, backend_buft, true);

    // The scheduler is created inside the scope, so its allocator reads the context's frozen
    // chunk caps. Only a context that owns the copy opens one.
    const llama_context_sycl_plan_procs plan_procs = llama_context_sycl_plan_procs_for(backends);
    llama_plan_scope plan_scope(plan_procs, (uint32_t) sycl_exec_context.value, GGML_SYCL_PLAN_SCOPE_ALLOC,
                                plan_caps.get());
    if (plan_caps && !plan_scope.is_open()) {
        return { sched_reserve_status::FAILED, "the ALLOC plan scope did not open" };
    }

    const bool sched_created = !state.sched;
    sched_new(state, {
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ state.cparams.pipeline_parallel,
        /*.op_offload =*/ state.cparams.op_offload,
    });
#ifdef GGML_USE_SYCL
    llama_context_sycl_attach_sched_plan(state.sched.get(), backends);
#endif
    // A begin after each scheduler creation (§4.4 "The lifecycle of a pending plan"): the creation freed the previous
    // scheduler's compute buffers, and the walks of this reserve fill the pending plans afresh.
    if (sycl_host_hooks.begin_host_holders) {
        sycl_host_hooks.begin_host_holders(state.sched.get());
    }

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", "sched_reserve");
        mctx = memory->init_full();
        if (!mctx) {
            return { sched_reserve_status::FAILED, "failed to initialize memory module" };
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", "sched_reserve", n_tokens, n_seqs,
                    n_outputs);

    const bool resolving_rows = state.cparams.auto_fkvr;
    resolve_fused_ops(state, mctx.get(), n_seqs);
    fused_resolution_report(*state.resolution);
    if (resolving_rows) {
        kv_cells_shareable = state.resolution->kv_cells_shareable;
    }

    // A planned reserve can already have resolved AUTO in its successful MEASURE.
    if (memory_auto_fa && !state.cparams.flash_attn && memory) {
        LLAMA_LOG_INFO("%s: flash attention disabled, recreating the memory with transposed V\n", __func__);
        mctx.reset();
        memory.reset();
        memory.reset(model.create_memory(params_mem, state.cparams));
        llama_context_wire_kv_room(memory.get(), backends);
        mctx = memory->init_full();
        if (!mctx) {
            return { sched_reserve_status::FAILED, "failed to initialize memory with transposed V" };
        }
    }
    memory_auto_fa = false;

    // only the recreate above uses the memory parameters
    params_mem.mem_other = nullptr;

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    // without allocations nothing is borrowed, the cache only tells what it would borrow (see llama_get_moe_cache_borrow_size)
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    if (sched_created && !sched_child && !llama_context_has_sycl_backend(backends) && moe_cache && memory &&
            state.cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !state.cparams.training) {
        borrow_need = moe_cache_borrow_reserve(mctx.get());
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, state.cparams.n_outputs_max);
    // The -ub the pp reserves ran at, for a refusal's advice: a context smaller than -ub reserved at n_ctx tokens, and
    // naming a -ub for that shape would be wrong, so it is 0 (no -ub is named).
    const uint32_t refused_ub_pp = n_tokens == state.cparams.n_ubatch ? state.cparams.n_ubatch : 0;

    // The notify's measure (§4.4 "Compute buffers", §4.3): the pp and the tg graph through the size-only split, each
    // walked for the host holder plan while its split is live (§4.4 "The lifecycle of a pending plan"), then the
    // notify with the larger host compute size, before the first allocating reserve. Every ALLOC reserve measures
    // here, since a context without the chunk-cap copy runs no MEASURE pass. MARK opens it, so the pipeline-parallel
    // retry, which repeats it, returns what the failed reserve grew (§M75). The no_alloc fit pass reserves size-only
    // already and grows nothing.
    ggml_backend_t sycl_dev0 =
        model.devices.empty() ? nullptr : llama_context_sycl_backend_of(backends, model.devices[0].dev);
    bool   sycl_host_measured = false;
    size_t sycl_host_notified = 0;
    auto   sycl_host_measure  = [&]() {
        if (model.no_alloc() || !sycl_dev0 || !sycl_host_hooks.notify_host_buffer_sizes) {
            return;
        }
        sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_MARK, state.cparams.n_ubatch);
        const int           host_index   = llama_context_sycl_host_compute_index(model, backend_ptrs, backend_buft);
        size_t              host_compute = 0;
        std::vector<size_t> sizes(backend_ptrs.size(), 0);
        if (ggml_cgraph * gf = graph_reserve(state, n_tokens, n_seqs, n_outputs_pp, mctx.get(), true, sizes.data())) {
            if (sycl_host_hooks.plan_host_holders) {
                sycl_host_hooks.plan_host_holders(state.sched.get(), gf);
            }
            host_compute = host_index >= 0 ? sizes[host_index] : 0;
        }
        if (ggml_cgraph * gf = graph_reserve(state, n_seqs, n_seqs, n_seqs, mctx.get(), true, sizes.data())) {
            if (sycl_host_hooks.plan_host_holders) {
                sycl_host_hooks.plan_host_holders(state.sched.get(), gf);
            }
            host_compute = std::max(host_compute, host_index >= 0 ? sizes[host_index] : 0);
        }
        sycl_host_compute_bytes = host_compute;
        sycl_host_measured      = true;
        sycl_host_notified      = host_compute;
        if (!measure_only) {  // a measure-only context resolves no hooks and prints nothing a vehicle arm scores
            llama_context_sycl_notify_checked(
                sycl_host_hooks.notify_host_buffer_sizes(sycl_dev0, sycl_host_compute_bytes, sycl_host_output_bytes),
                sycl_host_compute_bytes, sycl_host_output_bytes);
        }
    };
    sycl_host_measure();

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(state, n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc(),
                                  model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (state.cparams.pipeline_parallel) {
                // A planned context never has pipeline parallelism (the constructor turns it
                // off under a plan), so this retry cannot rebuild a scheduler the scope has
                // already handed its caps to.
                GGML_ASSERT(!plan_caps);
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n",
                               "sched_reserve");
                // The failed reserve's SCRATCH growth since the measure's MARK goes back before the retry measures
                // again (§M75).
                sycl_host_hooks.host_scratch_trial(sycl_dev0, GGML_SYCL_HOST_SCRATCH_TRIAL_RETURN_TO_MARK,
                                                   state.cparams.n_ubatch);
                state.cparams.pipeline_parallel = false;
                sched_new(state, {
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ state.cparams.op_offload,
                });
#ifdef GGML_USE_SYCL
                llama_context_sycl_attach_sched_plan(state.sched.get(), backends);
#endif
                if (sycl_host_hooks.begin_host_holders) {
                    sycl_host_hooks.begin_host_holders(state.sched.get());
                }
                sycl_host_measure();
                gf = graph_reserve(state, n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                return { sched_reserve_status::FAILED,
                         "failed to allocate compute pp buffers" +
                             llama_context_sycl_compute_refusal_text(backends, refused_ub_pp),
                         true };
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(state.sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = static_cast<llm_graph_result *>(state.gf_res_reserve.get())->inputs.size();
        n_input_tensors_pp = state.n_input_tensors;

        // ALLOC only: a MEASURE returned above, before any graph was reserved here
        graph_has_logits = static_cast<llm_graph_result *>(state.gf_res_reserve.get())->get_logits() != nullptr;

        llama_measure_graph g;
        g.kind      = LLAMA_MEASURE_KIND_PP;
        g.n_tokens  = n_tokens;
        g.n_seqs    = n_seqs;
        g.n_outputs = n_outputs_pp;
        LLAMA_LOG_INFO("%s: [LOAD-PLAN] compute trace side=reserve stage=alloc n_ctx=%u n_ubatch=%u n_seq_max=%u\n",
                       "sched_reserve", state.cparams.n_ctx, state.cparams.n_ubatch, n_seqs);
        llama_compute_trace_reserve(state.sched.get(), backend_ptrs, backend_buft, 0, g);
    }

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    for (const auto & [backend, need] : borrow_need) {
        const size_t ib     = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t have   = model.no_alloc() ? backend_buf_exp_size[ib] : ggml_backend_sched_get_buffer_size(state.sched.get(), backend);
        const size_t margin = need/4;
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0);
        moe_cache->borrow(backend, have > need + margin ? have - need - margin : 0, model.no_alloc());
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (state.cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(state, n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            return { sched_reserve_status::FAILED,
                     "failed to allocate compute tg buffers" +
                         llama_context_sycl_compute_refusal_text(backends, 0),
                     true };
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(state.sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = static_cast<llm_graph_result *>(state.gf_res_reserve.get())->inputs.size();
        n_input_tensors_tg = state.n_input_tensors;

        llama_measure_graph g;
        g.kind      = LLAMA_MEASURE_KIND_TG;
        g.n_tokens  = n_seqs;
        g.n_seqs    = n_seqs;
        g.n_outputs = n_seqs;
        llama_compute_trace_reserve(state.sched.get(), backend_ptrs, backend_buft, 1, g);
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        // the n_seqs the pp graph is reserved with; the compute trace below reads it rather than re-derive it
        uint32_t      pp_n_seqs = n_seqs;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                pp_n_seqs = 1;
                gf        = graph_reserve(state, n_tokens, pp_n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(state, n_tokens, pp_n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            return { sched_reserve_status::FAILED,
                     "failed to allocate compute pp buffers" +
                         llama_context_sycl_compute_refusal_text(backends, refused_ub_pp),
                     true };
        }

        llama_measure_graph g;
        g.kind      = LLAMA_MEASURE_KIND_PP_AGAIN;
        g.n_tokens  = n_tokens;
        g.n_seqs    = pp_n_seqs;
        g.n_outputs = n_outputs_pp;
        llama_compute_trace_reserve(state.sched.get(), backend_ptrs, backend_buft, 2, g);
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(state.sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", "sched_reserve", ggml_backend_buft_name(buft),
                           backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    // The witness (§4.4): the allocated host compute buffer against the notified figure. Plan != reality is then
    // printed, not inferred; the commit's re-notify then records the allocated size.
    if (sycl_host_measured) {
        const size_t allocated =
            llama_context_sycl_host_compute_allocated(model, state.sched.get(), backend_ptrs, backend_buft);
        if (allocated > sycl_host_notified) {
            LLAMA_LOG_WARN("[HOST-ARENA] host compute buffer %.1f MB exceeds notified %.1f MB\n",
                           allocated / 1024.0 / 1024.0, sycl_host_notified / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                       "sched_reserve", diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                       val(n_nodes_pp, n_nodes_tg).c_str(), val(n_splits_pp, n_splits_tg).c_str(),
                       val(n_inputs_pp, n_inputs_tg).c_str(), val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n", "sched_reserve", (t_end_us - t_start_us) / 1000.0,
                   ggml_backend_sched_get_n_copies(state.sched.get()));

    // A cap the copy could not answer during this reserve leaves chunks the plan did not size.
    if (const char * failure = plan_scope.failure()) {
        return { sched_reserve_status::REFUSED, failure };
    }

    return { sched_reserve_status::OK, "" };
}

sched_reserve_result llama_context::sched_measure_impl(sched_reserve_state & state) {
    GGML_ASSERT(state.measure != nullptr);
    GGML_ASSERT(!state.cparams.pipeline_parallel);

    if (!plan_caps && !measure_only) {
        return { sched_reserve_status::FAILED, "a measure needs the context's chunk-cap copy" };
    }

    const int64_t t_start_us = ggml_time_us();

    // The scheduler below is created inside the scope, so its allocator reads the frozen caps. A
    // load-time measure holds no copy: its LOAD_MEASURE scope reads the stage's caps, and a measure
    // over no SYCL backend (a CPU-only host) has no scope to open.
    llama_context_cpu_compute_buft_reselect(model, state.cparams.ctx_other, backend_ptrs, backend_buft, !measure_only);

    const llama_context_sycl_plan_procs plan_procs = llama_context_sycl_plan_procs_for(backends);
    llama_plan_scope plan_scope = measure_only ? llama_plan_scope(plan_procs, measure_stage) :
                                                 llama_plan_scope(plan_procs, (uint32_t) sycl_exec_context.value,
                                                                  GGML_SYCL_PLAN_SCOPE_MEASURE, plan_caps.get());
    const bool scope_required = plan_caps || (measure_only && llama_context_has_sycl_backend(backends));
    if (scope_required && !plan_scope.is_open()) {
        return { sched_reserve_status::FAILED, measure_only ? "the LOAD_MEASURE plan scope did not open" :
                                                              "the MEASURE plan scope did not open" };
    }

    const uint32_t n_seqs   = state.cparams.n_seq_max;
    const uint32_t n_tokens = std::min(state.cparams.n_ctx, state.cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    state.gf_res_prev_active = nullptr;
    llama_context_graph_result_prepare(state.gf_res_reserve, max_nodes);

    sched_new(state, {
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ false,
        /*.op_offload =*/ state.cparams.op_offload,
    });
#ifdef GGML_USE_SYCL
    llama_context_sycl_attach_sched_plan(state.sched.get(), backends);
#endif
    // The creation freed the previous scheduler's compute buffers, so a begin follows it here too (§4.4 "The
    // lifecycle of a pending plan"). The ALLOC reserve that follows walks the plans its commit takes.
    if (sycl_host_hooks.begin_host_holders) {
        sycl_host_hooks.begin_host_holders(state.sched.get());
    }

    llama_memory_ptr measured_memory;
    llama_memory_i * memory = this->memory.get();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
        if (!mctx) {
            return { sched_reserve_status::FAILED, "failed to initialize memory module" };
        }
    }

    resolve_fused_ops(state, mctx.get(), n_seqs);

    // Size the same V layout as ALLOC without replacing the context's memory on a rejected trial.
    if (memory_auto_fa && !state.cparams.flash_attn && memory) {
        llama_memory_params dummy = params_mem;
        dummy.no_alloc = true;
        measured_memory.reset(model.create_memory(dummy, state.cparams));
        memory = measured_memory.get();
        mctx = memory->init_full();
        if (!mctx) {
            return { sched_reserve_status::FAILED, "failed to measure memory with transposed V" };
        }
    }

    llama_measure_set_params params;
    params.n_tokens            = n_tokens;
    params.n_seq_max           = n_seqs;
    params.n_outputs_max       = state.cparams.n_outputs_max;
    params.kv_unified          = state.cparams.kv_unified;
    params.n_layer_nextn       = model.hparams.n_layer_nextn;
    params.pp_again_single_seq = model.arch == LLM_ARCH_KIMI_LINEAR || model.arch == LLM_ARCH_MINIMAX_01;

    const std::vector<llama_measure_graph> graphs = llama_measure_graph_set(params);

    const int           max_chunks = ggml_gallocr_max_chunks();
    std::vector<size_t> sizes(backend_ptrs.size(), 0);
    std::vector<size_t> peak(max_chunks, 0);

    sched_measure_plan & plan = *state.measure;
    plan.graphs.clear();
    plan.bufts.clear();
    plan.n_splits_max = 0;
    plan.n_splits.clear();

    // Two backends of one buffer type share an allocator and report the same layout, so each buffer type
    // is read once per graph.
    std::string layout_failure;

    auto read_layout = [&](size_t gi) -> bool {
        const int n_splits = ggml_backend_sched_get_n_splits(state.sched.get());
        plan.n_splits_max  = std::max(plan.n_splits_max, n_splits);
        plan.n_splits.push_back(n_splits);

        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            sched_measure_buft * entry = nullptr;
            for (auto & e : plan.bufts) {
                if (e.buft == backend_buft[i]) {
                    entry = &e;
                    break;
                }
            }
            if (entry == nullptr) {
                plan.bufts.emplace_back();
                entry       = &plan.bufts.back();
                entry->buft = backend_buft[i];
            }
            if (entry->peaks.size() > gi) {
                continue;
            }

            size_t    max_chunk_size = 0;
            const int n_chunks       = ggml_backend_sched_get_reserved_chunk_peaks(state.sched.get(), backend_ptrs[i],
                                                                                   peak.data(), max_chunks, &max_chunk_size);
            if (gi > 0 && max_chunk_size != entry->max_chunk_size) {
                layout_failure =
                    format("the chunk size of %s changed between measured graphs", ggml_backend_buft_name(entry->buft));
                return false;
            }
            entry->max_chunk_size = max_chunk_size;
            entry->peaks.emplace_back(peak.begin(), peak.begin() + std::max(0, std::min(n_chunks, max_chunks)));
        }
        return true;
    };

    size_t gi = 0;
    for (; gi < graphs.size(); ++gi) {
        const llama_measure_graph & g = graphs[gi];

        state.cparams.embeddings = g.embeddings;
        if (model.hparams.n_layer_nextn > 0) {
            state.cparams.embeddings_nextn        = g.nextn;
            state.cparams.embeddings_nextn_masked = g.nextn_masked;
            state.cparams.nextn_layer_offset      = g.nextn_offset;
        }

        // A stream graph is built on a memory context that spans exactly its streams.
        llama_memory_context_ptr       stream_mctx;
        const llama_memory_context_i * graph_mctx = mctx.get();
        if (g.n_streams != 0 && memory) {
            stream_mctx = memory->init_reserve(g.n_streams);
            if (!stream_mctx) {
                return { sched_reserve_status::FAILED,
                         format("failed to initialize the %u-stream reserve memory", g.n_streams) };
            }
            graph_mctx = stream_mctx.get();
        }

        auto * gf = graph_reserve(state, g.n_tokens, g.n_seqs, g.n_outputs, graph_mctx, true, sizes.data());
        if (!gf) {
            return { sched_reserve_status::FAILED, format("failed to measure graph %zu of %zu", gi, graphs.size()) };
        }

        if (!read_layout(gi)) {
            return { sched_reserve_status::FAILED, layout_failure };
        }
    }

    // The K-shift graph of each sub-cache that can shift: update() allocates it on the context's scheduler,
    // so its compute buffer is part of the plan. It is built with the ALLOC reserve's own cparams.
    std::vector<const llama_kv_cache *> shift_caches;
    if (memory) {
        memory->get_shift_caches(shift_caches);
    }

    for (const llama_kv_cache * kv : shift_caches) {
        ggml_cgraph * gf = graph_reserve_shift(state, kv, sizes.data());
        if (!gf) {
            return { sched_reserve_status::FAILED, format("failed to measure the K-shift graph %zu of %zu",
                                                          gi - graphs.size(), shift_caches.size()) };
        }

        if (!read_layout(gi)) {
            return { sched_reserve_status::FAILED, layout_failure };
        }
        gi++;
    }

    // A cap the copy could not answer during this measure leaves peaks nobody sized.
    if (const char * failure = plan_scope.failure()) {
        return { sched_reserve_status::REFUSED, failure };
    }

    for (auto & entry : plan.bufts) {
        std::string reason;
        if (!llama_measure_chunk_plan(entry.peaks, entry.max_chunk_size, (size_t) max_chunks, entry.cap, reason)) {
            return { sched_reserve_status::REFUSED,
                     format("%s (compute buffer type %s)", reason.c_str(), ggml_backend_buft_name(entry.buft)) };
        }
    }

    plan.graphs = graphs;
    for (size_t k = 0; k < shift_caches.size(); ++k) {
        llama_measure_graph shift;
        shift.kind = LLAMA_MEASURE_KIND_SHIFT;
        plan.graphs.push_back(shift);
    }
    plan.n_measured = (uint32_t) (graphs.size() + shift_caches.size());
    plan.measure_ms = (ggml_time_us() - t_start_us) / 1000.0;

    if (!measure_only) {
        LLAMA_LOG_DEBUG("%s: measured %u graphs in %.2f ms\n", __func__, plan.n_measured, plan.measure_ms);
    }

    return { sched_reserve_status::OK, "" };
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

bool llama_context::is_measure_only() const {
    return measure_only;
}

const sched_reserve_result & llama_context::get_measure_status() const {
    return measure_status;
}

const sched_measure_plan & llama_context::get_measure_plan() const {
    return measure_plan;
}

bool llama_context::holds_exec_context() const {
    return sycl_exec_context_bound || sycl_exec_context.value != 0;
}

bool llama_context::holds_output_buffer() const {
    return buf_output != nullptr;
}

std::vector<llama_tenant_buft_caps> llama_context::get_measure_tenant_caps() const {
    return measure_tenant_caps(measure_plan);
}

static decltype(&ggml_backend_sycl_measure_plan_override_install_kv) g_measure_install_override = nullptr;
static decltype(&ggml_backend_sycl_measure_plan_override_clear)   g_measure_clear_override   = nullptr;

llama_measure_override_procs llama_context_sycl_measure_override_procs(ggml_backend_dev_t dev) {
    llama_measure_override_procs procs;
#ifdef LLAMA_PRIVATE_TEST_OBJECTS
    if (g_measure_install_override != nullptr || g_measure_clear_override != nullptr) {
        procs.install = g_measure_install_override;
        procs.clear   = g_measure_clear_override;
        return procs;
    }
#endif
    if (!llama_context_dev_is_sycl(dev)) {
        return procs;
    }
#ifdef GGML_USE_SYCL
    procs.install = &ggml_backend_sycl_measure_plan_override_install_kv;
    procs.clear   = &ggml_backend_sycl_measure_plan_override_clear;
    procs.staged  = &ggml_backend_sycl_measure_plan_staged;
#elif defined(GGML_BACKEND_DL)
    procs.install = reinterpret_cast<decltype(procs.install)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_measure_plan_override_install_kv"));
    procs.clear = reinterpret_cast<decltype(procs.clear)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_measure_plan_override_clear"));
    procs.staged = reinterpret_cast<decltype(procs.staged)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_measure_plan_staged"));
#endif
    return procs;
}

#ifdef LLAMA_PRIVATE_TEST_OBJECTS
void llama_context_sycl_measure_override_procs_override_for_testing(
    decltype(&ggml_backend_sycl_measure_plan_override_install_kv) install_fn,
    decltype(&ggml_backend_sycl_measure_plan_override_clear)      clear_fn) {
    g_measure_install_override = install_fn;
    g_measure_clear_override   = clear_fn;
}
#endif

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
// The measure backend of one SYCL device: non-owning, no SYCL context (ggml-sycl.h).
static ggml_backend_t llama_context_sycl_measure_backend_init(ggml_backend_dev_t dev, int device) {
#    ifdef GGML_USE_SYCL
    GGML_UNUSED(dev);
    return ggml_backend_sycl_measure_backend_init(device);
#    else
    auto fn = reinterpret_cast<decltype(&ggml_backend_sycl_measure_backend_init)>(
        llama_context_sycl_proc_addr(dev, "ggml_backend_sycl_measure_backend_init"));
    return fn != nullptr ? fn(device) : nullptr;
#    endif
}
#endif

bool llama_model_needs_ctx_other(const llama_model & model) {
    return model.arch == LLM_ARCH_GEMMA4_ASSISTANT ||
           ((model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) &&
            (model.tok_embd == nullptr || model.output == nullptr));
}

std::string llama_measure_unsupported_reason(const llama_model & model) {
    if (llama_model_has_encoder(&model)) {
        return format("%s has an encoder graph the load-time measure does not walk", model.arch_name().c_str());
    }
    if (llama_model_needs_ctx_other(model)) {
        return format("%s needs ctx_other, which a load-time measure has none of", model.arch_name().c_str());
    }
    return "";
}

// The measure's side of the compute trace (llama.cpp-p6i0): its shape and KV residency, then
// one line per compute buffer type and graph, then each buffer type's per-chunk peak, which is the term.
static std::vector<std::string> llama_load_measure_trace(const sched_measure_plan &       plan,
                                                         enum ggml_sycl_measure_stage     stage,
                                                         uint32_t                         n_ctx,
                                                         uint32_t                         n_ubatch,
                                                         uint32_t                         n_seq_max,
                                                         const llama_kv_residency_tally & kv) {
    std::vector<std::string> out;
    const char *             stage_name = llama_load_measure_stage_name(stage);
    out.push_back(
        format("[LOAD-PLAN] compute trace side=measure stage=%s n_ctx=%u n_ubatch=%u n_seq_max=%u "
               "graphs=%u splits_max=%d measure_ms=%.2f kv_layers device=%u host=%u cpu=%u",
               stage_name, n_ctx, n_ubatch, n_seq_max, plan.n_measured, plan.n_splits_max, plan.measure_ms, kv.n_device,
               kv.n_host, kv.n_cpu));
    for (const auto & b : plan.bufts) {
        const char * buft_name = ggml_backend_buft_name(b.buft);
        for (size_t gi = 0; gi < b.peaks.size() && gi < plan.graphs.size(); ++gi) {
            const int n_splits = gi < plan.n_splits.size() ? plan.n_splits[gi] : -1;
            out.push_back(
                llama_compute_trace_line("measure", stage_name, buft_name, gi, plan.graphs[gi], n_splits, b.peaks[gi]));
        }
        out.push_back(format("[LOAD-PLAN] compute trace side=measure stage=%s buft=%s peak per chunk %s", stage_name,
                             buft_name, llama_compute_trace_mib_list(llama_measure_peak_per_chunk(b.peaks)).c_str()));
    }
    return out;
}

// Prints a measure's trace. Called by the measure's callers: the measure-only context is quiet while it lives,
// and it is gone once llama_load_measure has returned.
static void llama_load_measure_log_trace(const llama_load_measure_result & measured) {
    for (const std::string & line : measured.trace) {
        LLAMA_LOG_INFO("%s: %s\n", "llama_load_measure", line.c_str());
    }
}

llama_load_measure_result llama_load_measure_run(const llama_model &                  model,
                                                 llama_measure_context_args &         args,
                                                 const llama_measure_override_procs & procs,
                                                 const llama_load_measure_shape &     shape,
                                                 uint64_t                             load_txn,
                                                 enum ggml_sycl_measure_stage         stage,
                                                 int                                  first_device) {
    llama_load_measure_result out;

    if (const std::string why = llama_measure_unsupported_reason(model); !why.empty()) {
        out.unsupported = true;
        out.refusal     = llama_load_measure_refusal_text(stage, first_device, why);
        return out;
    }

    // A stage with no plan staged is not measured: the install would refuse it and fail the load over a measure that
    // has nothing to run over.
    if (const char * why = llama_load_measure_plan_absent(procs, load_txn, stage); why != nullptr) {
        out.unsupported = true;
        out.refusal     = llama_load_measure_refusal_text(stage, first_device, why);
        return out;
    }

    // Declaration order is the unwind order: the override is declared after the holder, so on a normal
    // exit it clears first and the context (which owns the backends once its constructor has taken them
    // from `args`) goes after; on a throw from the constructor the context has already unwound, and the
    // override clears next.
    // The KV residency of the caches the measure context builds: the compute trace's KV line, and the input the
    // admitted fold judges a compute term above the probe bound by (llama_admitted_check_fold). Declared before the
    // holder so the count outlives the context.
    llama_kv_residency_tally         kv_tally;
    llama_kv_residency_tally_scope   kv_tally_scope(kv_tally);
    std::unique_ptr<llama_context> holder;
    // The context's params come first: the override re-fits the plan's KV residency for their KV shape.
    const llama_context_params       params   = llama_load_measure_context_params(shape);
    const ggml_sycl_measure_kv_shape kv_shape = llama_load_measure_kv_shape(params);
    llama_measure_plan_override      guard(procs, load_txn, stage, &kv_shape);
    if (!guard.installed()) {
        out.refusal = llama_load_measure_refusal_text(stage, first_device, guard.failure());
        return out;
    }

    args.stage = stage;

    try {
        holder.reset(new llama_context(model, params, &args));
    } catch (const llama_measure_unsupported & e) {
        out.unsupported = true;
        out.refusal     = llama_load_measure_refusal_text(stage, first_device, e.what());
        return out;
    } catch (const std::exception & e) {
        out.refusal = llama_load_measure_refusal_text(stage, first_device, e.what());
        return out;
    }

    const sched_reserve_result & status = holder->get_measure_status();
    if (status.status != sched_reserve_status::OK) {
        out.refusal = llama_load_measure_refusal_text(stage, first_device, status.reason);
        return out;
    }

    for (const auto & c : holder->get_measure_tenant_caps()) {
        llama_load_measure_device d;
        d.device      = c.device;
        d.host        = c.host;
        d.chunk_bytes = c.chunk_bytes;
        d.total       = c.total;
        d.cap         = c.max_chunk_size;
        d.state_bytes = c.host ? 0 : c.state_bytes;
        out.devices.push_back(std::move(d));
    }
    out.n_splits = holder->get_measure_plan().n_splits_max;
    out.kv       = kv_tally;

    out.trace = llama_load_measure_trace(holder->get_measure_plan(), stage, holder->n_ctx(), holder->n_ubatch(),
                                         holder->n_seq_max(), kv_tally);

    out.ok = true;
    return out;
}

llama_load_measure_result llama_load_measure(const llama_model &              model,
                                             const llama_load_measure_shape & shape,
                                             uint64_t                         load_txn,
                                             enum ggml_sycl_measure_stage     stage) {
    llama_load_measure_result out;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    std::vector<ggml_backend_dev_t> sycl_devs;
    for (const auto & d : model.devices) {
        if (llama_context_dev_is_sycl(d.dev)) {
            sycl_devs.push_back(d.dev);
        }
    }
    if (sycl_devs.empty()) {
        out.ok = true;  // nothing on a SYCL device: no compute-slot term to measure
        return out;
    }
    const int first_device = llama_context_sycl_device_index(sycl_devs[0], 0);

    // a model the measure cannot walk is told so before any backend is created for it
    if (const std::string why = llama_measure_unsupported_reason(model); !why.empty()) {
        out.unsupported = true;
        out.refusal     = llama_load_measure_refusal_text(stage, first_device, why);
        return out;
    }

    llama_measure_context_args args;
    for (size_t i = 0; i < sycl_devs.size(); ++i) {
        const int      device  = llama_context_sycl_device_index(sycl_devs[i], (int) i);
        ggml_backend_t backend = llama_context_sycl_measure_backend_init(sycl_devs[i], device);
        if (backend == nullptr) {
            out.refusal = llama_load_measure_refusal_text(stage, device, "measure backend init failed");
            return out;
        }
        args.backends.emplace_back(backend);
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu == nullptr) {
        out.refusal = llama_load_measure_refusal_text(stage, first_device, "no CPU backend");
        return out;
    }
    args.backends.emplace_back(cpu);

    return llama_load_measure_run(model, args, llama_context_sycl_measure_override_procs(sycl_devs[0]), shape, load_txn,
                                  stage, first_device);
#else
    GGML_UNUSED(model);
    GGML_UNUSED(shape);
    GGML_UNUSED(load_txn);
    GGML_UNUSED(stage);
    out.ok = true;
    return out;
#endif
}

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
// The L4 entry points of the model's first SYCL device, or none: each load stage gates on them before it measures.
static llama_sycl_l4_procs llama_load_stage_procs(const llama_model & model) {
    for (const auto & d : model.devices) {
        if (llama_context_dev_is_sycl(d.dev)) {
            return llama_context_sycl_l4_procs_for_dev(d.dev);
        }
    }
    return {};
}

// One load stage's measure, shared by the probe, admitted and late stages: the weights' stand-ins, the measure at
// `stage` and its trace. A result that is not `ok` measured nothing the stage can fold, and carries why (a refused
// stand-in buffer refuses by name like any measure failure). The stand-ins are size-0 buffers that only let the
// measure context see a buffer on every weight, so they end with the measure. A loaded MTP head adds the draft
// context's measure to the target's. Each stage keeps its gate before this and its fold after it.
static llama_load_measure_result llama_load_stage_measure(const llama_model &                            model,
                                                          const llama_load_measure_shape &               shape,
                                                          uint64_t                                       load_txn,
                                                          enum ggml_sycl_measure_stage                   stage,
                                                          const std::vector<llama_measure_dummy_entry> & weights) {
    llama_measure_dummy_scope dummies(weights);
    if (dummies.failed()) {
        llama_load_measure_result out;
        out.refusal = llama_load_measure_refusal_text(stage, -1, "a weight stand-in buffer was refused");
        return out;
    }
    llama_load_measure_result measured   = llama_load_measure(model, shape, load_txn, stage);
    ggml_backend_dev_t        output     = model.dev_output();
    int32_t                   output_dev = -1;
    size_t                    nextn      = 0;
    if (output != nullptr && llama_context_dev_is_sycl(output)) {
        output_dev = llama_context_sycl_device_index(output, -1);
        nextn      = llama_load_measure_nextn_dev_bytes(
            model.hparams.n_embd_nextn(), model.get_n_batch_hint(), model.get_n_seq_max_hint(), shape.n_ctx,
            ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(output)));
    }
    llama_load_measure_count_draft(
        measured, model.get_load_mtp(), model.hparams.n_layer_nextn, shape,
        [&](const llama_load_measure_shape & draft_shape) {
            return llama_load_measure(model, draft_shape, load_txn, stage);
        },
        output_dev, nextn);
    llama_load_measure_log_trace(measured);
    if (!measured.draft_uncounted.empty()) {
        LLAMA_LOG_WARN("[LOAD-PLAN] the draft context is not counted in the compute term: %s\n",
                       measured.draft_uncounted.c_str());
    }
    return measured;
}

// A stage measure that is not `ok` ends the stage: a model the measure cannot walk, or a stage with no placement plan
// staged for this load, is unsupported (the load goes on with a WARN and this stage reserves no compute term); anything
// else refuses the load, under the measure's own text either way.
static void llama_load_stage_fail(const llama_load_measure_result & measured,
                                  std::string &                     unsupported,
                                  std::string &                     refusal) {
    (measured.unsupported ? unsupported : refusal) = measured.refusal;
}
#endif

llama_load_probe_result llama_load_probe_bound(const llama_model &                            model,
                                               const llama_load_measure_shape &               shape,
                                               struct ggml_sycl_load_txn                      txn,
                                               const std::vector<llama_measure_dummy_entry> & weights) {
    llama_load_probe_result out;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    const llama_sycl_l4_procs procs = llama_load_stage_procs(model);
    // a bound that cannot be both reserved and recorded is not measured: the load takes master's unplanned path
    if (!procs.available() || !procs.load_terms_available()) {
        return out;
    }
    const llama_load_measure_result measured =
        llama_load_stage_measure(model, shape, txn.id, GGML_SYCL_MEASURE_STAGE_PROBE, weights);
    if (!measured.ok) {
        llama_load_stage_fail(measured, out.unsupported, out.refusal);
        return out;
    }
    const uint32_t                          measured_n_ctx = shape.n_ctx;
    // a term no placement can fund is the load's refusal, by name, before anything is reserved
    std::vector<llama_load_device_capacity> capacities;
    int                                     sycl_ordinal = 0;
    for (const auto & d : model.devices) {
        if (!llama_context_dev_is_sycl(d.dev)) {
            continue;
        }
        size_t free_bytes  = 0;
        size_t total_bytes = 0;
        ggml_backend_dev_memory(d.dev, &free_bytes, &total_bytes);
        capacities.push_back(
            { (int32_t) llama_context_sycl_device_index(d.dev, sycl_ordinal++), (uint64_t) total_bytes });
    }
    out.refusal = llama_load_probe_unfundable_text(measured.devices, capacities, measured_n_ctx);
    if (!out.refusal.empty()) {
        return out;
    }
    out.devices  = measured.devices;
    out.kv       = measured.kv;
    out.measured = true;

    // each SYCL device's state term, then its compute term; a declined device's compute buffer stays unplanned
    llama_load_probe_reservations reserved = llama_load_probe_reserve(procs, txn, measured.devices, measured_n_ctx);
    out.compute_declined                   = std::move(reserved.compute_declined);
    out.state_reserved                     = std::move(reserved.state_reserved);
#else
    GGML_UNUSED(model);
    GGML_UNUSED(shape);
    GGML_UNUSED(txn);
    GGML_UNUSED(weights);
#endif
    return out;
}

llama_admitted_check_result llama_load_admitted_check(const llama_model &                            model,
                                                      const llama_load_measure_shape &               shape,
                                                      struct ggml_sycl_load_txn                      txn,
                                                      const std::vector<llama_measure_dummy_entry> & weights,
                                                      const llama_load_probe_result &                probe) {
    llama_admitted_check_result out;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    const llama_sycl_l4_procs procs = llama_load_stage_procs(model);
    if (!procs.available() || !procs.load_terms_available()) {
        return out;
    }
    const llama_load_measure_result measured =
        llama_load_stage_measure(model, shape, txn.id, GGML_SYCL_MEASURE_STAGE_CANDIDATE_B, weights);
    if (!measured.ok) {
        llama_load_stage_fail(measured, out.unsupported, out.refusal);
        return out;
    }
    const uint32_t measured_n_ctx = shape.n_ctx;
    const uint32_t n_ubatch       = shape.n_ubatch;

    out = llama_admitted_check_fold(procs, probe.devices, probe.compute_declined, probe.state_reserved,
                                    measured.devices, measured_n_ctx, n_ubatch, probe.kv, measured.kv);
    if (!out.refusal.empty()) {
        return out;
    }
    out.n_recorded       = llama_admitted_record(procs, txn, out, measured_n_ctx);
    // the reserved state of each device, under its own name beside c(P), for the late state check
    out.n_state_recorded = llama_admitted_record_state(procs, txn, out, measured_n_ctx);
#else
    GGML_UNUSED(model);
    GGML_UNUSED(shape);
    GGML_UNUSED(txn);
    GGML_UNUSED(weights);
    GGML_UNUSED(probe);
#endif
    return out;
}

llama_late_check_result llama_load_late_check(const llama_model &                            model,
                                              const llama_load_measure_shape &               shape,
                                              struct ggml_sycl_load_txn                      txn,
                                              const std::vector<llama_measure_dummy_entry> & weights) {
    llama_late_check_result out;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    const llama_sycl_l4_procs procs = llama_load_stage_procs(model);
    if (!procs.available()) {
        return out;  // no c(P) can have been recorded without the L4 entry points
    }
    const llama_load_measure_result measured =
        llama_load_stage_measure(model, shape, txn.id, GGML_SYCL_MEASURE_STAGE_CANDIDATE_C, weights);
    if (!measured.ok) {
        llama_load_stage_fail(measured, out.unsupported, out.refusal);
        return out;
    }

    const uint32_t n_ubatch = shape.n_ubatch;
    return llama_late_check_fold(procs, txn, measured.devices, n_ubatch);
#else
    GGML_UNUSED(model);
    GGML_UNUSED(shape);
    GGML_UNUSED(txn);
    GGML_UNUSED(weights);
    return out;
#endif
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

llama_memory_update_result llama_context::memory_update(bool optimize) {
    if (!memory) {
        return LLAMA_MEMORY_UPDATE_NONE;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return LLAMA_MEMORY_UPDATE_NONE;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return LLAMA_MEMORY_UPDATE_NONE;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            if (res) {
                res->reset();
            }
        }
        gf_res_prev_active = nullptr;

        // the memory update graphs use the compute buffer without the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }

        if (!mctx->apply()) {
            // a failed update stays pending (the K-shift is not marked done), and decode must not run over it.
            // The K-shift has already reset the scheduler, and a refused allocation lost its buffers, so the next
            // decode reserves again even if the pending update is dropped before it is retried
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
            sched_need_reserve = true;
            return LLAMA_MEMORY_UPDATE_FAILED;
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    // a failure here (a refusal, or a throw from the memory or the graph build) must not cross decode: the scheduler
    // is no longer reserved for this graph, so the next decode reserves again
    try {
        const auto mctx = memory->init_full();
        if (!mctx) {
            LLAMA_LOG_ERROR("%s: failed to initialize memory context\n", __func__);
            sched_need_reserve = true;
            return LLAMA_MEMORY_UPDATE_FAILED;
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        std::vector<size_t> sizes_prev;
        for (ggml_backend_t backend : backend_ptrs) {
            sizes_prev.push_back(ggml_backend_sched_get_buffer_size(sched.get(), backend));
        }

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
            sched_need_reserve = true;
            return LLAMA_MEMORY_UPDATE_FAILED;
        }

        // the memory module can raise its worst case with an update
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const size_t size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            if (size > sizes_prev[i]) {
                backend_buf_exp_size[i] = size;
                LLAMA_LOG_INFO("%s: %10s compute buffer grew to %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0);
            }
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update: %s\n", __func__, err.what());
        sched_need_reserve = true;
        return LLAMA_MEMORY_UPDATE_FAILED;
    }

    return LLAMA_MEMORY_UPDATE_DONE;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        if ((size_t) j < sampling.logits_unread.size() && sampling.logits_unread[j]) {
            return nullptr;
        }
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_nextn();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        if (sampling.logits_count[row] > 0) {
            return sampling.logits_count[row];
        }
        // no backend sampler wrote this row: it has the whole vocabulary, if it was read back
        return sampling.logits_unread[row] ? 0 : model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    // a planned context needs none: both values are in every measured graph set (llama_measure_graph_set), and
    // reserving per toggle would republish per batch on the server
    if (cparams.embeddings != value && !plan_caps) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    // these flags change the graph shape; measured like set_embeddings: with n_layer_nextn > 0 every variant is in
    // the graph set of a planned context
    if ((cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) && !plan_caps) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

bool llama_context::set_embeddings_layer_inp_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // only the hyper-connection graphs have an attention input that differs from the layer input
    if (value && model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }

    if (cparams.embeddings_layer_inp_attn != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_attn = value;

    return true;
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(),
                                     llama_h_nextn_dev_rows(cparams.n_batch, cparams.n_seq_max));
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    // A SYCL load planned RUNTIME room for these rows; the buffer allocated inside the backend's scope takes it
    void (*nextn_scope)(bool) = nullptr;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    if (llama_context_dev_is_sycl(h_nextn_dev_dev)) {
#    ifdef GGML_USE_SYCL
        nextn_scope = &ggml_backend_sycl_planned_nextn_alloc_scope;
#    else
        nextn_scope = reinterpret_cast<void (*)(bool)>(
            llama_context_sycl_proc_addr(h_nextn_dev_dev, "ggml_backend_sycl_planned_nextn_alloc_scope"));
#    endif
    }
#endif
    {
        sycl_compute_scope_guard scope(nextn_scope);  // the same enter/leave guard, on the next-n rows' scope
        buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(),
                                                                       ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    }
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;

    // Measured: with n_layer_nextn > 0 every offset is in the graph set.
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the reserved graph was built with the old value, so re-reserve on a change, in either direction
    if (cparams.causal_attn != value) {
        sched_need_reserve = true;
    }

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

void llama_context::reserve_kv_room(llama_kv_room * room, const char * why) {
    auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(memory.get());
    GGML_ASSERT(mem != nullptr);

    sched_sync_family();

    std::vector<size_t> sizes_prev;
    for (ggml_backend_t backend : backend_ptrs) {
        sizes_prev.push_back(ggml_backend_sched_get_buffer_size(sched.get(), backend));
    }

    const llama_kv_form form = room->get_form();

    bool reserved = false;
    try {
        const llama_memory_context_ptr mctx = mem->init_reserve_room();
        room->set_form(LLAMA_KV_FORM_ROOM);
        // the largest step of a stay: a check batch, every row an output
        reserved =
            graph_reserve(llama_kv_room_steps::MAX_ROWS, 1, llama_kv_room_steps::MAX_ROWS, mctx.get()) != nullptr;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, err.what());
    }
    // the reserve context left the host form behind
    room->set_form(form);

    if (!reserved) {
        // the step still allocates its own graph, the next decode reserves the host worst case again
        LLAMA_LOG_ERROR("%s: failed to reserve the graph of the decode room\n", __func__);
        sched_need_reserve = true;
        return;
    }
    kv_room_planned = true;

    std::string sizes;
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        const size_t size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
        if (size > sizes_prev[i]) {
            backend_buf_exp_size[i] = size;
        }
        sizes += format(", %s compute %.2f -> %.2f MiB", ggml_backend_buft_name(backend_buft[i]),
                        sizes_prev[i] / 1024.0 / 1024.0, size / 1024.0 / 1024.0);
    }
    LLAMA_LOG_WARN("llama_kv_room: %s: graph reserved at %u cells%s\n", why, room->get_n_cells(), sizes.c_str());
}

void llama_context::set_check_batch(bool check_batch) {
    for (const auto & [backend, set_fn] : set_check_batch_fns) {
        set_fn(backend, check_batch);
    }
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    llama_kv_room * room_before      = llama_context_kv_room(memory.get());
    const bool      room_was_running = room_before != nullptr && room_before->get_stay().is_running();

    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    llama_kv_room * room = llama_context_kv_room(memory.get());

    // apply() has chosen the form of this ubatch: a stay that begins, or a reserve since the last one, plans the room
    if (room != nullptr && mctx != nullptr && room->get_form() == LLAMA_KV_FORM_ROOM) {
        const bool entered = !room_was_running;
        if (entered || !kv_room_planned) {
            reserve_kv_room(room, entered ? "move in" : "reserve again");
        }
    }

    // the shadow of the decode room (GGML_SYCL_KV_DECODE_ROOM_SHADOW): graphs of this ubatch that run before its own
    if (room != nullptr && mctx != nullptr && room->shadow_due()) {
        const auto pass = [&](llama_kv_form form, ggml_backend_sched_eval_callback eval, void * eval_data) {
            room->set_form(form);

            auto * pass_res = get_gf_res_prev();
            pass_res->reset();
            ggml_backend_sched_reset(sched.get());
            ggml_backend_sched_set_eval_callback(sched.get(), eval, eval_data);

            auto * pass_gf = model.build_graph(graph_params(pass_res, ubatch, mctx, gtype));
            if (!pass_gf || !pass_res->allocate_with_inputs(&ubatch, [&] { return sched_alloc_graph(pass_gf); })) {
                return false;
            }
            pass_res->set_inputs(&ubatch);
            if (pass_res->inputs_failed() || graph_compute(pass_res->get_gf(), false) != GGML_STATUS_SUCCESS) {
                return false;
            }
            ggml_backend_sched_synchronize(sched.get());
            return true;
        };
        gf_res_prev_active = nullptr;  // the passes use its graph, the step builds its own again
        room->shadow_step(llama_context_recurrent_state(memory.get()), pass);
        room->set_form(LLAMA_KV_FORM_ROOM);
    }

    auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    // the graph is no longer allocated if a context that shares the compute buffers reallocated them
    if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams) && ggml_backend_sched_can_reuse(sched.get())) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        try {
            gf = model.build_graph(gparams);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to build graph: %s\n", __func__, err.what());
            gf = nullptr;
        }

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        std::vector<const ggml_tensor *> sources;
        if (room != nullptr) {
            sources = llama_sched_copies_sources(gf);
        }

        if (!res->allocate_with_inputs(&ubatch, [&] { return sched_alloc_graph(gf); })) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            // a failed allocation can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        if (room != nullptr) {
            gf_prev_copies = llama_sched_copies_count(gf, sources);
        }

        gf_res_prev_active = res;
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (res->inputs_failed()) {
            LLAMA_LOG_ERROR("%s: a graph input could not be set; the ubatch is not computed\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
    }

    const bool     count_step   = room != nullptr && (ubatch.n_tokens == 1 || room->is_check_batch());
    const uint64_t submits_from = count_step ? room->count_submits() : 0;

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    if (count_step) {
        room->note_step(ubatch.n_tokens, ggml_backend_sched_get_n_splits(sched.get()), gf_prev_copies,
                        room->count_submits() - submits_from);
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    if (!balloc->get_parents().empty()) {
        LLAMA_LOG_ERROR("%s: a token tree can only be decoded with a KV cache\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    if (!sched_reserve_nothrow()) {
        LLAMA_LOG_ERROR("%s: failed to reserve the compute buffers\n", __func__);
        return -2;
    }

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_nextn();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if ((model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch &                            ubatch,
                             const std::map<llama_seq_id, llama_sampler *> & samplers,
                             uint32_t                                        n_outputs_max_per_seq) {
    std::map<llama_seq_id, uint32_t> n_rows;

    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // a row beyond the chains of its sequence has no choice of a backend sampler
        const auto first = samplers.find(ubatch.seq_id[i][0]);
        if (first != samplers.end() &&
            ++n_rows[first->first] > llama_sampler_chain_n_rows_max(first->second, n_outputs_max_per_seq)) {
            return true;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

const char * llama_context::token_tree_refusal() const {
    const auto & hparams = model.hparams;

    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
        return "this is a draft context";
    }
    if (!cparams.causal_attn) {
        return "attention is not causal";
    }
    if (cparams.embeddings && cparams.pooling_type != LLAMA_POOLING_TYPE_NONE) {
        return "pooled embeddings would mix the branches of the tree";
    }
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        return "tensor split mode builds its own attention mask";
    }
    if (hparams.ple_ngram_size > 0 || hparams.indexer_kpool > 0) {
        return "this model reads the cache by position, where the branches of a tree overlap";
    }

    return nullptr;
}

bool llama_context::supports_token_tree() const {
    // M-RoPE: the positions of a token are its own, a tree repeats them
    return memory && memory->get_can_tree() && model.hparams.n_pos_per_embd() == 1 && !token_tree_refusal();
}

// the refusals of a batch with parent links that depend on the context, see llama_batch_ext_set_parent()
bool llama_context::check_token_trees(const llama_batch_allocr & balloc) const {
    const std::vector<int32_t> & parents = balloc.get_parents();

    if (parents.empty()) {
        return true;
    }

    const llama_batch & batch = balloc.get_batch();

    if (const char * reason = token_tree_refusal()) {
        LLAMA_LOG_ERROR("%s: a token tree is refused: %s\n", __func__, reason);
        return false;
    }

    // separate streams split a batch into equal chunks of its sequences
    const bool split_streams = !cparams.kv_unified && cparams.n_seq_max > 1;

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        const llama_seq_id seq_id = batch.seq_id[i][0];

        if (split_streams && seq_id != batch.seq_id[0][0]) {
            LLAMA_LOG_ERROR("%s: a batch with a token tree and several sequences needs a unified KV cache (-kvu)\n", __func__);
            return false;
        }

        const int32_t p = parents[i];

        if (p < 0) {
            continue;
        }

        if (p/(int32_t) cparams.n_ubatch != i/(int32_t) cparams.n_ubatch) {
            LLAMA_LOG_ERROR("%s: the token tree of sequence %d does not fit in one micro-batch of %u (entry %d, parent %d)\n",
                    __func__, seq_id, cparams.n_ubatch, i, p);
            return false;
        }

        // a backend sampler may keep a history of the sequence, which the branches of a tree do not share. Greedy
        // and top_k take from each row on its own and keep nothing
        const auto sampler = sampling.samplers.find(seq_id);
        if (sampler != sampling.samplers.end() && !llama_sampler_chain_is_per_row(sampler->second)) {
            LLAMA_LOG_ERROR("%s: a token tree is refused: sequence %d has a backend sampler\n", __func__, seq_id);
            return false;
        }
    }

    return true;
}

bool llama_context::seq_commit_path(llama_seq_id seq_id, llama_pos pos_next, int32_t leaf) {
    if (!memory || seq_id < 0 || seq_id >= (llama_seq_id) (cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max)) {
        return false;
    }

    if (leaf < 0) {
        return memory->seq_rm(seq_id, pos_next, -1);
    }

    return memory->seq_commit_path(seq_id, pos_next, leaf);
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    if (!check_token_trees(*balloc)) {
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    // n_outputs_max limits the whole batch, not one micro-batch
    if (n_outputs_all > cparams.n_outputs_max) {
        LLAMA_LOG_ERROR("%s: the batch asks for %u output rows, the context has room for n_outputs_max = %u\n",
                __func__, n_outputs_all, cparams.n_outputs_max);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    output_swaps.clear();
    embd_batch_idxs.clear();

    if (!sched_reserve_nothrow()) {
        LLAMA_LOG_ERROR("%s: failed to reserve the compute buffers\n", __func__);
        return -2;
    }

    // counted only once the reserve succeeded: a -2 here processed nothing
    n_queued_tokens += n_tokens_all;

    bool did_optimize = false;

    // handle any pending shifts/copies
    if (memory_update(false) == LLAMA_MEMORY_UPDATE_FAILED) {
        LLAMA_LOG_ERROR("%s: failed to update the memory\n", __func__);

        return -2;
    }

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        const auto update_res = memory_update(true);
                        if (update_res == LLAMA_MEMORY_UPDATE_FAILED) {
                            LLAMA_LOG_ERROR("%s: failed to update the memory\n", __func__);

                            return -2;
                        }
                        if (update_res == LLAMA_MEMORY_UPDATE_DONE) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        const bool check_batch =
            llama_is_check_batch(n_tokens_all, n_outputs_all, ubatch.n_tokens, ubatch.n_seqs_unq, cparams.causal_attn,
                                 cparams.embeddings, !balloc->get_parents().empty(), model.hparams.n_expert > 0);
        const bool draft_call =
            llama_is_draft_call(cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP, n_tokens_all, ubatch.n_seqs_unq);

        const llm_graph_result * res = nullptr;
        {
            const llama_check_batch_mark mark([this](bool on) { set_check_batch(on); }, check_batch || draft_call);

            // the decode room admits a check batch by its mark; a draft call is none
            const llama_check_batch_mark mark_room(
                [this](bool on) {
                    if (llama_kv_room * room = llama_context_kv_room(memory.get())) {
                        room->set_check_batch(on);
                    }
                },
                check_batch);

            res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);
        }

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 &&
            needs_raw_logits(ubatch, sampling.samplers, cparams.n_outputs_max_per_seq)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        } else if (logits.data && t_logits && !sampling.logits_unread.empty()) {
            std::fill_n(sampling.logits_unread.begin() + n_outputs_prev, n_outputs, 1);
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_nextn();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out   = hparams.n_embd_out();
    const auto n_embd_nextn = hparams.n_embd_nextn();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_nextn*n_outputs_max : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_nextn * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        // The output buffer's notify, between the old buffer's free and the allocation (§4.4 "Output buffer"), when
        // the buffer lands in the SYCL host buft whose SCRATCH zone the notify grows.
        if (sycl_host_hooks.notify_host_buffer_sizes && llama_context_dev_is_sycl(output_dev) &&
            buft == output_dev_host_buft) {
            ggml_backend_t sycl_dev0 = llama_context_sycl_backend_of(backends, model.devices[0].dev);
            if (sycl_dev0) {
                sycl_host_output_bytes = new_size;
                const bool grown       = sycl_host_hooks.notify_host_buffer_sizes(sycl_dev0, sycl_host_compute_bytes,
                                                                                  sycl_host_output_bytes);
                llama_context_sycl_notify_checked(grown, sycl_host_compute_bytes, sycl_host_output_bytes);
            }
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        sampling.logits_unread.assign(n_outputs_max, 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
        sampling.logits_unread.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    // decode() refuses more rows than n_outputs_max; a DFlash encoder pass returns up to n_batch of them
    GGML_ASSERT(n_outputs_max <= std::max(cparams.n_outputs_max, cparams.n_batch));

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();
    const uint64_t n_embd_nextn = model.hparams.n_embd_nextn();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_nextn; k++) {
                std::swap(embd_nextn.data[i0*n_embd_nextn + k], embd_nextn.data[i1*n_embd_nextn + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
            std::swap(sampling.logits_unread[i0],    sampling.logits_unread[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_nextn; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_nextn + k], embd_nextn.data[j*n_embd_nextn + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // the chains of every sampler, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) *
               llama_sampler_chain_n_rows_max(sampler, cparams.n_outputs_max_per_seq);
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    // a slot is empty until the first reserve fills it, and after a state reset that clears the results
    auto & res = gf_res_prev[n_outputs > 0];
    if (!res) {
        res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    return res.get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    sched_reserve_state state = member_reserve_state();
    return graph_reserve(state, n_tokens, n_seqs, n_outputs, mctx, split_only, sizes);
}

ggml_cgraph * llama_context::graph_reserve_shift(sched_reserve_state &  state,
                                                 const llama_kv_cache * kv,
                                                 size_t *               sizes) {
    GGML_ASSERT(kv != nullptr);

    ggml_backend_sched_reset(state.sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : state.gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    state.gf_res_prev_active = nullptr;

    auto * res = state.gf_res_reserve.get();

    res->reset();

    auto * gf = kv->build_graph_shift(res, this);

    GGML_ASSERT(sizes != nullptr);
    ggml_backend_sched_reserve_size(state.sched.get(), gf, sizes);

    return gf;
}

ggml_cgraph * llama_context::graph_reserve(sched_reserve_state &          state,
                                           uint32_t                       n_tokens,
                                           uint32_t                       n_seqs,
                                           uint32_t                       n_outputs,
                                           const llama_memory_context_i * mctx,
                                           bool                           split_only,
                                           size_t *                       sizes) {
    if (!measure_only) {
        LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    }
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        if (!measure_only) {
            LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
        }
    }

    ggml_backend_sched_reset(state.sched.get());

    // this reserve replaces the plan of the decode room, if there was one
    if (!state.measure) {
        kv_room_planned = false;
    }

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : state.gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    state.gf_res_prev_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = state.n_outputs;

    state.n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, state.cparams.n_outputs_max_per_seq);

    auto * res = state.gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(state.cparams.ctx_type),
                                      state.sched.get(), state.cparams, state.n_outputs);

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows.
    // A measure-only context skips it (its failure path logs); the context that runs the model checks its own graph.
    const bool has_hadamard = !model.hdmd.rot.empty() || !model.hdmd.inv.empty();
    if (!measure_only && !hadamard_verified && gf && has_hadamard) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    state.n_input_tensors = llama_graph_n_input_tensors(gf, !measure_only);
    state.n_outputs       = save_n_outputs;

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(state.sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(state.sched.get(), gf);
        }
    } else {
        // A MEASURE reserves on its own scheduler, which no plan scope or hold record covers; the context's own
        // scheduler goes through sched_reserve_graph, so the compute scope is open while its buffers are placed.
        const bool reserved = state.measure ? ggml_backend_sched_reserve(state.sched.get(), gf) : sched_reserve_graph(gf);
        if (!reserved) {
            GGML_ASSERT(!sizes);
            if (!measure_only) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
            }
            if (!state.measure && moe_cache) {
                moe_cache->borrow_invalidate();
            }
            return nullptr;
        }
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return graph_params(res, ubatch, mctx, gtype, sched.get(), cparams, n_outputs);
}

llm_graph_params llama_context::graph_params(llm_graph_result *             res,
                                             const llama_ubatch &           ubatch,
                                             const llama_memory_context_i * mctx,
                                             llm_graph_type                 gtype,
                                             ggml_backend_sched_t           sched_arg,
                                             const llama_cparams &          cparams_arg,
                                             uint32_t                       n_outputs_arg) const {
    return {
        /*.model         =*/ &model,
        /*.cparams       =*/ cparams_arg,
        /*.ubatch        =*/ ubatch,
        /*.gtype         =*/ gtype,
        /*.sched         =*/ sched_arg,
        /*.backend_cpu   =*/ backend_cpu,
        /*.cvec          =*/ cvec.get(),
        /*.loras         =*/ loras.get(),
        /*.mctx          =*/ mctx,
        /*.cross         =*/ &cross,
        /*.moe_cache     =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams_arg.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams_arg.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams_arg.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales      =*/ &model.w_scales,
        /*.samplers      =*/ sampling.samplers,
        /*.n_outputs     =*/ n_outputs_arg,
        /*.cb            =*/ graph_get_cb(sched_arg),
        /*.res           =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    static_cast<llama_context *>(user_data)->sched_graph_realloc_record(sched, gf, graph_size_changed);
}

void llama_context::sched_graph_realloc_record(ggml_backend_sched_t sched, ggml_cgraph * gf, bool graph_size_changed) {
    if (graph_size_changed) {
        n_reallocs_diff++;
    } else {
        n_reallocs_same++;
    }

    // a measure-only context logs nothing (test-sycl-measure-log-silence-source)
    if (!measure_only) {
        LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
                       __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
                       n_reallocs_same, n_reallocs_diff);
    }
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // with n_copies > 1, the scheduler shares one device copy across splits, so later passes would miss experts
    if (ggml_backend_sched_get_n_copies(lctx->sched.get()) > 1) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e && !lctx->moe_cache->upload_experts(src, dst, next*expert_size, (e - next)*expert_size)) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0 && !(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, size))) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    if (lctx->moe_cache) {
        lctx->moe_cache->flush_uploads(backend);
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb(ggml_backend_sched_t sched_arg) const {
    return [this, sched_arg](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched_arg, cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_layout : public llama_io_write_i {
public:
    bool layout_only() const override { return true; }

    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        size_written += size;
    }

    void write_tensor(ggml_tensor *, size_t, size_t) override {}

    size_t n_bytes() override { return size_written; }

    uint64_t hash = 14695981039346656037ULL; // FNV-1a
    size_t size_written = 0;
};

uint64_t llama_state_seq_compat_id(const llama_context * ctx) {
    const auto & model   = ctx->get_model();
    const auto & cparams = ctx->get_cparams();

    llama_io_write_layout io;
    const auto add = [&io](const auto & value) {
        io.write(&value, sizeof(value));
    };

    add((uint32_t) LLAMA_STATE_SEQ_VERSION);
    add(model.arch);
    add(cparams.ctx_type);
    add(cparams.n_rs_seq);
    add(cparams.causal_attn);
    add(cparams.rope_freq_base);
    add(cparams.rope_freq_scale);

    for (uint32_t il = 0; il < model.layers.size(); ++il) {
        if (!model.hparams.has_rope(il)) {
            continue;
        }
        const auto rp = model.get_rope_params(cparams, il);
        add(il);
        add(rp.n_rot);
        add(rp.n_offs);
        add(rp.type);
        add(rp.n_ctx_orig);
        add(rp.freq_base);
        add(rp.freq_scale);
        add(rp.ext_factor);
        add(rp.attn_factor);
        add(rp.beta_fast);
        add(rp.beta_slow);
        io.write_string(rp.factors ? ggml_get_name(rp.factors) : "");
    }

    if (const auto * memory = ctx->get_memory()) {
        memory->state_write(io, 0);
    }
    return io.hash;
}

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else if (!sched_child) {
        // the compute buffers shared with the parent context are counted by the parent
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_context::moe_cache_borrow_info(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_info(dev) : llama_test_moe_cache_borrow_info{};
}

size_t llama_context::moe_cache_borrow_size(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_size(dev) : 0;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    if (plan_caps) {
        GGML_ABORT(
            "training is not supported while a SYCL placement plan is active: ggml-opt would reallocate this "
            "context's planned scheduler outside its claim scope; llama.cpp-q64b");
    }

    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            if (res->inputs_failed()) {
                // ggml_opt_alloc has armed the optimizer for this graph and ggml-opt has no call that disarms it, and
                // opt_epoch returns void, so a ubatch without its inputs cannot be skipped
                GGML_ABORT("%s: a graph input could not be set; training cannot skip the ubatch", __func__);
            }
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.n_ubatch_auto               =*/ false, // fork-local (llama.cpp-nphx); see include/llama.h
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && llm_arch_forces_flash_attn_off(model->arch)) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

bool llama_can_share_kv_cells(const llama_context * ctx) {
    return ctx->can_share_kv_cells();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

uint32_t llama_n_spans_max(const llama_context * ctx) {
    return llm_graph_n_spans_max(ctx->get_cparams());
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    return ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

bool llama_supports_token_tree(const llama_context * ctx) {
    return ctx->supports_token_tree();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_commit_path(
        llama_context * ctx,
          llama_seq_id   seq_id,
             llama_pos   pos_next,
               int32_t   leaf) {
    return ctx && ctx->seq_commit_path(seq_id, pos_next, leaf);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

size_t llama_model_n_tensors(const struct llama_model * model) {
    return model->n_tensors();
}

llama_memory_breakdown llama_model_measure_memory_breakdown(const struct llama_model *          model,
                                                            const struct llama_context_params & params) {
    if (!model->no_alloc()) {
        throw std::runtime_error("only a model loaded with no_alloc is measured without a context");
    }
    const llama_hparams & hparams = model->hparams;

    // what the llama_context constructor sets of the fields a model's memory reads. n_rs_seq stays 0: a draft context,
    // the one this is for, keeps no partial rollback.
    llama_cparams cparams = {};
    cparams.ctx_type      = params.ctx_type;
    cparams.n_seq_max     = std::max(1u, params.n_seq_max);
    cparams.offload_kqv   = params.offload_kqv;
    cparams.flash_attn    = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.causal_attn   = params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED ?
                                hparams.causal_attn :
                                params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    llama_cparams_set_n_ctx(cparams, params, hparams);
    cparams.n_batch    = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;
    cparams.n_ubatch   = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);
    cparams.kv_unified = params.kv_unified || (model->arch == LLM_ARCH_HY_V4_FLASH && cparams.n_seq_max > 1);
    llama_cparams_set_sequence_layout(cparams);

    const llama_memory_params params_mem = {
        /*.type_k    =*/ params.type_k,
        /*.type_v    =*/ params.type_v,
        /*.swa_full  =*/ params.swa_full,
        /*.ctx_type  =*/ cparams.ctx_type,
        /*.mem_other =*/ nullptr,
        /*.no_alloc  =*/ true,
    };

    llama_memory_breakdown ret;
    for (const auto & [buft, size] : model->memory_breakdown()) {
        ret[buft].model = size;
    }
    // a memory that is the other context's cache (gemma4-assistant) takes its room there
    if (!model->memory_policy(params_mem, cparams).share) {
        const llama_memory_ptr memory(model->create_memory(params_mem, cparams));
        if (memory) {
            for (const auto & [buft, size] : memory->memory_breakdown()) {
                ret[buft].context += size;
            }
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_info(dev);
}

size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_size(dev);
}

bool llama_get_compute_shareable(const struct llama_context * ctx) {
    return ctx->sched_shareable();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
