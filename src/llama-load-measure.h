#pragma once

#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "llama-auto-ubatch.h"
#include "llama-context-tenant.h"
#include "llama-kv-cache.h"
#include "llama-n-ctx-hint.h"
#include "llama.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

// The load-time measure (zhcn design 2.10): one function that builds a transient measure-only
// llama_context over a placement, runs one MEASURE and returns, per device, the compute chunk sizes at
// the stage's cap, their total, the scheduler's split count and the cap it read. Its call sites are the
// load's three stages (ggml_sycl_measure_stage); there is never a second implementation.
//
// This header holds what a host test can run without a device: the plan-override guard and the dummy
// buffers a measure puts under the weights, both over plain function pointers and ggml-backend calls.
// The measure itself and the late check are in llama-context.cpp.

struct llama_model;
struct llama_measure_context_args;

// A model the load-time measure cannot measure, by name: a memory kind with no no_alloc form, an
// architecture that needs a second context, a model with an encoder graph. It is not a failure and not a
// refusal of the load: the measure returns it as `unsupported`, and the load goes on with one WARN that names it,
// and that stage reserves no compute term. Anything else a measure throws is a failure of the measure and refuses
// the load.
struct llama_measure_unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The two backend entry points the plan-override guard calls, taken together from one function so a
// missing one is a named refusal and an override can never be installed without its clear, and the query
// the measure asks before the guard.
struct llama_measure_override_procs {
    decltype(&ggml_backend_sycl_measure_plan_override_install_kv) install = nullptr;
    decltype(&ggml_backend_sycl_measure_plan_override_clear)      clear   = nullptr;
    // whether a plan is staged for the measure's stage; null leaves the install to answer
    decltype(&ggml_backend_sycl_measure_plan_staged)              staged  = nullptr;
};

// In a static build the backend's functions; under GGML_BACKEND_DL the entries found by name through
// the SYCL reg of `dev`. A backend that does not export one leaves it null.
llama_measure_override_procs llama_context_sycl_measure_override_procs(ggml_backend_dev_t dev);

#ifdef LLAMA_PRIVATE_TEST_OBJECTS
// The vehicle's build replaces the pair (null, null restores the backend's own).
void llama_context_sycl_measure_override_procs_override_for_testing(
    decltype(&ggml_backend_sycl_measure_plan_override_install_kv) install_fn,
    decltype(&ggml_backend_sycl_measure_plan_override_clear)      clear_fn);
#endif

// The plan override of one measure, as a scope. Its constructor installs, its destructor clears, and
// nothing else does. It is declared after the measure backends and the holder of the measure context
// and before the context is constructed, so the constructor's pipeline-parallel read and create_memory's
// KV read see it, and on every exit, a throw included, it clears first, then the context goes, then the
// backends.
//
// `kv_shape` is the measure context's KV shape (llama_load_measure_kv_shape): the backend re-fits the
// staged plan's KV residency for it, so the measure's KV sits where the context's will (llama.cpp-p6i0).
//
// A missing proc installs nothing and names itself; an install that answers false (a nest, no plan
// staged for the load, or a KV re-fit the backend refused) installs nothing and names itself. The
// measure then refuses by that name and never runs without the override.
class llama_measure_plan_override {
  public:
    llama_measure_plan_override(const llama_measure_override_procs &      procs,
                                uint64_t                                  load_txn,
                                enum ggml_sycl_measure_stage              stage,
                                const struct ggml_sycl_measure_kv_shape * kv_shape) :
        clear_fn(procs.clear) {
        if (procs.install == nullptr || procs.clear == nullptr) {
            failure_text = "plan override proc missing";
            return;
        }
        if (!procs.install(load_txn, stage, kv_shape)) {
            // The backend refuses for a nest, for no plan staged at this stage, or for a KV re-fit
            // that does not fit; its own error line names which.
            failure_text = "plan override refused";
            return;
        }
        installed_ = true;
    }

    ~llama_measure_plan_override() {
        if (installed_) {
            clear_fn();
        }
    }

    llama_measure_plan_override(const llama_measure_plan_override &)             = delete;
    llama_measure_plan_override & operator=(const llama_measure_plan_override &) = delete;

    bool installed() const { return installed_; }

    // null when the override is installed, else why it is not
    const char * failure() const { return failure_text; }

  private:
    decltype(&ggml_backend_sycl_measure_plan_override_clear) clear_fn     = nullptr;
    const char *                                             failure_text = nullptr;
    bool                                                     installed_   = false;
};

// One ggml context of the weights and the buffer type its tensors will live in.
struct llama_measure_dummy_entry {
    ggml_backend_buffer_type_t buft = nullptr;
    ggml_context *             ctx  = nullptr;
};

// The weights' stand-ins for one measure: a size-0 buffer of each entry's buffer type, marked as
// holding weights, set as the buffer of every tensor of that entry's context that has none. The
// scheduler then pins a weight-consuming op to the weight's backend and starts a new split for an
// incompatible weight, as it does for the real buffers.
//
// Its destructor, on every exit, nulls the buffer of each tensor it set, then frees the buffers: a
// tensor that kept a dummy would trip ggml_backend_tensor_alloc's `buffer == NULL` assertion at the
// real allocation. A tensor that already had a buffer is left alone and left set.
class llama_measure_dummy_scope {
  public:
    explicit llama_measure_dummy_scope(const std::vector<llama_measure_dummy_entry> & entries) {
        for (const auto & e : entries) {
            if (e.buft == nullptr || e.ctx == nullptr || ggml_get_first_tensor(e.ctx) == nullptr) {
                continue;
            }
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(e.buft, /*size =*/0);
            if (buf == nullptr) {
                failed_ = true;
                continue;
            }
            bufs_.push_back(buf);
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (ggml_tensor * t = ggml_get_first_tensor(e.ctx); t != nullptr; t = ggml_get_next_tensor(e.ctx, t)) {
                if (t->buffer == nullptr) {
                    t->buffer = buf;
                    set_.push_back(t);
                }
            }
        }
    }

    ~llama_measure_dummy_scope() {
        for (ggml_tensor * t : set_) {
            t->buffer = nullptr;
        }
        for (ggml_backend_buffer_t buf : bufs_) {
            ggml_backend_buffer_free(buf);
        }
    }

    llama_measure_dummy_scope(const llama_measure_dummy_scope &)             = delete;
    llama_measure_dummy_scope & operator=(const llama_measure_dummy_scope &) = delete;

    // a buffer type refused its size-0 buffer: the measure would see a weight with no buffer
    bool failed() const { return failed_; }

    size_t n_buffers() const { return bufs_.size(); }

  private:
    std::vector<ggml_backend_buffer_t> bufs_;
    std::vector<ggml_tensor *>         set_;
    bool                               failed_ = false;
};

// The text of every refusal of a load-time measure, in one place:
//   [LOAD-PLAN] compute-slot measure failed at <probe|admitted|late> on device %d: <reason> (refused)
inline const char * llama_load_measure_stage_name(enum ggml_sycl_measure_stage stage) {
    switch (stage) {
        case GGML_SYCL_MEASURE_STAGE_PROBE:
            return "probe";
        case GGML_SYCL_MEASURE_STAGE_CANDIDATE_B:
            return "admitted";
        case GGML_SYCL_MEASURE_STAGE_CANDIDATE_C:
            return "late";
    }
    return "unknown";
}

inline std::string llama_load_measure_refusal_text(enum ggml_sycl_measure_stage stage,
                                                   int                          device,
                                                   const std::string &          reason) {
    return std::string("[LOAD-PLAN] compute-slot measure failed at ") + llama_load_measure_stage_name(stage) +
           " on device " + std::to_string(device) + ": " + reason + " (refused)";
}

// Why the measure at `stage` has no plan to run over, or null when it has one or the backend cannot say. A load the
// early pass did not plan (a model built in memory, a no_alloc load, the VRAM arena off) has no probe plan, and the
// install would refuse it; the stage is skipped instead, and the compute slot is not planned at load.
inline const char * llama_load_measure_plan_absent(const llama_measure_override_procs & procs,
                                                   uint64_t                             load_txn,
                                                   enum ggml_sycl_measure_stage         stage) {
    if (procs.staged == nullptr || procs.staged(load_txn, stage)) {
        return nullptr;
    }
    return "no placement plan is staged for this load at this stage, so there is nothing to measure";
}

// The KV shape of a measure context built with `params`, which the plan override's KV re-fit sizes for
// (llama.cpp-p6i0). Every field is the params' own, so the re-fit and the context agree.
inline struct ggml_sycl_measure_kv_shape llama_load_measure_kv_shape(const llama_context_params & params) {
    struct ggml_sycl_measure_kv_shape shape;
    shape.n_ctx      = params.n_ctx;
    shape.n_ubatch   = params.n_ubatch;
    shape.n_seq_max  = params.n_seq_max;
    shape.kv_unified = params.kv_unified;
    shape.swa_full   = params.swa_full;
    shape.type_k     = (uint8_t) params.type_k;
    shape.type_v     = (uint8_t) params.type_v;
    return shape;
}

// The n_ctx a load-time measure runs at before the context's padding: the caller's, or the training context for 0.
// The shape resolver below reads it, and the measure's params, the reservation and the record read the shape, so the
// n_ctx a term is reserved and recorded at is the one it was measured at, and never 0 while the training context is
// known.
inline uint32_t llama_load_measure_n_ctx(uint32_t n_ctx, uint32_t n_ctx_train) {
    return n_ctx != 0 ? n_ctx : n_ctx_train;
}

// The shape a load-time measure runs at, from the hints the caller gave the load (llama_model_params::n_ctx_hint
// and n_ubatch_hint): the context and micro-batch a real llama_context reports for the same request. The context is
// the caller's when the hint names one (llama_n_ctx_hint_resolve, the one place the hint is resolved), or the
// training context when the caller names none or gives no hint; either way it is padded to 256 as llama_context pads
// it. The micro-batch is the caller's, or the auto ladder's bottom rung for none, the rung a MoE model's auto pick
// stays at; it is clamped to the unpadded context, because llama_context clamps a causal micro-batch to its context
// before it pads that context. A training context of 0 with no hint clamps nothing. The resolver exists so that the
// measure's params, the reservation, the record and the micro-batch the backend credits the term at can share one
// shape.
struct llama_load_measure_shape {
    uint32_t                n_ctx    = 0;
    uint32_t                n_ubatch = 0;
    enum llama_context_type ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;  // MTP: the draft context beside the target
    // the caller's rollback sequences; a recurrent or hybrid state holds a copy per sequence for each
    uint32_t                n_rs_seq = 0;
    // K and V of the measure context: NVFP4 when the caller hinted it (LLAMA_KV_HINT_NVFP4), else F16, the size the
    // planner counts every other type at
    enum ggml_type          type_kv  = GGML_TYPE_F16;
};

inline llama_load_measure_shape llama_load_measure_shape_resolve(
    uint32_t                n_ctx_hint,
    uint32_t                n_ubatch_hint,
    uint32_t                n_ctx_train,
    uint32_t                n_rs_seq_hint = 0,
    enum llama_context_type ctx_type_hint = LLAMA_CONTEXT_TYPE_DEFAULT,
    uint32_t                kv_hint       = 0) {
    const llama_n_ctx_hint_resolution resolved = llama_n_ctx_hint_resolve(n_ctx_hint, n_ctx_train);
    const bool                        named    = resolved.n_ctx_context != 0 && !resolved.is_default;
    const uint32_t                    n_ctx    = llama_load_measure_n_ctx(named ? n_ctx_hint : 0, n_ctx_train);
    const uint32_t                    n_ubatch = n_ubatch_hint != 0 ? n_ubatch_hint : llama_auto_ubatch_ladder[0];

    llama_load_measure_shape shape;
    shape.n_ctx    = GGML_PAD(n_ctx, 256);
    shape.n_ubatch = n_ctx != 0 ? std::min(n_ubatch, n_ctx) : n_ubatch;
    shape.ctx_type = ctx_type_hint;
    shape.n_rs_seq = n_rs_seq_hint;
    shape.type_kv  = (kv_hint & LLAMA_KV_HINT_NVFP4) != 0 ? GGML_TYPE_NVFP4 : GGML_TYPE_F16;
    return shape;
}

// The params of a load-time measure: the shape resolved from the caller's hints (llama_load_measure_shape_resolve),
// every other parameter the default. n_batch is raised to n_ubatch, as a real context would need, so the measure
// context does not clamp the micro-batch it was given. Where the caller names no micro-batch the shape holds the
// ladder's bottom rung; a dense model's auto pick then climbs above it, to 2048 at the default n_batch, into whatever
// room the zones have left, and that larger buffer is not reserved.
inline llama_context_params llama_load_measure_context_params(const llama_load_measure_shape & shape) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx                = shape.n_ctx;
    params.n_ubatch             = shape.n_ubatch;
    params.n_batch              = std::max(params.n_batch, params.n_ubatch);
    params.ctx_type             = shape.ctx_type;
    params.n_rs_seq             = shape.n_rs_seq;
    params.type_k               = shape.type_kv;
    params.type_v               = shape.type_kv;
    return params;
}

// The measured compute term of one device buft (or of the host buft, `host`): the chunk cap the
// scope answered, each chunk's planned size, and their total.
struct llama_load_measure_device {
    int32_t             device = -1;  // the post-selector SYCL device index; -1 for the host buft
    bool                host   = false;
    std::vector<size_t> chunk_bytes;  // llama_measure_peak_per_chunk(): the peak of each gallocr chunk
    size_t              total = 0;    // llama_measure_peak_total(chunk_bytes)
    size_t              cap   = 0;    // the largest chunk the scope allowed
    // A device only: the context memory the measure placed on this device's plain buffer type (a hybrid or recurrent
    // model's state). The real context allocates it in the RUNTIME zone before the compute buffer (llama.cpp-p6i0).
    size_t              state_bytes = 0;
    // The contexts whose chunks are in this term: the target, and the draft of an MTP head when it is counted. Each
    // draws its own dense scratch from the RUNTIME zone, so the reservation plans one share for each.
    uint32_t            contexts    = 1;
    // The device rows of an MTP head's h_nextn (llama_h_nextn_dev_bytes), on the device the target allocates them on,
    // when the draft context is counted; 0 elsewhere. The load plans them beside the compute term.
    size_t              nextn_dev_bytes = 0;
};

// The rows of the h_nextn device buffer of a context with this batch and these sequences: one for each token of a batch
// and one for each sequence.
inline uint32_t llama_h_nextn_dev_rows(uint32_t n_batch, uint32_t n_seq_max) {
    return n_batch + n_seq_max;
}

// The bytes of that buffer on a buffer type of this alignment.
inline size_t llama_h_nextn_dev_bytes(uint32_t n_embd_nextn, uint32_t n_batch, uint32_t n_seq_max, size_t alignment) {
    const size_t bytes = size_t(n_embd_nextn) * llama_h_nextn_dev_rows(n_batch, n_seq_max) * sizeof(float);
    return GGML_PAD(bytes, alignment);
}

// The h_nextn device bytes of the context the caller is about to create, from its hints (0 = the context default) and
// the measure's context size, which bounds the batch as the context does.
inline size_t llama_load_measure_nextn_dev_bytes(uint32_t n_embd_nextn,
                                                 uint32_t n_batch_hint,
                                                 uint32_t n_seq_max_hint,
                                                 uint32_t n_ctx,
                                                 size_t   alignment) {
    const llama_context_params defaults  = llama_context_default_params();
    uint32_t                   n_batch   = n_batch_hint != 0 ? n_batch_hint : defaults.n_batch;
    const uint32_t             n_seq_max = std::max(1u, n_seq_max_hint != 0 ? n_seq_max_hint : defaults.n_seq_max);
    if (n_ctx != 0) {
        n_batch = std::min(n_batch, n_ctx);
    }
    return llama_h_nextn_dev_bytes(n_embd_nextn, n_batch, n_seq_max, alignment);
}

// The reservation's door for one measured device (llama.cpp-p6i0): its per-chunk peaks, at the n_ctx it was
// measured at.
inline bool llama_sycl_l4_reserve_compute_term(const llama_sycl_l4_procs &       procs,
                                               struct ggml_sycl_load_txn         txn,
                                               const llama_load_measure_device & d,
                                               uint32_t                          n_ctx) {
    return llama_sycl_l4_reserve_compute_term(procs, txn, d.device, d.chunk_bytes, n_ctx, d.contexts,
                                              d.nextn_dev_bytes);
}

struct llama_load_measure_result {
    bool                                   ok          = false;
    // !ok because the stage cannot be measured (a model the measure cannot walk, or no plan staged); the load goes
    // on with a WARN
    bool                                   unsupported = false;
    std::string                            refusal;       // the named refusal when !ok
    std::vector<llama_load_measure_device> devices;
    int                                    n_splits = 0;  // the most splits any measured graph took
    llama_kv_residency_tally               kv;            // the KV residency of the caches the measure built
    // llama.cpp-p6i0 (the compute trace): the measure's per-buffer-type, per-graph chunk peaks and splits, its
    // shape and its KV residency, as INFO lines. The measure-only context is quiet while it lives, so
    // llama_load_measure prints them once the context is gone.
    std::vector<std::string>               trace;
    // why a loaded draft head's context is missing from `devices`; empty when it is counted or there is none
    std::string                            draft_uncounted;
};

// A load that carries an MTP head (llama_model_params::load_mtp) is followed by a second context, the draft, with
// its own compute buffer (and state) beside the target's. Measures it through `measure` at the target's shape and
// appends its chunks and totals to the target's per device. The target's KV residency stays the answer. A draft the
// measure cannot take leaves the target's term as it is and says why in `draft_uncounted`. A `shape` of type MTP
// (llama_model_params::ctx_type_hint) says that the context `measured` holds is the draft itself, so no second one
// is measured. In both cases `nextn_bytes`, the h_nextn rows the target will draw, go on `nextn_device`.
template <typename measure_fn>
inline void llama_load_measure_count_draft(llama_load_measure_result & measured,
                                           bool                        load_mtp,
                                           uint32_t                    n_layer_nextn,
                                           llama_load_measure_shape    shape,
                                           measure_fn &&               measure,
                                           int32_t                     nextn_device = -1,
                                           size_t                      nextn_bytes  = 0) {
    if (!load_mtp || n_layer_nextn == 0 || !measured.ok || measured.devices.empty()) {
        return;
    }
    if (shape.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        shape.ctx_type                        = LLAMA_CONTEXT_TYPE_MTP;
        shape.n_rs_seq                        = 0;  // as the draft context is created (common_speculative_init)
        shape.type_kv                         = GGML_TYPE_F16;  // the draft has KV types of its own, F16 by default
        const llama_load_measure_result draft = measure(shape);
        if (!draft.ok) {
            measured.draft_uncounted = draft.refusal;
            return;
        }
        for (const auto & d : draft.devices) {
            llama_load_measure_device * mine = nullptr;
            for (auto & m : measured.devices) {
                if (m.device == d.device && m.host == d.host) {
                    mine = &m;
                }
            }
            if (mine == nullptr) {
                measured.devices.push_back(d);
                continue;
            }
            mine->chunk_bytes.insert(mine->chunk_bytes.end(), d.chunk_bytes.begin(), d.chunk_bytes.end());
            mine->total += d.total;
            mine->state_bytes += d.state_bytes;
            mine->contexts += 1;
            mine->cap = d.cap > mine->cap ? d.cap : mine->cap;
        }
        measured.n_splits = draft.n_splits > measured.n_splits ? draft.n_splits : measured.n_splits;
        measured.trace.insert(measured.trace.end(), draft.trace.begin(), draft.trace.end());
    }
    for (auto & m : measured.devices) {
        if (!m.host && m.device == nextn_device) {
            m.nextn_dev_bytes = nextn_bytes;
        }
    }
}

// Whether a context of this model cannot be built without a second context to read from: the gemma4 assistant
// shares its target's KV cache, and an EAGLE3 or DFLASH draft without its own embedding or output tensors
// borrows the target's. The context constructor and the measure's unsupported reason both ask this.
bool llama_model_needs_ctx_other(const llama_model & model);

// Why this model cannot be measured by a measure-only context, or "": an encoder graph is not walked, and
// an architecture that needs ctx_other has none to read. (A memory kind with no no_alloc form is named by
// create_memory, which throws llama_measure_unsupported for it.)
std::string llama_measure_unsupported_reason(const llama_model & model);

// The measure over a caller-built set of backends. The backends are in `args` until the context's
// constructor takes them (a model refused by shape never gets that far, and the caller keeps them); from
// then on the context owns them and frees them with itself. The plan override (installed before the context
// is constructed) is declared after the context's holder, so on a normal exit it clears first and the
// context, backends included, goes after; on a throw from the constructor the context has already unwound
// and the override clears next. A throw from the constructor, a status that is not OK and a missing proc
// come back as the one refusal text; a llama_measure_unsupported, and a stage with no placement plan staged for
// this load, come back as `unsupported`.
llama_load_measure_result llama_load_measure_run(const llama_model &                  model,
                                                 llama_measure_context_args &         args,
                                                 const llama_measure_override_procs & procs,
                                                 const llama_load_measure_shape &     shape,
                                                 uint64_t                             load_txn,
                                                 enum ggml_sycl_measure_stage         stage,
                                                 int                                  first_device);

// The measure at `stage` for the load `load_txn`, over `model`'s placement (the plan override names the
// plan; the model's dev_layer and weight buffers are what the placement is). A model with no SYCL device
// measures nothing and is ok with no devices.
llama_load_measure_result llama_load_measure(const llama_model &              model,
                                             const llama_load_measure_shape & shape,
                                             uint64_t                         load_txn,
                                             enum ggml_sycl_measure_stage     stage);

// What the backend said of each device's term at the late stage, and what the load does with it.
struct llama_late_check_result {
    std::string          refusal;  // non-empty: the load is refused, by this named text
    // non-empty: the stage cannot be measured (a model the measure cannot walk, or no plan staged); the load goes
    // on with a WARN
    std::string          unsupported;
    uint32_t             n_ubatch = 0;  // the measure's ubatch, for the text of a miss
    std::vector<int32_t> not_recorded;  // devices with no early term to compare: NOT a pass
    // the measured compute term c(P) of each not_recorded device, in the same order: what the late measure found,
    // printed so a load can be read against the real compute buffer even though nothing was compared
    std::vector<size_t>  not_recorded_bytes;
    // devices whose late state had no state term to compare (llama.cpp-p6i0), and that state, in the same order
    std::vector<int32_t> state_not_recorded;
    std::vector<size_t>  state_not_recorded_bytes;
};

// The WARN the loader prints for a device the backend recorded nothing for: nothing was compared, which is
// not a pass. `measured_bytes` is the late measure's c(P) term for that device, in MiB with one decimal.
inline std::string llama_late_check_not_recorded_text(int32_t device, uint32_t n_ubatch, size_t measured_bytes) {
    char mib[32];
    std::snprintf(mib, sizeof(mib), "%.1f", measured_bytes / 1024.0 / 1024.0);
    return "[LOAD-PLAN] late check on device " + std::to_string(device) +
           ": no early compute term was recorded for this load, nothing was compared (ubatch " +
           std::to_string(n_ubatch) + "; measured compute term " + mib + " MiB on device " + std::to_string(device) +
           ")";
}

// The WARN the loader prints for a device whose late state had no state term to compare (llama.cpp-p6i0): that state
// is allocated in the RUNTIME zone with nothing reserved for it, the defect the state term exists to prevent.
inline std::string llama_late_check_state_not_recorded_text(int32_t device, size_t measured_bytes) {
    char mib[32];
    std::snprintf(mib, sizeof(mib), "%.1f", measured_bytes / 1024.0 / 1024.0);
    return "[LOAD-PLAN] late state check on device " + std::to_string(device) +
           ": no state term was recorded for this load, nothing was compared (measured state " + mib +
           " MiB on device " + std::to_string(device) + "; it is allocated in the RUNTIME zone unplanned)";
}

// The context-init comparison of one SYCL device's recurrent state with the load's planned state term
// (llama.cpp-p6i0). Every load-time measure runs at n_seq_max 1, the only shape a load sees, so a context with more
// sequences allocates more state than the term holds, RUNTIME-first and before the compute buffer, and the excess
// draws down the compute term. -np is a normal user option: the context is kept as asked and this is a WARN, never a
// refusal. The comparison is exact (one byte over warns). A planned term of 0 means the load measured or reserved no
// state at all (a model the measure cannot run, a backend without the load procs, or a declined reservation), so that
// case has its own line, which does not blame the n_seq_max 1 measure. Empty when the state fits the term.
inline std::string llama_context_state_excess_text(int32_t  device,
                                                   uint32_t n_seq_max,
                                                   uint64_t planned_bytes,
                                                   uint64_t real_bytes) {
    if (real_bytes <= planned_bytes) {
        return {};
    }
    char real_mib[32];
    char planned_mib[32];
    char excess_mib[32];
    std::snprintf(real_mib, sizeof(real_mib), "%.1f", real_bytes / 1024.0 / 1024.0);
    if (planned_bytes == 0) {
        return "[LOAD-PLAN] state term not planned on device " + std::to_string(device) + ": this context holds " +
               real_mib + " MiB of recurrent state at n_seq_max " + std::to_string(n_seq_max) +
               " and the load planned no state term (it was not measured, or no state term was reserved), so all of "
               "it is allocated in the RUNTIME zone unplanned and draws down the compute term. The context is kept "
               "as asked";
    }
    std::snprintf(planned_mib, sizeof(planned_mib), "%.1f", planned_bytes / 1024.0 / 1024.0);
    std::snprintf(excess_mib, sizeof(excess_mib), "%.1f", (real_bytes - planned_bytes) / 1024.0 / 1024.0);
    return "[LOAD-PLAN] state term exceeded on device " + std::to_string(device) + ": this context holds " + real_mib +
           " MiB of recurrent state at n_seq_max " + std::to_string(n_seq_max) + ", the load planned " + planned_mib +
           " MiB (measured at n_seq_max 1, the only shape a load sees); the " + excess_mib +
           " MiB excess is allocated in the RUNTIME zone unplanned and draws down the compute term, so a compute "
           "buffer chunk can land outside RUNTIME (zone=raw). The context is kept as asked";
}

// Folds the measured devices through the backend's late check. A device the backend recorded nothing for
// stays in `not_recorded`; it is never read as EQUAL. The first REFUSED ends the fold with the named refusal
// (the backend has logged its own canonical line). The host tier is skipped: the backend's entry point takes a
// SYCL device index, and no host term is recorded at the early stage today. That skip is of the late
// COMPARISON only. A host-tier refusal can still occur at every stage, probe and admitted included, but
// inside the measure, not in a comparison: the CPU backend's host compute buft (or its activation twin) has
// no refusal source and its chunk cap is the per-process constant, while its chunk plan is refused like any
// buft's when the peaks need more chunks than allowed, and that comes back as the measure's own failure
// naming the stage. (SYCL_CpuOffloadCompute does refuse under a plan scope, by design.) The refusal text's
// device field is the first SYCL device's, so a host-tier refusal reads "on device N" while its reason names
// SYCL_Host or SYCL_CpuActivation, whichever is the compute buft. The probe and admitted stages skip the host tier
// the same way (llama_load_probe_bound, llama_admitted_check_fold): no host term is reserved or recorded.
//
// A device whose late measure placed recurrent state on it (llama.cpp-p6i0) then has that state checked against the
// state term under its own name, never against c(P): REFUSED ends the fold by name, NOT_RECORDED lists the device in
// `state_not_recorded`. A device whose late state is zero is not asked, so a state that left a device entirely (its
// layers moved to the CPU at the dev_layer sync) gives no shrink WARN; its reservation stands, as a shrink's does.
inline llama_late_check_result llama_late_check_fold(const llama_sycl_l4_procs &                    procs,
                                                     struct ggml_sycl_load_txn                      txn,
                                                     const std::vector<llama_load_measure_device> & devices,
                                                     uint32_t                                       n_ubatch) {
    llama_late_check_result out;
    out.n_ubatch = n_ubatch;
    for (const auto & d : devices) {
        if (d.host) {
            continue;
        }
        switch (llama_sycl_l4_late_check(procs, txn, d.device, d.total)) {
            case GGML_SYCL_LATE_CHECK_EQUAL:
            case GGML_SYCL_LATE_CHECK_SHRINK_ADMITTED:
                break;
            case GGML_SYCL_LATE_CHECK_REFUSED:
                out.refusal =
                    llama_load_measure_refusal_text(GGML_SYCL_MEASURE_STAGE_CANDIDATE_C, d.device,
                                                    "the final placement needs more compute than the admitted term");
                return out;
            case GGML_SYCL_LATE_CHECK_NOT_RECORDED:
                out.not_recorded.push_back(d.device);
                out.not_recorded_bytes.push_back(d.total);
                break;
        }
        if (d.state_bytes == 0) {
            continue;
        }
        switch (llama_sycl_l4_late_check_state(procs, txn, d.device, d.state_bytes)) {
            case GGML_SYCL_LATE_CHECK_EQUAL:
            case GGML_SYCL_LATE_CHECK_SHRINK_ADMITTED:
                break;
            case GGML_SYCL_LATE_CHECK_REFUSED:
                out.refusal = llama_load_measure_refusal_text(
                    GGML_SYCL_MEASURE_STAGE_CANDIDATE_C, d.device,
                    "the final placement needs more recurrent state than the reserved state term");
                return out;
            case GGML_SYCL_LATE_CHECK_NOT_RECORDED:
                out.state_not_recorded.push_back(d.device);
                out.state_not_recorded_bytes.push_back(d.state_bytes);
                break;
        }
    }
    return out;
}

// The probe measure (stage (a), llama.cpp-p6i0): after create_tensor and before the late plan packs the
// weights, measure the probe placement's compute term C-hat over the weights' stand-ins and hand each SYCL
// device's chunks to the backend, which reserves them as a planned RUNTIME term so the pack leaves room for the
// compute buffer. A device the backend does not reserve for (it says why at WARN) keeps its compute buffer
// unplanned. Inert, like the late check, unless the backend exports the L4 entry points and both load terms.
struct llama_load_probe_result {
    std::string                            refusal;  // non-empty: the measure failed, by this named text
    // non-empty: the stage cannot be measured (a model the measure cannot walk, or no plan staged); the load goes
    // on with a WARN
    std::string                            unsupported;
    bool                                   measured = false;
    std::vector<llama_load_measure_device> devices;           // C-hat per device when measured
    std::vector<int32_t>                   compute_declined;  // SYCL devices whose compute term the backend declined
    std::vector<int32_t>                   state_reserved;    // SYCL devices whose state term the backend reserved
    llama_kv_residency_tally               kv;                // the probe measure's KV residency (the admitted fold's)
};

// The probe's reservations (llama.cpp-p6i0), per measured SYCL device and in order: its state term first, when the
// measure placed context memory on its plain buffer type, then its compute term. The state goes first because the real
// context allocates it in the RUNTIME zone before the compute buffer: a compute term reserved without it is drawn down
// by the state, and the buffer's last chunk lands outside the arena (Qwen3.8 on the B70). A device whose state the
// backend declines is declined whole and is not offered its compute term. One whose compute term is declined keeps
// its state term, which is real memory either way, so the two outcomes are kept apart: the admitted stage records and
// the late stage checks a reserved state whatever its compute term did. The host tier reserves nothing.
struct llama_load_probe_reservations {
    std::vector<int32_t> compute_declined;  // SYCL devices whose compute term the backend did not reserve
    std::vector<int32_t> state_reserved;    // SYCL devices whose state term the backend reserved
};

inline llama_load_probe_reservations llama_load_probe_reserve(const llama_sycl_l4_procs &                    procs,
                                                              struct ggml_sycl_load_txn                      txn,
                                                              const std::vector<llama_load_measure_device> & devices,
                                                              uint32_t                                       n_ctx) {
    llama_load_probe_reservations out;
    for (const llama_load_measure_device & d : devices) {
        if (d.host) {
            continue;
        }
        if (d.state_bytes != 0) {
            if (!llama_sycl_l4_reserve_state_term(procs, txn, d.device, d.state_bytes)) {
                out.compute_declined.push_back(d.device);
                continue;
            }
            out.state_reserved.push_back(d.device);
        }
        // false: the backend said why at WARN, and this device's compute buffer stays unplanned
        if (!llama_sycl_l4_reserve_compute_term(procs, txn, d, n_ctx)) {
            out.compute_declined.push_back(d.device);
        }
    }
    return out;
}

// One SYCL device's total memory, by the post-selector device index the measure reports.
struct llama_load_device_capacity {
    int32_t  device;
    uint64_t total_bytes;  // 0 = unknown: the device is not judged
};

// A measured compute term larger than its device's total memory can never be reserved, whatever the placement: the
// load is refused by this text before any reservation. Empty when every device can hold its term or cannot be judged.
// The comparison is against the total, never the free memory, which reads low after a device context is destroyed.
// A term below the total can still be more than the zones can give; the backend's zone sizing answers that.
inline std::string llama_load_probe_unfundable_text(const std::vector<llama_load_measure_device> &  devices,
                                                    const std::vector<llama_load_device_capacity> & capacities,
                                                    uint32_t                                        n_ctx) {
    const double mib = 1024.0 * 1024.0;
    for (const llama_load_measure_device & d : devices) {
        if (d.host) {
            continue;
        }
        for (const llama_load_device_capacity & c : capacities) {
            if (c.device != d.device || c.total_bytes == 0 || d.total <= c.total_bytes) {
                continue;
            }
            char text[512];
            snprintf(text, sizeof(text),
                     "[LOAD-PLAN] load refused: the compute buffer measured at n_ctx %u needs %.1f MiB on SYCL device "
                     "%d, and that device has %.1f MiB in total; request a context that fits with -c (with no -c the "
                     "context is the model's training context)",
                     n_ctx, d.total / mib, (int) d.device, c.total_bytes / mib);
            return text;
        }
    }
    return {};
}

llama_load_probe_result llama_load_probe_bound(const llama_model &                            model,
                                               const llama_load_measure_shape &               shape,
                                               struct ggml_sycl_load_txn                      txn,
                                               const std::vector<llama_measure_dummy_entry> & weights);

// The admitted check (stage (b), llama.cpp-p6i0): c(P), measured at the admitted placement after the late plan
// packed the weights, against the probe bound C-hat the pack reserved room for. Both are sized in the reservation's
// units (ggml_backend_sycl_load_compute_term_bytes: each chunk at the RUNTIME allocator's grain, summed), so the
// comparison is the one the reservation can honour, not one between raw sums. c(P) <= C-hat is admitted and c(P),
// never C-hat, is what the ledger records for the late check to compare; c(P) > C-hat, a device with no probe bound,
// or a term the backend cannot size refuses the load by name.
//
// The one exception is the KV-residency delta. The probe re-fits the KV residency for the room the zones leave
// before the term is carved; the admitted measure re-fits it after RUNTIME grew by the term and the late plan packed
// the weights. Neither room is guaranteed larger, so KV layers can move between device, host and CPU from one measure
// to the other, and the compute graph moves with them: C-hat does not bound c(P) then, and no monotone bound exists
// (a graph's peak is not monotone in placement; GPT-OSS on the B50 moved two KV layers to the host and c(P) stayed
// equal). So c(P) > C-hat with a residency that moved is admitted, its excess in the reservation's units named on the
// term (`kv_excess`) for the loader's WARN, and c(P) is recorded as usual. The excess is not reserved: the arena is
// already packed, and that part of the compute buffer can land outside the RUNTIME zone, as every byte of it did
// before the reservation existed. With an unmoved residency the growth is a planning defect and still refuses.
//
// A device whose compute term the backend declined (`compute_declined`) has no reservation to compare with: it is
// listed, not compared and not recorded, so its compute buffer stays unplanned and its late check answers
// NOT_RECORDED, as before the reservation existed. Its state is judged apart: a state the backend reserved
// (`state_reserved`) is marked on the term, recorded and late-checked whatever the compute term did. The host tier is
// skipped, as in the late fold.
struct llama_admitted_term {
    int32_t device         = -1;
    bool    reserved       = true;   // false: the backend declined the compute term; neither compared nor recorded
    size_t  probe_term     = 0;      // C-hat in the reservation's units: the room the pack left
    size_t  admitted_term  = 0;      // c(P) in the reservation's units, compared with probe_term
    size_t  admitted_bytes = 0;      // c(P) as the measure's total: what the ledger records and the late check compares
    size_t  kv_excess      = 0;      // admitted_term - probe_term, admitted because the KV residency moved; unreserved
    size_t  state_bytes    = 0;      // the probe's state, the one the reservation holds: recorded under its own name
    bool    state_reserved = false;  // the backend reserved state_bytes as this device's state term
    bool    state_recorded = false;  // the backend recorded state_bytes as this device's state term
};

struct llama_admitted_check_result {
    std::string                      refusal;  // non-empty: the load is refused, by this named text
    // non-empty: the stage cannot be measured (a model the measure cannot walk, or no plan staged); the load goes
    // on with a WARN
    std::string                      unsupported;
    std::vector<llama_admitted_term> terms;                 // one per SYCL device, when admitted
    uint32_t                         n_ctx            = 0;  // the n_ctx and ubatch the measure ran at
    uint32_t                         n_ubatch         = 0;
    size_t                           n_recorded       = 0;  // the terms the backend recorded
    size_t                           n_state_recorded = 0;  // the state terms the backend recorded
    llama_kv_residency_tally         probe_kv;              // the KV residency each measure saw
    llama_kv_residency_tally         admitted_kv;
};

// Whether two measures saw the same KV residency. Judged per device, not on whole-model totals: the planner demotes
// KV per device against that device's headroom, so on a split one fit can demote a layer on one card where the other
// demoted it on another. The totals then match while both cards' graphs moved, and any per-device difference is a move.
inline bool llama_kv_residency_same(const llama_kv_residency_tally & a, const llama_kv_residency_tally & b) {
    if (a.n_device != b.n_device || a.n_host != b.n_host || a.n_cpu != b.n_cpu ||
        a.devices.size() != b.devices.size()) {
        return false;
    }
    for (const llama_kv_residency_device & da : a.devices) {
        bool matched = false;
        for (const llama_kv_residency_device & db : b.devices) {
            if (db.device == da.device) {
                matched = db.n_device == da.n_device && db.n_host == da.n_host;
                break;
            }
        }
        if (!matched) {
            return false;
        }
    }
    return true;
}

inline llama_admitted_check_result llama_admitted_check_fold(const llama_sycl_l4_procs &                    procs,
                                                             const std::vector<llama_load_measure_device> & probe,
                                                             const std::vector<int32_t> & compute_declined,
                                                             const std::vector<int32_t> & state_reserved,
                                                             const std::vector<llama_load_measure_device> & admitted,
                                                             uint32_t                                       n_ctx,
                                                             uint32_t                                       n_ubatch,
                                                             const llama_kv_residency_tally &               probe_kv,
                                                             const llama_kv_residency_tally & admitted_kv) {
    llama_admitted_check_result out;
    out.n_ctx           = n_ctx;
    out.n_ubatch        = n_ubatch;
    out.probe_kv        = probe_kv;
    out.admitted_kv     = admitted_kv;
    const bool kv_moved = !llama_kv_residency_same(probe_kv, admitted_kv);
    const auto mib      = [](size_t bytes) {
        char text[32];
        std::snprintf(text, sizeof(text), "%.1f MiB", bytes / 1024.0 / 1024.0);
        return std::string(text);
    };
    const auto refuse = [&](int32_t device, const std::string & why) {
        out.refusal = "[LOAD-PLAN] compute-slot-exceeds-probe-bound on device " + std::to_string(device) + ": " + why +
                      " at n_ctx " + std::to_string(n_ctx) + " ubatch " + std::to_string(n_ubatch) + " (refused)";
        out.terms.clear();
    };
    for (const auto & d : admitted) {
        if (d.host) {
            continue;
        }
        const llama_load_measure_device * bound = nullptr;
        for (const auto & p : probe) {
            if (!p.host && p.device == d.device) {
                bound = &p;
                break;
            }
        }
        if (bound == nullptr) {
            refuse(d.device, "the compute buffer measured at the packed placement needs " + mib(d.total) +
                                 ", and the probe measured nothing on this device to reserve room for it");
            return out;
        }
        llama_admitted_term t;
        t.device         = d.device;
        t.admitted_bytes = d.total;
        t.reserved    = std::find(compute_declined.begin(), compute_declined.end(), d.device) == compute_declined.end();
        t.state_bytes = bound->state_bytes;
        t.state_reserved = t.state_bytes != 0 &&
                           std::find(state_reserved.begin(), state_reserved.end(), d.device) != state_reserved.end();
        const bool sized = llama_sycl_l4_compute_term_bytes(procs, bound->chunk_bytes, &t.probe_term) &&
                           llama_sycl_l4_compute_term_bytes(procs, d.chunk_bytes, &t.admitted_term);
        if (t.reserved && !sized) {
            refuse(d.device,
                   "the backend cannot size the compute buffer in the units room is reserved in, so "
                   "it cannot be compared with the room reserved before the pack");
            return out;
        }
        if (t.reserved && t.admitted_term > t.probe_term) {
            if (!kv_moved) {
                refuse(d.device, "the compute buffer measured at the packed placement needs " + mib(t.admitted_term) +
                                     ", " + mib(t.admitted_term - t.probe_term) + " more than the " +
                                     mib(t.probe_term) +
                                     " reserved before the pack, and the KV residency did not move");
                return out;
            }
            t.kv_excess = t.admitted_term - t.probe_term;
        }
        out.terms.push_back(t);
    }
    return out;
}

// Records each reserved admitted term, c(P), at the measure's n_ctx. Returns how many the backend recorded: a record
// it refuses is not counted, and the late check then answers NOT_RECORDED for that device. A device with no
// reservation is not recorded.
inline size_t llama_admitted_record(const llama_sycl_l4_procs &         procs,
                                    struct ggml_sycl_load_txn           txn,
                                    const llama_admitted_check_result & admitted,
                                    uint32_t                            n_ctx) {
    size_t n = 0;
    for (const auto & t : admitted.terms) {
        if (t.reserved && llama_sycl_l4_record_compute_term(procs, txn, t.device, t.admitted_bytes, n_ctx)) {
            ++n;
        }
    }
    return n;
}

// Records each reserved state, the probe's (the one the reservation holds), under the state term's own name at the
// measure's n_ctx (llama.cpp-p6i0), and marks each term whose state the backend recorded. The state's own reservation
// decides, never the compute term's: a state reserved beside a declined compute term is still real RUNTIME memory the
// backend holds a term for. A device with no state or no state reservation records nothing. Returns how many were
// recorded. The state is never added to c(P): the late check compares a late state with this record and a late c(P)
// with c(P).
inline size_t llama_admitted_record_state(const llama_sycl_l4_procs &   procs,
                                          struct ggml_sycl_load_txn     txn,
                                          llama_admitted_check_result & admitted,
                                          uint32_t                      n_ctx) {
    size_t n = 0;
    for (auto & t : admitted.terms) {
        t.state_recorded = t.state_reserved && t.state_bytes != 0 &&
                           llama_sycl_l4_record_state_term(procs, txn, t.device, t.state_bytes, n_ctx);
        n += t.state_recorded ? 1 : 0;
    }
    return n;
}

llama_admitted_check_result llama_load_admitted_check(const llama_model &                            model,
                                                      const llama_load_measure_shape &               shape,
                                                      struct ggml_sycl_load_txn                      txn,
                                                      const std::vector<llama_measure_dummy_entry> & weights,
                                                      const llama_load_probe_result &                probe);

// The late check (stage (c)): after the dev_layer sync and before the mappings are initialised, measure
// the load's final placement over the real weights' dummies and hand each device's term to the backend.
// It measures only when the backend exports all three L4 entry points: without them no c(P) was recorded
// and there is nothing to compare, so the call is inert (an empty result).
llama_late_check_result llama_load_late_check(const llama_model &                            model,
                                              const llama_load_measure_shape &               shape,
                                              struct ggml_sycl_load_txn                      txn,
                                              const std::vector<llama_measure_dummy_entry> & weights);
