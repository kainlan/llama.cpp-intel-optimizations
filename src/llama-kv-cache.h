#pragma once

#include "llama-batch.h"
#include "llama-check-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"
#include "llama-sched-copies.h"

#include <functional>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

// The KV residency of every llama_kv_cache built on this thread while a tally is open (llama.cpp-p6i0): how many KV
// layers a cache put in a device buffer, in the SYCL host-tier KV buffer, and in a CPU buffer because the layer is
// not offloaded, in total and per device. It is load-bearing, not only a trace: the admitted fold
// (llama_admitted_check_fold, llama-load-measure.h) admits a compute term above the probe bound only when the
// probe's and the admitted measure's tallies differ, so retiring the trace must keep the tally. A real cache also
// prints its count; a load-time measure's cache prints nothing (the measure-only context is quiet below ERROR), so the
// measure reads its count here.
// One device's share of a tally: the KV layers planned for it that sit in its own buffer, and those demoted to the
// host KV tier.
struct llama_kv_residency_device {
    std::string device;  // the layer's device, by ggml_backend_dev_name
    uint32_t    n_device = 0;
    uint32_t    n_host   = 0;
};

struct llama_kv_residency_tally {
    uint32_t                               n_device = 0;
    uint32_t                               n_host   = 0;
    uint32_t                               n_cpu    = 0;
    std::vector<llama_kv_residency_device> devices;  // the same counts per device, in first-seen order
};

// Counts one KV layer: on `device` (its own buffer, or the host KV tier when on_host), or on the CPU for a null device
// (a layer that is not offloaded).
inline void llama_kv_residency_count(llama_kv_residency_tally & tally, const char * device, bool on_host) {
    if (device == nullptr) {
        tally.n_cpu++;
        return;
    }
    (on_host ? tally.n_host : tally.n_device)++;
    for (llama_kv_residency_device & d : tally.devices) {
        if (d.device == device) {
            (on_host ? d.n_host : d.n_device)++;
            return;
        }
    }
    llama_kv_residency_device d;
    d.device                          = device;
    (on_host ? d.n_host : d.n_device) = 1;
    tally.devices.push_back(d);
}

// Adds `from` into `into`, the totals and each device's share.
inline void llama_kv_residency_merge(llama_kv_residency_tally & into, const llama_kv_residency_tally & from) {
    into.n_device += from.n_device;
    into.n_host += from.n_host;
    into.n_cpu += from.n_cpu;
    for (const llama_kv_residency_device & f : from.devices) {
        bool found = false;
        for (llama_kv_residency_device & d : into.devices) {
            if (d.device == f.device) {
                d.n_device += f.n_device;
                d.n_host += f.n_host;
                found = true;
                break;
            }
        }
        if (!found) {
            into.devices.push_back(f);
        }
    }
}

struct llama_kv_residency_tally_scope {
    explicit llama_kv_residency_tally_scope(llama_kv_residency_tally & tally);
    ~llama_kv_residency_tally_scope();

    llama_kv_residency_tally_scope(const llama_kv_residency_tally_scope &)             = delete;
    llama_kv_residency_tally_scope & operator=(const llama_kv_residency_tally_scope &) = delete;

    // adds one cache's count to the innermost open tally of this thread, if any
    static void add(const llama_kv_residency_tally & cache);

    llama_kv_residency_tally * prev_;  // the tally this scope shadows, restored when it closes
};

// Fork-local (llama.cpp-ol6a). Whether a KV cache of `type` placed in `buft` can be written at all: the rule
// ggml_backend_sched applies to the SET_ROWS that appends to it. The destination is pre-allocated, so the scheduler
// aborts the first graph unless the layer's device `dev` (null for a layer that is not offloaded) or the CPU device
// both supports `buft` and runs SET_ROWS into `type` (ggml_backend_sched_backend_from_buffer). The probe takes no
// device or pinned memory and nothing through the buft's allocator: it builds a small host ggml context of no_alloc
// tensors and a size-0 buffer wrapper of `buft`, both released on return.
bool llama_kv_cache_type_writable(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft, ggml_type type);

//
// llama_kv_cache
//

class llama_kv_cache;

// Which tensors the KV of a graph are.
enum llama_kv_form {
    LLAMA_KV_FORM_HOST,  // the cache's own
    LLAMA_KV_FORM_ROOM,  // their copies in the room
};

// What a caller wants a layer's K or V for.
enum llama_kv_intent {
    LLAMA_KV_INTENT_HOST_BYTES,  // to read or write the bytes: the cells the room has newer are copied back first
    LLAMA_KV_INTENT_GRAPH,       // the tensor of the current form, for a graph; copies nothing
};

// What the decode steps of one form did: one-token steps and check batches (llama-check-batch.h).
struct llama_kv_room_steps {
    static constexpr uint32_t MAX_ROWS = LLAMA_CHECK_BATCH_MAX_ROWS;

    uint32_t n_steps     = 0;
    uint32_t n_by_rows[MAX_ROWS] = {};  // n_steps by the rows of the step, from one row up
    int      max_splits  = 0;
    size_t   max_input   = 0;  // copies of one step, by kind (llama_sched_copies)
    size_t   max_kv      = 0;
    size_t   max_other   = 0;
    uint64_t n_submits   = 0;  // command graphs submitted, one for each replayed segment of a split
    uint64_t max_submits = 0;
};

// The stay rule (docs/design/sycl-kv-commits-with-fill.md 8.6). A stay is the time the room has the authority, from its
// first step to the next move back. A move there and back in the middle of decode costs many steps of gain, so after a
// stay shorter than MIN_STAY steps the next move in waits for MIN_STAY decode steps in a row. Otherwise the first
// decode step moves in. A decode step is a one-token batch or a check batch, however many of its rows are rejected.
struct llama_kv_room_stay {
    static constexpr uint32_t MIN_STAY = 32;

    // counts the batch of an apply, a decode step or not; true if it may run in the room
    bool count_batch(bool decode_step);

    // a step runs in the room
    void count_step();

    // the authority is back with the host
    void end();

    bool is_running() const { return n_steps > 0; }

  private:
    uint32_t n_steps = 0;  // steps of the stay in progress, 0 outside one, counted up to MIN_STAY
    uint32_t n_run   = 0;  // decode steps in a row, counted up to MIN_STAY
    uint32_t n_need  = 1;  // the run the next move in asks for
};

// Only a graph that keys its reuse on the KV form can run in a room (another one could run a graph that names the other
// tensors), and only the qwen4exp graph does. llama_memory_hybrid_idx creates the room, and the SYCL planner reserves
// device memory for it, on this one answer.
inline bool llama_kv_room_arch(llm_arch arch) {
    return arch == LLM_ARCH_QWEN4EXP;
}

// A second set of K and V tensors, with fewer cells, for the layers of one memory whose KV is in host memory. A decode
// step, of one token or a check batch, can run on it (LLAMA_KV_FORM_ROOM). Each side records the cells it wrote that the
// other one does not have, and is brought up to date before it is used. llama_kv_cache reaches its K and V only through
// an accessor that takes the room's cells back first.
class llama_kv_room {
public:
    // Copies size bytes at offset of src to the same offset of dst; false if it could not. The copy may be queued: it
    // then runs after the graphs and copies queued before it and before those queued after it, and wait_t returns once
    // they have all run.
    using copy_t = std::function<bool(const ggml_tensor * src, ggml_tensor * dst, size_t offset, size_t size)>;
    using wait_t = std::function<bool()>;

    // Copies of the host K and V of `caches`, one buffer of buft per model layer, n_cells cells each. All layers or
    // none: null if no layer has host KV, a cache cannot have a room, or a buffer is refused.
    static std::unique_ptr<llama_kv_room> create(
            ggml_backend_buffer_type_t buft, uint32_t n_cells, const std::vector<llama_kv_cache *> & caches);

    // drop_recordings(), then the buffers go
    ~llama_kv_room();

    uint32_t      get_n_cells() const { return n_cells; }
    llama_kv_form get_form()    const { return form; }
    void          set_form(llama_kv_form value) { form = value; }

    // GGML_SYCL_KV_DECODE_ROOM_HOST=1, read when the room is made: the room is held, but every step runs in host
    // form. The control that separates what the room's memory changes from what its decode attention changes.
    bool is_host_only() const { return host_only; }

    // false once a second cache shares the host tensors: its writes cannot be recorded
    bool is_usable() const { return !retired; }
    void retire();

    // The room has cells the host does not.
    bool is_ahead() const { return !room_marks.empty(); }

    llama_kv_room_stay & get_stay() { return stay; }

    // The caller's mark on the ubatch it is about to apply: a check batch, whose 2 to 4 rows are decode work
    // (llama_is_check_batch). The row count alone does not say so: the end of a prompt has as few.
    void set_check_batch(bool value) { check_batch = value; }

    bool is_check_batch() const { return check_batch; }

    // Bring the room up to date. False: a copy failed, the host still holds everything and the call can be repeated.
    bool move_in();
    // Bring the host up to date. False: a copy failed, the room still holds everything and the call can be repeated.
    bool take_back();

    // Waits for the queued copies and room graphs. False: they may not have run.
    bool sync();

    // GGML_SYCL_KV_DECODE_ROOM_MOVE_EVERY=k, a test hook read when the room is made: every k-th decode step that
    // fits the room first moves every cell of the room back to the host and, for a step in room form, in again. The
    // copies change no byte, the stay goes on, and the step waits on the host. Call it after the step's form is chosen
    // and before its cells are marked. False: a copy failed, no graph may run.
    bool force_move(llama_kv_form side);

    // GGML_SYCL_KV_DECODE_ROOM_SHADOW=n, a diagnostic read when the room is made: true once, at the n-th step in room
    // form. shadow_step() then runs before the graph of that step.
    bool shadow_due();

    // builds and runs one graph of the ubatch in `form` with the eval callback and waits for it; false if it failed
    using shadow_pass_t = std::function<bool(llama_kv_form form, ggml_backend_sched_eval_callback eval, void * data)>;

    // Check 3 of docs/design/sycl-kv-commits-with-fill.md 8.4: the step's graph in room form, then in host form, then
    // in room form again, and one WARN line for each layer and one for the step. The host pass goes on with the room
    // pass's gated attention output, so each layer of both gets the same inputs. `state` is what a graph updates in
    // place besides the KV; it is put back after every pass. Afterwards the KV and its records are as before.
    void shadow_step(const std::vector<ggml_tensor *> & state, const shadow_pass_t & pass);

    // Records a cell the side `side` is about to write. Call it before the write runs.
    void mark(llama_kv_form side, uint32_t cell);

    // The host holds everything: the room's records are dropped and every cell is new for it.
    void reset_host();

    // no value_wait: the copies and the room's graphs run at once
    void set_copy(copy_t value, wait_t value_wait = {}) {
        copy = std::move(value);
        wait = std::move(value_wait);
    }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // `value` drops the graph recordings that name the room's tensors
    void set_drop_recordings(std::function<void()> value) { drop = std::move(value); }

    // `value` counts the command graphs submitted so far: a split replayed in segments submits one for each. That is not
    // the number of graphs served by replay. Unset, the submissions of a step are not counted.
    void set_submit_count(std::function<uint64_t()> value) { submit_count = std::move(value); }

    uint64_t count_submits() const { return submit_count ? submit_count() : 0; }

    // Counts a decode step of n_rows tokens in the current form. Says so at the first step in the room, and at the
    // first one there that copied KV.
    void note_step(uint32_t n_rows, int n_splits, const llama_sched_copies & copies, uint64_t submits);

    const llama_kv_room_steps & get_steps(llama_kv_form value) const { return steps[value]; }

    // Waits for the queued steps and copies, then runs the hook above, once. A release copies nothing back.
    void drop_recordings();

private:
    llama_kv_room(uint32_t n_cells);

    struct twin {
        ggml_tensor * host;
        ggml_tensor * room;
    };

    // copy the cells of `marks` of every twin to the room or back to the host
    bool move(const std::set<uint32_t> & marks, bool to_room);

    // take_back() without the end of the stay
    bool copy_back();

    const uint32_t n_cells;

    llama_kv_form      form        = LLAMA_KV_FORM_HOST;
    bool               retired     = false;
    bool               host_only   = false;
    bool               check_batch = false;
    llama_kv_room_stay stay;

    uint32_t move_every = 0;  // the period of force_move(), 0 is off
    uint32_t n_to_move  = 0;  // steps since the last forced move
    uint32_t n_forced   = 0;  // forced moves done

    uint32_t shadow_at = 0;   // the step in room form that shadow_due() names, 0 is off
    uint32_t n_in_room = 0;   // steps in room form, counted up to shadow_at

    std::vector<twin> twins;
    llama_memory_bufs bufs;

    std::set<uint32_t> host_marks;  // the host wrote them, the room lacks them
    std::set<uint32_t> room_marks;  // the room wrote them, the host lacks them

    copy_t copy;
    wait_t wait;
    bool   queued = false;  // copies or room graphs may not have run yet

    std::function<void()> drop;

    std::function<uint64_t()> submit_count;
    llama_kv_room_steps       steps[2];  // indexed by llama_kv_form
};

// The most drafted tokens that a caller can take back with seq_rm() on a sliding-window model. A draft is the token
// that was accepted and the drafted ones after it, and 64 is the largest draft length a speculative method uses by
// default. See llama_kv_cache::seq_rollback.
static constexpr uint32_t LLAMA_KV_N_DRAFT_MAX = 64;

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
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
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false);

    ~llama_kv_cache() = default;

    // null without a room; the memory that owns the caches sets it
    llama_kv_room * get_room() const { return room; }

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_reserve(uint32_t n_streams) override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;
    void get_shift_caches(std::vector<const llama_kv_cache *> & caches) const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    bool get_can_tree() const override;
    bool seq_tree_pending(llama_seq_id seq_id) const override;
    bool seq_commit_path(llama_seq_id seq_id, llama_pos pos_next, int32_t leaf) override;

    // true if seq_commit_path() with these arguments succeeds
    bool seq_can_commit_path(llama_seq_id seq_id, llama_pos pos_next, int32_t leaf) const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il, llama_kv_intent intent) const;

    // the device the layers that can have a room belong to; null if there is none, or more than one
    ggml_backend_dev_t get_room_device() const;

    // records, on the host side of the room, cells that are about to be written through host bytes
    void mark_host_cells(const slot_info & sinfo) const;

    // The K and V tensors this cache itself created for model layer il. False when the layer has
    // none here: it has no KV, another layer's tensors stand in for it (reuse), or another cache's
    // do (share). V is null for an MLA layer.
    bool get_layer_tensors(int32_t il, const ggml_tensor ** k, const ggml_tensor ** v) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    // FAILED leaves the pending shift recorded, so the next call retries it
    llama_memory_update_result update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    // the K-shift graph update() allocates, built into `res`; a planned reserve measures it
    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    // sinfo: the cells of the ubatch, needed only if it holds a token tree (refused by the caches that pass none)
    void set_input_attn_mask (
            const llm_attn_mask & attn_mask,
            const llama_ubatch  * ubatch,
            bool                  causal_attn,
            const slot_info     * sinfo = nullptr) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // pools of kpool consecutive tokens of a sequence, in the order of their positions, for a pooled indexer (hy_v4_flash)
    // the pools are rebuilt from the cells for every ubatch, so no sequence edit can leave them stale
    //   pool_idxs [kpool, n_pool]          I32: member cells of each complete pool, cell 0 for an unused one
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member, where the pooled key is rotated
    //   pool_mask [n_pool, n_tokens]       F16: 0 for a pool of the token's sequence that ends before the token's own pool, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool, the token's cell for the members it does not have yet
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;
    void set_input_kv_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // collect cell indices in [0, n_kv) for seq_id with position in [p0, p1)
    void get_cells_in_pos_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const;

private:
    const llama_model & model;
    const llama_hparams & hparams;

    friend class llama_kv_room;

    // One layer's tensors. K and V are private: the accessors are the only way to them, so no reader or writer of
    // host bytes can miss that the room has newer ones.
    class kv_layer {
    public:
        kv_layer(uint32_t il, ggml_tensor * k, ggml_tensor * v, ggml_tensor * k_scale, ggml_tensor * v_scale,
                std::vector<ggml_tensor *> k_stream, std::vector<ggml_tensor *> v_stream) :
            il(il), k_scale(k_scale), v_scale(v_scale), k_host(k), v_host(v),
            k_host_stream(std::move(k_stream)), v_host_stream(std::move(v_stream)) {}

        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;

        // Copies of k_rot and v_rot on the layer's device, for quantized K and V in host memory. A rotation runs where
        // the queries and the output are.
        ggml_tensor * k_rot_dev = nullptr;
        ggml_tensor * v_rot_dev = nullptr;

        // the tensors belong to another cache (layer_share_cb)
        bool shared = false;

        ggml_tensor * k(llama_kv_intent intent) const { return get(k_host, k_room, intent); }
        ggml_tensor * v(llama_kv_intent intent) const { return get(v_host, v_room, intent); }

        // the rotation that a graph multiplies by, in either form of K and V
        ggml_tensor * k_rot_graph() const { return k_rot_dev ? k_rot_dev : k_rot; }

        ggml_tensor * v_rot_graph() const { return v_rot_dev ? v_rot_dev : v_rot; }

        // one stream of the host tensors, for reading or writing its bytes
        ggml_tensor * k_stream(uint32_t s) const { take_back(); return k_host_stream[s]; }
        ggml_tensor * v_stream(uint32_t s) const { take_back(); return v_host_stream[s]; }

        // the host tensors' type and size, never their bytes
        ggml_type type_k()   const { return k_host->type; }
        ggml_type type_v()   const { return v_host->type; }
        int64_t   n_embd_k() const { return k_host->ne[0]; }
        bool      has_v()    const { return v_host != nullptr; }
        size_t    nbytes_k() const { return ggml_nbytes(k_host); }
        size_t    nbytes_v() const { return v_host ? ggml_nbytes(v_host) : 0; }

        llama_kv_room * get_room() const { return room; }

        void detach_room() {
            room   = nullptr;
            k_room = v_room = nullptr;
        }

    private:
        friend class llama_kv_room;

        // throws if the room's cells cannot be copied back: the host bytes are stale then
        void take_back() const;
        ggml_tensor * get(ggml_tensor * host, ggml_tensor * copy, llama_kv_intent intent) const;

        ggml_tensor * k_host;
        ggml_tensor * v_host;

        std::vector<ggml_tensor *> k_host_stream;
        std::vector<ggml_tensor *> v_host_stream;

        llama_kv_room * room   = nullptr;
        ggml_tensor *   k_room = nullptr;
        ggml_tensor *   v_room = nullptr;
    };

    llama_kv_room * room = nullptr;

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    const uint32_t n_swa = 0;

    const bool is_indexer = false;
    const bool offload    = true;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    // an entry of a token tree, see llama_batch_ext_set_parent()
    struct tree_entry {
        int32_t   idx;    // batch index
        int32_t   parent; // batch index of the parent, -1 for the root
        uint32_t  cell;
        llama_pos pos;
    };

    // v_trees[s]: the tree that the last decode of sequence s stored, the root first, empty if it stored none
    std::vector<std::vector<tree_entry>> v_trees;

    // What the last decode of a sequence lets the caller take back. If that llama_decode() had a tree, or more than one
    // row and at most 1 + LLAMA_KV_N_DRAFT_MAX of them, the rows after the first one can be removed again, so the
    // window of the row that follows the first one is kept until the sequence is decoded again. A longer decode is not
    // held, and seq_rm() warns if rows are removed from it and the window before them is gone.
    // A tree is held whatever its size. seq_commit_path() releases one of more than 1 + LLAMA_KV_N_DRAFT_MAX rows; if
    // its rows are taken back with seq_rm() instead, it is held until the sequence is decoded again.
    struct seq_rollback {
        llama_pos first  = -1;  // the lowest position of that decode, -1 if there is none
        uint32_t  n_rows = 0;   // the rows of the sequence in that decode
        bool      held   = false;
    };

    // one per sequence. only a sliding-window cache that writes its own cells sets them. moves with the entries
    std::vector<seq_rollback> v_rollback;

    // set v_rollback for the sequences of a decode, before the first of its rows is placed
    void set_rollback(const std::vector<llama_ubatch> & ubatches);

    void warn_window_lost(llama_seq_id seq_id, llama_pos p0) const;

    // the lowest position the next token of a sequence can have, for the SWA mask of find_slot()
    llama_pos get_pos_next_min(const llama_kv_cells & cells, llama_seq_id seq_id) const;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

// The backend's buffer type for a decode room on dev, and the cells a layer of it holds. Null and 0 where the
// backend has none or the room is switched off.
ggml_backend_buffer_type_t llama_kv_room_buffer_type_from_dev(ggml_backend_dev_t dev, uint32_t * n_cells);

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create a worst-case context over exactly n_streams streams (1 <= n_streams <= the cache's stream count)
    llama_kv_cache_context(
            llama_kv_cache * kv,
            uint32_t n_streams);

    // a worst-case context whose graph spans at most n_cells cells
    void cap_reserve(uint32_t n_cells);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_n_kv_rows() const;

    // the slots of the current ubatch; null for a cache update, which has no ubatch
    const llama_kv_cache::slot_info * get_sinfo() const;

    size_t get_n_ubatch() const { return ubatches.size(); }

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;
    void set_input_kv_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};
