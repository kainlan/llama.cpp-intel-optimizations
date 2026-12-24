// llama.cpp-6uon: executable design only. No buffer, device mapping, runtime knob or change of executor.
//
// Ownership / failure table for one device KV layer at a plan boundary:
//   cache         holds the full outer extent through teardown, including unused bytes; no new arena room
//   context       owns separately addressable, padded K/V/indexer chunks; a contiguous handle stays static
//   expert        borrows only complete triplets in holes, never part of a live chunk; no fit -> stay on host
//   old epoch     retains all handles until last use; busy, stale, bad geometry or failed copy -> no change
//   new epoch     needs the complete post-edit occupied set AND next batch (including padded reads, restore and
//                 indexer re-pool), plus a copy/initialization fence; invalidate replay and pointer tables together
//
// This models final disjointness, not how to move bytes. A real handback would need a durable expert source,
// staging and rollback BEFORE overwriting even one old byte. A host bool cannot establish those hardware facts.
// Whole-layer handback avoids chunk indirection but returns no room for a partially occupied layer without a
// complete second backing and an executor change. Keep it static pending copy cost and lifetime evidence.
#pragma once

#include "../kv-region-registry.hpp"
#include "../kv-runtime-demotion.hpp"
#include "../tlsf-allocator.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <vector>

namespace kv_loan_test {

struct shape {
    size_t cells, chunk_cells;
    size_t k_stride, v_stride, idx_stride;  // physical row pitches; row-major only, zero for absent V or indexer
};

struct slots {
    size_t first, count;
};

struct triplet {
    size_t gate, up, down;
};

struct request {
    uint64_t             context            = 0;
    uint64_t             generation         = 0;
    size_t               backing_limit      = SIZE_MAX;  // inject pressure below the full reservation
    bool                 enabled            = false;
    bool                 independent_chunks = false;
    bool                 quiescent          = false;
    bool                 copies_complete    = false;
    std::vector<slots>   occupied;
    std::vector<slots>   writes;
    std::vector<triplet> experts;  // priority order, not a mandatory promotion count
};

class reservation {
  public:
    reservation(ggml_sycl::tlsf_allocator & zone, uint64_t context, size_t bytes, shape layer) :
        zone_(zone),
        context_(context),
        base_(zone.allocate(bytes)),
        bytes_(bytes),
        layer_(layer) {}

    reservation(const reservation &) = delete;

    size_t base() const { return base_; }

    size_t kv_bytes() const { return kv_bytes_; }

    size_t loans() const { return offsets_.size(); }

    size_t loan_offset(size_t i) const { return offsets_.at(i); }

    uint64_t generation() const { return generation_; }

    bool close(const request & next) {
        if (!ready(next)) {
            return false;
        }
        zone_.free(base_);
        base_     = SIZE_MAX;
        kv_bytes_ = 0;
        offsets_.clear();
        return true;
    }

    bool apply(const request & next) {
        if (!ready(next) || !next.enabled || !next.independent_chunks || generation_ == UINT64_MAX ||
            layer_.cells == 0 || layer_.chunk_cells == 0 || layer_.k_stride == 0 || base_ % 512 != 0) {
            return false;
        }
        size_t chunk = 0;
        for (size_t stride : { layer_.k_stride, layer_.v_stride, layer_.idx_stride }) {
            if (stride > (SIZE_MAX - 511) / layer_.chunk_cells) {
                return false;
            }
            const size_t padded = ggml_sycl::kv_layer_alloc_bytes(stride * layer_.chunk_cells);
            if (padded > SIZE_MAX - chunk) {
                return false;
            }
            chunk += padded;
        }
        const size_t chunks = 1 + (layer_.cells - 1) / layer_.chunk_cells;
        if (chunks > bytes_ / chunk) {
            return false;  // never promise a layer whose full refill, including tail padding, cannot fit
        }

        // Build a disposable suballocation census. Even at full pressure, every KV chunk precedes any loan.
        ggml_sycl::tlsf_allocator trial(chunks * chunk);
        for (const auto * ranges : { &next.occupied, &next.writes }) {
            for (const slots & r : *ranges) {
                if (r.first >= layer_.cells || r.count == 0 || r.count > layer_.cells - r.first) {
                    return false;
                }
                const size_t last = (r.first + r.count - 1) / layer_.chunk_cells;
                for (size_t i = r.first / layer_.chunk_cells; i <= last; ++i) {
                    const size_t offset = i * chunk;
                    if (!trial.block_size_at(offset) && trial.allocate_at(offset, chunk) != offset) {
                        return false;
                    }
                }
            }
        }
        const size_t kv = trial.used();
        if (kv > next.backing_limit) {
            return false;
        }
        std::vector<size_t> offsets;
        for (const triplet & expert : next.experts) {
            size_t total = 0;
            for (size_t part : { expert.gate, expert.up, expert.down }) {
                const size_t padded = ggml_sycl::tlsf_allocator::round_request(part, 256);
                if (!padded || padded > SIZE_MAX - total) {
                    return false;
                }
                total += padded;
            }
            if (total > next.backing_limit - trial.used() || total > trial.available()) {
                continue;
            }
            const size_t off = trial.allocate(total);
            if (off != SIZE_MAX) {
                offsets.push_back(base_ + off);
            }
        }
        if (!trial.check_invariants()) {
            return false;
        }
        kv_bytes_ = kv;
        offsets_.swap(offsets);
        ++generation_;
        return true;
    }

  private:
    bool ready(const request & next) const {
        return base_ != SIZE_MAX && context_ != 0 && next.context == context_ && next.generation == generation_ &&
               next.quiescent && next.copies_complete;
    }

    ggml_sycl::tlsf_allocator & zone_;
    const uint64_t              context_;
    size_t                      base_;
    const size_t                bytes_;
    const shape                 layer_;
    size_t                      kv_bytes_   = 0;
    uint64_t                    generation_ = 0;
    std::vector<size_t>         offsets_;
};

// llama.cpp-tlsj: model of the one preflight that decides whether a decode step of one host-KV layer may read a
// device mirror of its K or V (docs/design/sycl-kv-commits-with-fill.md, section 7). Host memory only: no device,
// queue or kernel. K and V follow the same rules, so one tensor stands for both.

// Why a step is refused. MIRROR_CLASS_BIND means it is not. The letters are the hazard classes of section 7.
enum mirror_class {
    MIRROR_CLASS_BIND,
    MIRROR_CLASS_A_NONCONTIGUOUS_EDIT,
    MIRROR_CLASS_B_PADDED_READ,
    MIRROR_CLASS_C_REPOOL,
    MIRROR_CLASS_D_CROSS_CHUNK,
    MIRROR_CLASS_E_RESTORE,
    MIRROR_CLASS_F_NO_DURABLE_COPY,
    MIRROR_CLASS_G_BUSY_READER,
    MIRROR_CLASS_H_NO_ROLLBACK,
};

struct mirror_step {
    std::vector<size_t> host_writes;         // cells the host row write names, in its order
    std::vector<size_t> device_writes;       // cells the device twin writes, in its order
    size_t              read_extent = 0;     // padded read extent, in cells
    bool                ordered     = true;  // the device twin has an edge from the host write
    uint8_t             value       = 0;     // the i-th row written gets byte value + i
};

struct mirror_answer {
    mirror_class refused    = MIRROR_CLASS_BIND;
    uint64_t     generation = 0;  // the reader claim of a bound step
    uint64_t     wait_event = 0;
};

class mirror {
  public:
    // `slots` is the production tenant table. The caller adds the two slots of `layer` to it: "kv_mirror", whose
    // cap is the mirror bytes, and "kv_host", whose cap is the host bytes.
    mirror(ggml_sycl::kv_tenant_slots & slots, uint32_t layer, size_t cells, size_t row) :
        slots_(slots),
        layer_(layer),
        cells_(cells),
        row_(row),
        host_(cells * row, 0),
        device_(slots.cap("kv_mirror", layer), 0) {}

    mirror(const mirror &) = delete;

    int disabled_check = MIRROR_CLASS_BIND;  // RED capture only: the one check the preflight skips

    mirror_answer preflight(const mirror_step & step) {
        const size_t cap_bytes      = slots_.cap("kv_mirror", layer_);
        const size_t cap_cells      = cap_bytes / row_;
        bool         write_past_cap = false;
        for (size_t cell : step.device_writes) {
            write_past_cap = write_past_cap || cell >= cap_cells;
        }

        // The order is fixed. The claim is the only side effect, so it comes last and a refusal takes none.
        if (on(MIRROR_CLASS_A_NONCONTIGUOUS_EDIT) && step.device_writes != step.host_writes) {
            return { MIRROR_CLASS_A_NONCONTIGUOUS_EDIT, 0, 0 };
        }
        if (on(MIRROR_CLASS_B_PADDED_READ) && step.read_extent > cap_cells) {
            return { MIRROR_CLASS_B_PADDED_READ, 0, 0 };
        }
        if (on(MIRROR_CLASS_C_REPOOL) && edit_epoch_ != filled_edit_epoch_) {
            return { MIRROR_CLASS_C_REPOOL, 0, 0 };
        }
        if (on(MIRROR_CLASS_D_CROSS_CHUNK) && write_past_cap) {
            return { MIRROR_CLASS_D_CROSS_CHUNK, 0, 0 };
        }
        if (on(MIRROR_CLASS_E_RESTORE) && host_epoch_ != filled_host_epoch_) {
            return { MIRROR_CLASS_E_RESTORE, 0, 0 };
        }
        if (on(MIRROR_CLASS_F_NO_DURABLE_COPY) && !step.device_writes.empty() && !step.ordered) {
            return { MIRROR_CLASS_F_NO_DURABLE_COPY, 0, 0 };
        }
        if (on(MIRROR_CLASS_H_NO_ROLLBACK) && slots_.cap("kv_host", layer_) < cells_ * row_) {
            return { MIRROR_CLASS_H_NO_ROLLBACK, 0, 0 };
        }
        const ggml_sycl::kv_claim claim = slots_.claim("kv_mirror", layer_, cap_bytes);
        if (on(MIRROR_CLASS_G_BUSY_READER) && claim.result == ggml_sycl::kv_claim_result::ALREADY_CLAIMED) {
            return { MIRROR_CLASS_G_BUSY_READER, 0, 0 };
        }
        return { MIRROR_CLASS_BIND, claim.generation, claim.wait_event };
    }

    // The last kernel that reads the mirror of this claim ends with `event`.
    bool release(const mirror_answer & bound, uint64_t event) {
        return slots_.release_claim("kv_mirror", layer_, bound.generation, event);
    }

    // Copy host cells [0, cap) to the mirror at a decode boundary. Refused while a reader holds the claim.
    bool refill() {
        const size_t              cap_bytes = slots_.cap("kv_mirror", layer_);
        const ggml_sycl::kv_claim claim     = slots_.claim("kv_mirror", layer_, cap_bytes);
        if (claim.result != ggml_sycl::kv_claim_result::OK) {
            return false;
        }
        for (size_t i = 0; i < cap_bytes; ++i) {
            device_[i] = host_[i];
        }
        copied_bytes_ += cap_bytes;
        filled_host_epoch_ = host_epoch_;
        filled_edit_epoch_ = edit_epoch_;
        return slots_.release_claim("kv_mirror", layer_, claim.generation, claim.wait_event);
    }

    // Device form: the host row write, then its twin into the mirror, then a read of [0, read_extent).
    void run_bound(const mirror_step & step) {
        write_host(step);
        for (size_t i = 0; i < step.device_writes.size(); ++i) {
            const size_t at = step.device_writes[i] * row_;
            if (at + row_ > device_.size()) {
                ++escaped_;
                continue;
            }
            for (size_t b = 0; b < row_; ++b) {
                device_[at + b] = static_cast<uint8_t>(step.value + i);
            }
        }
        if (step.read_extent * row_ > device_.size()) {
            ++escaped_;
        }
    }

    // Host form: today's graph. It writes the host rows and never touches the mirror.
    void run_host(const mirror_step & step) {
        write_host(step);
        if (!step.host_writes.empty()) {
            ++edit_epoch_;
        }
    }

    // A writer outside the decode graph (clear, restore, memset, K-shift): a run of host cells.
    void edit_host(size_t first, size_t count, uint8_t value) {
        for (size_t i = first * row_; i < (first + count) * row_; ++i) {
            host_.at(i) = value;
        }
        ++host_epoch_;
    }

    const std::vector<uint8_t> & host_bytes() const { return host_; }

    const std::vector<uint8_t> & mirror_bytes() const { return device_; }

    // Whether the mirror holds what the host holds over every cell below the cap.
    bool mirror_current() const { return std::equal(device_.begin(), device_.end(), host_.begin()); }

    size_t copied_bytes() const { return copied_bytes_; }

    size_t escaped() const { return escaped_; }  // accesses of a bound step that left [0, cap)

  private:
    bool on(mirror_class check) const { return disabled_check != check; }

    void write_host(const mirror_step & step) {
        for (size_t i = 0; i < step.host_writes.size(); ++i) {
            for (size_t b = 0; b < row_; ++b) {
                host_.at(step.host_writes[i] * row_ + b) = static_cast<uint8_t>(step.value + i);
            }
        }
    }

    ggml_sycl::kv_tenant_slots & slots_;
    const uint32_t               layer_;
    const size_t                 cells_;
    const size_t                 row_;
    std::vector<uint8_t>         host_;
    std::vector<uint8_t>         device_;
    uint64_t                     host_epoch_        = 1;  // nothing is filled yet: the two differ
    uint64_t                     filled_host_epoch_ = 0;
    uint64_t                     edit_epoch_        = 0;
    uint64_t                     filled_edit_epoch_ = 0;
    size_t                       copied_bytes_      = 0;
    size_t                       escaped_           = 0;
};

// llama.cpp-5n7k: model of the bounded device room that holds the whole decode KV of the host layers, with one
// authority at a time (docs/design/sycl-kv-commits-with-fill.md, section 8). Host memory only: no device, queue or
// kernel. Every layer has three tenants, K, V and the indexer row (raw half, then pooled half), and all of them move
// together. A room whose slots have no bytes never leaves host form, so it is the reference run of the cases.

// The rules of section 8. ROOM_OK means that the step may run in device form.
enum room_rule {
    ROOM_OK,
    ROOM_A_HOST_ACCESS,   // every access to the host bytes takes the authority back first
    ROOM_B_POOL_ROW,      // a step marks the pooled rows it writes, not only its own cells
    ROOM_C_MARK_FIRST,    // a step marks its cells before it runs, so a failed step is marked too
    ROOM_D_PAST_ROOM,     // no write, padded read or pool read of a device step is at or past the cap
    ROOM_E_BATCH_SHAPE,   // only a batch of one token runs in device form
    ROOM_F_HOST_MARK,     // a refill copies every cell the host wrote, not the cells above the last frontier
    ROOM_G_PUBLISH_LAST,  // authority and marks change after the last copy
    ROOM_H_GRAPH_FORM,    // a graph of the other form is never reused
    ROOM_I_QUEUED_WORK,   // the way back starts after the last queued step
    ROOM_J_RELEASE,       // queued steps and recordings end before the room is released
    ROOM_K_ALL_LAYERS,    // every layer has its slot, or none moves
    ROOM_L_SHORT_STAY,    // after a short stay the next one waits for a run of one-token batches
};

struct room_step {
    std::vector<size_t> rows;        // one cell per token: K, V and the raw indexer row, whose pooled half is zeroed
    std::vector<size_t> pool_rows;   // cells whose pooled half the step rewrites from their raw half
    std::vector<size_t> pool_reads;  // cells whose pooled half the step reads, padding included
    size_t              read_extent = 0;      // padded read extent of K and V, in cells
    uint8_t             value       = 0;
    bool                fails       = false;  // the step reports a failure after its writes
};

class room {
  public:
    static constexpr size_t K_ROW = 4, V_ROW = 4, INDEX_HALF = 1;  // as 1,024 B, 1,024 B and 2 x 256 B
    static constexpr size_t ROW      = K_ROW + V_ROW + 2 * INDEX_HALF;

    // Steps. A shorter stay does not repay its two moves.
    static constexpr size_t MIN_STAY = 8;

    // `slots` is the production tenant table. The caller adds one "kv_room" slot per layer.
    room(ggml_sycl::kv_tenant_slots & slots, uint32_t layers, size_t cells) :
        slots_(slots),
        layers_(layers),
        cap_(slots.cap("kv_room", 0) / ROW) {
        for (uint32_t l = 0; l < layers; ++l) {
            host_.emplace_back(cells * ROW, 0);
            room_.emplace_back(slots.cap("kv_room", l), 0);
        }
    }

    room(const room &) = delete;

    int    disabled_rule = ROOM_OK;  // RED capture only: the one rule that is off
    size_t fail_copy     = 0;        // the n-th copy from now on fails, 0 for none

    // Why a step cannot run in device form. No side effect.
    room_rule refuse(const room_step & s) const {
        const auto past = [&](size_t cell) {
            return cell >= cap_;
        };
        if (cap_ == 0) {
            return ROOM_D_PAST_ROOM;
        }
        if (on(ROOM_E_BATCH_SHAPE) && s.rows.size() != 1) {
            return ROOM_E_BATCH_SHAPE;
        }
        if (on(ROOM_D_PAST_ROOM) && (s.read_extent > cap_ || std::any_of(s.rows.begin(), s.rows.end(), past) ||
                                     std::any_of(s.pool_rows.begin(), s.pool_rows.end(), past) ||
                                     std::any_of(s.pool_reads.begin(), s.pool_reads.end(), past))) {
            return ROOM_D_PAST_ROOM;
        }
        if (on(ROOM_L_SHORT_STAY) && !on_device_ && steady_ < needed_) {
            return ROOM_L_SHORT_STAY;
        }
        return ROOM_OK;
    }

    // One decode batch: choose the form, move the authority, build or reuse the graph, run it.
    bool decode(const room_step & s) {
        steady_ = s.rows.size() == 1 ? steady_ + 1 : 0;
        if (refuse(s) == ROOM_OK) {
            (void) enter();  // no move: the step runs in host form
        } else if (!leave()) {
            return false;
        }
        if (graph_tokens_ != s.rows.size() || graph_extent_ != s.read_extent ||
            (on(ROOM_H_GRAPH_FORM) && graph_on_device_ != on_device_)) {
            graph_on_device_ = on_device_;
            graph_tokens_    = s.rows.size();
            graph_extent_    = s.read_extent;
            ++plans_;
        }
        if (on(ROOM_C_MARK_FIRST) || !s.fails) {
            mark(s);
        }
        if (graph_on_device_) {
            queued_.push_back(s);
            recorded_ = true;
        } else {
            run(host_, s);
        }
        stay_ += on_device_;
        return !s.fails;
    }

    // Every access to the host tensors: state read and write, clear, K-shift, a host-form graph. Null when the
    // authority cannot come back.
    std::vector<uint8_t> * host(uint32_t layer) {
        if (on(ROOM_A_HOST_ACCESS) && !leave()) {
            return nullptr;
        }
        return &host_[layer];
    }

    // A writer outside the decode graph: a run of whole cells in every layer.
    bool edit_host(size_t first, size_t count, uint8_t value) {
        for (uint32_t l = 0; l < layers_; ++l) {
            std::vector<uint8_t> * bytes = host(l);
            if (!bytes) {
                return false;
            }
            std::fill_n(bytes->begin() + first * ROW, count * ROW, value);
        }
        for (size_t c = first; c < first + count; ++c) {
            host_marks_.insert(c);
        }
        return true;
    }

    // Host to device, at a decode boundary. No wait: the next step is queued behind the copies.
    bool enter() {
        if (on_device_) {
            return true;
        }
        claims_.assign(layers_, 0);
        for (uint32_t l = 0; l < layers_; ++l) {
            const ggml_sycl::kv_claim claim = slots_.claim("kv_room", l, cap_ * ROW);
            if (on(ROOM_K_ALL_LAYERS) && claim.result != ggml_sycl::kv_claim_result::OK) {
                unclaim();
                return false;
            }
            claims_[l] = claim.generation;
        }
        std::set<size_t> cells(host_marks_.begin(), host_marks_.lower_bound(cap_));
        if (!on(ROOM_F_HOST_MARK)) {
            cells.clear();
            for (size_t c = left_frontier_; c < std::min(frontier_, cap_); ++c) {
                cells.insert(c);
            }
        }
        const bool copied = copy(host_, room_, cells);
        if (on(ROOM_G_PUBLISH_LAST) && !copied) {
            unclaim();
            return false;
        }
        host_marks_.erase(host_marks_.begin(), host_marks_.lower_bound(cap_));
        on_device_ = true;
        stay_      = 0;
        ++moves_;
        return true;
    }

    // Device to host. The one wait of the design.
    bool leave() {
        if (!on_device_) {
            return true;
        }
        ++waits_;
        if (on(ROOM_I_QUEUED_WORK)) {
            drain();
        }
        const bool copied = copy(room_, host_, room_marks_);
        if (on(ROOM_G_PUBLISH_LAST) && !copied) {
            return false;
        }
        room_marks_.clear();
        on_device_     = false;
        left_frontier_ = frontier_;
        steady_        = 0;
        needed_        = stay_ < MIN_STAY ? MIN_STAY : 1;
        ++moves_;
        unclaim();
        return copied;
    }

    // The device queue runs dry.
    void drain() {
        for (const room_step & s : queued_) {
            run(room_, s);
        }
        queued_.clear();
    }

    // Context destroy. The contents die with the context, so nothing is copied back.
    void release() {
        if (on(ROOM_J_RELEASE)) {
            drain();
            recorded_ = false;
            unclaim();
        }
        for (std::vector<uint8_t> & bytes : room_) {
            bytes.clear();
        }
        cap_       = 0;
        on_device_ = false;
    }

    bool on_device() const { return on_device_; }

    bool recorded() const { return recorded_; }  // a recording still names the room

    size_t cap() const { return cap_; }

    size_t moves() const { return moves_; }

    size_t waits() const { return waits_; }

    size_t plans() const { return plans_; }

    size_t copies() const { return copies_; }

    size_t copied_bytes() const { return copied_bytes_; }

    size_t escaped() const { return escaped_; }  // accesses outside the bytes of the side a step ran on

    const std::vector<uint64_t> & results() const { return results_; }  // a digest of what each step read

  private:
    bool on(room_rule rule) const { return disabled_rule != rule; }

    void mark(const room_step & s) {
        std::set<size_t> & marks = on_device_ ? room_marks_ : host_marks_;
        for (size_t c : s.rows) {
            marks.insert(c);
            frontier_ = std::max(frontier_, c + 1);
        }
        if (on(ROOM_B_POOL_ROW)) {
            marks.insert(s.pool_rows.begin(), s.pool_rows.end());
        }
    }

    void unclaim() {
        for (uint32_t l = 0; l < claims_.size(); ++l) {
            if (claims_[l] != 0) {
                (void) slots_.release_claim("kv_room", l, claims_[l], ++event_);
            }
        }
        claims_.clear();
    }

    // One copy per run of cells, tenant and layer.
    bool copy(const std::vector<std::vector<uint8_t>> & from,
              std::vector<std::vector<uint8_t>> &       to,
              const std::set<size_t> &                  cells) {
        for (uint32_t l = 0; l < layers_; ++l) {
            for (int tenant = 0; tenant < 3; ++tenant) {
                const size_t at   = tenant == 0 ? 0 : tenant == 1 ? K_ROW : K_ROW + V_ROW;
                const size_t size = tenant == 0 ? K_ROW : tenant == 1 ? V_ROW : 2 * INDEX_HALF;
                size_t       next = SIZE_MAX;
                for (size_t c : cells) {
                    if (c != next) {
                        if (fail_copy != 0 && --fail_copy == 0) {
                            return false;
                        }
                        ++copies_;
                    }
                    next = c + 1;
                    if ((c + 1) * ROW > from[l].size() || (c + 1) * ROW > to[l].size()) {
                        ++escaped_;
                        continue;
                    }
                    std::copy_n(from[l].begin() + c * ROW + at, size, to[l].begin() + c * ROW + at);
                    copied_bytes_ += size;
                }
            }
        }
        return true;
    }

    void run(std::vector<std::vector<uint8_t>> & side, const room_step & s) {
        uint64_t   digest = 1469598103934665603ULL;
        const auto read   = [&](uint8_t byte) {
            digest = (digest ^ byte) * 1099511628211ULL;
        };
        for (uint32_t l = 0; l < layers_; ++l) {
            std::vector<uint8_t> & bytes = side[l];
            const auto             row   = [&](size_t c) -> uint8_t * {
                if ((c + 1) * ROW > bytes.size()) {
                    ++escaped_;
                    return nullptr;
                }
                return bytes.data() + c * ROW;
            };
            for (size_t i = 0; i < s.rows.size(); ++i) {
                if (uint8_t * r = row(s.rows[i])) {
                    std::fill_n(r, K_ROW + V_ROW + INDEX_HALF, static_cast<uint8_t>(s.value + i + 16 * l));
                    std::fill_n(r + K_ROW + V_ROW + INDEX_HALF, INDEX_HALF, uint8_t(0));
                }
            }
            for (size_t c : s.pool_rows) {
                if (uint8_t * r = row(c)) {
                    r[ROW - 1] = static_cast<uint8_t>(r[K_ROW + V_ROW] + 1);
                }
            }
            for (size_t c = 0; c < s.read_extent; ++c) {
                if (const uint8_t * r = row(c)) {
                    for (size_t b = 0; b < K_ROW + V_ROW; ++b) {
                        read(r[b]);
                    }
                }
            }
            for (size_t c : s.pool_reads) {
                if (const uint8_t * r = row(c)) {
                    read(r[ROW - 1]);
                }
            }
        }
        results_.push_back(digest);
    }

    ggml_sycl::kv_tenant_slots &      slots_;
    const uint32_t                    layers_;
    size_t                            cap_;  // cells the room of one layer holds
    std::vector<std::vector<uint8_t>> host_;
    std::vector<std::vector<uint8_t>> room_;
    std::vector<room_step>            queued_;
    std::vector<uint64_t>             claims_;
    std::vector<uint64_t>             results_;
    std::set<size_t>                  host_marks_;  // cells the host wrote and the room does not have
    std::set<size_t>                  room_marks_;  // cells the room wrote and the host does not have
    bool                              on_device_       = false;
    bool                              graph_on_device_ = false;
    bool                              recorded_        = false;
    size_t                            graph_tokens_    = 0;
    size_t                            graph_extent_    = 0;
    size_t                            frontier_        = 0;
    size_t                            left_frontier_   = 0;
    size_t                            stay_            = 0;  // steps since the move in
    size_t                            steady_          = 0;  // one-token batches in a row
    size_t                            needed_          = 1;  // ... that the next move in asks for
    uint64_t                          event_           = 0;
    size_t                            moves_           = 0;
    size_t                            waits_           = 0;
    size_t                            plans_           = 0;
    size_t                            copies_          = 0;
    size_t                            copied_bytes_    = 0;
    size_t                            escaped_         = 0;
};

}  // namespace kv_loan_test
