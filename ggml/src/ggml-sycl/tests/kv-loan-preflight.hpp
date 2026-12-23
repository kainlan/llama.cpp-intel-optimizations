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

}  // namespace kv_loan_test
