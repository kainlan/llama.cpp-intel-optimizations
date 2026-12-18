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

#include "../kv-runtime-demotion.hpp"
#include "../tlsf-allocator.hpp"

#include <cstddef>
#include <cstdint>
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

}  // namespace kv_loan_test
