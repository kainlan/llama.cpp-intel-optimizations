#pragma once

// The held device room of the decode KV (kv-decode-room.hpp plans it): one slot a layer, reserved all or none, lent
// one whole slot to a buffer, and released when the last context that joined it has ended.  SYCL-free: a slot is a
// kv_region_handle whose last drop frees the extent, so test-kv-region-registry drives all of it.

#include "kv-decode-room.hpp"
#include "kv-region-registry.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

namespace ggml_sycl {

// Cohort of the room's slots in its slot table; the index is the KV slot.
static constexpr const char * KV_DECODE_ROOM_COHORT = "kv-decode-room";

class kv_decode_room_table {
  public:
    // Allocate one slot's bytes; a null handle refuses.
    using make_slot = std::function<kv_region_handle(const kv_decode_room_slot &)>;

    // All or none: the first refused slot drops every slot made before it and names itself in *refused_slot.  Null on a
    // refusal and on a plan that holds no room.
    static std::shared_ptr<kv_decode_room_table> reserve(const kv_decode_room & room,
                                                         const make_slot &      make,
                                                         uint32_t *             refused_slot = nullptr) {
        if (!room.held() || room.slots.empty()) {
            return nullptr;
        }
        auto table      = std::make_shared<kv_decode_room_table>();
        table->n_cells_ = room.n_cells;
        for (const kv_decode_room_slot & s : room.slots) {
            kv_region_handle handle = make(s);
            if (!handle) {
                if (refused_slot != nullptr) {
                    *refused_slot = s.slot;
                }
                return nullptr;
            }
            // A fresh table replaces no row, so there is no retention to keep.
            (void) table->slots_.add(KV_DECODE_ROOM_COHORT, s.slot, std::move(handle), s.bytes());
            table->entries_.push_back({ s.slot, s.bytes(), false });
            table->bytes_ += s.bytes();
        }
        return table;
    }

    uint32_t n_cells() const { return n_cells_; }

    size_t bytes() const { return bytes_; }

    size_t n_slots() const { return entries_.size(); }

    // One buffer takes one whole slot: the smallest free one of at least `size` bytes, its handle in `out`.  Returns
    // the KV slot it serves, or -1 when no free slot is that large.
    int occupy(size_t size, kv_region_handle & out) {
        std::lock_guard<std::mutex> lock(mutex_);
        entry *                     best = nullptr;
        for (entry & e : entries_) {
            if (!e.used && e.cap >= size && (best == nullptr || e.cap < best->cap)) {
                best = &e;
            }
        }
        if (best == nullptr) {
            return -1;
        }
        out        = slots_.handle(KV_DECODE_ROOM_COHORT, best->slot);
        best->used = true;
        return static_cast<int>(best->slot);
    }

    void vacate(int slot) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (entry & e : entries_) {
            if (static_cast<int>(e.slot) == slot) {
                e.used = false;
            }
        }
    }

  private:
    struct entry {
        uint32_t slot;
        size_t   cap;
        bool     used;
    };

    std::mutex         mutex_;  // guards entries_[].used
    kv_tenant_slots    slots_;
    std::vector<entry> entries_;
    uint32_t           n_cells_ = 0;
    size_t             bytes_   = 0;
};

// The one room of a device, held while a context that joined it lives.  A table is never dropped under the lock,
// because a slot's last drop frees memory through the unified cache.
class kv_decode_room_hold {
  public:
    // A context joins the held room; null when none is held.
    std::shared_ptr<kv_decode_room_table> join(kv_context_id context) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (table_) {
            contexts_.insert(context);
        }
        return table_;
    }

    // Hold `table` for `context`.  A room already held is joined instead and `table` is dropped.  Returns the held one.
    std::shared_ptr<kv_decode_room_table> install(kv_context_id context, std::shared_ptr<kv_decode_room_table> table) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!table_) {
            table_ = std::move(table);
        }
        if (table_) {
            contexts_.insert(context);
        }
        return table_;  // a refused `table` goes with the parameter, after the unlock
    }

    std::shared_ptr<kv_decode_room_table> held() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return table_;
    }

    // The context ended.  The last one releases the room.
    void drop(kv_context_id context) noexcept {
        std::shared_ptr<kv_decode_room_table> released;  // declared first: destroyed after the unlock
        std::lock_guard<std::mutex>           lock(mutex_);
        if (contexts_.erase(context) != 0 && contexts_.empty()) {
            released = std::move(table_);
        }
    }

  private:
    mutable std::mutex                    mutex_;
    std::shared_ptr<kv_decode_room_table> table_;
    std::set<kv_context_id>               contexts_;
};

}  // namespace ggml_sycl
