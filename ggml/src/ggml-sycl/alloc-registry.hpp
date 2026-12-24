//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

#ifndef GGML_SYCL_ALLOC_REGISTRY_HPP
#define GGML_SYCL_ALLOC_REGISTRY_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <vector>

namespace ggml_sycl {

// Type of USM allocation, mirrors sycl::usm::alloc but decoupled from runtime
enum class alloc_type : uint8_t {
    DEVICE,       // sycl::malloc_device — GPU-only
    HOST_PINNED,  // sycl::malloc_host   — CPU-accessible, GPU zero-copy via PCIe
    SHARED,       // sycl::malloc_shared  — migrates between host/device
    // Host memory that is not USM, named for how it is released (llama.cpp-5efe C2). A file mapping is neither:
    // it has its own owner and its own type.
    HOST_MALLOC,           // registered host memory that unified_free_record releases with ::free
    HOST_OWNED_ELSEWHERE,  // registered only so the registry can identify it; never freed through the registry
    FILE_MAPPED,           // one PROT_NONE reservation with file segments mapped over it — CPU-only, no USM
    HOST_CPU,              // one anonymous, hugepage-advised, mlocked mapping — CPU-only, no USM (llama.cpp-th32 T1)
    UNKNOWN,               // Not registered — pointer type is unknown
};

// Metadata for a single allocation
struct alloc_info {
    uintptr_t  base;       // Allocation base address (as integer for fast comparison)
    size_t     size;       // Allocation size in bytes
    int        device_id;  // -1 for host/mmap, 0..N for device allocations
    alloc_type type;       // Allocation type
};

// Central registry mapping pointer ranges to allocation metadata.
//
// Design:
//   - Sorted vector of alloc_info, binary search on base address
//   - Supports interior pointer lookup (pointer within an allocation range)
//   - Thread-safe: readers use shared_lock, writers use unique_lock
//   - Singleton via instance()
//
// Usage pattern:
//   - Registration during model load / buffer init (write-locked)
//   - Lookups during inference (read-locked, concurrent)
//
class alloc_registry {
  public:
    static alloc_registry & instance() {
        static alloc_registry reg;
        return reg;
    }

    // Register a new allocation. Thread-safe.
    void register_alloc(const void * ptr, size_t size, int device_id, alloc_type type) {
        if (ptr == nullptr || size == 0) {
            return;
        }
        uintptr_t                           addr = reinterpret_cast<uintptr_t>(ptr);
        std::unique_lock<std::shared_mutex> lock(mu_);
        // Find insertion point (keep sorted by base address)
        alloc_info                          info{ addr, size, device_id, type };
        auto                                it = std::lower_bound(entries_.begin(), entries_.end(), info,
                                                                  [](const alloc_info & a, const alloc_info & b) { return a.base < b.base; });
        // Check for duplicate base address (re-registration after realloc)
        if (it != entries_.end() && it->base == addr) {
            // Update: subtract old, add new
            if (it->type == alloc_type::DEVICE && it->device_id >= 0 && it->device_id < MAX_DEVICES) {
                device_bytes_[it->device_id].fetch_sub(it->size, std::memory_order_relaxed);
            }
            *it = info;  // Update in place
        } else {
            entries_.insert(it, info);
        }
        if (type == alloc_type::DEVICE && device_id >= 0 && device_id < MAX_DEVICES) {
            device_bytes_[device_id].fetch_add(size, std::memory_order_relaxed);
        }
    }

    // Unregister an allocation by its base pointer. Thread-safe.
    void unregister_alloc(const void * ptr) { (void) take_alloc(ptr); }

    // Removes the entry whose base is `ptr` and returns it; nullopt when no entry has that base. Thread-safe.
    std::optional<alloc_info> take_alloc(const void * ptr) {
        if (ptr == nullptr) {
            return std::nullopt;
        }
        uintptr_t                           addr = reinterpret_cast<uintptr_t>(ptr);
        std::unique_lock<std::shared_mutex> lock(mu_);
        auto                                it = std::lower_bound(entries_.begin(), entries_.end(), addr,
                                                                  [](const alloc_info & a, uintptr_t val) { return a.base < val; });
        if (it == entries_.end() || it->base != addr) {
            return std::nullopt;
        }
        const alloc_info info = *it;
        if (info.type == alloc_type::DEVICE && info.device_id >= 0 && info.device_id < MAX_DEVICES) {
            device_bytes_[info.device_id].fetch_sub(info.size, std::memory_order_relaxed);
        }
        entries_.erase(it);
        return info;
    }

    // Runs `release`, which gives the allocation at `ptr` back to the driver, with its entry removed. The entry goes
    // first: once the memory is back, another thread can be handed the same address and register it, and a later
    // unregister would remove that live entry. An entry left behind instead hides a later, larger allocation from
    // lookup(), which reads only the closest base at or below an address. A `release` that throws leaves the memory
    // allocated, so the entry comes back. No catch clause: the exception passes through untouched.
    template <typename Release> void release_registered(const void * ptr, Release && release) {
        struct restore_on_unwind {
            alloc_registry &          registry;
            const void *              ptr;
            std::optional<alloc_info> entry;

            ~restore_on_unwind() {
                if (entry) {
                    registry.register_alloc(ptr, entry->size, entry->device_id, entry->type);
                }
            }
        } guard{ *this, ptr, take_alloc(ptr) };

        release();
        guard.entry.reset();
    }

    // Look up a pointer (may be interior to an allocation) and copy metadata
    // while the shared lock is held. The returned value never aliases entries_.
    std::optional<alloc_info> lookup_copy(const void * ptr) const {
        if (ptr == nullptr) {
            return std::nullopt;
        }
        uintptr_t                           addr = reinterpret_cast<uintptr_t>(ptr);
        std::shared_lock<std::shared_mutex> lock(mu_);
        auto                                it = std::upper_bound(entries_.begin(), entries_.end(), addr,
                                                                  [](uintptr_t val, const alloc_info & a) { return val < a.base; });
        if (it == entries_.begin()) {
            return std::nullopt;
        }
        --it;
        if (addr >= it->base && addr - it->base < it->size) {
            return *it;
        }
        return std::nullopt;
    }

    // Legacy borrowed lookup. Prefer lookup_copy() whenever metadata is used
    // after this call; concurrent mutation can invalidate the returned pointer.
    const alloc_info * lookup(const void * ptr) const {
        if (ptr == nullptr) {
            return nullptr;
        }
        uintptr_t                           addr = reinterpret_cast<uintptr_t>(ptr);
        std::shared_lock<std::shared_mutex> lock(mu_);
        // Find the first entry with base > addr, then step back one
        auto                                it = std::upper_bound(entries_.begin(), entries_.end(), addr,
                                                                  [](uintptr_t val, const alloc_info & a) { return val < a.base; });
        if (it == entries_.begin()) {
            return nullptr;  // addr is before all allocations
        }
        --it;
        // Check without overflowing base + size.
        if (addr >= it->base && addr - it->base < it->size) {
            return &(*it);
        }
        return nullptr;
    }

    // Convenience: is this pointer host-accessible?
    // Returns true for every type but DEVICE.
    // Returns false for DEVICE.
    // Returns false if pointer is not in the registry (unknown = not host-accessible).
    bool is_host_accessible(const void * ptr) const {
        const auto info = lookup_copy(ptr);
        if (!info) {
            return false;  // Unknown pointer — conservative: treat as not host-accessible
        }
        return info->type != alloc_type::DEVICE;
    }

    // Convenience: is this pointer on a device?
    bool is_device(const void * ptr) const {
        const auto info = lookup_copy(ptr);
        return info && info->type == alloc_type::DEVICE;
    }

    // Convenience: is this pointer (or an interior pointer of it) a file mapping? A file mapping is CPU-only and no
    // device may read it (llama.cpp-5efe C4; unified_cache::stream_dma refuses it). Returns false for a null or an
    // unregistered pointer.
    bool is_file_mapped(const void * ptr) const {
        const auto info = lookup_copy(ptr);
        return info && info->type == alloc_type::FILE_MAPPED;
    }

    // Convenience: get the sycl::usm::alloc equivalent for compatibility with existing code.
    // Note: this header does NOT include sycl.hpp — callers must convert.
    alloc_type get_alloc_type(const void * ptr) const {
        const auto info = lookup_copy(ptr);
        if (!info) {
            return alloc_type::UNKNOWN;  // Not registered — caller must handle
        }
        return info->type;
    }

    // Get owning device ID. Returns -1 for host/mmap or unknown pointers.
    int owning_device(const void * ptr) const {
        const auto info = lookup_copy(ptr);
        return info ? info->device_id : -1;
    }

    // Total device bytes tracked for a given device (lock-free atomic read).
    size_t total_device_bytes(int device_id) const {
        if (device_id < 0 || device_id >= MAX_DEVICES) {
            return 0;
        }
        return device_bytes_[device_id].load(std::memory_order_relaxed);
    }

    // Number of registered allocations (for debugging/testing).
    size_t size() const {
        std::shared_lock<std::shared_mutex> lock(mu_);
        return entries_.size();
    }

    // Clear all entries (for testing only).
    void clear() {
        std::unique_lock<std::shared_mutex> lock(mu_);
        entries_.clear();
    }

    static constexpr int MAX_DEVICES = 16;

  private:
    alloc_registry() {
        entries_.reserve(4096);  // Pre-allocate for typical model weight count
        for (int i = 0; i < MAX_DEVICES; ++i) {
            device_bytes_[i].store(0, std::memory_order_relaxed);
        }
    }

    mutable std::shared_mutex            mu_;
    std::vector<alloc_info>              entries_;
    std::atomic<size_t>                  device_bytes_[MAX_DEVICES]{};
};

// Convert alloc_type to sycl::usm::alloc (for interop with existing code).
// Must be called from files that include sycl/sycl.hpp.
// Not defined here to keep this header sycl-free.
//
// Usage in .cpp files:
//   sycl::usm::alloc sycl_type = to_sycl_alloc(registry_type);
//
// Inline in caller:
//   switch (type) {
//       case alloc_type::DEVICE:      return sycl::usm::alloc::device;
//       case alloc_type::HOST_PINNED: return sycl::usm::alloc::host;
//       case alloc_type::SHARED:      return sycl::usm::alloc::shared;
//       case alloc_type::HOST_MALLOC:
//       case alloc_type::HOST_OWNED_ELSEWHERE:
//       case alloc_type::FILE_MAPPED:
//       case alloc_type::HOST_CPU:    return sycl::usm::alloc::unknown;  // not USM
//       case alloc_type::UNKNOWN:     return sycl::usm::alloc::unknown;
//   }

}  // namespace ggml_sycl

#endif  // GGML_SYCL_ALLOC_REGISTRY_HPP
