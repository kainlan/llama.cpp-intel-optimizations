#pragma once

// One value per device, for a member that nearly every owner fills for one device only (ggml_tensor_extra_gpu, whose
// activation tensors live on one device). The first device written gets the slot inside the object; a write for a
// second device adds a table for all of them, which stays until the object is destroyed.
//
// Do not hold a reference from operator[] across a slot() write of that device: it may be the shared empty value.
//
// Reading never adds anything: operator[] on a device that was never written, or on an index outside [0, N), yields
// T{}. A write names itself, slot(dev), so that a read through a non-const owner cannot create a slot.
//
// Threads: the two publications (which device owns the inline slot, and the table) are atomic, so a first write for
// one device is safe beside reads and writes of the other devices. Two threads on the same device need the same
// ordering they would need on a plain array element.

#include "ggml.h"

#include <array>
#include <atomic>
#include <utility>

template <typename T, int N> class ggml_sycl_per_device {
  public:
    ggml_sycl_per_device() = default;

    // Values are destroyed from the highest device down, as the elements of an array are.
    ~ggml_sycl_per_device() {
        table_type * table = table_.load(std::memory_order_acquire);
        if (table != nullptr) {
            const int first = inline_device_.load(std::memory_order_acquire);
            std::swap((*table)[first], inline_);
            delete table;
        }
    }

    ggml_sycl_per_device(const ggml_sycl_per_device &)             = delete;
    ggml_sycl_per_device & operator=(const ggml_sycl_per_device &) = delete;

    const T & operator[](int dev) const {
        const T * value = find(dev);
        return value != nullptr ? *value : empty();
    }

    // The slot of `dev`, created on first use. For writes.
    T & slot(int dev) {
        if (dev < 0 || dev >= N) {
            GGML_ABORT("ggml_sycl_per_device: write for device %d, valid 0..%d", dev, N - 1);
        }
        int owner = inline_device_.load(std::memory_order_acquire);
        if (owner == -1 && inline_device_.compare_exchange_strong(owner, dev, std::memory_order_acq_rel)) {
            return inline_;
        }
        if (owner == dev) {
            return inline_;
        }
        table_type * table = table_.load(std::memory_order_acquire);
        if (table == nullptr) {
            table_type * fresh = new table_type{};
            if (table_.compare_exchange_strong(table, fresh, std::memory_order_acq_rel)) {
                table = fresh;
            } else {
                delete fresh;
            }
        }
        return (*table)[static_cast<size_t>(dev)];
    }

    // The slot of `dev` if there is one, else nullptr. A device in the table that was never written holds T{}.
    T * find(int dev) { return const_cast<T *>(static_cast<const ggml_sycl_per_device *>(this)->find(dev)); }

    const T * find(int dev) const {
        if (dev < 0 || dev >= N) {
            return nullptr;
        }
        if (inline_device_.load(std::memory_order_acquire) == dev) {
            return &inline_;
        }
        const table_type * table = table_.load(std::memory_order_acquire);
        return table != nullptr ? &(*table)[static_cast<size_t>(dev)] : nullptr;
    }

    // Empty the slot of `dev`, if there is one.
    void reset(int dev) {
        if (T * value = find(dev)) {
            *value = T{};
        }
    }

    // Empty every slot there is, in device order.
    void reset_all() {
        if (table_.load(std::memory_order_acquire) == nullptr) {
            reset(inline_device_.load(std::memory_order_acquire));  // -1, no slot yet, is out of range
            return;
        }
        for (int dev = 0; dev < N; ++dev) {
            reset(dev);
        }
    }

  private:
    using table_type = std::array<T, static_cast<size_t>(N)>;

    static const T & empty() {
        static const T value{};
        return value;
    }

    std::atomic<int>          inline_device_{ -1 };
    T                         inline_{};
    std::atomic<table_type *> table_{ nullptr };
};
