#pragma once

// Recycling of a COMPUTE buffer's per-tensor extras across graph rebuilds (llama.cpp-2jim).
//
// Every activation tensor a SYCL compute buffer places gets a ggml_tensor_extra_gpu from init_tensor: the storage
// handle that leases the buffer's own arena range, the resolved-pointer cache, the buffer-scoped provenance. A rebuilt
// graph is a fresh set of ggml_tensor structs, so before this pool every rebuild created one extra per tensor, and the
// buffer reset two rebuilds later released them again. On a model whose graph alternates shape (a prompt after a
// decode, a decode after a prompt), that churn was the cost of the shape change: measured on the B70 with a 52-layer
// model, 1496 creations and 1913 releases, about 11 of the 18 ms ggml_backend_sched_alloc_splits took.
//
// The extras released at a reset belong to the graph two rebuilds back, which, when the shape alternates, is exactly
// the graph the next rebuild builds again: the same tensor names at the same buffer offsets with the same shapes. So the
// reset parks those extras here instead of releasing them, and init_tensor adopts a parked extra for a tensor whose key
// matches the one the extra was made for. The key is everything that names "the same tensor of the same graph": name,
// op, type, flags, shape, strides, the byte offset of its data in this buffer and, for a view, its offset into the
// source. An adopted extra is then what graph reuse would have kept for that tensor.
//
// A decode step whose row count changed can match nothing (shapes and offsets move), so a tensor with no match takes
// any parked extra, and the backend resets it to the state of a fresh one before use (llama.cpp-lre8): same
// allocation, no old tensor's state. It may take an extra that a later tensor would have adopted; that tensor then
// takes another the same way, or a new one if none is left. What no tensor takes by the next reset is released there.
//
// Ownership does not move: a parked extra keeps the one reference tensor_extras held, so the buffer still owns it, its
// storage handle still leases the same range, and the buffer's destructor releases what is still parked. The pool holds
// at most one graph's extras, so a buffer holds at most three graphs' worth where it held two.
//
// The pool is keyed by the plan slot (buffer offset plus tensor identity), never by a tensor pointer: a parked extra's
// tensor struct no longer exists. Header-only and free of SYCL so tests/test-sycl-compute-extra-recycle.cpp can drive
// it on the host.

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>

struct ggml_sycl_compute_extra_key {
    char    name[GGML_MAX_NAME];
    int32_t op;
    int32_t type;
    int32_t flags;
    int32_t is_view;
    int64_t ne[GGML_MAX_DIMS];
    size_t  nb[GGML_MAX_DIMS];
    size_t  offset;     // byte offset of the tensor's data in the buffer
    size_t  view_offs;  // a view's offset into its source, 0 for a tensor that owns its bytes

    bool operator==(const ggml_sycl_compute_extra_key & other) const {
        return op == other.op && type == other.type && flags == other.flags && is_view == other.is_view &&
               offset == other.offset && view_offs == other.view_offs && std::memcmp(ne, other.ne, sizeof(ne)) == 0 &&
               std::memcmp(nb, other.nb, sizeof(nb)) == 0 && std::strncmp(name, other.name, GGML_MAX_NAME) == 0;
    }

    uint64_t hash() const {
        // FNV-1a over the fields that separate tensors in one graph; equality still compares every field.
        uint64_t h   = 1469598103934665603ull;
        auto     mix = [&h](const void * p, size_t n) {
            const unsigned char * c = static_cast<const unsigned char *>(p);
            for (size_t i = 0; i < n; ++i) {
                h ^= c[i];
                h *= 1099511628211ull;
            }
        };
        mix(&offset, sizeof(offset));
        mix(&view_offs, sizeof(view_offs));
        mix(&op, sizeof(op));
        mix(ne, sizeof(ne));
        mix(name, std::strlen(name));
        return h;
    }
};

// The key of `tensor`, whose data is at `data`, in a buffer whose bytes are [base, base + size). `data` is passed in
// because a view's address is its source's plus view_offs before init_tensor stores it. False when the data is not
// inside that range, which leaves the tensor out of recycling.
static inline bool ggml_sycl_compute_extra_key_make(const ggml_tensor *           tensor,
                                                    const void *                  data,
                                                    const void *                  base,
                                                    size_t                        size,
                                                    ggml_sycl_compute_extra_key * out) {
    if (tensor == nullptr || data == nullptr || base == nullptr || out == nullptr) {
        return false;
    }
    const char * b = static_cast<const char *>(base);
    const char * d = static_cast<const char *>(data);
    if (d < b || static_cast<size_t>(d - b) >= size) {
        return false;
    }
    std::memset(out, 0, sizeof(*out));
    std::strncpy(out->name, tensor->name, GGML_MAX_NAME - 1);
    out->op        = static_cast<int32_t>(tensor->op);
    out->type      = static_cast<int32_t>(tensor->type);
    out->flags     = tensor->flags;
    out->is_view   = tensor->view_src != nullptr ? 1 : 0;
    out->offset    = static_cast<size_t>(d - b);
    out->view_offs = tensor->view_src != nullptr ? tensor->view_offs : 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        out->ne[i] = tensor->ne[i];
        out->nb[i] = tensor->nb[i];
    }
    return true;
}

// Whether `extra` names no storage but its own buffer's: its slot for `device` lies in [base, base + size) and its slots
// for the other devices are empty. Dispatch can publish a copy on another device, or a replacement on this one, in the
// extra (publish_existing_storage_handle_for_device). A rebuilt graph must not find that copy: it holds the earlier
// graph's data, and a consumer on that device would read it instead of staging the new value. So an extra that carries
// one is released at the reset, as before recycling, which also ends its lease on time.
template <typename Extra>
static inline bool ggml_sycl_compute_extra_holds_only_own_storage(const Extra & extra,
                                                                  int           device,
                                                                  int           n_devices,
                                                                  const void *  base,
                                                                  size_t        size) {
    const char * b = static_cast<const char *>(base);
    const char * d = static_cast<const char *>(extra.data_device[device]);
    if (b == nullptr || d == nullptr || d < b || static_cast<size_t>(d - b) >= size) {
        return false;
    }
    for (int i = 0; i < n_devices; ++i) {
        if (i != device && (extra.data_device[i] != nullptr || extra.data_handle[i].valid())) {
            return false;
        }
    }
    return true;
}

// The pool. Extra is ggml_tensor_extra_gpu in the backend and a stand-in type in the host test. Single-threaded, like
// the tensor_extras vector it sits next to: init_tensor and buffer_reset run on the thread that allocates the graph.
template <typename Extra> class ggml_sycl_compute_extra_pool {
  public:
    // Record the key of an extra that tensor_extras owns, so a later park() can file it.
    void note(Extra * extra, const ggml_sycl_compute_extra_key & key) { keys_[extra] = key; }

    // Drop the key of an extra that is being released.
    void forget(Extra * extra) { keys_.erase(extra); }

    // Take ownership of a stale extra. False when it has no noted key: the caller releases it as before.
    bool park(Extra * extra) {
        auto it = keys_.find(extra);
        if (it == keys_.end()) {
            return false;
        }
        parked_.emplace(it->second.hash(), extra);
        return true;
    }

    // Hand back a parked extra made for `key`, or nullptr. The caller owns the returned extra's reference again; its
    // key stays noted, since the tensor that adopts it has that same key.
    Extra * adopt(const ggml_sycl_compute_extra_key & key) {
        auto range = parked_.equal_range(key.hash());
        for (auto it = range.first; it != range.second; ++it) {
            auto k = keys_.find(it->second);
            if (k != keys_.end() && k->second == key) {
                Extra * extra = it->second;
                parked_.erase(it);
                return extra;
            }
        }
        return nullptr;
    }

    // Hand back any parked extra, whatever its key, or nullptr. The caller owns its reference and must reset the
    // extra before use. Its stale key stays noted until the caller notes the new one.
    Extra * take_any() {
        if (parked_.empty()) {
            return nullptr;
        }
        auto    it    = parked_.begin();
        Extra * extra = it->second;
        parked_.erase(it);
        return extra;
    }

    // Remove every parked extra and pass each to `release`, which owns it from then on.
    template <typename F> void drain(F && release) {
        for (auto & entry : parked_) {
            keys_.erase(entry.second);
            release(entry.second);
        }
        parked_.clear();
    }

    size_t parked() const { return parked_.size(); }

    size_t noted() const { return keys_.size(); }

  private:
    std::unordered_map<Extra *, ggml_sycl_compute_extra_key> keys_;
    std::unordered_multimap<uint64_t, Extra *>               parked_;
};
