#pragma once

// Shared by the live device tests of the prompt path (test-sycl-q4-prompt-device, test-sycl-q4-int8-device,
// test-sycl-norm-prompt-device): the row counts they run at, device buffers from the unified cache, output buffers
// with guard rows behind the last real row, the buffer of a reference graph, and the timing of the ordinary oneDNN
// route beside the kernels.

#include "common.hpp"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "mem-ops.hpp"
#include "q4-prompt-split.hpp"
#include "unified-cache.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

namespace prompt_rows_test {

// The floor, counts that are no multiple of 32, both sides of the one-row-tile limit, and the full batch.
constexpr int compare_rows[] = { 512, 500, 448, 257, 256, 128, 96, q4_prompt_rows_floor };
constexpr int timing_rows[]  = { q4_prompt_rows_floor, 96, 128, 256, 384, 448, 512 };
constexpr int guard_rows     = 32;  // a kernel thread works on 32 rows

constexpr uint8_t guard_byte = 0xA5;

inline void require(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

// Device buffers from the unified cache and the copies to and from them.
struct gpu_io {
    sycl::queue & q;
    int           device;

    ggml_sycl::mem_handle alloc(size_t bytes) const {
        ggml_sycl::alloc_request req{};
        req.queue                          = &q;
        req.device                         = device;
        req.size                           = bytes;
        req.intent.role                    = ggml_sycl::alloc_role::COMPUTE;
        req.intent.category                = ggml_sycl::runtime_category::COMPUTE;
        req.intent.constraints.must_device = true;
        ggml_sycl::mem_handle         h    = ggml_sycl::unified_allocate(req);
        const ggml_sycl::resolved_ptr r    = h.resolve(device);
        require(h.valid() && r.on_device && r.ptr != nullptr, "device compute allocation failed");
        return h;
    }

    void * ptr(const ggml_sycl::mem_handle & h) const { return h.resolve(device).ptr; }

    void upload(const ggml_sycl::mem_handle & dst, const void * src, size_t bytes) const {
        ggml_sycl::mem_handle src_h =
            ggml_sycl_memcpy_handle_for_raw_ptr(src, -1, GGML_LAYOUT_AOS, false, false, bytes);
        ggml_sycl::mem_copy_async(dst, src_h, bytes, q).wait_and_throw();
    }

    void download(void * dst, const ggml_sycl::mem_handle & src, size_t bytes) const {
        ggml_sycl::mem_handle dst_h =
            ggml_sycl_memcpy_handle_for_raw_ptr(dst, -1, GGML_LAYOUT_AOS, false, false, bytes);
        ggml_sycl::mem_copy_async(dst_h, src, bytes, q).wait_and_throw();
    }

    ggml_sycl::mem_handle alloc_bytes(const std::vector<uint8_t> & data) const {
        ggml_sycl::mem_handle h = alloc(data.size());
        upload(h, data.data(), data.size());
        return h;
    }

    // The first `rows` rows of the F16 activation, then guard rows of NaN.
    ggml_sycl::mem_handle alloc_activation(const std::vector<uint16_t> & act, int64_t k, int rows) const {
        std::vector<uint16_t> h(static_cast<size_t>(rows + guard_rows) * static_cast<size_t>(k), 0x7E00);
        std::copy(act.begin(), act.begin() + static_cast<std::ptrdiff_t>(rows) * k, h.begin());
        ggml_sycl::mem_handle out = alloc(h.size() * sizeof(uint16_t));
        upload(out, h.data(), h.size() * sizeof(uint16_t));
        return out;
    }
};

// A buffer a kernel writes: `rows` rows of `row_bytes`, guard rows behind them, all filled with guard_byte.
struct guarded {
    ggml_sycl::mem_handle h;
    size_t                live = 0;
    size_t                all  = 0;

    guarded(const gpu_io & gpu, size_t row_bytes, int rows) :
        live(row_bytes * static_cast<size_t>(rows)),
        all(row_bytes * static_cast<size_t>(rows + guard_rows)) {
        const std::vector<uint8_t> fill(all, guard_byte);
        h = gpu.alloc_bytes(fill);
    }

    // Copies the real rows to `dst` and returns whether the guard rows are unchanged.
    bool read(const gpu_io & gpu, void * dst, const char * shape, int rows) const {
        std::vector<uint8_t> got(all);
        gpu.download(got.data(), h, all);
        std::memcpy(dst, got.data(), live);
        for (size_t i = live; i < all; ++i) {
            if (got[i] != guard_byte) {
                std::fprintf(stderr, "  OUT OF BOUNDS %s rows %d: byte %zu past the last row was written\n", shape,
                             rows, i - live);
                return false;
            }
        }
        return true;
    }
};

// Median wall time of `run`, which submits one group and waits for it. `run` is first repeated for warm_ms: the
// first launches of a process have read slow.
inline double median_ms(const std::function<void()> & run) {
    constexpr int       timed   = 7;
    constexpr double    warm_ms = 100;
    std::vector<double> ms(timed);
    const auto          warm_start = std::chrono::steady_clock::now();
    do {
        run();
    } while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - warm_start).count() <
             warm_ms);
    for (double & v : ms) {
        const auto start = std::chrono::steady_clock::now();
        run();
        v = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    std::sort(ms.begin(), ms.end());
    return ms[timed / 2];
}

// The buffer of a reference graph's tensors, asked for inside the scheduler's compute-allocation scope, as a llama
// context asks for its compute buffers: the arena serves it, from the RUNTIME zone or else the KV zone. Outside the
// scope a buffer that misses the RUNTIME zone is raw device memory, and unified_free_record releases a raw
// allocation with sycl::free but keeps its alloc_registry entry. A later raw buffer over part of that address range
// can then hold tensors the backend cannot resolve, and their MUL_MAT is not computed. A buffer inside the arena has
// no registry entry of its own to go stale. Returns null when the allocation fails.
inline ggml_backend_buffer_t alloc_reference_tensors(ggml_context * ctx, ggml_backend_t backend) {
    struct compute_scope {
        compute_scope() { ggml_backend_sycl_compute_alloc_scope(true); }

        ~compute_scope() { ggml_backend_sycl_compute_alloc_scope(false); }
    } scope;

    return ggml_backend_alloc_ctx_tensors(ctx, backend);
}

struct q4_weight {
    std::vector<uint8_t> bytes;
    int64_t              k = 0;
    int64_t              n = 0;
};

// The ordinary route's time for one group: the MUL_MATs of `w` by the same activation as one ggml graph. With `ffn`
// the three weights are gate, up and down, and down reads the SWIGLU of the first two.
inline double reference_group_ms(ggml_backend_t                         backend,
                                 const std::vector<const q4_weight *> & w,
                                 bool                                   ffn,
                                 const std::vector<float> &             act,
                                 int64_t                                k,
                                 int                                    rows) {
    ggml_init_params params = {
        /*.mem_size   =*/ggml_tensor_overhead() * 32 + ggml_graph_overhead() + 4096,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), &ggml_free);
    require(ctx != nullptr, "ggml_init failed");

    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, rows);
    ggml_set_name(x, "q4prompt.time.act");
    std::vector<ggml_tensor *> wt;
    for (size_t i = 0; i < w.size(); ++i) {
        wt.push_back(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, w[i]->k, w[i]->n));
        ggml_format_name(wt.back(), "q4prompt.time.weight_%zu", i);
    }
    std::vector<ggml_tensor *> out;
    if (ffn) {
        ggml_tensor * gate = ggml_mul_mat(ctx.get(), wt[0], x);
        ggml_tensor * up   = ggml_mul_mat(ctx.get(), wt[1], x);
        out.push_back(ggml_mul_mat(ctx.get(), wt[2], ggml_swiglu_split(ctx.get(), gate, up)));
    } else {
        for (ggml_tensor * t : wt) {
            out.push_back(ggml_mul_mat(ctx.get(), t, x));
        }
    }
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    for (ggml_tensor * t : out) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
    }
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
        alloc_reference_tensors(ctx.get(), backend), &ggml_backend_buffer_free);
    require(buf != nullptr, "reference: ggml_backend_alloc_ctx_tensors failed");
    for (size_t i = 0; i < w.size(); ++i) {
        ggml_backend_tensor_set(wt[i], w[i]->bytes.data(), 0, w[i]->bytes.size());
    }
    ggml_backend_tensor_set(x, act.data(), 0, ggml_nbytes(x));
    return median_ms([&]() {
        require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "reference graph failed");
        ggml_backend_synchronize(backend);
    });
}

}  // namespace prompt_rows_test
