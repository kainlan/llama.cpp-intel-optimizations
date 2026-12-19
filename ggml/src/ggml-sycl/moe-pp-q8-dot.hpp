#pragma once

#include "common.hpp"

#include <sycl/ext/intel/math/imf_rounding_math.hpp>

namespace ggml_sycl {

constexpr size_t pp_q8_max_blocks = 64;
constexpr size_t pp_q8_tile_rows  = 4;
constexpr size_t pp_q8_tile_cols  = 64;
constexpr size_t pp_q8_threads    = 4 * pp_q8_tile_cols;

struct pp_q8_activation {
    float d;
    int   qs[8];
};

inline bool pp_q8_dot_supported(const XMXCapabilities & caps, size_t blocks) {
    return xmx_capabilities_support_sub_group(caps, 32) && caps.max_work_group_size >= pp_q8_threads &&
           caps.slm_size >= blocks * pp_q8_tile_rows * sizeof(pp_q8_activation);
}

// Diagnostic counterpart of the x86 AVX2 Q8_0 CPU island. Neither input is a host pointer.
inline sycl::event pp_q8_dot_submit(sycl::queue &            queue,
                                    const void *             weights,
                                    const char *             src,
                                    const mmid_row_mapping * maps,
                                    float *                  dst,
                                    size_t                   rows,
                                    size_t                   k,
                                    size_t                   n,
                                    size_t                   ne11,
                                    size_t                   nb11,
                                    size_t                   nb12) {
    GGML_ASSERT(k && k % QK8_0 == 0 && k / QK8_0 <= pp_q8_max_blocks && rows && n && ne11);
    // Four rows share a weight load. Four adjacent subgroup lanes compute one column,
    // each holding two of the CPU's eight accumulators. One work-group covers 64 columns.
    constexpr size_t tile_rows = pp_q8_tile_rows;
    constexpr size_t tile_cols = pp_q8_tile_cols;
    constexpr size_t threads   = pp_q8_threads;
    static_assert(tile_rows * pp_q8_max_blocks <= threads);

    const size_t blocks = k / QK8_0;
    const auto * w      = static_cast<const block_q8_0 *>(weights);
    const size_t groups = (n + tile_cols - 1) / tile_cols;
    return queue.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<pp_q8_activation, 1> act(blocks * tile_rows, cgh);
        const sycl::nd_range<2> grid({ (rows + tile_rows - 1) / tile_rows, groups * threads }, { 1, threads });
        cgh.parallel_for(grid, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t first = it.get_global_id(0) * tile_rows;
            const size_t b     = it.get_local_id(1);
            if (b < blocks * tile_rows) {
                const size_t row = first + b / blocks;
                const auto   map = maps[row < rows ? row : first];
                const auto * x   = reinterpret_cast<const float *>(src + (map.i1 % ne11) * nb11 + map.i2 * nb12) +
                                 (b % blocks) * QK8_0;
                float amax = 0;
                for (int i = 0; i < QK8_0; ++i) {
                    amax = sycl::fmax(amax, sycl::fabs(x[i]));
                }
                // icx's quantize_row_q8_0 multiplies by 1/127 for d, divides for id, then rounds to even.
                const float id = amax == 0 ? 0 : sycl::ext::intel::math::fdiv_rn(127.0f, amax);
                act[b].d       = float(sycl::half(amax * (1.0f / 127.0f)));
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    int8_t bytes[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        bytes[i] = static_cast<int8_t>(sycl::rint(x[4 * l + i] * id));
                    }
                    __builtin_memcpy(&act[b].qs[l], bytes, sizeof(bytes));
                }
            }
            sycl::group_barrier(it.get_group());
            const auto   sg   = it.get_sub_group();
            const size_t lane = sg.get_local_linear_id() % 4;
            const size_t col =
                it.get_group(1) * tile_cols + sg.get_group_linear_id() * 8 + sg.get_local_linear_id() / 4;
            // All lanes participate through the shuffles, including the last partial tile.
            float sums[tile_rows][2] = {};
#pragma unroll 4
            for (size_t j = 0; j < blocks; ++j) {
                const auto & weight = w[(col < n ? col : 0) * blocks + j];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const size_t l = lane + 4 * p;
                    int          u;
                    // The AOS payload is only two-byte aligned.
                    __builtin_memcpy(&u, weight.qs + 4 * l, sizeof(u));
#pragma unroll
                    for (size_t r = 0; r < tile_rows; ++r) {
                        const auto & a   = act[r * blocks + j];
                        const int    dot = ggml_sycl_dp4a(u, a.qs[l], 0);
                        sums[r][p]       = sycl::fma(float(weight.d) * a.d, float(dot), sums[r][p]);
                    }
                }
            }
            // Match hsum_float_8: combine lanes four apart first, then two apart, then adjacent.
#pragma unroll
            for (size_t r = 0; r < tile_rows; ++r) {
                float v = sycl::ext::intel::math::fadd_rn(sums[r][0], sums[r][1]);
                v       = sycl::ext::intel::math::fadd_rn(v, sycl::permute_group_by_xor(sg, v, 2));
                v       = sycl::ext::intel::math::fadd_rn(v, sycl::permute_group_by_xor(sg, v, 1));
                if (lane == 0 && col < n && first + r < rows) {
                    dst[(first + r) * n + col] = v;
                }
            }
        });
    });
}

inline sycl::event pp_q8_dot(sycl::queue &            queue,
                             const void *             weights,
                             const char *             src,
                             const mmid_row_mapping * maps,
                             float *                  dst,
                             size_t                   rows,
                             size_t                   k,
                             size_t                   n,
                             size_t                   ne11,
                             size_t                   nb11,
                             size_t                   nb12) {
    auto submit = [&](sycl::queue & q) {
        return pp_q8_dot_submit(q, weights, src, maps, dst, rows, k, n, ne11, nb11, nb12);
    };
    if (!ggml_sycl_kernel_profile_enabled()) {
        return submit(queue);
    }
    ggml_sycl_profile_label label{};
    label.name       = "moe.pp.staged_dot.q8_0";
    label.category   = "moe.pp.staged_dot";
    label.queue_kind = "compute";
    label.metadata   = "bytes=logical_weight";
    label.device     = ggml_sycl_get_device_id_from_queue(queue);
    label.bytes      = n * (k / QK8_0) * sizeof(block_q8_0);
    return ggml_sycl_profile_submit(queue, label, submit);
}

}  // namespace ggml_sycl
