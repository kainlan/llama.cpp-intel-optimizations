// Exercise the production grouped MMVQ kernel with changing activations and guarded output slices.
#include "ggml-sycl/gpu-arch.hpp"
#include "ggml-sycl/mmvq.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

static void check(sycl::queue & q, int count) {
    constexpr int blocks = 6656 / QK_K;
    constexpr int guard  = 16;
    const int     rows[] = { count == 3 ? 4096 : 19968, count == 3 ? 256 : 19968, count == 3 ? 256 : 0 };
    const int     total  = rows[0] + rows[1] + rows[2];

    std::vector<block_q4_K> weights(total * blocks);
    std::vector<block_q8_1> activation(blocks * QK_K / QK8_1);
    std::vector<float>      output(total + (count + 1) * guard);
    const auto              release = [&](void * p) {
        sycl::free(p, q);
    };
    std::unique_ptr<block_q4_K, decltype(release)> x(sycl::malloc_device<block_q4_K>(weights.size(), q), release);
    std::unique_ptr<block_q8_1, decltype(release)> y(sycl::malloc_device<block_q8_1>(activation.size(), q), release);
    std::unique_ptr<float, decltype(release)>      dst(sycl::malloc_device<float>(output.size(), q), release);
    if (!x || !y || !dst) {
        throw std::bad_alloc();
    }

    // Exact integer dots: one nonzero nibble pair per row pattern, unit scales, zero minima.
    ggml_sycl_q4_projection slices[3];
    int                     offset = 0;
    for (int j = 0; j < count; ++j) {
        slices[j] = { x.get() + offset * blocks, dst.get() + offset + (j + 1) * guard, rows[j] };
        for (int r = 0; r < rows[j]; ++r) {
            for (int b = 0; b < blocks; ++b) {
                auto & w = weights[(offset + r) * blocks + b];
                w.dm     = sycl::half2(1, 0);
                std::memset(w.scales, 0, sizeof(w.scales));
                w.scales[0] = w.scales[1] = 1;
                std::memset(w.qs, 0, sizeof(w.qs));
                w.qs[0] = uint8_t(((j + 1) << 4) | (r % 15 + 1));
            }
        }
        offset += rows[j];
    }
    q.copy(weights.data(), x.get(), weights.size()).wait_and_throw();
    sycl_ex::command_graph graph(q, { sycl_ex::property::graph::assume_buffer_outlives_graph{} });
    graph.begin_recording(q);
    ggml_sycl_mmvq_q4_projections(q, y.get(), blocks, slices, count);
    graph.end_recording(q);
    auto exec = graph.finalize();
    for (int value : { 3, -7 }) {
        for (auto & a : activation) {
            a.ds = sycl::half2(1, value * QK8_1);
            std::memset(a.qs, value, sizeof(a.qs));
        }
        q.copy(activation.data(), y.get(), activation.size());
        q.fill(dst.get(), -123456.f, output.size());
        q.ext_oneapi_graph(exec);
        q.copy(dst.get(), output.data(), output.size()).wait_and_throw();
        size_t i = 0;
        for (int j = 0; j <= count; ++j) {
            for (int g = 0; g < guard; ++g) {
                if (output[i++] != -123456.f) {
                    throw std::runtime_error("overwritten output guard");
                }
            }
            if (j == count) {
                break;
            }
            for (int r = 0; r < rows[j]; ++r) {
                if (output[i++] != blocks * value * (r % 15 + 1 + j + 1)) {
                    throw std::runtime_error("incorrect or stale projection");
                }
            }
        }
    }
}

int main() try {
    for (const auto & device : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (ggml_sycl::family_from_device(device) == ggml_sycl::sycl_gpu_family::ARC_BATTLEMAGE) {
            sycl::queue q(device, sycl::property::queue::in_order{});
            check(q, 2);
            check(q, 3);
            std::puts("Q4_K projection replay: PASS");
            return 0;
        }
    }
    std::puts("SKIP: no Battlemage device");
    return 77;
} catch (const std::exception & e) {
    std::fprintf(stderr, "Q4_K projection replay failed: %s\n", e.what());
    return 1;
}
