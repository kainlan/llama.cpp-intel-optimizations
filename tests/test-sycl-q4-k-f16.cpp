// Check the production AOS converter and its profiling event at the Xe2 block-transfer boundary.
#include "ggml-sycl/convert.hpp"
#include "ggml-sycl/dense-f16-profile.hpp"
#include "ggml-sycl/get-rows-kquant.hpp"
#include "ggml-sycl/gpu-arch.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

static int check_activation(sycl::queue & q) {
    constexpr size_t threshold = 1 << 21;
    constexpr size_t guard     = 8;
    constexpr size_t capacity  = 6656 * 512;
    const auto       convert   = ggml_get_to_fp16_sycl_for_layout(GGML_TYPE_F32, GGML_LAYOUT_AOS);
    if (!convert) {
        throw std::runtime_error("missing activation converter");
    }

    std::mt19937       rng(42);
    std::vector<float> input(capacity);
    for (auto & x : input) {
        const uint32_t bits = rng();
        std::memcpy(&x, &bits, sizeof(x));
    }
    const float edges[] = { 0.f, -0.f, 0x1p-25f, -0x1p-24f, 0x1p-14f, 1.f + 0x1p-11f, 65504.f, 65520.f };
    std::memcpy(input.data(), edges, sizeof(edges));
    std::vector<sycl::half> result(capacity + 2 * guard);
    std::vector<sycl::half> reference(capacity);
    const auto              release = [&](void * p) {
        sycl::free(p, q);
    };
    std::unique_ptr<float, decltype(release)>      src(sycl::aligned_alloc_device<float>(16, capacity + 1, q), release);
    std::unique_ptr<sycl::half, decltype(release)> dst(sycl::aligned_alloc_device<sycl::half>(16, result.size(), q),
                                                       release);
    if (!src || !dst) {
        throw std::bad_alloc();
    }

    // A one-element offset forces the scalar path. Compare device bits, including NaN payloads.
    q.copy(input.data(), src.get() + 1, capacity);
    convert(src.get() + 1, dst.get(), capacity, &q);
    q.copy(dst.get(), reference.data(), capacity).wait_and_throw();
    q.copy(input.data(), src.get(), capacity);
    for (size_t n : { threshold - 1024, threshold, threshold + 1, capacity }) {
        for (size_t first : { guard, guard - 1 }) {
            q.memset(dst.get(), 0x5a, result.size() * sizeof(sycl::half));
            ggml_sycl::dense_f16_events events(&q);
            convert(src.get(), dst.get() + first, n, &q);
            q.copy(dst.get(), result.data(), result.size()).wait_and_throw();
            if (!events.activation || events.weight || events.source) {
                throw std::runtime_error("missing or misclassified activation event");
            }
            if (std::memcmp(reference.data(), result.data() + first, n * sizeof(sycl::half))) {
                throw std::runtime_error("activation bits changed");
            }
            for (size_t i = 0; i < result.size(); ++i) {
                if (i < first || i >= first + n) {
                    const uint16_t poison = 0x5a5a;
                    if (std::memcmp(&result[i], &poison, sizeof(poison))) {
                        throw std::runtime_error("activation output guard overwritten");
                    }
                }
            }
        }
    }
    std::puts("PASS: F32 activation half bits, output guards and activation events");
    return 0;
}

static int check(sycl::queue & q) {
    constexpr size_t threshold = 65536;
    constexpr size_t capacity  = threshold + 4;
    constexpr size_t guard     = 8;
    const auto       convert   = ggml_get_to_fp16_sycl_for_layout(GGML_TYPE_Q4_K, GGML_LAYOUT_AOS);
    if (!convert) {
        throw std::runtime_error("missing Q4_K AOS converter");
    }

    std::mt19937            rng(42);
    std::vector<block_q4_K> weights(capacity);
    std::vector<sycl::half> reference(capacity * QK_K);
    for (size_t i = 0; i < capacity; ++i) {
        auto & block = weights[i];
        block.dm =
            sycl::half2(sycl::half((int(rng() % 2049) - 1024) * 1e-6f), sycl::half((int(rng() % 2049) - 1024) * 1e-5f));
        for (auto & s : block.scales) {
            s = uint8_t(rng());
        }
        for (auto & v : block.qs) {
            v = uint8_t(rng());
        }
        if (i < 64) {
            // Signed zero, the smallest subnormal and normal weights, and high scale/min bits.
            const float edge[] = { 0.f, -0.f, 0x1p-24f, 0x1p-14f, 1.f, -1.f, 61.f, 0.03125f };
            block.dm           = sycl::half2(sycl::half(edge[i % 8]), sycl::half(edge[i / 8]));
            std::memset(block.scales, 0xff, sizeof(block.scales));
        }
        for (int j = 0; j < QK_K; ++j) {
            reference[i * QK_K + j] =
                sycl::half(ggml_sycl_get_rows_q4_k_elem(block.dm[0], block.dm[1], block.scales, block.qs, j));
        }
    }

    std::vector<sycl::half> result(reference.size() + 2 * guard);
    const auto              release = [&](void * p) {
        sycl::free(p, q);
    };
    std::unique_ptr<uint8_t, decltype(release)> src(
        sycl::aligned_alloc_device<uint8_t>(16, capacity * sizeof(block_q4_K) + 4, q), release);
    std::unique_ptr<sycl::half, decltype(release)> dst(sycl::aligned_alloc_device<sycl::half>(16, result.size(), q),
                                                       release);
    if (!src || !dst) {
        throw std::bad_alloc();
    }

    struct trial {
        size_t blocks;
        size_t src_bytes;
        size_t dst_halves;
    };

    const trial cases[] = {
        { threshold - 4, 0, 0 },
        { threshold,     0, 0 },
        { threshold + 1, 0, 0 },
        { threshold + 4, 0, 0 },
        { threshold,     4, 0 },
        { threshold,     0, 1 },
    };
    for (const auto & t : cases) {
        auto *       x     = src.get() + t.src_bytes;
        const size_t first = guard + t.dst_halves;
        q.memcpy(x, weights.data(), t.blocks * sizeof(block_q4_K));
        q.memset(dst.get(), 0x5a, result.size() * sizeof(sycl::half));
        ggml_sycl::dense_f16_events events(&q);
        convert(x, dst.get() + first, t.blocks * QK_K, &q);
        q.memcpy(result.data(), dst.get(), result.size() * sizeof(sycl::half)).wait_and_throw();
        if (!events.weight || events.activation || events.source != x || events.layout != GGML_LAYOUT_AOS) {
            throw std::runtime_error("missing or misclassified weight event");
        }
        for (size_t j = 0; j < result.size(); ++j) {
            uint16_t expected = 0x5a5a;
            if (j >= first && j < first + t.blocks * QK_K) {
                std::memcpy(&expected, &reference[j - first], sizeof(expected));
            }
            if (std::memcmp(&expected, &result[j], sizeof(expected))) {
                std::fprintf(stderr, "Q4_K mismatch: blocks=%zu src_bytes=%zu dst_halves=%zu index=%zu\n", t.blocks,
                             t.src_bytes, t.dst_halves, j);
                return 1;
            }
        }
    }
    std::puts("PASS: Q4_K AOS half bits, output guards and weight events");
    return 0;
}

int main() try {
    for (const auto & device : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (ggml_sycl::family_from_device(device) == ggml_sycl::sycl_gpu_family::ARC_BATTLEMAGE) {
            sycl::queue q(device, sycl::property::queue::in_order{});
            return check(q) || check_activation(q);
        }
    }
    std::puts("SKIP: no Battlemage device");
    return 77;
} catch (const std::exception & e) {
    std::fprintf(stderr, "Q4_K conversion failed: %s\n", e.what());
    return 1;
}
