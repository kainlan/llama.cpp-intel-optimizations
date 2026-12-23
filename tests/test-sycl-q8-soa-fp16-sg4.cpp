// Device test of the Q8_0 SOA to row-major FP16 converter (llama.cpp-hz8c): the production entry point
// dequantize_row_q8_0_soa_to_fp16_rowmajor, which dispatches to the sg4 kernel for eligible shapes and keeps the scalar
// kernel for the rest, must reproduce a host oracle bit for bit, guards included. No model, no ggml graph, no unified
// cache: USM on the one selected device.
//
// Per case: the quant and scale planes hold int8 extremes, signed zeros and normal f16 scales (no NaN or overflow, so
// the poison pattern cannot be a valid answer); the output buffer is pre-filled with a poison pattern with 1 KiB guards
// on both sides; the source (guards included) must be unmodified; the event recorded through
// ggml_sycl::dense_f16_record_conversion must be the one returned in out_event, with the source pointer and the SOA
// layout. Cases cover the eligible shapes, each off-by-one block count, a partial row and both pointer misalignments.
// A second table runs the sg4 entry directly on block counts below the production threshold, down to one 256-lane
// group (32 blocks), and checks the production entry on the same data.
//
// Run:    ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build/bin/test-sycl-q8-soa-fp16-sg4
// Timing: ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build/bin/test-sycl-q8-soa-fp16-sg4 --timing [rounds]
// Timing mode alternates the scalar kernel (blocks_per_row 4, which is never eligible; the kernel treats rows
// independently, so the data and the output are the same) and the sg4 kernel, for block counts from one group up to the
// production threshold, checks the bits of the sg4 arm, and prints the median device time and the number of paired wins
// per block count. It asserts nothing about speed. Exit 77 when no GPU is visible; a skip is not a pass.

#include "ggml-common.h"
#include "ggml-sycl/convert.hpp"
#include "ggml-sycl/dense-f16-profile.hpp"
#include "ggml-sycl/q8-soa-fp16-sg4.hpp"
#include "ggml-sycl/tests/sycl-test-skip.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <vector>

namespace {

constexpr size_t   guard  = 1024;  // bytes, both sides
constexpr uint16_t poison = 0x7e55;

struct shape {
    const char * name;
    int64_t      bpr, n;
    bool         fast;
    size_t       in_shift = 0, out_shift = 0;  // bytes
};

const shape cases[] = {
    { "tiny", 1, 1, false },
    { "short-wg", 8, 65532, false },
    { "below", 8, 65535, false },
    { "exact", 8, 65536, true },
    { "above", 8, 65537, false },
    { "next-wg", 8, 65540, true },
    { "partial-row", 7, 131072, false },
    { "src+2", 8, 65536, false, 2 },
    { "dst+2", 8, 65536, false, 0, 2 },
    { "shifted", 8, 65536, true, 16, 16 },
    { "ffn-gate-up", 208, 19968, true },
    { "ffn-down", 624, 6656, true },
    { "q", 208, 4096, true },
};

std::vector<int8_t> make_source(size_t nb, size_t shift, uint32_t seed) {
    std::vector<int8_t> src(guard * 2 + shift + nb * 34, 0x5a);
    auto *              q         = src.data() + guard + shift;
    auto *              d         = q + nb * 32;
    constexpr uint16_t  special[] = { 0, 0x8000, 0x3c00, 0xbc00, 0x0400, 0x8400, 0x3555, 0xb555 };
    constexpr int8_t    edge[]    = { -128, -127, -1, 0, 1, 63, 126, 127 };
    for (size_t b = 0; b < nb; ++b) {
        seed = seed * 1664525u + 1013904223u;
        const uint16_t scale =
            b % 1024 < 8 ? special[b % 8] : uint16_t((seed & 0x8000) | (0x1000 + ((seed >> 16) % 0x3000)));
        std::memcpy(d + b * 2, &scale, 2);
        for (size_t j = 0; j < 32; ++j) {
            seed          = seed * 1664525u + 1013904223u;
            q[b * 32 + j] = b % 1024 < 8 && j < 8 ? edge[j] : int8_t(seed >> 24);
        }
    }
    return src;
}

// out[(guard + shift) / 2 + i] = half(float(d[b]) * float(q[i])), poison everywhere else.
std::vector<uint16_t> oracle(const int8_t * q, size_t nb, size_t shift) {
    std::vector<uint16_t> out(guard + shift / 2 + nb * 32, poison);
    auto *                y = out.data() + (guard + shift) / 2;
    for (size_t b = 0; b < nb; ++b) {
        _Float16 d;
        std::memcpy(&d, q + nb * 32 + b * 2, 2);
        for (size_t j = 0; j < 32; ++j) {
            const size_t   i = b * 32 + j;
            const _Float16 h = static_cast<_Float16>(float(d) * float(q[i]));
            std::memcpy(&y[i], &h, 2);
        }
    }
    return out;
}

struct buffers {
    sycl::queue & q;
    int8_t *      src;
    sycl::half *  dst;
    size_t        src_bytes, dst_halves;

    buffers(sycl::queue & queue, size_t nb, size_t in_shift, size_t out_shift) : q(queue) {
        src_bytes  = 2 * guard + in_shift + 34 * nb;
        dst_halves = guard + out_shift / 2 + 32 * nb;
        src        = sycl::aligned_alloc_device<int8_t>(64, src_bytes, q);
        dst        = sycl::aligned_alloc_device<sycl::half>(64, dst_halves, q);
        if (!src || !dst) {
            std::fprintf(stderr, "USM allocation failed\n");
            std::exit(1);
        }
    }

    buffers(const buffers &) = delete;

    ~buffers() {
        sycl::free(src, q);
        sycl::free(dst, q);
    }
};

int g_checks = 0;
int g_failed = 0;

bool check_output(const char *                  what,
                  const std::vector<uint16_t> & actual,
                  const std::vector<uint16_t> & expect,
                  size_t                        out_shift) {
    ++g_checks;
    if (actual.size() != expect.size()) {
        std::fprintf(stderr, "FAIL %s: size mismatch\n", what);
        ++g_failed;
        return false;
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expect[i]) {
            std::fprintf(stderr, "FAIL %s: half_index=%td expected=%04x got=%04x\n", what,
                         ptrdiff_t(i) - ptrdiff_t((guard + out_shift) / 2), expect[i], actual[i]);
            ++g_failed;
            return false;
        }
    }
    return true;
}

void run_case(sycl::queue & q, const shape & c, uint32_t seed) {
    const size_t nb     = size_t(c.bpr) * size_t(c.n);
    const auto   input  = make_source(nb, c.in_shift, seed);
    const auto   expect = oracle(input.data() + guard + c.in_shift, nb, c.out_shift);
    buffers      b(q, nb, c.in_shift, c.out_shift);
    auto *       src = b.src + guard + c.in_shift;
    auto *       dst = b.dst + (guard + c.out_shift) / 2;

    const bool fast = ggml_sycl_q8_0_soa_fp16_sg4_eligible(c.bpr, c.n, uintptr_t(src), uintptr_t(dst));
    ++g_checks;
    if (fast != c.fast) {
        std::fprintf(stderr, "FAIL %s: eligibility %d, expected %d\n", c.name, fast, c.fast);
        ++g_failed;
        return;
    }

    q.memcpy(b.src, input.data(), input.size()).wait_and_throw();
    std::vector<uint16_t> actual(b.dst_halves, poison);
    q.memcpy(b.dst, actual.data(), actual.size() * 2).wait_and_throw();

    ggml_sycl::dense_f16_events sink(&q);
    sycl::event                 ev;
    dequantize_row_q8_0_soa_to_fp16_rowmajor(src, dst, int(c.bpr), int(c.n), &q, &ev);
    q.wait_and_throw();
    q.memcpy(actual.data(), b.dst, actual.size() * 2).wait_and_throw();
    std::vector<int8_t> mirror(input.size());
    q.memcpy(mirror.data(), b.src, mirror.size()).wait_and_throw();

    ++g_checks;
    if (!sink.weight || *sink.weight != ev || sink.source != src || sink.layout != GGML_LAYOUT_SOA || sink.activation) {
        std::fprintf(stderr, "FAIL %s: the recorded conversion event is not the returned one\n", c.name);
        ++g_failed;
    }
    ++g_checks;
    if (mirror != input) {
        std::fprintf(stderr, "FAIL %s: the source or its guards were modified\n", c.name);
        ++g_failed;
    }
    if (check_output(c.name, actual, expect, c.out_shift)) {
        std::printf("PASS %s path=%s %zu halfs + guards\n", c.name, fast ? "sg4" : "scalar", nb * 32);
    }
}

// Block counts below the production threshold: the sg4 entry directly, and the production entry (scalar there).
void run_small(sycl::queue & q, size_t nb, uint32_t seed) {
    const auto input  = make_source(nb, 0, seed);
    const auto expect = oracle(input.data() + guard, nb, 0);
    buffers    b(q, nb, 0, 0);
    auto *     src = b.src + guard;
    auto *     dst = b.dst + guard / 2;
    for (int arm = 0; arm < 2; ++arm) {
        q.memcpy(b.src, input.data(), input.size()).wait_and_throw();
        std::vector<uint16_t> actual(b.dst_halves, poison);
        q.memcpy(b.dst, actual.data(), actual.size() * 2).wait_and_throw();
        if (arm == 0) {
            dequantize_q8_0_soa_to_fp16_sg4(src, dst, nb, &q).wait_and_throw();
        } else {
            dequantize_row_q8_0_soa_to_fp16_rowmajor(src, dst, 8, int(nb / 8), &q);
        }
        q.wait_and_throw();
        q.memcpy(actual.data(), b.dst, actual.size() * 2).wait_and_throw();
        char label[96];
        std::snprintf(label, sizeof(label), "small-%zu %s", nb, arm == 0 ? "sg4" : "production");
        if (check_output(label, actual, expect, 0)) {
            std::printf("PASS %s\n", label);
        }
    }
}

double us(const sycl::event & e) {
    using namespace sycl::info::event_profiling;
    return double(e.get_profiling_info<command_end>() - e.get_profiling_info<command_start>()) / 1000.;
}

double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    return (x[x.size() / 2 - 1] + x[x.size() / 2]) / 2;
}

void time_blocks(sycl::queue & q, size_t nb, int rounds, uint32_t seed) {
    const auto input  = make_source(nb, 0, seed);
    const auto expect = oracle(input.data() + guard, nb, 0);
    buffers    b(q, nb, 0, 0);
    auto *     src = b.src + guard;
    auto *     dst = b.dst + guard / 2;
    q.memcpy(b.src, input.data(), input.size()).wait_and_throw();
    std::vector<sycl::event> scalar, sg4;
    for (int r = -2; r < rounds; ++r) {
        sycl::event s, g;
        auto        run_scalar = [&] {
            dequantize_row_q8_0_soa_to_fp16_rowmajor(src, dst, 4, int(nb / 4), &q, &s);
        };
        auto run_sg4 = [&] {
            g = dequantize_q8_0_soa_to_fp16_sg4(src, dst, nb, &q);
        };
        if (r % 2 == 0) {
            run_scalar();
            run_sg4();
        } else {
            run_sg4();
            run_scalar();
        }
        q.wait_and_throw();
        if (r >= 0) {
            scalar.push_back(s);
            sg4.push_back(g);
        }
    }
    // The last launch of the final round decides what the buffer holds: rerun sg4 alone and check its bits.
    std::vector<uint16_t> actual(b.dst_halves, poison);
    q.memcpy(b.dst, actual.data(), actual.size() * 2).wait_and_throw();
    dequantize_q8_0_soa_to_fp16_sg4(src, dst, nb, &q).wait_and_throw();
    q.memcpy(actual.data(), b.dst, actual.size() * 2).wait_and_throw();
    check_output("timing sg4 output", actual, expect, 0);
    std::vector<double> t_scalar, t_sg4;
    int                 wins = 0;
    for (int r = 0; r < rounds; ++r) {
        t_scalar.push_back(us(scalar[r]));
        t_sg4.push_back(us(sg4[r]));
        wins += t_sg4.back() < t_scalar.back();
    }
    std::printf("TIMING nb=%zu (%zu halfs) median_scalar_us=%.3f median_sg4_us=%.3f wins=%d/%d\n", nb, nb * 32,
                median(t_scalar), median(t_sg4), wins, rounds);
}

}  // namespace

int main(int argc, char ** argv) {
    auto dev = sycl_test_require_gpu("the Q8_0 SOA to FP16 converter");
    if (!dev) {
        return SYCL_TEST_SKIP;
    }
    sycl::queue q(*dev, { sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{} });
    std::printf("device=%s\n", dev->get_info<sycl::info::device::name>().c_str());

    if (argc >= 2 && std::strcmp(argv[1], "--timing") == 0) {
        const int rounds = std::max(12, argc >= 3 ? std::atoi(argv[2]) : 12);
        for (size_t nb : { size_t(32), size_t(256), size_t(1024), size_t(4096), size_t(16384), size_t(65536),
                           size_t(262144), k_q8_soa_fp16_sg4_min_blocks }) {
            time_blocks(q, nb, rounds, 7);
        }
        std::printf("%d checks, %d failed\n", g_checks, g_failed);
        return g_failed ? 1 : 0;
    }

    uint32_t seed = 1;
    for (const shape & c : cases) {
        run_case(q, c, seed++);
    }
    for (size_t nb : { size_t(32), size_t(64), size_t(96), size_t(256), size_t(1024), size_t(32768 + 32),
                       k_q8_soa_fp16_sg4_min_blocks - 32 }) {
        run_small(q, nb, seed++);
    }
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
