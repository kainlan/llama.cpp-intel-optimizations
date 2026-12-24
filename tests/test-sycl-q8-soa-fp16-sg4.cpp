// Device test of the Q8_0 SOA to row-major FP16 converters (llama.cpp-hz8c): the production entry point
// dequantize_row_q8_0_soa_kbn_to_fp16_rowmajor, which dispatches to the sg4 kernel for eligible shapes and keeps the
// scalar kernel for the rest, the sg4 entry on its own, the window converter ggml_sycl_dequant_q8_0_window_to_fp16 and
// the device producer reorder_q8_0_aos_to_soa_kbn_sycl, all against ggml's own Q8_0 dequantization of the same AOS
// blocks. No model, no ggml graph, no unified cache: USM on the one selected device.
//
// The SOA input is built from AOS blocks by the host producer of q8-scale-plane.hpp, so the scale of block (matrix m,
// row, kb) sits at element m * matrix_rows * bpr + kb * matrix_rows + row of its matrix's plane. Every converter case
// has several blocks per row and a row count that no block count divides evenly (matrix_rows > 1, bpr > 1, several
// matrices), because a shape with one block or one row maps every order to the same bytes.
//
// Per case: the quant and scale planes hold int8 extremes, signed zeros and normal f16 scales (no NaN or overflow, so
// the poison pattern cannot be a valid answer); the output buffer is pre-filled with a poison pattern with 1 KiB guards
// on both sides; the source (guards included) must be unmodified; the event recorded through
// ggml_sycl::dense_f16_record_conversion must be the one returned in out_event, with the source pointer and the SOA
// layout. Cases cover the eligible shapes, each off-by-one block count, a partial row and both pointer misalignments.
// A second table runs the sg4 entry directly on small block counts, down to one 256-lane group (32 blocks), and checks
// the production entry on the same data.
//
// Every converter also runs on a control buffer whose scale plane is in the previous order (scale of block b at
// element b, the block order of the AOS records). Its result must differ from the oracle; a control that passes means
// the case cannot tell the two orders apart, and that is a failure of the test.
//
// Run:    ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-q8-soa-fp16-sg4
// Timing: ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-q8-soa-fp16-sg4 --timing [rounds]
// Timing mode alternates the scalar kernel (blocks_per_row 4, which is never eligible; it reads the same buffer with
// another row geometry, so its output is not the sg4 output and only its time is used) and the sg4 kernel, for block
// counts from one group up to 524288, checks the bits of the sg4 arm, and prints the median device time and the number
// of paired wins per block count. It asserts nothing about speed. Exit 77 when no GPU is visible; a skip is not a pass.

#include "ggml-common.h"
#include "ggml-sycl/convert.hpp"
#include "ggml-sycl/dense-f16-profile.hpp"
#include "ggml-sycl/q8-scale-plane.hpp"
#include "ggml-sycl/q8-soa-fp16-sg4.hpp"
#include "ggml-sycl/tests/sycl-test-skip.hpp"
#include "ggml.h"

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

// One Q8_0 block as ggml stores it: the f16 scale as raw bits, then 32 int8 quants.
struct aos_block {
    uint16_t d;
    int8_t   qs[32];
};

static_assert(sizeof(aos_block) == sizeof(block_q8_0), "aos_block must match block_q8_0");

struct geometry {
    int64_t bpr, matrix_rows, matrices;

    int64_t total_rows() const { return matrix_rows * matrices; }

    size_t nb() const { return size_t(bpr) * size_t(total_rows()); }
};

struct shape {
    const char * name;
    int64_t      bpr, matrix_rows, matrices;
    bool         fast;
    size_t       in_shift = 0, out_shift = 0;  // bytes

    geometry geo() const { return { bpr, matrix_rows, matrices }; }
};

const shape cases[] = {
    { "tiny", 2, 3, 1, false },
    { "one-group", 8, 4, 1, true },
    { "group-and-tail", 8, 5, 1, false },
    { "fewer-groups", 8, 65532, 1, true },
    { "below", 8, 65535, 1, false },
    { "exact", 8, 65536, 1, true },
    { "above", 8, 65537, 1, false },
    { "next-wg", 8, 65540, 1, true },
    { "partial-row", 7, 131072, 1, false },
    { "src+2", 8, 65536, 1, false, 2 },
    { "dst+2", 8, 65536, 1, false, 0, 2 },
    { "shifted", 8, 65536, 1, true, 16, 16 },
    { "ffn-gate-up", 208, 19968, 1, true },
    { "ffn-down", 624, 6656, 1, true },
    { "q", 208, 4096, 1, true },
    { "two-matrices-6-rows", 8, 6, 2, true },
    { "four-matrices-5-rows", 8, 5, 4, true },
    { "bpr24-11-rows-x4", 24, 11, 4, true },
    { "bpr32-7-rows", 32, 7, 1, true },
    { "bpr32-9-rows-x3", 32, 9, 3, true },
    { "bpr7-9-rows-x3", 7, 9, 3, false },
    { "bpr5-13-rows-x2", 5, 13, 2, false },
    { "bpr8-7-rows-x3", 8, 7, 3, false },
    { "experts-uneven", 208, 1013, 8, true },
};

std::vector<aos_block> make_aos(size_t nb, uint32_t seed) {
    std::vector<aos_block> aos(nb);
    constexpr uint16_t     special[] = { 0, 0x8000, 0x3c00, 0xbc00, 0x0400, 0x8400, 0x3555, 0xb555 };
    constexpr int8_t       edge[]    = { -128, -127, -1, 0, 1, 63, 126, 127 };
    for (size_t b = 0; b < nb; ++b) {
        seed = seed * 1664525u + 1013904223u;
        aos[b].d = b % 1024 < 8 ? special[b % 8] : uint16_t((seed & 0x8000) | (0x1000 + ((seed >> 16) % 0x3000)));
        for (size_t j = 0; j < 32; ++j) {
            seed         = seed * 1664525u + 1013904223u;
            aos[b].qs[j] = b % 1024 < 8 && j < 8 ? edge[j] : int8_t(seed >> 24);
        }
    }
    return aos;
}

// The SOA buffer of the layout, between 0x5a guards: the host producer of q8-scale-plane.hpp.
std::vector<int8_t> make_soa(const std::vector<aos_block> & aos, const geometry & g, size_t shift) {
    std::vector<int8_t> src(guard * 2 + shift + g.nb() * 34, 0x5a);
    ggml_sycl_q8_0_aos_to_soa_kbn_host(src.data() + guard + shift, aos.data(), g.bpr * 32, g.total_rows(),
                                       g.matrix_rows);
    return src;
}

// The same buffer with the scale plane in the previous order: the scale of block b at element b.
std::vector<int8_t> make_old_order(const std::vector<aos_block> & aos, const geometry & g, size_t shift) {
    std::vector<int8_t> src = make_soa(aos, g, shift);
    auto *              d   = src.data() + guard + shift + g.nb() * 32;
    for (size_t b = 0; b < aos.size(); ++b) {
        std::memcpy(d + b * 2, &aos[b].d, 2);
    }
    return src;
}

// f16 bits of ggml's own Q8_0 dequantization of nblocks blocks. The converters compute half(float(d) * float(q)),
// ggml computes q * float(d) in f32; both products are exact in f32, and both round to f16 to nearest even.
void dequant_reference(const aos_block * blocks, size_t nblocks, uint16_t * out) {
    const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (size_t b = 0; b < nblocks; ++b) {
        float f[32];
        traits->to_float(&blocks[b], f, 32);
        for (size_t j = 0; j < 32; ++j) {
            const _Float16 h = static_cast<_Float16>(f[j]);
            std::memcpy(&out[b * 32 + j], &h, 2);
        }
    }
}

// out[(guard + shift) / 2 + i] = reference of block i / 32, poison everywhere else.
std::vector<uint16_t> oracle(const std::vector<aos_block> & aos, size_t shift) {
    std::vector<uint16_t> out(guard + shift / 2 + aos.size() * 32, poison);
    dequant_reference(aos.data(), aos.size(), out.data() + (guard + shift) / 2);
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

// A control run must not reproduce the oracle: if it does, the shape cannot tell the two scale orders apart.
bool check_control_differs(const char *                  what,
                           const std::vector<uint16_t> & actual,
                           const std::vector<uint16_t> & expect) {
    ++g_checks;
    if (actual == expect) {
        std::fprintf(
            stderr, "FAIL %s: the old-order control matches the oracle, the case cannot tell the orders apart\n", what);
        ++g_failed;
        return false;
    }
    return true;
}

enum class entry { production, sg4 };

// Uploads input, poisons the output, runs one converter and returns the output buffer with its guards.
std::vector<uint16_t> convert(sycl::queue &               q,
                              buffers &                   b,
                              const std::vector<int8_t> & input,
                              const geometry &            g,
                              size_t                      in_shift,
                              size_t                      out_shift,
                              entry                       which,
                              sycl::event *               ev = nullptr) {
    auto * src = b.src + guard + in_shift;
    auto * dst = b.dst + (guard + out_shift) / 2;
    q.memcpy(b.src, input.data(), input.size()).wait_and_throw();
    std::vector<uint16_t> actual(b.dst_halves, poison);
    q.memcpy(b.dst, actual.data(), actual.size() * 2).wait_and_throw();
    if (which == entry::sg4) {
        dequantize_q8_0_soa_kbn_to_fp16_sg4(src, dst, int(g.bpr), int(g.total_rows()), int(g.matrix_rows), &q)
            .wait_and_throw();
    } else {
        dequantize_row_q8_0_soa_kbn_to_fp16_rowmajor(src, dst, int(g.bpr), int(g.total_rows()), int(g.matrix_rows), &q,
                                                     ev);
    }
    q.wait_and_throw();
    q.memcpy(actual.data(), b.dst, actual.size() * 2).wait_and_throw();
    return actual;
}

void run_case(sycl::queue & q, const shape & c, uint32_t seed) {
    const geometry g      = c.geo();
    const size_t   nb     = g.nb();
    const auto     aos    = make_aos(nb, seed);
    const auto     input  = make_soa(aos, g, c.in_shift);
    const auto     expect = oracle(aos, c.out_shift);
    buffers        b(q, nb, c.in_shift, c.out_shift);
    auto *         src = b.src + guard + c.in_shift;
    auto *         dst = b.dst + (guard + c.out_shift) / 2;

    const bool fast =
        ggml_sycl_q8_0_soa_fp16_sg4_eligible(g.bpr, g.total_rows(), g.total_rows(), uintptr_t(src), uintptr_t(dst));
    ++g_checks;
    if (fast != c.fast) {
        std::fprintf(stderr, "FAIL %s: eligibility %d, expected %d\n", c.name, fast, c.fast);
        ++g_failed;
        return;
    }

    ggml_sycl::dense_f16_events sink(&q);
    sycl::event                 ev;
    const auto                  actual = convert(q, b, input, g, c.in_shift, c.out_shift, entry::production, &ev);
    std::vector<int8_t>         mirror(input.size());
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
    const bool ok = check_output(c.name, actual, expect, c.out_shift);

    // The same blocks with the scale plane in block order, through the same entry: the shapes with one scale per
    // row or one row per matrix map both orders to the same bytes, so only the shapes that can tell them apart run.
    const bool orders_differ = g.bpr > 1 && g.matrix_rows > 1;
    const auto old_input     = make_old_order(aos, g, c.in_shift);
    char       label[96];
    std::snprintf(label, sizeof(label), "%s old-order control", c.name);
    const bool control_ok =
        !orders_differ ||
        check_control_differs(label, convert(q, b, old_input, g, c.in_shift, c.out_shift, entry::production), expect);
    if (ok && control_ok) {
        std::printf("PASS %s path=%s %zu halfs + guards\n", c.name, fast ? "sg4" : "scalar", nb * 32);
    }
}

// Small block counts: the sg4 entry directly, and the production entry on the same data, with one matrix and with
// two. bpr is 8, so the row count is nb / 8.
void run_small(sycl::queue & q, size_t nb, uint32_t seed) {
    const auto aos    = make_aos(nb, seed);
    const auto expect = oracle(aos, 0);
    buffers    b(q, nb, 0, 0);
    for (int64_t matrices : { 1, 2 }) {
        const geometry g{ 8, int64_t(nb / 8) / matrices, matrices };
        const auto     input     = make_soa(aos, g, 0);
        const auto     old_input = make_old_order(aos, g, 0);
        for (int arm = 0; arm < 2; ++arm) {
            const entry which = arm == 0 ? entry::sg4 : entry::production;
            char        label[96];
            std::snprintf(label, sizeof(label), "small-%zu x%lld %s", nb, (long long) matrices,
                          arm == 0 ? "sg4" : "production");
            const bool ok = check_output(label, convert(q, b, input, g, 0, 0, which), expect, 0);
            std::snprintf(label, sizeof(label), "small-%zu x%lld %s old-order control", nb, (long long) matrices,
                          arm == 0 ? "sg4" : "production");
            const bool control_ok = check_control_differs(label, convert(q, b, old_input, g, 0, 0, which), expect);
            if (ok && control_ok) {
                std::printf("PASS small-%zu x%lld %s\n", nb, (long long) matrices, arm == 0 ? "sg4" : "production");
            }
        }
    }
}

// The window converter: rows [first, first + count) of one complete matrix into a compact [count][k] buffer.
void run_window(sycl::queue & q, int64_t bpr, int64_t rows, int64_t first, int64_t count, uint32_t seed) {
    const geometry        g{ bpr, rows, 1 };
    const int64_t         k      = bpr * 32;
    const auto            aos    = make_aos(g.nb(), seed);
    const size_t          win_nb = size_t(count * bpr);
    std::vector<uint16_t> expect(guard / 2 + win_nb * 32 + guard / 2, poison);
    dequant_reference(aos.data() + size_t(first * bpr), win_nb, expect.data() + guard / 2);

    const size_t src_bytes = g.nb() * 34;
    auto *       src       = sycl::aligned_alloc_device<int8_t>(64, src_bytes, q);
    auto *       dst       = sycl::aligned_alloc_device<sycl::half>(64, expect.size(), q);
    if (!src || !dst) {
        std::fprintf(stderr, "USM allocation failed\n");
        std::exit(1);
    }
    char label[96];
    std::snprintf(label, sizeof(label), "window k=%lld rows=%lld first=%lld count=%lld", (long long) k,
                  (long long) rows, (long long) first, (long long) count);

    auto run = [&](const std::vector<int8_t> & soa) {
        q.memcpy(src, soa.data() + guard, src_bytes).wait_and_throw();
        std::vector<uint16_t> actual(expect.size(), poison);
        q.memcpy(dst, actual.data(), actual.size() * 2).wait_and_throw();
        auto ev = ggml_sycl_dequant_q8_0_window_to_fp16(q, GGML_LAYOUT_SOA, src, src_bytes, dst + guard / 2,
                                                        win_nb * 32 * 2, k, rows, first, count);
        ++g_checks;
        if (!ev) {
            std::fprintf(stderr, "FAIL %s: the converter refused the window\n", label);
            ++g_failed;
            return actual;
        }
        ev->wait_and_throw();
        q.memcpy(actual.data(), dst, actual.size() * 2).wait_and_throw();
        return actual;
    };
    const bool ok = check_output(label, run(make_soa(aos, g, 0)), expect, 0);
    std::snprintf(label + std::strlen(label), sizeof(label) - std::strlen(label), " old-order control");
    const bool control_ok = check_control_differs(label, run(make_old_order(aos, g, 0)), expect);
    if (ok && control_ok) {
        std::printf("PASS window k=%lld rows=%lld first=%lld count=%lld\n", (long long) k, (long long) rows,
                    (long long) first, (long long) count);
    }
    sycl::free(src, q);
    sycl::free(dst, q);
}

// The device producer: AOS blocks in, the SOA bytes of the host producer out, byte for byte.
void run_producer(sycl::queue & q, const geometry & g, uint32_t seed) {
    const auto   aos     = make_aos(g.nb(), seed);
    const size_t bytes   = g.nb() * 34;
    auto         soa     = make_soa(aos, g, 0);
    auto *       dev_aos = sycl::aligned_alloc_device<int8_t>(64, bytes, q);
    auto *       dev_soa = sycl::aligned_alloc_device<int8_t>(64, bytes, q);
    if (!dev_aos || !dev_soa) {
        std::fprintf(stderr, "USM allocation failed\n");
        std::exit(1);
    }
    q.memcpy(dev_aos, aos.data(), bytes).wait_and_throw();
    q.memset(dev_soa, 0x5a, bytes).wait_and_throw();
    reorder_q8_0_aos_to_soa_kbn_sycl(dev_aos, dev_soa, g.bpr * 32, g.total_rows(), g.matrix_rows, &q);
    q.wait_and_throw();
    std::vector<int8_t> got(bytes);
    q.memcpy(got.data(), dev_soa, bytes).wait_and_throw();
    char label[96];
    std::snprintf(label, sizeof(label), "producer bpr=%lld matrix_rows=%lld matrices=%lld", (long long) g.bpr,
                  (long long) g.matrix_rows, (long long) g.matrices);
    const std::vector<int8_t> want(soa.begin() + guard, soa.begin() + guard + bytes);
    ++g_checks;
    bool ok = got == want;
    if (!ok) {
        std::fprintf(stderr, "FAIL %s: the device layout differs from the host producer\n", label);
        ++g_failed;
    }
    // Control: the previous order must not be what the device wrote.
    if (g.bpr > 1 && g.matrix_rows > 1) {
        const auto old_order = make_old_order(aos, g, 0);
        ++g_checks;
        if (std::equal(got.begin(), got.end(), old_order.begin() + guard)) {
            std::fprintf(stderr, "FAIL %s: the device wrote the previous scale order\n", label);
            ++g_failed;
            ok = false;
        }
    }
    if (ok) {
        std::printf("PASS %s\n", label);
    }
    sycl::free(dev_aos, q);
    sycl::free(dev_soa, q);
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
    const geometry g{ 8, int64_t(nb / 8), 1 };
    const auto     aos    = make_aos(nb, seed);
    const auto     input  = make_soa(aos, g, 0);
    const auto     expect = oracle(aos, 0);
    buffers        b(q, nb, 0, 0);
    auto *         src = b.src + guard;
    auto *         dst = b.dst + guard / 2;
    q.memcpy(b.src, input.data(), input.size()).wait_and_throw();
    std::vector<sycl::event> scalar, sg4;
    for (int r = -2; r < rounds; ++r) {
        sycl::event s, g4;
        auto        run_scalar = [&] {
            dequantize_row_q8_0_soa_kbn_to_fp16_rowmajor(src, dst, 4, int(nb / 4), int(nb / 4), &q, &s);
        };
        auto run_sg4 = [&] {
            g4 = dequantize_q8_0_soa_kbn_to_fp16_sg4(src, dst, 8, int(nb / 8), int(nb / 8), &q);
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
            sg4.push_back(g4);
        }
    }
    // The last launch of the final round decides what the buffer holds: rerun sg4 alone and check its bits.
    std::vector<uint16_t> actual(b.dst_halves, poison);
    q.memcpy(b.dst, actual.data(), actual.size() * 2).wait_and_throw();
    dequantize_q8_0_soa_kbn_to_fp16_sg4(src, dst, 8, int(nb / 8), int(nb / 8), &q).wait_and_throw();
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
                           size_t(262144), size_t(524288) }) {
            time_blocks(q, nb, rounds, 7);
        }
        std::printf("%d checks, %d failed\n", g_checks, g_failed);
        return g_failed ? 1 : 0;
    }

    uint32_t seed = 1;
    for (const shape & c : cases) {
        run_case(q, c, seed++);
    }
    for (size_t nb :
         { size_t(32), size_t(64), size_t(96), size_t(256), size_t(1024), size_t(32768 + 32), size_t(524288 - 32) }) {
        run_small(q, nb, seed++);
    }
    // k = 96 and 160 with 13 rows: windows that start inside the matrix, end before its last row, and take one row.
    for (const int64_t bpr : { 3, 5 }) {
        run_window(q, bpr, 13, 3, 5, seed++);
        run_window(q, bpr, 13, 1, 11, seed++);
        run_window(q, bpr, 13, 12, 1, seed++);
    }
    for (const geometry & g : {
             geometry{ 1,   5,    1 },
             geometry{ 3,   7,    1 },
             geometry{ 8,   6,    2 },
             geometry{ 5,   13,   3 },
             geometry{ 24,  11,   4 },
             geometry{ 7,   1000, 2 },
             geometry{ 208, 1013, 3 }
    }) {
        run_producer(q, g, seed++);
    }
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
