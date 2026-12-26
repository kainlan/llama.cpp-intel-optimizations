// llama.cpp-ceoz: the multi-row Q4_K MMVQ kernel (AOS weight) against one launch a row, on the SYCL CPU device.
//
// The test builds the kernel bodies of ggml-sycl/mmvq-rows-kernels.hpp for itself, since the library's spir64 module of
// the MMVQ kernels does not compile for a CPU device. A product runs in the launches mmvq_rows_next_launch cuts it into
// (up to 8 activation rows each, one row by the one-row walk) and then row by row. Every output must have the same bits,
// and both must be close to a product in double of ggml's own Q4_K dequantisation.
//
// Besides row counts, the cases take weights of 1, 3, 7, 26 and 78 blocks a row (the walk's tail), activation rows with
// padding behind them, a destination whose rows are further apart than they are long, a slice of the weight rows, as a
// split weight is run, and a fused addend.
//
// It does not cover the library's dispatch, and the CPU compiles the kernel for itself, so it does not show what the two
// cards compute: that is test-sycl-q4-0-few-rows-backend, which only the lead runs.
//
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu ./build/bin/test-sycl-mmvq-q4-k-rows
//
// Exit 0: every case passed. Exit 1: a case failed. Exit 77: no SYCL CPU device.

#include "ggml-sycl/mmvq-launch-geometry.hpp"
#include "ggml-sycl/mmvq-rows-kernels.hpp"
#include "ggml.h"
#include "test-skip.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <sycl/sycl.hpp>
#include <vector>

namespace {

int g_failures = 0;

struct shape {
    int64_t ncols;     // elements of a weight row
    int64_t nrows;     // weight rows
    int64_t rows;      // activation rows
    int64_t pad;       // elements behind each activation row
    int64_t row_low;   // first weight row of the slice the launches compute
    int64_t row_high;  // one past the last
    bool    fused;     // an addend per weight row is added to every activation row's output
};

std::string shape_text(const shape & s) {
    return "K=" + std::to_string(s.ncols) + " N=" + std::to_string(s.nrows) + " m=" + std::to_string(s.rows) +
           " pad=" + std::to_string(s.pad) + " slice=[" + std::to_string(s.row_low) + "," + std::to_string(s.row_high) +
           ")" + (s.fused ? " fused" : "");
}

void fail(const shape & s, const std::string & why) {
    std::printf("FAIL %s: %s\n", shape_text(s).c_str(), why.c_str());
    g_failures++;
}

// The Q8_1 blocks of `rows` activation rows, each `padded` elements long, and the values they stand for. The kernel
// reads a block's quants and its first scale.
void make_activations(int64_t                   ncols,
                      int64_t                   padded,
                      int64_t                   rows,
                      uint32_t                  seed,
                      std::vector<block_q8_1> & blocks,
                      std::vector<float> &      values) {
    std::mt19937                       rng(seed);
    std::uniform_int_distribution<int> quant(-127, 127);
    const int64_t                      row_blocks = padded / QK8_1;
    blocks.assign(static_cast<size_t>(rows * row_blocks), block_q8_1{});
    values.assign(static_cast<size_t>(rows * ncols), 0.0f);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < row_blocks; ++b) {
            block_q8_1 & block = blocks[static_cast<size_t>(r * row_blocks + b)];
            // A magnitude of its own for each row: a kernel that takes another row's scale fails.
            const float  scale = 0.001f * static_cast<float>(1 + (r % 5)) * static_cast<float>(1 + (b % 3));
            const float  half  = ggml_fp16_to_fp32(ggml_fp32_to_fp16(scale));
            int          sum   = 0;
            for (int64_t i = 0; i < QK8_1; ++i) {
                block.qs[i] = static_cast<int8_t>(quant(rng));
                sum += block.qs[i];
                if (b * QK8_1 + i < ncols) {
                    values[static_cast<size_t>(r * ncols + b * QK8_1 + i)] = half * static_cast<float>(block.qs[i]);
                }
            }
            block.ds[0] = sycl::half(half);
            block.ds[1] = sycl::half(half * static_cast<float>(sum));
        }
    }
}

// One product on the device: the weight slice, the activation rows and the destination, as a launch takes them.
struct product_args {
    const block_q4_K * weight;      // first weight row of the slice
    const block_q8_1 * activation;
    size_t             row_blocks;  // Q8_1 blocks from one activation row to the next
    float *            dst;         // output of the slice's first weight row for activation row 0
    int64_t            dst_stride;
    int                blocks;      // Q4_K blocks of a weight row
    int                nrows;       // weight rows of the slice
    const float *      fused_add;
    int64_t            fused_add_ne0;
    int64_t            fused_add_row_base;
};

sycl::nd_range<3> row_range(const product_args & p) {
    const sycl::range<3> local(1, 1, WARP_SIZE);
    return sycl::nd_range<3>(sycl::range<3>(1, 1, p.nrows) * local, local);
}

// The body of the backend's one-row Q4_K launch.
void launch_one_row(sycl::queue & queue, const product_args & p, const int m) {
    const block_q4_K * weight     = p.weight;
    const block_q8_1 * activation = p.activation + m * p.row_blocks;
    float *            dst        = p.dst + m * p.dst_stride;
    const int          blocks     = p.blocks;
    const float *      fused_add  = p.fused_add;
    const int64_t      add_ne0    = p.fused_add_ne0;
    const int64_t      add_base   = p.fused_add_row_base;
    queue.parallel_for(row_range(p), [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
        const int row  = item.get_group(2);
        const int lane = item.get_local_id(2);
        float     partial[1];
        mmvq_q4_k_aos_walk<1>(weight + static_cast<size_t>(row) * blocks, activation, 0, blocks, lane, partial);
        const float sum = sycl::reduce_over_group(item.get_sub_group(), partial[0], sycl::plus<float>());
        if (lane == 0) {
            dst[row] = sum + mmvq_fused_add_value(fused_add, add_ne0, sizeof(float), add_base + row);
        }
    });
}

template <int ROWS> void launch_rows_kernel(sycl::queue & queue, const product_args & p, const int m) {
    mmvq_q4_k_aos_rows_kernel<ROWS, false> kernel;
    kernel.x                  = p.weight;
    kernel.y                  = p.activation + m * p.row_blocks;
    kernel.y_row_blocks       = p.row_blocks;
    kernel.dst                = p.dst + m * p.dst_stride;
    kernel.dst_row_stride     = p.dst_stride;
    kernel.blocks             = p.blocks;
    kernel.fused_add          = p.fused_add;
    kernel.fused_add_ne0      = p.fused_add_ne0;
    kernel.fused_add_nb0      = sizeof(float);
    kernel.fused_add_row_base = p.fused_add_row_base;
    queue.parallel_for(row_range(p), kernel);
}

bool launch_rows(sycl::queue & queue, const product_args & p, const int m, const int rows) {
    switch (rows) {
        case 2:
            launch_rows_kernel<2>(queue, p, m);
            return true;
        case 3:
            launch_rows_kernel<3>(queue, p, m);
            return true;
        case 4:
            launch_rows_kernel<4>(queue, p, m);
            return true;
        case 5:
            launch_rows_kernel<5>(queue, p, m);
            return true;
        case 6:
            launch_rows_kernel<6>(queue, p, m);
            return true;
        case 7:
            launch_rows_kernel<7>(queue, p, m);
            return true;
        case 8:
            launch_rows_kernel<8>(queue, p, m);
            return true;
        default:
            return false;
    }
}

// The whole destination after the product, NaN where no launch wrote.
std::vector<float> run(sycl::queue & queue, const shape & s, product_args p, const bool per_row) {
    const size_t out_floats = static_cast<size_t>(p.dst_stride * s.rows);
    float *      out        = sycl::malloc_device<float>(out_floats, queue);
    queue.fill(out, std::numeric_limits<float>::quiet_NaN(), out_floats);
    p.dst = out + s.row_low;
    for (int m = 0; m < s.rows;) {
        const int rows = per_row ? 1 : ggml_sycl::mmvq_rows_next_launch(static_cast<int>(s.rows - m));
        if (rows == 1) {
            launch_one_row(queue, p, m);
        } else if (!launch_rows(queue, p, m, rows)) {
            fail(s, "no kernel for a launch of " + std::to_string(rows) + " rows");
            break;
        }
        m += rows;
    }
    std::vector<float> result(out_floats, 0.0f);
    queue.memcpy(result.data(), out, out_floats * sizeof(float));
    queue.wait_and_throw();
    sycl::free(out, queue);
    return result;
}

void check(sycl::queue & queue, const shape & s) {
    const int64_t padded    = s.ncols + s.pad;
    const size_t  row_bytes = ggml_row_size(GGML_TYPE_Q4_K, s.ncols);

    std::mt19937                          rng(static_cast<uint32_t>(s.ncols * 31 + s.nrows));
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::vector<float>                    source(static_cast<size_t>(s.ncols * s.nrows));
    for (float & v : source) {
        v = value(rng);
    }
    std::vector<uint8_t> weights(row_bytes * static_cast<size_t>(s.nrows));
    ggml_quantize_chunk(GGML_TYPE_Q4_K, source.data(), weights.data(), 0, s.nrows, s.ncols, nullptr);

    std::vector<block_q8_1> activations;
    std::vector<float>      activation_values;
    make_activations(s.ncols, padded, s.rows, static_cast<uint32_t>(s.rows * 7 + 1), activations, activation_values);

    std::vector<float> addend(static_cast<size_t>(s.nrows));
    for (float & v : addend) {
        v = value(rng);
    }

    void *  device_weights     = sycl::malloc_device(weights.size(), queue);
    void *  device_activations = sycl::malloc_device(activations.size() * sizeof(block_q8_1), queue);
    float * device_addend      = sycl::malloc_device<float>(addend.size(), queue);
    queue.memcpy(device_weights, weights.data(), weights.size());
    queue.memcpy(device_activations, activations.data(), activations.size() * sizeof(block_q8_1));
    queue.memcpy(device_addend, addend.data(), addend.size() * sizeof(float));
    queue.wait_and_throw();

    product_args p;
    p.blocks             = static_cast<int>(s.ncols / QK_K);
    p.weight             = static_cast<const block_q4_K *>(device_weights) + s.row_low * p.blocks;
    p.activation         = static_cast<const block_q8_1 *>(device_activations);
    p.row_blocks         = static_cast<size_t>(padded / QK8_1);
    p.dst                = nullptr;
    p.dst_stride         = s.nrows + 3;
    p.nrows              = static_cast<int>(s.row_high - s.row_low);
    p.fused_add          = s.fused ? device_addend : nullptr;
    p.fused_add_ne0      = s.fused ? s.nrows : 0;
    p.fused_add_row_base = s.fused ? s.row_low : 0;

    const std::vector<float> grouped = run(queue, s, p, false);
    const std::vector<float> single  = run(queue, s, p, true);

    sycl::free(device_weights, queue);
    sycl::free(device_activations, queue);
    sycl::free(device_addend, queue);

    for (size_t i = 0; i < grouped.size(); ++i) {
        uint32_t a = 0;
        uint32_t b = 0;
        std::memcpy(&a, &grouped[i], 4);
        std::memcpy(&b, &single[i], 4);
        if (a != b) {
            fail(s, "bits differ from one launch for each row, first at output " +
                        std::to_string(static_cast<int64_t>(i) % p.dst_stride) + " of activation row " +
                        std::to_string(static_cast<int64_t>(i) / p.dst_stride) + ": " + std::to_string(grouped[i]) +
                        " vs " + std::to_string(single[i]));
            return;
        }
    }

    // Against ggml's dequantisation, and nothing outside the slice.
    std::vector<float> dense(static_cast<size_t>(s.ncols));
    for (int64_t n = 0; n < p.dst_stride; ++n) {
        const bool computed = n >= s.row_low && n < s.row_high;
        if (computed) {
            ggml_get_type_traits(GGML_TYPE_Q4_K)
                ->to_float(weights.data() + static_cast<size_t>(n) * row_bytes, dense.data(), s.ncols);
        }
        for (int64_t m = 0; m < s.rows; ++m) {
            const float got = grouped[static_cast<size_t>(m * p.dst_stride + n)];
            if (!computed) {
                if (!std::isnan(got)) {
                    fail(s, "a launch wrote output " + std::to_string(n) + " outside its slice");
                    return;
                }
                continue;
            }
            double sum = s.fused ? addend[static_cast<size_t>(n)] : 0.0;
            double mag = std::fabs(sum);
            for (int64_t k = 0; k < s.ncols; ++k) {
                const double term = static_cast<double>(dense[static_cast<size_t>(k)]) *
                                    static_cast<double>(activation_values[static_cast<size_t>(m * s.ncols + k)]);
                sum += term;
                mag += std::fabs(term);
            }
            if (!(std::fabs(static_cast<double>(got) - sum) <= 1e-5 * mag)) {
                fail(s, "output " + std::to_string(n) + " of activation row " + std::to_string(m) + " is " +
                            std::to_string(got) + ", the reference " + std::to_string(sum));
                return;
            }
        }
    }
    std::printf("OK   %s\n", shape_text(s).c_str());
}

// a * b + c in double, then to float: the product is exact there. Not std::fma, which icpx's default floating-point
// model splits into a multiply and an add on the host.
float fused(const float a, const float b, const float c) {
    return static_cast<float>(static_cast<double>(a) * static_cast<double>(b) + static_cast<double>(c));
}

// What lane `lane` of the one-row walk must give, in plain C++: which product of a block each fma takes, the order of the
// four sums and how they are joined. A launch of one row is every decode step, so a change here changes tokens, and the
// comparison of several rows with one cannot see it: both sides take the same walk.
float reference_lane(const block_q4_K * x, const block_q8_1 * y, const int blocks, const int lane) {
    // The host compiler must take the sums and the products as they are written here. clang-format 19 aligns the
    // signature above as one of the declarations below when it sees the pragma, hence the guard around it.
    // clang-format off
#pragma clang fp reassociate(off) contract(off)
    // clang-format on
    const int  pair = (lane % 16) / 4;
    const int  part = (lane % 16) % 4;
    const int  s    = 2 * pair;  // sub-block s is in the low nibbles, s + 1 in the high ones
    const auto term = [&](const int b) {
        const uint8_t * packed = x[b].scales;
        int             scale[2], bias[2], dot[2] = { 0, 0 }, sum[2] = { 0, 0 };
        for (int h = 0; h < 2; ++h) {
            const int k = s + h;
            scale[h]    = k < 4 ? packed[k] & 63 : (packed[k + 4] & 15) | ((packed[k - 4] >> 6) << 4);
            bias[h]     = k < 4 ? packed[k + 4] & 63 : (packed[k + 4] >> 4) | ((packed[k] >> 6) << 4);
            for (int i = 0; i < 8; ++i) {
                const int offset = 4 * part + 16 * (i / 4) + i % 4;
                const int q      = (x[b].qs[32 * pair + offset] >> (4 * h)) & 15;
                const int a      = y[8 * b + k].qs[offset];
                dot[h] += q * a;
                sum[h] += a;
            }
        }
        const float d0 = y[8 * b + s].ds[0];
        const float d1 = y[8 * b + s + 1].ds[0];
        const float d  = fused(d0, float(dot[0] * scale[0]), d1 * float(dot[1] * scale[1]));
        const float m  = fused(d0, float(sum[0] * bias[0]), d1 * float(sum[1] * bias[1]));
        return fused(float(x[b].dm[0]), d, -(float(x[b].dm[1]) * m));
    };
    const int first   = lane / 16;
    const int steps   = (blocks + 1 - first) / 2;
    float     sums[4] = {};
    for (int n = 0; n < steps; ++n) {
        sums[n < steps / 4 * 4 ? n % 4 : 0] += term(first + 2 * n);
    }
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

// The one-row walk, lane by lane before the sub-group sum, against reference_lane.
void check_one_row_walk(sycl::queue & queue, const int64_t ncols, const int64_t nrows) {
    const shape s      = { ncols, nrows, 1, 0, 0, nrows, false };
    const int   blocks = static_cast<int>(ncols / QK_K);

    std::mt19937                          rng(static_cast<uint32_t>(ncols + nrows));
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::vector<float>                    source(static_cast<size_t>(ncols * nrows));
    for (float & v : source) {
        v = value(rng);
    }
    std::vector<block_q4_K> weights(static_cast<size_t>(blocks * nrows));
    ggml_quantize_chunk(GGML_TYPE_Q4_K, source.data(), weights.data(), 0, nrows, ncols, nullptr);
    std::vector<block_q8_1> activation;
    std::vector<float>      activation_values;
    make_activations(ncols, ncols, 1, 11, activation, activation_values);

    block_q4_K * x   = sycl::malloc_device<block_q4_K>(weights.size(), queue);
    block_q8_1 * y   = sycl::malloc_device<block_q8_1>(activation.size(), queue);
    float *      out = sycl::malloc_device<float>(static_cast<size_t>(nrows * WARP_SIZE), queue);
    queue.memcpy(x, weights.data(), weights.size() * sizeof(block_q4_K));
    queue.memcpy(y, activation.data(), activation.size() * sizeof(block_q8_1));
    const sycl::range<3> local(1, 1, WARP_SIZE);
    queue.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nrows) * local, local),
                       [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                           const int row  = item.get_group(2);
                           const int lane = item.get_local_id(2);
                           float     partial[1];
                           mmvq_q4_k_aos_walk<1>(x + static_cast<size_t>(row) * blocks, y, 0, blocks, lane, partial);
                           out[row * WARP_SIZE + lane] = partial[0];
                       });
    std::vector<float> got(static_cast<size_t>(nrows * WARP_SIZE));
    queue.memcpy(got.data(), out, got.size() * sizeof(float));
    queue.wait_and_throw();
    sycl::free(x, queue);
    sycl::free(y, queue);
    sycl::free(out, queue);

    for (int64_t row = 0; row < nrows; ++row) {
        for (int lane = 0; lane < WARP_SIZE; ++lane) {
            const float want = reference_lane(weights.data() + row * blocks, activation.data(), blocks, lane);
            const float have = got[static_cast<size_t>(row * WARP_SIZE + lane)];
            if (std::memcmp(&want, &have, sizeof(float)) != 0) {
                fail(s, "lane " + std::to_string(lane) + " of weight row " + std::to_string(row) +
                            " does not have the bits of the one-row kernel's order: " + std::to_string(have) + " vs " +
                            std::to_string(want));
                return;
            }
        }
    }
    std::printf("OK   one-row walk K=%lld N=%lld in the written order\n", (long long) ncols, (long long) nrows);
}

}  // namespace

int main() {
    sycl::queue queue;
    try {
        queue = sycl::queue(sycl::cpu_selector_v, sycl::property_list{ sycl::property::queue::in_order{} });
    } catch (const sycl::exception & e) {
        std::printf("SKIP: no SYCL CPU device: %s\n", e.what());
        return LLAMA_TEST_EXIT_SKIP;
    }
    std::printf("device: %s\n", queue.get_device().get_info<sycl::info::device::name>().c_str());

    std::vector<shape> shapes;
    // Every row count a launch may take, and 9 to 15, which take two.
    for (const int64_t m : { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15 }) {
        shapes.push_back({ 256, 5, m, 0, 0, 5, false });
        shapes.push_back({ 1792, 33, m, 32, 0, 33, false });
    }
    for (const int64_t m : { 2, 3, 8, 9 }) {
        shapes.push_back({ 768, 3, m, 0, 0, 3, false });
    }
    // A slice of the weight rows, and a fused addend.
    shapes.push_back({ 768, 20, 5, 0, 3, 17, false });
    shapes.push_back({ 768, 20, 8, 64, 3, 17, false });
    shapes.push_back({ 768, 20, 3, 0, 0, 20, true });
    shapes.push_back({ 768, 20, 9, 32, 3, 17, true });
    // The drafting weights' row lengths, 26 and 78 blocks, and a weight of many rows.
    shapes.push_back({ 6656, 256, 8, 0, 0, 256, false });
    shapes.push_back({ 6656, 256, 15, 0, 0, 256, false });
    shapes.push_back({ 19968, 7, 4, 0, 0, 7, false });
    shapes.push_back({ 19968, 7, 8, 0, 0, 7, false });
    shapes.push_back({ 256, 6656, 8, 0, 0, 6656, false });

    for (const shape & s : shapes) {
        try {
            check(queue, s);
        } catch (const std::exception & e) {
            fail(s, std::string("threw: ") + e.what());
        }
    }

    // Block counts of the walk's tail (1, 3, 7) and of the drafting weights (26, 78).
    for (const int64_t blocks : { 1, 3, 7, 26, 78 }) {
        check_one_row_walk(queue, blocks * QK_K, 16);
    }

    if (g_failures != 0) {
        std::printf("%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: Q4_K rows of one launch have the bits of one launch a row\n");
    return 0;
}
