// Device test of the Q8_0 SOA matmul and matvec kernels against the stored order of the scale plane. Loads no model.
//
// The SOA buffer of a Q8_0 matrix holds every block's 32 quants in block order, then one scale plane per matrix in
// [blocks_per_row][matrix_rows] order: the scale of block (matrix m, row, kb) is element
// m * matrix_rows * bpr + kb * matrix_rows + row of the plane (q8-scale-plane.hpp). A kernel that reads the scale at
// (m * matrix_rows + row) * bpr + kb, the order of the AOS records, gets another block's scale for most blocks of a
// matrix with more than one row and more than one block per row. This test runs the production kernels on buffers
// that the host producer ggml_sycl_q8_0_aos_to_soa_kbn_host builds from AOS blocks, and compares them with ggml's own
// Q8_0 dequantization of the same blocks.
//
// Kernels reached, and the entry each is reached through:
//   * mmvq row form (mul_mat_vec_q_reorder) and column-split form (mul_mat_vec_q_reorder_column_split), through the
//     GGML_SYCL_PRIVATE_TESTING entry mmvq_test_q8_0_launch. The entry takes the compute-unit count the dispatcher
//     would pass: 0 selects the row form, the card's own count lets the rule pick the split, and the entry returns the
//     chunks it launched with, so a case asserts which form ran. The entry takes one matrix of total_rows rows and a
//     row window [row_low, row_low + nrows) of it.
//   * mmq (ggml_mul_mat_q8_0_q8_1_sycl_soa, mul_mat_q8_0_soa and load_tiles_q8_0_soa), through the bench entry
//     ggml_sycl::ggml_sycl_mmq_bench_launch. The entry takes one matrix of nrows plane rows; a window
//     row_high - row_low only shortens the rows computed, which are always the first rows of the plane. The kernel's
//     boundary variant (need_check) is chosen by row_diff % 128 and is not reported back, so the cases choose it by
//     input and the variant is not asserted.
//   * dmmv, the matvec kernels dequantize_mul_mat_vec_reorder, dequantize_mul_mat_vec_reorder_simple and
//     dequantize_mul_mat_vec_q8_0_soa_direct_kbn, through the GGML_SYCL_PRIVATE_TESTING entry
//     dmmv_test_q8_0_soa_launch, which makes the launch ggml_sycl_dmmv_dispatch makes. The entry takes a buffer of one
//     or several matrices and a row window inside one of them, and returns the kernel it submitted, so a case asserts
//     which one ran. GGML_SYCL_DMMV_SIMPLE_SOA and GGML_SYCL_DMMV_DIRECT_SOA select the kernel; the test sets and
//     clears them itself.
// Readers of the plane that have no entry a test can call, and that no case here reaches: the MoE id kernel
// (mul_mat_vec_q8_0_q8_1_soa_id_kernel, which test-moe-decode-q8-0-soa runs through its op), the coalesced converter
// (convert_q8_0_to_coalesced_sycl), the stream copies (mmvq_stream_copy, mmq_stream_copy, mmq_stream_slice and
// dmmv_stream_copy), the fused XMX MoE prompt kernel (launch_fused_xmx_moe_q8_0_soa_kbn, moe-xmx.hpp) and
// mul_mat_vec_q_reorder_slm, which nothing launches.
//
// mmvq and mmq cases: every shape has matrix_rows > 1 and blocks_per_row > 1, with row counts and block counts that
// no tile or step divides evenly. The AOS blocks hold random int8 quants and f16 scales that differ by a power of two
// between neighbouring rows and blocks (2^-3 .. 2^2), so the scale a read lands on is rarely the one the block owns.
// The activations are Q8_1 columns in SOA order built from random floats. Tolerance:
// |got - ref| <= 1e-2 + 1e-3 * |ref| (the kernel-vs-reference tolerance of test-sycl-mmvq-q8-0-soa-numerics). A kernel
// that reads a scale from the wrong plane position multiplies a block's partial sum by the ratio of two blocks'
// scales, which is rarely near 1, so the result moves by a share of |ref| far over that tolerance.
//
// dmmv cases: the matvec kernels take float or f16 activations and, in a GGML_SYCL_F16 build, the default one adds a
// row up in f16, so a tolerance would have to cover its rounding. The cases use data whose every partial sum is exact
// in an f16 instead (make_exact_matrix) and compare for equality.
//
// Old-order control: every kernel case also runs on a buffer whose scale plane is in the old order (the scale of
// block (row, kb) at row * bpr + kb) and must FAIL the comparison. A control that passes means the case cannot tell
// the two orders apart, and that is reported as a failure of the test. A dmmv control must also equal the value the
// host works out for a stored-order read of that buffer.
//
// Exit 0 with a final PASS line when every case passes, 1 on any FAIL, 77 when no SYCL GPU is usable or the card has
// too few compute units for the dispatch rule to pick the split on these shapes.
//
// Run (one run, it is a GPU test): ctest --test-dir build -R '^test-sycl-q8-0-soa-kbn-kernels$' --output-on-failure

#include "dmmv.hpp"
#include "ggml-sycl/ggml-sycl-bench.hpp"
#include "ggml.h"
#include "mmvq-launch-geometry.hpp"
#include "mmvq.hpp"
#include "q8-scale-plane.hpp"
#include "quants.hpp"
#include "test-skip.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sycl/sycl.hpp>
#include <vector>

namespace {

constexpr int QK = 32;

static_assert(QK == GGML_SYCL_Q8_SCALE_PLANE_QK, "one Q8_0 block is one scale-plane block");
static_assert(QK8_0 == QK8_1, "one Q8_0 block lines up with one Q8_1 block");
using q8_0_soa_traits = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q8_0>::traits;

// The blocks one sub-group covers per step of the mmvq SOA row form, which the dispatch rule takes as its step.
constexpr int SOA_STEP_BLOCKS = (q8_0_soa_traits::vdr_mmvq * WARP_SIZE + q8_0_soa_traits::qi - 1) / q8_0_soa_traits::qi;
constexpr int DST_GUARD       = 16;  // sentinel floats past the output; a write there fails
constexpr float SENTINEL      = -12345.0f;

constexpr float REF_REL_TOL = 1e-3f;
constexpr float REF_ABS_TOL = 1e-2f;

// One Q8_0 block as ggml stores it: the f16 scale as raw bits, then 32 int8 quants.
struct aos_block {
    uint16_t d;
    int8_t   qs[QK];
};

static_assert(sizeof(aos_block) == 34, "an AOS Q8_0 block is 34 bytes");

struct q8_0_matrix {
    int                    rows = 0;
    int                    bpr  = 0;
    std::vector<aos_block> blocks;  // rows * bpr, row-major
    std::vector<float>     deq;     // rows * bpr * 32, ggml's Q8_0 dequantization of the blocks

    int ncols() const { return bpr * QK; }
};

struct q8_1_columns {
    int                  ncols      = 0;
    int                  batch      = 0;
    size_t               col_stride = 0;  // bytes: ncols quants, then ncols / 32 half2 (d, d * sum)
    std::vector<uint8_t> bytes;
    std::vector<float>   deq;             // batch * ncols, the activations as the kernels read them
};

// ggml's own Q8_0 dequantization of the blocks, a row at a time.
void fill_dequantized(q8_0_matrix & m) {
    m.deq.resize(m.blocks.size() * QK);
    const ggml_type_traits * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (int r = 0; r < m.rows; ++r) {
        traits->to_float(&m.blocks[static_cast<size_t>(r) * m.bpr], &m.deq[static_cast<size_t>(r) * m.bpr * QK],
                         static_cast<int64_t>(m.bpr) * QK);
    }
}

q8_0_matrix make_matrix(std::mt19937 & rng, int rows, int bpr) {
    std::uniform_int_distribution<int>    quant(-127, 127);
    std::uniform_real_distribution<float> base(0.6f, 1.0f);
    q8_0_matrix                           m;
    m.rows = rows;
    m.bpr  = bpr;
    m.blocks.resize(static_cast<size_t>(rows) * bpr);
    for (int r = 0; r < rows; ++r) {
        for (int kb = 0; kb < bpr; ++kb) {
            aos_block & b = m.blocks[static_cast<size_t>(r) * bpr + kb];
            // A power-of-two factor that changes with the row and with the block.
            const int   e = (r * 5 + kb * 3) % 6 - 3;
            b.d           = ggml_fp32_to_fp16(std::ldexp(0.01f * base(rng), e));
            for (int k = 0; k < QK; ++k) {
                b.qs[k] = static_cast<int8_t>(quant(rng));
            }
        }
    }
    fill_dequantized(m);
    return m;
}

q8_1_columns make_columns(std::mt19937 & rng, int ncols, int batch) {
    std::uniform_real_distribution<float> x(-1.0f, 1.0f);
    const int                             blocks = ncols / QK;
    q8_1_columns                          y;
    y.ncols      = ncols;
    y.batch      = batch;
    y.col_stride = static_cast<size_t>(ncols) + static_cast<size_t>(blocks) * 2 * sizeof(uint16_t);
    // The tail of 32 bytes covers a kernel that reads a little past the last ds.
    y.bytes.assign(y.col_stride * batch + 32, 0);
    y.deq.resize(static_cast<size_t>(ncols) * batch);
    for (int c = 0; c < batch; ++c) {
        uint8_t * col = y.bytes.data() + y.col_stride * c;
        for (int b = 0; b < blocks; ++b) {
            float vals[QK];
            float amax = 0.0f;
            for (int k = 0; k < QK; ++k) {
                vals[k] = x(rng);
                amax    = std::fmax(amax, std::fabs(vals[k]));
            }
            const float d   = amax / 127.0f;
            const float dq  = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
            int         sum = 0;
            for (int k = 0; k < QK; ++k) {
                const int q     = d > 0.0f ? static_cast<int>(std::lround(vals[k] / d)) : 0;
                col[b * QK + k] = static_cast<uint8_t>(static_cast<int8_t>(q));
                y.deq[static_cast<size_t>(c) * ncols + b * QK + k] = static_cast<float>(q) * dq;
                sum += q;
            }
            const uint16_t ds[2] = { ggml_fp32_to_fp16(d), ggml_fp32_to_fp16(d * static_cast<float>(sum)) };
            std::memcpy(col + ncols + static_cast<size_t>(b) * sizeof(ds), ds, sizeof(ds));
        }
    }
    return y;
}

// The SOA buffer, built only by the host producer of the layout under test: the rows of m in matrices of matrix_rows
// rows each, one scale plane per matrix.
std::vector<uint8_t> soa_bytes(const q8_0_matrix & m, int matrix_rows) {
    std::vector<uint8_t> out(m.blocks.size() * sizeof(aos_block));
    ggml_sycl_q8_0_aos_to_soa_kbn_host(out.data(), m.blocks.data(), m.ncols(), m.rows, matrix_rows);
    return out;
}

std::vector<uint8_t> soa_bytes(const q8_0_matrix & m) {
    return soa_bytes(m, m.rows);
}

// Old-order control, not a layout any kernel reads any more: the quants in block order, then the scales in block
// order, the scale of (row, kb) at row * bpr + kb.
std::vector<uint8_t> soa_bytes_old_order_control(const q8_0_matrix & m) {
    const size_t         blocks = m.blocks.size();
    std::vector<uint8_t> out(blocks * sizeof(aos_block));
    for (size_t b = 0; b < blocks; ++b) {
        std::memcpy(out.data() + b * QK, m.blocks[b].qs, QK);
        std::memcpy(out.data() + blocks * QK + b * sizeof(uint16_t), &m.blocks[b].d, sizeof(uint16_t));
    }
    return out;
}

double reference_dot(const q8_0_matrix & m, int row, const q8_1_columns & y, int col) {
    const float * w   = &m.deq[static_cast<size_t>(row) * m.ncols()];
    const float * a   = &y.deq[static_cast<size_t>(col) * y.ncols];
    double        acc = 0.0;
    for (int k = 0; k < m.ncols(); ++k) {
        acc += static_cast<double>(w[k]) * static_cast<double>(a[k]);
    }
    return acc;
}

struct compare_result {
    bool   ok         = true;
    float  max_diff   = 0.0f;
    size_t violations = 0;
};

// numpy-allclose style, NaN fails. Once a NaN is seen it stays the reported maximum.
compare_result compare(const std::vector<float> & got, const std::vector<float> & ref) {
    compare_result res;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float diff = std::fabs(got[i] - ref[i]);
        if (!(diff <= REF_ABS_TOL + REF_REL_TOL * std::fabs(ref[i]))) {
            res.ok = false;
            ++res.violations;
        }
        if (!std::isnan(res.max_diff) && !(diff <= res.max_diff)) {
            res.max_diff = diff;
        }
    }
    return res;
}

// A device allocation filled from the host, freed on scope exit.
struct usm_buffer {
    sycl::queue & q;
    void *        ptr = nullptr;

    usm_buffer(sycl::queue & queue, const void * host, size_t bytes) : q(queue) {
        ptr = sycl::malloc_device(bytes, q);
        if (ptr == nullptr) {
            throw std::runtime_error("device allocation failed");
        }
        q.memcpy(ptr, host, bytes).wait();
    }

    ~usm_buffer() { sycl::free(ptr, q); }

    usm_buffer(const usm_buffer &)             = delete;
    usm_buffer & operator=(const usm_buffer &) = delete;
};

// Host check of the buffer the device cases depend on: the scale of block (matrix m, row, kb) sits at element
// m * matrix_rows * bpr + kb * matrix_rows + row of the plane, the quants at their block-order position. Written out
// here, not taken from the helpers of q8-scale-plane.hpp, so the order has a second statement. It covers a buffer of
// several matrices, which of the device entries below only the dmmv one takes.
bool check_host_layout() {
    constexpr int matrix_rows = 5;
    constexpr int matrices    = 3;
    constexpr int bpr         = 4;
    constexpr int total_rows  = matrix_rows * matrices;

    std::vector<aos_block> aos(static_cast<size_t>(total_rows) * bpr);
    for (size_t b = 0; b < aos.size(); ++b) {
        aos[b].d = static_cast<uint16_t>(0x3000 + b);
        for (int k = 0; k < QK; ++k) {
            aos[b].qs[k] = static_cast<int8_t>(static_cast<int>(b) * 7 + k - 100);
        }
    }
    std::vector<uint8_t> soa(aos.size() * sizeof(aos_block));
    ggml_sycl_q8_0_aos_to_soa_kbn_host(soa.data(), aos.data(), bpr * QK, total_rows, matrix_rows);

    const size_t qs_bytes = aos.size() * QK;
    size_t       bad      = 0;
    for (int m = 0; m < matrices; ++m) {
        for (int r = 0; r < matrix_rows; ++r) {
            for (int kb = 0; kb < bpr; ++kb) {
                const size_t block = static_cast<size_t>(m * matrix_rows + r) * bpr + kb;
                const size_t idx =
                    static_cast<size_t>(m) * matrix_rows * bpr + static_cast<size_t>(kb) * matrix_rows + r;
                uint16_t d = 0;
                std::memcpy(&d, soa.data() + qs_bytes + idx * sizeof(uint16_t), sizeof(d));
                if (d != aos[block].d || std::memcmp(soa.data() + block * QK, aos[block].qs, QK) != 0) {
                    ++bad;
                }
            }
        }
    }
    std::printf("HOST layout matrices=%d matrix_rows=%d bpr=%d mismatched_blocks=%zu -> %s\n", matrices, matrix_rows,
                bpr, bad, bad == 0 ? "PASS" : "FAIL");
    return bad == 0;
}

// ---------------------------------------------------------------------------------------------------------------
// mmvq: row form and column-split form on one matrix of total_rows rows and a row window of it.

struct mmvq_case {
    const char * name;
    int          ncols;
    int          total_rows;
    int          row_low;
    int          nrows;
    bool         fused;
};

// bpr 75, 33, 49, 129 and 81 leave a partial step in every row (the step is 8 blocks); the row counts are odd or
// prime and the windows start inside the matrix, so a row index that is off by the window start or by the plane stride
// reads another row's scales.
constexpr mmvq_case MMVQ_CASES[] = {
    { "mmvq-soa-47x2400",                2400, 47, 0, 47, false },
    { "mmvq-soa-5x1056-fused",           1056, 5,  0, 5,  true  },
    { "mmvq-soa-window-3-23-of-29x1568", 1568, 29, 3, 20, true  },
    { "mmvq-soa-6x4128",                 4128, 6,  0, 6,  false },
    { "mmvq-soa-window-7-16-of-16x2592", 2592, 16, 7, 9,  false },
};

struct mmvq_run {
    std::vector<float> out;
    int                chunks      = 0;
    bool               guard_clean = true;
};

mmvq_run run_mmvq(sycl::queue &     q,
                  const mmvq_case & c,
                  const void *      vx,
                  const void *      vy,
                  const float *     addend_d,
                  float *           dst_d,
                  int               compute_units) {
    const size_t       n = static_cast<size_t>(c.nrows) + DST_GUARD;
    std::vector<float> fill(n, std::numeric_limits<float>::quiet_NaN());
    for (size_t i = c.nrows; i < n; ++i) {
        fill[i] = SENTINEL;
    }
    q.memcpy(dst_d, fill.data(), n * sizeof(float)).wait();

    mmvq_run r;
    r.chunks = mmvq_test_q8_0_launch(q, false, vx, vy, dst_d, c.ncols, c.nrows, c.total_rows, c.row_low, compute_units,
                                     c.fused ? addend_d : nullptr, c.fused ? c.total_rows : 0, c.row_low);
    q.wait_and_throw();

    std::vector<float> all(n);
    q.memcpy(all.data(), dst_d, n * sizeof(float)).wait();
    for (size_t i = c.nrows; i < n; ++i) {
        if (all[i] != SENTINEL) {
            r.guard_clean = false;
        }
    }
    r.out.assign(all.begin(), all.begin() + c.nrows);
    return r;
}

int run_mmvq_cases(sycl::queue & q, std::mt19937 & rng, int compute_units, int & ran) {
    int failed = 0;
    for (const mmvq_case & c : MMVQ_CASES) {
        const q8_0_matrix                     m     = make_matrix(rng, c.total_rows, c.ncols / QK);
        const q8_1_columns                    y     = make_columns(rng, c.ncols, 1);
        const std::vector<uint8_t>            x     = soa_bytes(m);
        const std::vector<uint8_t>            x_old = soa_bytes_old_order_control(m);
        std::vector<float>                    addend(static_cast<size_t>(c.total_rows));
        std::uniform_real_distribution<float> a(-4.0f, 4.0f);
        for (auto & v : addend) {
            v = a(rng);
        }

        std::vector<float> ref(static_cast<size_t>(c.nrows));
        for (int i = 0; i < c.nrows; ++i) {
            const int row = c.row_low + i;
            ref[i]        = static_cast<float>(reference_dot(m, row, y, 0)) + (c.fused ? addend[row] : 0.0f);
        }

        const usm_buffer x_d(q, x.data(), x.size());
        const usm_buffer x_old_d(q, x_old.data(), x_old.size());
        const usm_buffer y_d(q, y.bytes.data(), y.bytes.size());
        const usm_buffer addend_d(q, addend.data(), addend.size() * sizeof(float));
        const usm_buffer dst_d(q, std::vector<float>(static_cast<size_t>(c.nrows) + DST_GUARD).data(),
                               (static_cast<size_t>(c.nrows) + DST_GUARD) * sizeof(float));
        float *          dst = static_cast<float *>(dst_d.ptr);
        const float *    add = static_cast<const float *>(addend_d.ptr);

        const mmvq_run row       = run_mmvq(q, c, x_d.ptr, y_d.ptr, add, dst, 0);
        const mmvq_run split     = run_mmvq(q, c, x_d.ptr, y_d.ptr, add, dst, compute_units);
        const mmvq_run row_old   = run_mmvq(q, c, x_old_d.ptr, y_d.ptr, add, dst, 0);
        const mmvq_run split_old = run_mmvq(q, c, x_old_d.ptr, y_d.ptr, add, dst, compute_units);

        const int want = ggml_sycl::mmvq_column_split_chunks(c.nrows, c.ncols / QK, SOA_STEP_BLOCKS, compute_units);

        const compare_result row_ref       = compare(row.out, ref);
        const compare_result split_ref     = compare(split.out, ref);
        const compare_result row_old_ref   = compare(row_old.out, ref);
        const compare_result split_old_ref = compare(split_old.out, ref);

        std::string why;
        if (row.chunks != 1) {
            why += " row-form-did-not-run";
        }
        if (split.chunks != want || split.chunks <= 1) {
            why += " split-chunks";
        }
        if (!row_ref.ok) {
            why += " row-vs-ref";
        }
        if (!split_ref.ok) {
            why += " split-vs-ref";
        }
        if (!row.guard_clean || !split.guard_clean) {
            why += " wrote-past-window";
        }
        if (row_old_ref.ok) {
            why += " row-old-order-control-passed(case cannot tell the orders apart)";
        }
        if (split_old_ref.ok) {
            why += " split-old-order-control-passed(case cannot tell the orders apart)";
        }
        const bool ok = why.empty();
        std::printf(
            "CASE name=%s rows=%d/%d row_low=%d ncols=%d fused=%d chunks=%d (rule %d) row-vs-ref max_diff=%.3e "
            "split-vs-ref max_diff=%.3e old-order-control row max_diff=%.3e split max_diff=%.3e -> %s%s\n",
            c.name, c.nrows, c.total_rows, c.row_low, c.ncols, c.fused ? 1 : 0, split.chunks, want, row_ref.max_diff,
            split_ref.max_diff, row_old_ref.max_diff, split_old_ref.max_diff, ok ? "PASS" : "FAIL:", why.c_str());
        ++ran;
        if (!ok) {
            ++failed;
        }
    }
    return failed;
}

// ---------------------------------------------------------------------------------------------------------------
// mmq: mul_mat_q8_0_soa on one matrix of nrows plane rows, batch activation columns and a row window.

struct mmq_case {
    const char * name;
    int          ncols;  // a multiple of 128: the mmq kernel takes 4 blocks per k step and has no partial step
    int          nrows;  // plane rows
    int          row_low;
    int          row_high;
    int          batch;
};

// The window computes row_diff = row_high - row_low rows from the start of the plane. need_check is on when
// row_diff % 128 != 0: 300, 200 and 131 rows are on, 128 and 256 rows are off.
constexpr mmq_case MMQ_CASES[] = {
    { "mmq-soa-300x1152-n37",                  1152, 300, 0,  300, 37  },
    { "mmq-soa-window-44-172-of-300x1152-n37", 1152, 300, 44, 172, 37  },
    { "mmq-soa-window-0-200-of-300x1152-n5",   1152, 300, 0,  200, 5   },
    { "mmq-soa-131x1408-n130",                 1408, 131, 0,  131, 130 },
    { "mmq-soa-256x2176-n64",                  2176, 256, 0,  256, 64  },
};

struct mmq_run {
    bool               launched = false;
    std::vector<float> out;  // row_diff * batch, column-major with the stride removed
    bool               guard_clean = true;
};

mmq_run run_mmq(sycl::queue & q, const mmq_case & c, const void * vx, const void * vy, float * dst_d) {
    const int          row_diff = c.row_high - c.row_low;
    // mul_mat_q8_0_soa bounds the rows it writes by the destination stride, not by the window, so the need_check
    // variant may write rows [row_diff, stride) of a column. Nothing may be written past the last column.
    const int          stride   = row_diff + 3;
    const size_t       n        = static_cast<size_t>(stride) * c.batch + DST_GUARD;
    std::vector<float> fill(n, std::numeric_limits<float>::quiet_NaN());
    for (size_t i = static_cast<size_t>(stride) * c.batch; i < n; ++i) {
        fill[i] = SENTINEL;
    }
    q.memcpy(dst_d, fill.data(), n * sizeof(float)).wait();

    ggml_sycl::mmq_bench_args args;
    args.stream               = &q;
    args.weight_type          = GGML_TYPE_Q8_0;
    args.layout               = GGML_LAYOUT_SOA;
    args.weights              = vx;
    args.layout_base          = vx;
    args.activations          = vy;
    args.output               = dst_d;
    args.ncols                = c.ncols;
    args.nrows                = c.nrows;
    args.batch                = c.batch;
    args.row_low              = c.row_low;
    args.row_high             = c.row_high;
    args.src1_padded_row_size = c.ncols;
    args.dst_row_stride       = stride;

    mmq_run r;
    r.launched = ggml_sycl::ggml_sycl_mmq_bench_launch(args, nullptr);
    q.wait_and_throw();

    std::vector<float> all(n);
    q.memcpy(all.data(), dst_d, n * sizeof(float)).wait();
    for (size_t i = static_cast<size_t>(stride) * c.batch; i < n; ++i) {
        if (all[i] != SENTINEL) {
            r.guard_clean = false;
        }
    }
    r.out.resize(static_cast<size_t>(row_diff) * c.batch);
    for (int col = 0; col < c.batch; ++col) {
        for (int row = 0; row < row_diff; ++row) {
            r.out[static_cast<size_t>(col) * row_diff + row] = all[static_cast<size_t>(col) * stride + row];
        }
    }
    return r;
}

int run_mmq_cases(sycl::queue & q, std::mt19937 & rng, int & ran) {
    int failed = 0;
    for (const mmq_case & c : MMQ_CASES) {
        const int                  row_diff = c.row_high - c.row_low;
        const q8_0_matrix          m        = make_matrix(rng, c.nrows, c.ncols / QK);
        const q8_1_columns         y        = make_columns(rng, c.ncols, c.batch);
        const std::vector<uint8_t> x        = soa_bytes(m);
        const std::vector<uint8_t> x_old    = soa_bytes_old_order_control(m);

        std::vector<float> ref(static_cast<size_t>(row_diff) * c.batch);
        for (int col = 0; col < c.batch; ++col) {
            for (int row = 0; row < row_diff; ++row) {
                ref[static_cast<size_t>(col) * row_diff + row] = static_cast<float>(reference_dot(m, row, y, col));
            }
        }

        const size_t     dst_floats = static_cast<size_t>(row_diff + 3) * c.batch + DST_GUARD;
        const usm_buffer x_d(q, x.data(), x.size());
        const usm_buffer x_old_d(q, x_old.data(), x_old.size());
        const usm_buffer y_d(q, y.bytes.data(), y.bytes.size());
        const usm_buffer dst_d(q, std::vector<float>(dst_floats).data(), dst_floats * sizeof(float));
        float *          dst = static_cast<float *>(dst_d.ptr);

        const mmq_run run     = run_mmq(q, c, x_d.ptr, y_d.ptr, dst);
        const mmq_run run_old = run_mmq(q, c, x_old_d.ptr, y_d.ptr, dst);

        const compare_result got_ref     = compare(run.out, ref);
        const compare_result got_old_ref = compare(run_old.out, ref);

        std::string why;
        if (!run.launched || !run_old.launched) {
            why += " launch-refused";
        }
        if (!got_ref.ok) {
            why += " mmq-vs-ref";
        }
        if (!run.guard_clean) {
            why += " wrote-past-window";
        }
        if (got_old_ref.ok) {
            why += " old-order-control-passed(case cannot tell the orders apart)";
        }
        const bool ok = why.empty();
        std::printf(
            "CASE name=%s plane_rows=%d window=[%d,%d) ncols=%d batch=%d need_check=%d (variant not asserted) "
            "mmq-vs-ref max_diff=%.3e viol=%zu old-order-control max_diff=%.3e -> %s%s\n",
            c.name, c.nrows, c.row_low, c.row_high, c.ncols, c.batch, row_diff % 128 != 0 ? 1 : 0, got_ref.max_diff,
            got_ref.violations, got_old_ref.max_diff, ok ? "PASS" : "FAIL:", why.c_str());
        ++ran;
        if (!ok) {
            ++failed;
        }
    }
    return failed;
}

// ---------------------------------------------------------------------------------------------------------------
// dmmv: the three Q8_0 SOA matvec kernels on a buffer of one or several matrices and a row window inside one matrix.

struct dmmv_case {
    const char * name;
    int          ncols;
    int          matrix_rows;
    int          matrices;
    int          row_low;  // buffer row of the first launched row
    int          nrows;
};

// Row counts are odd or prime, and most column counts leave a kernel's last step partly out of range. The last two
// cases launch rows of the second and of the third matrix of a buffer of three: the plane read is not the buffer's
// first, and the row inside it is not the buffer row.
constexpr dmmv_case DMMV_CASES[] = {
    { "dmmv-soa-23x160",                   160,  23, 1, 0,  23 },
    { "dmmv-soa-11x1056",                  1056, 11, 1, 0,  11 },
    { "dmmv-soa-window-3-12-of-17x384",    384,  17, 1, 3,  9  },
    { "dmmv-soa-window-9-13-of-3x7x288",   288,  7,  3, 9,  4  },
    { "dmmv-soa-window-12-18-of-3x6x2400", 2400, 6,  3, 12, 6  },
};

// A matvec kernel adds a row up in an order of its own, and in a GGML_SYCL_F16 build the default one adds it up in
// f16. The dmmv cases are built so that every partial sum is exact in an f16 whatever the order: scales that are one
// of three neighbouring powers of two, a few small quants per block, activations of +1 or -1, and a row whose
// |quant| * largest scale adds up to less than 2^11 units of the smallest scale. The results are compared for equality.
constexpr int EXACT_SCALE_EXP_MIN   = -5;
constexpr int EXACT_SCALE_STEPS     = 3;
constexpr int EXACT_SCALE_UNITS_MAX = 1 << (EXACT_SCALE_STEPS - 1);  // the largest scale in units of the smallest
constexpr int EXACT_QUANT_MAX       = 3;
constexpr int EXACT_ROW_UNITS_LIMIT = 1 << 11;

q8_0_matrix make_exact_matrix(std::mt19937 & rng, int rows, int bpr) {
    const int nonzero = std::min(QK, (EXACT_ROW_UNITS_LIMIT - 1) / (bpr * EXACT_QUANT_MAX * EXACT_SCALE_UNITS_MAX));
    std::uniform_int_distribution<int> scale_step(0, EXACT_SCALE_STEPS - 1);
    std::uniform_int_distribution<int> magnitude(1, EXACT_QUANT_MAX);
    std::uniform_int_distribution<int> negative(0, 1);
    std::vector<int>                   positions(QK);
    q8_0_matrix                        m;
    m.rows = rows;
    m.bpr  = bpr;
    m.blocks.resize(static_cast<size_t>(rows) * bpr);
    for (aos_block & b : m.blocks) {
        b.d = ggml_fp32_to_fp16(std::ldexp(1.0f, EXACT_SCALE_EXP_MIN + scale_step(rng)));
        std::memset(b.qs, 0, sizeof(b.qs));
        std::iota(positions.begin(), positions.end(), 0);
        std::shuffle(positions.begin(), positions.end(), rng);
        for (int k = 0; k < nonzero; ++k) {
            const int q        = magnitude(rng);
            b.qs[positions[k]] = static_cast<int8_t>(negative(rng) != 0 ? -q : q);
        }
    }
    fill_dequantized(m);
    return m;
}

struct dmmv_data {
    const dmmv_case *    c = nullptr;
    q8_0_matrix          m;        // every row of the buffer
    std::vector<uint8_t> x;        // the layout under test
    std::vector<uint8_t> x_old;    // the old-order control
    std::vector<uint8_t> y;        // ncols activations, each of the width the kernels read
    std::vector<float>   ref;      // nrows
    std::vector<float>   ref_old;  // nrows: what a stored-order read of x_old gives
};

// Builds one case and checks on the host what its device comparison rests on: every partial sum of a launched row is
// exact, and a kernel that reads the stored order gets another value than the reference for at least one launched row
// of the old-order control.
bool prepare_dmmv_case(std::mt19937 & rng, const dmmv_case & c, size_t act_bytes, dmmv_data & d) {
    const int bpr = c.ncols / QK;
    d.c           = &c;
    d.m           = make_exact_matrix(rng, c.matrix_rows * c.matrices, bpr);
    d.x           = soa_bytes(d.m, c.matrix_rows);
    d.x_old       = soa_bytes_old_order_control(d.m);

    std::uniform_int_distribution<int> negative(0, 1);
    std::vector<float>                 y(static_cast<size_t>(c.ncols));
    d.y.resize(y.size() * act_bytes);
    for (size_t k = 0; k < y.size(); ++k) {
        y[k] = negative(rng) != 0 ? -1.0f : 1.0f;
        if (act_bytes == sizeof(ggml_fp16_t)) {
            const ggml_fp16_t h = ggml_fp32_to_fp16(y[k]);
            std::memcpy(d.y.data() + k * act_bytes, &h, sizeof(h));
        } else {
            std::memcpy(d.y.data() + k * act_bytes, &y[k], sizeof(float));
        }
    }

    const int matrix     = c.row_low / c.matrix_rows;
    const int matrix_row = c.row_low - matrix * c.matrix_rows;  // of the first launched row, inside its matrix
    int       units_max  = 0;
    int       old_differ = 0;
    d.ref.resize(static_cast<size_t>(c.nrows));
    d.ref_old.resize(static_cast<size_t>(c.nrows));
    for (int i = 0; i < c.nrows; ++i) {
        double acc     = 0.0;
        double acc_old = 0.0;
        int    units   = 0;
        for (int kb = 0; kb < bpr; ++kb) {
            const size_t      block = static_cast<size_t>(c.row_low + i) * bpr + kb;
            const aos_block & b     = d.m.blocks[block];

            // The stored order reads element kb * matrix_rows + row of the matrix's plane; the old-order control holds
            // there the scale of the block of that number in the matrix.
            const size_t plane_element = static_cast<size_t>(kb) * c.matrix_rows + matrix_row + i;
            const size_t old_block     = static_cast<size_t>(matrix) * c.matrix_rows * bpr + plane_element;
            int          block_dot     = 0;
            for (int k = 0; k < QK; ++k) {
                const float a = y[static_cast<size_t>(kb) * QK + k];
                acc += static_cast<double>(d.m.deq[block * QK + k]) * static_cast<double>(a);
                block_dot += a < 0.0f ? -b.qs[k] : b.qs[k];
                units += std::abs(b.qs[k]) * EXACT_SCALE_UNITS_MAX;
            }
            acc_old += static_cast<double>(ggml_fp16_to_fp32(d.m.blocks[old_block].d)) * block_dot;
        }
        d.ref[i]     = static_cast<float>(acc);
        d.ref_old[i] = static_cast<float>(acc_old);
        units_max    = std::max(units_max, units);
        if (d.ref_old[i] != d.ref[i]) {
            ++old_differ;
        }
    }

    const bool ok = units_max < EXACT_ROW_UNITS_LIMIT && old_differ > 0;
    std::printf(
        "HOST dmmv name=%s activation_bytes=%zu row_units_max=%d (limit %d) old-order rows that differ=%d of %d "
        "-> %s\n",
        c.name, act_bytes, units_max, EXACT_ROW_UNITS_LIMIT, old_differ, c.nrows, ok ? "PASS" : "FAIL");
    return ok;
}

bool prepare_dmmv_cases(std::vector<dmmv_data> & data) {
    const size_t act_bytes = dmmv_test_activation_bytes();
    if (act_bytes != sizeof(ggml_fp16_t) && act_bytes != sizeof(float)) {
        std::printf("HOST dmmv an activation of %zu bytes is neither an f16 nor a float -> FAIL\n", act_bytes);
        return false;
    }
    // A generator of their own, so the cases above keep their data when these change.
    std::mt19937 rng(20261224);
    bool         ok = true;
    data.resize(sizeof(DMMV_CASES) / sizeof(DMMV_CASES[0]));
    for (size_t i = 0; i < data.size(); ++i) {
        ok = prepare_dmmv_case(rng, DMMV_CASES[i], act_bytes, data[i]) && ok;
    }
    return ok;
}

constexpr char DMMV_ENV_SIMPLE[] = "GGML_SYCL_DMMV_SIMPLE_SOA";
constexpr char DMMV_ENV_DIRECT[] = "GGML_SYCL_DMMV_DIRECT_SOA";

struct dmmv_variant {
    const char *         name;
    const char *         env;  // the variable whose presence selects the kernel; nullptr: neither is set
    dmmv_q8_0_soa_kernel kernel;
};

constexpr dmmv_variant DMMV_VARIANTS[] = {
    { "reorder", nullptr,         DMMV_Q8_0_SOA_KERNEL_REORDER },
    { "simple",  DMMV_ENV_SIMPLE, DMMV_Q8_0_SOA_KERNEL_SIMPLE  },
    { "direct",  DMMV_ENV_DIRECT, DMMV_Q8_0_SOA_KERNEL_DIRECT  },
};

struct dmmv_run {
    std::vector<float>   out;
    dmmv_q8_0_soa_kernel kernel      = DMMV_Q8_0_SOA_KERNEL_REORDER;
    bool                 guard_clean = true;
};

dmmv_run run_dmmv(sycl::queue & q, const dmmv_case & c, const void * vx, const void * vy, float * dst_d) {
    const size_t       n = static_cast<size_t>(c.nrows) + DST_GUARD;
    std::vector<float> fill(n, std::numeric_limits<float>::quiet_NaN());
    for (size_t i = c.nrows; i < n; ++i) {
        fill[i] = SENTINEL;
    }
    q.memcpy(dst_d, fill.data(), n * sizeof(float)).wait();

    dmmv_run r;
    r.kernel = dmmv_test_q8_0_soa_launch(q, vx, vy, dst_d, c.ncols, c.nrows,
                                         static_cast<int64_t>(c.matrix_rows) * c.matrices, c.row_low, c.matrix_rows);
    q.wait_and_throw();

    std::vector<float> all(n);
    q.memcpy(all.data(), dst_d, n * sizeof(float)).wait();
    for (size_t i = c.nrows; i < n; ++i) {
        if (all[i] != SENTINEL) {
            r.guard_clean = false;
        }
    }
    r.out.assign(all.begin(), all.begin() + c.nrows);
    return r;
}

// Rows that do not equal the reference; a NaN is one.
size_t count_unequal(const std::vector<float> & got, const std::vector<float> & ref) {
    size_t n = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!(got[i] == ref[i])) {
            ++n;
        }
    }
    return n;
}

int run_dmmv_cases(sycl::queue & q, const std::vector<dmmv_data> & data, int & ran) {
    int failed = 0;
    for (const dmmv_variant & v : DMMV_VARIANTS) {
        unsetenv(DMMV_ENV_SIMPLE);
        unsetenv(DMMV_ENV_DIRECT);
        if (v.env != nullptr) {
            setenv(v.env, "1", 1);
        }
        for (const dmmv_data & d : data) {
            const dmmv_case & c          = *d.c;
            const size_t      dst_floats = static_cast<size_t>(c.nrows) + DST_GUARD;
            const usm_buffer  x_d(q, d.x.data(), d.x.size());
            const usm_buffer  x_old_d(q, d.x_old.data(), d.x_old.size());
            const usm_buffer  y_d(q, d.y.data(), d.y.size());
            const usm_buffer  dst_d(q, std::vector<float>(dst_floats).data(), dst_floats * sizeof(float));
            float *           dst = static_cast<float *>(dst_d.ptr);

            const dmmv_run run     = run_dmmv(q, c, x_d.ptr, y_d.ptr, dst);
            const dmmv_run run_old = run_dmmv(q, c, x_old_d.ptr, y_d.ptr, dst);

            const size_t unequal         = count_unequal(run.out, d.ref);
            const size_t old_unequal     = count_unequal(run_old.out, d.ref);
            const size_t old_unpredicted = count_unequal(run_old.out, d.ref_old);

            std::string why;
            if (run.kernel != v.kernel || run_old.kernel != v.kernel) {
                why += " another-kernel-ran";
            }
            if (unequal != 0) {
                why += " dmmv-vs-ref";
            }
            if (!run.guard_clean || !run_old.guard_clean) {
                why += " wrote-past-window";
            }
            if (old_unequal == 0) {
                why += " old-order-control-passed(case cannot tell the orders apart)";
            }
            if (old_unpredicted != 0) {
                why += " old-order-control-is-not-a-stored-order-read";
            }
            const bool ok = why.empty();
            std::printf(
                "CASE name=%s kernel=%s rows=[%d,%d) of %d matrices x %d rows ncols=%d unequal_rows=%zu of %d "
                "old-order-control unequal_rows=%zu unpredicted_rows=%zu -> %s%s\n",
                c.name, v.name, c.row_low, c.row_low + c.nrows, c.matrices, c.matrix_rows, c.ncols, unequal, c.nrows,
                old_unequal, old_unpredicted, ok ? "PASS" : "FAIL:", why.c_str());
            ++ran;
            if (!ok) {
                ++failed;
            }
        }
    }
    unsetenv(DMMV_ENV_SIMPLE);
    unsetenv(DMMV_ENV_DIRECT);
    return failed;
}

}  // namespace

int main() {
    // The XMX tile path reads AOS weights; it is off unless this is set to 1, and the SOA kernel is what is under test.
    unsetenv("GGML_SYCL_XMX_MMQ");

    if (!check_host_layout()) {
        std::printf("FAIL: the host producer does not build the [blocks_per_row][matrix_rows] scale plane\n");
        return 1;
    }

    std::vector<dmmv_data> dmmv;
    if (!prepare_dmmv_cases(dmmv)) {
        std::printf("FAIL: a dmmv case is not exact, or cannot tell the stored order from the old one\n");
        return 1;
    }

    sycl::queue q;
    try {
        q = sycl::queue(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    } catch (const sycl::exception & e) {
        std::fprintf(stderr, "SKIP: no usable SYCL GPU: %s\n", e.what());
        return LLAMA_TEST_EXIT_SKIP;
    }
    const int compute_units = static_cast<int>(q.get_device().get_info<sycl::info::device::max_compute_units>());
    std::printf("device: %s compute_units=%d\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                compute_units);

    for (const mmvq_case & c : MMVQ_CASES) {
        if (ggml_sycl::mmvq_column_split_chunks(c.nrows, c.ncols / QK, SOA_STEP_BLOCKS, compute_units) <= 1) {
            std::fprintf(stderr, "SKIP: %d compute units keep the row form on %s; nothing to compare\n", compute_units,
                         c.name);
            return LLAMA_TEST_EXIT_SKIP;
        }
    }

    std::mt19937 rng(20261223);
    int          failed = 0;
    int          ran    = 0;
    try {
        failed += run_mmvq_cases(q, rng, compute_units, ran);
        failed += run_mmq_cases(q, rng, ran);
        failed += run_dmmv_cases(q, dmmv, ran);
    } catch (const std::exception & e) {
        std::printf("FAIL: exception: %s\n", e.what());
        return 1;
    }

    if (failed != 0) {
        std::printf("FAIL: q8_0 soa [K/32][N] kernels: %d of %d cases failed\n", failed, ran);
        return 1;
    }
    std::printf("PASS: q8_0 soa [K/32][N] kernels (%d cases)\n", ran);
    return 0;
}
