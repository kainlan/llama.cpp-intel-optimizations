#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

// Offline int8 systolic trial for the Glimmer FFN: Q4_K weights, expanded to int8 (16-bit fixed point) with one scale
// per 256 block, x Q8_K-style int8 activations on the B70.
// Same operand contract as the FP16 control (glimmer_joint / glimmer_project): 512 rows, AOS Q4_K weights, K 6656
// for the joint pair and K 19968 for down. See README.md section "Int8 trial" for the design and the checks.
namespace glimmer_int8 {

// kernel variants. Exact arms (checked against the host reference; the first is the reference arm of the speed rounds):
//   32r-early   a thread owns 32 rows (16 threads per group); one barrier pair per K256 block, signalled behind the
//               block's stage stores and waited at the next step
//   32r-x2      32r-early with two blocks per barrier pair: an SLM ring of two banks of two blocks, the stage work of
//               the next bank spread over the blocks of the current one
//   32r-x4      the same with four blocks per barrier pair (the ring is 108544 B: with 128 KiB of SLM per core, one
//               group per core)
//   16r-x2      x2 in the 16-row shape (32 threads per group, nibble halves split between thread pairs)
// Stall diagnostics (wrong results, but the real instruction stream of what each arm keeps):
//   reg         every weight, header and SLM feed replaced by registers (an upper bound); 16-row shape
//   feed-32r    the whole loop (the same slab loads, activation loads, barriers and accumulation) with the expansion
//               done once before it and no weight loads in it
//   feed-32r-nobar  the same without the loop's fence, signal and wait
//   neg         32r-early with 7 added to exactly one K32 scale (block 0, group 3) before the expansion: it must
//               fail the check
enum mode {
    MODE_FULL_32R_EARLY = 0,
    MODE_REG            = 1,
    MODE_NEG            = 2,
    MODE_FEED_32R       = 3,
    MODE_FEED_32R_NOBAR = 4,
    MODE_FULL_32R_X2    = 5,
    MODE_FULL_32R_X4    = 6,
    MODE_FULL_16R_X2    = 7,
};

// The arms whose results are right: they are checked against the host reference and against the control.
constexpr bool mode_exact(int m) {
    return m == MODE_FULL_32R_EARLY || m == MODE_FULL_32R_X2 || m == MODE_FULL_32R_X4 || m == MODE_FULL_16R_X2;
}

constexpr int ROWS = 512;

// Activations in the form the kernels read. For K columns (K a multiple of 256, K / 256 blocks):
//   q  int8  [ROWS][K]            quantised values, one scale per 256 columns (a Q8_K block)
//   d  float [K / 256][ROWS]      the block scale (dequantised value = q * d)
struct act {
    int8_t * q;
    float *  d;
};

constexpr size_t act_q_bytes(int k) {
    return size_t(ROWS) * k;
}

constexpr size_t act_d_bytes(int k) {
    return size_t(k / 256) * ROWS * sizeof(float);
}

// Quantise 512 x k halves (row pitch k) into `to`. Q8_K rule: iscale = 127 / amax, q = rne(iscale * x),
// d = 1 / iscale; the sign convention differs from ggml (positive iscale), the dequantised values do not.
sycl::event quantize(sycl::queue & q, const sycl::half * from, int k, act to);

// gate and up (K 6656, N 19968, AOS Q4_K) x act -> SwiGLU as half [512][19968] in `mid`.
sycl::event joint(sycl::queue & q, int mode, const void * wg, const void * wu, act a, sycl::half * mid);

// down (K 19968, N 6656, AOS Q4_K) x act -> float [512][6656].
sycl::event down(sycl::queue & q, int mode, const void * wd, act a, float * out);

}  // namespace glimmer_int8
