#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

// Offline int8 systolic trial for the Glimmer FFN: Q4_K weights, expanded to int8 (16-bit fixed point) with one scale
// per 256 block, x Q8_K-style int8 activations on the B70.
// Same operand contract as the FP16 control (glimmer_joint / glimmer_project): 512 rows, AOS Q4_K weights, K 6656
// for the joint pair and K 19968 for down. See README.md section "Int8 trial" for the design and the checks.
namespace glimmer_int8 {

// kernel variants: full is the measured kernel; reg replaces every weight, header and SLM feed with registers
// (an upper bound, wrong results); neg adds 7 to exactly one K32 scale (block 0, group 3) before the expansion and
// must fail the check; feed runs the whole loop (the same slab loads, activation loads, barriers and accumulation) with
// the expansion done once before it and no weight loads in it (wrong results): feed minus reg is the cost of the
// SLM feed and the barriers, full minus feed the cost of the expansion and the scale stages.
//
// Stall diagnostics (wrong results, but the real instruction stream of what each arm keeps):
//   feed-nobar   feed without the loop's fence, signal and wait
//   feed-32r     feed in the 32-row shape (a thread owns 32 rows, 16 threads per group)
//   feed-32r-nobar  both
//   feed-256     feed with 64 registers of ballast, so the kernel is built in the 256-register mode of the full
//                kernel (one group per core) and not in the 128-register mode of feed and reg (two groups per core)
//   noload       full without the weight loads: payload and header stay the registers of the prologue
//   noexp        full that stores the raw payload and does not expand it (no pair loads, no arithmetic)
//   nostage      full with the weight loads and the barriers but none of the stage code
// Exact arms (checked against the host reference like full):
//   early        full with the barrier signalled right after the stage stores and waited at the next step
//   32r          full in the 32-row shape, the barrier where full has it
//   32r-early    32r with the early barrier
enum mode {
    MODE_FULL           = 0,
    MODE_REG            = 1,
    MODE_NEG            = 2,
    MODE_FEED           = 3,
    MODE_FEED_NOBAR     = 4,
    MODE_FEED_32R       = 5,
    MODE_FEED_32R_NOBAR = 6,
    MODE_FEED_256       = 7,
    MODE_FULL_NOLOAD    = 8,
    MODE_FULL_NOEXP     = 9,
    MODE_FULL_NOSTAGE   = 10,
    MODE_FULL_EARLY     = 11,
    MODE_FULL_32R       = 12,
    MODE_FULL_32R_EARLY = 13,
};

// The arms whose results are right: they are checked against the host reference and against the control.
constexpr bool mode_exact(int m) {
    return m == MODE_FULL || m == MODE_FULL_EARLY || m == MODE_FULL_32R || m == MODE_FULL_32R_EARLY;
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
