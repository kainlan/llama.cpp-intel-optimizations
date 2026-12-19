#pragma once

// Optional CPU backend procedure. One Q8_0 weight matrix (rows x k), four
// prequantized Q8_0 activations, four independent contiguous F32 outputs.
// The caller handles bias. The CPU backend owns scale conversion and reduction.
#ifdef __cplusplus
extern "C" {
#endif

typedef void ggml_cpu_q8_dot4_fn(int                k,
                                 int                rows,
                                 const void *       weights,
                                 const void * const acts[4],
                                 float * const      out[4]);

#if defined(__AVX2__) && defined(__AVXVNNIINT8__)
extern ggml_cpu_q8_dot4_fn ggml_cpu_q8_dot4;
#endif

#ifdef __cplusplus
}
#endif
