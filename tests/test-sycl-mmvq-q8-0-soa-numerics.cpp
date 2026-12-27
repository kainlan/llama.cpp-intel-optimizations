// GPU numerics test for the Q8_0 SOA and COALESCED MMVQ kernels
// (reorder_mul_mat_vec_q8_0_q8_1_sycl / coalesced_mul_mat_vec_q8_0_q8_1_sycl,
// mmvq.cpp): both must agree with each other AND with a CPU reference that
// correctly quantizes activations to Q8_1 before the dot product, across a
// representative set of Mistral- and non-Mistral-shaped Q8_0 dense
// projections. Born from llama.cpp-6cgq (the Q8_0 SOA-vs-COALESCED small-N
// bandwidth-deficit investigation): the ticket tried two kernel-side fixes
// -- see the section below for both, and why neither shipped -- but this
// numerics coverage outlived them and is the part worth keeping regardless
// of which layout wins any future default-flip decision.
//
// GPU and model-loading binaries in this fork are run only from the lead
// session, one at a time (CLAUDE.md, Hard-Won Rules) -- this binary is no
// exception:
//
//   source /opt/intel/oneapi/setvars.sh --force
//   ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-mmvq-q8-0-soa-numerics
//
// Strategy per shape: build ONE weight tensor's worth of random Q8_0 blocks
// and ONE input tensor's worth of random F32 activations, materialize the
// SAME bytes as two SEPARATE device weight tensors -- one forced SOA, one
// forced COALESCED, via the ggml-sycl-private-fixtures layout-override hook
// (the same mechanism tests/test-q8-0-layout-cache-path-mmvq.cpp uses to
// force SOA caching) -- run MUL_MAT on each, and compare:
//   (a) SOA GPU output vs a CPU dequant+dot reference,
//   (b) COALESCED GPU output vs the same CPU reference,
//   (c) SOA GPU output vs COALESCED GPU output directly.
// (a)+(b) catch either kernel drifting from correct; (c) is the direct
// "SOA vs COALESCED" comparison, and is the tightest of the three since
// both read literally the same weight bytes.
//
// CPU REFERENCE CORRECTNESS: MMVQ computes Q8_0(weight) . Q8_1(activation),
// NOT Q8_0(weight) . F32(activation). An earlier version of this file
// dot-producted the weight's dequantized int8 values directly against the
// RAW F32 input, skipping the activation-side quantization the production
// kernel actually performs -- and was caught exactly the way a broken
// reference should be caught: the coalesced kernel failed it by nearly the
// same magnitude as SOA (max_rel ~9x and ~5x) while the real model emits
// correct tokens through both paths, so the reference was self-evidently
// the thing that was wrong, not either kernel. quantize_q8_1_ref() below is
// transcribed from quantize_row_q8_1_ref's actual CPU implementation
// (ggml/src/ggml-quants.c:302 at the time this was written -- amax/127
// scale, round() quants, one block of 32 per scale, scale round-tripped
// through fp16 since block_q8_1.d is stored fp16 on both host and device)
// rather than re-derived from memory, and is applied to each batch column
// of the F32 input before the dot product, matching what the production
// dispatch's activation-quantization kernel does ahead of every MMVQ call.
//
// TWO REFERENCES (llama.cpp-5nwf): with 2 or more rows of activations a SOA weight runs the oneDNN route
// (GGML_SYCL_ONEDNN_WOQ_Q8, on by default), which multiplies in F16: the activations are handed over in F16 and
// oneDNN expands scale * int8 to F16. There SOA is compared with a reference that rounds both that way, and (c) does
// not apply: the coalesced kernel still rounds the activations to 8 bits.
//
// llama.cpp-6cgq's TWO KERNEL-SIDE FIXES, BOTH REFUTED BY GPU MEASUREMENT
// (neither shipped; recorded here so a future attempt does not repeat them
// without new evidence):
//   Round 1 (occupancy): at a fixed nrows, the SOA and COALESCED dispatch
//   functions build byte-identical nd_ranges -- occupancy is not a
//   difference between them. Spreading small-nrows rows across more,
//   smaller work-groups (raising 64 work-groups to 512 at N=1024 on the
//   B70) moved that shape from 73% to 74% of peak bandwidth and left
//   Mistral Q8_0 tg128 statistically unchanged with the change on vs off,
//   on both cards -- occupancy was never the dominant limiter.
//   Round 2 (D-plane access pattern): byte-level analysis found the SOA
//   kernel's QS-plane reads already perfectly coalesced (256 contiguous
//   bytes per sub-group per iteration) but its D-plane (per-block fp16
//   scale) reads scattered into 8 separate, redundant, 2-byte-per-lane
//   loads spanning only 16 contiguous bytes of genuinely distinct data.
//   Staging each row's D-plane segment into SLM once per row (confirmed by
//   the profiler to engage on every dispatch) MOVED THE NEEDLE THE WRONG
//   WAY: N=1024 on the B70 went from 72% to 71% of peak bandwidth; large-N
//   shapes were unchanged; Mistral Q8_0 tg128 and the direct SOA-vs-
//   COALESCED gap (B50 -1.8%, B70 -3.3%) were statistically the same with
//   the fix on vs off. The kernel was numerically correct at every step
//   (both fixes passed every correctness gate) -- the hypothesis was wrong,
//   not the implementation.
// What remains unexplained is a ~2-3% SOA-vs-COALESCED gap that byte-level
// memory-access analysis does not account for; the leading candidate is
// instruction-level scheduling (the quant load width/order per lane versus
// the coalesced kernel's word-major single-load structure), which needs
// GTPin/VTune-class instruction profiling, not another blind kernel
// rewrite. llama.cpp-2zsc made SOA the default for dense Q8_0 weights at
// every width, so this gap is a decode cost of the default.
// GGML_SYCL_Q8_DENSE_LAYOUT=coalesced keeps COALESCED on tile-aligned rows.

#include "common.hpp"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml-sycl/ggml-sycl-test.hpp"
#include "ggml.h"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define QK8_0 32
#define QK8_1 32  // Q8_1 activation blocks are also 32 elements, same as Q8_0.

typedef struct {
    ggml_fp16_t d;
    int8_t      qs[QK8_0];
} block_q8_0_test;

static_assert(sizeof(block_q8_0_test) == 34, "block_q8_0 size mismatch");

static int g_failures = 0;

static ggml_backend_buffer_t alloc_tensor_buffer(ggml_backend_buffer_type_t buft,
                                                 ggml_tensor *              tensor,
                                                 ggml_backend_buffer_usage  usage) {
    const size_t          size   = ggml_backend_buft_get_alloc_size(buft, tensor);
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, size);
    if (!buffer) {
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buffer, usage);
    ggml_backend_tensor_alloc(buffer, tensor, ggml_backend_buffer_get_base(buffer));
    return buffer;
}

static void fill_q8_0_random(block_q8_0_test * blocks, int nblocks, std::mt19937 & rng) {
    std::uniform_int_distribution<int>    qdist(-120, 120);
    std::uniform_real_distribution<float> ddist(0.001f, 0.05f);
    for (int i = 0; i < nblocks; ++i) {
        blocks[i].d = ggml_fp32_to_fp16(ddist(rng));
        for (int j = 0; j < QK8_0; ++j) {
            blocks[i].qs[j] = static_cast<int8_t>(qdist(rng));
        }
    }
}

// Transcribed from quantize_row_q8_1_ref (ggml/src/ggml-quants.c) -- see the
// file header comment for why this must match that function exactly rather
// than being approximated. block_q8_1.s (computed at ggml-quants.c:326-334
// as d*sum(qs)) is deliberately not reproduced here: the Q8_0 x Q8_1 dot
// product only ever reads `d` (see reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>,
// vecdotq.hpp), so `s` -- used by the asymmetric/zero-point quant types --
// has nothing to compare against in this reference.
static void quantize_q8_1_ref(const float * x, int n, std::vector<int8_t> & qs_out, std::vector<float> & d_out) {
    const int nb = n / QK8_1;
    qs_out.resize((size_t) n);
    d_out.resize((size_t) nb);
    for (int i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_1; ++j) {
            amax = std::max(amax, std::fabs(x[(size_t) i * QK8_1 + j]));
        }
        const float d  = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        for (int j = 0; j < QK8_1; ++j) {
            qs_out[(size_t) i * QK8_1 + j] = (int8_t) std::lround((double) (x[(size_t) i * QK8_1 + j] * id));
        }
        // block_q8_1.d is stored fp16 on both host and device; round-trip so
        // the reference uses the same truncated scale the GPU kernel reads.
        d_out[(size_t) i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
    }
}

// quantize_activations: the activations go through Q8_1 first, as in the MMVQ kernels; otherwise activations and
// weights are rounded to F16, as in the oneDNN route (see "TWO REFERENCES" in the file header).
static void compute_reference(const block_q8_0_test * weights,
                              const float *           input,
                              float *                 output,
                              int                     ncols,
                              int                     nrows,
                              int                     batch,
                              bool                    quantize_activations) {
    const int blocks_per_row = ncols / QK8_0;

    std::vector<int8_t> act_qs;
    std::vector<float>  act_d;
    std::vector<float>  act_f16((size_t) ncols);
    for (int b = 0; b < batch; ++b) {
        const float * input_col = input + (size_t) b * ncols;
        quantize_q8_1_ref(input_col, ncols, act_qs, act_d);
        for (int i = 0; i < ncols; ++i) {
            act_f16[(size_t) i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(input_col[i]));
        }

        float * out_col = output + (size_t) b * nrows;
        for (int row = 0; row < nrows; ++row) {
            double                  sum        = 0.0;
            const block_q8_0_test * row_blocks = weights + (size_t) row * blocks_per_row;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const block_q8_0_test * w  = row_blocks + blk;
                const float             wd = ggml_fp16_to_fp32(w->d);
                if (!quantize_activations) {
                    double dot = 0.0;
                    for (int j = 0; j < QK8_0; ++j) {
                        const float w_f16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(wd * (float) w->qs[j]));
                        dot += (double) w_f16 * (double) act_f16[(size_t) blk * QK8_0 + j];
                    }
                    sum += dot;
                    continue;
                }
                const float ad  = act_d[(size_t) blk];
                int32_t     dot = 0;
                for (int j = 0; j < QK8_0; ++j) {
                    dot += (int32_t) w->qs[j] * (int32_t) act_qs[(size_t) blk * QK8_0 + j];
                }
                sum += (double) wd * (double) ad * (double) dot;
            }
            out_col[row] = (float) sum;
        }
    }
}

// Runs one MUL_MAT under the given forced layout and returns the GPU output
// (empty on failure, with a printed reason). weight_data/input_data are the
// SAME bytes for every call in a shape so SOA and COALESCED read identical
// weights.
static std::vector<float> run_layout(ggml_backend_t                       backend,
                                     ggml_layout_mode                     layout,
                                     const char *                         layout_name,
                                     int                                  ncols,
                                     int                                  nrows,
                                     int                                  batch,
                                     const std::vector<block_q8_0_test> & weight_data,
                                     const std::vector<float> &           input_data) {
    std::vector<float> empty;

    ggml_init_params params = { 16 * 1024 * 1024, nullptr, true };
    ggml_context *   ctx    = ggml_init(params);
    if (!ctx) {
        std::printf("FAIL [%s]: ggml_init failed\n", layout_name);
        ++g_failures;
        return empty;
    }

    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ncols, nrows);
    ggml_set_name(weight, "mmvq_q8_0_soa_numerics_weight");
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, batch);
    ggml_set_name(input, "mmvq_q8_0_soa_numerics_input");
    ggml_tensor * output = ggml_mul_mat(ctx, weight, input);

    ggml_backend_buffer_type_t weight_buft = ggml_backend_sycl_host_buffer_type();
    ggml_backend_buffer_type_t dev_buft    = ggml_backend_get_default_buffer_type(backend);

    ggml_backend_buffer_t weight_buf = alloc_tensor_buffer(weight_buft, weight, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t input_buf  = alloc_tensor_buffer(dev_buft, input, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    ggml_backend_buffer_t output_buf = alloc_tensor_buffer(dev_buft, output, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

    auto cleanup = [&](ggml_sycl_model_token * model) {
        if (weight_buf) {
            ggml_backend_buffer_free(weight_buf);
        }
        if (input_buf) {
            ggml_backend_buffer_free(input_buf);
        }
        if (output_buf) {
            ggml_backend_buffer_free(output_buf);
        }
        ggml_free(ctx);
        if (model) {
            (void) ggml_backend_sycl_model_unloaded_token(*model);
        }
    };

    if (!weight_buf || !input_buf || !output_buf) {
        std::printf("FAIL [%s]: buffer allocation failed\n", layout_name);
        ++g_failures;
        cleanup(nullptr);
        return empty;
    }

    // See test-q8-0-layout-cache-path-mmvq.cpp: host-weight registration is
    // only honoured inside a model-load transaction, and that transaction is
    // the only producer of a dense-weight cache entry -- so registration and
    // upload must both happen inside it (llama.cpp-43uy).
    ggml_sycl::test_clear_host_weight_registry();
    ggml_sycl::test_layout_override_guard layout_guard(layout);

    ggml_sycl_load_txn    load{};
    ggml_sycl_model_token model{};
    if (ggml_backend_sycl_model_load_begin(&load) != GGML_SYCL_LIFECYCLE_OK) {
        std::printf("FAIL [%s]: model_load_begin failed\n", layout_name);
        ++g_failures;
        cleanup(nullptr);
        return empty;
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev) {
        ggml_backend_sycl_register_host_weight_tensor(dev, weight);
    }
    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size() * sizeof(block_q8_0_test));

    if (ggml_backend_sycl_model_load_end(load, true, &model) != GGML_SYCL_LIFECYCLE_OK) {
        std::printf("FAIL [%s]: model_load_end failed\n", layout_name);
        ++g_failures;
        cleanup(nullptr);
        return empty;
    }

    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));

    auto resolved = ggml_sycl_resolve(weight, 0);
    if (!resolved || resolved.layout != layout) {
        std::printf("FAIL [%s]: expected layout not resolved (got %d)\n", layout_name,
                    resolved ? (int) resolved.layout : -1);
        ++g_failures;
        cleanup(&model);
        return empty;
    }

    // Overwrite the AoS staging bytes so a kernel that (incorrectly) reads
    // them instead of the resolved/cached layout cannot pass by accident.
    std::memset(weight->data, 0, ggml_nbytes(weight));

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    const enum ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        std::printf("FAIL [%s]: graph compute failed (status=%d)\n", layout_name, (int) status);
        ++g_failures;
        cleanup(&model);
        return empty;
    }

    std::vector<float> gpu_output((size_t) nrows * batch, 0.0f);
    ggml_backend_tensor_get(output, gpu_output.data(), 0, gpu_output.size() * sizeof(float));

    cleanup(&model);
    return gpu_output;
}

// Per-element numpy-`allclose`-style tolerance: an element passes when
// |got-ref| <= abs_tol + rel_tol*|ref|, and the WHOLE comparison passes only
// when every element does. An earlier version used global maxima with
// `max_rel < rel_tol || max_diff < abs_tol` -- an unconditional OR that let
// a small max_diff silently excuse an arbitrarily large max_rel (or vice
// versa) across the WHOLE array, rather than requiring each element to
// satisfy a real combined bound.
static void compare(const char *               what,
                    const std::vector<float> & got,
                    const std::vector<float> & ref,
                    float                      rel_tol,
                    float                      abs_tol) {
    if (got.empty() || ref.empty() || got.size() != ref.size()) {
        std::printf("FAIL [%s]: size mismatch or missing output (got=%zu ref=%zu)\n", what, got.size(), ref.size());
        ++g_failures;
        return;
    }
    float  max_diff   = 0.0f;
    float  max_rel    = 0.0f;
    size_t violations = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float diff = std::fabs(got[i] - ref[i]);
        max_diff         = std::max(max_diff, diff);
        const float rel  = std::fabs(ref[i]) > 1e-6f ? diff / std::fabs(ref[i]) : diff;
        max_rel          = std::max(max_rel, rel);
        if (diff > abs_tol + rel_tol * std::fabs(ref[i])) {
            ++violations;
        }
    }
    const bool ok = violations == 0;
    std::printf("%s [%s]: max_diff=%.6e max_rel=%.6e violations=%zu/%zu (tol rel=%.1e abs=%.1e)\n", ok ? "OK" : "FAIL",
                what, max_diff, max_rel, violations, got.size(), rel_tol, abs_tol);
    if (!ok) {
        ++g_failures;
    }
}

static void run_shape(ggml_backend_t backend, const char * label, int ncols, int nrows, int batch) {
    std::printf("== shape %s: ncols=%d nrows=%d batch=%d ==\n", label, ncols, nrows, batch);
    const int blocks_per_row = ncols / QK8_0;
    const int nblocks        = nrows * blocks_per_row;

    std::mt19937                 rng(0x6c9au ^ (ncols * 2654435761u) ^ (nrows * 40503u) ^ (unsigned) batch);
    std::vector<block_q8_0_test> weight_data(nblocks);
    fill_q8_0_random(weight_data.data(), nblocks, rng);

    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float>                    input_data((size_t) ncols * batch);
    for (float & v : input_data) {
        v = xdist(rng);
    }

    std::vector<float> ref((size_t) nrows * batch);
    compute_reference(weight_data.data(), input_data.data(), ref.data(), ncols, nrows, batch, true);

    const std::vector<float> soa =
        run_layout(backend, GGML_LAYOUT_SOA, "soa", ncols, nrows, batch, weight_data, input_data);
    const std::vector<float> coalesced =
        run_layout(backend, GGML_LAYOUT_COALESCED, "coalesced", ncols, nrows, batch, weight_data, input_data);

    // Q8_0 x Q8_1 accumulation: generous but not vacuous tolerance, matching
    // test-q8-0-layout-cache-path-mmvq.cpp's precedent for this same op
    // (rel_tol=1e-3, abs_tol=1e-2). A run against real hardware measured
    // max_diff ~3e-5 here -- inside abs_tol by ~300x -- so this is not tight
    // against actual GPU behaviour, just against the stated precedent.
    const float rel_tol = 1e-3f;
    const float abs_tol = 1e-2f;
    compare("coalesced-vs-cpu-reference", coalesced, ref, rel_tol, abs_tol);
    const char * woq = std::getenv("GGML_SYCL_ONEDNN_WOQ_Q8");
    if (batch > 1 && (!woq || std::atoi(woq) != 0)) {
        std::vector<float> f16_ref((size_t) nrows * batch);
        compute_reference(weight_data.data(), input_data.data(), f16_ref.data(), ncols, nrows, batch, false);
        compare("soa-vs-f16-cpu-reference", soa, f16_ref, rel_tol, abs_tol);
        // Control: the Q8_1 reference must fail the same tolerance, or the comparison above cannot tell which
        // activations the kernel used.
        size_t apart = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            apart += std::fabs(ref[i] - f16_ref[i]) > abs_tol + rel_tol * std::fabs(f16_ref[i]);
        }
        std::printf("%s [control]: the references are apart on %zu/%zu outputs\n", apart ? "OK" : "FAIL", apart,
                    ref.size());
        g_failures += apart == 0;
        return;
    }
    compare("soa-vs-cpu-reference", soa, ref, rel_tol, abs_tol);
    // Tighter on the RELATIVE axis only (abs_tol is unchanged at 1e-2): both
    // kernels read the SAME bytes, so their outputs should agree closely in
    // proportional terms regardless of either's absolute accuracy against
    // the reference.
    const float kernel_rel_tol = 1e-4f;
    const float kernel_abs_tol = 1e-2f;
    compare("soa-vs-coalesced", soa, coalesced, kernel_rel_tol, kernel_abs_tol);
}

int main(int, char ** argv) {
    // See tests/sycl-selector-fallback.hpp for why a plain setenv() here does
    // not work (libccl's static initializer memoizes the selector before
    // main() runs, llama.cpp-2x3m) and why the fix is a re-exec.
    sycl_test_selector_fallback(argv, "level_zero:1");

    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        std::printf("SKIP: no SYCL GPU device available\n");
        return LLAMA_TEST_EXIT_SKIP;
    }

    // Shapes from the llama.cpp-6cgq profile table plus a non-Mistral K and
    // a tiny row count.
    run_shape(backend, "k,v N=1024 K=4096 b1", 4096, 1024, 1);
    run_shape(backend, "q,o N=4096 K=4096 b1", 4096, 4096, 1);
    run_shape(backend, "gate/up N=14336 K=4096 b1", 4096, 14336, 1);
    run_shape(backend, "down N=4096 K=14336 b1", 14336, 4096, 1);
    run_shape(backend, "lm-head N=32000 K=4096 b1", 4096, 32000, 1);
    run_shape(backend, "gemma4-ish N=2048 K=2560 b1", 2560, 2048, 1);
    run_shape(backend, "N=10240 K=2560 b1", 2560, 10240, 1);
    run_shape(backend, "tiny N=37 K=4096 b1", 4096, 37, 1);
    // Batch 2 and 8 for the shape with the tightest bandwidth deficit: SOA
    // takes the oneDNN route here (see "TWO REFERENCES" above).
    run_shape(backend, "k,v N=1024 K=4096 b2", 4096, 1024, 2);
    run_shape(backend, "k,v N=1024 K=4096 b8", 4096, 1024, 8);

    ggml_backend_free(backend);

    if (g_failures) {
        std::printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: q8_0 SOA/COALESCED MMVQ numerics\n");
    return 0;
}
