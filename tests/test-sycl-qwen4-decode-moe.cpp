// The fused Qwen4 decode MoE block (ggml-sycl/qwen4-decode-moe.hpp) on a device, against the separate kernels and a
// float reference. The weights are synthetic Q8_0 in the shipped shapes; no model is loaded. The same graph runs
// through the SYCL backend ("today") and, with the router logits it computed, through qwen4_moe::launch().
//
// Exits 77 without a GPU. Uses about 2 GB of device memory.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "q8-scale-plane.hpp"
#include "qwen4-decode-moe.hpp"
#include "test-skip.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using namespace ggml_sycl::qwen4_moe;

namespace {

int n_failed = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #cond); \
            n_failed++;                                                     \
        }                                                                   \
    } while (0)

constexpr float CLAMP_MIN = 6.103515625e-5f;

// Experts 200, 3, 41, 40 share the top probability, 61 and 62 come next, and six experts tie at the boundary.
const int TIE_TOP[]      = { 200, 3, 41, 40 };
const int TIE_BOUNDARY[] = { 255, 9, 11, 13, 100, 7 };

// A stateless uniform value in [-1, 1).
float noise(const uint64_t seed, const uint64_t i) {
    uint64_t z = seed * 0x9e3779b97f4a7c15ULL + i * 0xbf58476d1ce4e5b9ULL;
    z          = (z ^ (z >> 30)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return static_cast<float>(static_cast<double>(z >> 11) / static_cast<double>(1ULL << 52) - 1.0);
}

enum matrix_id { M_GATE_SH = 0, M_UP_SH, M_DOWN_SH, M_GATE_EXPS, M_UP_EXPS, M_DOWN_EXPS };

// The F32 values of matrix `which` (of expert `expert`), [rows][cols]. Sixteen base matrices per expert tensor,
// scaled by expert, so every expert differs and generating 256 of them stays quick.
std::vector<float> matrix_values(const matrix_id which, const int expert, const int rows, const int cols) {
    std::vector<float> m(static_cast<size_t>(rows) * cols);
    const uint64_t     seed  = 100 + static_cast<uint64_t>(which) * 32 + expert % 16;
    const float        scale = (which >= M_GATE_EXPS ? 1.0f + expert / 256.0f : 1.0f) / std::sqrt(float(cols));
    for (size_t i = 0; i < m.size(); i++) {
        m[i] = noise(seed, i) * scale;
    }
    return m;
}

std::vector<uint8_t> quantize_q8_0(const std::vector<float> & f32, const int rows, const int cols) {
    std::vector<uint8_t> out(ggml_row_size(GGML_TYPE_Q8_0, cols) * rows);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, f32.data(), out.data(), 0, rows, cols, nullptr);
    return out;
}

// What the Q8_0 matrix holds: the reference multiplies these values, so only activation rounding separates it from a
// kernel.
std::vector<float> dequantize_q8_0(const std::vector<uint8_t> & q, const int rows, const int cols) {
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    const auto         to_float = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
    for (int r = 0; r < rows; r++) {
        to_float(q.data() + r * ggml_row_size(GGML_TYPE_Q8_0, cols), out.data() + static_cast<size_t>(r) * cols, cols);
    }
    return out;
}

// The SOA layout of q8-scale-plane.hpp for one matrix: all quants in block order, then the [cols/32][rows] scales.
std::vector<uint8_t> to_soa(const std::vector<uint8_t> & aos, const int rows, const int cols) {
    const int            blocks = cols / 32;
    const size_t         plane  = ggml_sycl_q8_0_soa_scale_plane_offset_bytes(rows, blocks);
    std::vector<uint8_t> out(plane + static_cast<size_t>(rows) * blocks * sizeof(uint16_t));
    const size_t         block_bytes = ggml_type_size(GGML_TYPE_Q8_0);
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < blocks; b++) {
            const uint8_t * src = aos.data() + (static_cast<size_t>(r) * blocks + b) * block_bytes;
            std::memcpy(out.data() + plane + ggml_sycl_q8_0_soa_scale_kbn_index(r, b, rows) * sizeof(uint16_t), src,
                        sizeof(uint16_t));
            std::memcpy(out.data() + (static_cast<size_t>(r) * blocks + b) * 32, src + sizeof(uint16_t), 32);
        }
    }
    return out;
}

struct matrix_shape {
    int rows;
    int cols;
};

matrix_shape shape_of(const matrix_id which) {
    return which == M_DOWN_SH || which == M_DOWN_EXPS ? matrix_shape{ N_EMBD, N_FF } : matrix_shape{ N_FF, N_EMBD };
}

// The router and input weights, F32. gate_inp[e] = alpha_e * u, so tied experts have identical rows and their logits
// are bit-equal; x is u plus noise.
struct router_weights {
    std::vector<float> u, gate_inp, gate_inp_sh;

    router_weights() : u(N_EMBD), gate_inp(static_cast<size_t>(N_EMBD) * N_EXPERTS), gate_inp_sh(N_EMBD) {
        for (int c = 0; c < N_EMBD; c++) {
            u[c]           = noise(1, c) * 0.1f;
            gate_inp_sh[c] = noise(2, c) * 0.05f;
        }
        std::vector<float> alpha(N_EXPERTS);
        std::vector<bool>  tied(N_EXPERTS, false);
        for (int e = 0; e < N_EXPERTS; e++) {
            alpha[e] = noise(3, e) * 0.5f - 0.5f;
        }
        for (int e : TIE_TOP) {
            alpha[e] = 1.0f;
            tied[e]  = true;
        }
        alpha[61] = 0.9f;
        alpha[62] = 0.85f;
        for (int e : TIE_BOUNDARY) {
            alpha[e] = 0.8f;
            tied[e]  = true;
        }
        for (int e = 0; e < N_EXPERTS; e++) {
            for (int c = 0; c < N_EMBD; c++) {
                const float own = tied[e] ? 0.0f : noise(4, static_cast<uint64_t>(e) * N_EMBD + c) * 0.01f;
                gate_inp[static_cast<size_t>(e) * N_EMBD + c] = alpha[e] * u[c] + own;
            }
        }
    }

    std::vector<float> input(const int rows, const int seed) const {
        std::vector<float> x(static_cast<size_t>(N_EMBD) * rows);
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < N_EMBD; c++) {
                x[static_cast<size_t>(r) * N_EMBD + c] = u[c] + noise(1000 + seed * 8 + r, c) * 0.05f;
            }
        }
        return x;
    }
};

struct backend_deleter {
    void operator()(ggml_backend_t b) const { ggml_backend_free(b); }
};

struct buffer_deleter {
    void operator()(ggml_backend_buffer_t b) const { ggml_backend_buffer_free(b); }
};

struct context_deleter {
    void operator()(ggml_context * c) const { ggml_free(c); }
};

// The block graph llm_graph_context::build_moe_ffn and build_ffn make for Qwen4, its weights in backend buffers.
struct today_graph {
    std::unique_ptr<ggml_context, context_deleter>                                ctx;
    std::unique_ptr<std::remove_pointer_t<ggml_backend_buffer_t>, buffer_deleter> buffer;

    ggml_cgraph * gf         = nullptr;
    ggml_tensor * x          = nullptr;
    ggml_tensor * logits     = nullptr;
    ggml_tensor * ids        = nullptr;
    ggml_tensor * out        = nullptr;
    ggml_tensor * w[W_COUNT] = {};
    block         blk;

    bool build(ggml_backend_t backend, const int rows, const float w_scale) {
        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, /*no_alloc=*/true };
        ctx.reset(ggml_init(ip));
        ggml_context * c = ctx.get();
        gf               = ggml_new_graph_custom(c, 512, false);

        x                = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, rows);
        w[W_GATE_INP]    = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, N_EXPERTS);
        w[W_GATE_INP_SH] = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, 1);
        w[W_GATE_SH]     = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, N_EMBD, N_FF);
        w[W_UP_SH]       = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, N_EMBD, N_FF);
        w[W_DOWN_SH]     = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, N_FF, N_EMBD);
        w[W_GATE_EXPS]   = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, N_EMBD, N_FF, N_EXPERTS);
        w[W_UP_EXPS]     = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, N_EMBD, N_FF, N_EXPERTS);
        w[W_DOWN_EXPS]   = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, N_FF, N_EMBD, N_EXPERTS);

        logits                = ggml_mul_mat(c, w[W_GATE_INP], x);
        ggml_tensor * probs   = ggml_soft_max(c, logits);
        ids                   = ggml_argsort_top_k(c, probs, TOP_K);
        ggml_tensor * probs3  = ggml_reshape_3d(c, probs, 1, N_EXPERTS, rows);
        ggml_tensor * weights = ggml_reshape_2d(c, ggml_get_rows(c, probs3, ids), TOP_K, rows);
        ggml_tensor * sum     = ggml_clamp(c, ggml_sum_rows(c, weights), CLAMP_MIN, INFINITY);
        weights               = ggml_reshape_3d(c, ggml_div(c, weights, sum), 1, TOP_K, rows);
        if (w_scale != 1.0f) {
            weights = ggml_scale(c, weights, w_scale);
        }
        ggml_build_forward_expand(gf, weights);
        ggml_build_forward_expand(gf, ids);

        ggml_tensor * xr      = ggml_reshape_3d(c, x, N_EMBD, 1, rows);
        ggml_tensor * up      = ggml_mul_mat_id(c, w[W_UP_EXPS], xr, ids);
        ggml_tensor * gate    = ggml_mul_mat_id(c, w[W_GATE_EXPS], xr, ids);
        ggml_tensor * down    = ggml_mul_mat_id(c, w[W_DOWN_EXPS], ggml_swiglu_split(c, gate, up), ids);
        ggml_tensor * experts = ggml_mul(c, down, weights);
        ggml_build_forward_expand(gf, experts);

        ggml_tensor * views[TOP_K];
        for (int i = 0; i < TOP_K; i++) {
            views[i] = ggml_view_2d(c, experts, N_EMBD, rows, experts->nb[2], i * experts->nb[1]);
            ggml_build_forward_expand(gf, views[i]);
        }
        out = views[0];
        for (int i = 1; i < TOP_K; i++) {
            out = ggml_add(c, out, views[i]);
            ggml_build_forward_expand(gf, out);
        }
        ggml_tensor * sh_up   = ggml_mul_mat(c, w[W_UP_SH], x);
        ggml_tensor * sh_gate = ggml_mul_mat(c, w[W_GATE_SH], x);
        ggml_tensor * sh_down = ggml_mul_mat(c, w[W_DOWN_SH], ggml_swiglu_split(c, sh_gate, sh_up));
        ggml_tensor * sg      = ggml_sigmoid(c, ggml_mul_mat(c, w[W_GATE_INP_SH], x));
        out                   = ggml_add(c, out, ggml_mul(c, sh_down, sg));
        ggml_build_forward_expand(gf, out);

        buffer.reset(ggml_backend_alloc_ctx_tensors(c, backend));
        if (!buffer) {
            return false;
        }
        // Kept so their bytes can be read after the compute.
        ggml_set_output(logits);
        ggml_set_output(ids);
        ggml_set_output(out);

        for (int i = 0; i < gf->n_nodes; i++) {
            if (gf->nodes[i] == probs) {
                return walk(gf, i, blk);
            }
        }
        return false;
    }

    void set_weights(const router_weights & router) {
        ggml_backend_tensor_set(w[W_GATE_INP], router.gate_inp.data(), 0, ggml_nbytes(w[W_GATE_INP]));
        ggml_backend_tensor_set(w[W_GATE_INP_SH], router.gate_inp_sh.data(), 0, ggml_nbytes(w[W_GATE_INP_SH]));
        const matrix_id dense[] = { M_GATE_SH, M_UP_SH, M_DOWN_SH };
        const int       roles[] = { W_GATE_SH, W_UP_SH, W_DOWN_SH };
        for (int i = 0; i < 3; i++) {
            const matrix_shape s = shape_of(dense[i]);
            const auto         q = quantize_q8_0(matrix_values(dense[i], 0, s.rows, s.cols), s.rows, s.cols);
            ggml_backend_tensor_set(w[roles[i]], q.data(), 0, q.size());
        }
        const matrix_id experts[] = { M_GATE_EXPS, M_UP_EXPS, M_DOWN_EXPS };
        const int       eroles[]  = { W_GATE_EXPS, W_UP_EXPS, W_DOWN_EXPS };
        for (int i = 0; i < 3; i++) {
            const matrix_shape s = shape_of(experts[i]);
            for (int e = 0; e < N_EXPERTS; e++) {
                const auto q = quantize_q8_0(matrix_values(experts[i], e, s.rows, s.cols), s.rows, s.cols);
                ggml_backend_tensor_set(w[eroles[i]], q.data(), static_cast<size_t>(e) * q.size(), q.size());
            }
        }
    }
};

struct today_result {
    std::vector<float>   logits;
    std::vector<int32_t> ids;  // [TOP_K] per row
    std::vector<float>   out;
};

today_result run_today(ggml_backend_t backend, today_graph & g, const std::vector<float> & x, const int rows) {
    ggml_backend_tensor_set(g.x, x.data(), 0, x.size() * sizeof(float));
    CHECK(ggml_backend_graph_compute(backend, g.gf) == GGML_STATUS_SUCCESS);
    today_result r;
    r.logits.resize(static_cast<size_t>(N_EXPERTS) * rows);
    r.out.resize(static_cast<size_t>(N_EMBD) * rows);
    r.ids.resize(static_cast<size_t>(TOP_K) * rows);
    ggml_backend_tensor_get(g.logits, r.logits.data(), 0, r.logits.size() * sizeof(float));
    ggml_backend_tensor_get(g.out, r.out.data(), 0, r.out.size() * sizeof(float));
    for (int row = 0; row < rows; row++) {
        ggml_backend_tensor_get(g.ids, r.ids.data() + row * TOP_K, row * g.ids->nb[1], TOP_K * sizeof(int32_t));
    }
    return r;
}

// The block in float, with the ids the graph picked and the Q8_0 weights dequantized.
std::vector<float> reference(const router_weights &     router,
                             const today_result &       t,
                             const std::vector<float> & x,
                             const int                  rows,
                             const float                w_scale) {
    std::vector<float> out(static_cast<size_t>(N_EMBD) * rows, 0.0f);
    const auto         load = [](const matrix_id which, const int expert) {
        const matrix_shape s = shape_of(which);
        return dequantize_q8_0(quantize_q8_0(matrix_values(which, expert, s.rows, s.cols), s.rows, s.cols), s.rows,
                                       s.cols);
    };
    const auto mul = [](const std::vector<float> & m, const float * v, const int n_rows, const int n_cols) {
        std::vector<float> r(n_rows);
        for (int i = 0; i < n_rows; i++) {
            float acc = 0.0f;
            for (int c = 0; c < n_cols; c++) {
                acc += m[static_cast<size_t>(i) * n_cols + c] * v[c];
            }
            r[i] = acc;
        }
        return r;
    };
    for (int row = 0; row < rows; row++) {
        const float *      xr     = x.data() + static_cast<size_t>(row) * N_EMBD;
        const float *      logits = t.logits.data() + static_cast<size_t>(row) * N_EXPERTS;
        const float        top    = *std::max_element(logits, logits + N_EXPERTS);
        std::vector<float> p(N_EXPERTS);
        float              sum = 0.0f;
        for (int e = 0; e < N_EXPERTS; e++) {
            p[e] = std::exp(logits[e] - top);
            sum += p[e];
        }
        float total = 0.0f;
        for (int k = 0; k < TOP_K; k++) {
            total += p[t.ids[row * TOP_K + k]] / sum;
        }
        float * o = out.data() + static_cast<size_t>(row) * N_EMBD;

        const auto add = [&](const matrix_id gate, const matrix_id up, const matrix_id down, const int expert,
                             const float weight) {
            const auto         g = mul(load(gate, expert), xr, N_FF, N_EMBD);
            const auto         u = mul(load(up, expert), xr, N_FF, N_EMBD);
            std::vector<float> v(N_FF);
            for (int i = 0; i < N_FF; i++) {
                v[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
            }
            const auto d = mul(load(down, expert), v.data(), N_EMBD, N_FF);
            for (int i = 0; i < N_EMBD; i++) {
                o[i] += weight * d[i];
            }
        };
        for (int k = 0; k < TOP_K; k++) {
            const int e = t.ids[row * TOP_K + k];
            add(M_GATE_EXPS, M_UP_EXPS, M_DOWN_EXPS, e, (p[e] / sum) / std::max(total, CLAMP_MIN) * w_scale);
        }
        float s = 0.0f;
        for (int c = 0; c < N_EMBD; c++) {
            s += router.gate_inp_sh[c] * xr[c];
        }
        add(M_GATE_SH, M_UP_SH, M_DOWN_SH, 0, 1.0f / (1.0f + std::exp(-s)));
    }
    return out;
}

double rms(const std::vector<float> & a, const std::vector<float> & b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        const double d = double(a[i]) - double(b.empty() ? 0.0f : b[i]);
        sum += d * d;
    }
    return std::sqrt(sum / a.size());
}

// The device buffers launch() reads, on the test's own queue.
struct fused_buffers {
    sycl::queue         q;
    std::vector<void *> owned;
    launch_args         args;

    explicit fused_buffers(const sycl::queue & queue) : q(queue) {}

    fused_buffers(const fused_buffers &)             = delete;
    fused_buffers & operator=(const fused_buffers &) = delete;

    ~fused_buffers() {
        for (void * p : owned) {
            sycl::free(p, q);
        }
    }

    void * device(const size_t bytes) {
        void * p = sycl::malloc_device(bytes, q);
        if (p == nullptr) {
            fprintf(stderr, "FAIL: no device memory for %zu bytes\n", bytes);
            std::exit(1);
        }
        owned.push_back(p);
        return p;
    }

    void * upload(const void * data, const size_t bytes) {
        void * p = device(bytes);
        q.memcpy(p, data, bytes).wait();
        return p;
    }

    void load(const router_weights & router) {
        args.queue       = &q;
        args.gate_inp_sh = static_cast<float *>(upload(router.gate_inp_sh.data(), N_EMBD * sizeof(float)));

        const auto dense = [&](const matrix_id which) {
            const matrix_shape s = shape_of(which);
            const auto         soa =
                to_soa(quantize_q8_0(matrix_values(which, 0, s.rows, s.cols), s.rows, s.cols), s.rows, s.cols);
            return upload(soa.data(), soa.size());
        };
        args.gate_sh = dense(M_GATE_SH);
        args.up_sh   = dense(M_UP_SH);
        args.down_sh = dense(M_DOWN_SH);

        const auto table = [&](const matrix_id which) {
            const matrix_shape        s = shape_of(which);
            std::vector<const void *> pointers(N_EXPERTS);
            char *                    base   = nullptr;
            size_t                    stride = 0;
            for (int e = 0; e < N_EXPERTS; e++) {
                const auto soa =
                    to_soa(quantize_q8_0(matrix_values(which, e, s.rows, s.cols), s.rows, s.cols), s.rows, s.cols);
                if (base == nullptr) {
                    stride = soa.size();
                    base   = static_cast<char *>(device(stride * N_EXPERTS));
                }
                q.memcpy(base + e * stride, soa.data(), soa.size()).wait();
                pointers[e] = base + e * stride;
            }
            return static_cast<const void * const *>(upload(pointers.data(), N_EXPERTS * sizeof(void *)));
        };
        args.gate_table = table(M_GATE_EXPS);
        args.up_table   = table(M_UP_EXPS);
        args.down_table = table(M_DOWN_EXPS);

        args.x       = static_cast<float *>(device(MAX_ROWS * N_EMBD * sizeof(float)));
        args.logits  = static_cast<float *>(device(MAX_ROWS * N_EXPERTS * sizeof(float)));
        args.out     = static_cast<float *>(device(MAX_ROWS * N_EMBD * sizeof(float)));
        args.scratch = device(scratch_bytes(MAX_ROWS));
    }

    void set_operands(const std::vector<float> & x, const std::vector<float> & logits) {
        q.memcpy(const_cast<float *>(args.x), x.data(), x.size() * sizeof(float)).wait();
        q.memcpy(const_cast<float *>(args.logits), logits.data(), logits.size() * sizeof(float)).wait();
        q.memset(args.out, 0, MAX_ROWS * N_EMBD * sizeof(float)).wait();
    }

    std::vector<float> read_out(const int rows) {
        std::vector<float> out(static_cast<size_t>(N_EMBD) * rows);
        q.memcpy(out.data(), args.out, out.size() * sizeof(float)).wait();
        return out;
    }

    std::vector<int32_t> read_ids(const int rows) {
        std::vector<char> scratch(scratch_bytes(rows));
        q.memcpy(scratch.data(), args.scratch, scratch.size()).wait();
        std::vector<int32_t> ids(static_cast<size_t>(TOP_K) * rows);
        for (int r = 0; r < rows; r++) {
            std::memcpy(ids.data() + r * TOP_K, scratch_ids(scratch.data(), r), TOP_K * sizeof(int32_t));
        }
        return ids;
    }
};

// Ids bit-equal to the graph's, and the fused output no further from the float reference than the separate kernels'.
void compare(const char *                 name,
             const router_weights &       router,
             const today_result &         today,
             const std::vector<float> &   x,
             const int                    rows,
             const float                  w_scale,
             const std::vector<int32_t> & fused_ids,
             const std::vector<float> &   fused_out) {
    const auto   ref       = reference(router, today, x, rows, w_scale);
    const double e_today   = rms(today.out, ref);
    const double e_fused   = rms(fused_out, ref);
    const double magnitude = rms(ref, {});
    fprintf(stderr, "QWEN4-MOE %s rows=%d rms_ref=%.6g err_today=%.6g err_fused=%.6g\n", name, rows, magnitude, e_today,
            e_fused);
    CHECK(fused_ids == today.ids);
    CHECK(magnitude > 0.0);
    CHECK(e_fused <= e_today * 1.05 + 1e-4 * magnitude);
}

void fused_matches_for_one_to_four_rows(ggml_backend_t backend, const router_weights & router, fused_buffers & f) {
    for (int rows = 1; rows <= MAX_ROWS; rows++) {
        const float w_scale = rows == MAX_ROWS ? 1.5f : 1.0f;
        today_graph g;
        CHECK(g.build(backend, rows, w_scale));
        if (!g.blk.out) {
            continue;
        }
        g.set_weights(router);
        const auto x     = router.input(rows, rows);
        const auto today = run_today(backend, g, x, rows);

        launch_args args  = f.args;
        args.rows         = rows;
        args.weight_scale = g.blk.weight_scale;
        args.clamp_min    = g.blk.clamp_min;
        f.set_operands(x, today.logits);
        launch(args).wait_and_throw();
        compare("eager", router, today, x, rows, w_scale, f.read_ids(rows), f.read_out(rows));
    }
}

// The ids are read on the device, so a graph recorded once must follow new router logits.
void a_recorded_graph_follows_new_ids(ggml_backend_t backend, const router_weights & router, fused_buffers & f) {
    namespace sx   = sycl::ext::oneapi::experimental;
    const int rows = 2;
    if (!f.q.get_device().has(sycl::aspect::ext_oneapi_limited_graph)) {
        fprintf(stderr, "QWEN4-MOE recorded: skipped, the device has no command graphs\n");
        return;
    }
    today_graph g;
    CHECK(g.build(backend, rows, 1.0f));
    if (!g.blk.out) {
        return;
    }
    g.set_weights(router);

    launch_args args = f.args;
    args.rows        = rows;
    args.clamp_min   = g.blk.clamp_min;
    sx::command_graph graph(f.q.get_context(), f.q.get_device());
    graph.begin_recording(f.q);
    launch(args);
    graph.end_recording(f.q);
    auto executable = graph.finalize();

    std::vector<int32_t> first_ids;
    for (int run = 0; run < 2; run++) {
        const auto x     = router.input(rows, 20 + run);
        auto       today = run_today(backend, g, x, rows);
        if (run == 1) {
            // Other experts: the router rows of the two halves swap, so the winners move to different experts.
            router_weights swapped = router;
            std::rotate(swapped.gate_inp.begin(), swapped.gate_inp.begin() + 17 * N_EMBD, swapped.gate_inp.end());
            ggml_backend_tensor_set(g.w[W_GATE_INP], swapped.gate_inp.data(), 0, ggml_nbytes(g.w[W_GATE_INP]));
            today = run_today(backend, g, x, rows);
        }
        f.set_operands(x, today.logits);
        f.q.ext_oneapi_graph(executable).wait_and_throw();
        const auto ids = f.read_ids(rows);
        compare(run == 0 ? "recorded-first" : "recorded-second", router, today, x, rows, 1.0f, ids, f.read_out(rows));
        if (run == 0) {
            first_ids = ids;
        } else {
            CHECK(ids != first_ids);
        }
    }
}

double median_us(std::vector<double> & v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// One informational line: the fused chain against the separate kernels, one row. Today's figure also holds the router
// MUL_MAT and the graph walk.
void report_timing(ggml_backend_t backend, const router_weights & router, fused_buffers & f) {
    today_graph g;
    if (!g.build(backend, 1, 1.0f)) {
        return;
    }
    g.set_weights(router);
    const auto x     = router.input(1, 30);
    const auto today = run_today(backend, g, x, 1);
    f.set_operands(x, today.logits);
    launch_args args = f.args;
    args.rows        = 1;
    args.clamp_min   = g.blk.clamp_min;

    std::vector<double> fused_us, today_us;
    for (int i = 0; i < 21; i++) {
        auto t0 = std::chrono::steady_clock::now();
        launch(args).wait_and_throw();
        auto t1 = std::chrono::steady_clock::now();
        fused_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(backend, g.gf);
        ggml_backend_synchronize(backend);
        t1 = std::chrono::steady_clock::now();
        today_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    fprintf(stderr, "QWEN4-MOE timing rows=1 fused_us=%.1f today_us=%.1f (median of 21)\n", median_us(fused_us),
            median_us(today_us));
}

}  // namespace

int main() {
    // "Today" below must be the separate kernels.
    setenv("GGML_SYCL_QWEN4_FUSED_DECODE", "0", 1);

    std::unique_ptr<std::remove_pointer_t<ggml_backend_t>, backend_deleter> backend;
    std::unique_ptr<sycl::queue>                                            queue;
    try {
        queue = std::make_unique<sycl::queue>(sycl::gpu_selector_v, sycl::property::queue::in_order());
        backend.reset(ggml_backend_sycl_init(0));
    } catch (const std::exception & e) {
        fprintf(stderr, "SKIP: no GPU (%s)\n", e.what());
        return LLAMA_TEST_EXIT_SKIP;
    }
    if (!backend) {
        fprintf(stderr, "SKIP: no SYCL backend device\n");
        return LLAMA_TEST_EXIT_SKIP;
    }

    const router_weights router;
    fused_buffers        f(*queue);
    f.load(router);

    fused_matches_for_one_to_four_rows(backend.get(), router, f);
    a_recorded_graph_follows_new_ids(backend.get(), router, f);
    report_timing(backend.get(), router, f);

    fprintf(stderr, "%s: %d failed\n", __FILE__, n_failed);
    return n_failed == 0 ? 0 : 1;
}
