//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//
// The row-list flash attention of fattn-qsa-rows.cpp on a device, against today's CPU: the CPU backend on the graph the
// model builds today, the masked form with a dense mask. Every cell the list does not name holds NaN in the row-list
// form, so one wrong read shows in the result. K and V are stored as the KV cache stores
// them, [dim, n_head_kv, n_kv], and read through a permuted view.
//
// A case passes when its distance from today's CPU is not above the spread of the CPU paths on the same input, or not
// above the device's masked kernel on it (the ruling of 2026-12-23 in docs/design/sycl-kv-commits-with-fill.md, section
// 6, and the masked kernel as the second bound). The spread is, for the maximum and for the RMS, the larger of the two
// distances from today's CPU: the masked CPU reference path, and the CPU row form. The row form counts as a CPU path
// because it is what runs today for an op with a row list, the path this kernel replaces. No constant is added.
//
// The last case runs the op through ggml_backend_sched, as a model graph reaches it: the scheduler puts it on the card
// with K and V in device buffers and on the CPU with K and V in host memory, and the card computes the graph twice,
// reusing its allocation, with another row list and mask the second time.
//
// --time runs the timed cases through qsa_rows::launch on a queue of its own and prints the median device time of the
// kernel (event profiling), with the same accuracy rule. Each case runs with F16 K and V, then with NVFP4 K and V whose
// result has to be, bit for bit, the one of F16 K and V that hold the decoded values.
//
// Needs a SYCL device and no model. Exits 77 without a device.

#include "../../../../tests/test-skip.h"  // LLAMA_TEST_EXIT_SKIP
#include "fattn-qsa-rows-kernel.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "nvfp4-row.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

namespace {

struct spec {
    const char * name;
    int          head_dim;
    int          n_head;
    int          n_head_kv;
    int          n_batch;
    int          n_stream;
    int          n_rows;  // row list length
    bool         q_f16;
    bool         timed;
    int          n_kv    = 0;  // cells of K and V, 0: twice the list
    int          n_pad   = 0;  // entries at the end of the list that are padding (-1)
    int          n_block = 0;  // > 0: blocks of this many cells, ascending, then the last cells of K and V; one stream
};

// Host contents of one case. K and V are [head_dim, n_kv, n_head_kv], rows [n_rows, n_stream], mask
// [n_rows, n_batch, 1, n_stream].
struct inputs {
    int                  n_kv = 0;
    std::vector<float>   q;
    std::vector<float>   k;  // NaN in the cells the list does not name
    std::vector<float>   v;
    std::vector<float>   k_clean;
    std::vector<float>   v_clean;
    std::vector<int32_t> rows;      // as given to the device: with entries outside [0, n_kv)
    std::vector<float>   mask;
    std::vector<int32_t> rows_ref;  // for the CPU: those entries replaced, and masked
    std::vector<float>   mask_ref;
};

constexpr float NEG   = -std::numeric_limits<float>::infinity();
constexpr float SCALE = 0.125f;

// What a decode step of QSA lists: whole blocks in ascending order, then the cells of the incomplete last block.
void fill_block_list(const spec & s, int n_kv, std::mt19937 & rng, std::vector<int32_t> & rows) {
    const int            live = s.n_rows - s.n_pad;
    const int            tail = live % s.n_block;
    std::vector<int32_t> blocks(n_kv / s.n_block - 1);
    std::iota(blocks.begin(), blocks.end(), 0);
    std::shuffle(blocks.begin(), blocks.end(), rng);
    blocks.resize(live / s.n_block);
    std::sort(blocks.begin(), blocks.end());

    size_t e = 0;
    for (int32_t b : blocks) {
        for (int i = 0; i < s.n_block; ++i) {
            rows[e++] = b * s.n_block + i;
        }
    }
    for (int i = 0; i < tail; ++i) {
        rows[e++] = n_kv - tail + i;
    }
    std::fill(rows.begin() + e, rows.end(), -1);
}

// The list and mask the CPU gets: it has no padding entries, so they become a listed cell that is masked out.
void make_reference(const spec & s, inputs & in) {
    in.rows_ref = in.rows;
    in.mask_ref = in.mask;
    for (int st = 0; st < s.n_stream; ++st) {
        for (int i = 0; i < s.n_rows; ++i) {
            int32_t & c = in.rows_ref[(size_t) st * s.n_rows + i];
            if (c >= 0 && c < in.n_kv) {
                continue;
            }
            // any listed cell: the CPU would read the NaN of an unlisted one
            c = in.rows_ref[(size_t) st * s.n_rows];
            for (int b = 0; b < s.n_batch; ++b) {
                in.mask_ref[((size_t) st * s.n_batch + b) * s.n_rows + i] = NEG;
            }
        }
    }
}

// Without n_block the listed cells are drawn at random over the whole K and V. The last query row of the last stream has
// no live cell when there is more than one query row.
inputs make_inputs(const spec & s) {
    std::mt19937                          rng(1234 + s.n_rows + s.head_dim);
    std::uniform_real_distribution<float> val(-1.0f, 1.0f);

    inputs in;
    in.n_kv = s.n_kv ? s.n_kv : 2 * s.n_rows;

    in.q.resize((size_t) s.head_dim * s.n_batch * s.n_head * s.n_stream);
    for (float & x : in.q) {
        x = val(rng);
    }
    const size_t n_elem = (size_t) s.head_dim * in.n_kv * s.n_head_kv;
    in.k_clean.resize(n_elem);
    in.v_clean.resize(n_elem);
    for (size_t i = 0; i < n_elem; ++i) {
        in.k_clean[i] = val(rng);
        in.v_clean[i] = val(rng);
    }
    in.k = in.k_clean;
    in.v = in.v_clean;

    in.rows.resize((size_t) s.n_rows * s.n_stream);
    std::vector<uint8_t> listed(in.n_kv, 0);
    std::vector<int32_t> cells(in.n_kv);
    std::iota(cells.begin(), cells.end(), 0);
    for (int st = 0; st < s.n_stream; ++st) {
        std::shuffle(cells.begin(), cells.end(), rng);
        std::copy(cells.begin(), cells.begin() + s.n_rows, in.rows.begin() + (size_t) st * s.n_rows);
        std::fill_n(in.rows.begin() + (size_t) (st + 1) * s.n_rows - s.n_pad, s.n_pad, -1);
    }
    if (s.n_block > 0) {
        GGML_ASSERT(s.n_stream == 1);
        fill_block_list(s, in.n_kv, rng, in.rows);
    } else if (s.n_rows >= 8) {
        // entries the kernel must not read
        in.rows[1] = -1;
        in.rows[5] = in.n_kv + 3;
    }
    for (int32_t c : in.rows) {
        if (c >= 0 && c < in.n_kv) {
            listed[c] = 1;
        }
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int h = 0; h < s.n_head_kv; ++h) {
        for (int c = 0; c < in.n_kv; ++c) {
            if (listed[c]) {
                continue;
            }
            for (int d = 0; d < s.head_dim; ++d) {
                const size_t i = ((size_t) h * in.n_kv + c) * s.head_dim + d;
                in.k[i]        = nan;
                in.v[i]        = nan;
            }
        }
    }

    in.mask.resize((size_t) s.n_rows * s.n_batch * s.n_stream);
    for (size_t i = 0; i < in.mask.size(); ++i) {
        in.mask[i] = i % 7 == 3 ? NEG : val(rng);
    }
    if (s.n_batch * s.n_stream > 1) {
        for (size_t i = in.mask.size() - s.n_rows; i < in.mask.size(); ++i) {
            in.mask[i] = NEG;
        }
    }

    make_reference(s, in);
    return in;
}

// The mask of the masked form: [n_kv, n_batch], -inf in every cell the list does not name. One stream (stream_of).
std::vector<float> dense_mask(const spec & s, const inputs & in) {
    std::vector<float> m((size_t) in.n_kv * s.n_batch, NEG);
    for (int b = 0; b < s.n_batch; ++b) {
        for (int i = 0; i < s.n_rows; ++i) {
            const float x = in.mask_ref[(size_t) b * s.n_rows + i];
            if (x != NEG) {
                m[(size_t) b * in.n_kv + in.rows_ref[i]] = x;
            }
        }
    }
    return m;
}

void set_f32(ggml_tensor * t, const std::vector<float> & x) {
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<ggml_fp16_t> h(x.size());
    ggml_fp32_to_fp16_row(x.data(), h.data(), (int64_t) x.size());
    ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
}

// [dim, n_kv, n_head_kv] to [dim, n_head_kv, n_kv], the storage of the KV cache.
std::vector<float> to_cache_layout(const std::vector<float> & x, int dim, int n_kv, int n_head_kv) {
    std::vector<float> out(x.size());
    for (int h = 0; h < n_head_kv; ++h) {
        for (int c = 0; c < n_kv; ++c) {
            std::copy_n(x.begin() + ((size_t) h * n_kv + c) * dim, dim,
                        out.begin() + ((size_t) c * n_head_kv + h) * dim);
        }
    }
    return out;
}

enum class form { CPU_ROWS, DEVICE_ROWS, DEVICE_MASKED };

// The tensors of the one-node graph of a form. kc and vc hold the data, k and v are the views the op reads.
struct op_tensors {
    ggml_tensor * q;
    ggml_tensor * kc;
    ggml_tensor * vc;
    ggml_tensor * mask;
    ggml_tensor * rows;  // null for the masked form
    ggml_tensor * out;
};

op_tensors build(ggml_context * ctx, const spec & s, const inputs & in, bool masked, ggml_type kv = GGML_TYPE_F16) {
    op_tensors t;
    t.q = ggml_new_tensor_4d(ctx, s.q_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, s.head_dim, s.n_batch, s.n_head, s.n_stream);
    t.kc   = ggml_new_tensor_3d(ctx, kv, s.head_dim, s.n_head_kv, in.n_kv);
    t.vc   = ggml_new_tensor_3d(ctx, kv, s.head_dim, s.n_head_kv, in.n_kv);
    t.mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, masked ? in.n_kv : s.n_rows, s.n_batch, 1, s.n_stream);
    t.rows = masked ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_rows, s.n_stream);

    ggml_set_input(t.q);
    ggml_set_input(t.kc);
    ggml_set_input(t.vc);
    ggml_set_input(t.mask);
    ggml_set_name(t.mask, "attn_mask");

    ggml_tensor * k = ggml_permute(ctx, t.kc, 0, 2, 1, 3);
    ggml_tensor * v = ggml_permute(ctx, t.vc, 0, 2, 1, 3);
    if (masked) {
        t.out = ggml_flash_attn_ext(ctx, t.q, k, v, t.mask, SCALE, 0.0f, 0.0f);
    } else {
        ggml_set_input(t.rows);
        ggml_set_name(t.rows, "kv_rows");
        t.out = ggml_flash_attn_ext_rows(ctx, t.q, k, v, t.mask, t.rows, SCALE, 0.0f, 0.0f);
    }
    ggml_set_output(t.out);
    return t;
}

// Builds the one-node graph of the form, runs it `repeat` times and returns the result and the fastest run.
std::vector<float> run(ggml_backend_t backend, const spec & s, const inputs & in, form f, int repeat, double * ms) {
    ggml_init_params ip  = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    GGML_ASSERT(ctx);

    const bool       masked = f == form::DEVICE_MASKED;
    const bool       cpu    = f == form::CPU_ROWS;
    const op_tensors t      = build(ctx, s, in, masked);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, t.out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);

    set_f32(t.q, in.q);
    set_f32(t.kc, to_cache_layout(masked ? in.k_clean : in.k, s.head_dim, in.n_kv, s.n_head_kv));
    set_f32(t.vc, to_cache_layout(masked ? in.v_clean : in.v, s.head_dim, in.n_kv, s.n_head_kv));
    set_f32(t.mask, masked ? dense_mask(s, in) : cpu ? in.mask_ref : in.mask);
    if (t.rows) {
        const std::vector<int32_t> & r = cpu ? in.rows_ref : in.rows;
        ggml_backend_tensor_set(t.rows, r.data(), 0, ggml_nbytes(t.rows));
    }

    double best = 0.0;
    // one extra run first: it compiles the kernels
    for (int i = 0; i <= repeat; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        const std::chrono::duration<double, std::milli> dt = std::chrono::steady_clock::now() - t0;
        if (i == 1 || (i > 1 && dt.count() < best)) {
            best = dt.count();
        }
    }
    if (ms) {
        *ms = best;
    }

    std::vector<float> result(ggml_nelements(t.out));
    ggml_backend_tensor_get(t.out, result.data(), 0, ggml_nbytes(t.out));

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
}

struct error {
    double max = 0.0;
    double rms = 0.0;
};

// NaN counts as an infinite error
error compare(const std::vector<float> & got, const std::vector<float> & ref) {
    GGML_ASSERT(got.size() == ref.size() && !got.empty());
    error  e;
    double sum = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double d = std::fabs((double) got[i] - (double) ref[i]);
        if (std::isnan(d)) {
            d = std::numeric_limits<double>::infinity();
        }
        e.max = d > e.max ? d : e.max;
        sum += d * d;
    }
    e.rms = std::sqrt(sum / got.size());
    return e;
}

// One stream of a case as a case of its own. K and V have no stream axis, so every stream reads all of them.
inputs stream_of(const spec & s, const inputs & in, int st) {
    const auto part = [&](const auto & x) {
        const size_t len = x.size() / s.n_stream;
        return std::decay_t<decltype(x)>(x.begin() + st * len, x.begin() + (st + 1) * len);
    };
    inputs one   = in;
    one.q        = part(in.q);
    one.rows     = part(in.rows);
    one.mask     = part(in.mask);
    one.rows_ref = part(in.rows_ref);
    one.mask_ref = part(in.mask_ref);
    return one;
}

// The graph the model builds today for the case: the masked form over every cell. ggml_flash_attn_ext takes one stream
// of K and V per stream of Q, so the streams run one at a time and their outputs are joined.
std::vector<float> run_masked(ggml_backend_t backend, const spec & s, const inputs & in, int repeat, double * ms) {
    spec one     = s;
    one.n_stream = 1;
    std::vector<float> out;
    for (int st = 0; st < s.n_stream; ++st) {
        const std::vector<float> part = run(backend, one, stream_of(s, in, st), form::DEVICE_MASKED, repeat, ms);
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

// What a case is judged against: today's CPU result, the spread of the CPU paths on the same input and the masked
// kernel's error. cpu_ref and cpu_rows, the two paths the spread is made of, are printed too.
struct bounds {
    std::vector<float> ref;
    error              cpu_ref;
    error              cpu_rows;
    error              spread;
    error              masked;
};

bool within(const error & e, const error & bound) {
    return e.max <= bound.max && e.rms <= bound.rms;
}

bool passes(const error & e, const bounds & b) {
    return within(e, b.spread) || within(e, b.masked);
}

bounds make_bounds(ggml_backend_t cpu,
                   ggml_backend_t cpu_ref,
                   ggml_backend_t sycl,
                   const spec &   s,
                   const inputs & in,
                   int            repeat,
                   double *       masked_ms) {
    bounds b;
    b.ref      = run_masked(cpu, s, in, 1, nullptr);
    b.cpu_ref  = compare(run_masked(cpu_ref, s, in, 1, nullptr), b.ref);
    b.cpu_rows = compare(run(cpu, s, in, form::CPU_ROWS, 1, nullptr), b.ref);
    b.spread   = { std::max(b.cpu_ref.max, b.cpu_rows.max), std::max(b.cpu_ref.rms, b.cpu_rows.rms) };
    b.masked   = compare(run_masked(sycl, s, in, repeat, masked_ms), b.ref);
    return b;
}

void print_bounds(const bounds & b) {
    printf(" | spread max %.3g rms %.3g (cpu ref %.3g %.3g, cpu rows %.3g %.3g) | masked max %.3g rms %.3g",
           b.spread.max, b.spread.rms, b.cpu_ref.max, b.cpu_ref.rms, b.cpu_rows.max, b.cpu_rows.rms, b.masked.max,
           b.masked.rms);
}

// The next step on the same K and V: a list of cells the first one does not name, in another order, and another mask.
// One stream, K and V without NaN: the first list's cells are read by the first compute.
inputs next_step(const spec & s, const inputs & first) {
    GGML_ASSERT(s.n_stream == 1 && s.n_block == 0);
    std::mt19937                          rng(99);
    std::uniform_real_distribution<float> val(-1.0f, 1.0f);

    std::vector<uint8_t> used(first.n_kv, 0);
    for (int32_t c : first.rows) {
        if (c >= 0 && c < first.n_kv) {
            used[c] = 1;
        }
    }
    std::vector<int32_t> cells;
    for (int c = 0; c < first.n_kv; ++c) {
        if (!used[c]) {
            cells.push_back(c);
        }
    }
    GGML_ASSERT((int) cells.size() >= s.n_rows);
    std::shuffle(cells.begin(), cells.end(), rng);

    inputs in = first;
    std::copy_n(cells.begin(), s.n_rows, in.rows.begin());
    for (float & x : in.mask) {
        x = x == NEG ? NEG : val(rng);
    }
    make_reference(s, in);
    return in;
}

// The op in a scheduler over {device, cpu}, K and V in a buffer of kv_backend. The query comes from an op on the card, as
// in a decode graph: with no neighbour there the scheduler counts inputs, and the mask, the list and a host query outvote
// K and V. Returns true when the scheduler places the op on want and, for the device, both computes are within the bounds.
bool run_sched(ggml_backend_t cpu,
               ggml_backend_t cpu_ref,
               ggml_backend_t sycl,
               const spec &   s,
               ggml_backend_t kv_backend) {
    const bool         on_card = kv_backend == sycl;
    ggml_backend_t     want    = on_card ? sycl : cpu;
    const char * const label   = on_card ? "sched" : "sched host K/V";

    inputs first = make_inputs(s);
    first.k      = first.k_clean;
    first.v      = first.v_clean;

    ggml_init_params kv_ip  = { 2 * ggml_tensor_overhead(), nullptr, true };
    ggml_context *   kv_ctx = ggml_init(kv_ip);
    ggml_init_params ip     = { 9 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx    = ggml_init(ip);
    GGML_ASSERT(kv_ctx && ctx);

    ggml_tensor *         kc        = ggml_new_tensor_3d(kv_ctx, GGML_TYPE_F16, s.head_dim, s.n_head_kv, first.n_kv);
    ggml_tensor *         vc        = ggml_new_tensor_3d(kv_ctx, GGML_TYPE_F16, s.head_dim, s.n_head_kv, first.n_kv);
    ggml_backend_buffer_t kv_buffer = ggml_backend_alloc_ctx_tensors(kv_ctx, kv_backend);
    GGML_ASSERT(kv_buffer);
    set_f32(kc, to_cache_layout(first.k, s.head_dim, first.n_kv, s.n_head_kv));
    set_f32(vc, to_cache_layout(first.v, s.head_dim, first.n_kv, s.n_head_kv));

    ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.head_dim, s.n_batch, s.n_head, s.n_stream);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.n_rows, s.n_batch, 1, s.n_stream);
    ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_rows, s.n_stream);
    ggml_set_input(q);
    ggml_set_input(mask);
    ggml_set_input(rows);
    ggml_set_name(mask, "attn_mask");
    ggml_set_name(rows, "kv_rows");
    ggml_tensor * k   = ggml_permute(ctx, kc, 0, 2, 1, 3);
    ggml_tensor * v   = ggml_permute(ctx, vc, 0, 2, 1, 3);
    ggml_tensor * qc  = ggml_scale(ctx, q, 1.0f);
    ggml_tensor * out = ggml_flash_attn_ext_rows(ctx, qc, k, v, mask, rows, SCALE, 0.0f, 0.0f);
    ggml_set_output(out);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    ggml_backend_t       backends[2] = { sycl, cpu };
    ggml_backend_sched_t sched       = ggml_backend_sched_new(backends, nullptr, 2, 64, false, false);
    GGML_ASSERT(sched);
    // supports_op is the plan: with K and V on the card it accepts exactly what make_plan() does. Asked before the
    // scheduler runs, which replaces the sources of an op it moves by copies.
    const bool supported = ggml_backend_dev_supports_op(ggml_backend_get_device(sycl), out);
    ggml_backend_sched_set_tensor_backend(sched, qc, sycl);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));

    const bool placed  = ggml_backend_sched_get_tensor_backend(sched, out) == want;
    const bool plan_ok = ggml_sycl::qsa_rows::make_plan(out).accepted;
    bool       ok      = placed && plan_ok && supported == on_card;
    printf("%-18s supports_op %d plan %d placed %s | %s\n", label, supported, plan_ok,
           ggml_backend_name(ggml_backend_sched_get_tensor_backend(sched, out)), ok ? "ok" : "FAIL");

    if (on_card && ok) {
        const inputs steps[2] = { first, next_step(s, first) };
        for (int i = 0; i < 2; ++i) {
            const inputs & in = steps[i];
            const bounds   b  = make_bounds(cpu, cpu_ref, sycl, s, in, 1, nullptr);
            set_f32(q, in.q);
            set_f32(mask, in.mask);
            ggml_backend_tensor_set(rows, in.rows.data(), 0, ggml_nbytes(rows));
            GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_sched_synchronize(sched);
            std::vector<float> got(ggml_nelements(out));
            ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

            const error e    = compare(got, b.ref);
            const bool  step = passes(e, b);
            printf("%-18s step %d max %.3g rms %.3g", label, i, e.max, e.rms);
            print_bounds(b);
            printf(" | %s\n", step ? "ok" : "FAIL");
            ok = ok && step;
        }
    }
    fflush(stdout);

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(kv_buffer);
    ggml_free(kv_ctx);
    return ok;
}

// Device memory of the test's own queue, freed with it.
template <typename T> struct device_array {
    sycl::queue & queue;
    T *           ptr;
    size_t        n;

    device_array(sycl::queue & queue, size_t n) : queue(queue), ptr(sycl::malloc_device<T>(n ? n : 1, queue)), n(n) {
        GGML_ASSERT(ptr);
    }

    device_array(sycl::queue & queue, const std::vector<T> & x) : device_array(queue, x.size()) {
        queue.memcpy(ptr, x.data(), x.size() * sizeof(T)).wait_and_throw();
    }

    ~device_array() { sycl::free(ptr, queue); }

    device_array(const device_array &)             = delete;
    device_array & operator=(const device_array &) = delete;
};

std::vector<sycl::half> to_half(const std::vector<float> & x) {
    std::vector<sycl::half> h(x.size());
    ggml_fp32_to_fp16_row(x.data(), (ggml_fp16_t *) h.data(), (int64_t) x.size());
    return h;
}

// An idle card runs its first launches at a low clock, so the warm-up is a time and not a count of launches.
constexpr auto TIME_WARMUP = std::chrono::milliseconds(200);
constexpr int  TIME_RUNS   = 50;

// The device operands the kernel reads in every form of K and V.
struct common_operands {
    device_array<sycl::half> q16;
    device_array<float>      q32;
    device_array<sycl::half> mask;
    device_array<int32_t>    rows;

    common_operands(sycl::queue & queue, const spec & s, const inputs & in) :
        q16(queue, s.q_f16 ? to_half(in.q) : std::vector<sycl::half>()),
        q32(queue, s.q_f16 ? std::vector<float>() : in.q),
        mask(queue, to_half(in.mask)),
        rows(queue, in.rows) {}
};

// Launches the kernel on K and V of the given type and returns its result. With us, runs it TIME_RUNS times after a
// warm-up and leaves the sorted device times there.
std::vector<float> launch_case(sycl::queue &           queue,
                               const spec &            s,
                               const inputs &          in,
                               const common_operands & ops,
                               ggml_type               kv,
                               const void *            k,
                               const void *            v,
                               std::vector<double> *   us) {
    namespace qsa = ggml_sycl::qsa_rows;

    ggml_init_params ip  = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    GGML_ASSERT(ctx);
    const op_tensors t    = build(ctx, s, in, false, kv);
    const qsa::plan  plan = qsa::make_plan(t.out);
    GGML_ASSERT(plan.accepted && plan.kv_nvfp4 == (kv == GGML_TYPE_NVFP4));

    // byte strides as the dispatcher reads them from the tensors
    const ggml_tensor * q      = t.out->src[0];
    const ggml_tensor * kview  = t.out->src[1];
    const ggml_tensor * vview  = t.out->src[2];
    const ggml_tensor * mview  = t.out->src[3];
    const ggml_tensor * kvrows = t.out->src[5];

    device_array<float> dst(queue, (size_t) ggml_nelements(t.out));

    qsa::args a;
    a.q     = s.q_f16 ? (const char *) ops.q16.ptr : (const char *) ops.q32.ptr;
    a.qnb1  = q->nb[1];
    a.qnb2  = q->nb[2];
    a.qnb3  = q->nb[3];
    a.q_f16 = s.q_f16;
    a.k     = (const char *) k;
    a.knb1  = kview->nb[1];
    a.knb2  = kview->nb[2];
    a.v     = (const char *) v;
    a.vnb1  = vview->nb[1];
    a.vnb2  = vview->nb[2];
    a.mask  = (const char *) ops.mask.ptr;
    a.mnb1  = mview->nb[1];
    a.mnb2  = mview->nb[2];
    a.mnb3  = mview->nb[3];
    a.mne2  = mview->ne[2];
    a.mne3  = mview->ne[3];
    a.rows  = (const char *) ops.rows.ptr;
    a.rnb1  = kvrows->nb[1];
    a.n_kv  = in.n_kv;
    a.scale = SCALE;
    a.dst   = dst.ptr;

    queue.fill(dst.ptr, std::numeric_limits<float>::quiet_NaN(), dst.n).wait_and_throw();
    if (us) {
        const auto warm = std::chrono::steady_clock::now() + TIME_WARMUP;
        while (std::chrono::steady_clock::now() < warm) {
            qsa::launch(queue, plan, a).wait_and_throw();
        }
        for (int l = 0; l < TIME_RUNS; ++l) {
            sycl::event done = qsa::launch(queue, plan, a);
            done.wait_and_throw();
            const uint64_t t0 = done.get_profiling_info<sycl::info::event_profiling::command_start>();
            const uint64_t t1 = done.get_profiling_info<sycl::info::event_profiling::command_end>();
            us->push_back((t1 - t0) / 1000.0);
        }
        std::sort(us->begin(), us->end());
    } else {
        qsa::launch(queue, plan, a).wait_and_throw();
    }

    std::vector<float> got(dst.n);
    queue.memcpy(got.data(), dst.ptr, got.size() * sizeof(float)).wait_and_throw();
    ggml_free(ctx);
    return got;
}

// x as NVFP4 blocks, and in x what they decode to.
std::vector<uint8_t> to_nvfp4(std::vector<float> & x) {
    namespace nvfp4 = ggml_sycl::nvfp4;
    std::vector<uint8_t> blocks(x.size() / nvfp4::BLOCK_VALUES * nvfp4::BLOCK_BYTES);
    for (size_t b = 0; b * nvfp4::BLOCK_VALUES < x.size(); ++b) {
        uint8_t * block = blocks.data() + b * nvfp4::BLOCK_BYTES;
        nvfp4::encode_block(x.data() + b * nvfp4::BLOCK_VALUES, block);
        nvfp4::decode_block(block, x.data() + b * nvfp4::BLOCK_VALUES);
    }
    return blocks;
}

void print_time(const spec & s, const inputs & in, const char * kv, const std::vector<double> & us) {
    // the time goes first: a reader of a cut line still has it
    printf("TIME device %-18s n_kv=%d kv=%s | us median %.1f min %.1f", s.name, in.n_kv, kv,
           0.5 * (us[(us.size() - 1) / 2] + us[us.size() / 2]), us[0]);
}

// The kernel on one case, launched directly, with its median device time: F16 K and V under the accuracy rule, then
// NVFP4 K and V against F16 ones that hold the decoded values, in bits. Returns true when both pass.
bool time_kernel(sycl::queue & queue, const spec & s, const inputs & in, const bounds & b) {
    const common_operands ops(queue, s, in);
    std::vector<float>    k = to_cache_layout(in.k, s.head_dim, in.n_kv, s.n_head_kv);
    std::vector<float>    v = to_cache_layout(in.v, s.head_dim, in.n_kv, s.n_head_kv);

    bool ok_f16;
    {
        device_array<sycl::half> dk(queue, to_half(k));
        device_array<sycl::half> dv(queue, to_half(v));
        std::vector<double>      us;
        const error              e = compare(launch_case(queue, s, in, ops, GGML_TYPE_F16, dk.ptr, dv.ptr, &us), b.ref);
        ok_f16                     = passes(e, b);
        print_time(s, in, "f16  ", us);
        printf(" | %s | max %.3g rms %.3g", ok_f16 ? "ok" : "FAIL", e.max, e.rms);
        print_bounds(b);
        printf("%s\n", ok_f16 ? " ok" : " FAIL");
    }

    size_t n_diff = 0;
    {
        device_array<uint8_t>    qk(queue, to_nvfp4(k));  // k and v hold the decoded values from here on
        device_array<uint8_t>    qv(queue, to_nvfp4(v));
        device_array<sycl::half> dk(queue, to_half(k));
        device_array<sycl::half> dv(queue, to_half(v));
        std::vector<double>      us;
        const std::vector<float> want = launch_case(queue, s, in, ops, GGML_TYPE_F16, dk.ptr, dv.ptr, nullptr);
        const std::vector<float> got  = launch_case(queue, s, in, ops, GGML_TYPE_NVFP4, qk.ptr, qv.ptr, &us);
        for (size_t i = 0; i < want.size(); ++i) {
            n_diff += std::memcmp(&want[i], &got[i], sizeof(float)) != 0;
        }
        print_time(s, in, "nvfp4", us);
        printf(" | %s | %zu of %zu values differ from f16\n", n_diff == 0 ? "ok" : "FAIL", n_diff, want.size());
    }
    fflush(stdout);
    return ok_f16 && n_diff == 0;
}

}  // namespace

int main(int argc, char ** argv) {
    bool time = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--time") != 0) {
            fprintf(stderr, "usage: %s [--time]\n", argv[0]);
            return 1;
        }
        time = true;
    }
    if (ggml_backend_sycl_get_device_count() == 0) {
        printf("SKIP: no SYCL device\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    ggml_backend_t sycl    = ggml_backend_sycl_init(0);
    ggml_backend_t cpu     = ggml_backend_cpu_init();
    ggml_backend_t cpu_ref = ggml_backend_cpu_init();
    GGML_ASSERT(sycl && cpu && cpu_ref);
    ggml_backend_cpu_set_n_threads(cpu, 8);
    ggml_backend_cpu_set_n_threads(cpu_ref, 8);
    ggml_backend_cpu_set_use_ref(cpu_ref, true);

    const spec specs[] = {
        // name                dim head  kv batch stream  rows  q_f16  timed
        { "one split", 256, 16, 2, 1, 1, 400, false, false },
        { "4 rows", 256, 16, 2, 4, 1, 1000, false, false },
        { "4 streams", 256, 16, 2, 1, 4, 1000, false, false },
        { "2 rows 2 streams", 128, 8, 2, 2, 2, 777, false, false },
        { "dim 64, f16 query", 64, 32, 2, 1, 1, 1500, true, false },
        { "rows 1792", 256, 16, 2, 1, 1, 1792, false, true },
        { "rows 8192", 256, 16, 2, 1, 1, 8192, false, true },
        // a decode step of Qwen4: 512 blocks of 4 cells and a tail of 3, padded to 256
        { "qsa in 8192", 256, 16, 2, 1, 1, 2304, false, true, 8192, 253, 4 },
        { "qsa in 32768", 256, 16, 2, 1, 1, 2304, false, true, 32768, 253, 4 },
        { "qsa in 131072", 256, 16, 2, 1, 1, 2304, false, true, 131072, 253, 4 },
        // the same counts in random cells
        { "random in 32768", 256, 16, 2, 1, 1, 2304, false, true, 32768, 253 },
    };

    int failed = 0;
    if (time) {
        sycl::queue queue{
            sycl::gpu_selector_v,
            sycl::property_list{ sycl::property::queue::in_order(), sycl::property::queue::enable_profiling() }
        };
        printf("device %s\n", queue.get_device().get_info<sycl::info::device::name>().c_str());
        for (const spec & s : specs) {
            if (!s.timed) {
                continue;
            }
            const inputs in = make_inputs(s);
            const bounds b  = make_bounds(cpu, cpu_ref, sycl, s, in, 1, nullptr);
            failed += time_kernel(queue, s, in, b) ? 0 : 1;
        }
    } else {
        for (const spec & s : specs) {
            const inputs in = make_inputs(s);

            double       ms_rows   = 0.0;
            double       ms_masked = 0.0;
            const bounds b         = make_bounds(cpu, cpu_ref, sycl, s, in, s.timed ? 50 : 1, &ms_masked);
            const error  e_rows    = compare(run(sycl, s, in, form::DEVICE_ROWS, s.timed ? 50 : 1, &ms_rows), b.ref);
            const bool   ok        = passes(e_rows, b);

            printf("%-18s rows max %.3g rms %.3g", s.name, e_rows.max, e_rows.rms);
            print_bounds(b);
            printf(" | %s\n", ok ? "ok" : "FAIL");
            if (s.timed) {
                printf("TIME n_cells=%d n_kv=%d rows_ms=%.3f masked_ms=%.3f\n", s.n_rows, in.n_kv, ms_rows, ms_masked);
            }
            fflush(stdout);
            failed += ok ? 0 : 1;
        }
        const spec sched_spec = { "sched", 256, 16, 2, 1, 1, 1000, false, false };
        failed += run_sched(cpu, cpu_ref, sycl, sched_spec, sycl) ? 0 : 1;
        failed += run_sched(cpu, cpu_ref, sycl, sched_spec, cpu) ? 0 : 1;
    }

    ggml_backend_free(cpu_ref);
    ggml_backend_free(cpu);
    ggml_backend_free(sycl);
    printf("%s\n", failed ? "FAILED" : "all checks passed");
    return failed ? 1 : 0;
}
