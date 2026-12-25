//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//
// The row-list flash attention of fattn-qsa-rows.cpp on a device, against the CPU backend on the same graph. Every cell
// the list does not name holds NaN, so one wrong read shows in the result. Where there is one stream, the same op is
// also run as the masked kernel over all cells (on clean K and V), and the row list must be no less exact than that.
// Needs a SYCL device and no model. Exits 77 without a device.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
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
    int          n_kv  = 0;  // cells of K and V, 0: twice the list
    int          n_pad = 0;  // entries at the end of the list that are padding (-1)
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

// The listed cells are drawn at random over the whole K and V. The last query row of the last stream has no live cell when there
// is more than one query row.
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
    // entries the kernel must not read
    if (s.n_rows >= 8) {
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
    return in;
}

// The mask of the masked kernel: [n_kv, n_batch], -inf in every cell the list does not name. One stream only.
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

enum class form { CPU_ROWS, DEVICE_ROWS, DEVICE_MASKED };

// Builds the one-node graph of the form, runs it `repeat` times and returns the result and the fastest run.
std::vector<float> run(ggml_backend_t backend, const spec & s, const inputs & in, form f, int repeat, double * ms) {
    ggml_init_params ip  = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    GGML_ASSERT(ctx);

    const bool masked = f == form::DEVICE_MASKED;
    const bool cpu    = f == form::CPU_ROWS;

    ggml_tensor * q =
        ggml_new_tensor_4d(ctx, s.q_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, s.head_dim, s.n_batch, s.n_head, s.n_stream);
    ggml_tensor * k    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, s.head_dim, in.n_kv, s.n_head_kv);
    ggml_tensor * v    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, s.head_dim, in.n_kv, s.n_head_kv);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, masked ? in.n_kv : s.n_rows, s.n_batch, 1, s.n_stream);
    ggml_tensor * rows = masked ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_rows, s.n_stream);

    ggml_set_input(q);
    ggml_set_input(mask);
    ggml_set_name(mask, "attn_mask");

    ggml_tensor * out;
    if (masked) {
        out = ggml_flash_attn_ext(ctx, q, k, v, mask, SCALE, 0.0f, 0.0f);
    } else {
        ggml_set_input(rows);
        ggml_set_name(rows, "kv_rows");
        out = ggml_flash_attn_ext_rows(ctx, q, k, v, mask, rows, SCALE, 0.0f, 0.0f);
    }
    ggml_set_output(out);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);

    set_f32(q, in.q);
    set_f32(k, masked ? in.k_clean : in.k);
    set_f32(v, masked ? in.v_clean : in.v);
    set_f32(mask, masked ? dense_mask(s, in) : cpu ? in.mask_ref : in.mask);
    if (rows) {
        const std::vector<int32_t> & r = cpu ? in.rows_ref : in.rows;
        ggml_backend_tensor_set(rows, r.data(), 0, ggml_nbytes(rows));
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

    std::vector<float> result(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));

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

}  // namespace

int main() {
    if (ggml_backend_sycl_get_device_count() == 0) {
        printf("SKIP: no SYCL device\n");
        return 77;
    }
    ggml_backend_t sycl = ggml_backend_sycl_init(0);
    ggml_backend_t cpu  = ggml_backend_cpu_init();
    GGML_ASSERT(sycl && cpu);
    ggml_backend_cpu_set_n_threads(cpu, 8);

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
        { "qsa in 8192", 256, 16, 2, 1, 1, 2304, false, true, 8192, 253 },
        { "qsa in 32768", 256, 16, 2, 1, 1, 2304, false, true, 32768, 253 },
        { "qsa in 131072", 256, 16, 2, 1, 1, 2304, false, true, 131072, 253 },
    };

    // the bound where no masked run exists to compare with
    constexpr double MAX_ERROR = 1e-2;

    int failed = 0;
    for (const spec & s : specs) {
        const inputs in = make_inputs(s);

        double                   ms_rows = 0.0;
        const std::vector<float> ref     = run(cpu, s, in, form::CPU_ROWS, 1, nullptr);
        const std::vector<float> got     = run(sycl, s, in, form::DEVICE_ROWS, s.timed ? 50 : 1, &ms_rows);
        const error              e_rows  = compare(got, ref);
        bool                     ok      = e_rows.max < MAX_ERROR;

        printf("%-18s rows max %.3g rms %.3g", s.name, e_rows.max, e_rows.rms);
        double ms_masked = 0.0;
        if (s.n_stream == 1) {
            const std::vector<float> full     = run(sycl, s, in, form::DEVICE_MASKED, s.timed ? 50 : 1, &ms_masked);
            const error              e_masked = compare(full, ref);
            printf(" | masked max %.3g rms %.3g", e_masked.max, e_masked.rms);
            ok = ok && e_rows.max <= e_masked.max && e_rows.rms <= e_masked.rms;
        }
        printf(" | %s\n", ok ? "ok" : "FAIL");
        if (s.timed) {
            printf("TIME n_cells=%d n_kv=%d rows_ms=%.3f masked_ms=%.3f\n", s.n_rows, in.n_kv, ms_rows, ms_masked);
        }
        fflush(stdout);
        failed += ok ? 0 : 1;
    }

    ggml_backend_free(cpu);
    ggml_backend_free(sycl);
    printf("%s\n", failed ? "FAILED" : "all checks passed");
    return failed ? 1 : 0;
}
