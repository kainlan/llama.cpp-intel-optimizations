//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//
// An NVFP4 KV cache on a card (llama.cpp-o6kh).
//
// Writes: SET_ROWS from F32 into NVFP4 rows leaves the bytes the CPU backend leaves, for ordinary rows and for zero,
// subnormal, huge, infinite and NaN inputs. The KV moves between host and card, so the two must agree.
//
// Attention: the row-list flash attention of fattn-qsa-rows.cpp on NVFP4 K and V gives the result it gives on F16 K and V
// that hold the decoded values (an NVFP4 value is exact in F16), and the CPU's result on the same NVFP4 tensors. The card
// takes this op, not one with K and V of different types, and not the masked form on NVFP4.
//
// Needs a SYCL device and no model. Exits 77 without a device.

#include "../../../../tests/test-skip.h"  // LLAMA_TEST_EXIT_SKIP
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "nvfp4-row.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

namespace nvfp4 = ggml_sycl::nvfp4;

struct graph_ctx {
    ggml_context * ctx;

    graph_ctx() {
        ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx                 = ggml_init(ip);
        GGML_ASSERT(ctx);
    }

    ~graph_ctx() { ggml_free(ctx); }
};

void compute(ggml_backend_t backend, ggml_cgraph * graph) {
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
}

// ---- SET_ROWS F32 -> NVFP4 ----

constexpr int WRITE_NE0  = 3 * nvfp4::BLOCK_VALUES;
constexpr int WRITE_ROWS = 64;  // of the destination
constexpr int WRITE_UPD  = 40;

std::vector<float> write_rows() {
    std::mt19937                          rng(5);
    std::uniform_real_distribution<float> val(-1.0f, 1.0f);
    std::uniform_int_distribution<int>    mag(-24, 12);

    std::vector<float> x((size_t) WRITE_NE0 * WRITE_UPD);
    for (float & v : x) {
        v = std::ldexp(val(rng), mag(rng));
    }
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int i = 0; i < WRITE_NE0; ++i) {
        x[(size_t) 0 * WRITE_NE0 + i] = 0.0f;
        x[(size_t) 1 * WRITE_NE0 + i] = (i % 2 ? -1.0f : 1.0f) * 1e-40f;            // subnormal
        x[(size_t) 2 * WRITE_NE0 + i] = i % 17 == 3 ? (i % 2 ? -inf : inf) : 0.5f;  // some infinities
        x[(size_t) 3 * WRITE_NE0 + i] = i % 13 == 5 ? nan : val(rng);               // some NaNs
        x[(size_t) 4 * WRITE_NE0 + i] = val(rng) * 1e30f;
        x[(size_t) 5 * WRITE_NE0 + i] = val(rng) * 1e-20f;
        x[(size_t) 6 * WRITE_NE0 + i] = nan;
    }
    return x;
}

std::vector<uint8_t> set_rows_bytes(ggml_backend_t               backend,
                                    const std::vector<float> &   x,
                                    const std::vector<int32_t> & idx) {
    graph_ctx g;

    ggml_tensor * dst  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_NVFP4, WRITE_NE0, WRITE_ROWS);
    ggml_tensor * src  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, WRITE_NE0, WRITE_UPD);
    ggml_tensor * rows = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, WRITE_UPD);
    ggml_set_input(dst);
    ggml_set_input(src);
    ggml_set_input(rows);

    ggml_cgraph * graph = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(graph, ggml_set_rows(g.ctx, dst, src, rows));
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    GGML_ASSERT(buffer);

    // the rows the op does not write keep this pattern
    std::vector<uint8_t> bytes(ggml_nbytes(dst), 0xA5);
    ggml_backend_tensor_set(dst, bytes.data(), 0, bytes.size());
    ggml_backend_tensor_set(src, x.data(), 0, ggml_nbytes(src));
    ggml_backend_tensor_set(rows, idx.data(), 0, ggml_nbytes(rows));
    compute(backend, graph);
    ggml_backend_tensor_get(dst, bytes.data(), 0, bytes.size());

    ggml_backend_buffer_free(buffer);
    return bytes;
}

bool run_writes(ggml_backend_t sycl, ggml_backend_t cpu) {
    const std::vector<float> x = write_rows();
    std::vector<int32_t>     idx(WRITE_ROWS);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(6);
    std::shuffle(idx.begin(), idx.end(), rng);
    idx.resize(WRITE_UPD);

    const std::vector<uint8_t> host = set_rows_bytes(cpu, x, idx);
    const std::vector<uint8_t> card = set_rows_bytes(sycl, x, idx);
    GGML_ASSERT(host.size() == card.size());

    size_t n_diff = 0;
    size_t first  = host.size();
    for (size_t i = 0; i < host.size(); ++i) {
        if (host[i] != card[i]) {
            first = std::min(first, i);
            ++n_diff;
        }
    }
    const size_t row_bytes = host.size() / WRITE_ROWS;
    printf("set_rows: %zu of %zu bytes differ", n_diff, host.size());
    if (n_diff) {
        printf(", first in row %zu byte %zu: cpu %02x card %02x", first / row_bytes, first % row_bytes, host[first],
               card[first]);
    }
    printf(" | %s\n", n_diff ? "FAIL" : "ok");
    return n_diff == 0;
}

// ---- row-list flash attention ----

struct spec {
    const char * name;
    int          head_dim;
    int          n_head;
    int          n_head_kv;
    int          n_batch;
    int          n_stream;
    int          n_rows;
    bool         q_f16;
};

constexpr float NEG   = -std::numeric_limits<float>::infinity();
constexpr float SCALE = 0.125f;

// K and V are [head_dim, n_head_kv, n_kv], the storage of the KV cache: their NVFP4 bytes and the values those hold
struct inputs {
    int                  n_kv = 0;
    std::vector<float>   q;
    std::vector<uint8_t> k;
    std::vector<uint8_t> v;
    std::vector<float>   k_dec;
    std::vector<float>   v_dec;
    std::vector<int32_t> rows;      // with entries the kernel must not read
    std::vector<float>   mask;
    std::vector<int32_t> rows_ref;  // for the CPU: those entries replaced, and masked
    std::vector<float>   mask_ref;
};

void encode(const std::vector<float> & x, std::vector<uint8_t> & bytes, std::vector<float> & dec) {
    GGML_ASSERT(x.size() % nvfp4::BLOCK_VALUES == 0);
    const size_t n_block = x.size() / nvfp4::BLOCK_VALUES;
    bytes.resize(n_block * nvfp4::BLOCK_BYTES);
    dec.resize(x.size());
    for (size_t b = 0; b < n_block; ++b) {
        nvfp4::encode_block(x.data() + b * nvfp4::BLOCK_VALUES, bytes.data() + b * nvfp4::BLOCK_BYTES);
        nvfp4::decode_block(bytes.data() + b * nvfp4::BLOCK_BYTES, dec.data() + b * nvfp4::BLOCK_VALUES);
    }
}

inputs make_inputs(const spec & s) {
    std::mt19937                          rng(1234 + s.n_rows + s.head_dim);
    std::uniform_real_distribution<float> val(-1.0f, 1.0f);

    inputs in;
    in.n_kv = 2 * s.n_rows;
    in.q.resize((size_t) s.head_dim * s.n_batch * s.n_head * s.n_stream);
    for (float & x : in.q) {
        x = val(rng);
    }

    in.rows.resize((size_t) s.n_rows * s.n_stream);
    std::vector<uint8_t> listed(in.n_kv, 0);
    std::vector<int32_t> cells(in.n_kv);
    std::iota(cells.begin(), cells.end(), 0);
    for (int st = 0; st < s.n_stream; ++st) {
        std::shuffle(cells.begin(), cells.end(), rng);
        std::copy(cells.begin(), cells.begin() + s.n_rows, in.rows.begin() + (size_t) st * s.n_rows);
    }
    in.rows[1] = -1;
    in.rows[5] = in.n_kv + 3;
    for (int32_t c : in.rows) {
        if (c >= 0 && c < in.n_kv) {
            listed[c] = 1;
        }
    }

    // a cell the list does not name holds large values, so a wrong read shows
    const size_t       cell = (size_t) s.head_dim * s.n_head_kv;
    std::vector<float> k(cell * in.n_kv);
    std::vector<float> v(cell * in.n_kv);
    for (int c = 0; c < in.n_kv; ++c) {
        for (size_t d = 0; d < cell; ++d) {
            k[c * cell + d] = listed[c] ? val(rng) : 400.0f;
            v[c * cell + d] = listed[c] ? val(rng) : 400.0f;
        }
    }
    encode(k, in.k, in.k_dec);
    encode(v, in.v, in.v_dec);

    in.mask.resize((size_t) s.n_rows * s.n_batch * s.n_stream);
    for (size_t i = 0; i < in.mask.size(); ++i) {
        in.mask[i] = i % 7 == 3 ? NEG : val(rng);
    }

    in.rows_ref = in.rows;
    in.mask_ref = in.mask;
    for (int st = 0; st < s.n_stream; ++st) {
        for (int i = 0; i < s.n_rows; ++i) {
            int32_t & c = in.rows_ref[(size_t) st * s.n_rows + i];
            if (c >= 0 && c < in.n_kv) {
                continue;
            }
            c = in.rows_ref[(size_t) st * s.n_rows];
            for (int b = 0; b < s.n_batch; ++b) {
                in.mask_ref[((size_t) st * s.n_batch + b) * s.n_rows + i] = NEG;
            }
        }
    }
    return in;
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

struct op_tensors {
    ggml_tensor * q;
    ggml_tensor * kc;
    ggml_tensor * vc;
    ggml_tensor * mask;
    ggml_tensor * rows;  // null for the masked form
    ggml_tensor * out;
};

op_tensors build(ggml_context * ctx, const spec & s, int n_kv, ggml_type type_k, ggml_type type_v, bool masked) {
    op_tensors t;
    t.q = ggml_new_tensor_4d(ctx, s.q_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, s.head_dim, s.n_batch, s.n_head, s.n_stream);
    t.kc   = ggml_new_tensor_3d(ctx, type_k, s.head_dim, s.n_head_kv, n_kv);
    t.vc   = ggml_new_tensor_3d(ctx, type_v, s.head_dim, s.n_head_kv, n_kv);
    t.mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, masked ? n_kv : s.n_rows, s.n_batch, 1, s.n_stream);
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

std::vector<float> run(ggml_backend_t backend, const spec & s, const inputs & in, ggml_type type, bool cpu) {
    graph_ctx        g;
    const op_tensors t     = build(g.ctx, s, in.n_kv, type, type, false);
    ggml_cgraph *    graph = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(graph, t.out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    GGML_ASSERT(buffer);

    set_f32(t.q, in.q);
    if (type == GGML_TYPE_NVFP4) {
        GGML_ASSERT(ggml_nbytes(t.kc) == in.k.size() && ggml_nbytes(t.vc) == in.v.size());
        ggml_backend_tensor_set(t.kc, in.k.data(), 0, in.k.size());
        ggml_backend_tensor_set(t.vc, in.v.data(), 0, in.v.size());
    } else {
        set_f32(t.kc, in.k_dec);
        set_f32(t.vc, in.v_dec);
    }
    set_f32(t.mask, cpu ? in.mask_ref : in.mask);
    const std::vector<int32_t> & r = cpu ? in.rows_ref : in.rows;
    ggml_backend_tensor_set(t.rows, r.data(), 0, ggml_nbytes(t.rows));
    compute(backend, graph);

    std::vector<float> out(ggml_nelements(t.out));
    ggml_backend_tensor_get(t.out, out.data(), 0, ggml_nbytes(t.out));
    ggml_backend_buffer_free(buffer);
    return out;
}

// the largest difference over the largest magnitude of the reference; NaN counts as infinite
double distance(const std::vector<float> & got, const std::vector<float> & ref) {
    GGML_ASSERT(got.size() == ref.size() && !got.empty());
    double max_ref = 0.0;
    double max_d   = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs((double) got[i] - (double) ref[i]);
        if (std::isnan(d)) {
            return std::numeric_limits<double>::infinity();
        }
        max_d   = std::max(max_d, d);
        max_ref = std::max(max_ref, std::fabs((double) ref[i]));
    }
    return max_d / std::max(max_ref, 1e-6);
}

// The F16 form does the same float operations on the same values; the CPU converts the query to F16 first.
constexpr double TOL_F16 = 1e-5;
constexpr double TOL_CPU = 1e-2;

bool run_attention(ggml_backend_t sycl, ggml_backend_t cpu) {
    const spec specs[] = {
        // name                dim head kv batch stream rows q_f16
        { "one split",         256, 16, 2, 1, 1, 400,  false },
        { "4 rows",            256, 16, 2, 4, 1, 1000, false },
        { "4 streams",         256, 16, 2, 1, 4, 1000, false },
        { "dim 128",           128, 8,  2, 2, 2, 777,  false },
        { "dim 64, f16 query", 64,  32, 2, 1, 1, 1500, true  },
        { "rows 2304",         256, 16, 2, 1, 1, 2304, false },
    };
    bool ok = true;
    for (const spec & s : specs) {
        const inputs             in    = make_inputs(s);
        const std::vector<float> nv    = run(sycl, s, in, GGML_TYPE_NVFP4, false);
        const std::vector<float> f16   = run(sycl, s, in, GGML_TYPE_F16, false);
        const std::vector<float> host  = run(cpu, s, in, GGML_TYPE_NVFP4, true);
        const double             d_f16 = distance(nv, f16);
        const double             d_cpu = distance(nv, host);
        const bool               pass  = d_f16 <= TOL_F16 && d_cpu <= TOL_CPU;
        printf("%-18s vs card f16 %.3g (%s) vs cpu nvfp4 %.3g | %s\n", s.name, d_f16,
               std::memcmp(nv.data(), f16.data(), nv.size() * sizeof(float)) == 0 ? "bit exact" : "not bit exact",
               d_cpu, pass ? "ok" : "FAIL");
        ok = ok && pass;
    }
    return ok;
}

bool run_supports(ggml_backend_t sycl) {
    ggml_backend_dev_t dev = ggml_backend_get_device(sycl);
    const spec         s   = { "supports", 256, 16, 2, 1, 1, 400, false };

    struct request {
        const char * name;
        ggml_type    type_k;
        ggml_type    type_v;
        bool         masked;
        bool         supported;
    };

    const request requests[] = {
        { "rows nvfp4",   GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, false, true  },
        { "rows f16",     GGML_TYPE_F16,   GGML_TYPE_F16,   false, true  },
        { "rows nvfp4 k", GGML_TYPE_NVFP4, GGML_TYPE_F16,   false, false },
        { "rows nvfp4 v", GGML_TYPE_F16,   GGML_TYPE_NVFP4, false, false },
        { "masked nvfp4", GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, true,  false },
    };
    bool ok = true;
    for (const request & r : requests) {
        graph_ctx             g;
        const op_tensors      t      = build(g.ctx, s, 2 * s.n_rows, r.type_k, r.type_v, r.masked);
        // supports_op asks where K and V sit, so they need a device buffer
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(g.ctx, sycl);
        GGML_ASSERT(buffer);
        const bool got = ggml_backend_dev_supports_op(dev, t.out);
        printf("%-18s supports_op %d, want %d | %s\n", r.name, got, r.supported, got == r.supported ? "ok" : "FAIL");
        ok = ok && got == r.supported;
        ggml_backend_buffer_free(buffer);
    }
    return ok;
}

}  // namespace

int main() {
    if (ggml_backend_sycl_get_device_count() == 0) {
        printf("SKIP: no SYCL device\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    ggml_backend_t sycl = ggml_backend_sycl_init(0);
    ggml_backend_t cpu  = ggml_backend_cpu_init();
    GGML_ASSERT(sycl && cpu);
    ggml_backend_cpu_set_n_threads(cpu, 8);

    bool ok = run_writes(sycl, cpu);
    ok      = run_supports(sycl) && ok;
    ok      = run_attention(sycl, cpu) && ok;

    ggml_backend_free(cpu);
    ggml_backend_free(sycl);
    printf("%s\n", ok ? "all checks passed" : "FAILED");
    return ok ? 0 : 1;
}
