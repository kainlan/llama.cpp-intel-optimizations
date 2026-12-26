// Device test for the "few rows, decode route" of MXFP4 mixture-of-experts passes (llama.cpp-g7v8,
// ggml-sycl/moe-rows-decode.hpp).
//
// It drives the two dispatchers the route calls, the fused gate+up+GLU one and the cached-Q8 down one, on random
// MXFP4 experts of the GPT-OSS shape, with 1, 2, 3, 4, 8, 9, 12 and 16 rows a pass, and requires every row of a pass
// to have the SAME BITS as that row run alone through the one-row decode. Rows share experts, and one expert is
// picked by every row. The passes run in an order that grows and shrinks the row count (1, 2, 1, 8, 2, 4, 3, 1, 9, 2,
// 16, 12, 1), with and without the per-graph reset of the decode's reuse store between them, so a pass that read
// another pass's quantized activation or packed scratch would differ. From 9 rows on a pass has more (row, expert)
// batches than the model has experts.
//
// It loads no model and allocates a few hundred MB. It runs GPU kernels, so it is for the lead session, one at a
// time, on each discrete card:
//
//   source /opt/intel/oneapi/setvars.sh --force
//   ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-moe-rows-decode-device; echo "rc=$?"
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build/bin/test-sycl-moe-rows-decode-device; echo "rc=$?"
//
// rc 0 = every row matched; 77 = nothing was measured (no device, or no kernel for any layout); 1 = a failure.
// The XMX_TILED case is the one production runs. The SOA gate/up case runs where a device has a kernel for it.

#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml-sycl/common.hpp"
#include "ggml-sycl/mmvq.hpp"
#include "ggml.h"
#include "mxfp4-stored-layout-oracle.hpp"
#include "test-skip.h"

#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

// GPT-OSS 20B expert shape: hidden 2880, expert 2880, 4 experts a row.
constexpr int64_t HIDDEN    = 2880;
constexpr int64_t INNER     = 2880;
constexpr int     N_EXPERTS = 8;
constexpr int     N_IDS     = 4;
constexpr int     MAX_ROWS  = 16;  // the default bound of the route

constexpr float SWIGLU_ALPHA = 1.702f;
constexpr float SWIGLU_LIMIT = 7.0f;

int g_failures = 0;

// Expert ids of row m. Expert 2 is in every row, rows 0 and 1 also share expert 5, and row 5 repeats row 1's set
// in another order.
const int32_t IDS[MAX_ROWS][N_IDS] = {
    { 2, 5, 0, 1 },
    { 5, 2, 3, 4 },
    { 6, 2, 7, 0 },
    { 1, 3, 2, 6 },
    { 2, 4, 5, 7 },
    { 4, 3, 2, 5 },
    { 7, 2, 1, 0 },
    { 3, 6, 4, 2 },
    { 2, 6, 5, 3 },
    { 0, 2, 4, 1 },
    { 7, 5, 2, 6 },
    { 2, 1, 4, 0 },
    { 5, 7, 3, 2 },
    { 6, 0, 2, 5 },
    { 3, 2, 1, 7 },
    { 4, 6, 0, 2 },
};

struct device_buffer {
    ggml_context *        ctx    = nullptr;
    ggml_backend_buffer_t buffer = nullptr;

    bool init(size_t n_tensors) {
        ggml_init_params params = { n_tensors * ggml_tensor_overhead(), nullptr, /*no_alloc=*/true };
        ctx                     = ggml_init(params);
        return ctx != nullptr;
    }

    bool allocate(ggml_backend_t backend) {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        return buffer != nullptr;
    }

    ~device_buffer() {
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

ggml_tensor * named(ggml_tensor * tensor, const std::string & name) {
    ggml_set_name(tensor, name.c_str());
    return tensor;
}

struct expert_bytes {
    std::vector<uint8_t> soa;
    std::vector<uint8_t> tiled;
};

expert_bytes make_expert(int64_t nrows, int64_t ncols, int64_t tile_n_total, uint32_t seed) {
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    std::vector<float>                    weight(static_cast<size_t>(nrows * ncols));
    for (float & v : weight) {
        v = dist(rng);
    }
    std::vector<block_mxfp4> aos(static_cast<size_t>(nrows * (ncols / XMX_K)));
    ggml_quantize_chunk(GGML_TYPE_MXFP4, weight.data(), aos.data(), 0, nrows, ncols, nullptr);

    expert_bytes e;
    e.soa = build_soa_from_aos(aos, nrows, ncols);
    if (tile_n_total > 0) {
        e.tiled = build_xmx_tiled_from_aos(aos, nrows, ncols, tile_n_total);
    }
    return e;
}

// The shapes the dispatchers read from the weights, and the per-expert bytes with their pointer tables on the device.
struct experts {
    ggml_context * shapes = nullptr;  // no data: the dispatchers read the dimensions and the name
    ggml_tensor *  gate   = nullptr;
    ggml_tensor *  up     = nullptr;
    ggml_tensor *  down   = nullptr;

    device_buffer data;
    ggml_tensor * gate_soa   = nullptr;  // pointer tables, one entry per expert
    ggml_tensor * gate_tiled = nullptr;
    ggml_tensor * up_soa     = nullptr;
    ggml_tensor * up_tiled   = nullptr;
    ggml_tensor * down_soa   = nullptr;
    ggml_tensor * gate_bias  = nullptr;
    ggml_tensor * up_bias    = nullptr;

    ~experts() {
        if (shapes) {
            ggml_free(shapes);
        }
    }

    bool init(ggml_backend_t backend, int64_t tile_n_total) {
        ggml_init_params params = { 3 * ggml_tensor_overhead(), nullptr, /*no_alloc=*/true };
        shapes                  = ggml_init(params);
        if (!shapes || !data.init(64)) {
            return false;
        }
        gate =
            named(ggml_new_tensor_3d(shapes, GGML_TYPE_MXFP4, HIDDEN, INNER, N_EXPERTS), "blk.0.ffn_gate_exps.weight");
        up = named(ggml_new_tensor_3d(shapes, GGML_TYPE_MXFP4, HIDDEN, INNER, N_EXPERTS), "blk.0.ffn_up_exps.weight");
        down =
            named(ggml_new_tensor_3d(shapes, GGML_TYPE_MXFP4, INNER, HIDDEN, N_EXPERTS), "blk.0.ffn_down_exps.weight");

        std::vector<expert_bytes> gate_bytes;
        std::vector<expert_bytes> up_bytes;
        std::vector<expert_bytes> down_bytes;
        for (int e = 0; e < N_EXPERTS; ++e) {
            gate_bytes.push_back(make_expert(INNER, HIDDEN, tile_n_total, 0x67617400u + e));
            up_bytes.push_back(make_expert(INNER, HIDDEN, tile_n_total, 0x75700000u + e));
            down_bytes.push_back(make_expert(HIDDEN, INNER, 0, 0x646e0000u + e));
        }

        std::vector<std::pair<ggml_tensor *, const std::vector<uint8_t> *>> uploads;
        auto add_role = [&](const std::vector<expert_bytes> & role, bool tiled, const std::string & name) {
            std::vector<ggml_tensor *> tensors;
            for (int e = 0; e < N_EXPERTS; ++e) {
                const std::vector<uint8_t> & bytes = tiled ? role[e].tiled : role[e].soa;
                ggml_tensor * t = named(ggml_new_tensor_1d(data.ctx, GGML_TYPE_I8, static_cast<int64_t>(bytes.size())),
                                        name + std::to_string(e));
                uploads.emplace_back(t, &bytes);
                tensors.push_back(t);
            }
            return tensors;
        };
        const auto                 gate_soa_t = add_role(gate_bytes, false, "gate_soa_");
        const auto                 up_soa_t   = add_role(up_bytes, false, "up_soa_");
        const auto                 down_soa_t = add_role(down_bytes, false, "down_soa_");
        std::vector<ggml_tensor *> gate_tiled_t;
        std::vector<ggml_tensor *> up_tiled_t;
        if (tile_n_total > 0) {
            gate_tiled_t = add_role(gate_bytes, true, "gate_tiled_");
            up_tiled_t   = add_role(up_bytes, true, "up_tiled_");
        }

        auto table = [&](const std::string & name) {
            return named(ggml_new_tensor_1d(data.ctx, GGML_TYPE_I64, N_EXPERTS), name);
        };
        gate_soa   = table("gate_soa_table");
        up_soa     = table("up_soa_table");
        down_soa   = table("down_soa_table");
        gate_tiled = tile_n_total > 0 ? table("gate_tiled_table") : nullptr;
        up_tiled   = tile_n_total > 0 ? table("up_tiled_table") : nullptr;
        gate_bias  = named(ggml_new_tensor_2d(data.ctx, GGML_TYPE_F32, INNER, N_EXPERTS), "gate_bias");
        up_bias    = named(ggml_new_tensor_2d(data.ctx, GGML_TYPE_F32, INNER, N_EXPERTS), "up_bias");
        if (!data.allocate(backend)) {
            return false;
        }

        for (const auto & upload : uploads) {
            ggml_backend_tensor_set(upload.first, upload.second->data(), 0, upload.second->size());
        }
        auto fill_table = [&](ggml_tensor * t, const std::vector<ggml_tensor *> & entries) {
            std::vector<int64_t> pointers;
            for (ggml_tensor * entry : entries) {
                pointers.push_back(reinterpret_cast<int64_t>(entry->data));
            }
            ggml_backend_tensor_set(t, pointers.data(), 0, pointers.size() * sizeof(int64_t));
        };
        fill_table(gate_soa, gate_soa_t);
        fill_table(up_soa, up_soa_t);
        fill_table(down_soa, down_soa_t);
        if (tile_n_total > 0) {
            fill_table(gate_tiled, gate_tiled_t);
            fill_table(up_tiled, up_tiled_t);
        }

        std::mt19937                          rng(0x62696173u);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float>                    bias(static_cast<size_t>(INNER * N_EXPERTS));
        for (ggml_tensor * t : { gate_bias, up_bias }) {
            for (float & v : bias) {
                v = dist(rng);
            }
            ggml_backend_tensor_set(t, bias.data(), 0, bias.size() * sizeof(float));
        }
        return true;
    }
};

struct pass_output {
    std::vector<float> glu;   // INNER x N_IDS x rows
    std::vector<float> down;  // HIDDEN x N_IDS x rows
};

// The tensors of one pass of `rows` rows.
struct pass_tensors {
    int           rows = 0;
    device_buffer data;
    ggml_tensor * x    = nullptr;
    ggml_tensor * ids  = nullptr;
    ggml_tensor * glu  = nullptr;
    ggml_tensor * down = nullptr;

    bool init(ggml_backend_t backend, int n_rows) {
        rows = n_rows;
        if (!data.init(8)) {
            return false;
        }
        x    = named(ggml_new_tensor_3d(data.ctx, GGML_TYPE_F32, HIDDEN, 1, rows), "x");
        ids  = named(ggml_new_tensor_2d(data.ctx, GGML_TYPE_I32, N_IDS, rows), "ids");
        glu  = named(ggml_new_tensor_3d(data.ctx, GGML_TYPE_F32, INNER, N_IDS, rows), "glu");
        down = named(ggml_new_tensor_3d(data.ctx, GGML_TYPE_F32, HIDDEN, N_IDS, rows), "down");
        return data.allocate(backend);
    }
};

enum class pass_status { OK, NO_KERNEL, FAILED };

// Rows `first .. first + pass.rows` of the activation, through the pair dispatcher and then the down dispatcher.
pass_status run_pass(ggml_backend_sycl_context & ctx,
                     experts &                   w,
                     pass_tensors &              pass,
                     ggml_layout_mode            gate_up_layout,
                     const std::vector<float> &  activation,
                     int                         first,
                     pass_output &               out) {
    const int rows    = pass.rows;
    const int entries = N_IDS * rows;

    std::vector<int32_t> ids_host;
    for (int m = 0; m < rows; ++m) {
        ids_host.insert(ids_host.end(), IDS[first + m], IDS[first + m] + N_IDS);
    }
    ggml_backend_tensor_set(pass.x, activation.data() + static_cast<size_t>(first) * HIDDEN, 0,
                            static_cast<size_t>(rows) * HIDDEN * sizeof(float));
    ggml_backend_tensor_set(pass.ids, ids_host.data(), 0, ids_host.size() * sizeof(int32_t));
    const std::vector<float> nan_glu(static_cast<size_t>(INNER) * entries, NAN);
    const std::vector<float> nan_down(static_cast<size_t>(HIDDEN) * entries, NAN);
    ggml_backend_tensor_set(pass.glu, nan_glu.data(), 0, nan_glu.size() * sizeof(float));
    ggml_backend_tensor_set(pass.down, nan_down.data(), 0, nan_down.size() * sizeof(float));

    const ggml_sycl::mem_handle glu_handle =
        ggml_sycl::mem_handle::from_chunk_ptr(pass.glu->data, ctx.device, GGML_LAYOUT_AOS, true);
    if (!glu_handle.valid()) {
        std::printf("FAIL: no handle for the GLU output\n");
        return pass_status::FAILED;
    }

    const bool          tiled      = gate_up_layout == GGML_LAYOUT_XMX_TILED;
    const ggml_tensor * gate_table = tiled ? w.gate_tiled : w.gate_soa;
    const ggml_tensor * up_table   = tiled ? w.up_tiled : w.up_soa;
    const int32_t *     ids_device = static_cast<const int32_t *>(pass.ids->data);

    sycl::event pair_event;
    bool        pair_event_set = false;
    const bool  pair_ok        = mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa(
        ctx, w.gate, w.up, pass.x, pass.glu, static_cast<const void * const *>(gate_table->data),
        static_cast<const void * const *>(up_table->data), ids_device, static_cast<const float *>(w.gate_bias->data),
        static_cast<const float *>(w.up_bias->data), w.gate_bias->nb[1], w.up_bias->nb[1], entries, N_IDS,
        pass.ids->nb[0], pass.ids->nb[1], GGML_GLU_OP_SWIGLU_OAI, SWIGLU_ALPHA, SWIGLU_LIMIT, gate_up_layout,
        &glu_handle, /*direct_xmx_eligible=*/false, /*xmx_tiled_grouped_eligible=*/false, /*gate_tmp=*/nullptr,
        /*up_tmp=*/nullptr, ids_host.data(), static_cast<int64_t>(ids_host.size()), &pair_event, &pair_event_set,
        /*write_recorder=*/nullptr, /*deps=*/nullptr, /*prompt_q8_preflight=*/nullptr,
        /*rows_decode=*/rows > 1);
    if (!pair_ok) {
        return pass_status::NO_KERNEL;
    }

    sycl::event down_event;
    bool        down_event_set = false;
    const bool  down_ok        = mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4(
        ctx, w.down, pass.glu, pass.down, static_cast<const void * const *>(w.down_soa->data), ids_device, entries,
        N_IDS, pass.ids->nb[0], pass.ids->nb[1], GGML_LAYOUT_SOA, &glu_handle, /*down_dst_handle_override=*/nullptr,
        /*ids_host=*/nullptr, /*ids_host_count=*/0, /*deps=*/nullptr, &down_event, &down_event_set,
        /*rows_decode=*/rows > 1);
    ctx.stream()->wait_and_throw();
    if (!down_ok) {
        std::printf("FAIL: the down dispatcher declined a pass of %d rows\n", rows);
        return pass_status::FAILED;
    }

    out.glu.resize(nan_glu.size());
    out.down.resize(nan_down.size());
    ggml_backend_tensor_get(pass.glu, out.glu.data(), 0, out.glu.size() * sizeof(float));
    ggml_backend_tensor_get(pass.down, out.down.data(), 0, out.down.size() * sizeof(float));
    return pass_status::OK;
}

// Rows of a matrix that differ from the single-row reference, bit for bit.
int count_row_mismatches(const std::vector<float> &              got,
                         const std::vector<std::vector<float>> & alone,
                         size_t                                  row_floats,
                         int                                     first,
                         int                                     rows,
                         const char *                            what) {
    int bad = 0;
    for (int m = 0; m < rows; ++m) {
        const float * row = got.data() + static_cast<size_t>(m) * row_floats;
        if (std::memcmp(row, alone[first + m].data(), row_floats * sizeof(float)) != 0) {
            size_t i = 0;
            while (std::memcmp(row + i, &alone[first + m][i], sizeof(float)) == 0) {
                ++i;
            }
            std::printf("  %s: row %d of %d differs first at %zu: %.9g, alone %.9g\n", what, m, rows, i, row[i],
                        alone[first + m][i]);
            ++bad;
        }
    }
    return bad;
}

// Returns false when the device has no kernel for this gate/up layout.
bool run_layout(ggml_backend_t              backend,
                ggml_backend_sycl_context & ctx,
                experts &                   w,
                ggml_layout_mode            gate_up_layout,
                const char *                label) {
    std::mt19937                          rng(0x61637400u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float>                    activation(static_cast<size_t>(HIDDEN) * MAX_ROWS);
    for (float & v : activation) {
        v = dist(rng);
    }

    // One set of tensors per width, held for the whole run, so a later pass of the same width lands at the same
    // addresses, as a graph's tensors do from token to token.
    pass_tensors held[MAX_ROWS + 1];
    for (const int rows : { 1, 2, 3, 4, 8, 9, 12, MAX_ROWS }) {
        if (!held[rows].init(backend, rows)) {
            std::printf("FAIL: allocation of the %d-row tensors\n", rows);
            ++g_failures;
            return true;
        }
    }

    // The reuse store holds a lease on the GLU output of its last pass: drop it on every way out, before the tensors go.
    struct reuse_store_release {
        ~reuse_store_release() { ggml_sycl_mxfp4_moe_tg_reuse_end_graph(); }
    } release_on_exit;

    // The reference: every row alone, the way the one-row decode runs it.
    std::vector<std::vector<float>> glu_alone;
    std::vector<std::vector<float>> down_alone;
    for (int m = 0; m < MAX_ROWS; ++m) {
        ggml_sycl_mxfp4_moe_tg_reuse_new_graph();
        pass_output       out;
        const pass_status status = run_pass(ctx, w, held[1], gate_up_layout, activation, m, out);
        if (status == pass_status::NO_KERNEL && m == 0) {
            std::printf("SKIP [%s]: no kernel for this layout on this device\n", label);
            return false;
        }
        if (status != pass_status::OK) {
            std::printf("FAIL [%s]: the one-row pass of row %d\n", label, m);
            ++g_failures;
            return true;
        }
        size_t nonzero = 0;
        for (float v : out.down) {
            if (!std::isfinite(v)) {
                std::printf("FAIL [%s]: row %d alone left a non-finite value\n", label, m);
                ++g_failures;
                return true;
            }
            nonzero += v != 0.0f;
        }
        if (nonzero < out.down.size() / 2 || (m > 0 && out.down == down_alone[m - 1])) {
            std::printf("FAIL [%s]: row %d alone gives a degenerate output\n", label, m);
            ++g_failures;
            return true;
        }
        glu_alone.push_back(std::move(out.glu));
        down_alone.push_back(std::move(out.down));
    }

    // Grow and shrink the row count. The first round resets the reuse store before each pass, as a new graph does; the
    // second leaves it holding the artifact of the pass before, which had another row count.
    for (const bool reset_between : { true, false }) {
        ggml_sycl_mxfp4_moe_tg_reuse_new_graph();
        for (const int rows : { 1, 2, 1, 8, 2, 4, 3, 1, 9, 2, MAX_ROWS, 12, 1 }) {
            if (reset_between) {
                ggml_sycl_mxfp4_moe_tg_reuse_new_graph();
            }
            // a pass of 2 or more rows starting at row 0; the one-row pass repeats row 3
            const int   first = rows == 1 ? 3 : 0;
            pass_output out;
            if (run_pass(ctx, w, held[rows], gate_up_layout, activation, first, out) != pass_status::OK) {
                std::printf("FAIL [%s]: the pass of %d rows did not run\n", label, rows);
                ++g_failures;
                return true;
            }
            const int bad =
                count_row_mismatches(out.glu, glu_alone, static_cast<size_t>(INNER) * N_IDS, first, rows, "GLU") +
                count_row_mismatches(out.down, down_alone, static_cast<size_t>(HIDDEN) * N_IDS, first, rows, "down");
            std::printf("%s [%s]: pass of %d rows against the rows alone, reuse store %s\n", bad == 0 ? "OK" : "FAIL",
                        label, rows, reset_between ? "reset between passes" : "kept");
            g_failures += bad;
        }
    }
    return true;
}

}  // namespace

int main(int, char ** argv) {
    // Same re-exec as the other standalone SYCL device tests: a setenv() here is too late for libsycl's selector, and
    // an unpinned run claims the integrated GPU.
    if (!std::getenv("ONEAPI_DEVICE_SELECTOR")) {
        if (setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:1", 1) == 0) {
            execv("/proc/self/exe", argv);
        }
        std::fprintf(stderr, "warning: re-exec failed (%s); run with ONEAPI_DEVICE_SELECTOR=level_zero:1 set\n",
                     std::strerror(errno));
    }

    // the backend enumerates GPUs only, and init aborts when there is none
    ggml_backend_t backend =
        ggml_backend_reg_dev_count(ggml_backend_sycl_reg()) > 0 ? ggml_backend_sycl_init(0) : nullptr;
    if (!backend) {
        std::printf("SKIP: no SYCL GPU device available\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    auto * ctx = static_cast<ggml_backend_sycl_context *>(backend->context);

    const auto &  caps         = ggml_sycl_info().devices[ctx->device].xmx_caps;
    const int64_t tile_n_total = static_cast<int64_t>(caps.N) * static_cast<int64_t>(caps.optimal_tiles_n);

    bool measured = false;
    {
        experts w;
        if (!w.init(backend, tile_n_total)) {
            std::printf("FAIL: allocation of the expert weights\n");
            ggml_backend_free(backend);
            return 1;
        }
        if (tile_n_total > 0) {
            measured = run_layout(backend, *ctx, w, GGML_LAYOUT_XMX_TILED, "gate/up XMX_TILED, down SOA") || measured;
        }
        measured = run_layout(backend, *ctx, w, GGML_LAYOUT_SOA, "gate/up SOA, down SOA") || measured;
        ctx->stream()->wait();
    }
    ggml_backend_free(backend);

    if (g_failures > 0) {
        std::printf("FAIL: %d failure(s)\n", g_failures);
        return 1;
    }
    if (!measured) {
        std::printf("SKIP: nothing measured\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    std::printf("PASS: moe rows decode matches the one-row decode\n");
    return 0;
}
