// Manual, model-free, ONE guarded B70 process (llama.cpp-26jm). Does a callback-sliced split under the private Q4R
// split policy compute the same bits as the same split run whole through the plain keyed slot (warmup, record,
// replay)? Three contexts on device 0 run one decode-shaped split three times each:
//   R  the plain keyed slot, unsliced: WARMUP (direct, fused), RECORD, REPLAY.
//   U  the capture without the policy: eval-callback slices, direct and fused every time (the positive control).
//   P  the capture with the policy: the same slices, FUSED, then PER_NODE twice.
// Exit 0: P equals R in every output bit on every pass and U differs from R once R records. 1: P differs from R.
// 2: not measured (setup, a reference that did not take the keyed path, or a control that shows no difference).
#include "../ggml/src/ggml-sycl/tests/q4r-split-policy.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

bool ggml_backend_sycl_q4r_probe_set_keyed(ggml_backend_t backend);
bool ggml_backend_sycl_q4r_probe_set_direct(ggml_backend_t backend);
bool ggml_backend_sycl_q4r_probe_slot_counts(ggml_backend_t backend, uint64_t counts[4]);

static constexpr int width  = 2048;
static constexpr int rows   = 4;
static constexpr int passes = 3;

// One split: a one-row MUL_MAT (decode evidence), MUL+ADD on the shared-gate cancellation lanes, a callback cut, then
// RMS_NORM+MUL on the reduction-order lanes. A chain of plain ADDs, which nothing fuses, then brings the split to the
// backend's graph minimum (GGML_SYCL_GRAPH_MIN_NODES, 10): a smaller split runs directly and never reaches a slot.
static constexpr int split_nodes = 12;

struct split_graph {
    ggml_context *        ctx    = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_cgraph *         graph  = nullptr;
    ggml_tensor *         out[4] = {};

    bool build(ggml_backend_t backend) {
        ctx = ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        if (!ctx) {
            return false;
        }
        auto * w      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, width);
        auto * v      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 1);
        auto * shared = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
        auto * gate   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
        auto * routed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
        auto * x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
        auto * ones   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
        out[0]        = ggml_mul_mat(ctx, w, v);
        auto * scaled = ggml_mul(ctx, shared, gate);
        out[1]        = ggml_add(ctx, routed, scaled);
        out[2]        = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), ones);
        out[3]        = ggml_add(ctx, ones, ones);
        for (int i = 6; i < split_nodes; ++i) {
            out[3] = ggml_add(ctx, out[3], ones);
        }
        ggml_set_name(scaled, "ffn_shexp_gated-0");
        ggml_set_name(out[1], "l_last-0");  // the callback cuts after it, between two fusion pairs
        graph = ggml_new_graph(ctx);
        for (auto * t : out) {
            ggml_set_output(t);
            ggml_build_forward_expand(graph, t);
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer || ggml_graph_n_nodes(graph) != split_nodes) {
            return false;
        }
        std::vector<float> a(16 * width), b(16), s(width), r(width), xs(width * rows, 0.f), o(width * rows, 1.f);
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = float(int(i % 7) - 3) * 0.25f;
        }
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = float(i % 3) - 1.f;
        }
        // Even lanes: exact product 1/2 - 2^-47 rounds to 1/2 alone, so a contracted add leaves -2^-47.
        const float weight = 0x1.fffffcp-2f;
        for (int i = 0; i < width; ++i) {
            s[i] = i % 2 ? 1.0f : 0x1.000002p0f;
            r[i] = i % 2 ? 0.0f : -0.5f;
        }
        // Three half-ULPs meet 1 separately in the scalar reduction but together in a float4.
        for (int row = 0; row < rows; ++row) {
            xs[size_t(row) * width] = 1.f;
        }
        for (int col : { 4, 5, 6 }) {
            xs[size_t(col)] = 0x1p-12f;
        }
        ggml_backend_tensor_set(w, a.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(v, b.data(), 0, ggml_nbytes(v));
        ggml_backend_tensor_set(shared, s.data(), 0, ggml_nbytes(shared));
        ggml_backend_tensor_set(gate, &weight, 0, sizeof(weight));
        ggml_backend_tensor_set(routed, r.data(), 0, ggml_nbytes(routed));
        ggml_backend_tensor_set(x, xs.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(ones, o.data(), 0, ggml_nbytes(ones));
        return true;
    }

    std::vector<uint32_t> read() const {
        std::vector<uint32_t> bits;
        for (auto * t : out) {
            const size_t n = ggml_nbytes(t) / sizeof(uint32_t);
            bits.resize(bits.size() + n);
            ggml_backend_tensor_get(t, bits.data() + bits.size() - n, 0, ggml_nbytes(t));
        }
        return bits;
    }

    ~split_graph() {
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

static bool cut_after_l_last(ggml_tensor * t, bool ask, void *) {
    return !ask || std::strcmp(t->name, "l_last-0") == 0;
}

// The capture's shape: a scheduler with an eval callback slices the split into two pieces.
static bool sliced(ggml_backend_t                       backend,
                   int                                  passes_to_run,
                   std::vector<std::vector<uint32_t>> & results,
                   bool                                 policy) {
    split_graph    g;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu || !ggml_backend_sycl_q4r_probe_set_direct(backend) || !g.build(backend)) {
        return false;
    }
    ggml_backend_t       backends[2] = { backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_backend_sched_set_eval_callback(sched, cut_after_l_last, nullptr);
    bool ok = !policy || (q4r::splits.begin_step(0, 2) && q4r::splits.end_step(0));
    for (int pass = 0; ok && pass < passes_to_run; ++pass) {
        ok = !policy || q4r::splits.begin_step(pass + 1, 1);
        ggml_backend_sched_reset(sched);
        ok = ok && ggml_backend_sched_graph_compute(sched, g.graph) == GGML_STATUS_SUCCESS;
        ok = ok && (!policy || q4r::splits.end_step(pass + 1));
        if (ok) {
            results.push_back(g.read());
        }
        if (policy) {
            std::printf("%s\n", q4r::splits.step_line(pass + 1).c_str());
        }
    }
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    return ok;
}

static int lanes_differ(const std::vector<uint32_t> & a, const std::vector<uint32_t> & b) {
    int n = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        n += a[i] != b[i];
    }
    return a.size() == b.size() ? n : -1;
}

int main(int argc, char ** argv) {
    sycl_test_selector_fallback(argv, "level_zero:0");
    if (argc != 1 || std::getenv("GGML_SYCL_DISABLE_GRAPH")) {
        std::fprintf(stderr, "takes no arguments and needs graphs on for the plain reference\n");
        return 2;
    }
    ggml_backend_t keyed = ggml_backend_sycl_init(0);
    ggml_backend_t plain = ggml_backend_sycl_init(0);
    ggml_backend_t probe = ggml_backend_sycl_init(0);
    if (!keyed || !plain || !probe) {
        return LLAMA_TEST_EXIT_SKIP;
    }
    int                                status = 2;
    std::vector<std::vector<uint32_t>> R, U, P;
    {
        // R: the plain run's keyed slot on the whole split (no callback, no policy).
        split_graph g;
        uint64_t    slots[4] = {};
        bool        ok       = ggml_backend_sycl_q4r_probe_set_keyed(keyed) && g.build(keyed);
        for (int pass = 0; ok && pass < passes; ++pass) {
            ok = ggml_backend_graph_compute(keyed, g.graph) == GGML_STATUS_SUCCESS;
            R.push_back(g.read());
        }
        ok = ok && ggml_backend_sycl_q4r_probe_slot_counts(keyed, slots);
        std::printf("R keyed slot: warmups=%llu records=%llu replays=%llu other=%llu\n", (unsigned long long) slots[0],
                    (unsigned long long) slots[1], (unsigned long long) slots[2], (unsigned long long) slots[3]);
        if (!ok || slots[0] != 1 || slots[1] != 1 || slots[2] != 1 || slots[3] != 0) {
            std::fprintf(stderr, "not measured: the reference did not warm up, record and replay one key\n");
            goto done;
        }
    }
    // U before the policy is armed: once armed, every compute call on any context must be a registered piece.
    if (!sliced(plain, passes, U, false)) {
        std::fprintf(stderr, "not measured: the unpolicied sliced arm failed\n");
        goto done;
    }
    if (!q4r::splits.arm({
            passes + 1, 1, { { 1, 1, 0 }, { 2, 0, 1 } }
    }) ||
        !sliced(probe, passes, P, true) || !q4r::splits.complete()) {
        std::fprintf(stderr, "policy arm failed: %s\n", q4r::splits.reason().c_str());
        status = 1;
        goto done;
    }
    {
        const auto & h = q4r::splits.history();
        if (h.size() != passes + 1 || h[1].pieces[int(q4r::split_mode::FUSED)] != 2 ||
            h[2].pieces[int(q4r::split_mode::PER_NODE)] != 2 || h[3].pieces[int(q4r::split_mode::PER_NODE)] != 2) {
            std::fprintf(stderr, "not measured: the split was not cut into two pieces\n");
            goto done;
        }
        status = 0;
        for (int pass = 0; pass < passes; ++pass) {
            const int p_vs_r = lanes_differ(P[pass], R[pass]);
            const int u_vs_r = lanes_differ(U[pass], R[pass]);
            std::printf(
                "pass %d: policy-vs-plain=%d unpolicied-vs-plain=%d of %zu lanes; out1[0] R=%08x U=%08x P=%08x\n", pass,
                p_vs_r, u_vs_r, R[pass].size(), R[pass][width], U[pass][width], P[pass][width]);
            if (p_vs_r != 0) {
                status = 1;
            }
            // The control: fused and node-by-node arithmetic must differ on these lanes once R records.
            if (status == 0 && ((pass == 0) != (u_vs_r == 0) || u_vs_r < 0)) {
                std::fprintf(stderr, "not measured: the unpolicied control %s\n",
                             pass == 0 ? "differs before any record" : "matches a recorded pass");
                status = 2;
            }
        }
    }
done:
    ggml_backend_free(probe);
    ggml_backend_free(plain);
    ggml_backend_free(keyed);
    std::printf("verdict: %s\n", status == 0 ? "policy equals plain" : status == 1 ? "POLICY DIFFERS" : "NOT MEASURED");
    return status;
}
