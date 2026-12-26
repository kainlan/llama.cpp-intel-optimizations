// Live check of the DFlash-2 grouped convolution in one launch (dflash-conv.cpp, llama.cpp-c0a4): the chain
// build_dflash2_conv makes, computed by the SYCL graph walk, against the ops it stands for.
//
// Both arms run in this process on the same inputs. The reference graph is the same chain with one more reader of
// the tap weights (a SUM), which the matcher declines by structure, so the walk runs the ops one by one. The totals
// of the site show which arm ran: a fused graph must raise them and a reference graph must not.
//
// Each case must show 0 differing bytes: 1, 2, 3, 16 and 32 rows in 1, 2 or 3 blocks (a block of one row has one
// tap), both sides, the result read as it is, through an RMS_NORM (the walk keeps the chain's ADD) and through an ADD
// of a row vector (at one row the site declines), at 64 and 6656 columns, over random values, signed zeros and a wide
// range of magnitudes. Each graph is computed once per input set, with new inputs each time.
//
// Negative control: one coefficient changed in the fused graph's inputs must change its output.
//
// Every decline here is at one row, where it is expected, so no decline may reach the log at WARN. The path's own WARN
// must reach it, which shows the log is watched.
//
// A recorded arm runs the chain as a check batch, which the backend treats as decode and records, on a backend of its
// own. The first run is a warm-up and the second records, both walked; the third and fourth must add nothing to the
// site's totals, which shows a replay, and every run must give the bytes of the ops on new inputs.
//
// With bit 11 of GGML_SYCL_FUSION_MASK cleared (a second ctest registration) the site must not run at all, and the
// totals must stay where they are.
//
// The builder takes the hidden rows as the first operand of each product (it took the weights before). A third graph
// holds the ops in the old order, and it must equal the reference byte for byte too.
//
// Two checks come first, for the chain in a server. With two blocks or more the second tap's PAD reads a view with
// gaps between the blocks. The SYCL PAD must give the CPU backend's bytes on such sources and on a contiguous one, and
// the scheduler, asking the backend what it supports, must leave a chain of 2 or 4 blocks in one split.
//
// The process exits 1 on any failure and 77 when there is no SYCL device.
#include "../../../../tests/test-skip.h"  // LLAMA_TEST_EXIT_SKIP: the one definition of "77 means skip"
#include "../../../../tests/test-sycl-dflash-conv-graph.h"
#include "dflash-conv.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int64_t group_size = 16;
constexpr int64_t kernel     = 2;

enum reader {
    READER_NONE,      // the result is the output
    READER_RMS_NORM,  // the result feeds an RMS_NORM
    READER_ROW_ADD,   // the result feeds an ADD of a row vector
};

const char * const reader_names[] = { "plain", "rms_norm", "row add" };

void require(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

struct xorshift {
    uint64_t s = 0x9E3779B97F4A7C15ull;

    float next() {  // uniform in [-1, 1)
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return float(int32_t(s >> 33) - (1 << 30)) / float(1 << 30);
    }
};

struct inputs {
    const char *       name;
    std::vector<float> hidden, dynamic, row;
};

// values of one input set: `kind` 0 random, 1 mostly signed zeros, 2 magnitudes from denormal to 1e15
std::vector<float> values(xorshift & g, size_t n, int kind) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        const float x = g.next();
        if (kind == 0) {
            v[i] = x;
        } else if (kind == 1) {
            v[i] = i % 5 == 0 ? x : std::copysign(0.f, x);
        } else {
            static const float scale[] = { 1e-39f, 1e-20f, 1e-4f, 1.f, 3e4f, 1e15f };
            v[i]                       = x * scale[i % 6];
        }
    }
    return v;
}

// The weight, loaded as a model's is: inside a model load, in a buffer whose usage is set before the tensor is
// initialised, registered as a host weight. That makes the resident cache entry the site binds.
struct weight {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         t   = nullptr;
    std::vector<float>    bytes;  // alive as long as the weight: the load keeps it as the host copy
    ggml_sycl_model_token model{};

    weight(ggml_backend_t backend, int64_t cols) {
        ggml_init_params params = { ggml_tensor_overhead() * 2, nullptr, /*no_alloc*/ true };
        ctx                     = ggml_init(params);
        require(ctx != nullptr, "ggml_init failed");
        t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, kernel, 2);
        ggml_set_name(t, "blk.0.attn_conv_base");
        xorshift g;
        bytes = values(g, size_t(ggml_nelements(t)), 0);

        ggml_sycl_load_txn load{};
        require(ggml_backend_sycl_model_load_begin(&load) == GGML_SYCL_LIFECYCLE_OK, "model load begin failed");
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        buf = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, t));
        require(buf != nullptr, "no weight buffer");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        require(ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf)) == GGML_STATUS_SUCCESS,
                "weight allocation failed");
        ggml_backend_sycl_register_host_weight_tensor(ggml_backend_get_device(backend), t);
        ggml_backend_tensor_set(t, bytes.data(), 0, ggml_nbytes(t));
        require(ggml_backend_sycl_model_load_end(load, true, &model) == GGML_SYCL_LIFECYCLE_OK,
                "model load end failed");
    }

    weight(const weight &)             = delete;
    weight & operator=(const weight &) = delete;

    ~weight() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        (void) ggml_backend_sycl_model_unloaded_token(model);
    }
};

struct chain_graph {
    ggml_context *        ctx    = nullptr;
    ggml_backend_buffer_t buf    = nullptr;
    ggml_cgraph *         gf     = nullptr;
    ggml_tensor *         hidden = nullptr, *dynamic = nullptr, *row = nullptr, *out = nullptr;

    chain_graph(ggml_backend_t    backend,
                ggml_tensor *     base,
                int64_t           n_blocks,
                int64_t           block,
                int               side,
                reader            after,
                dflash_conv_break broken) {
        const int64_t cols = base->ne[0];
        const int64_t rows = n_blocks * block;

        ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead() + 4096, nullptr,
                                    /*no_alloc*/ true };
        ctx                     = ggml_init(params);
        require(ctx != nullptr, "ggml_init failed");
        hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * kernel * cols / group_size, rows);
        row     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);
        ggml_set_input(hidden);
        ggml_set_input(dynamic);
        ggml_set_input(row);

        const dflash_conv_graph built =
            dflash_conv_build(ctx, hidden, dynamic, base, side, n_blocks, group_size, broken);
        out = built.result;
        if (after == READER_RMS_NORM) {
            out = ggml_rms_norm(ctx, built.result, 1e-5f);
        } else if (after == READER_ROW_ADD) {
            out = ggml_add(ctx, built.result, row);
        }
        ggml_set_output(out);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        if (built.extra) {
            ggml_set_output(built.extra);
            ggml_build_forward_expand(gf, built.extra);
        }
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        require(buf != nullptr, "ggml_backend_alloc_ctx_tensors failed");
    }

    ~chain_graph() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    std::vector<float> run(ggml_backend_t backend, const inputs & in) {
        ggml_backend_tensor_set(hidden, in.hidden.data(), 0, ggml_nbytes(hidden));
        ggml_backend_tensor_set(dynamic, in.dynamic.data(), 0, ggml_nbytes(dynamic));
        ggml_backend_tensor_set(row, in.row.data(), 0, ggml_nbytes(row));
        require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute failed");
        std::vector<float> v(size_t(ggml_nelements(out)));
        ggml_backend_tensor_get(out, v.data(), 0, ggml_nbytes(out));
        return v;
    }
};

struct totals {
    uint64_t fused = 0, declined = 0;

    static totals now() {
        totals t;
        ggml_sycl_dflash_conv_totals(&t.fused, &t.declined);
        return t;
    }
};

size_t differing(const std::vector<float> & a, const std::vector<float> & b, size_t & first) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            if (n == 0) {
                first = i;
            }
            ++n;
        }
    }
    return n;
}

// PAD through the SYCL backend against the CPU backend, bytes equal. Returns the number of cases that differ.
int check_pad(ggml_backend_t sycl_backend) {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), &ggml_backend_free);
    require(cpu != nullptr, "CPU backend init failed");

    int failed = 0;
    for (const auto & c : dflash_pad_cases) {
        for (int kind = 1; kind <= 2; ++kind) {  // signed zeros, then magnitudes from denormal to 1e15
            std::vector<float> want;
            size_t             bad   = 0;
            size_t             first = 0;
            for (ggml_backend_t backend : { cpu.get(), sycl_backend }) {
                ggml_init_params params = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr,
                                            /*no_alloc*/ true };
                std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), &ggml_free);
                require(ctx != nullptr, "ggml_init failed");
                const dflash_pad_graph built = dflash_pad_build(ctx.get(), c);
                ggml_cgraph *          gf    = ggml_new_graph(ctx.get());
                ggml_build_forward_expand(gf, built.out);
                std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
                    ggml_backend_alloc_ctx_tensors(ctx.get(), backend), &ggml_backend_buffer_free);
                require(buf != nullptr, "ggml_backend_alloc_ctx_tensors failed");
                xorshift   g;
                const auto in = values(g, size_t(ggml_nelements(built.parent)), kind);
                ggml_backend_tensor_set(built.parent, in.data(), 0, ggml_nbytes(built.parent));
                require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "PAD compute failed");
                std::vector<float> got(size_t(ggml_nelements(built.out)));
                ggml_backend_tensor_get(built.out, got.data(), 0, ggml_nbytes(built.out));
                if (backend == cpu.get()) {
                    want = std::move(got);
                } else {
                    bad = differing(got, want, first);
                }
            }
            failed += bad != 0;
            std::fprintf(stderr, "PAD %-26s %-13s: differ=%zu of %zu\n", c.name,
                         kind == 1 ? "signed zeros" : "magnitudes", bad, want.size());
        }
    }
    return failed;
}

// The splits the scheduler makes of one chain over n_blocks blocks, with the SYCL backend first and the CPU last. An op
// the backend refuses goes to the CPU, is named here, and cuts the chain before the graph walk sees it.
int chain_splits(ggml_backend_t sycl_backend, ggml_tensor * base, int64_t n_blocks) {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), &ggml_backend_free);
    require(cpu != nullptr, "CPU backend init failed");

    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead() + 4096, nullptr,
                                /*no_alloc*/ true };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), &ggml_free);
    require(ctx != nullptr, "ggml_init failed");
    const int64_t cols    = base->ne[0];
    const int64_t rows    = n_blocks * 8;
    ggml_tensor * hidden  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, cols, rows);
    ggml_tensor * dynamic = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2 * kernel * cols / group_size, rows);
    ggml_set_input(hidden);
    ggml_set_input(dynamic);
    const dflash_conv_graph built =
        dflash_conv_build(ctx.get(), hidden, dynamic, base, 0, n_blocks, group_size, DFLASH_CONV_WHOLE);
    ggml_set_output(built.result);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, built.result);

    ggml_backend_t backends[] = { sycl_backend, cpu.get() };

    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
        ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false), &ggml_backend_sched_free);
    require(sched != nullptr, "ggml_backend_sched_new failed");
    ggml_backend_sched_set_tensor_backend(sched.get(), hidden, sycl_backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), dynamic, sycl_backend);
    require(ggml_backend_sched_alloc_graph(sched.get(), gf), "ggml_backend_sched_alloc_graph failed");

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * const node = ggml_graph_node(gf, i);
        if (ggml_backend_sched_get_tensor_backend(sched.get(), node) != sycl_backend) {
            std::fprintf(stderr, "  not on the SYCL backend: %s %s\n", ggml_op_name(node->op), node->name);
        }
    }
    return ggml_backend_sched_get_n_splits(sched.get());
}

// The chain as a check batch: the backend records the graph and replays it. Returns the number of failed checks.
int check_recorded(ggml_tensor * base, int64_t n_blocks, int64_t block, bool masked) {
    // a backend of its own, so the warm-up and the recording do not depend on what ran before
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_sycl_init(0), &ggml_backend_free);
    require(backend != nullptr, "SYCL backend init failed");
    ggml_backend_reg_t reg  = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
    using set_check_batch_t = void (*)(ggml_backend_t, bool);
    auto set_check_batch    = reinterpret_cast<set_check_batch_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_set_check_batch"));
    require(set_check_batch != nullptr, "the backend has no ggml_backend_sycl_set_check_batch");

    const int64_t cols = base->ne[0];
    const int64_t rows = n_blocks * block;
    chain_graph   ref(backend.get(), base, n_blocks, block, 0, READER_NONE, DFLASH_CONV_SECOND_READER_WALL);
    chain_graph   fused(backend.get(), base, n_blocks, block, 0, READER_NONE, DFLASH_CONV_WHOLE);

    xorshift g;
    g.s += 1;
    uint64_t walked[4] = {};
    size_t   bad       = 0;
    for (int run = 0; run < 4; ++run) {
        const inputs in     = { "recorded", values(g, size_t(cols * rows), 0),
                                values(g, size_t(2 * kernel * cols / group_size * rows), 0), values(g, size_t(cols), 0) };
        const auto   want   = ref.run(backend.get(), in);
        const totals before = totals::now();
        set_check_batch(backend.get(), true);
        const auto got = fused.run(backend.get(), in);
        set_check_batch(backend.get(), false);
        const totals after = totals::now();
        walked[run]        = after.fused - before.fused;
        size_t first       = 0;
        bad += differing(got, want, first) + (after.declined - before.declined);
    }
    const uint64_t total = walked[0] + walked[1] + walked[2] + walked[3];
    const bool     ok    = bad == 0 && (masked ? total == 0 : total >= 1 && walked[2] == 0 && walked[3] == 0);
    std::fprintf(stderr, "recorded: cols %4lld blocks %lld x %2lld: differ=%zu walks %d %d %d %d%s\n", (long long) cols,
                 (long long) n_blocks, (long long) block, bad, (int) walked[0], (int) walked[1], (int) walked[2],
                 (int) walked[3], ok ? "" : "  FAIL");
    return ok ? 0 : 1;
}

// the backend's log lines that name this site, by kind
struct site_log {
    int active   = 0;
    int declined = 0;

    static void take(ggml_log_level level, const char * text, void * self) {
        auto * log = static_cast<site_log *>(self);
        if (level == GGML_LOG_LEVEL_WARN && std::strstr(text, "dflash grouped convolution")) {
            log->active += std::strstr(text, "path active") != nullptr;
            log->declined += std::strstr(text, "declined") != nullptr;
        }
        std::fputs(text, stderr);
    }
};

}  // namespace

int main() {
    try {
        if (ggml_backend_sycl_get_device_count() < 1) {
            std::fprintf(stderr, "SKIP: no usable SYCL device\n");
            return LLAMA_TEST_EXIT_SKIP;
        }
        const char * mask   = std::getenv("GGML_SYCL_FUSION_MASK");
        const bool   masked = mask && (std::strtoul(mask, nullptr, 0) & (1ul << 11)) == 0;
        site_log     log;
        ggml_log_set(site_log::take, &log);
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_sycl_init(0),
                                                                            &ggml_backend_free);
        require(backend != nullptr, "SYCL backend init failed");

        int early = check_pad(backend.get());
        {
            weight base(backend.get(), 64);
            for (const int64_t n_blocks : { int64_t(2), int64_t(4) }) {
                const int splits = chain_splits(backend.get(), base.t, n_blocks);
                std::fprintf(stderr, "a chain of %lld blocks: %d split(s)\n", (long long) n_blocks, splits);
                early += splits != 1;
            }
        }
        if (early != 0) {
            std::fprintf(stderr, "FAIL: %d PAD or split checks\n", early);
            return 1;
        }

        const struct {
            int64_t n_blocks, block;
        } shapes[] = {
            { 1, 1  },
            { 1, 2  },
            { 1, 16 },
            { 2, 8  },
            { 2, 16 },
            { 3, 1  }
        };

        int failed = 0;
        int cases  = 0;
        for (const int64_t cols : { int64_t(64), int64_t(6656) }) {
            weight base(backend.get(), cols);
            for (const auto & shape : shapes) {
                const int64_t rows = shape.n_blocks * shape.block;

                xorshift g;
                inputs   sets[3];
                int      kind = 0;
                for (const char * name : { "random", "signed zeros", "magnitudes" }) {
                    sets[kind] = { name, values(g, size_t(cols * rows), kind),
                                   values(g, size_t(2 * kernel * cols / group_size * rows), kind),
                                   values(g, size_t(cols), kind) };
                    ++kind;
                }

                for (int side = 0; side < 2; ++side) {
                    for (const reader after : { READER_NONE, READER_RMS_NORM, READER_ROW_ADD }) {
                        ++cases;
                        chain_graph ref(backend.get(), base.t, shape.n_blocks, shape.block, side, after,
                                        DFLASH_CONV_SECOND_READER_WALL);
                        // the ops in the operand order the builder had before: the match does not take it
                        chain_graph old(backend.get(), base.t, shape.n_blocks, shape.block, side, after,
                                        DFLASH_CONV_WEIGHT_FIRST);
                        chain_graph fused(backend.get(), base.t, shape.n_blocks, shape.block, side, after,
                                          DFLASH_CONV_WHOLE);
                        // the walk runs a one-row MUL and the ADD that reads it as one fused multiply-add
                        const bool  declines = after == READER_ROW_ADD && rows == 1;

                        std::vector<float> want[3];
                        size_t             order_bad  = 0;
                        const totals       before_ref = totals::now();
                        for (int s = 0; s < 3; ++s) {
                            want[s]      = ref.run(backend.get(), sets[s]);
                            size_t first = 0;
                            order_bad += differing(old.run(backend.get(), sets[s]), want[s], first);
                        }
                        const totals before_fused = totals::now();
                        size_t       bad          = 0;
                        for (int s = 0; s < 3; ++s) {
                            const auto got   = fused.run(backend.get(), sets[s]);
                            size_t     first = 0;
                            const auto n     = differing(got, want[s], first);
                            if (n != 0 && bad == 0) {
                                std::fprintf(stderr, "  %s: element %zu: one launch %.9g, ops %.9g\n", sets[s].name,
                                             first, got[first], want[s][first]);
                            }
                            bad += n;
                        }
                        const totals after_fused = totals::now();

                        const bool ref_ran_ops =
                            before_fused.fused == before_ref.fused && before_fused.declined == before_ref.declined;
                        // three runs, and each either ran the site or declined it
                        const uint64_t want_fused    = masked || declines ? 0 : 3;
                        const uint64_t want_declined = !masked && declines ? 3 : 0;
                        const bool     site_ran      = after_fused.fused - before_fused.fused == want_fused &&
                                              after_fused.declined - before_fused.declined == want_declined;

                        // Negative control: another coefficient for tap 0 of group 0, row 0, on this side.
                        bool control = true;
                        if (!declines) {
                            inputs wrong = sets[0];
                            wrong.dynamic[size_t(side * kernel * cols / group_size)] += 1.0f;
                            size_t first = 0;
                            control      = differing(fused.run(backend.get(), wrong), want[0], first) != 0;
                        }

                        const bool ok = bad == 0 && order_bad == 0 && ref_ran_ops && site_ran && control;
                        if (!ok) {
                            ++failed;
                        }
                        const char * const arm = masked ? "ops" : declines ? "declined" : "one launch";
                        std::fprintf(
                            stderr,
                            "cols %4lld blocks %lld x %2lld side %d %-8s: %s differ=%zu operand_order_differ=%zu"
                            "%s%s%s\n",
                            (long long) cols, (long long) shape.n_blocks, (long long) shape.block, side,
                            reader_names[after], arm, bad, order_bad,
                            ref_ran_ops ? "" : "  FAIL: the reference ran the site",
                            site_ran ? "" : "  FAIL: the site did not run as expected",
                            control ? "" : "  FAIL: a changed coefficient changed nothing");
                    }
                }
            }
        }

        {
            weight base(backend.get(), 6656);
            failed += check_recorded(base.t, 1, 16, masked);
            failed += check_recorded(base.t, 2, 8, masked);
            cases += 2;
        }

        ggml_log_set(nullptr, nullptr);
        if (log.active != (masked ? 0 : 1) || log.declined != 0) {
            std::fprintf(stderr, "FAIL: WARN lines of the site: %d path active (want %d), %d declined (want 0)\n",
                         log.active, masked ? 0 : 1, log.declined);
            return 1;
        }
        if (failed) {
            std::fprintf(stderr, "FAIL: %d of %d cases\n", failed, cases);
            return 1;
        }
        std::fprintf(stderr, "PASS: %d cases equal the ops in bits, controls differ\n", cases);
        return 0;
    } catch (const std::exception & e) {  // a sycl::exception is a std::exception: a device failure is a failure
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
