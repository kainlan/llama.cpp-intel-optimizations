// C7h-3 (zhcn): the plan-override guard and the weight stand-ins of a load-time measure. Header-only
// over src/llama-load-measure.h; no device and no model. The measure that uses them is
// test-measure-context's (CPU) and the lead-run GPU arm's.
//
// The guard installs the backend's plan override in its constructor and clears it in its destructor, once, on
// every exit, a throw included; a missing entry point and a refused install each leave it uninstalled with
// a name and never call clear. The stand-ins are size-0 weight buffers set on the tensors that have none
// and removed again, leaving a tensor that already had a buffer alone.
//
// It also runs the late-check fold (every answer of the backend lands in its own list: NOT_RECORDED is
// never a pass), the one refusal text, and the measure's context shape, which is tied to the auto-ubatch
// ladder's bottom rung. And the quiet log scope a measure-only context holds: it drops every line below
// ERROR on its own thread, nests, ends with its owner, and leaves other threads alone.

#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-impl.h"
#include "../src/llama-load-measure.h"
#include "../src/llama-sycl-expert-names.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static int n_failed = 0;

#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            n_failed++;                                                       \
            fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                                     \
            fprintf(stderr, "\n");                                            \
        }                                                                     \
    } while (0)

static int                          g_installs   = 0;
static int                          g_clears     = 0;
static uint64_t                     g_txn        = 0;
static enum ggml_sycl_measure_stage g_stage      = GGML_SYCL_MEASURE_STAGE_PROBE;
static bool                         g_install_ok = true;
static const ggml_sycl_measure_kv_shape * g_kv_shape   = nullptr;

static bool fake_install(uint64_t                           load_txn,
                         enum ggml_sycl_measure_stage       stage,
                         const ggml_sycl_measure_kv_shape * kv_shape) {
    g_installs++;
    g_txn      = load_txn;
    g_stage    = stage;
    g_kv_shape = kv_shape;
    return g_install_ok;
}

static void fake_clear() {
    g_clears++;
}

static bool g_staged_ok   = true;
static int  g_staged_asks = 0;

static bool fake_staged(uint64_t load_txn, enum ggml_sycl_measure_stage stage) {
    g_staged_asks++;
    g_txn   = load_txn;
    g_stage = stage;
    return g_staged_ok;
}

static void reset_fakes(bool install_ok) {
    g_installs   = 0;
    g_clears     = 0;
    g_txn        = 0;
    g_stage      = GGML_SYCL_MEASURE_STAGE_PROBE;
    g_install_ok = install_ok;
}

static void test_guard() {
    const ggml_sycl_measure_kv_shape shape = { 4096, 512, 1, false, false, GGML_TYPE_F16, GGML_TYPE_F16 };

    // installed: the entry sees the load, the stage and the KV shape, and the destructor clears once
    reset_fakes(true);
    {
        llama_measure_plan_override guard({ &fake_install, &fake_clear }, 42, GGML_SYCL_MEASURE_STAGE_CANDIDATE_B,
                                          &shape);
        CHECK(guard.installed(), "the override did not install");
        CHECK(guard.failure() == nullptr, "an installed guard names a failure");
        CHECK(g_installs == 1 && g_txn == 42 && g_stage == GGML_SYCL_MEASURE_STAGE_CANDIDATE_B,
              "install saw txn %llu stage %d", (unsigned long long) g_txn, (int) g_stage);
        CHECK(g_kv_shape == &shape, "install did not see the measure's KV shape");
        CHECK(g_clears == 0, "cleared while still held");
    }
    CHECK(g_clears == 1, "the destructor cleared %d times", g_clears);

    // a throw through the scope clears once
    reset_fakes(true);
    try {
        llama_measure_plan_override guard({ &fake_install, &fake_clear }, 7, GGML_SYCL_MEASURE_STAGE_PROBE, &shape);
        throw std::runtime_error("unwind");
    } catch (const std::runtime_error &) {
    }
    CHECK(g_installs == 1 && g_clears == 1, "unwind: %d installs, %d clears", g_installs, g_clears);

    // a refused install (a nest, or no plan staged) names itself and never clears
    reset_fakes(false);
    {
        llama_measure_plan_override guard({ &fake_install, &fake_clear }, 1, GGML_SYCL_MEASURE_STAGE_PROBE, &shape);
        CHECK(!guard.installed(), "a refused install reads as installed");
        CHECK(guard.failure() != nullptr && std::strcmp(guard.failure(), "plan override refused") == 0,
              "the refusal is named %s", guard.failure() ? guard.failure() : "(null)");
    }
    CHECK(g_installs == 1 && g_clears == 0, "refused: %d installs, %d clears", g_installs, g_clears);

    // a missing entry point installs nothing, names itself and never calls the other
    for (int which = 0; which < 3; which++) {
        reset_fakes(true);
        llama_measure_override_procs procs = { which == 0 ? nullptr : &fake_install,
                                               which == 1 ? nullptr : &fake_clear };
        if (which == 2) {
            procs = { nullptr, nullptr };
        }
        {
            llama_measure_plan_override guard(procs, 1, GGML_SYCL_MEASURE_STAGE_PROBE, &shape);
            CHECK(!guard.installed(), "case %d: installed with a missing proc", which);
            CHECK(guard.failure() != nullptr && std::strcmp(guard.failure(), "plan override proc missing") == 0,
                  "case %d: the refusal is named %s", which, guard.failure() ? guard.failure() : "(null)");
        }
        CHECK(g_installs == 0 && g_clears == 0, "case %d: %d installs, %d clears", which, g_installs, g_clears);
    }
}

// A load with no plan staged at a stage is not measured there: the reason is named and the install is never asked,
// because its refusal would fail a load that has a placement. A backend without the query leaves the install to answer.
static void test_plan_absent() {
    reset_fakes(true);
    g_staged_ok   = false;
    g_staged_asks = 0;

    const llama_measure_override_procs procs = { &fake_install, &fake_clear, &fake_staged };
    const char *                       why   = llama_load_measure_plan_absent(procs, 7, GGML_SYCL_MEASURE_STAGE_PROBE);
    CHECK(why != nullptr && std::strstr(why, "no placement plan") != nullptr, "absent plan not named: %s",
          why ? why : "(null)");
    CHECK(g_staged_asks == 1 && g_txn == 7 && g_stage == GGML_SYCL_MEASURE_STAGE_PROBE,
          "the query did not see the load and the stage");
    CHECK(g_installs == 0, "the query installed an override");

    g_staged_ok = true;
    CHECK(llama_load_measure_plan_absent(procs, 7, GGML_SYCL_MEASURE_STAGE_CANDIDATE_C) == nullptr,
          "a staged plan was read as absent");
    // reset_fakes leaves g_stage at PROBE, so only a stage other than PROBE shows the query was passed the stage
    CHECK(g_staged_asks == 2 && g_stage == GGML_SYCL_MEASURE_STAGE_CANDIDATE_C, "the query did not see the stage");

    const llama_measure_override_procs no_query = { &fake_install, &fake_clear };
    CHECK(llama_load_measure_plan_absent(no_query, 7, GGML_SYCL_MEASURE_STAGE_PROBE) == nullptr,
          "a backend without the query was read as having no plan");
}

static ggml_context * new_ctx() {
    ggml_init_params ip = { 16 * 1024, nullptr, /*no_alloc =*/true };
    return ggml_init(ip);
}

static void test_dummies() {
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

    ggml_context * wctx = new_ctx();
    ggml_tensor *  a    = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, 16);
    ggml_tensor *  b    = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, 32);

    // a tensor that already lives in a real buffer is left alone, in and out of the scope
    ggml_context *        rctx = new_ctx();
    ggml_tensor *         r    = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, 8);
    ggml_backend_buffer_t real = ggml_backend_alloc_ctx_tensors_from_buft(rctx, buft);
    CHECK(real != nullptr && r->buffer == real, "the control tensor has no real buffer");

    const size_t live_before = ggml_backend_test_live_buffer_count();
    {
        const std::vector<llama_measure_dummy_entry> entries = {
            { buft,    wctx    },
            { buft,    rctx    },
            { nullptr, wctx    },
            { buft,    nullptr }
        };
        llama_measure_dummy_scope scope(entries);
        CHECK(!scope.failed(), "the stand-in buffer was refused");
        CHECK(scope.n_buffers() == 2, "%zu stand-in buffers", scope.n_buffers());
        CHECK(a->buffer != nullptr && a->buffer == b->buffer, "the tensors without a buffer got no shared stand-in");
        CHECK(a->buffer != nullptr && ggml_backend_buffer_get_usage(a->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
              "the stand-in is not marked as weights");
        CHECK(ggml_backend_buffer_get_size(a->buffer) == 0, "the stand-in is not size 0");
        CHECK(r->buffer == real, "the tensor with a real buffer was rewritten");
        CHECK(ggml_backend_test_live_buffer_count() == live_before + 2, "live buffers %zu -> %zu", live_before,
              ggml_backend_test_live_buffer_count());
    }
    CHECK(a->buffer == nullptr && b->buffer == nullptr, "a stand-in survived the scope on a tensor");
    CHECK(r->buffer == real, "the real buffer was removed by the scope");
    CHECK(ggml_backend_test_live_buffer_count() == live_before, "live buffers %zu after, %zu before",
          ggml_backend_test_live_buffer_count(), live_before);

    // an unwind through the scope restores the same way
    try {
        llama_measure_dummy_scope scope({
            { buft, wctx }
        });
        CHECK(a->buffer != nullptr, "no stand-in during the unwind arm");
        throw std::runtime_error("unwind");
    } catch (const std::runtime_error &) {
    }
    CHECK(a->buffer == nullptr && ggml_backend_test_live_buffer_count() == live_before, "unwind left a stand-in");

    ggml_backend_buffer_free(real);
    ggml_free(rctx);
    ggml_free(wctx);
}

// --- a multi-buft scope (M5) ---------------------------------------------------------------------
//
// A real model's weights sit in several buffer types at once (a device buffer per card, a pinned host one),
// and the measure's dummies must be one buffer per entry, each tensor on its own entry's. A size-0 buffer is
// made without the buffer type's allocator, so the buffer's type is the observable: it must be the type of the
// entry whose context the tensor belongs to. (ggml answers a size-0 request with a buffer on every path but a
// device that is shutting down, so the refused-buffer arm of the scope has no host test.)

static ggml_backend_buffer_type make_fake_buft(void * tag) {
    ggml_backend_buffer_type b = *ggml_backend_cpu_buffer_type();
    b.context                  = tag;
    return b;
}

static void test_dummies_multi_buft() {
    int                                          tag_a = 0, tag_b = 0;
    ggml_backend_buffer_type                     buft_a  = make_fake_buft(&tag_a);
    ggml_backend_buffer_type                     buft_b  = make_fake_buft(&tag_b);
    ggml_context *                               ca      = new_ctx();
    ggml_context *                               cb      = new_ctx();
    ggml_context *                               cc      = new_ctx();
    ggml_tensor *                                ta      = ggml_new_tensor_1d(ca, GGML_TYPE_F32, 4);
    ggml_tensor *                                tb      = ggml_new_tensor_1d(cb, GGML_TYPE_F32, 4);
    ggml_tensor *                                tc      = ggml_new_tensor_1d(cc, GGML_TYPE_F32, 4);
    const size_t                                 live0   = ggml_backend_test_live_buffer_count();
    const std::vector<llama_measure_dummy_entry> entries = {
        { &buft_a, ca },
        { &buft_b, cb },
        { &buft_a, cc }
    };

    {
        llama_measure_dummy_scope scope(entries);
        CHECK(!scope.failed(), "a stand-in was refused");
        CHECK(scope.n_buffers() == 3, "%zu buffers for three entries", scope.n_buffers());
        CHECK(ta->buffer != nullptr && tb->buffer != nullptr && tc->buffer != nullptr, "a tensor has no stand-in");
        CHECK(ta->buffer != tb->buffer && tb->buffer != tc->buffer && ta->buffer != tc->buffer,
              "two entries share one buffer");
        CHECK(ggml_backend_buffer_get_type(ta->buffer) == &buft_a &&
                  ggml_backend_buffer_get_type(tb->buffer) == &buft_b &&
                  ggml_backend_buffer_get_type(tc->buffer) == &buft_a,
              "a tensor's stand-in is not of its own entry's buffer type");
        CHECK(ggml_backend_test_live_buffer_count() == live0 + 3, "live buffers %zu",
              ggml_backend_test_live_buffer_count());
    }
    CHECK(ta->buffer == nullptr && tb->buffer == nullptr && tc->buffer == nullptr, "a stand-in survived");
    CHECK(ggml_backend_test_live_buffer_count() == live0, "live buffers %zu after, %zu before",
          ggml_backend_test_live_buffer_count(), live0);

    ggml_free(ca);
    ggml_free(cb);
    ggml_free(cc);
}

// --- the late-check fold (I2) -------------------------------------------------------------------

static std::vector<int32_t> g_late_seen;
static std::vector<int>     g_late_answers;  // indexed by device

static ggml_sycl_late_check_result fake_late_check(struct ggml_sycl_load_txn, int32_t device, uint64_t) {
    g_late_seen.push_back(device);
    return (ggml_sycl_late_check_result) g_late_answers[(size_t) device];
}

static llama_load_measure_device measured(int32_t device, bool host, size_t total) {
    llama_load_measure_device d;
    d.device = device;
    d.host   = host;
    d.total  = total;
    return d;
}

static void test_late_check_fold() {
    llama_sycl_l4_procs procs;
    procs.late_check = &fake_late_check;

    // NOT_RECORDED is its own list (a SHRINK_ADMITTED is admitted, not a miss), the host tier is skipped, nothing refuses
    g_late_seen.clear();
    g_late_answers = { GGML_SYCL_LATE_CHECK_EQUAL, GGML_SYCL_LATE_CHECK_SHRINK_ADMITTED,
                       GGML_SYCL_LATE_CHECK_NOT_RECORDED, GGML_SYCL_LATE_CHECK_EQUAL };
    {
        const std::vector<llama_load_measure_device> devs = { measured(0, false, 10), measured(1, false, 20),
                                                              measured(2, false, 30), measured(-1, true, 40),
                                                              measured(3, false, 50) };
        const llama_late_check_result r = llama_late_check_fold(procs, ggml_sycl_load_txn{ 9 }, devs, 512);
        CHECK(r.n_ubatch == 512, "the fold dropped the ubatch: %u", r.n_ubatch);
        CHECK(r.refusal.empty(), "refused: %s", r.refusal.c_str());
        CHECK(r.not_recorded == std::vector<int32_t>({ 2 }), "not_recorded has %zu entries", r.not_recorded.size());
        CHECK(r.not_recorded_bytes == std::vector<size_t>({ 30 }), "the measured term beside device 2 is not its own");
        CHECK(g_late_seen == std::vector<int32_t>({ 0, 1, 2, 3 }), "the host tier reached the backend");
    }

    // the first REFUSED ends the fold with the named text and no later device is asked
    g_late_seen.clear();
    g_late_answers = { GGML_SYCL_LATE_CHECK_EQUAL, GGML_SYCL_LATE_CHECK_REFUSED, GGML_SYCL_LATE_CHECK_EQUAL };
    {
        const std::vector<llama_load_measure_device> devs = { measured(0, false, 1), measured(1, false, 2),
                                                              measured(2, false, 3) };
        const llama_late_check_result r = llama_late_check_fold(procs, ggml_sycl_load_txn{ 9 }, devs, 512);
        CHECK(r.refusal.rfind("[LOAD-PLAN] compute-slot measure failed at late on device 1: ", 0) == 0,
              "refusal text: %s", r.refusal.c_str());
        CHECK(r.refusal.size() > 10 && r.refusal.compare(r.refusal.size() - 10, 10, " (refused)") == 0,
              "refusal tail: %s", r.refusal.c_str());
        CHECK(g_late_seen == std::vector<int32_t>({ 0, 1 }), "the fold went on past a refusal");
    }

    // a table without the late-check proc compares nothing: every device is NOT_RECORDED, none passes
    {
        llama_sycl_l4_procs                          none;
        const std::vector<llama_load_measure_device> devs = { measured(0, false, 1), measured(1, false, 2) };
        const llama_late_check_result r = llama_late_check_fold(none, ggml_sycl_load_txn{ 9 }, devs, 512);
        CHECK(r.refusal.empty() && r.not_recorded == std::vector<int32_t>({ 0, 1 }),
              "a missing proc was read as a pass");
        CHECK(r.not_recorded_bytes == std::vector<size_t>({ 1, 2 }), "the measured terms are not in device order");
    }

    // a value outside the enum is NOT_RECORDED too
    g_late_answers = { 77 };
    {
        const std::vector<llama_load_measure_device> devs = { measured(0, false, 1) };
        const llama_late_check_result r = llama_late_check_fold(procs, ggml_sycl_load_txn{ 9 }, devs, 512);
        CHECK(r.not_recorded == std::vector<int32_t>({ 0 }), "an unknown answer was read as a pass");
    }
}

// --- the admitted check (stage (b), llama.cpp-p6i0) ----------------------------------------------
//
// c(P), measured at the admitted placement, is compared per device with the probe bound C-hat measured before the pack,
// both in the reservation's units (the backend's term-bytes proc): c(P) <= C-hat is admitted and c(P) (never C-hat, and
// as the measure's raw total) is what is recorded; c(P) > C-hat refuses the load by name with both values, unless the
// KV residency moved between the two measures, which admits it with the excess named. A device the backend declined to
// reserve for is neither compared nor recorded. The host tier is skipped, as in the late fold.

static void test_measure_n_ctx() {
    CHECK(llama_load_measure_n_ctx(0, 262144) == 262144, "n_ctx 0 did not become the training context");
    CHECK(llama_load_measure_n_ctx(4096, 262144) == 4096, "the caller's n_ctx was replaced");
    // the params read the shape the reservation and the record read, so the recorded n_ctx is the one the measure
    // ran at
    CHECK(llama_load_measure_context_params(llama_load_measure_shape_resolve(0, 0, 262144)).n_ctx ==
              llama_load_measure_shape_resolve(0, 0, 262144).n_ctx,
          "the measure's n_ctx and the recorded n_ctx disagree");
}

// The context the load's measures run at is the one the caller requested from the load: the n_ctx hint, resolved and
// padded as the context pads it, or the training context when the caller requested none.
static void test_measure_requested_context() {
    CHECK(llama_load_measure_shape_resolve(8192, 0, 1048576).n_ctx == 8192, "a named context was not kept");
    CHECK(llama_load_measure_shape_resolve(8000, 0, 1048576).n_ctx == 8192,
          "the request is not padded like the context");
    CHECK(llama_load_measure_shape_resolve(LLAMA_N_CTX_HINT_DEFAULT, 0, 1048576).n_ctx == 1048576,
          "no -c did not resolve to the training context");
    CHECK(llama_load_measure_shape_resolve(0, 0, 262144).n_ctx == 262144,
          "hint 0 does not measure at the training context");
    // the default pads a training context that is not a multiple of 256, and a hint above the training context (a
    // rope-extended -c) is not clamped
    CHECK(llama_load_measure_shape_resolve(LLAMA_N_CTX_HINT_DEFAULT, 0, 40000).n_ctx == 40192,
          "no -c did not pad the training context like the context");
    CHECK(llama_load_measure_shape_resolve(2097152, 0, 1048576).n_ctx == 2097152,
          "a context above the training context was clamped");
}

// The shape a load measures its compute term at: the caller's context and micro-batch, from the two hints, with the
// training context and the ladder's bottom rung where the caller names none. One resolver, so the KV room, the
// measure and the micro-batch the backend credits the term at read one shape.
static void test_measure_shape_resolve() {
    const llama_load_measure_shape named = llama_load_measure_shape_resolve(4096, 1024, 262144);
    CHECK(named.n_ctx == 4096 && named.n_ubatch == 1024, "the caller's shape was replaced: %u %u", named.n_ctx,
          named.n_ubatch);
    const llama_load_measure_shape none = llama_load_measure_shape_resolve(0, 0, 262144);
    CHECK(none.n_ctx == 262144 && none.n_ubatch == llama_auto_ubatch_ladder[0],
          "no hint must keep the training context and the ladder's bottom rung: %u %u", none.n_ctx, none.n_ubatch);
    const llama_load_measure_shape dflt = llama_load_measure_shape_resolve(LLAMA_N_CTX_HINT_DEFAULT, 0, 262144);
    CHECK(dflt.n_ctx == 262144 && dflt.n_ubatch == llama_auto_ubatch_ladder[0],
          "the default context is the training context: %u %u", dflt.n_ctx, dflt.n_ubatch);
    CHECK(llama_load_measure_shape_resolve(4000, 0, 262144).n_ctx == 4096,
          "the measure's context is padded as the context pads it");
    CHECK(llama_load_measure_shape_resolve(512, 2048, 262144).n_ubatch == 512,
          "a micro-batch above the context is clamped to it, as llama_context clamps it");
    CHECK(llama_load_measure_shape_resolve(0, 0, 0).n_ubatch == llama_auto_ubatch_ladder[0],
          "an unknown training context never clamps the micro-batch to 0");
    // 4000 pads to 4096 at any power-of-two pad from 128 to 1024; 4100 pads to 4352 only at 256.
    CHECK(llama_load_measure_shape_resolve(4100, 0, 262144).n_ctx == 4352,
          "the measure's context is padded to 256 as the context pads it");
    // llama_context pads the training context it falls back to, with or without the default sentinel.
    const llama_load_measure_shape none_odd = llama_load_measure_shape_resolve(0, 0, 4100);
    CHECK(none_odd.n_ctx == 4352 && none_odd.n_ubatch == llama_auto_ubatch_ladder[0],
          "no hint must pad the training context: %u %u", none_odd.n_ctx, none_odd.n_ubatch);
    const llama_load_measure_shape dflt_odd = llama_load_measure_shape_resolve(LLAMA_N_CTX_HINT_DEFAULT, 0, 4100);
    CHECK(dflt_odd.n_ctx == 4352 && dflt_odd.n_ubatch == llama_auto_ubatch_ladder[0],
          "the default sentinel must pad the training context: %u %u", dflt_odd.n_ctx, dflt_odd.n_ubatch);
    // Under the default sentinel the micro-batch is clamped to the unpadded training context, as a named context's is.
    const llama_load_measure_shape dflt_short = llama_load_measure_shape_resolve(LLAMA_N_CTX_HINT_DEFAULT, 512, 300);
    CHECK(dflt_short.n_ctx == 512 && dflt_short.n_ubatch == 300,
          "the default sentinel must clamp the micro-batch to the unpadded training context: %u %u", dflt_short.n_ctx,
          dflt_short.n_ubatch);
    // llama_context clamps the micro-batch to the context before it pads the context, so the clamp reads the
    // caller's own context, not the padded one.
    const llama_load_measure_shape small = llama_load_measure_shape_resolve(300, 512, 262144);
    CHECK(small.n_ctx == 512 && small.n_ubatch == 300, "a named micro-batch is clamped to the unpadded context: %u %u",
          small.n_ctx, small.n_ubatch);
    const llama_load_measure_shape tiny = llama_load_measure_shape_resolve(100, 0, 262144);
    CHECK(tiny.n_ctx == 256 && tiny.n_ubatch == 100, "the ladder's rung is clamped to the unpadded context: %u %u",
          tiny.n_ctx, tiny.n_ubatch);
    const llama_load_measure_shape wide = llama_load_measure_shape_resolve(4000, 4096, 262144);
    CHECK(wide.n_ctx == 4096 && wide.n_ubatch == 4000,
          "a micro-batch above an unpadded context is clamped to it: %u %u", wide.n_ctx, wide.n_ubatch);
    // A rope-extended context above the training context is the caller's to name.
    const llama_load_measure_shape ext = llama_load_measure_shape_resolve(8192, 0, 4096);
    CHECK(ext.n_ctx == 8192 && ext.n_ubatch == llama_auto_ubatch_ladder[0],
          "a context above the training context is honoured: %u %u", ext.n_ctx, ext.n_ubatch);
}

// The test's stand-in for the reservation's units: each nonzero chunk rounded up to 256 B, summed. The fold must
// compare what this answers, not the raw totals; the backend's own rule is pinned by test-zone-sizing.
static bool fake_term_bytes(const uint64_t * chunks, uint32_t n, uint64_t * out) {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        sum += (chunks[i] + 255) / 256 * 256;
    }
    *out = sum;
    return true;
}

static llama_load_measure_device chunked(int32_t device, bool host, std::vector<size_t> chunks) {
    llama_load_measure_device d;
    d.device      = device;
    d.host        = host;
    d.chunk_bytes = chunks;
    d.total       = 0;
    for (size_t c : chunks) {
        d.total += c;
    }
    return d;
}

static void test_admitted_fold() {
    llama_sycl_l4_procs procs;
    procs.term_bytes = &fake_term_bytes;
    // the KV residency both measures saw, unless a case moves it (GPT-OSS on the B50: 3 device and 21 host KV layers at
    // the probe, 1 and 23 at the admitted placement, because the reserved term took KV room)
    llama_kv_residency_tally kv_probe;
    kv_probe.n_device                 = 3;
    kv_probe.n_host                   = 21;
    llama_kv_residency_tally kv_moved = kv_probe;
    kv_moved.n_device                 = 1;
    kv_moved.n_host                   = 23;

    // equal and shrink are admitted; each records c(P)'s raw total; the host tier is skipped
    {
        const std::vector<llama_load_measure_device> probe = { chunked(0, false, { 100 }), chunked(1, false, { 600 }),
                                                               chunked(-1, true, { 999 }) };
        const std::vector<llama_load_measure_device> admitted = { chunked(0, false, { 100 }),
                                                                  chunked(1, false, { 300 }),
                                                                  chunked(-1, true, { 5000 }) };
        const llama_admitted_check_result            r =
            llama_admitted_check_fold(procs, probe, {}, {}, admitted, 262144, 512, kv_probe, kv_probe);
        CHECK(r.refusal.empty(), "refused: %s", r.refusal.c_str());
        CHECK(r.terms.size() == 2, "%zu terms for two SYCL devices", r.terms.size());
        if (r.terms.size() == 2) {
            CHECK(r.terms[0].device == 0 && r.terms[0].reserved && r.terms[0].probe_term == 256 &&
                      r.terms[0].admitted_term == 256 && r.terms[0].admitted_bytes == 100,
                  "device 0's term is wrong");
            CHECK(r.terms[1].device == 1 && r.terms[1].probe_term == 768 && r.terms[1].admitted_term == 512 &&
                      r.terms[1].admitted_bytes == 300,
                  "a shrink must record c(P), not the probe bound");
        }
    }

    // the reservation's units decide, not the raw sums: 310 B fits under 512 B raw, but its two chunks occupy 768 B
    // against the 512 B reserved, so it is refused
    {
        const std::vector<llama_load_measure_device> probe    = { chunked(0, false, { 256, 256 }) };
        const std::vector<llama_load_measure_device> admitted = { chunked(0, false, { 300, 10 }) };
        const llama_admitted_check_result            r =
            llama_admitted_check_fold(procs, probe, {}, {}, admitted, 4096, 512, kv_probe, kv_probe);
        CHECK(!r.refusal.empty(), "a c(P) larger than the reservation in its own units was admitted");
        CHECK(r.refusal.find("more than the") != std::string::npos &&
                  r.refusal.find("reserved before the pack") != std::string::npos,
              "the refusal does not compare the two values: %s", r.refusal.c_str());
    }
    // and the other way: 250 B is above 200 B raw, but both occupy one 256 B grain, so it is admitted
    {
        const std::vector<llama_load_measure_device> probe    = { chunked(0, false, { 200 }) };
        const std::vector<llama_load_measure_device> admitted = { chunked(0, false, { 250 }) };
        const llama_admitted_check_result            r =
            llama_admitted_check_fold(procs, probe, {}, {}, admitted, 4096, 512, kv_probe, kv_probe);
        CHECK(r.refusal.empty(), "a c(P) equal to the reservation in its own units was refused: %s", r.refusal.c_str());
        CHECK(r.terms.size() == 1 && r.terms[0].admitted_bytes == 250, "the recorded c(P) is not the raw total");
    }

    // c(P) > C-hat refuses by its stable tag, in plain words and MiB, with the n_ctx and the ubatch the measure ran at
    {
        const size_t                                 mib      = 1024 * 1024;
        const std::vector<llama_load_measure_device> probe    = { chunked(0, false, { 100 }),
                                                                  chunked(1, false, { 512 * mib }) };
        const std::vector<llama_load_measure_device> admitted = { chunked(0, false, { 100 }),
                                                                  chunked(1, false, { 513 * mib }) };
        const llama_admitted_check_result            r =
            llama_admitted_check_fold(procs, probe, {}, {}, admitted, 262144, 512, kv_probe, kv_probe);
        CHECK(r.refusal.rfind("[LOAD-PLAN] compute-slot-exceeds-probe-bound on device 1: ", 0) == 0, "refusal text: %s",
              r.refusal.c_str());
        CHECK(r.refusal.find("the compute buffer measured at the packed placement needs 513.0 MiB, 1.0 MiB more than "
                             "the 512.0 MiB reserved before the pack, and the KV residency did not move") !=
                  std::string::npos,
              "the refusal does not say it in plain words: %s", r.refusal.c_str());
        CHECK(r.refusal.find("c(P)") == std::string::npos && r.refusal.find("C-hat") == std::string::npos,
              "the refusal is written in internal notation: %s", r.refusal.c_str());
        CHECK(r.refusal.find("n_ctx 262144") != std::string::npos && r.refusal.find("ubatch 512") != std::string::npos,
              "the refusal does not print the measure's shape: %s", r.refusal.c_str());
        CHECK(r.refusal.size() > 10 && r.refusal.compare(r.refusal.size() - 10, 10, " (refused)") == 0,
              "refusal tail: %s", r.refusal.c_str());
        CHECK(r.terms.empty(), "a refused check still hands out terms to record");
    }

    // a device measured at the admitted placement with no probe bound has nothing that bounds it: refused
    {
        const std::vector<llama_load_measure_device> probe    = { chunked(0, false, { 100 }) };
        const std::vector<llama_load_measure_device> admitted = { chunked(0, false, { 100 }),
                                                                  chunked(1, false, { 1 }) };
        const llama_admitted_check_result            r =
            llama_admitted_check_fold(procs, probe, {}, {}, admitted, 4096, 512, kv_probe, kv_probe);
        CHECK(r.refusal.rfind("[LOAD-PLAN] compute-slot-exceeds-probe-bound on device 1: ", 0) == 0,
              "a device without a probe bound was admitted: %s", r.refusal.c_str());
        CHECK(r.refusal.find("the probe measured nothing on this device to reserve room for it") != std::string::npos,
              "the refusal does not say why: %s", r.refusal.c_str());
    }

    // a device the backend declined to reserve for has no reservation to compare with: listed, not compared
    {
        const std::vector<llama_load_measure_device> probe = { chunked(0, false, { 100 }), chunked(1, false, { 100 }) };
        const std::vector<llama_load_measure_device> admitted = { chunked(0, false, { 100 }),
                                                                  chunked(1, false, { 5000 }) };
        const llama_admitted_check_result            r =
            llama_admitted_check_fold(procs, probe, { 1 }, {}, admitted, 4096, 512, kv_probe, kv_probe);
        CHECK(r.refusal.empty(), "a device with no reservation was compared and refused: %s", r.refusal.c_str());
        CHECK(r.terms.size() == 2 && r.terms[0].reserved && !r.terms[1].reserved,
              "the device with no reservation is not listed as such");
    }

    // without the reservation's units nothing can be compared: a reserved device refuses by name, an unreserved one
    // is still only listed
    {
        llama_sycl_l4_procs                          none;
        const std::vector<llama_load_measure_device> probe    = { chunked(0, false, { 100 }) };
        const std::vector<llama_load_measure_device> admitted = { chunked(0, false, { 100 }) };
        const llama_admitted_check_result            r =
            llama_admitted_check_fold(none, probe, {}, {}, admitted, 4096, 512, kv_probe, kv_probe);
        CHECK(r.refusal.find("cannot size the compute buffer in the units room is reserved in") != std::string::npos,
              "an unsized term was compared as raw bytes: %s", r.refusal.c_str());
        const llama_admitted_check_result u =
            llama_admitted_check_fold(none, probe, { 0 }, {}, admitted, 4096, 512, kv_probe, kv_probe);
        CHECK(u.refusal.empty() && u.terms.size() == 1 && !u.terms[0].reserved,
              "an unreserved device was refused for a term nobody compares");
    }

    // nothing on a SYCL device: nothing to record, nothing refused
    {
        const llama_admitted_check_result r =
            llama_admitted_check_fold(procs, {}, {}, {}, { chunked(-1, true, { 7 }) }, 4096, 512, kv_probe, kv_probe);
        CHECK(r.refusal.empty() && r.terms.empty(), "a host-only measure produced a term or a refusal");
    }
    // c(P) > C-hat with the KV residency moved between the measures is the KV-residency delta, not a planning defect:
    // admitted, with the excess in the reservation's units named on the term and c(P)'s raw total recorded; the
    // residencies both measures saw come back for the loader's WARN
    {
        const std::vector<llama_load_measure_device> probe = { chunked(0, false, { 100 }), chunked(1, false, { 512 }) };
        const std::vector<llama_load_measure_device> admitted = { chunked(0, false, { 100 }),
                                                                  chunked(1, false, { 600 }) };
        const llama_admitted_check_result            r =
            llama_admitted_check_fold(procs, probe, {}, {}, admitted, 131072, 512, kv_probe, kv_moved);
        CHECK(r.refusal.empty(), "a growth explained by the KV residency was refused: %s", r.refusal.c_str());
        CHECK(r.terms.size() == 2, "%zu terms for two SYCL devices", r.terms.size());
        if (r.terms.size() == 2) {
            CHECK(r.terms[0].kv_excess == 0, "an equal term was given an excess");
            CHECK(r.terms[1].reserved && r.terms[1].probe_term == 512 && r.terms[1].admitted_term == 768 &&
                      r.terms[1].kv_excess == 256 && r.terms[1].admitted_bytes == 600,
                  "the tolerated term does not carry its excess and c(P)'s raw total");
        }
        CHECK(r.probe_kv.n_device == 3 && r.probe_kv.n_host == 21 && r.admitted_kv.n_device == 1 &&
                  r.admitted_kv.n_host == 23,
              "the residencies the measures saw did not come back");
    }
    // a shrink with the residency moved has no excess; an unreserved device is still not compared
    {
        const std::vector<llama_load_measure_device> probe = { chunked(0, false, { 600 }), chunked(1, false, { 100 }) };
        const std::vector<llama_load_measure_device> admitted = { chunked(0, false, { 300 }),
                                                                  chunked(1, false, { 5000 }) };
        const llama_admitted_check_result            r =
            llama_admitted_check_fold(procs, probe, { 1 }, {}, admitted, 4096, 512, kv_probe, kv_moved);
        CHECK(r.refusal.empty() && r.terms.size() == 2 && r.terms[0].kv_excess == 0 && r.terms[1].kv_excess == 0 &&
                  !r.terms[1].reserved,
              "a shrink or an unreserved device was given an excess");
    }
    // a host-only move counts (a layer to the CPU), and the tolerance does not cover a device with no probe bound
    {
        llama_kv_residency_tally kv_cpu = kv_probe;
        kv_cpu.n_host -= 1;
        kv_cpu.n_cpu += 1;
        const std::vector<llama_load_measure_device> probe = { chunked(0, false, { 100 }) };
        const std::vector<llama_load_measure_device> grown = { chunked(0, false, { 300 }) };
        const llama_admitted_check_result            r_cpu =
            llama_admitted_check_fold(procs, probe, {}, {}, grown, 4096, 512, kv_probe, kv_cpu);
        CHECK(r_cpu.refusal.empty() && r_cpu.terms.size() == 1 && r_cpu.terms[0].kv_excess == 256,
              "a residency moved to the CPU was not tolerated: %s", r_cpu.refusal.c_str());
        const std::vector<llama_load_measure_device> unbound = { chunked(0, false, { 100 }), chunked(1, false, { 1 }) };
        const llama_admitted_check_result            r_unb =
            llama_admitted_check_fold(procs, probe, {}, {}, unbound, 4096, 512, kv_probe, kv_moved);
        CHECK(r_unb.refusal.find("the probe measured nothing on this device") != std::string::npos,
              "a device with no probe bound was tolerated: %s", r_unb.refusal.c_str());
    }
    // the residency is judged per device: on a two-card split the probe demoted a layer on SYCL0 and the admitted fit
    // one on SYCL1. The totals match, but SYCL1's graph moved, so its grown c(P) is the KV-residency delta, not a
    // planning defect
    {
        llama_kv_residency_tally kv_dev0;
        llama_kv_residency_tally kv_dev1;
        for (int i = 0; i < 4; ++i) {
            llama_kv_residency_count(kv_dev0, "SYCL0", i == 0);
            llama_kv_residency_count(kv_dev0, "SYCL1", false);
            llama_kv_residency_count(kv_dev1, "SYCL0", false);
            llama_kv_residency_count(kv_dev1, "SYCL1", i == 0);
        }
        llama_kv_residency_count(kv_dev0, nullptr, false);
        llama_kv_residency_count(kv_dev1, nullptr, false);
        CHECK(kv_dev0.n_device == kv_dev1.n_device && kv_dev0.n_host == kv_dev1.n_host &&
                  kv_dev0.n_cpu == kv_dev1.n_cpu && kv_dev0.n_device == 7 && kv_dev0.n_host == 1 && kv_dev0.n_cpu == 1,
              "the two tallies do not have equal totals");
        CHECK(kv_dev0.devices.size() == 2 && kv_dev0.devices[0].device == "SYCL0" && kv_dev0.devices[0].n_host == 1 &&
                  kv_dev0.devices[0].n_device == 3 && kv_dev0.devices[1].n_device == 4,
              "the per-device counts are wrong");
        const std::vector<llama_load_measure_device> probe = { chunked(0, false, { 100 }), chunked(1, false, { 512 }) };
        const std::vector<llama_load_measure_device> grown = { chunked(0, false, { 100 }), chunked(1, false, { 600 }) };
        const llama_admitted_check_result            r =
            llama_admitted_check_fold(procs, probe, {}, {}, grown, 4096, 512, kv_dev0, kv_dev1);
        CHECK(r.refusal.empty() && r.terms.size() == 2 && r.terms[1].kv_excess == 256,
              "a per-device residency move with equal totals was refused as a planning defect: %s", r.refusal.c_str());
        // the same per-device residency on both sides is unmoved, so the growth still refuses
        llama_kv_residency_tally kv_same;
        llama_kv_residency_merge(kv_same, kv_dev0);
        const llama_admitted_check_result r_same =
            llama_admitted_check_fold(procs, probe, {}, {}, grown, 4096, 512, kv_dev0, kv_same);
        CHECK(!r_same.refusal.empty(), "growth with an unmoved per-device residency was admitted");
    }
}

static std::vector<int32_t>  g_record_seen;
static std::vector<uint64_t> g_record_bytes;
static std::vector<uint32_t> g_record_n_ctx;
static uint64_t              g_record_txn = 0;
static bool                  g_record_ok  = true;

static bool fake_record(struct ggml_sycl_load_txn txn, int32_t device, uint64_t bytes, uint32_t n_ctx) {
    g_record_txn = txn.id;
    g_record_seen.push_back(device);
    g_record_bytes.push_back(bytes);
    g_record_n_ctx.push_back(n_ctx);
    return g_record_ok;
}

static llama_admitted_term admitted_term(int32_t device, bool reserved, size_t probe_term, size_t admitted_bytes) {
    llama_admitted_term t;
    t.device         = device;
    t.reserved       = reserved;
    t.probe_term     = probe_term;
    t.admitted_term  = admitted_bytes;
    t.admitted_bytes = admitted_bytes;
    return t;
}

static void test_admitted_record() {
    llama_admitted_check_result admitted;
    admitted.terms = { admitted_term(0, true, 100, 90), admitted_term(1, true, 200, 200),
                       admitted_term(2, false, 300, 300) };

    llama_sycl_l4_procs procs;
    procs.record_term = &fake_record;

    // each reserved device records c(P) at the measure's n_ctx, never the probe bound and never n_ctx 0; a device
    // with no reservation records nothing
    g_record_seen.clear();
    g_record_bytes.clear();
    g_record_n_ctx.clear();
    g_record_ok = true;
    CHECK(llama_admitted_record(procs, ggml_sycl_load_txn{ 7 }, admitted, 262144) == 2, "not every term recorded");
    CHECK(g_record_txn == 7, "the record went to transaction %llu", (unsigned long long) g_record_txn);
    CHECK(g_record_seen == std::vector<int32_t>({ 0, 1 }), "the record visited the wrong devices");
    CHECK(g_record_bytes == std::vector<uint64_t>({ 90, 200 }), "the record carried the probe bound, not c(P)");
    CHECK(g_record_n_ctx == std::vector<uint32_t>({ 262144, 262144 }), "the record carried the wrong n_ctx");

    // a record the backend refuses is counted as not recorded (the late check then says NOT_RECORDED)
    g_record_ok = false;
    CHECK(llama_admitted_record(procs, ggml_sycl_load_txn{ 7 }, admitted, 262144) == 0, "a refused record was counted");

    // a table without the record proc records nothing, and says so by its count
    llama_sycl_l4_procs none;
    CHECK(llama_admitted_record(none, ggml_sycl_load_txn{ 7 }, admitted, 262144) == 0,
          "a missing proc was counted as a record");
}

// The KV shape the override's re-fit sizes for is the measure context's own: every field from the params the
// measure builds the context with (llama.cpp-p6i0).
// --- the probe's reservations (stage (a), llama.cpp-p6i0) ------------------------------------------
//
// Each measured SYCL device reserves the context memory the measure placed on its plain buffer type (the recurrent
// state) BEFORE its compute term: the real context allocates that memory RUNTIME-first before the compute buffer, so
// a compute reservation it was not counted beside does not hold the buffer (Qwen3.8 on the B70: the 112.6 MiB state
// took the room of the 512 MiB chunk, which landed raw). A device with no such memory reserves no state; a declined
// state is a declined device, and its compute term is not offered; the host tier reserves nothing.

static std::vector<std::string> g_reserve_seq;
static std::vector<int32_t>     g_reserve_decline_state;
static std::vector<int32_t>     g_reserve_decline_compute;

static bool fake_reserve_compute(struct ggml_sycl_load_txn,
                                 int32_t          device,
                                 const uint64_t * chunks,
                                 uint32_t         n,
                                 uint32_t         n_ctx,
                                 uint32_t         n_contexts,
                                 uint64_t         nextn_bytes) {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        sum += chunks[i];
    }
    g_reserve_seq.push_back("compute " + std::to_string(device) + " " + std::to_string(sum) + " " +
                            std::to_string(n_ctx) + " x" + std::to_string(n_contexts) +
                            (nextn_bytes != 0 ? " nextn " + std::to_string(nextn_bytes) : ""));
    return std::find(g_reserve_decline_compute.begin(), g_reserve_decline_compute.end(), device) ==
           g_reserve_decline_compute.end();
}

static bool fake_reserve_state(struct ggml_sycl_load_txn txn, int32_t device, uint64_t bytes) {
    g_reserve_seq.push_back("state " + std::to_string(device) + " " + std::to_string(bytes) + " txn " +
                            std::to_string(txn.id));
    return std::find(g_reserve_decline_state.begin(), g_reserve_decline_state.end(), device) ==
           g_reserve_decline_state.end();
}

static llama_load_measure_device with_state(llama_load_measure_device d, size_t state_bytes) {
    d.state_bytes = state_bytes;
    return d;
}

static void test_probe_reserve() {
    llama_sycl_l4_procs procs;
    procs.reserve_term  = &fake_reserve_compute;
    procs.reserve_state = &fake_reserve_state;

    // state first, then compute, per device and in order; a device with no state reserves only its compute term;
    // the host tier reserves nothing
    {
        g_reserve_seq.clear();
        g_reserve_decline_state.clear();
        g_reserve_decline_compute.clear();
        std::vector<llama_load_measure_device> devs = {
            with_state(chunked(0, false, { 1618052864, 536870912 }), 118038528), chunked(1, false, { 100 }),
            with_state(chunked(-1, true, { 900 }), 77)
        };
        devs[0].contexts                      = 2;  // a target and the draft of an MTP head
        const llama_load_probe_reservations r = llama_load_probe_reserve(procs, ggml_sycl_load_txn{ 5 }, devs, 262144);
        CHECK(r.compute_declined.empty(), "a device was declined");
        CHECK(r.state_reserved == std::vector<int32_t>({ 0 }), "the reserved state was not listed");
        CHECK(g_reserve_seq == std::vector<std::string>({ "state 0 118038528 txn 5", "compute 0 2154923776 262144 x2",
                                                          "compute 1 100 262144 x1" }),
              "the reservations were not state-then-compute per device: %zu call(s)", g_reserve_seq.size());
    }
    // a declined state declines the device, and its compute term is not offered
    {
        g_reserve_seq.clear();
        g_reserve_decline_state = { 0 };
        g_reserve_decline_compute.clear();
        const std::vector<llama_load_measure_device> devs = { with_state(chunked(0, false, { 200 }), 64),
                                                              with_state(chunked(1, false, { 300 }), 32) };
        const llama_load_probe_reservations r = llama_load_probe_reserve(procs, ggml_sycl_load_txn{ 5 }, devs, 4096);
        CHECK(r.compute_declined == std::vector<int32_t>({ 0 }), "a declined state did not decline its device");
        CHECK(r.state_reserved == std::vector<int32_t>({ 1 }), "a declined state was listed as reserved");
        CHECK(g_reserve_seq ==
                  std::vector<std::string>({ "state 0 64 txn 5", "state 1 32 txn 5", "compute 1 300 4096 x1" }),
              "a device whose state was declined was offered its compute term");
    }
    // a declined compute term declines the device; its state, already reserved, stays (the memory is real)
    {
        g_reserve_seq.clear();
        g_reserve_decline_state.clear();
        g_reserve_decline_compute                         = { 1 };
        const std::vector<llama_load_measure_device> devs = { with_state(chunked(1, false, { 300 }), 32) };
        const llama_load_probe_reservations r = llama_load_probe_reserve(procs, ggml_sycl_load_txn{ 5 }, devs, 4096);
        CHECK(r.compute_declined == std::vector<int32_t>({ 1 }), "a declined compute term did not decline its device");
        CHECK(r.state_reserved == std::vector<int32_t>({ 1 }), "a declined compute term dropped the reserved state");
        CHECK(g_reserve_seq.size() == 2, "the state and the compute term were not both asked");
    }
    // with no state proc a device with state is declined, never reserved as compute alone
    {
        llama_sycl_l4_procs compute_only;
        compute_only.reserve_term = &fake_reserve_compute;
        g_reserve_seq.clear();
        g_reserve_decline_state.clear();
        g_reserve_decline_compute.clear();
        const std::vector<llama_load_measure_device> devs = { with_state(chunked(0, false, { 300 }), 32) };
        const llama_load_probe_reservations          r =
            llama_load_probe_reserve(compute_only, ggml_sycl_load_txn{ 5 }, devs, 4096);
        CHECK(r.compute_declined == std::vector<int32_t>({ 0 }) && r.state_reserved.empty() && g_reserve_seq.empty(),
              "a device with state was reserved as compute alone");
    }
    g_reserve_decline_state.clear();
    g_reserve_decline_compute.clear();
}

// --- the state term in the ledger (llama.cpp-p6i0) --------------------------------------------------
//
// The recurrent state the probe reserved is recorded under its own name at the admitted stage and checked against
// itself at the late stage: never folded into c(P), so the compute check still compares compute with compute.

static std::vector<std::string> g_state_seq;
static bool                     g_state_record_ok = true;
static std::vector<int>         g_state_answers;  // indexed by device

static bool fake_record_state(struct ggml_sycl_load_txn txn, int32_t device, uint64_t bytes, uint32_t n_ctx) {
    g_state_seq.push_back("record " + std::to_string(device) + " " + std::to_string(bytes) + " " +
                          std::to_string(n_ctx) + " txn " + std::to_string(txn.id));
    return g_state_record_ok;
}

static ggml_sycl_late_check_result fake_late_check_state(struct ggml_sycl_load_txn, int32_t device, uint64_t bytes) {
    g_state_seq.push_back("check " + std::to_string(device) + " " + std::to_string(bytes));
    return (ggml_sycl_late_check_result) g_state_answers[(size_t) device];
}

static ggml_sycl_late_check_result fake_late_check_equal(struct ggml_sycl_load_txn, int32_t, uint64_t) {
    return GGML_SYCL_LATE_CHECK_EQUAL;
}

static void test_state_terms() {
    // the admitted fold carries the probe's state, the one the reservation holds, not the admitted measure's
    {
        llama_sycl_l4_procs procs;
        procs.term_bytes                                      = &fake_term_bytes;
        const std::vector<llama_load_measure_device> probe    = { with_state(chunked(0, false, { 1000 }), 500),
                                                                  with_state(chunked(1, false, { 1000 }), 300) };
        const std::vector<llama_load_measure_device> admitted = { with_state(chunked(0, false, { 900 }), 400),
                                                                  with_state(chunked(1, false, { 900 }), 300) };
        const llama_admitted_check_result            r =
            llama_admitted_check_fold(procs, probe, { 1 }, { 1 }, admitted, 4096, 512, {}, {});
        CHECK(r.refusal.empty() && r.terms.size() == 2, "the fold refused: %s", r.refusal.c_str());
        CHECK(r.terms.size() == 2 && r.terms[0].state_bytes == 500, "the term does not carry the probe's state");
        CHECK(r.terms.size() == 2 && !r.terms[0].state_reserved, "a state not listed as reserved was marked reserved");
        CHECK(r.terms.size() == 2 && r.terms[1].state_bytes == 300 && !r.terms[1].reserved && r.terms[1].state_reserved,
              "a reserved state beside a declined compute term was not marked reserved apart from it");
    }

    // each reserved device with state records it under the state term at the measure's n_ctx; a device with no state
    // or no reservation records nothing, and each term says whether its state was recorded
    {
        llama_sycl_l4_procs procs;
        procs.record_state = &fake_record_state;
        llama_admitted_check_result admitted;
        admitted.terms                   = { admitted_term(0, true, 100, 90), admitted_term(1, true, 200, 200),
                                             admitted_term(2, false, 300, 300), admitted_term(3, false, 400, 400),
                                             admitted_term(4, true, 500, 500) };
        admitted.terms[0].state_bytes    = 118038528;
        admitted.terms[0].state_reserved = true;
        admitted.terms[2].state_bytes    = 77;  // its state was declined too: the device was declined whole
        admitted.terms[3].state_bytes    = 55;  // its compute term was declined, its state reserved
        admitted.terms[3].state_reserved = true;
        admitted.terms[4].state_bytes    = 33;  // its compute term reserved, its state not: the state is not recorded
        g_state_seq.clear();
        g_state_record_ok = true;
        CHECK(llama_admitted_record_state(procs, ggml_sycl_load_txn{ 7 }, admitted, 262144) == 2,
              "not exactly two states recorded");
        CHECK(
            g_state_seq == std::vector<std::string>({ "record 0 118038528 262144 txn 7", "record 3 55 262144 txn 7" }),
            "the state record visited the wrong devices or carried the wrong bytes: %zu call(s)", g_state_seq.size());
        CHECK(admitted.terms[0].state_recorded && !admitted.terms[1].state_recorded &&
                  !admitted.terms[2].state_recorded && admitted.terms[3].state_recorded &&
                  !admitted.terms[4].state_recorded,
              "the recorded flags are wrong");
        g_state_record_ok                = false;
        admitted.terms[0].state_recorded = false;
        CHECK(llama_admitted_record_state(procs, ggml_sycl_load_txn{ 7 }, admitted, 262144) == 0 &&
                  !admitted.terms[0].state_recorded,
              "a refused state record was counted");
        llama_sycl_l4_procs none;
        CHECK(llama_admitted_record_state(none, ggml_sycl_load_txn{ 7 }, admitted, 262144) == 0,
              "a missing proc was counted as a state record");
        g_state_record_ok = true;
    }

    // the late fold checks each SYCL device's state against the state term, with the state bytes, never the compute
    // total; a device with no state is not asked, the host tier is not asked, and a NOT_RECORDED state is listed on
    // its own
    {
        llama_sycl_l4_procs procs;
        procs.late_check       = &fake_late_check_equal;
        procs.late_check_state = &fake_late_check_state;
        g_state_seq.clear();
        g_state_answers = { GGML_SYCL_LATE_CHECK_EQUAL, GGML_SYCL_LATE_CHECK_EQUAL, GGML_SYCL_LATE_CHECK_NOT_RECORDED,
                            GGML_SYCL_LATE_CHECK_SHRINK_ADMITTED };
        const std::vector<llama_load_measure_device> devs = {
            with_state(measured(0, false, 10), 100), measured(1, false, 20), with_state(measured(2, false, 30), 50),
            with_state(measured(-1, true, 40), 9), with_state(measured(3, false, 60), 70)
        };
        const llama_late_check_result r = llama_late_check_fold(procs, ggml_sycl_load_txn{ 9 }, devs, 512);
        CHECK(r.refusal.empty(), "refused: %s", r.refusal.c_str());
        CHECK(g_state_seq == std::vector<std::string>({ "check 0 100", "check 2 50", "check 3 70" }),
              "the state checks visited the wrong devices or carried the wrong bytes: %zu call(s)", g_state_seq.size());
        CHECK(r.not_recorded.empty(), "a state miss was listed as a compute miss");
        CHECK(r.state_not_recorded == std::vector<int32_t>({ 2 }) &&
                  r.state_not_recorded_bytes == std::vector<size_t>({ 50 }),
              "the state miss is not listed with its measured state");
    }

    // a state above its record refuses the load by name; the compute check of the same device passed
    {
        llama_sycl_l4_procs procs;
        procs.late_check       = &fake_late_check_equal;
        procs.late_check_state = &fake_late_check_state;
        g_state_seq.clear();
        g_state_answers = { GGML_SYCL_LATE_CHECK_EQUAL, GGML_SYCL_LATE_CHECK_REFUSED, GGML_SYCL_LATE_CHECK_EQUAL };
        const std::vector<llama_load_measure_device> devs = { with_state(measured(0, false, 1), 5),
                                                              with_state(measured(1, false, 2), 6),
                                                              with_state(measured(2, false, 3), 7) };
        const llama_late_check_result r = llama_late_check_fold(procs, ggml_sycl_load_txn{ 9 }, devs, 512);
        CHECK(r.refusal ==
                  "[LOAD-PLAN] compute-slot measure failed at late on device 1: the final placement needs more "
                  "recurrent state than the reserved state term (refused)",
              "state refusal text: %s", r.refusal.c_str());
        CHECK(g_state_seq.size() == 2, "the fold went on past a state refusal");
    }

    // a table without the state check compares no state: a device with state is listed, never passed
    {
        llama_sycl_l4_procs procs;
        procs.late_check                                  = &fake_late_check_equal;
        const std::vector<llama_load_measure_device> devs = { with_state(measured(0, false, 1), 5) };
        const llama_late_check_result r = llama_late_check_fold(procs, ggml_sycl_load_txn{ 9 }, devs, 512);
        CHECK(r.refusal.empty() && r.state_not_recorded == std::vector<int32_t>({ 0 }),
              "a missing state proc was read as a pass");
    }

    // the loader's WARN for a state nothing was compared with
    const std::string t = llama_late_check_state_not_recorded_text(2, 118038528);
    CHECK(t == "[LOAD-PLAN] late state check on device 2: no state term was recorded for this load, nothing was "
               "compared (measured state 112.6 MiB on device 2; it is allocated in the RUNTIME zone unplanned)",
          "the state text: %s", t.c_str());
}

static void test_measure_kv_shape() {
    for (uint32_t n_ctx : { 0u, 4096u }) {
        llama_context_params params =
            llama_load_measure_context_params(llama_load_measure_shape_resolve(n_ctx, 0, 262144));
        params.n_seq_max                       = 3;
        params.kv_unified                      = true;
        params.swa_full                        = true;
        params.type_k                          = GGML_TYPE_NVFP4;
        params.type_v                          = GGML_TYPE_F16;
        const ggml_sycl_measure_kv_shape shape = llama_load_measure_kv_shape(params);
        CHECK(shape.n_ctx == params.n_ctx && shape.n_ubatch == params.n_ubatch && shape.n_seq_max == 3 &&
                  shape.kv_unified && shape.swa_full && shape.type_k == GGML_TYPE_NVFP4 &&
                  shape.type_v == GGML_TYPE_F16,
              "n_ctx %u: the shape is %u/%u/%u/%d/%d", n_ctx, shape.n_ctx, shape.n_ubatch, shape.n_seq_max,
              (int) shape.kv_unified, (int) shape.swa_full);
    }
    const ggml_sycl_measure_kv_shape d =
        llama_load_measure_kv_shape(llama_load_measure_context_params(llama_load_measure_shape_resolve(0, 0, 262144)));
    CHECK(d.n_ctx == 262144 && !d.kv_unified == !llama_context_default_params().kv_unified &&
              !d.swa_full == !llama_context_default_params().swa_full,
          "the default shape is %u/%d/%d", d.n_ctx, (int) d.kv_unified, (int) d.swa_full);
}

// The measure context takes the KV type the caller hinted, so its graphs and the KV re-fit are the real context's. A
// hint that only says "not F16" names no type, and is measured as F16.
static void test_measure_kv_type_follows_the_hint() {
    const struct {
        uint32_t  hint;
        ggml_type want;
    } cases[] = {
        { 0,                                           GGML_TYPE_F16   },
        { LLAMA_KV_HINT_NOT_F16,                       GGML_TYPE_F16   },
        { LLAMA_KV_HINT_NOT_F16 | LLAMA_KV_HINT_NVFP4, GGML_TYPE_NVFP4 },
    };

    for (const auto & c : cases) {
        const llama_load_measure_shape shape =
            llama_load_measure_shape_resolve(4096, 0, 262144, 0, LLAMA_CONTEXT_TYPE_DEFAULT, c.hint);
        const ggml_sycl_measure_kv_shape kv = llama_load_measure_kv_shape(llama_load_measure_context_params(shape));
        CHECK(kv.type_k == c.want && kv.type_v == c.want, "hint %u: the KV shape is %d/%d", c.hint, (int) kv.type_k,
              (int) kv.type_v);
    }
}

static llama_load_measure_device draft_case_device(int32_t device, size_t compute, size_t state) {
    llama_load_measure_device d;
    d.device      = device;
    d.host        = device < 0;
    d.chunk_bytes = { compute };
    d.total       = compute;
    d.cap         = 2 * compute;
    d.state_bytes = state;
    return d;
}

static void test_draft_context_counted_with_the_head_only() {
    llama_load_measure_result target;
    target.ok       = true;
    target.devices  = { draft_case_device(0, 1000, 10), draft_case_device(-1, 300, 0) };
    target.n_splits = 3;
    target.trace    = { "target" };

    std::vector<llama_load_measure_shape> asked;
    const auto                            draft_of = [&](const llama_load_measure_shape & s) {
        asked.push_back(s);
        llama_load_measure_result draft;
        draft.ok = true;
        draft.devices = { draft_case_device(0, 400, 5), draft_case_device(1, 70, 0), draft_case_device(-1, 20, 0) };
        draft.n_splits = 5;
        draft.trace    = { "draft" };
        return draft;
    };
    llama_load_measure_shape shape;
    shape.n_ctx    = 4096;
    shape.n_ubatch = 1024;
    shape.n_rs_seq = 3;

    // no head asked for, or a model with none: nothing is measured and nothing changes
    for (const auto & c : { std::make_pair(false, 1u), std::make_pair(true, 0u) }) {
        llama_load_measure_result r = target;
        llama_load_measure_count_draft(r, c.first, c.second, shape, draft_of);
        CHECK(asked.empty() && r.devices.size() == 2 && r.devices[0].total == 1000 &&
                  r.devices[0].chunk_bytes.size() == 1 && r.devices[0].contexts == 1 && r.devices[1].total == 300 &&
                  r.n_splits == 3 && r.trace.size() == 1 && r.draft_uncounted.empty(),
              "load_mtp %d, nextn %u", (int) c.first, c.second);
    }

    llama_load_measure_result r = target;
    llama_load_measure_count_draft(r, true, 1, shape, draft_of);
    CHECK(asked.size() == 1 && asked[0].n_ctx == 4096 && asked[0].n_ubatch == 1024 &&
              llama_load_measure_context_params(asked[0]).ctx_type == LLAMA_CONTEXT_TYPE_MTP,
          "the draft is measured once, at the target's shape, as an MTP context");
    CHECK(!asked.empty() && llama_load_measure_context_params(asked[0]).n_rs_seq == 0,
          "the draft context is created with no rollback sequence");
    {
        llama_load_measure_shape nvfp4  = shape;
        nvfp4.type_kv                   = GGML_TYPE_NVFP4;
        llama_load_measure_result again = target;
        asked.clear();
        llama_load_measure_count_draft(again, true, 1, nvfp4, draft_of);
        CHECK(asked.size() == 1 && llama_load_measure_context_params(asked[0]).type_k == GGML_TYPE_F16,
              "the draft context has KV types of its own, not the target's NVFP4");
    }
    CHECK(r.devices.size() == 3, "%zu devices", r.devices.size());
    if (r.devices.size() == 3) {
        const auto & d0 = r.devices[0];
        CHECK(d0.total == 1400 && d0.chunk_bytes == (std::vector<size_t>{ 1000, 400 }) && d0.state_bytes == 15 &&
                  d0.cap == 2000,
              "device 0: %zu bytes, %zu chunks, %zu state, cap %zu", d0.total, d0.chunk_bytes.size(), d0.state_bytes,
              d0.cap);
        CHECK(r.devices[1].host && r.devices[1].total == 320, "host: %zu", r.devices[1].total);
        CHECK(r.devices[2].device == 1 && r.devices[2].total == 70, "a device only the draft computes on");
        CHECK(d0.contexts == 2 && r.devices[2].contexts == 1, "device 0 carries %u context(s), device 1 %u",
              d0.contexts, r.devices[2].contexts);
        CHECK(d0.nextn_dev_bytes == 0, "no output device named, no next-n rows: %zu", d0.nextn_dev_bytes);
    }
    CHECK(r.n_splits == 5 && r.trace == (std::vector<std::string>{ "target", "draft" }), "splits %d, %zu trace lines",
          r.n_splits, r.trace.size());

    // a draft the measure cannot take keeps the target's term and says why
    r = target;
    llama_load_measure_count_draft(r, true, 1, shape, [](const llama_load_measure_shape &) {
        llama_load_measure_result draft;
        draft.refusal = "no draft";
        return draft;
    });
    CHECK(r.ok && r.devices.size() == 2 && r.devices[0].total == 1000 && r.draft_uncounted == "no draft",
          "uncounted draft: '%s'", r.draft_uncounted.c_str());

    // a counted draft puts the next-n rows on the output device only
    r = target;
    llama_load_measure_count_draft(r, true, 1, shape, draft_of, 0, 67141632);
    CHECK(r.devices.size() == 3 && r.devices[0].nextn_dev_bytes == 67141632 && r.devices[1].nextn_dev_bytes == 0 &&
              r.devices[2].nextn_dev_bytes == 0,
          "the next-n rows of a counted draft");
    // and a load of two contexts with no head plans none
    r                     = target;
    r.devices[0].contexts = 2;
    llama_load_measure_count_draft(r, false, 1, shape, draft_of, 0, 67141632);
    CHECK(r.devices[0].nextn_dev_bytes == 0, "no head asked for, yet %zu next-n bytes", r.devices[0].nextn_dev_bytes);

    // the rows are the context's batch and sequences: 8192 wide for a batch of 2048 and one sequence, the context
    // default, is the log's buffer; a named batch, context and sequence count move it
    CHECK(llama_load_measure_nextn_dev_bytes(8192, 0, 0, 262144, 64) == 67141632, "the default batch and sequence");
    CHECK(llama_load_measure_nextn_dev_bytes(8192, 4096, 4, 262144, 64) == size_t(8192) * 4100 * 4, "4096 and 4");
    CHECK(llama_load_measure_nextn_dev_bytes(8192, 4096, 1, 1024, 64) == size_t(8192) * 1025 * 4, "within n_ctx");
    CHECK(llama_load_measure_nextn_dev_bytes(1, 2, 1, 0, 64) == 64, "padded to the buffer type's alignment");
    asked.clear();

    // a target that measured nothing is not followed by a draft measure
    asked.clear();
    llama_load_measure_result failed;
    llama_load_measure_count_draft(failed, true, 1, shape, draft_of);
    CHECK(asked.empty(), "a failed target measure");
}

// The contexts a load counts per device are the ones that will be opened (llama_model_params::ctx_type_hint).
static void test_load_counts_the_contexts_that_will_be_opened() {
    struct load_case {
        const char *            name;
        enum llama_context_type hint;
        uint32_t                n_layer_nextn;
        uint32_t                contexts;
    };

    const load_case cases[] = {
        { "a draft file with a trunk and a head",             LLAMA_CONTEXT_TYPE_MTP,     1, 1 },
        { "a target with its own head and no separate draft", LLAMA_CONTEXT_TYPE_DEFAULT, 1, 2 },
        { "a draft without a head",                           LLAMA_CONTEXT_TYPE_MTP,     0, 1 },
    };
    for (const auto & c : cases) {
        std::vector<enum llama_context_type> asked;
        const auto                           measure = [&](const llama_load_measure_shape & s) {
            asked.push_back(llama_load_measure_context_params(s).ctx_type);
            llama_load_measure_result r;
            r.ok      = true;
            r.devices = { draft_case_device(0, 400, 5) };
            return r;
        };
        const llama_load_measure_shape shape = llama_load_measure_shape_resolve(4096, 512, 262144, 0, c.hint);
        llama_load_measure_result      r     = measure(shape);  // the stage's own measure
        llama_load_measure_count_draft(r, true, c.n_layer_nextn, shape, measure, 0, 128);
        CHECK(!asked.empty() && asked[0] == c.hint, "%s: the stage measures the hinted context type", c.name);
        CHECK(r.devices.size() == 1 && r.devices[0].contexts == c.contexts && asked.size() == c.contexts,
              "%s: %u context(s), %zu measure(s), want %u", c.name, r.devices[0].contexts, asked.size(), c.contexts);
        // the next-n rows are charged by a load with a head, whether or not a second context was measured
        CHECK(r.devices[0].nextn_dev_bytes == (c.n_layer_nextn != 0 ? 128u : 0u), "%s: %zu next-n bytes", c.name,
              r.devices[0].nextn_dev_bytes);
    }
}

static void test_refusal_text() {
    CHECK(llama_load_measure_refusal_text(GGML_SYCL_MEASURE_STAGE_PROBE, 2, "r") ==
              "[LOAD-PLAN] compute-slot measure failed at probe on device 2: r (refused)",
          "probe text");
    CHECK(llama_load_measure_refusal_text(GGML_SYCL_MEASURE_STAGE_CANDIDATE_B, 0, "r") ==
              "[LOAD-PLAN] compute-slot measure failed at admitted on device 0: r (refused)",
          "admitted text");
    CHECK(llama_load_measure_refusal_text(GGML_SYCL_MEASURE_STAGE_CANDIDATE_C, -1, "r") ==
              "[LOAD-PLAN] compute-slot measure failed at late on device -1: r (refused)",
          "late text");
}

// --- the measure's context shape (I3) -----------------------------------------------------------

static void test_measure_params_tie_to_the_ladder() {
    const llama_context_params p = llama_load_measure_context_params(llama_load_measure_shape_resolve(0, 0, 4096));
    CHECK(p.n_ubatch == llama_auto_ubatch_ladder[0], "n_ubatch %u, ladder bottom %u", p.n_ubatch,
          llama_auto_ubatch_ladder[0]);
    CHECK(p.n_batch >= p.n_ubatch, "n_batch %u below n_ubatch %u", p.n_batch, p.n_ubatch);
    CHECK(p.n_ctx == 4096, "n_ctx 0 did not become the training context: %u", p.n_ctx);
    CHECK(p.n_rs_seq == 0, "no hint, no rollback sequence: %u", p.n_rs_seq);
    CHECK(llama_load_measure_context_params(llama_load_measure_shape_resolve(0, 0, 4096, 3)).n_rs_seq == 3,
          "the caller's rollback sequences reach the measure context");
    CHECK(llama_load_measure_context_params(llama_load_measure_shape_resolve(1234, 0, 4096)).n_ctx == 1280,
          "the caller's n_ctx, padded as the context pads it");
    const llama_context_params wide =
        llama_load_measure_context_params(llama_load_measure_shape_resolve(4096, 2048, 262144));
    CHECK(wide.n_ctx == 4096 && wide.n_ubatch == 2048 && wide.n_batch >= 2048,
          "the measure must run at the caller's shape: %u %u %u", wide.n_ctx, wide.n_ubatch, wide.n_batch);
    // a micro-batch above the default n_batch raises the measure's n_batch with it, so the measure context does not
    // clamp the micro-batch it was given
    const llama_context_params big =
        llama_load_measure_context_params(llama_load_measure_shape_resolve(8192, 4096, 262144));
    CHECK(big.n_ubatch == 4096 && big.n_batch == 4096, "a micro-batch above n_batch: %u %u", big.n_ubatch, big.n_batch);
    for (size_t i = 1; i < llama_auto_ubatch_ladder_size; ++i) {
        CHECK(llama_auto_ubatch_ladder[i - 1] < llama_auto_ubatch_ladder[i], "ladder is not ascending at %zu", i);
    }
}

static void test_not_recorded_text() {
    // 2133928064 B is 2035.07 MiB
    const std::string t = llama_late_check_not_recorded_text(2, 512, 2133928064);
    CHECK(t.find("device 2") != std::string::npos, "the text does not name the device: %s", t.c_str());
    CHECK(t.find("ubatch 512") != std::string::npos, "the text does not carry the ubatch: %s", t.c_str());
    CHECK(t.find("nothing was compared") != std::string::npos, "the text does not say nothing was compared: %s",
          t.c_str());
    CHECK(t.find("measured compute term 2035.1 MiB on device 2)") != std::string::npos,
          "the text does not carry the measured term in MiB: %s", t.c_str());
    CHECK(llama_late_check_not_recorded_text(2, 1024, 0).find("ubatch 1024") != std::string::npos,
          "the ubatch is fixed");
    CHECK(llama_late_check_not_recorded_text(2, 512, 1024 * 1024).find("term 1.0 MiB") != std::string::npos,
          "the measured term is fixed");
}

// --- the quiet log scope -------------------------------------------------------------------------

struct log_lines {
    std::vector<std::pair<int, std::string>> seen;

    static void callback(ggml_log_level level, const char * text, void * user_data) {
        static_cast<log_lines *>(user_data)->seen.emplace_back((int) level, text);
    }
};

static void emit_all_levels() {
    LLAMA_LOG_DEBUG("d\n");
    LLAMA_LOG_INFO("i\n");
    LLAMA_LOG_WARN("w\n");
    LLAMA_LOG_ERROR("e\n");
    LLAMA_LOG_CONT("c\n");
    LLAMA_LOG("n\n");
}

static void test_quiet_scope() {
    log_lines         lines;
    ggml_log_callback old_cb   = nullptr;
    void *            old_data = nullptr;
    llama_log_get(&old_cb, &old_data);
    llama_log_set(&log_lines::callback, &lines);

    // control: with no scope every level reaches the callback
    emit_all_levels();
    CHECK(lines.seen.size() == 6, "without a scope %zu of 6 lines arrived", lines.seen.size());

    // in a scope the ERROR line does, and the continuation that follows it (it belongs to that line); the
    // continuation after the INFO line and everything else is dropped
    lines.seen.clear();
    {
        llama_log_quiet_scope scope;
        emit_all_levels();
        CHECK(lines.seen.size() == 2 && lines.seen[0].first == (int) GGML_LOG_LEVEL_ERROR &&
                  lines.seen[0].second == "e\n" && lines.seen[1].first == (int) GGML_LOG_LEVEL_CONT &&
                  lines.seen[1].second == "c\n",
              "in a scope %zu lines arrived", lines.seen.size());

        // a continuation passes only straight after an ERROR: not after a dropped line, and not once another
        // level has intervened
        lines.seen.clear();
        LLAMA_LOG_INFO("i\n");
        LLAMA_LOG_CONT("c1\n");
        CHECK(lines.seen.empty(), "a continuation of a dropped INFO line passed");
        LLAMA_LOG_ERROR("e\n");
        LLAMA_LOG_CONT("c2\n");
        LLAMA_LOG_CONT("c3\n");
        CHECK(lines.seen.size() == 3 && lines.seen[1].second == "c2\n" && lines.seen[2].second == "c3\n",
              "an ERROR's continuations: %zu lines arrived", lines.seen.size());
        lines.seen.clear();
        LLAMA_LOG_WARN("w\n");
        LLAMA_LOG_CONT("c4\n");
        CHECK(lines.seen.empty(), "a continuation after an intervening WARN passed");

        // a nested scope does not end the outer one when it closes
        {
            llama_log_quiet_scope inner;
        }
        lines.seen.clear();
        LLAMA_LOG_INFO("still quiet\n");
        CHECK(lines.seen.empty(), "the outer scope ended with the inner one");

        // another thread is not silenced
        lines.seen.clear();
        std::thread other([]() { LLAMA_LOG_WARN("other thread\n"); });
        other.join();
        CHECK(lines.seen.size() == 1 && lines.seen[0].second == "other thread\n", "another thread was silenced");
    }

    // the scope ends with its owner, and a continuation that was riding on an ERROR does not outlive it
    // as a pass in the next one
    lines.seen.clear();
    emit_all_levels();
    CHECK(lines.seen.size() == 6, "after the scope %zu of 6 lines arrived", lines.seen.size());
    {
        llama_log_quiet_scope first;
        LLAMA_LOG_ERROR("e\n");
    }
    lines.seen.clear();
    {
        llama_log_quiet_scope second;
        LLAMA_LOG_CONT("stale\n");
        CHECK(lines.seen.empty(), "a continuation passed on an ERROR from an earlier scope");
    }

    // a throw through the scope closes it
    lines.seen.clear();
    try {
        llama_log_quiet_scope scope;
        throw std::runtime_error("unwind");
    } catch (const std::runtime_error &) {
    }
    LLAMA_LOG_INFO("after the throw\n");
    CHECK(lines.seen.size() == 1, "a throw left the scope open");

    llama_log_set(old_cb, old_data);
}

// The context-init comparison of a device's real recurrent state with the load's planned state term (llama.cpp-p6i0):
// a WARN by name when the state is larger, nothing when it fits, never a refusal (the helper has no other output).
static void test_state_excess() {
    // fits: equal, smaller, and no state at all
    CHECK(llama_context_state_excess_text(0, 1, 118063104, 118063104).empty(), "an equal state warned");
    CHECK(llama_context_state_excess_text(0, 4, 118063104, 1).empty(), "a smaller state warned");
    CHECK(llama_context_state_excess_text(0, 1, 0, 0).empty(), "a device with no state warned");

    // larger: names the device, n_seq_max, both sizes and the excess
    const std::string w = llama_context_state_excess_text(1, 4, 118063104, 472252416);
    CHECK(!w.empty(), "a state four times the term did not warn");
    CHECK(w.find("[LOAD-PLAN] state term exceeded on device 1") == 0, "the WARN does not lead with its name: %s",
          w.c_str());
    CHECK(w.find("n_seq_max 4") != std::string::npos, "the WARN does not name n_seq_max: %s", w.c_str());
    CHECK(w.find("450.4 MiB of recurrent state") != std::string::npos, "the WARN does not name the real state: %s",
          w.c_str());
    CHECK(w.find("planned 112.6 MiB") != std::string::npos, "the WARN does not name the planned term: %s", w.c_str());
    CHECK(w.find("337.8 MiB excess") != std::string::npos, "the WARN does not name the excess: %s", w.c_str());
    CHECK(w.find("n_seq_max 1") != std::string::npos, "the WARN does not say what the load measured at: %s", w.c_str());
    CHECK(w.find("zone=raw") != std::string::npos, "the WARN does not name the consequence: %s", w.c_str());
    CHECK(w.find("kept as asked") != std::string::npos, "the WARN does not say the context is kept: %s", w.c_str());

    // one byte over still warns: the comparison is exact, not rounded
    CHECK(!llama_context_state_excess_text(0, 2, 1048576, 1048577).empty(), "one byte over did not warn");
    // nothing planned (the model was not measured, or the backend reserved no state term) and a real state: its own
    // line, which never blames the n_seq_max 1 measure that did not happen
    const std::string z = llama_context_state_excess_text(0, 4, 0, 1048576);
    CHECK(z.find("[LOAD-PLAN] state term not planned on device 0") == 0, "an unplanned state was not named: %s",
          z.c_str());
    CHECK(z.find("1.0 MiB of recurrent state at n_seq_max 4") != std::string::npos,
          "the unplanned line does not name the state and n_seq_max: %s", z.c_str());
    CHECK(z.find("no state term") != std::string::npos, "the unplanned line does not say none was planned: %s",
          z.c_str());
    CHECK(z.find("measured at n_seq_max 1") == std::string::npos, "the unplanned line blames the measure: %s",
          z.c_str());
    CHECK(z.find("kept as asked") != std::string::npos, "the unplanned line does not say the context is kept: %s",
          z.c_str());
    CHECK(llama_context_state_excess_text(0, 4, 0, 0).empty(), "no state and no term warned");
}

// A compute term larger than its device's total memory is refused by name, before any reservation; a term that
// fits, the host tier and a device of unknown capacity are not judged.
static void test_probe_unfundable_text() {
    const size_t              mib = 1024 * 1024;
    llama_load_measure_device big;
    big.device      = 0;
    big.chunk_bytes = { 1024 * mib, 2048 * mib, 49152 * mib, 49152 * mib, 49152 * mib };
    big.total       = 150528 * mib;
    llama_load_measure_device host;
    host.host  = true;
    host.total = 900000 * mib;

    std::vector<llama_load_device_capacity> caps;
    caps.push_back({ 0, 32656ull * mib });
    caps.push_back({ 1, 16304ull * mib });

    const std::string refused = llama_load_probe_unfundable_text({ host, big }, caps, 1048576);
    CHECK(refused.rfind("[LOAD-PLAN] load refused", 0) == 0, "no tagged refusal for a 150 GiB term on a 32 GiB device");
    CHECK(refused.find("n_ctx 1048576") != std::string::npos, "the refusal does not name the context");
    CHECK(refused.find("device 0") != std::string::npos, "the refusal does not name the device");
    CHECK(refused.find("needs 150528.0 MiB") != std::string::npos, "the refusal does not name the term: %s",
          refused.c_str());
    CHECK(refused.find("has 32656.0 MiB in total") != std::string::npos,
          "the refusal does not name the device total: %s", refused.c_str());
    CHECK(refused.find("-c") != std::string::npos, "the refusal does not name the remedy");

    llama_load_measure_device fits = big;
    fits.total                     = 1052 * mib;
    CHECK(llama_load_probe_unfundable_text({ fits }, caps, 8192).empty(), "a term that fits was refused");
    CHECK(llama_load_probe_unfundable_text({ host }, caps, 1048576).empty(), "the host tier was judged");
    // a host entry whose index collides with a listed device is still the host tier
    llama_load_measure_device host0 = host;
    host0.device                    = 0;
    CHECK(llama_load_probe_unfundable_text({ host0 }, caps, 1048576).empty(), "a host entry was judged as device 0");
    // a term equal to the device's total fits
    llama_load_measure_device exact = big;
    exact.total                     = 32656ull * mib;
    CHECK(llama_load_probe_unfundable_text({ exact }, caps, 1048576).empty(), "a term equal to the total was refused");
    llama_load_measure_device unknown = big;
    unknown.device                    = 7;
    CHECK(llama_load_probe_unfundable_text({ unknown }, caps, 1048576).empty(), "an unknown device was refused");
    std::vector<llama_load_device_capacity> zero_caps;
    zero_caps.push_back({ 0, 0 });
    CHECK(llama_load_probe_unfundable_text({ big }, zero_caps, 1048576).empty(), "a zero capacity was trusted");

    // the second device is the unfundable one, and the capacities are listed in the other order
    llama_load_measure_device first  = big;
    first.total                      = 1052 * mib;
    llama_load_measure_device second = big;
    second.device                    = 1;
    second.total                     = 20000 * mib;
    std::vector<llama_load_device_capacity> swapped;
    swapped.push_back({ 1, 16304ull * mib });
    swapped.push_back({ 0, 32656ull * mib });
    const std::string refused1 = llama_load_probe_unfundable_text({ first, second }, swapped, 4096);
    CHECK(refused1.find("device 1") != std::string::npos, "the second device was not judged: %s", refused1.c_str());
    CHECK(refused1.find("needs 20000.0 MiB") != std::string::npos, "the second device's term is not named: %s",
          refused1.c_str());
    CHECK(refused1.find("has 16304.0 MiB in total") != std::string::npos, "the second device's total is not named: %s",
          refused1.c_str());
    // and with the capacities in the devices' order, where the unfundable device is not the first capacity listed
    const std::string refused2 = llama_load_probe_unfundable_text({ first, second }, caps, 4096);
    CHECK(refused2.find("device 1") != std::string::npos &&
              refused2.find("has 16304.0 MiB in total") != std::string::npos,
          "the second capacity was not consulted: %s", refused2.c_str());
}

// The SYCL loader sizes the prompt MoE oneDNN ring from every routed-expert weight it names, and the fused gate+up
// tensor (Inkling 2 Mini's ffn_gate_up_exps) is the widest one there: the batched prompt executor runs it, so a name
// test that misses it plans a ring too small for the executor's own dispatch.
static void test_sycl_expert_weight_names() {
    CHECK(llama_sycl_is_moe_expert_weight_name("blk.3.ffn_gate_up_exps.weight"), "the fused gate+up tensor is missed");
    CHECK(llama_sycl_is_moe_expert_weight_name("blk.3.ffn_gate_exps.weight"), "ffn_gate_exps is missed");
    CHECK(llama_sycl_is_moe_expert_weight_name("blk.3.ffn_up_exps.weight"), "ffn_up_exps is missed");
    CHECK(llama_sycl_is_moe_expert_weight_name("blk.3.ffn_down_exps.weight"), "ffn_down_exps is missed");
    CHECK(llama_sycl_is_moe_expert_weight_name("blk.3.ffn_gate_exps.bias"), "a name the old check matched is lost");
    CHECK(!llama_sycl_is_moe_expert_weight_name("blk.3.ffn_gate_inp.weight"), "the router is not an expert weight");
    CHECK(!llama_sycl_is_moe_expert_weight_name(nullptr), "a null name matched");
    // An "_exps" suffix alone is not an expert matrix: an expert norm is not one.
    CHECK(!llama_sycl_is_moe_expert_weight_name("blk.3.ffn_norm_exps.weight"), "an expert norm matched");
    // grovemoe's chunked families: the executor's claim does not take them, so the ring is not sized for them.
    CHECK(!llama_sycl_is_moe_expert_weight_name("blk.3.ffn_gate_chexps.weight"), "a chunked expert matched");
}

int main() {
    test_guard();
    test_plan_absent();
    test_dummies();
    test_dummies_multi_buft();
    test_late_check_fold();
    test_not_recorded_text();
    test_quiet_scope();
    test_refusal_text();
    test_measure_params_tie_to_the_ladder();
    test_measure_kv_shape();
    test_measure_kv_type_follows_the_hint();
    test_draft_context_counted_with_the_head_only();
    test_load_counts_the_contexts_that_will_be_opened();
    test_measure_n_ctx();
    test_measure_requested_context();
    test_measure_shape_resolve();
    test_admitted_fold();
    test_admitted_record();
    test_probe_reserve();
    test_state_terms();
    test_state_excess();
    test_probe_unfundable_text();
    test_sycl_expert_weight_names();
    if (n_failed != 0) {
        fprintf(stderr, "%d check(s) failed\n", n_failed);
        return 1;
    }
    printf("test-load-measure-guards: ok\n");
    return 0;
}
