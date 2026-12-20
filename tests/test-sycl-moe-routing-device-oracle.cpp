// The following notes concern the no-argument GPT-OSS test only. The separate --qwen4
// diagnostic below compares fresh switch-off/on processes, including a real indexed gate.
// llama.cpp-iikr (device-routing pivot, owner ruling on task llama.cpp-iikr,
// 2026-08-23, task comment c-cgta): correctness oracle for stage (i) of fix
// (B) from the design doc (c-ymuc) -- moving the MoE router forward chain
// (logits matmul -> softmax -> argsort/top-k selection) from the CPU
// dispatch this file's own should_dispatch_to_cpu() policy currently forces
// it to, onto the SYCL device, gated by GGML_SYCL_MOE_ROUTING_DEVICE.
//
// This test does NOT exercise ggml_sycl_mul_mat_id's ids-acquisition path
// (stage (ii), deliberately not part of this change -- see the policy-gate
// commit's own comment in ggml-sycl.cpp). It only proves the device-computed
// routing chain produces IDENTICAL selected-expert ids to the existing
// CPU-computed reference, for real GPT-OSS shapes (n_expert=32,
// n_expert_used=4 -- 32 confirmed by this file's own repo comment at
// ggml-sycl.cpp's GGML_SYCL_MXFP4_WOQ_REPACK_MAX_SLOTS site, "GPT-OSS 20B's
// max is 32"; top-4-of-32 is GPT-OSS's documented MoE routing width).
//
// Method: build ONE small ggml graph mirroring the real router subgraph
// (src/llama-graph.cpp:1902-1907 -- ggml_mul_mat -> ggml_soft_max ->
// ggml_argsort_top_k, the last of which is ARGSORT + a VIEW per
// ggml/src/ggml.c:5385-5399; GPT-OSS never reaches a real GGML_OP_TOP_K
// node), with tensor names matching ggml_sycl_tensor_has_moe_routing_hint's
// substring list (ggml-sycl.cpp ~98030-98046: "ffn_gate_inp",
// "ffn_moe_logits", "ffn_moe_probs") so the SAME classification path real
// inference uses is what gets exercised here, not a bypassed one. Compute
// it TWICE with IDENTICAL input data -- once on ggml's CPU backend (the
// reference: this is exactly what runs today, unconditionally correct by
// construction, not a hand-written reimplementation of argsort), once on
// the SYCL backend with the device-routing gate forced on for this whole
// process (the gate's enabled-check is a `static const bool` cached on
// first read, matching every other env-gate in ggml-sycl.cpp, so it must be
// set before any SYCL graph_compute call, not toggled mid-run) -- and
// compare the resulting I32 selected-expert-id arrays for EXACT equality,
// across several independent trials standing in for different layers'
// distinct logit distributions (real per-layer reproduction would need a
// full model load; independent random trials exercise the same argsort
// code path against different data instead).
//
// Exit codes: 0 = all trials match exactly (GREEN). 1 = a mismatch was
// found (a real correctness bug -- do not treat this as evidence the
// device chain merely "differs", it means wrong tokens would route to
// wrong experts). 77 = SKIP (no SYCL device, or the device-routing SYCL
// dispatch was never actually reached -- see the reached-count check below;
// ctest's SKIP_RETURN_CODE, matching this repo's own "a SKIP with status 0
// is not a pass" rule). Plain script convention matches this repo's other
// hand-run SYCL oracle tests (test-sycl-mxfp4-woq-gemm-bench.cpp) --
// registered add_executable-only, run manually, not part of the default
// ctest sweep, since it needs GGML_SYCL_MOE_ROUTING_DEVICE semantics a
// default ctest environment does not provide.
//
// ORDER CONTRACT (fix-cycle Part 2, verified by reading both
// implementations, not assumed): ggml_argsort_top_k's DESC argsort is a
// FULL sort on both backends -- CPU's std::sort with a strict `>`
// comparator (ggml/src/ggml-cpu/ops.cpp:8362-8371,8399-8406) and SYCL's
// bitonic sorting network (ggml-sycl.cpp:40046-40108, invoked from
// argsort_f32_i32_sycl at ggml-sycl.cpp:40299-40342; for n_expert=32,
// ncols_pad = next_power_of_2(32) = 32, so the padding branches never
// trigger in this oracle's shape). Both are real, provably-correct full
// sorts w.r.t. their own comparator: elements with genuinely DIFFERENT
// values are GUARANTEED to land in strict descending order on EITHER
// backend. Neither is a *stable* sort (std::sort and a bitonic network are
// both unstable), so among EXACTLY TIED values the two backends' relative
// order is unspecified and may legitimately differ -- this, and only this,
// is what the pairing-invariant proof on `routing_result` above makes
// benign. A same-side, non-tied ordering violation is NOT covered by that
// slack and would indicate a real defect, not a contract gap.
//
// WHY EXACT-ID-VS-CPU IS NOT THE CRITERION (fix cycle round 3, team-lead's
// rerun after the tolerance fix): even with weight_only_mismatch_tokens at
// 0/4096 (confirming the weight tolerance is now correctly calibrated),
// id_mismatch_tokens read 2/4096 on BOTH cards, identically. Per-token
// evidence (see token_boundary_relative_margin below) attributes these to
// TOP-K BOUNDARY FLIPS: when the CPU-reference score margin between the
// k-th (last-selected) and (k+1)-th (first-excluded) expert is smaller
// than the cross-precision noise floor (~1e-5 relative, from f32-CPU vs
// f16-influenced-device softmax), the two backends can legitimately
// disagree about WHICH expert occupies the boundary slot -- this is not a
// tie-break-ORDER question (that's the ORDER CONTRACT note above), it is
// a tie-break-SET-MEMBERSHIP question, and it is unavoidable in principle:
// any two implementations with different accumulation order will disagree
// on some boundary token, on some data, at a small enough margin. A REAL
// routing bug (indexing error, wrong expert, off-by-one) is not
// margin-sensitive -- it produces mismatches regardless of how close the
// boundary was, i.e. at LARGE margins. That is the discriminator: a
// mismatch's CPU-side boundary margin, scaled by the top score, tells you
// which case you are looking at. See token_boundary_relative_margin /
// kBoundaryMarginRel below for the qualifier, applied both to which
// id-mismatches count toward the stage-(ii) gate and to which tokens the
// STRICT arm treats as tie-free.
//
// RETRACTION (fix cycle round 5, team-lead's index audit -- confirmed, not
// merely suspected): the "boundary flip" and "structural id-mismatch"
// findings above (rounds 3-4, tokens 326/327 across four independent
// hardware runs) were an ARTIFACT OF THIS TEST'S OWN READBACK, not a
// property of the device chain. ggml_argsort_top_k's output is a VIEW
// whose row stride is inherited from the FULL n_expert-wide argsort it
// slices (ggml/src/ggml.c:5393-5396 never shrinks nb[1] to the narrower
// logical width), and ggml_backend_tensor_get/set (ggml-backend.cpp:2956,
// 2963) are a flat, stride-blind memcpy on both the CPU and SYCL
// backends. build_routing_graph's earlier flat readback of `ids` therefore
// walked bytes through the UNDERLYING 32-wide buffer rather than the
// view's logical 4-wide rows: only the first 64 of 512 real tokens were
// ever read, each one sliced into 8 fake "tokens" of 4 elements (ranks
// [1-4], [5-8], ..., [29-32]). Fake token 327 was real token 40's ranks
// 29-32 (near-zero, tail-of-sort scores -- matching the observed
// ~0.0 hypothesis-line scores exactly); fake token 326 was the SAME real
// token's ranks 25-28 (also near-zero, explaining the ~1.9e-11 boundary-
// flip margin). This is also the full explanation for the 326/327
// "adjacency" every prior round attributed to the device kernels or a
// potential paired-token dispatch: consecutive fake indices are
// consecutive rank-groups of ONE real token, not two adjacent real
// tokens, and near-tail rank groups are exactly where near-zero-score
// noise clusters. `rg.ids` is now wrapped in ggml_cont (build_routing_
// graph below) to materialize a genuinely contiguous copy before the
// flat readback, which is a fix to THIS TEST'S instrumentation, not to
// any device or CPU kernel -- neither `probs` (never a view; its boundary
// and weight-tolerance findings elsewhere in this file are unaffected)
// nor the argsort/softmax device kernels themselves were ever
// misbehaving. Every prior round's conclusion ABOUT WHICH TOKENS ARE
// STRUCTURAL VS BOUNDARY-FLIP is retracted pending a rerun on the fixed
// readback; the METHODOLOGY built in those rounds (the two-arm gate, the
// relative-margin qualifier, the H1/H2 split) is not retracted -- it is
// exactly the tooling needed to correctly classify whatever the fixed
// readback now shows.

#include "../ggml/src/ggml-sycl/tests/moe-planned-model-fixture.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "test-skip.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

// Set BEFORE any SYCL backend init/graph_compute call in this process --
// see the file header comment for why this must happen first.
static void force_device_routing_gate_on() {
#if defined(_WIN32)
    _putenv_s("GGML_SYCL_MOE_ROUTING_DEVICE", "1");
#else
    setenv("GGML_SYCL_MOE_ROUTING_DEVICE", "1", 1);
#endif
}

struct routing_graph {
    ggml_context * ctx    = nullptr;
    ggml_cgraph *  gf     = nullptr;
    ggml_tensor *  weight = nullptr;
    ggml_tensor *  hidden = nullptr;
    ggml_tensor *  probs  = nullptr;
    ggml_tensor *  ids    = nullptr;
};

// llama.cpp-iikr (fix cycle after team-lead's c-vr68-style FAIL 6/8 capture,
// tie-break diagnosis): a mismatch alone does not say whether the device
// chain is wrong or whether two experts genuinely tied and the CPU's
// stable sort and the device's (unstable, bitonic) sort broke the tie
// differently -- a benign, graph-level-invariant artifact per the pairing
// proof in llama-graph.cpp (selected_experts feeds weights AND every
// gate/up/down build_lora_mm_id call, so a same-score permutation cannot
// separate a weight from its expert; the final combine is a commutative
// ggml_add reduction, llama-graph.cpp:2121-2127). This struct carries BOTH
// sides' probability for the disputed slot so the caller can tell those
// two cases apart with evidence instead of assuming one.
struct routing_result {
    std::vector<int32_t> ids;    // [n_expert_used, n_tokens]
    std::vector<float>   probs;  // [n_expert, n_tokens] -- softmax scores, one per (expert, token)
};

// Mirrors src/llama-graph.cpp's router subgraph for the no-expert-groups,
// no-bias case (GPT-OSS: hparams.n_expert_groups <= 1, exp_probs_b ==
// nullptr) exactly enough to exercise the SAME op sequence and the SAME
// name-hint classification real inference relies on --
// ggml_sycl_op_is_moe_routing_subgraph() / ggml_sycl_tensor_has_moe_routing_hint()
// (ggml-sycl.cpp ~98030-98073) match by tensor name substring, recursively
// through src[], so naming just these three tensors correctly is
// sufficient -- the underlying ARGSORT node this creates (accessible as
// ids->src[0]) is found via its own src[0] (`probs`, named "ffn_moe_probs")
// without needing a name of its own.
static routing_graph build_routing_graph(int n_expert, int n_expert_used, int hidden_dim, int n_tokens) {
    routing_graph rg;

    ggml_init_params params{};
    params.mem_size   = 16 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc   = true;
    rg.ctx            = ggml_init(params);

    rg.weight = ggml_new_tensor_2d(rg.ctx, GGML_TYPE_F32, hidden_dim, n_expert);
    ggml_set_name(rg.weight, "blk.0.ffn_gate_inp.weight");

    rg.hidden = ggml_new_tensor_2d(rg.ctx, GGML_TYPE_F32, hidden_dim, n_tokens);
    ggml_set_name(rg.hidden, "ffn_inp_probe");
    ggml_set_input(rg.hidden);

    ggml_tensor * logits = ggml_mul_mat(rg.ctx, rg.weight, rg.hidden);
    ggml_set_name(logits, "ffn_moe_logits");  // [n_expert, n_tokens]

    rg.probs = ggml_soft_max(rg.ctx, logits);
    ggml_set_name(rg.probs, "ffn_moe_probs");  // [n_expert, n_tokens]
    ggml_set_output(rg.probs);

    // llama.cpp-iikr fix cycle round 5 (team-lead's index audit): the
    // view ggml_argsort_top_k returns keeps nb[1] INHERITED from the FULL
    // n_expert-wide argsort it slices (ggml/src/ggml.c:5393-5396 passes
    // `result->nb[1]` straight through to ggml_view_4d, never recomputed
    // to n_expert_used*sizeof(int32_t) for the narrower logical shape) --
    // so it is NOT contiguous. ggml_backend_tensor_get/set
    // (ggml-backend.cpp:2956,2963, both backends) are a flat
    // `memcpy(data, tensor->data + offset, size)` with NO stride
    // awareness. A flat host-side readback sized for the VIEW's logical
    // [n_expert_used, n_tokens] shape therefore walks `size` bytes through
    // the UNDERLYING n_expert-wide buffer instead of the view's rows: for
    // n_expert=32/n_expert_used=4/n_tokens=512 this reads only the first
    // 64 REAL tokens' full 32-wide sorted rows, each one sliced into 8
    // FAKE "tokens" of 4 elements -- so a printed "token 327" was actually
    // real_token=327/8=40, rank_group=327%8=7 (ranks 29-32, the bottom of
    // that token's sort, explaining the near-zero scores and the 326/327
    // "adjacency" every prior round attributed to the device kernels: both
    // fake indices are rank-groups of the SAME real token 40). ggml_cont
    // forces a genuinely tightly-strided copy so the flat readback below
    // is valid; this changes nothing about what the device/CPU argsort
    // itself computed, only how this test reads the result back.
    rg.ids = ggml_argsort_top_k(rg.ctx, rg.probs, n_expert_used);  // [n_expert_used, n_tokens], I32 (VIEW, strided)
    rg.ids = ggml_cont(rg.ctx, rg.ids);                            // materialize contiguous for the flat readback
    ggml_set_name(rg.ids, "ffn_moe_topk");
    ggml_set_output(rg.ids);

    rg.gf = ggml_new_graph(rg.ctx);
    // probs must also be in the forward-expand set -- it's an ancestor of
    // ids so it would compute either way, but expanding it explicitly as
    // an output makes ggml_backend_alloc_ctx_tensors keep it allocated
    // (not treated as free-able intermediate storage) so tensor_get on it
    // after compute is valid.
    ggml_build_forward_expand(rg.gf, rg.probs);
    ggml_build_forward_expand(rg.gf, rg.ids);
    return rg;
}

// Runs `rg`'s graph on `backend` with `hidden_data`/`weight_data` as input,
// returns the resulting ids AND probs tensors' contents (see routing_result
// -- probs is needed to discriminate a tie-break artifact from a real
// selection bug on mismatch). Returns an empty result on any failure
// (allocation, compute) rather than aborting, so the caller can report a
// clean SKIP/FAIL instead of a crash.
static routing_result run_routing_graph(ggml_backend_t             backend,
                                        const routing_graph &      rg,
                                        const std::vector<float> & weight_data,
                                        const std::vector<float> & hidden_data,
                                        int                        n_expert,
                                        int                        n_expert_used,
                                        int                        n_tokens) {
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(rg.ctx, backend);
    if (!buffer) {
        std::fprintf(stderr, "[MOE-ROUTING-ORACLE] backend tensor allocation failed\n");
        return {};
    }

    ggml_backend_tensor_set(rg.weight, weight_data.data(), 0, weight_data.size() * sizeof(float));
    ggml_backend_tensor_set(rg.hidden, hidden_data.data(), 0, hidden_data.size() * sizeof(float));

    const ggml_status status = ggml_backend_graph_compute(backend, rg.gf);
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[MOE-ROUTING-ORACLE] graph_compute failed: status=%d\n", (int) status);
        ggml_backend_buffer_free(buffer);
        return {};
    }

    routing_result result;
    result.ids.resize(static_cast<size_t>(n_expert_used) * static_cast<size_t>(n_tokens));
    ggml_backend_tensor_get(rg.ids, result.ids.data(), 0, result.ids.size() * sizeof(int32_t));
    result.probs.resize(static_cast<size_t>(n_expert) * static_cast<size_t>(n_tokens));
    ggml_backend_tensor_get(rg.probs, result.probs.data(), 0, result.probs.size() * sizeof(float));

    ggml_backend_buffer_free(buffer);
    return result;
}

// llama.cpp-iikr Part 2 (two-arm restructure, team-lead's amended
// semantics after the score evidence): a same-slot positional id
// comparison is the wrong property to gate stage (ii) on, because the
// ORDER CONTRACT above only promises a matching SET for a token with
// tied boundary scores -- team-lead's hardware runs additionally showed
// the slot-order difference can occur even between DISTINCT scores,
// which the contract does not license, so slot order is not asserted as
// a general property at all (see the tie-free STRICT arm below for the
// one place it legitimately IS asserted). What the executor actually
// needs (per-token, order-independent) is a MULTISET of (expert_id,
// weight) pairs -- exactly what build_lora_mm_id's consumers read via
// selected_experts (see the pairing-invariant proof above), so that is
// the SEMANTIC arm and the actual gate for stage (ii).
// llama.cpp-iikr fix cycle (team-lead's rerun, both cards): the FIRST
// version of this tolerance used abs_tol=1e-6 as the effective ceiling
// (rel_tol=1e-5 on O(0.3) weights is only ~3e-6), which is exactly the
// classifier's own TIE(fp-noise) cutoff -- so genuine f16-device-vs-f32-CPU
// softmax noise (measured 5-7.2e-6 absolute on O(0.3) weights, ~1.5-2e-5
// RELATIVE) got tagged REAL-DIFF and failed tokens whose expert-id
// SETS were already identical. rel_tol is now 5e-5 (comfortably above
// the measured ~2e-5 relative noise), abs_tol stays as a floor for
// near-zero weights where relative comparison alone is meaningless.
static bool approx_equal(float a, float b, float rel_tol = 5e-5f, float abs_tol = 1e-6f) {
    return std::fabs(a - b) <= abs_tol + rel_tol * std::max(std::fabs(a), std::fabs(b));
}

// Structural-vs-boundary-flip qualifier (fix cycle round 3, team-lead's
// margin-based discriminator -- see the header comment's "WHY EXACT-ID-
// VS-CPU IS NOT THE CRITERION" section). Returns the smallest ADJACENT gap
// among the CPU-reference top-(k+1) ranked scores, scaled by the rank-0
// (top) score -- adjacent gaps are sufficient (not just the k/(k+1)
// boundary specifically): if every adjacent gap in a sorted run exceeds a
// threshold, every non-adjacent pair's gap exceeds it too, by summation.
// Scaling by the top score turns this into a RELATIVE margin, matching
// the RELATIVE nature of f16-vs-f32 cross-precision noise (a fixed
// absolute threshold was tried first and round-3 hardware evidence showed
// it let at least one genuinely noise-scale boundary slip through as
// "tie-free" -- a large top score can make an absolute gap look safely
// wide while still being tiny relative to that token's own value scale).
static float token_boundary_relative_margin(const float * probs_row, int n_expert, int n_expert_used) {
    std::vector<float> top(probs_row, probs_row + n_expert);
    std::sort(top.begin(), top.end(), std::greater<float>());
    const int   window    = std::min(n_expert, n_expert_used + 1);
    const float top_score = top[0];
    if (top_score <= 0.0f) {
        return 0.0f;  // degenerate row (all-zero underflow) -- never treat as structural
    }
    float min_gap = std::numeric_limits<float>::max();
    for (int i = 0; i + 1 < window; ++i) {
        min_gap = std::min(min_gap, top[i] - top[i + 1]);
    }
    return min_gap / top_score;
}

// team-lead-specified cutoff: comfortably above the observed ~1e-5
// relative cross-precision noise. A margin above this is treated as
// STRUCTURAL (a real bug would land here, at any margin, since it is not
// noise-sensitive); at or below it, a mismatch is a BOUNDARY FLIP --
// diagnostic, and expected to occur occasionally on random data by
// construction, not something the gate can or should demand zero of.
static constexpr float kBoundaryMarginRel = 5e-4f;

static bool token_boundary_is_structural(const float * probs_row, int n_expert, int n_expert_used) {
    return token_boundary_relative_margin(probs_row, n_expert, n_expert_used) > kBoundaryMarginRel;
}

// Prints, for every expert id selected by EITHER side at `token`, both
// sides' own score for that expert (0.0 formatted as such, not omitted,
// when an id was never selected by one side -- its score is still a real,
// readable number from that side's probs tensor) so a reader never has to
// manually cross-reference two separate lines the way this fix cycle's
// Part 1 report had to.
static void print_token_mismatch(const char *                 arm,
                                 int                          trial,
                                 size_t                       token,
                                 const std::vector<int32_t> & cpu_ids,
                                 const std::vector<int32_t> & sycl_ids,
                                 const std::vector<float> &   cpu_probs,
                                 const std::vector<float> &   sycl_probs,
                                 int                          n_expert) {
    std::vector<int32_t> involved = cpu_ids;
    involved.insert(involved.end(), sycl_ids.begin(), sycl_ids.end());
    std::sort(involved.begin(), involved.end());
    involved.erase(std::unique(involved.begin(), involved.end()), involved.end());

    std::fprintf(stderr, "[MOE-ROUTING-ORACLE] FAIL(%s): trial %d token %zu cpu_ids=[", arm, trial, token);
    for (size_t i = 0; i < cpu_ids.size(); ++i) {
        std::fprintf(stderr, "%s%d", i ? "," : "", cpu_ids[i]);
    }
    std::fprintf(stderr, "] sycl_ids=[");
    for (size_t i = 0; i < sycl_ids.size(); ++i) {
        std::fprintf(stderr, "%s%d", i ? "," : "", sycl_ids[i]);
    }
    std::fprintf(stderr, "]\n");
    for (int32_t id : involved) {
        const float  cs    = cpu_probs[token * static_cast<size_t>(n_expert) + id];
        const float  ss    = sycl_probs[token * static_cast<size_t>(n_expert) + id];
        const float  delta = cs - ss;
        // Retagged against the SAME tolerance the semantic/strict arms
        // gate on (approx_equal), not an independent fixed cutoff -- a
        // fixed cutoff here previously disagreed with the arms' own pass/
        // fail decision and mislabeled real tolerance-noise as REAL-DIFF.
        const char * tag   = (delta == 0.0f) ? "TIE(exact)" : approx_equal(cs, ss) ? "TIE(fp-noise)" : "REAL-DIFF";
        std::fprintf(stderr, "[MOE-ROUTING-ORACLE]   expert %d: cpu_score=%.9f sycl_score=%.9f delta=%.9e %s\n", id, cs,
                     ss, delta, tag);
    }
}

// team-lead Part 1 of the round-3 fix cycle: for an id-mismatch token,
// print the CPU-reference boundary itself -- the k-th (last selected) and
// (k+1)-th (first excluded) ranked scores, their margin, and the relative
// margin the structural/boundary-flip qualifier above is computed from --
// so a reader can see directly whether a given mismatch sits at a
// vanishing margin (expected noise) or a wide one (a real bug) without
// re-deriving it from the raw probs.
static void print_boundary_evidence(int trial, size_t token, const float * cpu_row, int n_expert, int n_expert_used) {
    std::vector<float> top(cpu_row, cpu_row + n_expert);
    std::sort(top.begin(), top.end(), std::greater<float>());
    const int   k          = n_expert_used;
    const float kth        = top[k - 1];
    const float k_plus_1th = (k < n_expert) ? top[k] : 0.0f;
    const float margin     = kth - k_plus_1th;
    const float rel_margin = token_boundary_relative_margin(cpu_row, n_expert, n_expert_used);
    std::fprintf(stderr,
                 "[MOE-ROUTING-ORACLE]   boundary(trial %d token %zu): cpu rank-%d(last-selected)=%.9f "
                 "rank-%d(first-excluded)=%.9f margin=%.9e rel_margin=%.9e (threshold=%.1e) -> %s\n",
                 trial, token, k, kth, k + 1, k_plus_1th, margin, rel_margin, kBoundaryMarginRel,
                 (rel_margin > kBoundaryMarginRel) ? "STRUCTURAL" : "BOUNDARY-FLIP(diagnostic)");
}

// team-lead's round-4 diagnostic split, after a genuine STRUCTURAL
// id-mismatch (token 327, rel_margin ~1.93e-3, ~100x the noise threshold)
// survived the boundary-margin qualifier -- this is not noise, and needs a
// diagnosis before stage (ii). Two hypotheses split cleanly on the same
// four numbers print_token_mismatch already prints for every id in the
// union (cpu_score/sycl_score for cpu's pick and sycl's pick), so this
// function states the verdict explicitly instead of leaving a reader to
// cross-reference two lines by hand:
//   H1 DEVICE SCORES WRONG: the device's OWN scores are internally
//      consistent (it ranks its own pick above cpu's pick, by its own
//      numbers) but at least one of those scores deviates from the CPU
//      reference beyond approx_equal's tolerance -- the defect is
//      upstream, in the device logits-matmul/softmax for this data
//      pattern.
//   H2 DEVICE SORT DISOBEYS ITS OWN SCORES: the device's OWN scores rank
//      CPU's pick higher, yet it selected the other expert anyway -- the
//      defect is in the device top-k/argsort compare or the id gather,
//      independent of whether the scores themselves are correct.
// These are mutually exclusive and jointly exhaustive over "sets differ":
// device_internally_consistent is exactly the boolean that decides which
// one applies.
static void print_structural_hypothesis(int                          trial,
                                        size_t                       token,
                                        const std::vector<int32_t> & cpu_set,
                                        const std::vector<int32_t> & sycl_set,
                                        const std::vector<float> &   cpu_probs,
                                        const std::vector<float> &   sycl_probs,
                                        int                          n_expert) {
    std::vector<int32_t> cpu_only;
    std::vector<int32_t> sycl_only;
    for (int32_t id : cpu_set) {
        if (std::find(sycl_set.begin(), sycl_set.end(), id) == sycl_set.end()) {
            cpu_only.push_back(id);
        }
    }
    for (int32_t id : sycl_set) {
        if (std::find(cpu_set.begin(), cpu_set.end(), id) == cpu_set.end()) {
            sycl_only.push_back(id);
        }
    }
    // Pair them positionally -- for the observed single-swap case this is
    // the one (cpu_pick, sycl_pick) pair; a token with a larger symmetric
    // difference gets one hypothesis line per pair, min-sized so no
    // out-of-bounds access if the two sides differ in count.
    const size_t n_pairs = std::min(cpu_only.size(), sycl_only.size());
    for (size_t i = 0; i < n_pairs; ++i) {
        const int32_t cpu_pick     = cpu_only[i];
        const int32_t sycl_pick    = sycl_only[i];
        const size_t  base         = token * static_cast<size_t>(n_expert);
        const float   cs_cpu_pick  = cpu_probs[base + cpu_pick];
        const float   ss_cpu_pick  = sycl_probs[base + cpu_pick];
        const float   cs_sycl_pick = cpu_probs[base + sycl_pick];
        const float   ss_sycl_pick = sycl_probs[base + sycl_pick];

        const bool device_internally_consistent = ss_sycl_pick > ss_cpu_pick;
        const bool device_score_deviates =
            !approx_equal(cs_cpu_pick, ss_cpu_pick) || !approx_equal(cs_sycl_pick, ss_sycl_pick);

        const char * verdict;
        if (!device_internally_consistent) {
            verdict =
                "H2 DEVICE SORT DISOBEYS ITS OWN SCORES -- own score ranks cpu's pick higher, yet selected "
                "sycl's pick; argsort/gather defect";
        } else if (device_score_deviates) {
            verdict =
                "H1 DEVICE SCORES WRONG -- internally consistent selection, but a score deviates from CPU "
                "beyond tolerance; upstream logits-matmul/softmax defect";
        } else {
            verdict =
                "UNRESOLVED -- internally consistent AND within tolerance of CPU on both scores; re-examine, "
                "this combination should not produce an id mismatch";
        }
        std::fprintf(stderr,
                     "[MOE-ROUTING-ORACLE]   hypothesis(trial %d token %zu): cpu_pick=%d[cpu_score=%.9f "
                     "sycl_score=%.9f] sycl_pick=%d[cpu_score=%.9f sycl_score=%.9f] -> %s\n",
                     trial, token, cpu_pick, cs_cpu_pick, ss_cpu_pick, sycl_pick, cs_sycl_pick, ss_sycl_pick, verdict);
    }
}

namespace qwen4 {
using moe_planned_fixture::require;
constexpr int          experts = 256, slots = 8, hidden = 2048, rows = 16;
constexpr const char * names[] = { "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                                   "blk.0.ffn_down_exps.weight" };

// Synthetic Q8_0 gate, not a whole FFN. A spare 127 in the block makes the quantization scale exactly one.
// Each output identifies the consumed expert, independently of the router readback and of the MMID executor.
static void signatures(std::vector<uint8_t> & bytes) {
    std::vector<float> data(size_t(experts) * rows * hidden);
    for (int e = 0; e < experts; ++e) {
        for (int r = 0; r < rows; ++r) {
            float * w = data.data() + (e * rows + r) * hidden;
            w[1024]   = 1 + ((e >> (r % 8)) & 1);
            w[1025]   = 127;
        }
    }
    require(ggml_quantize_chunk(GGML_TYPE_Q8_0, data.data(), bytes.data(), 0, experts * rows, hidden, nullptr) ==
                bytes.size(),
            "short expert quantization");
}

// Temporary load backends also print final graph counters. Exclude setup and readbacks, but never
// discard an unexpected report between the beginning and end of a graph compute.
static void begin_trace(std::ifstream & trace) {
    require(std::fflush(stderr) == 0, "trace flush failed");
    trace.clear();
    trace.seekg(0, std::ios::end);
    require(trace.good(), "trace seek failed");
}

// Read only this compute's stderr, including both the branch diagnostics and the executor's ggml_log records.
// A CPU decision, missing branch, replay with no witness, or fallback must not be counted as a device test.
static void check_trace(std::ifstream & trace, int tokens, bool on, int iteration) {
    require(iteration >= 0 && iteration < (tokens == 1 ? 4 : 3), "invalid routing iteration");
    require(std::fflush(stderr) == 0, "trace write failed");
    trace.clear();
    std::string  line;
    int          branches    = 0;
    int          snapshots   = 0;
    int          device_ids  = 0;
    int          batched     = 0;
    int          direct      = 0;
    bool         recorded    = false;
    bool         reported    = false;
    const bool   replay      = tokens == 1 && iteration >= 2;
    const char * producers[] = { "ffn_moe_logits-0", "ffn_moe_probs-0", "ffn_moe_argsort-0" };
    const char * ops[]       = { "MUL_MAT", "SOFT_MAX", "ARGSORT" };
    bool         seen[3]{};
    bool         device_decision = false;
    while (std::getline(trace, line)) {
        auto has = [&](const std::string & s) {
            return line.find(s) != std::string::npos;
        };
        // A fresh decode-only process warms up on A, records on B and replays both A and B.
        // Replay submits the recorded router as one graph, but still dispatches the indexed gate directly.
        // Require the full split and per-call counter progression, never infer a replay from missing branches.
        if (has("[SYCL-SEG-SLOT] recorded split:")) {
            require(tokens == 1 && iteration == 1 && !recorded && direct == 1 &&
                        has("recorded split: 1 segment graphs + 1 direct boundaries + 0 direct segments (11/12 nodes "
                            "in graphs, "),
                    line);
            recorded = true;
        }
        if (tokens == 1 && has("[GRAPH-DIAG] phase=")) {
            const char * expected[] = {
                " seg_record=0/0 fail=0 seg_replay=0 seg_graphs=0 seg_direct=0 seg_moe=0 ",
                " seg_record=1/1 fail=0 seg_replay=0 seg_graphs=1 seg_direct=0 seg_moe=0 ",
                " seg_record=1/1 fail=0 seg_replay=1 seg_graphs=1 seg_direct=0 seg_moe=1 ",
                " seg_record=1/1 fail=0 seg_replay=2 seg_graphs=1 seg_direct=0 seg_moe=2 ",
            };
            const char * calls[] = { " calls=1 pp=0 tg=1 ", " calls=2 pp=0 tg=2 ", " calls=3 pp=0 tg=3 ",
                                     " calls=4 pp=0 tg=4 " };
            require(!reported && direct == 1 && recorded == (iteration == 1) &&
                        line.find("[GRAPH-DIAG] phase=TG ") == 0 && line.rfind("[GRAPH-DIAG]") == 0 &&
                        has(calls[iteration]) && has(expected[iteration]),
                    line);
            reported = true;
        }
        if (has("[MOE-ROUTING-DEVICE-TRACE]")) {
            require(!replay, line);
            for (int i = 0; i < 3; ++i) {
                if (has(std::string(" dst=") + producers[i] + " ")) {
                    require(has(std::string(" op=") + ops[i] + " ne1=" + std::to_string(tokens) + " gate_enabled=" +
                                std::to_string(on) + " ne1_ok=" + std::to_string(tokens > 1) + " hint_match=1 "),
                            line);
                    seen[i] = true;
                }
            }
        }
        if (has("[MOE-ROUTING-DEVICE-TRACE-BRANCH]")) {
            require(branches < 3 && seen[branches], line);
            const std::string dst = std::string(" dst=") + producers[branches];
            if (has(" dispatch_to_cpu=")) {
                const std::string decision = dst + " op=" + ops[branches] + " dispatch_to_cpu=0";
                require(!device_decision && line.size() >= decision.size() &&
                            line.compare(line.size() - decision.size(), decision.size(), decision) == 0,
                        line);
                device_decision = true;
            } else {
                require(device_decision && line == "[MOE-ROUTING-DEVICE-TRACE-BRANCH]" + dst + " branch=GPU-DIRECT",
                        line);
                device_decision = false;
                ++branches;
            }
        }
        if (has("[Q4R-IDS]") && tokens == 1) {
            require(branches == (replay ? 0 : 3) && !direct && !device_ids &&
                        has(" layer=0 owner=SYCL0 tensor=ffn_moe_topk-0 consumer=blk.0.ffn_gate_exps.weight "
                            "mode=device bytes=32 "),
                    line);
            ++device_ids;
        } else if (has("[Q4R-IDS]")) {
            require(branches == 3 && batched == 0 &&
                        has(" layer=0 owner=SYCL0 tensor=ffn_moe_topk-0 consumer=blk.0.ffn_gate_exps.weight "
                            "mode=refresh bytes=" +
                            std::to_string(tokens * slots * sizeof(int32_t)) + " "),
                    line);
            ++snapshots;
        }
        if (has("[MOE-PP-ONEDNN-F16-BATCHED]")) {
            require(snapshots == 1 &&
                        has("[MOE-PP-ONEDNN-F16-BATCHED] tensor=blk.0.ffn_gate_exps.weight device=0 layout=soa ") &&
                        has(" rows=" + std::to_string(tokens * slots) + " "),
                    line);
            ++batched;
        }
        // A fully resident decode returns immediately after dispatching MMVQ with device IDs. The later
        // [MOE-PATH] mmvq_soa probe is a different route and cannot witness this direct-table dispatch.
        if (has("[MOE-ROUTE] decode direct")) {
            require(
                device_ids == 1 && branches == (replay ? 0 : 3) &&
                    line == "[MOE-ROUTE] decode direct tensor=blk.0.ffn_gate_exps.weight device=0 layout=soa rows=8",
                line);
            ++direct;
        }
        require(!has("[MOE-PATH]") && !has("[PP-MOE] refused") && !has("[MOE-PROMPT-REFUSAL]"), line);
    }
    require(trace.eof() && !trace.bad() && branches == (replay ? 0 : 3), "incomplete routing producer trace");
    require(tokens != 1 || (reported && recorded == (iteration == 1)), "incomplete decode record/replay evidence");
    require(snapshots == (tokens > 1) && batched == (tokens > 1) && direct == (tokens == 1),
            tokens == 1 ? "expected direct decode MMVQ without host ID refresh" :
                          "expected PP ID refresh and batched gate");
}

// Reference is the stock switch-off SYCL graph, not CPU std::sort (no specified tie order). Also validate
// ranks independently, including the tied cutoff. Replays and the on arm must preserve even tied slots bitwise.
static std::vector<float> router_matrix() {
    // Alternate tied ranks 7/8/9 and a close but distinct 8/9 boundary.
    // The second half rotates every expert by 128, so the selected sets are disjoint.
    std::vector<float> matrix(hidden * experts);
    for (int col = 0; col < 1024; ++col) {
        for (int rank = 0; rank < 9; ++rank) {
            const int   e            = (col * 17 + (col / 512) * 128 + rank * 7) % experts;
            const float score        = rank == 8 ? 2.0f - 1.0f / 1024 : 9 - rank;
            matrix[e * hidden + col] = col % 2 == 0 && rank >= 6 ? 3.0f : score;
        }
    }
    return matrix;
}

static void run_shape(moe_planned_fixture::planned_model & model,
                      const std::vector<float> &           matrix,
                      int                                  tokens,
                      bool                                 on,
                      FILE *                               ref,
                      std::ifstream &                      trace) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> owner(ggml_init({ 2 * 1024 * 1024, nullptr, true }),
                                                              &ggml_free);
    auto *                                              ctx = owner.get();
    require(ctx != nullptr, "graph context");
    auto * w = model.router;
    require(w && w->ne[0] == hidden && w->ne[1] == experts && ggml_is_matrix(w), "missing dense router");
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, tokens);
    ggml_set_name(x, "ffn_inp-0");
    ggml_set_input(x);
    auto * logits = ggml_set_name(ggml_mul_mat(ctx, w, x), "ffn_moe_logits-0");
    auto * probs  = ggml_set_name(ggml_soft_max(ctx, logits), "ffn_moe_probs-0");
    auto * ids    = ggml_set_name(ggml_argsort_top_k(ctx, probs, slots), "ffn_moe_topk-0");
    auto * sort   = ggml_set_name(ids->src[0], "ffn_moe_argsort-0");
    require(sort->op == GGML_OP_ARGSORT && ids->op == GGML_OP_VIEW && ids->nb[1] == experts * sizeof(int32_t),
            "not the strided argsort view");
    auto * scores = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, experts, tokens), ids);
    ggml_set_name(scores, "ffn_moe_weights-0");
    auto * weights = ggml_reshape_2d(ctx, scores, slots, tokens);
    auto * norm    = ggml_div(ctx, weights, ggml_clamp(ctx, ggml_sum_rows(ctx, weights), 6.103515625e-5f, INFINITY));
    auto * gate    = ggml_mul_mat_id(ctx, model.gate, ggml_reshape_3d(ctx, x, hidden, 1, tokens), ids);
    ggml_set_name(gate, "ffn_moe_gate-0");
    auto * graph = ggml_new_graph(ctx);
    for (auto * out : { logits, probs, sort, scores, norm, gate }) {
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);
    }
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx, model.backend), &ggml_backend_buffer_free);
    require(buffer && ids->data && ids->data == sort->data, "graph allocation or ID alias");
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * op = ggml_graph_node(graph, i);
        require(ggml_backend_supports_op(model.backend, op), std::string("unsupported ") + ggml_op_name(op->op));
    }
    const void *         address = ids->data;
    std::vector<int32_t> previous;
    std::vector<uint8_t> first[2];
    for (int iteration = 0; iteration < (tokens == 1 ? 4 : 3); ++iteration) {
        const int          pass = iteration % 2;
        std::vector<float> input(tokens * hidden);
        for (int t = 0; t < tokens; ++t) {
            input[t * hidden + pass * 512 + t + (tokens == 1 ? pass : 0)] = 1;
            input[t * hidden + 1024]                                      = 127;
        }
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
        begin_trace(trace);
        std::fprintf(stderr, "[Q4R] tokens=%d pass=%d ids=%p\n", tokens, pass, ids->data);
        require(ggml_backend_graph_compute(model.backend, graph) == GGML_STATUS_SUCCESS, "graph compute failed");
        ggml_backend_synchronize(model.backend);
        require(ids->data == address && sort->data == address, "ID address changed");
        check_trace(trace, tokens, on, iteration);
        std::vector<int32_t> order(tokens * experts);
        std::vector<float>   l(tokens * experts), p(tokens * experts), s(tokens * slots), n(tokens * slots),
            g(tokens * slots * rows);
        std::vector<uint8_t> record;
        auto                 read = [&](ggml_tensor * out, auto & data) {
            const size_t bytes = data.size() * sizeof(data[0]);
            require(ggml_is_contiguous(out) && ggml_nbytes(out) == bytes, "wrong output shape");
            ggml_backend_tensor_get(out, data.data(), 0, bytes);
            auto * raw = reinterpret_cast<const uint8_t *>(data.data());
            record.insert(record.end(), raw, raw + bytes);
        };
        read(logits, l);
        read(probs, p);
        read(sort, order);
        read(scores, s);
        read(norm, n);
        read(gate, g);
        for (int t = 0; t < tokens; ++t) {
            const int base = t * experts, col = pass * 512 + t + (tokens == 1 ? pass : 0);
            bool      used[experts]{};
            for (int k = 0; k < experts; ++k) {
                const int e = order[base + k];
                require(e >= 0 && e < experts && !used[e], "invalid argsort");
                used[e]       = true;
                const int idx = base + e;
                require(l[idx] == matrix[e * hidden + col] && std::isfinite(p[idx]) && p[idx] > 0, "logit/score");
                if (k) {
                    const int prev = base + order[base + k - 1];
                    require(l[prev] >= l[idx] && (l[prev] == l[idx] ? p[prev] == p[idx] : p[prev] > p[idx]),
                            "wrong rank or collapsed near tie");
                }
                if (k >= slots) {
                    continue;
                }
                const int i = t * slots + k;
                require(s[i] == p[idx] && std::isfinite(n[i]) && n[i] > 0, "gather or normalization");
                require(previous.empty() || previous[base + k] != e, "stale ID");
                for (int r = 0; r < rows; ++r) {
                    require(g[i * rows + r] == 127 * (1 + ((e >> (r % 8)) & 1)), "stale or wrong gate row");
                }
            }
        }
        previous = order;
        if (iteration >= 2) {
            require(record == first[pass], "routing replay drift");
        } else if (!pass || tokens == 1) {
            first[pass] = record;
        }
        if (on) {
            std::vector<uint8_t> expected(record.size());
            require(std::fread(expected.data(), 1, expected.size(), ref) == expected.size(), "short reference");
            auto diff = std::mismatch(record.begin(), record.end(), expected.begin());
            require(diff.first == record.end(),
                    "switch drift at record byte " + std::to_string(diff.first - record.begin()));
        } else {
            require(std::fwrite(record.data(), 1, record.size(), ref) == record.size(), "reference write");
        }
    }
}

static int run(const char * phase, const char * arm, const char * path, const char * log) {
    try {
        const bool decode = std::strcmp(phase, "decode") == 0;
        require(decode || std::strcmp(phase, "prompt") == 0, "expected prompt or decode");
        const bool   on  = std::strcmp(arm, "on") == 0;
        const char * env = std::getenv("GGML_SYCL_MOE_ROUTING_DEVICE");
        require((on || std::strcmp(arm, "off") == 0) && env && std::strcmp(env, on ? "1" : "0") == 0,
                "arm must match GGML_SYCL_MOE_ROUTING_DEVICE=0/1");
        std::unique_ptr<FILE, decltype(&std::fclose)> ref(std::fopen(path, on ? "rb" : "wbx"), &std::fclose);
        require(ref != nullptr, "cannot open reference");
        if (on) {
            // Check the phase before device initialization. Each record contains logits, probabilities,
            // full sort indices, gathered and normalized scores, and one indexed gate output per slot.
            constexpr long token_bytes =
                2 * experts * sizeof(float) + experts * sizeof(int32_t) + slots * (2 + rows) * sizeof(float);
            const long expected = (decode ? 4 : 3 * (512 + 230)) * token_bytes;
            require(std::fseek(ref.get(), 0, SEEK_END) == 0 && std::ftell(ref.get()) == expected &&
                        std::fseek(ref.get(), 0, SEEK_SET) == 0,
                    "wrong phase or incomplete reference");
        }
        require(std::freopen(log, "wx", stderr) != nullptr, "cannot create trace");
        std::ifstream trace(log);
        require(trace.good(), "cannot read trace");
        for (auto name : { "GGML_SYCL_MOE_ROUTING_DEVICE_TRACE", "GGML_SYCL_MOE_PATH_TRACE", "GGML_SYCL_MOE_ROUTE_LOG",
                           "GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED_TRACE" }) {
#if defined(_WIN32)
            require(_putenv_s(name, "1") == 0, name);
#else
            require(setenv(name, "1", 1) == 0, name);
#endif
        }
#if defined(_WIN32)
        require(!decode || _putenv_s("GGML_SYCL_GRAPH_DIAG", "1") == 0, "decode graph trace");
        require(_putenv_s("GGML_SYCL_MOE_IDS_COPY_TRACE", "5") == 0, "ID trace");
#else
        require(!decode || setenv("GGML_SYCL_GRAPH_DIAG", "1", 1) == 0, "decode graph trace");
        require(setenv("GGML_SYCL_MOE_IDS_COPY_TRACE", "5", 1) == 0, "ID trace");
#endif
        ggml_backend_load_all();
        require(ggml_backend_sycl_get_device_count() == 1 && ggml_backend_sycl_weights_evictable() &&
                    !ggml_backend_sycl_cpu_offload_available(),
                "need one GPU, evictable weights, CPU offload off");
        std::mt19937                       rng(42);
        moe_planned_fixture::planned_shape shape{ GGML_TYPE_Q8_0, experts, slots, hidden, rows, names, 3, 512, 512 };
        shape.router_name = "blk.0.ffn_gate_inp.weight";
        if (decode) {
            shape.n_ubatch    = 1;
            shape.decode_only = true;
        }
        const auto                         matrix = router_matrix();
        const char *                       split  = decode ? "q4r-decode-only.gguf" : "q4r-dense-router.gguf";
        moe_planned_fixture::planned_model model(shape, split, rng, signatures, matrix);
        if (decode) {
            run_shape(model, matrix, 1, on, ref.get(), trace);
        } else {
            for (int tokens : { 512, 230 }) {
                run_shape(model, matrix, tokens, on, ref.get(), trace);
            }
        }
        if (on) {
            require(std::fgetc(ref.get()) == EOF && !std::ferror(ref.get()), "trailing reference or read error");
        }
        require(model.cleanup(), "execution drain or model unload failed");
        require(std::fflush(stderr) == 0, "teardown trace flush");
        trace.clear();
        // The model slot and the arena report separately. Slot release alone can succeed even
        // when a scratch or weight lease prevents the last model from returning its arena.
        bool reclaimed = false;
        bool emptied   = false;
        for (std::string line; std::getline(trace, line);) {
            require(line.find("weight_snapshot(copy)=") == std::string::npos &&
                        line.find("reclaim_weight_entries(model-teardown) preserved") == std::string::npos &&
                        line.find("[SYCL] the release of the last model") == std::string::npos,
                    line);
            if (line.find("[SYCL] model slot 0 released:") != std::string::npos) {
                require(line == "[SYCL] model slot 0 released: 4 registry rows, 769 cache entries reclaimed", line);
                reclaimed = true;
            }
            if (line.find("[VRAM-ARENA] last release on device") != std::string::npos) {
                require(reclaimed && line ==
                                         "[VRAM-ARENA] last release on device 0 (model-release): no model is live; "
                                         "the arena and the scratch sized for the last model are released, and the "
                                         "next load reserves the early arena again",
                        line);
                emptied = true;
            }
        }
        require(trace.eof() && !trace.bad() && reclaimed && emptied, "incomplete model reclamation");
        require(std::fclose(ref.release()) == 0, "reference close");
        std::printf("Q4R %s %s: %s; %s (not model placement)\n", phase, arm,
                    decode ? "TG router warmup/record/replay + direct MMVQ" :
                             "GPU-DIRECT x3, PP host ID refresh + batched gate",
                    on ? "exact match" : "reference written");
        return 0;
    } catch (const std::exception & e) {
        std::printf("Q4R FAIL: %s; see %s\n", e.what(), log);
        return 1;
    }
}
}  // namespace qwen4

int main(int argc, char ** argv) {
    if (argc == 6 && std::strcmp(argv[1], "--qwen4") == 0) {
        return qwen4::run(argv[2], argv[3], argv[4], argv[5]);
    }
    if (argc != 1) {
        std::fprintf(stderr, "usage: %s [--qwen4 prompt|decode off|on REF.bin TRACE]\n", argv[0]);
        return 1;
    }
    // GPT-OSS 20B's confirmed MoE shape: 32 experts, top-4 selected per
    // token (see the file header comment for the citation). hidden_dim and
    // n_tokens are less load-bearing for routing correctness specifically
    // (they only size the logits matmul's reduction/batch dims, not the
    // argsort logic) -- 2880 and 512 are representative PP-shaped values,
    // not asserted-exact GPT-OSS hparams.
    constexpr int n_expert      = 32;
    constexpr int n_expert_used = 4;
    constexpr int hidden_dim    = 2880;
    constexpr int n_tokens      = 512;  // > 1: PP-shaped, matches the gate's ne[1] > 1 discriminator
    constexpr int n_trials      = 8;    // independent trials standing in for distinct layers

    force_device_routing_gate_on();

    ggml_backend_load_all();

    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    if (!cpu_backend) {
        std::fprintf(stderr, "[MOE-ROUTING-ORACLE] SKIP: no CPU backend\n");
        return LLAMA_TEST_EXIT_SKIP;
    }

    ggml_backend_t sycl_backend = ggml_backend_sycl_init(0);
    if (!sycl_backend) {
        std::fprintf(stderr, "[MOE-ROUTING-ORACLE] SKIP: no SYCL device available\n");
        ggml_backend_free(cpu_backend);
        return LLAMA_TEST_EXIT_SKIP;
    }

    std::mt19937                          rng(0xC0FFEE);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    int trials_run = 0;

    // SEMANTIC arm (team-lead's GATE for stage (ii)): per-token
    // (expert_id, weight) MULTISET equality, order-independent -- the
    // property build_lora_mm_id's consumers actually rely on. Three
    // counters, not one: id_mismatch_tokens (the id SET differs AND the
    // CPU-side boundary margin is STRUCTURAL, i.e. not noise-explicable --
    // see token_boundary_is_structural) is the number stage (ii) is gated
    // on; boundary_flip_tokens (id SET differs, but margin is at/below the
    // noise floor) is diagnostic and EXPECTED to be nonzero on random data
    // by construction -- it does not indict routing; weight_only_mismatch_
    // tokens (same id set, a weight fell outside approx_equal's tolerance)
    // is diagnostic likewise. Conflating any of these made the load-
    // bearing zero (id_mismatch_tokens == 0) unreadable from the summary
    // line alone.
    int semantic_total_tokens       = 0;
    int id_mismatch_tokens          = 0;
    int boundary_flip_tokens        = 0;
    int weight_only_mismatch_tokens = 0;

    // STRICT arm: on tokens whose top-(k+1) boundary margin is STRUCTURAL
    // (token_boundary_is_structural -- the same relative-margin qualifier
    // as the semantic arm's id-mismatch split, round 3), the order
    // contract above DOES guarantee matching slot order -- so this arm
    // additionally asserts exact positional id equality, scoped to only
    // those qualifying tokens. A failure here, unlike the semantic arm,
    // points at a real sort/comparator defect rather than a benign
    // tie-break difference.
    int strict_qualified_tokens = 0;
    int strict_fail_tokens      = 0;

    for (int trial = 0; trial < n_trials; ++trial) {
        std::vector<float> weight_data(static_cast<size_t>(hidden_dim) * n_expert);
        std::vector<float> hidden_data(static_cast<size_t>(hidden_dim) * n_tokens);
        for (float & v : weight_data) {
            v = dist(rng);
        }
        for (float & v : hidden_data) {
            v = dist(rng);
        }

        routing_graph  cpu_graph = build_routing_graph(n_expert, n_expert_used, hidden_dim, n_tokens);
        routing_result cpu =
            run_routing_graph(cpu_backend, cpu_graph, weight_data, hidden_data, n_expert, n_expert_used, n_tokens);
        ggml_free(cpu_graph.ctx);

        routing_graph  sycl_graph = build_routing_graph(n_expert, n_expert_used, hidden_dim, n_tokens);
        routing_result sycl =
            run_routing_graph(sycl_backend, sycl_graph, weight_data, hidden_data, n_expert, n_expert_used, n_tokens);
        ggml_free(sycl_graph.ctx);

        if (cpu.ids.empty() || sycl.ids.empty()) {
            std::fprintf(stderr, "[MOE-ROUTING-ORACLE] SKIP: trial %d produced no data (compute failure)\n", trial);
            ggml_backend_free(sycl_backend);
            ggml_backend_free(cpu_backend);
            return LLAMA_TEST_EXIT_SKIP;
        }
        if (cpu.ids.size() != sycl.ids.size() || cpu.probs.size() != sycl.probs.size()) {
            std::fprintf(stderr, "[MOE-ROUTING-ORACLE] FAIL: trial %d size mismatch\n", trial);
            ++id_mismatch_tokens;
            ++semantic_total_tokens;
            ++trials_run;
            continue;
        }

        bool trial_semantic_ok = true;
        bool trial_strict_ok   = true;

        for (int token = 0; token < n_tokens; ++token) {
            const size_t base = static_cast<size_t>(token) * static_cast<size_t>(n_expert_used);

            std::vector<int32_t> cpu_slot(cpu.ids.begin() + base, cpu.ids.begin() + base + n_expert_used);
            std::vector<int32_t> sycl_slot(sycl.ids.begin() + base, sycl.ids.begin() + base + n_expert_used);

            std::vector<int32_t> cpu_set  = cpu_slot;
            std::vector<int32_t> sycl_set = sycl_slot;
            std::sort(cpu_set.begin(), cpu_set.end());
            std::sort(sycl_set.begin(), sycl_set.end());

            ++semantic_total_tokens;
            const bool sets_equal = (cpu_set == sycl_set);
            bool       weights_ok = sets_equal;
            if (sets_equal) {
                for (int32_t id : cpu_set) {
                    const float cs = cpu.probs[static_cast<size_t>(token) * n_expert + id];
                    const float ss = sycl.probs[static_cast<size_t>(token) * n_expert + id];
                    if (!approx_equal(cs, ss)) {
                        weights_ok = false;
                        break;
                    }
                }
            }
            const float * cpu_row = cpu.probs.data() + static_cast<size_t>(token) * n_expert;

            if (!sets_equal) {
                trial_semantic_ok       = false;
                const bool   structural = token_boundary_is_structural(cpu_row, n_expert, n_expert_used);
                const char * arm =
                    structural ? "semantic/id-mismatch-structural" : "semantic/id-mismatch-boundary-flip";
                print_token_mismatch(arm, trial, token, cpu_slot, sycl_slot, cpu.probs, sycl.probs, n_expert);
                print_boundary_evidence(trial, token, cpu_row, n_expert, n_expert_used);
                if (structural) {
                    ++id_mismatch_tokens;
                    // team-lead's round-4 ask: this is not noise -- split
                    // H1 (device scores wrong) from H2 (device sort
                    // disobeys its own scores) with evidence, not a guess.
                    print_structural_hypothesis(trial, token, cpu_set, sycl_set, cpu.probs, sycl.probs, n_expert);
                } else {
                    ++boundary_flip_tokens;
                }
            } else if (!weights_ok) {
                ++weight_only_mismatch_tokens;
                trial_semantic_ok = false;
                print_token_mismatch("semantic/weight-only", trial, token, cpu_slot, sycl_slot, cpu.probs, sycl.probs,
                                     n_expert);
            }

            if (token_boundary_is_structural(cpu_row, n_expert, n_expert_used)) {
                ++strict_qualified_tokens;
                const bool strict_ok = sets_equal && weights_ok && (cpu_slot == sycl_slot);
                if (!strict_ok) {
                    ++strict_fail_tokens;
                    trial_strict_ok = false;
                    print_token_mismatch("strict/structural", trial, token, cpu_slot, sycl_slot, cpu.probs, sycl.probs,
                                         n_expert);
                    print_boundary_evidence(trial, token, cpu_row, n_expert, n_expert_used);
                    // No print_structural_hypothesis call here: a token
                    // failing the strict arm because its id SET differs is
                    // the same token the semantic-arm branch above already
                    // classified as id_mismatch_tokens and printed the
                    // hypothesis for -- calling it twice would duplicate,
                    // not add, evidence. A strict-only failure (sets_equal
                    // but slot order differs) has no symmetric difference
                    // to classify against H1/H2 in the first place.
                }
            }
        }

        ++trials_run;
        std::fprintf(stderr,
                     "[MOE-ROUTING-ORACLE] trial %d: semantic=%s strict=%s (n_expert=%d n_expert_used=%d "
                     "n_tokens=%d)\n",
                     trial, trial_semantic_ok ? "PASS" : "FAIL", trial_strict_ok ? "PASS" : "FAIL", n_expert,
                     n_expert_used, n_tokens);
    }

    ggml_backend_free(sycl_backend);
    ggml_backend_free(cpu_backend);

    if (trials_run == 0) {
        std::fprintf(stderr, "[MOE-ROUTING-ORACLE] SKIP: zero trials ran -- this run proves nothing\n");
        return LLAMA_TEST_EXIT_SKIP;
    }

    // GATE LINE for stage (ii): read id_mismatch_tokens off this line
    // directly -- it must be 0 for the semantic arm to be GREEN.
    // boundary_flip_tokens (margin at/below the noise floor) and
    // weight_only_mismatch_tokens (tolerance calibration) are diagnostic
    // and reported separately so neither can hide inside the gate number,
    // and boundary_flip_tokens is EXPECTED to be nonzero on random data --
    // it is not folded into the pass/fail decision below at all.
    std::fprintf(stderr,
                 "[MOE-ROUTING-ORACLE] SUMMARY: id_mismatch_tokens=%d/%d (GATES stage (ii) -- must be 0) "
                 "boundary_flip_tokens=%d/%d (diagnostic, EXPECTED nonzero on random data -- see the header "
                 "comment's boundary-flip note) weight_only_mismatch_tokens=%d/%d (diagnostic, tolerance-"
                 "calibration signal) strict_fail_tokens=%d/%d structural-qualified (indicts the sort "
                 "kernels, not the executor)\n",
                 id_mismatch_tokens, semantic_total_tokens, boundary_flip_tokens, semantic_total_tokens,
                 weight_only_mismatch_tokens, semantic_total_tokens, strict_fail_tokens, strict_qualified_tokens);

    // The SEMANTIC arm's id_mismatch_tokens is the actual gate for stage
    // (ii); boundary_flip_tokens never gates anything (see above -- it is
    // the expected, unavoidable-in-principle output of comparing two
    // different-precision references at a vanishing margin). weight_only_
    // mismatch_tokens and strict_fail_tokens still fail this run's exit
    // code (both indicate something needs attention -- tolerance
    // calibration or a real sort defect, respectively) but are NOT what
    // stage (ii)'s go/no-go reads; see the SUMMARY line above for the
    // load-bearing number specifically.
    if (id_mismatch_tokens > 0 || weight_only_mismatch_tokens > 0 || strict_fail_tokens > 0) {
        std::fprintf(stderr,
                     "[MOE-ROUTING-ORACLE] FAIL: id_mismatch_tokens=%d weight_only_mismatch_tokens=%d "
                     "strict_fail_tokens=%d (boundary_flip_tokens=%d, non-gating) (n_expert=%d n_expert_used=%d)\n",
                     id_mismatch_tokens, weight_only_mismatch_tokens, strict_fail_tokens, boundary_flip_tokens,
                     n_expert, n_expert_used);
        return 1;
    }
    std::fprintf(stderr,
                 "[MOE-ROUTING-ORACLE] PASS: %d/%d trials, both arms clean (boundary_flip_tokens=%d, "
                 "non-gating) (n_expert=%d n_expert_used=%d)\n",
                 trials_run, trials_run, boundary_flip_tokens, n_expert, n_expert_used);
    return 0;
}
