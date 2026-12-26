//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

#include "fattn-onednn.hpp"

#include "sycl-kernel-profiler.hpp"

#if GGML_SYCL_DNNL

#    include "common.hpp"
#    include "fattn-common.hpp"
#    include "fattn-causal-tile.hpp"
#    include "fattn-onednn-chunk.hpp"

#    include <cmath>
#    include <cstdio>
#    include <mutex>
#    include <string>

using namespace dnnl::graph;
using lt       = logical_tensor;
using layout_t = lt::layout_type;
using dim_t    = lt::dim;
using dims_t   = lt::dims;
using dt       = lt::data_type;

// Per-context SDPA cache. Stored as an opaque unique_ptr inside
// ggml_backend_sycl_context to avoid pulling graph headers into common.hpp.
// Created on first use, freed at context teardown via SdpaCacheDeleter.
//
// This global mutex guards ONLY the cache allocation race (first call on a given
// context). Once the cache exists, all further accesses use the per-cache
// `cache->m` — so multi-GPU workloads with one cache per context do not serialise
// across devices.
static std::mutex g_sdpa_cache_init_mutex;

static sdpa_partition_cache * get_or_create_cache(ggml_backend_sycl_context & ctx) {
    std::lock_guard<std::mutex> lock(g_sdpa_cache_init_mutex);
    if (!ctx.sdpa_cache) {
        auto cache = std::make_unique<sdpa_partition_cache>();
        ctx.sdpa_cache.reset(cache.release());
    }
    return static_cast<sdpa_partition_cache *>(ctx.sdpa_cache.get());
}

void ggml_sycl_sdpa_cache_destroy(void * ptr) {
    std::unique_ptr<sdpa_partition_cache> cache(static_cast<sdpa_partition_cache *>(ptr));
    // Two separate safety claims at play here:
    //   1. The CACHE (this object) is never destroyed concurrently with an
    //      inflight FA dispatch — ggml's backend-teardown contract runs
    //      after all pending graph work has drained. That is what makes
    //      destroying `cache` from here safe without a lock on `cache->m`.
    //   2. Entries in `cache->hits` (shared_ptr<sdpa_compiled_entry>) are
    //      separately shielded: any dispatch call that observed an entry
    //      holds its own shared_ptr across the unlock, so the entry
    //      outlives the map even if the map or cache were mutated. That
    //      property is used by the dispatch entry, NOT by this destroy —
    //      it is not what makes `cache` destruction below legal.
    // Per-entry USM scratch (`scale_owner`) is released by sdpa_compiled_entry's
    // mem_handle when the last shared_ptr drops during `cache` destruction.
}

// -------------------------------------------------------------------
// Eligibility gate
// -------------------------------------------------------------------
static ggml_sycl_onednn_fa_layout_plan ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason reason) {
    return { ggml_sycl_onednn_fa_layout_kind::REJECT, reason };
}

class onednn_fa_materialize_k_kernel;
class onednn_fa_materialize_v_kernel;
class onednn_fa_materialize_q_f32_kernel;

// Live (non-cached) parse of GGML_SYCL_FA_ONEDNN_D512_SCALE -- llama.cpp-bn5k
// item 2, a measurement hatch (default OFF) for the "CONSERVATIVE SCOPE,
// D > 256" gate below: when set, D>256 (i.e. D=512, since D>512 is rejected
// earlier by UNSUPPORTED_D) is screened by the same finite&&nonzero check
// D<=256 already uses, instead of the strict 1/sqrt(D) requirement, so
// gemma-3n's D=512 global layers (kq_scale=1.0) can be A/B'd against
// tile-d512 (llama.cpp-dtpk) without a code change. Declared in fattn.hpp and
// defined here (its only production call site is the plan() function below)
// so the host-only test suite can read the same parse rather than
// hand-rolling a second copy -- the dual-parse drift risk spec review
// already flagged for GGML_SYCL_FA_ONEDNN_D512 and GGML_SYCL_FA_TILE_D512
// (fattn.cpp). Deliberately NOT cached here, matching those two: the sole
// production caller below caches the result in its own function-local
// static, and the test suite wants the live value on every call to stay
// state-aware.
//
// Name chosen to avoid a near-anagram collision with the pre-existing
// GGML_SYCL_FA_ONEDNN_D512 kill switch (fattn.hpp) -- that variable gates
// whether D=512 traffic reaches this planner AT ALL; this one only changes
// what the planner does with the scale once asked. "GGML_SYCL_ONEDNN_FA_
// D512" (transposing FA/ONEDNN) was considered and rejected for exactly that
// reason: two independently-acting switches whose names differ only in
// token order is a footgun for anyone typing an A/B script by hand.
bool ggml_sycl_fa_onednn_d512_scale_relaxed() {
    const char * e = std::getenv("GGML_SYCL_FA_ONEDNN_D512_SCALE");
    return e ? (std::atoi(e) != 0) : false;
}

ggml_sycl_onednn_fa_layout_plan ggml_sycl_flash_attn_ext_onednn_plan(const fattn_params & params,
                                                                     int                  H_q,
                                                                     int                  H_kv,
                                                                     bool                 kv_is_fp8,
                                                                     bool                 multi_seq) {
    // Two query rows and up. One row is decode: it stays on the decode kernel, inside the recorded graph. A compiled
    // partition is keyed by the row count and the exact KV length, which llama pads to 256 cells, so rows 2 to 7 add at
    // most 6 partitions per attention shape (head size, head counts, scale, K/V strides) for every 256 cells the KV
    // grows. The cache evicts nothing. (llama.cpp-l7tz: on the tile kernels a pass of 2 to 6 rows of Glimmer Q8 on the
    // B70 took 96 to 120 ms, here 61 to 63.)
    // GGML_SYCL_FA_ONEDNN_MIN_NCOLS=N moves the floor; 0 disables it (all batch sizes).
    static const int onednn_min_ncols = []() {
        const char * e = std::getenv("GGML_SYCL_FA_ONEDNN_MIN_NCOLS");
        return e ? std::atoi(e) : 2;
    }();
    if (params.ne01 < onednn_min_ncols) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::BELOW_MIN_NCOLS);
    }
    if (params.sinks) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::SINKS_UNSUPPORTED);
    }
    if (params.logit_softcap != 0) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::SOFTCAP_UNSUPPORTED);
    }
    if (params.max_bias != 0.0f) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::MAX_BIAS_UNSUPPORTED);
    }
    if (kv_is_fp8) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::FP8_KV_UNSUPPORTED);
    }
    if (multi_seq) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::MULTI_SEQ_UNSUPPORTED);
    }
    if (params.ne03 != 1 || params.ne13 != 1 || (params.mask && params.ne33 != 1)) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::BATCH_UNSUPPORTED);
    }
    if (params.use_paged_attn || params.use_paged_layout || params.block_table || params.seq_lens) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::PAGED_UNSUPPORTED);
    }
    if (params.ne00 > 512) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::UNSUPPORTED_D);
    }
    // GENERALIZED (llama.cpp-p0f5): the compiled partition's softmax divisor
    // used to be derived from D alone (`sqrt(D)`, see build_and_compile_sdpa),
    // so the graph was only valid for models supplying params.scale ==
    // 1/sqrt(D). phi2 does not: it pre-scales Q by 1/sqrt(n_embd_head) in the
    // graph and hands build_attn a kq_scale of 1.0 (src/models/phi2.cpp) --
    // and it is not alone. SEVEN in-tree archs pre-scale Q the same way: phi2,
    // gemma2, gemma3, gemma-embedding, gemma3n, gemma4, gemma4-assistant.
    // gemma4's D=256 SWA layers are the hardware-evidence case for this ticket
    // (llama.cpp-p0f5 c-bnd0): forced onto a native kernel by this gate, they
    // measured ~56% of a gemma-4-E4B pp512 pass on the B50.
    //
    // The fix (see build_and_compile_sdpa and sdpa_shape_key::scale) writes
    // the REAL runtime divisor 1/params.scale into scale_usm at partition-
    // build time instead of assuming sqrt(D), and keys the compiled-partition
    // cache on the scale so two models with different scales never reuse each
    // other's baked divisor. That makes the only requirement left here that
    // the value is usable as a divisor at all: finite and nonzero. Zero would
    // divide-by-zero and non-finite (NaN/Inf) would poison every downstream
    // element; both are rejected here rather than at the Divide op.
    //
    // ---- Why the check sits HERE, and not earlier ----------------------------
    // It must stay AFTER the softcap check. ggml_sycl_flash_attn_ext does
    // `scale /= logit_softcap` when a softcap is set (fattn.cpp, where
    // params.scale is filled in), so a softcap model's params.scale is ALREADY
    // divided by the time it gets here -- screening softcap out first keeps
    // that adjustment intact for whatever reads params.scale next. (The old
    // "must stay after the D range check" reason no longer applies: this
    // predicate does not read params.ne00 any more.)
    //
    // ggml_sycl_flash_attn_ext_onednn asserts a related invariant at execute
    // time -- not this formula, but that the cached entry it is about to use
    // was compiled for a bit-identical scale (see the assertion there and
    // sdpa_compiled_entry::scale). That assertion is a defensive backstop
    // against a cache bug, not a second copy of this check.
    //
    // CONSERVATIVE SCOPE, D > 256: gemma-3n's D=512 global-attention layers
    // are pre-scaled-Q too (f_attention_scale=1.0, same pattern), but D=512
    // has no fallback kernel of its own other than tile-d512 (llama.cpp-dtpk),
    // which was JUST verified as gemma's correctness-checked D=512 route.
    // Letting D=512 traffic newly fall onto oneDNN here would be a second,
    // untested change this ticket does not evaluate or regression-test, so
    // D>256 (i.e. exactly D=512, since D>512 is already rejected above by
    // UNSUPPORTED_D) keeps the OLD strict 1/sqrt(D) requirement BY DEFAULT.
    // Lifting this for D=512 -- after its own regression battery -- is
    // tracked as follow-up, not bundled here. See
    // ggml_sycl_fattn_d512_onednn_admissible (fattn.cpp), which inherits this
    // scope unchanged because it calls this same plan function and has no
    // separate scale screen of its own.
    //
    // GGML_SYCL_FA_ONEDNN_D512_SCALE=1 (llama.cpp-bn5k item 2, measurement
    // hatch, default OFF): lets D>256 reach the SAME finite&&nonzero screen
    // D<=256 already uses above, instead of the strict 1/sqrt(D) check below
    // -- so gemma-3n's D=512 global layers can be A/B'd against tile-d512
    // (llama.cpp-dtpk) without a code change. Deliberately a DIFFERENT switch
    // from GGML_SYCL_FA_ONEDNN_D512 (fattn.hpp/fattn.cpp, ggml_sycl_fa_onednn_
    // d512_enabled()): that one gates whether D=512 traffic reaches this
    // planner AT ALL (vs. tile-d512/CPU); this one only changes what the
    // planner does with the scale once it is asked. Turning this hatch on
    // does NOT by itself move the default -- see ggml_sycl_fa_onednn_d512_
    // scale_relaxed()'s doc comment for why this is not cached at that
    // accessor and why the name was deliberately NOT the near-anagram of the
    // D512 kill switch's name (GGML_SYCL_FA_ONEDNN_D512 vs. ...D512_SCALE):
    // a name differing only in whether "FA"/"ONEDNN" are transposed would be
    // a live footgun for anyone typing an A/B script by hand.
    if (params.scale == 0.0f || !std::isfinite(params.scale)) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::SCALE_UNSUPPORTED);
    }
    static const bool onednn_d512_scale_relaxed = ggml_sycl_fa_onednn_d512_scale_relaxed();
    if (params.ne00 > 256 && !onednn_d512_scale_relaxed &&
        std::fabs(1.0f / params.scale - sqrtf(static_cast<float>(params.ne00))) >= 1e-3f) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::SCALE_UNSUPPORTED);
    }
    if (params.ne11 <= 0) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::EMPTY_KV);
    }
    if (H_q <= 0 || H_kv <= 0 || (H_q % H_kv) != 0) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::HEAD_RATIO_UNSUPPORTED);
    }
    // The compiled partition is built with Q/K/V dtypes taken from
    // params.*_type. The scalar divisor is allocated with the same dtype as Q,
    // so Mistral-style F32 Q + F16 KV can use the oneDNN PP path.
    if (params.Q_type != GGML_TYPE_F16 && params.Q_type != GGML_TYPE_F32) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::Q_TYPE_UNSUPPORTED);
    }
    if (params.K_type != GGML_TYPE_F16) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::K_TYPE_UNSUPPORTED);
    }
    if (params.V_type != GGML_TYPE_F16) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::V_TYPE_UNSUPPORTED);
    }
    if (params.mask && params.mask_type != GGML_TYPE_F16 && params.mask_type != GGML_TYPE_F32) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::MASK_TYPE_UNSUPPORTED);
    }
    // A mask with a head axis (ne32 > 1) holds a different bias per Q head,
    // which ggml applies as head % ne32. The SDPA graph below describes the
    // mask with extent 1 on every head axis, so such a mask would get head 0's
    // rows on every head: silently wrong attention (llama.cpp-44d0).
    // Inkling 2 Mini builds this shape (a per-head relative-position bias
    // folded into the mask, src/llama-graph.cpp), but its node also carries
    // sinks and is declined earlier, by SINKS_UNSUPPORTED; this check is what
    // stops a sinks-free per-head mask.
    // Declining is the chosen simple form, not the only possible one: the
    // descriptor could take a real head extent and stride for some shapes
    // (ne32 == H_q, or ne32 == N_rep in the 5-D GQA view), each of which would
    // need its own device verification. The fallback kernels index the mask
    // by head % ne32 (xmx_v2 and tile_f16; tile_d512 since llama.cpp-44d0's
    // fattn-tile.hpp fix). ne32 is 0 when there is no mask, hence the pointer
    // test. The mask's sequence axis (ne33) needs no check here: anything but
    // 1 is BATCH_UNSUPPORTED above.
    if (params.mask && params.ne32 != 1) {
        return ggml_sycl_onednn_fa_reject(ggml_sycl_onednn_fa_layout_reason::MASK_PER_HEAD_UNSUPPORTED);
    }

    // oneDNN Graph SDPA can represent MHA as 4-D (batch,H,S,D) and GQA/MQA as
    // 5-D (batch,H_kv,N_rep,S,D). The direct GQA/MQA path still requires a
    // contiguous K/V token-D plane. When nc_stride != D, the planner can either
    // ask the unified-cache-backed materializer for dense f16 K/V before the
    // oneDNN execute, or hand the strided K/V straight to it; which one it does
    // is the policy decided immediately below.
    //
    // ---- POLARITY: DIRECT is the DEFAULT. Materialization is now the opt-in. --
    // Unset and GGML_SYCL_FA_ONEDNN_MATERIALIZE=0 plan DIRECT for these shapes;
    // =1 opts back into the dense f16 K/V repack. THIS IS THE REVERSE OF WHAT
    // THIS BLOCK SAID BEFORE 2026-08-10 -- the variable was introduced by
    // llama.cpp-l7rt defaulting ON, purely as a measurement axis, and the owner
    // ruled on 2026-08-10 (llama.cpp-olpg) to ship DIRECT. Anything you read
    // elsewhere describing "default ON" predates that ruling.
    //
    // The evidence the ruling rests on (llama.cpp-l7rt, closed): DIRECT is
    // numerically correct at production shapes -- descriptor pair at D=16 and
    // D=128 within the fixture's unchanged tolerance, and the Mistral digit gate
    // exact in both states. The "teardown double-free" once recorded against the
    // direct path was a harness artifact, not a product defect: that measurement
    // patched this predicate and loaded a second libggml-sycl.so through
    // LD_LIBRARY_PATH, moving the source AND the loaded object together. Re-run
    // as a single binary, both arms exit rc=0 with no glibc diagnostic. On B50
    // pp512, five interleaved pairs put DIRECT at worst at parity, with three
    // pairs ahead; the magnitude is deliberately not quoted -- the pairs were
    // anti-correlated, so the direction is what the data supports.
    //
    // =1 REMAINS THE A/B AXIS, and that is the reason this predicate survives the
    // flip rather than being deleted: it is what lets the decision be revisited
    // from any build with two env-var runs, no patching and no stashed library.
    // Keep it wired for that reason alone.
    //
    // INVARIANT -- THIS IS THE SINGLE materialize-vs-DIRECT DECISION SITE.
    // Every oneDNN FA dispatch reaches materialization through this predicate
    // and no other; that is what lets one variable cover all traffic, and what
    // makes tests/test-sycl-fattn-onednn-gates.cpp a true guardian of it.
    // Measured, not assumed: flipping this one predicate moved 64 of 64 Mistral
    // dispatches (llama.cpp-l7rt R0), a perfect complement. That complement is
    // also what makes the default flip a single-site change -- had a second site
    // existed, flipping here would have shipped a mixture of both policies.
    //
    // So do NOT add a second, independent materialize decision anywhere else --
    // a shortcut in the dispatch entry, a per-shape override at the cache
    // lookup, another getenv. A second site would leave the toggle covering only
    // part of the traffic, and an A/B taken through it would silently measure a
    // mixture of both policies while looking exactly like a clean result.
    // Extend THIS predicate instead.
    //
    // The `false` below is the shipped default (llama.cpp-olpg). Changing it is
    // a product decision, not a tuning tweak: tests/test-sycl-fattn-onednn-
    // gates.cpp pins this polarity from the other side and goes red if the two
    // disagree.
    static const bool onednn_materialize = []() {
        const char * e = std::getenv("GGML_SYCL_FA_ONEDNN_MATERIALIZE");
        return e ? (std::atoi(e) != 0) : false;
    }();
    const int64_t k_nc_stride = params.nb11 / (int64_t) sizeof(sycl::half);
    const int64_t v_nc_stride = params.nb21 / (int64_t) sizeof(sycl::half);
    const int64_t D           = params.ne00;
    if (onednn_materialize && (H_q != H_kv) && (k_nc_stride != D || v_nc_stride != D)) {
        return { ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED,
                 ggml_sycl_onednn_fa_layout_reason::KV_NC_STRIDE_MISMATCH };
    }
    (void) H_q;
    (void) H_kv;
    return { ggml_sycl_onednn_fa_layout_kind::DIRECT, ggml_sycl_onednn_fa_layout_reason::OK };
}

bool ggml_sycl_flash_attn_ext_onednn_eligible(const fattn_params & params,
                                              int                  H_q,
                                              int                  H_kv,
                                              bool                 kv_is_fp8,
                                              bool                 multi_seq) {
    const ggml_sycl_onednn_fa_layout_plan plan =
        ggml_sycl_flash_attn_ext_onednn_plan(params, H_q, H_kv, kv_is_fp8, multi_seq);
    return plan.kind == ggml_sycl_onednn_fa_layout_kind::DIRECT;
}

bool ggml_sycl_flash_attn_ext_onednn_materialization_desc(const fattn_params &                       params,
                                                          int                                        H_q,
                                                          int                                        H_kv,
                                                          int                                        target_device,
                                                          ggml_sycl_onednn_fa_materialization_desc * out) {
    if (!out) {
        return false;
    }
    *out = {};

    const ggml_sycl_onednn_fa_layout_plan plan =
        ggml_sycl_flash_attn_ext_onednn_plan(params, H_q, H_kv, params.kv_is_fp8, params.n_seqs > 1);
    if (plan.kind == ggml_sycl_onednn_fa_layout_kind::REJECT) {
        return false;
    }
    if (H_q <= 0 || H_kv <= 0 || (H_q % H_kv) != 0) {
        return false;
    }

    const int64_t elem_size = (int64_t) sizeof(sycl::half);
    if (params.ne00 <= 0 || params.ne11 <= 0 || params.ne12 <= 0 || params.ne10 != params.ne00) {
        return false;
    }
    if (params.K_type != GGML_TYPE_F16 || params.V_type != GGML_TYPE_F16) {
        return false;
    }
    if (params.nb11 < elem_size || params.nb12 < elem_size || params.nb21 < elem_size || params.nb22 < elem_size) {
        return false;
    }

    const int64_t dense_token_nb = (int64_t) params.ne00 * elem_size;
    const int64_t dense_head_nb  = dense_token_nb * (int64_t) params.ne11;
    const int64_t dense_batch_nb = dense_head_nb * (int64_t) params.ne12;

    out->required         = (plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED);
    out->target_device    = target_device;
    out->D                = params.ne00;
    out->n_kv             = params.ne11;
    out->H_q              = H_q;
    out->H_kv             = H_kv;
    out->n_rep            = H_q / H_kv;
    out->bytes_per_tensor = out->required ? (size_t) dense_batch_nb : 0;
    out->k_src_nb1        = params.nb11;
    out->k_src_nb2        = params.nb12;
    out->k_src_nb3        = params.nb13;
    out->v_src_nb1        = params.nb21;
    out->v_src_nb2        = params.nb22;
    out->v_src_nb3        = params.nb23;
    out->k_target_nb1     = dense_token_nb;
    out->k_target_nb2     = dense_head_nb;
    out->k_target_nb3     = dense_batch_nb;
    out->v_target_nb1     = dense_token_nb;
    out->v_target_nb2     = dense_head_nb;
    out->v_target_nb3     = dense_batch_nb;
    return true;
}

size_t ggml_sycl_onednn_fa_materialized_src_offset(const ggml_sycl_onednn_fa_materialization_desc & desc,
                                                   bool                                             value_tensor,
                                                   int                                              h,
                                                   int                                              t,
                                                   int                                              d) {
    const int64_t nb1 = value_tensor ? desc.v_src_nb1 : desc.k_src_nb1;
    const int64_t nb2 = value_tensor ? desc.v_src_nb2 : desc.k_src_nb2;
    return (size_t) h * (size_t) nb2 + (size_t) t * (size_t) nb1 + (size_t) d * sizeof(sycl::half);
}

size_t ggml_sycl_onednn_fa_materialized_dst_offset(const ggml_sycl_onednn_fa_materialization_desc & desc,
                                                   int                                              h,
                                                   int                                              t,
                                                   int                                              d) {
    return (size_t) h * (size_t) desc.k_target_nb2 + (size_t) t * (size_t) desc.k_target_nb1 +
           (size_t) d * sizeof(sycl::half);
}

static sycl::event ggml_sycl_onednn_fa_materialize_one(sycl::queue &                                    stream,
                                                       const char *                                     src,
                                                       char *                                           dst,
                                                       const ggml_sycl_onednn_fa_materialization_desc & desc,
                                                       bool                                             value_tensor) {
    const int H_kv = desc.H_kv;
    const int n_kv = desc.n_kv;
    const int D    = desc.D;

    const int64_t src_nb1 = value_tensor ? desc.v_src_nb1 : desc.k_src_nb1;
    const int64_t src_nb2 = value_tensor ? desc.v_src_nb2 : desc.k_src_nb2;
    const int64_t dst_nb1 = value_tensor ? desc.v_target_nb1 : desc.k_target_nb1;
    const int64_t dst_nb2 = value_tensor ? desc.v_target_nb2 : desc.k_target_nb2;

    if (value_tensor) {
        return ggml_sycl_profile_op(stream, "sycl.fattn_materialize", [&] {
            return stream.parallel_for<onednn_fa_materialize_v_kernel>(
                sycl::range<3>((size_t) H_kv, (size_t) n_kv, (size_t) D), [=](sycl::id<3> idx) {
                    const int    h = (int) idx[0];
                    const int    t = (int) idx[1];
                    const int    d = (int) idx[2];
                    const size_t src_off =
                        (size_t) h * (size_t) src_nb2 + (size_t) t * (size_t) src_nb1 + (size_t) d * sizeof(sycl::half);
                    const size_t dst_off =
                        (size_t) h * (size_t) dst_nb2 + (size_t) t * (size_t) dst_nb1 + (size_t) d * sizeof(sycl::half);
                    reinterpret_cast<sycl::half *>(dst + dst_off)[0] =
                        reinterpret_cast<const sycl::half *>(src + src_off)[0];
                });
        });
    }
    return ggml_sycl_profile_op(stream, "sycl.fattn_materialize", [&] {
        return stream.parallel_for<onednn_fa_materialize_k_kernel>(
            sycl::range<3>((size_t) H_kv, (size_t) n_kv, (size_t) D), [=](sycl::id<3> idx) {
                const int    h = (int) idx[0];
                const int    t = (int) idx[1];
                const int    d = (int) idx[2];
                const size_t src_off =
                    (size_t) h * (size_t) src_nb2 + (size_t) t * (size_t) src_nb1 + (size_t) d * sizeof(sycl::half);
                const size_t dst_off =
                    (size_t) h * (size_t) dst_nb2 + (size_t) t * (size_t) dst_nb1 + (size_t) d * sizeof(sycl::half);
                reinterpret_cast<sycl::half *>(dst + dst_off)[0] =
                    reinterpret_cast<const sycl::half *>(src + src_off)[0];
            });
    });
}

static bool ggml_sycl_flash_attn_ext_onednn_materialize_q_f32(const fattn_params &                  params,
                                                              int                                   target_device,
                                                              sycl::queue &                         stream,
                                                              ggml_sycl_onednn_fa_materialized_kv * out,
                                                              int32_t *                             out_nb1,
                                                              int64_t *                             out_nb2,
                                                              int64_t *                             out_nb3) {
    if (!out || !out_nb1 || !out_nb2 || !out_nb3 || params.Q_type != GGML_TYPE_F32 || !params.Q) {
        return false;
    }
    if (params.ne00 <= 0 || params.ne01 <= 0 || params.ne02 <= 0 || params.ne03 != 1 || target_device < 0) {
        return false;
    }

    const int64_t D       = params.ne00;
    const int64_t n_q     = params.ne01;
    const int64_t H_q     = params.ne02;
    const int64_t dst_nb1 = D * (int64_t) sizeof(sycl::half);
    const int64_t dst_nb2 = dst_nb1 * n_q;
    const int64_t dst_nb3 = dst_nb2 * H_q;
    const size_t  q_bytes = (size_t) dst_nb3;

    ggml_sycl::alloc_request req{};
    req.queue                               = &stream;
    req.device                              = target_device;
    req.size                                = q_bytes;
    req.intent.role                         = ggml_sycl::alloc_role::GRAPH_TMP;
    req.intent.category                     = ggml_sycl::runtime_category::GRAPH;
    req.intent.cohort_id                    = "onednn-fa-q-materialized";
    req.intent.constraints.must_device      = true;
    req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::RUNTIME;

    out->Q = ggml_sycl::unified_allocate(req);
    if (!out->Q.valid()) {
        return false;
    }
    auto q_resolved = out->Q.resolve(target_device);
    if (!q_resolved || !q_resolved.on_device) {
        out->Q = {};
        return false;
    }

    char *        dst     = static_cast<char *>(q_resolved.ptr);
    const char *  src     = params.Q;
    const int64_t src_nb1 = params.nb01;
    const int64_t src_nb2 = params.nb02;

    // No host wait here -- the repack event is threaded
    // into dnnl::graph::sycl_interop::execute(..., deps) by the caller
    // instead (see ggml_sycl_flash_attn_ext_onednn). The try/catch still
    // guards synchronous submission failure (e.g. a queue already in an
    // error state); an async device-side fault in the kernel body is not
    // observable here without a wait, matching the no-host-waits convention
    // used elsewhere in this backend (see e.g. ggml_sycl_graph_safe_memcpy).
    try {
        out->q_evt = ggml_sycl_profile_op(stream, "sycl.fattn_materialize", [&] {
            return stream.parallel_for<onednn_fa_materialize_q_f32_kernel>(
                sycl::range<3>((size_t) H_q, (size_t) n_q, (size_t) D), [=](sycl::id<3> idx) {
                    const int64_t h = (int64_t) idx[0];
                    const int64_t t = (int64_t) idx[1];
                    const int64_t d = (int64_t) idx[2];
                    const size_t  src_off =
                        (size_t) h * (size_t) src_nb2 + (size_t) t * (size_t) src_nb1 + (size_t) d * sizeof(float);
                    const size_t dst_off =
                        (size_t) h * (size_t) dst_nb2 + (size_t) t * (size_t) dst_nb1 + (size_t) d * sizeof(sycl::half);
                    reinterpret_cast<sycl::half *>(dst + dst_off)[0] =
                        static_cast<sycl::half>(reinterpret_cast<const float *>(src + src_off)[0]);
                });
        });
    } catch (const std::exception & e) {
        if (std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
            fprintf(stderr, "[SYCL] fattn: oneDNN materialized Q repack failed: %s\n", e.what());
        }
        out->Q = {};
        return false;
    } catch (...) {
        if (std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
            fprintf(stderr, "[SYCL] fattn: oneDNN materialized Q repack failed with unknown exception\n");
        }
        out->Q = {};
        return false;
    }

    *out_nb1 = (int32_t) dst_nb1;
    *out_nb2 = dst_nb2;
    *out_nb3 = dst_nb3;
    return true;
}

bool ggml_sycl_flash_attn_ext_onednn_materialize_kv(const ggml_sycl_onednn_fa_materialization_desc & desc,
                                                    const fattn_params &                             params,
                                                    sycl::queue &                                    stream,
                                                    ggml_sycl_onednn_fa_materialized_kv *            out) {
    if (!out) {
        return false;
    }
    *out = {};
    if (!desc.required) {
        return true;
    }
    if (!params.K || !params.V || desc.bytes_per_tensor == 0 || desc.target_device < 0) {
        return false;
    }

    ggml_sycl::alloc_request req{};
    req.queue                               = &stream;
    req.device                              = desc.target_device;
    req.size                                = desc.bytes_per_tensor;
    req.intent.role                         = ggml_sycl::alloc_role::KV;
    req.intent.category                     = ggml_sycl::runtime_category::KV_CACHE;
    req.intent.cohort_id                    = "onednn-fa-kv-materialized";
    req.intent.constraints.must_device      = true;
    req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::RUNTIME;

    out->K = ggml_sycl::unified_allocate(req);
    if (!out->K.valid()) {
        return false;
    }
    out->V = ggml_sycl::unified_allocate(req);
    if (!out->V.valid()) {
        out->K = {};
        return false;
    }

    auto k_resolved = out->K.resolve(desc.target_device);
    auto v_resolved = out->V.resolve(desc.target_device);
    if (!k_resolved || !v_resolved || !k_resolved.on_device || !v_resolved.on_device) {
        out->K = {};
        out->V = {};
        return false;
    }

    // No host wait here -- both repack events are
    // threaded into dnnl::graph::sycl_interop::execute(..., deps) by the
    // caller instead of being drained on the host before every SDPA execute.
    // If the V submit throws after K's repack kernel is already queued, K's
    // buffer must outlive that kernel: hand it to the reaper against its own
    // event instead of releasing it here (the caller's scope guard cannot
    // reach handles this helper has already reset).
    auto release_after_failure = [&]() {
        if (out->K.valid() && out->k_submitted) {
            std::vector<ggml_sycl::mem_handle> retained;
            retained.push_back(std::move(out->K));
            ggml_sycl::retain_handles_until_event(std::move(retained), out->k_evt);
        }
        out->K           = {};
        out->V           = {};
        out->k_submitted = false;
    };
    try {
        out->k_evt = ggml_sycl_onednn_fa_materialize_one(stream, params.K, static_cast<char *>(k_resolved.ptr), desc,
                                                         /*value_tensor=*/false);
        out->k_submitted = true;
        out->v_evt = ggml_sycl_onednn_fa_materialize_one(stream, params.V, static_cast<char *>(v_resolved.ptr), desc,
                                                         /*value_tensor=*/true);
    } catch (const std::exception & e) {
        if (std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
            fprintf(stderr, "[SYCL] fattn: oneDNN materialized K/V repack failed: %s\n", e.what());
        }
        release_after_failure();
        return false;
    } catch (...) {
        if (std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
            fprintf(stderr, "[SYCL] fattn: oneDNN materialized K/V repack failed with unknown exception\n");
        }
        release_after_failure();
        return false;
    }
    return true;
}

// -------------------------------------------------------------------
// Graph builder helpers
// -------------------------------------------------------------------

// Build logical tensors and ops for the 5-op SDPA pattern.
// Returns the list of input/output logical_tensors needed for compile and execute.
//
// Pattern: MatMul(Q, K^T) -> Divide(scale) -> [Add(mask)] -> SoftMax -> MatMul(V)
//
// For non-GQA (H_q == H_kv): Q/K/V are 4-D (batch, H, S, D).
// For GQA     (H_q != H_kv): Q is 5-D (batch, H_kv, N_rep, S, D);
//                              K/V are 5-D (batch, H_kv, 1, S, D).
// The same pointer is used — only the logical_tensor dims/strides differ.
// RAII wrapper for build output. Owns `scale_usm` through `scale_owner` until
// the caller transfers it into `sdpa_compiled_entry`. If any exception fires
// between build_and_compile_sdpa returning and the transfer completing (e.g.
// std::make_shared bad_alloc), the mem_handle destructor releases the buffer
// instead of leaking.
struct build_result {
    std::vector<lt>                 in_ports;
    std::vector<lt>                 out_ports;
    dnnl::graph::compiled_partition cp;
    ggml_sycl::mem_handle           scale_owner;
    void *                          scale_usm = nullptr;

    build_result()                                 = default;
    build_result(const build_result &)             = delete;
    build_result & operator=(const build_result &) = delete;

    build_result(build_result && o) noexcept :
        in_ports(std::move(o.in_ports)),
        out_ports(std::move(o.out_ports)),
        cp(std::move(o.cp)),
        scale_owner(std::move(o.scale_owner)),
        scale_usm(o.scale_usm) {
        o.scale_usm = nullptr;
    }

    build_result & operator=(build_result && o) noexcept {
        if (this != &o) {
            in_ports    = std::move(o.in_ports);
            out_ports   = std::move(o.out_ports);
            cp          = std::move(o.cp);
            scale_owner = std::move(o.scale_owner);
            scale_usm   = o.scale_usm;
            o.scale_usm = nullptr;
        }
        return *this;
    }

    ~build_result() = default;
};

static build_result build_and_compile_sdpa(const sdpa_shape_key & key, const dnnl::engine & eng, sycl::queue * stream) {
    const int  batch  = 1;
    const int  D      = key.D;
    const int  ncols  = key.ncols;
    const int  ne11   = key.ne11;
    const int  H_q    = key.H_q;
    const int  H_kv   = key.H_kv;
    const int  N_rep  = (H_kv > 0) ? (H_q / H_kv) : 1;
    const bool is_gqa = key.is_gqa;

    // Element-size lookup for the source types stored in the key.
    const size_t q_esz = ggml_type_size(static_cast<ggml_type>(key.Q_type));
    const size_t k_esz = ggml_type_size(static_cast<ggml_type>(key.K_type));
    const size_t v_esz = ggml_type_size(static_cast<ggml_type>(key.V_type));
    const size_t m_esz = key.has_mask ? ggml_type_size(static_cast<ggml_type>(key.mask_type)) : 1;

    // Map ggml_type -> oneDNN data_type for sources.
    auto to_dnnl_dt = [](int ggml_t) -> dt {
        switch (static_cast<ggml_type>(ggml_t)) {
            case GGML_TYPE_F16:
                return dt::f16;
            case GGML_TYPE_F32:
                return dt::f32;
            default:
                throw std::runtime_error("oneDNN SDPA: unsupported ggml_type for source tensor");
        }
    };

    const dt q_dt    = to_dnnl_dt(key.Q_type);
    const dt k_dt    = to_dnnl_dt(key.K_type);
    const dt v_dt    = to_dnnl_dt(key.V_type);
    const dt mask_dt = key.has_mask ? to_dnnl_dt(key.mask_type) : dt::f32;

    // Logical tensor IDs must be unique across the entire graph.
    size_t id = 0;

    // ---- Q / K / V shapes -------------------------------------------------
    // Strides for the source tensors come from the ggml tensor byte strides
    // (key.*_nb*) divided by element size. This is correct under arbitrary
    // ggml layouts including non-contiguous / permuted sources where the
    // hardcoded contiguous-stride formula would read garbage.
    //
    // ggml byte strides: nb[0]=elem_size, nb[1]=row stride, nb[2]=head stride,
    //                    nb[3]=batch stride. We use nb[1..3]; the innermost
    //                    element stride is always 1 element.

    dims_t q_dims, k_dims, v_dims, score_dims, out_dims;
    dims_t q_strides, k_strides, v_strides, score_strides, out_strides;

    // Element strides from ggml tensor nb (bytes) / element size.
    const dim_t q_s1 = static_cast<dim_t>(key.q_nb1 / (int64_t) q_esz);  // stride along Q rows (ncols dim)
    const dim_t q_s2 = static_cast<dim_t>(key.q_nb2 / (int64_t) q_esz);  // stride along Q heads
    const dim_t q_s3 = static_cast<dim_t>(key.q_nb3 / (int64_t) q_esz);  // stride along Q batch

    const dim_t k_s1 = static_cast<dim_t>(key.k_nb1 / (int64_t) k_esz);
    const dim_t k_s2 = static_cast<dim_t>(key.k_nb2 / (int64_t) k_esz);
    const dim_t k_s3 = static_cast<dim_t>(key.k_nb3 / (int64_t) k_esz);

    const dim_t v_s1 = static_cast<dim_t>(key.v_nb1 / (int64_t) v_esz);
    const dim_t v_s2 = static_cast<dim_t>(key.v_nb2 / (int64_t) v_esz);
    const dim_t v_s3 = static_cast<dim_t>(key.v_nb3 / (int64_t) v_esz);

    // Output is a dense f32 buffer in params.dst laid out as (batch, H_q, ncols, D).
    if (!is_gqa) {
        // 4-D non-GQA: (batch, H, S, D)
        q_dims     = { batch, H_q, ncols, D };
        k_dims     = { batch, H_kv, ne11, D };
        v_dims     = { batch, H_kv, ne11, D };
        score_dims = { batch, H_q, ncols, ne11 };
        out_dims   = { batch, H_q, ncols, D };

        // Q logical dims are (batch, H, ncols, D) mapped from ggml Q[D, ncols, H, batch]
        // dim0=batch <- nb3, dim1=H <- nb2, dim2=ncols <- nb1, dim3=D <- elem stride 1
        q_strides = { q_s3, q_s2, q_s1, 1 };
        k_strides = { k_s3, k_s2, k_s1, 1 };
        v_strides = { v_s3, v_s2, v_s1, 1 };

        // Score is an internal contiguous intermediate. Output writes directly
        // to ggml dst layout [D, H, ncols, batch], viewed as oneDNN logical
        // dims (batch, H, ncols, D).
        score_strides = { H_q * ncols * ne11, ncols * ne11, ne11, 1 };
        out_strides   = { H_q * ncols * D, D, H_q * D, 1 };
    } else {
        // 5-D GQA: Q=(batch, H_kv, N_rep, ncols, D), K/V=(batch, H_kv, 1, ne11, D)
        q_dims     = { batch, H_kv, N_rep, ncols, D };
        k_dims     = { batch, H_kv, 1, ne11, D };
        v_dims     = { batch, H_kv, 1, ne11, D };
        score_dims = { batch, H_kv, N_rep, ncols, ne11 };
        out_dims   = { batch, H_kv, N_rep, ncols, D };

        // Q is laid out in ggml as (D, ncols, H_q, batch) with H_q = H_kv * N_rep.
        // We reinterpret the H_q axis as (H_kv, N_rep) with head index
        //   h_q = kv_head * N_rep + rep
        // Stride along kv_head = N_rep * (stride along h_q) = N_rep * q_s2
        // Stride along rep     = q_s2
        q_strides = { q_s3, static_cast<dim_t>((int64_t) N_rep * q_s2), q_s2, q_s1, 1 };

        // K/V: ggml layout (D, ne11, H_kv, batch). The N_rep axis in the 5-D
        // view is broadcast — we express it with a zero-ish stride by reusing
        // the kv_head stride, since all N_rep reps share the same KV slice.
        k_strides = { k_s3, k_s2,
                      k_s2,  // N_rep axis == 1 → same stride as kv_head (broadcast)
                      k_s1, 1 };
        v_strides = { v_s3, v_s2, v_s2, v_s1, 1 };

        score_strides = { (dim_t) (H_kv * N_rep * ncols * ne11), (dim_t) (N_rep * ncols * ne11), (dim_t) (ncols * ne11),
                          (dim_t) (ne11), (dim_t) (1) };
        // Dense f32 ggml output layout [D, H_q, ncols, batch], viewed 5-D as
        // (batch, H_kv, N_rep, ncols, D) with h_q = kv_head*N_rep + rep.
        out_strides   = { (dim_t) (H_kv * N_rep * ncols * D), (dim_t) (N_rep * D), (dim_t) D, (dim_t) (H_q * D),
                          (dim_t) 1 };
    }

    // ---- Scale tensor (scalar, same dtype as Q) ---------------------------
    const dims_t scale_dims    = { 1 };
    const dims_t scale_strides = { 1 };

    // ---- Mask tensor -------------------------------------------------------
    // ggml mask shape: (ne30=ne11, ne31=ncols_padded, ne32=H_or_1, ne33=batch).
    // The row (ncols) dimension is padded (GGML_KQ_MASK_PAD) so the physical
    // row stride nb31 is != ncols*elem_size — use the real tensor byte stride.
    //
    // We only derive m_s1 (element stride along the ncols axis). A per-head
    // stride m_s2 was intentionally dropped: the oneDNN logical_tensor dims
    // we emit have extent 1 on every head axis. That is correct only because
    // the planner admits nothing but a head-broadcast mask (ne32 == 1) and a
    // single sequence (ne33 == 1); a per-head mask is declined there as
    // MASK_PER_HEAD_UNSUPPORTED (llama.cpp-44d0). Lifting that decline needs
    // a real head extent and stride here first.
    // The canonical oneDNN expression for a broadcast/extent-1 dim is
    // stride = 0 (see /opt/intel/oneapi/dnnl/2025.3/share/doc/dnnl/examples/
    // {gqa,sdpa}.cpp which use layout_type::strided + the natural dense
    // extent-1 stride). oneDNN never multiplies an extent-1 dim by its
    // stride when computing offsets, so a non-zero stride in those slots
    // reads the same memory; we still prefer 0 for intent clarity.
    //
    // Verified on Mistral-7B Q4_0 on Arc B580 (level_zero:0, seed 42 temp 0):
    // stride=0 in the head-axis slots produces the canonical
    // `6, 7, 8, 9, 10` smoke output.
    const dim_t m_s1 = key.has_mask ? static_cast<dim_t>(key.m_nb1 / (int64_t) m_esz) : 1;

    dims_t mask_dims, mask_strides;
    if (!is_gqa) {
        mask_dims    = { batch, 1, ncols, ne11 };
        mask_strides = { 0, 0, m_s1, 1 };
    } else {
        // 5-D GQA view: both head axes (H_kv, N_rep) have extent 1.
        mask_dims    = { batch, 1, 1, ncols, ne11 };
        mask_strides = { 0, 0, 0, m_s1, 1 };
    }

    // ---- Build logical tensors --------------------------------------------
    lt lt_q(id++, q_dt, q_dims, q_strides);
    lt lt_k(id++, k_dt, k_dims, k_strides);
    lt lt_scale(id++, q_dt, scale_dims, scale_strides);
    lt lt_v(id++, v_dt, v_dims, v_strides);

    // Intermediate f32 tensors
    lt lt_score(id++, dt::f32, score_dims, score_strides);
    lt lt_scaled(id++, dt::f32, score_dims, score_strides);
    lt lt_masked(id++, dt::f32, score_dims, score_strides);
    lt lt_probs(id++, q_dt, score_dims, score_strides);
    // Output is f32 directly into params.dst (no intermediate f16 buffer + cast).
    lt lt_out(id++, dt::f32, out_dims, out_strides);

    // ---- Ops ---------------------------------------------------------------
    op bmm1(id++, op::kind::MatMul, "bmm1");
    bmm1.set_attr<bool>(op::attr::transpose_b, true);
    bmm1.add_inputs({ lt_q, lt_k });
    bmm1.add_outputs({ lt_score });

    // oneDNN's SDPA pattern matcher is canonical — it matches MatMul → Divide,
    // NOT MatMul → Multiply (even though they are mathematically equivalent with
    // the reciprocal scalar). Using Multiply here splits the fused SDPA partition
    // and pushes execution onto a slower, less-tested path that has been observed
    // to produce garbled output on Mistral 7B. See
    // /opt/intel/oneapi/dnnl/.../examples/{gqa,sdpa}.cpp for the reference
    // canonical pattern. The scalar written at execute time compensates by
    // storing sqrt(D) (i.e. 1/params.scale) instead of params.scale.
    op div_op(id++, op::kind::Divide, "scale_div");
    div_op.add_inputs({ lt_score, lt_scale });
    div_op.add_outputs({ lt_scaled });

    // mask_add and softmax inputs depend on whether mask is present
    lt              lt_sfmx_in = lt_scaled;
    std::vector<lt> mask_lts;
    op *            add_op_ptr = nullptr;
    op              add_op_storage(id++, op::kind::Add, "mask_add");

    if (key.has_mask) {
        lt lt_mask(id++, mask_dt, mask_dims, mask_strides);
        add_op_storage.add_inputs({ lt_scaled, lt_mask });
        add_op_storage.add_outputs({ lt_masked });
        add_op_ptr = &add_op_storage;
        lt_sfmx_in = lt_masked;
        mask_lts.push_back(lt_mask);
    }

    op sfmx(id++, op::kind::SoftMax, "softmax");
    sfmx.set_attr<int64_t>(op::attr::axis, -1);
    // "inf_as_zero": for rows where every input is -inf (e.g. a causal mask
    // row with no attended KV positions), treat the output as all-zero
    // instead of NaN. Matches the reference oneDNN SDPA examples and is
    // required to get correct behaviour on masked prefill rows; without it
    // NaNs propagate from masked rows into bmm2 and scramble the output.
    sfmx.set_attr<std::string>(op::attr::mode, "inf_as_zero");
    sfmx.add_inputs({ lt_sfmx_in });
    sfmx.add_outputs({ lt_probs });

    op bmm2(id++, op::kind::MatMul, "bmm2");
    bmm2.add_inputs({ lt_probs, lt_v });
    bmm2.add_outputs({ lt_out });

    // ---- Graph ---------------------------------------------------------------
    dnnl::graph::graph sdpa_graph(dnnl::engine::kind::gpu);
    sdpa_graph.add_op(bmm1);
    sdpa_graph.add_op(div_op);
    if (add_op_ptr) {
        sdpa_graph.add_op(*add_op_ptr);
    }
    sdpa_graph.add_op(sfmx);
    sdpa_graph.add_op(bmm2);
    sdpa_graph.finalize();

    auto parts = sdpa_graph.get_partitions();
    if (parts.empty() || !parts[0].is_supported()) {
        throw std::runtime_error("oneDNN SDPA: no supported partition");
    }
    // Single-partition fusion is a PRECONDITION of the port binding below, not
    // an optimisation. `in_ports`/`out_ports` describe the whole graph's
    // boundary and the execute path binds out_ports[0] to params.dst. If oneDNN
    // declines to fuse the pattern it hands back several partitions, and the
    // leading one is then only a fragment whose output is an intermediate --
    // the softmax probabilities, ne11 wide rather than D wide. Binding that to
    // dst writes far past the end of the destination buffer (~32 MiB into
    // 8 MiB at Mistral pp512) and oneDNN reports no error, so the failure is a
    // silent device-memory overwrite. Refuse instead: this throw is caught by
    // the caller, which negative-caches the shape and returns false so native
    // FA handles it. Nothing is allocated or compiled before this point, so the
    // throw path has nothing to release. Kept fail-closed rather than
    // best-effort because a wrong bind cannot be detected downstream.
    //
    // tests/test-sycl-fattn-onednn-gates.cpp pins this guard by source contract
    // (it cannot build a multi-partition graph host-side) and matches the
    // condition text literally -- rewording the expression will fail that test.
    if (parts.size() != 1) {
        throw std::runtime_error("oneDNN SDPA: pattern split into " + std::to_string(parts.size()) +
                                 " partitions; single-partition fusion is required");
    }
    // Collect input ports in execution order: Q, K, scale, [mask], V
    std::vector<lt> in_ports;
    std::vector<lt> out_ports;
    in_ports.push_back(lt_q);
    in_ports.push_back(lt_k);
    in_ports.push_back(lt_scale);
    if (key.has_mask) {
        in_ports.insert(in_ports.end(), mask_lts.begin(), mask_lts.end());
    }
    in_ports.push_back(lt_v);
    out_ports.push_back(lt_out);

    // G0's second Graph-callback count: draws made during compile() that are still live when it returns
    // (predicted 0: the partition declares no constant tensor, so every draw is an execute's scratch).
    // The count is process-wide and live, so it is exact for the single-threaded G0 run: an execute's draw
    // on another thread over-counts, and its free landing here nets against a compile draw and under-counts.
    const int64_t draws_before = ggml_sycl::unified_cache_onednn_graph_live_draws();
    auto          cp           = parts[0].compile(in_ports, out_ports, eng);
    const int64_t draws_after  = ggml_sycl::unified_cache_onednn_graph_live_draws();
    if (draws_after > draws_before) {
        ggml_sycl::unified_cache_dump_counter_add(ggml_sycl::dump_counter::onednn_graph_compile_live_draws,
                                                  key.device_id, static_cast<uint64_t>(draws_after - draws_before));
    }

    // Allocate + populate the per-shape scalar divisor. Allocating here
    // (inside build_and_compile_sdpa, which the caller invokes under the
    // cache mutex) means the buffer is published as part of the entry only
    // after it is fully initialised — no write-site remains on the execute
    // path. The value is derived from `key.scale` (llama.cpp-p0f5): the
    // runtime softmax scale supplied by the call that missed the cache and
    // triggered this compile. `sdpa_shape_key::scale` is part of the cache
    // key, so a single buffer per compiled partition is still correct for
    // every future call that reuses it — any call with a different scale
    // misses the cache and compiles (and populates) its own entry instead of
    // reusing this one.
    const size_t scale_bytes = (q_dt == dt::f32) ? sizeof(float) : sizeof(sycl::half);
    const int    device      = ggml_sycl_get_device_id_from_queue(*stream);

    ggml_sycl::alloc_request scale_req{};
    scale_req.queue                                    = stream;
    scale_req.device                                   = device;
    scale_req.size                                     = scale_bytes;
    scale_req.intent.role                              = ggml_sycl::alloc_role::CONTROL;
    scale_req.intent.category                          = ggml_sycl::runtime_category::CONTROL;
    scale_req.intent.cohort_id                         = "onednn_sdpa_scale";
    scale_req.intent.constraints.must_host_pinned      = true;
    scale_req.intent.constraints.use_pinned_pool       = true;
    scale_req.intent.constraints.require_host_usm_base = true;

    ggml_sycl::alloc_handle scale_alloc{};
    if (!ggml_sycl::unified_alloc(scale_req, &scale_alloc) || !scale_alloc.ptr) {
        throw std::runtime_error("oneDNN SDPA: failed to allocate USM scale buffer");
    }

    ggml_sycl::mem_handle scale_owner =
        ggml_sycl::detail::from_legacy_owned_alloc(std::move(scale_alloc), GGML_LAYOUT_AOS);
    auto scale_r = scale_owner.resolve(device);
    if (!scale_r.ptr || scale_r.on_device) {
        throw std::runtime_error("oneDNN SDPA: scale buffer is not host-pinned USM");
    }

    // Local defense: the finite/nonzero invariant on `key.scale` is enforced
    // by the planner gate (SCALE_UNSUPPORTED, ggml_sycl_flash_attn_ext_onednn_
    // plan above) and re-checked by the runtime backstop assertion at execute
    // time -- both of which run at call sites OTHER than this one. This
    // function has no caller-independent guarantee of its own, so assert here
    // too, BEFORE the division below computes anything from key.scale (an
    // inequality/finiteness check after the fact would let the optimizer
    // treat the divide-by-zero/NaN as already having happened and drop the
    // check -- see the assertion-order lesson elsewhere in this codebase).
    GGML_ASSERT(key.scale != 0.0f && std::isfinite(key.scale) &&
                "oneDNN SDPA: build_and_compile_sdpa called with a zero/non-finite scale -- the planner gate "
                "(SCALE_UNSUPPORTED) should have rejected this shape before it ever reached compile");
    // We build the graph with op::kind::Divide (see div_op above, matching
    // oneDNN's canonical SDPA pattern), so the scalar written here must be the
    // RECIPROCAL of the runtime scale, not the scale itself.
    void *      scale_usm = scale_r.ptr;
    const float divisor   = 1.0f / key.scale;
    if (q_dt == dt::f32) {
        *static_cast<float *>(scale_usm) = divisor;
    } else {
        *static_cast<sycl::half *>(scale_usm) = static_cast<sycl::half>(divisor);
    }

    build_result r;
    r.in_ports    = std::move(in_ports);
    r.out_ports   = std::move(out_ports);
    r.cp          = std::move(cp);
    r.scale_owner = std::move(scale_owner);
    r.scale_usm   = scale_usm;
    return r;
}

// -------------------------------------------------------------------
// Main dispatch entry
// -------------------------------------------------------------------
bool ggml_sycl_flash_attn_ext_onednn(ggml_backend_sycl_context & ctx, const fattn_params & params) {
    dpct::queue_ptr stream = ctx.stream();

    const int H_q  = params.ne02;
    const int H_kv = params.ne12;
    const int D    = params.ne00;

    const bool                            multi_seq = (params.n_seqs > 1);
    const ggml_sycl_onednn_fa_layout_plan layout_plan =
        ggml_sycl_flash_attn_ext_onednn_plan(params, H_q, H_kv, params.kv_is_fp8, multi_seq);
    if (layout_plan.kind == ggml_sycl_onednn_fa_layout_kind::REJECT) {
        return false;
    }
    // Admitted: the plan is not a reject. Every `return false` below is a fallback after admission,
    // counted with the site that took it (G1h scores executed == admitted and a fallback total of 0).
    ggml_sycl::unified_cache_dump_counter_add(ggml_sycl::dump_counter::onednn_sdpa_admitted, ctx.device);
    auto decline = [&ctx](const char * site) {
        ggml_sycl::unified_cache_dump_counter_add_key(ggml_sycl::dump_counter::onednn_sdpa_fallback_after_admit,
                                                      ctx.device, site);
        return false;
    };
    // oneDNN graph execute and the materialization allocation/repack are not
    // compatible with SYCL command graph recording. Follow the same policy as
    // DnnlMatMulWrapper: native FA handles recorded graphs.
    if (g_ggml_sycl_graph_recording) {
        return decline("graph_recording");
    }

    // oneDNN graph SYCL execute requires device USM for ALL input tensors.
    // Any of Q, K, V may be host-pinned (sycl::malloc_host) under
    // GGML_SYCL_HOST_COMPUTE, GGML_SYCL_KV_HOST, host-resident weight
    // streaming, or warmup; skip oneDNN in any of those cases and fall
    // back to the XMX/TILE kernel which tolerates mixed host/device inputs.
    //
    // Fast check via VA range: Intel Arc device USM is allocated in the high
    // GPU VA space (addresses >= 0x800000000000) while host-pinned USM uses
    // normal user-space VAs. This avoids the expensive sycl::get_pointer_type()
    // call which syncs the L0 driver.
    static constexpr uintptr_t kDeviceVAThreshold = (uintptr_t) 1 << 47;  // ~128 TB
    if (reinterpret_cast<uintptr_t>(params.Q) < kDeviceVAThreshold) {
        return decline("q_host");                                         // Q is host/mmap — skip oneDNN
    }
    if (reinterpret_cast<uintptr_t>(params.K) < kDeviceVAThreshold ||
        reinterpret_cast<uintptr_t>(params.V) < kDeviceVAThreshold) {
        return decline("kv_host");  // K/V source is host/mmap — skip oneDNN and native FA will handle it.
    }

    fattn_params                        active_params = params;
    ggml_sycl_onednn_fa_materialized_kv materialized{};

    // The Q/K/V repack kernels are submitted without a host wait, so any exit
    // from this function -- a resolve failure, the negative-cache hit, a JIT
    // compile failure, the scale guard, the catch block, or the success path
    // -- must keep the materialized buffers alive until the last kernel that
    // reads them completes. This guard is the single retain site: the success
    // path hands it execute()'s returned event (the terminal event for these
    // buffers, which are execute()'s own inputs via `deps`); every other exit
    // falls back to the last-submitted repack event, which suffices because
    // K, then V, then Q are always submitted in that order onto this same
    // in-order `*stream`, so the latest event's completion implies the rest.
    struct materialized_release_guard {
        ggml_sycl_onednn_fa_materialized_kv & m;
        sycl::event                           terminal;
        bool                                  have_terminal = false;

        ~materialized_release_guard() {
            try {
                sycl::event last_evt = terminal;
                bool        have_evt = have_terminal;
                if (!have_evt) {
                    if (m.K.valid() && m.k_submitted) {
                        last_evt = m.k_evt;
                        have_evt = true;
                    }
                    if (m.V.valid()) {
                        last_evt = m.v_evt;
                        have_evt = true;
                    }
                    if (m.Q.valid()) {
                        last_evt = m.q_evt;
                        have_evt = true;
                    }
                }
                if (!have_evt) {
                    return;
                }
                std::vector<ggml_sycl::mem_handle> retained;
                retained.reserve(3);
                if (m.Q.valid()) {
                    retained.push_back(std::move(m.Q));
                }
                if (m.K.valid()) {
                    retained.push_back(std::move(m.K));
                }
                if (m.V.valid()) {
                    retained.push_back(std::move(m.V));
                }
                if (!retained.empty()) {
                    ggml_sycl::retain_handles_until_event(std::move(retained), last_evt);
                }
            } catch (...) {
                // Destructors must not throw; this one may run while another
                // exception is already unwinding through the catch block at
                // the end of this function.
            }
        }
    } release_guard{ materialized };

    if (layout_plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED) {
        ggml_sycl_onednn_fa_materialization_desc desc{};
        if (!ggml_sycl_flash_attn_ext_onednn_materialization_desc(params, H_q, H_kv, ctx.device, &desc) ||
            !desc.required) {
            if (std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
                fprintf(stderr,
                        "[SYCL] fattn: oneDNN MATERIALIZE_REQUIRED_BUT_UNAVAILABLE descriptor rejected "
                        "D=%d ne01=%d ne11=%d H_q=%d H_kv=%d k_nb1=%d k_nb2=%lld v_nb1=%d v_nb2=%lld\n",
                        D, params.ne01, params.ne11, H_q, H_kv, params.nb11, (long long) params.nb12, params.nb21,
                        (long long) params.nb22);
            }
            return decline("materialize_desc");
        }
        if (!ggml_sycl_flash_attn_ext_onednn_materialize_kv(desc, params, *stream, &materialized)) {
            if (std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
                fprintf(stderr,
                        "[SYCL] fattn: oneDNN MATERIALIZE_REQUIRED_BUT_UNAVAILABLE allocation_or_repack_failed "
                        "D=%d ne01=%d ne11=%d H_q=%d H_kv=%d bytes=%zu\n",
                        D, params.ne01, params.ne11, H_q, H_kv, desc.bytes_per_tensor);
            }
            return decline("materialize_kv");
        }
        auto k_resolved = materialized.K.resolve(ctx.device);
        auto v_resolved = materialized.V.resolve(ctx.device);
        if (!k_resolved || !v_resolved) {
            if (std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
                fprintf(stderr,
                        "[SYCL] fattn: oneDNN MATERIALIZE_REQUIRED_BUT_UNAVAILABLE handle_resolve_failed "
                        "device=%d\n",
                        ctx.device);
            }
            return decline("materialize_resolve");
        }
        if (std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
            fprintf(stderr, "[SYCL] fattn: oneDNN MATERIALIZED D=%d ne01=%d ne11=%d H_q=%d H_kv=%d bytes=%zu\n", D,
                    params.ne01, params.ne11, H_q, H_kv, desc.bytes_per_tensor);
        }
        active_params.K    = static_cast<const char *>(k_resolved.ptr);
        active_params.V    = static_cast<const char *>(v_resolved.ptr);
        active_params.nb11 = (int32_t) desc.k_target_nb1;
        active_params.nb12 = (int32_t) desc.k_target_nb2;
        active_params.nb13 = desc.k_target_nb3;
        active_params.nb21 = (int32_t) desc.v_target_nb1;
        active_params.nb22 = (int32_t) desc.v_target_nb2;
        active_params.nb23 = desc.v_target_nb3;
    }
    if (active_params.Q_type == GGML_TYPE_F32) {
        int32_t q_nb1 = 0;
        int64_t q_nb2 = 0;
        int64_t q_nb3 = 0;
        if (!ggml_sycl_flash_attn_ext_onednn_materialize_q_f32(active_params, ctx.device, *stream, &materialized,
                                                               &q_nb1, &q_nb2, &q_nb3)) {
            if (std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
                fprintf(stderr, "[SYCL] fattn: oneDNN Q_F32_MATERIALIZE_FAILED D=%d ne01=%d H_q=%d\n", D,
                        active_params.ne01, H_q);
            }
            return decline("q_f32_materialize");
        }
        auto q_resolved = materialized.Q.resolve(ctx.device);
        if (!q_resolved || !q_resolved.on_device) {
            return decline("q_resolve");
        }
        active_params.Q      = static_cast<const char *>(q_resolved.ptr);
        active_params.Q_type = GGML_TYPE_F16;
        active_params.nb01   = q_nb1;
        active_params.nb02   = q_nb2;
        active_params.nb03   = q_nb3;
    }

    // llama.cpp-kx2a: with the Graph allocator on, every execute draws its scratch from this device's unified
    // cache. Without a cache the allocator refuses and returns nullptr, and oneDNN does not check that return:
    // it launches the partition with a null scratch pointer, which faults the device. Only a DIRECT op can
    // arrive here with no cache, because materializing K/V or Q allocates through the cache and creates it.
    // That is why the guard follows both materialize blocks: placed earlier, it would decline a DIRECT op with an
    // F32 Q whose own materialize would have created the cache.
    // Decline before any partition is compiled or executed. The decline keeps the op away from the allocator, so
    // the allocator's once-only warning no longer fires; warn once here instead, at WARN so a default-verbosity
    // run shows a device that reached SDPA dispatch with no cache.
    if (ggml_sycl::onednn_graph_allocator_enabled() &&
        ggml_sycl::get_existing_unified_cache_for_device(ctx.device) == nullptr) {
        static std::atomic<bool> warned{ false };
        if (!warned.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_WARN(
                "[SYCL] fattn: oneDNN SDPA declined on device %d: the device has no unified_cache to serve "
                "the Graph allocator's scratch, so the op falls back to native FA (only logged once)\n",
                ctx.device);
        }
        if (std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
            fprintf(stderr, "[SYCL] fattn: oneDNN declined: no_unified_cache device=%d\n", ctx.device);
        }
        return decline("no_unified_cache");
    }

    // llama.cpp-jwjz: one execute's Graph scratch grows with rows x ne11 (fattn-onednn-chunk.hpp), and
    // the allocator serves a request above its DIRECT cap outside the arena regardless. At ubatch 2048
    // and n_kv >= 4096 that overcommitted both cards once per layer. Split the op's query rows so every
    // execute stays within half the cap: a full chunk's buffer and the last chunk's buffer then fit
    // under the cap together. Each row's softmax and probability-times-V product depend only on that
    // row, so the chunks reproduce the single execute exactly. An op that already fits stays one
    // execute.
    const size_t chunk_budget = ggml_sycl::unified_cache_onednn_graph_scratch_direct_cap_bytes(ctx.device) / 2;
    ggml_sycl::onednn_fa_row_chunks chunks = ggml_sycl::onednn_fa_plan_row_chunks(
        active_params.ne01, active_params.ne11, H_q, ggml_type_size(active_params.Q_type), chunk_budget);

    // Causal tiles: params.causal_tile_rows is set only after the caller read the mask and proved it is the start-0
    // causal mask of a 512 x 512 op (fattn-causal-tile.hpp). Run the rows as that many tiles, each against the K/V
    // columns [0, k_end) its rows can attend: a column the mask sets to -inf adds exactly zero to the softmax. The
    // bits stayed equal only where they were measured (head dimension 128, checked by the caller; Gemma 4 E4B at 256
    // changed them). This is decided here, before the first execute, so a decline writes nothing and any other
    // shape runs as above.
    const bool tiled = params.causal_tile_rows == ggml_sycl::FATTN_CAUSAL_TILE_ROWS &&
                       layout_plan.kind == ggml_sycl_onednn_fa_layout_kind::DIRECT && chunks.n_chunks == 1 &&
                       active_params.ne01 == ggml_sycl::FATTN_CAUSAL_ROWS &&
                       active_params.ne11 == ggml_sycl::FATTN_CAUSAL_N_KV && active_params.mask != nullptr &&
                       active_params.mask_type == GGML_TYPE_F16;
    const ggml_sycl::fattn_causal_tile_plan tile_plan = ggml_sycl::fattn_causal_tile_plan_make();
    if (tiled) {
        chunks.rows      = tile_plan.rows;
        chunks.n_chunks  = tile_plan.n_tiles;
        chunks.tail_rows = tile_plan.rows;
    }

    sdpa_shape_key key;
    key.device_id = ctx.device;
    key.D         = D;
    key.ncols     = (int) chunks.rows;
    key.ne11      = active_params.ne11;
    key.H_q       = H_q;
    key.H_kv      = H_kv;
    key.has_mask  = (active_params.mask != nullptr);
    key.is_gqa    = (H_q != H_kv);
    key.scale     = active_params.scale;

    key.Q_type    = (int) active_params.Q_type;
    key.K_type    = (int) active_params.K_type;
    key.V_type    = (int) active_params.V_type;
    key.mask_type = (int) active_params.mask_type;

    key.q_nb1 = active_params.nb01;
    key.q_nb2 = active_params.nb02;
    key.q_nb3 = active_params.nb03;
    key.k_nb1 = active_params.nb11;
    key.k_nb2 = active_params.nb12;
    key.k_nb3 = active_params.nb13;
    key.v_nb1 = active_params.nb21;
    key.v_nb2 = active_params.nb22;
    key.v_nb3 = active_params.nb23;
    key.m_nb1 = key.has_mask ? active_params.nb31 : 0;
    key.m_nb2 = key.has_mask ? active_params.nb32 : 0;
    key.m_nb3 = key.has_mask ? active_params.nb33 : 0;

    // The last chunk differs only in its row count. The strides stay the op's own: a chunk is a row
    // range of the same tensors, reached by offsetting the base pointers below.
    sdpa_shape_key tail_key = key;
    tail_key.ncols          = (int) chunks.tail_rows;

    // A tiled run has one key per tile, each with its own K length.
    sdpa_shape_key tile_keys[ggml_sycl::FATTN_CAUSAL_MAX_TILES];
    for (int c = 0; tiled && c < tile_plan.n_tiles; ++c) {
        tile_keys[c]      = key;
        tile_keys[c].ne11 = tile_plan.k_end[c];
    }

    sdpa_partition_cache * cache = get_or_create_cache(ctx);
    if (layout_plan.kind == ggml_sycl_onednn_fa_layout_kind::DIRECT && std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
        fprintf(stderr,
                "[SYCL] fattn: oneDNN DIRECT D=%d ne01=%d ne11=%d H_q=%d H_kv=%d chunks=%lld rows=%lld tail=%lld "
                "tiled=%d\n",
                D, active_params.ne01, active_params.ne11, H_q, H_kv, (long long) chunks.n_chunks,
                (long long) chunks.rows, (long long) chunks.tail_rows, (int) tiled);
    }

    // ------------------------------------------------------------------
    // Cache lookup + (if needed) compile — all under the per-cache mutex.
    // ------------------------------------------------------------------
    // We hold `cache->m` across the JIT compile in the miss path. This:
    //   - closes the TOCTOU window where two threads racing the same shape
    //     both compile, one insert wins, the other insert leaks work.
    //   - prevents rehashing/erasing `cache->hits` while another thread is
    //     still holding a reference to an entry (combined with shared_ptr
    //     ownership below, even a stray erase on the reader side would be
    //     safe, but we don't need to rely on that).
    //
    // Downside: other shape keys block during a slow compile. In practice
    // there are only a handful of unique shapes per workload (they warm the
    // cache during the first few prefill calls) so this serialisation is
    // bounded and amortised. The alternative (per-key promise/future) is
    // meaningfully more complex for a one-time cost.
    //
    // Both partitions are acquired before any chunk is submitted, so a shape
    // that cannot compile declines before any chunk has run.
    std::shared_ptr<sdpa_compiled_entry> entry;
    std::shared_ptr<sdpa_compiled_entry> tail_entry;
    std::shared_ptr<sdpa_compiled_entry> tile_entries[ggml_sycl::FATTN_CAUSAL_MAX_TILES];
    {
        // lock_guard, not unique_lock: we never unlock manually, move, or wait
        // on a condition_variable. lock_guard is lighter (no owns_lock flag)
        // and makes the "scope-bound lock" intent explicit.
        std::lock_guard<std::mutex> lock(cache->m);

        // The keys to acquire and where each entry goes: the full and tail chunk, or one per tile.
        const int                              n_keys = tiled ? tile_plan.n_tiles : (tail_key.ncols != key.ncols) ? 2 : 1;
        const sdpa_shape_key *                 keys[ggml_sycl::FATTN_CAUSAL_MAX_TILES];
        std::shared_ptr<sdpa_compiled_entry> * slots[ggml_sycl::FATTN_CAUSAL_MAX_TILES];
        for (int i = 0; i < n_keys; ++i) {
            keys[i]  = tiled ? &tile_keys[i] : (i == 0 ? &key : &tail_key);
            slots[i] = tiled ? &tile_entries[i] : (i == 0 ? &entry : &tail_entry);
        }
        for (int i = 0; i < n_keys; ++i) {
            const sdpa_shape_key & k = *keys[i];

            // Negative cache — previous compile for this shape failed; fall through fast.
            if (cache->negative.count(k)) {
                return decline("negative_cache");
            }

            auto it = cache->hits.find(k);
            if (it != cache->hits.end()) {
                *slots[i] = it->second;  // shared_ptr copy; keeps the entry alive past unlock.
                continue;
            }

            // Cache miss — compile while holding the lock. oneDNN JIT is slow
            // (10-100ms) only on the first call for a new shape; subsequent
            // calls hit the fast-path above.
            dnnl::engine eng = ctx.engine_dnnl(stream);
            try {
                build_result r   = build_and_compile_sdpa(k, eng, stream);
                auto         ent = std::make_shared<sdpa_compiled_entry>();
                ent->cp          = std::move(r.cp);
                ent->in_ports    = std::move(r.in_ports);
                ent->out_ports   = std::move(r.out_ports);
                // Transfer per-shape USM scratch ownership to the entry.
                // `scale_usm` remains only the oneDNN ABI pointer; the mem_handle
                // releases the allocation when the last shared_ptr drops.
                ent->scale_owner = std::move(r.scale_owner);
                ent->scale_usm   = r.scale_usm;
                ent->scale       = k.scale;
                r.scale_usm      = nullptr;
                // Store under the key, retain our own shared_ptr copy for use
                // below (entry survives any future cache mutation).
                cache->hits[k]   = ent;
                *slots[i]        = std::move(ent);
            } catch (std::exception & e) {
                fprintf(stderr, "[SYCL] oneDNN SDPA compile failed for D=%d ncols=%d ne11=%d H_q=%d H_kv=%d: %s\n", D,
                        k.ncols, k.ne11, H_q, H_kv, e.what());
                cache->negative[k] = true;
                return decline("compile_failed");
            }
        }
        if (tiled) {
            entry      = tile_entries[0];  // the scale check below reads these two
            tail_entry = tile_entries[0];
        } else if (n_keys == 1) {
            tail_entry = entry;
        }
    }
    // ------------------------------------------------------------------
    // Lock released. `entry` and `tail_entry` are shared_ptrs — the compiled
    // partition, port lists, and per-shape `scale_usm` live as long as these
    // locals. `scale_usm` was populated exactly once inside
    // build_and_compile_sdpa (under the cache mutex) and is never written
    // again; the execute path only READS it. No race.
    // ------------------------------------------------------------------

    // ---- Wrap USM pointers as dnnl::graph::tensor ----------------------------
    dnnl::engine eng = ctx.engine_dnnl(stream);

    // We build the graph with op::kind::Divide (to match oneDNN's canonical
    // SDPA pattern), so the scalar in `entry->scale_usm` is the DIVISOR
    // 1/scale, computed from `entry->scale` at build_and_compile_sdpa time
    // (llama.cpp-p0f5; historically sqrt(D), which only covered the 1/sqrt(D)
    // convention). `sdpa_shape_key::scale` is part of the cache key, so a
    // cache HIT is only possible when active_params.scale is bit-identical to
    // the value the entry was compiled for — there is no reuse-across-
    // different-scales hazard left to assert against here. This assertion is
    // a defensive backstop against a hash-table bug (e.g. a collision, or a
    // key field silently dropped in a future edit) rather than a per-model
    // formula check: unlike the old 1/sqrt(D)-only invariant, it must hold for
    // every finite nonzero scale, not just the historical one.
    if (active_params.scale == 0.0f || !std::isfinite(active_params.scale)) {
        return decline("scale_guard");  // the planner gate should have rejected this already; defensive only
    }
    GGML_ASSERT(active_params.scale == entry->scale && active_params.scale == tail_entry->scale &&
                "oneDNN SDPA: cached partition's baked scale does not match the runtime scale (cache key/scale "
                "mismatch)");

    try {
        dnnl::stream dnnl_stream = ctx.stream_dnnl(stream);

        // oneDNN Graph SDPA execute. dnnl::graph::sycl_interop::execute()
        // (dnnl_graph_sycl.hpp) returns a sycl::event and takes `deps`, so the
        // Q/K/V materialization events are chained on-device instead of being
        // drained on the host before every call, and the returned event is the
        // terminal event the materialized buffers are retained against.
        //
        // Profiling: the returned event's device window covers only the
        // compiled partition's LAST kernel, not the whole fused SDPA pattern
        // (oneDNN Graph exposes no whole-partition timestamps), so read this
        // label's device time as a lower bound; the host submit span recorded
        // on the same sample by ggml_sycl_profile_submit() is where the real
        // per-call cost shows up (see llama.cpp-jmc5). Do not bracket the call
        // with ext_oneapi_submit_barrier() to get a start timestamp: this
        // backend has hit Level-Zero event-state corruption from it (see
        // docs/plans/2026-03-01-moe-expert-parallelism-impl.md and
        // tests/e1-rca/probe-barrier-bug.cpp) and its events carry no
        // profiling info anyway. One record call per execute: recording a
        // device event and a host span separately under one label double-
        // counts in the aggregate rows.
        std::vector<sycl::event> deps;
        deps.reserve(3);
        if (materialized.Q.valid()) {
            deps.push_back(materialized.q_evt);
        }
        if (materialized.K.valid()) {
            deps.push_back(materialized.k_evt);
        }
        if (materialized.V.valid()) {
            deps.push_back(materialized.v_evt);
        }

        ggml_sycl_profile_label profile_label{};
        profile_label.name       = "fattn.decode.onednn_sdpa_graph";
        profile_label.category   = "fattn";
        profile_label.queue_kind = "compute";
        std::string profile_metadata;
        if (ggml_sycl_kernel_profile_enabled()) {
            profile_metadata = "D=" + std::to_string(D) + ";ne01=" + std::to_string(active_params.ne01) +
                               ";ne11=" + std::to_string(active_params.ne11) + ";H_q=" + std::to_string(H_q) +
                               ";H_kv=" + std::to_string(H_kv) + ";chunks=" + std::to_string(chunks.n_chunks);
            profile_label.metadata = profile_metadata.c_str();
        }
        profile_label.device = ctx.device;

        // Every chunk runs on this same in-order queue, so chunk c's kernels
        // follow chunk c-1's: the last chunk's event is the terminal event for
        // the materialized buffers, and the Graph allocator's in-order reuse
        // argument (unified_cache::onednn_graph_scratch_free) covers the
        // scratch each chunk hands back. Under TP the execute runs on the TP
        // queue and the allocator's pool stays completion-gated, so
        // consecutive chunks miss the pool and lock-step at the DIRECT cap in
        // 200 ms polls: bounded, but slow. A throw after some chunks ran
        // leaves dst partly written; the native kernel the caller falls back
        // to rewrites all of it on the same queue.
        for (int64_t c = 0; c < chunks.n_chunks; ++c) {
            const bool            is_tail = (c == chunks.n_chunks - 1);
            sdpa_compiled_entry & part    = tiled ? *tile_entries[c] : is_tail ? *tail_entry : *entry;
            const int64_t         r0      = c * chunks.rows;

            // Row r0 of each row-indexed operand: Q and the mask by their row
            // strides, dst by its dense H_q x D row (batch is 1 on this path).
            const char * q_rows    = active_params.Q + r0 * (int64_t) active_params.nb01;
            const char * mask_rows = key.has_mask ? active_params.mask + r0 * (int64_t) active_params.nb31 : nullptr;
            float *      dst_rows  = active_params.dst + r0 * (int64_t) H_q * (int64_t) D;

            // in_ports order: Q, K, scale, [mask], V
            size_t port_idx = 0;

            dnnl::graph::tensor t_q(part.in_ports[port_idx++], eng,
                                    const_cast<void *>(static_cast<const void *>(q_rows)));
            dnnl::graph::tensor t_k(part.in_ports[port_idx++], eng,
                                    const_cast<void *>(static_cast<const void *>(active_params.K)));
            dnnl::graph::tensor t_scale(part.in_ports[port_idx++], eng, part.scale_usm);

            dnnl::graph::tensor t_mask;
            if (key.has_mask) {
                t_mask = dnnl::graph::tensor(part.in_ports[port_idx++], eng,
                                             const_cast<void *>(static_cast<const void *>(mask_rows)));
            }

            // V pointer: same element layout as K
            dnnl::graph::tensor t_v(part.in_ports[port_idx++], eng,
                                    const_cast<void *>(static_cast<const void *>(active_params.V)));

            // Output is f32 directly into params.dst — no intermediate buffer needed.
            dnnl::graph::tensor t_out(part.out_ports[0], eng, dst_rows);

            // Assemble input/output tensor lists
            std::vector<dnnl::graph::tensor> in_tensors;
            in_tensors.push_back(t_q);
            in_tensors.push_back(t_k);
            in_tensors.push_back(t_scale);
            if (key.has_mask) {
                in_tensors.push_back(t_mask);
            }
            in_tensors.push_back(t_v);

            std::vector<dnnl::graph::tensor> out_tensors = { t_out };

            sycl::event exec_event = ggml_sycl_profile_submit(*stream, profile_label, [&](sycl::queue &) {
                return dnnl::graph::sycl_interop::execute(part.cp, dnnl_stream, in_tensors, out_tensors, deps);
            });

            release_guard.terminal      = exec_event;
            release_guard.have_terminal = true;
        }
        ggml_sycl::unified_cache_dump_counter_add(ggml_sycl::dump_counter::onednn_sdpa_executed, ctx.device);
    } catch (std::exception & e) {
        fprintf(stderr, "[SYCL] oneDNN SDPA execute failed: %s\n", e.what());
        return decline("execute_threw");
    }

    return true;
}

#endif  // GGML_SYCL_DNNL
