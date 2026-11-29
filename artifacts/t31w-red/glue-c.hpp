// F1 (case 14p's first scene) against 5f32487b0: a zone sizing re-plans no model. In 5f32487b0 a model's dense plan
// is re-derived only when one of its contexts publishes or is released (unified_cache_replan_planned_dense_scratch and
// unified_cache_release_planned_dense_scratch_context, uc:3447 and :3475 there), against the admission the zone has
// at that moment (onednn_pp_admission_of_device); unified_cache::ensure_planned_arena_zones (uc:8022 there) never
// calls the re-plan. So while a later load's sizing is under way, a running model holds the plan its last publish
// derived from the zone it had: the held admission's, whatever the sizing will store. The f16 inputs are the single
// pair of glue-single-pair.hpp. The admission helpers are the old reader's arithmetic (unified_cache_get_onednn_pp_
// pair_bound: zone_onednn_pp_pair_bound over the stored plan and the zone's capacity) and are test setup; the moves
// record that a sizing is open, which 5f32487b0 has no table for.
#pragma once
#include "glue-single-pair.hpp"

namespace glue {

inline ggml_sycl::zone_onednn_pp_admission zone_onednn_pp_admission_of(const zone_onednn_plan & plan,
                                                                       size_t                   capacity_bytes) {
    ggml_sycl::zone_onednn_pp_admission admission;
    admission.arena_active              = true;
    admission.pair_bound_bytes          = ggml_sycl::zone_onednn_pp_pair_bound(capacity_bytes, plan.bare_bytes,
                                                                               plan.graph_floor_bytes);
    admission.planned_weights_bytes     = plan.weights_bytes;
    admission.planned_activations_bytes = plan.activations_bytes;
    return admission;
}

// What a sizing with an arena that keeps the zone stores in 5f32487b0: zone_onednn_plan_keep over the same zone.
inline ggml_sycl::zone_onednn_pp_admission zone_onednn_pp_admission_next(bool                     arena_active,
                                                                         bool                     give_back,
                                                                         const zone_onednn_plan & stored,
                                                                         const zone_onednn_plan & live,
                                                                         size_t                   capacity_bytes,
                                                                         size_t                   planned_zone_bytes) {
    (void) give_back;
    if (!arena_active) {
        return zone_onednn_pp_admission_of(live, planned_zone_bytes);
    }
    return zone_onednn_pp_admission_of(ggml_sycl::zone_onednn_plan_keep(stored, live), capacity_bytes);
}

struct zone_onednn_pp_admission_moves {
    static constexpr size_t             slots = 4;
    ggml_sycl::zone_onednn_pp_admission next[slots];
    bool                                open[slots] = {};
    size_t                              overflow    = 0;
};

inline size_t zone_onednn_pp_admission_moves_open(zone_onednn_pp_admission_moves &            moves,
                                                  const ggml_sycl::zone_onednn_pp_admission & next) {
    for (size_t i = 0; i < zone_onednn_pp_admission_moves::slots; ++i) {
        if (!moves.open[i]) {
            moves.open[i] = true;
            moves.next[i] = next;
            return i;
        }
    }
    ++moves.overflow;
    return zone_onednn_pp_admission_moves::slots;
}

inline void zone_dequant_f16_planned_for_owner(const zone_dequant_f16_inputs &             inputs,
                                               const ggml_sycl::zone_onednn_pp_admission & held,
                                               const zone_onednn_pp_admission_moves &      moves,
                                               bool                                        context_live,
                                               uint32_t                                    n_ubatch,
                                               size_t *                                    weight_bytes,
                                               size_t *                                    src1_bytes_per_token) {
    (void) moves;
    (void) context_live;
    ggml_sycl::zone_dequant_f16_planned_at(old_inputs(inputs), held, n_ubatch, weight_bytes, src1_bytes_per_token);
}

}  // namespace glue
