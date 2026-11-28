// Case 14r against b98615804: the union snapshot. b98615804 keeps each model's f16 pairs by row width, but its
// plan-at-n_ubatch readers (planned_dense_scratch_snapshot_of in b98615804's unified-cache.cpp) build ONE inputs for
// the device: the always-counted figures the largest over the owners (merged_accepted) and every owner's pairs added
// into one set by row width (zone_dequant_f16_pairs_add), then plan that set as one model's
// (planned_dense_scratch_bytes_at_for: zone_dequant_f16_planned_at). b98615804 has no per-model merge, so the merged
// names below are that snapshot, built from b98615804's own functions; the fit's search took the same single inputs
// (zone_dense_scratch_largest_ubatch's b98615804 signature).
#pragma once

namespace glue {

inline ggml_sycl::zone_dequant_f16_inputs snapshot_of(const ggml_sycl::zone_dequant_f16_inputs * models,
                                                      size_t                                     n_models) {
    ggml_sycl::zone_dequant_f16_inputs snapshot;
    for (size_t i = 0; i < n_models; ++i) {
        snapshot.weight_bytes         = std::max(snapshot.weight_bytes, models[i].weight_bytes);
        snapshot.src1_bytes_per_token = std::max(snapshot.src1_bytes_per_token, models[i].src1_bytes_per_token);
        for (const ggml_sycl::zone_dequant_f16_pair & pair : models[i].pairs.pair) {
            ggml_sycl::zone_dequant_f16_pairs_add(snapshot.pairs, pair.weight_bytes, pair.src1_bytes_per_token);
        }
    }
    return snapshot;
}

inline void zone_dequant_f16_planned_at_merged(const ggml_sycl::zone_dequant_f16_inputs * models,
                                               size_t                                     n_models,
                                               const ggml_sycl::zone_onednn_pp_admission & admission,
                                               uint32_t                                   n_ubatch,
                                               size_t *                                   weight_bytes,
                                               size_t *                                   src1_bytes_per_token) {
    ggml_sycl::zone_dequant_f16_planned_at(snapshot_of(models, n_models), admission, n_ubatch, weight_bytes,
                                           src1_bytes_per_token);
}

inline uint32_t zone_dense_scratch_largest_ubatch(size_t                                     mmq_bytes_per_token,
                                                  const ggml_sycl::zone_dequant_f16_inputs * models,
                                                  size_t                                     n_models,
                                                  const ggml_sycl::zone_onednn_pp_admission & admission,
                                                  size_t                                     other_runtime_bytes,
                                                  size_t                                     capacity_bytes,
                                                  uint32_t                                   search_max) {
    return ggml_sycl::zone_dense_scratch_largest_ubatch(mmq_bytes_per_token, snapshot_of(models, n_models), admission,
                                                        other_runtime_bytes, capacity_bytes, search_max);
}

}  // namespace glue
