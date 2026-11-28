// The single f16 pair of the trees before b98615804 (5f32487b0, b5b0daaed). Those trees have no per-width pairs: the
// load's maxima fold every weight the oneDNN PP scratch is planned to supply into ONE pair, the largest such weight
// beside the widest such activation row (zone_scoped_maxima's dequant_f16_pair_* maxima, fed to the plan setter), and
// the plan counts that pair where the scratch refuses it (zone_dequant_f16_planned_at). Each op a case adds is entered
// as the loader marks such a weight: a 2-D per-layer weight of a type the scratch is enabled for, repeated
// k_zone_per_layer_min_group times so the maxima see a per-layer (oneDNN-eligible) weight, and the old tree's own
// zone_scoped_maxima folds them.
#pragma once

namespace glue {

struct zone_dequant_f16_pairs {
    std::vector<zone_tensor_desc> inventory;
};

struct zone_dequant_f16_inputs {
    size_t                 weight_bytes         = 0;
    size_t                 src1_bytes_per_token = 0;
    zone_dequant_f16_pairs pairs;
};

inline void zone_dequant_f16_pairs_add(zone_dequant_f16_pairs & pairs,
                                       size_t                   weight_bytes,
                                       size_t                   src1_bytes_per_token) {
    // One shape per op, so each op is its own per-layer group.
    const int64_t op = 1 + static_cast<int64_t>(pairs.inventory.size());
    for (size_t layer = 0; layer < ggml_sycl::k_zone_per_layer_min_group; ++layer) {
        zone_tensor_desc t;
        t.size                                           = weight_bytes;
        t.type                                           = 2;  // Q4_0
        t.has_shape                                      = true;
        t.ne[0]                                          = 4096;
        t.ne[1]                                          = op;
        t.ne[2]                                          = 1;
        t.ne[3]                                          = 1;
        t.dequant_f16_if_unsupplied_weight_bytes         = weight_bytes;
        t.dequant_f16_if_unsupplied_src1_bytes_per_token = src1_bytes_per_token;
        t.pp_scratch_type_enabled                        = true;
        pairs.inventory.push_back(t);
    }
}

// The old tree's inputs for these ops: its own maxima fold, and its own pair.
inline ggml_sycl::zone_dequant_f16_inputs old_inputs(const zone_dequant_f16_inputs & inputs) {
    const path_scoped_maxima           maxima = zone_scoped_maxima(inputs.pairs.inventory);
    ggml_sycl::zone_dequant_f16_inputs old;
    old.weight_bytes              = std::max(inputs.weight_bytes, maxima.dequant_f16_weight_bytes);
    old.src1_bytes_per_token      = std::max(inputs.src1_bytes_per_token, maxima.dequant_f16_src1_bytes_per_token);
    old.pair_weight_bytes         = maxima.dequant_f16_pair_weight_bytes;
    old.pair_src1_bytes_per_token = maxima.dequant_f16_pair_src1_bytes_per_token;
    static bool shown             = false;
    if (!shown) {
        shown = true;
        std::fprintf(stderr, "glue: the old maxima fold %zu ops into one pair: %zu MiB beside a %zu-byte row\n",
                     inputs.pairs.inventory.size() / ggml_sycl::k_zone_per_layer_min_group,
                     old.pair_weight_bytes / (1024u * 1024u), old.pair_src1_bytes_per_token);
    }
    return old;
}

inline void zone_dequant_f16_planned_at(const zone_dequant_f16_inputs &             inputs,
                                        const ggml_sycl::zone_onednn_pp_admission & admission,
                                        uint32_t                                    n_ubatch,
                                        size_t *                                    weight_bytes,
                                        size_t *                                    src1_bytes_per_token) {
    ggml_sycl::zone_dequant_f16_planned_at(old_inputs(inputs), admission, n_ubatch, weight_bytes,
                                           src1_bytes_per_token);
}

}  // namespace glue
