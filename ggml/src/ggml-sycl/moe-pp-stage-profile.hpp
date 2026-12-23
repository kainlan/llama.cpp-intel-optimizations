// Host side of the resident-stage profile of the batched MoE prompt executor (llama.cpp-66tw, G2): which layer-batch
// shapes the device fixture times, how its repetition timings become a service time, how the sampled shapes scale to
// the prompt's layers 0-24, and the decision table that turns the scaled stage totals into one admitted follow-up or
// none. No SYCL and no backend, so its test needs no device. The decision table is documented in
// docs/backend/data/qwen4-b70-stage-profile.md and must stay in step with moe_pp_stage_classify.

#pragma once

#include "moe-pp-pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace ggml_sycl {

// One resident layer-batch: a layer's routing for one micro-batch of tokens, as the executor sees it.
struct moe_pp_stage_shape {
    size_t               layer       = 0;
    size_t               micro       = 0;  // micro-batch index
    size_t               tokens      = 0;
    size_t               experts     = 0;  // active experts
    size_t               routed_rows = 0;  // rows the gather and the scatter move
    size_t               packed_rows = 0;  // rows the GEMM groups cover, padding included
    size_t               groups      = 0;
    std::vector<size_t>  counts;           // active experts' row counts, largest first
    moe_pp_packed_layout pack;
};

// routes holds n_tokens x n_layers x 8 int32 expert ids (token, layer, rank), the layout of prompt-routes.bin.
// micro_tokens lists the micro-batch sizes in order and must sum to n_tokens. Shapes for layers [layer_lo, layer_hi)
// are appended micro-batch by micro-batch, layer by layer. False, leaving *out untouched, on a size mismatch, an id
// outside [0, n_experts) or a duplicated expert within one token's row.
inline bool moe_pp_stage_shapes(const std::vector<int32_t> &      routes,
                                size_t                            n_tokens,
                                size_t                            n_layers,
                                size_t                            n_experts,
                                const std::vector<size_t> &       micro_tokens,
                                size_t                            layer_lo,
                                size_t                            layer_hi,
                                std::vector<moe_pp_stage_shape> * out) {
    constexpr size_t n_ids = 8;
    if (out == nullptr || n_tokens == 0 || n_experts == 0 || layer_lo >= layer_hi || layer_hi > n_layers ||
        routes.size() != n_tokens * n_layers * n_ids) {
        return false;
    }
    size_t sum = 0;
    for (const size_t t : micro_tokens) {
        if (t == 0) {
            return false;
        }
        sum += t;
    }
    if (sum != n_tokens) {
        return false;
    }
    std::vector<moe_pp_stage_shape> shapes;
    size_t                          first = 0;
    for (size_t micro = 0; micro < micro_tokens.size(); ++micro) {
        for (size_t layer = layer_lo; layer < layer_hi; ++layer) {
            std::vector<size_t> by_id(n_experts, 0);
            for (size_t t = first; t < first + micro_tokens[micro]; ++t) {
                const int32_t * row = &routes[(t * n_layers + layer) * n_ids];
                for (size_t s = 0; s < n_ids; ++s) {
                    if (row[s] < 0 || static_cast<size_t>(row[s]) >= n_experts) {
                        return false;
                    }
                    for (size_t before = 0; before < s; ++before) {
                        if (row[before] == row[s]) {
                            return false;
                        }
                    }
                    ++by_id[static_cast<size_t>(row[s])];
                }
            }
            moe_pp_stage_shape shape;
            shape.layer  = layer;
            shape.micro  = micro;
            shape.tokens = micro_tokens[micro];
            for (const size_t count : by_id) {
                if (count != 0) {
                    shape.counts.push_back(count);
                    shape.routed_rows += count;
                }
            }
            std::stable_sort(shape.counts.begin(), shape.counts.end(), [](size_t a, size_t b) { return a > b; });
            if (!moe_pp_pack_gemm_groups(shape.counts, &shape.pack)) {
                return false;
            }
            shape.experts     = shape.counts.size();
            shape.packed_rows = shape.pack.packed_rows;
            shape.groups      = shape.pack.groups.size();
            shapes.push_back(std::move(shape));
        }
        first += micro_tokens[micro];
    }
    out->insert(out->end(), std::make_move_iterator(shapes.begin()), std::make_move_iterator(shapes.end()));
    return true;
}

struct moe_pp_stage_pick {
    size_t min_i = 0, median_i = 0, max_i = 0, tail_i = 0;  // indices into the shape list
};

// Among shapes of `full_tokens` tokens: the smallest, median and largest by packed rows; among shorter shapes: the
// median. Ties go to the lowest index. False when either group is empty.
inline bool moe_pp_stage_pick_shapes(const std::vector<moe_pp_stage_shape> & shapes,
                                     size_t                                  full_tokens,
                                     moe_pp_stage_pick *                     out) {
    std::vector<size_t> full, tail;
    for (size_t i = 0; i < shapes.size(); ++i) {
        (shapes[i].tokens == full_tokens ? full : tail).push_back(i);
    }
    if (out == nullptr || full.empty() || tail.empty()) {
        return false;
    }
    auto by_rows = [&](size_t a, size_t b) {
        return shapes[a].packed_rows != shapes[b].packed_rows ? shapes[a].packed_rows < shapes[b].packed_rows : a < b;
    };
    std::sort(full.begin(), full.end(), by_rows);
    std::sort(tail.begin(), tail.end(), by_rows);
    out->min_i    = full.front();
    out->max_i    = full.back();
    out->median_i = full[full.size() / 2];
    out->tail_i   = tail[tail.size() / 2];
    return true;
}

struct moe_pp_slope {
    double service_ms   = 0;
    double intercept_ms = 0;
};

// k1 < k2 repetitions took w1 and w2 ms. service = (w2 - w1) / (k2 - k1); the intercept is what one launch costs
// beyond service. False when the slope is not positive or the intercept is below -10% of w1 (the second point was
// cheaper than the line through the first: not a slope).
inline bool moe_pp_stage_slope(size_t k1, double w1, size_t k2, double w2, moe_pp_slope * out) {
    if (out == nullptr || k2 <= k1 || !(w1 > 0)) {
        return false;
    }
    const double service   = (w2 - w1) / static_cast<double>(k2 - k1);
    const double intercept = w1 - static_cast<double>(k1) * service;
    if (!(service > 0) || intercept < -0.1 * w1) {
        return false;
    }
    out->service_ms   = service;
    out->intercept_ms = intercept;
    return true;
}

// 2 * m * n * k * batch summed over the layout's GEMM groups (padding rows included).
inline double moe_pp_stage_gemm_flops(const moe_pp_packed_layout & pack, size_t m, size_t k) {
    double rows = 0;
    for (const moe_pp_gemm_group & g : pack.groups) {
        rows += static_cast<double>(g.end - g.begin) * static_cast<double>(g.n_rows);
    }
    return 2.0 * static_cast<double>(m) * static_cast<double>(k) * rows;
}

// Bytes one batched dequant launch moves: experts x (elems / 32 x 34 read, elems x 2 written).
inline double moe_pp_stage_dequant_bytes(size_t experts, size_t elems) {
    return static_cast<double>(experts) * (static_cast<double>(elems / 32 * 34) + static_cast<double>(elems) * 2);
}

// Bytes a gather or scatter moves: rows x cols x (in_bytes + out_bytes).
inline double moe_pp_stage_copy_bytes(size_t rows, size_t cols, size_t in_bytes, size_t out_bytes) {
    return static_cast<double>(rows) * static_cast<double>(cols) * static_cast<double>(in_bytes + out_bytes);
}

// ms and bytes or flops to GB/s or GFLOP/s.
inline double moe_pp_stage_rate(double amount, double ms) {
    return ms > 0 ? amount / ms / 1e6 : 0.0;
}

// The count a stage's time follows: GEMM and the chain follow the packed rows, dequant the active experts, the two
// copies the routed rows.
enum class moe_pp_stage_key { packed_rows, experts, routed_rows };

inline double moe_pp_stage_key_of(const moe_pp_stage_shape & s, moe_pp_stage_key key) {
    return static_cast<double>(key == moe_pp_stage_key::experts     ? s.experts :
                               key == moe_pp_stage_key::routed_rows ? s.routed_rows :
                                                                      s.packed_rows);
}

// Sorts (key count, ms) samples by key count and averages the samples that share one.
inline std::vector<std::pair<double, double>> moe_pp_stage_points(std::vector<std::pair<double, double>> points) {
    std::sort(points.begin(), points.end());
    std::vector<std::pair<double, double>> out;
    for (size_t i = 0; i < points.size();) {
        size_t j   = i;
        double sum = 0;
        for (; j < points.size() && points[j].first == points[i].first; ++j) {
            sum += points[j].second;
        }
        out.emplace_back(points[i].first, sum / static_cast<double>(j - i));
        i = j;
    }
    return out;
}

// Total ms over `shapes` from timed samples: a full-size shape interpolates linearly in its key count between the
// samples (clamped to the outer two), a shorter shape scales the tail sample in proportion to its key count.
// full_points are (key count, ms) sorted by key count; tail_point is (key count, ms).
inline double moe_pp_stage_total(const std::vector<moe_pp_stage_shape> &        shapes,
                                 size_t                                         full_tokens,
                                 const std::vector<std::pair<double, double>> & full_points,
                                 std::pair<double, double>                      tail_point,
                                 moe_pp_stage_key                               key = moe_pp_stage_key::packed_rows) {
    if (full_points.empty() || !(tail_point.first > 0)) {
        return -1;
    }
    double total = 0;
    for (const moe_pp_stage_shape & s : shapes) {
        const double x = moe_pp_stage_key_of(s, key);
        if (s.tokens != full_tokens) {
            total += tail_point.second * x / tail_point.first;
        } else if (x <= full_points.front().first) {
            total += full_points.front().second;
        } else if (x >= full_points.back().first) {
            total += full_points.back().second;
        } else {
            size_t hi = 1;
            while (full_points[hi].first < x) {
                ++hi;
            }
            const auto & a = full_points[hi - 1];
            const auto & b = full_points[hi];
            total += a.second + (b.second - a.second) * (x - a.first) / (b.first - a.first);
        }
    }
    return total;
}

// Scaled totals over the 100 layer-batches of layers 0-24 and the numbers the decision table reads.
struct moe_pp_stage_totals {
    double dequant_ms = 0, gemm_ms = 0, gather_ms = 0, scatter_ms = 0, chain_ms = 0;
    double routed_rows = 0, packed_rows = 0;          // summed over the 100 layer-batches
    double gemm_gflops_min = 0, gemm_gflops_max = 0;  // per sampled full shape, on packed rows
    double measured_ms = 1932.2;                      // layers 0-24 in the traced prompt, attention included
    double dequant_traced_ms = 774.5;                 // the same layers' stamped batched dequant launches
    double prompt_ms   = 5157.7;                      // the traced prompt's wall
    double peak_gflops = 183500;                      // dense FP16 XMX of one B70
};

struct moe_pp_stage_decision {
    std::string limiting  = "none";  // dequant | gemm | copy | submission | none
    std::string follow_up = "none";  // dequant_kernel | packing_change | less_padding | none
    bool        admitted  = false;
    std::string reason;
};

inline moe_pp_stage_decision moe_pp_stage_classify(const moe_pp_stage_totals & t) {
    constexpr double k_bar = 0.05, k_band = 0.3, k_scale = 2.0, k_at_peak = 0.8;
    const double     bar   = k_bar * t.prompt_ms;
    const double     sum   = t.dequant_ms + t.gemm_ms + t.gather_ms + t.scatter_ms;
    const double     sub   = std::max(0.0, t.chain_ms - sum);
    auto             close = [](const char * code, const std::string & why) {
        return moe_pp_stage_decision{ "none", "none", false, std::string(code) + ": " + why };
    };
    // The dequant is the one stage the traced prompt stamped, so it is the like-for-like control. The chain is only
    // bounded from above: the traced layer time also holds attention, routing and joins, which the chain does not run.
    if (!(t.dequant_traced_ms > 0) || std::fabs(t.dequant_ms / t.dequant_traced_ms - 1) > k_band) {
        return close("reconcile_dequant",
                     "the scaled dequant is not within 30% of the traced dequant launches, so the sampled "
                     "shapes or the plan do not match the prompt");
    }
    if (!(t.chain_ms > 0) || !(t.measured_ms > 0) || t.chain_ms > (1 + k_band) * t.measured_ms) {
        return close("reconcile_chain",
                     "the scaled chain is over 130% of the traced layers 0-24, which contain it");
    }
    if (sum > (1 + k_band) * t.chain_ms) {
        return close("overlap",
                     "the stages alone sum to over 130% of the chain, so they overlap in it and are not "
                     "additive");
    }
    if (!(t.gemm_gflops_min > 0) || t.gemm_gflops_max > k_scale * t.gemm_gflops_min) {
        return close("gemm_scaling",
                     "the GEMM rate varies over 2x between shapes, so its time does not follow "
                     "its work");
    }
    const double copy     = t.gather_ms + t.scatter_ms;
    std::string  limiting = "dequant";
    double       top      = t.dequant_ms;
    for (const auto & [name, ms] : {
             std::pair<const char *, double>{ "gemm",       t.gemm_ms },
                { "copy",       copy      },
                { "submission", sub       }
    }) {
        if (ms > top) {
            limiting = name;
            top      = ms;
        }
    }
    moe_pp_stage_decision d;
    d.limiting = limiting;
    if (top < bar) {
        d.limiting = "none";
        d.reason   = "below_bar: the largest stage is under 5% of the prompt, so no follow-up can reach it";
        return d;
    }
    if (limiting == "submission") {
        d.reason = "not_resident_stage: what the chain adds over its stages is not a resident GPU stage";
        return d;
    }
    d.admitted = true;
    if (limiting == "dequant") {
        d.follow_up = "dequant_kernel";
        d.reason    = "dequant: the batched dequant is the largest stage";
    } else if (limiting == "copy") {
        d.follow_up = "packing_change";
        d.reason    = "copy: gather plus scatter is the largest stage";
    } else if (t.packed_rows > 0 && t.gemm_ms * (1 - t.routed_rows / t.packed_rows) >= bar) {
        d.follow_up = "less_padding";
        d.reason    = "padding: padded rows alone cost at least 5% of the prompt";
    } else if (t.gemm_gflops_max >= k_at_peak * t.peak_gflops) {
        d.admitted = false;
        d.reason   = "gemm_at_peak: the best sampled GEMM runs at 80% of the dense FP16 peak";
    } else {
        d.follow_up = "packing_change";
        d.reason    = "gemm_below_peak: GEMM is the largest stage and runs under 80% of the dense FP16 peak";
    }
    if (!d.admitted) {
        d.follow_up = "none";
    }
    return d;
}

}  // namespace ggml_sycl
