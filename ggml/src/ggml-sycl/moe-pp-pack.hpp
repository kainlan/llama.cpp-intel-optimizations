//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//

// Where each active expert's rows sit in the batched MoE prompt executor's activation and output scratch.
//
// The executor sorts the active experts by row count, largest first, and issues one strided GEMM batch per group of
// experts with similar counts. Each group gets a strip of the scratch: one slot of `n_rows` rows per expert, the
// slots one after another, the strips one after another. A strided batch needs equal slots only inside its own
// group, so no group is padded to another group's row count. The row table (moe_pp_pack_row_table) names each routed
// row's packed row, so the gather and the scatter each run as one launch over the node's rows.
//
// This header has no SYCL or backend dependency, so its test needs no device.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace ggml_sycl {

// A group's slot is its head's row count rounded up to this, so GEMM shapes recur across layers and passes. The
// planner's row bound for the scratch ring needs the same number, which is why it lives in this dependency-free
// header.
constexpr size_t moe_pp_gemm_row_align = 64;
static_assert((moe_pp_gemm_row_align & (moe_pp_gemm_row_align - 1)) == 0, "the rounding mask needs a power of two");

// Experts [begin, end) of the sorted order. The expert at sorted position i has rows
// [base_row + (i - begin) * n_rows, + n_rows).
struct moe_pp_gemm_group {
    size_t begin    = 0;
    size_t end      = 0;
    size_t n_rows   = 0;  // the group head's row count, rounded up to moe_pp_gemm_row_align
    size_t base_row = 0;
};

struct moe_pp_packed_layout {
    std::vector<moe_pp_gemm_group> groups;
    // Each expert's first row, indexed by sorted position, not by expert id: the caller's sorted list is what maps a
    // position back to its expert.
    std::vector<size_t>            slot_base_row;
    size_t                         packed_rows = 0;  // rows the scratch must hold
};

// Groups `rows_desc` (each active expert's row count, largest first) and lays the groups out. A new group starts
// where the next expert has under half the rows of the current group's head, so padding to the head at most doubles
// an expert's rows; the head is rounded up to moe_pp_gemm_row_align.
// Returns false, leaving *out untouched, when `out` is null, when the input is empty, holds a zero or is not sorted
// largest first, or when a head rounded up to the alignment, or the total rows, would overflow size_t.
inline bool moe_pp_pack_gemm_groups(const std::vector<size_t> & rows_desc, moe_pp_packed_layout * out) {
    constexpr size_t k_max  = std::numeric_limits<size_t>::max();
    constexpr size_t k_mask = moe_pp_gemm_row_align - 1;
    if (out == nullptr || rows_desc.empty()) {
        return false;
    }
    for (size_t i = 0; i < rows_desc.size(); ++i) {
        if (rows_desc[i] == 0 || (i > 0 && rows_desc[i] > rows_desc[i - 1])) {
            return false;
        }
    }
    moe_pp_packed_layout layout;
    layout.slot_base_row.resize(rows_desc.size());
    size_t begin    = 0;
    size_t next_row = 0;
    for (size_t i = 1; i <= rows_desc.size(); ++i) {
        const size_t head = rows_desc[begin];
        // rows * 2 >= head, written so it cannot overflow (rows <= head): the expert stays in the head's group.
        if (i < rows_desc.size() && rows_desc[i] >= head - rows_desc[i]) {
            continue;
        }
        if (head > k_max - k_mask) {
            return false;
        }
        moe_pp_gemm_group group;
        group.begin        = begin;
        group.end          = i;
        group.n_rows       = (head + k_mask) & ~k_mask;
        group.base_row     = next_row;
        const size_t count = i - begin;
        if (group.n_rows > (k_max - next_row) / count) {
            return false;
        }
        for (size_t j = begin; j < i; ++j) {
            layout.slot_base_row[j] = next_row + (j - begin) * group.n_rows;
        }
        next_row += count * group.n_rows;
        layout.groups.push_back(group);
        begin = i;
    }
    layout.packed_rows = next_row;
    *out               = std::move(layout);
    return true;
}

// One routed row of the batched executor: the row-map entry its gather and scatter read, and the packed scratch
// row they write and read. Padding rows of the scratch have no entry.
struct moe_pp_packed_row {
    int32_t map_row    = 0;  // index into the node's row map
    int32_t packed_row = 0;  // row of the activation and output scratch
};

static_assert(sizeof(moe_pp_packed_row) == 2 * sizeof(int32_t), "the device reads the table as two ints");

// spans[i] is the row-map range [first, second) of the expert at sorted position i (the order `layout` was built
// from). Writes one entry per routed row, group by group, expert by expert, row by row: entry r of expert i is
// { first + r, layout.slot_base_row[i] + r }. Returns false, leaving *out untouched, when out is null, spans is
// empty or not the layout's size, a span is empty or inverted, a span holds more rows than its group's n_rows, the
// groups do not cover every position once, or an index does not fit int32_t.
inline bool moe_pp_pack_row_table(const std::vector<std::pair<size_t, size_t>> & spans,
                                  const moe_pp_packed_layout &                   layout,
                                  std::vector<moe_pp_packed_row> *               out) {
    constexpr size_t k_i32 = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (out == nullptr || spans.empty() || spans.size() != layout.slot_base_row.size()) {
        return false;
    }
    size_t total = 0;
    for (const auto & span : spans) {
        if (span.second <= span.first || span.second > k_i32) {
            return false;
        }
        total += span.second - span.first;
    }
    std::vector<moe_pp_packed_row> table;
    table.reserve(total);
    size_t next = 0;  // the groups must visit positions 0..n-1 in order, each once
    for (const moe_pp_gemm_group & group : layout.groups) {
        if (group.begin != next || group.end <= group.begin || group.end > spans.size()) {
            return false;
        }
        for (size_t i = group.begin; i < group.end; ++i) {
            const size_t rows = spans[i].second - spans[i].first;
            const size_t base = layout.slot_base_row[i];
            if (rows > group.n_rows || base > k_i32 - rows) {
                return false;
            }
            for (size_t r = 0; r < rows; ++r) {
                table.push_back({ static_cast<int32_t>(spans[i].first + r), static_cast<int32_t>(base + r) });
            }
        }
        next = group.end;
    }
    if (next != spans.size()) {
        return false;
    }
    *out = std::move(table);
    return true;
}

// One entry of a node's row map: the id slot and the token a routed row came from (the host's mmid_row_mapping).
struct moe_pp_route_entry {
    int32_t slot  = 0;  // position inside the token's top-k ids
    int32_t token = 0;  // token index inside the micro-batch
};

static_assert(sizeof(moe_pp_route_entry) == 2 * sizeof(int32_t), "the device reads the row map as two ints");

// Everything the batched executor derives from one node's expert IDs, in the order the host builds it today.
struct moe_pp_route_plan {
    std::vector<uint32_t>                  counts;   // rows per expert id, indexed by expert id
    std::vector<size_t>                    offsets;  // n_experts + 1 exclusive prefix sums of counts
    std::vector<moe_pp_route_entry>        row_map;  // grouped by expert id, tokens ascending, slots ascending inside
    std::vector<int32_t>                   sorted_experts;  // active expert ids, largest row count first, ties by id
    std::vector<std::pair<size_t, size_t>> spans;           // row_map range of the expert at each sorted position
    moe_pp_packed_layout                   layout;
    std::vector<moe_pp_packed_row>         table;
};

// The pure model of a device-built route for a fully resident layer: the contract a device producer must meet to
// leave the host's group shapes, row map and scatter unchanged. `ids` is the node's ID matrix, n_ids per token,
// token after token. `expert_resident` has one flag per expert id of the layer; a layer with any expert off the
// device is refused whole, so the plan never depends on which experts a micro-batch happens to route to.
//
// Returns false, leaving *out untouched, when out or ids is null, a dimension is zero or does not fit int32_t, the
// residency flags are not one per expert or any is clear, any ID is outside [0, n_experts) (a cropped row's -1
// included), or the layout cannot be built. The host asserts on an invalid ID; a device route must refuse before
// it submits anything.
//
// Tie rule: experts with equal row counts sit in ascending id order here. The host's std::sort leaves that order
// unspecified, so a tie class holds the same experts in both but not necessarily the same slots; the group shapes,
// the row map and every expert's own rows are identical either way.
inline bool moe_pp_plan_resident_route(const int32_t *              ids,
                                       size_t                       n_tokens,
                                       size_t                       n_ids,
                                       size_t                       n_experts,
                                       const std::vector<uint8_t> & expert_resident,
                                       moe_pp_route_plan *          out) {
    constexpr size_t k_i32 = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (out == nullptr || ids == nullptr || n_tokens == 0 || n_ids == 0 || n_experts == 0 || n_experts > k_i32 ||
        n_tokens > k_i32 || n_ids > k_i32 || n_tokens > k_i32 / n_ids || expert_resident.size() != n_experts) {
        return false;
    }
    for (const uint8_t resident : expert_resident) {
        if (resident == 0) {
            return false;
        }
    }
    const size_t      total = n_tokens * n_ids;
    moe_pp_route_plan plan;
    plan.counts.assign(n_experts, 0);
    for (size_t i = 0; i < total; ++i) {
        if (ids[i] < 0 || static_cast<size_t>(ids[i]) >= n_experts) {
            return false;
        }
        ++plan.counts[static_cast<size_t>(ids[i])];
    }
    plan.offsets.assign(n_experts + 1, 0);
    for (size_t e = 0; e < n_experts; ++e) {
        plan.offsets[e + 1] = plan.offsets[e] + plan.counts[e];
    }
    // A stable scatter: the token-major walk keeps tokens, then slots, ascending inside each expert.
    plan.row_map.resize(total);
    std::vector<size_t> next(plan.offsets.begin(), plan.offsets.end() - 1);
    for (size_t t = 0; t < n_tokens; ++t) {
        for (size_t s = 0; s < n_ids; ++s) {
            plan.row_map[next[static_cast<size_t>(ids[t * n_ids + s])]++] = { static_cast<int32_t>(s),
                                                                              static_cast<int32_t>(t) };
        }
    }
    for (size_t e = 0; e < n_experts; ++e) {
        if (plan.counts[e] != 0) {
            plan.sorted_experts.push_back(static_cast<int32_t>(e));
        }
    }
    std::stable_sort(plan.sorted_experts.begin(), plan.sorted_experts.end(), [&](int32_t a, int32_t b) {
        return plan.counts[static_cast<size_t>(a)] > plan.counts[static_cast<size_t>(b)];
    });
    std::vector<size_t> rows_desc;
    for (const int32_t e : plan.sorted_experts) {
        rows_desc.push_back(plan.counts[static_cast<size_t>(e)]);
        plan.spans.emplace_back(plan.offsets[static_cast<size_t>(e)], plan.offsets[static_cast<size_t>(e) + 1]);
    }
    if (!moe_pp_pack_gemm_groups(rows_desc, &plan.layout) ||
        !moe_pp_pack_row_table(plan.spans, plan.layout, &plan.table)) {
        return false;
    }
    *out = std::move(plan);
    return true;
}

// The host half of the compact arm: a device that built the row map reads back only each expert's row count, and
// the host derives the rest exactly as it does from the IDs today, std::sort's order included, so its group shapes,
// slots and row table are the ones the host-built route has. Fills every field of *out but row_map, which the
// device holds. Returns false, leaving *out untouched, when out is null, there are no experts, the counts sum to
// nothing or past int32_t, or the layout cannot be built.
inline bool moe_pp_plan_from_counts(const std::vector<uint32_t> & counts, moe_pp_route_plan * out) {
    constexpr size_t k_i32 = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (out == nullptr || counts.empty()) {
        return false;
    }
    moe_pp_route_plan plan;
    plan.counts = counts;
    plan.offsets.assign(counts.size() + 1, 0);
    for (size_t e = 0; e < counts.size(); ++e) {
        plan.offsets[e + 1] = plan.offsets[e] + counts[e];
        if (plan.offsets[e + 1] > k_i32) {
            return false;
        }
    }

    struct active_expert {
        int32_t id;
        size_t  begin;
        size_t  end;
    };

    std::vector<active_expert> active;
    for (size_t e = 0; e < counts.size(); ++e) {
        if (counts[e] != 0) {
            active.push_back({ static_cast<int32_t>(e), plan.offsets[e], plan.offsets[e + 1] });
        }
    }
    // The comparator and the algorithm the executor uses, so equal counts land in the slots it gives them.
    std::sort(active.begin(), active.end(),
              [](const active_expert & a, const active_expert & b) { return (a.end - a.begin) > (b.end - b.begin); });
    std::vector<size_t> rows_desc;
    for (const active_expert & a : active) {
        plan.sorted_experts.push_back(a.id);
        plan.spans.emplace_back(a.begin, a.end);
        rows_desc.push_back(a.end - a.begin);
    }
    if (!moe_pp_pack_gemm_groups(rows_desc, &plan.layout) ||
        !moe_pp_pack_row_table(plan.spans, plan.layout, &plan.table)) {
        return false;
    }
    *out = std::move(plan);
    return true;
}

// Returns true and writes *out_layout when [begin, end) is non-empty, within [0, items.size()], and every entry in
// [begin, end) yields the same layout via `layout_of`. Rejects null output, empty/inverted ranges, out-of-bounds
// ranges, and mixed layouts, leaving *out_layout untouched on failure.
template <typename ContainerT, typename LayoutFn, typename LayoutT>
inline bool moe_pp_phase_uniform_layout(const ContainerT & items,
                                        size_t             begin,
                                        size_t             end,
                                        LayoutFn           layout_of,
                                        LayoutT *          out_layout) {
    if (out_layout == nullptr || begin >= end || end > items.size()) {
        return false;
    }
    const LayoutT first = layout_of(items[begin]);
    for (size_t i = begin + 1; i < end; ++i) {
        if (layout_of(items[i]) != first) {
            return false;
        }
    }
    *out_layout = first;
    return true;
}

// Convenience overload when `layouts` directly stores layout values.
template <typename LayoutT>
inline bool moe_pp_phase_uniform_layout(const std::vector<LayoutT> & layouts,
                                        size_t                       begin,
                                        size_t                       end,
                                        LayoutT *                    out_layout) {
    return moe_pp_phase_uniform_layout(
        layouts, begin, end, [](const LayoutT & layout) { return layout; }, out_layout);
}

}  // namespace ggml_sycl
