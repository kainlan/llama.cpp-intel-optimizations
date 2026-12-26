// The packed layout of the batched MoE prompt executor's scratch (moe-pp-pack.hpp). No device, no backend.

#include "dequant-q8-soa-plan.hpp"
#include "moe-pp-pack.hpp"
#include "moe-pp-stage-profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

using ggml_sycl::moe_pp_gemm_group;
using ggml_sycl::moe_pp_gemm_row_align;
using ggml_sycl::moe_pp_pack_gemm_groups;
using ggml_sycl::moe_pp_pack_row_table;
using ggml_sycl::moe_pp_packed_layout;
using ggml_sycl::moe_pp_packed_row;
using ggml_sycl::moe_pp_phase_uniform_layout;

static int g_failures = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

static size_t align_rows(size_t rows) {
    return (rows + moe_pp_gemm_row_align - 1) & ~(moe_pp_gemm_row_align - 1);
}

// What every layout must satisfy, whatever the routing: the groups cover the experts in order, each expert's slot
// holds its rows, no two slots overlap, the strips are contiguous, and the total is the sum of the slots. Each group
// also ends exactly where the split rule says, at the first expert with under half the head's rows: the split rule
// decides which GEMM shapes get compiled, so a rule that splits more eagerly than the executor's must fail here.
static bool well_formed(const std::vector<size_t> & rows, const moe_pp_packed_layout & layout) {
    if (layout.groups.empty() || layout.slot_base_row.size() != rows.size()) {
        return false;
    }
    size_t next_expert = 0;
    size_t next_row    = 0;
    for (const moe_pp_gemm_group & g : layout.groups) {
        if (g.begin != next_expert || g.end <= g.begin || g.end > rows.size() || g.base_row != next_row ||
            g.n_rows % moe_pp_gemm_row_align != 0 || g.n_rows != align_rows(rows[g.begin])) {
            return false;
        }
        if (g.end != rows.size() && rows[g.end] * 2 >= rows[g.begin]) {
            return false;
        }
        for (size_t i = g.begin; i < g.end; ++i) {
            if (layout.slot_base_row[i] != g.base_row + (i - g.begin) * g.n_rows || rows[i] > g.n_rows ||
                rows[i] * 2 < rows[g.begin]) {
                return false;
            }
        }
        next_expert = g.end;
        next_row    = g.base_row + (g.end - g.begin) * g.n_rows;
    }
    return next_expert == rows.size() && layout.packed_rows == next_row;
}

// What every row table must satisfy: one entry per routed row, expert by expert in sorted order; entry r of expert i
// maps row-map row spans[i].first + r (so the entries cover each span exactly) to packed row slot_base_row[i] + r
// (inside the expert's slot, never in its padding); and no packed row appears twice.
static bool row_table_well_formed(const std::vector<std::pair<size_t, size_t>> & spans,
                                  const moe_pp_packed_layout &                   layout,
                                  const std::vector<moe_pp_packed_row> &         table) {
    std::vector<bool> seen(layout.packed_rows, false);
    size_t            at = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        for (size_t map_row = spans[i].first; map_row < spans[i].second; ++map_row, ++at) {
            if (at >= table.size() || table[at].map_row < 0 || table[at].packed_row < 0) {
                return false;
            }
            const size_t packed = static_cast<size_t>(table[at].packed_row);
            if (static_cast<size_t>(table[at].map_row) != map_row ||
                packed != layout.slot_base_row[i] + (map_row - spans[i].first) || packed >= seen.size() ||
                seen[packed]) {
                return false;
            }
            seen[packed] = true;
        }
    }
    return at == table.size();
}

// 512 experts of 10 rows each: one group, 64 rows a slot. The rectangle is the same size here.
static void test_even_spread() {
    const std::vector<size_t> rows(512, 10);
    moe_pp_packed_layout      layout;
    check(moe_pp_pack_gemm_groups(rows, &layout), "an even spread packs");
    check(well_formed(rows, layout), "an even spread is well formed");
    check(layout.groups.size() == 1 && layout.groups[0].n_rows == 64, "an even spread is one group of 64-row slots");
    check(layout.packed_rows == 512 * 64, "an even spread needs 32768 rows");
    check(layout.slot_base_row[511] == 511 * 64, "the last expert's slot is the last 64 rows");
}

// One expert takes every token, the rest take a few: the rectangle pads all six to 1024 rows, the packed layout pads
// each group to its own head.
static void test_one_hot_expert() {
    const std::vector<size_t> rows = { 1024, 30, 30, 20, 4, 4 };
    moe_pp_packed_layout      layout;
    check(moe_pp_pack_gemm_groups(rows, &layout), "a hot expert packs");
    check(well_formed(rows, layout), "a hot expert is well formed");
    check(layout.groups.size() == 3, "a hot expert gives three groups");
    if (layout.groups.size() == 3) {
        const moe_pp_gemm_group & a = layout.groups[0];
        const moe_pp_gemm_group & b = layout.groups[1];
        const moe_pp_gemm_group & c = layout.groups[2];
        check(a.begin == 0 && a.end == 1 && a.n_rows == 1024 && a.base_row == 0, "group 1 is the hot expert alone");
        check(b.begin == 1 && b.end == 4 && b.n_rows == 64 && b.base_row == 1024, "group 2 is the three mid experts");
        check(c.begin == 4 && c.end == 6 && c.n_rows == 64 && c.base_row == 1216, "group 3 is the two small experts");
    }
    const std::vector<size_t> want_base = { 0, 1024, 1088, 1152, 1216, 1280 };
    check(layout.slot_base_row == want_base, "each expert's base row");
    check(layout.packed_rows == 1344, "a hot expert needs 1344 rows");
    check(layout.packed_rows < align_rows(rows[0]) * rows.size(), "which is under the 6144-row rectangle");
}

// The split point: exactly half the head stays in the group, one row under half starts a new one.
static void test_split_boundary() {
    moe_pp_packed_layout layout;
    check(moe_pp_pack_gemm_groups({ 100, 50 }, &layout) && layout.groups.size() == 1, "half the head stays");
    check(moe_pp_pack_gemm_groups({ 100, 49 }, &layout) && layout.groups.size() == 2, "under half splits");
    check(moe_pp_pack_gemm_groups({ 7 }, &layout) && layout.groups.size() == 1 && layout.packed_rows == 64,
          "one expert is one 64-row slot");
}

// Random routings: the packed layout is never larger than the rectangle, and never larger than twice the routed rows
// plus one alignment less a row per expert, which is what the planner sizes the ring from. Each routing's row table,
// built from row-map spans laid out in a shuffled expert order (the map is in expert-id order, not size order), is
// well formed.
static void test_random_routings() {
    std::mt19937 rng(20261115);
    for (int round = 0; round < 2000; ++round) {
        const size_t        count = 1 + rng() % 600;
        const size_t        cap   = 1 + rng() % 5000;
        std::vector<size_t> rows(count);
        size_t              sum = 0;
        for (size_t & r : rows) {
            // Mostly small counts with an occasional large one, like routed prompt rows.
            r = 1 + (rng() % 8 == 0 ? rng() % cap : rng() % 40);
            sum += r;
        }
        std::sort(rows.begin(), rows.end(), std::greater<size_t>());
        moe_pp_packed_layout layout;
        if (!moe_pp_pack_gemm_groups(rows, &layout) || !well_formed(rows, layout)) {
            check(false, "a random routing packs into a well-formed layout");
            return;
        }
        if (layout.packed_rows > align_rows(rows[0]) * count ||
            layout.packed_rows > 2 * sum + (moe_pp_gemm_row_align - 1) * count) {
            check(false, "a random routing stays under the rectangle and under 2 * rows + (align - 1) * experts");
            return;
        }
        std::vector<size_t> map_order(count);
        for (size_t i = 0; i < count; ++i) {
            map_order[i] = i;
        }
        std::shuffle(map_order.begin(), map_order.end(), rng);
        std::vector<std::pair<size_t, size_t>> spans(count);
        size_t                                 map_row = 0;
        for (const size_t i : map_order) {
            spans[i] = std::make_pair(map_row, map_row + rows[i]);
            map_row += rows[i];
        }
        std::vector<moe_pp_packed_row> table;
        if (!moe_pp_pack_row_table(spans, layout, &table) || !row_table_well_formed(spans, layout, table)) {
            check(false, "a random routing builds a well-formed row table");
            return;
        }
    }
}

// The header returns rows, and the caller forms byte offsets by multiplying by the row width, as this test does. 40
// experts of 65536 rows of 2560 half floats put the last expert's byte offset past 4 GiB. The row counts fit in 32
// bits, so the runtime checks alone would pass with a 32-bit field; the static_asserts are what pin every row field
// to size_t, so that a caller's product is formed in size_t and cannot wrap.
static void test_offsets_past_4gib() {
    static_assert(std::is_same<decltype(moe_pp_packed_layout::packed_rows), size_t>::value, "rows are size_t");
    static_assert(std::is_same<decltype(moe_pp_packed_layout::slot_base_row)::value_type, size_t>::value,
                  "slot base rows are size_t");
    static_assert(std::is_same<decltype(moe_pp_gemm_group::base_row), size_t>::value, "group base rows are size_t");
    static_assert(std::is_same<decltype(moe_pp_gemm_group::n_rows), size_t>::value, "group slot rows are size_t");
    const std::vector<size_t> rows(40, 65536);
    moe_pp_packed_layout      layout;
    check(moe_pp_pack_gemm_groups(rows, &layout), "40 full experts pack");
    const size_t row_bytes = 2560 * sizeof(uint16_t);
    check(layout.slot_base_row[39] == size_t(39) * 65536, "the last expert's base row");
    check(layout.slot_base_row[39] * row_bytes == 13086228480ull, "its byte offset is exact past 4 GiB");
    check(layout.packed_rows * row_bytes == 13421772800ull, "the strip's size is exact past 4 GiB");
}

static void test_rejections() {
    const size_t              max_size      = std::numeric_limits<size_t>::max();
    // 2^63 and 2^62 on a 64-bit size_t.
    const size_t              half          = max_size / 2 + 1;
    const size_t              quarter       = half / 2;
    const std::vector<size_t> sentinel_base = { 11, 13 };
    moe_pp_packed_layout      layout;
    layout.packed_rows   = 7;
    layout.slot_base_row = sentinel_base;
    check(!moe_pp_pack_gemm_groups({}, &layout), "no experts is refused");
    check(!moe_pp_pack_gemm_groups({ 4, 0 }, &layout), "an expert with no rows is refused");
    check(!moe_pp_pack_gemm_groups({ 4, 5 }, &layout), "an unsorted input is refused");
    check(!moe_pp_pack_gemm_groups({ max_size }, &layout), "a row count that cannot be rounded up is refused");
    check(!moe_pp_pack_gemm_groups({ max_size / 2, max_size / 2, max_size / 2 }, &layout),
          "a total that overflows inside one group is refused");
    // Two groups: the first group ends just under half of size_t, so the second group's three slots overflow only when
    // counted from there. A check that forgets the rows already laid out accepts this and wraps packed_rows.
    check(!moe_pp_pack_gemm_groups({ half - 64, quarter - 64, quarter - 64, quarter - 64 }, &layout),
          "a total that overflows across groups is refused");
    check(!moe_pp_pack_gemm_groups({ 4 }, nullptr), "a null output is refused");
    check(layout.packed_rows == 7 && layout.groups.empty() && layout.slot_base_row == sentinel_base,
          "a refusal leaves the output untouched");
}

// The row table of three experts whose row-map spans are in expert-id order, not size order: the second-largest
// expert's rows come first in the map, the smallest's at its start. Every routed row gets one entry, in its expert's
// slot, and no entry lands on another entry's row or in a slot's padding.
static void test_row_table_three_experts() {
    const std::vector<size_t>                    rows  = { 40, 30, 3 };
    const std::vector<std::pair<size_t, size_t>> spans = {
        { 10, 50 },
        { 50, 80 },
        { 0,  3  },
    };
    moe_pp_packed_layout layout;
    check(moe_pp_pack_gemm_groups(rows, &layout), "three experts pack");
    std::vector<moe_pp_packed_row> table;
    check(moe_pp_pack_row_table(spans, layout, &table), "three experts build a row table");
    check(table.size() == 73, "the table has one entry per routed row");
    if (table.size() != 73) {
        return;
    }
    check(table[0].map_row == 10 && table[0].packed_row == 0, "entry 0 is the first expert's first row");
    check(table[39].map_row == 49 && table[39].packed_row == 39, "entry 39 is the first expert's last row");
    const size_t base1 = layout.slot_base_row[1];
    const size_t base2 = layout.slot_base_row[2];
    check(base1 > 39 && base2 > base1 + 29, "the three experts' slots do not overlap");
    check(table[40].map_row == 50 && static_cast<size_t>(table[40].packed_row) == base1,
          "entry 40 starts the second expert's slot");
    check(table[70].map_row == 0 && static_cast<size_t>(table[70].packed_row) == base2 && table[71].map_row == 1 &&
              static_cast<size_t>(table[71].packed_row) == base2 + 1 && table[72].map_row == 2 &&
              static_cast<size_t>(table[72].packed_row) == base2 + 2,
          "the third expert's rows start at its slot");
    check(row_table_well_formed(spans, layout, table),
          "every entry is in its expert's slot, none in padding, and no packed row appears twice");
}

// One expert of one row: one entry, the row-map row to packed row 0.
static void test_row_table_one_row() {
    moe_pp_packed_layout layout;
    check(moe_pp_pack_gemm_groups({ 1 }, &layout), "one row packs");
    const std::vector<std::pair<size_t, size_t>> spans = { std::make_pair(size_t(5), size_t(6)) };
    std::vector<moe_pp_packed_row>               table;
    check(moe_pp_pack_row_table(spans, layout, &table), "one row builds a row table");
    check(table.size() == 1 && table[0].map_row == 5 && table[0].packed_row == 0, "one row is entry {5, 0}");
}

static void test_row_table_rejections() {
    moe_pp_packed_layout two;
    check(moe_pp_pack_gemm_groups({ 4, 3 }, &two), "two experts pack");
    const moe_pp_packed_row        sentinel = { -7, -9 };
    std::vector<moe_pp_packed_row> table    = { sentinel };
    const auto                     intact   = [&]() {
        return table.size() == 1 && table[0].map_row == sentinel.map_row && table[0].packed_row == sentinel.packed_row;
    };
    using spans_t                                 = std::vector<std::pair<size_t, size_t>>;
    const std::pair<size_t, size_t> a             = { 0, 4 };
    const std::pair<size_t, size_t> b             = { 4, 7 };
    const size_t                    past_i32      = static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1;
    const spans_t                   empty_span    = { a, std::make_pair(size_t(4), size_t(4)) };
    const spans_t                   inverted_span = { a, std::make_pair(size_t(7), size_t(4)) };
    const spans_t                   three_spans   = { a, b, std::make_pair(size_t(7), size_t(8)) };
    const spans_t                   past_i32_span = { a, std::make_pair(past_i32 - 3, past_i32) };

    check(!moe_pp_pack_row_table({ a, b }, two, nullptr), "a null output is refused");
    check(!moe_pp_pack_row_table({}, two, &table) && intact(), "empty spans are refused");
    check(!moe_pp_pack_row_table({ a }, two, &table) && intact(), "a size mismatch is refused");
    check(!moe_pp_pack_row_table(empty_span, two, &table) && intact(), "an empty span is refused");
    check(!moe_pp_pack_row_table(inverted_span, two, &table) && intact(), "an inverted span is refused");

    // A hand-built layout whose one group's slots hold 2 rows, under the 4 the first span holds.
    moe_pp_packed_layout short_slot;
    short_slot.groups.push_back(moe_pp_gemm_group{ 0, 2, 2, 0 });
    short_slot.slot_base_row = { 0, 2 };
    short_slot.packed_rows   = 4;
    check(!moe_pp_pack_row_table({ a, b }, short_slot, &table) && intact(), "a span longer than its slot is refused");

    // Groups that skip position 1: the second group starts at 2.
    moe_pp_packed_layout skip;
    skip.groups.push_back(moe_pp_gemm_group{ 0, 1, 64, 0 });
    skip.groups.push_back(moe_pp_gemm_group{ 2, 3, 64, 64 });
    skip.slot_base_row = { 0, 64, 128 };
    skip.packed_rows   = 192;
    check(!moe_pp_pack_row_table(three_spans, skip, &table) && intact(), "groups that skip a position are refused");

    // Groups that stop short: the one group covers position 0 of two.
    moe_pp_packed_layout short_groups;
    short_groups.groups.push_back(moe_pp_gemm_group{ 0, 1, 64, 0 });
    short_groups.slot_base_row = { 0, 64 };
    short_groups.packed_rows   = 128;
    check(!moe_pp_pack_row_table({ a, b }, short_groups, &table) && intact(), "groups that stop short are refused");

    check(!moe_pp_pack_row_table(past_i32_span, two, &table) && intact(), "a span end above INT32_MAX is refused");

    // An empty group (end == begin), and a group that runs past the last position.
    moe_pp_packed_layout empty_group;
    empty_group.groups.push_back(moe_pp_gemm_group{ 0, 0, 64, 0 });
    empty_group.groups.push_back(moe_pp_gemm_group{ 0, 2, 64, 0 });
    empty_group.slot_base_row = { 0, 64 };
    empty_group.packed_rows   = 128;
    check(!moe_pp_pack_row_table({ a, b }, empty_group, &table) && intact(), "an empty group is refused");
    moe_pp_packed_layout long_group;
    long_group.groups.push_back(moe_pp_gemm_group{ 0, 3, 64, 0 });
    long_group.slot_base_row = { 0, 64 };
    long_group.packed_rows   = 192;
    check(!moe_pp_pack_row_table({ a, b }, long_group, &table) && intact(),
          "a group that ends past the last position is refused");

    // A slot whose base row leaves no room for its span's rows under INT32_MAX: 4 rows from INT32_MAX - 1 would end
    // at INT32_MAX + 2. Four rows from INT32_MAX - 4 end at INT32_MAX - 1 and fit.
    const size_t         i32_max = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    moe_pp_packed_layout high_base;
    high_base.groups.push_back(moe_pp_gemm_group{ 0, 1, 64, 0 });
    high_base.slot_base_row = { i32_max - 1 };
    high_base.packed_rows   = i32_max + 63;
    check(!moe_pp_pack_row_table({ a }, high_base, &table) && intact(),
          "a slot base whose last row passes INT32_MAX is refused");
    high_base.slot_base_row = { i32_max - 4 };
    std::vector<moe_pp_packed_row> high_table;
    check(moe_pp_pack_row_table({ a }, high_base, &high_table) && high_table.size() == 4 &&
              static_cast<size_t>(high_table[3].packed_row) == i32_max - 1,
          "a slot base whose last row is INT32_MAX - 1 is accepted");
}

static void test_phase_uniform_layout() {
    enum test_layout { LAYOUT_AOS = 0, LAYOUT_SOA = 1, LAYOUT_TILED = 2 };
    const std::vector<test_layout> all_aos = { LAYOUT_AOS, LAYOUT_AOS, LAYOUT_AOS, LAYOUT_AOS };
    test_layout                    out     = LAYOUT_TILED;
    check(moe_pp_phase_uniform_layout(all_aos, 0, 4, &out) && out == LAYOUT_AOS, "uniform whole phase");

    // Different layouts outside [1, 4) must not taint the sub-range [1, 4).
    const std::vector<test_layout> surrounded = { LAYOUT_SOA, LAYOUT_AOS, LAYOUT_AOS, LAYOUT_AOS, LAYOUT_TILED };
    out                                       = LAYOUT_TILED;
    check(moe_pp_phase_uniform_layout(surrounded, 1, 4, &out) && out == LAYOUT_AOS, "uniform sub-phase");
    check(moe_pp_phase_uniform_layout(surrounded, 0, 1, &out) && out == LAYOUT_SOA, "single-expert phase");

    // Projection overload over struct items.
    struct expert_item {
        int         id;
        test_layout layout;
    };
    const std::vector<expert_item> items = {
        { 0, LAYOUT_SOA },
        { 1, LAYOUT_SOA },
        { 2, LAYOUT_AOS },
    };
    out = LAYOUT_TILED;
    check(moe_pp_phase_uniform_layout(
              items, 0, 2, [](const expert_item & e) { return e.layout; }, &out) &&
              out == LAYOUT_SOA,
          "projection overload accepts uniform phase");

    // Rejections must return false and leave out untouched.
    const test_layout sentinel = LAYOUT_TILED;
    out                        = sentinel;
    check(!moe_pp_phase_uniform_layout(all_aos, 0, 4, static_cast<test_layout *>(nullptr)), "null out rejected");
    check(!moe_pp_phase_uniform_layout(all_aos, 0, 0, &out) && out == sentinel, "empty [0, 0) rejected");
    check(!moe_pp_phase_uniform_layout(all_aos, 2, 2, &out) && out == sentinel, "empty [2, 2) rejected");
    check(!moe_pp_phase_uniform_layout(all_aos, 3, 1, &out) && out == sentinel, "inverted [3, 1) rejected");
    check(!moe_pp_phase_uniform_layout(all_aos, 0, 5, &out) && out == sentinel, "out-of-bounds end rejected");
    check(!moe_pp_phase_uniform_layout(all_aos, 4, 5, &out) && out == sentinel, "out-of-bounds range rejected");
    check(!moe_pp_phase_uniform_layout(std::vector<test_layout>{}, 0, 1, &out) && out == sentinel,
          "empty vector rejected");

    const std::vector<test_layout> mixed_first = { LAYOUT_AOS, LAYOUT_SOA, LAYOUT_AOS };
    const std::vector<test_layout> mixed_last  = { LAYOUT_AOS, LAYOUT_AOS, LAYOUT_SOA };
    check(!moe_pp_phase_uniform_layout(mixed_first, 0, 3, &out) && out == sentinel, "mixed at index 1 rejected");
    check(!moe_pp_phase_uniform_layout(mixed_last, 0, 3, &out) && out == sentinel, "mixed at last index rejected");
    check(!moe_pp_phase_uniform_layout(
              items, 1, 3, [](const expert_item & e) { return e.layout; }, &out) &&
              out == sentinel,
          "projection overload rejects mixed phase");
}

// ---- A device-built route against the host's (llama.cpp-0kjv) ----------------------------------------------------
//
// These two planners live in the test, not in moe-pp-pack.hpp: no production route uses them. The proof they carry
// closed the device-built route negative: oneDNN needs the group shapes on the host, and reading back counts instead
// of IDs shortens the copy but not the wait for the producer.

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
static bool moe_pp_plan_resident_route(const int32_t *              ids,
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
static bool moe_pp_plan_from_counts(const std::vector<uint32_t> & counts, moe_pp_route_plan * out) {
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

// host_route_of mirrors, line for line in what it decides, the prompt row map and the fully resident part of the
// batched executor in ggml-sycl.cpp: the counting pass, the token-major row map, the active experts in id order
// sorted largest first by std::sort, then moe_pp_pack_gemm_groups and moe_pp_pack_row_table over the sorted spans.
// It is a copy on purpose: this test must fail if the production helpers and the plan under test drift apart.
struct host_route {
    std::vector<size_t>             offsets;
    std::vector<moe_pp_route_entry> row_map;
    std::vector<int32_t>            order;  // expert ids by sorted position
    moe_pp_packed_layout            layout;
    std::vector<moe_pp_packed_row>  table;
};

static bool host_route_of(const std::vector<int32_t> & ids,
                          size_t                       n_tokens,
                          size_t                       n_ids,
                          size_t                       n_experts,
                          host_route *                 out) {
    host_route h;
    h.offsets.assign(n_experts + 1, 0);
    for (const int32_t id : ids) {
        h.offsets[static_cast<size_t>(id) + 1]++;
    }
    for (size_t i = 1; i < h.offsets.size(); ++i) {
        h.offsets[i] += h.offsets[i - 1];
    }
    h.row_map.resize(h.offsets[n_experts]);
    std::vector<size_t> write = h.offsets;
    for (size_t t = 0; t < n_tokens; ++t) {
        for (size_t s = 0; s < n_ids; ++s) {
            h.row_map[write[static_cast<size_t>(ids[t * n_ids + s])]++] = { static_cast<int32_t>(s),
                                                                            static_cast<int32_t>(t) };
        }
    }

    struct active_expert {
        int32_t id;
        size_t  begin;
        size_t  end;
    };

    std::vector<active_expert> active;
    for (size_t e = 0; e < n_experts; ++e) {
        if (h.offsets[e + 1] > h.offsets[e]) {
            active.push_back({ static_cast<int32_t>(e), h.offsets[e], h.offsets[e + 1] });
        }
    }
    std::sort(active.begin(), active.end(),
              [](const active_expert & a, const active_expert & b) { return (a.end - a.begin) > (b.end - b.begin); });
    std::vector<size_t>                    rows_desc;
    std::vector<std::pair<size_t, size_t>> spans;
    for (const active_expert & a : active) {
        h.order.push_back(a.id);
        rows_desc.push_back(a.end - a.begin);
        spans.emplace_back(a.begin, a.end);
    }
    if (!moe_pp_pack_gemm_groups(rows_desc, &h.layout) || !moe_pp_pack_row_table(spans, h.layout, &h.table)) {
        return false;
    }
    *out = std::move(h);
    return true;
}

// A stand-in for one projection's GEMM: row r of an expert's slot depends on that expert and that row's input only.
static int64_t fake_gemm(int32_t expert, int64_t x) {
    return (x * 2654435761LL + static_cast<int64_t>(expert) * 40503LL + 7) % 1000003LL;
}

// The gate, up or down projection through a packed layout: gather by the row table, one fake GEMM per slot of each
// group (padding rows included, on a sentinel input), scatter by the row table. `down` reads one input row per
// (token, slot), as the down projection does; gate and up read one per token. Returns false if a destination row is
// written other than once.
static bool run_packed(const std::vector<int32_t> &            order,
                       const moe_pp_packed_layout &            layout,
                       const std::vector<moe_pp_packed_row> &  table,
                       const std::vector<moe_pp_route_entry> & row_map,
                       size_t                                  n_tokens,
                       size_t                                  n_ids,
                       bool                                    down,
                       std::vector<int64_t> *                  dst) {
    const auto input = [&](const moe_pp_route_entry & e) -> int64_t {
        return down ? (static_cast<int64_t>(e.token) * static_cast<int64_t>(n_ids) + e.slot) * 17 + 3 :
                      static_cast<int64_t>(e.token) * 31 + 5;
    };
    std::vector<int64_t> in(layout.packed_rows, -1);
    std::vector<int64_t> res(layout.packed_rows, 0);
    for (const moe_pp_packed_row & r : table) {
        in[static_cast<size_t>(r.packed_row)] = input(row_map[static_cast<size_t>(r.map_row)]);
    }
    for (const moe_pp_gemm_group & g : layout.groups) {
        for (size_t i = g.begin; i < g.end; ++i) {
            for (size_t r = 0; r < g.n_rows; ++r) {
                const size_t row = layout.slot_base_row[i] + r;
                res[row]         = fake_gemm(order[i], in[row]);
            }
        }
    }
    std::vector<int> writes(n_tokens * n_ids, 0);
    dst->assign(n_tokens * n_ids, -1);
    for (const moe_pp_packed_row & r : table) {
        const moe_pp_route_entry & e  = row_map[static_cast<size_t>(r.map_row)];
        const size_t               at = static_cast<size_t>(e.token) * n_ids + static_cast<size_t>(e.slot);
        (*dst)[at]                    = res[static_cast<size_t>(r.packed_row)];
        ++writes[at];
    }
    return std::all_of(writes.begin(), writes.end(), [](int w) { return w == 1; });
}

static std::vector<int64_t> naive_projection(const std::vector<int32_t> & ids,
                                             size_t                       n_tokens,
                                             size_t                       n_ids,
                                             bool                         down) {
    std::vector<int64_t> out(n_tokens * n_ids);
    for (size_t t = 0; t < n_tokens; ++t) {
        for (size_t s = 0; s < n_ids; ++s) {
            const int64_t x    = down ? (static_cast<int64_t>(t) * static_cast<int64_t>(n_ids) + s) * 17 + 3 :
                                        static_cast<int64_t>(t) * 31 + 5;
            out[t * n_ids + s] = fake_gemm(ids[t * n_ids + s], x);
        }
    }
    return out;
}

static std::vector<std::pair<size_t, size_t>> shape_of(const moe_pp_packed_layout & layout) {
    std::vector<std::pair<size_t, size_t>> shape;
    for (const moe_pp_gemm_group & g : layout.groups) {
        shape.emplace_back(g.n_rows, g.end - g.begin);
    }
    return shape;
}

static bool groups_equal(const moe_pp_packed_layout & a, const moe_pp_packed_layout & b) {
    if (a.groups.size() != b.groups.size() || a.packed_rows != b.packed_rows ||
        a.slot_base_row.size() != b.slot_base_row.size()) {
        return false;
    }
    for (size_t i = 0; i < a.groups.size(); ++i) {
        if (a.groups[i].begin != b.groups[i].begin || a.groups[i].end != b.groups[i].end ||
            a.groups[i].n_rows != b.groups[i].n_rows || a.groups[i].base_row != b.groups[i].base_row) {
            return false;
        }
    }
    return true;
}

// What a device route must reproduce. Everything the oneDNN submissions read (the group shapes, the packed rows) and
// everything the scatter reads (the row map and the table's destination rows) equals the host's. Slot order inside
// a tie class may differ, so the per-slot expert is compared by row count and the outputs are compared end to end.
// `exact_order` is set when no two active experts tie: then the whole table must be byte for byte the host's.
struct route_comparison {
    bool ok          = false;
    bool exact_order = false;
    bool same_order  = false;
};

static route_comparison compare_with_host(const std::vector<int32_t> & ids,
                                          size_t                       n_tokens,
                                          size_t                       n_ids,
                                          size_t                       n_experts) {
    route_comparison           cmp;
    host_route                 host;
    moe_pp_route_plan          plan;
    const std::vector<uint8_t> resident(n_experts, 1);
    if (!host_route_of(ids, n_tokens, n_ids, n_experts, &host) ||
        !moe_pp_plan_resident_route(ids.data(), n_tokens, n_ids, n_experts, resident, &plan)) {
        return cmp;
    }
    bool ok = plan.offsets == host.offsets && groups_equal(plan.layout, host.layout) &&
              plan.row_map.size() == host.row_map.size() && plan.table.size() == host.table.size() &&
              plan.sorted_experts.size() == host.order.size() && shape_of(plan.layout) == shape_of(host.layout);
    for (size_t i = 0; ok && i < host.row_map.size(); ++i) {
        ok = plan.row_map[i].slot == host.row_map[i].slot && plan.row_map[i].token == host.row_map[i].token;
    }
    for (size_t i = 0; ok && i < host.order.size(); ++i) {
        // The same row count at every sorted position, so the same slots are padded the same way.
        ok =
            plan.counts[static_cast<size_t>(plan.sorted_experts[i])] == plan.counts[static_cast<size_t>(host.order[i])];
    }
    std::vector<int32_t> a = plan.sorted_experts;
    std::vector<int32_t> b = host.order;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    ok              = ok && a == b;
    cmp.same_order  = plan.sorted_experts == host.order;
    cmp.exact_order = true;
    for (size_t i = 1; i < plan.sorted_experts.size(); ++i) {
        if (plan.counts[static_cast<size_t>(plan.sorted_experts[i])] ==
            plan.counts[static_cast<size_t>(plan.sorted_experts[i - 1])]) {
            cmp.exact_order = false;
        }
    }
    if (ok && cmp.exact_order) {
        ok = cmp.same_order;
        for (size_t i = 0; ok && i < host.table.size(); ++i) {
            ok = plan.table[i].map_row == host.table[i].map_row && plan.table[i].packed_row == host.table[i].packed_row;
        }
    }
    for (const bool down : { false, true }) {
        std::vector<int64_t> want = naive_projection(ids, n_tokens, n_ids, down);
        std::vector<int64_t> got_host;
        std::vector<int64_t> got_plan;
        ok = ok && run_packed(host.order, host.layout, host.table, host.row_map, n_tokens, n_ids, down, &got_host) &&
             run_packed(plan.sorted_experts, plan.layout, plan.table, plan.row_map, n_tokens, n_ids, down, &got_plan) &&
             got_host == want && got_plan == want;
    }
    cmp.ok = ok;
    return cmp;
}

// ids for `n_tokens` tokens whose slot s holds experts[s](token): a small way to write a routing by hand.
static std::vector<int32_t> ids_from(size_t n_tokens, size_t n_ids, const std::function<int32_t(size_t, size_t)> & f) {
    std::vector<int32_t> ids(n_tokens * n_ids);
    for (size_t t = 0; t < n_tokens; ++t) {
        for (size_t s = 0; s < n_ids; ++s) {
            ids[t * n_ids + s] = f(t, s);
        }
    }
    return ids;
}

// The compact arm: the device builds the row map and returns only the per-expert counts; the host derives the rest
// with moe_pp_plan_from_counts. Everything, the slot order of ties included, must equal the host-built route.
static bool compact_arm_equals_host(const std::vector<int32_t> & ids, size_t n_tokens, size_t n_ids, size_t n_experts) {
    host_route        host;
    moe_pp_route_plan device;
    moe_pp_route_plan compact;
    if (!host_route_of(ids, n_tokens, n_ids, n_experts, &host) ||
        !moe_pp_plan_resident_route(ids.data(), n_tokens, n_ids, n_experts, std::vector<uint8_t>(n_experts, 1),
                                    &device) ||
        !moe_pp_plan_from_counts(device.counts, &compact)) {
        return false;
    }
    bool ok = compact.offsets == host.offsets && compact.sorted_experts == host.order &&
              groups_equal(compact.layout, host.layout) && compact.table.size() == host.table.size();
    for (size_t i = 0; ok && i < host.table.size(); ++i) {
        ok = compact.table[i].map_row == host.table[i].map_row &&
             compact.table[i].packed_row == host.table[i].packed_row;
    }
    // The device's row map is the host's, entry for entry, and indexes the same table.
    for (size_t i = 0; ok && i < host.row_map.size(); ++i) {
        ok = device.row_map[i].slot == host.row_map[i].slot && device.row_map[i].token == host.row_map[i].token;
    }
    return ok;
}

static void test_route_equal_counts() {
    // Eight experts, every token routed to all eight: all counts tie, so one group of eight 64-row slots.
    const std::vector<int32_t> ids = ids_from(64, 8, [](size_t, size_t s) { return static_cast<int32_t>(s * 3); });
    check(compare_with_host(ids, 64, 8, 256).ok, "equal counts: device route matches the host's shapes and outputs");
    moe_pp_route_plan plan;
    check(moe_pp_plan_resident_route(ids.data(), 64, 8, 256, std::vector<uint8_t>(256, 1), &plan) &&
              plan.layout.groups.size() == 1 && plan.layout.groups[0].n_rows == 64 && plan.layout.packed_rows == 512,
          "equal counts: one group of eight 64-row slots");
    const std::vector<int32_t> tied_order = { 0, 3, 6, 9, 12, 15, 18, 21 };
    check(plan.sorted_experts == tied_order, "equal counts: ties sit in ascending expert id");
    check(compact_arm_equals_host(ids, 64, 8, 256), "equal counts: the counts-only arm equals the host, slot for slot");
}

static void test_route_padded_groups() {
    // Counts 100, 60, 51, 49, 40: the head's group takes 60 and 51 (at least half of 100), 49 starts a second group.
    const std::vector<int32_t> ids = ids_from(100, 3, [](size_t t, size_t s) -> int32_t {
        return s == 0 ? 0 : s == 1 ? (t < 60 ? 1 : 3) : (t < 49 ? 2 : 4);
    });
    // Experts: 0 -> 100 rows, 1 -> 60, 2 -> 49, 3 -> 40, 4 -> 51.
    check(compare_with_host(ids, 100, 3, 8).ok, "padded groups: device route matches the host's shapes and outputs");
    moe_pp_route_plan plan;
    check(moe_pp_plan_resident_route(ids.data(), 100, 3, 8, std::vector<uint8_t>(8, 1), &plan), "padded groups plan");
    check(plan.layout.groups.size() == 2 && plan.layout.groups[0].end == 3 && plan.layout.groups[0].n_rows == 128 &&
              plan.layout.groups[1].begin == 3 && plan.layout.groups[1].end == 5 && plan.layout.groups[1].n_rows == 64,
          "padded groups: 128-row slots for the first three experts, 64-row slots for the last two");
    check(plan.layout.packed_rows == 3 * 128 + 2 * 64 && plan.table.size() == 300,
          "padded groups: 512 packed rows hold 300 routed rows, and only those are in the table");
    const std::vector<int32_t> order = { 0, 1, 4, 2, 3 };
    check(plan.sorted_experts == order, "padded groups: experts by row count, largest first");
    check(compact_arm_equals_host(ids, 100, 3, 8), "padded groups: the counts-only arm equals the host, slot for slot");
}

static void test_route_absent_experts() {
    // 256 experts, two routed: the 254 absent experts have no slot, no span and no row.
    const std::vector<int32_t> ids = ids_from(10, 2, [](size_t, size_t s) { return s == 0 ? 255 : 0; });
    check(compare_with_host(ids, 10, 2, 256).ok, "absent experts: device route matches the host");
    check(compact_arm_equals_host(ids, 10, 2, 256), "absent experts: the counts-only arm equals the host");
    moe_pp_route_plan plan;
    check(moe_pp_plan_resident_route(ids.data(), 10, 2, 256, std::vector<uint8_t>(256, 1), &plan) &&
              plan.sorted_experts.size() == 2 && plan.layout.slot_base_row.size() == 2 && plan.counts[1] == 0 &&
              plan.offsets[1] == 10 && plan.offsets[255] == 10 && plan.offsets[256] == 20,
          "absent experts: two slots, zero counts elsewhere, prefix sums skip them");
}

static void test_route_last_token_crop() {
    // A cropped final layer keeps one row: eight experts of one row each tie into one 64-row group.
    const std::vector<int32_t> one_token = { 5, 9, 1, 200, 17, 3, 44, 130 };
    check(compare_with_host(one_token, 1, 8, 256).ok, "last-token crop: device route matches the host");
    check(compact_arm_equals_host(one_token, 1, 8, 256), "last-token crop: the counts-only arm equals the host");
    moe_pp_route_plan plan;
    check(moe_pp_plan_resident_route(one_token.data(), 1, 8, 256, std::vector<uint8_t>(256, 1), &plan) &&
              plan.layout.groups.size() == 1 && plan.layout.groups[0].n_rows == 64 && plan.table.size() == 8,
          "last-token crop: one group, eight routed rows");
    // The cropped rows the capture holds as -1 are not an input: a route handed them is refused, not guessed.
    const std::vector<int32_t> cropped(8, -1);
    check(!moe_pp_plan_resident_route(cropped.data(), 1, 8, 256, std::vector<uint8_t>(256, 1), &plan),
          "last-token crop: a row of -1 is refused");
}

static void test_route_invalid_ids() {
    moe_pp_route_plan plan;
    plan.counts = { 42 };
    const std::vector<uint8_t> resident(16, 1);
    for (const int32_t bad : { -1, 16, 17, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max() }) {
        std::vector<int32_t> ids = { 1, 2, 3, 4, 5, 6, 7, 8 };
        ids[5]                   = bad;
        check(!moe_pp_plan_resident_route(ids.data(), 2, 4, 16, resident, &plan) && plan.counts.size() == 1 &&
                  plan.counts[0] == 42,
              "invalid IDs: an ID outside [0, n_experts) is refused and leaves the output untouched");
    }
    const std::vector<int32_t> ok = { 1, 2, 3, 4 };
    check(moe_pp_plan_resident_route(ok.data(), 1, 4, 16, resident, &plan), "invalid IDs: a valid row still plans");
    check(!moe_pp_plan_resident_route(nullptr, 1, 4, 16, resident, &plan), "invalid IDs: null IDs are refused");
    check(!moe_pp_plan_resident_route(ok.data(), 0, 4, 16, resident, &plan), "invalid IDs: no tokens is refused");
    check(!moe_pp_plan_resident_route(ok.data(), 1, 0, 16, resident, &plan), "invalid IDs: no slots is refused");
    check(!moe_pp_plan_resident_route(ok.data(), 1, 4, 0, resident, &plan), "invalid IDs: no experts is refused");
    check(!moe_pp_plan_resident_route(ok.data(), 1, 4, 16, resident, nullptr), "invalid IDs: a null output is refused");
    check(!moe_pp_plan_resident_route(ok.data(), std::numeric_limits<size_t>::max(), 4, 16, resident, &plan),
          "invalid IDs: a token count past int32 is refused");
}

static void test_route_counts_rejections() {
    moe_pp_route_plan plan;
    plan.counts = { 42 };
    check(!moe_pp_plan_from_counts({}, &plan) && plan.counts.size() == 1, "counts: no experts is refused");
    check(!moe_pp_plan_from_counts({ 0, 0, 0 }, &plan) && plan.counts.size() == 1, "counts: all zero is refused");
    check(!moe_pp_plan_from_counts({ 1, 2 }, nullptr), "counts: a null output is refused");
    const uint32_t big = 0x80000000u;
    check(!moe_pp_plan_from_counts({ big, 1 }, &plan) && plan.counts.size() == 1,
          "counts: a total past int32 is refused");
    check(moe_pp_plan_from_counts({ 0, 5, 0, 3 }, &plan) && plan.sorted_experts == std::vector<int32_t>({ 1, 3 }),
          "counts: a valid row of counts plans");
}

static void test_route_mixed_layer() {
    // One expert of 16 off the device refuses the layer, even when this micro-batch routes only to resident experts.
    const std::vector<int32_t> ids =
        ids_from(8, 4, [](size_t t, size_t s) { return static_cast<int32_t>((t + s) % 4); });
    std::vector<uint8_t> flags(16, 1);
    moe_pp_route_plan    plan;
    check(moe_pp_plan_resident_route(ids.data(), 8, 4, 16, flags, &plan), "mixed layer: all resident plans");
    flags[15] = 0;
    check(!moe_pp_plan_resident_route(ids.data(), 8, 4, 16, flags, &plan),
          "mixed layer: one unrouted non-resident expert refuses the layer");
    flags[15] = 1;
    flags[2]  = 0;
    check(!moe_pp_plan_resident_route(ids.data(), 8, 4, 16, flags, &plan),
          "mixed layer: a routed non-resident expert refuses the layer");
    check(!moe_pp_plan_resident_route(ids.data(), 8, 4, 16, std::vector<uint8_t>(15, 1), &plan),
          "mixed layer: flags for fewer experts than the layer holds are refused");
}

static void test_route_shapes_follow_the_ids() {
    // The oneDNN submission is one primitive per group shape. Two micro-batches of the same dimensions give
    // different shapes, so no single shape serves both: the host has to know the counts to pick them.
    const std::vector<int32_t> even =
        ids_from(100, 3, [](size_t t, size_t s) { return static_cast<int32_t>((t * 3 + s) % 6); });
    const std::vector<int32_t> hot =
        ids_from(100, 3, [](size_t t, size_t s) { return s == 0 ? 0 : static_cast<int32_t>(1 + (t + s) % 5); });
    moe_pp_route_plan          a;
    moe_pp_route_plan          b;
    const std::vector<uint8_t> resident(8, 1);
    check(moe_pp_plan_resident_route(even.data(), 100, 3, 8, resident, &a) &&
              moe_pp_plan_resident_route(hot.data(), 100, 3, 8, resident, &b),
          "shapes: both micro-batches plan");
    check(shape_of(a.layout) != shape_of(b.layout), "shapes: the group shapes differ between micro-batches");
    check(compare_with_host(even, 100, 3, 8).ok && compare_with_host(hot, 100, 3, 8).ok,
          "shapes: each matches the host");
}

static void test_route_random() {
    std::mt19937 rng(0x0b17);
    int          n_exact = 0;
    for (int trial = 0; trial < 300; ++trial) {
        const size_t        n_experts = 8 + rng() % 249;
        const size_t        n_ids     = 1 + rng() % std::min<size_t>(8, n_experts);
        const size_t        n_tokens  = 1 + rng() % 200;
        // Skewed weights so counts spread and some tie.
        std::vector<double> w(n_experts);
        for (double & x : w) {
            x = std::pow(static_cast<double>(rng() % 1000 + 1), (trial % 3) + 1.0);
        }
        std::vector<int32_t> ids(n_tokens * n_ids);
        for (size_t t = 0; t < n_tokens; ++t) {
            std::vector<double> ww = w;
            for (size_t s = 0; s < n_ids; ++s) {
                std::discrete_distribution<size_t> d(ww.begin(), ww.end());
                const size_t                       e = d(rng);
                ids[t * n_ids + s]                   = static_cast<int32_t>(e);
                ww[e]                                = 0.0;
            }
        }
        const route_comparison cmp = compare_with_host(ids, n_tokens, n_ids, n_experts);
        if (!cmp.ok) {
            check(false, "random: device route matches the host");
            return;
        }
        n_exact += cmp.exact_order ? 1 : 0;
        if (!compact_arm_equals_host(ids, n_tokens, n_ids, n_experts)) {
            check(false, "random: the counts-only arm equals the host, slot for slot");
            return;
        }
    }
    check(n_exact > 0, "random: some routings have no ties, so the whole table was compared byte for byte");
}

// Real routes: the accepted ordered Qwen4 prompt, 40 layers x 8 IDs per token, little-endian int32, token after
// token. Set MOE_PP_PACK_ROUTES to its prompt-routes.bin; without it the check is skipped (the archive is not in
// every checkout).
static void test_route_real_prompt() {
    const char * path = std::getenv("MOE_PP_PACK_ROUTES");
    if (path == nullptr) {
        std::printf("SKIP: real routes (MOE_PP_PACK_ROUTES unset)\n");
        return;
    }
    constexpr size_t n_layers = 40, n_ids = 8, n_experts = 256, ubatch = 512, resident_layers = 25;
    std::FILE *      f = std::fopen(path, "rb");
    check(f != nullptr, "real routes: the file opens");
    if (f == nullptr) {
        return;
    }
    std::vector<int32_t> all;
    int32_t              buf[4096];
    size_t               got;
    while ((got = std::fread(buf, sizeof(int32_t), 4096, f)) > 0) {
        all.insert(all.end(), buf, buf + got);
    }
    std::fclose(f);
    check(all.size() % (n_layers * n_ids) == 0, "real routes: the file holds whole tokens");
    const size_t n_tokens = all.size() / (n_layers * n_ids);
    size_t       compared = 0, cropped = 0, ties = 0, ties_same_order = 0, id_bytes_res = 0, desc_min_res = 0,
           desc_full_res = 0, groups_res = 0, packed_res = 0, routed_res = 0, static_res = 0, active_res = 0,
           plans_res = 0;
    std::vector<std::vector<std::pair<size_t, size_t>>> shapes_res;
    for (size_t layer = 0; layer < n_layers; ++layer) {
        for (size_t first = 0; first < n_tokens; first += ubatch) {
            const size_t         last = std::min(first + ubatch, n_tokens);
            std::vector<int32_t> ids;
            size_t               rows = 0;
            for (size_t t = first; t < last; ++t) {
                const int32_t * row = &all[(t * n_layers + layer) * n_ids];
                if (row[0] == -1) {
                    // A cropped row of the last layer: all eight IDs are -1, and the graph does not route it.
                    bool all_neg = true;
                    for (size_t s = 0; s < n_ids; ++s) {
                        all_neg = all_neg && row[s] == -1;
                    }
                    check(all_neg && layer == n_layers - 1,
                          "real routes: a cropped row is all -1 and only in the last layer");
                    // A route handed the raw row is refused.
                    moe_pp_route_plan p;
                    check(!moe_pp_plan_resident_route(row, 1, n_ids, n_experts, std::vector<uint8_t>(n_experts, 1), &p),
                          "real routes: a raw cropped row is refused");
                    ++cropped;
                    continue;
                }
                ids.insert(ids.end(), row, row + n_ids);
                ++rows;
            }
            if (rows == 0) {
                continue;  // the node is not run
            }
            const route_comparison cmp = compare_with_host(ids, rows, n_ids, n_experts);
            check(cmp.ok, "real routes: device route matches the host");
            check(compact_arm_equals_host(ids, rows, n_ids, n_experts),
                  "real routes: the counts-only arm equals the host, slot for slot");
            ++compared;
            moe_pp_route_plan plan;
            if (!moe_pp_plan_resident_route(ids.data(), rows, n_ids, n_experts, std::vector<uint8_t>(n_experts, 1),
                                            &plan)) {
                check(false, "real routes: plan builds");
                continue;
            }
            if (!cmp.exact_order) {
                ++ties;
                ties_same_order += cmp.same_order ? 1 : 0;
            }
            if (layer < resident_layers) {
                const size_t g = plan.layout.groups.size();
                const size_t a = plan.sorted_experts.size();
                id_bytes_res += rows * n_ids * sizeof(int32_t);
                desc_min_res += 2 * sizeof(uint32_t) + g * 3 * sizeof(uint32_t);
                desc_full_res += 2 * sizeof(uint32_t) + g * 3 * sizeof(uint32_t) + a * sizeof(uint32_t);
                groups_res += g;
                active_res += a;
                packed_res += plan.layout.packed_rows;
                routed_res += plan.table.size();
                static_res += n_experts * ((rows + moe_pp_gemm_row_align - 1) & ~(moe_pp_gemm_row_align - 1));
                shapes_res.push_back(shape_of(plan.layout));
                ++plans_res;
            }
        }
    }
    std::sort(shapes_res.begin(), shapes_res.end());
    const size_t distinct = std::unique(shapes_res.begin(), shapes_res.end()) - shapes_res.begin();
    check(compared > 0 && cropped > 0, "real routes: layers and the cropped final layer were both compared");
    check(distinct > 1, "real routes: the group shapes of the resident layers are not one shape");
    check(desc_full_res < id_bytes_res, "real routes: the compact descriptor is smaller than the ID copy");
    std::printf(
        "real routes: %zu tokens, %zu layer-microbatch plans compared, %zu cropped rows, %zu with ties "
        "(%zu in the host's order)\n",
        n_tokens, compared, cropped, ties, ties_same_order);
    std::printf(
        "layers 0-24: %zu plans, %zu distinct group-shape signatures, %.2f groups and %.1f active experts per "
        "plan\n",
        plans_res, distinct, double(groups_res) / double(plans_res), double(active_res) / double(plans_res));
    std::printf("layers 0-24: routed rows %zu, packed rows %zu (%.3fx), count-free static rows %zu (%.1fx)\n",
                routed_res, packed_res, double(packed_res) / double(routed_res), static_res,
                double(static_res) / double(routed_res));
    std::printf("layers 0-24: ID copy %zu B, descriptor without expert ids %zu B, with them %zu B, counts-only %zu B\n",
                id_bytes_res, desc_min_res, desc_full_res, plans_res * n_experts * sizeof(uint32_t));
}

// ---- The resident-stage profile's host side (moe-pp-stage-profile.hpp, llama.cpp-66tw) ----

// Five tokens of one layer: expert 0 on four of them, 28 other experts once each. Layer 0 is filler, so a layer
// range that starts at 1 must skip it; micro-batch 1 is the lone token with eight experts once each.
static std::vector<int32_t> stage_routes() {
    constexpr size_t     ids = 8;
    std::vector<int32_t> r(5 * 2 * ids, 0);
    const int32_t        rows[5][8] = { { 0, 1, 2, 3, 4, 5, 6, 7 },        { 0, 8, 9, 10, 11, 12, 13, 14 },
                                        { 0, 16, 17, 18, 19, 20, 21, 22 }, { 0, 23, 24, 25, 26, 27, 28, 29 },
                                        { 30, 31, 15, 14, 13, 12, 11, 10 } };
    for (size_t t = 0; t < 5; ++t) {
        for (size_t s = 0; s < ids; ++s) {
            r[(t * 2 + 0) * ids + s] = static_cast<int32_t>(s);  // layer 0: filler
            r[(t * 2 + 1) * ids + s] = rows[t][s];
        }
    }
    return r;
}

static void test_stage_shapes_follow_the_routes() {
    std::vector<ggml_sycl::moe_pp_stage_shape> shapes;
    check(ggml_sycl::moe_pp_stage_shapes(stage_routes(), 5, 2, 32, { 4, 1 }, 1, 2, &shapes), "stage shapes: accepted");
    check(shapes.size() == 2, "stage shapes: one per micro-batch for the one layer asked for");
    if (shapes.size() != 2) {
        return;
    }
    const auto & a = shapes[0];
    check(a.layer == 1 && a.micro == 0 && a.tokens == 4, "stage shapes: first is layer 1, micro-batch 0, 4 tokens");
    check(a.experts == 29 && a.routed_rows == 32, "stage shapes: 29 active experts moving 32 rows");
    check(a.counts.size() == 29 && a.counts[0] == 4 && a.counts[1] == 1 && a.counts[28] == 1,
          "stage shapes: counts largest first");
    check(a.groups == 2 && a.packed_rows == 64 + 28 * 64, "stage shapes: the head alone, then 28 slots of 64 rows");
    const auto & b = shapes[1];
    check(b.tokens == 1 && b.micro == 1 && b.experts == 8 && b.routed_rows == 8 && b.groups == 1 &&
              b.packed_rows == 8 * 64,
          "stage shapes: the lone token is eight experts of one row in one group");
}

static void test_stage_shapes_refuse_bad_input() {
    std::vector<ggml_sycl::moe_pp_stage_shape> shapes;
    auto                                       routes = stage_routes();
    check(!ggml_sycl::moe_pp_stage_shapes(routes, 5, 2, 32, { 4, 2 }, 1, 2, &shapes),
          "stage shapes: micro-batches summing past the tokens are refused");
    check(!ggml_sycl::moe_pp_stage_shapes(routes, 5, 2, 32, { 4, 1 }, 1, 3, &shapes),
          "stage shapes: a layer range past the layers is refused");
    check(!ggml_sycl::moe_pp_stage_shapes(routes, 5, 2, 16, { 4, 1 }, 1, 2, &shapes),
          "stage shapes: an id past the expert count is refused");
    auto neg = routes;
    neg[(0 * 2 + 1) * 8] = -1;
    check(!ggml_sycl::moe_pp_stage_shapes(neg, 5, 2, 32, { 4, 1 }, 1, 2, &shapes),
          "stage shapes: a cropped -1 id is refused");
    auto dup = routes;
    dup[(0 * 2 + 1) * 8 + 1] = 0;
    check(!ggml_sycl::moe_pp_stage_shapes(dup, 5, 2, 32, { 4, 1 }, 1, 2, &shapes),
          "stage shapes: an expert twice in one token's row is refused");
    check(!ggml_sycl::moe_pp_stage_shapes(routes, 5, 2, 32, { 4, 1 }, 1, 2, nullptr), "stage shapes: no output");
    check(shapes.empty(), "stage shapes: a refusal leaves the output untouched");
}

static ggml_sycl::moe_pp_stage_shape stage_fake(size_t tokens, size_t packed) {
    ggml_sycl::moe_pp_stage_shape s;
    s.tokens      = tokens;
    s.packed_rows = packed;
    return s;
}

static void test_stage_pick_shapes() {
    std::vector<ggml_sycl::moe_pp_stage_shape> shapes = { stage_fake(512, 300), stage_fake(512, 100),
                                                          stage_fake(230, 90),  stage_fake(512, 200),
                                                          stage_fake(512, 100), stage_fake(230, 50),
                                                          stage_fake(230, 70) };
    ggml_sycl::moe_pp_stage_pick pick;
    check(ggml_sycl::moe_pp_stage_pick_shapes(shapes, 512, &pick), "stage pick: accepted");
    check(pick.min_i == 1, "stage pick: the smallest, the lower index on a tie");
    check(pick.max_i == 0, "stage pick: the largest");
    check(pick.median_i == 3, "stage pick: the median of 100, 100, 200, 300 sorted by packed rows then index");
    check(pick.tail_i == 6, "stage pick: the median of the 230-token shapes");
    check(!ggml_sycl::moe_pp_stage_pick_shapes({ stage_fake(512, 1) }, 512, &pick), "stage pick: no tail is refused");
    check(!ggml_sycl::moe_pp_stage_pick_shapes({ stage_fake(230, 1) }, 512, &pick), "stage pick: no full is refused");
}

static void test_stage_slope() {
    ggml_sycl::moe_pp_slope s;
    check(ggml_sycl::moe_pp_stage_slope(2, 10.0, 6, 18.0, &s), "stage slope: accepted");
    check(std::fabs(s.service_ms - 2.0) < 1e-12 && std::fabs(s.intercept_ms - 6.0) < 1e-12,
          "stage slope: 2 ms per repetition, 6 ms fixed");
    check(!ggml_sycl::moe_pp_stage_slope(2, 10.0, 6, 10.0, &s), "stage slope: a flat line has no service");
    check(!ggml_sycl::moe_pp_stage_slope(2, 10.0, 6, 8.0, &s), "stage slope: a falling line has no service");
    check(!ggml_sycl::moe_pp_stage_slope(6, 10.0, 2, 18.0, &s), "stage slope: k2 must exceed k1");
    check(!ggml_sycl::moe_pp_stage_slope(2, 10.0, 6, 50.0, &s), "stage slope: a first point far below the line is not a slope");
}

static void test_stage_rates() {
    moe_pp_packed_layout pack;
    check(moe_pp_pack_gemm_groups(std::vector<size_t>(8, 3), &pack), "stage rates: layout");
    check(ggml_sycl::moe_pp_stage_gemm_flops(pack, 512, 2048) == 2.0 * 512 * 2048 * 512,
          "stage rates: 2 m k times the 512 packed rows");
    check(ggml_sycl::moe_pp_stage_dequant_bytes(34, 1048576) == 34.0 * (1048576 / 32 * 34 + 1048576 * 2),
          "stage rates: dequant reads 34 B per 32 weights and writes 2 B each");
    check(ggml_sycl::moe_pp_stage_copy_bytes(10, 4, 4, 2) == 240.0, "stage rates: copy bytes");
    check(std::fabs(ggml_sycl::moe_pp_stage_rate(1e9, 1.0) - 1000.0) < 1e-9, "stage rates: 1e9 B in 1 ms is 1000 GB/s");
    check(ggml_sycl::moe_pp_stage_rate(1e9, 0.0) == 0.0, "stage rates: zero time gives zero, not infinity");
}

static void test_stage_points() {
    // Unsorted points come back sorted by key count, and points sharing one key (every full 512-token shape moves 4096
    // rows) collapse to their mean, so an interpolation never divides by a zero-width interval.
    const auto pts = ggml_sycl::moe_pp_stage_points({ { 4096, 6 }, { 100, 1 }, { 4096, 2 }, { 4096, 4 } });
    check(pts.size() == 2 && pts[0].first == 100 && pts[0].second == 1 && pts[1].first == 4096 &&
              std::fabs(pts[1].second - 4.0) < 1e-12,
          "stage points: sorted, ties averaged");
}

static void test_stage_total() {
    const std::vector<std::pair<double, double>> pts = { { 100, 1 }, { 200, 3 }, { 400, 4 } };
    const std::vector<ggml_sycl::moe_pp_stage_shape> shapes = { stage_fake(512, 100), stage_fake(512, 150),
                                                                stage_fake(512, 300), stage_fake(512, 500),
                                                                stage_fake(512, 50),  stage_fake(230, 100) };
    check(std::fabs(ggml_sycl::moe_pp_stage_total(shapes, 512, pts, { 50, 2 }) - 15.5) < 1e-12,
          "stage total: interpolates between samples, clamps outside them, scales the tail by packed rows");
    check(ggml_sycl::moe_pp_stage_total(shapes, 512, {}, { 50, 2 }) < 0, "stage total: no samples is refused");
    check(ggml_sycl::moe_pp_stage_total(shapes, 512, { { 100, 2 } }, { 50, 2 }) == 5 * 2.0 + 4.0,
          "stage total: one sample stands for every full shape");
    // Dequant follows the active experts, the copies the routed rows: the key picks which count a shape is read by.
    std::vector<ggml_sycl::moe_pp_stage_shape> keyed = { stage_fake(512, 1000), stage_fake(512, 1000),
                                                         stage_fake(230, 1000) };
    keyed[0].experts = 10; keyed[0].routed_rows = 400;
    keyed[1].experts = 30; keyed[1].routed_rows = 400;
    keyed[2].experts = 20; keyed[2].routed_rows = 100;
    using ggml_sycl::moe_pp_stage_key;
    check(std::fabs(ggml_sycl::moe_pp_stage_total(keyed, 512, { { 10, 1 }, { 30, 5 } }, { 10, 1 },
                                                  moe_pp_stage_key::experts) - (1 + 5 + 2)) < 1e-12,
          "stage total: keyed by experts, 10 and 30 read the samples and the 20-expert tail is twice its 10");
    check(std::fabs(ggml_sycl::moe_pp_stage_total(keyed, 512, { { 400, 3 } }, { 100, 1 },
                                                  moe_pp_stage_key::routed_rows) - (3 + 3 + 1)) < 1e-12,
          "stage total: keyed by routed rows");
}

static ggml_sycl::moe_pp_stage_totals stage_base() {
    ggml_sycl::moe_pp_stage_totals t;
    t.dequant_ms = 700; t.gemm_ms = 900; t.gather_ms = 30; t.scatter_ms = 30; t.chain_ms = 1700;
    t.routed_rows = 40000; t.packed_rows = 60000; t.gemm_gflops_min = 40000; t.gemm_gflops_max = 60000;
    return t;
}

static bool stage_is(const ggml_sycl::moe_pp_stage_decision & d, const char * limiting, const char * follow,
                     bool admitted, const char * code) {
    return d.limiting == limiting && d.follow_up == follow && d.admitted == admitted && d.reason.rfind(code, 0) == 0;
}

static void test_stage_classify() {
    using ggml_sycl::moe_pp_stage_classify;
    auto t = stage_base();
    check(stage_is(moe_pp_stage_classify(t), "gemm", "less_padding", true, "padding"),
          "stage classify: GEMM limits and a third of its rows are padding: less padding");
    t = stage_base();
    t.routed_rows = 58000;
    check(stage_is(moe_pp_stage_classify(t), "gemm", "packing_change", true, "gemm_below_peak"),
          "stage classify: GEMM limits, padding is small, GEMM is at a third of peak: a packing change");
    t.gemm_gflops_max = 150000;
    t.gemm_gflops_min = 120000;
    check(stage_is(moe_pp_stage_classify(t), "gemm", "none", false, "gemm_at_peak"),
          "stage classify: GEMM at 80% of the peak is closed");
    t = stage_base();
    t.dequant_ms = 900; t.gemm_ms = 500;
    check(stage_is(moe_pp_stage_classify(t), "dequant", "dequant_kernel", true, "dequant"),
          "stage classify: dequant limits");
    t = stage_base();
    t.gather_ms = 400; t.scatter_ms = 400; t.dequant_ms = 300; t.gemm_ms = 300; t.chain_ms = 1400;
    t.dequant_traced_ms = 300;
    check(stage_is(moe_pp_stage_classify(t), "copy", "packing_change", true, "copy"),
          "stage classify: gather plus scatter limits");
    t = stage_base();
    t.chain_ms = 2300;
    t.dequant_ms = 500; t.gemm_ms = 500; t.gather_ms = 100; t.scatter_ms = 100;
    t.dequant_traced_ms = 500;
    check(stage_is(moe_pp_stage_classify(t), "submission", "none", false, "not_resident_stage"),
          "stage classify: what the chain adds over its stages limits: not a resident stage");
    t = stage_base();
    t.measured_ms = 600; t.chain_ms = 600; t.dequant_ms = 150; t.dequant_traced_ms = 150; t.gemm_ms = 200; t.gather_ms = 100; t.scatter_ms = 100;
    check(stage_is(moe_pp_stage_classify(t), "none", "none", false, "below_bar"),
          "stage classify: the largest stage under 5% of the prompt closes G2");
    t = stage_base();
    t.chain_ms = 2600;
    check(stage_is(moe_pp_stage_classify(t), "none", "none", false, "reconcile_chain"),
          "stage classify: a chain over 130% of the traced layers that contain it is refused");
    t = stage_base();
    t.dequant_traced_ms = 2 * t.dequant_ms;
    check(stage_is(moe_pp_stage_classify(t), "none", "none", false, "reconcile_dequant"),
          "stage classify: a dequant far from the traced dequant launches is refused");
    t = stage_base();
    t.measured_ms = 3 * t.chain_ms;
    check(moe_pp_stage_classify(t).admitted,
          "stage classify: a chain well below the traced layers is priced, since they hold other work");
    t = stage_base();
    t.dequant_ms = t.dequant_traced_ms = 1500;
    check(stage_is(moe_pp_stage_classify(t), "none", "none", false, "overlap"),
          "stage classify: stages summing far past the chain is refused");
    t = stage_base();
    t.gemm_gflops_min = 10000;
    check(stage_is(moe_pp_stage_classify(t), "none", "none", false, "gemm_scaling"),
          "stage classify: GEMM rate varying more than 2x across shapes is refused");
}

// The accepted Qwen4 prompt: layers 0-24 in micro-batches of 512, 512, 512 and 230 tokens are the 100 layer-batches the
// stage profile prices. Its sampled shapes are what the device command times, so they are pinned here.
static void test_stage_real_prompt() {
    const char * path = std::getenv("MOE_PP_PACK_ROUTES");
    if (path == nullptr) {
        std::printf("SKIP: stage shapes of the real prompt (MOE_PP_PACK_ROUTES unset)\n");
        return;
    }
    std::vector<int32_t> routes(1766 * 40 * 8);
    std::FILE *          f  = std::fopen(path, "rb");
    const size_t         rd = f ? std::fread(routes.data(), sizeof(int32_t), routes.size(), f) : 0;
    if (f) {
        std::fclose(f);
    }
    check(rd == routes.size(), "stage real: the capture holds 1766 x 40 x 8 ids");
    std::vector<ggml_sycl::moe_pp_stage_shape> shapes;
    check(ggml_sycl::moe_pp_stage_shapes(routes, 1766, 40, 256, { 512, 512, 512, 230 }, 0, 25, &shapes) &&
              shapes.size() == 100,
          "stage real: 100 layer-batches");
    ggml_sycl::moe_pp_stage_pick pick;
    if (shapes.size() != 100 || !ggml_sycl::moe_pp_stage_pick_shapes(shapes, 512, &pick)) {
        check(false, "stage real: a pick");
        return;
    }
    check(shapes[pick.min_i].packed_rows == 10240 && shapes[pick.median_i].packed_rows == 14208 &&
              shapes[pick.max_i].packed_rows == 17152 && shapes[pick.tail_i].packed_rows == 9856,
          "stage real: sampled packed rows are 10240, 14208, 17152 and, for the tail, 9856");
}

// The batched Q8_0 SOA dequant's variant choice (llama.cpp-66tw): a variant launches only where every source and the
// destination meet its alignment, the shape is whole 32-weight blocks and the device has its sub-group size.
static void test_dequant_q8_soa_variant_plan() {
    using ggml_sycl::q8_soa_dequant_variant;
    using ggml_sycl::q8_soa_dequant_variant_usable;
    using ggml_sycl::q8_soa_sub_group_bit;
    const uint32_t both = q8_soa_sub_group_bit(16) | q8_soa_sub_group_bit(32);
    alignas(64) static unsigned char arena[1 << 12];
    const void * aligned[3] = { arena, arena + 64, arena + 128 };
    const void * shifted[3] = { arena, arena + 66, arena + 128 };  // the second source is 2 bytes off 4 and 16
    const void * off_four[3] = { arena, arena + 68, arena + 128 };  // 4-byte aligned, not 16
    const void * with_null[3] = { arena, nullptr, arena + 128 };
    const void * dst          = arena + 256;
    for (int v = 1; v < static_cast<int>(q8_soa_dequant_variant::count); ++v) {
        const auto variant = static_cast<q8_soa_dequant_variant>(v);
        check(q8_soa_dequant_variant_usable(variant, aligned, 3, dst, 1 << 20, both), "aligned launch refused");
        check(q8_soa_dequant_variant_usable(variant, aligned, 3, dst, 96, both), "a launch shorter than a step refused");
        check(!q8_soa_dequant_variant_usable(variant, shifted, 3, dst, 1 << 20, both), "a source 2 bytes off accepted");
        check(!q8_soa_dequant_variant_usable(variant, shifted + 1, 1, dst, 1 << 20, both),
              "a first source off accepted");
        check(!q8_soa_dequant_variant_usable(variant, shifted, 2, dst, 1 << 20, both), "a last source off accepted");
        check(!q8_soa_dequant_variant_usable(variant, aligned, 3, static_cast<const char *>(dst) + 2, 1 << 20, both),
              "a destination 2 bytes off accepted");
        check(!q8_soa_dequant_variant_usable(variant, aligned, 3, static_cast<const char *>(dst) + 8, 1 << 20, both),
              "a destination 8 bytes off accepted");
        check(!q8_soa_dequant_variant_usable(variant, with_null, 3, dst, 1 << 20, both), "a null source accepted");
        check(!q8_soa_dequant_variant_usable(variant, aligned, 0, dst, 1 << 20, both), "no experts accepted");
        check(!q8_soa_dequant_variant_usable(variant, nullptr, 3, dst, 1 << 20, both), "a null table accepted");
        check(!q8_soa_dequant_variant_usable(variant, aligned, 3, nullptr, 1 << 20, both), "a null destination accepted");
        check(!q8_soa_dequant_variant_usable(variant, aligned, 3, dst, 0, both), "an empty expert accepted");
        check(!q8_soa_dequant_variant_usable(variant, aligned, 3, dst, 40, both), "a partial block accepted");
        check(!q8_soa_dequant_variant_usable(variant, aligned, 3, dst, 48, both), "a block and a half accepted");
        const int      sg   = ggml_sycl::q8_soa_variant_shape_of(variant).sub_group;
        const uint32_t only = sg == 16 ? q8_soa_sub_group_bit(32) : q8_soa_sub_group_bit(16);
        check(!q8_soa_dequant_variant_usable(variant, aligned, 3, dst, 1 << 20, only),
              "a device without the required sub-group size accepted");
        check(!q8_soa_dequant_variant_usable(variant, aligned, 3, dst, 1 << 20, 0), "an empty sub-group mask accepted");
        check(q8_soa_dequant_variant_usable(variant, off_four, 3, dst, 1 << 20, both),
              "a source aligned to 4 bytes but not 16 refused");
    }
    check(!q8_soa_dequant_variant_usable(q8_soa_dequant_variant::reference, aligned, 3, dst, 1 << 20, both),
          "the reference counted as a fast variant");
    check(!q8_soa_dequant_variant_usable(q8_soa_dequant_variant::count, aligned, 3, dst, 1 << 20, both),
          "an out-of-range variant accepted");
    check(!q8_soa_dequant_variant_usable(static_cast<q8_soa_dequant_variant>(-1), aligned, 3, dst, 1 << 20, both),
          "a negative variant accepted");
    check(ggml_sycl::k_q8_soa_dequant_variant != q8_soa_dequant_variant::count, "the production variant is out of range");
}

int main() {
    test_even_spread();
    test_one_hot_expert();
    test_split_boundary();
    test_random_routings();
    test_offsets_past_4gib();
    test_rejections();
    test_row_table_three_experts();
    test_row_table_one_row();
    test_row_table_rejections();
    test_phase_uniform_layout();
    test_route_equal_counts();
    test_route_padded_groups();
    test_route_absent_experts();
    test_route_last_token_crop();
    test_route_invalid_ids();
    test_route_counts_rejections();
    test_route_mixed_layer();
    test_route_shapes_follow_the_ids();
    test_route_random();
    test_route_real_prompt();
    test_stage_shapes_follow_the_routes();
    test_stage_shapes_refuse_bad_input();
    test_stage_pick_shapes();
    test_stage_slope();
    test_stage_rates();
    test_stage_points();
    test_stage_total();
    test_stage_classify();
    test_stage_real_prompt();
    test_dequant_q8_soa_variant_plan();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("PASS: packed MoE prompt scratch layout\n");
    return 0;
}
