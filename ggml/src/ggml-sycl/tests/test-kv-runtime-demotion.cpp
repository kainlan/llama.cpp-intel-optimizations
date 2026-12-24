#include "../../../../tests/test-skip.h"  // LLAMA_TEST_EXIT_SKIP: the one definition of "77 means skip"
#include "../kv-decode-room.hpp"
#include "../kv-runtime-demotion.hpp"
#include "../tlsf-allocator.hpp"
#include "kv-loan-preflight.hpp"
#include "kv-region-test-model.hpp"

#include <algorithm>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#    include <sys/wait.h>
#    include <unistd.h>
#endif

// The build is -DNDEBUG (Release), so assert() would compile away and the
// test would pass vacuously (llama.cpp-u2mz). Use an explicit check that
// always runs, per the test-zone-sizing.cpp precedent in this directory.
#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, msg); \
            return 1;                                                           \
        }                                                                       \
    } while (0)

// Numeric variant printing got/want, per the test-kv-slice-sizing.cpp
// check_eq() precedent. Both operands are cast to long long so size_t and int
// fields share one macro without format-specifier mismatches.
#define CHECK_EQ(got, want, msg)                                                                                       \
    do {                                                                                                               \
        const long long got_v_  = (long long) (got);                                                                   \
        const long long want_v_ = (long long) (want);                                                                  \
        if (got_v_ != want_v_) {                                                                                       \
            std::fprintf(stderr, "FAIL: %s:%d: %s (got %lld, want %lld)\n", __FILE__, __LINE__, msg, got_v_, want_v_); \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

// The key figure a case reports on its PASS line (run_case clears it before the case and prints it after a pass), so a
// gate can score one case by its own line instead of by the binary's closing "all ok".
static std::string g_case_figure;

// Sets g_case_figure, printf-style.
static void case_figure(const char * fmt, ...) {
    char    buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_case_figure = buf;
}

using ggml_sycl::context_demand_reconcile;
using ggml_sycl::context_side_demand;
using ggml_sycl::demand_scope;
using ggml_sycl::held_slot;
using ggml_sycl::kv_admission_mismatch;
using ggml_sycl::kv_alloc_slack_per_layer;
using ggml_sycl::kv_buffer_device_bytes;
using ggml_sycl::kv_buffer_layer_owner;
using ggml_sycl::kv_demotion_input;
using ggml_sycl::kv_demotion_result;
using ggml_sycl::kv_device_after_demotion;
using ggml_sycl::kv_device_fit_input;
using ggml_sycl::kv_device_residency_changed;
using ggml_sycl::kv_host_alloc_slack_per_layer;
using ggml_sycl::kv_hot_layers_override_active;
using ggml_sycl::kv_largest_fitting_n_ctx;
using ggml_sycl::kv_layer_bytes_at_n_ctx;
using ggml_sycl::kv_layer_cells;
using ggml_sycl::kv_layer_desc;
using ggml_sycl::kv_layer_tensor_bytes;
using ggml_sycl::kv_optional_layout_yield;
using ggml_sycl::kv_optional_layouts;
using ggml_sycl::kv_reads_device_arena;
using ggml_sycl::kv_residency_input;
using ggml_sycl::kv_residency_needs_refit;
using ggml_sycl::kv_residency_result;
using ggml_sycl::kv_shape;
using ggml_sycl::kv_shape_changed;
using ggml_sycl::kv_vram_available;
using ggml_sycl::kv_weight_capacity;
using ggml_sycl::layer_block_kv_device;
using ggml_sycl::plan_device_kv_fit;
using ggml_sycl::plan_optional_layout_yield;
using ggml_sycl::plan_runtime_kv_demotion;
using ggml_sycl::plan_runtime_kv_residency;
using ggml_sycl::rs_buffer_bytes;
using ggml_sycl::rs_layer_desc;
using ggml_sycl::tlsf_allocator;

// Helper: n_layers alternating geometry like GPT-OSS (even = full-attn, odd = SWA).
//
// llama.cpp-3aos: layer_kv_bytes is now a REAL per-layer
// vector (kv_per_layer/kv_per_swa_layer scalars removed) -- this helper
// still builds a uniform-width vector (kv_full on every even layer, kv_swa
// on every odd one) so every existing case below keeps its original
// numbers; that uniformity is the TEST's choice, not something the
// production type assumes.
static kv_demotion_input make_input(size_t budget, size_t vram, size_t kv_full, size_t kv_swa, int n_layers) {
    kv_demotion_input in;
    in.vram_budget = budget;
    in.vram_bytes  = vram;
    in.kv_device.assign(n_layers, 0);  // all on device 0
    in.swa_layer_mask.assign(n_layers, 0);
    in.layer_kv_bytes.assign(n_layers, kv_full);
    for (int l = 1; l < n_layers; l += 2) {
        in.swa_layer_mask[l] = 1;
        in.layer_kv_bytes[l] = kv_swa;
    }
    return in;
}

// A dense residency (index = layer id) as a plan's kv_device map.
// One optional layout copy of copy_bytes with free_bytes free beside it, in a
// zone of its own: releasing it frees one extent of both.
static kv_optional_layouts one_copy_beside_free(size_t free_bytes, size_t copy_bytes) {
    kv_optional_layouts copies;
    copies.zone.emplace_back(free_bytes + copy_bytes);
    copies.copies.push_back({ 0, copies.zone[0].allocate(copy_bytes) });
    copies.bytes.push_back(copy_bytes);
    return copies;
}

// Case 29's zone: four primaries (40 MB) each followed by its copy (48 MB),
// sealed by one more primary, with 8 MB free on top.
static kv_optional_layouts interleaved_copies() {
    const size_t        mb = 1024 * 1024;
    kv_optional_layouts copies;
    copies.zone.emplace_back(400 * mb);
    for (int k = 0; k < 4; ++k) {
        (void) copies.zone[0].allocate(40 * mb);
        copies.copies.push_back({ 0, copies.zone[0].allocate(48 * mb) });
        copies.bytes.push_back(48 * mb);
    }
    (void) copies.zone[0].allocate(40 * mb);
    return copies;
}

static std::unordered_map<int, int> kv_device_map(const std::vector<int> & kv_device) {
    std::unordered_map<int, int> map;
    for (size_t l = 0; l < kv_device.size(); ++l) {
        map[(int) l] = kv_device[l];
    }
    return map;
}

// Row sizes for the types the cases use, from ggml's own table (type ids and block
// sizes of ggml.h); the TU links no ggml-base, so the rule is restated here.
enum { TEST_TYPE_F32 = 0, TEST_TYPE_F16 = 1, TEST_TYPE_Q8_0 = 8 };

static size_t test_row_size(int32_t type, int64_t n_elements) {
    switch (type) {
        case TEST_TYPE_F32:
            return static_cast<size_t>(n_elements) * 4;
        case TEST_TYPE_F16:
            return static_cast<size_t>(n_elements) * 2;
        case TEST_TYPE_Q8_0:
            return static_cast<size_t>(n_elements / 32) * 34;
        default:
            // A type this table lacks must not read as "0 bytes" and slip through
            // an equality of zeros.
            std::fprintf(stderr, "test_row_size: unknown type id %d\n", (int) type);
            std::abort();
    }
}

// ---------------------------------------------------------------------------
// kv_region_fit cases (llama.cpp-moua H2, H3, H6).  Every case runs the fit on a
// geometry copied out of the real allocator and replays its carve on that
// allocator, so fit == carve is checked against tlsf_allocator, not a model of it.
// ---------------------------------------------------------------------------
namespace krt = kv_region_test;
using ggml_sycl::kv_carve_op;
using ggml_sycl::kv_head_placement;
using ggml_sycl::kv_head_slot_request;
using ggml_sycl::kv_layer_alloc_bytes;
using ggml_sycl::kv_layer_slot_request;
using ggml_sycl::kv_region_fit;
using ggml_sycl::kv_region_fit_result;
using ggml_sycl::kv_region_request;
using krt::KiB;
using krt::MiB;

static kv_region_request layers_request(const std::vector<uint32_t> & full,
                                        size_t                        full_bytes,
                                        const std::vector<uint32_t> & swa       = {},
                                        size_t                        swa_bytes = 0) {
    kv_region_request r;
    for (uint32_t l : full) {
        kv_layer_slot_request s;
        s.layer    = l;
        s.group    = ggml_sycl::KV_SLOT_FULL;
        s.kv_bytes = full_bytes;
        r.layers.push_back(s);
    }
    for (uint32_t l : swa) {
        kv_layer_slot_request s;
        s.layer    = l;
        s.group    = ggml_sycl::KV_SLOT_SWA;
        s.kv_bytes = swa_bytes;
        r.layers.push_back(s);
    }
    return r;
}

static kv_head_slot_request head_slot(const char * cohort,
                                      uint32_t     index,
                                      size_t       size,
                                      bool         names_weight = false,
                                      uint64_t     owner        = 1) {
    kv_head_slot_request h;
    h.cohort       = cohort;
    h.index        = index;
    h.size         = size;
    h.owner        = owner;
    h.names_weight = names_weight;
    return h;
}

static std::vector<uint32_t> iota_layers(uint32_t from, uint32_t to) {
    std::vector<uint32_t> v;
    for (uint32_t l = from; l < to; ++l) {
        v.push_back(l);
    }
    return v;
}

static size_t device_layers(const kv_region_fit_result & f) {
    size_t n = 0;
    for (const auto & l : f.layers) {
        n += l.device ? 1 : 0;
    }
    return n;
}

// A device layer's absolute slot position, or false on the host.
static bool layer_site(const kv_region_fit_result & f, size_t i, size_t & tlsf, size_t & off) {
    const auto & l = f.layers[i];
    if (!l.device) {
        return false;
    }
    tlsf = f.extents[l.extent].tlsf;
    off  = f.extents[l.extent].offset + l.slot_offset;
    return true;
}

// Whether two fits assign every layer, head slot and after-KV term identically, down
// to the offset: the re-fit of an unchanged plan must return the plan.
static bool same_assignment(const kv_region_fit_result & a, const kv_region_fit_result & b) {
    if (a.layers.size() != b.layers.size() || a.heads.size() != b.heads.size() ||
        a.after_kv.size() != b.after_kv.size() || a.extents.size() != b.extents.size() ||
        a.carve_order.size() != b.carve_order.size()) {
        return false;
    }
    for (size_t i = 0; i < a.layers.size(); ++i) {
        size_t     ta = 0;
        size_t     oa = 0;
        size_t     tb = 0;
        size_t     ob = 0;
        const bool da = layer_site(a, i, ta, oa);
        const bool db = layer_site(b, i, tb, ob);
        if (da != db || (da && (ta != tb || oa != ob || a.layers[i].size != b.layers[i].size ||
                                a.layers[i].sidecar_offset != b.layers[i].sidecar_offset))) {
            return false;
        }
    }
    for (size_t e = 0; e < a.extents.size(); ++e) {
        if (a.extents[e].tlsf != b.extents[e].tlsf || a.extents[e].offset != b.extents[e].offset ||
            a.extents[e].size != b.extents[e].size || a.extents[e].kind != b.extents[e].kind) {
            return false;
        }
    }
    for (size_t h = 0; h < a.heads.size(); ++h) {
        if (a.heads[h].tlsf != b.heads[h].tlsf || a.heads[h].offset != b.heads[h].offset ||
            a.heads[h].size != b.heads[h].size || a.heads[h].reused != b.heads[h].reused) {
            return false;
        }
    }
    for (size_t k = 0; k < a.after_kv.size(); ++k) {
        if (a.after_kv[k].admitted != b.after_kv[k].admitted ||
            (a.after_kv[k].admitted &&
             (a.after_kv[k].tlsf != b.after_kv[k].tlsf || a.after_kv[k].offset != b.after_kv[k].offset))) {
            return false;
        }
    }
    for (size_t o = 0; o < a.carve_order.size(); ++o) {
        const auto & x = a.carve_order[o];
        const auto & y = b.carve_order[o];
        if (x.kind != y.kind || x.tlsf != y.tlsf || x.offset != y.offset || x.size != y.size || x.carve != y.carve) {
            return false;
        }
    }
    return true;
}

// Whether `g` is the plan with layers dropped and nothing added: every layer it keeps
// is on the device in the plan at the same (TLSF, offset), and so is every after-KV
// term it admits.  `heads_move` lets a head slot differ from the plan's.
static bool subset_of_plan(const kv_region_fit_result & g, const kv_region_fit_result & plan, bool heads_move) {
    if (g.layers.size() != plan.layers.size() || g.heads.size() != plan.heads.size() ||
        g.after_kv.size() != plan.after_kv.size()) {
        return false;
    }
    for (size_t i = 0; i < g.layers.size(); ++i) {
        size_t tg = 0;
        size_t og = 0;
        size_t tp = 0;
        size_t op = 0;
        if (layer_site(g, i, tg, og) && (!layer_site(plan, i, tp, op) || tg != tp || og != op)) {
            return false;
        }
    }
    for (size_t k = 0; k < g.after_kv.size(); ++k) {
        if (g.after_kv[k].admitted && (!plan.after_kv[k].admitted || g.after_kv[k].tlsf != plan.after_kv[k].tlsf ||
                                       g.after_kv[k].offset != plan.after_kv[k].offset)) {
            return false;
        }
    }
    for (size_t h = 0; h < g.heads.size() && !heads_move; ++h) {
        if (g.heads[h].tlsf != plan.heads[h].tlsf || g.heads[h].offset != plan.heads[h].offset) {
            return false;
        }
    }
    return true;
}

// The smallest k with gap + the top k ladder entries >= need.
static size_t min_prefix(const std::vector<size_t> & ladder, size_t gap, size_t need) {
    size_t acc = gap;
    for (size_t k = 0; k <= ladder.size(); ++k) {
        if (acc >= need) {
            return k;
        }
        if (k < ladder.size()) {
            acc += ladder[k];
        }
    }
    return SIZE_MAX;
}

// H2's A2 zone: a 64 MiB context block at the top, a gap of 84.1 MiB under it,
// seven yieldable optional tenants (2870 MiB) below the gap, weights below
// those.  After the full yield the zone has 2954.1 MiB for KV and head slots.
struct a2_zone {
    krt::device_model   dev;
    std::vector<size_t> ladder;    // highest first
    size_t              gap  = 84 * MiB + 100 * KiB;
    size_t              room = 0;  // gap + every tenant
};

static a2_zone make_a2_zone() {
    a2_zone      a;
    const size_t tenants[7] = { 370 * MiB, 500 * MiB, 400 * MiB, 600 * MiB, 300 * MiB, 200 * MiB, 500 * MiB };
    size_t       total      = 0;
    for (size_t t : tenants) {
        total += t;
    }
    const size_t size = 1024 * MiB + total + a.gap + 64 * MiB;
    a.dev.tlsfs.emplace_back(size);
    krt::zone_model & z = a.dev.tlsfs[0];
    z.context(64 * MiB);
    z.weight(1024 * MiB);
    for (int i = 6; i >= 0; --i) {
        z.optional_tenant(tenants[i]);
    }
    for (size_t t : tenants) {
        a.ladder.push_back(t);
    }
    a.room = a.gap + total;
    return a;
}

// H2 A2: device = 23 - ceil(max(0, H - 10.1 MiB) / 128 MiB), host = 32 - device,
// and a yield prefix equal to the minimal strict prefix covering
// 128 MiB * device + H - gap.
static int case_h2_a2() {
    const size_t slack   = 10 * MiB + 100 * KiB;  // 10.1 MiB
    const size_t hs[3]   = { 0, 10 * MiB, 11 * MiB };
    const size_t want[3] = { 23, 23, 22 };
    for (int c = 0; c < 3; ++c) {
        a2_zone a = make_a2_zone();
        CHECK_EQ(a.room, 23 * 128 * MiB + slack, "h2: A2's room is 23 slots and 10.1 MiB");
        kv_region_request r = layers_request(iota_layers(0, 32), 128 * MiB);
        if (hs[c] != 0) {
            r.head_slots.push_back(head_slot("ring", 0, hs[c]));
        }
        const kv_region_fit_result f = kv_region_fit(a.dev.snapshot(), r);
        CHECK(f.fits, "h2: A2 fits");
        CHECK_EQ(device_layers(f), want[c], "h2: A2 device layers");
        CHECK_EQ(f.layers.size() - device_layers(f), 32 - want[c], "h2: A2 host layers");
        for (size_t l = 0; l < f.layers.size(); ++l) {
            CHECK(f.layers[l].device == (l < want[c]), "h2: the highest-indexed layers are the ones demoted");
        }
        const size_t need = 128 * MiB * want[c] + hs[c];
        CHECK_EQ(f.yield_prefix[0], min_prefix(a.ladder, a.gap, need),
                 "h2: the yield prefix is the minimal strict prefix");
        CHECK(a.dev.replay(f), "h2: A2's carve lands at the fit's offsets");
        for (size_t l = want[c]; l < 32; ++l) {
            // With the head slot removed one more layer would have stayed (H = 11 MiB),
            // and none would at H = 0 and 10 MiB: layer 22 is the head slot's, the rest are capacity.
            const uint8_t cause = (c == 2 && l == 22) ? ggml_sycl::KV_DEMOTE_HEAD_SLOT : ggml_sycl::KV_DEMOTE_CAPACITY;
            CHECK_EQ(f.layers[l].cause, cause, "h2: the demotion cause");
        }
    }
    return 0;
}

// The RED: the same zone with its top optional copy leased.  The ladder ends at a
// block that cannot be released, so nothing yields and every layer demotes.
static int case_h2_a2_red() {
    krt::device_model dev;
    dev.tlsfs.emplace_back(1024 * MiB + 2870 * MiB + 84 * MiB + 64 * MiB);
    krt::zone_model & z = dev.tlsfs[0];
    z.context(64 * MiB);
    z.weight(1024 * MiB);
    const size_t tenants[7] = { 370 * MiB, 500 * MiB, 400 * MiB, 600 * MiB, 300 * MiB, 200 * MiB, 500 * MiB };
    for (int i = 6; i >= 0; --i) {
        z.optional_tenant(tenants[i], /*leased=*/i == 0);
    }
    const kv_region_fit_result f = kv_region_fit(dev.snapshot(), layers_request(iota_layers(0, 32), 128 * MiB));
    CHECK(f.fits, "h2 red: the fit itself succeeds");
    CHECK_EQ(device_layers(f), 0, "h2 red: expected 0 device layers behind a leased top copy (23 when it yields)");
    CHECK_EQ(f.yield_prefix[0], 0, "h2 red: nothing yields");
    return 0;
}

// P4: seeded random zones and requests.  For every request the fit's plan must
// carve at the fit's offsets on the real allocator, and the demotion must be
// minimal: asking again with one more layer cannot place everything.
struct lcg {
    uint64_t s;

    explicit lcg(uint64_t x) : s(x * 2862933555777941757ull + 3037000493ull) {}

    uint32_t next(uint32_t n) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) ((s >> 33) % n);
    }
};

// Oracles NOT in this property, deferred (the L3 reviews' m-2): the minimality check
// below asks the fit again, so it is self-referential, and jehw's byte-total oracle
// over a kv_zone_snapshot is absent until the production census exists (L4).  KV
// refusal has no independent oracle of its own either; the first-head refusal below
// and i6's single-gap arithmetic are the independent ones.
static int case_h2_property() {
    size_t placed     = 0;
    size_t refused    = 0;
    size_t yielded    = 0;
    size_t demoted    = 0;
    size_t refits     = 0;
    size_t shortfalls = 0;
    for (uint64_t seed = 1; seed <= 600; ++seed) {
        lcg               rng(seed);
        krt::device_model dev;
        const uint32_t    n_tlsf = 1 + rng.next(3);
        for (uint32_t t = 0; t < n_tlsf; ++t) {
            struct item {
                bool   optional;
                bool   leased;
                size_t size;
            };

            std::vector<size_t> ctx;
            for (uint32_t i = rng.next(3); i > 0; --i) {
                ctx.push_back((4 + rng.next(60)) * MiB);
            }
            std::vector<item> items;
            for (uint32_t i = 1 + rng.next(4); i > 0; --i) {
                items.push_back({ false, false, (20 + rng.next(180)) * MiB });
            }
            for (uint32_t i = rng.next(5); i > 0; --i) {
                items.push_back({ true, rng.next(4) == 0, (20 + rng.next(280)) * MiB });
            }
            for (size_t i = items.size(); i > 1; --i) {
                std::swap(items[i - 1], items[rng.next((uint32_t) i)]);
            }
            const size_t gap   = rng.next(400) * MiB + 256 * rng.next(64);
            size_t       total = gap;
            for (size_t c : ctx) {
                total += c;
            }
            for (const item & it : items) {
                total += it.size;
            }
            dev.tlsfs.emplace_back(total + 4 * MiB);
            krt::zone_model & z  = dev.tlsfs.back();
            z.takes_kv           = t == 0 || rng.next(2);
            z.takes_weight_named = t + 1 == n_tlsf || rng.next(2);
            for (size_t c : ctx) {
                const size_t off = z.context(c);
                if (off != SIZE_MAX && rng.next(3) == 0) {
                    z.retain(off, c);  // a context-side block handed back as a retained run
                }
            }
            std::vector<std::pair<size_t, bool>> carved;  // offset, freeable
            for (const item & it : items) {
                const size_t off = it.optional ? z.optional_tenant(it.size, it.leased) : z.weight(it.size);
                carved.push_back({ off, !it.leased });
            }
            for (auto & c : carved) {
                if (c.second && rng.next(10) < 3) {
                    z.free(c.first);
                }
            }
            // Another transaction's pending ranges, anywhere in the TLSF: the fit must
            // plan around them and the replay must find nothing placed on them.
            for (uint32_t i = rng.next(3); i > 0; --i) {
                const size_t lo = 256 * (size_t) rng.next((uint32_t) (z.size() / 256 - 1));
                z.pend(lo, std::min((1 + (size_t) rng.next(48)) * MiB, z.size() - lo));
            }
        }
        kv_region_request r;
        const uint32_t    n_layers = 2 + rng.next(13);
        for (uint32_t l = 0; l < n_layers; ++l) {
            kv_layer_slot_request s;
            s.layer         = l;
            s.group         = (l % 2 == 0) ? ggml_sycl::KV_SLOT_FULL : ggml_sycl::KV_SLOT_SWA;
            s.kv_bytes      = (s.group == ggml_sycl::KV_SLOT_FULL ? 8 + rng.next(120) : 1 + rng.next(8)) * MiB;
            s.sidecar_bytes = rng.next(10) < 3 ? MiB : 0;
            r.layers.push_back(s);
        }
        for (uint32_t h = rng.next(4); h > 0; --h) {
            r.head_slots.push_back(
                head_slot("head", (uint32_t) r.head_slots.size(), (1 + rng.next(40)) * MiB, rng.next(3) == 0));
        }
        const ggml_sycl::shared_zone_geometry geo = dev.snapshot();
        const kv_region_fit_result            f   = kv_region_fit(geo, r);
        // The refusal oracle, from the census and the pending ranges alone: the first
        // head slot (nothing placed before it) is refused exactly when no chunk the
        // commit can carve, on a TLSF that may take it, holds it.
        if (!r.head_slots.empty()) {
            const size_t need  = kv_layer_alloc_bytes(r.head_slots[0].size);
            bool         chunk = false;
            for (const krt::zone_model & z : dev.tlsfs) {
                if (r.head_slots[0].names_weight ? z.takes_weight_named : z.takes_kv) {
                    for (size_t c : z.carvable_chunks()) {
                        chunk = chunk || c >= need;
                    }
                }
            }
            const bool refused0 = std::find(f.refused_heads.begin(), f.refused_heads.end(), 0) != f.refused_heads.end();
            CHECK(refused0 != chunk, "property: the first head slot is refused iff no carvable chunk holds it");
        }
        if (!f.fits) {
            CHECK(!f.refused_heads.empty(), "property: a refusal names its head slots");
            ++refused;
            continue;
        }
        ++placed;
        krt::device_model before_yield = dev;
        if (!dev.replay(f)) {
            std::fprintf(stderr, "property: seed %llu\n", (unsigned long long) seed);
            CHECK(false, "property: the carve lands at the fit's offsets");
        }
        // Slots lie inside their extents and no two placements overlap.
        std::vector<std::pair<size_t, size_t>> ranges;  // tlsf-tagged absolute [lo, hi)
        for (const auto & e : f.extents) {
            ranges.push_back({ e.tlsf * (1ull << 40) + e.offset, e.tlsf * (1ull << 40) + e.offset + e.size });
        }
        for (const auto & h : f.heads) {
            if (!h.reused) {
                ranges.push_back({ h.tlsf * (1ull << 40) + h.offset, h.tlsf * (1ull << 40) + h.offset + h.size });
            }
        }
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i) {
            CHECK(ranges[i - 1].second <= ranges[i].first, "property: placements are disjoint");
        }
        for (const auto & l : f.layers) {
            if (l.device) {
                CHECK(l.slot_offset + l.size <= f.extents[l.extent].size,
                      "property: a slot is never split across extents");
            }
        }
        // The demotion order: per group a suffix by layer, and SWA only after every full layer.
        bool any_full_device = false;
        bool swa_host        = false;
        for (const auto & l : f.layers) {
            const bool full = (l.layer % 2) == 0;
            if (full && l.device) {
                any_full_device = true;
            }
            if (!full && !l.device) {
                swa_host = true;
            }
        }
        CHECK(!(any_full_device && swa_host), "property: an SWA layer demotes only after every full layer");
        for (int parity = 0; parity < 2; ++parity) {
            bool seen_host = false;
            for (const auto & l : f.layers) {
                if ((int) (l.layer % 2) != parity) {
                    continue;
                }
                CHECK(!(seen_host && l.device), "property: a group's host layers are its highest indices");
                seen_host = seen_host || !l.device;
            }
        }
        // Minimality: restore the last layer the loop demoted and the fit cannot
        // place everything.  Demotion order is full attention highest first, then SWA.
        int64_t last = -1;
        for (int group = 0; group < 2; ++group) {
            for (size_t i = f.layers.size(); i-- > 0;) {
                if (((f.layers[i].layer % 2) == (group == 0 ? 0u : 1u)) && !f.layers[i].device) {
                    last = (int64_t) f.layers[i].layer;
                }
            }
        }
        if (last >= 0) {
            ++demoted;
            kv_region_request r2 = r;
            r2.layers.clear();
            for (const auto & l : r.layers) {
                bool keep = (int64_t) l.layer == last;
                for (const auto & p : f.layers) {
                    keep = keep || (p.layer == l.layer && p.device);
                }
                if (keep) {
                    r2.layers.push_back(l);
                }
            }
            const kv_region_fit_result f2 = kv_region_fit(geo, r2);
            CHECK(f2.fits && device_layers(f2) < r2.layers.size(),
                  "property: with the last demoted layer restored the fit cannot place everything");
        }
        yielded += f.yield_prefix[0] + f.buried_released.size();

        // The commit re-fit, after the plan's own yield: it verifies the plan inside the
        // ranges the plan carved.
        {
            for (size_t t = 0; t < before_yield.tlsfs.size(); ++t) {
                std::vector<size_t> buried;
                for (const auto & b : f.buried_released) {
                    if (b.tlsf == t) {
                        buried.push_back(b.offset);
                    }
                }
                before_yield.tlsfs[t].yield(f.yield_prefix[t], buried);
            }
            // The plan's ranges: every placement records one, including a retained run it
            // claimed whole and an after-KV charge, which carve nothing.  `skip` leaves
            // one out, so that placement is no longer free: the shortfall arms.
            auto owned = [&](size_t skip) {
                krt::device_model d = before_yield;
                for (size_t k = 0; k < f.carve_order.size(); ++k) {
                    if (k != skip) {
                        d.tlsfs[f.carve_order[k].tlsf].own(f.carve_order[k].offset, f.carve_order[k].size);
                    }
                }
                return d;
            };
            kv_region_request re = r;
            re.commit_plan       = &f;

            // Nothing changed between the plan and the re-fit but the plan's own carve, so
            // the re-fit is the plan: the same layers, heads, terms and offsets.
            {
                krt::device_model          d = owned(SIZE_MAX);
                const kv_region_fit_result g = kv_region_fit(d.snapshot(), re);
                if (!d.replay(g)) {
                    std::fprintf(stderr, "property: re-fit seed %llu\n", (unsigned long long) seed);
                    CHECK(false, "property: the commit re-fit carves at its offsets, clear of pending ranges");
                }
                CHECK(g.fits && g.refused_heads.empty(), "property: the re-fit refuses no head the plan placed");
                if (!same_assignment(g, f)) {
                    std::fprintf(stderr, "property: re-fit seed %llu\n", (unsigned long long) seed);
                    CHECK(false, "property: with no shortfall the re-fit is the plan, offset for offset");
                }
            }

            // A shortfall: one planned placement is no longer inside the ranges.  A layer
            // extent or an after-KV charge costs layers or terms, never a head; the result
            // is a subset of the plan at the plan's offsets, nothing added, and it carves.
            // A head that lost its range is the one thing re-placed, and only if the room
            // the survivors leave holds it; otherwise it is refused with every layer gone.
            size_t cut = SIZE_MAX;
            for (size_t k = 0; k < f.carve_order.size(); ++k) {
                if (rng.next(3) == 0) {
                    cut = k;
                }
            }
            if (cut != SIZE_MAX) {
                krt::device_model          d        = owned(cut);
                const kv_region_fit_result g        = kv_region_fit(d.snapshot(), re);
                const bool                 head_cut = f.carve_order[cut].kind == ggml_sycl::KV_CARVE_HEAD;
                if (!subset_of_plan(g, f, head_cut)) {
                    std::fprintf(stderr, "property: shortfall seed %llu\n", (unsigned long long) seed);
                    CHECK(false, "property: a shortfall re-fit keeps a subset of the plan at the plan's offsets");
                }
                CHECK(device_layers(g) <= device_layers(f), "property: a shortfall re-fit adds no layer");
                if (g.fits) {
                    CHECK(g.refused_heads.empty(), "property: a fitting shortfall places every head");
                    if (!d.replay(g)) {
                        std::fprintf(stderr, "property: shortfall seed %llu\n", (unsigned long long) seed);
                        CHECK(false, "property: the shortfall re-fit carves at its offsets");
                    }
                } else {
                    CHECK(head_cut && !g.refused_heads.empty() && device_layers(g) == 0,
                          "property: a refused head means no layer is left to demote");
                }
                ++shortfalls;
            }
            ++refits;
        }
    }
    CHECK(placed > 100 && refused > 0 && yielded > 50 && demoted > 50 && refits > 20 && shortfalls > 20,
          "property: the generator exercises every outcome");
    return 0;
}

// A zone of one gap: a context block at the top, weights at the bottom, `gap`
// between them.
static krt::device_model gap_zone(size_t gap) {
    krt::device_model dev;
    dev.tlsfs.emplace_back(MiB + 16 * MiB + gap);
    dev.tlsfs[0].context(MiB);
    dev.tlsfs[0].weight(16 * MiB);
    return dev;
}

// Commit under churn (r2 N-I7; r4 I8).  The plan's yield is done and its ranges
// are recorded; the re-fit may place only inside them.
static int case_h2_churn() {
    kv_region_request r = layers_request(iota_layers(0, 32), 128 * MiB);
    r.head_slots.push_back(head_slot("ring", 0, 10 * MiB));
    // Churn outside the ranges: a weight at the bottom and another transaction's range.
    {
        a2_zone                    a    = make_a2_zone();
        const kv_region_fit_result plan = kv_region_fit(a.dev.snapshot(), r);
        CHECK(plan.fits && device_layers(plan) == 23, "churn: the plan");
        krt::zone_model & z = a.dev.tlsfs[0];
        z.yield(plan.yield_prefix[0]);
        size_t lowest = SIZE_MAX;
        for (const auto & op : plan.carve_order) {
            if (op.carve) {
                z.own(op.offset, op.size);
                lowest = std::min(lowest, op.offset);
            }
        }
        // The minimal prefix leaves 100 KiB of slack under the ranges: a weight and
        // another transaction's pending range live there.
        const size_t slack_lo = z.anchor() - z.allocator().gap_below(z.anchor());
        CHECK_EQ(lowest - slack_lo, 100 * KiB, "churn: 100 KiB of slack under the planned ranges");
        CHECK(z.weight(64 * KiB) == slack_lo, "churn: the weight lands in the slack");
        z.pend(slack_lo + 64 * KiB, 32 * KiB);
        kv_region_request re         = r;
        re.commit_plan               = &plan;
        const kv_region_fit_result f = kv_region_fit(a.dev.snapshot(), re);
        CHECK(f.fits && device_layers(f) == 23, "churn: outside the ranges nothing changes");
        CHECK_EQ(f.yield_prefix[0], 0, "churn: a re-fit yields nothing");
        for (const auto & op : plan.carve_order) {
            bool found = false;
            for (const auto & o2 : f.carve_order) {
                found = found || (o2.offset == op.offset && o2.size == op.size && o2.kind == op.kind);
            }
            CHECK(found, "churn: the commit carves exactly the planned offsets");
        }
        CHECK(a.dev.replay(f), "churn: the carve succeeds beside another transaction's range");
    }
    // A weight that landed in the planned room: the intersection shrinks, the
    // re-fit demotes inside the ranges and ends.
    {
        a2_zone                    a    = make_a2_zone();
        const kv_region_fit_result plan = kv_region_fit(a.dev.snapshot(), r);
        krt::zone_model &          z    = a.dev.tlsfs[0];
        z.yield(plan.yield_prefix[0]);
        size_t lowest = SIZE_MAX;
        for (const auto & op : plan.carve_order) {
            if (op.carve) {
                z.own(op.offset, op.size);
                lowest = std::min(lowest, op.offset);
            }
        }
        // A weight that took everything below the lowest range and 130 MiB of it.
        const size_t gap_lo = z.anchor() - z.allocator().gap_below(z.anchor());
        CHECK(z.weight(lowest - gap_lo + 130 * MiB) != SIZE_MAX, "churn: the weight lands in the planned room");
        kv_region_request re         = r;
        re.commit_plan               = &plan;
        const kv_region_fit_result f = kv_region_fit(a.dev.snapshot(), re);
        CHECK(f.fits, "churn: the re-fit fits");
        CHECK_EQ(device_layers(f), 21, "churn: 130 MiB lost from the bottom of the planned room costs two slots");
        CHECK(a.dev.replay(f), "churn: and what is left carves at the fit's offsets");
    }
    return 0;
}

// The ring rows are a head slot (r3 I5): KV plus the rows does not fit, KV minus
// one layer plus the rows does, so the fit demotes one layer and places the rows;
// and rows that do not fit with every KV layer on the host refuse, naming them.
static int case_h2_ring_head_slot() {
    krt::device_model dev = gap_zone(900 * MiB);
    kv_region_request r   = layers_request(iota_layers(0, 8), 100 * MiB);
    r.head_slots.push_back(head_slot("ring", 0, 150 * MiB));
    kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits, "ring: fits after one demotion");
    CHECK_EQ(device_layers(f), 7, "ring: one layer demoted for the rows");
    CHECK(!f.layers[7].device, "ring: the highest layer is the one");
    CHECK_EQ(f.layers[7].cause, ggml_sycl::KV_DEMOTE_HEAD_SLOT, "ring: the rows are the cause");
    CHECK(f.heads[0].size == 150 * MiB, "ring: the rows are placed");
    CHECK(dev.replay(f), "ring: the carve lands at the fit's offsets");

    krt::device_model small = gap_zone(100 * MiB);
    f                       = kv_region_fit(small.snapshot(), r);
    CHECK(!f.fits, "ring: rows that do not fit with every KV layer on the host refuse");
    CHECK(f.refused_heads == std::vector<size_t>({ 0 }), "ring: the refusal names the rows");
    CHECK_EQ(f.tlsf_free[0], 100 * MiB, "ring: and the TLSF's free space");
    return 0;
}

// Head slots are mandatory and only tiers 1-3 serve them; the byte budget is not
// an input at all.
static int case_h2_head_slot_rules() {
    // A head slot that would fit only by yielding an optional copy is refused,
    // while KV of the same size yields.
    krt::device_model dev;
    dev.tlsfs.emplace_back(MiB + 16 * MiB + 100 * MiB + 10 * MiB);
    krt::zone_model & z = dev.tlsfs[0];
    z.context(MiB);
    z.weight(16 * MiB);
    z.optional_tenant(100 * MiB);
    kv_region_request r;
    r.head_slots.push_back(head_slot("moe_control", 0, 50 * MiB));
    kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
    CHECK(!f.fits && f.refused_heads == std::vector<size_t>({ 0 }), "head: no yield is made for a head slot");
    r = layers_request({ 0 }, 50 * MiB);
    f = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits && device_layers(f) == 1 && f.yield_prefix[0] == 1, "head: KV of the same size yields the copy");
    CHECK(dev.replay(f), "head: and carves where the fit said");

    // A head slot that fits the geometry is placed whatever any budget says: KV
    // demotes only by what the geometry needs.
    krt::device_model two = gap_zone(250 * MiB);
    r                     = layers_request(iota_layers(0, 4), 50 * MiB);
    r.head_slots.push_back(head_slot("ring", 0, 100 * MiB));
    f = kv_region_fit(two.snapshot(), r);
    CHECK(f.fits && device_layers(f) == 3, "head: the geometry alone decides");
    return 0;
}

// The ring-held yield (§2.7): the rows the context already holds are reused in
// place and counted once.  The jehw-merge order held the rows while the yield
// modelled the KV zone and then admitted them again: it places fewer layers.
static int case_h2_ring_held_yield() {
    auto zone = [](uint64_t owner) {
        krt::device_model dev;
        dev.tlsfs.emplace_back(500 * MiB + 16 * MiB + 600 * MiB + 800 * MiB);
        krt::zone_model & z    = dev.tlsfs[0];
        const size_t      rows = z.context(500 * MiB);
        z.weight(16 * MiB);
        z.optional_tenant(400 * MiB);
        z.optional_tenant(400 * MiB);
        z.reserve(ggml_sycl::demand_scope::CONTEXT, owner, "ring", 0, rows, 500 * MiB);
        return dev;
    };
    kv_region_request r = layers_request(iota_layers(0, 8), 200 * MiB);
    r.head_slots.push_back(head_slot("ring", 0, 500 * MiB, false, /*owner=*/1));
    krt::device_model          held = zone(1);
    const kv_region_fit_result f    = kv_region_fit(held.snapshot(), r);
    CHECK(f.fits && f.heads[0].reused && f.heads[0].reservation == 0, "ring held: the rows are reused in place");
    CHECK_EQ(device_layers(f), 7, "ring held: 1400 MiB of room holds seven 200 MiB layers with the rows counted once");
    for (const auto & op : f.carve_order) {
        CHECK(op.kind != ggml_sycl::KV_CARVE_HEAD, "ring held: nothing is carved for the rows");
    }
    CHECK(held.replay(f), "ring held: the carve lands at the fit's offsets");
    // Another owner's rows are not ours: the same zone with the rows re-admitted.
    krt::device_model          other = zone(2);
    const kv_region_fit_result g     = kv_region_fit(other.snapshot(), r);
    CHECK(g.fits && !g.heads[0].reused, "ring held: another context's rows are not reused");
    CHECK_EQ(device_layers(g), 4, "ring held: re-admitting the rows (900 MiB left) places fewer layers");
    return 0;
}

// The rows are per context, in REGION (rulings §M32 I-1, I-2).
static int case_h2_rows_per_context() {
    krt::device_model dev = gap_zone(2000 * MiB);
    kv_region_request a   = layers_request(iota_layers(0, 4), 100 * MiB);
    a.head_slots.push_back(head_slot("ring", 0, 100 * MiB, false, 1));  // -ub 512
    kv_region_request b = layers_request(iota_layers(0, 4), 100 * MiB);
    b.head_slots.push_back(head_slot("ring", 0, 200 * MiB, false, 2));  // -ub 1024
    const kv_region_fit_result fa = kv_region_fit(dev.snapshot(), a);
    CHECK(fa.fits && dev.replay(fa), "rows: the first context places its rows");
    dev.tlsfs[0].reserve(ggml_sycl::demand_scope::CONTEXT, 1, "ring", 0, fa.heads[0].offset, fa.heads[0].size);
    const kv_region_fit_result fb = kv_region_fit(dev.snapshot(), b);
    CHECK(fb.fits && !fb.heads[0].reused, "rows: the second context's rows are its own");
    CHECK(dev.replay(fb), "rows: and carve at the fit's offsets");
    CHECK(fb.heads[0].offset + fb.heads[0].size <= fa.heads[0].offset ||
              fa.heads[0].offset + fa.heads[0].size <= fb.heads[0].offset,
          "rows: the two contexts' rows are disjoint");
    CHECK_EQ(fa.heads[0].size, 100 * MiB, "rows: at its own n_ubatch");
    CHECK_EQ(fb.heads[0].size, 200 * MiB, "rows: at its own n_ubatch");
    // Closing the -ub 1024 context releases its rows and leaves the other's.
    dev.tlsfs[0].free(fb.heads[0].offset);
    CHECK(dev.tlsfs[0].allocator().tag_at(fa.heads[0].offset) == ggml_sycl::SHARED_ZONE_TAG_CONTEXT,
          "rows: closing one context leaves the other's rows allocated");
    CHECK(dev.tlsfs[0].invariants(), "rows: the allocator stays consistent");
    // The context's rows grow: the smaller slot is superseded and the publish releases it.
    kv_region_request grown       = a;
    grown.head_slots[0].size      = 300 * MiB;
    const kv_region_fit_result fg = kv_region_fit(dev.snapshot(), grown);
    CHECK(fg.fits && !fg.heads[0].reused, "rows: a larger claim is carved new");
    CHECK(fg.superseded.size() == 1 && fg.superseded[0].reservation == 0, "rows: the smaller slot is superseded");
    return 0;
}

// Demotion order and free_after_full_kv (§2.4.1; rulings §M32 I-2, §M60).  A
// GPT-OSS-shaped fixture with the fixture's own room and heads: 12 full layers of
// 128 MiB and 12 SWA layers of 2.5 MiB, both ring rows (540 MiB), a compute head
// slot and the small ones, room set so free_after_full_kv is -700.0 MiB.
static int case_h2_demotion_order() {
    const size_t          full_bytes = 128 * MiB;
    const size_t          swa_bytes  = 5 * MiB / 2;
    std::vector<uint32_t> full, swa;
    for (uint32_t l = 0; l < 24; ++l) {
        (l % 2 == 0 ? full : swa).push_back(l);
    }
    kv_region_request r = layers_request(full, full_bytes, swa, swa_bytes);
    r.head_slots.push_back(head_slot("ring_act", 0, 180 * MiB));
    r.head_slots.push_back(head_slot("ring_out", 0, 360 * MiB));
    r.head_slots.push_back(head_slot("compute", 0, 400 * MiB));
    r.head_slots.push_back(head_slot("moe_control", 0, 33024));
    r.head_slots.push_back(head_slot("onednn_pp_a", 0, 8388608));
    r.head_slots.push_back(head_slot("jzvq", 0, 223560));
    size_t heads = 0;
    for (const auto & h : r.head_slots) {
        heads += kv_layer_alloc_bytes(h.size);
    }
    CHECK_EQ(12 * full_bytes + 12 * swa_bytes, 1566 * MiB, "demotion: 1536 MiB of full KV and 30 MiB of SWA");

    krt::device_model    dev = gap_zone(heads + 866 * MiB);
    kv_region_fit_result f   = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits, "demotion: fits");
    CHECK_EQ(f.free_after_full_kv[0], -700ll * (long long) MiB, "demotion: free_after_full_kv reads -700.0 MiB");
    size_t host_full = 0;
    for (const auto & l : f.layers) {
        if (l.layer % 2 == 1) {
            CHECK(l.device, "demotion: no SWA layer is demoted");
        } else if (!l.device) {
            ++host_full;
            CHECK(l.layer >= 12, "demotion: the highest-indexed full layers go");
            CHECK_EQ(l.cause, ggml_sycl::KV_DEMOTE_HEAD_SLOT, "demotion: every cause is the head slots");
        }
    }
    CHECK_EQ(host_full, 6, "demotion: 5 x 128 = 640 is short by 60, 6 x 128 = 768 covers it");
    CHECK(f.sub_slot_holes.empty(), "demotion: no sub-slot hole, no WARN");
    CHECK(dev.replay(f), "demotion: the carve lands at the fit's offsets");

    // The same deficit with 166 MiB of the room in sub-slot weight holes demotes 7.
    krt::device_model holes;
    holes.tlsfs.emplace_back(MiB + (6 * 10 + 4 * 33 + 34) * MiB + heads + 700 * MiB);
    krt::zone_model & z = holes.tlsfs[0];
    z.context(MiB);
    std::vector<size_t> hole_offsets;
    z.weight(10 * MiB);
    for (int i = 0; i < 5; ++i) {
        hole_offsets.push_back(z.weight((i == 4 ? 34 : 33) * MiB));
        z.weight(10 * MiB);
    }
    for (size_t o : hole_offsets) {
        z.free(o);
    }
    f = kv_region_fit(holes.snapshot(), r);
    CHECK(f.fits, "demotion holes: fits");
    CHECK_EQ(f.free_after_full_kv[0], -700ll * (long long) MiB, "demotion holes: the room is the same -700.0 MiB");
    size_t demoted = 0;
    for (const auto & l : f.layers) {
        demoted += l.device ? 0 : 1;
    }
    CHECK_EQ(demoted, 7, "demotion holes: the holes take no 128 MiB slot, so 7 demote");
    CHECK_EQ(f.sub_slot_holes.size(), 5, "demotion holes: the sub-slot WARN names the five holes");
    CHECK(holes.replay(f), "demotion holes: the carve lands at the fit's offsets");
    return 0;
}

// Recurrent state (r4 I9): the RS slot is placed first, attention KV demotes
// around it, and an RS slot that cannot fit with every KV layer on the host
// refuses the transaction, naming it.
static int case_h2_recurrent_state() {
    kv_region_request r = layers_request(iota_layers(0, 8), 100 * MiB);
    r.head_slots.push_back(head_slot("rs", 0, 300 * MiB));
    krt::device_model          dev = gap_zone(1000 * MiB);
    const kv_region_fit_result f   = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits && device_layers(f) == 7, "rs: KV demotes around the recurrent slot");
    CHECK_EQ(f.layers[7].cause, ggml_sycl::KV_DEMOTE_HEAD_SLOT, "rs: the slot is the cause");
    CHECK(dev.replay(f), "rs: the carve lands at the fit's offsets");
    krt::device_model          tiny = gap_zone(200 * MiB);
    const kv_region_fit_result g    = kv_region_fit(tiny.snapshot(), r);
    CHECK(!g.fits && g.refused_heads == std::vector<size_t>({ 0 }), "rs: a slot that cannot fit refuses, naming it");
    return 0;
}

static std::vector<uint32_t> host_layers(const kv_region_fit_result & f) {
    std::vector<uint32_t> v;
    for (const auto & l : f.layers) {
        if (!l.device) {
            v.push_back(l.layer);
        }
    }
    return v;
}

// H3: the slot table, the demotion order, and packing that never splits a slot.
static int case_h3_slot_table_and_order() {
    // Interleaved full and SWA layers, SWA listed first: the table is full first, then SWA.
    kv_region_request r = layers_request({ 0, 2, 4 }, 100 * MiB, { 1, 3, 5 }, 10 * MiB);
    std::reverse(r.layers.begin(), r.layers.end());
    krt::device_model     dev = gap_zone(1000 * MiB);
    kv_region_fit_result  f   = kv_region_fit(dev.snapshot(), r);
    std::vector<uint32_t> order;
    for (const auto & l : f.layers) {
        order.push_back(l.layer);
    }
    CHECK(order == std::vector<uint32_t>({ 0, 2, 4, 1, 3, 5 }),
          "h3: the slot table groups full attention first, then SWA");
    CHECK(dev.replay(f), "h3: the carve lands at the fit's offsets");
    // 135 MiB: full layers 4 then 2 demote (latest first), no SWA layer.
    krt::device_model a = gap_zone(135 * MiB);
    f                   = kv_region_fit(a.snapshot(), r);
    CHECK(host_layers(f) == std::vector<uint32_t>({ 2, 4 }), "h3: latest full layers first");
    CHECK(a.replay(f), "h3: and the carve matches");
    // 90 MiB: every full layer, SWA stays.
    krt::device_model b = gap_zone(90 * MiB);
    f                   = kv_region_fit(b.snapshot(), r);
    CHECK(host_layers(f) == std::vector<uint32_t>({ 0, 2, 4 }), "h3: every full layer before any SWA");
    // 25 MiB: the SWA layers demote, latest first, after every full layer.
    krt::device_model c = gap_zone(25 * MiB);
    f                   = kv_region_fit(c.snapshot(), r);
    CHECK(host_layers(f) == std::vector<uint32_t>({ 0, 2, 4, 5 }), "h3: then the latest SWA layer");
    CHECK(c.replay(f), "h3: and the carve matches");
    return 0;
}

// Multi-extent packing: retained run first, the gap second, a weight hole last;
// a slot is never split, and each tier is a separate extent.
static int case_h3_multi_extent() {
    krt::device_model dev;
    dev.tlsfs.emplace_back(300 * MiB + 16 * MiB + 150 * MiB + 16 * MiB + 250 * MiB);
    krt::zone_model & z        = dev.tlsfs[0];
    const size_t      retained = z.context(300 * MiB);
    z.weight(16 * MiB);
    const size_t hole = z.weight(150 * MiB);
    z.weight(16 * MiB);
    z.free(hole);
    z.retain(retained, 300 * MiB);
    const kv_region_request    r = layers_request(iota_layers(0, 6), 100 * MiB);
    const kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits && device_layers(f) == 6, "multi: all six slots are placed");
    CHECK_EQ(f.extents.size(), 3, "multi: three extents");
    size_t kinds[4] = { 0, 0, 0, 0 };
    for (const auto & e : f.extents) {
        ++kinds[e.kind];
    }
    CHECK(kinds[ggml_sycl::KV_EXTENT_RETAINED] == 1 && kinds[ggml_sycl::KV_EXTENT_FRONTIER] == 1 &&
              kinds[ggml_sycl::KV_EXTENT_HOLE] == 1,
          "multi: a retained run, the frontier and a hole");
    for (size_t l = 0; l < 6; ++l) {
        const auto & lp = f.layers[l];
        const auto & e  = f.extents[lp.extent];
        CHECK(lp.slot_offset + lp.size <= e.size, "multi: a slot is never split across extents");
        const uint8_t want =
            l < 3 ? ggml_sycl::KV_EXTENT_RETAINED : (l < 5 ? ggml_sycl::KV_EXTENT_FRONTIER : ggml_sycl::KV_EXTENT_HOLE);
        CHECK_EQ(e.kind, want, "multi: retained, then the gap, then a hole");
    }
    CHECK(dev.replay(f), "multi: the carve lands at the fit's offsets");
    return 0;
}

// The cost-ordered pack: nothing yields while the gap holds the slots; when one
// must, the cheaper of the frontier prefix and a buried run goes, the frontier
// first at a tie.
static int case_h3_cost_order() {
    // [buried B][weight][T1][gap 200 MiB]
    auto zone = [](size_t b, size_t t1) {
        krt::device_model dev;
        dev.tlsfs.emplace_back(MiB + b + 16 * MiB + t1 + 200 * MiB);
        krt::zone_model & z = dev.tlsfs[0];
        z.context(MiB);
        z.optional_tenant(b);
        z.weight(16 * MiB);
        z.optional_tenant(t1);
        return dev;
    };
    krt::device_model    dev = zone(120 * MiB, 100 * MiB);
    kv_region_fit_result f   = kv_region_fit(dev.snapshot(), layers_request(iota_layers(0, 2), 100 * MiB));
    CHECK(f.fits && device_layers(f) == 2 && f.yield_prefix[0] == 0 && f.buried_released.empty(),
          "cost: the gap alone holds two");
    // Three slots: the third yields.  T1 (100) is cheaper than B (120).
    f = kv_region_fit(dev.snapshot(), layers_request(iota_layers(0, 3), 100 * MiB));
    CHECK(f.fits && device_layers(f) == 3 && f.yield_prefix[0] == 1 && f.buried_released.empty(),
          "cost: the frontier prefix is cheaper");
    CHECK(dev.replay(f), "cost: and carves where the fit said");
    // B and T1 equal: the frontier first.
    krt::device_model tie = zone(100 * MiB, 100 * MiB);
    f                     = kv_region_fit(tie.snapshot(), layers_request(iota_layers(0, 3), 100 * MiB));
    CHECK(f.yield_prefix[0] == 1 && f.buried_released.empty(), "cost: the frontier before a buried run at a tie");
    // T1 dearer than B: the buried run goes.
    krt::device_model buried = zone(100 * MiB, 150 * MiB);
    f                        = kv_region_fit(buried.snapshot(), layers_request(iota_layers(0, 3), 100 * MiB));
    CHECK(f.fits && device_layers(f) == 3 && f.yield_prefix[0] == 0 && f.buried_released.size() == 1,
          "cost: the buried run is cheaper");
    CHECK(buried.replay(f), "cost: the buried hole carves where the fit said");
    bool hole = false;
    for (const auto & e : f.extents) {
        hole = hole || e.kind == ggml_sycl::KV_EXTENT_HOLE;
    }
    CHECK(hole, "cost: the buried slot sits in a hole extent");
    return 0;
}

// The strict prefix and the two-way classification (r4 addendum D).
static int case_h3_strict_prefix() {
    // ladder: T1 yieldable, T2 leased, T3 yieldable; gap 50 MiB.
    krt::device_model dev;
    dev.tlsfs.emplace_back(MiB + 16 * MiB + 300 * MiB + 50 * MiB);
    krt::zone_model & z = dev.tlsfs[0];
    z.context(MiB);
    z.weight(16 * MiB);
    z.optional_tenant(100 * MiB);                   // T3
    z.optional_tenant(100 * MiB, /*leased=*/true);  // T2
    z.optional_tenant(100 * MiB);                   // T1
    const kv_region_fit_result f = kv_region_fit(dev.snapshot(), layers_request(iota_layers(0, 3), 100 * MiB));
    CHECK(f.fits && device_layers(f) == 1, "strict: the ladder ends at the leased copy; T3 is not skipped to");
    CHECK_EQ(f.yield_prefix[0], 1, "strict: only T1 is released");
    CHECK(dev.replay(f), "strict: and carves where the fit said");
    return 0;
}

// Pending ranges are allocated; the model's first context counts its FIRST_CONTEXT ranges.
static int case_h3_pending_ranges() {
    auto zone = [](bool first_context) {
        krt::device_model dev = gap_zone(300 * MiB);
        krt::zone_model & z   = dev.tlsfs[0];
        const size_t      top = z.anchor() - 75 * MiB;
        z.pend(top - 150 * MiB, 150 * MiB, first_context);
        return dev;
    };
    const kv_region_request r     = layers_request(iota_layers(0, 3), 100 * MiB);
    krt::device_model       other = zone(false);
    kv_region_fit_result    f     = kv_region_fit(other.snapshot(), r);
    CHECK_EQ(device_layers(f), 0,
             "pending: a pending range splits the gap into two 75 MiB pieces that take no 100 MiB slot");
    CHECK(other.replay(f), "pending: the host-only plan carves nothing and replays clean");
    kv_region_request first = r;
    first.first_context     = true;
    krt::device_model mine  = zone(true);
    f                       = kv_region_fit(mine.snapshot(), first);
    CHECK_EQ(device_layers(f), 3, "pending: the first context counts its FIRST_CONTEXT ranges as free");
    CHECK(mine.replay(f), "pending: and its carve lands at the fit's offsets");
    krt::device_model foreign = zone(true);
    f                         = kv_region_fit(foreign.snapshot(), r);
    CHECK_EQ(device_layers(f), 0, "pending: another context does not");
    CHECK(foreign.replay(f), "pending: and its plan replays clean");
    return 0;
}

// forced_host, self extents, sidecars, and the after-KV charge.
static int case_h3_request_forms() {
    // forced_host layers are never promoted.
    krt::device_model dev  = gap_zone(1000 * MiB);
    kv_region_request r    = layers_request(iota_layers(0, 4), 100 * MiB);
    r.forced_host          = { 3 };
    kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits && host_layers(f) == std::vector<uint32_t>({ 3 }), "forms: a forced-host layer stays on the host");
    CHECK_EQ(f.layers[3].cause, ggml_sycl::KV_DEMOTE_FORCED_HOST, "forms: its cause is the inherited demotion");

    // The packed-K sidecar is a slice of the layer's slot.
    kv_region_request s       = layers_request(iota_layers(0, 2), 100 * MiB);
    s.layers[0].sidecar_bytes = 10 * MiB + 1;
    s.layers[1].sidecar_bytes = 10 * MiB + 1;
    krt::device_model sd      = gap_zone(1000 * MiB);
    f                         = kv_region_fit(sd.snapshot(), s);
    const size_t slot         = 100 * MiB + kv_layer_alloc_bytes(10 * MiB + 1);
    CHECK(f.fits && f.layers[0].size == slot && f.layers[1].slot_offset == slot,
          "forms: the sidecar is part of the slot");
    CHECK_EQ(f.layers[0].sidecar_offset, 100 * MiB, "forms: at the aligned end of the KV bytes");
    CHECK(sd.replay(f), "forms: the carve is one extent of both slots");

    // Self extents: layers 0 and 1 are already carved by this call.
    krt::device_model         self = gap_zone(450 * MiB);  // 250 MiB remain under the self extent
    const size_t              off  = self.tlsfs[0].context(200 * MiB);
    kv_region_request         q    = layers_request(iota_layers(0, 4), 100 * MiB);
    ggml_sycl::kv_self_extent ext;
    ext.tlsf   = 0;
    ext.offset = off;
    ext.size   = 200 * MiB;
    ext.slots  = {
        { 0, 0,         100 * MiB },
        { 1, 100 * MiB, 100 * MiB }
    };
    q.self_extents.push_back(ext);
    f = kv_region_fit(self.snapshot(), q);
    CHECK(f.fits && device_layers(f) == 4, "forms: the self layers are device, the others fit the remaining 250 MiB");
    CHECK(f.layers[0].extent != SIZE_MAX && f.extents[f.layers[0].extent].kind == ggml_sycl::KV_EXTENT_SELF,
          "forms: a self extent is copied in");
    CHECK_EQ(f.layers[1].slot_offset, 100 * MiB, "forms: with its slot offsets");

    // After-KV: ascending admission, declined when it does not fit, never a demotion cause.
    krt::device_model ak = gap_zone(300 * MiB + 65 * MiB);  // three layers, 65 MiB left
    kv_region_request a  = layers_request(iota_layers(0, 4), 100 * MiB);
    a.forced_host        = { 3 };
    a.after_kv           = {
        { 0, 50 * MiB },
        { 1, 10 * MiB },
        { 2, 30 * MiB },
        { 3, 20 * MiB }
    };
    f = kv_region_fit(ak.snapshot(), a);
    CHECK(f.fits && device_layers(f) == 3, "after-KV: three layers stay; the charge demotes nothing");
    CHECK(f.after_kv[1].admitted && f.after_kv[2].admitted, "after-KV: the 10 and 30 MiB terms are admitted");
    CHECK(!f.after_kv[0].admitted, "after-KV: the 50 MiB term no longer fits and is declined");
    CHECK(!f.after_kv[3].admitted, "after-KV: a host layer's term is not charged");
    CHECK(ak.replay(f), "after-KV: the carve of what is carved lands at the fit's offsets");
    return 0;
}

// Carve mirroring (r1 M1): the extent is top-carved, and the same rule decides
// the offset when the gap is exactly the size or one MIN_BLOCK_SIZE over it.
static int case_h3_carve_mirroring() {
    for (size_t extra : { size_t(0), size_t(256), size_t(512), 4 * MiB }) {
        krt::device_model dev = gap_zone(150 * MiB + extra);
        kv_region_request r   = layers_request(iota_layers(0, 1), 100 * MiB);
        r.head_slots.push_back(head_slot("ring", 0, 50 * MiB));
        const kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
        CHECK(f.fits && device_layers(f) == 1, "mirror: both fit");
        CHECK(dev.replay(f), "mirror: the offsets are the allocator's");
        CHECK_EQ(f.extents[0].size, 100 * MiB, "mirror: a top carve takes exactly the slots' bytes");
    }
    return 0;
}

// H6: two weight TLSFs plus the tail KV TLSF.
static int case_h6_n_chunk() {
    krt::device_model dev;
    for (int t = 0; t < 3; ++t) {
        dev.tlsfs.emplace_back(MiB + 16 * MiB + 250 * MiB);
        dev.tlsfs[t].context(MiB);
        dev.tlsfs[t].weight(16 * MiB);
    }
    dev.tlsfs[0].takes_kv           = false;
    dev.tlsfs[0].takes_weight_named = false;
    dev.tlsfs[1].takes_kv           = false;  // the last weight chunk
    dev.tlsfs[1].takes_weight_named = true;
    dev.tlsfs[2].takes_kv           = true;   // the tail chunk's KV TLSF
    dev.tlsfs[2].takes_weight_named = false;
    kv_region_request r             = layers_request(iota_layers(0, 2), 100 * MiB);
    r.head_slots.push_back(head_slot("moe_control", 0, 20 * MiB, /*names_weight=*/true));
    r.head_slots.push_back(head_slot("ring", 0, 30 * MiB, /*names_weight=*/false));
    kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits && device_layers(f) == 2, "h6: fits");
    CHECK_EQ(f.heads[0].tlsf, 1, "h6: a WEIGHT-naming head slot goes to the last weight chunk");
    CHECK_EQ(f.heads[1].tlsf, 2, "h6: a KV-naming head slot goes to the KV TLSF");
    for (const auto & e : f.extents) {
        CHECK_EQ(e.tlsf, 2, "h6: KV goes to the KV TLSF");
    }
    CHECK(dev.replay(f), "h6: each carve lands at the fit's offsets on its own TLSF");

    // Greedy across TLSFs: both weight chunks take KV too; slots fill the first TLSF with room.
    krt::device_model many;
    for (int t = 0; t < 3; ++t) {
        many.tlsfs.emplace_back(MiB + 16 * MiB + 250 * MiB);
        many.tlsfs[t].context(MiB);
        many.tlsfs[t].weight(16 * MiB);
    }
    kv_region_request k = layers_request(iota_layers(0, 6), 100 * MiB);
    f                   = kv_region_fit(many.snapshot(), k);
    CHECK(f.fits && device_layers(f) == 6, "h6: six slots over three TLSFs");
    size_t per_tlsf[3] = { 0, 0, 0 };
    for (const auto & l : f.layers) {
        ++per_tlsf[f.extents[l.extent].tlsf];
    }
    CHECK(per_tlsf[0] == 2 && per_tlsf[1] == 2 && per_tlsf[2] == 2,
          "h6: each TLSF takes the two slots it has room for, in order");
    CHECK_EQ(f.layers[0].extent, f.layers[1].extent, "h6: slots of one TLSF share its extent");
    CHECK(many.replay(f), "h6: fit == carve across TLSFs and extents");
    CHECK_EQ(f.free_after_full_kv[0] + f.free_after_full_kv[1] + f.free_after_full_kv[2],
             3 * 250ll * (long long) MiB - 600ll * (long long) MiB,
             "h6: free_after_full_kv is signed per TLSF and sums to room minus KV");
    return 0;
}

// ---------------------------------------------------------------------------
// Fit == carve under pending ranges, retained runs and ring growth (the L3 review).
// A placement the commit cannot realize is a placement the fit must not claim:
// tlsf_allocator::allocate_below carves at the top of the free block directly
// under an ALLOCATED block (or the region end), and a pending range is not an
// allocated block.  So a free piece whose top edge is another transaction's
// pending range is not carvable, and everything the fit places must also lie
// clear of every such range.
// ---------------------------------------------------------------------------
static int case_i1_pending_ranges_carve() {
    const kv_region_request two = layers_request(iota_layers(0, 2), 100 * MiB);
    {
        // A 300 MiB gap with a 10 MiB pending range in the middle.  The piece above
        // the range ends at the allocated context block and takes one 100 MiB slot;
        // the piece below ends at the pending range, which the commit cannot carve under.
        krt::device_model dev    = gap_zone(300 * MiB);
        krt::zone_model & z      = dev.tlsfs[0];
        const size_t      gap_lo = z.anchor() - 300 * MiB;
        z.pend(gap_lo + 145 * MiB, 10 * MiB);
        const kv_region_fit_result f = kv_region_fit(dev.snapshot(), two);
        CHECK(f.fits, "pending carve: fits");
        CHECK_EQ(device_layers(f), 1, "pending carve: the 145 MiB piece above the range takes one slot");
        CHECK(f.layers[0].device && !f.layers[1].device, "pending carve: the highest layer is the one demoted");
        CHECK_EQ(f.layers[1].cause, ggml_sycl::KV_DEMOTE_CAPACITY, "pending carve: for capacity");
        CHECK(dev.replay(f), "pending carve: the plan carves at the fit's offsets, clear of the range");
        // The room counted is the room the commit can carve: 145 MiB, not 290.
        CHECK_EQ(f.free_after_full_kv[0], -55ll * (long long) MiB,
                 "pending carve: free_after_full_kv counts only the carvable 145 MiB against 200 MiB of KV");
        kv_region_request refused = two;
        refused.layers.clear();
        refused.head_slots.push_back(head_slot("ring", 0, 200 * MiB));
        // replay() above carved into `dev`; the refusal reads a fresh zone of the same shape.
        krt::device_model fresh = gap_zone(300 * MiB);
        fresh.tlsfs[0].pend(gap_lo + 145 * MiB, 10 * MiB);
        const kv_region_fit_result h = kv_region_fit(fresh.snapshot(), refused);
        CHECK(!h.fits && h.refused_heads == std::vector<size_t>({ 0 }),
              "pending carve: a 200 MiB head slot is refused although 290 MiB are free in all");
        CHECK_EQ(h.tlsf_free[0], 145 * MiB, "pending carve: and the TLSF's free room is the carvable 145 MiB");
    }
    {
        // The range abuts the context block: nothing above it, and the piece below
        // ends at the range.
        krt::device_model dev = gap_zone(300 * MiB);
        krt::zone_model & z   = dev.tlsfs[0];
        z.pend(z.anchor() - 10 * MiB, 10 * MiB);
        const kv_region_fit_result f = kv_region_fit(dev.snapshot(), two);
        CHECK_EQ(device_layers(f), 0, "pending carve: a range under the anchor leaves nothing the commit can carve");
        CHECK(dev.replay(f), "pending carve: an empty plan replays");
    }
    {
        // The range at the bottom of the gap: the whole piece above it is carvable.
        krt::device_model dev = gap_zone(300 * MiB);
        krt::zone_model & z   = dev.tlsfs[0];
        z.pend(z.anchor() - 300 * MiB, 10 * MiB);
        const kv_region_fit_result f = kv_region_fit(dev.snapshot(), two);
        CHECK_EQ(device_layers(f), 2, "pending carve: 290 MiB above a range at the bottom hold both slots");
        CHECK(dev.replay(f), "pending carve: and they carve at the fit's offsets");
    }
    {
        // A region that ends off the 256 grid cannot be top-carved (carve_gap refuses),
        // so its gap is not claimed.
        krt::device_model dev;
        dev.tlsfs.emplace_back(16 * MiB + 300 * MiB + 100);
        dev.tlsfs[0].weight(16 * MiB);
        const kv_region_fit_result f = kv_region_fit(dev.snapshot(), two);
        CHECK_EQ(device_layers(f), 0, "off-grid: a gap whose top is off the grid is not carvable");
        CHECK(dev.replay(f), "off-grid: an empty plan replays");
    }
    return 0;
}

// Retained runs obey the same ranges (the L3 review I-2): another transaction's pending
// range is allocated, and a commit re-fit may place only inside its own ranges.
static int case_i2_retained_runs_respect_ranges() {
    auto zone = [](size_t pend_lo, size_t pend_size, size_t own_lo, size_t own_size) {
        krt::device_model dev;
        dev.tlsfs.emplace_back(16 * MiB + 300 * MiB);
        krt::zone_model & z = dev.tlsfs[0];
        z.weight(16 * MiB);
        const size_t off = z.context(300 * MiB);
        z.retain(off, 300 * MiB);
        if (pend_size != 0) {
            z.pend(off + pend_lo, pend_size);
        }
        if (own_size != 0) {
            z.own(off + own_lo, own_size);
        }
        return dev;
    };
    const kv_region_request three = layers_request(iota_layers(0, 3), 100 * MiB);
    {
        krt::device_model          dev = zone(0, 300 * MiB, 0, 0);
        const kv_region_fit_result f   = kv_region_fit(dev.snapshot(), three);
        CHECK_EQ(device_layers(f), 0, "retained: a run fully under another transaction's pending range is not claimed");
        CHECK(dev.replay(f), "retained: and nothing overlaps");
    }
    {
        // Pending over the middle 100 MiB: a fragment of 100 MiB on each side.
        krt::device_model          dev = zone(100 * MiB, 100 * MiB, 0, 0);
        const kv_region_fit_result f   = kv_region_fit(dev.snapshot(), three);
        CHECK_EQ(device_layers(f), 2, "retained: the two fragments around a pending range take one slot each");
        CHECK(dev.replay(f), "retained: neither lies on the range");
    }
    // The plan claims the run whole: layers 0, 1 and 2 at 0, 100 and 200 MiB into it.
    krt::device_model          plan_zone = zone(0, 0, 0, 0);
    const kv_region_fit_result plan      = kv_region_fit(plan_zone.snapshot(), three);
    CHECK_EQ(device_layers(plan), 3, "retained: the plan claims the run for all three slots");
    {
        // A commit re-fit whose own ranges lie elsewhere may not use the run.
        krt::device_model dev = zone(0, 0, 0, 0);
        dev.tlsfs[0].own(0, 4 * MiB);
        kv_region_request re         = three;
        re.commit_plan               = &plan;
        const kv_region_fit_result f = kv_region_fit(dev.snapshot(), re);
        CHECK_EQ(device_layers(f), 0, "retained: a re-fit does not place in a run outside its own ranges");
    }
    {
        // Inside its own range the run is usable: a re-fit owning the middle 100 MiB keeps
        // the one slot the plan put there, at the plan's offset.
        krt::device_model dev        = zone(0, 0, 100 * MiB, 100 * MiB);
        kv_region_request re         = three;
        re.commit_plan               = &plan;
        const kv_region_fit_result f = kv_region_fit(dev.snapshot(), re);
        CHECK_EQ(device_layers(f), 1, "retained: a re-fit keeps the slot inside the part of the run it owns");
        CHECK(!f.layers[0].device && f.layers[1].device && !f.layers[2].device,
              "retained: and it is the slot the plan put there");
        CHECK(subset_of_plan(f, plan, false), "retained: at the plan's offset");
        CHECK(dev.replay(f), "retained: within the owned range");
    }
    {
        // Another transaction's range over the middle of the run's first and last slots: the
        // middle slot survives alone, still claimed at its planned offset (nothing is carved).
        krt::device_model dev = zone(0, 0, 0, 300 * MiB);
        size_t            t0  = 0;
        size_t            o0  = 0;
        size_t            o2  = 0;
        CHECK(layer_site(plan, 0, t0, o0) && layer_site(plan, 2, t0, o2), "retained: the plan's slots");
        dev.tlsfs[0].pend(o0 + 50 * MiB, 10 * MiB);
        dev.tlsfs[0].pend(o2 + 50 * MiB, 10 * MiB);
        kv_region_request re         = three;
        re.commit_plan               = &plan;
        const kv_region_fit_result f = kv_region_fit(dev.snapshot(), re);
        CHECK(f.fits && !f.layers[0].device && f.layers[1].device && !f.layers[2].device,
              "retained: two ranges over two slots leave the one between them");
        CHECK(subset_of_plan(f, plan, false), "retained: at the plan's offset");
        CHECK_EQ(f.extents[f.layers[1].extent].kind, ggml_sycl::KV_EXTENT_RETAINED,
                 "retained: still a retained extent");
        CHECK(dev.replay(f), "retained: and nothing overlaps the ranges");
        // A range over the middle slot leaves two retained extents, one each side of it.
        krt::device_model split = zone(0, 0, 0, 300 * MiB);
        size_t            o1    = 0;
        CHECK(layer_site(plan, 1, t0, o1), "retained: the middle slot");
        split.tlsfs[0].pend(o1 + 50 * MiB, 10 * MiB);
        const kv_region_fit_result k = kv_region_fit(split.snapshot(), re);
        CHECK(k.fits && k.layers[0].device && !k.layers[1].device && k.layers[2].device,
              "retained: a range over the middle slot leaves the slots on either side");
        CHECK_EQ(k.extents.size(), 2, "retained: as two extents");
        CHECK(subset_of_plan(k, plan, false) && split.replay(k), "retained: at their planned offsets");
    }
    return 0;
}

// Ring growth is the first cause, and the superseded slot is free room together with
// what is next to it (the L3 review I-3).
static int case_i3_ring_growth_cause() {
    // Joined: weights | 130 MiB gap | the context's old 60 MiB ring row | context block.
    // Apart: weights | 100 MiB hole | weight wall | the old row | context block, so the
    // row has no free neighbour and the room is a hole far from it.
    auto zone = [](bool apart) {
        krt::device_model dev;
        dev.tlsfs.emplace_back(16 * MiB + (apart ? 100 + 10 : 130) * MiB + 60 * MiB + MiB);
        krt::zone_model & z = dev.tlsfs[0];
        z.context(MiB);
        const size_t row = z.context(60 * MiB);
        z.weight(16 * MiB);
        if (apart) {
            const size_t hole = z.weight(100 * MiB);
            z.weight(10 * MiB);
            z.free(hole);
        }
        z.reserve(ggml_sycl::demand_scope::CONTEXT, 1, "ring", 0, row, 60 * MiB);
        return dev;
    };
    kv_region_request r = layers_request(iota_layers(0, 2), 100 * MiB);
    r.head_slots.push_back(head_slot("ring", 0, 80 * MiB));
    {
        // Counting the old row free the room is 130 + 60 - 80 = 110 MiB: layer 0 stays on
        // the device, so its demotion is the ring's growth.  Layer 1 is short with every
        // cause removed.
        krt::device_model          dev = zone(false);
        const kv_region_fit_result f   = kv_region_fit(dev.snapshot(), r);
        CHECK(f.fits && f.superseded.size() == 1, "ring growth: the grown slot supersedes the old row");
        CHECK_EQ(device_layers(f), 0, "ring growth: 130 - 80 = 50 MiB holds no 100 MiB slot");
        CHECK_EQ(f.layers[0].cause, ggml_sycl::KV_DEMOTE_RING_GROWTH,
                 "ring growth: layer 0 would stay if the old row were free");
        CHECK_EQ(f.layers[1].cause, ggml_sycl::KV_DEMOTE_CAPACITY, "ring growth: layer 1 is capacity");
        CHECK(dev.replay(f), "ring growth: the head slot carves at the fit's offset");
    }
    {
        // With a wall under the row there is nothing to merge with: the old row is a 60 MiB
        // piece on its own, which no 100 MiB slot fits, so the demotion is the head slot's
        // (without the 80 MiB, the 100 MiB hole holds layer 0).
        krt::device_model          dev = zone(true);
        const kv_region_fit_result f   = kv_region_fit(dev.snapshot(), r);
        CHECK(f.fits && device_layers(f) == 0, "ring growth, apart: the rows leave 20 MiB of the hole");
        CHECK_EQ(f.layers[0].cause, ggml_sycl::KV_DEMOTE_HEAD_SLOT,
                 "ring growth, apart: an isolated old row cannot hold the slot, so the head slot is the cause");
        CHECK_EQ(f.layers[1].cause, ggml_sycl::KV_DEMOTE_CAPACITY, "ring growth, apart: layer 1 is capacity");
        CHECK(dev.replay(f), "ring growth, apart: the head slot carves at the fit's offset");
    }
    return 0;
}

// Within a tier the best fit decides, across TLSFs too (the L3 review m-3).
static int case_i4_best_fit_across_tlsfs() {
    krt::device_model dev;
    dev.tlsfs.emplace_back(MiB + 16 * MiB + 500 * MiB);
    dev.tlsfs[0].context(MiB);
    dev.tlsfs[0].weight(16 * MiB);
    dev.tlsfs.emplace_back(MiB + 16 * MiB + 130 * MiB);
    dev.tlsfs[1].context(MiB);
    dev.tlsfs[1].weight(16 * MiB);
    const kv_region_request    r = layers_request(iota_layers(0, 1), 100 * MiB);
    const kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits && device_layers(f) == 1, "best fit: the slot is placed");
    CHECK_EQ(f.extents[0].tlsf, 1, "best fit: the 130 MiB gap is the tightest room that holds the slot");
    CHECK(dev.replay(f), "best fit: and carves there");

    // The same in tier 1: of two retained runs on different TLSFs, the tighter one takes it.
    krt::device_model retained;
    for (int t = 0; t < 2; ++t) {
        retained.tlsfs.emplace_back(16 * MiB + (t == 0 ? 500 : 130) * MiB);
        krt::zone_model & z = retained.tlsfs[t];
        z.weight(16 * MiB);
        const size_t off = z.context((t == 0 ? 500 : 130) * MiB);
        z.retain(off, (t == 0 ? 500 : 130) * MiB);
    }
    const kv_region_fit_result g = kv_region_fit(retained.snapshot(), r);
    CHECK(g.fits && device_layers(g) == 1, "best fit, retained: the slot is placed");
    CHECK_EQ(g.extents[0].tlsf, 1, "best fit, retained: the 130 MiB run is the tightest");
    return 0;
}

// Best fit must not strand a constrained head: the reviewer's repro.  T0 takes KV
// only and has a 20 MiB gap; T1 takes KV and weight-named heads and has 10 MiB.  Head
// a (KV, 10 MiB) then head b (names weight, 10 MiB): a global best fit puts a in T1's
// tighter room and b has nowhere to go.  The constrained head is placed first.
static int case_i8_constrained_head_first() {
    auto zones = [] {
        krt::device_model dev;
        dev.tlsfs.emplace_back(MiB + 16 * MiB + 20 * MiB);
        dev.tlsfs[0].takes_weight_named = false;
        dev.tlsfs[0].context(16 * MiB);
        dev.tlsfs.emplace_back(MiB + 16 * MiB + 10 * MiB);
        dev.tlsfs[1].takes_weight_named = true;
        dev.tlsfs[1].context(16 * MiB);
        return dev;
    };
    kv_region_request r;
    r.head_slots.push_back(head_slot("a", 0, 10 * MiB, false));
    r.head_slots.push_back(head_slot("b", 1, 10 * MiB, true));
    krt::device_model          dev = zones();
    const kv_region_fit_result f   = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits && f.refused_heads.empty(), "constrained: both heads are placed");
    CHECK_EQ(f.heads[0].tlsf, 0, "constrained: the KV head takes the TLSF only it may use");
    CHECK_EQ(f.heads[1].tlsf, 1, "constrained: the weight-naming head takes the one TLSF that may take it");
    CHECK(dev.replay(f), "constrained: and both carve at the fit's offsets");

    // The order of the request does not matter, and best fit still decides within a set.
    kv_region_request swapped;
    swapped.head_slots.push_back(head_slot("b", 0, 10 * MiB, true));
    swapped.head_slots.push_back(head_slot("a", 1, 10 * MiB, false));
    krt::device_model          dev2 = zones();
    const kv_region_fit_result g    = kv_region_fit(dev2.snapshot(), swapped);
    CHECK(g.fits && g.heads[0].tlsf == 1 && g.heads[1].tlsf == 0, "constrained: request order is irrelevant");
    CHECK(dev2.replay(g), "constrained: swapped, the carve still lands");

    // Two unconstrained heads on the same pair still use best fit: the 10 MiB gap first.
    kv_region_request both;
    both.head_slots.push_back(head_slot("a", 0, 10 * MiB, false));
    krt::device_model          dev3 = zones();
    const kv_region_fit_result h    = kv_region_fit(dev3.snapshot(), both);
    CHECK(h.fits && h.heads[0].tlsf == 1, "constrained: an unconstrained head alone takes the tighter room");

    // The commit re-fit of the first plan places both heads again.
    krt::device_model before = zones();
    for (size_t t = 0; t < before.tlsfs.size(); ++t) {
        before.tlsfs[t].yield(f.yield_prefix[t], {});
    }
    for (const auto & op : f.carve_order) {
        before.tlsfs[op.tlsf].own(op.offset, op.size);
    }
    kv_region_request re         = r;
    re.commit_plan               = &f;
    const kv_region_fit_result k = kv_region_fit(before.snapshot(), re);
    CHECK(k.fits && k.refused_heads.empty(), "constrained: the re-fit refuses neither head");
    CHECK(same_assignment(k, f), "constrained: and puts them where the plan did");

    // Incomparable admissible sets (the L3 r3 review): T0 takes KV only (20 MiB), T1 takes
    // both (10 MiB), T2 takes WEIGHT-naming slots only and has no room.  Both heads have two
    // admissible TLSFs, so the constrained-first order is the request order, and best fit
    // puts a in T1's tighter room and refuses b.  The attempt that takes the first TLSF with
    // room puts a in T0 and b in T1.
    krt::device_model route;
    route.tlsfs.emplace_back(MiB + 16 * MiB + 20 * MiB);
    route.tlsfs[0].takes_weight_named = false;
    route.tlsfs[0].context(16 * MiB);
    route.tlsfs.emplace_back(MiB + 16 * MiB + 10 * MiB);
    route.tlsfs[1].context(16 * MiB);
    route.tlsfs.emplace_back(MiB + 16 * MiB);
    route.tlsfs[2].takes_kv = false;
    route.tlsfs[2].context(16 * MiB);
    kv_region_request incomparable;
    incomparable.head_slots.push_back(head_slot("a", 0, 10 * MiB, false));
    incomparable.head_slots.push_back(head_slot("b", 1, 10 * MiB, true));
    const kv_region_fit_result m = kv_region_fit(route.snapshot(), incomparable);
    CHECK(m.fits && m.refused_heads.empty(), "incomparable: both heads are placed");
    CHECK(m.heads[0].tlsf == 0 && m.heads[1].tlsf == 1,
          "incomparable: the KV head in T0, the weight-naming head in T1");
    CHECK(route.replay(m), "incomparable: and both carve at the fit's offsets");
    return 0;
}

// A re-fit's rooms are shrunk to what the plan put in them, which changes which room
// a best fit finds tightest.  Retained runs of 10 and 12 MiB, slots of 4, 6 and 5 MiB:
// the plan puts 4 and 6 in the 10 and 5 in the 12 (the 12 keeps 7 spare).  Solving again
// in rooms of 10 and 5 puts the 4 in the 5, and the 5 then has no room; the re-fit does
// not solve, it replays the plan's 4+6 / 5 packing.
static int case_i9_refit_replays_the_plans_packing() {
    auto zones = [] {
        krt::device_model dev;
        dev.tlsfs.emplace_back(16 * MiB + 22 * MiB);
        krt::zone_model & z = dev.tlsfs[0];
        z.weight(16 * MiB);
        const size_t x = z.context(10 * MiB);
        const size_t y = z.context(12 * MiB);
        z.retain(x, 10 * MiB);
        z.retain(y, 12 * MiB);
        return dev;
    };
    kv_region_request r             = layers_request(iota_layers(0, 3), 4 * MiB);
    r.layers[1].kv_bytes            = 6 * MiB;
    r.layers[2].kv_bytes            = 5 * MiB;
    krt::device_model          dev  = zones();
    const kv_region_fit_result plan = kv_region_fit(dev.snapshot(), r);
    CHECK(plan.fits && device_layers(plan) == 3, "packing: the plan places every slot");
    CHECK(plan.layers[0].extent == plan.layers[1].extent && plan.layers[2].extent != plan.layers[0].extent,
          "packing: the plan puts 4 and 6 together and 5 apart");
    CHECK_EQ(plan.extents[plan.layers[0].extent].size, 10 * MiB, "packing: the 4 and the 6 fill the 10 MiB run");
    CHECK_EQ(plan.extents[plan.layers[2].extent].size, 5 * MiB, "packing: the 5 is alone in the 12 MiB run");
    CHECK(dev.replay(plan), "packing: and carves");
    krt::device_model before = zones();
    for (const auto & op : plan.carve_order) {
        before.tlsfs[op.tlsf].own(op.offset, op.size);
    }
    kv_region_request re         = r;
    re.commit_plan               = &plan;
    const kv_region_fit_result g = kv_region_fit(before.snapshot(), re);
    CHECK(g.fits, "packing: the re-fit fits");
    CHECK(same_assignment(g, plan), "packing: and is the plan, offset for offset, in the shrunk rooms");
    CHECK(before.replay(g), "packing: and carves at its offsets");
    return 0;
}

// A planned layer extent that is no longer free demotes the layers it held, and every
// survivor keeps its planned offset, including a slot below the lost one.  Four slots
// of 100 MiB in one 450 MiB gap, layer 0 lowest; another transaction's range now covers
// part of layer 1's slot, so that layer goes and layers 0, 2 and 3 stay where the plan
// put them.  Solving again in the pieces the range leaves would place two layers, not
// three.  The after-KV charge of the demoted layer goes with it; the other stays.
static int case_i13_refit_shortfall_keeps_survivors() {
    auto zone = [] {
        return gap_zone(450 * MiB);
    };
    kv_region_request r = layers_request(iota_layers(0, 4), 100 * MiB);
    r.after_kv.push_back({ 0, 4 * MiB });
    r.after_kv.push_back({ 1, 4 * MiB });
    krt::device_model          dev  = zone();
    const kv_region_fit_result plan = kv_region_fit(dev.snapshot(), r);
    CHECK(plan.fits && device_layers(plan) == 4, "shortfall: the plan places all four layers");
    CHECK(plan.after_kv[0].admitted && plan.after_kv[1].admitted, "shortfall: and both after-KV charges");
    krt::device_model before = zone();
    for (const auto & op : plan.carve_order) {
        before.tlsfs[op.tlsf].own(op.offset, op.size);
    }
    // Layer 1's slot is the second from the bottom of the 400 MiB extent: 300 to 200 MiB under the anchor.
    size_t t1 = 0;
    size_t o1 = 0;
    CHECK(layer_site(plan, 1, t1, o1), "shortfall: layer 1 had a slot");
    before.tlsfs[0].pend(o1 + 50 * MiB, 50 * MiB);
    kv_region_request re         = r;
    re.commit_plan               = &plan;
    const kv_region_fit_result g = kv_region_fit(before.snapshot(), re);
    CHECK(g.fits && g.refused_heads.empty(), "shortfall: the re-fit fits");
    CHECK(g.layers[0].device && !g.layers[1].device && g.layers[2].device && g.layers[3].device,
          "shortfall: only the layer whose slot lost room goes, the one below it stays");
    CHECK_EQ(g.layers[1].cause, ggml_sycl::KV_DEMOTE_CAPACITY, "shortfall: for capacity");
    CHECK(subset_of_plan(g, plan, false), "shortfall: every survivor is where the plan put it");
    CHECK_EQ(g.extents.size(), 2, "shortfall: the survivors are two extents, above and below the lost slot");
    CHECK(g.after_kv[0].admitted && g.after_kv[0].offset == plan.after_kv[0].offset,
          "shortfall: the charge of a surviving layer stays at its offset");
    CHECK(!g.after_kv[1].admitted, "shortfall: the charge of the demoted layer is dropped");
    CHECK(before.replay(g), "shortfall: and the survivors carve at the plan's offsets");
    CHECK(!plan.free_after_full_kv.empty(), "shortfall: the plan reports its room");
    CHECK(g.free_after_full_kv.empty() && g.sub_slot_holes.empty() && g.superseded.empty(),
          "shortfall: a re-fit result is an assignment only, with none of the plan's room or reservations");

    // Two losses at once: a range over layer 1's slot and another over layer 3's.  Layers 0
    // and 2 stay, each in an extent of its own, and the charge under the first range (term 1,
    // layer 1's) goes with its layer.
    krt::device_model two = zone();
    for (const auto & op : plan.carve_order) {
        two.tlsfs[op.tlsf].own(op.offset, op.size);
    }
    size_t t3 = 0;
    size_t o3 = 0;
    CHECK(layer_site(plan, 3, t3, o3), "shortfall: layer 3 had a slot");
    two.tlsfs[0].pend(o1, 4 * MiB);
    two.tlsfs[0].pend(o3 + 96 * MiB, 4 * MiB);
    const kv_region_fit_result h = kv_region_fit(two.snapshot(), re);
    CHECK(h.fits, "two losses: the re-fit fits");
    CHECK(h.layers[0].device && !h.layers[1].device && h.layers[2].device && !h.layers[3].device,
          "two losses: layers 1 and 3 go, 0 and 2 stay");
    CHECK(subset_of_plan(h, plan, false), "two losses: the survivors are where the plan put them");
    CHECK_EQ(h.extents.size(), 2, "two losses: two extents, one per survivor");
    CHECK(two.replay(h), "two losses: and they carve at the plan's offsets");

    // Control: the same ranges without the pending range keep the plan whole.
    krt::device_model whole = zone();
    for (const auto & op : plan.carve_order) {
        whole.tlsfs[op.tlsf].own(op.offset, op.size);
    }
    const kv_region_fit_result k = kv_region_fit(whole.snapshot(), re);
    CHECK(same_assignment(k, plan), "shortfall: control: with nothing lost the re-fit is the plan");
    return 0;
}

// The re-fit adds nothing the plan did not place.  The plan found room for two of three
// 100 MiB layers because another transaction's range covered the bottom of the gap; the
// range is gone at the commit and the owned gap holds all three, but the third was
// demoted in the plan and stays demoted.
static int case_i14_refit_adds_nothing() {
    auto zone = [](bool range) {
        krt::device_model dev = gap_zone(400 * MiB);
        if (range) {
            const size_t anchor = dev.tlsfs[0].anchor();
            dev.tlsfs[0].pend(anchor - 400 * MiB, 150 * MiB);
        }
        return dev;
    };
    kv_region_request r = layers_request(iota_layers(0, 3), 100 * MiB);
    r.after_kv.push_back({ 2, 4 * MiB });
    krt::device_model          planned = zone(true);
    const kv_region_fit_result plan    = kv_region_fit(planned.snapshot(), r);
    CHECK(plan.fits && device_layers(plan) == 2 && !plan.layers[2].device, "adds nothing: the plan holds two layers");
    CHECK(!plan.after_kv[0].admitted, "adds nothing: and no charge for the demoted layer");
    krt::device_model now = zone(false);
    const size_t      top = now.tlsfs[0].anchor();
    now.tlsfs[0].own(top - 400 * MiB, 400 * MiB);
    kv_region_request re         = r;
    re.commit_plan               = &plan;
    const kv_region_fit_result g = kv_region_fit(now.snapshot(), re);
    CHECK(g.fits, "adds nothing: the re-fit fits");
    CHECK(!g.layers[2].device && !g.after_kv[0].admitted, "adds nothing: the layer and the charge stay out");
    CHECK(same_assignment(g, plan), "adds nothing: and the rest is the plan");
    // Control: solving afresh in the same geometry places all three, so the room was there.
    kv_region_request          fresh = r;
    const kv_region_fit_result all   = kv_region_fit(zone(false).snapshot(), fresh);
    CHECK_EQ(device_layers(all), 3, "adds nothing: control: a fresh fit of the same geometry places three");
    return 0;
}

// A head slot that is not free is the one thing the re-fit re-places.  The plan put a
// 50 MiB head slot at the top and three 100 MiB layers under it; another transaction's
// range now covers the head's top.  The 30 MiB above the range holds no head, so layer
// 2, the highest, goes and its slot takes the head by best fit; layers 0 and 1 keep
// their offsets.  Solving again cannot place the head at all.  Control: when nothing
// holds the head even with every layer gone, it is refused.
static int case_i12_refit_displaced_head() {
    auto zone = [](size_t gap) {
        return gap_zone(gap);
    };
    kv_region_request r = layers_request(iota_layers(0, 3), 100 * MiB);
    r.head_slots.push_back(head_slot("ring", 0, 50 * MiB));
    krt::device_model          planned = zone(350 * MiB);
    const kv_region_fit_result plan    = kv_region_fit(planned.snapshot(), r);
    CHECK(plan.fits && device_layers(plan) == 3 && plan.heads[0].size == 50 * MiB, "displaced: the plan");
    krt::device_model before = zone(350 * MiB);
    for (const auto & op : plan.carve_order) {
        before.tlsfs[op.tlsf].own(op.offset, op.size);
    }
    const size_t anchor = before.tlsfs[0].anchor();
    CHECK_EQ(plan.heads[0].offset, anchor - 50 * MiB, "displaced: the head slot is at the top of the gap");
    before.tlsfs[0].pend(anchor - 50 * MiB, 20 * MiB);
    kv_region_request re         = r;
    re.commit_plan               = &plan;
    const kv_region_fit_result g = kv_region_fit(before.snapshot(), re);
    CHECK(g.fits && g.refused_heads.empty(), "displaced: the head slot is placed");
    CHECK(g.layers[0].device && g.layers[1].device && !g.layers[2].device, "displaced: layer 2 gives way to it");
    CHECK_EQ(g.layers[2].cause, ggml_sycl::KV_DEMOTE_HEAD_SLOT, "displaced: for the head slot");
    CHECK(subset_of_plan(g, plan, true), "displaced: layers 0 and 1 keep their offsets");
    size_t t2 = 0;
    size_t o2 = 0;
    CHECK(layer_site(plan, 2, t2, o2), "displaced: layer 2 had a slot");
    CHECK(g.heads[0].tlsf == t2 && g.heads[0].offset == o2 + 50 * MiB,
          "displaced: the head slot takes the top of the slot layer 2 left");
    CHECK(before.replay(g), "displaced: and everything carves at the re-fit's offsets");

    // Control: a range over the whole gap leaves the head nowhere, and no layer left to give way.
    krt::device_model none = zone(350 * MiB);
    for (const auto & op : plan.carve_order) {
        none.tlsfs[op.tlsf].own(op.offset, op.size);
    }
    none.tlsfs[0].pend(anchor - 350 * MiB, 350 * MiB);
    const kv_region_fit_result h = kv_region_fit(none.snapshot(), re);
    CHECK(!h.fits && h.refused_heads == std::vector<size_t>({ 0 }),
          "displaced: control: nothing holds the head, so it is refused");
    CHECK_EQ(device_layers(h), 0, "displaced: control: after every layer gave way");
    return 0;
}

// The commit re-fit's shortfall property, from the L3 r3 review's fuzz: random zones with
// pending ranges, retained runs, weights and optional tenants, head slots with routes,
// after-KV terms and forced-host layers; the plan on the real allocator; then 0 to 3
// other-transaction ranges dropped at random places INSIDE single layer slots, head
// slots and after-KV charges.  The oracle is the set of what each range overlaps, not a
// second solver:
//  - nothing is ever added: every device layer and admitted term is in the plan at the
//    plan's (TLSF, offset), and a term of a host layer is never admitted;
//  - no head overlapped: the device layers are EXACTLY the plan's minus the slots a range
//    overlaps (cause CAPACITY), the heads have not moved, the terms are the plan's minus
//    the overlapped ones minus those of demoted layers, and with nothing overlapped the
//    carve order is the plan's, op for op;
//  - a head overlapped: the overlapped slots are demoted, any further demotions are a
//    PREFIX of the demotion order over the survivors (cause HEAD_SLOT), a head not
//    overlapped neither moves nor is refused, a refused head means no layer is left, and
//    a re-placed head lies inside the owned ranges on a TLSF its route admits, clear of
//    every extent, head and admitted term;
//  - whatever fits replays at its offsets on the real allocator.
// 3000 seeds: about a third are identity arms, and the mix covers multiple losses, a
// layer lost together with a head, extra demotions and refused heads (the counters
// below pin that).
static int case_h2_refit_fuzz() {
    struct elem {
        int    kind;  // 0 layer slot, 1 head slot, 2 after-KV charge
        size_t idx;
        size_t t;
        size_t lo;
        size_t hi;
    };

    struct cut {
        size_t t;
        size_t lo;
        size_t hi;
    };

    size_t placed = 0, identity = 0, lost = 0, multi = 0, layer_and_head = 0, head_lost = 0, extra_dem = 0,
           head_refused = 0, terms = 0, term_drop = 0, with_holes = 0, with_super = 0;
    for (uint64_t seed = 1; seed <= 3000; ++seed) {
        lcg               rng(seed);
        krt::device_model dev;
        const uint32_t    n_tlsf = 1 + rng.next(3);
        for (uint32_t t = 0; t < n_tlsf; ++t) {
            struct item {
                bool   optional;
                bool   leased;
                size_t size;
            };

            std::vector<size_t> ctx;
            for (uint32_t i = rng.next(3); i > 0; --i) {
                ctx.push_back((4 + rng.next(60)) * MiB);
            }
            std::vector<item> items;
            for (uint32_t i = 1 + rng.next(4); i > 0; --i) {
                items.push_back({ false, false, (20 + rng.next(180)) * MiB });
            }
            for (uint32_t i = rng.next(5); i > 0; --i) {
                items.push_back({ true, rng.next(4) == 0, (20 + rng.next(280)) * MiB });
            }
            for (size_t i = items.size(); i > 1; --i) {
                std::swap(items[i - 1], items[rng.next((uint32_t) i)]);
            }
            const size_t gap   = rng.next(600) * MiB + 256 * rng.next(64);
            size_t       total = gap;
            for (size_t c : ctx) {
                total += c;
            }
            for (const item & it : items) {
                total += it.size;
            }
            dev.tlsfs.emplace_back(total + 4 * MiB);
            krt::zone_model & z  = dev.tlsfs.back();
            z.takes_kv           = t == 0 || rng.next(2);
            z.takes_weight_named = t + 1 == n_tlsf || rng.next(2);
            for (size_t c : ctx) {
                const size_t off = z.context(c);
                if (off != SIZE_MAX && rng.next(3) == 0) {
                    z.retain(off, c);
                }
            }
            std::vector<std::pair<size_t, bool>> carved;
            for (const item & it : items) {
                const size_t off = it.optional ? z.optional_tenant(it.size, it.leased) : z.weight(it.size);
                carved.push_back({ off, !it.leased });
            }
            for (auto & c : carved) {
                if (c.second && rng.next(10) < 3) {
                    z.free(c.first);
                }
            }
            for (uint32_t i = rng.next(3); i > 0; --i) {
                const size_t lo = 256 * (size_t) rng.next((uint32_t) (z.size() / 256 - 1));
                z.pend(lo, std::min((1 + (size_t) rng.next(48)) * MiB, z.size() - lo));
            }
        }
        kv_region_request r;
        const uint32_t    n_layers = 2 + rng.next(13);
        for (uint32_t l = 0; l < n_layers; ++l) {
            kv_layer_slot_request s;
            s.layer         = l;
            s.group         = (l % 2 == 0) ? ggml_sycl::KV_SLOT_FULL : ggml_sycl::KV_SLOT_SWA;
            s.kv_bytes      = (s.group == ggml_sycl::KV_SLOT_FULL ? 8 + rng.next(120) : 1 + rng.next(8)) * MiB;
            s.sidecar_bytes = rng.next(10) < 3 ? MiB : 0;
            r.layers.push_back(s);
        }
        for (uint32_t h = rng.next(4); h > 0; --h) {
            r.head_slots.push_back(
                head_slot("head", (uint32_t) r.head_slots.size(), (1 + rng.next(40)) * MiB, rng.next(3) == 0));
        }
        for (uint32_t k = rng.next(4); k > 0; --k) {
            r.after_kv.push_back({ rng.next(n_layers), (1 + rng.next(6)) * MiB });
        }
        if (rng.next(6) == 0) {
            r.forced_host.push_back(rng.next(n_layers));
        }
        const ggml_sycl::shared_zone_geometry geo = dev.snapshot();
        const kv_region_fit_result            f   = kv_region_fit(geo, r);
        if (!f.fits) {
            continue;
        }
        krt::device_model before = dev;
        CHECK(dev.replay(f), "fuzz: the plan carves at its offsets");
        ++placed;
        for (size_t t = 0; t < before.tlsfs.size(); ++t) {
            std::vector<size_t> buried;
            for (const auto & b : f.buried_released) {
                if (b.tlsf == t) {
                    buried.push_back(b.offset);
                }
            }
            before.tlsfs[t].yield(f.yield_prefix[t], buried);
        }
        std::vector<std::vector<std::pair<size_t, size_t>>> owned(before.tlsfs.size());
        krt::device_model                                   base = before;
        for (const auto & op : f.carve_order) {
            base.tlsfs[op.tlsf].own(op.offset, op.size);
            owned[op.tlsf].push_back({ op.offset, op.offset + op.size });
        }
        kv_region_request re = r;
        re.commit_plan       = &f;
        std::vector<elem> els;
        for (size_t i = 0; i < f.layers.size(); ++i) {
            size_t t = 0;
            size_t o = 0;
            if (layer_site(f, i, t, o)) {
                els.push_back({ 0, i, t, o, o + f.layers[i].size });
            }
        }
        std::set<size_t> carved_heads;
        for (const auto & op : f.carve_order) {
            if (op.kind == ggml_sycl::KV_CARVE_HEAD) {
                carved_heads.insert(op.index);
            }
        }
        for (size_t h : carved_heads) {
            els.push_back({ 1, h, f.heads[h].tlsf, f.heads[h].offset, f.heads[h].offset + f.heads[h].size });
        }
        for (size_t k = 0; k < f.after_kv.size(); ++k) {
            if (f.after_kv[k].admitted) {
                els.push_back(
                    { 2, k, f.after_kv[k].tlsf, f.after_kv[k].offset, f.after_kv[k].offset + f.after_kv[k].size });
                ++terms;
            }
        }
        std::vector<cut> cuts;
        const uint32_t   n_cuts = rng.next(4);  // 0: an identity arm
        for (uint32_t p = 0; p < n_cuts && !els.empty(); ++p) {
            const elem & e   = els[rng.next((uint32_t) els.size())];
            const size_t len = e.hi - e.lo;
            const size_t a   = e.lo + 256 * rng.next((uint32_t) std::max<size_t>(1, len / 256));
            size_t       b = std::min(e.hi + (rng.next(3) == 0 ? 256 * rng.next(8) : 0), a + 256 * (1 + rng.next(64)));
            if (b <= a) {
                b = a + 256;
            }
            b = std::min(b, before.tlsfs[e.t].size());
            if (a >= b) {
                continue;
            }
            base.tlsfs[e.t].pend(a, b - a);
            cuts.push_back({ e.t, a, b });
        }
        auto hit = [&](size_t t, size_t lo, size_t hi) {
            for (const cut & c : cuts) {
                if (c.t == t && lo < c.hi && c.lo < hi) {
                    return true;
                }
            }
            return false;
        };
        const kv_region_fit_result g    = kv_region_fit(base.snapshot(), re);
        auto                       fail = [&](const char * what) {
            std::fprintf(stderr, "fuzz seed %llu: %s\n", (unsigned long long) seed, what);
            return 1;
        };
        // A re-fit is an assignment only: what describes the plan's own room is empty.
        with_holes += f.sub_slot_holes.empty() ? 0 : 1;
        with_super += f.superseded.empty() ? 0 : 1;
        if (!g.free_after_full_kv.empty() || !g.sub_slot_holes.empty() || !g.superseded.empty()) {
            return fail("a re-fit carries the plan's own room");
        }
        // Nothing is added, and nothing moves.
        for (size_t i = 0; i < f.layers.size(); ++i) {
            size_t tg = 0, og = 0, tp = 0, op = 0;
            if (g.layers[i].size != f.layers[i].size) {
                return fail("a layer's size changed");
            }
            if (layer_site(g, i, tg, og) && (!layer_site(f, i, tp, op) || tg != tp || og != op)) {
                return fail("a layer moved or was added");
            }
            if (g.layers[i].device && g.layers[i].slot_offset + g.layers[i].size > g.extents[g.layers[i].extent].size) {
                return fail("a slot lies outside its extent");
            }
        }
        for (size_t k = 0; k < g.after_kv.size(); ++k) {
            if (!g.after_kv[k].admitted) {
                continue;
            }
            if (!f.after_kv[k].admitted || g.after_kv[k].tlsf != f.after_kv[k].tlsf ||
                g.after_kv[k].offset != f.after_kv[k].offset) {
                return fail("a term moved or was added");
            }
            bool layer_device = false;
            for (size_t i = 0; i < g.layers.size(); ++i) {
                layer_device = layer_device || (g.layers[i].layer == r.after_kv[k].layer && g.layers[i].device);
            }
            if (!layer_device) {
                return fail("a term is admitted for a host layer");
            }
        }
        for (size_t h : carved_heads) {
            if (std::find(g.refused_heads.begin(), g.refused_heads.end(), h) != g.refused_heads.end()) {
                continue;
            }
            const auto & tg = geo.tlsfs[g.heads[h].tlsf];
            if (!(r.head_slots[h].names_weight ? tg.takes_weight_named : tg.takes_kv)) {
                return fail("a head is on a TLSF its route does not admit");
            }
        }
        std::set<size_t> lost_slots, lost_heads, lost_terms;
        for (const elem & e : els) {
            if (hit(e.t, e.lo, e.hi)) {
                (e.kind == 0 ? lost_slots : e.kind == 1 ? lost_heads : lost_terms).insert(e.idx);
            }
        }
        const bool any_lost = !lost_slots.empty() || !lost_heads.empty() || !lost_terms.empty();
        if (any_lost) {
            ++lost;
        } else {
            ++identity;
        }
        multi += lost_slots.size() + lost_heads.size() + lost_terms.size() > 1 ? 1 : 0;
        layer_and_head += !lost_slots.empty() && !lost_heads.empty() ? 1 : 0;
        head_lost += lost_heads.empty() ? 0 : 1;
        if (lost_heads.empty()) {
            if (!g.fits) {
                return fail("no head was overlapped but the re-fit refused");
            }
            for (size_t i = 0; i < f.layers.size(); ++i) {
                const bool want = f.layers[i].device && !lost_slots.count(i);
                if (g.layers[i].device != want) {
                    return fail("the device layers are not the plan's minus the overlapped slots");
                }
                if (f.layers[i].device && !g.layers[i].device && g.layers[i].cause != ggml_sycl::KV_DEMOTE_CAPACITY) {
                    return fail("a lost slot's layer is not demoted for capacity");
                }
                if (!f.layers[i].device && g.layers[i].cause != f.layers[i].cause) {
                    return fail("a host layer's cause changed");
                }
            }
            for (size_t h = 0; h < g.heads.size(); ++h) {
                if (g.heads[h].tlsf != f.heads[h].tlsf || g.heads[h].offset != f.heads[h].offset) {
                    return fail("a head moved with no head overlapped");
                }
            }
            for (size_t k = 0; k < g.after_kv.size(); ++k) {
                bool layer_device = false;
                for (size_t i = 0; i < f.layers.size(); ++i) {
                    layer_device = layer_device || (f.layers[i].layer == r.after_kv[k].layer && g.layers[i].device);
                }
                const bool want = f.after_kv[k].admitted && !lost_terms.count(k) && layer_device;
                if (g.after_kv[k].admitted != want) {
                    return fail("the admitted terms are not the plan's minus the overlapped and the demoted layers'");
                }
                term_drop += f.after_kv[k].admitted && !want ? 1 : 0;
            }
            if (!any_lost) {
                if (!same_assignment(g, f) || g.carve_order.size() != f.carve_order.size()) {
                    return fail("with nothing overlapped the re-fit is not the plan");
                }
                for (size_t o = 0; o < f.carve_order.size(); ++o) {
                    if (g.carve_order[o].index != f.carve_order[o].index) {
                        return fail("with nothing overlapped an op's index changed");
                    }
                }
            }
        } else {
            std::vector<size_t> extra;
            for (size_t i = 0; i < f.layers.size(); ++i) {
                if (f.layers[i].device && !g.layers[i].device) {
                    if (lost_slots.count(i)) {
                        if (g.layers[i].cause != ggml_sycl::KV_DEMOTE_CAPACITY &&
                            g.layers[i].cause != ggml_sycl::KV_DEMOTE_HEAD_SLOT) {
                            return fail("a lost slot's layer has no demotion cause");
                        }
                    } else {
                        extra.push_back(i);
                    }
                } else if (lost_slots.count(i)) {
                    return fail("an overlapped slot was kept");
                }
            }
            extra_dem += extra.empty() ? 0 : 1;
            // The demotion order over the plan's slots: full attention highest first, then SWA.
            std::vector<size_t> order;
            for (int group = ggml_sycl::KV_SLOT_FULL; group <= ggml_sycl::KV_SLOT_SWA; ++group) {
                for (size_t i = f.layers.size(); i-- > 0;) {
                    const bool full = (f.layers[i].layer % 2) == 0;
                    const bool forced =
                        std::find(r.forced_host.begin(), r.forced_host.end(), f.layers[i].layer) != r.forced_host.end();
                    if ((group == ggml_sycl::KV_SLOT_FULL) == full && !forced) {
                        order.push_back(i);
                    }
                }
            }
            const std::set<size_t> extras(extra.begin(), extra.end());
            size_t                 seen   = 0;
            bool                   broken = false;
            for (size_t i : order) {
                if (!f.layers[i].device || lost_slots.count(i)) {
                    continue;
                }
                if (extras.count(i)) {
                    if (broken) {
                        return fail("the extra demotions are not a prefix of the demotion order");
                    }
                    ++seen;
                } else {
                    broken = true;
                }
            }
            if (seen != extras.size()) {
                return fail("an extra demotion is outside the demotion order");
            }
            for (size_t i : extra) {
                if (g.layers[i].cause != ggml_sycl::KV_DEMOTE_HEAD_SLOT) {
                    return fail("an extra demotion is not for the head slot");
                }
            }
            for (size_t h : carved_heads) {
                if (lost_heads.count(h)) {
                    continue;
                }
                if (std::find(g.refused_heads.begin(), g.refused_heads.end(), h) != g.refused_heads.end()) {
                    return fail("a head that was not overlapped was refused");
                }
                if (g.heads[h].tlsf != f.heads[h].tlsf || g.heads[h].offset != f.heads[h].offset) {
                    return fail("a head that was not overlapped moved");
                }
            }
            if (!g.fits) {
                ++head_refused;
                if (g.refused_heads.empty()) {
                    return fail("a refusal names no head");
                }
                for (size_t h : g.refused_heads) {
                    if (!lost_heads.count(h)) {
                        return fail("a refused head was not overlapped");
                    }
                }
                for (size_t i = 0; i < f.layers.size(); ++i) {
                    const bool forced =
                        std::find(r.forced_host.begin(), r.forced_host.end(), f.layers[i].layer) != r.forced_host.end();
                    if (g.layers[i].device && !forced) {
                        return fail("a head was refused with layers left to demote");
                    }
                }
            }
        }
        if (g.fits) {
            krt::device_model d = base;
            if (!d.replay(g)) {
                return fail("the re-fit does not carve at its offsets");
            }
            std::vector<std::pair<size_t, size_t>> rg;  // tlsf-tagged [lo, hi)
            auto                                   tag = [](size_t t, size_t o) {
                return t * (1ull << 40) + o;
            };
            for (const auto & e : g.extents) {
                rg.push_back({ tag(e.tlsf, e.offset), tag(e.tlsf, e.offset + e.size) });
            }
            for (size_t h : carved_heads) {
                if (std::find(g.refused_heads.begin(), g.refused_heads.end(), h) != g.refused_heads.end()) {
                    continue;
                }
                if (g.heads[h].size != f.heads[h].size) {
                    return fail("a head changed size");
                }
                // A head lies inside the owned ranges.
                auto ranges = owned[g.heads[h].tlsf];
                std::sort(ranges.begin(), ranges.end());
                const size_t lo = g.heads[h].offset;
                const size_t hi = lo + g.heads[h].size;
                size_t       at = lo;
                bool         in = false;
                for (const auto & range : ranges) {
                    if (range.first > at) {
                        break;
                    }
                    if (range.second > at) {
                        at = range.second;
                    }
                    if (at >= hi) {
                        in = true;
                        break;
                    }
                }
                if (!in) {
                    return fail("a head lies outside the owned ranges");
                }
                rg.push_back({ tag(g.heads[h].tlsf, lo), tag(g.heads[h].tlsf, hi) });
            }
            std::sort(rg.begin(), rg.end());
            for (size_t i = 1; i < rg.size(); ++i) {
                if (rg[i - 1].second > rg[i].first) {
                    return fail("two placements overlap");
                }
            }
            for (size_t k = 0; k < g.after_kv.size(); ++k) {
                if (!g.after_kv[k].admitted) {
                    continue;
                }
                const size_t lo = tag(g.after_kv[k].tlsf, g.after_kv[k].offset);
                const size_t hi = lo + g.after_kv[k].size;
                for (const auto & x : rg) {
                    if (lo < x.second && x.first < hi) {
                        return fail("an admitted term overlaps a placement");
                    }
                }
            }
        }
    }
    std::fprintf(stderr,
                 "refit fuzz: placed=%zu identity=%zu lost=%zu multi=%zu layer+head=%zu head_lost=%zu "
                 "extra_dem=%zu head_refused=%zu terms=%zu term_drop=%zu holes=%zu superseded=%zu\n",
                 placed, identity, lost, multi, layer_and_head, head_lost, extra_dem, head_refused, terms, term_drop,
                 with_holes, with_super);
    CHECK(identity > 100 && lost > 200 && multi > 100 && layer_and_head > 20 && head_lost > 50 && extra_dem > 20 &&
              head_refused > 0 && terms > 500 && term_drop > 50 && with_holes > 20,
          "fuzz: the generator exercises every arm");
    return 0;
}

// A hand-made plan of head slots at the given places, for the cases that displace every
// head: only its heads and their carve ops matter to the re-fit.
struct head_site {
    size_t tlsf;
    size_t offset;
    size_t size;
};

static kv_region_fit_result head_plan(size_t n_tlsf, const std::vector<head_site> & sites) {
    kv_region_fit_result plan;
    plan.fits = true;
    plan.yield_prefix.assign(n_tlsf, 0);
    plan.tlsf_free.assign(n_tlsf, 0);
    for (size_t h = 0; h < sites.size(); ++h) {
        kv_head_placement hp;
        hp.head   = h;
        hp.tlsf   = sites[h].tlsf;
        hp.offset = sites[h].offset;
        hp.size   = sites[h].size;
        plan.heads.push_back(hp);
        kv_carve_op op;
        op.kind   = ggml_sycl::KV_CARVE_HEAD;
        op.index  = h;
        op.tlsf   = sites[h].tlsf;
        op.offset = sites[h].offset;
        op.size   = sites[h].size;
        op.demand = sites[h].size;
        plan.carve_order.push_back(op);
    }
    return plan;
}

// A zone whose free room is a chain of holes between 8 MiB walls, with the top gap under a
// 1 MiB context block; every hole is the owned range of a re-fit.  Returns the holes.
struct hole {
    size_t t;
    size_t lo;
    size_t hi;
};

static std::vector<hole> holes_zone(krt::zone_model & z, size_t t, const std::vector<size_t> & sizes, size_t top_gap) {
    z.context(MiB);
    std::vector<size_t> offs;
    for (size_t sz : sizes) {
        z.weight(8 * MiB);
        offs.push_back(z.weight(sz));
    }
    z.weight(8 * MiB);  // a wall between the last hole and the top gap
    for (size_t i = 0; i < sizes.size(); ++i) {
        z.free(offs[i]);
    }
    std::vector<hole> out;
    for (size_t i = 0; i < sizes.size(); ++i) {
        z.own(offs[i], sizes[i]);
        out.push_back({ t, offs[i], offs[i] + sizes[i] });
    }
    if (top_gap != 0) {
        const size_t lo = z.anchor() - top_gap;
        z.own(lo, top_gap);
        out.push_back({ t, lo, lo + top_gap });
    }
    return out;
}

static size_t holes_zone_size(const std::vector<size_t> & sizes, size_t top_gap) {
    size_t total = MiB + top_gap + 8 * MiB;
    for (size_t sz : sizes) {
        total += 8 * MiB + sz;
    }
    return total;
}

// A displaced head is re-placed by best fit over the room the survivors leave: the
// smallest span that holds it, the lowest TLSF and offset at a tie, carved at the span's
// top.  Heads of one route, each displaced, in zones of 1 to 3 holes each; the oracle
// walks the leftover spans for each head in turn and takes the minimum, and the re-fit must
// have put the head exactly there (a worst-fit or first-fit pick differs in most seeds).
static int case_i16_refit_best_fit_over_leftover_spans() {
    size_t exact = 0;
    size_t two   = 0;
    for (uint64_t seed = 1; seed <= 500; ++seed) {
        lcg               rng(seed);
        krt::device_model dev;
        std::vector<hole> spans;
        const uint32_t    n_tlsf = 1 + rng.next(2);
        for (uint32_t t = 0; t < n_tlsf; ++t) {
            std::vector<size_t> sizes;
            for (uint32_t i = 1 + rng.next(3); i > 0; --i) {
                sizes.push_back((4 + rng.next(37)) * MiB);
            }
            const size_t top = rng.next(2) ? (4 + rng.next(37)) * MiB : 0;
            dev.tlsfs.emplace_back(holes_zone_size(sizes, top));
            dev.tlsfs.back().takes_kv = t == 0 || rng.next(2);
            for (const hole & h : holes_zone(dev.tlsfs.back(), t, sizes, top)) {
                spans.push_back(h);
            }
        }
        kv_region_request      r;
        std::vector<head_site> sites;
        for (uint32_t h = 1 + rng.next(3); h > 0; --h) {
            const size_t size = (2 + rng.next(30)) * MiB;
            r.head_slots.push_back(head_slot("h", (uint32_t) r.head_slots.size(), size));
            sites.push_back({ 0, 0, size });  // planned inside the first wall, which no range owns
        }
        const kv_region_fit_result plan = head_plan(n_tlsf, sites);
        kv_region_request          re   = r;
        re.commit_plan                  = &plan;
        const kv_region_fit_result g    = kv_region_fit(dev.snapshot(), re);
        std::vector<size_t>        refused;
        for (size_t h = 0; h < r.head_slots.size(); ++h) {
            const size_t size = sites[h].size;
            size_t       pick = SIZE_MAX;
            for (size_t k = 0; k < spans.size(); ++k) {
                if (!dev.tlsfs[spans[k].t].takes_kv || spans[k].hi - spans[k].lo < size) {
                    continue;
                }
                if (pick == SIZE_MAX || spans[k].hi - spans[k].lo < spans[pick].hi - spans[pick].lo ||
                    (spans[k].hi - spans[k].lo == spans[pick].hi - spans[pick].lo &&
                     (spans[k].t < spans[pick].t || (spans[k].t == spans[pick].t && spans[k].lo < spans[pick].lo)))) {
                    pick = k;
                }
            }
            if (pick == SIZE_MAX) {
                refused.push_back(h);
                continue;
            }
            const size_t at = spans[pick].hi - size;
            if (g.heads[h].tlsf != spans[pick].t || g.heads[h].offset != at) {
                std::fprintf(stderr, "best fit seed %llu head %zu\n", (unsigned long long) seed, h);
                CHECK(false, "best fit: the head is not in the smallest span that holds it");
            }
            ++exact;
            spans[pick].hi = at;
            if (spans[pick].lo == spans[pick].hi) {
                spans.erase(spans.begin() + (long) pick);
            }
        }
        CHECK(g.refused_heads == refused, "best fit: and a head no span holds is refused, no other");
        CHECK(g.fits == refused.empty(), "best fit: fits means every head was placed");
        two += r.head_slots.size() > 1 ? 1 : 0;
        if (g.fits) {
            krt::device_model d = dev;
            CHECK(d.replay(g), "best fit: and the heads carve at their offsets");
        }
    }
    CHECK(exact > 300 && two > 100, "best fit: the generator places many heads");
    return 0;
}

// The re-placement obeys the head's route.  A head that names WEIGHT is displaced; the
// tightest leftover span is on the TLSF that takes only KV, and the roomier one on the TLSF
// that takes WEIGHT-naming slots.  Best fit over every TLSF would take the tight one.
static int case_i17_refit_replaces_by_route() {
    krt::device_model dev;
    dev.tlsfs.emplace_back(holes_zone_size({ 25 * MiB }, 0));
    dev.tlsfs[0].takes_weight_named = false;
    holes_zone(dev.tlsfs[0], 0, { 25 * MiB }, 0);
    dev.tlsfs.emplace_back(holes_zone_size({ 60 * MiB }, 0));
    holes_zone(dev.tlsfs[1], 1, { 60 * MiB }, 0);
    kv_region_request r;
    r.head_slots.push_back(head_slot("w", 0, 20 * MiB, /*names_weight=*/true));
    const kv_region_fit_result plan = head_plan(2, {
                                                       { 1, 0, 20 * MiB }
    });
    kv_region_request          re   = r;
    re.commit_plan                  = &plan;
    const kv_region_fit_result g    = kv_region_fit(dev.snapshot(), re);
    CHECK(g.fits && g.refused_heads.empty(), "route: the head is placed");
    CHECK_EQ(g.heads[0].tlsf, 1, "route: on the TLSF that takes WEIGHT-naming slots, not the tighter one");
    // The same head naming KV takes the tighter span on the KV-only TLSF.
    kv_region_request kv         = r;
    kv.head_slots[0]             = head_slot("w", 0, 20 * MiB, /*names_weight=*/false);
    kv.commit_plan               = &plan;
    const kv_region_fit_result k = kv_region_fit(dev.snapshot(), kv);
    CHECK(k.fits && k.heads[0].tlsf == 0, "route: control: a KV head takes the tightest span");
    return 0;
}

// The head phase is up to three greedy attempts: the request order with the tightest room,
// the constrained-heads-first order with the tightest room, and the request order with the
// first TLSF that has room in each tier.  An oracle for zones whose rooms are a number each:
// a top gap (tier 2) and, on some TLSFs, a hole between two walls (tier 3).  The fit must
// place the heads exactly when one attempt does, take the first attempt that does, and
// assign each head to the TLSF that attempt chose, so the attempt order and the tier rule
// of the third attempt are both pinned, not only whether the heads fit.
static int case_i15_head_attempts_oracle() {
    struct room {
        size_t tlsf;
        int    tier;
        size_t left;
    };

    size_t refused_request = 0;
    size_t rescued         = 0;
    size_t order_differs   = 0;  // attempts 2 and 3 both place every head, differently
    size_t tier_differs    = 0;  // attempt 3 wins and comparing the TLSF before the tier would not agree
    for (uint64_t seed = 1; seed <= 40000; ++seed) {
        lcg               rng(seed);
        krt::device_model dev;
        const uint32_t    n = 2 + rng.next(3);
        std::vector<bool> kv(n), weight(n);
        std::vector<room> rooms;
        for (uint32_t t = 0; t < n; ++t) {
            const size_t gap       = (3 + rng.next(24)) * MiB;
            const bool   has_hole  = rng.next(2) != 0;
            const size_t hole_size = (3 + rng.next(20)) * MiB;
            dev.tlsfs.emplace_back(16 * MiB + (has_hole ? 16 * MiB + hole_size : 0) + MiB + gap);
            auto & z             = dev.tlsfs.back();
            z.takes_kv           = rng.next(3) != 0;
            z.takes_weight_named = rng.next(2) != 0;
            z.context(16 * MiB);
            if (has_hole) {
                z.weight(8 * MiB);
                const size_t h = z.weight(hole_size);
                z.weight(8 * MiB);
                z.free(h);
                rooms.push_back({ t, 3, hole_size });
            }
            rooms.push_back({ t, 2, MiB + gap });
            kv[t]     = z.takes_kv;
            weight[t] = z.takes_weight_named;
        }
        kv_region_request r;
        for (uint32_t h = 3 + rng.next(3); h > 0; --h) {
            r.head_slots.push_back(
                head_slot("h", (uint32_t) r.head_slots.size(), (2 + rng.next(14)) * MiB, rng.next(2) != 0));
        }

        // One attempt places the heads in `order`, each in the best room: the lowest tier,
        // then the smallest room, or with `by_tlsf` then the lowest TLSF.  `ignore_tier`
        // compares the TLSF first, which the fit must not do.
        struct outcome {
            std::vector<size_t> refused;
            std::vector<size_t> where;
        };

        auto attempt = [&](const std::vector<size_t> & order, bool by_tlsf, bool ignore_tier) {
            std::vector<room> left = rooms;
            outcome           out;
            out.where.assign(r.head_slots.size(), SIZE_MAX);
            for (size_t h : order) {
                const size_t need = r.head_slots[h].size;
                size_t       pick = SIZE_MAX;
                for (size_t i = 0; i < left.size(); ++i) {
                    const room & c = left[i];
                    if (!(r.head_slots[h].names_weight ? weight[c.tlsf] : kv[c.tlsf]) || c.left < need) {
                        continue;
                    }
                    bool better = pick == SIZE_MAX;
                    if (!better) {
                        const room & b = left[pick];
                        if (ignore_tier && c.tlsf != b.tlsf) {
                            better = c.tlsf < b.tlsf;
                        } else if (c.tier != b.tier) {
                            better = c.tier < b.tier;
                        } else if (by_tlsf && c.tlsf != b.tlsf) {
                            better = c.tlsf < b.tlsf;
                        } else {
                            better = c.left < b.left;
                        }
                    }
                    if (better) {
                        pick = i;
                    }
                }
                if (pick == SIZE_MAX) {
                    out.refused.push_back(h);
                } else {
                    out.where[h] = left[pick].tlsf;
                    left[pick].left -= need;
                }
            }
            std::sort(out.refused.begin(), out.refused.end());
            return out;
        };
        std::vector<size_t> request(r.head_slots.size());
        for (size_t h = 0; h < request.size(); ++h) {
            request[h] = h;
        }
        size_t admissible[2] = { 0, 0 };
        for (size_t t = 0; t < n; ++t) {
            admissible[0] += kv[t] ? 1 : 0;
            admissible[1] += weight[t] ? 1 : 0;
        }
        std::vector<size_t> constrained = request;
        std::stable_sort(constrained.begin(), constrained.end(), [&](size_t a, size_t b) {
            return admissible[r.head_slots[a].names_weight ? 1 : 0] < admissible[r.head_slots[b].names_weight ? 1 : 0];
        });
        const outcome              one   = attempt(request, false, false);
        const outcome              two   = attempt(constrained, false, false);
        const outcome              three = attempt(request, true, false);
        const outcome              win   = one.refused.empty() ? one : two.refused.empty() ? two : three;
        const bool                 want  = win.refused.empty();
        const kv_region_fit_result f     = kv_region_fit(dev.snapshot(), r);
        if (f.fits != want) {
            std::fprintf(stderr, "head attempts seed %llu\n", (unsigned long long) seed);
            CHECK(false, "head attempts: the fit places the heads exactly when one of the three attempts does");
        }
        if (!f.fits) {
            CHECK(f.refused_heads == one.refused, "head attempts: a refusal names the heads the request order refused");
        } else {
            for (size_t h = 0; h < r.head_slots.size(); ++h) {
                if (f.heads[h].tlsf != win.where[h]) {
                    std::fprintf(stderr, "head attempts seed %llu head %zu\n", (unsigned long long) seed, h);
                    CHECK(false, "head attempts: each head is on the TLSF of the first attempt that places them all");
                }
            }
        }
        if (!one.refused.empty()) {
            ++refused_request;
            rescued += f.fits ? 1 : 0;
            if (two.refused.empty() && three.refused.empty() && two.where != three.where) {
                ++order_differs;
            }
            if (two.refused.empty() == false && three.refused.empty() &&
                attempt(request, true, true).where != three.where) {
                ++tier_differs;
            }
        }
        if (f.fits) {
            krt::device_model d = dev;
            CHECK(d.replay(f), "head attempts: the heads carve at the fit's offsets");
        }
    }
    std::fprintf(stderr, "head attempts: refused_request=%zu rescued=%zu order_differs=%zu tier_differs=%zu\n",
                 refused_request, rescued, order_differs, tier_differs);
    CHECK(refused_request > 50 && rescued > 20, "head attempts: the generator makes the request order refuse");
    CHECK(order_differs > 10, "head attempts: the generator makes attempts 2 and 3 place the heads differently");
    CHECK(tier_differs > 5, "head attempts: the generator makes the TLSF-before-tier reading differ in attempt 3");
    return 0;
}

// The two things the oracle above pins at random, as hand-made zones.  Each TLSF is a top
// gap of `gap` + 1 MiB (tier 2) and optionally a `hole` MiB hole between two walls (tier 3).
struct attempts_tlsf {
    size_t gap;
    size_t hole;  // 0: none
    bool   kv;
    bool   weight;
};

static krt::device_model attempts_zone(const std::vector<attempts_tlsf> & tlsfs) {
    krt::device_model dev;
    for (const attempts_tlsf & s : tlsfs) {
        dev.tlsfs.emplace_back(16 * MiB + (s.hole != 0 ? 16 * MiB + s.hole * MiB : 0) + MiB + s.gap * MiB);
        auto & z             = dev.tlsfs.back();
        z.takes_kv           = s.kv;
        z.takes_weight_named = s.weight;
        z.context(16 * MiB);
        if (s.hole != 0) {
            z.weight(8 * MiB);
            const size_t h = z.weight(s.hole * MiB);
            z.weight(8 * MiB);
            z.free(h);
        }
    }
    return dev;
}

static int case_i21_head_attempts_order_and_tiers() {
    // The request order with the tightest room refuses, and attempts 2 and 3 both place
    // both heads, on different TLSFs.  T1 alone takes the weight head, so the constrained
    // order puts it first: it takes T1 and the KV head the tightest of T0 (40) and T2 (25),
    // which is T2.  The request order with the first TLSF puts the KV head on T0.  Attempt 1
    // gives the KV head T1 (the tightest room, 20) and leaves the weight head none.
    krt::device_model dev = attempts_zone({
        { 39, 0, true, false },
        { 19, 0, true, true  },
        { 24, 0, true, false },
    });
    kv_region_request r;
    r.head_slots.push_back(head_slot("kv", 0, 10 * MiB, /*names_weight=*/false));
    r.head_slots.push_back(head_slot("w", 1, 15 * MiB, /*names_weight=*/true));
    kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits, "attempt order: a later attempt places both heads");
    CHECK_EQ(f.heads[1].tlsf, 1, "attempt order: the weight head is on the only TLSF that takes it");
    CHECK_EQ(f.heads[0].tlsf, 2, "attempt order: the constrained-first attempt wins over the first-TLSF one");
    CHECK(dev.replay(f), "attempt order: the heads carve at the fit's offsets");

    // Only the request order with the first TLSF places these five weight heads (the
    // admissible TLSFs are equal, so the constrained order is the request order).  Its tier
    // rule decides head 0: T0 offers a 14 MiB hole (tier 3) and a 13 MiB gap (tier 2), T1 a
    // 22 MiB gap (tier 2).  The 14 MiB head fits the hole and T1's gap: the tier outranks the
    // TLSF, so it goes to T1's gap.
    krt::device_model tier = attempts_zone({
        { 12, 14, true, true },
        { 21, 0,  true, true },
    });
    kv_region_request w;
    for (size_t sz : { 14, 3, 8, 14, 7 }) {
        w.head_slots.push_back(head_slot("w", (uint32_t) w.head_slots.size(), sz * MiB, /*names_weight=*/true));
    }
    f = kv_region_fit(tier.snapshot(), w);
    CHECK(f.fits, "tier rule: the first-TLSF attempt places all five heads");
    CHECK_EQ(f.heads[0].tlsf, 1, "tier rule: a tier-2 gap on a later TLSF beats a tier-3 hole on the first");
    CHECK_EQ(f.heads[1].tlsf, 0, "tier rule: the 3 MiB head takes the first TLSF's gap");
    CHECK_EQ(f.heads[3].tlsf, 0, "tier rule: and the second 14 MiB head the hole nothing else could take");
    CHECK(tier.replay(f), "tier rule: the heads carve at the fit's offsets");
    return 0;
}

#if defined(__unix__) || defined(__APPLE__)
struct child_result {
    bool        aborted = false;  // ended in SIGABRT
    std::string err;              // what it wrote to stderr
};

// Runs `fn` in a child process with its stderr piped back.
template <class F> static child_result run_child(F fn) {
    std::fflush(nullptr);
    int fds[2];
    if (pipe(fds) != 0) {
        return {};
    }
    const pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        if (dup2(fds[1], 2) < 0) {
            _exit(2);
        }
        fn();
        _exit(0);
    }
    close(fds[1]);
    child_result out;
    char         buf[512];
    ssize_t      n = 0;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) {
        out.err.append(buf, (size_t) n);
    }
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    out.aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
    return out;
}

// Whether the child ended in SIGABRT through the fit's named misuse abort: stderr carries
// "<file>:<line>: [KV-FIT-MISUSE]" and names `detail`.  A bare SIGABRT is not enough: a
// checked vector read (-D_GLIBCXX_ASSERTIONS) ends the same way when the guard that should
// have fired is gone, and a weakened count check can be caught by the next check instead,
// which names something else.
static bool child_misuses(const child_result & c, const char * detail) {
    const size_t at = c.err.find(": [KV-FIT-MISUSE] ");
    if (!c.aborted || at == std::string::npos || at == 0 || c.err[at - 1] < '0' || c.err[at - 1] > '9' ||
        c.err.find(detail, at) == std::string::npos) {
        return false;
    }
    size_t digits = at;
    while (digits > 0 && c.err[digits - 1] >= '0' && c.err[digits - 1] <= '9') {
        --digits;
    }
    return digits > 1 && c.err[digits - 1] == ':' && c.err.find(".cpp:") != std::string::npos;
}

static void record_misuse(const char * file, int line, const char * detail) {
    std::fprintf(stderr, "HANDLER %s:%d %s\n", file, line, detail);
}
#endif

// A plan that does not answer the request is misuse, not "does not fit": the re-fit aborts
// through the named [KV-FIT-MISUSE] (with a file:line) instead of reading past the
// request's vectors.  Each arm is a plan or a request that differs from the one the
// control passes, in the direction of "more" as well as "fewer".
static int case_i18_refit_misuse_aborts() {
#if defined(__unix__) || defined(__APPLE__)
    kv_region_request r = layers_request(iota_layers(0, 2), 100 * MiB);
    r.head_slots.push_back(head_slot("ring", 0, 10 * MiB));
    r.after_kv.push_back({ 0, 4 * MiB });
    krt::device_model          dev  = gap_zone(500 * MiB);
    const kv_region_fit_result plan = kv_region_fit(dev.snapshot(), r);
    CHECK(plan.fits && !plan.extents.empty() && plan.after_kv[0].admitted, "misuse: the plan");
    krt::device_model before = gap_zone(500 * MiB);
    for (const auto & op : plan.carve_order) {
        before.tlsfs[op.tlsf].own(op.offset, op.size);
    }
    const auto geo = before.snapshot();
    auto       run = [&](const kv_region_request & request, const kv_region_fit_result & p) {
        kv_region_request re = request;
        re.commit_plan       = &p;
        return run_child([&] { (void) kv_region_fit(geo, re); });
    };
    const child_result control = run(r, plan);
    CHECK(!control.aborted && control.err.empty(), "misuse: control: the request the plan answered does not abort");

    // The request differs from the plan's.
    kv_region_request fewer_heads = r;
    fewer_heads.head_slots.clear();
    CHECK(child_misuses(run(fewer_heads, plan), "other layers, head slots or after-KV terms"),
          "misuse: fewer head slots abort");
    kv_region_request more_heads = r;
    more_heads.head_slots.push_back(head_slot("ring", 1, 10 * MiB));
    CHECK(child_misuses(run(more_heads, plan), "other layers, head slots or after-KV terms"),
          "misuse: more head slots abort");
    kv_region_request fewer_terms = r;
    fewer_terms.after_kv.clear();
    CHECK(child_misuses(run(fewer_terms, plan), "other layers, head slots or after-KV terms"),
          "misuse: fewer after-KV terms abort");
    kv_region_request more_terms = r;
    more_terms.after_kv.push_back({ 1, 4 * MiB });
    CHECK(child_misuses(run(more_terms, plan), "other layers, head slots or after-KV terms"),
          "misuse: more after-KV terms abort");
    kv_region_request other_layers = r;
    other_layers.layers[1].layer   = 7;
    CHECK(child_misuses(run(other_layers, plan), "a plan layer does not match"), "misuse: another layer id aborts");
    kv_region_request fewer_layers = r;
    fewer_layers.layers.pop_back();
    CHECK(child_misuses(run(fewer_layers, plan), "other layers, head slots or after-KV terms"),
          "misuse: fewer layers abort");
    kv_region_request more_layers = layers_request(iota_layers(0, 3), 100 * MiB);
    more_layers.head_slots        = r.head_slots;
    more_layers.after_kv          = r.after_kv;
    CHECK(child_misuses(run(more_layers, plan), "other layers, head slots or after-KV terms"),
          "misuse: more layers abort");

    // The plan is not a plan of this request or this geometry.
    kv_region_fit_result bad_extent = plan;
    bad_extent.layers[0].extent     = bad_extent.extents.size();
    CHECK(child_misuses(run(r, bad_extent), "a plan layer does not match"),
          "misuse: a layer's extent index past the plan's extents aborts");
    kv_region_fit_result bad_extent_tlsf = plan;
    bad_extent_tlsf.extents[0].tlsf      = 5;
    CHECK(child_misuses(run(r, bad_extent_tlsf), "a plan extent names a TLSF"),
          "misuse: an extent on a TLSF the geometry lacks aborts");
    kv_region_fit_result bad_term_tlsf = plan;
    bad_term_tlsf.after_kv[0].tlsf     = 5;
    CHECK(child_misuses(run(r, bad_term_tlsf), "an after-KV term names a TLSF"),
          "misuse: an admitted term on a TLSF the geometry lacks aborts");
    kv_region_fit_result other_geometry = plan;
    other_geometry.yield_prefix.push_back(0);
    CHECK(child_misuses(run(r, other_geometry), "another TLSF count"),
          "misuse: a plan of a geometry with another TLSF count aborts");
    for (size_t o = 0; o < plan.carve_order.size(); ++o) {
        kv_region_fit_result bad_index = plan;
        bad_index.carve_order[o].index = 99;
        CHECK(child_misuses(run(r, bad_index), "a plan carve op names"),
              "misuse: a carve op past its head, extent or term table aborts");
        kv_region_fit_result bad_tlsf = plan;
        bad_tlsf.carve_order[o].tlsf  = 5;
        CHECK(child_misuses(run(r, bad_tlsf), "a plan carve op names"),
              "misuse: a carve op on a TLSF the geometry lacks aborts");
    }

    // A handler is the backend's way in (L4 installs GGML_ABORT here): it sees the file, the
    // line and the detail, and the fit still stops when it returns.
    const child_result handled = run_child([&] {
        ggml_sycl::kv_fit_misuse_handler().store(record_misuse);
        kv_region_request re = fewer_heads;
        re.commit_plan       = &plan;
        (void) kv_region_fit(geo, re);
    });
    CHECK(handled.aborted && handled.err.find("HANDLER ") != std::string::npos &&
              handled.err.find(".cpp:") != std::string::npos &&
              handled.err.find("[KV-FIT-MISUSE]") == std::string::npos,
          "misuse: an installed handler is called with the site, then the fit aborts");
    return 0;
#else
    std::fprintf(stderr, "SKIP: misuse aborts need fork\n");
    return LLAMA_TEST_EXIT_SKIP;
#endif
}

// A carve through the real allocate_at leaves the allocator as it found it when it fails,
// so a negative case can be followed by a legitimate carve.
static int case_i19_allocate_at_is_atomic() {
    krt::device_model dev    = gap_zone(100 * MiB);
    krt::zone_model & z      = dev.tlsfs[0];
    const size_t      top    = z.anchor();
    const auto        before = z.fingerprint();
    CHECK(z.invariants(), "atomic: the zone starts well formed");
    auto carve = [&](size_t offset, size_t size, size_t demand) {
        kv_carve_op op;
        op.kind   = ggml_sycl::KV_CARVE_EXTENT;
        op.tlsf   = 0;
        op.offset = offset;
        op.size   = size;
        op.demand = demand;
        return z.carve(op);
    };
    CHECK(!carve(top - 10 * MiB, 20 * MiB, 20 * MiB), "atomic: a carve over an allocated block fails");
    CHECK(z.fingerprint() == before && z.invariants(), "atomic: and changes nothing");
    CHECK(!carve(top - 40 * MiB, 10 * MiB + 100, 10 * MiB + 100),
          "atomic: a carve whose end is off the allocator's grain fails");
    CHECK(z.fingerprint() == before && z.invariants(), "atomic: and the plug it allocated is freed");
    CHECK(!carve(top - 40 * MiB, 10 * MiB, 20 * MiB), "atomic: a carve that lands elsewhere than asked fails");
    CHECK(z.fingerprint() == before && z.invariants(), "atomic: and neither the block nor the plug is left");
    CHECK(carve(top - 100 * MiB, 100 * MiB, 100 * MiB), "atomic: the whole gap is still carvable after the failures");
    return 0;
}

// An optional tenant counts as room only where a yield could use it (the L3 r2 review
// I-2): here nothing carvable holds 100 MiB, so the layer demotes and the room the
// fit reports is the 21 MiB gap plus the 50 MiB of the hole above its pending range.
static int case_i10_opt_room_needs_a_carvable_span() {
    krt::device_model dev;
    dev.tlsfs.emplace_back(MiB + 16 * MiB + 40 * MiB + 100 * MiB + 60 * MiB + 30 * MiB + 20 * MiB);
    krt::zone_model & z = dev.tlsfs[0];
    z.context(16 * MiB);
    z.weight(40 * MiB);
    const size_t opt  = z.optional_tenant(100 * MiB);
    const size_t hole = z.weight(60 * MiB);
    z.weight(30 * MiB);
    z.free(hole);
    z.pend(opt + 100 * MiB, 10 * MiB);  // the bottom of the hole: the tenant's span now tops under it
    const kv_region_request    r = layers_request(iota_layers(0, 1), 100 * MiB);
    const kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits && device_layers(f) == 0, "opt room: no carvable room holds 100 MiB, so the layer demotes");
    CHECK_EQ(f.free_after_full_kv[0], (71ll - 100ll) * (long long) MiB,
             "opt room: the tenant under the pending range is not counted (21 + 50 - 100 MiB)");
    CHECK(f.buried_released.empty(), "opt room: and no yield is claimed for it");

    // The tenant's span tops at the FREE piece above it, not at the tenant: a pending
    // range at the top of that hole leaves the tenant and the hole both unreachable.
    krt::device_model above;
    above.tlsfs.emplace_back(MiB + 16 * MiB + 40 * MiB + 100 * MiB + 60 * MiB + 30 * MiB + 20 * MiB);
    krt::zone_model & u = above.tlsfs[0];
    u.context(16 * MiB);
    u.weight(40 * MiB);
    u.optional_tenant(100 * MiB);
    const size_t hole3 = u.weight(60 * MiB);
    u.weight(30 * MiB);
    u.free(hole3);
    u.pend(hole3 + 50 * MiB, 10 * MiB);
    const kv_region_fit_result t = kv_region_fit(above.snapshot(), r);
    CHECK(t.fits && device_layers(t) == 0, "opt room: a span topped by a non-carvable hole holds no layer");
    CHECK_EQ(t.free_after_full_kv[0], (21ll - 100ll) * (long long) MiB,
             "opt room: neither the tenant nor the hole under the range counts (only the 21 MiB gap)");

    // Control: without the range the tenant is reachable and counts, and a yield places the layer.
    krt::device_model open;
    open.tlsfs.emplace_back(MiB + 16 * MiB + 40 * MiB + 100 * MiB + 60 * MiB + 30 * MiB + 20 * MiB);
    krt::zone_model & w = open.tlsfs[0];
    w.context(16 * MiB);
    w.weight(40 * MiB);
    w.optional_tenant(100 * MiB);
    const size_t hole2 = w.weight(60 * MiB);
    w.weight(30 * MiB);
    w.free(hole2);
    const kv_region_fit_result g = kv_region_fit(open.snapshot(), r);
    CHECK(g.free_after_full_kv[0] > f.free_after_full_kv[0], "opt room: control: with no range the room is larger");
    return 0;
}

// An optional tenant a pending range covers is a hard barrier (still an allocated
// block): the free piece under it stays carvable.
static int case_i11_free_piece_under_a_cut_tenant() {
    krt::device_model dev;
    dev.tlsfs.emplace_back(MiB + 16 * MiB + 150 * MiB + 50 * MiB + 10 * MiB + 5 * MiB);
    krt::zone_model & z = dev.tlsfs[0];
    z.context(MiB);
    z.weight(16 * MiB);
    const size_t hole = z.weight(150 * MiB);
    const size_t opt  = z.optional_tenant(50 * MiB, false);
    z.weight(10 * MiB);
    z.free(hole);
    z.pend(opt + 10 * MiB, 5 * MiB);  // inside the tenant: it is a barrier whole, not a soft one
    const kv_region_request    r = layers_request(iota_layers(0, 1), 100 * MiB);
    const kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits && device_layers(f) == 1, "cut tenant: the hole under the tenant takes the layer");
    CHECK(dev.replay(f), "cut tenant: and the carve lands under the allocated tenant");
    return 0;
}

// A sub-slot hole a head slot already filled is not reported (the L3 review m-7).
static int case_i5_sub_slot_hole_after_heads() {
    krt::device_model dev;
    dev.tlsfs.emplace_back(MiB + (10 + 33 + 10 + 33 + 10 + 20) * MiB);
    krt::zone_model & z = dev.tlsfs[0];
    z.context(MiB);
    z.weight(10 * MiB);
    const size_t h0 = z.weight(33 * MiB);
    z.weight(10 * MiB);
    const size_t h1 = z.weight(33 * MiB);
    z.weight(10 * MiB);
    z.free(h0);
    z.free(h1);
    kv_region_request r = layers_request(iota_layers(0, 4), 128 * MiB);
    r.head_slots.push_back(head_slot("ring", 0, 33 * MiB));
    const kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
    CHECK(f.fits && device_layers(f) == 0, "sub-slot: a 20 MiB gap and two 33 MiB holes take no 128 MiB slot");
    CHECK_EQ(f.heads[0].offset, h0, "sub-slot: the head slot fills the lower hole");
    CHECK_EQ(f.sub_slot_holes.size(), 1, "sub-slot: only the hole the head slot left is reported");
    CHECK_EQ(f.sub_slot_holes[0].offset, h1, "sub-slot: it is the upper one");
    CHECK(dev.replay(f), "sub-slot: the head slot carves at the fit's offset");
    return 0;
}

// A re-fit result is an assignment only: none of the plan's own room, holes or reservations
// come with it, on the identity path and on the path that re-places a head.  The plan here
// carries both a superseded ring row and a sub-slot hole, so a result that kept either would
// differ from the empty vectors the header promises.
static int case_i20_refit_result_is_an_assignment_only() {
    auto zone = [] {
        krt::device_model dev;
        dev.tlsfs.emplace_back((8 + 33 + 16 + 130 + 60 + 1) * MiB);
        krt::zone_model & z = dev.tlsfs[0];
        z.context(MiB);
        const size_t row = z.context(60 * MiB);
        z.weight(8 * MiB);
        const size_t hole = z.weight(33 * MiB);
        z.weight(16 * MiB);
        z.free(hole);
        z.reserve(ggml_sycl::demand_scope::CONTEXT, 1, "ring", 0, row, 60 * MiB);
        return dev;
    };
    kv_region_request r = layers_request(iota_layers(0, 2), 100 * MiB);
    r.head_slots.push_back(head_slot("ring", 0, 80 * MiB));
    krt::device_model          dev  = zone();
    const kv_region_fit_result plan = kv_region_fit(dev.snapshot(), r);
    CHECK(plan.fits && plan.superseded.size() == 1 && !plan.sub_slot_holes.empty() && !plan.free_after_full_kv.empty(),
          "assignment only: the plan carries a superseded row, a sub-slot hole and its room");
    krt::device_model before = zone();
    for (const auto & op : plan.carve_order) {
        before.tlsfs[op.tlsf].own(op.offset, op.size);
    }
    kv_region_request re            = r;
    re.commit_plan                  = &plan;
    const kv_region_fit_result same = kv_region_fit(before.snapshot(), re);
    CHECK(same.fits && same_assignment(same, plan), "assignment only: with nothing lost the re-fit is the plan");
    CHECK(same.free_after_full_kv.empty() && same.sub_slot_holes.empty() && same.superseded.empty(),
          "assignment only: and it carries none of the plan's room, holes or reservations");

    // The head's place is taken: it is re-placed, and the result is still an assignment only.
    krt::device_model lost = zone();
    for (const auto & op : plan.carve_order) {
        lost.tlsfs[op.tlsf].own(op.offset, op.size);
    }
    lost.tlsfs[plan.heads[0].tlsf].pend(plan.heads[0].offset, 4 * MiB);
    const kv_region_fit_result g = kv_region_fit(lost.snapshot(), re);
    CHECK(g.free_after_full_kv.empty() && g.sub_slot_holes.empty() && g.superseded.empty(),
          "assignment only: a re-fit that displaces a head carries none of the plan's room either");
    return 0;
}

// A yield whose freed block would be topped by a pending range gains no room, so it is not
// the cheapest yield, whatever it costs.
static int case_i7_yield_span_under_a_range() {
    // weight | optional A (60) | 80 MiB hole | weight | optional B (100) | weight | context
    krt::device_model dev;
    dev.tlsfs.emplace_back(MiB + (10 + 60 + 80 + 10 + 100 + 10) * MiB);
    krt::zone_model & z = dev.tlsfs[0];
    z.context(MiB);
    z.weight(10 * MiB);
    z.optional_tenant(60 * MiB);
    const size_t hole = z.weight(80 * MiB);
    z.weight(10 * MiB);
    const size_t b = z.optional_tenant(100 * MiB);
    z.weight(10 * MiB);
    z.free(hole);
    // A pending range in the middle of the hole: the 40 MiB under it plus tenant A would
    // make 100 MiB, but the commit cannot carve under the range.
    z.pend(hole + 40 * MiB, 10 * MiB);
    const kv_region_request    r = layers_request(iota_layers(0, 1), 100 * MiB);
    const kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
    CHECK_EQ(device_layers(f), 1, "yield span: the slot is placed");
    CHECK_EQ(f.buried_released.size(), 1, "yield span: one buried tenant is released");
    CHECK_EQ(f.buried_released[0].offset, b, "yield span: it is B, not the cheaper A under the range");
    CHECK(dev.replay(f), "yield span: the carve lands at the fit's offset");
    return 0;
}

// An independent arithmetic oracle (the spec's second oracle, in the form that needs no
// fit machinery): on a zone of one gap the device layers are what is left after
// demoting, in the stated order, until the slots' sum fits the gap.
static int case_i6_single_gap_oracle() {
    size_t demoting = 0;
    for (uint64_t seed = 1; seed <= 300; ++seed) {
        lcg               rng(seed + 9000);
        const size_t      gap = (size_t) rng.next(1500) * MiB + 256 * rng.next(64);
        krt::device_model dev = gap_zone(gap);
        kv_region_request r;
        const uint32_t    n = 1 + rng.next(16);
        for (uint32_t l = 0; l < n; ++l) {
            kv_layer_slot_request s;
            s.layer         = l;
            s.group         = (l % 3 == 2) ? ggml_sycl::KV_SLOT_SWA : ggml_sycl::KV_SLOT_FULL;
            s.kv_bytes      = (s.group == ggml_sycl::KV_SLOT_FULL ? 16 + rng.next(240) : 2 + rng.next(20)) * MiB;
            s.sidecar_bytes = rng.next(10) < 3 ? 3 * MiB + rng.next(1000) : 0;
            r.layers.push_back(s);
        }
        std::vector<size_t> total(n);
        std::vector<char>   on(n, 1);
        size_t              sum = 0;
        for (uint32_t l = 0; l < n; ++l) {
            total[l] = kv_layer_alloc_bytes(r.layers[l].kv_bytes) +
                       (r.layers[l].sidecar_bytes ? kv_layer_alloc_bytes(r.layers[l].sidecar_bytes) : 0);
            sum += total[l];
        }
        for (int group = 0; group < 2 && sum > gap; ++group) {
            for (size_t i = n; i-- > 0 && sum > gap;) {
                if ((int) r.layers[i].group == group) {
                    on[i] = 0;
                    sum -= total[i];
                }
            }
        }
        const kv_region_fit_result f = kv_region_fit(dev.snapshot(), r);
        CHECK(f.fits, "oracle: fits");
        demoting += std::count(on.begin(), on.end(), 0) != 0 ? 1 : 0;
        // The fit lists layers in slot-table order (full attention, then SWA), so look each up by layer.
        std::vector<char> got(n, 0);
        for (const auto & pl : f.layers) {
            got[pl.layer] = pl.device ? 1 : 0;
        }
        for (uint32_t l = 0; l < n; ++l) {
            if (got[l] != on[l]) {
                std::fprintf(stderr, "oracle: seed %llu layer %u, gap %zu, slots:", (unsigned long long) seed, l, gap);
                for (uint32_t k = 0; k < n; ++k) {
                    std::fprintf(stderr, " %zu%s/%d/%d", total[k],
                                 r.layers[k].group == ggml_sycl::KV_SLOT_SWA ? "s" : "f", (int) on[k], (int) got[k]);
                }
                std::fprintf(stderr, "\n");
                CHECK(false, "oracle: the device layers are what the slots' sum leaves after the stated demotion");
            }
        }
        CHECK(dev.replay(f), "oracle: and the carve is the allocator's");
    }
    CHECK(demoting > 100, "oracle: the seeds demote often enough to mean something");
    return 0;
}

// llama.cpp-8ecj: what the overflow re-placement demotes for a Qwen3-Next-shaped model at its trained context
// (48 layers, full attention on every 4th, KV width 512 for K and V, f16, n_ctx 262144) on a device whose KV room
// after the weights is 287.8 MB, under one 512 MiB layer. When the inventory charges only the layers the KV cache
// holds, the other 36 have 0 bytes and the walk skips them: 12 layers, 6144 MiB, layers 3..47. When it charges
// every layer has_kv() passes, the same walk demotes 48 layers and 24576 MiB of KV the cache never allocates.
static int case_qwen3next_kv_owner_shape() {
    const size_t   mb       = 1024 * 1024;
    const int      n_layers = 48;
    const uint32_t n_ctx    = 262144;
    const size_t   width    = 512;  // K and V elements per cell
    const uint32_t n_ubatch = 512;  // the load's planning ubatch; a FULL layer's cells do not depend on it
    const size_t   f16      = 2;    // bytes per element
    auto           demote   = [&](bool owners_only) {
        kv_device_fit_input in;
        in.device   = 0;
        in.capacity = 287 * mb + 8 * mb / 10;
        in.layer_kv_bytes.assign(n_layers, 0);
        in.kv_device.assign(n_layers, 0);
        in.swa_layer_mask.assign(n_layers, 0);
        for (int il = 0; il < n_layers; ++il) {
            const bool    owns = !owners_only || il % 4 == 3;
            const uint8_t kind = owns ? ggml_sycl::KV_CELLS_FULL : ggml_sycl::KV_CELLS_SHARED;
            in.layer_kv_bytes[il] = kv_layer_cells(kind, n_ctx, n_ubatch, 1, true, false, 0) * (width + width) * f16;
        }
        return plan_device_kv_fit(in);
    };

    const kv_demotion_result owned = demote(true);
    CHECK(owned.fits, "qwen3next: fits with the attention layers on the host tier");
    CHECK_EQ(owned.demoted_layers.size(), 12, "qwen3next: the 12 layers the KV cache holds are demoted");
    CHECK_EQ(owned.host_kv_bytes_added, 6144 * mb, "qwen3next: 6144 MiB of host KV");
    CHECK_EQ(*std::min_element(owned.demoted_layers.begin(), owned.demoted_layers.end()), 3, "qwen3next: first 3");
    CHECK_EQ(*std::max_element(owned.demoted_layers.begin(), owned.demoted_layers.end()), 47, "qwen3next: last 47");
    for (int l : owned.demoted_layers) {
        CHECK(l % 4 == 3, "qwen3next: only full-attention layers are demoted");
    }

    const kv_demotion_result over = demote(false);
    CHECK_EQ(over.demoted_layers.size(), 48, "qwen3next: charging every has_kv() layer demotes 48");
    CHECK_EQ(over.host_kv_bytes_added, 24576 * mb, "qwen3next: and 24576 MiB the cache never allocates");
    case_figure("%zu layer(s) demoted, %zu MiB host KV", owned.demoted_layers.size(), owned.host_kv_bytes_added / mb);
    return 0;
}

// Qwen3.8's llama_memory_hybrid_idx holds each of its 12 attention layers in two KV buffers: the attention K/V (512 MiB
// a layer at 262144 cells) and the indexer keys (64 MiB). The backstop counts the buffer being allocated at its own
// layer sizes: the indexer buffer is 768 MiB, which fits the headroom the attention buffer leaves. Charged the plan's
// per-layer KV, as the room-first Part 2 tree did before a7e671858, it read as 6144 MiB and was refused
// ("device-planned KV 6144.0 MB exceeds the 748.6 MB free for KV"). Master never reached this: at this context it
// moves all 12 layers' KV to the host tier, and its refusal is the -c 10240 shape of the next case.
static int case_qwen38_indexer_buffer_backstop() {
    const size_t mb       = 1024 * 1024;
    const int    n_layers = 48;
    const int    device   = 0;
    const size_t attn_kv  = 512 * mb;  // per attention layer: 262144 cells x (512 K + 512 V) x f16
    const size_t index_kv = 64 * mb;   // per attention layer: 262144 cells x 128 x f16, K only
    // What is left on the device once the attention buffer has landed: the 748.6 MB the room-first Part 2 tree
    // (before a7e671858) left, which budgeted the indexer keys nowhere, plus the 768 MiB indexer budget
    // (748.6 + 768, rounded down).
    const size_t headroom = 1516 * mb;

    std::vector<int>     owner(n_layers, -1);
    std::vector<uint8_t> member(n_layers, 0);
    std::vector<size_t>  attn_bytes(n_layers, 0);
    std::vector<size_t>  index_bytes(n_layers, 0);
    std::vector<size_t>  plan_bytes(n_layers, 0);
    for (int il = 0; il < n_layers; ++il) {
        if (il % 4 != 3) {
            continue;  // recurrent: in neither buffer
        }
        owner[il]       = device;
        member[il]      = 1;
        attn_bytes[il]  = attn_kv;
        index_bytes[il] = index_kv;
        plan_bytes[il]  = attn_kv;
    }

    CHECK_EQ(kv_buffer_device_bytes(owner, member, attn_bytes, device), 6144 * mb, "qwen38: attention buffer");
    const size_t index_device = kv_buffer_device_bytes(owner, member, index_bytes, device);
    CHECK_EQ(index_device, 768 * mb, "qwen38: the indexer buffer is 768 MiB, not the attention buffer's 6144");
    CHECK(!kv_admission_mismatch(index_device, headroom), "qwen38: the indexer buffer fits what is left");
    CHECK(kv_admission_mismatch(kv_buffer_device_bytes(owner, member, plan_bytes, device), headroom),
          "qwen38: charged the plan's per-layer KV it would be refused");

    // a layer the buffer does not hold, or another device owns, costs this buffer nothing
    std::vector<int> other = owner;
    other[47]              = 1;
    CHECK_EQ(kv_buffer_device_bytes(other, member, index_bytes, device), 704 * mb, "qwen38: device 1's layer");
    std::vector<uint8_t> fewer = member;
    fewer[3]                   = 0;
    CHECK_EQ(kv_buffer_device_bytes(owner, fewer, index_bytes, device), 704 * mb, "qwen38: a non-member layer");
    case_figure("indexer buffer %zu MiB against %zu MiB free", index_device / mb, headroom / mb);
    return 0;
}

// The same two buffers at -c 10240, the size master was run at: 20 MiB of attention K/V and 2.5 MiB of indexer keys
// for each of the 12 attention layers. The runtime fit had 247.6 MiB for KV, and once the attention buffer landed the
// backstop saw 27.6 MiB free ("device-planned KV 240.0 MB exceeds the 27.6 MB free for KV" on master, where the
// backstop also charged the indexer buffer the attention buffer's 240 MiB). Budgeted without the indexer keys, all 12
// layers stay on the device, and the 30 MiB indexer buffer still does not fit the 27.6 MiB left even counted at its own
// size. Budgeted with them, the fit demotes the last attention layer and both buffers land.
static int case_qwen38_indexer_budget_c10240() {
    const size_t mb         = 1024 * 1024;
    const int    n_layers   = 48;
    const int    device     = 0;
    const size_t cells      = 10240;
    const size_t f16        = 2;
    const size_t attn_kv    = cells * (512 + 512) * f16;  // 20 MiB
    const size_t index_kv   = cells * 128 * f16;          // 2.5 MiB, K only
    const size_t fit_cap    = 247 * mb + 6 * mb / 10;     // the runtime fit's KV capacity
    const size_t free_after = 27 * mb + 6 * mb / 10;      // the backstop's free once 12 attention layers landed
    const size_t free_kv    = free_after + 12 * attn_kv;  // the same free, before the attention buffer

    auto fit = [&](bool with_indexer) {
        kv_device_fit_input in;
        in.device   = device;
        in.capacity = fit_cap;
        in.layer_kv_bytes.assign(n_layers, 0);
        in.kv_device.assign(n_layers, -1);
        in.swa_layer_mask.assign(n_layers, 0);
        for (int il = 3; il < n_layers; il += 4) {
            in.layer_kv_bytes[il] = attn_kv + (with_indexer ? index_kv : 0);
            in.kv_device[il]      = device;
        }
        return plan_device_kv_fit(in);
    };
    // The attention buffer lands first, then the backstop checks the indexer buffer against what it left.
    auto indexer_fits = [&](const kv_demotion_result & r) {
        std::vector<int>     owner(n_layers, -1);
        std::vector<uint8_t> member(n_layers, 0);
        std::vector<size_t>  attn_bytes(n_layers, 0);
        std::vector<size_t>  index_bytes(n_layers, 0);
        for (int il = 3; il < n_layers; il += 4) {
            const bool demoted =
                std::find(r.demoted_layers.begin(), r.demoted_layers.end(), il) != r.demoted_layers.end();
            owner[il]       = demoted ? -1 : device;
            member[il]      = 1;
            attn_bytes[il]  = attn_kv;
            index_bytes[il] = index_kv;
        }
        const size_t attn_device = kv_buffer_device_bytes(owner, member, attn_bytes, device);
        if (kv_admission_mismatch(attn_device, free_kv)) {
            return false;
        }
        return !kv_admission_mismatch(kv_buffer_device_bytes(owner, member, index_bytes, device),
                                      free_kv - attn_device);
    };

    const kv_demotion_result without = fit(false);
    CHECK(without.fits && without.demoted_layers.empty(), "qwen38 c10240: without the indexer keys nothing demotes");
    CHECK(!indexer_fits(without), "qwen38 c10240: and the 30 MiB indexer buffer is refused against 27.6 MiB");

    const kv_demotion_result with = fit(true);
    CHECK(with.fits, "qwen38 c10240: fits with the indexer keys budgeted");
    CHECK(with.demoted_layers == (std::vector<int>{ 47 }), "qwen38 c10240: the last attention layer is demoted");
    CHECK(indexer_fits(with), "qwen38 c10240: and both buffers land");
    case_figure("layer %d demoted, both buffers land", with.demoted_layers[0]);
    return 0;
}

// Inkling Task 31b: the residency fit holds the host-tier KV to the host room it is given. One device, 16
// full-attention layers of 2 GiB at n_ctx 1048576, and 4 GiB of KV headroom past the slack, so 14 layers demote: 28 GiB
// of host-tier KV. With 10 GiB of host room the fit refuses by the host room, and the largest context that fits is one
// whose KV the fit holds and whose next 256 cells it does not. With 60 GiB it fits and records the 28 GiB.
// Mutants: a fit that ignores host_room (fits at 10 GiB); host need without the per-layer slack, or without the layers
// it demotes (the recorded need differs); a largest-context search that returns n_ctx, 0 or a context whose next step
// also fits.
static int case_t31b_host_room_refit() {
    const size_t   gib      = 1024ull * 1024ull * 1024ull;
    const uint32_t n_ctx    = 1048576;
    const size_t   n_layers = 16;

    kv_residency_input in;
    in.load_kv_device.assign(n_layers, 0);
    in.layer_kv_bytes.assign(n_layers, 2 * gib);
    in.swa_layer_mask.assign(n_layers, 0);
    in.devices   = { 0 };
    in.available = { 4 * gib + n_layers * kv_alloc_slack_per_layer };
    CHECK(in.host_room == SIZE_MAX, "t31b: an input that names no host room plans none (SIZE_MAX)");

    in.host_room                     = 10 * gib;
    const kv_residency_result short_ = plan_runtime_kv_residency(in);
    CHECK(!short_.fits, "t31b: 28 GiB of host-tier KV does not fit 10 GiB of host room");
    CHECK(!short_.host_fits, "t31b: the refusal is the host room's");
    CHECK_EQ(short_.refused_device, 0, "t31b: the refusal names the device whose KV overflowed to the host");
    CHECK_EQ(short_.per_device.size(), 1, "t31b: one device fitted");
    CHECK_EQ(short_.per_device[0].demoted_layers.size(), 14, "t31b: 14 layers demote past the 4 GiB of headroom");
    CHECK_EQ(short_.per_device[0].host_kv_bytes_added, 28 * gib, "t31b: 28 GiB demoted");
    CHECK_EQ(short_.host_need_bytes, 28 * gib + 14 * kv_host_alloc_slack_per_layer,
             "t31b: the host need is the host-tier bytes plus the slack per host-tier layer");

    const uint32_t fits = kv_largest_fitting_n_ctx(in, n_ctx);
    CHECK(fits >= 256 && fits % 256 == 0 && fits < n_ctx, "t31b: a context of 256 or more, a multiple of 256, fits");
    kv_residency_input at = in;
    at.layer_kv_bytes     = kv_layer_bytes_at_n_ctx(in.layer_kv_bytes, in.swa_layer_mask, n_ctx, fits);
    CHECK(plan_runtime_kv_residency(at).fits, "t31b: the fitting context's KV fits VRAM and the host room");
    at.layer_kv_bytes = kv_layer_bytes_at_n_ctx(in.layer_kv_bytes, in.swa_layer_mask, n_ctx, fits + 256);
    CHECK(!plan_runtime_kv_residency(at).fits, "t31b: the next 256 cells do not fit");
    // Independent bound: the whole KV at the answer is at most the 4 GiB of VRAM plus the 10 GiB of host room.
    CHECK((uint64_t) fits * n_layers * (2 * gib / n_ctx) <= 14 * gib, "t31b: the answer is within VRAM plus host room");

    in.host_room                  = 60 * gib;
    const kv_residency_result fit = plan_runtime_kv_residency(in);
    CHECK(fit.fits && fit.host_fits, "t31b: 28 GiB of host-tier KV fits 60 GiB of host room");
    CHECK_EQ(fit.per_device[0].host_kv_bytes_added, 28 * gib, "t31b: the fit records the 28 GiB it demotes");
    CHECK_EQ(fit.host_need_bytes, 28 * gib + 14 * kv_host_alloc_slack_per_layer,
             "t31b: the fit records the host room the host-tier KV takes");
    CHECK_EQ(std::count(fit.kv_device.begin(), fit.kv_device.end(), -1), 14, "t31b: 14 layers on the host tier");
    case_figure("10 GiB of host room refuses, about -c %u fits; 60 GiB fits", fits);
    return 0;
}

// Inkling Task 31b: the budget path's demotion (plan_runtime_kv_demotion) counts every host-tier layer of its input
// against the host room, the ones already on the host tier as well as the ones it demotes, and plan_device_kv_fit
// counts the host tier but not another device's layers. Mutants:
// a host need of the demoted layers alone (fits at 4 GiB plus four slacks); another device's layers counted as
// host-tier (the device fit refuses at its exact room); a largest-context search that quotes a context when none fits.
static int case_t31b_host_room_budget_path() {
    const size_t   gib   = 1024ull * 1024ull * 1024ull;
    const size_t   slack = kv_host_alloc_slack_per_layer;
    const uint32_t n_ctx = 65536;

    // 2 GiB of weights and 8 layers of 1 GiB, layer 0 already on the host tier; 3 GiB of KV room, so 4 layers demote.
    kv_demotion_input in;
    in.vram_budget = 5 * gib;
    in.vram_bytes  = 9 * gib;
    in.layer_kv_bytes.assign(8, gib);
    in.kv_device.assign(8, 0);
    in.kv_device[0] = -1;
    in.swa_layer_mask.assign(8, 0);
    in.demote_swa = true;

    const kv_demotion_result unplanned = plan_runtime_kv_demotion(in);
    CHECK(unplanned.fits && unplanned.host_fits, "t31b budget: no host room named, none planned");
    CHECK_EQ(unplanned.demoted_layers.size(), 4, "t31b budget: four layers demote");
    CHECK_EQ(unplanned.host_need_bytes, 5 * gib + 5 * slack, "t31b budget: the already-host layer is in the need");
    CHECK(kv_device_after_demotion(in.kv_device, unplanned.demoted_layers) ==
              std::vector<int>({ -1, 0, 0, 0, -1, -1, -1, -1 }),
          "t31b budget: the residency after the demotion has the four latest layers on the host tier too");
    CHECK(in.kv_device == std::vector<int>({ -1, 0, 0, 0, 0, 0, 0, 0 }), "t31b budget: the input residency is kept");

    in.host_room                    = 4 * gib + 4 * slack;
    const kv_demotion_result short_ = plan_runtime_kv_demotion(in);
    CHECK(!short_.fits && !short_.host_fits,
          "t31b budget: room for the four demoted layers does not hold the already-host one too");
    CHECK_EQ(short_.vram_bytes_after, 5 * gib, "t31b budget: the VRAM side still fits; the host room refuses");
    const uint32_t fits = kv_largest_fitting_n_ctx(in, n_ctx);
    CHECK(fits >= 256 && fits % 256 == 0 && fits < n_ctx, "t31b budget: a context of 256 or more fits");
    kv_demotion_input at = in;
    at.layer_kv_bytes    = kv_layer_bytes_at_n_ctx(in.layer_kv_bytes, in.swa_layer_mask, n_ctx, fits);
    at.vram_bytes        = 2 * gib + 7 * at.layer_kv_bytes[1];
    CHECK(plan_runtime_kv_demotion(at).fits, "t31b budget: the fitting context fits");
    at.layer_kv_bytes = kv_layer_bytes_at_n_ctx(in.layer_kv_bytes, in.swa_layer_mask, n_ctx, fits + 256);
    at.vram_bytes     = 2 * gib + 7 * at.layer_kv_bytes[1];
    CHECK(!plan_runtime_kv_demotion(at).fits, "t31b budget: the next 256 cells do not");

    in.host_room = 5 * gib + 5 * slack;
    CHECK(plan_runtime_kv_demotion(in).fits, "t31b budget: the exact host need fits");

    // The device fit: device 0 holds two layers, device 1 one, one layer is on the host tier; 1 GiB of capacity, so
    // one of device 0's layers demotes. The host tier then holds two layers; device 1's layer is not host-tier.
    kv_device_fit_input dev;
    dev.device         = 0;
    dev.capacity       = gib;
    dev.layer_kv_bytes = { gib, gib, gib, gib };
    dev.kv_device      = { -1, 0, 0, 1 };
    dev.swa_layer_mask = { 0, 0, 0, 0 };
    dev.host_room      = 2 * gib + 2 * slack;

    const kv_demotion_result exact = plan_device_kv_fit(dev);
    CHECK(exact.fits && exact.demoted_layers == std::vector<int>({ 2 }), "t31b device fit: layer 2 demotes and fits");
    CHECK_EQ(exact.host_need_bytes, 2 * gib + 2 * slack, "t31b device fit: the host tier, not device 1's layer");
    dev.host_room = 2 * gib + 2 * slack - 1;
    CHECK(!plan_device_kv_fit(dev).host_fits, "t31b device fit: one byte short refuses by the host room");

    // kv_layer_bytes_at_n_ctx: a full-attention layer scales with the context, rounded up; an SWA layer is held.
    const std::vector<size_t> scaled = kv_layer_bytes_at_n_ctx({ 2 * gib, 3, 7 }, { 0, 0, 1 }, 1048576, 524288);
    CHECK(scaled == std::vector<size_t>({ gib, 2, 7 }), "t31b: full-attention scales (rounded up), SWA is held");

    // No context fits a room below one layer's slack, and a context of 256 has no smaller step: both answer 0.
    in.host_room = slack - 1;
    CHECK_EQ(kv_largest_fitting_n_ctx(in, n_ctx), 0u, "t31b budget: no context of 256 or more fits: 0");
    in.host_room = SIZE_MAX;
    CHECK_EQ(kv_largest_fitting_n_ctx(in, 256), 0u, "t31b budget: n_ctx 256 has no smaller step: 0");
    case_figure("about -c %u fits 4 GiB plus four slacks of host room", fits);
    return 0;
}

// Inkling Task 31b: a host-room refusal of the residency fit names the device whose demotion took the host tier over
// the room, and names none only when no device was fitted. Each device's fit counts the whole host tier so far, so
// with a device list the fit of that device refuses; the check after the loop refuses only for an empty device list,
// where the load's own host-tier layers are over the room. Three devices, the overflow on the middle one, so neither
// end of the list is the answer. Mutants: the refusal naming in.devices.front() (0) or in.devices.back() (2); a fit
// that goes on past the refusing device (device 2 fitted); an empty device list admitting host-tier KV over the room.
static int case_t31b_host_room_refusal_device() {
    const size_t gib   = 1024ull * 1024ull * 1024ull;
    const size_t slack = kv_host_alloc_slack_per_layer;
    const size_t dev   = kv_alloc_slack_per_layer;

    // Three devices of four 1 GiB layers. Device 0 demotes one layer (inside the room), device 1 two more (over it),
    // and device 2, with room for all four of its layers, would fit without a demotion.
    kv_residency_input in;
    in.load_kv_device = { 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2 };
    in.layer_kv_bytes.assign(12, gib);
    in.swa_layer_mask.assign(12, 0);
    in.devices   = { 0, 1, 2 };
    in.available = { 3 * gib + 4 * dev, 2 * gib + 4 * dev, 4 * gib + 4 * dev };
    in.host_room = 2 * gib + 2 * slack;

    const kv_residency_result over = plan_runtime_kv_residency(in);
    CHECK(!over.fits && !over.host_fits, "t31b device: three host-tier layers do not fit two layers' room");
    CHECK_EQ(over.refused_device, 1, "t31b device: device 1, the middle one, took the host tier over the room");
    CHECK_EQ(over.per_device.size(), 2, "t31b device: device 0 was fitted inside the room, device 2 not at all");
    CHECK_EQ(over.per_device[0].demoted_layers.size(), 1, "t31b device: device 0 demoted one layer");
    CHECK_EQ(over.host_need_bytes, 3 * gib + 3 * slack, "t31b device: the need counts both devices' demotions");

    in.host_room                    = 3 * gib + 3 * slack;
    const kv_residency_result exact = plan_runtime_kv_residency(in);
    CHECK(exact.fits, "t31b device: the exact room for three layers fits");
    CHECK_EQ(exact.per_device.size(), 3, "t31b device: with room, all three devices are fitted");
    CHECK(exact.per_device[2].demoted_layers.empty(), "t31b device: device 2 demotes nothing");

    // No device fitted: the load's two host-tier layers alone are over one layer's room.
    kv_residency_input none;
    none.load_kv_device = { -1, -1, 0 };
    none.layer_kv_bytes.assign(3, gib);
    none.swa_layer_mask.assign(3, 0);
    none.host_room                   = gib + slack;
    const kv_residency_result loaded = plan_runtime_kv_residency(none);
    CHECK(!loaded.fits && !loaded.host_fits, "t31b device: no device fitted, the load's host tier is over the room");
    CHECK_EQ(loaded.refused_device, -1, "t31b device: no device fitted, none is named");
    CHECK_EQ(loaded.host_need_bytes, 2 * gib + 2 * slack, "t31b device: the load's host-tier layers are the need");
    case_figure("device %d refused", over.refused_device);
    return 0;
}

// 6uon: design preflight, not permission to split a live handle. Use the real shared-zone allocator for two
// non-overlapping full reservations. Each proposed chunk packs K, V and the indexer with separate 512 B padding.
static int case_kv_loan_preflight() {
    using namespace kv_loan_test;
    const shape    layer{ 8, 2, 513, 256, 128 };  // 2 cells: 1536 + 512 + 512 = 2560 bytes
    const size_t   chunk = 2560;
    const size_t   full  = 4 * chunk;
    tlsf_allocator zone(2 * full);
    reservation    first(zone, 17, full, layer);
    reservation    second(zone, 18, full, layer);
    const size_t   a = first.base();
    const size_t   b = second.base();
    CHECK(a == 0 && b == full && zone.available() == 0, "full reservations are disjoint even at zero free room");

    request next;
    next.context = 17;
    next.occupied.push_back({ 0, 1 });
    next.writes.push_back({ 1, 1 });
    next.experts.assign(3, { 1024, 768, 768 });
    next.independent_chunks = true;
    next.quiescent = next.copies_complete = true;
    CHECK(!first.apply(next), "disabled by default");
    next.enabled            = true;
    next.independent_chunks = false;
    CHECK(!first.apply(next), "never split a live contiguous handle");
    next.independent_chunks = true;
    CHECK(first.apply(next), "independent chunks at a completed boundary");
    CHECK_EQ(first.kv_bytes(), chunk, "occupied and incoming cells share one padded chunk");
    CHECK_EQ(first.loans(), 3, "three complete triplets fit");
    CHECK_EQ(first.loan_offset(0), a + chunk, "first handback boundary");
    CHECK_EQ(first.generation(), 1, "published once");
    CHECK(!first.apply(next), "old replay generation refused");

    reservation refused(zone, 19, full, layer);
    request     blocked = next;
    blocked.context     = 19;
    CHECK(!refused.apply(blocked), "no outer room: cannot double-book the first context's idle KV");
    CHECK(!second.apply(next), "a sibling cannot publish for this reservation");
    request peer = next;
    peer.context = 18;
    CHECK(second.apply(peer), "same logical slots in another context");
    CHECK_EQ(second.loan_offset(0), b + chunk, "sibling address space");

    next.generation = 1;
    next.occupied.assign(1, { 0, 2 });
    next.writes.assign(1, { 2, 1 });
    next.writes.push_back({ 7, 1 });  // first boundary and a sparse prompt jump in the same batch
    next.quiescent = false;
    CHECK(!first.apply(next), "a busy lease prevents handback, without waiting");
    next.quiescent       = true;
    next.copies_complete = false;
    CHECK(!first.apply(next), "incomplete copy leaves old generation intact");
    next.copies_complete = true;
    next.writes.push_back({ 7, SIZE_MAX });
    CHECK(!first.apply(next), "invalid restore tail rejects the whole batch");
    CHECK_EQ(first.generation(), 1, "no partial publish");
    CHECK_EQ(first.loans(), 3, "pressure refusal preserves all loans");
    next.writes.pop_back();
    CHECK(first.apply(next), "cross loan boundary after last use");
    CHECK_EQ(first.kv_bytes(), 3 * chunk, "sparse jump does not consume the hole");
    CHECK_EQ(first.loans(), 1, "return two entire triplets");
    CHECK_EQ(first.loan_offset(0), a + 2 * chunk, "only the untouched hole can hold an expert");

    next.generation = 2;
    next.occupied.assign(1, { 7, 1 });  // sequence edit
    next.writes.clear();
    next.experts[1].gate = 0;
    CHECK(!first.apply(next), "no incomplete expert even after one successful carve");
    CHECK_EQ(first.generation(), 2, "failed refill rolled back");
    next.experts = peer.experts;
    CHECK(first.apply(next) && first.loans() == 3, "refill after sequence edit");
    next.generation = 3;
    next.occupied.clear();
    next.writes.push_back({ 0, 8 });
    next.backing_limit = full - 1;
    CHECK(!first.apply(next), "one byte short: refuse the complete restore before writes");
    CHECK(first.generation() == 3 && first.kv_bytes() == chunk && first.loans() == 3, "pressure rollback");
    next.backing_limit = full;
    CHECK(first.apply(next) && first.kv_bytes() == full && first.loans() == 0, "full restore gets priority");
    next.generation = 4;
    next.writes.clear();
    CHECK(first.apply(next) && first.kv_bytes() == 0 && first.loans() == 3, "refill after clear");
    next.generation = 5;
    next.quiescent  = false;
    CHECK(!first.close(next) && zone.available() == 0, "busy teardown retains its full reservation");
    next.quiescent = true;
    CHECK(first.close(next) && !first.apply(next), "teardown retires stale requests");
    CHECK_EQ(zone.block_size_at(b), full, "context teardown preserves sibling reservation");
    CHECK_EQ(second.generation(), 1, "sibling generation unchanged");
    CHECK_EQ(second.loan_offset(0), b + chunk, "sibling loans unchanged");
    peer.generation = 1;
    CHECK(second.close(peer) && zone.used() == 0 && zone.check_invariants(), "both reservations returned");

    // A partial last chunk still requires a full grant. A fresh owner reusing A's offset rejects A's old request.
    reservation short_tail(zone, 20, full - 512, { 7, 2, 513, 256, 128 });
    CHECK_EQ(short_tail.base(), a, "reuse vacant extent");
    CHECK(!short_tail.apply(next), "stale owner after reuse");
    next.context    = 20;
    next.generation = 0;
    CHECK(!short_tail.apply(next) && short_tail.close(next), "no loan if the padded tail cannot be restored");

    // With whole-layer granularity even a single live slot keeps all bytes. No executor change in this model.
    reservation whole(zone, 21, full, { 8, 8, 768, 256, 256 });
    next.context = 21;
    next.occupied.push_back({ 3, 1 });
    CHECK(whole.apply(next) && whole.kv_bytes() == full && whole.loans() == 0, "whole-layer handback control");
    next.occupied.clear();
    next.generation    = 1;
    next.backing_limit = 1024;
    next.experts.assign(2, { 257, 1, 1 });
    CHECK(whole.apply(next) && whole.loans() == 1, "charge each triplet member's allocator padding");
    next.generation = 2;
    CHECK(whole.close(next) && zone.used() == 0 && zone.check_invariants(), "no leaked control reservations");
    case_figure("%zu B reserved per context; %zu -> %zu -> %zu B KV", full, chunk, 3 * chunk, full);
    return 0;
}

// llama.cpp-0f3w: the planner's device room for the decode KV (design section 8). Ten host-tier layers with Qwen4's
// row widths on device 0, under an 8 GiB budget the routed experts fill up to 90,072,678 free bytes.
namespace decode_room_fixture {

static constexpr size_t   K_ROW = 1024, V_ROW = 1024, IDX_ROW = 512;  // bytes per cell of one layer
static constexpr size_t   LAYER_ROW = K_ROW + V_ROW + IDX_ROW;
static constexpr size_t   FREE      = 90072678;
static constexpr size_t   TRIPLET   = 3342336;  // one routed expert's three tensors
static constexpr uint32_t N_CTX     = 100096;

static ggml_sycl::kv_decode_room_slot_input layer_slot(uint32_t n_ctx) {
    ggml_sycl::kv_decode_room_slot_input s;
    s.executes_on_device = true;
    s.kv_bytes           = LAYER_ROW * n_ctx;
    s.kv_device          = -1;
    s.k_row              = K_ROW;
    s.v_row              = V_ROW;
    s.idx_row            = IDX_ROW;
    return s;
}

static ggml_sycl::kv_decode_room_input ten_layers(uint32_t n_ctx = N_CTX) {
    ggml_sycl::kv_decode_room_input in;
    in.wanted_cells = ggml_sycl::KV_DECODE_ROOM_CELLS;
    in.n_ctx        = n_ctx;
    in.device       = 0;
    in.remaining    = 8ull << 30;
    in.pack_bound   = in.remaining - FREE;
    in.slots.assign(10, layer_slot(n_ctx));
    return in;
}

}  // namespace decode_room_fixture

static int case_decode_room_cost() {
    using namespace decode_room_fixture;
    const ggml_sycl::kv_decode_room room = ggml_sycl::kv_decode_room_plan(ten_layers());
    CHECK(room.held(), "host-tier KV gets a room");
    CHECK_EQ(room.n_cells, 8192, "the room holds 8,192 cells a layer");
    CHECK_EQ(room.slots.size(), 10, "one slot a layer");
    CHECK_EQ(room.bytes, 209715200, "ten layers of 25,600 bytes a cell in all");
    CHECK_EQ(room.slots[9].slot, 9, "the slot names its layer");
    CHECK_EQ(room.slots[9].bytes(), 8192 * LAYER_ROW, "a layer's K, V and indexer rows");
    const size_t displaced = (room.bytes - FREE + TRIPLET - 1) / TRIPLET;
    CHECK_EQ(displaced, 36, "36 expert triplets give way to the room");
    case_figure("%u cells, %zu B, %zu triplets displaced", room.n_cells, room.bytes, displaced);
    return 0;
}

static int case_decode_room_switch_off() {
    using namespace decode_room_fixture;
    ggml_sycl::kv_decode_room_input in   = ten_layers();
    in.wanted_cells                      = 0;
    const ggml_sycl::kv_decode_room room = ggml_sycl::kv_decode_room_plan(in);
    CHECK_EQ(room.refusal, ggml_sycl::kv_decode_room_refusal::OFF, "nobody asked");
    CHECK(room.bytes == 0 && room.n_cells == 0 && room.slots.empty(), "the switch off takes nothing from the plan");
    return 0;
}

static int case_decode_room_kv_on_device() {
    using namespace decode_room_fixture;
    ggml_sycl::kv_decode_room_input in = ten_layers();
    for (auto & s : in.slots) {
        s.kv_device = 0;
    }
    in.kv_capacity                       = 10 * LAYER_ROW * N_CTX + ggml_sycl::KV_DECODE_ROOM_CELLS * 10 * LAYER_ROW;
    const ggml_sycl::kv_decode_room room = ggml_sycl::kv_decode_room_plan(in);
    CHECK_EQ(room.refusal, ggml_sycl::kv_decode_room_refusal::KV_ON_DEVICE, "KV that stays on device needs none");
    CHECK(room.bytes == 0 && room.slots.empty(), "and nothing is taken");
    return 0;
}

static int case_decode_room_small_context() {
    using namespace decode_room_fixture;
    CHECK_EQ(ggml_sycl::kv_decode_room_plan(ten_layers(2048)).n_cells, 2048, "a small context gets its own cells");
    const ggml_sycl::kv_decode_room odd = ggml_sycl::kv_decode_room_plan(ten_layers(1000));
    CHECK_EQ(odd.n_cells, 768, "rounded down to a multiple of 256");
    CHECK_EQ(odd.bytes, 10 * 768 * LAYER_ROW, "and costs those cells only");
    CHECK_EQ(ggml_sycl::kv_decode_room_plan(ten_layers(200)).refusal, ggml_sycl::kv_decode_room_refusal::NO_CONTEXT,
             "under one step there is no room");
    return 0;
}

// The room takes budget from the KV fit, so a layer the plan kept on device can move to the host: it needs a slot too.
static int case_decode_room_covers_the_layers_it_demotes() {
    using namespace decode_room_fixture;
    ggml_sycl::kv_decode_room_input in = ten_layers();
    in.slots.resize(2);
    in.slots[0].kv_device = 0;
    in.pack_bound         = in.remaining - LAYER_ROW * N_CTX;  // the experts leave layer 0's KV free, no more
    const ggml_sycl::kv_decode_room room = ggml_sycl::kv_decode_room_plan(in);
    CHECK(room.held(), "the room is held");
    CHECK_EQ(room.slots.size(), 2, "both layers get a slot");
    CHECK_EQ(room.bytes, 2 * 8192 * LAYER_ROW, "and both are charged");
    return 0;
}

static int case_decode_room_refusals() {
    using namespace decode_room_fixture;
    ggml_sycl::kv_decode_room_input swa = ten_layers();
    swa.slots[3].swa                    = true;
    CHECK_EQ(ggml_sycl::kv_decode_room_plan(swa).refusal, ggml_sycl::kv_decode_room_refusal::SWA_LAYER,
             "a sliding-window layer refuses the whole room");

    ggml_sycl::kv_decode_room_input full = ten_layers();
    full.remaining                       = 209715200 - 1;
    full.pack_bound                      = SIZE_MAX;
    const ggml_sycl::kv_decode_room none = ggml_sycl::kv_decode_room_plan(full);
    CHECK_EQ(none.refusal, ggml_sycl::kv_decode_room_refusal::DOES_NOT_FIT, "one byte short is no room");
    CHECK(none.bytes == 0 && none.slots.empty(), "and never part of one");

    ggml_sycl::kv_decode_room_input other = ten_layers();
    other.slots[0].executes_on_device     = false;
    CHECK_EQ(ggml_sycl::kv_decode_room_plan(other).slots.size(), 9, "a layer another processor runs needs no slot");
    return 0;
}

// llama.cpp-tlsj: the mirror preflight model. 16 cells of 4 B per layer, a mirror cap of 8 cells.
namespace mirror_fixture {

using kv_loan_test::mirror;
using kv_loan_test::mirror_answer;
using kv_loan_test::mirror_class;
using kv_loan_test::mirror_step;

static constexpr size_t   CELLS = 16;
static constexpr size_t   CAP   = 8;
static constexpr size_t   ROW   = 4;
static constexpr uint32_t LAYER = 3;

struct fixture {
    ggml_sycl::kv_tenant_slots slots;
    std::unique_ptr<mirror>    m;
    bool                       ready = false;

    fixture() {
        (void) slots.add("kv_mirror", LAYER, std::make_shared<int>(0), CAP * ROW);
        (void) slots.add("kv_host", LAYER, std::make_shared<int>(0), CELLS * ROW);
        m = std::make_unique<mirror>(slots, LAYER, CELLS, ROW);
        // KRT_MIRROR_OFF=<check number> skips one check, to capture the RED line of its case.
        if (const char * off = std::getenv("KRT_MIRROR_OFF")) {
            m->disabled_check = std::atoi(off);
        }
        // cells 0..3 hold data before the first fill, so an unfilled mirror differs from the host
        m->edit_host(0, 4, 7);
        ready = m->refill();
    }
};

// A decode step that writes `cell` in both forms and reads `extent` cells.
static mirror_step step_at(size_t cell, size_t extent, uint8_t value) {
    mirror_step s;
    s.host_writes   = { cell };
    s.device_writes = { cell };
    s.read_extent   = extent;
    s.value         = value;
    return s;
}

// The preflight refuses `bad` with `want` and changes no byte of either copy, and takes no claim.
static int refuses(fixture & f, const mirror_step & bad, mirror_class want) {
    const std::vector<uint8_t> host   = f.m->host_bytes();
    const std::vector<uint8_t> device = f.m->mirror_bytes();
    const mirror_answer        answer = f.m->preflight(bad);
    CHECK_EQ(answer.refused, want, "the hazard step is refused with its class");
    CHECK(f.m->host_bytes() == host && f.m->mirror_bytes() == device, "a refusal changes no byte");
    CHECK(!f.slots.claimed("kv_mirror", LAYER), "a refusal takes no claim");
    return 0;
}

// The same step without the hazard binds, runs inside the cap and leaves the mirror equal to the host below it.
static int binds(fixture & f, const mirror_step & good) {
    const mirror_answer answer = f.m->preflight(good);
    CHECK_EQ(answer.refused, kv_loan_test::MIRROR_CLASS_BIND, "the step without the hazard binds");
    f.m->run_bound(good);
    CHECK(f.m->release(answer, 1), "the bound step releases its claim");
    CHECK_EQ(f.m->escaped(), 0, "a bound step stays inside the cap");
    CHECK(f.m->mirror_current(), "a bound step leaves the mirror equal to the host");
    return 0;
}

}  // namespace mirror_fixture

// A: the device write list is not the host write list, here the same two cells in another order.
static int case_mirror_a_noncontiguous_edit() {
    using namespace mirror_fixture;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");
    mirror_step good   = step_at(5, 8, 20);
    good.host_writes   = { 5, 2 };
    good.device_writes = { 5, 2 };
    mirror_step bad    = good;
    bad.device_writes  = { 2, 5 };
    if (int rc = refuses(f, bad, kv_loan_test::MIRROR_CLASS_A_NONCONTIGUOUS_EDIT)) {
        return rc;
    }
    if (int rc = binds(f, good)) {
        return rc;
    }
    case_figure("reordered write list refused, the same list binds");
    return 0;
}

// B: the padded read extent is above the cap although every written cell is below it.
static int case_mirror_b_padded_read() {
    using namespace mirror_fixture;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");
    if (int rc = refuses(f, step_at(4, CAP + 1, 20), kv_loan_test::MIRROR_CLASS_B_PADDED_READ)) {
        return rc;
    }
    if (int rc = binds(f, step_at(4, CAP, 20))) {
        return rc;
    }
    case_figure("read extent %zu refused, %zu binds", CAP + 1, CAP);
    return 0;
}

// C: a step built in host form rewrites a slot below the frontier, as the indexer re-pool step does.
static int case_mirror_c_repool() {
    using namespace mirror_fixture;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");
    if (int rc = binds(f, step_at(5, CAP, 20))) {
        return rc;
    }
    if (int rc = binds(f, step_at(5, CAP, 30))) {
        return rc;
    }
    f.m->run_host(step_at(2, CAP, 40));
    CHECK(!f.m->mirror_current(), "the host-form step left the mirror behind");
    if (int rc = refuses(f, step_at(6, CAP, 50), kv_loan_test::MIRROR_CLASS_C_REPOOL)) {
        return rc;
    }
    CHECK(f.m->refill(), "a refill brings the mirror back");
    if (int rc = binds(f, step_at(6, CAP, 50))) {
        return rc;
    }
    case_figure("refused after a host-form rewrite, binds after a refill");
    return 0;
}

// D: a write at the first cell past the cap, with a read extent that is still below it.
static int case_mirror_d_cross_chunk() {
    using namespace mirror_fixture;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");
    if (int rc = refuses(f, step_at(CAP, CAP, 20), kv_loan_test::MIRROR_CLASS_D_CROSS_CHUNK)) {
        return rc;
    }
    if (int rc = binds(f, step_at(CAP - 1, CAP, 20))) {
        return rc;
    }
    case_figure("write at cell %zu refused, cell %zu binds", CAP, CAP - 1);
    return 0;
}

// E: a writer outside the decode graph (a restore) changes host cells after the fill.
static int case_mirror_e_restore() {
    using namespace mirror_fixture;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");
    if (int rc = binds(f, step_at(5, CAP, 20))) {
        return rc;
    }
    f.m->edit_host(1, 2, 99);
    CHECK(!f.m->mirror_current(), "the restore left the mirror behind");
    if (int rc = refuses(f, step_at(6, CAP, 30), kv_loan_test::MIRROR_CLASS_E_RESTORE)) {
        return rc;
    }
    CHECK(f.m->refill(), "a refill brings the mirror back");
    if (int rc = binds(f, step_at(6, CAP, 30))) {
        return rc;
    }
    case_figure("refused after a restore, binds after a refill");
    return 0;
}

// F: a device write that has no edge from the host write of the same row.
static int case_mirror_f_no_durable_copy() {
    using namespace mirror_fixture;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");
    mirror_step bad = step_at(5, CAP, 20);
    bad.ordered     = false;
    if (int rc = refuses(f, bad, kv_loan_test::MIRROR_CLASS_F_NO_DURABLE_COPY)) {
        return rc;
    }
    if (int rc = binds(f, step_at(5, CAP, 20))) {
        return rc;
    }
    case_figure("unordered twin refused, ordered twin binds");
    return 0;
}

// G: the reader claim of the step before is still held, so a kernel may still read the mirror.
static int case_mirror_g_busy_reader() {
    using namespace mirror_fixture;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");
    const mirror_step   first = step_at(5, CAP, 20);
    const mirror_answer held  = f.m->preflight(first);
    CHECK_EQ(held.refused, kv_loan_test::MIRROR_CLASS_BIND, "the first step binds");
    f.m->run_bound(first);

    const std::vector<uint8_t> host   = f.m->host_bytes();
    const std::vector<uint8_t> device = f.m->mirror_bytes();
    CHECK_EQ(f.m->preflight(step_at(6, CAP, 30)).refused, kv_loan_test::MIRROR_CLASS_G_BUSY_READER,
             "the next step is refused while the reader runs");
    CHECK(!f.m->refill(), "a refill is refused while the reader runs");
    CHECK(f.m->host_bytes() == host && f.m->mirror_bytes() == device, "a refusal changes no byte");

    CHECK(f.m->release(held, 41), "the reader ends");
    const mirror_answer next = f.m->preflight(step_at(6, CAP, 30));
    CHECK_EQ(next.refused, kv_loan_test::MIRROR_CLASS_BIND, "the next step binds once the reader ended");
    CHECK_EQ(next.wait_event, 41, "the next step chains on the reader's event");
    CHECK(f.m->release(next, 42), "the next step releases its claim");
    case_figure("refused while claimed, then binds after event %d", 41);
    return 0;
}

// H: the host slot is one row smaller than the layer, so host form cannot hold every cell.
static int case_mirror_h_no_rollback() {
    using namespace mirror_fixture;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");
    (void) f.slots.add("kv_host", LAYER, std::make_shared<int>(0), CELLS * ROW - ROW);
    if (int rc = refuses(f, step_at(5, CAP, 20), kv_loan_test::MIRROR_CLASS_H_NO_ROLLBACK)) {
        return rc;
    }
    (void) f.slots.add("kv_host", LAYER, std::make_shared<int>(0), CELLS * ROW);
    if (int rc = binds(f, step_at(5, CAP, 20))) {
        return rc;
    }
    case_figure("%zu B host slot refused, %zu B binds", CELLS * ROW - ROW, CELLS * ROW);
    return 0;
}

// Where two hazards apply the class is the first in the order A, B, C, D, E, F, H, G.
static int case_mirror_refusal_order() {
    using namespace mirror_fixture;
    using namespace kv_loan_test;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");

    mirror_step ab   = step_at(5, CAP + 1, 20);
    ab.device_writes = { 6 };
    CHECK_EQ(f.m->preflight(ab).refused, MIRROR_CLASS_A_NONCONTIGUOUS_EDIT, "A before B");
    CHECK_EQ(f.m->preflight(step_at(CAP, CAP + 1, 20)).refused, MIRROR_CLASS_B_PADDED_READ, "B before D");

    f.m->run_host(step_at(2, CAP, 30));
    CHECK_EQ(f.m->preflight(step_at(CAP, CAP, 20)).refused, MIRROR_CLASS_C_REPOOL, "C before D");
    f.m->edit_host(1, 1, 99);
    CHECK_EQ(f.m->preflight(step_at(5, CAP, 20)).refused, MIRROR_CLASS_C_REPOOL, "C before E");

    CHECK(f.m->refill(), "a refill clears both epochs");
    f.m->edit_host(1, 1, 98);
    mirror_step ef = step_at(5, CAP, 20);
    ef.ordered     = false;
    CHECK_EQ(f.m->preflight(step_at(CAP, CAP, 20)).refused, MIRROR_CLASS_D_CROSS_CHUNK, "D before E");
    CHECK_EQ(f.m->preflight(ef).refused, MIRROR_CLASS_E_RESTORE, "E before F");

    CHECK(f.m->refill(), "a refill clears the host epoch");
    (void) f.slots.add("kv_host", LAYER, std::make_shared<int>(0), CELLS * ROW - ROW);
    CHECK_EQ(f.m->preflight(ef).refused, MIRROR_CLASS_F_NO_DURABLE_COPY, "F before H");

    const ggml_sycl::kv_claim reader = f.slots.claim("kv_mirror", LAYER, CAP * ROW);
    CHECK(reader.result == ggml_sycl::kv_claim_result::OK, "a reader takes the mirror");
    CHECK_EQ(f.m->preflight(step_at(5, CAP, 20)).refused, MIRROR_CLASS_H_NO_ROLLBACK, "H before G");
    CHECK(f.slots.release_claim("kv_mirror", LAYER, reader.generation), "the reader ends");
    CHECK(!f.slots.claimed("kv_mirror", LAYER), "no refusal above left a claim");
    case_figure("A, B, C, D, E, F, H, G");
    return 0;
}

// The way back from device form: after a refusal the step runs on the host tensor, which already holds every row
// that the bound steps wrote. Nothing is copied and the host slot is the one the context opened with.
static int case_mirror_way_back() {
    using namespace mirror_fixture;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");
    std::vector<uint8_t> want  = f.m->host_bytes();
    const auto           write = [&](const mirror_step & s) {
        for (size_t i = 0; i < s.host_writes.size(); ++i) {
            for (size_t b = 0; b < ROW; ++b) {
                want[s.host_writes[i] * ROW + b] = static_cast<uint8_t>(s.value + i);
            }
        }
    };
    for (size_t cell = 4; cell < CAP; ++cell) {
        const mirror_step s = step_at(cell, CAP, static_cast<uint8_t>(20 + cell));
        if (int rc = binds(f, s)) {
            return rc;
        }
        write(s);
    }
    const size_t                      copied = f.m->copied_bytes();
    const ggml_sycl::kv_region_handle host   = f.slots.handle("kv_host", LAYER);

    const mirror_step over = step_at(CAP, CAP + 4, 40);
    if (int rc = refuses(f, over, kv_loan_test::MIRROR_CLASS_B_PADDED_READ)) {
        return rc;
    }
    f.m->run_host(over);
    write(over);
    CHECK(f.m->host_bytes() == want, "the host tensor holds every row written in either form");
    CHECK_EQ(f.m->copied_bytes(), copied, "going back copies nothing");
    CHECK(f.slots.handle("kv_host", LAYER) == host, "going back takes no new host slot");
    case_figure("%zu rows written on the device path are on the host, 0 B copied", CAP - 4);
    return 0;
}

// The way into device form again after an epoch change is one refill of the whole cap.
static int case_mirror_refill_after_epoch() {
    using namespace mirror_fixture;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");
    f.m->edit_host(0, CELLS, 55);
    CHECK_EQ(f.m->preflight(step_at(5, CAP, 20)).refused, kv_loan_test::MIRROR_CLASS_E_RESTORE,
             "the stale mirror is refused");
    const size_t copied = f.m->copied_bytes();
    CHECK(f.m->refill(), "the refill runs with no reader");
    CHECK_EQ(f.m->copied_bytes() - copied, CAP * ROW, "one refill copies the cap once");
    CHECK(f.m->mirror_current(), "the mirror holds the host bytes below the cap");
    if (int rc = binds(f, step_at(5, CAP, 20))) {
        return rc;
    }
    case_figure("%zu B copied, then binds", CAP * ROW);
    return 0;
}

// A prompt grows one cell per step with the read extent padded to 4 cells. The step whose extent crosses the cap
// and all later steps run on the host. A later removal brings the extent back under the cap, but the mirror has
// missed the host-form rows and binds again only after a refill.
static int case_mirror_growth() {
    using namespace mirror_fixture;
    fixture f;
    CHECK(f.ready, "the fixture fills its mirror");
    std::vector<uint8_t> device;
    size_t               bound = 0;
    size_t               host  = 0;
    for (size_t cell = 4; cell < CELLS - 4; ++cell) {
        const size_t      extent = (cell + 4) / 4 * 4;
        const mirror_step s      = step_at(cell, extent, static_cast<uint8_t>(20 + cell));
        if (extent <= CAP) {
            if (int rc = binds(f, s)) {
                return rc;
            }
            device = f.m->mirror_bytes();
            ++bound;
        } else {
            if (int rc = refuses(f, s, kv_loan_test::MIRROR_CLASS_B_PADDED_READ)) {
                return rc;
            }
            f.m->run_host(s);
            CHECK(f.m->mirror_bytes() == device, "a host-form step leaves the mirror alone");
            ++host;
        }
        CHECK_EQ(f.m->host_bytes()[cell * ROW], 20 + cell, "the host tensor holds the step's row");
    }
    CHECK_EQ(bound, 4, "cells 4 to 7 run on the device");
    CHECK_EQ(host, 4, "cells 8 to 11 run on the host");

    if (int rc = refuses(f, step_at(2, 4, 90), kv_loan_test::MIRROR_CLASS_C_REPOOL)) {
        return rc;
    }
    CHECK(f.m->refill(), "a refill brings the mirror back");
    if (int rc = binds(f, step_at(2, 4, 90))) {
        return rc;
    }
    CHECK_EQ(f.m->escaped(), 0, "no bound step left the cap");
    case_figure("%zu steps bound, %zu on the host, rebound after a refill", bound, host);
    return 0;
}

// llama.cpp-5n7k: the device room model. 2 layers of 64 cells, a room of 32 cells, reads padded to 8 cells, pools of 4.
namespace room_fixture {

using kv_loan_test::room;
using kv_loan_test::room_step;

static constexpr uint32_t LAYERS = 2;
static constexpr size_t   CELLS  = 64;
static constexpr size_t   CAP    = 32;
static constexpr size_t   PAD    = 8;
static constexpr size_t   POOL   = 4;

// The room under test and a reference that has no slots, so it runs every step in host form.
struct fixture {
    ggml_sycl::kv_tenant_slots slots;
    ggml_sycl::kv_tenant_slots no_slots;
    std::unique_ptr<room>      r;
    std::unique_ptr<room>      ref;
    size_t                     next = 0;  // the next free cell

    explicit fixture(uint32_t slot_layers = LAYERS) {
        for (uint32_t l = 0; l < slot_layers; ++l) {
            (void) slots.add("kv_room", l, std::make_shared<int>(0), CAP * room::ROW);
        }
        r   = std::make_unique<room>(slots, LAYERS, CELLS);
        ref = std::make_unique<room>(no_slots, LAYERS, CELLS);
        // KRT_ROOM_OFF=<rule number> switches one rule off, to capture the RED line of its case.
        if (const char * off = std::getenv("KRT_ROOM_OFF")) {
            r->disabled_rule = std::atoi(off);
        }
    }

    // The step of a batch of `tokens` at the next cells. A batch that completes no pool rewrites the pooled half of
    // cell 0, as the padded entry of the real graph does. Unused pool reads name the first cell of the batch.
    room_step step(size_t tokens, uint8_t value) const {
        room_step s;
        s.value = value;
        for (size_t c = next; c < next + tokens; ++c) {
            s.rows.push_back(c);
            if (c % POOL == POOL - 1) {
                s.pool_rows.push_back(c);
            }
        }
        if (s.pool_rows.empty()) {
            s.pool_rows.push_back(0);
        }
        for (size_t c = POOL - 1; c < next + tokens; c += POOL) {
            s.pool_reads.push_back(c);
        }
        s.pool_reads.push_back(next);
        s.read_extent = (next + tokens + PAD - 1) / PAD * PAD;
        return s;
    }

    // Both runs take the step. False when the two disagree on whether it worked.
    bool run(const room_step & s) { return r->decode(s) == ref->decode(s); }

    bool batch(size_t tokens, uint8_t value) {
        const room_step s = step(tokens, value);
        next += tokens;
        return run(s);
    }

    // Everything a caller can see is what the host-only run shows: the host bytes and what every step read.
    bool same() {
        for (uint32_t l = 0; l < LAYERS; ++l) {
            const std::vector<uint8_t> * bytes = r->host(l);
            if (!bytes || *bytes != *ref->host(l)) {
                return false;
            }
        }
        r->drain();
        return r->results() == ref->results() && r->escaped() == 0;
    }
};

}  // namespace room_fixture

// A: a reader nobody taught about the room (state save, K-shift) asks for the host bytes in the middle of decode.
static int case_room_a_host_access() {
    using namespace room_fixture;
    fixture f;
    CHECK(f.batch(10, 20) && f.batch(1, 40) && f.batch(1, 50), "a prompt and two decode steps");
    CHECK(f.r->on_device(), "decode runs in the room");
    const std::vector<uint8_t> * bytes = f.r->host(1);
    f.r->drain();
    CHECK(bytes && *bytes == *f.ref->host(1), "the reader sees the rows the device wrote");
    CHECK(!f.r->on_device(), "the access took the authority back");
    CHECK(f.same(), "the run equals the host-only run");
    case_figure("%zu B handed back for one read", f.r->copied_bytes() - 10 * LAYERS * f.r->ROW);
    return 0;
}

// B: decode steps rewrite the pooled half of cells below their own: a re-pooled block and the padded entry.
static int case_room_b_pool_row() {
    using namespace room_fixture;
    fixture f;
    CHECK(f.batch(10, 20) && f.batch(1, 40), "a prompt and a decode step");
    room_step s = f.step(1, 50);
    s.pool_rows = { 5 };
    CHECK(f.run(s), "a step that re-pools into cell 5");
    CHECK(f.same(), "the pooled rows below the frontier come back");
    case_figure("cells 0 and 5 come back beside cells %d and %d", 10, 11);
    return 0;
}

// C: the graph fails after its writes. The cells it wrote below the frontier are live.
static int case_room_c_failed_step() {
    using namespace room_fixture;
    fixture f;
    CHECK(f.batch(10, 20) && f.batch(1, 40), "a prompt and a decode step");
    room_step s = f.step(1, 50);
    s.pool_rows = { 5 };
    s.fails     = true;
    CHECK(f.run(s), "the step fails in both runs");
    CHECK(f.same(), "the rows of the failed step come back");
    case_figure("the rows of the failed step come back");
    return 0;
}

// D: each of the four accesses of a step at the first cell past the cap, and the same access at the last cell.
static int case_room_d_past_room() {
    using namespace room_fixture;
    for (int access = 0; access < 4; ++access) {
        for (size_t cell : { CAP - 1, CAP }) {
            fixture f;
            CHECK(f.batch(10, 20) && f.batch(1, 40), "a prompt and a decode step");
            room_step s = f.step(1, 50);
            switch (access) {
                case 0:
                    s.rows = { cell };
                    break;
                case 1:
                    s.pool_rows = { cell };
                    break;
                case 2:
                    s.pool_reads = { cell };
                    break;
                default:
                    s.read_extent = cell + 1;
                    break;
            }
            CHECK(f.run(s), "the step runs in one of the two forms");
            CHECK_EQ(f.r->on_device(), cell < CAP, "the form follows the cap");
            f.r->drain();
            CHECK_EQ(f.r->escaped(), 0, "no access leaves the room");
            CHECK(f.same(), "the run equals the host-only run");
        }
    }
    case_figure("4 accesses: cell %zu runs in the room, cell %zu on the host", CAP - 1, CAP);
    return 0;
}

// E: a prompt batch after decode runs in host form, whatever room is left.
static int case_room_e_batch_shape() {
    using namespace room_fixture;
    fixture f;
    CHECK(f.batch(6, 20), "a prompt");
    CHECK(!f.r->on_device(), "a prompt stays in host form");
    for (size_t i = 0; i < room::MIN_STAY; ++i) {
        CHECK(f.batch(1, 40), "a decode step");
        CHECK(f.r->on_device(), "decode runs in the room");
    }
    CHECK(f.batch(2, 60), "a second prompt");
    CHECK(!f.r->on_device(), "a batch of two tokens takes the authority back");
    CHECK(f.same(), "the run equals the host-only run");
    case_figure("1 token in the room, 2 tokens on the host");
    return 0;
}

// F: between two stays the host rewrites cells below the frontier: a removal and a new prompt, then a restore.
static int case_room_f_host_mark() {
    using namespace room_fixture;
    fixture f;
    CHECK(f.batch(12, 20), "a prompt");
    for (size_t i = 0; i < room::MIN_STAY; ++i) {
        CHECK(f.batch(1, 40), "a decode step");
    }
    f.next = 4;
    CHECK(f.batch(6, 90), "a new prompt over the removed cells");
    for (size_t i = 0; i < room::MIN_STAY; ++i) {
        CHECK(f.batch(1, 100), "a decode step");
    }
    CHECK(f.r->on_device(), "decode is back in the room");
    CHECK(f.r->edit_host(1, 2, 7) && f.ref->edit_host(1, 2, 7), "a restore writes cells 1 and 2");
    CHECK(f.batch(1, 120), "a decode step");
    CHECK(f.r->on_device(), "decode is back in the room");
    CHECK(f.same(), "decode reads what the host wrote");
    case_figure("a prompt over cells 4 to 9 and a restore of cells 1 and 2 reach the room");
    return 0;
}

// G: every single copy of both moves fails once. The side that held the authority keeps it, and the move is repeated.
static int case_room_g_partial_move() {
    using namespace room_fixture;
    size_t faults = 0;
    for (size_t n = 1;; ++n) {
        fixture f;
        CHECK(f.batch(10, 20), "a prompt");
        f.r->fail_copy = n;
        CHECK(f.batch(1, 40), "the step runs, in host form when the move in failed");
        CHECK_EQ(f.r->on_device(), f.r->fail_copy != 0, "a failed move in leaves the authority with the host");
        CHECK(f.batch(1, 50), "the next step");
        const bool pending = f.r->fail_copy != 0;
        const bool back    = f.r->leave();
        CHECK_EQ(back, !pending || f.r->fail_copy != 0, "a failed copy is reported");
        CHECK_EQ(f.r->on_device(), !back, "a failed move back leaves the authority with the room");
        CHECK(f.batch(1, 60) && f.batch(2, 70), "decode goes on");
        const bool armed = f.r->fail_copy != 0;
        CHECK(f.same(), "no fault loses a row");
        if (armed) {
            break;
        }
        ++faults;
    }
    CHECK(faults >= 2 * 3 * LAYERS, "both moves saw a fault at each of their copies");
    case_figure("%zu faults, no row lost", faults);
    return 0;
}

// H: a graph has the shape of the step but was built for the other form.
static int case_room_h_graph_form() {
    using namespace room_fixture;
    fixture f;
    CHECK(f.batch(10, 20), "a prompt");
    f.r->fail_copy = 1;
    CHECK(f.batch(1, 40), "the first decode step stays in host form");
    CHECK(f.batch(1, 50), "the next step has the same shape");
    CHECK(f.r->on_device(), "it runs in the room");
    CHECK(f.same(), "it ran on the bytes of the room");
    case_figure("%zu graphs built for a prompt and one shape in two forms", f.r->plans());
    return 0;
}

// I: steps are still queued when the authority goes back.
static int case_room_i_queued_work() {
    using namespace room_fixture;
    fixture f;
    CHECK(f.batch(10, 20), "a prompt");
    for (size_t i = 0; i < room::MIN_STAY; ++i) {
        CHECK(f.batch(1, 40), "a decode step");
    }
    CHECK_EQ(f.r->results().size(), 1, "the decode steps are queued, not run");
    CHECK_EQ(f.r->waits(), 0, "the move in and the decode steps wait for nothing");
    CHECK(f.batch(2, 60), "a prompt");
    CHECK_EQ(f.r->waits(), 1, "the move back waits once");
    CHECK(f.same(), "the queued rows came back");
    case_figure("%zu steps queued, 1 wait", room::MIN_STAY);
    return 0;
}

// J: the context goes away with steps queued and a recording that names the room.
static int case_room_j_release() {
    using namespace room_fixture;
    fixture f;
    CHECK(f.batch(10, 20) && f.batch(1, 40) && f.batch(1, 50), "a prompt and two decode steps");
    const size_t copied = f.r->copied_bytes();
    f.r->release();
    f.r->drain();
    CHECK_EQ(f.r->escaped(), 0, "no queued step runs after the release");
    CHECK(!f.r->recorded(), "no recording names the released room");
    CHECK(!f.slots.any_claimed(), "no claim is left");
    CHECK_EQ(f.r->copied_bytes(), copied, "a release copies nothing back");
    case_figure("%zu B copied back at the release", f.r->copied_bytes() - copied);
    return 0;
}

// K: the second layer has no slot, so no layer moves.
static int case_room_k_all_layers() {
    using namespace room_fixture;
    fixture f(1);
    CHECK(f.batch(10, 20) && f.batch(1, 40) && f.batch(1, 50), "a prompt and two decode steps");
    CHECK(!f.r->on_device(), "decode stays in host form");
    CHECK(!f.slots.any_claimed(), "the refused move leaves no claim");
    CHECK_EQ(f.r->copied_bytes(), 0, "the refused move copies nothing");
    CHECK(f.same(), "the run equals the host-only run");
    case_figure("1 of %d slots, no move", (int) LAYERS);
    return 0;
}

// L: one-token batches alternate with batches of two, as with a draft model.
static int case_room_l_short_stay() {
    using namespace room_fixture;
    fixture f;
    CHECK(f.batch(4, 20), "a prompt");
    for (size_t i = 0; i < 6; ++i) {
        CHECK(f.batch(1, 40) && f.batch(2, 60), "a decode step and a batch of two");
    }
    CHECK_EQ(f.r->moves(), 2, "one stay, then none until decode is steady");
    f.next = 4;
    for (size_t i = 0; i < room::MIN_STAY; ++i) {
        CHECK(!f.r->on_device(), "not yet steady");
        CHECK(f.batch(1, 80), "a decode step");
    }
    CHECK(f.r->on_device(), "steady decode is back in the room");
    CHECK(f.same(), "the run equals the host-only run");
    case_figure("2 moves in 6 rounds, back after %zu one-token batches", room::MIN_STAY);
    return 0;
}

// Three turns and a state save in the middle of the last one, with the price of each move.
static int case_room_turns() {
    using namespace room_fixture;
    fixture      f;
    const size_t cell = LAYERS * room::ROW;
    CHECK(f.batch(9, 20), "prompt 1");
    CHECK(f.batch(1, 30), "decode 1");
    CHECK_EQ(f.r->copied_bytes(), 9 * cell, "the first move in copies the prompt");
    CHECK_EQ(f.r->copies(), 3 * LAYERS, "in one copy for each tenant");
    for (size_t i = 1; i < room::MIN_STAY; ++i) {
        CHECK(f.batch(1, 30), "decode 1");
    }
    size_t bytes = f.r->copied_bytes();
    CHECK_EQ(bytes, 9 * cell, "decode copies nothing");
    CHECK(f.batch(3, 50), "prompt 2");
    CHECK_EQ(f.r->copied_bytes() - bytes, (room::MIN_STAY + 1) * cell, "the way back copies the steps and cell 0");
    bytes = f.r->copied_bytes();
    CHECK(f.batch(1, 60), "decode 2");
    CHECK_EQ(f.r->copied_bytes() - bytes, 3 * cell, "the second move in copies the new prompt only");
    bytes = f.r->copied_bytes();

    const size_t plans = f.r->plans();
    CHECK(f.r->host(0) != nullptr, "a state save");
    CHECK_EQ(f.r->copied_bytes() - bytes, 2 * cell, "the save copies the one step since, and cell 0");
    bytes = f.r->copied_bytes();
    CHECK_EQ(f.r->waits(), 2, "one wait for each way back");
    CHECK(f.batch(1, 60), "decode goes on");
    CHECK(!f.r->on_device(), "in host form, because the stay was short");
    CHECK_EQ(f.r->copied_bytes(), bytes, "which copies nothing");
    CHECK(f.r->plans() > plans, "and builds a host graph");
    CHECK(f.same(), "the run equals the host-only run");
    case_figure("in 9 cells, back %zu, in 3, back 2; no copy in decode", room::MIN_STAY + 1);
    return 0;
}

// 400 runs of 60 random operations against the host-only run. The seed is fixed.
static int case_room_random() {
    using namespace room_fixture;
    uint32_t   seed = 12345;
    const auto pick = [&](uint32_t n) {
        seed = seed * 1103515245u + 12345u;
        return (seed >> 16) % n;
    };
    size_t moves = 0;
    size_t steps = 0;
    for (int run = 0; run < 400; ++run) {
        fixture f;
        for (int op = 0; op < 60; ++op) {
            const uint8_t value = static_cast<uint8_t>(pick(200) + 1);
            const size_t  kind  = pick(20);
            if (kind == 0 && f.next > 1) {
                f.next = 1 + pick(static_cast<uint32_t>(f.next - 1));  // a removal: metadata only
            } else if (kind == 1) {
                const size_t first = pick(CELLS - 4);
                CHECK(f.r->edit_host(first, 3, value) && f.ref->edit_host(first, 3, value), "an edit");
            } else if (kind == 2) {
                CHECK(f.r->host(0) != nullptr, "a state save");
            } else if (kind == 3) {
                f.r->drain();
            } else {
                const size_t tokens = kind == 4 ? 2 + pick(6) : 1;
                if (f.next + tokens > CELLS) {
                    f.next = 1 + pick(20);
                }
                room_step s = f.step(tokens, value);
                if (pick(8) == 0) {
                    s.pool_rows.push_back(pick(static_cast<uint32_t>(f.next + tokens)));
                }
                s.fails = pick(16) == 0;
                CHECK(f.run(s), "both runs report the same");
                f.next += s.fails ? 0 : tokens;
                steps += f.r->on_device();
            }
        }
        CHECK(f.same(), "the run equals the host-only run");
        moves += f.r->moves();
    }
    CHECK(moves > 400 && steps > 4000, "the room was in use");
    case_figure("%zu moves, %zu steps in the room", moves, steps);
    return 0;
}

// Runs a case unless KRT_ONLY names another one (a RED capture runs one case alone).
static int run_case(const char * name, int (*fn)()) {
    const char * only = std::getenv("KRT_ONLY");
    if (only != nullptr && std::string(only) != name) {
        return 0;
    }
    g_case_figure.clear();
    const int rc = fn();
    if (rc == LLAMA_TEST_EXIT_SKIP) {  // ctest's skip code: say so, so a skipped case is never mistaken for a pass
        std::fprintf(stderr, "case %s SKIPPED: it proves nothing on this platform\n", name);
        return 0;
    }
    if (rc != 0) {
        std::fprintf(stderr, "case %s failed\n", name);
    } else {
        std::printf("PASS: case %s%s%s\n", name, g_case_figure.empty() ? "" : ": ", g_case_figure.c_str());
    }
    return rc;
}

int main() {
    // 1. identity: already fits -> zero demotions, bytes unchanged
    {
        auto r = plan_runtime_kv_demotion(make_input(1000, 900, 100, 10, 4));
        CHECK(r.fits, "case 1: fits");
        CHECK(r.demoted_layers.empty(), "case 1: no demotions");
        CHECK_EQ(r.vram_bytes_after, 900, "case 1: vram_bytes_after unchanged");
    }
    // 2. exact boundary: vram_bytes == budget is ADMITTED with zero demotions
    {
        auto r = plan_runtime_kv_demotion(make_input(1000, 1000, 100, 10, 4));
        CHECK(r.fits, "case 2: exact boundary fits");
        CHECK(r.demoted_layers.empty(), "case 2: no demotions at exact boundary");
    }
    // 3. one-layer overshoot demotes exactly the LAST full-attn layer
    {
        auto r = plan_runtime_kv_demotion(make_input(1000, 1050, 100, 10, 6));
        CHECK(r.fits, "case 3: fits after one demotion");
        CHECK_EQ(r.demoted_layers.size(), 1, "case 3: exactly one demotion");
        CHECK_EQ(r.demoted_layers[0], 4, "case 3: demotes last full-attn layer (4)");
        CHECK_EQ(r.vram_bytes_after, 950, "case 3: vram_bytes_after reduced by one layer");
        CHECK_EQ(r.host_kv_bytes_added, 100, "case 3: host_kv_bytes_added == one layer");
    }
    // 4. multi-layer overshoot demotes latest-first until fit
    {
        auto r = plan_runtime_kv_demotion(make_input(1000, 1250, 100, 10, 6));
        CHECK(r.fits, "case 4: fits after multiple demotions");
        CHECK(r.demoted_layers == (std::vector<int>{ 4, 2, 0 }), "case 4: demotes latest-first 4,2,0");
        CHECK_EQ(r.vram_bytes_after, 950, "case 4: vram_bytes_after settles at 950");
    }
    // 5. SWA layers are never demoted, even when insufficient
    {
        auto r = plan_runtime_kv_demotion(make_input(100, 500, 100, 10, 4));
        // full-attn layers 0,2 demoted (200 recovered) -> 300 > 100 budget: no fit
        CHECK(!r.fits, "case 5: cannot fit without demoting SWA layers");
        // Non-vacuous: an empty demoted_layers would satisfy the loop below by
        // never iterating, so pin the count before checking parity.
        CHECK_EQ(r.demoted_layers.size(), 2, "case 5: both full-attn layers demoted");
        for (int l : r.demoted_layers) {
            CHECK(l % 2 == 0, "case 5: only full-attn (even) layers demoted");
        }
    }
    // 6. layers already on host are not re-demoted or double-counted
    {
        auto in         = make_input(1000, 1050, 100, 10, 6);
        in.kv_device[4] = -1;  // pre-demoted
        auto r          = plan_runtime_kv_demotion(in);
        CHECK(r.fits, "case 6: fits");
        CHECK(r.demoted_layers == (std::vector<int>{ 2 }), "case 6: only layer 2 newly demoted");
    }
    // 7. a single layer's KV exceeds the remaining total VRAM: refuse without
    // wrapping vram_bytes_after (size_t underflow would report a huge total
    // instead of "did not fit").
    {
        kv_demotion_input in;
        in.vram_budget = 0;
        in.vram_bytes  = 50;
        in.layer_kv_bytes.assign(3, 100);
        in.kv_device.assign(3, 0);
        in.swa_layer_mask.assign(3, 0);
        auto r = plan_runtime_kv_demotion(in);
        CHECK(!r.fits, "case 7: cannot fit without wrapping");
        CHECK_EQ(r.vram_bytes_after, 50, "case 7: vram_bytes_after unchanged, no underflow");
        CHECK_EQ(r.host_kv_bytes_added, 0, "case 7: no bytes added");
    }
    // 8. llama.cpp-3aos: a device-resident, non-SWA layer with
    // layer_kv_bytes[l] == 0 (e.g. a SHARED layer that holds no
    // independent KV of its own) must never be demoted -- there is nothing
    // for it to give back, and counting it would silently manufacture
    // phantom VRAM savings.
    {
        auto in              = make_input(1000, 1050, 100, 10, 6);
        in.layer_kv_bytes[4] = 0;  // layer 4 (full-attn slot) holds no KV of its own
        auto r               = plan_runtime_kv_demotion(in);
        // Layer 4 cannot be demoted (0 bytes); the next full-attn layer (2)
        // is demoted instead to reach the same 950 target.
        CHECK(r.fits, "case 8: fits by demoting the next real full-attn layer");
        CHECK(r.demoted_layers == (std::vector<int>{ 2 }), "case 8: layer 4 (0 bytes) skipped, layer 2 demoted");
        CHECK_EQ(r.vram_bytes_after, 950, "case 8: vram_bytes_after reduced by layer 2's real bytes");
        CHECK_EQ(r.host_kv_bytes_added, 100, "case 8: host_kv_bytes_added == layer 2's bytes, not layer 4's 0");
    }
    // 9. The KV+weight capacity of a device is the shared arena zone when one
    // exists, never the larger budget the zone was carved from: the B70 at
    // GGML_SYCL_VRAM_BUDGET_PCT=22 has a 5136 MB budget but a 3856 MB zone.
    {
        const size_t mb = 1024 * 1024;
        CHECK_EQ(kv_weight_capacity(5136 * mb, 3856 * mb), 3856 * mb, "case 9: zone below budget wins");
        CHECK_EQ(kv_weight_capacity(3000 * mb, 3856 * mb), 3000 * mb, "case 9: budget below zone wins");
        CHECK_EQ(kv_weight_capacity(5136 * mb, 0), 5136 * mb, "case 9: no arena zone -> budget");
    }
    // 10. The measured split (Mistral 7B, n_ctx=2048): device 0 holds layers
    // 0-29 with 3683.8 MB of weights in a 3856 MB zone, device 1 holds 30-31.
    // As plan_runtime_kv_residency() calls it, the capacity is the live KV
    // headroom the weights left (172.2 MB) less the slack of the 30 resident
    // layers, which fits 21 of device 0's 8 MB layers: exactly 21..29 demote,
    // and device 1's layers are never touched by device 0's pass.
    {
        const size_t        mb = 1024 * 1024;
        kv_device_fit_input in;
        in.device   = 0;
        in.capacity = (3856 * mb - (3683 * mb + 819 * mb / 1000)) - 30 * kv_alloc_slack_per_layer;
        in.layer_kv_bytes.assign(32, 8 * mb);
        in.kv_device.assign(32, 0);
        in.kv_device[30] = 1;
        in.kv_device[31] = 1;
        in.swa_layer_mask.assign(32, 0);
        auto r = plan_device_kv_fit(in);
        CHECK(r.fits, "case 10: device 0 fits after demotion");
        CHECK_EQ(r.demoted_layers.size(), 9, "case 10: nine layers demoted");
        CHECK_EQ(r.demoted_layers.front(), 29, "case 10: latest device-0 layer first");
        CHECK_EQ(r.demoted_layers.back(), 21, "case 10: stops at layer 21");
        CHECK_EQ(r.host_kv_bytes_added, 72 * mb, "case 10: 72 MB of KV moves to host");

        in.device   = 1;
        in.capacity = (676 * mb - 234 * mb) - 2 * kv_alloc_slack_per_layer;
        auto r1     = plan_device_kv_fit(in);
        CHECK(r1.fits, "case 10: device 1 fits");
        CHECK(r1.demoted_layers.empty(), "case 10: device 1 demotes nothing");
    }
    // 11. The same split at n_ctx=1024 (4 MB layers) fits with no demotion.
    {
        const size_t        mb = 1024 * 1024;
        kv_device_fit_input in;
        in.device   = 0;
        in.capacity = (3856 * mb - (3683 * mb + 819 * mb / 1000)) - 30 * kv_alloc_slack_per_layer;
        in.layer_kv_bytes.assign(32, 4 * mb);
        in.kv_device.assign(32, 0);
        in.kv_device[30] = 1;
        in.kv_device[31] = 1;
        in.swa_layer_mask.assign(32, 0);
        auto r = plan_device_kv_fit(in);
        CHECK(r.fits, "case 11: fits");
        CHECK(r.demoted_layers.empty(), "case 11: nothing demoted");
    }
    // 12. No KV headroom left at all (the weights filled the zone): every layer
    // moves to the host tier and the context still fits, with no KV on the
    // device -- never shrink context.
    {
        kv_device_fit_input in;
        in.device   = 0;
        in.capacity = 0;
        in.layer_kv_bytes.assign(2, 10);
        in.kv_device.assign(2, 0);
        in.swa_layer_mask.assign(2, 0);
        auto r = plan_device_kv_fit(in);
        CHECK(r.fits, "case 12: fits with every layer on the host tier");
        CHECK_EQ(r.demoted_layers.size(), 2, "case 12: both layers demoted");
        CHECK_EQ(r.vram_bytes_after, 0, "case 12: no KV left on the device");
    }
    // 13. A block's KV owner: the one device every KV-holding layer uses, -2
    // when they disagree (a demoted layer inside a device block), -1 with no
    // KV at all. Layers with no KV of their own do not vote.
    {
        std::vector<int>    kv_dev   = { 0, 0, -1, 0, 1, 1 };
        std::vector<size_t> kv_bytes = { 8, 8, 8, 0, 8, 8 };
        CHECK_EQ(layer_block_kv_device(kv_dev, kv_bytes, 0, 1), 0, "case 13: uniform block");
        CHECK_EQ(layer_block_kv_device(kv_dev, kv_bytes, 0, 2), -2, "case 13: demoted layer makes it mixed");
        CHECK_EQ(layer_block_kv_device(kv_dev, kv_bytes, 3, 3), -1, "case 13: no KV -> -1");
        CHECK_EQ(layer_block_kv_device(kv_dev, kv_bytes, 3, 5), 1, "case 13: KV-less layer does not vote");
        CHECK_EQ(layer_block_kv_device(kv_dev, kv_bytes, 4, 9), 1, "case 13: range clamped to the vectors");
    }
    // 14. Only a new KV shape re-decides residency. The load-time plan always
    // does; a republish that changes nothing the KV size depends on (the auto
    // micro-batch trial) keeps the published residency.
    {
        kv_shape published;
        published.runtime   = true;
        published.n_ctx     = 2048;
        published.n_seq_max = 1;
        kv_shape next       = published;
        CHECK(!kv_shape_changed(published, next), "case 14: same shape keeps residency");
        kv_shape load = published;
        load.runtime  = false;
        CHECK(kv_shape_changed(load, next), "case 14: the load-time plan is always re-decided");
        next.n_ctx = 512;
        CHECK(kv_shape_changed(published, next), "case 14: n_ctx");
        next           = published;
        next.n_seq_max = 4;
        CHECK(kv_shape_changed(published, next), "case 14: n_seq_max");
        next            = published;
        next.kv_unified = true;
        CHECK(kv_shape_changed(published, next), "case 14: kv_unified");
        next          = published;
        next.swa_full = true;
        CHECK(kv_shape_changed(published, next), "case 14: swa_full");
    }
    // 15. Demote at a large context, then a small one gets the load-time
    // residency back: the split with 172.2 MB of live headroom on device 0.
    // The slack (30 resident layers x 64 KiB) does not change the count.
    {
        const size_t       mb = 1024 * 1024;
        kv_residency_input in;
        in.load_kv_device.assign(32, 0);
        in.load_kv_device[30] = 1;
        in.load_kv_device[31] = 1;
        in.swa_layer_mask.assign(32, 0);
        in.devices   = { 0, 1 };
        in.available = { 172 * mb + 205 * mb / 1000, 442 * mb };
        in.layer_kv_bytes.assign(32, 8 * mb);
        auto big = plan_runtime_kv_residency(in);
        CHECK(big.fits, "case 15: n_ctx=2048 fits after demotion");
        CHECK_EQ(big.per_device[0].demoted_layers.size(), 9, "case 15: nine layers demoted on device 0");
        CHECK(big.per_device[1].demoted_layers.empty(), "case 15: device 1 keeps its layers");
        for (int l = 0; l < 32; ++l) {
            const int want = l >= 21 && l <= 29 ? -1 : in.load_kv_device[l];
            CHECK_EQ(big.kv_device[l], want, "case 15: layers 21..29 on host, the rest where the planner put them");
        }

        in.layer_kv_bytes.assign(32, 2 * mb);  // n_ctx=512
        auto small = plan_runtime_kv_residency(in);
        CHECK(small.fits, "case 15: n_ctx=512 fits");
        CHECK(small.kv_device == in.load_kv_device, "case 15: the load-time residency comes back");
    }
    // 16. KV that does not fit with every full-attention layer demoted places
    // its SWA layers on the host tier too, full-attention first, instead of
    // refusing the context. When full-attention demotion is enough, SWA stays.
    {
        kv_residency_input in;
        in.load_kv_device = { 0, 0 };
        in.layer_kv_bytes = { 100, 100 };
        in.swa_layer_mask = { 1, 0 };
        in.devices        = { 0 };
        in.available      = { 50 + 2 * kv_alloc_slack_per_layer };
        auto r            = plan_runtime_kv_residency(in);
        CHECK(r.fits, "case 16: SWA KV over headroom is placed on the host tier, not refused");
        CHECK(r.per_device[0].demoted_layers == std::vector<int>({ 1, 0 }),
              "case 16: full-attention layer first, then the SWA layer");
        CHECK(r.kv_device == std::vector<int>({ -1, -1 }), "case 16: both layers on the host tier");

        in.available = { 100 + 2 * kv_alloc_slack_per_layer };
        auto enough  = plan_runtime_kv_residency(in);
        CHECK(enough.fits && enough.kv_device == std::vector<int>({ 0, -1 }),
              "case 16: the SWA layer stays when full-attention demotion is enough");
    }
    // 17. The slack is enough for the arena allocator: layers admitted against
    // exactly sum(bytes) + n * slack of headroom all place, one allocation at a
    // time and in two KV buffers, at the tiered allocator's 512-byte alignment.
    {
        const size_t        mb     = 1024 * 1024;
        std::vector<size_t> layers = { 8 * mb + 1, 8 * mb + 511, 128 * mb + 300, 3 * mb / 2 + 7, 1, 256 };
        size_t              sum    = 0;
        for (size_t b : layers) {
            sum += b;
        }
        tlsf_allocator arena(sum + layers.size() * kv_alloc_slack_per_layer);
        for (size_t pass = 0; pass < 2; ++pass) {  // full-attention buffer, then SWA buffer
            for (size_t i = pass; i < layers.size(); i += 2) {
                const size_t request = (layers[i] + 511) & ~size_t(511);
                const size_t before  = arena.used();
                CHECK(arena.allocate(request) != SIZE_MAX, "case 17: an admitted layer places");
                CHECK(arena.used() - before <= layers[i] + kv_alloc_slack_per_layer,
                      "case 17: one allocation costs at most its bytes plus the slack");
            }
        }
    }
    // 18. Two same-shape contexts against one device. The first is admitted
    // and allocates its KV; the second, not yet admitted, re-fits against the
    // headroom A left and places its overflow on the host tier through the
    // plan -- and the allocator's backstop never fires.
    {
        const size_t       mb = 1024 * 1024;
        kv_residency_input in;
        in.load_kv_device.assign(32, 0);
        in.layer_kv_bytes.assign(32, 8 * mb);
        in.swa_layer_mask.assign(32, 0);
        in.devices   = { 0 };
        in.available = { 300 * mb };
        kv_shape load;
        kv_shape shape;
        shape.runtime   = true;
        shape.n_ctx     = 2048;
        shape.n_seq_max = 1;

        // Admission's demand on device 0: every resident layer plus its slack.
        auto demand = [&](const std::vector<int> & kv_device) {
            size_t bytes = 0;
            for (size_t l = 0; l < kv_device.size(); ++l) {
                bytes += kv_device[l] == 0 ? in.layer_kv_bytes[l] + kv_alloc_slack_per_layer : 0;
            }
            return bytes;
        };

        // Context A: the load-time plan is re-decided and all 32 layers fit.
        CHECK(kv_residency_needs_refit(load, shape, false), "case 18: A is decided");
        auto a = plan_runtime_kv_residency(in);
        CHECK(a.fits && a.per_device[0].demoted_layers.empty(), "case 18: A keeps every layer on the device");
        size_t a_bytes = 0;
        for (int l = 0; l < 32; ++l) {
            a_bytes += a.kv_device[l] == 0 ? in.layer_kv_bytes[l] : 0;
        }
        const size_t shared_available = in.available[0] - a_bytes;  // A's KV is allocated

        // Context B: same shape, published residency is A's.
        const bool       refit = kv_residency_needs_refit(shape, shape, false);
        std::vector<int> b_kv  = a.kv_device;
        if (refit) {
            in.available = { shared_available };
            auto b       = plan_runtime_kv_residency(in);
            CHECK(b.fits, "case 18: B fits after demotion");
            b_kv = b.kv_device;
        }
        size_t b_bytes = 0;
        for (int l = 0; l < 32; ++l) {
            b_bytes += b_kv[l] == 0 ? in.layer_kv_bytes[l] : 0;
        }
        CHECK(!kv_admission_mismatch(b_bytes, shared_available), "case 18: the allocator backstop never fires");
        CHECK(refit, "case 18: the second same-shape context re-fits");
        CHECK(demand(b_kv) <= shared_available, "case 18: B's admitted demand fits");
        CHECK(b_bytes < a_bytes, "case 18: B's overflow is on the host tier");
    }
    // 19. An admitted context's same-shape republish (its micro-batch trial;
    // its KV is allocated, so the live headroom no longer covers it) keeps its
    // residency. A new context always re-fits, from the load-time residency,
    // so it gets full device residency when that fits even if the published
    // residency is more demoted.
    {
        kv_shape shape;
        shape.runtime   = true;
        shape.n_ctx     = 2048;
        shape.n_seq_max = 1;
        CHECK(!kv_residency_needs_refit(shape, shape, true),
              "case 19: an admitted context's republish keeps its residency");
        CHECK(kv_residency_needs_refit(shape, shape, false), "case 19: a new context re-fits");

        kv_residency_input in;
        in.load_kv_device = { 0, 0, 0, 0 };
        in.layer_kv_bytes = { 64, 64, 64, 64 };
        in.swa_layer_mask = { 0, 0, 0, 0 };
        in.devices        = { 0 };
        in.available      = { 256 + 4 * kv_alloc_slack_per_layer };

        const std::vector<int> published = { 0, 0, -1, -1 };  // an earlier, larger context's residency
        auto                   r         = plan_runtime_kv_residency(in);
        CHECK(r.fits && r.kv_device == in.load_kv_device,
              "case 19: a new context that fits gets full device residency");
        CHECK(r.kv_device != published, "case 19: it does not inherit the published residency");
    }
    // 20. A layer of device 0's KV buffer that the plan gives to device 1 is in
    // device 1's VRAM, although device 0's tier layout marks it off-device.
    {
        CHECK(kv_buffer_layer_owner(true, 1, false, 0, false) == 1,
              "case 20: another device's layer is device VRAM, not host memory");
        CHECK(kv_buffer_layer_owner(true, 0, true, 0, false) == 0, "case 20: this device's layer");
        CHECK(kv_buffer_layer_owner(true, -1, true, 0, false) == -1, "case 20: a demoted layer is host memory");
        CHECK(kv_buffer_layer_owner(false, -1, true, 0, false) == 0, "case 20: without a plan the layout decides");
        CHECK(kv_buffer_layer_owner(true, 0, true, 0, true) == -1, "case 20: GGML_SYCL_KV_HOST=1 is host memory");
    }
    // 21. A full arena KV zone leaves no KV headroom; only a device without an
    // arena uses the budget-based headroom.
    {
        CHECK_EQ(kv_vram_available(true, 0, 4096), 0, "case 21: a full KV zone is not a missing arena");
        CHECK_EQ(kv_vram_available(true, 512, 4096), 512, "case 21: the arena's KV zone");
        CHECK_EQ(kv_vram_available(false, 0, 4096), 4096, "case 21: no arena, the budget headroom");
    }
    // 22. On a split, each device's backend publishes the same context and
    // re-fits it. All of them publish before llama_kv_cache allocates that KV,
    // so each re-fit restarts from the load residency against headroom that
    // still includes it (plan_runtime_kv_residency is a pure function, so the
    // same input gives the same answer). Were one to run after the KV is
    // allocated, the headroom would no longer include it and it would demote
    // more; the publish ordering is pinned on the source
    // (test-sycl-kv-layer-sizing-source.py).
    {
        kv_residency_input in;
        in.load_kv_device = { 0, 0, 0, 1, 1, 1 };
        in.layer_kv_bytes = { 64, 64, 64, 64, 64, 64 };
        in.swa_layer_mask = { 0, 0, 0, 0, 0, 0 };
        in.devices        = { 0, 1 };
        in.available      = { 128 + 3 * kv_alloc_slack_per_layer, 192 + 3 * kv_alloc_slack_per_layer };
        auto before       = plan_runtime_kv_residency(in);
        CHECK(before.fits, "case 22: the re-fit before allocation fits");
        CHECK_EQ(before.per_device[0].demoted_layers.size(), 1, "case 22: device 0 demotes one layer");

        in.available[0] -= 2 * 64;  // after allocation: the headroom no longer includes the two resident layers
        auto late = plan_runtime_kv_residency(in);
        CHECK(late.per_device[0].demoted_layers.size() > before.per_device[0].demoted_layers.size(),
              "case 22: a re-fit after allocation would demote more");
    }
    // 23. GGML_SYCL_KV_HOT_LAYERS is read by value, as the tier manager reads
    // it: a count >= 0 overrides, -1 (or unset) does not.
    {
        CHECK(!kv_hot_layers_override_active(nullptr), "case 23: unset");
        CHECK(!kv_hot_layers_override_active("-1"), "case 23: -1 means off");
        CHECK(kv_hot_layers_override_active("0"), "case 23: 0 hot layers is an override");
        CHECK(kv_hot_layers_override_active("16"), "case 23: 16 hot layers");
    }
    // 24. Only a multi-device plan in GLOBAL cache mode reads no per-device
    // arena; every other combination reads the device's own zones.
    {
        CHECK(!kv_reads_device_arena(true, true), "case 24: multi-device GLOBAL has one zone for all devices");
        CHECK(kv_reads_device_arena(true, false), "case 24: multi-device PER_DEVICE");
        CHECK(kv_reads_device_arena(false, true), "case 24: single-device GLOBAL");
        CHECK(kv_reads_device_arena(false, false), "case 24: single-device PER_DEVICE");
    }
    // 25. A device's KV residency changed only when one of the layers it holds
    // at load moved between the published and the next plan. An absent layer
    // is on the host tier, like -1.
    {
        const auto load      = kv_device_map({ 0, 0, 1, 1 });
        const auto published = kv_device_map({ 0, -1, 1, 1 });
        auto       absent    = published;
        absent.erase(1);
        CHECK(!kv_device_residency_changed(load, published, published, 0), "case 25: same residency");
        CHECK(!kv_device_residency_changed(load, published, absent, 0),
              "case 25: an absent layer is the host tier, like -1");
        const auto other = kv_device_map({ 0, -1, 1, -1 });
        CHECK(!kv_device_residency_changed(load, published, other, 0), "case 25: only device 1 changed");
        CHECK(kv_device_residency_changed(load, published, other, 1), "case 25: device 1 demoted one more layer");
        const auto more = kv_device_map({ -1, -1, 1, 1 });
        CHECK(kv_device_residency_changed(load, published, more, 0), "case 25: device 0 demoted one more layer");
        CHECK(kv_device_residency_changed(load, more, published, 0), "case 25: device 0 got a layer back");
    }
    // 26. Optional layout copies yield before any KV layer demotes. The B50
    // Mistral Q4_0 run at GGML_SYCL_VRAM_BUDGET_PCT=60, -c 2048: 32 layers of
    // 8 MB, 84.4 MB of live headroom left beside 2869.8 MB of oneDNN WOQ
    // copies. Without the copies counted it demotes 22 layers, as that run did.
    {
        const size_t       mb = 1024 * 1024;
        kv_residency_input in;
        in.load_kv_device.assign(32, 0);
        in.swa_layer_mask.assign(32, 0);
        in.layer_kv_bytes.assign(32, 8 * mb);
        in.devices   = { 0 };
        in.available = { 84 * mb + 4 * mb / 10 };

        auto without = plan_runtime_kv_residency(in);
        CHECK(without.fits, "case 26: fits without the copies, by demotion");
        CHECK_EQ(without.per_device[0].demoted_layers.size(), 22, "case 26: 22 layers demoted without the copies");

        in.optional_layouts = { one_copy_beside_free(in.available[0], 2869 * mb + 8 * mb / 10) };
        auto r              = plan_runtime_kv_residency(in);
        CHECK(r.fits, "case 26: fits");
        CHECK(r.per_device[0].demoted_layers.empty(), "case 26: no KV layer demotes while copies can yield");
        CHECK(r.kv_device == in.load_kv_device, "case 26: all 32 layers stay on the device");
        CHECK_EQ(r.yield_bytes.size(), 1, "case 26: one yield per device");
        CHECK_EQ(r.yield_bytes[0], 32 * 8 * mb + 32 * kv_alloc_slack_per_layer - in.available[0],
                 "case 26: yields exactly the shortfall");
        CHECK(r.yields[0].groups == std::vector<std::vector<size_t>>({ { 0 } }), "case 26: the copy is the pick");
        CHECK_EQ(r.yields[0].kv_layers, 32, "case 26: every layer lands once it goes");
    }
    // 27. The same device at -c 32768 (128 MB a layer): by bytes every copy
    // yields and only what is still over demotes -- 9 layers instead of all 32.
    // The copy and the free space beside it are one extent, so the 23 layers
    // the bytes admit also land.
    {
        const size_t       mb = 1024 * 1024;
        kv_residency_input in;
        in.load_kv_device.assign(32, 0);
        in.swa_layer_mask.assign(32, 0);
        in.layer_kv_bytes.assign(32, 128 * mb);
        in.devices   = { 0 };
        in.available = { 84 * mb + 4 * mb / 10 };

        auto without = plan_runtime_kv_residency(in);
        CHECK_EQ(without.per_device[0].demoted_layers.size(), 32, "case 27: every layer demoted without the copies");

        in.optional_layouts = { one_copy_beside_free(in.available[0], 2869 * mb + 8 * mb / 10) };
        auto r              = plan_runtime_kv_residency(in);
        CHECK(r.fits, "case 27: fits");
        CHECK_EQ(r.yield_bytes[0], in.optional_layouts[0].bytes[0], "case 27: every copy yields");
        CHECK_EQ(r.yields[0].kv_layers, 23, "case 27: 23 layers land once it goes");
        CHECK_EQ(r.per_device[0].demoted_layers.size(), 9, "case 27: only the rest demotes");
    }
    // 28. Nothing yields while the KV fits, and a device without a shortfall
    // keeps its copies while another device yields.
    {
        const size_t       mb = 1024 * 1024;
        kv_residency_input in;
        in.load_kv_device = { 0, 0, 1, 1 };
        in.swa_layer_mask.assign(4, 0);
        in.layer_kv_bytes.assign(4, 8 * mb);
        in.devices          = { 0, 1 };
        in.available        = { 100 * mb, 10 * mb };
        in.optional_layouts = { one_copy_beside_free(100 * mb, 500 * mb), one_copy_beside_free(10 * mb, 500 * mb) };
        auto r              = plan_runtime_kv_residency(in);
        CHECK(r.fits, "case 28: fits");
        CHECK_EQ(r.yield_bytes[0], 0, "case 28: device 0 fits, nothing yields");
        CHECK(r.yields[0].groups.empty(), "case 28: and device 0 picks nothing");
        CHECK(r.yields[1].groups == std::vector<std::vector<size_t>>({ { 0 } }), "case 28: device 1 picks its copy");
        CHECK_EQ(r.yield_bytes[1], 16 * mb + 2 * kv_alloc_slack_per_layer - 10 * mb,
                 "case 28: device 1 yields its shortfall");
        CHECK(r.kv_device == in.load_kv_device, "case 28: no layer demotes");
    }
    // 29. What lands is decided by the allocator, not by bytes. The zone below
    // is S1-PRELOAD's order -- each dense weight's primary (40 MB), then its
    // WOQ copy (48 MB) -- sealed by one more primary, with 8 MB free on top.
    // Freeing every copy frees 192 MB, but into four 48 MB holes between live
    // primaries: not one 128 MB layer lands, so no copy is worth releasing.
    // 8 MB layers do land in them, and only as many copies go as the layers
    // need, from the top down -- each its own group, since each hole holds
    // layers without the other.
    {
        using ggml_sycl::kv_zone_block;
        const size_t              mb     = 1024 * 1024;
        const kv_optional_layouts copies = interleaved_copies();
        CHECK_EQ(copies.zone[0].largest_free_block(), 8 * mb, "case 29: 8 MB free on top");

        const std::vector<size_t> big(2, 128 * mb);
        CHECK_EQ(ggml_sycl::kv_layers_allocatable(copies.zone, big), 0, "case 29: no 128 MB layer lands");
        kv_optional_layout_yield y = plan_optional_layout_yield(copies, big);
        CHECK(y.groups.empty(), "case 29: holes between primaries give a 128 MB layer nothing, so every copy stays");
        CHECK_EQ(y.kv_layers, 0, "case 29: and no 128 MB layer lands");

        const std::vector<size_t> small(13, 8 * mb);
        CHECK_EQ(ggml_sycl::kv_layers_allocatable(copies.zone, small), 1,
                 "case 29: one 8 MB layer lands before a yield");
        y = plan_optional_layout_yield(copies, small);
        CHECK(y.groups == std::vector<std::vector<size_t>>({ { 3 }, { 2 } }),
              "case 29: two holes of six layers each, the top two copies, one group each");
        CHECK_EQ(y.kv_layers, 13, "case 29: all thirteen land once both go");
        y = plan_optional_layout_yield(copies, {});
        CHECK(y.groups.empty() && y.kv_layers == 0, "case 29: no layers asked, nothing yields");

        // A copy the allocator does not model (allocator == SIZE_MAX) is never picked.
        kv_optional_layouts unmodelled = copies;
        unmodelled.copies              = { kv_zone_block{} };
        unmodelled.bytes               = { 48 * mb };
        CHECK(plan_optional_layout_yield(unmodelled, small).groups.empty(), "case 29: an unmodelled copy stays");

        // No zone (no arena): KV is not carved from a zone, so none limits it.
        kv_optional_layouts no_zone;
        no_zone.copies = { kv_zone_block{} };
        no_zone.bytes  = { 48 * mb };
        y              = plan_optional_layout_yield(no_zone, small);
        CHECK(y.groups.empty(), "case 29: without a zone nothing is picked");
        CHECK_EQ(y.kv_layers, small.size(), "case 29: and no zone holds the layers back");
    }
    // 30. The same copies staged together, after every primary: they free into
    // one extent with each other and the free space on top, so a 128 MB layer
    // lands once the top three go -- and only those three, even with a second
    // layer asked for that the fourth still would not make room for. They are
    // one group: any two of them free an extent the layer does not fit.
    {
        const size_t        mb = 1024 * 1024;
        kv_optional_layouts copies;
        copies.zone.emplace_back(360 * mb);
        for (int k = 0; k < 4; ++k) {
            (void) copies.zone[0].allocate(40 * mb);
        }
        for (int k = 0; k < 4; ++k) {
            copies.copies.push_back({ 0, copies.zone[0].allocate(48 * mb) });
            copies.bytes.push_back(48 * mb);
        }
        CHECK_EQ(copies.zone[0].largest_free_block(), 8 * mb, "case 30: 8 MB free on top");
        const std::vector<size_t>      big       = std::vector<size_t>(2, 128 * mb);
        const kv_optional_layout_yield y         = plan_optional_layout_yield(copies, big);
        const std::vector<size_t>      top_three = { 3, 2, 1 };
        CHECK(y.groups.size() == 1 && y.groups[0] == top_three,
              "case 30: the top three copies, walked down from the top, as one group");
        CHECK_EQ(y.kv_layers, 1, "case 30: and one 128 MB layer lands");
        ggml_sycl::kv_zone_model freed = copies.zone;
        for (size_t i : y.groups[0]) {
            freed[0].free(copies.copies[i].offset);
        }
        CHECK_EQ(ggml_sycl::kv_layers_allocatable(freed, big), (long long) y.kv_layers,
                 "case 30: kv_layers is what the zone places once the groups go");
    }
    // 31. A copy the gain does not need is dropped again: the 4 MB copy on top
    // joins the free space first, but only the isolated 48 MB hole below holds
    // a 40 MB layer.
    {
        const size_t        mb = 1024 * 1024;
        kv_optional_layouts copies;
        copies.zone.emplace_back(140 * mb);
        (void) copies.zone[0].allocate(40 * mb);
        copies.copies.push_back({ 0, copies.zone[0].allocate(48 * mb) });
        (void) copies.zone[0].allocate(40 * mb);
        copies.copies.push_back({ 0, copies.zone[0].allocate(4 * mb) });
        copies.bytes = { 48 * mb, 4 * mb };
        CHECK_EQ(copies.zone[0].largest_free_block(), 8 * mb, "case 31: 8 MB free on top");
        CHECK(plan_optional_layout_yield(copies, { 40 * mb }).groups == std::vector<std::vector<size_t>>({ { 0 } }),
              "case 31: only the hole that holds the layer");
    }
    // 32. Layers land in allocation order, each in the first allocator with
    // room (zone_alloc(KV)'s order), and counting stops at the first that
    // does not land even if a later, smaller one would.
    {
        using ggml_sycl::kv_zone_model;
        const size_t  mb = 1024 * 1024;
        kv_zone_model zone{ tlsf_allocator(16 * mb), tlsf_allocator(64 * mb) };
        CHECK_EQ(ggml_sycl::kv_layers_allocatable(zone, { 16 * mb, 32 * mb, 32 * mb }), 3,
                 "case 32: the first allocator, then the second");
        CHECK_EQ(ggml_sycl::kv_layers_allocatable(zone, { 64 * mb, 128 * mb, 8 * mb }), 1,
                 "case 32: stops at the first layer that does not land");
        CHECK_EQ(zone[1].largest_free_block(), 64 * mb, "case 32: the model passed in is not changed");
    }
    // 33. fit_capacity holds a device's KV to what its zone can place,
    // whatever its headroom: 2954 MB free, but only ten 128 MB layers land.
    {
        const size_t       mb = 1024 * 1024;
        kv_residency_input in;
        in.load_kv_device.assign(32, 0);
        in.swa_layer_mask.assign(32, 0);
        in.layer_kv_bytes.assign(32, 128 * mb);
        in.devices   = { 0 };
        in.available = { 2954 * mb };
        CHECK_EQ(plan_runtime_kv_residency(in).per_device[0].demoted_layers.size(), 9,
                 "case 33: by bytes, 23 layers stay");
        in.fit_capacity = { 10 * 128 * mb };
        auto r          = plan_runtime_kv_residency(in);
        CHECK(r.fits, "case 33: fits");
        CHECK_EQ(r.per_device[0].demoted_layers.size(), 22, "case 33: held to the ten that land");
        for (int l = 0; l < 10; ++l) {
            CHECK_EQ(r.kv_device[l], 0, "case 33: the leading layers are the ones kept");
        }
        in.fit_capacity = { SIZE_MAX };
        CHECK_EQ(plan_runtime_kv_residency(in).per_device[0].demoted_layers.size(), 9, "case 33: SIZE_MAX is no cap");
    }
    // 34. kv_layer_alloc_bytes is the tiered allocator's 512-byte layer size.
    {
        CHECK_EQ(ggml_sycl::kv_layer_alloc_bytes(1), 512, "case 34: rounds up");
        CHECK_EQ(ggml_sycl::kv_layer_alloc_bytes(512), 512, "case 34: exact stays");
        CHECK_EQ(ggml_sycl::kv_layer_alloc_bytes(513), 1024, "case 34: next block");
    }
    // 35. The fit counts a device's copies as headroom only where its layers
    // land in them: it hands back the groups worth releasing as the pick list,
    // and holds the device's KV to the leading layers its zone places once they
    // go. Case 29's zone, with 8 MB of live headroom beside it.
    {
        const size_t       mb = 1024 * 1024;
        kv_residency_input in;
        in.devices          = { 0 };
        in.available        = { 8 * mb };
        in.optional_layouts = { interleaved_copies() };

        // Two 128 MB layers: 200 MB of headroom admits one by bytes, but no
        // layer lands, so nothing is picked and both demote.
        in.load_kv_device.assign(2, 0);
        in.swa_layer_mask.assign(2, 0);
        in.layer_kv_bytes.assign(2, 128 * mb);
        kv_residency_result r = plan_runtime_kv_residency(in);
        CHECK(r.fits, "case 35: fits");
        CHECK(r.yield_bytes[0] > 0, "case 35: by bytes the copies are headroom");
        CHECK(r.yields[0].groups.empty(), "case 35: no copy lets a 128 MB layer land");
        CHECK_EQ(r.per_device[0].demoted_layers.size(), 2, "case 35: held to the zone, both layers demote");

        // Thirteen 8 MB layers: the top two copies, one group each, and none demote.
        in.load_kv_device.assign(13, 0);
        in.swa_layer_mask.assign(13, 0);
        in.layer_kv_bytes.assign(13, 8 * mb);
        r = plan_runtime_kv_residency(in);
        CHECK(r.fits, "case 35: fits");
        CHECK(r.yields[0].groups == std::vector<std::vector<size_t>>({ { 3 }, { 2 } }),
              "case 35: the fit's pick list is the zone model's groups");
        CHECK_EQ(r.yields[0].kv_layers, 13, "case 35: all land");
        CHECK(r.per_device[0].demoted_layers.empty(), "case 35: nothing demotes");

        // Twenty-six, with headroom enough by bytes: all four copies make
        // room for only 25, so the zone, not the bytes, demotes one.
        in.available = { 40 * mb };
        in.load_kv_device.assign(26, 0);
        in.swa_layer_mask.assign(26, 0);
        in.layer_kv_bytes.assign(26, 8 * mb);
        r = plan_runtime_kv_residency(in);
        CHECK_EQ(r.yields[0].groups.size(), 4, "case 35: every copy is its own group");
        CHECK_EQ(r.yields[0].kv_layers, 25, "case 35: 25 of 26 land");
        CHECK(r.per_device[0].demoted_layers == std::vector<int>({ 25 }), "case 35: the last layer demotes");
    }
    // 36. A device's layers in allocation order, and the bytes of its leading
    // ones: another device's layers and KV-less layers are not its.
    {
        kv_residency_input in;
        in.load_kv_device = { 0, 1, 0, 0, -1, 0 };
        in.layer_kv_bytes = { 1000, 2000, 0, 3000, 4000, 513 };
        CHECK(ggml_sycl::kv_device_layer_alloc_bytes(in, 0) == std::vector<size_t>({ 1024, 3072, 1024 }),
              "case 36: device 0's layers, at their allocation size");
        CHECK(ggml_sycl::kv_device_layer_alloc_bytes(in, 1) == std::vector<size_t>({ 2048 }), "case 36: device 1");
        CHECK_EQ(ggml_sycl::kv_device_leading_layer_bytes(in, 0, 0), 0, "case 36: no layers");
        CHECK_EQ(ggml_sycl::kv_device_leading_layer_bytes(in, 0, 2), 4000, "case 36: the first two, at KV bytes");
        CHECK_EQ(ggml_sycl::kv_device_leading_layer_bytes(in, 0, 99), 4513, "case 36: clamped to the device's");
    }
    // 37. The cell arithmetic, on the shapes llama.cpp-3aos and llama.cpp-uajm
    // verified against live runs, and on the GPT-OSS 20B shape the fit's worked
    // prediction uses.
    {
        using namespace ggml_sycl;
        // GPT-OSS 20B (n_swa 128) at -c 4096 -np 4 -ub 512, per-stream KV: n_ctx_seq 1024,
        // PAD(min(1024, 128 + 512), 256) = 768 cells a stream, four streams.
        CHECK_EQ(kv_layer_cells(KV_CELLS_SWA, 4096, 512, 4, false, false, 128), 3072,
                 "case 37: GPT-OSS SWA, 4 streams");
        // Gemma 4 E4B (n_swa 512): PAD(min(1024, 512 + 512), 256) = 1024 a stream.
        CHECK_EQ(kv_layer_cells(KV_CELLS_SWA, 4096, 512, 4, false, false, 512), 4096, "case 37: Gemma SWA, 4 streams");
        // kv_unified: one stream whose window scales with n_seq_max, 512 * 4 + 512 = 2560.
        CHECK_EQ(kv_layer_cells(KV_CELLS_SWA, 4096, 512, 4, true, false, 512), 2560, "case 37: unified SWA window");
        // swa_full: an SWA layer holds the whole window, like a FULL one.
        CHECK_EQ(kv_layer_cells(KV_CELLS_SWA, 4096, 512, 4, false, true, 128), 4096, "case 37: swa_full is n_ctx");
        CHECK_EQ(kv_layer_cells(KV_CELLS_SWA, 4096, 512, 4, true, false, 0), 0, "case 37: no window, no cells");
        CHECK_EQ(kv_layer_cells(KV_CELLS_FULL, 65536, 1024, 1, false, false, 128), 65536, "case 37: FULL is n_ctx");
        CHECK_EQ(kv_layer_cells(KV_CELLS_SHARED, 65536, 1024, 1, false, false, 128), 0, "case 37: SHARED holds none");
        // The fit's worked prediction: PAD(n_swa + n_ubatch, 256) = PAD(128 + 1024, 256) = 1280.
        CHECK_EQ(kv_layer_cells(KV_CELLS_SWA, 65536, 1024, 1, false, false, 128), 1280, "case 37: GA's SWA cells");
        // n_seq_max 0 reads as 1, as it always did.
        CHECK_EQ(kv_layer_cells(KV_CELLS_SWA, 4096, 512, 0, false, false, 128), 768, "case 37: n_seq_max 0 is 1");
    }
    // 38. One layer's bytes: the row-size rule per type, K and V separately, each
    // tensor padded the way ggml_backend_alloc_ctx_tensors_from_buft pads it.
    {
        using namespace ggml_sycl;
        kv_layer_desc gptoss;  // 8 KV heads x head dim 64
        gptoss.n_embd_k_gqa = 512;
        gptoss.n_embd_v_gqa = 512;
        gptoss.has_kv       = 1;
        // f16: 2 KiB a cell, K and V together; 65536 cells is 128 MiB.
        CHECK_EQ(kv_layer_tensor_bytes(gptoss, TEST_TYPE_F16, TEST_TYPE_F16, 65536, 1, test_row_size),
                 128ll * 1024 * 1024, "case 38: f16 layer");
        // K and V at q8_0: 512 elements are 16 blocks of 34 bytes.
        CHECK_EQ(kv_layer_tensor_bytes(gptoss, TEST_TYPE_Q8_0, TEST_TYPE_Q8_0, 65536, 1, test_row_size),
                 2ll * 65536 * 544, "case 38: q8_0 K and V");
        CHECK_EQ(kv_layer_tensor_bytes(gptoss, TEST_TYPE_Q8_0, TEST_TYPE_F16, 100, 1, test_row_size),
                 100ll * (544 + 1024), "case 38: q8_0 K, f16 V");
        // Padding is per tensor: 37 cells of a 96-wide f16 row are 7104 B a tensor, 7168 padded to 128.
        kv_layer_desc narrow;
        narrow.n_embd_k_gqa = 96;
        narrow.n_embd_v_gqa = 96;
        narrow.has_kv       = 1;
        CHECK_EQ(kv_layer_tensor_bytes(narrow, TEST_TYPE_F16, TEST_TYPE_F16, 37, 1, test_row_size), 2 * 7104,
                 "case 38: unpadded");
        CHECK_EQ(kv_layer_tensor_bytes(narrow, TEST_TYPE_F16, TEST_TYPE_F16, 37, 128, test_row_size), 2 * 7168,
                 "case 38: each tensor padded to the alignment");
        // v_trans with a variable V width: llama pads V to n_embd_v_gqa_max, so V is wider than K.
        kv_layer_desc vtrans = narrow;
        vtrans.n_embd_v_gqa  = 160;
        CHECK_EQ(kv_layer_tensor_bytes(vtrans, TEST_TYPE_F16, TEST_TYPE_F16, 64, 1, test_row_size), 64ll * (192 + 320),
                 "case 38: V wider than K");
        // MLA: no V at all.
        kv_layer_desc mla = narrow;
        mla.n_embd_v_gqa  = 0;
        CHECK_EQ(kv_layer_tensor_bytes(mla, TEST_TYPE_F16, TEST_TYPE_F16, 64, 128, test_row_size), 64 * 192,
                 "case 38: MLA has K only");
        // A filtered, shared or reused layer holds no slot.
        kv_layer_desc none = narrow;
        none.has_kv        = 0;
        CHECK_EQ(kv_layer_tensor_bytes(none, TEST_TYPE_F16, TEST_TYPE_F16, 64, 128, test_row_size), 0,
                 "case 38: has_kv 0 is 0");
    }
    // 39. The recurrent-state buffer: r_l then s_l of every layer, row size times
    // rows, each tensor padded.  Qwen3.5-35B-A3B at n_seq_max 1 is the doc's 65863680 B.
    {
        using namespace ggml_sycl;
        std::vector<rs_layer_desc> layers;
        for (uint32_t il = 0; il < 30; ++il) {
            rs_layer_desc d;
            d.il       = il;
            d.type_r   = TEST_TYPE_F32;
            d.type_s   = TEST_TYPE_F32;
            d.n_embd_r = 3 * (4096 + 2 * 16 * 128);
            d.n_embd_s = 128 * 4096;
            d.n_rows   = 1;
            layers.push_back(d);
        }
        CHECK_EQ(rs_buffer_bytes(layers, 1, test_row_size), 65863680, "case 39: the Qwen recurrent state");
        for (rs_layer_desc & d : layers) {
            d.n_rows = 4;
        }
        CHECK_EQ(rs_buffer_bytes(layers, 128, test_row_size), 4ll * 65863680, "case 39: scales with n_seq_max");
        // A padded tensor: 3 rows of a 33-wide f32 r and a 1-wide s.
        rs_layer_desc odd;
        odd.type_r   = TEST_TYPE_F32;
        odd.type_s   = TEST_TYPE_F32;
        odd.n_embd_r = 33;
        odd.n_embd_s = 1;
        odd.n_rows   = 3;
        CHECK_EQ(rs_buffer_bytes({ odd }, 128, test_row_size), 512 + 128, "case 39: 396 B and 12 B pad to 512 and 128");
        CHECK_EQ(rs_buffer_bytes({}, 128, test_row_size), 0, "case 39: no layers");
    }
    // 40. Reconciliation: a slot is reused in place when its owner holds the same
    // (cohort, index) with cap >= the need; every other slot is carved, the old
    // one it supersedes is released at the publish, and a held slot no record
    // names stays as planned room.
    {
        using namespace ggml_sycl;
        context_side_demand ring;
        ring.device = 0;
        ring.owner  = 7;
        ring.cohort = "ring";
        ring.slots  = { 400, 500 };
        context_side_demand compute;
        compute.device                           = 0;
        compute.owner                            = 7;
        compute.cohort                           = "compute";
        compute.slots                            = { 300 };
        std::vector<context_side_demand> demands = { ring, compute };

        auto held_at = [](const char * cohort, uint32_t index, size_t cap, uint64_t owner = 7, int device = 0) {
            held_slot h;
            h.device = device;
            h.owner  = owner;
            h.cohort = cohort;
            h.index  = index;
            h.cap    = cap;
            return h;
        };
        // Nothing held: everything is carved.
        demand_reconciliation r = context_demand_reconcile(demands, {});
        CHECK_EQ(r.carved.size(), 3, "case 40: three slots carved");
        CHECK(r.reused.empty() && r.superseded.empty() && r.unused.empty(), "case 40: nothing else");
        // A larger slot serves a smaller claim; an equal one too; a smaller one is superseded.
        std::vector<held_slot> held = { held_at("ring", 0, 1000),    held_at("ring", 1, 500),
                                        held_at("compute", 0, 299),  held_at("ring", 2, 64),
                                        held_at("ring", 0, 9999, 8), held_at("ring", 0, 9999, 7, 1) };
        r                           = context_demand_reconcile(demands, held);
        CHECK_EQ(r.reused.size(), 2, "case 40: ring 0 and ring 1 reused");
        CHECK_EQ(r.reused[0].held, 0, "case 40: ring 0 is served by the 1000 B slot");
        CHECK_EQ(r.superseded.size(), 1, "case 40: compute grew");
        CHECK_EQ(r.superseded[0].held, 2, "case 40: the 299 B slot is the one superseded");
        CHECK(r.carved.empty(), "case 40: nothing carved with no key held");
        CHECK(r.unused == std::vector<size_t>({ 3 }),
              "case 40: ring index 2 is named by no record; another owner's and another device's slots are not ours");
        // A zero-byte index needs no carve and is served by anything held.
        context_side_demand zero = ring;
        zero.slots               = { 0, 0 };
        r                        = context_demand_reconcile({ zero }, { held_at("ring", 1, 8) });
        CHECK_EQ(r.reused.size(), 1, "case 40: a held slot serves a zero need");
        CHECK(r.carved.empty() && r.superseded.empty(), "case 40: a zero need carves nothing");

        // The scope is part of the key: a MODEL slot of the same owner id, device,
        // cohort and index is a different reservation from the CONTEXT one.
        {
            held_slot other_scope   = held_at("ring", 0, 1000);
            other_scope.scope       = demand_scope::MODEL;
            context_side_demand one = ring;
            one.slots               = { 400 };
            r                       = context_demand_reconcile({ one }, { other_scope });
            CHECK(r.reused.empty(), "case 40: a held slot of the other scope does not serve the claim");
            CHECK_EQ(r.carved.size(), 1, "case 40: so the claim is carved");
            CHECK(r.unused.empty(), "case 40: and the other-scope slot is not ours to report");
            CHECK(!demand_slot_key_matches(other_scope, one, 0), "case 40: the key differs by scope alone");
            other_scope.scope = demand_scope::CONTEXT;
            CHECK(demand_slot_key_matches(other_scope, one, 0),
                  "case 40: control: the same key with the scope equal matches");
        }
        // Cohorts compare by content, not by pointer: two distinct buffers holding
        // "ring" match; a different string does not; a null cohort matches only null.
        {
            const std::string   spelled = std::string("ri") + "ng";
            const std::string   other   = std::string("ri") + "ngs";
            context_side_demand one     = ring;
            one.slots                   = { 400 };
            held_slot copy              = held_at(spelled.c_str(), 0, 1000);
            CHECK(copy.cohort != one.cohort, "case 40: control: the two cohort pointers differ");
            CHECK(demand_slot_key_matches(copy, one, 0), "case 40: equal cohort text under distinct pointers matches");
            r = context_demand_reconcile({ one }, { copy });
            CHECK_EQ(r.reused.size(), 1, "case 40: and the slot is reused");
            held_slot different = held_at(other.c_str(), 0, 1000);
            CHECK(!demand_slot_key_matches(different, one, 0), "case 40: different cohort text does not match");
            context_side_demand null_demand = one;
            null_demand.cohort              = nullptr;
            held_slot null_held             = held_at(nullptr, 0, 1000);
            CHECK(demand_slot_key_matches(null_held, null_demand, 0), "case 40: null matches null");
            CHECK(!demand_slot_key_matches(null_held, one, 0) && !demand_slot_key_matches(copy, null_demand, 0),
                  "case 40: null does not match a named cohort");
        }
    }
    if (int rc = case_h2_a2()) {
        return rc;
    }
    if (int rc = case_h2_a2_red()) {
        return rc;
    }
    if (int rc = run_case("h2_property", case_h2_property)) {
        return rc;
    }
    if (int rc = case_h2_churn()) {
        return rc;
    }
    if (int rc = case_h2_ring_head_slot()) {
        return rc;
    }
    if (int rc = case_h2_head_slot_rules()) {
        return rc;
    }
    if (int rc = case_h2_ring_held_yield()) {
        return rc;
    }
    if (int rc = case_h2_rows_per_context()) {
        return rc;
    }
    if (int rc = case_h2_demotion_order()) {
        return rc;
    }
    if (int rc = case_h2_recurrent_state()) {
        return rc;
    }
    if (int rc = case_h3_slot_table_and_order()) {
        return rc;
    }
    if (int rc = case_h3_multi_extent()) {
        return rc;
    }
    if (int rc = case_h3_cost_order()) {
        return rc;
    }
    if (int rc = case_h3_strict_prefix()) {
        return rc;
    }
    if (int rc = case_h3_pending_ranges()) {
        return rc;
    }
    if (int rc = case_h3_carve_mirroring()) {
        return rc;
    }
    if (int rc = case_h3_request_forms()) {
        return rc;
    }
    if (int rc = case_h6_n_chunk()) {
        return rc;
    }
    if (int rc = run_case("i1_pending_ranges_carve", case_i1_pending_ranges_carve)) {
        return rc;
    }
    if (int rc = run_case("i2_retained_runs_respect_ranges", case_i2_retained_runs_respect_ranges)) {
        return rc;
    }
    if (int rc = run_case("i3_ring_growth_cause", case_i3_ring_growth_cause)) {
        return rc;
    }
    if (int rc = run_case("i4_best_fit_across_tlsfs", case_i4_best_fit_across_tlsfs)) {
        return rc;
    }
    if (int rc = run_case("i8_constrained_head_first", case_i8_constrained_head_first)) {
        return rc;
    }
    if (int rc = run_case("i9_refit_replays_the_plans_packing", case_i9_refit_replays_the_plans_packing)) {
        return rc;
    }
    if (int rc = run_case("i10_opt_room_needs_a_carvable_span", case_i10_opt_room_needs_a_carvable_span)) {
        return rc;
    }
    if (int rc = run_case("i11_free_piece_under_a_cut_tenant", case_i11_free_piece_under_a_cut_tenant)) {
        return rc;
    }
    if (int rc = run_case("i12_refit_displaced_head", case_i12_refit_displaced_head)) {
        return rc;
    }
    if (int rc = run_case("i13_refit_shortfall_keeps_survivors", case_i13_refit_shortfall_keeps_survivors)) {
        return rc;
    }
    if (int rc = run_case("i14_refit_adds_nothing", case_i14_refit_adds_nothing)) {
        return rc;
    }
    if (int rc = run_case("i15_head_attempts_oracle", case_i15_head_attempts_oracle)) {
        return rc;
    }
    if (int rc = run_case("i16_refit_best_fit_over_leftover_spans", case_i16_refit_best_fit_over_leftover_spans)) {
        return rc;
    }
    if (int rc = run_case("i17_refit_replaces_by_route", case_i17_refit_replaces_by_route)) {
        return rc;
    }
    if (int rc = run_case("i21_head_attempts_order_and_tiers", case_i21_head_attempts_order_and_tiers)) {
        return rc;
    }
    if (int rc = run_case("i18_refit_misuse_aborts", case_i18_refit_misuse_aborts)) {
        return rc;
    }
    if (int rc = run_case("i19_allocate_at_is_atomic", case_i19_allocate_at_is_atomic)) {
        return rc;
    }
    if (int rc = run_case("i20_refit_result_is_an_assignment_only", case_i20_refit_result_is_an_assignment_only)) {
        return rc;
    }
    if (int rc = run_case("h2_refit_fuzz", case_h2_refit_fuzz)) {
        return rc;
    }
    if (int rc = run_case("i5_sub_slot_hole_after_heads", case_i5_sub_slot_hole_after_heads)) {
        return rc;
    }
    if (int rc = run_case("i6_single_gap_oracle", case_i6_single_gap_oracle)) {
        return rc;
    }
    if (int rc = run_case("i7_yield_span_under_a_range", case_i7_yield_span_under_a_range)) {
        return rc;
    }
    if (int rc = run_case("qwen3next_kv_owner_shape", case_qwen3next_kv_owner_shape)) {
        return rc;
    }
    if (int rc = run_case("qwen38_indexer_buffer_backstop", case_qwen38_indexer_buffer_backstop)) {
        return rc;
    }
    if (int rc = run_case("qwen38_indexer_budget_c10240", case_qwen38_indexer_budget_c10240)) {
        return rc;
    }
    if (int rc = run_case("t31b_host_room_refit", case_t31b_host_room_refit)) {
        return rc;
    }
    if (int rc = run_case("t31b_host_room_budget_path", case_t31b_host_room_budget_path)) {
        return rc;
    }
    if (int rc = run_case("kv_loan_preflight", case_kv_loan_preflight)) {
        return rc;
    }
    if (int rc = run_case("mirror_a_noncontiguous_edit", case_mirror_a_noncontiguous_edit)) {
        return rc;
    }
    if (int rc = run_case("mirror_b_padded_read", case_mirror_b_padded_read)) {
        return rc;
    }
    if (int rc = run_case("mirror_c_repool", case_mirror_c_repool)) {
        return rc;
    }
    if (int rc = run_case("mirror_d_cross_chunk", case_mirror_d_cross_chunk)) {
        return rc;
    }
    if (int rc = run_case("mirror_e_restore", case_mirror_e_restore)) {
        return rc;
    }
    if (int rc = run_case("mirror_f_no_durable_copy", case_mirror_f_no_durable_copy)) {
        return rc;
    }
    if (int rc = run_case("mirror_g_busy_reader", case_mirror_g_busy_reader)) {
        return rc;
    }
    if (int rc = run_case("mirror_h_no_rollback", case_mirror_h_no_rollback)) {
        return rc;
    }
    if (int rc = run_case("mirror_refusal_order", case_mirror_refusal_order)) {
        return rc;
    }
    if (int rc = run_case("mirror_way_back", case_mirror_way_back)) {
        return rc;
    }
    if (int rc = run_case("mirror_refill_after_epoch", case_mirror_refill_after_epoch)) {
        return rc;
    }
    if (int rc = run_case("mirror_growth", case_mirror_growth)) {
        return rc;
    }
    if (int rc = run_case("room_a_host_access", case_room_a_host_access)) {
        return rc;
    }
    if (int rc = run_case("room_b_pool_row", case_room_b_pool_row)) {
        return rc;
    }
    if (int rc = run_case("room_c_failed_step", case_room_c_failed_step)) {
        return rc;
    }
    if (int rc = run_case("room_d_past_room", case_room_d_past_room)) {
        return rc;
    }
    if (int rc = run_case("room_e_batch_shape", case_room_e_batch_shape)) {
        return rc;
    }
    if (int rc = run_case("room_f_host_mark", case_room_f_host_mark)) {
        return rc;
    }
    if (int rc = run_case("room_g_partial_move", case_room_g_partial_move)) {
        return rc;
    }
    if (int rc = run_case("room_h_graph_form", case_room_h_graph_form)) {
        return rc;
    }
    if (int rc = run_case("room_i_queued_work", case_room_i_queued_work)) {
        return rc;
    }
    if (int rc = run_case("room_j_release", case_room_j_release)) {
        return rc;
    }
    if (int rc = run_case("room_k_all_layers", case_room_k_all_layers)) {
        return rc;
    }
    if (int rc = run_case("room_l_short_stay", case_room_l_short_stay)) {
        return rc;
    }
    if (int rc = run_case("room_turns", case_room_turns)) {
        return rc;
    }
    if (int rc = run_case("room_random", case_room_random)) {
        return rc;
    }
    if (int rc = run_case("decode_room_cost", case_decode_room_cost)) {
        return rc;
    }
    if (int rc = run_case("decode_room_switch_off", case_decode_room_switch_off)) {
        return rc;
    }
    if (int rc = run_case("decode_room_kv_on_device", case_decode_room_kv_on_device)) {
        return rc;
    }
    if (int rc = run_case("decode_room_small_context", case_decode_room_small_context)) {
        return rc;
    }
    if (int rc = run_case("decode_room_covers_the_layers_it_demotes", case_decode_room_covers_the_layers_it_demotes)) {
        return rc;
    }
    if (int rc = run_case("decode_room_refusals", case_decode_room_refusals)) {
        return rc;
    }
    if (int rc = run_case("t31b_host_room_refusal_device", case_t31b_host_room_refusal_device)) {
        return rc;
    }
    std::printf("test-kv-runtime-demotion: all ok\n");
    return 0;
}
