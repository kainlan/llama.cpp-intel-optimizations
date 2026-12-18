// llama.cpp-5efe C4 (part b): the indexer cache is host KV too, and the demotion counts it.
//
// A hybrid sparse-attention model (qwen4exp, llama_memory_hybrid_idx) carries a second per-token cache next to the
// attention KV: the "idx_" indexer keys, one `indexer_head_size`-wide K row per cell on every attention layer
// (src/llama-memory-hybrid-idx.cpp). A demoted layer's indexer keys go to the host KV buffer with its K and V, so the
// printed "X MB host KV" must count them: 64 MiB per layer, 768 MiB at Qwen's default context.
//
// The width arrives per layer (placement_plan::layer_idx_k_width, from the inventory's kv_idx_k_width_per_layer), and
// kv_size_for_layer() already charges it: it is the layer's K/V (kv_main_size_for_layer(), the buffer llama allocates
// for K and V) plus its indexer keys (kv_idx_size_for_layer(), the buffer of their own). kv_demand_for_layer(), the one
// accessor the two demotion sites read, is therefore kv_size_for_layer() itself; the K/V buffer alone is the figure
// that leaves the indexer out, so it is the control here.
//
// Pure: the real placement_plan and the real plan_runtime_kv_demotion(), no model, no device, no queue.

#include "../kv-runtime-demotion.hpp"
#include "../unified-cache.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

using ggml_sycl::placement_plan;

static int g_checks = 0;
static int g_fail   = 0;

static void check_eq(const char * what, size_t got, size_t want) {
    g_checks++;
    if (got != want) {
        g_fail++;
        printf("  FAIL: %s: got %zu, want %zu\n", what, got, want);
    }
}

static void check_true(const char * what, bool cond) {
    g_checks++;
    if (!cond) {
        g_fail++;
        printf("  FAIL: %s\n", what);
    }
}

constexpr size_t MiB = 1024u * 1024u;

// Qwen's shape: 48 layers, every fourth a full-attention layer (3, 7, ..., 47), the rest recurrent and holding no
// attention KV. 262144 cells; K + V widths of 1024 elements, so a layer's K/V is 262144 * 1024 * 2 B = 512 MiB. The
// indexer key width is set on the full-attention layers only, as llama_kv_layer_owners_default() reports it.
static placement_plan make_qwen_plan(uint32_t idx_k_width) {
    placement_plan plan{};
    plan.layer_kind.assign(48, GGML_SYCL_KV_LAYER_SHARED);
    plan.layer_k_width.assign(48, 0);
    plan.layer_v_width.assign(48, 0);
    plan.layer_idx_k_width.assign(48, 0);
    for (uint32_t il = 3; il < 48; il += 4) {
        plan.layer_kind[il]        = GGML_SYCL_KV_LAYER_FULL;
        plan.layer_k_width[il]     = 512;
        plan.layer_v_width[il]     = 512;
        plan.layer_idx_k_width[il] = idx_k_width;
    }
    plan.planner_n_ctx     = 262144;
    plan.planner_n_ubatch  = 512;
    plan.planner_n_seq_max = 1;
    return plan;
}

static void test_demand_adds_the_indexer_to_every_kv_layer() {
    printf("(a) kv_demand_for_layer = the K/V buffer + the indexer keys, for a layer that carries KV\n");
    const placement_plan plan = make_qwen_plan(128);
    for (uint32_t il = 0; il < 48; ++il) {
        char label[64];
        snprintf(label, sizeof(label), "layer %u", il);
        if (il % 4 == 3) {
            // the K/V buffer, the indexer keys (262144 * 128 * 2 B), and the demand as one figure, not a second sum
            check_eq(label, plan.kv_main_size_for_layer(il), 512 * MiB);
            check_eq(label, plan.kv_idx_size_for_layer(il), 64 * MiB);
            check_eq(label, plan.kv_demand_for_layer(il), 576 * MiB);
            check_eq(label, plan.kv_demand_for_layer(il), plan.kv_size_for_layer(il));
        } else {
            check_eq(label, plan.kv_demand_for_layer(il), 0);  // a layer with no KV has no indexer either
        }
    }
}

static void test_zero_width_is_the_old_size() {
    printf("(b) no indexer (width 0): no layer has indexer keys, and the demand is the K/V buffer alone\n");
    const placement_plan plan = make_qwen_plan(0);
    for (uint32_t il = 0; il < 48; ++il) {
        char label[64];
        snprintf(label, sizeof(label), "layer %u", il);
        check_eq(label, plan.kv_idx_size_for_layer(il), 0);
        check_eq(label, plan.kv_demand_for_layer(il), plan.kv_main_size_for_layer(il));
    }
    check_eq("layer 3", plan.kv_demand_for_layer(3), 512 * MiB);
}

static void test_a_plan_without_per_layer_truth() {
    printf(
        "(c0) a legacy plan (no per-layer kind/width arrays): the indexer width has no layer to charge,\n"
        "     the demand is the uniform size\n");
    placement_plan plan{};
    plan.kv_per_layer  = 512 * MiB;
    plan.planner_n_ctx = 262144;
    plan.layer_idx_k_width.assign(8, 128);
    check_eq("indexer", plan.kv_idx_size_for_layer(5), 0);
    check_eq("demand", plan.kv_demand_for_layer(5), 512 * MiB);
}

// The demotion input is what the two sites in ggml-sycl.cpp build: layer_kv_bytes per layer from one accessor. The
// control reads the K/V buffer alone, the figure that leaves the indexer out.
static ggml_sycl::kv_demotion_result demote(const placement_plan & plan, bool use_demand, size_t room_bytes) {
    ggml_sycl::kv_demotion_input in;
    in.kv_device.assign(48, -1);
    in.swa_layer_mask.assign(48, 0);
    in.layer_kv_bytes.assign(48, 0);
    size_t kv_total = 0;
    for (uint32_t il = 0; il < 48; ++il) {
        in.layer_kv_bytes[il] = use_demand ? plan.kv_demand_for_layer(il) : plan.kv_main_size_for_layer(il);
        if (in.layer_kv_bytes[il] > 0) {
            in.kv_device[il] = 0;
            kv_total += in.layer_kv_bytes[il];
        }
    }
    const size_t no_kv  = 10240 * MiB;
    in.vram_bytes       = no_kv + kv_total;
    in.vram_budget      = no_kv + room_bytes;
    in.demote_swa       = true;
    return ggml_sycl::plan_runtime_kv_demotion(in);
}

static void test_demotion_prints_the_indexer_in_the_host_figure() {
    printf("(c) Qwen no -c: 12 layers demoted, 3..47, 6912.0 MB of host KV with the indexer\n");
    const placement_plan plan = make_qwen_plan(128);
    const size_t         room = static_cast<size_t>(287.8 * MiB);

    const ggml_sycl::kv_demotion_result with_demand = demote(plan, true, room);
    check_true("fits", with_demand.fits);
    check_eq("demoted layers", with_demand.demoted_layers.size(), 12);
    check_true("latest first: 47 .. 3", !with_demand.demoted_layers.empty() && with_demand.demoted_layers.front() == 47 &&
                                            with_demand.demoted_layers.back() == 3);
    check_eq("host KV bytes", with_demand.host_kv_bytes_added, 6912 * MiB);

    // The control, which is also the mutant: the demotion input reading the K/V buffer alone prints the figure without
    // the indexer.
    const ggml_sycl::kv_demotion_result with_size = demote(plan, false, room);
    check_eq("control: kv_main_size_for_layer prints", with_size.host_kv_bytes_added, 6144 * MiB);
    check_true("the two figures differ", with_size.host_kv_bytes_added != with_demand.host_kv_bytes_added);
}

// Same placement (all KV on host), with the load-time or runtime source of the slot sizes.
static size_t host_need(const placement_plan & plan, const ggml_sycl::placement_kv_info * info) {
    ggml_sycl::kv_device_fit_input fit;
    fit.device = 0;
    for (uint32_t slot = 0; slot < plan.kv_layer_count(); ++slot) {
        fit.kv_device.push_back(plan.get_kv_device(slot));
        fit.layer_kv_bytes.push_back(info ? info->kv_bytes_for_layer_at(slot, info->n_ctx_context) :
                                            plan.kv_demand_for_layer(slot));
        fit.swa_layer_mask.push_back(0);
    }
    return ggml_sycl::plan_device_kv_fit(fit).host_need_bytes;
}

static void test_weight_only_tail() {
    printf("(e) Qwen4: early blk.40.nextn weights do not add a KV slot (llama.cpp-e2cg)\n");
    ggml_sycl::placement_kv_info info{};
    info.n_layer       = 40;
    info.n_ctx         = 512;
    info.n_ctx_context = 1048576;
    info.n_embd_k_gqa  = 512;
    info.n_embd_v_gqa  = 512;
    placement_plan plan{};
    for (uint32_t slot = 0; slot < info.n_layer; ++slot) {
        const bool full = slot % 4 == 3;
        info.layer_kind.push_back(full ? GGML_SYCL_KV_LAYER_FULL : GGML_SYCL_KV_LAYER_SHARED);
        info.layer_k_width.push_back(full ? 512 : 0);
        info.layer_v_width.push_back(full ? 512 : 0);
        info.layer_idx_k_width.push_back(full ? 256 : 0);
        plan.layer_device[slot] = 0;
        plan.kv_device[slot]    = -1;
    }
    plan.layer_kind        = info.layer_kind;
    plan.layer_k_width     = info.layer_k_width;
    plan.layer_v_width     = info.layer_v_width;
    plan.layer_idx_k_width = info.layer_idx_k_width;
    plan.planner_n_ctx     = info.n_ctx_context;
    plan.kv_per_layer      = info.kv_bytes_per_layer(info.n_ctx_context);

    // Ten slots, each 2048 MiB K/V + 512 MiB indexer + 6 MiB allocator slack. The unbound
    // inventory used to add another 2048 + 6 MiB from the uniform fallback (27714 MiB).
    const size_t expected = 25660 * MiB;
    check_eq("final host need", host_need(plan, &info), expected);
    check_eq("runtime host need", host_need(plan, nullptr), expected);
    plan.layer_device[40] = 0;
    check_eq("early slots", plan.kv_layer_count(), 40);
    check_eq("early host need MiB", host_need(plan, &info) / MiB, 25660);
    plan.kv_device[40] = -1;  // the identity-map placement walk also records a host entry
    check_eq("early slots with owner entry", plan.kv_layer_count(), 40);
    check_eq("early host need with owner entry", host_need(plan, &info), expected);
    check_eq("no planning KV for tail", info.kv_bytes_for_phys_layer(40), 0);
    check_eq("no runtime KV for tail", plan.kv_size_for_phys_layer(40), 0);
    plan.refresh_kv_byte_totals();
    check_eq("payload without slack", plan.kv_host_bytes, 25600 * MiB);
}

static void test_slot_domain() {
    printf("(f) slot truth includes host-only, repeated and shared slots; legacy estimates still work\n");
    placement_plan plan{};
    plan.layer_kind    = { GGML_SYCL_KV_LAYER_FULL, GGML_SYCL_KV_LAYER_SHARED, GGML_SYCL_KV_LAYER_FULL };
    plan.layer_k_width = { 512, 0, 512 };
    plan.layer_v_width = { 512, 0, 512 };
    plan.layer_phys    = { 0, 1, 0 };
    plan.planner_n_ctx = 512;
    plan.kv_per_layer  = MiB;
    // No weight or owner entries, as with host-only layers omitted by the late inventory.
    check_eq("slots, not physical layers", plan.kv_layer_count(), 3);
    check_eq("two slots of layer 0", plan.kv_size_for_phys_layer(0), 2 * MiB);
    check_eq("shared has no payload or slack", host_need(plan, nullptr), 14 * MiB);

    placement_plan legacy{};
    legacy.layer_device[4] = 0;
    legacy.kv_device[2]    = -1;
    legacy.kv_per_layer    = MiB;
    check_eq("legacy weight extent", legacy.kv_layer_count(), 5);
    check_eq("legacy uniform fallback", legacy.kv_demand_for_layer(4), MiB);
    legacy.layer_kind = { GGML_SYCL_KV_LAYER_FULL };  // incomplete truth must not truncate the fallback
    check_eq("incomplete arrays", legacy.kv_layer_count(), 5);
    check_eq("incomplete uniform fallback", legacy.kv_demand_for_layer(4), MiB);
    legacy.layer_k_width = { 512 };
    check_eq("missing V does not truncate slots", legacy.kv_layer_count(), 5);
    check_eq("missing V preserves fallback", legacy.kv_demand_for_layer(4), MiB);
    legacy.layer_k_width.clear();
    legacy.layer_v_width = { 512 };
    check_eq("missing K does not truncate slots", legacy.kv_layer_count(), 5);
    check_eq("missing K preserves fallback", legacy.kv_demand_for_layer(4), MiB);
}

int main() {
    printf("=== kv_demand_for_layer counts the indexer cache (llama.cpp-5efe C4 part b) ===\n");
    test_demand_adds_the_indexer_to_every_kv_layer();
    test_zero_width_is_the_old_size();
    test_a_plan_without_per_layer_truth();
    test_demotion_prints_the_indexer_in_the_host_figure();
    test_weight_only_tail();
    test_slot_domain();
    printf("=== %d checks, %d failures ===\n", g_checks, g_fail);
    if (g_fail > 0) {
        printf("FAILED\n");
        return 1;
    }
    printf("PASSED\n");
    return 0;
}
