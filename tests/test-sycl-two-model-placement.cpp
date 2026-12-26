// With two models loaded, "where does this weight, layer or expert live" is answered from the plan of the model
// that owns it (llama.cpp-7hcy).  Placement used to ask the last published plan: after a small draft model loaded,
// the target model's layers past the draft's last one had no entry there, read as "on the host", and supports_op
// moved them off the GPU.
//
// The plans are published as a load's commit publishes them (the model's row, then the process publication), and
// the weights are stand-ins: a buffer type whose name says it is this backend's, so tensor->extra->model_id is the
// ownership record, over storage no device backs.  No queue or cache is touched.
//
// The --arena cases are about the room a second load plans in (llama.cpp-3f0i): the shared KV+weight zone less what
// the other live models hold; and about the room a target's plan keeps for a draft model loaded after it
// (llama.cpp-wr5u).  They run on a real unified_cache on the OpenCL CPU device, so nothing touches a GPU.
//
// Usage:
//   ./build/bin/test-sycl-two-model-placement
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu ./build/bin/test-sycl-two-model-placement --arena
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu ./build/bin/test-sycl-two-model-placement --zones-q4
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu ./build/bin/test-sycl-two-model-placement --zones-row
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu ./build/bin/test-sycl-two-model-placement --zones-cap
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu ./build/bin/test-sycl-two-model-placement --zones-cap-named <MB>

#include "common.hpp"
#include "ggml-backend-impl.h"
#include "ggml-cpu/repack.h"
#include "ggml-sycl-test.hpp"
#include "ggml-sycl.h"
#include "ggml.h"
#include "kv-runtime-demotion.hpp"
#include "mem-handle.hpp"
#include "test-skip.h"
#include "unified-cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <sycl/sycl.hpp>
#include <utility>
#include <vector>

using namespace ggml_sycl;

// Fills of the data-pointer cache that found no allocator identity (ggml-sycl.cpp).  Resolving pageable host bytes
// ends in one, after it has staged a copy of them.
uint64_t ggml_sycl_graph_ptr_cache_uncached_fill();

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                       \
        }                                                                       \
    } while (0)

constexpr int DEVICE = 0;

const char * stand_in_buft_name(ggml_backend_buffer_type_t) {
    return "SYCL_StandIn";
}

bool stand_in_buft_is_host(ggml_backend_buffer_type_t) {
    return true;
}

ggml_backend_buffer_type_t stand_in_buft() {
    static ggml_backend_buffer_type buft = [] {
        ggml_backend_buffer_type b{};
        b.iface.get_name = stand_in_buft_name;
        b.iface.is_host  = stand_in_buft_is_host;
        return b;
    }();
    return &buft;
}

// One loaded model: its weights (stamped with its model id) and the graph nodes built on them.
struct test_model {
    uint64_t                          id;
    ggml_context *                    ctx    = nullptr;
    ggml_backend_buffer_t             buffer = nullptr;
    std::deque<ggml_tensor_extra_gpu> extras;

    explicit test_model(uint64_t model_id) : id(model_id) {
        ggml_init_params params{};
        params.mem_size = 4u << 20;
        params.no_alloc = true;
        ctx             = ggml_init(params);
        buffer          = ggml_backend_buffer_init(stand_in_buft(), {}, nullptr, 1u << 20);
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    ~test_model() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    test_model(const test_model &)             = delete;
    test_model & operator=(const test_model &) = delete;

    ggml_tensor * weight(const std::string & name, int64_t experts = 1) {
        ggml_tensor * t = experts > 1 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 16, experts) :
                                        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 16);
        ggml_set_name(t, name.c_str());
        t->buffer = buffer;
        t->data   = reinterpret_cast<void *>(uintptr_t(0x1000));  // never read
        extras.emplace_back();
        extras.back().model_id = id;
        t->extra               = &extras.back();
        return t;
    }

    ggml_tensor * dense(int layer, const char * role = "ffn_up") {
        return weight("blk." + std::to_string(layer) + "." + role + ".weight");
    }

    // A MUL_MAT on this model's weight, named as a graph names it (no "blk." in the node's own name).
    ggml_tensor * mul_mat(int layer) {
        ggml_tensor * w   = dense(layer);
        ggml_tensor * x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_set_name(out, ("ffn_up-" + std::to_string(layer)).c_str());
        return out;
    }

    // An op with a layer and no weight operand: nothing in it says which model it belongs to.
    ggml_tensor * residual(int layer) {
        ggml_tensor * x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        ggml_tensor * out = ggml_add(ctx, x, x);
        ggml_set_name(out, ("blk." + std::to_string(layer) + ".residual").c_str());
        return out;
    }
};

// Layers [0, first_host_layer) on the device, the rest on the host.
placement_plan layers_plan(int n_layers, int first_host_layer, ggml_layout_mode layout = GGML_LAYOUT_AOS) {
    placement_plan plan{};
    for (int l = 0; l < n_layers; ++l) {
        const bool on_device = l < first_host_layer;
        plan.layer_device[l] = on_device ? DEVICE : -1;
        for (const char * role : { "attn_q", "ffn_up" }) {
            placement_entry e;
            e.name          = "blk." + std::to_string(l) + "." + role + ".weight";
            e.layer_id      = l;
            e.layout        = layout;
            e.on_device     = on_device;
            e.target_device = on_device ? DEVICE : -1;
            plan.entries.push_back(e);
        }
    }
    plan.build_index();
    return plan;
}

placement_plan all_on_device(int n_layers, ggml_layout_mode layout = GGML_LAYOUT_AOS) {
    return layers_plan(n_layers, n_layers, layout);
}

// Publishes plans in the order given and takes them all down again.  `survivor` is the publication the last unload
// restores, as a teardown publishes the latest live model's plan.
struct published_models {
    struct row {
        uint64_t                                       model_id;
        uint64_t                                       load_txn_id;
        std::shared_ptr<const lifecycle_plan_snapshot> snapshot;
    };

    std::vector<row> rows;

    void load(uint64_t model_id, placement_plan plan) {
        const uint64_t txn = model_id + 1000;
        rows.push_back({ model_id, txn, test_publish_model_plan(model_id, txn, std::move(plan)) });
    }

    void unload(uint64_t model_id) {
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].model_id == model_id) {
                const row gone = rows[i];
                rows.erase(rows.begin() + i);
                test_unload_model_plan(gone.model_id, gone.load_txn_id, rows.empty() ? nullptr : rows.back().snapshot);
                return;
            }
        }
    }

    ~published_models() {
        while (!rows.empty()) {
            unload(rows.back().model_id);
        }
    }
};

bool declined(const ggml_tensor * op) {
    return test_op_planned_on_host(op, DEVICE);
}

ggml_sycl_planned_weight_residency residency(const ggml_tensor * weight) {
    return ggml_sycl_get_planned_weight_residency(weight, DEVICE);
}

constexpr auto ON_DEVICE = ggml_sycl_planned_weight_residency::DEVICE;
constexpr auto ON_HOST   = ggml_sycl_planned_weight_residency::HOST;

// A 52-layer target, then a 5-layer draft: the target's layers past the draft's last one are still on the device.
void test_small_draft_loaded_after_the_target() {
    test_model       target(71001), draft(71002);
    published_models models;
    models.load(target.id, all_on_device(52));
    models.load(draft.id, all_on_device(5));

    for (int layer : { 0, 4, 10, 51 }) {
        CHECK(residency(target.dense(layer)) == ON_DEVICE, "target weight reads from the target's plan");
        CHECK(!declined(target.mul_mat(layer)), "target MUL_MAT stays on the device");
        CHECK(!declined(target.residual(layer)), "target weight-less op stays on the device");
    }
    for (int layer : { 0, 4 }) {
        CHECK(residency(draft.dense(layer)) == ON_DEVICE, "draft weight reads from the draft's plan");
        CHECK(!declined(draft.mul_mat(layer)), "draft MUL_MAT stays on the device");
    }
}

// The reverse order: now the target publishes last, and the draft's answers are still the draft's.  Both use the same
// tensor names; the layouts differ so that an answer from the wrong plan shows.
void test_target_loaded_after_the_draft() {
    test_model       target(71001), draft(71002);
    published_models models;
    models.load(draft.id, all_on_device(5, GGML_LAYOUT_SOA));
    models.load(target.id, all_on_device(52, GGML_LAYOUT_AOS));

    ggml_layout_mode layout = GGML_LAYOUT_AOS;
    CHECK(ggml_sycl_get_planned_weight_layout(draft.dense(2), DEVICE, &layout) && layout == GGML_LAYOUT_SOA,
          "the draft's layout comes from the draft's plan");
    CHECK(ggml_sycl_get_planned_weight_layout(target.dense(2), DEVICE, &layout) && layout == GGML_LAYOUT_AOS,
          "the target's layout comes from the target's plan");
    CHECK(!declined(draft.mul_mat(2)), "draft MUL_MAT stays on the device");
    CHECK(!declined(target.mul_mat(40)), "target MUL_MAT stays on the device");
}

// A host-tiered model beside one wholly on the device, in both publication orders.
void test_host_tiered_beside_device() {
    for (bool tiered_first : { true, false }) {
        test_model       tiered(71001), device(71002);
        published_models models;
        if (tiered_first) {
            models.load(tiered.id, layers_plan(10, 5));
            models.load(device.id, all_on_device(10));
        } else {
            models.load(device.id, all_on_device(10));
            models.load(tiered.id, layers_plan(10, 5));
        }

        CHECK(residency(tiered.dense(7)) == ON_HOST, "tiered model's host weight reads as host");
        CHECK(residency(tiered.dense(2)) == ON_DEVICE, "tiered model's device weight reads as device");
        CHECK(residency(device.dense(7)) == ON_DEVICE, "device model's weight reads as device");
        CHECK(declined(tiered.mul_mat(7)), "tiered model's host MUL_MAT goes to the CPU");
        CHECK(!declined(tiered.mul_mat(2)), "tiered model's device MUL_MAT stays");
        CHECK(!declined(device.mul_mat(7)), "device model's MUL_MAT stays");
        // The plans disagree about layer 7 and the op names neither model: not declined.
        CHECK(!declined(device.residual(7)), "a weight-less op is not declined while a plan has it on the device");
    }
}

// Every plan that has the layer puts it on the host: a weight-less op there is declined, as with one model.
void test_weightless_op_follows_agreeing_plans() {
    {
        test_model       a(71001), b(71002);
        published_models models;
        models.load(a.id, layers_plan(10, 5));
        models.load(b.id, layers_plan(10, 6));
        CHECK(declined(a.residual(7)), "both plans have layer 7 on the host");
        CHECK(!declined(a.residual(5)), "one plan has layer 5 on the device");
    }
    {
        test_model       tiered(71001), draft(71002);
        published_models models;
        models.load(tiered.id, layers_plan(10, 5));
        models.load(draft.id, all_on_device(5));
        CHECK(declined(tiered.residual(7)), "only the tiered model has layer 7, on the host");
        CHECK(!declined(tiered.residual(30)), "no plan has layer 30: nothing says it is on the host");
    }
}

// One model loaded: every answer is the one the single published plan gave before, a layer it has no entry for
// included (it reads as host).
void test_one_model_is_unchanged() {
    test_model       tiered(71001);
    published_models models;
    models.load(tiered.id, layers_plan(10, 5));

    CHECK(residency(tiered.dense(7)) == ON_HOST, "host weight");
    CHECK(residency(tiered.dense(2)) == ON_DEVICE, "device weight");
    CHECK(declined(tiered.mul_mat(7)), "host MUL_MAT");
    CHECK(!declined(tiered.mul_mat(2)), "device MUL_MAT");
    CHECK(declined(tiered.residual(7)), "weight-less op on a host layer");
    CHECK(!declined(tiered.residual(2)), "weight-less op on a device layer");
    CHECK(declined(tiered.residual(30)), "weight-less op on a layer the plan does not have (as before)");
    CHECK(model_placement_plan_owner(999).get() == global_placement_plan_owner().get(),
          "with one model every model question is answered by the publication");
}

// Unloading takes a model's plan with it and changes nothing for the others.
void test_unload_takes_the_plan_with_it() {
    test_model       a(71001), b(71002), c(71003);
    published_models models;
    models.load(a.id, layers_plan(10, 5));
    models.load(b.id, all_on_device(10));
    models.load(c.id, all_on_device(5));

    std::weak_ptr<const lifecycle_plan_snapshot> gone = models.rows[1].snapshot;
    models.unload(b.id);
    CHECK(gone.expired(), "nothing keeps an unloaded model's plan alive");
    CHECK(declined(a.mul_mat(7)), "a: host layer unchanged");
    CHECK(!declined(a.mul_mat(2)), "a: device layer unchanged");
    CHECK(!declined(c.mul_mat(2)), "c unchanged");

    models.unload(c.id);
    CHECK(declined(a.mul_mat(7)), "a alone: host layer unchanged");
    CHECK(!declined(a.mul_mat(2)), "a alone: device layer unchanged");
    CHECK(declined(a.residual(7)), "a alone: weight-less op on its host layer");
}

// A weight whose owner has no published plan is not answered from another model's.
void test_unknown_owner_gets_no_plan() {
    test_model       a(71001), b(71002), stray(79999);
    published_models models;
    models.load(a.id, all_on_device(5));
    models.load(b.id, layers_plan(5, 0));
    CHECK(residency(stray.dense(2)) == ggml_sycl_planned_weight_residency::UNKNOWN,
          "no plan names this weight's model");
    CHECK(model_placement_plan_owner(stray.id)->entries.empty(), "no plan for an unpublished model");
}

// Multi-device plans: "placed on another card" is the owner's answer.
void test_other_device_is_the_owners_answer() {
    auto on_card = [](int card) {
        placement_plan plan = all_on_device(3);
        plan.multi_device   = true;
        plan.devices        = { 0, 1 };
        for (size_t i = 0; i < plan.entries.size(); ++i) {
            plan.entries[i].target_device = card;
        }
        plan.build_index();
        for (auto & layer : plan.layer_device) {
            layer.second = card;
        }
        return plan;
    };
    test_model       a(71001), b(71002);
    published_models models;
    models.load(a.id, on_card(1));
    models.load(b.id, on_card(0));
    CHECK(ggml_sycl_weight_is_planned_on_other_device(a.dense(1), DEVICE), "a's weight is on the other card");
    CHECK(!ggml_sycl_weight_is_planned_on_other_device(b.dense(1), DEVICE), "b's weight is on this card");
}

// Expert residency is the owner's too: same tensor name, one model's experts on the host, the other's on the device.
void test_experts_are_the_owners_answer() {
    const std::string name         = "blk.0.ffn_gate_exps.weight";
    auto              experts_plan = [&](bool on_device) {
        placement_plan plan{};
        plan.layer_device[0] = DEVICE;
        for (int x = 0; x < 4; ++x) {
            placement_entry e;
            e.name          = name;
            e.layer_id      = 0;
            e.expert_id     = x;
            e.expert_role   = expert_tensor_role::GATE;
            e.on_device     = on_device;
            e.target_device = on_device ? DEVICE : -1;
            plan.entries.push_back(e);
        }
        plan.build_index();
        return plan;
    };
    auto mul_mat_id = [&](test_model & model) {
        ggml_tensor * exps = model.weight(name, 4);
        ggml_tensor * x    = ggml_new_tensor_2d(model.ctx, GGML_TYPE_F32, 16, 1);
        ggml_tensor * ids  = ggml_new_tensor_2d(model.ctx, GGML_TYPE_I32, 2, 1);
        ggml_tensor * out  = ggml_mul_mat_id(model.ctx, exps, x, ids);
        ggml_set_name(out, "ffn_moe_gate-0");
        return out;
    };
    test_model       host(71001), device(71002);
    published_models models;
    models.load(host.id, experts_plan(false));
    models.load(device.id, experts_plan(true));
    CHECK(declined(mul_mat_id(host)), "experts the owner placed on the host");
    CHECK(!declined(mul_mat_id(device)), "experts the owner placed on the device");
}

// A weight in a ggml-cpu buffer, as the loader gives a planner-host dense weight: no extra, so no model id.
struct cpu_weight {
    ggml_backend_buffer_t buffer;
    ggml_tensor *         weight;
    ggml_tensor *         mul_mat;

    cpu_weight(test_model & model, int layer, ggml_backend_buffer_type_t buft) {
        buffer = ggml_backend_buft_alloc_buffer(buft, 4096);
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        mul_mat        = model.mul_mat(layer);
        weight         = mul_mat->src[0];
        weight->buffer = buffer;
        weight->data   = ggml_backend_buffer_get_base(buffer);
        weight->extra  = nullptr;
    }

    ~cpu_weight() { ggml_backend_buffer_free(buffer); }

    cpu_weight(const cpu_weight &)             = delete;
    cpu_weight & operator=(const cpu_weight &) = delete;
};

// With several models such a weight names no plan, and its buffer says it is on the host.  Asking must not resolve it:
// the resolver stages a copy of pageable host bytes, and supports_op allocates nothing.
void test_host_weight_in_a_cpu_buffer() {
    for (ggml_backend_buffer_type_t buft : { ggml_backend_cpu_buffer_type(), ggml_backend_cpu_repack_buffer_type() }) {
        test_model       tiered(71001), draft(71002);
        published_models models;
        models.load(tiered.id, layers_plan(10, 5));
        cpu_weight host(tiered, 7, buft);

        const bool alone = declined(host.mul_mat);
        CHECK(alone, "one model: a host weight in a ggml-cpu buffer goes to the CPU");

        models.load(draft.id, all_on_device(5));
        const uint64_t fills = ggml_sycl_graph_ptr_cache_uncached_fill();
        CHECK(declined(host.mul_mat) == alone, "two models: the same answer");
        CHECK(residency(host.weight) == ON_HOST, "two models: its buffer says it is on the host");
        CHECK(ggml_sycl_graph_ptr_cache_uncached_fill() == fills, "nothing resolved the weight to answer");
    }
}

// A weight of this backend's that records no model is not resolved either: a published plan is enough to leave it.
void test_weight_with_no_model_id_is_not_resolved() {
    test_model       a(71001), b(71002), unrecorded(0);
    published_models models;
    models.load(a.id, all_on_device(10));
    models.load(b.id, all_on_device(10));

    ggml_tensor *  op    = unrecorded.mul_mat(7);
    const uint64_t fills = ggml_sycl_graph_ptr_cache_uncached_fill();
    CHECK(!declined(op), "no plan names it: it is not claimed for the host");
    CHECK(ggml_sycl_graph_ptr_cache_uncached_fill() == fills, "nothing resolved the weight to answer");
}

// A context's CPU-offload layer map is seeded from its own model's plan.
void test_layer_map_follows_its_model() {
    test_model       tiered(71001), device(71002);
    published_models models;
    models.load(tiered.id, layers_plan(10, 5));
    models.load(device.id, all_on_device(10));

    ggml_sycl_layer_map map;
    map.reset_to_plan(10, *model_placement_plan_owner(tiered.id));
    CHECK(map.on_cpu[7] && map.plan_forced[7] && map.classified[7], "the tiered model's host layer");
    CHECK(!map.on_cpu[2] && map.classified[2], "the tiered model's device layer");
    map.reset_to_plan(10, *model_placement_plan_owner(device.id));
    CHECK(!map.on_cpu[7] && map.classified[7], "the device model's layer");

    // The count comes from the tensor inventory, which is the last loaded model's: a 5-layer draft's count must not
    // cut the map of a 30-layer target short.
    test_model big(71003);
    models.load(big.id, layers_plan(30, 20));
    map.reset_to_plan(5, *model_placement_plan_owner(big.id));
    CHECK(map.on_cpu.size() == 30 && map.classified.size() == 30 && map.plan_forced.size() == 30,
          "the map holds every layer its plan names");
    CHECK(map.on_cpu.size() == 30 && map.on_cpu[25] && map.plan_forced[25], "a host layer past the inventory's count");
}

// A token embedding its own model's plan keeps on the host is read by its GET_ROWS on the CPU backend; a device one
// stays on SYCL. A draft loaded after it, whose plan does not name the table, changes neither: llama-context asks
// supports_op this for a draft that reads its target's table (llama.cpp-c6g7).
void test_get_rows_follows_its_table() {
    for (bool on_host : { true, false }) {
        test_model       model(71001);
        published_models models;
        placement_plan   plan = all_on_device(10);
        placement_entry  e;
        e.name          = "token_embd.weight";
        e.get_rows_only = true;
        e.on_device     = !on_host;
        e.target_device = on_host ? -1 : DEVICE;
        plan.entries.push_back(e);
        plan.build_index();
        models.load(model.id, std::move(plan));
        test_model draft(71004);
        models.load(draft.id, all_on_device(5));

        ggml_tensor * table = model.weight("token_embd.weight");
        ggml_tensor * ids   = ggml_new_tensor_1d(model.ctx, GGML_TYPE_I32, 4);
        ggml_tensor * rows  = ggml_get_rows(model.ctx, table, ids);
        ggml_set_name(rows, "inp_tokens");
        CHECK(declined(rows) == on_host, "GET_ROWS goes where its table is");
    }
}

// ---------------------------------------------------------------------------
// --arena: the room a load plans in while another model is loaded.
// ---------------------------------------------------------------------------

constexpr size_t MOCK_BUDGET = 320ULL * 1024 * 1024;
constexpr size_t GRAIN       = tlsf_allocator::block_grain;

// The failing pair's figures (B70, Glimmer 30B Q8_0 and its draft model), in MB of a 28207 MB shared zone.
constexpr size_t ZONE_MB   = 28207;
constexpr size_t TARGET_MB = 27015;
constexpr size_t DRAFT_MB  = 1488;

// The mock's environment, set before anything reads it (as test-sycl-lazy-reclaim-mock sets it).
void set_mock_environment() {
    setenv("GGML_SYCL_UNIFIED_CACHE_MODE", "per_device", 1);
    setenv("GGML_SYCL_COMPUTE_ARENA_MB", "1", 1);
    setenv("GGML_SYCL_RUNTIME_ARENA_MB", "1", 1);
    unsetenv("GGML_SYCL_NONFA_ATTN_SCRATCH_MB");
    set_unified_cache_budget(MOCK_BUDGET);
}

struct mock_arena {
    sycl::queue     q;
    unified_cache * cache = nullptr;
    size_t          zone  = 0;  // the shared KV+weight zone

    // `mb` of the failing run's zone, at this zone's size.
    size_t scaled(size_t mb) const { return zone / ZONE_MB * mb / GRAIN * GRAIN; }

    // Bytes in the shared zone that no weight entry names: what a live model's weights and KV are to the zone.
    alloc_owner occupy(size_t bytes) const {
        allocation_result got = unified_cache_zone_allocate_owner(DEVICE, vram_zone_id::WEIGHT, bytes, GRAIN);
        CHECK(bool(got), "the mock zone holds the bytes the case occupies");
        return std::move(got.owner);
    }

    size_t room(size_t budget = MOCK_BUDGET, size_t * held = nullptr) const {
        return unified_cache_kv_weight_capacity(DEVICE, budget, /*multi_device=*/false, held);
    }
};

// A draft model of eight two-weight layers, `bytes` in all.
std::vector<std::pair<std::string, size_t>> draft_inventory(size_t bytes) {
    std::vector<std::pair<std::string, size_t>> inventory;
    for (int layer = 0; layer < 8; ++layer) {
        for (const char * role : { "attn_q", "ffn_up" }) {
            inventory.emplace_back("blk." + std::to_string(layer) + "." + role + ".weight", bytes / 16 / GRAIN * GRAIN);
        }
    }
    return inventory;
}

placement_plan plan_draft(size_t bytes, size_t host_budget = SIZE_MAX, size_t budget = MOCK_BUDGET) {
    return compute_placement_plan(draft_inventory(bytes), budget, DEVICE, placement_kv_info{}, nullptr, 0, host_budget);
}

size_t entries_on_host(const placement_plan & plan) {
    return std::count_if(plan.entries.begin(), plan.entries.end(),
                         [](const placement_entry & e) { return !e.on_device; });
}

std::vector<bool> residencies(const placement_plan & plan) {
    std::vector<bool> out;
    for (const placement_entry & e : plan.entries) {
        out.push_back(e.on_device);
    }
    return out;
}

// No other model live: the room is the budget and the zone as before, whatever occupies the zone, and every plan is
// the one an empty zone gives.
void test_room_with_one_model(mock_arena & m) {
    m.cache->begin_model_load(0);
    const placement_plan empty = plan_draft(m.scaled(DRAFT_MB));
    alloc_owner          stays = m.occupy(m.scaled(TARGET_MB));

    m.cache->begin_model_load(0);
    size_t held = 1;
    CHECK(m.room(MOCK_BUDGET, &held) == kv_weight_capacity(MOCK_BUDGET, m.zone), "one model: the room as before");
    CHECK(held == 0, "one model: nothing is held by another");
    const placement_plan plan = plan_draft(m.scaled(DRAFT_MB));
    CHECK(residencies(plan) == residencies(empty), "one model: the same plan");
    CHECK(plan.vram_bytes == empty.vram_bytes && plan.host_bytes == empty.host_bytes, "one model: the same totals");
    CHECK(plan.other_models_held_bytes == 0, "one model: the plan names no other");

    // Over its host budget, one model is still only warned about (the host ledger), never refused here.
    const placement_plan over = plan_draft(m.scaled(DRAFT_MB), /*host_budget=*/1, /*budget=*/m.scaled(DRAFT_MB) / 2);
    CHECK(entries_on_host(over) > 0 && over.host_bytes > over.host_budget, "the plan is over its budget");
    CHECK(placement_plan_other_models_refusal(over).empty(), "one model: no refusal");
}

// A live model holds most of the zone: the second load's room is what it left.
void test_room_beside_a_live_model(mock_arena & m) {
    const size_t held_bytes = m.scaled(TARGET_MB);
    alloc_owner  target     = m.occupy(held_bytes);
    m.cache->begin_model_load(1u << 0);

    size_t held = 0;
    CHECK(m.room(MOCK_BUDGET, &held) == m.zone - held_bytes, "the room is the zone less the other's bytes");
    CHECK(held == held_bytes, "the other's bytes are reported");
    CHECK(m.room(held_bytes + 4096) == 4096, "a budget below the zone loses the other's bytes too");
    CHECK(m.room(held_bytes / 2) == 0, "a budget below what the other holds leaves no room");

    const size_t         left  = m.zone - held_bytes;
    const placement_plan small = plan_draft(left / 2);
    CHECK(entries_on_host(small) == 0, "a draft that fits is wholly on the device");

    // It asks nothing of the host, however small the host budget: what a fresh pinned pool would commit
    // (host_planned_bytes) is not what the plan puts there.
    const placement_plan fits = plan_draft(left / 2, /*host_budget=*/1);
    CHECK(entries_on_host(fits) == 0 && fits.host_bytes == 0, "the draft puts nothing on the host");
    CHECK(fits.host_planned_bytes > fits.host_budget, "a fresh pinned pool would still pass this budget");
    CHECK(placement_plan_other_models_refusal(fits).empty(), "nothing overflows: no refusal");

    const placement_plan partly = plan_draft(m.scaled(DRAFT_MB));
    CHECK(entries_on_host(partly) > 0 && entries_on_host(partly) < partly.entries.size(),
          "a draft that fits partly puts the rest on the host");
    CHECK(partly.vram_bytes <= left, "its device bytes are within what was left");
    CHECK(partly.other_models_held_bytes == held_bytes, "the plan names what the other holds");
    CHECK(placement_plan_other_models_refusal(partly).empty(), "the host takes the overflow: no refusal");

    // A re-plan of this load, with some of its own weights staged, has the same room and makes the same plan.
    alloc_owner own = m.occupy(left / 2);
    CHECK(m.room() == left, "the load's own bytes do not count against it");
    CHECK(residencies(plan_draft(m.scaled(DRAFT_MB))) == residencies(partly), "the re-plan is the same plan");

    const placement_plan refused = plan_draft(m.scaled(DRAFT_MB), /*host_budget=*/1);
    const std::string    why     = placement_plan_other_models_refusal(refused);
    CHECK(refused.host_bytes > refused.host_budget, "its overflow is over the host budget");
    CHECK(why.find("held by other models") != std::string::npos && why.find(" MB") != std::string::npos,
          "a plan neither side can hold is refused with its figures");

    // A multi-device plan keeps each device's own part: the second device here has no cache, so nothing is held on it.
    const std::vector<device_budget> two = {
        { DEVICE,     MOCK_BUDGET, MOCK_BUDGET },
        { DEVICE + 1, MOCK_BUDGET, MOCK_BUDGET },
    };
    const placement_plan multi = compute_multi_device_plan(
        two, draft_inventory(m.scaled(DRAFT_MB)), 8, multi_gpu_mode::HYBRID, placement_kv_info{}, nullptr, 0, SIZE_MAX);
    CHECK(multi.multi_device && multi.other_models_held_bytes == held_bytes, "the two-device plan names the total");
    CHECK(multi.per_device_other_models_held == std::vector<size_t>({ held_bytes, 0 }),
          "each device's own part is recorded");
    CHECK(placement_plan_other_models_held_on(multi, DEVICE) == held_bytes, "the held bytes are the first device's");
    CHECK(placement_plan_other_models_held_on(multi, DEVICE + 1) == 0, "nothing is held on the second");
    CHECK(placement_plan_other_models_held_on(partly, DEVICE) == held_bytes, "one device: the plan's figure");
}

// The figure is the load's own. The load's end clears it, committed or not, so a model freed later is not counted
// while its neighbour lives, and the next load takes what the zone then holds.
void test_room_after_the_load_ends(mock_arena & m) {
    const size_t stays_bytes = m.scaled(DRAFT_MB);
    const size_t goes_bytes  = m.scaled(TARGET_MB) / 2;
    const size_t whole       = kv_weight_capacity(MOCK_BUDGET, m.zone);
    size_t       held        = 1;
    alloc_owner  stays       = m.occupy(stays_bytes);
    {
        alloc_owner goes = m.occupy(goes_bytes);
        m.cache->begin_model_load((1u << 0) | (1u << 1));
        CHECK(m.room() == whole - stays_bytes - goes_bytes, "during the load both live models' bytes are held");
        m.cache->end_model_load();
        CHECK(m.room(MOCK_BUDGET, &held) == whole && held == 0, "after the load nothing is held");
    }
    m.cache->set_live_model_mask(1u << 0);  // the second model's teardown, the first still live
    held = 1;
    CHECK(m.room(MOCK_BUDGET, &held) == whole && held == 0, "a freed model's bytes are not held beside a live one");
    m.cache->begin_model_load(1u << 0);
    m.room(MOCK_BUDGET, &held);
    CHECK(held == stays_bytes, "the next load counts what the live model holds now");
    m.cache->end_model_load();
}

// A real weight entry's bytes are held while its model lives and are room once the model is freed.
void test_freed_models_weight_is_room(mock_arena & m) {
    constexpr size_t WEIGHT_BYTES = 64 * 1024;
    const size_t     target_bytes = m.scaled(TARGET_MB) / 2;
    alloc_owner      target       = m.occupy(target_bytes);

    ggml_sycl_cache_id key = {};
    key.valid              = true;
    key.model_id           = 4242;
    key.aux_id             = 1;
    key.nbytes             = WEIGHT_BYTES;
    key.name_hash          = 4243;
    key.type               = GGML_TYPE_F32;
    key.tp_world_size      = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        key.ne[i]          = i == 0 ? WEIGHT_BYTES / sizeof(float) : 1;
        key.tp_local_ne[i] = key.ne[i];
    }
    void * src = sycl::malloc_host(WEIGHT_BYTES, m.q);
    std::memset(src, 1, WEIGHT_BYTES);
    {
        mem_handle lease;
        const auto staged = m.cache->direct_stage_expert(key, src, WEIGHT_BYTES, WEIGHT_BYTES, GGML_LAYOUT_AOS, nullptr,
                                                         nullptr, &m.q, &lease);
        CHECK(staged.ok, "the third model's weight stages");
        m.q.wait();
    }
    m.cache->note_model_load_end(/*slot=*/2, /*load_txn_id=*/0);

    m.cache->begin_model_load((1u << 0) | (1u << 2));
    size_t held = 0;
    m.room(MOCK_BUDGET, &held);
    CHECK(held == target_bytes + WEIGHT_BYTES, "both live models' bytes are held");

    m.cache->release_model_slot(2);
    m.cache->begin_model_load(1u << 0);
    m.room(MOCK_BUDGET, &held);
    CHECK(held == target_bytes, "a freed model's weight is room again");
    sycl::free(src, m.q);
}

// ---------------------------------------------------------------------------
// --arena: the room a target's plan keeps for a draft model that is loaded after it (llama.cpp-wr5u).
// ---------------------------------------------------------------------------

// The pair's figures on the same scale: the target's token table, and what the draft's plan wants of the shared zone.
constexpr size_t TABLE_MB      = 1363;
constexpr size_t DRAFT_WANT_MB = 1456;
// The target without its table, and the same on a shared zone 348 MB larger, where the table fits beside it.
constexpr size_t REST_MB       = TARGET_MB;
constexpr size_t REST_ROOMY_MB = TARGET_MB - 348;

// A target model: its token table (only gathered from), its output matrix and eight layers, `rest_mb` without the table.
// `role` names each layer's one weight; a layer has KV only with an attention weight.
std::vector<placement_tensor_info> target_inventory(const mock_arena &  m,
                                                    size_t              rest_mb,
                                                    const std::string & role = "ffn_up") {
    const size_t          part = m.scaled(rest_mb) / 9 / GRAIN * GRAIN;
    placement_tensor_info table("token_embd.weight", m.scaled(TABLE_MB));
    table.get_rows_only                          = true;
    std::vector<placement_tensor_info> inventory = {
        table, { "output.weight", part }
    };
    for (int layer = 0; layer < 8; ++layer) {
        inventory.emplace_back("blk." + std::to_string(layer) + "." + role + ".weight", part);
    }
    return inventory;
}

placement_plan plan_target(const mock_arena & m, size_t rest_mb) {
    return compute_placement_plan(target_inventory(m, rest_mb), MOCK_BUDGET, DEVICE, placement_kv_info{}, nullptr, 0,
                                  SIZE_MAX);
}

placement_plan plan_target_multi(const mock_arena & m, size_t rest_mb) {
    // The second device holds nothing and runs no dense weight, so everything is the first device's to place.
    const std::vector<device_budget> two = {
        { DEVICE,     MOCK_BUDGET, MOCK_BUDGET, 1.0, true  },
        { DEVICE + 1, 0,           MOCK_BUDGET, 1.0, false },
    };
    return compute_multi_device_plan(two, target_inventory(m, rest_mb), 8, multi_gpu_mode::HYBRID, placement_kv_info{},
                                     nullptr, 0, SIZE_MAX);
}

const placement_entry * entry_of(const placement_plan & plan, const char * name) {
    for (const placement_entry & e : plan.entries) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

bool table_on_device(const placement_plan & plan) {
    const placement_entry * table = entry_of(plan, "token_embd.weight");
    return table != nullptr && table->on_device;
}

// Every weight but the table is where `reference` put it.
bool only_the_table_differs(const placement_plan & plan, const placement_plan & reference) {
    for (const placement_entry & e : reference.entries) {
        const placement_entry * other = entry_of(plan, e.name.c_str());
        if (other == nullptr || (!e.get_rows_only && other->on_device != e.on_device)) {
            return false;
        }
    }
    return plan.entries.size() == reference.entries.size();
}

std::vector<std::string> g_draft_lines;

void capture_draft_lines(enum ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "for the draft model") != nullptr) {
        g_draft_lines.push_back((level == GGML_LOG_LEVEL_WARN ? "WARN " : "other ") + std::string(text));
    }
}

void test_draft_room(mock_arena & m) {
    m.cache->begin_model_load(0);
    const size_t draft = m.scaled(DRAFT_WANT_MB);

    const placement_plan tight = plan_target(m, REST_MB);
    const placement_plan roomy = plan_target(m, REST_ROOMY_MB);
    CHECK(!table_on_device(tight) && table_on_device(roomy), "the table is on the card only where it fits");
    CHECK(tight.draft_kept_bytes.empty() && roomy.draft_kept_bytes.empty(), "no draft announced: nothing is kept");
    CHECK(tight.target_host_read_bytes() == tight.kv_context_host_bytes,
          "a gather-only table on the host is not among the bytes a token reads there");
    size_t table_charge = roomy.vram_bytes;
    for (const placement_entry & e : roomy.entries) {
        table_charge -= e.on_device && !e.get_rows_only ? placement_vram_charge_bytes(e.dst_size) : 0;
    }

    // A draft gets only what the tables free: the table moves to the host, and every other weight stays.
    g_draft_lines.clear();
    ggml_log_set(capture_draft_lines, nullptr);
    unified_cache_announce_draft_model(DEVICE, draft);
    const placement_plan kept  = plan_target(m, REST_ROOMY_MB);
    const placement_plan again = plan_target(m, REST_ROOMY_MB);
    ggml_log_set(nullptr, nullptr);
    CHECK(!table_on_device(kept), "the table goes to the host for the draft");
    CHECK(only_the_table_differs(kept, roomy), "nothing but the table moves");
    CHECK(kept.draft_kept_for(DEVICE) == draft, "the announced room is kept");
    CHECK(kept.vram_bytes == roomy.vram_bytes - table_charge, "the table's bytes are no longer the card's");
    CHECK(kept.weight_vram_bytes == roomy.weight_vram_bytes - table_charge, "nor the card's weight bytes");
    CHECK(kept.host_bytes == roomy.host_bytes + entry_of(kept, "token_embd.weight")->dst_size,
          "the host is charged for it");
    CHECK(residencies(again) == residencies(kept) && unified_cache_draft_model_bytes(DEVICE) == draft,
          "a plan reads the announcement without consuming it");
    CHECK(g_draft_lines.size() == 1, "the plans that keep the same room say it once");
    CHECK(g_draft_lines.size() == 1 && g_draft_lines[0].rfind("WARN ", 0) == 0 &&
              g_draft_lines[0].find("token_embd.weight") != std::string::npos,
          "the line is a warning and names the table that left the card");

    // The room a refit and the ring decision read leaves the kept room out.
    const size_t room = m.room();
    CHECK(unified_cache_kv_weight_capacity(DEVICE, MOCK_BUDGET, false, nullptr, draft) == room - draft,
          "the kept room is not capacity");
    CHECK(unified_cache_kv_weight_capacity(DEVICE, MOCK_BUDGET, false, nullptr, room + GRAIN) == 0, "nor below zero");

    // A draft that fits in what is already free moves nothing.
    unified_cache_announce_draft_model(DEVICE, m.scaled(100));
    const placement_plan little = plan_target(m, REST_ROOMY_MB);
    CHECK(table_on_device(little) && residencies(little) == residencies(roomy), "the free room is enough");
    CHECK(little.draft_kept_for(DEVICE) == m.scaled(100), "and it is kept");

    // More than the tables can free: the table goes, no layer follows it, and the draft has what is free.
    unified_cache_announce_draft_model(DEVICE, m.scaled(5000));
    const placement_plan greedy = plan_target(m, REST_ROOMY_MB);
    CHECK(!table_on_device(greedy) && only_the_table_differs(greedy, roomy), "no layer moves for a draft");
    CHECK(greedy.draft_kept_for(DEVICE) == m.room() - greedy.vram_bytes, "the draft has what the tables freed");

    // The measured pair: the table is on the host already, and the draft changes no weight's place.
    unified_cache_announce_draft_model(DEVICE, draft);
    const placement_plan same = plan_target(m, REST_MB);
    CHECK(residencies(same) == residencies(tight) && same.vram_bytes == tight.vram_bytes, "nothing more to move");
    CHECK(same.draft_kept_for(DEVICE) == m.room() - tight.vram_bytes && same.draft_kept_for(DEVICE) < draft,
          "the draft is told what is free");

    // A target whose layers do not all fit keeps every one it had: the draft gets the table's room and no other.
    unified_cache_clear_draft_announcement();
    const placement_plan over = plan_target(m, ZONE_MB + 1400);
    CHECK(table_on_device(over) && entries_on_host(over) > 0, "without a draft a layer is on the host, the table not");
    unified_cache_announce_draft_model(DEVICE, draft);
    const placement_plan over_kept = plan_target(m, ZONE_MB + 1400);
    CHECK(!table_on_device(over_kept) && only_the_table_differs(over_kept, over), "and no layer moves for the draft");
    CHECK(entries_on_host(over_kept) == entries_on_host(over) + 1, "one more weight is on the host: the table");

    // Another device's draft changes nothing here.
    unified_cache_clear_draft_announcement();
    unified_cache_announce_draft_model(DEVICE + 1, draft);
    const placement_plan elsewhere = plan_target(m, REST_ROOMY_MB);
    CHECK(residencies(elsewhere) == residencies(roomy) && elsewhere.draft_kept_bytes.empty(), "another card's draft");

    // Taken back: the plan is the one-model plan again.
    unified_cache_clear_draft_announcement();
    const placement_plan after = plan_target(m, REST_ROOMY_MB);
    CHECK(unified_cache_draft_model_bytes(DEVICE) == 0, "nothing is announced");
    CHECK(residencies(after) == residencies(roomy) && after.vram_bytes == roomy.vram_bytes &&
              after.host_bytes == roomy.host_bytes && after.draft_kept_bytes.empty(),
          "a load with no draft plans as before");

    // The pair end to end: the draft's own load, after the announcement is taken back, fits where the target left room,
    // and does not where the target was planned without it.
    for (bool announced : { true, false }) {
        if (announced) {
            unified_cache_announce_draft_model(DEVICE, draft);
        }
        const placement_plan target = plan_target(m, REST_ROOMY_MB);
        unified_cache_clear_draft_announcement();
        alloc_owner loaded = m.occupy(target.vram_bytes);
        m.cache->begin_model_load(1u << 0);
        CHECK((entries_on_host(plan_draft(draft)) == 0) == announced,
              "the draft fits only beside a plan that kept room");
        m.cache->set_live_model_mask(0);
        m.cache->begin_model_load(0);
    }

    // The multi-device planner keeps the same room on the device the draft is on.
    const placement_plan multi_roomy = plan_target_multi(m, REST_ROOMY_MB);
    CHECK(table_on_device(multi_roomy), "the table is on the first device");
    unified_cache_announce_draft_model(DEVICE, draft);
    const placement_plan multi_kept = plan_target_multi(m, REST_ROOMY_MB);
    CHECK(!table_on_device(multi_kept) && only_the_table_differs(multi_kept, multi_roomy), "only the table moves");
    CHECK(multi_kept.draft_kept_for(DEVICE) == draft && multi_kept.draft_kept_for(DEVICE + 1) == 0,
          "the room is kept on the draft's device");
    CHECK(multi_kept.per_device_vram.at(0) == multi_roomy.per_device_vram.at(0) - table_charge,
          "the device's total drops by the table");
    unified_cache_clear_draft_announcement();
}

// The same target with real KV: eight full-attention layers of KV_WIDTH-wide K and V, KV_CELL_BYTES a token for all
// eight together.
constexpr uint32_t KV_WIDTH      = 256;
constexpr uint32_t KV_N_CTX      = 1024;
constexpr size_t   KV_CELL_BYTES = 8 * 2 * KV_WIDTH * sizeof(uint16_t);
constexpr size_t   KV_SLACK      = 8 * kv_alloc_slack_per_layer;

placement_kv_info target_kv(uint32_t n_ctx) {
    placement_kv_info kv{};
    kv.n_layer      = 8;
    kv.n_embd_k_gqa = KV_WIDTH;
    kv.n_embd_v_gqa = KV_WIDTH;
    kv.n_ctx        = n_ctx;
    kv.layer_kind.assign(8, GGML_SYCL_KV_LAYER_FULL);
    kv.layer_k_width.assign(8, KV_WIDTH);
    kv.layer_v_width.assign(8, KV_WIDTH);
    return kv;
}

// No gathered-only table: a draft's room could move one, and these cases are about the KV's room. Both planners fit
// every layer, with more left than the draft of test_draft_room_gives_way_to_kv() and the KV's slack.
placement_plan plan_target_kv(const mock_arena &        m,
                              bool                      multi,
                              const placement_kv_info & kv        = target_kv(KV_N_CTX),
                              int                       n_experts = 0) {
    auto inventory = target_inventory(m, REST_ROOMY_MB, "attn_q");
    inventory.erase(inventory.begin());  // token_embd.weight
    if (!multi) {
        return compute_placement_plan(inventory, MOCK_BUDGET, DEVICE, kv, nullptr, n_experts, SIZE_MAX);
    }
    const std::vector<device_budget> two = {
        { DEVICE,     MOCK_BUDGET, MOCK_BUDGET, 1.0, true  },
        { DEVICE + 1, 0,           MOCK_BUDGET, 1.0, false },
    };
    return compute_multi_device_plan(two, inventory, 8, multi_gpu_mode::HYBRID, kv, nullptr, 0, SIZE_MAX);
}

// The zone's room once `plan`'s weights are on the device: what the context's KV fit has to read.
size_t kv_headroom_of(const mock_arena & m, const placement_plan & plan) {
    const size_t weights =
        plan.multi_device ? plan.per_device_vram.at(0) - plan.device_kv_vram_bytes(DEVICE) : plan.weight_vram_bytes;
    return m.room() > weights ? m.room() - weights : 0;
}

// The context's KV fit, as ggml_sycl_run_runtime_context_transaction() runs it, at a context of `n_ctx` tokens.
kv_residency_result fit_target_kv(const placement_plan & plan, size_t headroom, uint32_t n_ctx) {
    const placement_kv_info kv = target_kv(n_ctx);
    kv_residency_input      in;
    for (uint32_t l = 0; l < 8; ++l) {
        in.load_kv_device.push_back(plan.get_kv_device(static_cast<int>(l)));
        in.layer_kv_bytes.push_back(kv.kv_bytes_for_layer(l));
        in.swa_layer_mask.push_back(0);
    }
    in.devices   = { DEVICE };
    in.available = { headroom };
    return plan_runtime_kv_residency(in);
}

bool keeps_every_layer(const kv_residency_result & fit) {
    return fit.fits && fit.per_device.size() == 1 && fit.per_device[0].demoted_layers.empty();
}

// The planner charges a KV layer its bytes, and the context's fit asks for kv_alloc_slack_per_layer more for each layer
// on the device. A draft that wants more than is left gets what is left beside that, so the target keeps every layer.
void test_draft_room_leaves_the_kv_slack(mock_arena & m) {
    m.cache->begin_model_load(0);
    for (const bool multi : { false, true }) {
        unified_cache_clear_draft_announcement();
        const placement_plan alone = plan_target_kv(m, multi);
        CHECK(alone.device_kv_vram_bytes(DEVICE) == KV_N_CTX * KV_CELL_BYTES,
              "control: every layer's KV is on the device");
        CHECK(keeps_every_layer(fit_target_kv(alone, kv_headroom_of(m, alone), KV_N_CTX)),
              "control: without a draft the context's fit keeps every layer");
        const size_t left = kv_headroom_of(m, alone) - alone.device_kv_vram_bytes(DEVICE);
        CHECK(left > KV_SLACK, "control: the slack fits in what the plan leaves");

        unified_cache_announce_draft_model(DEVICE, left + m.scaled(1000));
        const placement_plan kept = plan_target_kv(m, multi);
        CHECK(residencies(kept) == residencies(alone) && kept.device_kv_vram_bytes(DEVICE) == KV_N_CTX * KV_CELL_BYTES,
              "the draft moves no weight and no KV");
        CHECK(kept.draft_kept_for(DEVICE) == left - KV_SLACK, "the draft has what is left beside the KV's slack");
        CHECK(keeps_every_layer(fit_target_kv(kept, kv_headroom_of(m, kept) - kept.draft_kept_for(DEVICE), KV_N_CTX)),
              "the room kept for the draft takes no layer's KV");

        // the slack costs only a draft that wants all of what is left
        unified_cache_announce_draft_model(DEVICE, 1);
        CHECK(plan_target_kv(m, multi).draft_kept_for(DEVICE) == 1, "a draft that fits beside the slack is kept whole");
    }
    unified_cache_clear_draft_announcement();
}

// The target's KV comes before the draft: KV that grows at the context (more sequences, SWA) takes the kept room before
// a layer is demoted, and what it took is no longer kept.
void test_draft_room_gives_way_to_kv(mock_arena & m) {
    m.cache->begin_model_load(0);
    unified_cache_clear_draft_announcement();
    const placement_plan alone = plan_target_kv(m, false);
    const size_t         want  = m.scaled(300);
    unified_cache_announce_draft_model(DEVICE, want);
    const placement_plan kept     = plan_target_kv(m, false);
    const size_t         headroom = kv_headroom_of(m, kept);
    CHECK(kept.draft_kept_for(DEVICE) == want && headroom == kv_headroom_of(m, alone),
          "control: the draft is kept whole, and the two plans leave the same room");

    // past the room beside the kept one, inside the headroom
    const uint32_t inside = static_cast<uint32_t>((headroom - want / 2 - KV_SLACK) / KV_CELL_BYTES);
    const size_t   demand = inside * KV_CELL_BYTES + KV_SLACK;
    CHECK(demand > headroom - want && demand <= headroom, "control: the growth is inside the kept room");
    CHECK(!keeps_every_layer(fit_target_kv(kept, headroom - want, inside)),
          "control: held out of the fit, the kept room would demote a layer");
    CHECK(keeps_every_layer(fit_target_kv(kept, headroom, inside)), "growth inside the kept room demotes nothing");
    CHECK(kv_draft_room_left(want, headroom, demand) == headroom - demand, "the KV's share is no longer kept");

    // past the headroom: the fit is the one without a draft
    const uint32_t past = static_cast<uint32_t>((headroom + m.scaled(300)) / KV_CELL_BYTES);
    const auto     with = fit_target_kv(kept, headroom, past);
    const auto     none = fit_target_kv(alone, kv_headroom_of(m, alone), past);
    CHECK(with.fits && !with.per_device.at(0).demoted_layers.empty() &&
              with.per_device.at(0).demoted_layers == none.per_device.at(0).demoted_layers,
          "growth past the kept room demotes what it demotes without a draft");

    CHECK(kv_draft_room_left(want, headroom, headroom - 2 * want) == want, "KV beside the room leaves it whole");
    CHECK(kv_draft_room_left(want, headroom, headroom) == 0, "KV in all of the headroom leaves none");
    CHECK(kv_draft_room_left(want, headroom, headroom + 1) == 0, "nor below none");

    // and the auto micro-batch trial's question, once a rung's compute buffers are in place
    CHECK(kv_zone_holds_draft_room(0, 0), "no room kept: nothing to hold");
    CHECK(kv_zone_holds_draft_room(want, want), "free bytes the size of the room hold it");
    CHECK(!kv_zone_holds_draft_room(want, want - 1), "a byte of it taken does not");
    unified_cache_clear_draft_announcement();
}

// llama.cpp-ufix: the target's context opens with more sequences than the load is told, so its window KV is larger
// than one sequence's, and the difference came out of the room kept for the draft. With the context's shape announced,
// the kept room is still free once that context holds its KV.
void test_draft_room_charges_the_kv_the_context_opens_with(mock_arena & m) {
    constexpr uint32_t SEQS = 4, CONTEXT = 2048;
    m.cache->begin_model_load(0);
    unified_cache_clear_draft_announcement();

    placement_kv_info load = target_kv(KV_N_CTX);
    load.layer_kind.assign(8, GGML_SYCL_KV_LAYER_SWA);
    load.n_swa                = 128;
    load.n_ctx_context        = CONTEXT;
    placement_kv_info context = load;  // as the context is built
    context.n_ctx             = CONTEXT;
    context.n_seq_max         = SEQS;
    context.kv_unified        = true;
    size_t demand             = 0;
    for (uint32_t l = 0; l < 8; ++l) {
        demand += context.kv_bytes_for_layer(l) + kv_alloc_slack_per_layer;
    }

    ggml_sycl_placement_envelope envelope{};
    envelope.n_seq_max = 1;              // what a load is told
    auto inventory     = target_inventory(m, REST_ROOMY_MB, "attn_q");
    inventory.erase(inventory.begin());  // token_embd.weight
    const auto plan = [&]() {
        return compute_placement_plan(inventory, MOCK_BUDGET, DEVICE, load, &envelope, 0, SIZE_MAX);
    };
    const auto plan_two = [&]() {
        const std::vector<device_budget> two = {
            { DEVICE,     MOCK_BUDGET, MOCK_BUDGET, 1.0, true  },
            { DEVICE + 1, 0,           MOCK_BUDGET, 1.0, false },
        };
        return compute_multi_device_plan(two, inventory, 8, multi_gpu_mode::HYBRID, load, &envelope, 0, SIZE_MAX);
    };
    const auto left_after_context = [&](const placement_plan & p) {
        return kv_draft_room_left(p.draft_kept_for(DEVICE), kv_headroom_of(m, p), demand);
    };

    unified_cache_announce_draft_model(DEVICE, m.scaled(1000));  // more than the plan leaves
    const placement_plan blind     = plan();
    const placement_plan blind_two = plan_two();
    CHECK(blind.draft_kept_for(DEVICE) > 0 && left_after_context(blind) < blind.draft_kept_for(DEVICE),
          "control: told one sequence, the context's KV takes from the kept room");
    unified_cache_announce_target_kv_shape(SEQS, true, false);
    const placement_plan told = plan();
    CHECK(told.planner_n_seq_max == SEQS && told.planner_kv_unified, "the plan is made for the context's shape");
    CHECK(told.draft_kept_for(DEVICE) > 0 && left_after_context(told) == told.draft_kept_for(DEVICE),
          "the context's KV takes nothing of the kept room");
    CHECK(residencies(told) == residencies(blind), "and the charge moves no weight");
    const placement_plan told_two = plan_two();
    CHECK(told_two.planner_n_seq_max == SEQS &&
              told_two.device_kv_vram_bytes(DEVICE) > blind_two.device_kv_vram_bytes(DEVICE),
          "the plan for two devices charges the window at the context's sequences too");

    // A named micro-batch: a window layer holds it beside the window. Its KV is more than this target leaves, so on a
    // smaller one, where some room is still kept beside it.
    auto smaller = target_inventory(m, REST_ROOMY_MB - 600, "attn_q");
    smaller.erase(smaller.begin());  // token_embd.weight
    const size_t demand_planning = demand;
    load.n_ubatch_context        = 1024;
    context.n_ubatch             = 1024;
    demand                       = 0;
    for (uint32_t l = 0; l < 8; ++l) {
        demand += context.kv_bytes_for_layer(l) + kv_alloc_slack_per_layer;
    }
    CHECK(demand > demand_planning, "control: the named micro-batch makes the window larger");
    const placement_plan wide = compute_placement_plan(smaller, MOCK_BUDGET, DEVICE, load, &envelope, 0, SIZE_MAX);
    CHECK(wide.draft_kept_for(DEVICE) > 0 && left_after_context(wide) == wide.draft_kept_for(DEVICE),
          "and the micro-batch the caller named");
    load.n_ubatch_context = 0;

    // Split streams: llama pads each sequence's share to 256 cells, so 3 sequences of a 600-cell context hold 3 x 256.
    // Small enough that its KV leaves the draft some of the room, so the room is what shows the cells charged.
    placement_kv_info split = load;
    split.layer_kind.assign(8, GGML_SYCL_KV_LAYER_FULL);
    split.n_swa                     = 0;
    split.n_ctx                     = KV_N_CTX / 4;
    split.n_ctx_context             = 600;
    placement_kv_info split_context = split;
    split_context.n_ctx             = 3 * 256;
    split_context.n_seq_max         = 3;
    split_context.kv_unified        = false;
    size_t split_demand             = 0;
    for (uint32_t l = 0; l < 8; ++l) {
        split_demand += split_context.kv_bytes_for_layer(l) + kv_alloc_slack_per_layer;
    }
    unified_cache_announce_target_kv_shape(3, false, false);
    const placement_plan padded = compute_placement_plan(inventory, MOCK_BUDGET, DEVICE, split, &envelope, 0, SIZE_MAX);
    CHECK(padded.draft_kept_for(DEVICE) > 0 &&
              kv_draft_room_left(padded.draft_kept_for(DEVICE), kv_headroom_of(m, padded), split_demand) ==
                  padded.draft_kept_for(DEVICE),
          "split streams are charged the cells llama pads them to");
    // the stage publishes the attention shape ahead of its plan and sizes the zones from it: the same cells
    CHECK(
        unified_cache_publish_planned_onednn_graph_scratch_shape(DEVICE, split, &envelope).n_ctx == split_context.n_ctx,
        "and the attention scratch shape ahead of the plan is of those cells");

    // the shape counts only beside an announced draft, and goes with the announcement
    unified_cache_clear_draft_announcement();
    unified_cache_announce_target_kv_shape(SEQS, true, false);
    CHECK(plan().planner_n_seq_max == 1, "without a draft the plan is the one it was");
    unified_cache_clear_draft_announcement();
    unified_cache_announce_draft_model(DEVICE, 1);
    CHECK(plan().planner_n_seq_max == 1, "a withdrawn announcement forgets the shape");
    unified_cache_clear_draft_announcement();
}

// The plan's forecast of the context's host-tier KV (kv_context_host_bytes) is what the runtime's fit keeps on the
// host: that context's KV may take the room kept for the draft, so the forecast counts the room as free. A plan that
// holds a context room leaves the draft only what that room did not take, so the two meet where the room is refused by
// cost: routed experts and a context expected almost empty, as test-sycl-layout-choice's kv_cost_case prices it.
void test_draft_room_host_kv_forecast(mock_arena & m) {
    m.cache->begin_model_load(0);
    unified_cache_clear_draft_announcement();
    const size_t   headroom = kv_headroom_of(m, plan_target_kv(m, false));
    const size_t   want     = m.scaled(300);
    // the headroom holds 5.5 of this context's 8 layers: 5 with the slack or without, 4 without the kept room too
    const uint32_t context  = static_cast<uint32_t>(headroom * 16 / 11 / KV_CELL_BYTES);

    placement_kv_info kv = target_kv(KV_N_CTX);
    kv.n_ctx_context     = context;
    kv.ctx_fill_pct      = 1.0;
    kv.host_attn_gbps    = 30.0;
    kv.host_split_us     = 0.0;
    kv.cpu_expert_gbps   = 40.0;
    kv.n_expert_used     = 1;

    unified_cache_announce_draft_model(DEVICE, want);
    const placement_plan plan = plan_target_kv(m, false, kv, /*n_experts=*/4);
    CHECK(plan.kv_context_reserve_bytes == 0, "control: the context room is refused by cost");
    CHECK(plan.draft_kept_for(DEVICE) == want && kv_headroom_of(m, plan) == headroom,
          "control: the draft is kept whole");
    const kv_residency_result fit  = fit_target_kv(plan, headroom, context);
    const kv_residency_result less = fit_target_kv(plan, headroom - want, context);
    CHECK(fit.fits && fit.host_need_bytes > 0 && less.host_need_bytes > fit.host_need_bytes,
          "control: the context needs the host, and more of it without the kept room");
    CHECK(plan.kv_context_host_bytes == fit.host_need_bytes, "the host KV forecast is what the runtime's fit keeps");
    unified_cache_clear_draft_announcement();
}

// The tables that leave the card when a draft is `short_mb` more than the free room, of a target with these gathered-only
// tables (in MB of the failing pair's zone) and `rest_mb` of other weights: their names, in the order of `tables`.
std::string tables_moved(const mock_arena &                                  m,
                         const std::vector<std::pair<std::string, size_t>> & tables,
                         size_t                                              rest_mb,
                         size_t                                              short_mb) {
    std::vector<placement_tensor_info> inventory;
    for (const auto & [name, mb] : tables) {
        placement_tensor_info table(name, m.scaled(mb));
        table.get_rows_only = true;
        inventory.push_back(table);
    }
    for (int layer = 0; layer < 8; ++layer) {
        inventory.emplace_back("blk." + std::to_string(layer) + ".ffn_up.weight",
                               m.scaled(rest_mb) / 8 / GRAIN * GRAIN);
    }
    const auto plan = [&]() {
        return compute_placement_plan(inventory, MOCK_BUDGET, DEVICE, placement_kv_info{}, nullptr, 0, SIZE_MAX);
    };
    const placement_plan alone = plan();
    CHECK(entries_on_host(alone) == 0, "control: without a draft every weight is on the card");
    unified_cache_announce_draft_model(DEVICE, m.room() - alone.vram_bytes + m.scaled(short_mb));
    const placement_plan kept = plan();
    unified_cache_clear_draft_announcement();
    std::string moved;
    for (const auto & [name, mb] : tables) {
        if (!entry_of(kept, name.c_str())->on_device) {
            moved += name + " ";
        }
    }
    CHECK(entries_on_host(kept) == (size_t) std::count(moved.begin(), moved.end(), ' '), "no other weight moves");
    return moved;
}

// The smallest single table that covers the shortfall moves; if none does, the largest, and then again.
void test_draft_room_picks_tables(mock_arena & m) {
    m.cache->begin_model_load(0);
    const std::vector<std::pair<std::string, size_t>> two = {
        { "token_embd.weight",           500  },
        { "per_layer_token_embd.weight", 2000 }
    };
    CHECK(tables_moved(m, two, ZONE_MB - 3000, 1500) == "per_layer_token_embd.weight ", "one table covers: it alone");
    const std::vector<std::pair<std::string, size_t>> three = {
        { "token_embd.weight",           300  },
        { "per_layer_token_embd.weight", 1000 },
        { "position_embd.weight",        500  }
    };
    CHECK(tables_moved(m, three, ZONE_MB - 2300, 200) == "token_embd.weight ", "the smallest that covers");
    CHECK(tables_moved(m, three, ZONE_MB - 2300, 1200) == "token_embd.weight per_layer_token_embd.weight ",
          "none covers: the largest, then the smallest that covers the rest");
}

// A host that cannot take the table keeps it on the card: the plan is made again without the draft's room. The host
// plan rounds to whole pinned chunks (2 GiB without a cache), so a weight too big for the card fills one chunk to half
// a table short of full, and the moved table needs a second one.
void test_draft_room_on_a_full_host(mock_arena & m) {
    m.cache->begin_model_load(0);
    const size_t draft = m.scaled(DRAFT_WANT_MB);
    for (const bool multi : { false, true }) {
        const auto plan = [&](size_t big, size_t host_budget) {
            std::vector<placement_tensor_info> inventory = target_inventory(m, REST_ROOMY_MB);
            inventory.emplace_back("blk.8.ffn_up.weight", big);
            if (!multi) {
                return compute_placement_plan(inventory, MOCK_BUDGET, DEVICE, placement_kv_info{}, nullptr, 0,
                                              host_budget);
            }
            const std::vector<device_budget> two = {
                { DEVICE,     MOCK_BUDGET, MOCK_BUDGET, 1.0, true  },
                { DEVICE + 1, 0,           MOCK_BUDGET, 1.0, false },
            };
            return compute_multi_device_plan(two, inventory, 9, multi_gpu_mode::HYBRID, placement_kv_info{}, nullptr, 0,
                                             host_budget);
        };
        unified_cache_clear_draft_announcement();
        // the zones grow with the big weight faster than its bytes (the scratch zone holds it too): measured, not assumed
        const size_t         mib   = 1ULL << 20;
        const placement_plan first = plan(128 * mib, SIZE_MAX);
        const placement_plan more  = plan(160 * mib, SIZE_MAX);
        const size_t         chunk = first.host_zone_terms.chunk;
        const size_t         table = entry_of(first, "token_embd.weight")->dst_size;
        const size_t         slope = (more.host_zone_terms.zones() - first.host_zone_terms.zones()) / (32 * mib);
        CHECK(table_on_device(first) && entries_on_host(first) == 1, "control: only the big weight is on the host");
        CHECK(first.host_zone_terms.zones() < chunk && slope > 0, "control: the first host plan is below one chunk");
        const size_t big =
            (128 * mib + (chunk - first.host_zone_terms.zones() - table / 2) / std::max<size_t>(slope, 1)) / GRAIN *
            GRAIN;

        const placement_plan open = plan(big, SIZE_MAX);
        unified_cache_announce_draft_model(DEVICE, draft);
        const placement_plan moved = plan(big, SIZE_MAX);
        CHECK(table_on_device(open) && !table_on_device(moved), "control: the draft moves the table");
        CHECK(moved.host_planned_bytes > open.host_planned_bytes, "control: the table costs the host plan a chunk");
        const size_t tight = open.host_planned_bytes + (moved.host_planned_bytes - open.host_planned_bytes) / 2;

        const placement_plan back = plan(big, tight);
        CHECK(table_on_device(back) && residencies(back) == residencies(open), "the table stays on the card");
        CHECK(back.draft_kept_bytes.empty() && back.host_planned_bytes <= tight, "and the plan fits its host budget");

        const placement_plan fits = plan(big, moved.host_planned_bytes);
        CHECK(!table_on_device(fits) && fits.draft_kept_for(DEVICE) == draft, "a host that can take it does");
        unified_cache_clear_draft_announcement();
    }
}

// No table moves that would take host_bytes past the host budget. A locked mapping is charged to host_bytes and lives in
// no pinned zone, so no other figure of the plan sees it. The last sixteen weights are ones no card holds: the host has
// them already, and the budget leaves beside them the small table's bytes, or one byte less. They are many so that the
// pinned figure, whose staging and scratch follow the largest one, stays below them.
void test_draft_room_host_budget(mock_arena & m) {
    m.cache->begin_model_load(0);
    placement_kv_info locked;
    locked.load_maps_files  = true;
    locked.load_locks_files = true;
    std::vector<placement_tensor_info> inventory;
    for (const char * name : { "token_embd.weight", "per_layer_token_embd.weight" }) {
        placement_tensor_info table(name, m.scaled(inventory.empty() ? 500 : 2000));
        table.get_rows_only = true;
        inventory.push_back(table);
    }
    for (int layer = 0; layer < 8; ++layer) {
        inventory.emplace_back("blk." + std::to_string(layer) + ".ffn_up.weight",
                               m.scaled(ZONE_MB - 3000) / 8 / GRAIN * GRAIN);
    }
    for (int layer = 8; layer < 24; ++layer) {
        inventory.emplace_back("blk." + std::to_string(layer) + ".ffn_up.weight", size_t(1) << 30);
    }
    const auto on_card = [](const placement_plan & plan, const char * name) {
        const placement_entry * e = entry_of(plan, name);
        return e != nullptr && e->on_device;
    };
    for (const bool multi : { false, true }) {
        const auto plan = [&](size_t host_budget) {
            if (!multi) {
                return compute_placement_plan(inventory, MOCK_BUDGET, DEVICE, locked, nullptr, 0, host_budget);
            }
            const std::vector<device_budget> two = {
                { DEVICE,     MOCK_BUDGET, MOCK_BUDGET, 1.0, true  },
                { DEVICE + 1, 0,           MOCK_BUDGET, 1.0, false },
            };
            return compute_multi_device_plan(two, inventory, 24, multi_gpu_mode::HYBRID, locked, nullptr, 0,
                                             host_budget);
        };
        unified_cache_clear_draft_announcement();
        const placement_plan alone = plan(SIZE_MAX);
        CHECK(entries_on_host(alone) == 16 && on_card(alone, "token_embd.weight") &&
                  on_card(alone, "per_layer_token_embd.weight"),
              "control: only the sixteen are on the host");
        const size_t small = entry_of(alone, "token_embd.weight")->dst_size;

        unified_cache_announce_draft_model(DEVICE, m.room() - alone.vram_bytes + m.scaled(1500));
        const placement_plan open = plan(SIZE_MAX);
        CHECK(on_card(open, "token_embd.weight") && !on_card(open, "per_layer_token_embd.weight"),
              "control: the large table covers the shortfall");
        CHECK(open.host_planned_bytes == alone.host_planned_bytes && open.host_planned_bytes <= alone.host_bytes,
              "control: no pinned figure sees a locked table");

        const placement_plan some = plan(alone.host_bytes + small);
        CHECK(!on_card(some, "token_embd.weight") && on_card(some, "per_layer_token_embd.weight"),
              "the table the host can take moves, the other stays");
        CHECK(some.host_bytes <= alone.host_bytes + small, "the host is within its budget");

        const placement_plan none = plan(alone.host_bytes + small - 1);
        CHECK(residencies(none) == residencies(alone) && none.host_bytes == alone.host_bytes,
              "no table moves past the host budget");
        CHECK(none.draft_kept_for(DEVICE) > 0, "the draft still has what was free");
        unified_cache_clear_draft_announcement();
    }
}

// --zones-q4, --zones-row: the zones a target builds and the draft model loaded after it then finds (llama.cpp-5ozz),
// on a real unified_cache on the OpenCL CPU device, with the planned terms published as the two loads publish them.
constexpr size_t MIB          = 1024 * 1024;
constexpr size_t ZONES_BUDGET = 2048 * MIB;

// The Q4 Glimmer pair on the B70 (llama.cpp-lgwc, c104/pr35740.log): dense Q8_1 rows, f16 copies and compute buffers.
constexpr size_t F16_WEIGHT = 265814016;  // a 19968 x 6656 weight as f16, both models' widest
constexpr size_t COMPUTE    = 4076 * MIB / 10;

struct dense_terms {
    size_t q8_per_token;
    size_t f16_bytes;
    size_t f16_per_token;
};

constexpr dense_terms TARGET_DENSE = { 22464, F16_WEIGHT, 39936 };
constexpr dense_terms DRAFT_DENSE  = { 37440, 32 * MIB / 10, 13312 };

const lifecycle::SlotToken TARGET_OWNER = { 0, 1 };
const lifecycle::SlotToken DRAFT_OWNER  = { 1, 1 };

void publish_dense(lifecycle::SlotToken owner, const dense_terms & t, uint32_t n_ubatch) {
    zone_dequant_f16_inputs f16;
    f16.weight_bytes         = t.f16_bytes;
    f16.src1_bytes_per_token = t.f16_per_token;
    CHECK(unified_cache_set_planned_mmq_src1_scratch(DEVICE, owner, t.q8_per_token, n_ubatch), "the Q8_1 row plans");
    CHECK(unified_cache_set_planned_dequant_f16_scratch(DEVICE, owner, f16, n_ubatch), "the f16 copies plan");
}

zone_onednn_pp_pair onednn_pair(size_t activation_row, uint32_t n_ubatch) {
    zone_onednn_pp_pair pair;
    pair.weights_bytes        = F16_WEIGHT;
    pair.activations_bytes    = activation_row * n_ubatch;
    pair.src1_bytes_per_token = activation_row;
    pair.n_ubatch             = n_ubatch;
    pair.sized                = true;
    return pair;
}

const onednn_graph_scratch_planned_shape GRAPH = { 32, 32, 2048, 512, 2048 };

void publish_onednn(const zone_onednn_pp_pair & pair) {
    unified_cache_set_planned_onednn_scratchpad_pair(DEVICE, pair.weights_bytes, pair.activations_bytes);
    unified_cache_set_planned_onednn_graph_scratch_shape(DEVICE, GRAPH.n_head_ctx_max, GRAPH.n_head_swa_max,
                                                         GRAPH.n_swa, GRAPH.n_ubatch, GRAPH.n_ctx);
}

struct zone_sizes {
    size_t onednn;
    size_t runtime;
};

zone_sizes sizes_of(const unified_cache & cache) {
    return { cache.zone_capacity(vram_zone_id::ONEDNN), cache.zone_capacity(vram_zone_id::RUNTIME) };
}

// What a draft context of DRAFT_DENSE draws at `n_ubatch`.
size_t draft_set_bytes(uint32_t n_ubatch) {
    size_t q8 = 0, src0 = 0, src1 = 0;
    CHECK(zone_mmq_src1_scratch_bytes(DRAFT_DENSE.q8_per_token, n_ubatch, &q8) &&
              zone_dequant_f16_plan_bytes(DRAFT_DENSE.f16_bytes, DRAFT_DENSE.f16_per_token, n_ubatch, &src0, &src1),
          "the draft's set sizes");
    return q8 + src0 + src1;
}

// llama.cpp-5ozz: the target's compute buffers are placed while the draft is only announced. Its set is held beside the
// publishing context's own, on each device it was announced for, and the hold's records stay that context's.
void test_announced_draft_hold() {
    const uint64_t context = unified_cache_mint_planned_scratch_owner();
    unified_cache_set_planned_scratch_hold(DEVICE, 10 * MIB, context);
    unified_cache_hold_announced_draft_scratch(DEVICE);
    CHECK(unified_cache_get_planned_scratch_hold(DEVICE) == 10 * MIB, "no announcement, nothing more is held");

    publish_dense(unified_cache_draft_terms_owner(), DRAFT_DENSE, 512);
    CHECK(unified_cache_set_planned_mmq_src1_scratch(DEVICE + 1, unified_cache_draft_terms_owner(),
                                                     DRAFT_DENSE.q8_per_token, 512),
          "the draft's row plans on a second device");
    for (const int device : { DEVICE, DEVICE + 1 }) {
        unified_cache_hold_announced_draft_scratch(device);
        unified_cache_hold_announced_draft_scratch(device);  // a second publish adds it once
    }
    size_t   held  = 0;
    uint64_t owner = 0;
    unified_cache_get_planned_scratch_hold_state(DEVICE, &held, &owner);
    CHECK(held == 10 * MIB + draft_set_bytes(512) && owner == context,
          "held beside the context's own part, the hold's owner unchanged");
    CHECK(unified_cache_get_planned_scratch_hold(DEVICE + 1) != 0, "and on the second device");
    unified_cache_clear_draft_announcement();
    CHECK(unified_cache_get_planned_scratch_hold(DEVICE) == 10 * MIB &&
              unified_cache_get_planned_scratch_hold(DEVICE + 1) == 0,
          "a withdrawn announcement takes its part from every device");
    CHECK(unified_cache_release_planned_scratch_hold(DEVICE, context) &&
              unified_cache_get_planned_scratch_hold(DEVICE) == 0,
          "and the context's teardown leaves nothing held");
}

// llama.cpp-5ozz: a withdrawal on another thread between a publish's read of the figure and its store. The publish
// runs the withdrawal at that point, so every run meets the case. Nothing may stay held once both have returned.
void test_announced_draft_withdrawal_beside_a_publish() {
    publish_dense(unified_cache_draft_terms_owner(), DRAFT_DENSE, 512);
    unified_cache_hold_announced_draft_scratch(DEVICE, unified_cache_clear_draft_announcement);
    CHECK(unified_cache_get_planned_scratch_hold(DEVICE) == 0, "a withdrawal beside a publish leaves nothing held");
}

// llama.cpp-5ozz: the draft is announced and another context publishes its part after a publish read no figure and
// before it stored. The stale figure does not take the part away.
void test_announced_draft_publish_beside_an_announcement() {
    unified_cache_hold_announced_draft_scratch(DEVICE, [] {
        publish_dense(unified_cache_draft_terms_owner(), DRAFT_DENSE, 512);
        unified_cache_hold_announced_draft_scratch(DEVICE);
    });
    CHECK(unified_cache_get_planned_scratch_hold(DEVICE) == draft_set_bytes(512), "a stale publish keeps the part");
    unified_cache_clear_draft_announcement();
}

// The target's load: its own terms, and the announced draft's. Returns the cache, its zones built.
unified_cache * load_target(sycl::queue &               q,
                            const dense_terms &         target,
                            size_t                      compute,
                            const zone_onednn_pp_pair & pair,
                            const zone_onednn_pp_pair & draft_pair) {
    set_mock_environment();
    set_unified_cache_budget(ZONES_BUDGET);
    unified_cache * cache = unified_cache_register_for_queue(DEVICE, q);
    if (cache == nullptr || !cache->arena_active()) {
        return nullptr;
    }
    publish_onednn(pair);
    publish_dense(TARGET_OWNER, target, 512);
    CHECK(unified_cache_set_planned_compute_term(DEVICE, TARGET_OWNER, compute), "the compute term plans");
    publish_dense(unified_cache_draft_terms_owner(), DRAFT_DENSE, 512);
    unified_cache_announce_draft_onednn(DEVICE, draft_pair, GRAPH);
    CHECK(unified_cache_ensure_planned_arena_zones(DEVICE), "the target's zones build");
    // The target's first context publishes while the announcement stands: the draft's set is held beside what its
    // compute buffers are placed against. The announcement goes before the draft's own load, and the part with it.
    unified_cache_hold_announced_draft_scratch(DEVICE);
    CHECK(unified_cache_get_planned_scratch_hold(DEVICE) == draft_set_bytes(512), "the announced draft's set is held");
    unified_cache_clear_draft_announcement();
    CHECK(unified_cache_get_planned_scratch_hold(DEVICE) == 0, "and goes with the announcement");
    return cache;
}

// Bytes of the shared zone in use, so no zone can be rebuilt: what the live target's weights and KV are.
alloc_owner hold_arena() {
    allocation_result got = unified_cache_zone_allocate_owner(DEVICE, vram_zone_id::WEIGHT, 64 * MIB, GRAIN);
    CHECK(bool(got), "the arena holds a live model's bytes");
    return std::move(got.owner);
}

// The Q4 target at -c 2048: its zones are built at n_ubatch 512 with the announced draft's terms in them (ONEDNN 465.0
// MiB, RUNTIME 698.9 MiB). Its context opens at 2048, and the draft's load then asks for a RUNTIME zone of 812.3 MiB,
// its compute term among it, that the built zone does not hold.
void test_zones_of_the_q4_pair(sycl::queue & q) {
    test_announced_draft_hold();
    test_announced_draft_withdrawal_beside_a_publish();
    test_announced_draft_publish_beside_an_announcement();
    const zone_onednn_pp_pair target_pair = onednn_pair(0, 512);
    const zone_onednn_pp_pair draft_pair  = onednn_pair(39936, 512);
    unified_cache *           cache       = load_target(q, TARGET_DENSE, COMPUTE, target_pair, draft_pair);
    CHECK(cache != nullptr, "the mock cache has an arena");
    if (cache == nullptr) {
        return;
    }
    const zone_sizes built = sizes_of(*cache);

    // The announcement: what the draft's load asks at the micro-batch the zones were built for is already in them.
    // Without it the draft still loads, on less Graph room than it plans, so the load below does not show this.
    publish_onednn(draft_pair);
    publish_dense(DRAFT_OWNER, DRAFT_DENSE, 512);
    size_t need = 0;
    CHECK(unified_cache_get_planned_onednn_scratchpad_bytes(DEVICE) <= built.onednn,
          "the target's ONEDNN zone holds the draft's pair beside the oneDNN Graph floor");
    CHECK(unified_cache_get_planned_runtime_zone_requirement(DEVICE, &need) && need <= built.runtime,
          "the target's RUNTIME zone holds the draft's Q8_1 row");

    publish_dense(TARGET_OWNER, TARGET_DENSE, 2048);  // the target's context re-plans at its micro-batch
    alloc_owner live = hold_arena();

    publish_onednn(draft_pair);
    publish_dense(DRAFT_OWNER, DRAFT_DENSE, 512);
    CHECK(unified_cache_set_planned_compute_term(DEVICE, DRAFT_OWNER, 40 * MIB), "the draft's compute term plans");
    CHECK(unified_cache_ensure_planned_arena_zones(DEVICE), "the draft loads beside the live target");
    const zone_sizes after = sizes_of(*cache);
    CHECK(after.onednn == built.onednn && after.runtime == built.runtime, "no zone moved under the live target");
    CHECK(unified_cache_get_planned_runtime_zone_requirement(DEVICE, &need) && need > after.runtime,
          "the case does ask for more RUNTIME than the zone holds");

    // Both contexts open, the target's at 2048 and the draft's at 512. Each context has buffers of its own and draws
    // its own model's set, and the kept zone holds the two. The device's figures, the largest of each input, put the
    // draft's wider row at the target's micro-batch and are no context's set.
    const uint64_t target_context = unified_cache_mint_planned_scratch_owner();
    const uint64_t draft_context  = unified_cache_mint_planned_scratch_owner();
    CHECK(unified_cache_replan_planned_dense_scratch(DEVICE, TARGET_OWNER, target_context, 2048, nullptr) &&
              unified_cache_replan_planned_dense_scratch(DEVICE, DRAFT_OWNER, draft_context, 512, nullptr),
          "the two contexts publish");
    const planned_dense_scratch_plan target_set =
        unified_cache_get_planned_context_dense_scratch(DEVICE, target_context);
    const planned_dense_scratch_plan draft_set = unified_cache_get_planned_context_dense_scratch(DEVICE, draft_context);
    const auto                       bytes_of  = [](const planned_dense_scratch_plan & set) {
        return set.q8_bytes + set.f16_src0_bytes + set.f16_src1_bytes;
    };
    const auto q8_bytes_of = [](size_t per_token, uint32_t n_ubatch) {
        size_t out = 0;
        (void) zone_mmq_src1_scratch_bytes(per_token, n_ubatch, &out);
        return out;
    };
    CHECK(target_set.q8_bytes == q8_bytes_of(TARGET_DENSE.q8_per_token, 2048) && target_set.q8_n_ubatch == 2048,
          "the target's context draws the target's own row");
    CHECK(draft_set.q8_bytes == q8_bytes_of(DRAFT_DENSE.q8_per_token, 512) && draft_set.f16_src0_bytes < F16_WEIGHT / 8,
          "the draft's context draws the draft's own row and weight");
    const size_t both = bytes_of(target_set) + bytes_of(draft_set);
    CHECK(both <= after.runtime && 2 * unified_cache_get_planned_mmq_src1_scratch_bytes(DEVICE) +
                                           2 * unified_cache_get_planned_dequant_f16_scratch_bytes(DEVICE) >
                                       after.runtime,
          "the two own sets fit the kept zone, two of the device's largest do not");
    CHECK(unified_cache_get_planned_scratch_totals(DEVICE).dense_models == both, "the models' sets, summed");

    size_t   asked = 0, capacity = 0;
    uint32_t largest = 0;
    CHECK(unified_cache_dense_scratch_runtime_fit(DEVICE, 2048, &asked, &capacity, &largest, TARGET_OWNER) &&
              asked == both,
          "the target's context fits its own set beside the draft's");
    CHECK(
        unified_cache_dense_scratch_runtime_fit(DEVICE, 512, &asked, &capacity, &largest, DRAFT_OWNER) && asked == both,
        "and the draft's beside the target's");

    // What no context has drawn yet is held for each, and a context's teardown gives back its own bytes alone.
    unified_cache_set_planned_scratch_hold(DEVICE, bytes_of(target_set), target_context);
    unified_cache_set_planned_scratch_hold(DEVICE, bytes_of(draft_set), draft_context);
    CHECK(unified_cache_get_planned_scratch_hold(DEVICE) == both, "the hold keeps both sets' bytes");
    CHECK(unified_cache_release_planned_scratch_hold(DEVICE, draft_context) &&
              unified_cache_get_planned_scratch_hold(DEVICE) == bytes_of(target_set),
          "the draft's teardown leaves the target's");
    CHECK(unified_cache_release_planned_scratch_hold(DEVICE, target_context) &&
              unified_cache_get_planned_scratch_hold(DEVICE) == 0,
          "and the target's leaves nothing held");
    CHECK(unified_cache_release_planned_dense_scratch_context(DEVICE, draft_context), "the draft's context goes");

    // A second model as large as the target: the largest of each input stays where it was, the two sets do not fit.
    publish_dense(DRAFT_OWNER, TARGET_DENSE, 2048);
    CHECK(!unified_cache_ensure_planned_arena_zones(DEVICE), "a zone that holds one set and not both refuses");
    CHECK(unified_cache_release_planned_dense_scratch_context(DEVICE, target_context), "the target's context goes");

    // Only the compute term gives way: a draft whose own dense scratch alone does not fit is still refused.
    publish_dense(DRAFT_OWNER, { 600000, DRAFT_DENSE.f16_bytes, DRAFT_DENSE.f16_per_token }, 2048);
    CHECK(!unified_cache_ensure_planned_arena_zones(DEVICE), "a zone short of the dense scratch still refuses");
    unified_cache_drop_planned_load_terms(DRAFT_OWNER);
    unified_cache_drop_planned_load_terms(TARGET_OWNER);
}

// A RUNTIME zone sized exactly, with no compute term to give way, and a draft whose Q8_1 row is wider than the
// target's: the room for it has to be in the zone the target builds.
void test_zones_hold_the_drafts_wider_row(sycl::queue & q) {
    const dense_terms         target = { TARGET_DENSE.q8_per_token, 800 * MIB, TARGET_DENSE.f16_per_token };
    const zone_onednn_pp_pair pair   = onednn_pair(0, 512);
    unified_cache *           cache  = load_target(q, target, 0, pair, pair);
    CHECK(cache != nullptr, "the mock cache has an arena");
    if (cache == nullptr) {
        return;
    }
    const zone_sizes built = sizes_of(*cache);

    alloc_owner live = hold_arena();
    publish_dense(DRAFT_OWNER, DRAFT_DENSE, 512);
    CHECK(unified_cache_ensure_planned_arena_zones(DEVICE), "the draft loads into the zone the target built");
    // all of it: the two models' sets, which are more than the one set the requirement counts
    size_t       need        = 0;
    size_t       unspillable = 0;
    const size_t one_set     = unified_cache_get_planned_mmq_src1_scratch_bytes(DEVICE) +
                           unified_cache_get_planned_dequant_f16_scratch_bytes(DEVICE);
    CHECK(unified_cache_get_planned_runtime_zone_requirement(DEVICE, &need) &&
              zone_runtime_unspillable_bytes(
                  need, 0, one_set, unified_cache_get_planned_scratch_totals(DEVICE).dense_models, &unspillable) &&
              unspillable > need && unspillable <= built.runtime && unspillable > built.runtime - 256,
          "and it needs all of that zone");
    unified_cache_drop_planned_load_terms(DRAFT_OWNER);
    unified_cache_drop_planned_load_terms(TARGET_OWNER);
}

constexpr uint32_t CAP_HEADS = 32, CAP_SWA = 2048, CAP_UBATCH = 512, CAP_CTX = 16384;

// A target's load beside the attention scratch cap: one weight, planned by the real planner into the arena as it stands.
// The plan publishes the attention shape the zones are built for, as a load's plan does.
constexpr size_t CAP_EXPERT = 32 * MIB;

size_t experts_on_card(const placement_plan & plan) {
    size_t n = 0;
    for (const placement_entry & e : plan.entries) {
        n += e.expert_id >= 0 && e.on_device;
    }
    return n;
}

// `n_experts`, when not 0, adds a layer of that many routed experts of CAP_EXPERT each.
placement_plan plan_beside_cap(unified_cache & cache, size_t second_weight = 0, int n_experts = 0) {
    placement_kv_info kv{};
    kv.n_head_ctx_max                                           = CAP_HEADS;
    kv.n_head_swa_max                                           = CAP_HEADS;
    kv.n_swa                                                    = CAP_SWA;
    kv.n_ubatch                                                 = CAP_UBATCH;
    kv.n_ctx                                                    = CAP_CTX;
    std::vector<std::pair<std::string, size_t>> inventory       = {
        { "blk.0.ffn_up.weight", 64 * MIB }
    };
    if (second_weight != 0) {
        inventory.emplace_back("blk.1.ffn_up.weight", second_weight);
    }
    std::vector<placement_tensor_info> tensors;
    for (const auto & [name, size] : inventory) {
        tensors.emplace_back(name, size);
    }
    if (n_experts != 0) {
        placement_tensor_info experts("blk.2.ffn_up_exps.weight", static_cast<size_t>(n_experts) * CAP_EXPERT);
        experts.type  = GGML_TYPE_F32;
        experts.ne[0] = 1024;
        experts.ne[1] = CAP_EXPERT / sizeof(float) / 1024;
        experts.ne[2] = n_experts;
        experts.ne[3] = 1;
        tensors.push_back(experts);
    }
    return compute_placement_plan(tensors, cache.arena_total_size(), DEVICE, kv, nullptr, n_experts, SIZE_MAX);
}

struct cap_run {
    placement_plan           plan;
    bool                     ok      = false;
    int                      n_plans = 0;  // by the step
    size_t                   cap     = 0;  // after it
    zone_sizes               zones   = {};
    std::vector<std::string> lines;        // the step's own on the attention scratch
    std::vector<std::string> room_lines;   // and on the room kept for the draft
};

// The arena of the --zones-cap cases: a target's zones at DEVICE for the attention shape of plan_beside_cap().
unified_cache * cap_zones(sycl::queue & q) {
    set_unified_cache_budget(ZONES_BUDGET);
    unified_cache * cache = unified_cache_register_for_queue(DEVICE, q);
    CHECK(cache != nullptr && cache->arena_active(), "the mock cache has an arena");
    if (cache == nullptr || !cache->arena_active()) {
        return nullptr;
    }
    // a small oneDNN pair: the ONEDNN zone is held to a quarter of the budget, and a large one would fill it by itself
    unified_cache_set_planned_onednn_scratchpad_pair(DEVICE, 16 * MIB, 0);
    unified_cache_set_planned_onednn_graph_scratch_shape(DEVICE, CAP_HEADS, CAP_HEADS, CAP_SWA, CAP_UBATCH, CAP_CTX);
    CHECK(unified_cache_ensure_planned_arena_zones(DEVICE), "the target's zones build");
    return cache;
}

// The load's plan with `wanted` bytes of a draft of `n_layer` layers announced (0: none), then the step. `on_replan`,
// when set, is what a load's replan does beside the plan. `second_weight` is a second weight of the target,
// `base_kv_host` is added to the KV the first plan leaves on the host, and `n_experts` as in plan_beside_cap().
cap_run run_cap_step(unified_cache &                               cache,
                     size_t                                        wanted,
                     uint32_t                                      n_layer,
                     const std::function<void(placement_plan &)> & on_replan,
                     size_t                                        second_weight = 0,
                     size_t                                        base_kv_host  = 0,
                     int                                           n_experts     = 0) {
    unified_cache_clear_draft_announcement();
    if (wanted != 0) {
        unified_cache_announce_draft_model(DEVICE, wanted);
        unified_cache_announce_draft_layers(wanted, wanted, n_layer);  // layers' weights and nothing else
    }
    const planner_published_terms published = planner_published_terms::snapshot(DEVICE);
    cap_run                       r;
    r.plan = plan_beside_cap(cache, second_weight, n_experts);
    r.plan.kv_context_host_bytes += base_kv_host;
    g_draft_lines.clear();
    ggml_log_set(capture_draft_lines, nullptr);
    zone_arena_refusal refusal;
    r.ok = unified_cache_plan_draft_scratch_cap(
        DEVICE, r.plan, published, zone_arena_ensure_options{},
        [&] {
            ++r.n_plans;
            placement_plan next = plan_beside_cap(cache, second_weight, n_experts);
            if (on_replan) {
                on_replan(next);
            }
            return next;
        },
        &refusal);
    ggml_log_set(nullptr, nullptr);
    for (const std::string & line : g_draft_lines) {
        if (line.find("attention scratch") != std::string::npos) {
            r.lines.push_back(line);
        } else if (line.find("of the shared zone free for the draft model") != std::string::npos) {
            r.room_lines.push_back(line);
        }
    }
    r.cap   = unified_cache_onednn_graph_scratch_direct_cap_bytes(DEVICE);
    r.zones = sizes_of(cache);
    return r;
}

// One WARN about the attention scratch, holding `text`.
bool says(const cap_run & r, const char * text) {
    return r.lines.size() == 1 && r.lines[0].rfind("WARN ", 0) == 0 && r.lines[0].find(text) != std::string::npos;
}

// llama.cpp-ufix: the step that gives an announced draft smaller attention scratch. The Graph shape's floor is far above
// any cap, so the cap sizes the ONEDNN zone, and what a smaller one gives up the shared zone gets.
void test_zones_draft_scratch_cap(sycl::queue & q) {
    set_mock_environment();
    unsetenv("GGML_SYCL_ONEDNN_GRAPH_DIRECT_CAP_MB");
    unified_cache * cache = cap_zones(q);
    if (cache == nullptr) {
        return;
    }
    const size_t     base_cap = unified_cache_onednn_graph_scratch_direct_cap_bytes(DEVICE);
    const zone_sizes built    = sizes_of(*cache);
    CHECK(base_cap > 256 * MIB, "the mock's cap has a smaller one under it");

    std::function<void(placement_plan &)> on_replan;
    const auto                            run = [&](size_t wanted, uint32_t n_layer = 8) {
        return run_cap_step(*cache, wanted, n_layer, on_replan);
    };
    // What a later load's entry ensure does: no ceiling.
    const auto ensure_at = [&](size_t ceiling) {
        zone_arena_ensure_options options;
        options.graph_direct_cap_ceiling = ceiling;
        return unified_cache_ensure_planned_arena_zones(DEVICE, nullptr, options);
    };
    const auto unmoved = [&](const cap_run & r) {
        return r.cap == base_cap && r.zones.onednn == built.onednn && r.zones.runtime == built.runtime;
    };
    const size_t huge    = 4096 * MIB;
    const int    n_steps = base_cap > 512 * MIB ? 2 : 1;  // the smaller caps under the mock's own

    const cap_run none = run(0);
    CHECK(none.ok && none.n_plans == 0 && none.lines.empty() && unmoved(none), "no draft: nothing is done");

    // a draft of one layer: no cap adds a whole one
    const cap_run never = run(huge, 1);
    const size_t  room  = never.plan.draft_kept_for(DEVICE);  // what the default cap leaves
    CHECK(never.ok && unmoved(never) && room != 0, "a draft that no cap adds a layer of leaves the default cap");
    CHECK(never.n_plans == n_steps + 1, "each smaller cap was planned, and the default again");
    CHECK(says(never, "keeps another layer") && says(never, "about 1 of its 1 layers"),
          "one line says how many layers go to the CPU");
    CHECK(never.room_lines.empty(), "and the plans tried say nothing of the room");

    const cap_run exact = run(room);
    CHECK(exact.ok && exact.n_plans == 0 && exact.lines.empty() && unmoved(exact), "what fits changes nothing");
    CHECK(exact.plan.draft_kept_for(DEVICE) == room, "and is kept");

    const cap_run over = run(room + 1);
    CHECK(over.ok && over.cap < base_cap && over.zones.onednn < built.onednn, "one byte more takes a smaller cap");
    CHECK(over.plan.draft_kept_for(DEVICE) == room + 1, "at which it is kept");
    CHECK(says(over, "is capped at"), "one line names the cap");
    CHECK(over.room_lines.size() == 1 && over.room_lines[0].find("runs on the CPU") == std::string::npos,
          "and the plan taken says what it keeps");

    CHECK(ensure_at(256 * MIB), "the zones at the smallest cap");
    unified_cache_announce_draft_model(DEVICE, huge);
    const size_t room_256 = plan_beside_cap(*cache).draft_kept_for(DEVICE);
    CHECK(ensure_at(0) && unified_cache_onednn_graph_scratch_direct_cap_bytes(DEVICE) == base_cap &&
              sizes_of(*cache).onednn == built.onednn,
          "a load into a free arena starts without the ceiling");
    CHECK(room_256 > room, "the smaller cap gives the shared zone room");

    const cap_run last = run(room_256);
    CHECK(last.ok && last.cap == 256 * MIB && last.plan.draft_kept_for(DEVICE) == room_256, "just fits at 256");
    CHECK(ensure_at(0), "back to the default");

    // Short at every cap, with layers small enough that the smaller cap keeps more of them.
    const cap_run part = run(room_256 + 1, 64);
    CHECK(part.ok && part.cap == 256 * MIB && part.plan.draft_kept_for(DEVICE) == room_256,
          "one byte short at 256: it still keeps more layers there");
    CHECK(says(part, "is capped at 256 MB") && says(part, "still 0.1 MB short") &&
              says(part, "about 1 of its 64 layers have their weights on the CPU"),
          "and the line names the cap, what is short and the layers on the CPU");
    CHECK(part.room_lines.size() == 1 && part.room_lines[0].find("runs on the CPU") != std::string::npos,
          "with the line of the plan taken");
    CHECK(ensure_at(0), "back to the default again");

    // The same draft in one layer: no cap adds one.
    const cap_run whole = run(room_256 + 1, 1);
    CHECK(whole.ok && unmoved(whole) && whole.plan.draft_kept_for(DEVICE) == room, "the default cap and its plan");

    // A trial rebuild whose teardown refuses before it frees anything: the arena stays, and the load goes on.
    unified_cache_test_fail_next_arena_drain();
    const cap_run refused = run(room + 1);
    unified_cache_test_disarm_arena_teardown_failures();
    CHECK(refused.ok && unmoved(refused) && refused.n_plans == 1, "the load goes on at the default cap, planned again");
    CHECK(refused.plan.draft_kept_for(DEVICE) == room, "with the plan of that cap");
    CHECK(says(refused, "cannot be made smaller for it here") && says(refused, "the scratch stays at"),
          "one line says so");

    // The rebuild back to the default refuses, after a smaller cap that added nothing: the load goes on at that cap.
    on_replan = [armed = false](placement_plan &) mutable {
        if (!armed) {
            armed = true;
            unified_cache_test_fail_next_arena_drain();
        }
    };
    const cap_run stuck = run(room_256 + 1, 1);
    on_replan           = nullptr;
    unified_cache_test_disarm_arena_teardown_failures();
    CHECK(stuck.ok && stuck.cap == 256 * MIB && stuck.n_plans == 2 && stuck.plan.draft_kept_for(DEVICE) == room_256,
          "the cap and the plan stay as the last rebuild left them");
    CHECK(says(stuck, "is capped at 256 MB"), "and the line names the cap in force");
    CHECK(ensure_at(0), "back to the default after it");

    // A plan at a smaller cap that asks the RUNTIME zone to grow for a named micro-batch's ring is not taken.
    on_replan = [&](placement_plan & p) {
        if (unified_cache_onednn_graph_scratch_direct_cap_bytes(DEVICE) < base_cap) {
            p.explicit_ubatch.action = pp_moe_onednn_explicit_ubatch_action::GROW_ZONE;
        }
    };
    const cap_run grow = run(room + 1);
    on_replan          = nullptr;
    CHECK(grow.ok && unmoved(grow) && grow.plan.draft_kept_for(DEVICE) == room, "the default cap stays");
    CHECK(says(grow, "cannot be made smaller for it here"), "and the line says so");

    // A replan that throws leaves the draft room's lines printing.
    on_replan = [](placement_plan &) {
        throw std::runtime_error("a replan that fails");
    };
    bool threw = false;
    try {
        (void) run(room + 1);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    on_replan = nullptr;
    CHECK(threw, "control: the replan threw");
    g_draft_lines.clear();
    ggml_log_set(capture_draft_lines, nullptr);
    unified_cache_announce_draft_model(DEVICE, huge - MIB);
    (void) plan_beside_cap(*cache);
    ggml_log_set(nullptr, nullptr);
    CHECK(g_draft_lines.size() == 1, "the next plan's line is printed");
    CHECK(ensure_at(0), "back to the default at the end of it");

    // The target first. A second weight of the target that only the 256 MiB cap leaves room for: the cap is taken for
    // it, though it then takes room the draft had at the default cap.
    CHECK(ensure_at(512 * MIB), "the zones at 512 MiB");
    unified_cache_announce_draft_model(DEVICE, huge);
    const size_t room_512 = plan_beside_cap(*cache).draft_kept_for(DEVICE);
    CHECK(ensure_at(0), "back to the default for the target's cases");
    const size_t room_below = std::max(room, room_512);  // the most a cap above 256 MiB leaves
    CHECK(room_256 > room_below, "256 MiB leaves more than the caps above it");
    const size_t second = room_below + (room_256 - room_below) / 2;

    unified_cache_clear_draft_announcement();
    const placement_plan short_target = plan_beside_cap(*cache, second);
    CHECK(short_target.target_host_read_bytes() == second,
          "control: at the default cap the second weight is on the host");

    const cap_run taken = run_cap_step(*cache, huge, 1, on_replan, second);
    CHECK(taken.ok && taken.cap == 256 * MIB && taken.plan.target_host_read_bytes() == 0,
          "the cap that keeps the whole target on the card");
    CHECK(taken.plan.draft_kept_for(DEVICE) < room, "though the draft gets less than at the default cap");
    CHECK(says(taken, "is capped at 256 MB") && says(taken, "beside the draft model") &&
              says(taken, "more of the target stays on the card") &&
              says(taken, "asked for the draft model is missing"),
          "one line says it was taken for the target");
    CHECK(says(taken, "about 1 of its 1 layers") && says(taken, "drafting can then be slower than no draft model"),
          "and that with no layer on the card drafting can be slower");
    CHECK(ensure_at(0), "back to the default after the target's cap");

    // Both gain: the target's KV comes back to the card, and the draft keeps more of its layers.
    const cap_run both = run_cap_step(*cache, room_256 + 1, 64, on_replan, 0, 300 * MIB);
    CHECK(both.ok && both.cap == 256 * MIB, "a target with KV on the host takes a smaller cap");
    CHECK(says(both, "for the draft model") && says(both, "it also keeps about 300 MB more of the target on the card"),
          "and the line says what the target gets");
    CHECK(!says(both, "drafting can then be slower"), "with layers on the card nothing says drafting is slower");
    CHECK(ensure_at(0), "back to the default after both");

    // A smaller cap that keeps another layer of the draft and leaves more of the target on the host is not taken.
    on_replan = [&](placement_plan & p) {
        if (unified_cache_onednn_graph_scratch_direct_cap_bytes(DEVICE) < base_cap) {
            p.kv_context_host_bytes += MIB;
        }
    };
    const cap_run costs = run(room_256 + 1, 64);
    on_replan           = nullptr;
    CHECK(costs.ok && unmoved(costs) && costs.plan.draft_kept_for(DEVICE) == room, "the default cap stays");
    CHECK(says(costs, "keeps another layer of it on the card without leaving more of the target on the CPU"),
          "and the line says why");
    CHECK(!says(never, "without leaving more of the target"), "which it does not say where no cap adds a layer");

    // Routed experts on the host are the plan's own: a smaller cap that would only bring some of them back is not taken.
    const int n_experts = static_cast<int>(room_256 / CAP_EXPERT) + 16;  // more than any cap leaves room for
    CHECK(ensure_at(256 * MIB), "the zones at the smallest cap, for the experts");
    unified_cache_announce_draft_model(DEVICE, huge);
    const size_t experts_at_256 = experts_on_card(plan_beside_cap(*cache, 0, n_experts));
    CHECK(ensure_at(0), "back to the default for the experts");
    const placement_plan experts_at_base = plan_beside_cap(*cache, 0, n_experts);
    CHECK(experts_on_card(experts_at_base) != 0 && experts_at_256 > experts_on_card(experts_at_base) &&
              experts_at_256 < static_cast<size_t>(n_experts),
          "control: experts are on the host at both caps, and the smaller one brings some back");
    CHECK(experts_at_base.target_host_read_bytes() == 0, "which the target's figure does not count");
    const cap_run moe = run_cap_step(*cache, huge, 1, on_replan, 0, 0, n_experts);
    CHECK(moe.ok && moe.cap == base_cap && experts_on_card(moe.plan) == experts_on_card(experts_at_base),
          "the default cap stays, with its plan");
    CHECK(says(moe, "keeps another layer of it on the card") && !says(moe, "beside the draft model"),
          "and the line says that no smaller cap helps the draft");
    CHECK(ensure_at(0), "back to the default after the experts");

    // The lines on the draft's room are held back while a scope lives. Scopes nest, and forgetting the announcement
    // ends none.
    unified_cache_clear_draft_announcement();
    g_draft_lines.clear();
    ggml_log_set(capture_draft_lines, nullptr);
    {
        const draft_room_quiet_scope outer;
        {
            const draft_room_quiet_scope inner;
        }
        unified_cache_announce_draft_model(DEVICE, huge - 2 * MIB);
        (void) plan_beside_cap(*cache);
        unified_cache_clear_draft_announcement();
        unified_cache_announce_draft_model(DEVICE, huge - 3 * MIB);
        (void) plan_beside_cap(*cache);
    }
    CHECK(g_draft_lines.empty(), "held back while a scope lives");
    (void) plan_beside_cap(*cache);
    ggml_log_set(nullptr, nullptr);
    CHECK(g_draft_lines.size() == 1, "and printed after");
    CHECK(ensure_at(0), "back to the default after the scopes");

    // The cap holds as long as anything points into the arena.
    const cap_run held_small = run(room + 1);
    CHECK(held_small.cap < base_cap, "a smaller cap again");
    {
        alloc_owner live = hold_arena();
        CHECK(ensure_at(0) && unified_cache_onednn_graph_scratch_direct_cap_bytes(DEVICE) == held_small.cap,
              "a load beside a live model keeps its cap");
    }
    CHECK(ensure_at(0) && unified_cache_onednn_graph_scratch_direct_cap_bytes(DEVICE) == base_cap &&
              sizes_of(*cache).onednn == built.onednn,
          "and the next load into a free arena does not");

    // A live allocation in the arena: nothing is rebuilt under it.
    alloc_owner   live = hold_arena();
    const cap_run busy = run(room + 1);
    CHECK(busy.ok && unmoved(busy), "a held arena keeps its cap and its zones");
    unified_cache_clear_draft_announcement();
}

// llama.cpp-ufix: under a cap the environment names, the step tries none and says so. The variable is read once a
// process, so this is a case of its own, set before the first read.
void test_zones_draft_scratch_cap_named(sycl::queue & q) {
    set_mock_environment();
    const size_t    named = std::strtoull(std::getenv("GGML_SYCL_ONEDNN_GRAPH_DIRECT_CAP_MB"), nullptr, 10) * MIB;
    unified_cache * cache = cap_zones(q);
    if (cache == nullptr) {
        return;
    }
    const zone_sizes built = sizes_of(*cache);
    const cap_run    r     = run_cap_step(*cache, 4096 * MIB, 8, nullptr);
    CHECK(r.ok && r.n_plans == 0 && r.cap == named && r.zones.onednn == built.onednn, "nothing is tried");
    CHECK(says(r, "cannot be made smaller for it here"), "and the line does not say a smaller cap was tried");
    CHECK(says(r, "the scratch stays at") == (named != 0), "a scratch with no cap is not said to stay at one");
    unified_cache_clear_draft_announcement();
}

int run_zone_cases(void (*cases)(sycl::queue &)) {
    sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order{});
    if (q.get_device().get_info<sycl::info::device::max_mem_alloc_size>() / 100 * 95 < ZONES_BUDGET) {
        std::fprintf(stderr, "VOID: the device cannot hold the mock arena in one chunk\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    cases(q);
    if (g_failures != 0) {
        std::fprintf(stderr, "test-sycl-two-model-placement: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-sycl-two-model-placement zones: all ok\n");
    return 0;
}

int run_arena_cases() {
    set_mock_environment();
    mock_arena m;
    m.q = sycl::queue(sycl::cpu_selector_v, sycl::property::queue::in_order{});
    if (m.q.get_device().get_info<sycl::info::device::max_mem_alloc_size>() / 100 * 95 < MOCK_BUDGET) {
        std::fprintf(stderr, "VOID: the device cannot hold the mock arena in one chunk\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    m.cache = unified_cache_register_for_queue(DEVICE, m.q);
    if (m.cache == nullptr || !m.cache->arena_active() || m.cache->zone_capacity(vram_zone_id::WEIGHT) == 0) {
        std::fprintf(stderr, "VOID: the mock cache has no shared zone\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    m.zone = m.cache->zone_capacity(vram_zone_id::WEIGHT);
    CHECK(m.zone <= MOCK_BUDGET, "the budget covers the zone");

    test_draft_room(m);
    test_draft_room_picks_tables(m);
    test_draft_room_leaves_the_kv_slack(m);
    test_draft_room_gives_way_to_kv(m);
    test_draft_room_charges_the_kv_the_context_opens_with(m);
    test_draft_room_host_kv_forecast(m);
    test_draft_room_on_a_full_host(m);
    test_draft_room_host_budget(m);
    test_room_with_one_model(m);
    test_room_beside_a_live_model(m);
    test_room_after_the_load_ends(m);
    test_freed_models_weight_is_room(m);
    m.cache->set_live_model_mask(0);

    if (g_failures != 0) {
        std::fprintf(stderr, "test-sycl-two-model-placement --arena: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-sycl-two-model-placement --arena: all ok\n");
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--arena") == 0) {
        return run_arena_cases();
    }
    if (argc > 1 && std::strcmp(argv[1], "--zones-q4") == 0) {
        return run_zone_cases(test_zones_of_the_q4_pair);
    }
    if (argc > 1 && std::strcmp(argv[1], "--zones-row") == 0) {
        return run_zone_cases(test_zones_hold_the_drafts_wider_row);
    }
    if (argc > 1 && std::strcmp(argv[1], "--zones-cap") == 0) {
        return run_zone_cases(test_zones_draft_scratch_cap);
    }
    if (argc > 2 && std::strcmp(argv[1], "--zones-cap-named") == 0) {
        setenv("GGML_SYCL_ONEDNN_GRAPH_DIRECT_CAP_MB", argv[2], 1);
        return run_zone_cases(test_zones_draft_scratch_cap_named);
    }
    setenv("GGML_SYCL_STRICT_LEASES", "0", 1);
    test_small_draft_loaded_after_the_target();
    test_target_loaded_after_the_draft();
    test_host_tiered_beside_device();
    test_weightless_op_follows_agreeing_plans();
    test_one_model_is_unchanged();
    test_unload_takes_the_plan_with_it();
    test_unknown_owner_gets_no_plan();
    test_other_device_is_the_owners_answer();
    test_experts_are_the_owners_answer();
    test_host_weight_in_a_cpu_buffer();
    test_weight_with_no_model_id_is_not_resolved();
    test_layer_map_follows_its_model();
    test_get_rows_follows_its_table();
    if (g_failures != 0) {
        std::fprintf(stderr, "test-sycl-two-model-placement: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-sycl-two-model-placement: all ok\n");
    return 0;
}
