// SYCL unified-cache layout choice test.
// Verifies that resolve() returns the correct layout for cached weights.

#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>
#ifndef GGML_SYCL_WARP_SIZE
#    define GGML_SYCL_WARP_SIZE 32
#endif
#include "ggml-sycl/common.hpp"
#include "ggml-sycl/ggml-sycl-test.hpp"
#include "ggml-sycl/moe-mmvq-tables.hpp"
#include "ggml-sycl/moe-stream-plan.hpp"
#include "ggml-sycl/soa-reorder-types.hpp"
#include "ggml-sycl/unified-cache.hpp"
#include "ggml-sycl/vram-headroom.hpp"

static XMXCapabilities test_mxfp4_caps() {
    XMXCapabilities caps{};
    caps.supported                = true;
    caps.supports_int8            = true;
    caps.M                        = GGML_SYCL_MXFP4_MOE_XMX_M;
    caps.N                        = GGML_SYCL_MXFP4_MOE_XMX_N;
    caps.K                        = GGML_SYCL_MXFP4_MOE_XMX_K;
    caps.slm_size                 = 64 * 1024;
    caps.max_work_group_size      = 256;
    caps.preferred_sub_group_size = GGML_SYCL_MXFP4_MOE_XMX_SG;
    caps.sub_group_sizes[0]       = GGML_SYCL_MXFP4_MOE_XMX_SG;
    caps.sub_group_size_count     = 1;
    caps.optimal_tiles_n          = 4;
    return caps;
}

static ggml_sycl_device_info make_mock_sycl_info(int requested_device_count = 2) {
    ggml_sycl_device_info info{};
    int                   device_count = requested_device_count;
    if (device_count < 1) {
        device_count = 1;
    }
    if (device_count > GGML_SYCL_MAX_DEVICES) {
        device_count = GGML_SYCL_MAX_DEVICES;
    }

    info.device_count        = device_count;
    info.total_gpu_count     = device_count;
    info.host_max_alloc_size = 128ull * 1024ull * 1024ull * 1024ull;

    for (int d = 0; d < device_count; ++d) {
        const size_t total_vram = d == 0 ? 12ull * 1024ull * 1024ull * 1024ull : 16ull * 1024ull * 1024ull * 1024ull;

        sycl_device_info & dev           = info.devices[d];
        dev.cc                           = 1200;
        dev.nsm                          = d == 0 ? 160 : 96;
        dev.smpbo                        = 64ull * 1024ull;
        dev.vmm                          = true;
        dev.total_vram                   = total_vram;
        dev.free_vram_at_init            = total_vram;
        dev.max_alloc_size               = total_vram - 512ull * 1024ull * 1024ull;
        dev.safe_max_alloc_size          = dev.max_alloc_size;
        dev.supports_soa_reorder         = true;
        dev.xmx_caps                     = test_mxfp4_caps();
        dev.xmx_caps.compute_units       = dev.nsm;
        dev.xmx_caps.global_mem_size     = total_vram;
        dev.xmx_caps.max_mem_alloc_size  = dev.max_alloc_size;
        dev.xmx_caps.supports_usm_device = true;
        std::snprintf(dev.device_name, sizeof(dev.device_name), "mock-bmg-xmx-%d", d);

        info.max_work_group_sizes[d] = 256;
        info.default_tensor_split[d] = static_cast<float>(d + 1) / static_cast<float>(device_count);
        info.gpu_dpct_ids[d]         = d;
    }

    for (int src = 0; src < device_count; ++src) {
        for (int dst = 0; dst < device_count; ++dst) {
            sycl_peer_link_info & link   = info.peer_links[src][dst];
            link.valid                   = true;
            link.src_device              = src;
            link.dst_device              = dst;
            link.same_device             = src == dst;
            link.same_backend            = true;
            link.same_platform           = true;
            link.same_sycl_context       = src == dst;
            link.level_zero              = true;
            link.l0_peer_query_supported = true;
            link.l0_can_access_peer      = src == dst;
            std::snprintf(link.preferred_transfer, sizeof(link.preferred_transfer), "%s",
                          src == dst ? "same-device" : "host-bounce");
            std::snprintf(link.unsupported_reason, sizeof(link.unsupported_reason), "%s",
                          src == dst ? "" : "mock-no-p2p");
        }
    }

    return info;
}

static size_t planned_weight_charge_for_device(const ggml_sycl::placement_plan & plan, int device_id) {
    size_t total = 0;
    for (const ggml_sycl::placement_entry & entry : plan.entries) {
        if (!entry.on_device || entry.target_device != device_id) {
            continue;
        }
        total += entry.vram_charge_size != 0 ? entry.vram_charge_size :
                                               ggml_sycl::placement_vram_charge_bytes(entry.dst_size);
        for (const ggml_sycl::placement_alternate_layout & alt : entry.alternate_layouts) {
            const int alt_target = alt.target_device >= 0 ? alt.target_device : entry.target_device;
            if (alt_target != device_id) {
                continue;
            }
            total +=
                alt.vram_charge_size != 0 ? alt.vram_charge_size : ggml_sycl::placement_vram_charge_bytes(alt.dst_size);
        }
    }
    return total;
}

static bool run_mxfp4_moe_policy_test() {
    XMXCapabilities caps = test_mxfp4_caps();

    auto decision = ggml_sycl_select_mxfp4_moe_layout(caps,
                                                      /*in_dim=*/2880,
                                                      /*out_dim=*/2880,
                                                      /*n_experts=*/128,
                                                      /*device_resident=*/true,
                                                      /*tiled_kernel_validated=*/false);
    if (decision.layout != GGML_LAYOUT_SOA || !decision.tiled_eligible || decision.tiled_selected ||
        std::strcmp(decision.reason, "xmx-tiled-not-validated-shared-soa") != 0) {
        printf(
            "FAIL: expected eligible-but-not-selected tiled MXFP4 decision, got layout=%d eligible=%d selected=%d "
            "reason=%s\n",
            (int) decision.layout, decision.tiled_eligible ? 1 : 0, decision.tiled_selected ? 1 : 0, decision.reason);
        return false;
    }

    decision = ggml_sycl_select_mxfp4_moe_layout(caps,
                                                 /*in_dim=*/2880,
                                                 /*out_dim=*/2880,
                                                 /*n_experts=*/128,
                                                 /*device_resident=*/true,
                                                 /*tiled_kernel_validated=*/true);
    if (decision.layout != GGML_LAYOUT_XMX_TILED || !decision.tiled_selected ||
        decision.tile_n_total != (int64_t) (caps.N * caps.optimal_tiles_n)) {
        printf("FAIL: expected validated tiled MXFP4 decision, got layout=%d selected=%d tile_n=%lld\n",
               (int) decision.layout, decision.tiled_selected ? 1 : 0, (long long) decision.tile_n_total);
        return false;
    }

    XMXCapabilities unsupported = caps;
    unsupported.supports_int8   = false;
    decision                    = ggml_sycl_select_mxfp4_moe_layout(unsupported,
                                                                    /*in_dim=*/4096,
                                                                    /*out_dim=*/2880,
                                                                    /*n_experts=*/128,
                                                                    /*device_resident=*/true,
                                                                    /*tiled_kernel_validated=*/true);
    if (decision.layout != GGML_LAYOUT_COALESCED || decision.tiled_eligible) {
        printf("FAIL: expected non-XMX coalesced fallback, got layout=%d eligible=%d reason=%s\n",
               (int) decision.layout, decision.tiled_eligible ? 1 : 0, decision.reason);
        return false;
    }

    XMXCapabilities different_tile = caps;
    different_tile.K               = 64;
    decision                       = ggml_sycl_select_mxfp4_moe_layout(different_tile,
                                                                       /*in_dim=*/4096,
                                                                       /*out_dim=*/2880,
                                                                       /*n_experts=*/128,
                                                                       /*device_resident=*/true,
                                                                       /*tiled_kernel_validated=*/true);
    if (decision.layout != GGML_LAYOUT_COALESCED || decision.tiled_eligible ||
        std::strcmp(decision.reason, "kernel-tile-shape") != 0) {
        printf("FAIL: expected tile-shape fallback, got layout=%d eligible=%d reason=%s\n", (int) decision.layout,
               decision.tiled_eligible ? 1 : 0, decision.reason);
        return false;
    }

    decision = ggml_sycl_select_mxfp4_moe_layout(caps,
                                                 /*in_dim=*/2880,
                                                 /*out_dim=*/2880,
                                                 /*n_experts=*/128,
                                                 /*device_resident=*/false,
                                                 /*tiled_kernel_validated=*/true);
    if (decision.layout != GGML_LAYOUT_AOS || decision.tiled_eligible ||
        std::strcmp(decision.reason, "host-resident-aos") != 0) {
        printf("FAIL: expected host-resident AOS fallback, got layout=%d eligible=%d reason=%s\n",
               (int) decision.layout, decision.tiled_eligible ? 1 : 0, decision.reason);
        return false;
    }

    printf("PASS: MXFP4 MoE tiled policy is capability/shape/residency driven\n");
    return true;
}

static bool run_mxfp4_grouped_dpas_policy_test() {
    XMXCapabilities caps = test_mxfp4_caps();

    auto decision = ggml_sycl_select_mxfp4_grouped_dpas(caps,
                                                        /*in_dim=*/2880,
                                                        /*out_dim=*/2880,
                                                        /*grouped_rows=*/caps.N - 1, GGML_LAYOUT_MXFP4_DPAS,
                                                        /*local_device_resident=*/true);
    if (decision.shape_eligible || decision.layout_ready || std::strcmp(decision.reason, "rows") != 0) {
        printf("FAIL: expected grouped DPAS row-count rejection, got eligible=%d ready=%d reason=%s\n",
               decision.shape_eligible ? 1 : 0, decision.layout_ready ? 1 : 0, decision.reason);
        return false;
    }

    decision = ggml_sycl_select_mxfp4_grouped_dpas(caps,
                                                   /*in_dim=*/2880,
                                                   /*out_dim=*/2880,
                                                   /*grouped_rows=*/caps.N, GGML_LAYOUT_SOA,
                                                   /*local_device_resident=*/true);
    if (!decision.shape_eligible || decision.layout_ready ||
        std::strcmp(decision.reason, "layout-not-materialized") != 0 || decision.n_tile_repeat != 1) {
        printf("FAIL: expected grouped DPAS shape-only eligibility, got eligible=%d ready=%d repeat=%zu reason=%s\n",
               decision.shape_eligible ? 1 : 0, decision.layout_ready ? 1 : 0, decision.n_tile_repeat, decision.reason);
        return false;
    }

    decision = ggml_sycl_select_mxfp4_grouped_dpas(caps,
                                                   /*in_dim=*/2880,
                                                   /*out_dim=*/2880,
                                                   /*grouped_rows=*/4 * caps.N, GGML_LAYOUT_MXFP4_DPAS,
                                                   /*local_device_resident=*/true);
    if (!decision.shape_eligible || !decision.layout_ready || decision.n_tile_repeat != 2 ||
        std::strcmp(decision.reason, "layout-ready") != 0) {
        printf("FAIL: expected grouped DPAS ready decision, got eligible=%d ready=%d repeat=%zu reason=%s\n",
               decision.shape_eligible ? 1 : 0, decision.layout_ready ? 1 : 0, decision.n_tile_repeat, decision.reason);
        return false;
    }

    decision = ggml_sycl_select_mxfp4_grouped_dpas(caps,
                                                   /*in_dim=*/2880,
                                                   /*out_dim=*/2880,
                                                   /*grouped_rows=*/4 * caps.N, GGML_LAYOUT_MXFP4_DPAS,
                                                   /*local_device_resident=*/false);
    if (decision.shape_eligible || std::strcmp(decision.reason, "residency") != 0) {
        printf("FAIL: expected grouped DPAS residency rejection, got eligible=%d reason=%s\n",
               decision.shape_eligible ? 1 : 0, decision.reason);
        return false;
    }

    XMXCapabilities unsupported = caps;
    unsupported.supports_int8   = false;
    decision                    = ggml_sycl_select_mxfp4_grouped_dpas(unsupported,
                                                                      /*in_dim=*/2880,
                                                                      /*out_dim=*/2880,
                                                                      /*grouped_rows=*/4 * caps.N, GGML_LAYOUT_MXFP4_DPAS,
                                                                      /*local_device_resident=*/true);
    if (decision.shape_eligible || std::strcmp(decision.reason, "capability") != 0) {
        printf("FAIL: expected grouped DPAS capability rejection, got eligible=%d reason=%s\n",
               decision.shape_eligible ? 1 : 0, decision.reason);
        return false;
    }

    const int32_t dense_counts[] = { 16, 16, 16, 16 };
    auto          occupancy      = ggml_sycl_select_mxfp4_grouped_dpas_occupancy(caps, dense_counts,
                                                                                 sizeof(dense_counts) / sizeof(dense_counts[0]));
    if (!occupancy.dispatch_ready || occupancy.total_rows != 64 || occupancy.padded_rows != 64 ||
        std::strcmp(occupancy.reason, "ok") != 0) {
        printf("FAIL: expected dense grouped occupancy ready, got ready=%d rows=%zu padded=%zu reason=%s\n",
               occupancy.dispatch_ready ? 1 : 0, occupancy.total_rows, occupancy.padded_rows, occupancy.reason);
        return false;
    }

    const int32_t sparse_counts[] = { 16, 1, 1, 1 };
    occupancy                     = ggml_sycl_select_mxfp4_grouped_dpas_occupancy(caps, sparse_counts,
                                                                                  sizeof(sparse_counts) / sizeof(sparse_counts[0]));
    if (occupancy.dispatch_ready || std::strcmp(occupancy.reason, "occupancy") != 0) {
        printf("FAIL: expected sparse grouped occupancy rejection, got ready=%d rows=%zu padded=%zu reason=%s\n",
               occupancy.dispatch_ready ? 1 : 0, occupancy.total_rows, occupancy.padded_rows, occupancy.reason);
        return false;
    }

    const int32_t underfilled_counts[] = { 15, 15, 15, 15 };
    occupancy                          = ggml_sycl_select_mxfp4_grouped_dpas_occupancy(
        caps, underfilled_counts, sizeof(underfilled_counts) / sizeof(underfilled_counts[0]));
    if (occupancy.dispatch_ready || std::strcmp(occupancy.reason, "rows-per-expert") != 0) {
        printf("FAIL: expected underfilled grouped occupancy rejection, got ready=%d max=%zu reason=%s\n",
               occupancy.dispatch_ready ? 1 : 0, occupancy.max_rows, occupancy.reason);
        return false;
    }

    // llama.cpp-e3xj (2026-08-17) raised the row-list tile default from 16 to
    // 256 (limit = caps.N * tiles), so a fixture hardcoded against the old
    // limit (4*512=2048 rows, limit 256) is now legitimately ACCEPTED instead
    // of rejected -- this case silently regressed to exercising the wrong
    // branch and nobody ran the binary to notice (llama.cpp-o3h1). Derive the
    // fixture from the LIVE limit instead: four experts each carrying
    // lim/4 + caps.N rows puts the total a full row tile past the limit
    // regardless of the tile-count default or an env override, while each
    // individual count still exceeds caps.N so the rejection is attributable
    // to "kernel-row-limit" and not an earlier check (rows-per-expert/occupancy).
    const size_t  pp_row_limit  = ggml_sycl_mxfp4_grouped_dpas_row_list_limit(caps);
    const int32_t pp_per_expert = static_cast<int32_t>(pp_row_limit / 4 + caps.N);
    const int32_t pp_counts[]   = { pp_per_expert, pp_per_expert, pp_per_expert, pp_per_expert };
    occupancy = ggml_sycl_select_mxfp4_grouped_dpas_occupancy(caps, pp_counts, sizeof(pp_counts) / sizeof(pp_counts[0]),
                                                              pp_row_limit);
    if (occupancy.dispatch_ready || std::strcmp(occupancy.reason, "kernel-row-limit") != 0) {
        printf("FAIL: expected PP row-list kernel rejection, got ready=%d rows=%zu limit=%zu reason=%s\n",
               occupancy.dispatch_ready ? 1 : 0, occupancy.total_rows, occupancy.max_total_rows, occupancy.reason);
        return false;
    }

    printf("PASS: grouped DPAS policy is capability/shape/layout/residency driven\n");
    return true;
}

static bool run_moe_device_policy_mock_test() {
    XMXCapabilities full_caps     = test_mxfp4_caps();
    full_caps.compute_units       = 160;
    full_caps.global_mem_size     = 12ull * 1024ull * 1024ull * 1024ull;
    full_caps.max_mem_alloc_size  = 11ull * 1024ull * 1024ull * 1024ull;
    full_caps.supports_usm_device = true;
    full_caps.supports_usm_shared = true;
    full_caps.supports_usm_host   = true;
    full_caps.supports_fp16       = true;
    full_caps.supports_fp16_type  = true;

    auto full_policy = ggml_sycl_make_moe_device_policy(full_caps,
                                                        /*device_id=*/0,
                                                        /*total_vram=*/12ull * 1024ull * 1024ull * 1024ull,
                                                        /*free_vram_at_init=*/11ull * 1024ull * 1024ull * 1024ull,
                                                        /*max_alloc_size=*/11ull * 1024ull * 1024ull * 1024ull,
                                                        /*safe_max_alloc_size=*/10ull * 1024ull * 1024ull * 1024ull,
                                                        /*vram_budget=*/10ull * 1024ull * 1024ull * 1024ull,
                                                        /*weight_budget=*/9ull * 1024ull * 1024ull * 1024ull,
                                                        /*arena_total=*/10ull * 1024ull * 1024ull * 1024ull,
                                                        /*arena_scratch=*/256ull * 1024ull * 1024ull,
                                                        /*arena_runtime=*/512ull * 1024ull * 1024ull,
                                                        /*arena_onednn=*/256ull * 1024ull * 1024ull,
                                                        /*in_dim=*/2880,
                                                        /*out_dim=*/2880,
                                                        /*n_experts=*/128,
                                                        /*device_resident=*/true,
                                                        /*tiled_kernel_validated=*/false);
    if (!full_policy.xmx_int8_candidate || !full_policy.onednn_candidate || !full_policy.cpu_island_candidate ||
        full_policy.mxfp4_device_layout.layout != GGML_LAYOUT_SOA ||
        std::strcmp(full_policy.device_executor, "xmx-mmvq") != 0) {
        printf(
            "FAIL: full mocked policy should select XMX-backed SOA executor, got xmx=%d onednn=%d cpu=%d "
            "layout=%d executor=%s reason=%s\n",
            full_policy.xmx_int8_candidate ? 1 : 0, full_policy.onednn_candidate ? 1 : 0,
            full_policy.cpu_island_candidate ? 1 : 0, (int) full_policy.mxfp4_device_layout.layout,
            full_policy.device_executor, full_policy.executor_reason);
        return false;
    }

    XMXCapabilities limited_caps          = full_caps;
    limited_caps.supported                = false;
    limited_caps.supports_int8            = false;
    limited_caps.supports_fp16            = false;
    limited_caps.supports_fp16_type       = false;
    limited_caps.supports_usm_shared      = false;
    limited_caps.supports_usm_host        = false;
    limited_caps.compute_units            = 32;
    limited_caps.slm_size                 = 16 * 1024;
    limited_caps.sub_group_size_count     = 0;
    limited_caps.max_sub_group_size       = 8;
    limited_caps.preferred_sub_group_size = 8;

    auto limited_policy = ggml_sycl_make_moe_device_policy(limited_caps,
                                                           /*device_id=*/1,
                                                           /*total_vram=*/6ull * 1024ull * 1024ull * 1024ull,
                                                           /*free_vram_at_init=*/5ull * 1024ull * 1024ull * 1024ull,
                                                           /*max_alloc_size=*/2ull * 1024ull * 1024ull * 1024ull,
                                                           /*safe_max_alloc_size=*/1ull * 1024ull * 1024ull * 1024ull,
                                                           /*vram_budget=*/4ull * 1024ull * 1024ull * 1024ull,
                                                           /*weight_budget=*/3ull * 1024ull * 1024ull * 1024ull,
                                                           /*arena_total=*/4ull * 1024ull * 1024ull * 1024ull,
                                                           /*arena_scratch=*/128ull * 1024ull * 1024ull,
                                                           /*arena_runtime=*/128ull * 1024ull * 1024ull,
                                                           /*arena_onednn=*/0,
                                                           /*in_dim=*/4096,
                                                           /*out_dim=*/2880,
                                                           /*n_experts=*/128,
                                                           /*device_resident=*/true,
                                                           /*tiled_kernel_validated=*/true);
    if (limited_policy.xmx_int8_candidate || limited_policy.onednn_candidate || limited_policy.cpu_island_candidate ||
        limited_policy.mxfp4_device_layout.layout != GGML_LAYOUT_COALESCED ||
        std::strcmp(limited_policy.mxfp4_device_layout.reason, "no-xmx-coalesced") != 0) {
        printf(
            "FAIL: limited mocked policy should fall back by queried capabilities, got xmx=%d onednn=%d cpu=%d "
            "layout=%d reason=%s\n",
            limited_policy.xmx_int8_candidate ? 1 : 0, limited_policy.onednn_candidate ? 1 : 0,
            limited_policy.cpu_island_candidate ? 1 : 0, (int) limited_policy.mxfp4_device_layout.layout,
            limited_policy.mxfp4_device_layout.reason);
        return false;
    }

    printf("PASS: MoE device policy derives executor/layout from mocked hardware facts\n");
    return true;
}

static bool run_moe_triplet_planner_test() {
    constexpr int                                     n_experts = 4;
    const std::vector<std::pair<std::string, size_t>> inventory = {
        { "blk.0.ffn_gate_exps.weight", 1024 },
        { "blk.0.ffn_up_exps.weight",   2048 },
        { "blk.0.ffn_down_exps.weight", 3072 },
        { "blk.0.ffn_gate_exps.bias",   256  },
        { "blk.0.ffn_up_exps.bias",     256  },
        { "blk.0.ffn_down_exps.bias",   256  },
    };

    ggml_sycl::placement_kv_info kv_info{};
    const size_t                 bias_bytes               = 3 * 256;
    const size_t                 triplet_bytes_per_expert = 256 + 512 + 768;
    const size_t                 budget                   = bias_bytes + 2 * triplet_bytes_per_expert + 1;
    auto       plan    = ggml_sycl::compute_placement_plan(inventory, budget, 0, kv_info, nullptr, n_experts,
                                                           ggml_sycl::host_ledger_budget());
    const auto summary = plan.summarize_expert_placements(1, n_experts);

    if (summary.expected != 12 || summary.planned != summary.expected || summary.duplicates != 0 ||
        summary.unclassified != 0 || summary.missing != 0) {
        printf("FAIL: expected 12 unique expert weight placements, got planned=%zu expected=%zu dup=%zu miss=%zu\n",
               summary.planned, summary.expected, summary.duplicates, summary.missing);
        return false;
    }
    if (!plan.has_dense_entry("blk.0.ffn_gate_exps.bias") || !plan.has_dense_entry("blk.0.ffn_up_exps.bias") ||
        !plan.has_dense_entry("blk.0.ffn_down_exps.bias")) {
        printf("FAIL: expert bias tensors should remain dense planner entries, not per-expert placements\n");
        return false;
    }

    size_t device_triplets = 0;
    size_t host_triplets   = 0;
    for (int e = 0; e < n_experts; ++e) {
        const auto gate = plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::GATE);
        const auto up   = plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::UP);
        const auto down = plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::DOWN);
        if (!gate.found() || !up.found() || !down.found()) {
            printf("FAIL: missing triplet placement for expert %d\n", e);
            return false;
        }
        if (gate.on_device != up.on_device || gate.on_device != down.on_device ||
            gate.target_device != up.target_device || gate.target_device != down.target_device) {
            printf("FAIL: mixed residency in expert %d triplet: gate=%d/%d up=%d/%d down=%d/%d\n", e,
                   gate.on_device ? 1 : 0, gate.target_device, up.on_device ? 1 : 0, up.target_device,
                   down.on_device ? 1 : 0, down.target_device);
            return false;
        }
        if (gate.on_device) {
            device_triplets++;
        } else {
            host_triplets++;
        }
    }
    if (device_triplets != 2 || host_triplets != 2) {
        printf("FAIL: expected 2 device and 2 host triplets, got device=%zu host=%zu\n", device_triplets,
               host_triplets);
        return false;
    }

    const std::vector<std::pair<std::string, size_t>> balanced_inventory = {
        { "blk.0.ffn_gate_exps.weight", 1024 },
        { "blk.0.ffn_up_exps.weight",   2048 },
        { "blk.0.ffn_down_exps.weight", 3072 },
        { "blk.1.ffn_gate_exps.weight", 1024 },
        { "blk.1.ffn_up_exps.weight",   2048 },
        { "blk.1.ffn_down_exps.weight", 3072 },
    };
    ggml_sycl::set_expert_popularity_rank(/*layer_id=*/1, /*expert_id=*/0, /*rank=*/0);
    ggml_sycl::set_expert_popularity_rank(/*layer_id=*/1, /*expert_id=*/1, /*rank=*/1);
    ggml_sycl::set_expert_popularity_rank(/*layer_id=*/0, /*expert_id=*/0, /*rank=*/2);
    ggml_sycl::set_expert_popularity_rank(/*layer_id=*/0, /*expert_id=*/1, /*rank=*/3);

    auto balanced_plan = ggml_sycl::compute_placement_plan(balanced_inventory, 4 * triplet_bytes_per_expert, 0, kv_info,
                                                           nullptr, n_experts, ggml_sycl::host_ledger_budget());
    auto triplet_on_device = [&](int layer_id, int expert_id) {
        const auto gate =
            balanced_plan.lookup_expert_placement(layer_id, expert_id, ggml_sycl::expert_tensor_role::GATE);
        const auto up = balanced_plan.lookup_expert_placement(layer_id, expert_id, ggml_sycl::expert_tensor_role::UP);
        const auto down =
            balanced_plan.lookup_expert_placement(layer_id, expert_id, ggml_sycl::expert_tensor_role::DOWN);
        return gate.found() && up.found() && down.found() && gate.on_device && up.on_device && down.on_device;
    };
    if (!triplet_on_device(1, 0) || !triplet_on_device(1, 1) || !triplet_on_device(0, 0) || !triplet_on_device(0, 1)) {
        printf("FAIL: expected popularity-aware MoE packing to keep ranked routed experts resident\n");
        return false;
    }
    if (triplet_on_device(0, 2) || triplet_on_device(1, 2) || triplet_on_device(0, 3) || triplet_on_device(1, 3)) {
        printf("FAIL: popularity-aware MoE packing should spill unranked colder experts first\n");
        return false;
    }

    const std::vector<std::pair<std::string, size_t>> unaligned_inventory = {
        { "blk.2.ffn_gate_exps.weight", 257 * 2 },
        { "blk.2.ffn_up_exps.weight",   257 * 2 },
        { "blk.2.ffn_down_exps.weight", 257 * 2 },
    };
    auto   unaligned_plan = ggml_sycl::compute_placement_plan(unaligned_inventory, 257 * 3 * 2, 0, kv_info, nullptr, 2,
                                                              ggml_sycl::host_ledger_budget());
    size_t unaligned_device_triplets = 0;
    for (int e = 0; e < 2; ++e) {
        const auto gate = unaligned_plan.lookup_expert_placement(2, e, ggml_sycl::expert_tensor_role::GATE);
        const auto up   = unaligned_plan.lookup_expert_placement(2, e, ggml_sycl::expert_tensor_role::UP);
        const auto down = unaligned_plan.lookup_expert_placement(2, e, ggml_sycl::expert_tensor_role::DOWN);
        if (gate.found() && up.found() && down.found() && gate.on_device && up.on_device && down.on_device) {
            unaligned_device_triplets++;
        }
    }
    if (unaligned_device_triplets != 1) {
        printf("FAIL: planner should charge allocator-rounded VRAM bytes, got %zu resident triplets\n",
               unaligned_device_triplets);
        return false;
    }

    printf("PASS: MoE planner packs gate/up/down as triplets and excludes expert biases\n");
    return true;
}

// llama.cpp-8ecj: the single-device planner places in the order dense weights, then KV, then routed experts. The
// synthetic model has two layers, each with one dense attention weight and four routed experts, and a KV of two FULL
// layers planned at n_ctx 512 for a model that opens at n_ctx 4096.
namespace kv_order_case {
constexpr int    n_experts      = 4;
constexpr size_t dense_bytes    = 64 * 1024;
constexpr size_t expert_bytes   = 256 * 1024;                       // one role of one expert
constexpr size_t triplet_bytes  = 3 * expert_bytes;
constexpr size_t kv_width       = 128;                              // K and V elements per cell
constexpr size_t kv_at_512      = 512 * (kv_width + kv_width) * 2;  // f16
constexpr size_t kv_at_4096     = 4096 * (kv_width + kv_width) * 2;
constexpr size_t kv_extra_layer = kv_at_4096 - kv_at_512;

static std::vector<std::pair<std::string, size_t>> inventory() {
    std::vector<std::pair<std::string, size_t>> inv;
    for (int l = 0; l < 2; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        inv.push_back({ blk + "attn_q.weight", dense_bytes });
        inv.push_back({ blk + "ffn_gate_exps.weight", n_experts * expert_bytes });
        inv.push_back({ blk + "ffn_up_exps.weight", n_experts * expert_bytes });
        inv.push_back({ blk + "ffn_down_exps.weight", n_experts * expert_bytes });
    }
    return inv;
}

static ggml_sycl::placement_kv_info kv_info(uint32_t n_ctx_context) {
    ggml_sycl::placement_kv_info kv{};
    kv.n_layer       = 2;
    kv.n_embd_k_gqa  = kv_width;
    kv.n_embd_v_gqa  = kv_width;
    kv.n_ctx         = 512;
    kv.n_ubatch      = 512;
    kv.n_ctx_context = n_ctx_context;
    kv.layer_kind    = { GGML_SYCL_KV_LAYER_FULL, GGML_SYCL_KV_LAYER_FULL };
    kv.layer_k_width = { kv_width, kv_width };
    kv.layer_v_width = { kv_width, kv_width };
    return kv;
}

static size_t device_triplets(const ggml_sycl::placement_plan & plan) {
    size_t n = 0;
    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < n_experts; ++e) {
            const auto gate = plan.lookup_expert_placement(l, e, ggml_sycl::expert_tensor_role::GATE);
            const auto up   = plan.lookup_expert_placement(l, e, ggml_sycl::expert_tensor_role::UP);
            const auto down = plan.lookup_expert_placement(l, e, ggml_sycl::expert_tensor_role::DOWN);
            n += gate.found() && up.found() && down.found() && gate.on_device && up.on_device && down.on_device;
        }
    }
    return n;
}
}  // namespace kv_order_case

// Dense weights, their KV, the room of the context the model opens with, then two triplets fill the budget exactly:
// the experts take what is left after the context's KV room, not the room itself.
static bool run_kv_context_room_before_experts_test() {
    using namespace kv_order_case;
    if (kv_info(4096).kv_context_extra_bytes_for_layer(0) != kv_extra_layer) {
        printf("FAIL: the context's extra KV for a FULL layer is %zu bytes, want %zu\n",
               kv_info(4096).kv_context_extra_bytes_for_layer(0), kv_extra_layer);
        return false;
    }
    const size_t budget = 2 * dense_bytes + 2 * kv_at_512 + 2 * kv_extra_layer + 2 * triplet_bytes;
    const auto   plan   = ggml_sycl::compute_placement_plan(inventory(), budget, 0, kv_info(4096), nullptr, n_experts,
                                                            ggml_sycl::host_ledger_budget());

    const size_t placed = plan.weight_vram_bytes + plan.kv_vram_bytes;
    const size_t left   = budget > placed ? budget - placed : 0;
    if (plan.get_layer_device(0) != 0 || plan.get_layer_device(1) != 0 || plan.get_kv_device(0) != 0 ||
        plan.get_kv_device(1) != 0) {
        printf("FAIL: dense weights and their KV must be on the device first, got layer %d/%d kv %d/%d\n",
               plan.get_layer_device(0), plan.get_layer_device(1), plan.get_kv_device(0), plan.get_kv_device(1));
        return false;
    }
    if (plan.kv_context_reserve_bytes != 2 * kv_extra_layer || left < 2 * kv_extra_layer) {
        printf(
            "FAIL: the planner must hold %zu bytes for the n_ctx 4096 KV before the experts, held %zu and left "
            "%zu\n",
            2 * kv_extra_layer, plan.kv_context_reserve_bytes, left);
        return false;
    }
    if (device_triplets(plan) != 2) {
        printf("FAIL: the experts must fill only what the context's KV room leaves: %zu device triplets, want 2\n",
               device_triplets(plan));
        return false;
    }
    if (plan.kv_context_room_displaced_bytes != 4 * triplet_bytes) {
        printf("FAIL: the room displaced 4 triplets (6 fit without it, 2 with it): logged %zu bytes, want %zu\n",
               plan.kv_context_room_displaced_bytes, 4 * triplet_bytes);
        return false;
    }
    if (plan.vram_bytes != placed + plan.kv_context_reserve_bytes) {
        printf("FAIL: the held room must count in the plan's device bytes: vram=%zu weights+kv=%zu room=%zu\n",
               plan.vram_bytes, placed, plan.kv_context_reserve_bytes);
        return false;
    }

    // No context known: no room, and the same budget puts every expert that fits on the device.
    const auto unknown = ggml_sycl::compute_placement_plan(inventory(), budget, 0, kv_info(0), nullptr, n_experts,
                                                           ggml_sycl::host_ledger_budget());
    if (unknown.kv_context_reserve_bytes != 0 || device_triplets(unknown) != 6 ||
        unknown.kv_context_room_displaced_bytes != 0) {
        printf("FAIL: with no context known the planner holds no room: held %zu, %zu device triplets, want 0 and 6\n",
               unknown.kv_context_reserve_bytes, device_triplets(unknown));
        return false;
    }

    // A context whose KV does not fit beside the dense weights: the room is what is left, and no expert is on the
    // device; the context's overflow is the runtime transaction's to re-place.
    const size_t tight    = 2 * dense_bytes + 2 * kv_at_512 + kv_extra_layer;
    const auto short_plan = ggml_sycl::compute_placement_plan(inventory(), tight, 0, kv_info(4096), nullptr, n_experts,
                                                              ggml_sycl::host_ledger_budget());
    if (short_plan.kv_context_reserve_bytes != kv_extra_layer || device_triplets(short_plan) != 0 ||
        short_plan.get_kv_device(1) != 0) {
        printf(
            "FAIL: a room larger than what is left holds all of it and keeps both layers' KV on the device: held "
            "%zu, %zu device triplets, kv layer 1 on %d\n",
            short_plan.kv_context_reserve_bytes, device_triplets(short_plan), short_plan.get_kv_device(1));
        return false;
    }
    // Without the room, the extra KV of one layer (1.75 MiB) would hold two triplets.
    if (short_plan.kv_context_room_displaced_bytes != 2 * triplet_bytes) {
        printf("FAIL: the tight room displaced 2 triplets: logged %zu bytes, want %zu\n",
               short_plan.kv_context_room_displaced_bytes, 2 * triplet_bytes);
        return false;
    }

    printf("PASS: the planner holds the opening context's KV room before the routed experts\n");
    return true;
}

// An explicit micro-batch's PP MoE oneDNN scratch ring that the RUNTIME zone planned for the load's own micro-batch
// cannot hold is placed, not refused: the routed experts give up the room, and only when moving every device-resident
// expert would not free it is the context refused, with the largest -ub that fits. The ring here has a 256 KiB weight
// slot, scratch rows of 256 B activation and 128 B output, and depth 2. The synthetic model's 4 experts with 2 used
// pack a micro-batch that is a multiple of 64 into 4 scratch rows a row, so 1 KiB of activation and 512 B of output
// per row. The rest of the RUNTIME requirement is 1 MiB, and no floor. So the ring is 2 MiB at the default 512 and
// 6.5 MiB at 2048, and the zone grows from 3 MiB to 7.5 MiB: a 4.5 MiB room, exactly six of the synthetic model's
// 768 KiB triplets.
namespace explicit_ubatch_case {
constexpr size_t mib           = 1024 * 1024;
constexpr size_t zone_default  = 3 * mib;
constexpr size_t zone_explicit = 7 * mib + mib / 2;
constexpr size_t room          = zone_explicit - zone_default;
constexpr size_t ring_explicit = 6 * mib + mib / 2;
constexpr size_t runtime_fixed = 1 * mib;

static ggml_sycl::pp_moe_onednn_explicit_ubatch_room room_with_zone(size_t runtime_zone_bytes) {
    ggml_sycl::pp_moe_onednn_explicit_ubatch_inputs in;
    in.n_ubatch                 = 2048;
    in.n_ubatch_default         = 512;
    in.weight_slot_bytes        = 256 * 1024;
    in.activation_bytes_per_row = 256;
    in.output_bytes_per_row     = 128;
    in.n_expert                 = kv_order_case::n_experts;
    in.n_expert_used            = 2;
    in.ring_depth               = 2;
    in.runtime_fixed_bytes      = runtime_fixed;
    in.runtime_floor_bytes      = 0;
    in.runtime_zone_bytes       = runtime_zone_bytes;
    return ggml_sycl::pp_moe_onednn_explicit_ubatch_plan_room(in);
}

static ggml_sycl::placement_plan plan(size_t expert_bytes_left, size_t runtime_zone_bytes) {
    using namespace kv_order_case;
    ggml_sycl::placement_kv_info kv = kv_info(0);
    kv.n_ubatch_context             = 2048;
    kv.explicit_ubatch              = room_with_zone(runtime_zone_bytes);
    const size_t budget             = 2 * dense_bytes + 2 * kv_at_512 + expert_bytes_left;
    return ggml_sycl::compute_placement_plan(inventory(), budget, 0, kv, nullptr, n_experts,
                                             ggml_sycl::host_ledger_budget());
}

// Every dense layer, its KV and every routed-expert role on the same device in both plans.
static bool same_device_placement(const ggml_sycl::placement_plan & a, const ggml_sycl::placement_plan & b) {
    using namespace kv_order_case;
    for (int l = 0; l < 2; ++l) {
        if (a.get_layer_device(l) != b.get_layer_device(l) || a.get_kv_device(l) != b.get_kv_device(l)) {
            return false;
        }
        for (int e = 0; e < n_experts; ++e) {
            for (auto role : { ggml_sycl::expert_tensor_role::GATE, ggml_sycl::expert_tensor_role::UP,
                               ggml_sycl::expert_tensor_role::DOWN }) {
                const auto pa = a.lookup_expert_placement(l, e, role);
                const auto pb = b.lookup_expert_placement(l, e, role);
                if (pa.found() != pb.found() || pa.on_device != pb.on_device) {
                    return false;
                }
            }
        }
    }
    return true;
}
}  // namespace explicit_ubatch_case

static bool run_explicit_ubatch_ring_placement_test() {
    using namespace explicit_ubatch_case;
    using action         = ggml_sycl::pp_moe_onednn_explicit_ubatch_action;
    const size_t triplet = kv_order_case::triplet_bytes;
    bool         ok      = true;

    const auto room0 = room_with_zone(zone_default);
    if (!room0.valid || room0.ring_bytes != ring_explicit || room0.zone_default_bytes != zone_default ||
        room0.zone_bytes != zone_explicit || room0.room_bytes != room || room0.room_reserved_bytes != 0 ||
        room != 6 * triplet) {
        printf(
            "FAIL: the n_ubatch=2048 ring is %zu bytes in a %zu-byte zone over %zu (room %zu, held %zu), want %zu in "
            "%zu over %zu (room %zu, held 0)\n",
            room0.ring_bytes, room0.zone_bytes, room0.zone_default_bytes, room0.room_bytes, room0.room_reserved_bytes,
            ring_explicit, zone_explicit, zone_default, room);
        ok = false;
    }

    // The experts have the room to give, but the zone has not grown: the plan says so, and already holds the whole
    // room against them, so two triplets stay on the device and six move. The backend grows the zone (which takes the
    // room from the weight capacity) and plans again.
    const auto   grow = plan(8 * triplet, zone_default);
    const auto & gxub = grow.explicit_ubatch;
    if (gxub.action != action::GROW_ZONE || gxub.n_ubatch != 2048 || gxub.expert_budget_bytes != 8 * triplet ||
        gxub.hold_bytes != room || gxub.hold_reason == nullptr || kv_order_case::device_triplets(grow) != 2 ||
        gxub.expert_groups != 2 || gxub.expert_groups_without != 8 || gxub.moved_layers != 2 ||
        gxub.moved_bytes() != 6 * triplet) {
        printf(
            "FAIL: an unreserved room the experts can give asks to grow the zone and holds the room: action %s, "
            "budget %zu, hold %zu, %zu device triplets, %zu against %zu with the hold added back; want grow-zone, "
            "%zu, %zu, 2, 2 against 8\n",
            ggml_sycl::pp_moe_onednn_explicit_ubatch_action_name(gxub.action), gxub.expert_budget_bytes,
            gxub.hold_bytes, kv_order_case::device_triplets(grow), gxub.expert_groups, gxub.expert_groups_without,
            8 * triplet, room);
        ok = false;
    }

    // The zone holds the room, which came out of the weight capacity: two triplets stay on the device, and the six the
    // room displaced are the ones the decision line names, with their bytes. The dense weights and their KV stay put.
    const auto   placed = plan(2 * triplet, zone_explicit);
    const auto & xub    = placed.explicit_ubatch;
    if (xub.action != action::PLACE || xub.room_reserved_bytes != room || xub.hold_bytes != room ||
        kv_order_case::device_triplets(placed) != 2 || xub.expert_groups != 2 || xub.expert_groups_without != 8 ||
        xub.moved_layers != 2 || xub.moved_bytes() != 6 * triplet || xub.ring_bytes != ring_explicit ||
        placed.get_layer_device(0) != 0 || placed.get_layer_device(1) != 0 || placed.get_kv_device(0) != 0 ||
        placed.get_kv_device(1) != 0) {
        printf(
            "FAIL: a held room places the ring and moves the experts it displaced: action %s, held %zu, hold %zu, %zu "
            "device triplets, %zu against %zu with the hold added back, moved %zu bytes from %zu layers; want place, "
            "%zu, %zu, 2, 2 against 8, %zu from 2\n",
            ggml_sycl::pp_moe_onednn_explicit_ubatch_action_name(xub.action), xub.room_reserved_bytes, xub.hold_bytes,
            kv_order_case::device_triplets(placed), xub.expert_groups, xub.expert_groups_without, xub.moved_bytes(),
            xub.moved_layers, room, room, 6 * triplet);
        ok = false;
    }

    // Growing the zone does not change the plan: the hold is the whole room before and after, so the plan the backend
    // grows the zone for is the plan it keeps, triplet for triplet.
    if (!same_device_placement(grow, placed) || grow.weight_vram_bytes != placed.weight_vram_bytes ||
        grow.weight_host_bytes != placed.weight_host_bytes || grow.kv_vram_bytes != placed.kv_vram_bytes) {
        printf(
            "FAIL: the plans before and after the zone grows differ: weights %zu/%zu device, %zu/%zu host, kv %zu/%zu, "
            "same placement %d\n",
            grow.weight_vram_bytes, placed.weight_vram_bytes, grow.weight_host_bytes, placed.weight_host_bytes,
            grow.kv_vram_bytes, placed.kv_vram_bytes, same_device_placement(grow, placed) ? 1 : 0);
        ok = false;
    }

    // The hold comes after the dense and KV phases: against the same budget with no micro-batch named, the dense
    // layers, their KV and its bytes are where they were, and the device weights differ by the six moved triplets.
    const auto baseline = ggml_sycl::compute_placement_plan(
        kv_order_case::inventory(), 2 * kv_order_case::dense_bytes + 2 * kv_order_case::kv_at_512 + 8 * triplet, 0,
        kv_order_case::kv_info(0), nullptr, kv_order_case::n_experts, ggml_sycl::host_ledger_budget());
    bool dense_kv_same = baseline.kv_vram_bytes == grow.kv_vram_bytes && baseline.kv_host_bytes == grow.kv_host_bytes &&
                         baseline.weight_vram_bytes == grow.weight_vram_bytes + 6 * triplet;
    for (int l = 0; l < 2; ++l) {
        dense_kv_same = dense_kv_same && baseline.get_layer_device(l) == grow.get_layer_device(l) &&
                        baseline.get_kv_device(l) == grow.get_kv_device(l);
    }
    if (!dense_kv_same || kv_order_case::device_triplets(baseline) != 8) {
        printf(
            "FAIL: the hold must leave the dense and KV phases as they were: kv %zu/%zu device, %zu/%zu host, weights "
            "%zu vs %zu + 6 triplets, %zu baseline device triplets\n",
            baseline.kv_vram_bytes, grow.kv_vram_bytes, baseline.kv_host_bytes, grow.kv_host_bytes,
            baseline.weight_vram_bytes, grow.weight_vram_bytes, kv_order_case::device_triplets(baseline));
        ok = false;
    }

    // The two device triplets give 1.5 MiB, less than the room: refused, and the largest micro-batch whose ring fits
    // the zone plus those bytes, less the fixed rest (3 + 1.5 - 1 = 3.5 MiB), is 1024 (its ring is exactly 3.5 MiB).
    const auto partial = plan(2 * triplet, zone_default);
    if (partial.explicit_ubatch.action != action::REFUSE ||
        partial.explicit_ubatch.max_ring_runtime_bytes != 3 * mib + mib / 2 ||
        partial.explicit_ubatch.largest_fitting_n_ubatch != 1024 || kv_order_case::device_triplets(partial) != 2 ||
        partial.explicit_ubatch.moved_bytes() != 0 || partial.explicit_ubatch.hold_bytes != 0) {
        printf(
            "FAIL: a room the device experts cannot give is refused with the largest fit: action %s, ring room %zu, "
            "largest -ub %u, %zu device triplets; want refuse, %zu, 1024, 2\n",
            ggml_sycl::pp_moe_onednn_explicit_ubatch_action_name(partial.explicit_ubatch.action),
            partial.explicit_ubatch.max_ring_runtime_bytes, partial.explicit_ubatch.largest_fitting_n_ubatch,
            kv_order_case::device_triplets(partial), 3 * mib + mib / 2);
        ok = false;
    }

    // Nothing to demote (no expert fits beside the dense weights and their KV): refused, and the largest fit is the
    // load's own 512, whose 2 MiB ring is what the zone holds beside the fixed rest.
    const auto none = plan(0, zone_default);
    if (none.explicit_ubatch.action != action::REFUSE || none.explicit_ubatch.max_ring_runtime_bytes != 2 * mib ||
        none.explicit_ubatch.largest_fitting_n_ubatch != 512 || kv_order_case::device_triplets(none) != 0 ||
        none.explicit_ubatch.hold_bytes != 0) {
        printf(
            "FAIL: with nothing to demote the context is refused with the largest fit: action %s, ring room %zu, "
            "largest -ub %u; want refuse, %zu, 512\n",
            ggml_sycl::pp_moe_onednn_explicit_ubatch_action_name(none.explicit_ubatch.action),
            none.explicit_ubatch.max_ring_runtime_bytes, none.explicit_ubatch.largest_fitting_n_ubatch, 2 * mib);
        ok = false;
    }

    // No micro-batch named: no decision, and the plan is the one the load always made.
    ggml_sycl::placement_kv_info plain   = kv_order_case::kv_info(0);
    const auto                   unnamed = ggml_sycl::compute_placement_plan(
        kv_order_case::inventory(), 2 * kv_order_case::dense_bytes + 2 * kv_order_case::kv_at_512 + 8 * triplet, 0,
        plain, nullptr, kv_order_case::n_experts, ggml_sycl::host_ledger_budget());
    if (unnamed.explicit_ubatch.n_ubatch != 0 || unnamed.explicit_ubatch.action != action::NONE ||
        unnamed.explicit_ubatch.hold_bytes != 0 || kv_order_case::device_triplets(unnamed) != 8) {
        printf("FAIL: no named micro-batch makes no decision: n_ubatch %u, action %s, %zu device triplets\n",
               unnamed.explicit_ubatch.n_ubatch,
               ggml_sycl::pp_moe_onednn_explicit_ubatch_action_name(unnamed.explicit_ubatch.action),
               kv_order_case::device_triplets(unnamed));
        ok = false;
    }

    // The compute room the hold-spill fit credits is the planned compute term at the micro-batch the PLACE plan placed.
    // The GROW_ZONE plan is planned again once the zone grows and is never the published one, and the two refusals and
    // the unnamed plan sized no room, so each gives none.
    constexpr size_t compute_term = 256 * 1024;
    uint32_t         room_n       = 0;
    const size_t     room_placed =
        ggml_sycl::placement_explicit_ubatch_compute_room(placed.explicit_ubatch, compute_term, &room_n);
    size_t room_others = 0;
    for (const ggml_sycl::placement_plan * other : { &grow, &partial, &none, &unnamed }) {
        uint32_t other_n = 1;
        room_others +=
            ggml_sycl::placement_explicit_ubatch_compute_room(other->explicit_ubatch, compute_term, &other_n);
        room_others += other_n;
    }
    if (room_placed != compute_term || room_n != 2048 || room_others != 0 ||
        ggml_sycl::placement_explicit_ubatch_compute_room(placed.explicit_ubatch, compute_term, nullptr) !=
            compute_term) {
        printf(
            "FAIL: the compute room is the planned term at the placed micro-batch only: %zu at n_ubatch %u for the "
            "placed plan, %zu summed over grow-zone, both refusals and no decision; want %zu at 2048, 0\n",
            room_placed, room_n, room_others, compute_term);
        ok = false;
    }

    // A plan that placed no explicit micro-batch holds the load's compute term at the load's planning micro-batch,
    // which the caller passes: the published plan's planner_n_ubatch is the context's micro-batch, rewritten by every
    // runtime context transaction, so it is not where the load's shape is read from. That rung and the rungs below it
    // are credited.
    {
        ggml_sycl::placement_plan shaped = unnamed;  // action NONE: no micro-batch was named
        shaped.multi_device              = false;
        shaped.device_id                 = 0;
        shaped.planner_n_ubatch          = 1024;  // a context at -ub 1024 published this plan

        uint32_t     n      = 1;
        const size_t at_512 = ggml_sycl::placement_plan_compute_room(shaped, 0, compute_term, 512, &n);
        bool         good   = at_512 == compute_term && n == 512;

        // the planning rung and the rungs below it are credited, by the fit's own rung test, never a rung above; a plan
        // that named no micro-batch has its room at the rung the load measured the term at, so the two rungs agree
        ggml_sycl::zone_hold_fit_inputs fit = {};
        fit.compute_room_n_ubatch           = n;
        fit.compute_room_bytes              = at_512;
        fit.compute_room_measured_n_ubatch  = n;
        good = good && ggml_sycl::zone_hold_fit_rung_has_compute_room(fit, 512, compute_term, true) &&
               ggml_sycl::zone_hold_fit_rung_has_compute_room(fit, 256, compute_term / 2, false) &&
               !ggml_sycl::zone_hold_fit_rung_has_compute_room(fit, 1024, compute_term, false);
        // an unknown planning micro-batch holds nothing, whatever the plan's own field says
        good = good && ggml_sycl::placement_plan_compute_room(shaped, 0, compute_term, 0, &n) == 0 && n == 0;
        // another device and a multi-device plan hold nothing
        good = good && ggml_sycl::placement_plan_compute_room(shaped, 1, compute_term, 512, &n) == 0 && n == 0;
        shaped.multi_device = true;
        good = good && ggml_sycl::placement_plan_compute_room(shaped, 0, compute_term, 512, &n) == 0 && n == 0;
        // an explicit PLACE keeps its own micro-batch, not the planning one
        ggml_sycl::placement_plan explicit_plan = placed;
        explicit_plan.multi_device              = false;
        explicit_plan.device_id                 = 0;

        good = good &&
               ggml_sycl::placement_plan_compute_room(explicit_plan, 0, compute_term, 512, &n) == compute_term &&
               n == 2048;
        // a micro-batch that was named but not placed (grow-zone, refused) sized no room at either micro-batch
        for (const ggml_sycl::placement_plan * other : { &grow, &partial, &none }) {
            ggml_sycl::placement_plan named = *other;
            named.multi_device              = false;
            named.device_id                 = 0;
            good = good && ggml_sycl::placement_plan_compute_room(named, 0, compute_term, 512, &n) == 0 && n == 0;
        }
        if (!good) {
            printf(
                "FAIL: the compute room of a plan with no explicit micro-batch is the planned term at the load's "
                "planning micro-batch on its own device, credited at that rung and below\n");
            ok = false;
        }
    }

    // The first non-probe context since the load announces the placement at WARN. The rule reads the plan alone, so a
    // context whose micro-batch differs (-p 512 under -ub 2048) still announces it. The plan that context publishes
    // carries the mark and the next context copies it, so none announces again. A probe never announces, and neither
    // does a plan that placed nothing or a room that cost no device bytes.
    ggml_sycl::placement_plan published = placed;
    const bool                fresh     = !published.explicit_ubatch.announced;

    const bool first_announces = ggml_sycl::placement_explicit_ubatch_announces(published.explicit_ubatch, false);
    const bool probe_announces = ggml_sycl::placement_explicit_ubatch_announces(published.explicit_ubatch, true);

    published.explicit_ubatch.announced   = true;
    const ggml_sycl::placement_plan later = published;
    const bool later_announces = ggml_sycl::placement_explicit_ubatch_announces(later.explicit_ubatch, false);

    ggml_sycl::placement_explicit_ubatch slack = placed.explicit_ubatch;
    slack.expert_bytes_without                 = slack.expert_bytes;
    bool others_announce                       = ggml_sycl::placement_explicit_ubatch_announces(slack, false);
    for (const ggml_sycl::placement_plan * other : { &grow, &partial, &none, &unnamed }) {
        others_announce =
            others_announce || ggml_sycl::placement_explicit_ubatch_announces(other->explicit_ubatch, false);
    }
    if (!fresh || !first_announces || probe_announces || later_announces || others_announce) {
        printf(
            "FAIL: a load announces its placement once, at the first non-probe context: fresh plan unmarked %d, first "
            "context %d, probe %d, a context after the mark %d, a plan with nothing to announce %d; want 1, 1, 0, 0, "
            "0\n",
            fresh ? 1 : 0, first_announces ? 1 : 0, probe_announces ? 1 : 0, later_announces ? 1 : 0,
            others_announce ? 1 : 0);
        ok = false;
    }

    if (ok) {
        printf(
            "PASS: an explicit micro-batch's ring room comes out of the routed experts, refused with the largest fit "
            "only when they cannot give it\n");
    }
    return ok;
}

// Layer 0's triplets are four times layer 1's. The room's cost is net: with the room added back, the first-fit pack
// takes a second large triplet and then has no space for the small ones the real pack placed, so counting only the
// triplets that fit the larger budget and not the real one (one large triplet) over-states what the room cost.
static bool run_kv_context_room_cost_is_net_test() {
    using namespace kv_order_case;
    constexpr size_t small_bytes   = expert_bytes / 4;
    constexpr size_t small_triplet = 3 * small_bytes;
    constexpr size_t room_bytes    = 2 * 576 * (kv_width + kv_width) * 2;  // n_ctx 1088 over 512, two layers

    std::vector<std::pair<std::string, size_t>> inv;
    for (int l = 0; l < 2; ++l) {
        const std::string blk  = "blk." + std::to_string(l) + ".";
        const size_t      role = l == 0 ? expert_bytes : small_bytes;
        inv.push_back({ blk + "attn_q.weight", dense_bytes });
        inv.push_back({ blk + "ffn_gate_exps.weight", n_experts * role });
        inv.push_back({ blk + "ffn_up_exps.weight", n_experts * role });
        inv.push_back({ blk + "ffn_down_exps.weight", n_experts * role });
    }
    if (2 * kv_info(1088).kv_context_extra_bytes_for_layer(0) != room_bytes) {
        printf("FAIL: the n_ctx 1088 room is %zu bytes, want %zu\n",
               2 * kv_info(1088).kv_context_extra_bytes_for_layer(0), room_bytes);
        return false;
    }
    // Left for the experts: one large triplet and two small ones. With the room added back: two large and one small.
    // That holds in (layer, expert) order. The expert popularity ranks are process-global and an earlier case in this
    // binary ranks layer 1's experts 0 and 1 first, which changes what each pack takes (the real pack takes s0 s1 g0,
    // the second s0 s1 g0 s2 s3: 384 KiB net). So the case ranks its own eight triplets in (layer, expert) order, and
    // puts the earlier ranks back after the plan.
    int prior_rank[2][n_experts];
    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < n_experts; ++e) {
            prior_rank[l][e] = ggml_sycl::get_expert_popularity_rank(l, e);
            ggml_sycl::set_expert_popularity_rank(l, e, l * n_experts + e);
        }
    }
    const size_t left   = triplet_bytes + 2 * small_triplet;
    const size_t budget = 2 * dense_bytes + 2 * kv_at_512 + room_bytes + left;
    const auto   plan   = ggml_sycl::compute_placement_plan(inv, budget, 0, kv_info(1088), nullptr, n_experts,
                                                            ggml_sycl::host_ledger_budget());
    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < n_experts; ++e) {
            ggml_sycl::set_expert_popularity_rank(l, e, prior_rank[l][e]);
        }
    }
    if (plan.kv_context_reserve_bytes != room_bytes) {
        printf("FAIL: the planner must hold the whole %zu byte room, held %zu\n", room_bytes,
               plan.kv_context_reserve_bytes);
        return false;
    }
    if (device_triplets(plan) != 3) {
        printf("FAIL: the real pack places one large and two small triplets: %zu device triplets, want 3\n",
               device_triplets(plan));
        return false;
    }
    // Net: (2 large + 1 small) - (1 large + 2 small) = the room's bytes. The gross count would be one large triplet.
    if (plan.kv_context_room_displaced_bytes != triplet_bytes - small_triplet) {
        printf("FAIL: the room cost %zu device bytes of routed experts net, logged %zu (gross would be %zu)\n",
               triplet_bytes - small_triplet, plan.kv_context_room_displaced_bytes, triplet_bytes);
        return false;
    }
    printf("PASS: the KV context room's cost is the net device bytes of routed experts\n");
    return true;
}

// The explicit micro-batch's cost is net too, on the same unequal triplets: layer 0's are four times layer 1's. The
// ring here has a 256 KiB weight slot, scratch rows of 48 B activation and 24 B output, and depth 1. The 4 experts with
// 2 used pack 2560 rows into 10240 scratch rows, 192 B of activation and 96 B of output per row, so the ring at 2560
// is 576 KiB more than at the default 512. The RUNTIME zone already holds that room, which it took from the weight
// capacity when it grew, so the budget the planner is given is what is left beside the zone, as for the placed plan
// above. The hold credits what the zone holds before it charges the room, so it takes nothing more from that budget.
// Left for the experts: one large triplet and two small ones; with the hold added back, two large and one small. The
// device keeps as many triplets and 576 KiB less, and only layer 0 keeps fewer. Counting the triplets that fit the
// larger budget and not the real one would say one large triplet, 768 KiB, moved.
static bool run_explicit_ubatch_cost_is_net_test() {
    using namespace kv_order_case;
    constexpr size_t small_bytes   = expert_bytes / 4;
    constexpr size_t small_triplet = 3 * small_bytes;
    constexpr size_t room_bytes    = 2048 * (192 + 96);
    constexpr size_t fixed_bytes   = 1024 * 1024;

    std::vector<std::pair<std::string, size_t>> inv;
    for (int l = 0; l < 2; ++l) {
        const std::string blk  = "blk." + std::to_string(l) + ".";
        const size_t      role = l == 0 ? expert_bytes : small_bytes;
        inv.push_back({ blk + "attn_q.weight", dense_bytes });
        inv.push_back({ blk + "ffn_gate_exps.weight", n_experts * role });
        inv.push_back({ blk + "ffn_up_exps.weight", n_experts * role });
        inv.push_back({ blk + "ffn_down_exps.weight", n_experts * role });
    }

    ggml_sycl::pp_moe_onednn_explicit_ubatch_inputs in;
    in.n_ubatch                 = 2560;
    in.n_ubatch_default         = 512;
    in.weight_slot_bytes        = 256 * 1024;
    in.activation_bytes_per_row = 48;
    in.output_bytes_per_row     = 24;
    in.n_expert                 = n_experts;
    in.n_expert_used            = 2;
    in.ring_depth               = 1;
    in.runtime_fixed_bytes      = fixed_bytes;
    in.runtime_floor_bytes      = 0;
    in.runtime_zone_bytes       = fixed_bytes + 256 * 1024 + 2560 * (192 + 96);

    ggml_sycl::placement_kv_info kv = kv_info(0);
    kv.n_ubatch_context             = 2560;
    kv.explicit_ubatch              = ggml_sycl::pp_moe_onednn_explicit_ubatch_plan_room(in);
    if (!kv.explicit_ubatch.valid || kv.explicit_ubatch.room_bytes != room_bytes ||
        kv.explicit_ubatch.room_reserved_bytes != room_bytes || room_bytes != triplet_bytes - small_triplet) {
        printf("FAIL: the n_ubatch=2560 room is %zu bytes, %zu of them held; want %zu, all held\n",
               kv.explicit_ubatch.room_bytes, kv.explicit_ubatch.room_reserved_bytes, room_bytes);
        return false;
    }

    // The packs take triplets in (layer, expert) order; see the KV room's case above for why the ranks are set here.
    int prior_rank[2][n_experts];
    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < n_experts; ++e) {
            prior_rank[l][e] = ggml_sycl::get_expert_popularity_rank(l, e);
            ggml_sycl::set_expert_popularity_rank(l, e, l * n_experts + e);
        }
    }
    const size_t left   = triplet_bytes + 2 * small_triplet;
    const size_t budget = 2 * dense_bytes + 2 * kv_at_512 + left;
    const auto   plan =
        ggml_sycl::compute_placement_plan(inv, budget, 0, kv, nullptr, n_experts, ggml_sycl::host_ledger_budget());
    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < n_experts; ++e) {
            ggml_sycl::set_expert_popularity_rank(l, e, prior_rank[l][e]);
        }
    }

    const auto & xub = plan.explicit_ubatch;
    // The experts are packed into what the dense weights and their KV leave of the budget; the zone's room is
    // not in it.
    if (xub.action != ggml_sycl::pp_moe_onednn_explicit_ubatch_action::PLACE || xub.expert_budget_bytes != left ||
        xub.hold_bytes != room_bytes || device_triplets(plan) != 3) {
        printf(
            "FAIL: the held room places the ring: action %s, expert budget %zu, hold %zu, %zu device triplets; want "
            "place, %zu, %zu, 3\n",
            ggml_sycl::pp_moe_onednn_explicit_ubatch_action_name(xub.action), xub.expert_budget_bytes, xub.hold_bytes,
            device_triplets(plan), left, room_bytes);
        return false;
    }
    // Net: (2 large + 1 small) - (1 large + 2 small) = the room's bytes, in the one layer that keeps fewer triplets.
    if (xub.expert_groups != 3 || xub.expert_groups_without != 3 || xub.expert_bytes != left ||
        xub.expert_bytes_without != 2 * triplet_bytes + small_triplet || xub.moved_bytes() != room_bytes ||
        xub.moved_layers != 1) {
        printf(
            "FAIL: the room moves %zu device bytes of routed experts net from 1 layer: %zu bytes (%zu triplets) on the "
            "device against %zu (%zu) with the hold added back, %zu moved from %zu layers; want %zu (3) against %zu "
            "(3), not the gross %zu\n",
            room_bytes, xub.expert_bytes, xub.expert_groups, xub.expert_bytes_without, xub.expert_groups_without,
            xub.moved_bytes(), xub.moved_layers, left, 2 * triplet_bytes + small_triplet, triplet_bytes);
        return false;
    }
    // The bytes decide the announcement: the device keeps as many triplets, and the room still cost 576 KiB of them.
    if (!ggml_sycl::placement_explicit_ubatch_announces(xub, false)) {
        printf("FAIL: a room that cost device bytes with the triplet count unchanged must still be announced\n");
        return false;
    }
    printf("PASS: the explicit micro-batch room's cost is the net device bytes of routed experts\n");
    return true;
}

// llama.cpp-ak0p: the room is for the context the caller asked for, and there is none without a request. A requested
// n_ctx 2304 (a room unlike the 4096 one above: 1792 cells a layer, and three and a half triplets left after it)
// holds exactly what that context's KV needs beyond the planner's n_ctx 512 on each device layer, and the experts keep
// what is left. With no request (n_ctx_context 0) the planner holds nothing, and the experts take every byte the
// dense weights and their KV leave, as they did before the room existed. libllama pads the hint as llama_context pads
// n_ctx before it reaches the planner (populate_inventory, pinned by test-sycl-kv-before-experts-source), so a hint of
// 4000 arrives as 4096 and holds the 4096 room, which an unpadded 4000 would fall short of.
static bool run_kv_context_room_follows_the_requested_context_test() {
    using namespace kv_order_case;
    const ggml_sycl::placement_kv_info hint_2304 = kv_info(2304);
    size_t                             room_2304 = 0;
    for (uint32_t il = 0; il < 2; ++il) {
        room_2304 += hint_2304.kv_bytes_for_layer_at(il, 2304) - hint_2304.kv_bytes_for_layer_at(il, 512);
    }
    constexpr size_t cell_bytes = (kv_width + kv_width) * 2;  // f16 K and V of one cell of one layer
    if (room_2304 != 2 * (2304 - 512) * cell_bytes || room_2304 == 2 * kv_extra_layer) {
        printf("FAIL: the n_ctx 2304 room is %zu bytes, want %zu (1792 cells on 2 layers)\n", room_2304,
               2 * (2304 - 512) * cell_bytes);
        return false;
    }
    const size_t left   = room_2304 + 3 * triplet_bytes + triplet_bytes / 2;
    const size_t budget = 2 * dense_bytes + 2 * kv_at_512 + left;

    const auto requested = ggml_sycl::compute_placement_plan(inventory(), budget, 0, kv_info(2304), nullptr, n_experts,
                                                             ggml_sycl::host_ledger_budget());
    if (requested.kv_context_reserve_bytes != room_2304 || device_triplets(requested) != 3) {
        printf("FAIL: a requested n_ctx 2304 holds %zu bytes (want %zu), %zu device triplets (want 3)\n",
               requested.kv_context_reserve_bytes, room_2304, device_triplets(requested));
        return false;
    }
    // Without the room the same budget holds five triplets (5.83 fit), with it three (3.5 fit): two displaced.
    if (requested.kv_context_room_displaced_bytes != 2 * triplet_bytes) {
        printf("FAIL: the n_ctx 2304 room displaced 2 triplets: logged %zu bytes, want %zu\n",
               requested.kv_context_room_displaced_bytes, 2 * triplet_bytes);
        return false;
    }

    const size_t no_room_triplets = left / triplet_bytes;  // every triplet that fits what is left: 5 of the 8
    const auto   none = ggml_sycl::compute_placement_plan(inventory(), budget, 0, kv_info(0), nullptr, n_experts,
                                                          ggml_sycl::host_ledger_budget());
    if (none.kv_context_reserve_bytes != 0 || none.kv_context_room_displaced_bytes != 0 ||
        device_triplets(none) != no_room_triplets) {
        printf(
            "FAIL: with no requested context the planner holds %zu bytes (want 0) and keeps %zu device triplets "
            "(want %zu)\n",
            none.kv_context_reserve_bytes, device_triplets(none), no_room_triplets);
        return false;
    }

    // A hint of 4000 reaches the planner as libllama pads it: 4096, the same room and the same pack as a hint of 4096.
    const uint32_t padded_4000 = GGML_PAD(4000u, 256u);
    const auto     plan_4000 = ggml_sycl::compute_placement_plan(inventory(), budget, 0, kv_info(padded_4000), nullptr,
                                                                 n_experts, ggml_sycl::host_ledger_budget());
    const auto plan_4096 = ggml_sycl::compute_placement_plan(inventory(), budget, 0, kv_info(4096), nullptr, n_experts,
                                                             ggml_sycl::host_ledger_budget());
    const size_t unpadded_room_4000 = 2 * kv_info(4000).kv_context_extra_bytes_for_layer(0);
    if (padded_4000 != 4096 || plan_4000.kv_context_reserve_bytes != plan_4096.kv_context_reserve_bytes ||
        plan_4000.kv_context_reserve_bytes != 2 * kv_extra_layer ||
        device_triplets(plan_4000) != device_triplets(plan_4096) ||
        unpadded_room_4000 >= plan_4000.kv_context_reserve_bytes) {
        printf(
            "FAIL: a hint of 4000 pads to %u and holds %zu bytes with %zu device triplets; 4096 holds %zu with %zu; "
            "unpadded 4000 would hold %zu\n",
            padded_4000, plan_4000.kv_context_reserve_bytes, device_triplets(plan_4000),
            plan_4096.kv_context_reserve_bytes, device_triplets(plan_4096), unpadded_room_4000);
        return false;
    }
    printf("PASS: the KV context room follows the requested context, and there is none without one\n");
    return true;
}

// llama.cpp-w013: the room is cost-based (owner ruling 2026-10-10). A layer's room is held only when the attention it
// keeps on the device is worth more per decode token than the routed experts it displaces:
//   A = host attention    = kv_bytes_for_layer_at(layer, F) / host_attn_gbps + n_splits x host_split_us,
//                           F = n_ctx_context x ctx_fill_pct / 100
//   B = displaced experts = the layer's room x n_expert_used / n_expert / the experts' CPU rate
// llama.cpp-7fmt added the split term (n_splits 3 for a layer with an indexer key cache, else 1) and the per-type CPU
// rate. Cases (a) to (f) pin w013's arithmetic, not 7fmt's constants: moe() sets host_split_us to 0, and their experts
// are untyped in a context the caller named, so B reads at cpu_expert_gbps, which moe() sets to 40. Cases (g) to (i)
// pin what 7fmt added through the real planner; test-kv-room-cost pins the measured shapes.
// Every number below comes from the kv_order_case constants: one cell of one layer is 512 bytes (128 + 128 f16
// elements), a FULL layer's room at n_ctx 4096 over the planner's 512 is 3584 cells (1.75 MiB), and GB/s is 1e3 bytes
// per microsecond. The triplets are all one size, so the popularity ranks earlier cases left behind decide which
// triplets a pack takes but not how many: the case sets no rank, and compares counts and the hint-0 plan's set.
namespace kv_cost_case {
using namespace kv_order_case;
constexpr size_t cell_bytes = (kv_width + kv_width) * 2;
constexpr size_t full_room  = (4096 - 512) * cell_bytes;  // kv_extra_layer
constexpr size_t swa_room   = (1536 - 512) * cell_bytes;  // window n_swa 1024 + n_ubatch 512 = 1536 cells
// Case (h)'s layer 1 also keeps an indexer key cache of kv_width f16 K elements per cell (llama.cpp-7fmt).
constexpr size_t idx_cell_bytes = cell_bytes + kv_width * 2;      // 768
constexpr size_t idx_room       = (4096 - 512) * idx_cell_bytes;  // 2.625 MiB
constexpr size_t idx_kv_at_512  = 512 * idx_cell_bytes;
// Dense weights, their KV at 512, and a budget whose experts get two triplets with both FULL rooms held, six without.
constexpr size_t budget     = 2 * dense_bytes + 2 * kv_at_512 + 2 * full_room + 2 * triplet_bytes;

static ggml_sycl::placement_kv_info moe(uint32_t n_ctx_context, double fill_pct, int n_expert_used) {
    ggml_sycl::placement_kv_info kv = kv_info(n_ctx_context);
    kv.ctx_fill_pct                 = fill_pct;
    kv.host_attn_gbps               = 30.0;
    // w013's arithmetic, not llama.cpp-7fmt's defaults: no split cost, and the rate an untyped expert reads at in a
    // context the caller named.
    kv.host_split_us                = 0.0;
    kv.cpu_expert_gbps              = 40.0;
    kv.n_expert_used                = n_expert_used;
    return kv;
}

// inventory() with every routed-expert tensor typed `type` and given no shape: has_shape() stays false, so every
// layout keeps the expert's size and only the room's CPU rate reads the type (llama.cpp-7fmt).
static std::vector<ggml_sycl::placement_tensor_info> typed_inventory(ggml_type type) {
    std::vector<ggml_sycl::placement_tensor_info> inv;
    for (const auto & item : inventory()) {
        ggml_sycl::placement_tensor_info tensor{ item.first, item.second };
        if (item.first.find("_exps") != std::string::npos) {
            tensor.type = type;
        }
        inv.push_back(tensor);
    }
    return inv;
}

// Layer 0 slides a 1024-token window; layer 1 attends to the whole context.
static ggml_sycl::placement_kv_info swa_then_full(uint32_t n_ctx_context, double fill_pct, int n_expert_used) {
    ggml_sycl::placement_kv_info kv = moe(n_ctx_context, fill_pct, n_expert_used);
    kv.n_swa                        = 1024;
    kv.n_swa_layers                 = 1;
    kv.swa_layer_mask               = { true, false };
    kv.layer_kind                   = { GGML_SYCL_KV_LAYER_SWA, GGML_SYCL_KV_LAYER_FULL };
    return kv;
}

static std::vector<std::pair<int, int>> device_triplet_set(const ggml_sycl::placement_plan & plan) {
    std::vector<std::pair<int, int>> set;
    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < n_experts; ++e) {
            const auto gate = plan.lookup_expert_placement(l, e, ggml_sycl::expert_tensor_role::GATE);
            const auto up   = plan.lookup_expert_placement(l, e, ggml_sycl::expert_tensor_role::UP);
            const auto down = plan.lookup_expert_placement(l, e, ggml_sycl::expert_tensor_role::DOWN);
            if (gate.found() && up.found() && down.found() && gate.on_device && up.on_device && down.on_device) {
                set.push_back({ l, e });
            }
        }
    }
    return set;
}

// One sub-case's held room, device triplets and displaced expert bytes; a mismatch clears `ok`.
static void expect_room(bool &                            ok,
                        const char *                      what,
                        const ggml_sycl::placement_plan & plan,
                        size_t                            held,
                        size_t                            triplets,
                        size_t                            displaced) {
    if (plan.kv_context_reserve_bytes != held || device_triplets(plan) != triplets ||
        plan.kv_context_room_displaced_bytes != displaced) {
        printf("FAIL: %s: held %zu (want %zu), %zu device triplets (want %zu), displaced %zu (want %zu)\n", what,
               plan.kv_context_reserve_bytes, held, device_triplets(plan), triplets,
               plan.kv_context_room_displaced_bytes, displaced);
        ok = false;
        return;
    }
    printf("PASS: %s\n", what);
}
}  // namespace kv_cost_case

static bool run_kv_context_room_is_cost_based_test() {
    using namespace kv_cost_case;
    bool ok = true;
    // The sub-cases run a, e, b, c, d, f, g, h, i: (b) compares against the triplet set (e) plans, so (e) runs before
    // it.

    // (a) Qwen-shaped: the context is expected full and a token uses few experts. F = 4096 cells, so
    //     A = 4096 x 512 B / 30 GB/s = 69.9 us and B = 1.75 MiB x 1/4 / 40 GB/s = 11.5 us on each layer: A > B, both
    //     rooms held (2 x 1.75 MiB), two triplets fit beside them and six without them, so four are displaced. The
    //     fixture's four experts make 1/4 its smallest p_hit; Qwen's 10/512 is smaller still and holds by more.
    const auto qwen = ggml_sycl::compute_placement_plan(inventory(), budget, 0, moe(4096, 100.0, 1), nullptr, n_experts,
                                                        ggml_sycl::host_ledger_budget());
    if (qwen.kv_context_reserve_bytes != 2 * full_room || device_triplets(qwen) != 2 ||
        qwen.kv_context_room_displaced_bytes != 4 * triplet_bytes) {
        printf(
            "FAIL: (a) a full context with p_hit 1/4 holds every layer's room: held %zu (want %zu), %zu device "
            "triplets (want 2), displaced %zu (want %zu)\n",
            qwen.kv_context_reserve_bytes, 2 * full_room, device_triplets(qwen), qwen.kv_context_room_displaced_bytes,
            4 * triplet_bytes);
        ok = false;
    } else {
        printf("PASS: (a) a full context with p_hit 1/4 holds every layer's KV context room\n");
    }

    // (e) No request: no room, decided before any cost is weighed. Six triplets fit what the dense weights and their KV
    //     leave (2 x 1.75 MiB + 2 x 768 KiB = 5 MiB: six 768 KiB triplets). (b) compares against this plan's set.
    const auto none = ggml_sycl::compute_placement_plan(inventory(), budget, 0, moe(0, 1.0, 1), nullptr, n_experts,
                                                        ggml_sycl::host_ledger_budget());
    if (none.kv_context_reserve_bytes != 0 || none.kv_context_room_displaced_bytes != 0 || device_triplets(none) != 6) {
        printf(
            "FAIL: (e) with no requested context no room is held: held %zu, displaced %zu, %zu device triplets "
            "(want 0, 0, 6)\n",
            none.kv_context_reserve_bytes, none.kv_context_room_displaced_bytes, device_triplets(none));
        ok = false;
    } else {
        printf("PASS: (e) with no requested context no KV context room is held before any cost is weighed\n");
    }

    // (b) GPT-OSS-shaped: a short chat in a large context. F = floor(4096 x 1 / 100) = 40 cells, so
    //     A = 40 x 512 B / 30 GB/s = 0.68 us against B = 11.5 us on each layer: every room is refused, nothing is
    //     held or displaced, and the experts take exactly what they take with no request.
    const auto gptoss = ggml_sycl::compute_placement_plan(inventory(), budget, 0, moe(4096, 1.0, 1), nullptr, n_experts,
                                                          ggml_sycl::host_ledger_budget());
    if (gptoss.kv_context_reserve_bytes != 0 || gptoss.kv_context_room_displaced_bytes != 0 ||
        device_triplet_set(gptoss) != device_triplet_set(none) || gptoss.get_kv_device(0) != 0 ||
        gptoss.get_kv_device(1) != 0) {
        printf(
            "FAIL: (b) a 1%% fill refuses every layer's room: held %zu, displaced %zu (want 0, 0), %zu device "
            "triplets against %zu with no request, kv %d/%d (want 0/0)\n",
            gptoss.kv_context_reserve_bytes, gptoss.kv_context_room_displaced_bytes, device_triplets(gptoss),
            device_triplets(none), gptoss.get_kv_device(0), gptoss.get_kv_device(1));
        ok = false;
    } else {
        printf("PASS: (b) a 1%% fill refuses every layer's KV context room and packs the experts of no request\n");
    }

    // (c) Mixed: with no split cost and one CPU rate, as moe() sets, every full-attention layer decides alike: a
    //     layer's KV per cell is in both A and B and cancels (A/B = F / (4096 - 512) x 40 / (30 x p_hit) for every
    //     FULL layer). A split cost does not scale with the layer's KV, so it can split two FULL layers, which (h)
    //     shows. Here a SWA layer, whose room and host read are capped by its window, decides otherwise, so the case
    //     flips between a SWA and a FULL layer. Fill 25%: F = 1024; p_hit 2/4. Layer 1 (FULL, latest, demoted
    //     first): A = 1024 x 512 B / 30 GB/s = 17.5 us, B = 1.75 MiB x 1/2 / 40 GB/s = 22.9 us: refused. Layer 0
    //     (SWA): its room is the window, 1536 - 512 = 1024 cells = 512 KiB, and the host reads min(1024, 1536) = 1024
    //     cells, so A = 17.5 us against B = 512 KiB x 1/2 / 40 GB/s = 6.6 us: held.
    //     The budget leaves both rooms and two triplets: held 512 KiB, so the experts get 1.75 MiB + 1.5 MiB = 4.33
    //     triplets (4), and 5 with the SWA room added back: one displaced.
    const ggml_sycl::placement_kv_info mixed_kv = swa_then_full(4096, 25.0, 2);
    if (mixed_kv.kv_context_extra_bytes_for_layer(0) != swa_room ||
        mixed_kv.kv_context_extra_bytes_for_layer(1) != full_room) {
        printf("FAIL: (c) the fixture's rooms are %zu (SWA) and %zu (FULL), want %zu and %zu\n",
               mixed_kv.kv_context_extra_bytes_for_layer(0), mixed_kv.kv_context_extra_bytes_for_layer(1), swa_room,
               full_room);
        ok = false;
    }
    const size_t mixed_budget = 2 * dense_bytes + 2 * kv_at_512 + swa_room + full_room + 2 * triplet_bytes;
    const auto   mixed = ggml_sycl::compute_placement_plan(inventory(), mixed_budget, 0, mixed_kv, nullptr, n_experts,
                                                           ggml_sycl::host_ledger_budget());
    if (mixed.kv_context_reserve_bytes != swa_room || device_triplets(mixed) != 4 ||
        mixed.kv_context_room_displaced_bytes != triplet_bytes || mixed.get_kv_device(0) != 0 ||
        mixed.get_kv_device(1) != 0) {
        printf(
            "FAIL: (c) the latest (FULL) layer's room is refused and the SWA layer's held: held %zu (want %zu), %zu "
            "device triplets (want 4), displaced %zu (want %zu), kv %d/%d (want 0/0)\n",
            mixed.kv_context_reserve_bytes, swa_room, device_triplets(mixed), mixed.kv_context_room_displaced_bytes,
            triplet_bytes, mixed.get_kv_device(0), mixed.get_kv_device(1));
        ok = false;
    } else {
        printf("PASS: (c) the latest (FULL) layer's KV context room is refused and the SWA layer's held\n");
    }

    // (d) Dense (n_expert 0): no expert to displace, so the room is held as before, even at a fill so small that
    //     F = floor(4096 x 0.01 / 100) = 0 and the host attention it saves is 0 us. The n_expert_used the kv info
    //     carries does not make it MoE; n_expert decides.
    const std::vector<std::pair<std::string, size_t>> dense_only = {
        { "blk.0.attn_q.weight", dense_bytes },
        { "blk.1.attn_q.weight", dense_bytes },
    };
    const size_t dense_budget = 2 * dense_bytes + 2 * kv_at_512 + 2 * full_room;
    const auto   dense = ggml_sycl::compute_placement_plan(dense_only, dense_budget, 0, moe(4096, 0.01, 1), nullptr, 0,
                                                           ggml_sycl::host_ledger_budget());
    if (dense.kv_context_reserve_bytes != 2 * full_room) {
        printf("FAIL: (d) a dense model holds every layer's room: held %zu, want %zu\n", dense.kv_context_reserve_bytes,
               2 * full_room);
        ok = false;
    } else {
        printf("PASS: (d) a dense model holds every layer's KV context room, even at a zero expected fill\n");
    }

    // (f) The SWA window caps the host read, and the cap decides. Fill 100%: F = 4096 cells, past layer 0's window of
    //     1536; p_hit 4/4; the host reads at 80 GB/s. Layer 1 (FULL): A = 4096 x 512 B / 80 GB/s = 26.2 us against
    //     B = 1.75 MiB x 1 / 40 GB/s = 45.9 us: refused. Layer 0 (SWA): the host reads min(4096, 1536) = 1536 cells,
    //     so A = 1536 x 512 B / 80 GB/s = 9.8 us against B = 512 KiB x 1 / 40 GB/s = 13.1 us: refused. Read uncapped,
    //     A would be 26.2 us and the SWA room held (512 KiB, four triplets, one displaced, as in (c)). With (c)'s
    //     budget and nothing held, the experts get 512 KiB + 1.75 MiB + 1.5 MiB = 3.75 MiB: five 768 KiB triplets.
    ggml_sycl::placement_kv_info capped_kv = swa_then_full(4096, 100.0, n_experts);
    capped_kv.host_attn_gbps               = 80.0;
    if (capped_kv.kv_bytes_for_layer_at(0, 4096) != 1536 * cell_bytes) {
        printf("FAIL: (f) the fixture's SWA layer reads %zu bytes at 4096 cells, want %zu (its 1536-cell window)\n",
               capped_kv.kv_bytes_for_layer_at(0, 4096), 1536 * cell_bytes);
        ok = false;
    }
    const auto capped = ggml_sycl::compute_placement_plan(inventory(), mixed_budget, 0, capped_kv, nullptr, n_experts,
                                                          ggml_sycl::host_ledger_budget());
    if (capped.kv_context_reserve_bytes != 0 || device_triplets(capped) != 5 ||
        capped.kv_context_room_displaced_bytes != 0 || capped.get_kv_device(0) != 0 || capped.get_kv_device(1) != 0) {
        printf(
            "FAIL: (f) past its window a SWA layer's room is refused by the capped read: held %zu (want 0; read "
            "uncapped it would be %zu), %zu device triplets (want 5), displaced %zu (want 0), kv %d/%d (want 0/0)\n",
            capped.kv_context_reserve_bytes, swa_room, device_triplets(capped), capped.kv_context_room_displaced_bytes,
            capped.get_kv_device(0), capped.get_kv_device(1));
        ok = false;
    } else {
        printf("PASS: (f) past its window a SWA layer's host read is capped, so its KV context room is refused\n");
    }

    // (g) The experts' type sets B's rate (llama.cpp-7fmt). (a)'s shape: F = 4096 cells and p_hit 1/4, so A = 69.9 us
    //     on each layer. MXFP4 reads at its measured 5.6 GB/s, so B = 1.75 MiB x 1/4 / 5.6 GB/s = 81.9 us: every room
    //     is refused and the six triplets of no request fit. IQ3_XXS reads at 22 GB/s, so B = 20.9 us: held as in
    //     (a). GGML_SYCL_PLAN_CPU_EXPERT_GBPS (cpu_expert_gbps_set) prices every type, so at 40 GB/s the MXFP4 rooms
    //     are held as in (a).
    const auto mxfp4 =
        ggml_sycl::compute_placement_plan(typed_inventory(GGML_TYPE_MXFP4), budget, 0, moe(4096, 100.0, 1), nullptr,
                                          n_experts, ggml_sycl::host_ledger_budget());
    expect_room(ok, "(g) MXFP4 experts read at 5.6 GB/s refuse every KV context room", mxfp4, 0, 6, 0);
    const auto iq3 =
        ggml_sycl::compute_placement_plan(typed_inventory(GGML_TYPE_IQ3_XXS), budget, 0, moe(4096, 100.0, 1), nullptr,
                                          n_experts, ggml_sycl::host_ledger_budget());
    expect_room(ok, "(g) IQ3_XXS experts read at 22 GB/s hold every KV context room", iq3, 2 * full_room, 2,
                4 * triplet_bytes);
    ggml_sycl::placement_kv_info overridden_kv = moe(4096, 100.0, 1);
    overridden_kv.cpu_expert_gbps_set          = true;
    const auto overridden =
        ggml_sycl::compute_placement_plan(typed_inventory(GGML_TYPE_MXFP4), budget, 0, overridden_kv, nullptr,
                                          n_experts, ggml_sycl::host_ledger_budget());
    expect_room(ok, "(g) the override prices MXFP4 experts at 40 GB/s and holds every KV context room", overridden,
                2 * full_room, 2, 4 * triplet_bytes);

    // (h) The split term follows the indexer key cache (llama.cpp-7fmt). Two FULL layers at a 1% fill, F = 40 cells,
    //     p_hit 1/4, 8 us per split. Layer 1 also keeps an indexer key cache, so its cell is 768 bytes and its room
    //     3584 cells = 2.625 MiB. Layer 1 (3 splits): A = 40 x 768 B / 30 GB/s + 3 x 8 us = 25.0 us against
    //     B = 2.625 MiB x 1/4 / 40 GB/s = 17.2 us: held. Layer 0 (1 split): A = 0.68 + 8 = 8.7 us against
    //     B = 11.5 us: refused. The budget leaves the KV at 512, layer 1's room and two triplets: two triplets on the
    //     device and five with the room added back, so three are displaced. Layer 1 holds and layer 0 refuses for
    //     any split cost between 5.4 and 10.8 us. With the mapping flipped, layer 0's room would be held instead
    //     (A = 24.7 us against 11.5). With no split cost both are refused (A = 1.0 and 0.68 us) and five triplets fit.
    ggml_sycl::placement_kv_info indexed_kv = moe(4096, 1.0, 1);
    indexed_kv.layer_idx_k_width            = { 0, kv_width };
    indexed_kv.host_split_us                = 8.0;
    if (indexed_kv.kv_context_extra_bytes_for_layer(1) != idx_room ||
        indexed_kv.kv_bytes_for_layer(1) != idx_kv_at_512 ||
        indexed_kv.kv_context_extra_bytes_for_layer(0) != full_room) {
        printf(
            "FAIL: (h) the fixture's rooms are %zu (indexer) and %zu, want %zu and %zu; its indexer KV at 512 is "
            "%zu, want %zu\n",
            indexed_kv.kv_context_extra_bytes_for_layer(1), indexed_kv.kv_context_extra_bytes_for_layer(0), idx_room,
            full_room, indexed_kv.kv_bytes_for_layer(1), idx_kv_at_512);
        ok = false;
    }
    const size_t indexed_budget = 2 * dense_bytes + kv_at_512 + idx_kv_at_512 + idx_room + 2 * triplet_bytes;
    const auto   indexed        = ggml_sycl::compute_placement_plan(inventory(), indexed_budget, 0, indexed_kv, nullptr,
                                                                    n_experts, ggml_sycl::host_ledger_budget());
    expect_room(ok, "(h) the indexer layer pays three splits and holds its KV context room, the other refuses", indexed,
                idx_room, 2, 3 * triplet_bytes);
    if (indexed.get_kv_device(0) != 0 || indexed.get_kv_device(1) != 0) {
        printf("FAIL: (h) kv %d/%d, want 0/0\n", indexed.get_kv_device(0), indexed.get_kv_device(1));
        ok = false;
    }
    indexed_kv.host_split_us = 0.0;
    const auto unsplit       = ggml_sycl::compute_placement_plan(inventory(), indexed_budget, 0, indexed_kv, nullptr,
                                                                 n_experts, ggml_sycl::host_ledger_budget());
    expect_room(ok, "(h) with no split cost both layers refuse their KV context rooms", unsplit, 0, 5, 0);

    // (i) The model's default context (llama.cpp-7fmt). n_ctx_context_is_default prices no expert type without a
    //     measured rate, so the room is refused for every layer without being weighed, even at (a)'s shape, where
    //     A = 69.9 us is six times B = 11.5 us; a context the caller names prices those experts at 40 GB/s and holds,
    //     which is (a). Untyped experts and Q8_0 ones are refused, and the six triplets of no request fit. IQ3_XXS
    //     ones are measured, so they are weighed and held. The override prices every type, so untyped experts are
    //     weighed and held too.
    ggml_sycl::placement_kv_info default_kv = moe(4096, 100.0, 1);
    default_kv.n_ctx_context_is_default     = true;
    const auto untyped_default = ggml_sycl::compute_placement_plan(inventory(), budget, 0, default_kv, nullptr,
                                                                   n_experts, ggml_sycl::host_ledger_budget());
    expect_room(ok, "(i) without -c, unpriced untyped experts refuse every KV context room", untyped_default, 0, 6, 0);
    const auto q8_default = ggml_sycl::compute_placement_plan(typed_inventory(GGML_TYPE_Q8_0), budget, 0, default_kv,
                                                              nullptr, n_experts, ggml_sycl::host_ledger_budget());
    expect_room(ok, "(i) without -c, Q8_0 experts (no measured rate) refuse every KV context room", q8_default, 0, 6,
                0);
    const auto iq3_default = ggml_sycl::compute_placement_plan(
        typed_inventory(GGML_TYPE_IQ3_XXS), budget, 0, default_kv, nullptr, n_experts, ggml_sycl::host_ledger_budget());
    expect_room(ok, "(i) without -c, measured IQ3_XXS experts are weighed and hold every KV context room", iq3_default,
                2 * full_room, 2, 4 * triplet_bytes);
    default_kv.cpu_expert_gbps_set = true;
    const auto overridden_default  = ggml_sycl::compute_placement_plan(inventory(), budget, 0, default_kv, nullptr,
                                                                       n_experts, ggml_sycl::host_ledger_budget());
    expect_room(ok, "(i) without -c, the override prices untyped experts and holds every KV context room",
                overridden_default, 2 * full_room, 2, 4 * triplet_bytes);
    return ok;
}

// The host-tier KV of the context the model opens with (llama.cpp-fqis, kv_context_host_bytes): the runtime's own fit
// of that context's KV into the device room the plan leaves it, which is the KV at the planning n_ctx, the context room
// held for it and the VRAM the plan leaves free. The fit demotes full-attention layers latest first, then SWA layers,
// and each demoted layer takes its bytes and the 6 MiB page-rounding bound. In the kv_order_case figures a FULL layer
// is 256 KiB at n_ctx 512 and 2 MiB at 4096, and case (f)'s SWA layer 768 KiB at 4096 (its 1536-cell window).
static bool run_kv_context_host_bytes_device_room_test() {
    using namespace kv_cost_case;
    const size_t slack     = ggml_sycl::kv_host_alloc_slack_per_layer;
    bool         ok        = true;
    const auto expect_host = [&](const char * what, const ggml_sycl::placement_plan & plan, bool fixture, size_t want) {
        if (!fixture || plan.kv_context_host_bytes != want) {
            printf(
                "FAIL: %s: the context's host-tier KV is %zu bytes (want %zu); fixture %s: held room %zu, %zu device "
                "triplets, kv %d/%d\n",
                what, plan.kv_context_host_bytes, want, fixture ? "as planned" : "NOT as planned",
                plan.kv_context_reserve_bytes, device_triplets(plan), plan.get_kv_device(0), plan.get_kv_device(1));
            ok = false;
        } else {
            printf("PASS: %s\n", what);
        }
    };

    // The room held whole: the context's 4 MiB fits the 512 KiB at n_ctx 512 and the 3.5 MiB room, so none of it goes
    // to the host. Against the KV at n_ctx 512 alone both layers would.
    const size_t exact = 2 * dense_bytes + 2 * kv_at_512 + 2 * kv_extra_layer + 2 * triplet_bytes;
    const auto   held  = ggml_sycl::compute_placement_plan(inventory(), exact, 0, kv_info(4096), nullptr, n_experts,
                                                           ggml_sycl::host_ledger_budget());
    expect_host("a held KV context room keeps the context's KV on the device", held,
                held.kv_context_reserve_bytes == 2 * kv_extra_layer && device_triplets(held) == 2, 0);

    // A room cut short, 1.75 MiB of 3.5 MiB: layer 1, the latest, goes to the host, and layer 0's 2 MiB fits the
    // 512 KiB at n_ctx 512 and the 1.75 MiB held.
    const size_t tight    = 2 * dense_bytes + 2 * kv_at_512 + kv_extra_layer;
    const auto short_room = ggml_sycl::compute_placement_plan(inventory(), tight, 0, kv_info(4096), nullptr, n_experts,
                                                              ggml_sycl::host_ledger_budget());
    expect_host("a KV context room cut short demotes the latest layer alone", short_room,
                short_room.kv_context_reserve_bytes == kv_extra_layer && device_triplets(short_room) == 0,
                kv_at_4096 + slack);

    // No context requested: the context is taken at the planning n_ctx. A budget with room for layer 0's KV and not
    // layer 1's leaves layer 1's 256 KiB on the host tier, where it stays.
    const size_t one_kv  = 2 * dense_bytes + kv_at_512;
    const auto   no_hint = ggml_sycl::compute_placement_plan(inventory(), one_kv, 0, kv_info(0), nullptr, n_experts,
                                                             ggml_sycl::host_ledger_budget());
    expect_host("with no context requested the planning n_ctx's host-tier KV is the context's", no_hint,
                no_hint.get_kv_device(0) == 0 && no_hint.get_kv_device(1) == -1, kv_at_512 + slack);

    // A room refused by cost with VRAM left over: (b)'s 1% fill refuses both rooms, and the budget holds all eight
    // triplets and 1.5 MiB more, which is less than one 1.75 MiB room, so no room is held for free either
    // (llama.cpp-idar). Layer 1 goes to the host, and layer 0's 2 MiB fits the 512 KiB at n_ctx 512 and that 1.5 MiB;
    // counted against the KV and the room alone (512 KiB), both layers would go.
    const size_t left_over = 2 * dense_bytes + 2 * kv_at_512 + 8 * triplet_bytes + kv_at_4096 - 2 * kv_at_512;
    const auto   refused   = ggml_sycl::compute_placement_plan(inventory(), left_over, 0, moe(4096, 1.0, 1), nullptr,
                                                               n_experts, ggml_sycl::host_ledger_budget());
    expect_host("a refused KV context room leaves the context the VRAM the plan leaves free", refused,
                refused.kv_context_reserve_bytes == 0 && device_triplets(refused) == 8, kv_at_4096 + slack);

    // The same refusal with room for both rooms, and a gather-only table of one room's size that is placed after them
    // and before the experts (llama.cpp-c6g7). One room is held for free. The second would send the experts whose
    // bytes the table then takes to the host.
    std::vector<ggml_sycl::placement_tensor_info> with_table;
    for (const auto & [name, bytes] : inventory()) {
        with_table.push_back(ggml_sycl::placement_tensor_info(name, bytes));
    }
    with_table.push_back(ggml_sycl::placement_tensor_info("token_embd.weight", full_room));
    with_table.back().get_rows_only = true;
    const size_t two_rooms          = 2 * dense_bytes + 2 * kv_at_512 + 8 * triplet_bytes + 2 * full_room;
    const auto   table       = ggml_sycl::compute_placement_plan(with_table, two_rooms, 0, moe(4096, 1.0, 1), nullptr,
                                                                 n_experts, ggml_sycl::host_ledger_budget());
    const auto * table_entry = table.find_dense_entry("token_embd.weight");
    expect_host("a KV context room held for free leaves a gather-only table and every expert the device", table,
                table.kv_context_reserve_bytes == full_room && device_triplets(table) == 8 && table_entry != nullptr &&
                    table_entry->on_device,
                kv_at_4096 + slack);

    // SWA layers are demoted after the full-attention ones: (f)'s plan refuses both rooms and its five triplets fill
    // the budget. The context's 2 MiB + 768 KiB does not fit the 512 KiB at n_ctx 512, so layer 1 (FULL) goes first
    // and then layer 0 (SWA), which a fit that keeps SWA layers would leave on the device.
    ggml_sycl::placement_kv_info capped_kv = swa_then_full(4096, 100.0, n_experts);
    capped_kv.host_attn_gbps               = 80.0;
    const size_t mixed_budget              = 2 * dense_bytes + 2 * kv_at_512 + swa_room + full_room + 2 * triplet_bytes;
    const auto   capped = ggml_sycl::compute_placement_plan(inventory(), mixed_budget, 0, capped_kv, nullptr, n_experts,
                                                            ggml_sycl::host_ledger_budget());
    expect_host("the context's SWA layer is demoted after its full-attention layer", capped,
                capped.kv_context_reserve_bytes == 0 && device_triplets(capped) == 5,
                kv_at_4096 + 1536 * cell_bytes + 2 * slack);

    // A layer whose dense weights the inventory leaves out: a host layer's dense tensors are on a CPU buffer type,
    // which the late inventory drops, so only its experts reach the plan and it places no KV for that slot. The
    // runtime still creates that slot's KV, on the host tier. Layer 0 has its experts alone; layer 1's KV, its whole
    // room and every triplet fill the budget, so layer 1's context stays on the device and layer 0's is the host's.
    std::vector<std::pair<std::string, size_t>> experts_only;
    for (const auto & item : inventory()) {
        if (item.first != "blk.0.attn_q.weight") {
            experts_only.push_back(item);
        }
    }
    const size_t one_dense = dense_bytes + kv_at_512 + kv_extra_layer + 8 * triplet_bytes;
    const auto   no_dense  = ggml_sycl::compute_placement_plan(experts_only, one_dense, 0, kv_info(4096), nullptr,
                                                               n_experts, ggml_sycl::host_ledger_budget());
    expect_host(
        "a layer the plan placed no KV for, its dense weights not in the inventory, has its context KV on "
        "the host",
        no_dense,
        no_dense.kv_device.count(0) == 0 && no_dense.get_kv_device(1) == 0 &&
            no_dense.kv_context_reserve_bytes == kv_extra_layer && device_triplets(no_dense) == 8,
        kv_at_4096 + slack);
    return ok;
}

// A lazy STORAGE table's cache leaves the context's host-tier KV its room (llama.cpp-fqis). The cache takes the
// yieldable share of what the budget and P3 leave above the tables' floors, less that KV, so the plan and the KV keep
// the budget's reserve together. (b)'s plan: a 1% fill refuses both rooms, so the context at n_ctx 4096 has both
// layers on the host, 2 x (2 MiB + 6 MiB). The table is 128 GiB at 4 KiB a row, which no budget here holds whole, so
// it is STORAGE. The control asks for no context and has no host-tier KV, so its cache takes that room too.
static bool run_kv_context_host_bytes_lazy_storage_share_test() {
    using namespace kv_cost_case;
    constexpr size_t gib      = size_t(1) << 30;
    constexpr size_t host     = 16 * gib;
    constexpr size_t mem_pre  = 256 * gib;
    constexpr size_t reserve  = 2 * gib;  // host_reserve's floor, above 1% of the budget
    constexpr size_t row_size = 4096;
    const size_t     kv_host  = 2 * (kv_at_4096 + ggml_sycl::kv_host_alloc_slack_per_layer);

    // A ring-less pin: the table is STORAGE-eligible and the block ring is charged at its mapped need.
    const ggml_sycl::lazy_test_coverage_pin pin = ggml_sycl::ggml_sycl_test_make_coverage_pin(0);
    ggml_sycl::placement_lazy_table_info    table;
    table.name           = "blk.0.context_lazy_table";
    table.type           = GGML_TYPE_F32;
    table.ne[0]          = static_cast<int64_t>(row_size / sizeof(float));
    table.ne[1]          = static_cast<int64_t>(128 * gib / row_size);
    table.ne[2]          = 1;
    table.ne[3]          = 1;
    table.row_size       = row_size;
    table.rows_per_token = 1;
    table.consumer_layer = 0;
    table.table_bytes    = 128 * gib;

    const auto plan_of = [&](uint32_t n_ctx_context) {
        ggml_sycl::placement_kv_info kv = moe(n_ctx_context, 1.0, 1);
        kv.host_mem_available_pre       = mem_pre;
        kv.lazy_tables.push_back(table);
        return ggml_sycl::compute_placement_plan(inventory(), budget, 0, kv, nullptr, n_experts, host, pin.pin());
    };
    const auto context = plan_of(4096);
    const auto none    = plan_of(0);

    const auto storage = [](const ggml_sycl::placement_plan & p) {
        return p.lazy_tables.size() == 1 && p.lazy_refusal.empty() &&
               p.lazy_tables[0].residency == ggml_sycl::lazy_residency::STORAGE &&
               p.lazy_tables[0].cache_slots > p.lazy_tables[0].cache_floor_slots;
    };
    if (!storage(context) || !storage(none) || context.kv_context_host_bytes != kv_host ||
        none.kv_context_host_bytes != 0) {
        printf(
            "FAIL: lazy share and host-tier KV: vacuous fixture: refusals '%s'/'%s', host-tier KV %zu/%zu (want one "
            "STORAGE table above its floor in each plan, and %zu/0)\n",
            context.lazy_refusal.c_str(), none.lazy_refusal.c_str(), context.kv_context_host_bytes,
            none.kv_context_host_bytes, kv_host);
        return false;
    }
    bool ok = true;
    // The positive control: with no host-tier KV the cache fills the room that KV would need.
    if (none.host_planned_bytes + kv_host + reserve <= host) {
        printf(
            "FAIL: lazy share and host-tier KV: the control's cache leaves %zu bytes of the budget's room, the KV's "
            "%zu fit in it, so the case shows nothing\n",
            host - reserve - none.host_planned_bytes, kv_host);
        ok = false;
    }
    if (context.host_planned_bytes + context.kv_context_host_bytes + reserve > host) {
        printf(
            "FAIL: lazy share and host-tier KV: the cache takes the context's room: host plan %zu + host-tier KV %zu "
            "+ reserve %zu > budget %zu (cache %zu slots, %zu with no context)\n",
            context.host_planned_bytes, context.kv_context_host_bytes, reserve, host,
            context.lazy_tables[0].cache_slots, none.lazy_tables[0].cache_slots);
        ok = false;
    }
    if (ok) {
        printf(
            "PASS: a lazy STORAGE table's cache leaves the context's host-tier KV its room: host plan %zu + KV %zu "
            "keeps the reserve of the %zu budget (%zu with no context)\n",
            context.host_planned_bytes, context.kv_context_host_bytes, host, none.host_planned_bytes);
    }
    return ok;
}

// Saves an environment variable for a scope and restores it, or unsets it, when the scope ends, so a case that sets
// GGML_SYCL_VRAM_BUDGET_PCT or GGML_SYCL_MOE_PIN_HOST_EXPERTS cannot leak it into any other test in this binary, nor
// clobber a value the shell exported (main() later does its own unconditional setenv(..., 0) for
// run_layout_choice_test(), which must still see an accurate "already set?" signal).
namespace {
struct env_var_scope_guard {
    std::string name;
    bool        had_value;
    std::string prior_value;

    explicit env_var_scope_guard(const char * env_name) : name(env_name) {
        const char * existing = std::getenv(env_name);
        had_value             = existing != nullptr;
        if (had_value) {
            prior_value = existing;
        }
    }

    // An RAII env-var restore guard that could be copied would double-restore (or leak, if moved-from and the
    // moved-from copy's destructor still ran) -- this guard is used only as a single stack-local per test block, never
    // needs to be copied or moved, so forbid both explicitly rather than leaving it to accident.
    env_var_scope_guard(const env_var_scope_guard &)             = delete;
    env_var_scope_guard & operator=(const env_var_scope_guard &) = delete;
    env_var_scope_guard(env_var_scope_guard &&)                  = delete;
    env_var_scope_guard & operator=(env_var_scope_guard &&)      = delete;

    ~env_var_scope_guard() {
        if (had_value) {
            setenv(name.c_str(), prior_value.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};
}  // namespace

// The prompt phase's window ring reserves its slots in the WEIGHT zone, which the routed experts fill at default
// placement. The planner holds the ring's bytes there before it packs the experts, so the first reserve finds them
// and the expert loan is only the fallback. The synthetic model has two layers of Q4_0 gate/up/down experts, 32
// experts each, every matrix 256 x 128: 18432 bytes, a whole number of the ring's 256-byte slot alignment. The
// executor's planned f16 weight slot holds six f16 experts, so a phase holds three (its two-buffer rule), and the ring
// is two regions of three slots: two triplets' bytes.
namespace ring_room_case {
constexpr int      n_exps       = 32;
constexpr int      n_triplets   = 2 * n_exps;
constexpr int      ncols        = 256;
constexpr int      nrows        = 128;
constexpr size_t   matrix_bytes = 18432;  // ggml_row_size(Q4_0, 256) * 128 = 144 * 128
constexpr size_t   f16_expert   = static_cast<size_t>(ncols) * nrows * 2;
constexpr size_t   weight_slot  = 6 * f16_expert;
constexpr size_t   ring_bytes   = 2 * 3 * matrix_bytes;
constexpr uint64_t q4_0_bit     = uint64_t(1) << GGML_TYPE_Q4_0;
// Dense weights and their KV at the planner's n_ctx, as kv_order_case plans them; no context room is requested.
constexpr size_t   base         = 2 * kv_order_case::dense_bytes + 2 * kv_order_case::kv_at_512;

// One routed-expert tensor of the inventory: `experts` matrices of ne0 x ne1 in `type`, sized by its rows.
static ggml_sycl::placement_tensor_info expert_tensor(const std::string & name,
                                                      ggml_type           type,
                                                      int64_t             ne0,
                                                      int64_t             ne1,
                                                      int                 experts) {
    ggml_sycl::placement_tensor_info tensor(name, 0);
    tensor.type  = type;
    tensor.ne[0] = ne0;
    tensor.ne[1] = ne1;
    tensor.ne[2] = experts;
    tensor.ne[3] = 1;
    tensor.size  = ggml_row_size(type, ne0) * static_cast<size_t>(ne1) * experts;
    return tensor;
}

static std::vector<ggml_sycl::placement_tensor_info> inventory() {
    std::vector<ggml_sycl::placement_tensor_info> inv;
    for (int l = 0; l < 2; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        inv.push_back(ggml_sycl::placement_tensor_info(blk + "attn_q.weight", kv_order_case::dense_bytes));
        for (const char * role : { "gate", "up", "down" }) {
            inv.push_back(expert_tensor(blk + "ffn_" + role + "_exps.weight", GGML_TYPE_Q4_0, ncols, nrows, n_exps));
        }
    }
    return inv;
}

static ggml_sycl::placement_kv_info kv_info(uint64_t staged_types, size_t group_cap) {
    ggml_sycl::placement_kv_info kv = kv_order_case::kv_info(0);
    kv.moe_stream_staged_types      = staged_types;
    kv.moe_stream_group_cap         = group_cap;
    return kv;
}

static ggml_sycl::placement_plan plan_for(size_t budget, uint64_t staged_types, size_t group_cap = 0) {
    return ggml_sycl::compute_placement_plan(inventory(), budget, 0, kv_info(staged_types, group_cap), nullptr, n_exps,
                                             ggml_sycl::host_ledger_budget());
}

static size_t device_triplets(const ggml_sycl::placement_plan & plan) {
    size_t n = 0;
    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < n_exps; ++e) {
            const auto gate = plan.lookup_expert_placement(l, e, ggml_sycl::expert_tensor_role::GATE);
            const auto up   = plan.lookup_expert_placement(l, e, ggml_sycl::expert_tensor_role::UP);
            const auto down = plan.lookup_expert_placement(l, e, ggml_sycl::expert_tensor_role::DOWN);
            n += gate.found() && up.found() && down.found() && gate.on_device && up.on_device && down.on_device;
        }
    }
    return n;
}

// What one device triplet charges the budget: the device layout's bytes, rounded as the planner charges them. Read
// from a plan that put layer 0's expert 0 on the device.
static size_t triplet_charge(const ggml_sycl::placement_plan & plan) {
    size_t charge = 0;
    for (const auto & e : plan.entries) {
        if (e.layer_id == 0 && e.expert_id == 0 && e.on_device) {
            charge += e.vram_charge_size;
        }
    }
    return charge;
}

// The test's own claims hook: a (layer, role) is claimed when its type's bit is in the mask, read from the plan's
// entries. It is written here, not borrowed from the planner, so the ring the case expects comes from the shared
// geometry function and the mask alone.
struct claims_ctx {
    const ggml_sycl::placement_plan * plan;
    uint64_t                          staged_types;
};

static bool claims_by_type(void * graph_ctx, int layer, ggml_sycl::expert_tensor_role role) {
    const auto * ctx = static_cast<const claims_ctx *>(graph_ctx);
    for (const auto & e : ctx->plan->entries) {
        if (e.layer_id == layer && e.expert_id >= 0 && e.expert_role == role) {
            return e.type >= 0 && e.type < 64 && ((ctx->staged_types >> e.type) & 1) != 0;
        }
    }
    return false;
}

// The ring the prompt phase would reserve for `plan` on device 0, sized by moe_stream_plan_ring_geometry, the function
// the phase and the auto-ubatch fit size it with, under this case's planned weight slot and no loan.
static ggml_sycl::moe_stream_ring_geometry ring_of(const ggml_sycl::placement_plan & plan,
                                                   uint64_t                          staged_types,
                                                   size_t                            group_cap,
                                                   size_t                            slot_bytes = weight_slot) {
    claims_ctx                         ctx{ &plan, staged_types };
    ggml_sycl::moe_stream_window_hints hints;
    hints.weight_slot_bytes = slot_bytes;
    hints.group_cap         = group_cap;
    hints.lent_bytes        = 0;
    return ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, &ctx, claims_by_type, hints);
}

static size_t left_over(size_t budget, const ggml_sycl::placement_plan & plan) {
    const size_t placed = plan.weight_vram_bytes + plan.kv_vram_bytes + plan.kv_context_reserve_bytes;
    return budget > placed ? budget - placed : 0;
}

// What one device triplet adds to the bytes the ring's cap reads (the resident entries' dst_size), read like
// triplet_charge from a plan that put layer 0's expert 0 on the device.
static size_t triplet_dst(const ggml_sycl::placement_plan & plan) {
    size_t dst = 0;
    for (const auto & e : plan.entries) {
        if (e.layer_id == 0 && e.expert_id == 0 && e.on_device) {
            dst += e.dst_size;
        }
    }
    return dst;
}

struct backing_count {
    size_t host         = 0;  // host-planned routed-expert entries
    size_t host_pinned  = 0;  // of those, PINNED
    size_t host_src     = 0;  // their src_size sum
    size_t device_other = 0;  // device-planned routed-expert entries that are not FILE_MAPPED
};

static backing_count count_backings(const ggml_sycl::placement_plan & plan) {
    backing_count c;
    for (const auto & e : plan.entries) {
        if (e.expert_id < 0) {
            continue;
        }
        if (e.on_device) {
            c.device_other += e.host_backing != ggml_sycl::placement_host_backing::FILE_MAPPED;
            continue;
        }
        c.host++;
        c.host_src += e.src_size;
        c.host_pinned += e.host_backing == ggml_sycl::placement_host_backing::PINNED;
    }
    return c;
}

// A load of `inv` that maps files, as the loader's staging proc reports it: the one place a case's mapping loads set
// the load's flags, whatever the inventory, so a new intake flag reaches every such case.
static ggml_sycl::placement_plan plan_mapping_of(const std::vector<ggml_sycl::placement_tensor_info> & inv,
                                                 int                                                   experts,
                                                 ggml_sycl::placement_kv_info                          kv,
                                                 size_t                                                budget,
                                                 size_t                                                host_budget) {
    kv.load_maps_files = true;
    return ggml_sycl::compute_placement_plan(inv, budget, 0, kv, nullptr, experts, host_budget);
}

// A mapping load of the Q4_0 inventory.
static ggml_sycl::placement_plan plan_mapping(size_t   budget,
                                              size_t   host_budget,
                                              uint64_t staged_types = q4_0_bit,
                                              bool     locks        = false) {
    ggml_sycl::placement_kv_info kv = kv_info(staged_types, 0);
    kv.load_locks_files             = locks;
    return plan_mapping_of(inventory(), n_exps, kv, budget, host_budget);
}

// The planner's line when its routed host experts go back to the mapping. With its tag: a spread plan's swap headroom
// line says "the routed host experts stay mapped" too, as the reason it holds none, and is not this line.
constexpr const char * stay_mapped_line = "[PLACEMENT] routed host experts stay mapped";

// The planner's line when the plan it keeps and the host-tier KV of the context the model opens with exceed the host
// budget, so creating that context will be refused (llama.cpp-fqis).
constexpr const char * kv_shortfall_line = "[PLACEMENT] creating the context at n_ctx=";

// Counts the log lines that carry `needle` while it lives, and keeps them, so a case can read the figures they print.
// It passes every line on to the callback it replaced, which it puts back when the scope ends.
struct log_line_counter {
    const char *             needle;
    size_t                   count   = 0;
    ggml_log_callback        prev_cb = nullptr;
    void *                   prev_ud = nullptr;
    std::vector<std::string> lines;

    explicit log_line_counter(const char * text) : needle(text) {
        ggml_log_get(&prev_cb, &prev_ud);
        ggml_log_set(on_log, this);
    }

    log_line_counter(const log_line_counter &)             = delete;
    log_line_counter & operator=(const log_line_counter &) = delete;

    ~log_line_counter() { ggml_log_set(prev_cb, prev_ud); }

    static void on_log(ggml_log_level level, const char * text, void * user) {
        auto * self = static_cast<log_line_counter *>(user);
        if (text != nullptr && std::strstr(text, self->needle) != nullptr) {
            self->count++;
            self->lines.emplace_back(text);
        }
        if (self->prev_cb != nullptr) {
            self->prev_cb(level, text, self->prev_ud);
        }
    }
};

// Inkling Task 29g (llama.cpp-zocr): a fused NVFP4 inventory (Inkling 2 Mini's shape, scaled down): per expert a
// gate_up of 256 x 256 (36,864 AOS bytes) and a down of 128 x 256 (18,432), 64 experts in each of two layers. NVFP4's
// WOQ unit is the largest expert's planes: align256(256 x 128) + align256(16 x 256 x 2) = 32,768 + 8,192 = 40,960, so
// a slot of 6 units gives G = 3. The f16 unit (131,072) would fit 1 (G = 1); a ring of DOWN alone would have
// 18,432-byte slots. The byte figures are written out, not derived from the planner's helpers, so they stay an
// independent oracle. The weight slot is 6 WOQ units because 6 is the slot-to-unit multiple that gives G = 3 (two
// buffers of three experts).
constexpr int      nvfp4_exps         = 64;
constexpr int64_t  nvfp4_ncols        = 256;                   // gate_up's columns and down's rows: the model width
constexpr int64_t  nvfp4_down_ncols   = 128;                   // down's columns: one expert's FFN width
constexpr int64_t  nvfp4_gate_up_rows = 2 * nvfp4_down_ncols;  // gate and up fused
constexpr size_t   nvfp4_gate_up      = 36864;                 // one expert's gate_up, AOS: 144 bytes x 256 rows
constexpr size_t   nvfp4_woq_unit     = 40960;
constexpr size_t   nvfp4_weight_slot  = 6 * nvfp4_woq_unit;
constexpr uint64_t nvfp4_bit          = uint64_t(1) << GGML_TYPE_NVFP4;

static std::vector<ggml_sycl::placement_tensor_info> nvfp4_inventory() {
    std::vector<ggml_sycl::placement_tensor_info> inv;
    for (int l = 0; l < 2; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        inv.push_back(ggml_sycl::placement_tensor_info(blk + "attn_q.weight", kv_order_case::dense_bytes));
        inv.push_back(expert_tensor(blk + "ffn_gate_up_exps.weight", GGML_TYPE_NVFP4, nvfp4_ncols, nvfp4_gate_up_rows,
                                    nvfp4_exps));
        inv.push_back(
            expert_tensor(blk + "ffn_down_exps.weight", GGML_TYPE_NVFP4, nvfp4_down_ncols, nvfp4_ncols, nvfp4_exps));
    }
    return inv;
}

// A mapping load of the fused NVFP4 inventory. `nvfp4_woq` is the flag the backend's kv intake fills
// (placement_kv_info::moe_stream_nvfp4_woq): without it the planner sizes the window by the f16 unit.
static ggml_sycl::placement_plan nvfp4_plan_mapping(size_t budget, size_t host_budget, bool nvfp4_woq) {
    ggml_sycl::placement_kv_info kv = kv_info(nvfp4_bit, 0);
    kv.moe_stream_nvfp4_woq         = nvfp4_woq;
    return plan_mapping_of(nvfp4_inventory(), nvfp4_exps, kv, budget, host_budget);
}

// The ring the prompt phase would reserve for a plan of the NVFP4 inventory on device 0, with the WOQ arm on or off,
// and the index it was sized over.
static ggml_sycl::moe_stream_ring_geometry nvfp4_ring_of(const ggml_sycl::placement_plan &  plan,
                                                         bool                               nvfp4_woq,
                                                         ggml_sycl::moe_stream_plan_index * idx) {
    claims_ctx                         ctx{ &plan, nvfp4_bit };
    ggml_sycl::moe_stream_window_hints hints;
    hints.weight_slot_bytes = nvfp4_weight_slot;
    hints.nvfp4_woq         = nvfp4_woq;
    return ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, &ctx, claims_by_type, hints, idx);
}
}  // namespace ring_room_case

// A budget whose experts fill the zone exactly (40 of 64 triplets) without the room: the planner holds the window
// ring's bytes before the experts, the zone keeps exactly those bytes unfilled (to the pack's granularity, one
// triplet), the plan counts them, and they survive the runtime transaction's KV re-derivation.
static bool run_moe_stream_ring_room_before_experts_test() {
    using namespace ring_room_case;
    bool ok = true;
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, weight_slot, 0, 0, 1);

    // Every expert fits: no expert is on the host, so no ring is reserved and no room is held.
    const auto   roomy  = plan_for(base + 2 * static_cast<size_t>(n_triplets) * ring_bytes, q4_0_bit);
    const size_t charge = triplet_charge(roomy);
    if (charge == 0 || device_triplets(roomy) != n_triplets || roomy.moe_stream_ring_reserve_bytes != 0) {
        printf("FAIL: a budget every expert fits holds no ring room: %zu device triplets of %d, room %zu, charge %zu\n",
               device_triplets(roomy), n_triplets, roomy.moe_stream_ring_reserve_bytes, charge);
        ok = false;
    }

    const size_t budget = base + 40 * charge;
    // Nothing staged (mask 0): no ring, so no room, and the experts fill the zone.
    const auto   none   = plan_for(budget, 0);
    if (none.moe_stream_ring_reserve_bytes != 0 || device_triplets(none) != 40 || left_over(budget, none) != 0) {
        printf(
            "FAIL: with no staged type the planner holds no ring room: room %zu, %zu device triplets (want 40), "
            "%zu bytes left (want 0)\n",
            none.moe_stream_ring_reserve_bytes, device_triplets(none), left_over(budget, none));
        ok = false;
    }

    const auto                                plan = plan_for(budget, q4_0_bit);
    const ggml_sycl::moe_stream_ring_geometry ring = ring_of(plan, q4_0_bit, 0);
    const size_t                              left = left_over(budget, plan);
    if (plan.moe_stream_ring_reserve_bytes != ring_bytes || ring.bytes != ring_bytes) {
        printf(
            "FAIL: the planner must hold the window ring's %zu bytes (2 x 3 slots x %zu): held %zu, and the plan's "
            "own ring is %zu bytes\n",
            ring_bytes, matrix_bytes, plan.moe_stream_ring_reserve_bytes, ring.bytes);
        ok = false;
    }
    if (left < plan.moe_stream_ring_reserve_bytes || left - plan.moe_stream_ring_reserve_bytes >= charge ||
        device_triplets(plan) >= 40) {
        printf(
            "FAIL: the experts must leave exactly the ring's room unfilled: %zu bytes left for a %zu-byte room "
            "(one triplet charges %zu), %zu device triplets (40 without the room)\n",
            left, plan.moe_stream_ring_reserve_bytes, charge, device_triplets(plan));
        ok = false;
    }
    if (plan.vram_bytes != plan.weight_vram_bytes + plan.kv_vram_bytes + plan.kv_context_reserve_bytes +
                               plan.moe_stream_ring_reserve_bytes) {
        printf(
            "FAIL: the ring's room must count in the plan's device bytes: vram=%zu weights=%zu kv=%zu kv room=%zu "
            "ring room=%zu\n",
            plan.vram_bytes, plan.weight_vram_bytes, plan.kv_vram_bytes, plan.kv_context_reserve_bytes,
            plan.moe_stream_ring_reserve_bytes);
        ok = false;
    }
    ggml_sycl::placement_plan runtime = plan;
    runtime.refresh_kv_byte_totals();
    if (runtime.vram_bytes != runtime.weight_vram_bytes + runtime.kv_vram_bytes + plan.moe_stream_ring_reserve_bytes ||
        runtime.moe_stream_ring_reserve_bytes != plan.moe_stream_ring_reserve_bytes) {
        printf(
            "FAIL: the runtime KV re-derivation must keep the ring's room in the device bytes: vram=%zu "
            "weights=%zu kv=%zu room=%zu\n",
            runtime.vram_bytes, runtime.weight_vram_bytes, runtime.kv_vram_bytes,
            runtime.moe_stream_ring_reserve_bytes);
        ok = false;
    }

    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, 0, 0, 0, 0);
    if (ok) {
        printf("PASS: the planner holds the window ring's room in the WEIGHT zone before the routed experts\n");
    }
    return ok;
}

// Checks every routed-expert entry of `plan` placed on the device (or, with `on_device` false, on the host): each must
// be AOS, keep the unpadded `dst_size` and charge the staged `block`. It counts every mismatch rather than stopping at
// the first, prints one line for them, and fails when there is no such entry, so it cannot pass on an empty set.
static bool expert_charges_are_staged_blocks(const ggml_sycl::placement_plan & plan,
                                             bool                              on_device,
                                             size_t                            dst_size,
                                             size_t                            block,
                                             const char *                      what) {
    size_t                             checked = 0;
    size_t                             wrong   = 0;
    const ggml_sycl::placement_entry * first   = nullptr;
    for (const auto & e : plan.entries) {
        if (e.expert_id < 0 || e.on_device != on_device) {
            continue;
        }
        checked++;
        if (e.layout == GGML_LAYOUT_AOS && e.dst_size == dst_size && e.vram_charge_size == block) {
            continue;
        }
        if (wrong++ == 0) {
            first = &e;
        }
    }
    if (checked == 0) {
        printf("FAIL: %s: the plan has no such expert entry to check\n", what);
        return false;
    }
    if (first != nullptr) {
        printf(
            "FAIL: %s: an AOS expert must charge its staged block and keep its unpadded dst_size: %zu of %zu wrong, "
            "first %s expert %d layout %d dst_size %zu (want %zu) charge %zu (want %zu)\n",
            what, wrong, checked, first->name.c_str(), first->expert_id, (int) first->layout, first->dst_size, dst_size,
            first->vram_charge_size, block);
        return false;
    }
    return true;
}

// A routed expert on the device costs the WEIGHT zone what direct staging allocates for it. The case's Q4_0 experts
// have 256 columns, so staging completes each one's last row to 512 columns (MATRIX_ROW_PADDING): 256 more columns of
// Q4_0, 144 bytes, and the zone rounds the 18576-byte request to its 256-byte grain, 18688. The entry's dst_size stays
// the unpadded 18432 bytes, the size loans and refills read. With the ring's room held, the blocks staging allocates
// for the device experts and the ring's slots both fit what the budget leaves after the dense weights and their KV.
static bool run_expert_charge_is_staged_bytes_test() {
    using namespace ring_room_case;
    bool ok = true;
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, weight_slot, 0, 0, 1);

    // The stager's rule, written here and not read from the planner.
    const size_t tail   = ggml_row_size(GGML_TYPE_Q4_0, 512 - ncols % 512);
    const size_t staged = matrix_bytes + tail;
    const size_t block  = (staged + 255) / 256 * 256;
    if (tail != 144 || block != 18688) {
        printf("FAIL: the case's staged expert must be 18432 + 144 bytes in an 18688-byte block: tail %zu, block %zu\n",
               tail, block);
        ok = false;
    }

    const auto roomy   = plan_for(base + 2 * static_cast<size_t>(n_triplets) * ring_bytes, q4_0_bit);
    size_t     checked = 0;
    size_t     wrong   = 0;
    for (const auto & e : roomy.entries) {
        if (e.expert_id < 0 || !e.on_device) {
            continue;
        }
        checked++;
        if (e.layout == GGML_LAYOUT_AOS && e.dst_size == matrix_bytes && e.vram_charge_size == block) {
            continue;
        }
        if (wrong++ == 0) {
            printf(
                "FAIL: a device AOS expert must charge its staged block and keep its unpadded dst_size: %s expert %d "
                "layout %d dst_size %zu (want %zu) charge %zu (want %zu)\n",
                e.name.c_str(), e.expert_id, (int) e.layout, e.dst_size, matrix_bytes, e.vram_charge_size, block);
        }
        ok = false;
    }
    if (checked != 3 * static_cast<size_t>(n_triplets)) {
        printf("FAIL: a budget every expert fits puts all %d expert matrices on the device: %zu\n", 3 * n_triplets,
               checked);
        ok = false;
    }

    const size_t charge = triplet_charge(roomy);
    const size_t budget = base + 40 * charge;
    const auto   plan   = plan_for(budget, q4_0_bit);
    const size_t blocks = 3 * device_triplets(plan) * block;
    if (plan.moe_stream_ring_reserve_bytes != ring_bytes || device_triplets(plan) == 0 ||
        base + blocks + ring_bytes > budget) {
        printf(
            "FAIL: the staged experts and the ring's slots must fit the budget: %zu device triplets stage %zu bytes, "
            "the ring holds %zu (want %zu), dense and KV take %zu, the budget is %zu\n",
            device_triplets(plan), blocks, plan.moe_stream_ring_reserve_bytes, ring_bytes, base, budget);
        ok = false;
    }
    // The experts that budget leaves on the host carry the same charge: a later move to the device charges what the
    // entry says.
    ok = expert_charges_are_staged_blocks(plan, false, matrix_bytes, block, "single device, host experts") && ok;

    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, 0, 0, 0, 0);
    if (ok) {
        printf(
            "PASS: a device AOS expert charges the WEIGHT zone its staged block, so the ring's room is really there\n");
    }
    return ok;
}

// The multi-device planner charges an AOS expert its staged block too, on a device and on the host. One layer of
// gate/up/down experts, four of each, every matrix 256 x 128 in a type whose 256-column row takes 144 bytes, so each
// is 18432 bytes and staging adds the same 144-byte tail as above. Two devices, so the planner takes its multi-device
// path; the second is too small for one expert, so every device expert lands on the first.
//
// Q4_K: the multi-device common layout is AOS (the secondary executor takes SOA only for MXFP4, Q4_0 and Q6_K), and
// the primary's own layout for it is AOS as well, so the entries keep the layout the entry builder gave them and its
// charge is the one checked. Q4_0: the common layout is SOA, and the per-target pass moves every expert to the
// primary's AOS, on the device and on the host, so the charge checked is the one that pass sets. An entry left SOA
// fails the layout check, which proves the pass ran.
namespace staged_charge_case {
constexpr int    n_exps       = 4;
constexpr int    ncols        = 256;
constexpr int    nrows        = 128;
constexpr size_t matrix_bytes = 18432;        // 144 bytes per 256-column row of Q4_K or Q4_0, times 128 rows
constexpr size_t mib          = 1024u * 1024u;
constexpr size_t tiny         = 16u * 1024u;  // less than one expert

static std::vector<ggml_sycl::placement_tensor_info> inventory(ggml_type type) {
    std::vector<ggml_sycl::placement_tensor_info> inv;
    for (const char * role : { "gate", "up", "down" }) {
        ggml_sycl::placement_tensor_info tensor(std::string("blk.0.ffn_") + role + "_exps.weight", 0);
        tensor.type  = type;
        tensor.ne[0] = ncols;
        tensor.ne[1] = nrows;
        tensor.ne[2] = n_exps;
        tensor.ne[3] = 1;
        tensor.size  = ggml_row_size(type, ncols) * static_cast<size_t>(nrows) * n_exps;
        inv.push_back(tensor);
    }
    return inv;
}

static ggml_sycl::placement_plan plan_for(ggml_type type, size_t primary_budget) {
    const std::vector<ggml_sycl::device_budget> devices = {
        { 0, primary_budget, primary_budget, 1.0, true },
        { 1, tiny,           tiny,           1.0, true },
    };
    ggml_sycl::placement_kv_info kv_info{};
    kv_info.n_ubatch = 512;
    return ggml_sycl::compute_multi_device_plan(devices, inventory(type), 1, ggml_sycl::multi_gpu_mode::EXPERT, kv_info,
                                                nullptr, n_exps, ggml_sycl::host_ledger_budget());
}
}  // namespace staged_charge_case

static bool run_multi_device_expert_charge_is_staged_bytes_test() {
    using namespace staged_charge_case;
    bool ok = true;

    // The stager's rule, written here and not read from the planner: 256 more columns complete the row to 512.
    const size_t tail_q4_k = ggml_row_size(GGML_TYPE_Q4_K, 512 - ncols % 512);
    const size_t tail_q4_0 = ggml_row_size(GGML_TYPE_Q4_0, 512 - ncols % 512);
    const size_t block     = (matrix_bytes + tail_q4_k + 255) / 256 * 256;
    if (ggml_row_size(GGML_TYPE_Q4_K, ncols) * nrows != matrix_bytes ||
        ggml_row_size(GGML_TYPE_Q4_0, ncols) * nrows != matrix_bytes || tail_q4_k != 144 || tail_q4_0 != 144 ||
        block != 18688) {
        printf(
            "FAIL: multi device: the case's experts must be 18432 + 144 bytes in an 18688-byte block: tail Q4_K %zu, "
            "tail Q4_0 %zu, block %zu\n",
            tail_q4_k, tail_q4_0, block);
        ok = false;
    }

    ok = expert_charges_are_staged_blocks(plan_for(GGML_TYPE_Q4_K, 64 * mib), true, matrix_bytes, block,
                                          "multi device Q4_K, device experts") &&
         ok;
    ok = expert_charges_are_staged_blocks(plan_for(GGML_TYPE_Q4_K, tiny), false, matrix_bytes, block,
                                          "multi device Q4_K, host experts") &&
         ok;
    ok = expert_charges_are_staged_blocks(plan_for(GGML_TYPE_Q4_0, 64 * mib), true, matrix_bytes, block,
                                          "multi device Q4_0, device experts") &&
         ok;
    ok = expert_charges_are_staged_blocks(plan_for(GGML_TYPE_Q4_0, tiny), false, matrix_bytes, block,
                                          "multi device Q4_0, host experts") &&
         ok;

    if (ok) {
        printf("PASS: the multi-device planner charges an AOS expert its staged block, on a device and on the host\n");
    }
    return ok;
}

// A mapping load pins its routed host experts when the plan holds ring room, the host plan fits its budget and no lazy
// table refuses, all of them or none. The opt-out, a plan with no ring room, a budget the pinned plan exceeds, a lazy
// table that refuses, a locked mapping and a type nothing stages each leave them mapped.
static bool run_moe_stream_ring_pins_host_experts_test() {
    using namespace ring_room_case;
    bool ok = true;
    // The arms below that pin need the variable unset, whatever the shell exported; the guard puts it back.
    env_var_scope_guard pin_env("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
    unsetenv("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, weight_slot, 0, 0, 1);
    const size_t roomy_host = size_t(64) << 30;
    const auto   roomy      = plan_for(base + 2 * static_cast<size_t>(n_triplets) * ring_bytes, q4_0_bit);
    const size_t charge     = triplet_charge(roomy);
    const size_t budget     = base + 40 * charge;

    ggml_sycl::placement_plan off;
    {
        env_var_scope_guard off_env("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
        setenv("GGML_SYCL_MOE_PIN_HOST_EXPERTS", "0", 1);
        off = plan_mapping(budget, roomy_host);
    }
    const backing_count oc = count_backings(off);
    if (oc.host == 0 || oc.host_pinned != 0 || off.moe_stream_ring_reserve_bytes != 0 ||
        off.host_mapped_bytes != oc.host_src || off.weight_host_bytes != 0) {
        printf(
            "FAIL: the opt-out keeps the host experts mapped with no ring room: host %zu, pinned %zu, room %zu, "
            "mapped %zu (want %zu), weight %zu\n",
            oc.host, oc.host_pinned, off.moe_stream_ring_reserve_bytes, off.host_mapped_bytes, oc.host_src,
            off.weight_host_bytes);
        ok = false;
    }

    const auto          pin = plan_mapping(budget, roomy_host);
    const backing_count pc  = count_backings(pin);
    if (pin.moe_stream_ring_reserve_bytes == 0 || pc.host == 0 || pc.host_pinned != pc.host || pc.device_other != 0 ||
        pin.host_mapped_bytes != 0 || pin.weight_host_bytes != pc.host_src ||
        pin.host_planned_bytes > pin.host_budget) {
        printf(
            "FAIL: a mapping load with ring room and host budget pins every host expert: room %zu, host %zu, "
            "pinned %zu, device entries not mapped %zu, mapped %zu, weight %zu (want %zu), planned %zu of %zu\n",
            pin.moe_stream_ring_reserve_bytes, pc.host, pc.host_pinned, pc.device_other, pin.host_mapped_bytes,
            pin.weight_host_bytes, pc.host_src, pin.host_planned_bytes, pin.host_budget);
        ok = false;
    }
    if (pin.host_zone_weight_bytes < off.host_zone_weight_bytes + pc.host_src) {
        printf("FAIL: the pinned plan's WEIGHT zone holds the experts: %zu (mapped %zu), experts %zu\n",
               pin.host_zone_weight_bytes, off.host_zone_weight_bytes, pc.host_src);
        ok = false;
    }
    if (off.host_planned_bytes >= pin.host_planned_bytes) {
        printf("FAIL: the pinned plan must plan more host memory than the mapped one: pinned %zu, mapped %zu\n",
               pin.host_planned_bytes, off.host_planned_bytes);
        ok = false;
    }

    // No planned weight slot, so the planner holds no ring room: the pin made before the room was sized goes back
    // before the host zones are sized, and nothing is pinned for a ring that cannot run.
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, 0, 0, 0, 0);
    size_t                    bare_lines = 0;
    ggml_sycl::placement_plan bare;
    {
        log_line_counter lines(stay_mapped_line);
        bare       = plan_mapping(budget, roomy_host);
        bare_lines = lines.count;
    }
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, weight_slot, 0, 0, 1);
    const backing_count rc = count_backings(bare);
    if (rc.host == 0 || rc.host_pinned != 0 || bare.moe_stream_ring_reserve_bytes != 0 || bare.weight_host_bytes != 0 ||
        bare.host_mapped_bytes != rc.host_src || bare.dma_staging_pool_bytes != 0 || bare_lines != 1) {
        printf(
            "FAIL: a plan with no ring room leaves the experts mapped: host %zu, pinned %zu, room %zu, weight %zu, "
            "mapped %zu (want %zu), DMA pool %zu, stay-mapped lines %zu (want 1)\n",
            rc.host, rc.host_pinned, bare.moe_stream_ring_reserve_bytes, bare.weight_host_bytes, bare.host_mapped_bytes,
            rc.host_src, bare.dma_staging_pool_bytes, bare_lines);
        ok = false;
    }

    // Every expert fits on the device, so no ring room is held and nothing goes back to the mapping: the pin leaves
    // no device entry PINNED, and the stay-mapped line, which reports host experts moved back, does not print.
    const size_t              roomy_budget = base + 2 * static_cast<size_t>(n_triplets) * ring_bytes;
    size_t                    full_lines   = 0;
    ggml_sycl::placement_plan full;
    {
        log_line_counter lines(stay_mapped_line);
        full       = plan_mapping(roomy_budget, roomy_host);
        full_lines = lines.count;
    }
    const backing_count fc = count_backings(full);
    if (device_triplets(full) != n_triplets || fc.host != 0 || fc.device_other != 0 ||
        full.moe_stream_ring_reserve_bytes != 0 || full.weight_host_bytes != 0 || full.dma_staging_pool_bytes != 0 ||
        full_lines != 0) {
        printf(
            "FAIL: a mapping load whose experts all fit on the device pins nothing and says nothing: %zu device "
            "triplets (want %d), host %zu, device entries not mapped %zu, room %zu, weight %zu, DMA pool %zu, "
            "stay-mapped lines %zu (want 0)\n",
            device_triplets(full), n_triplets, fc.host, fc.device_other, full.moe_stream_ring_reserve_bytes,
            full.weight_host_bytes, full.dma_staging_pool_bytes, full_lines);
        ok = false;
    }

    // A budget the mapped plan fits and the pinned plan does not: the experts go back, and the host zones are sized
    // for the mapped plan. The ring room, already taken out of the device pack, stays held.
    const size_t        tight = pin.host_planned_bytes - 1;
    const auto          back  = plan_mapping(budget, tight);
    const backing_count bc    = count_backings(back);
    if (bc.host == 0 || bc.host_pinned != 0 || back.weight_host_bytes != 0 || back.host_mapped_bytes != bc.host_src ||
        back.host_zone_weight_bytes != off.host_zone_weight_bytes || back.dma_staging_pool_bytes != 0 ||
        back.host_planned_bytes > back.host_budget ||
        back.moe_stream_ring_reserve_bytes != pin.moe_stream_ring_reserve_bytes) {
        printf(
            "FAIL: a host budget the pinned plan exceeds leaves the experts mapped: host %zu, pinned %zu, weight "
            "%zu, mapped %zu (want %zu), WEIGHT zone %zu (want %zu), DMA pool %zu, planned %zu of %zu, room %zu "
            "(want %zu)\n",
            bc.host, bc.host_pinned, back.weight_host_bytes, back.host_mapped_bytes, bc.host_src,
            back.host_zone_weight_bytes, off.host_zone_weight_bytes, back.dma_staging_pool_bytes,
            back.host_planned_bytes, back.host_budget, back.moe_stream_ring_reserve_bytes,
            pin.moe_stream_ring_reserve_bytes);
        ok = false;
    }

    // A lazy table that refuses the plan, with room on the host: a cold expert class refuses any plan with a lazy
    // table, so the experts go back although the budget holds them, and the ring room stays held.
    ggml_sycl::placement_kv_info cold_kv = kv_info(q4_0_bit, 0);
    cold_kv.cold_expert_class            = true;
    ggml_sycl::placement_lazy_table_info table;
    table.name           = "blk.0.cold_table";
    table.table_bytes    = size_t(1) << 20;
    table.consumer_layer = 0;
    cold_kv.lazy_tables.push_back(table);
    const auto          cold = plan_mapping_of(inventory(), n_exps, cold_kv, budget, roomy_host);
    const backing_count cc   = count_backings(cold);
    if (cold.lazy_refusal != "cold-set-not-implemented" || cc.host == 0 || cc.host_pinned != 0 ||
        cold.weight_host_bytes != 0 || cold.host_mapped_bytes != cc.host_src || cold.dma_staging_pool_bytes != 0 ||
        cold.host_planned_bytes > cold.host_budget ||
        cold.moe_stream_ring_reserve_bytes != pin.moe_stream_ring_reserve_bytes) {
        printf(
            "FAIL: a lazy table that refuses leaves the experts mapped: refusal '%s', host %zu, pinned %zu, weight "
            "%zu, mapped %zu (want %zu), DMA pool %zu, planned %zu of %zu, room %zu (want %zu)\n",
            cold.lazy_refusal.c_str(), cc.host, cc.host_pinned, cold.weight_host_bytes, cold.host_mapped_bytes,
            cc.host_src, cold.dma_staging_pool_bytes, cold.host_planned_bytes, cold.host_budget,
            cold.moe_stream_ring_reserve_bytes, pin.moe_stream_ring_reserve_bytes);
        ok = false;
    }

    const auto          locked   = plan_mapping(budget, roomy_host, q4_0_bit, /*locks=*/true);
    const auto          unstaged = plan_mapping(budget, roomy_host, /*staged_types=*/0);
    const backing_count lc       = count_backings(locked);
    const backing_count nc       = count_backings(unstaged);
    if (lc.host == 0 || lc.host_pinned != 0 || nc.host == 0 || nc.host_pinned != 0 ||
        locked.moe_stream_ring_reserve_bytes != 0 || unstaged.moe_stream_ring_reserve_bytes != 0) {
        printf(
            "FAIL: a locked mapping and a type nothing stages keep the host experts mapped with no ring room: "
            "locked %zu of %zu pinned, room %zu; unstaged %zu of %zu pinned, room %zu\n",
            lc.host_pinned, lc.host, locked.moe_stream_ring_reserve_bytes, nc.host_pinned, nc.host,
            unstaged.moe_stream_ring_reserve_bytes);
        ok = false;
    }

    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, 0, 0, 0, 0);
    if (ok) {
        printf("PASS: a mapping load pins its routed host experts when ring room is held and the host plan fits\n");
    }
    return ok;
}

// llama.cpp-fqis: Qwen4-35B-A3B Q8_0 on the B50 alone, at its default context. The load's host plan pinned 26.6 GiB of
// routed host experts and left 12,806.9 MB of its 49,938,321,408-byte host budget; the context then asked 25,660.0 MB
// of host room for its KV and was refused. That KV is ten full-attention layers of 2,560 MiB at n_ctx 1,048,576, each
// with its 6 MiB page-rounding bound (kv_host_alloc_slack_per_layer), all on the host tier, because the KV room held
// none of it on the device (q8_0 experts have no measured CPU rate). The B70's run planned the same KV beside 11.32 GB
// of pinned host experts within its 49,414,336,512-byte budget, and opened. The synthetic model has that shape: 40
// layers of 256 Q8_0 routed experts, gate and up 2048 x 512 and down 512 x 2048; attention with 2,560 bytes of K/V a
// cell on every fourth layer and no KV of its own on the others; one dense weight a layer. The device budgets are set
// in triplets, near the real runs' host experts: 8,545 of the 10,240 triplets for the B50, 3,636 for the B70.
namespace kv_host_case {
constexpr int      n_layer         = 40;
constexpr int      n_exps          = 256;
constexpr int64_t  n_embd          = 2048;
constexpr int64_t  n_ff_exp        = 512;
constexpr uint32_t kv_width        = 640;  // K and V elements a cell of an attention layer: 2 x 640 x 2 = 2560 bytes
constexpr uint32_t n_ctx_train     = 1048576;
constexpr size_t   n_triplets      = static_cast<size_t>(n_layer) * n_exps;
constexpr size_t   dense_bytes     = size_t(64) << 20;
constexpr size_t   weight_slot     = 6 * static_cast<size_t>(n_embd) * n_ff_exp * 2;  // six f16 experts
constexpr uint64_t q8_0_bit        = uint64_t(1) << GGML_TYPE_Q8_0;
// The dense weights and the KV the planner charges at its n_ctx of 512: ten attention layers of 512 x 2560 bytes.
constexpr size_t   base            = n_layer * dense_bytes + 10 * size_t(512) * 2560;
// The runtime's figure for the context's host-tier KV: 25,660.0 MB = 10 x (2,560 MiB + 6 MiB).
constexpr size_t   kv_host         = 26906460160;
constexpr size_t   b50_host_budget = 49938321408;
constexpr size_t   b70_host_budget = 49414336512;
constexpr size_t   b50_host_trip   = 8545;
constexpr size_t   b70_host_trip   = 3636;
static_assert(kv_host == 10 * ((size_t(2560) << 20) + (size_t(6) << 20)), "ten layers of 2560 MiB, 6 MiB bound each");

static bool has_attention(int layer) {
    return layer % 4 == 3;
}

static std::vector<ggml_sycl::placement_tensor_info> inventory() {
    std::vector<ggml_sycl::placement_tensor_info> inv;
    for (int l = 0; l < n_layer; ++l) {
        const std::string blk   = "blk." + std::to_string(l) + ".";
        const char *      dense = has_attention(l) ? "attn_q.weight" : "ssm_out.weight";
        inv.push_back(ggml_sycl::placement_tensor_info(blk + dense, dense_bytes));
        inv.push_back(
            ring_room_case::expert_tensor(blk + "ffn_gate_exps.weight", GGML_TYPE_Q8_0, n_embd, n_ff_exp, n_exps));
        inv.push_back(
            ring_room_case::expert_tensor(blk + "ffn_up_exps.weight", GGML_TYPE_Q8_0, n_embd, n_ff_exp, n_exps));
        inv.push_back(
            ring_room_case::expert_tensor(blk + "ffn_down_exps.weight", GGML_TYPE_Q8_0, n_ff_exp, n_embd, n_exps));
    }
    return inv;
}

// The load's KV shape: the planner's n_ctx of 512, opening `n_ctx_context`, which `is_default` says is the model's
// training context (the caller named no n_ctx).
static ggml_sycl::placement_kv_info kv_info(uint32_t n_ctx_context, bool is_default) {
    ggml_sycl::placement_kv_info kv{};
    kv.n_layer                  = n_layer;
    kv.n_embd_k_gqa             = kv_width;
    kv.n_embd_v_gqa             = kv_width;
    kv.n_ctx                    = 512;
    kv.n_ubatch                 = 512;
    kv.n_ctx_context            = n_ctx_context;
    kv.n_ctx_context_is_default = is_default;
    // A routed model: with no expert used the room weighs as a dense model's and is held whatever its price. Here it
    // is weighed, and at the default context the unmeasured q8_0 experts leave it unpriced, so it is refused.
    kv.n_expert_used            = 8;
    for (int l = 0; l < n_layer; ++l) {
        kv.layer_kind.push_back(has_attention(l) ? GGML_SYCL_KV_LAYER_FULL : GGML_SYCL_KV_LAYER_SHARED);
        kv.layer_k_width.push_back(has_attention(l) ? kv_width : 0);
        kv.layer_v_width.push_back(has_attention(l) ? kv_width : 0);
    }
    kv.moe_stream_staged_types = q8_0_bit;
    return kv;
}

static ggml_sycl::placement_plan plan_for(size_t   vram_budget,
                                          size_t   host_budget,
                                          uint32_t n_ctx_context,
                                          bool     is_default) {
    return ring_room_case::plan_mapping_of(inventory(), n_exps, kv_info(n_ctx_context, is_default), vram_budget,
                                           host_budget);
}
}  // namespace kv_host_case

// The context's host-tier KV reaches the load's host plan (llama.cpp-fqis): a pin of the routed host experts that fits
// the host budget alone and not beside that KV goes back to the mapping, so the context opens; the B70's pin, which
// fits beside it, stays. The control opens the context the planner charges: no host-tier KV, and the same pin stays.
static bool run_kv_context_host_bytes_keep_experts_mapped_test() {
    using namespace kv_host_case;
    using ring_room_case::count_backings;
    bool                ok = true;
    env_var_scope_guard pin_env("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
    unsetenv("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, weight_slot, 0, 0, 1);

    // What one triplet charges the device, read from a plan that holds every triplet there.
    const size_t roomy  = size_t(64) << 30;
    const size_t charge = ring_room_case::triplet_charge(plan_for(roomy, roomy, 512, false));
    const size_t b50    = base + (n_triplets - b50_host_trip) * charge;
    const size_t b70    = base + (n_triplets - b70_host_trip) * charge;

    // No plan below leaves its context short of host room but the last, so only that one prints the shortfall line.
    ring_room_case::log_line_counter shortfall_lines(ring_room_case::kv_shortfall_line);

    // The control: the context the planner charges, so no KV beyond the device's; the experts stay pinned.
    size_t                    ctl_lines = 0;
    ggml_sycl::placement_plan ctl;
    {
        ring_room_case::log_line_counter lines(ring_room_case::stay_mapped_line);
        ctl       = plan_for(b50, b50_host_budget, 512, false);
        ctl_lines = lines.count;
    }
    const auto cc = count_backings(ctl);
    if (charge == 0 || ctl.kv_context_host_bytes != 0 || cc.host == 0 || cc.host_pinned != cc.host || ctl_lines != 0 ||
        ctl.host_planned_bytes > b50_host_budget ||
        ggml_sycl::host_ledger_sat_add(ctl.host_planned_bytes, kv_host) <= b50_host_budget) {
        printf(
            "FAIL: the B50 control (n_ctx_context 512) keeps every host expert pinned in a plan that fits the budget "
            "alone and not beside the default context's KV: charge %zu, host KV %zu (want 0), host %zu, pinned %zu, "
            "stay-mapped lines %zu (want 0), planned %zu, planned + %zu of %zu\n",
            charge, ctl.kv_context_host_bytes, cc.host, cc.host_pinned, ctl_lines, ctl.host_planned_bytes, kv_host,
            b50_host_budget);
        ok = false;
    }

    // The B50 at its default context: the pinned plan and the KV exceed the budget, so the experts go back.
    std::vector<std::string>  b50_lines;
    ggml_sycl::placement_plan b50_plan;
    {
        ring_room_case::log_line_counter lines(ring_room_case::stay_mapped_line);
        b50_plan  = plan_for(b50, b50_host_budget, n_ctx_train, true);
        b50_lines = lines.lines;
    }
    const auto bc       = count_backings(b50_plan);
    // The line names the KV, and no lazy table: the plan has none, so none refused it.
    const bool names_kv = b50_lines.size() == 1 &&
                          b50_lines[0].find("25660.0 MB of host-tier KV") != std::string::npos &&
                          b50_lines[0].find("lazy table refuses") == std::string::npos;
    if (b50_plan.kv_context_host_bytes != kv_host || bc.host != cc.host || bc.host_pinned != 0 ||
        b50_plan.weight_host_bytes != 0 || b50_plan.host_mapped_bytes != bc.host_src ||
        b50_plan.moe_stream_ring_reserve_bytes == 0 || !names_kv ||
        ggml_sycl::host_ledger_sat_add(b50_plan.host_planned_bytes, b50_plan.kv_context_host_bytes) > b50_host_budget) {
        printf(
            "FAIL: the B50 default context's host-tier KV keeps the routed experts mapped: host KV %zu (want %zu), "
            "host %zu (want %zu), pinned %zu, weight %zu, mapped %zu (want %zu), ring room %zu, %zu stay-mapped "
            "line(s) naming the KV and no lazy refusal: %s, planned %zu + host KV of %zu\n",
            b50_plan.kv_context_host_bytes, kv_host, bc.host, cc.host, bc.host_pinned, b50_plan.weight_host_bytes,
            b50_plan.host_mapped_bytes, bc.host_src, b50_plan.moe_stream_ring_reserve_bytes, b50_lines.size(),
            names_kv ? "yes" : "no", b50_plan.host_planned_bytes, b50_host_budget);
        ok = false;
    }

    // The B70 at its default context: the same KV fits beside the pinned plan, which stays.
    size_t                    b70_lines = 0;
    ggml_sycl::placement_plan b70_plan;
    {
        ring_room_case::log_line_counter lines(ring_room_case::stay_mapped_line);
        b70_plan  = plan_for(b70, b70_host_budget, n_ctx_train, true);
        b70_lines = lines.count;
    }
    const auto sc = count_backings(b70_plan);
    if (b70_plan.kv_context_host_bytes != kv_host || sc.host == 0 || sc.host_pinned != sc.host || b70_lines != 0 ||
        ggml_sycl::host_ledger_sat_add(b70_plan.host_planned_bytes, b70_plan.kv_context_host_bytes) > b70_host_budget) {
        printf(
            "FAIL: the B70 default context's host-tier KV fits beside the pinned plan: host KV %zu (want %zu), host "
            "%zu, pinned %zu, stay-mapped lines %zu (want 0), planned %zu + host KV of %zu\n",
            b70_plan.kv_context_host_bytes, kv_host, sc.host, sc.host_pinned, b70_lines, b70_plan.host_planned_bytes,
            b70_host_budget);
        ok = false;
    }
    if (shortfall_lines.count != 0) {
        printf("FAIL: a plan that leaves its context the host room says it does not: %zu shortfall lines, first: %s",
               shortfall_lines.count, shortfall_lines.lines[0].c_str());
        ok = false;
    }

    // A host budget the mapped plan and the KV still exceed, as in the B50 run at MemAvailable 47,240.9 MB: the experts
    // go back as above and the context is still refused. The load says so, with the shortfall and the MemAvailable that
    // opens the context: this load's plus the shortfall, which is the 29 GiB the budget leaves to the host, plus the
    // plan, plus the KV.
    constexpr size_t          small_budget = size_t(16) << 30;
    constexpr size_t          small_mem    = small_budget + (size_t(29) << 30);
    const double              mb           = 1024.0 * 1024.0;
    std::vector<std::string>  small_lines;
    ggml_sycl::placement_plan small_plan;
    {
        ring_room_case::log_line_counter lines(ring_room_case::kv_shortfall_line);
        ggml_sycl::placement_kv_info     kv = kv_info(n_ctx_train, true);
        kv.host_mem_available_pre           = small_mem;
        small_plan  = ring_room_case::plan_mapping_of(inventory(), n_exps, kv, b50, small_budget);
        small_lines = lines.lines;
    }
    const size_t need = ggml_sycl::host_ledger_sat_add(small_plan.host_planned_bytes, small_plan.kv_context_host_bytes);
    char         shortfall_text[96];
    char         opens_text[128];
    std::snprintf(shortfall_text, sizeof(shortfall_text), " the %.1f MB host budget by %.1f MB.", small_budget / mb,
                  ggml_sycl::host_ledger_sat_sub(need, small_budget) / mb);
    std::snprintf(opens_text, sizeof(opens_text), " at least %.1f MB, against this load's %.1f MB",
                  (small_mem - small_budget + need) / mb, small_mem / mb);
    const auto sm         = count_backings(small_plan);
    const bool says_short = small_lines.size() == 1 && small_lines[0].find("n_ctx=1048576 ") != std::string::npos &&
                            small_lines[0].find(shortfall_text) != std::string::npos &&
                            small_lines[0].find(opens_text) != std::string::npos;
    if (small_plan.kv_context_host_bytes != kv_host || sm.host == 0 || sm.host_pinned != 0 || need <= small_budget ||
        !says_short) {
        printf(
            "FAIL: a context the mapped plan still leaves short of host room is predicted: host KV %zu (want %zu), "
            "host %zu, pinned %zu (want 0), plan + KV %zu of %zu, %zu shortfall line(s) naming n_ctx=1048576,%s and"
            "%s: %s; first: %s",
            small_plan.kv_context_host_bytes, kv_host, sm.host, sm.host_pinned, need, small_budget, small_lines.size(),
            shortfall_text, opens_text, says_short ? "yes" : "no",
            small_lines.empty() ? "none\n" : small_lines[0].c_str());
        ok = false;
    }

    // The share term caps the budget at any MemAvailable (host_budget_result::share): MemTotal x pct less the pinned
    // share. 100 GiB at 90% less 10 GiB pinned is 80 GiB, below the 256 GiB sample's term, so it is the budget; with
    // 60 GiB pinned the sample's term is the budget, and the share stays the cap past it.
    constexpr size_t              gib = size_t(1) << 30;
    ggml_sycl::host_budget_inputs share_in;
    share_in.total_bytes                    = 100 * gib;
    share_in.available_bytes                = 256 * gib;
    share_in.budget_pct                     = 90;
    share_in.pinned_bytes                   = 10 * gib;
    const ggml_sycl::host_budget_result shb = ggml_sycl::host_budget_compute(share_in);
    share_in.available_bytes                = 40 * gib;
    share_in.pinned_bytes                   = 60 * gib;
    const ggml_sycl::host_budget_result smb = ggml_sycl::host_budget_compute(share_in);
    if (shb.share != 80 * gib || shb.budget != shb.share || smb.share != 30 * gib || smb.budget >= smb.share) {
        printf(
            "FAIL: the host budget reports its share term: %zu (want %zu, the budget %zu) and %zu (want %zu, above "
            "the budget %zu)\n",
            shb.share, 80 * gib, shb.budget, smb.share, 30 * gib, smb.budget);
        ok = false;
    }

    // A share cap below the plan and the KV: no MemAvailable opens the context, so the line names the cap and no
    // MemAvailable. Both when the cap is the budget and when it is above the budget but below the plan and the KV.
    for (const size_t share : { small_budget, need - 1 }) {
        std::vector<std::string> lines_seen;
        {
            ring_room_case::log_line_counter lines(ring_room_case::kv_shortfall_line);
            ggml_sycl::placement_kv_info     kv = kv_info(n_ctx_train, true);
            kv.host_mem_available_pre           = small_mem;
            kv.host_budget_share                = share;
            (void) ring_room_case::plan_mapping_of(inventory(), n_exps, kv, b50, small_budget);
            lines_seen = lines.lines;
        }
        char cap_text[128];
        std::snprintf(cap_text, sizeof(cap_text), "No MemAvailable opens it: the budget's share cap, %.1f MB,",
                      share / mb);
        // No override was accepted, so the line names no GGML_SYCL_HOST_RESERVE_MB cap beside the share term.
        const bool says_cap = lines_seen.size() == 1 && lines_seen[0].find(shortfall_text) != std::string::npos &&
                              lines_seen[0].find(cap_text) != std::string::npos &&
                              lines_seen[0].find("MemAvailable at load") == std::string::npos &&
                              lines_seen[0].find("GGML_SYCL_HOST_RESERVE_MB") == std::string::npos;
        if (!says_cap) {
            printf(
                "FAIL: a share cap of %zu below the plan and the KV (%zu) names the cap (%s) and no MemAvailable: "
                "%zu line(s); first: %s",
                share, need, cap_text, lines_seen.size(), lines_seen.empty() ? "none\n" : lines_seen[0].c_str());
            ok = false;
        }
    }

    // A sample at or below the headroom: the budget is what was committed and grants nothing past it, so the context
    // opens when MemAvailable exceeds the headroom by the shortfall, the headroom plus the plan and the KV less what
    // was committed.
    constexpr size_t         exhausted_headroom = size_t(29) << 30;
    constexpr size_t         exhausted_mem      = size_t(20) << 30;
    std::vector<std::string> exhausted_lines;
    {
        ring_room_case::log_line_counter lines(ring_room_case::kv_shortfall_line);
        ggml_sycl::placement_kv_info     kv = kv_info(n_ctx_train, true);
        kv.host_mem_available_pre           = exhausted_mem;
        kv.host_headroom_exhausted          = true;
        kv.host_headroom                    = exhausted_headroom;
        (void) ring_room_case::plan_mapping_of(inventory(), n_exps, kv, b50, small_budget);
        exhausted_lines = lines.lines;
    }
    char exhausted_text[128];
    std::snprintf(exhausted_text, sizeof(exhausted_text), " at least %.1f MB, against this load's %.1f MB",
                  (exhausted_headroom + need - small_budget) / mb, exhausted_mem / mb);
    if (exhausted_lines.size() != 1 || exhausted_lines[0].find(exhausted_text) == std::string::npos) {
        printf(
            "FAIL: an exhausted headroom opens the context at the headroom plus the shortfall (%s): %zu line(s); "
            "first: %s",
            exhausted_text, exhausted_lines.size(), exhausted_lines.empty() ? "none\n" : exhausted_lines[0].c_str());
        ok = false;
    }

    // One plan of the B50 at its default context with `kv` against `host_budget`, and the shortfall lines it prints.
    const auto plan_and_lines = [&](const ggml_sycl::placement_kv_info & kv, size_t host_budget) {
        ring_room_case::log_line_counter lines(ring_room_case::kv_shortfall_line);
        ggml_sycl::placement_plan        p = ring_room_case::plan_mapping_of(inventory(), n_exps, kv, b50, host_budget);
        return std::make_pair(p, lines.lines);
    };
    const auto first_line = [](const std::vector<std::string> & lines) {
        return lines.empty() ? "none\n" : lines[0].c_str();
    };
    const auto has = [](const std::vector<std::string> & lines, const char * text) {
        return lines.size() == 1 && lines[0].find(text) != std::string::npos;
    };

    // GGML_SYCL_HOST_RESERVE_MB's cap limits the budget at any MemAvailable, whether or not it is the budget at this
    // load. A 20,000 MB cap above the 16 GiB budget and below the plan and the KV: the line names the cap, and the
    // MemAvailable it gives opens the context only beside a cap raised to the plan and the KV.
    const size_t                 cap      = size_t(20000) << 20;
    ggml_sycl::placement_kv_info above_kv = kv_info(n_ctx_train, true);
    above_kv.host_mem_available_pre       = small_mem;
    above_kv.host_budget_cap              = cap;
    const auto above                      = plan_and_lines(above_kv, small_budget).second;
    char       cap_named[128];
    char       cap_opens[160];
    std::snprintf(cap_named, sizeof(cap_named),
                  "No MemAvailable alone opens it: GGML_SYCL_HOST_RESERVE_MB's cap, %.1f MB,", cap / mb);
    std::snprintf(
        cap_opens, sizeof(cap_opens),
        " a cap of at least %.1f MB and MemAvailable at load of at least %.1f MB, against this load's %.1f MB",
        need / mb, (small_mem + need - small_budget) / mb, small_mem / mb);
    if (!has(above, cap_named) || !has(above, cap_opens) || has(above, "It opens when MemAvailable")) {
        printf(
            "FAIL: a cap above the budget and below the plan and the KV is named (%s) beside the MemAvailable (%s): "
            "%zu line(s); first: %s",
            cap_named, cap_opens, above.size(), first_line(above));
        ok = false;
    }

    // The same cap at a sample at or below the headroom: the computed budget is what was committed, so the
    // MemAvailable beside the cap is the headroom plus the shortfall, as it is with no cap.
    ggml_sycl::placement_kv_info drained_kv = kv_info(n_ctx_train, true);
    drained_kv.host_mem_available_pre       = exhausted_mem;
    drained_kv.host_headroom_exhausted      = true;
    drained_kv.host_headroom                = exhausted_headroom;
    drained_kv.host_budget_cap              = cap;
    const auto drained                      = plan_and_lines(drained_kv, small_budget).second;
    char       drained_opens[192];
    std::snprintf(drained_opens, sizeof(drained_opens),
                  "MemAvailable at load of at least %.1f MB, against this load's %.1f MB: the %.1f MB host headroom "
                  "plus the shortfall",
                  (exhausted_headroom + need - small_budget) / mb, exhausted_mem / mb, exhausted_headroom / mb);
    if (!has(drained, cap_named) || !has(drained, drained_opens)) {
        printf(
            "FAIL: a cap above the budget at an exhausted headroom is named (%s) beside the MemAvailable (%s): "
            "%zu line(s); first: %s",
            cap_named, drained_opens, drained.size(), first_line(drained));
        ok = false;
    }

    // The same cap with no MemAvailable read (a sample whose zero reading on a known MemTotal is the exhausted
    // headroom): the line names the cap and says the MemAvailable it needs as well is unknown.
    ggml_sycl::placement_kv_info unread_kv = kv_info(n_ctx_train, true);
    unread_kv.host_mem_available_pre       = 0;
    unread_kv.host_headroom_exhausted      = true;
    unread_kv.host_headroom                = exhausted_headroom;
    unread_kv.host_budget_cap              = cap;
    const auto unread                      = plan_and_lines(unread_kv, small_budget).second;
    if (!has(unread, cap_named) ||
        !has(unread, "no MemAvailable sample was read, so the MemAvailable it needs as well is unknown") ||
        has(unread, "MemAvailable at load of at least")) {
        printf(
            "FAIL: a cap above the budget with no MemAvailable read is named (%s) beside an unknown MemAvailable: "
            "%zu line(s); first: %s",
            cap_named, unread.size(), first_line(unread));
        ok = false;
    }

    // The cap is the budget, and the computed budget behind it is below the plan and the KV as well: the line names
    // the cap and does not say a larger cap alone opens the context.
    ggml_sycl::placement_kv_info binds_kv = kv_info(n_ctx_train, true);
    binds_kv.host_mem_available_pre       = small_mem;
    binds_kv.host_budget_cap              = small_budget;
    binds_kv.host_budget_overridden       = true;
    const auto binds                      = plan_and_lines(binds_kv, small_budget).second;
    char       binds_named[160];
    std::snprintf(binds_named, sizeof(binds_named),
                  "No MemAvailable alone opens it: GGML_SYCL_HOST_RESERVE_MB's cap, %.1f MB, is the budget",
                  small_budget / mb);
    if (!has(binds, binds_named) || !has(binds, "once the computed budget, which MemAvailable at load sets, holds")) {
        printf(
            "FAIL: a cap that is the budget is named (%s) with the computed budget it needs too: %zu line(s); "
            "first: %s",
            binds_named, binds.size(), first_line(binds));
        ok = false;
    }

    // The share term below the plan and the KV as well as the cap: the line names both.
    ggml_sycl::placement_kv_info both_kv = kv_info(n_ctx_train, true);
    both_kv.host_mem_available_pre       = small_mem;
    both_kv.host_budget_share            = small_budget;
    both_kv.host_budget_cap              = cap;
    const auto both                      = plan_and_lines(both_kv, small_budget).second;
    char       both_named[96];
    std::snprintf(both_named, sizeof(both_named), ", and so is GGML_SYCL_HOST_RESERVE_MB's cap, %.1f MB", cap / mb);
    if (!has(both, "No MemAvailable opens it: the budget's share cap, ") || !has(both, both_named)) {
        printf(
            "FAIL: a share term and a cap both below the plan and the KV are both named (%s): %zu line(s); first: %s",
            both_named, both.size(), first_line(both));
        ok = false;
    }

    // A budget above this load's MemAvailable: on a 48 GiB host the headroom is a quarter, 12 GiB, so 22 GiB
    // committed and 15 GiB of MemAvailable give a 25 GiB budget. The context opens at this load's MemAvailable plus
    // the shortfall, which is below the plan and the KV themselves.
    constexpr size_t             committed_budget = size_t(25) << 30;
    constexpr size_t             committed_mem    = size_t(15) << 30;
    ggml_sycl::placement_kv_info committed_kv     = kv_info(n_ctx_train, true);
    committed_kv.host_mem_available_pre           = committed_mem;
    committed_kv.host_mem_total                   = size_t(48) << 30;
    committed_kv.host_headroom                    = size_t(12) << 30;

    const auto   committed = plan_and_lines(committed_kv, committed_budget);
    const auto & c_plan    = committed.first;
    const size_t c_need    = ggml_sycl::host_ledger_sat_add(c_plan.host_planned_bytes, c_plan.kv_context_host_bytes);
    char         committed_text[128];
    std::snprintf(committed_text, sizeof(committed_text), " at least %.1f MB, against this load's %.1f MB",
                  (committed_mem + c_need - committed_budget) / mb, committed_mem / mb);
    if (c_need <= committed_budget || !has(committed.second, committed_text)) {
        printf(
            "FAIL: a budget above this load's MemAvailable opens the context at it plus the shortfall (%s), plan + "
            "KV %zu of %zu: %zu line(s); first: %s",
            committed_text, c_need, committed_budget, committed.second.size(), first_line(committed.second));
        ok = false;
    }

    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, 0, 0, 0, 0);
    if (ok) {
        printf(
            "PASS: the context's host-tier KV reaches the load's host plan: B50 pinned plan %zu + KV %zu > %zu, "
            "experts mapped (%zu host expert entries), plan kept %zu; B70 pinned plan %zu + KV %zu <= %zu\n",
            ctl.host_planned_bytes, kv_host, b50_host_budget, bc.host, b50_plan.host_planned_bytes,
            b70_plan.host_planned_bytes, kv_host, b70_host_budget);
    }
    return ok;
}

// The ledger stores the two limits of its budget's sample that no MemAvailable raises it past (llama.cpp-fqis): the
// share term and GGML_SYCL_HOST_RESERVE_MB's cap, which a load's context-refusal WARN reads. A seeded budget has
// neither. An all-zero sample, a failed detection, puts back the figures nothing stored has, and the seed the budget.
static bool run_host_ledger_budget_limits_test() {
    constexpr size_t gib      = size_t(1) << 30;
    constexpr size_t uncapped = ggml_sycl::k_host_budget_uncapped;
    const size_t     saved    = ggml_sycl::host_ledger_budget();
    bool             ok       = true;

    // 100 GiB at 90% less 10 GiB pinned: an 80 GiB share term, and no override, so no cap.
    ggml_sycl::host_budget_sample sample;
    sample.total_bytes     = 100 * gib;
    sample.available_bytes = 256 * gib;
    sample.budget_pct      = 90;
    sample.pinned_bytes    = 10 * gib;
    const size_t plain     = ggml_sycl::host_ledger_store_budget(sample);
    const size_t plain_sh  = ggml_sycl::host_ledger_budget_share();
    const size_t plain_cap = ggml_sycl::host_ledger_budget_cap();

    // A 50 GiB override with 20 GiB pinned: a 70 GiB share term, and the cap is the budget.
    sample.reserve.status = ggml_sycl::detail::host_reserve_parse_status::OVERRIDE;
    sample.reserve.mb     = 50 * 1024;
    sample.reserve.bytes  = 50 * gib;
    sample.pinned_bytes   = 20 * gib;
    const size_t capped   = ggml_sycl::host_ledger_store_budget(sample);
    const size_t cap_sh   = ggml_sycl::host_ledger_budget_share();
    const size_t cap_cap  = ggml_sycl::host_ledger_budget_cap();

    ggml_sycl_test_host_ledger_store_budget(saved);
    const size_t seeded_sh  = ggml_sycl::host_ledger_budget_share();
    const size_t seeded_cap = ggml_sycl::host_ledger_budget_cap();

    if (plain != 80 * gib || plain_sh != 80 * gib || plain_cap != uncapped || capped != 50 * gib ||
        cap_sh != 70 * gib || cap_cap != 50 * gib || seeded_sh != uncapped || seeded_cap != uncapped) {
        printf(
            "FAIL: the ledger stores its budget's share term and cap: budget %zu, share %zu, cap %zu (want %zu, %zu, "
            "uncapped %zu); with a %zu override, budget %zu, share %zu, cap %zu (want %zu, %zu, %zu); seeded "
            "share %zu, cap %zu (want uncapped)\n",
            plain, plain_sh, plain_cap, 80 * gib, 80 * gib, uncapped, 50 * gib, capped, cap_sh, cap_cap, 50 * gib,
            70 * gib, 50 * gib, seeded_sh, seeded_cap);
        ok = false;
    }

    (void) ggml_sycl::host_ledger_store_budget(ggml_sycl::host_budget_sample{});
    ggml_sycl_test_host_ledger_store_budget(saved);
    if (ok) {
        printf("PASS: the ledger stores its budget's share term and cap, and a seeded budget has neither\n");
    }
    return ok;
}

// Inkling Task 29g (llama.cpp-zocr): a mapping load of a fused NVFP4 model whose experts do not all fit holds the
// window ring's room, sized by the WOQ unit over the fused gate_up's slot (Inkling Tasks 29d (llama.cpp-3o4f) and 29e
// (llama.cpp-bkc8)), and so keeps its host experts pinned: no "stay mapped" line. The control arm clears the kv
// intake's WOQ flag: the planner then sizes the window by the f16 unit, one expert a phase, which shows the room above
// is the WOQ unit's and not the fixture's default.
static bool run_moe_stream_ring_room_fused_nvfp4_test() {
    using namespace ring_room_case;
    bool ok = true;

    // The fixture's own oracle: one expert's gate_up is the AOS byte figure the case is written against.
    const size_t gate_up_bytes = ggml_row_size(GGML_TYPE_NVFP4, nvfp4_ncols) * static_cast<size_t>(nvfp4_gate_up_rows);
    if (gate_up_bytes != nvfp4_gate_up) {
        printf("FAIL: the fused NVFP4 fixture's gate_up must be %zu AOS bytes: %zu\n", nvfp4_gate_up, gate_up_bytes);
        ok = false;
    }

    env_var_scope_guard pin_env("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
    unsetenv("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, nvfp4_weight_slot, 0, 0, 1);
    const size_t roomy_host = size_t(64) << 30;
    const auto   roomy      = nvfp4_plan_mapping(size_t(1) << 40, roomy_host, true);
    const size_t charge     = triplet_charge(roomy);  // layer 0 expert 0's device entries: its gate_up and its down
    // 80 of 128 pairs fit, so the rest go to the host and the ring's room is held.
    const size_t budget     = base + 80 * charge;

    ggml_sycl::placement_plan plan;
    size_t                    plan_lines = 0;
    {
        log_line_counter lines(stay_mapped_line);
        plan       = nvfp4_plan_mapping(budget, roomy_host, true);
        plan_lines = lines.count;
    }
    const backing_count                       pc = count_backings(plan);
    ggml_sycl::moe_stream_plan_index          idx;
    const ggml_sycl::moe_stream_ring_geometry ring = nvfp4_ring_of(plan, true, &idx);
    if (charge == 0 || ring.slot_bytes != nvfp4_gate_up || idx.window_experts != 3 || ring.region_slots != 3 ||
        plan.moe_stream_ring_reserve_bytes != ring.bytes || ring.bytes != 2 * 3 * nvfp4_gate_up) {
        printf(
            "FAIL: a fused NVFP4 load must hold the ring of its gate_up slot and WOQ window: room %zu, ring %zu (want "
            "%zu), slot %zu (want %zu), G %u (want 3), region %u (want 3), charge %zu\n",
            plan.moe_stream_ring_reserve_bytes, ring.bytes, 2 * 3 * nvfp4_gate_up, ring.slot_bytes, nvfp4_gate_up,
            idx.window_experts, ring.region_slots, charge);
        ok = false;
    }
    if (pc.host == 0 || pc.host_pinned != pc.host || plan.host_mapped_bytes != 0 || plan_lines != 0) {
        printf(
            "FAIL: with the room held every host expert stays pinned: host %zu, pinned %zu, mapped %zu, "
            "stay-mapped lines %zu\n",
            pc.host, pc.host_pinned, plan.host_mapped_bytes, plan_lines);
        ok = false;
    }

    // Control: the same load with the WOQ flag cleared is sized by the f16 unit (131,072 bytes), which the slot holds
    // once: G = 1, a ring of 2 x 1 gate_up slots. It still holds room, so its host experts stay pinned too.
    ggml_sycl::placement_plan f16;
    size_t                    f16_lines = 0;
    {
        log_line_counter lines(stay_mapped_line);
        f16       = nvfp4_plan_mapping(budget, roomy_host, false);
        f16_lines = lines.count;
    }
    const backing_count                       fc = count_backings(f16);
    ggml_sycl::moe_stream_plan_index          f16_idx;
    const ggml_sycl::moe_stream_ring_geometry f16_ring = nvfp4_ring_of(f16, false, &f16_idx);
    if (f16.moe_stream_ring_reserve_bytes == 0 || f16.moe_stream_ring_reserve_bytes != 2 * 1 * nvfp4_gate_up ||
        f16_ring.slot_bytes != nvfp4_gate_up || f16_idx.window_experts != 1) {
        printf(
            "FAIL: without the WOQ flag the planner sizes the window by the f16 unit: room %zu (want %zu), slot %zu "
            "(want %zu), G %u (want 1)\n",
            f16.moe_stream_ring_reserve_bytes, 2 * 1 * nvfp4_gate_up, f16_ring.slot_bytes, nvfp4_gate_up,
            f16_idx.window_experts);
        ok = false;
    }
    if (fc.host == 0 || fc.host_pinned != fc.host || f16.host_mapped_bytes != 0 || f16_lines != 0) {
        printf(
            "FAIL: without the WOQ flag the room is still held and every host expert stays pinned: host %zu, pinned "
            "%zu, mapped %zu, stay-mapped lines %zu\n",
            fc.host, fc.host_pinned, f16.host_mapped_bytes, f16_lines);
        ok = false;
    }
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, 0, 0, 0, 0);
    if (ok) {
        printf("PASS: a fused NVFP4 load holds its WOQ-window ring room and keeps its host experts pinned\n");
    }
    return ok;
}

// The room's own displacement changes the ring it is for: the planner iterates to the room that equals the ring of
// the plan it produces. A weight slot of 128 f16 experts makes the window the host experts per role (up to 64), and
// a budget of 63 triplets leaves one triplet on the host without the room, so the first ring is 2 x 1 slots. Holding
// it moves a second triplet to the host, which widens the window to 2 slots, and holding that moves a third; three
// host triplets need 2 x 3 slots, which the room for them does not change. A group cap of 2 stops the window at 2.
static bool run_moe_stream_ring_room_converges_test() {
    using namespace ring_room_case;
    bool             ok        = true;
    constexpr size_t wide_slot = 128 * f16_expert;
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, wide_slot, 0, 0, 1);

    const size_t charge = triplet_charge(plan_for(base + 2 * static_cast<size_t>(n_triplets) * ring_bytes, 0));
    const size_t budget = base + 63 * charge;

    const auto   no_room = plan_for(budget, 0);
    const size_t first   = ring_of(no_room, q4_0_bit, 0, wide_slot).bytes;
    const auto   plan    = plan_for(budget, q4_0_bit);
    const size_t ring    = ring_of(plan, q4_0_bit, 0, wide_slot).bytes;
    if (first != 2 * matrix_bytes || plan.moe_stream_ring_reserve_bytes != ring ||
        plan.moe_stream_ring_reserve_bytes != 2 * 3 * matrix_bytes) {
        printf(
            "FAIL: the room must grow from the first ring (%zu bytes, want %zu) to the ring of the plan it makes: "
            "held %zu, that plan's ring %zu, want %zu\n",
            first, 2 * matrix_bytes, plan.moe_stream_ring_reserve_bytes, ring, 2 * 3 * matrix_bytes);
        ok = false;
    }

    const auto   capped      = plan_for(budget, q4_0_bit, 2);
    const size_t capped_ring = ring_of(capped, q4_0_bit, 2, wide_slot).bytes;
    if (capped.moe_stream_ring_reserve_bytes != capped_ring ||
        capped.moe_stream_ring_reserve_bytes != 2 * 2 * matrix_bytes) {
        printf(
            "FAIL: a group cap of 2 bounds the window, so the room stops at 2 x 2 slots: held %zu, that plan's "
            "ring %zu, want %zu\n",
            capped.moe_stream_ring_reserve_bytes, capped_ring, 2 * 2 * matrix_bytes);
        ok = false;
    }

    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, 0, 0, 0, 0);
    if (ok) {
        printf("PASS: the ring's room converges to the ring of the plan it produces\n");
    }
    return ok;
}

// The ring's cap refuses a ring over an eleventh of the device's resident expert bytes, and the room itself displaces
// experts, so a ring the cap passes without its room can fail it with the room held. The planner then holds nothing
// and keeps the pack it had without the room: the experts the room would displace stay on the device, and the phase's
// reserve asks for a loan. With Q4_0 at 18432 bytes a matrix a triplet is 55296 bytes, and 11 x 110592 (the 2 x 3
// ring) is 1216512 = 22 x 55296, so at 22 device triplets the ring sits exactly at the cap. Holding its 110592 bytes
// moves two triplets (2 x 55296) to the host and leaves 20 x 55296 = 1105920 < 1216512, which the cap refuses. The
// case derives both counts from the plan's own dst and charge figures, so the budget follows the planned layout.
static bool run_moe_stream_ring_room_cap_refuses_test() {
    using namespace ring_room_case;
    bool ok = true;
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, weight_slot, 0, 0, 1);

    const auto   roomy  = plan_for(base + 2 * static_cast<size_t>(n_triplets) * ring_bytes, 0);
    const size_t charge = triplet_charge(roomy);
    const size_t dst    = triplet_dst(roomy);
    if (charge == 0 || dst == 0) {
        printf("FAIL: the cap case needs a device triplet's charge and dst bytes: charge %zu, dst %zu\n", charge, dst);
        ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, 0, 0, 0, 0);
        return false;
    }
    // The fewest device triplets whose dst bytes the 2 x 3 ring's cap passes, and the triplets its room displaces
    // from a pack of whole triplets.
    const size_t n_dev     = (11 * ring_bytes + dst - 1) / dst;
    const size_t displaced = (ring_bytes + charge - 1) / charge;
    const size_t budget    = base + n_dev * charge;

    const auto none = plan_for(budget, 0);
    if (device_triplets(none) != n_dev || ring_of(none, q4_0_bit, 0).bytes != ring_bytes) {
        printf(
            "FAIL: without the room the 2 x 3 ring must pass the cap: %zu device triplets (want %zu), ring %zu "
            "bytes (want %zu)\n",
            device_triplets(none), n_dev, ring_of(none, q4_0_bit, 0).bytes, ring_bytes);
        ok = false;
    }
    // The planner's second round: the pack with the room held, which the cap must refuse.
    const auto held = plan_for(budget - ring_bytes, 0);
    if (device_triplets(held) != n_dev - displaced || ring_of(held, q4_0_bit, 0).bytes != 0) {
        printf(
            "FAIL: with the room held the cap must refuse the ring: %zu device triplets (want %zu), ring %zu bytes "
            "(want 0)\n",
            device_triplets(held), n_dev - displaced, ring_of(held, q4_0_bit, 0).bytes);
        ok = false;
    }

    const auto plan = plan_for(budget, q4_0_bit);
    if (plan.moe_stream_ring_reserve_bytes != 0 || device_triplets(plan) != device_triplets(none)) {
        printf(
            "FAIL: a room the ring's cap refuses must not be held: room %zu (want 0), %zu device triplets (want "
            "%zu, the pack without the room)\n",
            plan.moe_stream_ring_reserve_bytes, device_triplets(plan), device_triplets(none));
        ok = false;
    }

    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, 0, 0, 0, 0);
    if (ok) {
        printf("PASS: the planner holds no ring room the ring's cap refuses once the room displaces experts\n");
    }
    return ok;
}

// The opt-in spread order of routed experts (GGML_SYCL_MOE_SPREAD_PLACEMENT), asked for here through
// placement_kv_info::moe_spread, the field the backend fills from the switch. The synthetic model has four MoE blocks
// of eight experts whose gate, up and down are 256 bytes each, so one triplet charges 768 bytes. The popularity ranks
// are process-global, so every case clears its blocks' ranks first and puts the earlier ones back after it.
namespace spread_case {
constexpr int    n_blocks   = 4;
constexpr int    n_exps     = 8;
constexpr int    first      = 20;  // the single-device cases' first block; the multi-device case starts at block 0
constexpr size_t role_bytes = 256;
constexpr size_t triplet    = 3 * role_bytes;
constexpr size_t gib        = 1024ull * 1024ull * 1024ull;

static std::vector<std::pair<std::string, size_t>> inventory(int first_block, size_t role = role_bytes) {
    std::vector<std::pair<std::string, size_t>> inv;
    for (int b = 0; b < n_blocks; ++b) {
        const std::string blk = "blk." + std::to_string(first_block + b) + ".";
        for (const char * r : { "gate", "up", "down" }) {
            inv.push_back({ blk + "ffn_" + r + "_exps.weight", n_exps * role });
        }
    }
    return inv;
}

static ggml_sycl::placement_kv_info kv_info(bool spread, size_t mem_available_pre = 0) {
    ggml_sycl::placement_kv_info kv{};
    kv.n_ubatch               = 512;
    kv.moe_spread             = spread;
    kv.host_mem_available_pre = mem_available_pre;
    return kv;
}

static ggml_sycl::placement_plan plan_for(size_t budget,
                                          bool   spread,
                                          size_t role              = role_bytes,
                                          size_t host_budget       = ggml_sycl::host_ledger_budget(),
                                          size_t mem_available_pre = 0) {
    return ggml_sycl::compute_placement_plan(inventory(first, role), budget, 0, kv_info(spread, mem_available_pre),
                                             nullptr, n_exps, host_budget);
}

// Clears the ranks of the case's blocks while it lives and puts the earlier ones back when it ends.
struct rank_scope {
    int              first_block;
    std::vector<int> prior;

    explicit rank_scope(int first_block_) : first_block(first_block_) {
        for (int b = 0; b < n_blocks; ++b) {
            for (int e = 0; e < n_exps; ++e) {
                prior.push_back(ggml_sycl::get_expert_popularity_rank(first_block + b, e));
                ggml_sycl::set_expert_popularity_rank(first_block + b, e, -1);
            }
        }
    }

    rank_scope(const rank_scope &)             = delete;
    rank_scope & operator=(const rank_scope &) = delete;

    ~rank_scope() {
        for (int b = 0; b < n_blocks; ++b) {
            for (int e = 0; e < n_exps; ++e) {
                ggml_sycl::set_expert_popularity_rank(first_block + b, e, prior[static_cast<size_t>(b * n_exps + e)]);
            }
        }
    }
};

static bool resident(const ggml_sycl::placement_plan & plan, int layer, int expert) {
    const auto gate = plan.lookup_expert_placement(layer, expert, ggml_sycl::expert_tensor_role::GATE);
    const auto up   = plan.lookup_expert_placement(layer, expert, ggml_sycl::expert_tensor_role::UP);
    const auto down = plan.lookup_expert_placement(layer, expert, ggml_sycl::expert_tensor_role::DOWN);
    return gate.found() && up.found() && down.found() && gate.on_device && up.on_device && down.on_device;
}

// Each block's device triplets, in block order.
static std::vector<size_t> block_slots(const ggml_sycl::placement_plan & plan, int first_block) {
    std::vector<size_t> slots(n_blocks, 0);
    for (int b = 0; b < n_blocks; ++b) {
        for (int e = 0; e < n_exps; ++e) {
            slots[static_cast<size_t>(b)] += resident(plan, first_block + b, e) ? 1 : 0;
        }
    }
    return slots;
}

static size_t total(const std::vector<size_t> & slots) {
    size_t n = 0;
    for (size_t s : slots) {
        n += s;
    }
    return n;
}

// The split the spread order gives `n` device triplets of one size: rank-major, so every block holds n / n_blocks and
// the first n % n_blocks blocks one more.
static std::vector<size_t> even_split(size_t n) {
    std::vector<size_t> slots(n_blocks, n / n_blocks);
    for (size_t b = 0; b < n % n_blocks; ++b) {
        slots[b]++;
    }
    return slots;
}

// The split the layer-first order gives `n` device triplets of one size: each block filled before the next.
static std::vector<size_t> layer_first_split(size_t n) {
    std::vector<size_t> slots(n_blocks, 0);
    for (size_t b = 0; b < slots.size() && n > 0; ++b) {
        slots[b] = std::min<size_t>(n, n_exps);
        n -= slots[b];
    }
    return slots;
}

static std::string text(const std::vector<size_t> & slots) {
    std::string s;
    for (size_t v : slots) {
        s += (s.empty() ? "" : ",") + std::to_string(v);
    }
    return s;
}

// Whether every block's device triplets are its `slots` best: the experts whose rank, rank_of(block index, expert),
// is below the block's device count.
template <typename rank_fn>
static bool residents_are_best_ranked(const ggml_sycl::placement_plan & plan, int first_block, rank_fn rank_of) {
    const std::vector<size_t> slots = block_slots(plan, first_block);
    for (int b = 0; b < n_blocks; ++b) {
        for (int e = 0; e < n_exps; ++e) {
            const bool best = static_cast<size_t>(rank_of(b, e)) < slots[static_cast<size_t>(b)];
            if (resident(plan, first_block + b, e) != best) {
                return false;
            }
        }
    }
    return true;
}

// The (block, expert) order of the plan's routed-expert entries, one item per triplet: the materialization order,
// which is the order the pack walked.
static std::vector<std::pair<int, int>> triplet_order(const ggml_sycl::placement_plan & plan) {
    std::vector<std::pair<int, int>> order;
    for (const auto & e : plan.entries) {
        if (e.expert_id < 0) {
            continue;
        }
        const std::pair<int, int> key{ e.layer_id, e.expert_id };
        if (order.empty() || order.back() != key) {
            order.push_back(key);
        }
    }
    return order;
}

// The spread order of unranked blocks: (expert, block).
static std::vector<std::pair<int, int>> spread_order(int first_block) {
    std::vector<std::pair<int, int>> order;
    for (int e = 0; e < n_exps; ++e) {
        for (int b = 0; b < n_blocks; ++b) {
            order.push_back({ first_block + b, e });
        }
    }
    return order;
}

// The first difference between two plans' placements and host figures, or empty when they are the same plan.
static std::string plan_difference(const ggml_sycl::placement_plan & a, const ggml_sycl::placement_plan & b) {
    if (a.entries.size() != b.entries.size()) {
        return "entries " + std::to_string(a.entries.size()) + " vs " + std::to_string(b.entries.size());
    }
    for (size_t i = 0; i < a.entries.size(); ++i) {
        const ggml_sycl::placement_entry & x = a.entries[i];
        const ggml_sycl::placement_entry & y = b.entries[i];
        if (x.name != y.name || x.layer_id != y.layer_id || x.expert_id != y.expert_id || x.on_device != y.on_device ||
            x.target_device != y.target_device || x.layout != y.layout || x.dst_size != y.dst_size ||
            x.vram_charge_size != y.vram_charge_size || x.host_backing != y.host_backing) {
            return "entry " + std::to_string(i) + " (" + x.name + " vs " + y.name + ")";
        }
    }
    if (a.vram_bytes != b.vram_bytes || a.weight_vram_bytes != b.weight_vram_bytes || a.host_bytes != b.host_bytes) {
        return "the device or host charge";
    }
    if (a.host_zone_weight_bytes != b.host_zone_weight_bytes || a.host_planned_bytes != b.host_planned_bytes) {
        return "the host plan";
    }
    return std::string();
}

// Whether `line` ends with `tail`.
static bool ends_with(const std::string & line, const std::string & tail) {
    return line.size() >= tail.size() && line.compare(line.size() - tail.size(), tail.size(), tail) == 0;
}

// The number a log line prints after `key`, or SIZE_MAX when the line does not carry the key.
static size_t printed_field(const std::string & line, const char * key) {
    const size_t at = line.find(key);
    if (at == std::string::npos) {
        return SIZE_MAX;
    }
    return static_cast<size_t>(std::strtoull(line.c_str() + at + std::strlen(key), nullptr, 10));
}

// `plan` holding `n` swap-headroom triplets of `bound` bytes each, with its WEIGHT zone written as its terms' total()
// and its host figures re-recorded, as the planner's hold writes them.
static ggml_sycl::placement_plan with_headroom(const ggml_sycl::placement_plan & plan, size_t n, size_t bound) {
    ggml_sycl::placement_plan held       = plan;
    held.moe_swap_host_headroom_triplets = n;
    held.moe_swap_host_headroom_bytes    = n * bound;
    held.host_zone_weight_bytes          = ggml_sycl::placement_plan_host_weight_zone_terms(held).total();
    ggml_sycl::placement_plan_rerecord_host_zone_terms(held);
    return held;
}
}  // namespace spread_case

// The switch off is the layer-first plan; on, with no ranks, every block gets an equal share of the device slots
// within one, filled with its lowest-numbered experts, and no more device bytes; on, with one block ranked, that block
// keeps its best-ranked experts and the others their lowest-numbered ones. Thirteen triplets fit the budget. The cases
// carry no MemAvailable sample, so P3's margin cannot be kept: the spread plan holds no swap headroom and its line says
// why.
static bool run_moe_spread_order_test() {
    using namespace spread_case;
    using ring_room_case::log_line_counter;
    bool             ok = true;
    const rank_scope ranks(first);
    const size_t     budget = 13 * triplet + triplet / 2;

    {
        log_line_counter order_lines("expert order:");
        log_line_counter headroom_lines("spread swap headroom:");
        const auto       off   = plan_for(budget, false);
        const auto       slots = block_slots(off, first);
        if (slots != layer_first_split(13) || off.moe_spread) {
            printf("FAIL: spread off: blocks hold %s device triplets (want the layer-first %s), moe_spread=%d\n",
                   text(slots).c_str(), text(layer_first_split(13)).c_str(), off.moe_spread ? 1 : 0);
            ok = false;
        }
        if (!residents_are_best_ranked(off, first, [](int, int e) { return e; })) {
            printf("FAIL: spread off: a block's device triplets are not its lowest-numbered experts\n");
            ok = false;
        }
        if (off.moe_block_device_slots.size() != static_cast<size_t>(n_blocks) ||
            off.moe_block_device_slots[1].device_slots != 5 || off.moe_block_device_slots[0].layer_id != first) {
            printf("FAIL: spread off: the plan's per-block record has %zu blocks, want 4 with block %d first\n",
                   off.moe_block_device_slots.size(), first);
            ok = false;
        }
        if (off.moe_swap_host_headroom_triplets != 0 || off.moe_swap_host_headroom_bytes != 0 ||
            order_lines.count != 0 || headroom_lines.count != 0) {
            printf(
                "FAIL: spread off: headroom %zu triplets %zu bytes, %zu order lines, %zu headroom lines (want none)\n",
                off.moe_swap_host_headroom_triplets, off.moe_swap_host_headroom_bytes, order_lines.count,
                headroom_lines.count);
            ok = false;
        }
    }

    const auto off = plan_for(budget, false);
    {
        log_line_counter order_line(
            "[PLACEMENT-MOE] expert order: mode=spread hotness=spread(rank,layer,expert) blocks=4 ranked_blocks=0 "
            "device_slots=13 per_block_min=3 (3 blocks) per_block_max=4 (1 block)\n");
        log_line_counter headroom_line("[PLACEMENT-MOE] spread swap headroom: triplets=");
        log_line_counter no_sample_line(
            "; none held: no MemAvailable sample, so P3's margin cannot be kept (host_budget=");
        const auto on    = plan_for(budget, true);
        const auto slots = block_slots(on, first);
        if (!on.moe_spread || slots != even_split(13)) {
            printf("FAIL: spread on, no ranks: blocks hold %s device triplets (want %s), moe_spread=%d\n",
                   text(slots).c_str(), text(even_split(13)).c_str(), on.moe_spread ? 1 : 0);
            ok = false;
        }
        if (!residents_are_best_ranked(on, first, [](int, int e) { return e; })) {
            printf("FAIL: spread on, no ranks: a block's device triplets are not its lowest-numbered experts\n");
            ok = false;
        }
        if (on.weight_vram_bytes > off.weight_vram_bytes) {
            printf("FAIL: spread on, no ranks: %zu device weight bytes, more than the layer-first plan's %zu\n",
                   on.weight_vram_bytes, off.weight_vram_bytes);
            ok = false;
        }
        if (triplet_order(on) != spread_order(first)) {
            printf("FAIL: spread on, no ranks: the entries are not in the spread order (expert, block)\n");
            ok = false;
        }
        if (order_line.count != 1 || headroom_line.count != 1) {
            printf(
                "FAIL: spread on, no ranks: %zu order lines with the expected text, %zu headroom lines (want 1, 1)\n",
                order_line.count, headroom_line.count);
            ok = false;
        }
        if (on.moe_swap_host_headroom_triplets != 0 || on.moe_swap_host_headroom_bytes != 0 ||
            no_sample_line.count != 1) {
            printf(
                "FAIL: spread on, no MemAvailable sample: headroom %zu triplets %zu bytes, %zu lines naming the "
                "missing sample (want 0, 0, 1)\n",
                on.moe_swap_host_headroom_triplets, on.moe_swap_host_headroom_bytes, no_sample_line.count);
            ok = false;
        }
    }

    {
        // Block 21 ranked best-last: its expert 7 is its most popular. The other blocks stay unranked.
        for (int e = 0; e < n_exps; ++e) {
            ggml_sycl::set_expert_popularity_rank(first + 1, e, n_exps - 1 - e);
        }
        log_line_counter order_line(
            "[PLACEMENT-MOE] expert order: mode=spread hotness=spread(rank,layer,expert) "
            "blocks=4 ranked_blocks=1 device_slots=13 ");
        const auto on    = plan_for(budget, true);
        const auto slots = block_slots(on, first);
        for (int e = 0; e < n_exps; ++e) {
            ggml_sycl::set_expert_popularity_rank(first + 1, e, -1);
        }
        if (slots != even_split(13)) {
            printf("FAIL: spread on, block 21 ranked: blocks hold %s device triplets (want %s)\n", text(slots).c_str(),
                   text(even_split(13)).c_str());
            ok = false;
        }
        const auto rank_of = [](int b, int e) {
            return b == 1 ? n_exps - 1 - e : e;
        };
        if (!residents_are_best_ranked(on, first, rank_of)) {
            printf(
                "FAIL: spread on, block 21 ranked: block 21 must keep its best-ranked experts (7, 6, 5) and the "
                "others their lowest-numbered ones\n");
            ok = false;
        }
        if (order_line.count != 1) {
            printf("FAIL: spread on, block 21 ranked: %zu order lines name one ranked block (want 1)\n",
                   order_line.count);
            ok = false;
        }
    }
    if (ok) {
        printf(
            "PASS: the spread switch off keeps the layer-first plan; on, every block gets an equal share of the device "
            "slots, filled with its best-ranked experts or its lowest-numbered ones\n");
    }
    return ok;
}

// A model whose routed experts all fit plans the same in both modes, and the order line says why the order stayed.
static bool run_moe_spread_fits_whole_test() {
    using namespace spread_case;
    using ring_room_case::log_line_counter;
    const rank_scope ranks(first);
    const size_t     budget = n_blocks * n_exps * triplet + triplet;
    log_line_counter order_line(
        "[PLACEMENT-MOE] expert order: mode=layer-first hotness=static(layer,expert) blocks=4 ranked_blocks=0 "
        "device_slots=32 per_block_min=8 (4 blocks) per_block_max=8 (4 blocks); the switch is on, but every routed "
        "expert fits, so the order stays layer-first\n");
    log_line_counter  headroom_lines("spread swap headroom:");
    const auto        off  = plan_for(budget, false);
    const auto        on   = plan_for(budget, true);
    const std::string diff = plan_difference(off, on);
    bool              ok   = true;
    if (!diff.empty() || on.moe_spread || total(block_slots(on, first)) != static_cast<size_t>(n_blocks * n_exps)) {
        printf(
            "FAIL: a model that fits whole must plan the same in both modes: %s differs, moe_spread=%d, %zu of 32 "
            "device triplets\n",
            diff.empty() ? "nothing" : diff.c_str(), on.moe_spread ? 1 : 0, total(block_slots(on, first)));
        ok = false;
    }
    if (on.moe_swap_host_headroom_bytes != 0 || order_line.count != 1 || headroom_lines.count != 0) {
        printf(
            "FAIL: a model that fits whole: headroom %zu bytes, %zu order lines with the reason, %zu headroom lines "
            "(want 0, 1, 0)\n",
            on.moe_swap_host_headroom_bytes, order_line.count, headroom_lines.count);
        ok = false;
    }
    if (ok) {
        printf("PASS: a MoE model that fits whole plans the same with the spread switch on as off\n");
    }
    return ok;
}

// The spread plan's swap headroom in the host WEIGHT zone: one extra triplet per device expert slot, each at its
// members' device charge plus a TLSF grain, held when the host plan can afford it and capped to what keeps both rooms
// when it cannot. The experts are 32 MiB a role, so the 24 slots want 2.25 GiB, more than one 2 GiB chunk of the
// commit's rounding. A roomy plan holds them all, and its headroom line and ledger line print the finished plan's
// figures. A budget that leaves only the reserve above the plan without headroom caps on the reserve, and one a byte
// short of that holds none. A MemAvailable_pre that leaves only P3's margin above that plan caps on P3.
static bool run_moe_spread_swap_headroom_test() {
    using namespace spread_case;
    using ring_room_case::log_line_counter;
    constexpr size_t big_role   = 32ull * 1024ull * 1024ull;
    constexpr size_t big_slots  = 24;
    constexpr size_t big_budget = big_slots * 3 * big_role + big_role;
    constexpr size_t bound      = 3 * (big_role + 256);  // each member's charge plus one TLSF grain
    constexpr size_t mem_pre    = 256 * gib;
    constexpr size_t reserve    = 2 * gib;               // host_reserve's floor, above 1% of every budget here
    constexpr size_t p3_margin  = 29 * gib;              // P3's 24 GiB floor and 5 GiB runtime allowance
    const rank_scope ranks(first);
    bool             ok = true;

    const auto off = plan_for(big_budget, false, big_role, 64 * gib, mem_pre);
    char       needle[160];
    std::snprintf(needle, sizeof(needle), "[PLACEMENT-MOE] spread swap headroom: triplets=%zu bytes=%zu ", big_slots,
                  big_slots * bound);
    log_line_counter headroom_line(needle);
    log_line_counter cap_lines("; capped from ");
    log_line_counter ledger_line("[HOST-LEDGER] device=0 plan host_budget=");
    const auto       spread = plan_for(big_budget, true, big_role, 64 * gib, mem_pre);

    // The spread plan's own lines: the counters go on counting the later cases' lines.
    const std::vector<std::string> headroom_printed = headroom_line.lines;
    const std::vector<std::string> ledger_printed   = ledger_line.lines;
    const size_t                   cap_count        = cap_lines.count;

    // The spread plan without headroom: its term taken out and its host figures re-recorded.
    const ggml_sycl::placement_plan bare = with_headroom(spread, 0, bound);
    {
        const auto   slots   = block_slots(spread, first);
        const auto   terms   = ggml_sycl::placement_plan_host_weight_zone_terms(spread);
        const size_t planned = ggml_sycl::placement_plan_host_planned_bytes(spread);
        if (!spread.moe_spread || slots != even_split(big_slots)) {
            printf("FAIL: swap headroom: the spread plan's blocks hold %s device triplets (want %s)\n",
                   text(slots).c_str(), text(even_split(big_slots)).c_str());
            ok = false;
        }
        if (spread.moe_swap_host_headroom_triplets != big_slots ||
            spread.moe_swap_host_headroom_bytes != big_slots * bound || terms.swap_headroom != big_slots * bound ||
            spread.host_zone_weight_bytes != off.host_zone_weight_bytes + big_slots * bound ||
            spread.host_planned_bytes != planned) {
            printf(
                "FAIL: swap headroom: held %zu triplets %zu bytes, WEIGHT term %zu, zone %zu (want %zu triplets, %zu "
                "bytes, zone %zu), host_planned %zu vs its terms' %zu\n",
                spread.moe_swap_host_headroom_triplets, spread.moe_swap_host_headroom_bytes, terms.swap_headroom,
                spread.host_zone_weight_bytes, big_slots, big_slots * bound,
                off.host_zone_weight_bytes + big_slots * bound, spread.host_planned_bytes, planned);
            ok = false;
        }
        if (headroom_printed.size() != 1 || cap_count != 0 || ledger_printed.size() != 1) {
            printf(
                "FAIL: swap headroom: %zu headroom lines with the held figures, %zu cap lines, %zu ledger plan lines "
                "(want 1, 0, 1)\n",
                headroom_printed.size(), cap_count, ledger_printed.size());
            ok = false;
        } else {
            // Both lines print the finished plan's figures, so the ledger's host_planned_bytes counts the headroom:
            // it is above the plan without headroom's, since 24 triplets need more than the zone's rounding slack.
            const std::string & held_text   = headroom_printed[0];
            const std::string & ledger_text = ledger_printed[0];
            if (printed_field(held_text, " triplets=") != spread.moe_swap_host_headroom_triplets ||
                printed_field(held_text, " bytes=") != spread.moe_swap_host_headroom_bytes ||
                printed_field(held_text, " weight_zone_total=") != spread.host_zone_weight_bytes ||
                printed_field(held_text, " host_planned_bytes=") != spread.host_planned_bytes ||
                printed_field(ledger_text, " host_planned_bytes=") != spread.host_planned_bytes ||
                spread.host_planned_bytes <= bare.host_planned_bytes) {
                printf(
                    "FAIL: swap headroom: the printed figures are not the plan's (triplets=%zu bytes=%zu "
                    "weight_zone_total=%zu host_planned_bytes=%zu, %zu without headroom); the lines:\n%s%s",
                    spread.moe_swap_host_headroom_triplets, spread.moe_swap_host_headroom_bytes,
                    spread.host_zone_weight_bytes, spread.host_planned_bytes, bare.host_planned_bytes,
                    held_text.c_str(), ledger_text.c_str());
                ok = false;
            }
        }
    }
    {
        // Room for the plan without headroom and the reserve, and no more: the plan keeps the reserve and holds fewer
        // triplets than it wants, one more would take the reserve, and the line prints both rooms at the count held.
        // P3 has room to spare, so the line names the reserve alone.
        const size_t     budget = bare.host_planned_bytes + reserve;
        log_line_counter cap_line("; capped from 24 triplets (");
        log_line_counter reserve_line("): one more would take the host budget's reserve (host_budget=");
        const auto       on = plan_for(big_budget, true, big_role, budget, mem_pre);
        if (budget / 100 > reserve) {
            printf("FAIL: swap headroom cap: the case's host budget %zu sets a reserve above 2 GiB\n", budget);
            ok = false;
        }
        const size_t held = on.moe_swap_host_headroom_triplets;
        if (held >= big_slots || on.moe_swap_host_headroom_bytes != held * bound ||
            on.host_planned_bytes + reserve > budget) {
            printf(
                "FAIL: swap headroom cap: held %zu of 24 triplets, %zu bytes, host_planned %zu + reserve %zu "
                "against budget %zu\n",
                held, on.moe_swap_host_headroom_bytes, on.host_planned_bytes, reserve, budget);
            ok = false;
        }
        const ggml_sycl::placement_plan more = with_headroom(on, held + 1, bound);
        if (more.host_planned_bytes + reserve <= budget || more.host_planned_bytes + p3_margin > mem_pre) {
            printf("FAIL: swap headroom cap: %zu triplets would not take the reserve alone (host_planned %zu)\n",
                   held + 1, more.host_planned_bytes);
            ok = false;
        }
        if (cap_line.count != 1 || reserve_line.count != 1) {
            printf("FAIL: swap headroom cap: %zu cap lines, %zu naming the reserve (want 1, 1)\n", cap_line.count,
                   reserve_line.count);
            ok = false;
        } else if (on.host_planned_bytes + reserve <= budget &&
                   (printed_field(cap_line.lines[0], " fit_room=") != budget - reserve - on.host_planned_bytes ||
                    printed_field(cap_line.lines[0], " p3_room=") != mem_pre - p3_margin - on.host_planned_bytes)) {
            printf(
                "FAIL: swap headroom cap: the line's rooms are not the plan's at %zu triplets (fit_room=%zu "
                "p3_room=%zu): %s",
                held, budget - reserve - on.host_planned_bytes, mem_pre - p3_margin - on.host_planned_bytes,
                cap_line.lines[0].c_str());
            ok = false;
        }
    }
    {
        // A budget a byte short of that: the plan without headroom already takes the reserve, so none is held, the
        // host figure stays that plan's, and the line names the reserve as the room taken: P3 has room to spare.
        const size_t     budget = bare.host_planned_bytes + reserve - 1;
        log_line_counter none_line(
            "; none held: the host plan without headroom already takes the host budget's reserve (host_budget=");
        const auto on = plan_for(big_budget, true, big_role, budget, mem_pre);
        if (on.moe_swap_host_headroom_triplets != 0 || on.moe_swap_host_headroom_bytes != 0 ||
            on.host_planned_bytes != bare.host_planned_bytes || none_line.count != 1) {
            printf(
                "FAIL: swap headroom, none held: %zu triplets %zu bytes, host_planned %zu (want 0, 0, %zu), %zu lines "
                "saying why (want 1)\n",
                on.moe_swap_host_headroom_triplets, on.moe_swap_host_headroom_bytes, on.host_planned_bytes,
                bare.host_planned_bytes, none_line.count);
            ok = false;
        }
    }
    {
        // A roomy budget and a MemAvailable_pre that leaves P3's margin above the plan without headroom and no more, so
        // P3 is the binding side. The commit rounds the WEIGHT zone up to whole chunks, so the plan holds the triplets
        // that fit the zone's rounding slack, which grow no host figure, fewer than 24. One more would take P3's
        // margin while the budget's reserve stays, and the line prints a p3_room of 0.
        const size_t     mem_tight = bare.host_planned_bytes + p3_margin;
        log_line_counter p3_line("): one more would take P3's margin (host_budget=");
        const auto       on   = plan_for(big_budget, true, big_role, 64 * gib, mem_tight);
        const size_t     held = on.moe_swap_host_headroom_triplets;
        if (held >= big_slots || on.moe_swap_host_headroom_bytes != held * bound ||
            on.host_planned_bytes != bare.host_planned_bytes) {
            printf(
                "FAIL: swap headroom P3 cap: held %zu of 24 triplets, %zu bytes, host_planned %zu (want the plan "
                "without headroom's %zu)\n",
                held, on.moe_swap_host_headroom_bytes, on.host_planned_bytes, bare.host_planned_bytes);
            ok = false;
        }
        const ggml_sycl::placement_plan more = with_headroom(on, held + 1, bound);
        if (more.host_planned_bytes + p3_margin <= mem_tight || more.host_planned_bytes + reserve > 64 * gib) {
            printf("FAIL: swap headroom P3 cap: %zu triplets would not take P3's margin alone (host_planned %zu)\n",
                   held + 1, more.host_planned_bytes);
            ok = false;
        }
        if (p3_line.count != 1) {
            printf("FAIL: swap headroom P3 cap: %zu lines naming P3's margin (want 1)\n", p3_line.count);
            ok = false;
        } else if (on.host_planned_bytes + reserve <= 64 * gib &&
                   (printed_field(p3_line.lines[0], " p3_room=") != 0 ||
                    printed_field(p3_line.lines[0], " fit_room=") != 64 * gib - reserve - on.host_planned_bytes)) {
            printf("FAIL: swap headroom P3 cap: the line's rooms are not the plan's (fit_room=%zu p3_room=0): %s",
                   64 * gib - reserve - on.host_planned_bytes, p3_line.lines[0].c_str());
            ok = false;
        }
    }
    if (ok) {
        printf(
            "PASS: a spread plan holds host WEIGHT room for one triplet per device expert slot, prints the figures it "
            "holds, and caps to keep the host budget's reserve and P3's margin, saying which\n");
    }
    return ok;
}

// A spread plan with a lazy STORAGE table: a 128 GiB table at 4 KiB a row, which the host budget cannot hold whole.
// The tables are decided before the headroom and fill a STORAGE cache to the smaller of the two rooms the host plan
// leaves, here the budget's, so what the code holds is the triplets that fit the WEIGHT zone's chunk-rounding slack,
// which the commit already counts: the headroom grows no host figure and takes none of the table's room, whose cache
// keeps the slots it has with the switch off. That is fewer than the 24 triplets the plan wants, none included, since
// 24 need more than one 2 GiB chunk, and one more would take the budget's reserve.
static bool run_moe_spread_swap_headroom_lazy_storage_test() {
    using namespace spread_case;
    using ring_room_case::log_line_counter;
    constexpr size_t big_role   = 32ull * 1024ull * 1024ull;
    constexpr size_t big_slots  = 24;
    constexpr size_t big_budget = big_slots * 3 * big_role + big_role;
    constexpr size_t bound      = 3 * (big_role + 256);  // each member's charge plus one TLSF grain
    constexpr size_t host       = 64 * gib;
    constexpr size_t mem_pre    = 256 * gib;
    constexpr size_t reserve    = 2 * gib;   // host_reserve's floor, above 1% of the budget
    constexpr size_t p3_margin  = 29 * gib;  // P3's 24 GiB floor and 5 GiB runtime allowance
    constexpr size_t row_size   = 4096;
    const rank_scope ranks(first);
    bool             ok = true;

    // A ring-less pin: the table is STORAGE-eligible and the block ring is charged at its mapped need.
    const ggml_sycl::lazy_test_coverage_pin pin = ggml_sycl::ggml_sycl_test_make_coverage_pin(0);
    ggml_sycl::placement_lazy_table_info    table;
    table.name           = "blk.20.spread_lazy_table";
    table.type           = GGML_TYPE_F32;
    table.ne[0]          = static_cast<int64_t>(row_size / sizeof(float));
    table.ne[1]          = static_cast<int64_t>(128 * gib / row_size);
    table.ne[2]          = 1;
    table.ne[3]          = 1;
    table.row_size       = row_size;
    table.rows_per_token = 1;
    table.consumer_layer = first;
    table.table_bytes    = 128 * gib;

    const auto plan = [&](bool spread) {
        ggml_sycl::placement_kv_info kv = kv_info(spread, mem_pre);
        kv.lazy_tables.push_back(table);
        return ggml_sycl::compute_placement_plan(inventory(first, big_role), big_budget, 0, kv, nullptr, n_exps, host,
                                                 pin.pin());
    };
    const auto       off = plan(false);
    log_line_counter cap_line("): one more would take the host budget's reserve (host_budget=");
    const auto       on = plan(true);

    const bool storage = on.lazy_tables.size() == 1 && off.lazy_tables.size() == 1 && on.lazy_refusal.empty() &&
                         on.lazy_tables[0].residency == ggml_sycl::lazy_residency::STORAGE &&
                         on.lazy_tables[0].cache_slots > on.lazy_tables[0].cache_floor_slots;
    if (!storage || !on.moe_spread) {
        printf(
            "FAIL: swap headroom with a lazy table: vacuous fixture: %zu tables, refusal '%s', moe_spread=%d (want "
            "one STORAGE table whose cache holds more than its floor)\n",
            on.lazy_tables.size(), on.lazy_refusal.c_str(), on.moe_spread ? 1 : 0);
        return false;
    }
    const size_t                    held = on.moe_swap_host_headroom_triplets;
    const ggml_sycl::placement_plan bare = with_headroom(on, 0, bound);
    if (held >= big_slots || on.moe_swap_host_headroom_bytes != held * bound ||
        on.host_planned_bytes != bare.host_planned_bytes || on.host_planned_bytes + reserve > host) {
        printf(
            "FAIL: swap headroom with a lazy table: held %zu of 24 triplets, %zu bytes, host_planned %zu (want the "
            "plan without headroom's %zu, within the budget's reserve)\n",
            held, on.moe_swap_host_headroom_bytes, on.host_planned_bytes, bare.host_planned_bytes);
        ok = false;
    }
    if (on.lazy_tables[0].cache_slots != off.lazy_tables[0].cache_slots) {
        printf("FAIL: swap headroom with a lazy table: the table's cache holds %zu slots, %zu with the switch off\n",
               on.lazy_tables[0].cache_slots, off.lazy_tables[0].cache_slots);
        ok = false;
    }
    if (on.host_planned_bytes + reserve <= host && host - reserve - on.host_planned_bytes >= bound) {
        printf(
            "FAIL: swap headroom with a lazy table: the table left %zu bytes of the budget's room, a triplet or more\n",
            host - reserve - on.host_planned_bytes);
        ok = false;
    }
    const ggml_sycl::placement_plan more = with_headroom(on, held + 1, bound);
    if (more.host_planned_bytes + reserve <= host || more.host_planned_bytes + p3_margin > mem_pre ||
        cap_line.count != 1) {
        printf(
            "FAIL: swap headroom with a lazy table: %zu triplets plan %zu host bytes, which must take the reserve "
            "alone; %zu lines naming the reserve (want 1)\n",
            held + 1, more.host_planned_bytes, cap_line.count);
        ok = false;
    }
    if (ok) {
        printf(
            "PASS: a spread plan with a lazy STORAGE table holds only the swap headroom that fits the WEIGHT zone's "
            "rounding slack and takes none of the table's room\n");
    }
    return ok;
}

// The spread swap headroom leaves the context's host-tier KV its room (llama.cpp-fqis): it is held within the budget
// less that KV, so the KV check after it cannot withdraw a pin the headroom itself overfilled. Block 20 also carries
// an attention weight, whose one layer of KV, 512 bytes a cell, is on the device at n_ctx 512; the kv info's per-layer
// truth gives every other slot no K/V of its own. The context of 16 Mi cells needs 8 GiB, which the device cannot hold,
// and its room is refused (unpriced untyped experts at the training context), so all of it is the host's: 8 GiB and its
// 6 MiB bound. The host budget holds the plan without headroom, its reserve and that KV. With no context the plan holds
// all 24 triplets in that room; with the context it holds only those that fit the WEIGHT zone's rounding slack, which
// grow no host figure, and the cap line names the KV.
static bool run_moe_spread_swap_headroom_context_host_kv_test() {
    using namespace spread_case;
    using ring_room_case::log_line_counter;
    constexpr size_t   big_role      = 32ull * 1024ull * 1024ull;
    constexpr size_t   big_slots     = 24;
    constexpr size_t   attn_bytes    = 64 * 1024;
    constexpr size_t   cell          = 512;  // 128 K and 128 V f16 elements a cell
    constexpr size_t   kv_at_512     = 512 * cell;
    constexpr size_t   big_budget    = big_slots * 3 * big_role + big_role + attn_bytes + kv_at_512;
    constexpr size_t   bound         = 3 * (big_role + 256);  // each member's charge plus one TLSF grain
    constexpr size_t   mem_pre       = 256 * gib;
    constexpr size_t   reserve       = 2 * gib;               // host_reserve's floor, above 1% of the budget
    constexpr uint32_t n_ctx_context = 16u << 20;
    const size_t       kv_host       = size_t(n_ctx_context) * cell + ggml_sycl::kv_host_alloc_slack_per_layer;
    const rank_scope   ranks(first);
    bool               ok = true;

    std::vector<std::pair<std::string, size_t>> inv = inventory(first, big_role);
    inv.push_back({ "blk." + std::to_string(first) + ".attn_q.weight", attn_bytes });
    const auto plan = [&](uint32_t ctx, size_t host_budget) {
        ggml_sycl::placement_kv_info kv = kv_info(true, mem_pre);
        kv.n_layer                      = first + n_blocks;
        kv.n_embd_k_gqa                 = 128;
        kv.n_embd_v_gqa                 = 128;
        kv.n_ctx                        = 512;
        kv.n_ctx_context                = ctx;
        kv.n_ctx_context_is_default     = ctx != 0;
        kv.n_expert_used                = 1;
        for (int slot = 0; slot < first + n_blocks; ++slot) {
            const bool attends = slot == first;
            kv.layer_kind.push_back(attends ? GGML_SYCL_KV_LAYER_FULL : GGML_SYCL_KV_LAYER_SHARED);
            kv.layer_k_width.push_back(attends ? 128 : 0);
            kv.layer_v_width.push_back(attends ? 128 : 0);
        }
        return ggml_sycl::compute_placement_plan(inv, big_budget, 0, kv, nullptr, n_exps, host_budget);
    };
    const size_t bare_planned = with_headroom(plan(0, 64 * gib), 0, bound).host_planned_bytes;
    const size_t host         = bare_planned + reserve + kv_host;

    const auto       none = plan(0, host);
    log_line_counter cap_line("): one more would take the host budget's reserve (host_budget=");
    const auto       context = plan(n_ctx_context, host);
    const size_t     held    = context.moe_swap_host_headroom_triplets;
    if (block_slots(context, first) != even_split(big_slots) || context.kv_context_reserve_bytes != 0 ||
        context.kv_context_host_bytes != kv_host || none.kv_context_host_bytes != 0 ||
        none.moe_swap_host_headroom_triplets != big_slots) {
        printf(
            "FAIL: swap headroom and host-tier KV: vacuous fixture: blocks %s (want %s), held room %zu (want 0), "
            "host-tier KV %zu (want %zu) and %zu with no context (want 0), %zu triplets held with no context (want "
            "%zu)\n",
            text(block_slots(context, first)).c_str(), text(even_split(big_slots)).c_str(),
            context.kv_context_reserve_bytes, context.kv_context_host_bytes, kv_host, none.kv_context_host_bytes,
            none.moe_swap_host_headroom_triplets, big_slots);
        return false;
    }
    if (held >= big_slots || context.host_planned_bytes != with_headroom(context, 0, bound).host_planned_bytes ||
        context.host_planned_bytes + context.kv_context_host_bytes + reserve > host) {
        printf(
            "FAIL: swap headroom and host-tier KV: held %zu of 24 triplets, host plan %zu (%zu without headroom) + "
            "host-tier KV %zu + reserve %zu against budget %zu\n",
            held, context.host_planned_bytes, with_headroom(context, 0, bound).host_planned_bytes,
            context.kv_context_host_bytes, reserve, host);
        ok = false;
    }
    if (cap_line.count != 1 || printed_field(cap_line.lines[0], " kv_context_host=") != kv_host ||
        printed_field(cap_line.lines[0], " fit_room=") != host - kv_host - reserve - context.host_planned_bytes) {
        printf(
            "FAIL: swap headroom and host-tier KV: %zu cap lines (want 1) printing kv_context_host=%zu and the "
            "fit_room=%zu the KV leaves; first: %s",
            cap_line.count, kv_host, host - kv_host - reserve - context.host_planned_bytes,
            cap_line.lines.empty() ? "none\n" : cap_line.lines[0].c_str());
        ok = false;
    }
    if (ok) {
        printf(
            "PASS: a spread plan holds its swap headroom within the budget less the context's host-tier KV: %zu "
            "triplets with the KV, 24 without\n",
            held);
    }
    return ok;
}

// A spread plan whose routed host experts stay mapped holds no swap headroom: a swap can admit only a pinned host
// triplet, so none can be issued there, and room held for one would only shrink what the mapped working set has. The
// ring-room case's cold expert class refuses its lazy table, so the pinned plan, which holds headroom, is withdrawn:
// the plan kept holds none, says why on its headroom line, and sizes its WEIGHT zone without the term. The opt-out
// keeps the experts mapped from the start, so its one headroom line holds none. The stay-mapped line names the
// swap-headroom lines only with the switch on; off, it is the line the planner printed before the switch existed.
static bool run_moe_spread_stay_mapped_holds_no_headroom_test() {
    using namespace ring_room_case;
    using spread_case::ends_with;
    using spread_case::printed_field;
    bool ok = true;

    // The pinned plan needs the variable unset, whatever the shell exported; the guard puts it back.
    env_var_scope_guard pin_env("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
    unsetenv("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, weight_slot, 0, 0, 1);
    const size_t charge = triplet_charge(plan_for(base + 2 * static_cast<size_t>(n_triplets) * ring_bytes, q4_0_bit));
    const size_t budget = base + 40 * charge;
    const double mb     = 1024.0 * 1024.0;

    struct planned {
        ggml_sycl::placement_plan plan;
        std::vector<std::string>  headroom;  // its swap-headroom lines
        std::vector<std::string>  stay;      // its stay-mapped lines
    };

    // A mapping load with a roomy host budget and MemAvailable_pre, so a pinned spread plan holds every triplet it
    // wants. `cold` adds a cold expert class and one lazy table, which that class refuses.
    const auto make = [&](bool spread, bool cold) {
        ggml_sycl::placement_kv_info kv = kv_info(q4_0_bit, 0);
        kv.moe_spread                   = spread;
        kv.host_mem_available_pre       = size_t(256) << 30;
        if (cold) {
            kv.cold_expert_class = true;
            ggml_sycl::placement_lazy_table_info table;
            table.name           = "blk.0.cold_table";
            table.table_bytes    = size_t(1) << 20;
            table.consumer_layer = 0;
            kv.lazy_tables.push_back(table);
        }
        log_line_counter headroom("[PLACEMENT-MOE] spread swap headroom: ");
        log_line_counter stay(stay_mapped_line);
        planned          out;
        out.plan     = plan_mapping_of(inventory(), n_exps, kv, budget, size_t(64) << 30);
        out.headroom = headroom.lines;
        out.stay     = stay.lines;
        return out;
    };
    const char * none_held = "; none held: the routed host experts stay mapped";

    const planned       on    = make(true, true);
    const backing_count c     = count_backings(on.plan);
    const auto          terms = ggml_sycl::placement_plan_host_weight_zone_terms(on.plan);
    if (!on.plan.moe_spread || on.plan.lazy_refusal != "cold-set-not-implemented" || c.host == 0 ||
        c.host_pinned != 0 || on.plan.moe_stream_ring_reserve_bytes == 0) {
        printf(
            "FAIL: spread stay-mapped: vacuous fixture: moe_spread=%d, refusal '%s', host %zu, pinned %zu, ring room "
            "%zu (want a spread plan with ring room whose lazy table refuses and whose host experts stay mapped)\n",
            on.plan.moe_spread ? 1 : 0, on.plan.lazy_refusal.c_str(), c.host, c.host_pinned,
            on.plan.moe_stream_ring_reserve_bytes);
        ok = false;
    }
    if (on.plan.moe_swap_host_headroom_triplets != 0 || on.plan.moe_swap_host_headroom_bytes != 0 ||
        terms.swap_headroom != 0 || on.plan.host_zone_weight_bytes != terms.total()) {
        printf(
            "FAIL: spread stay-mapped: held %zu triplets %zu bytes, WEIGHT term %zu, zone %zu vs its terms' %zu "
            "(want 0, 0, 0 and the terms' total)\n",
            on.plan.moe_swap_host_headroom_triplets, on.plan.moe_swap_host_headroom_bytes, terms.swap_headroom,
            on.plan.host_zone_weight_bytes, terms.total());
        ok = false;
    }
    // The pinned plan's line, holding triplets, is the positive control; the plan kept's line holds none and says why.
    const bool lines_ok = on.headroom.size() == 2 && printed_field(on.headroom[0], " triplets=") != 0 &&
                          printed_field(on.headroom[0], " triplets=") != SIZE_MAX &&
                          on.headroom[0].find(none_held) == std::string::npos &&
                          printed_field(on.headroom[1], " triplets=") == 0 &&
                          on.headroom[1].find(none_held) != std::string::npos &&
                          printed_field(on.headroom[1], " weight_zone_total=") == on.plan.host_zone_weight_bytes &&
                          printed_field(on.headroom[1], " host_planned_bytes=") == on.plan.host_planned_bytes;
    if (!lines_ok) {
        printf(
            "FAIL: spread stay-mapped: %zu headroom lines (want 2: the pinned plan's, holding triplets, then the plan "
            "kept's, holding none because its host experts stay mapped, with its zone %zu and host plan %zu):\n",
            on.headroom.size(), on.plan.host_zone_weight_bytes, on.plan.host_planned_bytes);
        for (const std::string & line : on.headroom) {
            printf("  %s", line.c_str());
        }
        ok = false;
    }
    const std::string on_clause =
        " MB of window-ring room stays held. The host-ledger, lazy-table and swap-headroom lines above describe the "
        "pinned plan, which is not kept; the lines after this one describe the plan kept\n";
    if (on.stay.size() != 1 || !ends_with(on.stay[0], on_clause)) {
        printf("FAIL: spread stay-mapped: %zu stay-mapped lines (want 1 naming the swap-headroom lines)%s%s\n",
               on.stay.size(), on.stay.empty() ? "" : ": ", on.stay.empty() ? "" : on.stay[0].c_str());
        ok = false;
    }

    // The opt-out never pins, so its plan is mapped when the hold first runs.
    planned opt_out;
    {
        env_var_scope_guard off_env("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
        setenv("GGML_SYCL_MOE_PIN_HOST_EXPERTS", "0", 1);
        opt_out = make(true, false);
    }
    if (!opt_out.plan.moe_spread || opt_out.plan.moe_swap_host_headroom_bytes != 0 || opt_out.headroom.size() != 1 ||
        opt_out.headroom[0].find(none_held) == std::string::npos || !opt_out.stay.empty()) {
        printf(
            "FAIL: spread stay-mapped opt-out: moe_spread=%d, headroom %zu bytes, %zu headroom lines, %zu stay-mapped "
            "lines (want 1, 0, 1 saying the host experts stay mapped, 0)\n",
            opt_out.plan.moe_spread ? 1 : 0, opt_out.plan.moe_swap_host_headroom_bytes, opt_out.headroom.size(),
            opt_out.stay.size());
        ok = false;
    }

    // The switch off: no headroom line, and the stay-mapped line is the one printed before the switch existed.
    const planned off = make(false, true);
    char          tail[320];
    std::snprintf(tail, sizeof(tail),
                  "%.1f MB of experts go back to the mapping, and %.1f MB of window-ring room stays held. The "
                  "host-ledger and lazy-table lines above describe the pinned plan, which is not kept; the lines after "
                  "this one describe the plan kept\n",
                  count_backings(off.plan).host_src / mb, off.plan.moe_stream_ring_reserve_bytes / mb);
    const std::string want_off =
        "[PLACEMENT] routed host experts stay mapped, so prompts run them on the CPU: a lazy table refuses the pinned "
        "plan: " +
        ggml_sycl::placement_lazy_refusal_text(off.plan) + ". " + tail;
    if (off.plan.moe_spread || !off.headroom.empty() || off.stay.size() != 1 || off.stay[0] != want_off) {
        printf(
            "FAIL: spread stay-mapped, switch off: moe_spread=%d, %zu headroom lines, %zu stay-mapped lines (want 0, "
            "0, 1); want the line\n%sgot\n%s",
            off.plan.moe_spread ? 1 : 0, off.headroom.size(), off.stay.size(), want_off.c_str(),
            off.stay.empty() ? "(none)\n" : off.stay[0].c_str());
        ok = false;
    }

    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, 0, 0, 0, 0);
    if (ok) {
        printf(
            "PASS: a spread plan whose routed host experts stay mapped holds no swap headroom and says why, and the "
            "stay-mapped line names the swap-headroom lines only with the switch on\n");
    }
    return ok;
}

// A multi-device plan keeps the layer-first order with the switch on: its pack picks each expert's card by its layer
// (the layer's own card in LAYER mode, a whole-layer target in EXPERT mode) and holds the room per card. So it plans
// the same as with the switch off, holds no swap headroom, and its order line says why, in both modes. The mock gives
// the two devices a direct peer path, so the planner takes its general branch, not the whole-layer one; the second
// device's tiny VRAM leaves device 0 with only some of the experts. It runs outside the shared mock's guard, which
// does not nest.
static bool run_multi_device_moe_spread_keeps_layer_first_test() {
    using namespace spread_case;
    using ring_room_case::log_line_counter;
    const size_t primary = 13 * triplet + triplet / 2;

    ggml_sycl_device_info info = make_mock_sycl_info(2);
    for (int src = 0; src < 2; ++src) {
        for (int dst = 0; dst < 2; ++dst) {
            info.peer_links[src][dst].same_sycl_context  = true;
            info.peer_links[src][dst].l0_can_access_peer = true;
        }
    }
    ggml_sycl::test_sycl_info_override_guard    info_guard(info);
    const rank_scope                            ranks(0);
    const std::vector<ggml_sycl::device_budget> devices = {
        { 0, primary,     primary,     1.0, true },
        { 1, triplet / 2, triplet / 2, 1.0, true },
    };
    using ggml_sycl::multi_gpu_mode;

    struct mode_case {
        multi_gpu_mode mode;
        const char *   name;
        const char *   reason;
    };

    const mode_case cases[] = {
        { multi_gpu_mode::LAYER,  "LAYER",  "the multi-device pack puts each expert on its layer's card first" },
        { multi_gpu_mode::EXPERT, "EXPERT", "the multi-device pack gives complete layers to one card first"    },
    };
    bool ok = true;
    for (const mode_case & c : cases) {
        const auto plan = [&](bool spread) {
            return ggml_sycl::compute_multi_device_plan(devices, inventory(0), n_blocks, c.mode, kv_info(spread),
                                                        nullptr, n_exps, ggml_sycl::host_ledger_budget());
        };
        const std::string reason_text =
            std::string("; the switch is on, but ") + c.reason + ", so the order stays layer-first\n";
        const auto        off = plan(false);
        log_line_counter  cohesive_lines("cohesive complete-layer MoE placement");
        log_line_counter  order_lines("[PLACEMENT-MOE-MULTI] expert order: ");
        log_line_counter  headroom_lines("spread swap headroom:");
        const auto        on   = plan(true);
        const std::string diff = plan_difference(off, on);
        const size_t      n    = total(block_slots(on, 0));
        if (cohesive_lines.count != 0 || n == 0 || n >= static_cast<size_t>(n_blocks * n_exps)) {
            printf(
                "FAIL: multi device %s, spread on: vacuous fixture: %zu whole-layer branch lines, %zu of 32 device "
                "triplets\n",
                c.name, cohesive_lines.count, n);
            ok = false;
        }
        if (!diff.empty() || on.moe_spread || on.moe_swap_host_headroom_triplets != 0 ||
            on.moe_swap_host_headroom_bytes != 0 || headroom_lines.count != 0) {
            printf(
                "FAIL: multi device %s, spread on: must plan as with the switch off: %s differs, moe_spread=%d, "
                "headroom %zu triplets %zu bytes, %zu headroom lines (want none)\n",
                c.name, diff.empty() ? "nothing" : diff.c_str(), on.moe_spread ? 1 : 0,
                on.moe_swap_host_headroom_triplets, on.moe_swap_host_headroom_bytes, headroom_lines.count);
            ok = false;
        }
        const std::string order = order_lines.lines.empty() ? std::string() : order_lines.lines[0];
        if (order_lines.count != 1 || order.find("mode=layer-first ") == std::string::npos ||
            !ends_with(order, reason_text)) {
            printf("FAIL: multi device %s, spread on: %zu order lines (want 1, layer-first, ending \"%s\"): %s", c.name,
                   order_lines.count, c.reason, order.empty() ? "none\n" : order.c_str());
            ok = false;
        }
    }
    if (ok) {
        printf(
            "PASS: a multi-device plan keeps the layer-first order with the spread switch on, in LAYER and EXPERT "
            "mode, and says why\n");
    }
    return ok;
}

// A budget that fits both dense weights and one layer's KV: the dense weights are placed first, so the second layer
// keeps its weights on the device and only its KV goes to the host tier.
static bool run_dense_weights_before_kv_test() {
    using namespace kv_order_case;
    const std::vector<std::pair<std::string, size_t>> dense_only = {
        { "blk.0.attn_q.weight", dense_bytes },
        { "blk.1.attn_q.weight", dense_bytes },
    };
    const size_t budget = 2 * dense_bytes + kv_at_512;
    const auto   plan   = ggml_sycl::compute_placement_plan(dense_only, budget, 0, kv_info(0), nullptr, 0,
                                                            ggml_sycl::host_ledger_budget());
    if (plan.get_layer_device(0) != 0 || plan.get_layer_device(1) != 0) {
        printf("FAIL: KV must never push a dense layer to the host: layer devices %d/%d\n", plan.get_layer_device(0),
               plan.get_layer_device(1));
        return false;
    }
    if (plan.get_kv_device(0) != 0 || plan.get_kv_device(1) != -1 || plan.kv_vram_bytes != kv_at_512 ||
        plan.kv_host_bytes != kv_at_512) {
        printf(
            "FAIL: the KV that does not fit beside the dense weights goes to the host tier: kv %d/%d vram=%zu "
            "host=%zu\n",
            plan.get_kv_device(0), plan.get_kv_device(1), plan.kv_vram_bytes, plan.kv_host_bytes);
        return false;
    }
    printf("PASS: dense weights are placed before KV\n");
    return true;
}

// llama.cpp-c6g7: a dense model that misses the card by a little keeps every layer on it and gives the gather-only
// embedding table (token_embd: one GET_ROWS per ubatch, one row per token) to the host. The figures are Glimmer 30B
// Q8_0 on the B70 at -c 4096: 52 layers of 490.4 MiB, an untied 1362.7 MiB token_embd, an output head of the same
// size, and a 28207 MiB shared KV+weight zone, which is about 149 MiB short of everything.
namespace embd_host_case {
constexpr size_t MiB         = 1024 * 1024;
constexpr int    n_layers    = 52;
constexpr size_t layer_bytes = 4904 * MiB / 10;
constexpr size_t table_bytes = 13627 * MiB / 10;
constexpr size_t norm_bytes  = 6656 * 4;
constexpr size_t zone        = 28207 * MiB;
constexpr size_t kv_width    = 160;

// A tied table is also the output head: the loader carries no output.weight and does not mark the table gather-only.
static std::vector<ggml_sycl::placement_tensor_info> inventory(bool tied = false) {
    std::vector<ggml_sycl::placement_tensor_info> inv;
    ggml_sycl::placement_tensor_info              table("token_embd.weight", table_bytes);
    table.get_rows_only = !tied;
    inv.push_back(table);
    if (!tied) {
        inv.push_back(ggml_sycl::placement_tensor_info("output.weight", table_bytes));
    }
    inv.push_back(ggml_sycl::placement_tensor_info("output_norm.weight", norm_bytes));
    for (int l = 0; l < n_layers; ++l) {
        inv.push_back(ggml_sycl::placement_tensor_info("blk." + std::to_string(l) + ".attn_q.weight", layer_bytes));
    }
    return inv;
}

static ggml_sycl::placement_kv_info kv_info(uint32_t n_ctx_context) {
    ggml_sycl::placement_kv_info kv{};
    kv.n_layer       = n_layers;
    kv.n_embd_k_gqa  = kv_width;
    kv.n_embd_v_gqa  = kv_width;
    kv.n_ctx         = 512;
    kv.n_ubatch      = 512;
    kv.n_ctx_context = n_ctx_context;
    kv.layer_kind.assign(n_layers, GGML_SYCL_KV_LAYER_FULL);
    kv.layer_k_width.assign(n_layers, kv_width);
    kv.layer_v_width.assign(n_layers, kv_width);
    return kv;
}

static ggml_sycl::placement_plan plan_for(const std::vector<ggml_sycl::placement_tensor_info> & inv,
                                          size_t                                                budget,
                                          uint32_t                                              n_ctx_context = 4096) {
    return ggml_sycl::compute_placement_plan(inv, budget, 0, kv_info(n_ctx_context), nullptr, 0,
                                             ggml_sycl::host_ledger_budget());
}

static bool on_device(const ggml_sycl::placement_plan & plan, const std::string & name) {
    const ggml_sycl::placement_entry * e = plan.find_dense_entry(name);
    return e != nullptr && e->on_device && e->target_device == 0;
}

static bool on_host(const ggml_sycl::placement_plan & plan, const std::string & name) {
    const ggml_sycl::placement_entry * e = plan.find_dense_entry(name);
    return e != nullptr && !e->on_device && e->target_device == -1;
}

static int layers_on_device(const ggml_sycl::placement_plan & plan, int n) {
    int count = 0;
    for (int l = 0; l < n; ++l) {
        count += plan.get_layer_device(l) == 0;
    }
    return count;
}

// Every entry where the other plan has it, and the same device and host totals.
static bool same_placement(const ggml_sycl::placement_plan & a, const ggml_sycl::placement_plan & b) {
    if (a.entries.size() != b.entries.size() || a.vram_bytes != b.vram_bytes || a.host_bytes != b.host_bytes ||
        a.kv_vram_bytes != b.kv_vram_bytes || a.kv_context_reserve_bytes != b.kv_context_reserve_bytes) {
        return false;
    }
    for (size_t i = 0; i < a.entries.size(); ++i) {
        if (a.entries[i].name != b.entries[i].name || a.entries[i].expert_id != b.entries[i].expert_id ||
            a.entries[i].on_device != b.entries[i].on_device ||
            a.entries[i].target_device != b.entries[i].target_device) {
            return false;
        }
    }
    return true;
}

static bool run_gather_only_table_goes_to_host_first_test() {
    bool ok = true;

    // The measured shape: everything but the table stays, and the KV and the context's room with it.
    const auto short_by_a_little = plan_for(inventory(), zone);
    if (!on_host(short_by_a_little, "token_embd.weight") || !on_device(short_by_a_little, "output.weight") ||
        layers_on_device(short_by_a_little, n_layers) != n_layers || short_by_a_little.kv_host_bytes != 0 ||
        short_by_a_little.weight_vram_bytes < n_layers * layer_bytes + table_bytes ||
        short_by_a_little.kv_context_reserve_bytes != n_layers * (4096 - 512) * 2 * kv_width * 2) {
        printf(
            "FAIL: a model short of the zone by a little must keep all %d layers and put token_embd on the host: "
            "%d layers on the device, token_embd %s, kv host %zu, room %zu\n",
            n_layers, layers_on_device(short_by_a_little, n_layers),
            on_host(short_by_a_little, "token_embd.weight") ? "host" : "device", short_by_a_little.kv_host_bytes,
            short_by_a_little.kv_context_reserve_bytes);
        ok = false;
    }

    // A model that fits is planned as before: the role changes nothing.
    std::vector<ggml_sycl::placement_tensor_info> unmarked = inventory();
    for (auto & t : unmarked) {
        t.get_rows_only = false;
    }
    const size_t roomy = zone + table_bytes;
    const auto   fits  = plan_for(inventory(), roomy);
    if (!on_device(fits, "token_embd.weight") || layers_on_device(fits, n_layers) != n_layers ||
        !same_placement(fits, plan_for(unmarked, roomy))) {
        printf("FAIL: a model that fits must be planned as before, table on the device\n");
        ok = false;
    }

    // A tied table is the output head's operand, so it has no host executor cheaper than a layer: a layer goes.
    const auto tied = plan_for(inventory(/*tied=*/true), zone - table_bytes);
    if (!on_device(tied, "token_embd.weight") || layers_on_device(tied, n_layers) != n_layers - 1) {
        printf("FAIL: a tied table stays on the device and the last layer goes: %d layers, token_embd %s\n",
               layers_on_device(tied, n_layers), on_host(tied, "token_embd.weight") ? "host" : "device");
        ok = false;
    }

    // Still short after the table: the table goes, and only then the last layers.
    const auto still_short = plan_for(inventory(), 26000 * MiB);
    if (!on_host(still_short, "token_embd.weight") || !on_device(still_short, "output.weight") ||
        layers_on_device(still_short, n_layers) != n_layers - 2) {
        printf("FAIL: with the table gone the layers still short go to the host: %d layers, token_embd %s\n",
               layers_on_device(still_short, n_layers), on_host(still_short, "token_embd.weight") ? "host" : "device");
        ok = false;
    }

    // A context whose KV does not fit beside the weights even without the table: the table goes, every layer stays,
    // and the room holds what is left (KV never moves a dense layer).
    const auto big_context = plan_for(inventory(), zone, 65536);
    if (!on_host(big_context, "token_embd.weight") || layers_on_device(big_context, n_layers) != n_layers ||
        big_context.kv_host_bytes != 0 ||
        big_context.kv_context_reserve_bytes >= n_layers * (65536 - 512) * 2 * kv_width * 2 ||
        big_context.kv_context_reserve_bytes == 0) {
        printf("FAIL: a large context keeps every layer and gives it the table's room: %d layers, room %zu, table %s\n",
               layers_on_device(big_context, n_layers), big_context.kv_context_reserve_bytes,
               on_host(big_context, "token_embd.weight") ? "host" : "device");
        ok = false;
    }

    // The room the table leaves stays free for a Q8_0 model: only Q4_0 dense weights get a oneDNN WOQ second copy,
    // which is why the Q4_0 plan is the control.
    const auto typed = [](ggml_type type) {
        std::vector<ggml_sycl::placement_tensor_info> inv = inventory();
        for (auto & t : inv) {
            t.type  = type;
            t.ne[0] = 6656;
            t.ne[1] = static_cast<int64_t>(t.size / 6656);
        }
        return inv;
    };
    const auto q8 = plan_for(typed(GGML_TYPE_Q8_0), zone);
    if (!on_host(q8, "token_embd.weight") || q8.optional_layout_vram_bytes(-1) != 0) {
        printf("FAIL: a Q8_0 model must leave the table's room free, optional layouts %zu bytes\n",
               q8.optional_layout_vram_bytes(-1));
        ok = false;
    }
#if GGML_SYCL_DNNL
    const auto q4 = plan_for(typed(GGML_TYPE_Q4_0), zone);
    if (!on_host(q4, "token_embd.weight") || q4.optional_layout_vram_bytes(-1) == 0) {
        printf("FAIL: the Q4_0 control must fill the table's room with WOQ copies\n");
        ok = false;
    }
#endif

    // A MoE model whose dense part fits is planned as before; one whose dense part does not gives up the table first.
    {
        ggml_sycl::placement_tensor_info table("token_embd.weight", kv_order_case::dense_bytes);
        table.get_rows_only = true;
        ggml_sycl::placement_tensor_info plain("token_embd.weight", kv_order_case::dense_bytes);

        std::vector<ggml_sycl::placement_tensor_info> moe_marked = { table };
        std::vector<ggml_sycl::placement_tensor_info> moe_plain  = { plain };
        for (const auto & item : kv_order_case::inventory()) {
            moe_marked.push_back(ggml_sycl::placement_tensor_info(item.first, item.second));
            moe_plain.push_back(ggml_sycl::placement_tensor_info(item.first, item.second));
        }
        const size_t dense_part =
            3 * kv_order_case::dense_bytes + 2 * kv_order_case::kv_at_512 + 2 * kv_order_case::kv_extra_layer;
        const auto moe_plan = [](const std::vector<ggml_sycl::placement_tensor_info> & inv, size_t budget) {
            return ggml_sycl::compute_placement_plan(inv, budget, 0, kv_order_case::kv_info(4096), nullptr,
                                                     kv_order_case::n_experts, ggml_sycl::host_ledger_budget());
        };
        // The second budget holds three triplets only without the table, so a table placed after the experts would
        // lose its place to the third.
        for (const size_t budget : { dense_part + 3 * kv_order_case::triplet_bytes + 1,
                                     dense_part + 3 * kv_order_case::triplet_bytes + 1 - kv_order_case::dense_bytes }) {
            const auto marked_fits = moe_plan(moe_marked, budget);
            if (!on_device(marked_fits, "token_embd.weight") ||
                !same_placement(marked_fits, moe_plan(moe_plain, budget))) {
                printf("FAIL: a MoE model whose dense part fits must be planned as before (budget %zu)\n", budget);
                ok = false;
            }
        }
        const auto marked_short = moe_plan(moe_marked, dense_part - kv_order_case::dense_bytes);
        if (!on_host(marked_short, "token_embd.weight") || marked_short.get_layer_device(0) != 0 ||
            marked_short.get_layer_device(1) != 0 || marked_short.get_kv_device(1) != 0 ||
            marked_short.kv_host_bytes != 0) {
            printf("FAIL: a MoE model short of its dense part gives up the table first: table %s, layers %d/%d\n",
                   on_host(marked_short, "token_embd.weight") ? "host" : "device", marked_short.get_layer_device(0),
                   marked_short.get_layer_device(1));
            ok = false;
        }
    }

    if (ok) {
        printf("PASS: a gather-only table goes to the host before a layer\n");
    }
    return ok;
}
}  // namespace embd_host_case

// A KV cache slot lives where the weight layer that executes it lives, and the layer pays for every slot it executes.
// The synthetic model has Inkling 2 Mini's shape: 24 weight layers, each with one dense attention weight, and 48 FULL
// KV slots, the core layers 6..17 running three passes (slots 24..35 and 36..47 run layers 6..17 again).
// placement_kv_info::layer_phys maps a slot to its layer.
namespace kv_slot_case {
constexpr int    n_phys      = 24;
constexpr int    n_slot      = 48;
constexpr int    core_start  = 6;
constexpr int    core_end    = 18;
constexpr size_t dense_bytes = kv_order_case::dense_bytes;
constexpr size_t kv_slot     = kv_order_case::kv_at_512;       // one FULL slot at the planning n_ctx 512
constexpr size_t kv_extra    = kv_order_case::kv_extra_layer;  // what the opening n_ctx 4096 adds to one slot

static int loop_layer_of(int slot) {
    return slot < n_phys ? slot : core_start + (slot - n_phys) % (core_end - core_start);
}

static std::vector<int32_t> loop_map() {
    std::vector<int32_t> map;
    for (int s = 0; s < n_slot; ++s) {
        map.push_back(loop_layer_of(s));
    }
    return map;
}

// One dense attention weight per layer; `big_layer`, when given, carries `big_bytes` instead.
static std::vector<std::pair<std::string, size_t>> inventory(int n_layers, int big_layer = -1, size_t big_bytes = 0) {
    std::vector<std::pair<std::string, size_t>> inv;
    for (int l = 0; l < n_layers; ++l) {
        inv.push_back({ "blk." + std::to_string(l) + ".attn_q.weight", l == big_layer ? big_bytes : dense_bytes });
    }
    return inv;
}

static ggml_sycl::placement_kv_info kv_info(uint32_t             n_slots,
                                            std::vector<int32_t> layer_phys,
                                            uint32_t             n_ctx_context = 0) {
    ggml_sycl::placement_kv_info kv{};
    kv.n_layer       = n_slots;
    kv.n_embd_k_gqa  = kv_order_case::kv_width;
    kv.n_embd_v_gqa  = kv_order_case::kv_width;
    kv.n_ctx         = 512;
    kv.n_ubatch      = 512;
    kv.n_ctx_context = n_ctx_context;
    kv.layer_kind.assign(n_slots, GGML_SYCL_KV_LAYER_FULL);
    kv.layer_k_width.assign(n_slots, kv_order_case::kv_width);
    kv.layer_v_width.assign(n_slots, kv_order_case::kv_width);
    kv.layer_phys = std::move(layer_phys);
    return kv;
}

// The slots in [0, n_slots) whose KV the plan puts on `device` (-1: the host tier).
static int count_slots_on(const ggml_sycl::placement_plan & plan, int n_slots, int device) {
    int n = 0;
    for (int s = 0; s < n_slots; ++s) {
        n += plan.get_kv_device(s) == device;
    }
    return n;
}
}  // namespace kv_slot_case

// The Inkling shape on one device: with room, every slot's KV is on the device and charged; with room for the dense
// weights and 30 slots, the slots are decided one by one in slot order, so slots 30..47 are the host's; and the room of
// the opening context is held for all 48 slots.
static bool run_kv_slot_lives_with_its_layer_test() {
    using namespace kv_slot_case;
    bool ok = true;

    const size_t roomy    = n_phys * dense_bytes + n_slot * kv_slot + kv_slot;
    const auto roomy_plan = ggml_sycl::compute_placement_plan(inventory(n_phys), roomy, 0, kv_info(n_slot, loop_map()),
                                                              nullptr, 0, ggml_sycl::host_ledger_budget());
    for (int s = 0; s < n_slot; ++s) {
        if (roomy_plan.get_kv_device(s) != 0) {
            printf("FAIL: with room, slot %d (layer %d) must have its KV on device 0 with its layer, got %d\n", s,
                   loop_layer_of(s), roomy_plan.get_kv_device(s));
            ok = false;
            break;
        }
    }
    if (roomy_plan.kv_vram_bytes != n_slot * kv_slot || roomy_plan.kv_host_bytes != 0) {
        printf("FAIL: with room the plan charges 48 slots on the device: kv vram=%zu host=%zu, want %zu and 0\n",
               roomy_plan.kv_vram_bytes, roomy_plan.kv_host_bytes, n_slot * kv_slot);
        ok = false;
    }

    const size_t tight    = n_phys * dense_bytes + 30 * kv_slot;
    const auto tight_plan = ggml_sycl::compute_placement_plan(inventory(n_phys), tight, 0, kv_info(n_slot, loop_map()),
                                                              nullptr, 0, ggml_sycl::host_ledger_budget());
    bool       order_ok   = true;
    for (int s = 0; s < n_slot; ++s) {
        order_ok = order_ok && tight_plan.get_kv_device(s) == (s < 30 ? 0 : -1);
    }
    if (!order_ok || tight_plan.kv_vram_bytes != 30 * kv_slot || tight_plan.kv_host_bytes != 18 * kv_slot) {
        printf(
            "FAIL: room for 30 slots puts slots 0..29 on the device and charges 48 slots: %d slots on device, "
            "slot 29 on %d, slot 30 on %d, kv vram=%zu host=%zu, want 30, 0, -1, %zu and %zu\n",
            count_slots_on(tight_plan, n_slot, 0), tight_plan.get_kv_device(29), tight_plan.get_kv_device(30),
            tight_plan.kv_vram_bytes, tight_plan.kv_host_bytes, 30 * kv_slot, 18 * kv_slot);
        ok = false;
    }

    const size_t with_room = n_phys * dense_bytes + n_slot * (kv_slot + kv_extra);
    const auto   room_plan =
        ggml_sycl::compute_placement_plan(inventory(n_phys), with_room, 0, kv_info(n_slot, loop_map(), 4096), nullptr,
                                          0, ggml_sycl::host_ledger_budget());
    if (room_plan.kv_context_reserve_bytes != n_slot * kv_extra || count_slots_on(room_plan, n_slot, 0) != n_slot) {
        printf("FAIL: the opening context's room covers 48 slots: held %zu bytes with %d slots on device, want %zu\n",
               room_plan.kv_context_reserve_bytes, count_slots_on(room_plan, n_slot, 0), n_slot * kv_extra);
        ok = false;
    }

    if (ok) {
        printf("PASS: every KV slot lives on the device of the layer that executes it and is charged there\n");
    }
    return ok;
}

// A slot is eligible for device KV only while the layer that executes it has its weights on that device. Layer 6
// does not fit the device here, so its three slots (6, 30 and 42) are the host's, though the card has room for them.
static bool run_kv_slot_of_host_layer_test() {
    using namespace kv_slot_case;
    const size_t big    = 64u * 1024u * 1024u;
    const size_t budget = (n_phys - 1) * dense_bytes + n_slot * kv_slot + kv_slot;
    const auto   plan   = ggml_sycl::compute_placement_plan(
        inventory(n_phys, 6, big), budget, 0, kv_info(n_slot, loop_map()), nullptr, 0, ggml_sycl::host_ledger_budget());
    bool ok = plan.get_layer_device(6) == -1 && plan.get_layer_device(5) == 0 && plan.get_layer_device(7) == 0;
    for (int s = 0; s < n_slot; ++s) {
        ok = ok && plan.get_kv_device(s) == (loop_layer_of(s) == 6 ? -1 : 0);
    }
    ok = ok && plan.kv_vram_bytes == (n_slot - 3) * kv_slot && plan.kv_host_bytes == 3 * kv_slot;
    if (!ok) {
        printf(
            "FAIL: a host layer's slots are host slots: layer 6 on %d, slots 6/30/42 on %d/%d/%d, slot 18 on %d, "
            "kv vram=%zu host=%zu, want -1, -1/-1/-1, 0, %zu and %zu\n",
            plan.get_layer_device(6), plan.get_kv_device(6), plan.get_kv_device(30), plan.get_kv_device(42),
            plan.get_kv_device(18), plan.kv_vram_bytes, plan.kv_host_bytes, (n_slot - 3) * kv_slot, 3 * kv_slot);
        return false;
    }
    printf("PASS: the slots of a host layer are host slots whatever room the card has\n");
    return true;
}

// The modulo loop of nanbeige and metis16: 4 weight layers run twice, so slot s runs layer s % 4. With room for the
// dense weights and 6 slots, slots 0..5 are on the device and the plan charges all 8.
static bool run_kv_slot_modulo_map_test() {
    using namespace kv_slot_case;
    const std::vector<int32_t> map   = { 0, 1, 2, 3, 0, 1, 2, 3 };
    const size_t               roomy = 4 * dense_bytes + 8 * kv_slot;
    const size_t               tight = 4 * dense_bytes + 6 * kv_slot;
    const auto room_plan  = ggml_sycl::compute_placement_plan(inventory(4), roomy, 0, kv_info(8, map), nullptr, 0,
                                                              ggml_sycl::host_ledger_budget());
    const auto tight_plan = ggml_sycl::compute_placement_plan(inventory(4), tight, 0, kv_info(8, map), nullptr, 0,
                                                              ggml_sycl::host_ledger_budget());
    bool       ok         = count_slots_on(room_plan, 8, 0) == 8 && room_plan.kv_vram_bytes == 8 * kv_slot;
    for (int s = 0; s < 8; ++s) {
        ok = ok && tight_plan.get_kv_device(s) == (s < 6 ? 0 : -1);
    }
    ok = ok && tight_plan.kv_vram_bytes == 6 * kv_slot && tight_plan.kv_host_bytes == 2 * kv_slot;
    if (!ok) {
        printf(
            "FAIL: the modulo map charges 8 slots: with room %d on device (kv vram=%zu); tight slots 5/6 on %d/%d, "
            "kv vram=%zu host=%zu, want 8 (%zu), 0/-1, %zu and %zu\n",
            count_slots_on(room_plan, 8, 0), room_plan.kv_vram_bytes, tight_plan.get_kv_device(5),
            tight_plan.get_kv_device(6), tight_plan.kv_vram_bytes, tight_plan.kv_host_bytes, 8 * kv_slot, 6 * kv_slot,
            2 * kv_slot);
        return false;
    }
    printf("PASS: a modulo slot map puts each slot with its layer and charges every slot\n");
    return true;
}

// A model whose slots are its layers plans the same with no map and with the identity map, at a roomy, a tight and a
// room-holding budget.
static bool run_kv_slot_identity_map_test() {
    using namespace kv_slot_case;
    std::vector<int32_t> identity;
    for (int l = 0; l < n_phys; ++l) {
        identity.push_back(l);
    }

    struct budget_case {
        size_t   budget;
        uint32_t n_ctx_context;
    };

    const budget_case cases[] = {
        { n_phys * dense_bytes + n_phys * kv_slot + kv_slot,    0    },
        { n_phys * dense_bytes + 10 * kv_slot,                  0    },
        { n_phys * dense_bytes + n_phys * (kv_slot + kv_extra), 4096 },
    };
    bool ok = true;
    for (const budget_case & c : cases) {
        const auto none =
            ggml_sycl::compute_placement_plan(inventory(n_phys), c.budget, 0, kv_info(n_phys, {}, c.n_ctx_context),
                                              nullptr, 0, ggml_sycl::host_ledger_budget());
        const auto same  = ggml_sycl::compute_placement_plan(inventory(n_phys), c.budget, 0,
                                                             kv_info(n_phys, identity, c.n_ctx_context), nullptr, 0,
                                                             ggml_sycl::host_ledger_budget());
        const bool equal = none.kv_device == same.kv_device && none.layer_device == same.layer_device &&
                           none.kv_vram_bytes == same.kv_vram_bytes && none.kv_host_bytes == same.kv_host_bytes &&
                           none.kv_context_reserve_bytes == same.kv_context_reserve_bytes &&
                           none.vram_bytes == same.vram_bytes && none.host_bytes == same.host_bytes &&
                           none.kv_layer_count() == same.kv_layer_count();
        if (!equal) {
            printf(
                "FAIL: the identity map must plan as no map (budget %zu, n_ctx_context %u): kv vram %zu/%zu host "
                "%zu/%zu room %zu/%zu slots %zu/%zu\n",
                c.budget, c.n_ctx_context, none.kv_vram_bytes, same.kv_vram_bytes, none.kv_host_bytes,
                same.kv_host_bytes, none.kv_context_reserve_bytes, same.kv_context_reserve_bytes, none.kv_layer_count(),
                same.kv_layer_count());
            ok = false;
        }
    }
    if (ok) {
        printf("PASS: the identity slot map plans exactly as no map\n");
    }
    return ok;
}

// The multi-device planner moves a layer's slots with the layer: every slot's KV is on its layer's device, the layer
// is charged for each of its slots, and each block counts the KV of every slot its layers execute and is owned by its
// execution device. Device 1 ranks first and has room for layers 0..8 and two more short layers with their slots
// (a short layer is 64 KiB of weights and one 256 KiB slot, a looped one three slots), so the layers split across
// both cards with looped layers on each: a plan that put every layer on one card could not tell a slot that follows
// its layer from a slot that lands on the only card there is.
static bool run_multi_device_kv_slot_block_test() {
    using namespace kv_slot_case;
    constexpr size_t                            mib     = 1024u * 1024u;
    const std::vector<ggml_sycl::device_budget> devices = {
        { 0, 64u * mib, 64u * mib, 1.0, true },
        { 1, 5u * mib,  64u * mib, 4.0, true },
    };
    const auto kv = kv_info(n_slot, loop_map());
    const auto plan =
        ggml_sycl::compute_multi_device_plan(devices, inventory(n_phys), n_slot, ggml_sycl::multi_gpu_mode::LAYER, kv,
                                             nullptr, 0, ggml_sycl::host_ledger_budget());

    int layers_on[2] = { 0, 0 };
    int looped_on[2] = { 0, 0 };
    for (int l = 0; l < n_phys; ++l) {
        const int device = plan.get_layer_device(l);
        if (device == 0 || device == 1) {
            layers_on[device]++;
            looped_on[device] += l >= core_start && l < core_end ? 1 : 0;
        }
    }
    if (looped_on[0] == 0 || looped_on[1] == 0 || layers_on[0] + layers_on[1] != n_phys) {
        printf(
            "FAIL: precondition: the plan must split the layers across both cards with looped layers on each: "
            "layers on 0/1 %d/%d, looped layers on 0/1 %d/%d\n",
            layers_on[0], layers_on[1], looped_on[0], looped_on[1]);
        return false;
    }

    bool ok = true;
    for (int s = 0; s < n_slot; ++s) {
        const int layer_device = plan.get_layer_device(loop_layer_of(s));
        if (layer_device < 0 || plan.get_kv_device(s) != layer_device) {
            printf("FAIL: slot %d must be on its layer %d's device %d, got %d\n", s, loop_layer_of(s), layer_device,
                   plan.get_kv_device(s));
            ok = false;
            break;
        }
    }
    // Every block that holds a looped layer, on either card, counts the KV of all the slots its layers execute.
    int looped_blocks_on[2] = { 0, 0 };
    for (const auto & block : plan.layer_blocks) {
        size_t block_kv = 0;
        bool   looped   = false;
        for (int s = 0; s < n_slot; ++s) {
            const int l = loop_layer_of(s);
            block_kv += l >= block.start_layer && l <= block.end_layer ? kv_slot : 0;
            looped = looped || (s >= n_phys && l >= block.start_layer && l <= block.end_layer);
        }
        if (!looped) {
            continue;
        }
        if (block.kv_bytes != block_kv || block.kv_device != block.execution_device) {
            printf(
                "FAIL: the block of layers %d..%d counts its layers' %zu slot bytes and its KV owner is its "
                "executor: kv=%zu owner=%d exec=%d\n",
                block.start_layer, block.end_layer, block_kv, block.kv_bytes, block.kv_device, block.execution_device);
            ok = false;
        }
        if (block.execution_device == 0 || block.execution_device == 1) {
            looped_blocks_on[block.execution_device]++;
        }
    }
    if (looped_blocks_on[0] == 0 || looped_blocks_on[1] == 0) {
        printf("FAIL: a block that holds looped layers on each card: %d on device 0, %d on device 1\n",
               looped_blocks_on[0], looped_blocks_on[1]);
        ok = false;
    }
    if (plan.kv_vram_bytes != n_slot * kv_slot) {
        printf("FAIL: the multi-device plan charges 48 slots: kv vram=%zu, want %zu\n", plan.kv_vram_bytes,
               n_slot * kv_slot);
        ok = false;
    }
    if (ok) {
        printf("PASS: the multi-device planner moves a layer's slots with the layer and counts them in its block\n");
    }
    return ok;
}

// The backend takes the map from the inventory libllama fills: one entry per KV slot, each a weight layer id below the
// slot count. An identity map is kept empty; a map with the wrong count, a count with no map, or an entry out of range
// is refused, kept empty, and says which. A layer the late inventory leaves out (its weights are on a CPU buffer
// type) keeps the map, and its slots are host slots.
static bool run_kv_slot_map_intake_test() {
    using namespace kv_slot_case;
    std::vector<ggml_sycl_tensor_info> tensors;
    std::vector<std::string>           names;
    for (int l = 0; l < n_phys; ++l) {
        names.push_back("blk." + std::to_string(l) + ".attn_q.weight");
    }
    for (const std::string & name : names) {
        ggml_sycl_tensor_info info{};
        info.name = name.c_str();
        info.size = dense_bytes;
        info.type = GGML_TYPE_F16;
        tensors.push_back(info);
    }
    std::vector<int32_t> identity(n_slot);
    for (int s = 0; s < n_slot; ++s) {
        identity[s] = s;
    }
    const std::vector<int32_t> loop         = loop_map();
    std::vector<int32_t>       out_of_range = loop;
    out_of_range[40]                        = n_slot;
    std::vector<int32_t> negative           = loop;
    negative[3]                             = -1;

    auto intake = [&](const std::vector<int32_t> * map, uint32_t count) {
        ggml_sycl_tensor_inventory inv{};
        inv.tensors             = tensors.data();
        inv.count               = tensors.size();
        inv.n_layer             = n_slot;
        inv.kv_layer_count      = n_slot;
        inv.kv_layer_phys       = map != nullptr ? map->data() : nullptr;
        inv.kv_layer_phys_count = count;
        return ggml_sycl::placement_kv_layer_phys_from_inventory(inv);
    };

    bool       ok   = true;
    const auto none = intake(nullptr, 0);
    if (none.refused || !none.layer_phys.empty()) {
        printf("FAIL: no map is every slot its own layer, not refused\n");
        ok = false;
    }
    const auto same = intake(&identity, n_slot);
    if (same.refused || !same.layer_phys.empty()) {
        printf("FAIL: the identity map is kept empty, not refused: refused=%d size=%zu\n", same.refused,
               same.layer_phys.size());
        ok = false;
    }
    const auto looped = intake(&loop, n_slot);
    if (looped.refused || looped.layer_phys != loop) {
        printf("FAIL: the Inkling map is accepted as given: refused=%d size=%zu\n", looped.refused,
               looped.layer_phys.size());
        ok = false;
    }
    const auto short_map = intake(&loop, n_slot - 1);
    if (!short_map.refused || !short_map.layer_phys.empty() || short_map.kv_layer_phys_count != n_slot - 1 ||
        short_map.kv_layer_count != n_slot || short_map.bad_slot != -1 || short_map.map_missing) {
        printf("FAIL: a map one entry short is refused and names both counts: refused=%d counts %u/%u bad slot %d\n",
               short_map.refused, short_map.kv_layer_phys_count, short_map.kv_layer_count, short_map.bad_slot);
        ok = false;
    }
    // A slot count with no map: the producer said it sent one and did not. Refused like a count mismatch, so the WARN
    // says so, not read as no map and planned without a word.
    const auto null_map = intake(nullptr, n_slot);
    if (!null_map.refused || !null_map.layer_phys.empty() || !null_map.map_missing ||
        null_map.kv_layer_phys_count != n_slot || null_map.bad_slot != -1) {
        printf("FAIL: a slot count with no map is refused, not read as no map: refused=%d map_missing=%d\n",
               null_map.refused, null_map.map_missing);
        ok = false;
    }
    const auto past  = intake(&out_of_range, n_slot);
    const auto below = intake(&negative, n_slot);
    if (!past.refused || !past.layer_phys.empty() || past.bad_slot != 40 || past.bad_layer != n_slot ||
        !below.refused || below.bad_slot != 3 || below.bad_layer != -1) {
        printf("FAIL: an entry out of range is refused and named: slot %d layer %d, slot %d layer %d\n", past.bad_slot,
               past.bad_layer, below.bad_slot, below.bad_layer);
        ok = false;
    }

    // The late inventory without layer 6, whose weights went to a CPU buffer type. The intake never reads `tensors`,
    // so this half checks that it ignores tensor names: the map stands with layer 6 missing from the names. The
    // planner half is kept because it is the reason the intake must not read them: planned from what the intake
    // returned, slots 6, 30 and 42 are the host's while every other slot is on the card with room.
    tensors.erase(tensors.begin() + 6);
    const auto late           = intake(&loop, n_slot);
    auto       late_inventory = inventory(n_phys);
    late_inventory.erase(late_inventory.begin() + 6);
    const size_t roomy = n_phys * dense_bytes + n_slot * kv_slot + kv_slot;
    const auto   plan  = ggml_sycl::compute_placement_plan(late_inventory, roomy, 0, kv_info(n_slot, late.layer_phys),
                                                           nullptr, 0, ggml_sycl::host_ledger_budget());
    bool         host_slots_ok = !late.refused && late.layer_phys == loop;
    for (int s = 0; s < n_slot; ++s) {
        host_slots_ok = host_slots_ok && plan.get_kv_device(s) == (loop_layer_of(s) == 6 ? -1 : 0);
    }
    if (!host_slots_ok) {
        printf(
            "FAIL: a layer the late inventory leaves out keeps the map, its slots on the host: refused=%d, "
            "slots 6/30/42 on %d/%d/%d, slot 7 on %d\n",
            late.refused, plan.get_kv_device(6), plan.get_kv_device(30), plan.get_kv_device(42), plan.get_kv_device(7));
        ok = false;
    }

    if (ok) {
        printf("PASS: the slot map is taken only when it fits the inventory, and the identity is kept empty\n");
    }
    return ok;
}

static bool run_multi_device_layer_block_plan_test() {
    constexpr size_t mib = 1024u * 1024u;

    const std::vector<std::pair<std::string, size_t>> inventory = {
        { "blk.0.attn_q.weight", 4u * mib },
        { "blk.1.attn_q.weight", 4u * mib },
    };
    const std::vector<ggml_sycl::device_budget> devices = {
        { 0, 64u * mib, 64u * mib, 1.0, true },
        { 1, 64u * mib, 64u * mib, 4.0, true },
    };

    ggml_sycl::placement_kv_info kv_info{};
    kv_info.n_ubatch = 512;
    auto plan = ggml_sycl::compute_multi_device_plan(devices, inventory, 2, ggml_sycl::multi_gpu_mode::LAYER, kv_info,
                                                     nullptr, 0, ggml_sycl::host_ledger_budget());

    if (plan.fastest_dense_device != 1 || plan.fastest_dense_score != 4.0) {
        printf("FAIL: expected raw fastest dense device 1, got device=%d score=%.2f\n", plan.fastest_dense_device,
               plan.fastest_dense_score);
        return false;
    }
    if (plan.layer_blocks.empty()) {
        printf("FAIL: expected multi-device planner to emit explicit layer blocks\n");
        return false;
    }
    if (plan.get_layer_device(0) != plan.fastest_dense_device ||
        plan.get_layer_device(1) != plan.fastest_dense_device) {
        printf("FAIL: expected dense layers to prefer fastest dense device %d, got layer0=%d layer1=%d\n",
               plan.fastest_dense_device, plan.get_layer_device(0), plan.get_layer_device(1));
        return false;
    }
    if (plan.layer_blocks.front().start_layer != 0 || plan.layer_blocks.back().end_layer != 1) {
        printf("FAIL: expected layer blocks to cover layers [0,1], got first=%d last=%d\n",
               plan.layer_blocks.front().start_layer, plan.layer_blocks.back().end_layer);
        return false;
    }
    if (plan.layer_blocks.size() != 1 || plan.layer_blocks.front().dense_device != plan.fastest_dense_device ||
        !plan.layer_blocks.front().dense_on_fastest_device) {
        printf("FAIL: expected one fastest-dense layer block, blocks=%zu dense=%d fastest=%d flag=%d\n",
               plan.layer_blocks.size(), plan.layer_blocks.front().dense_device, plan.fastest_dense_device,
               plan.layer_blocks.front().dense_on_fastest_device ? 1 : 0);
        return false;
    }

    printf("PASS: multi-device planner records explicit layer blocks and raw fastest dense device\n");
    return true;
}

static bool run_multi_device_layer_boundary_metadata_test() {
    constexpr size_t   mib        = 1024u * 1024u;
    constexpr int64_t  hidden_dim = 4096;
    constexpr uint32_t tokens     = 512;

    std::vector<ggml_sycl::placement_tensor_info> inventory;
    ggml_sycl::placement_tensor_info              expert_block{ "blk.0.ffn_gate_exps.weight", 1 };
    expert_block.type  = GGML_TYPE_MXFP4;
    expert_block.ne[0] = 32;
    expert_block.ne[1] = hidden_dim;
    inventory.push_back(expert_block);

    ggml_sycl::placement_tensor_info layer0{ "blk.0.attn_q.weight", 4u * mib };
    layer0.type  = GGML_TYPE_F16;
    layer0.ne[0] = hidden_dim;
    layer0.ne[1] = 512;
    inventory.push_back(layer0);

    ggml_sycl::placement_tensor_info layer1{ "blk.1.attn_q.weight", 4u * mib };
    layer1.type  = GGML_TYPE_F16;
    layer1.ne[0] = hidden_dim;
    layer1.ne[1] = 512;
    inventory.push_back(layer1);

    const std::vector<ggml_sycl::device_budget> devices = {
        { 0, 64u * mib, 64u * mib, 1.0, true },
        { 1, 6u * mib,  6u * mib,  4.0, true },
    };

    ggml_sycl::placement_kv_info kv_info{};
    kv_info.n_ubatch = tokens;
    auto plan = ggml_sycl::compute_multi_device_plan(devices, inventory, 2, ggml_sycl::multi_gpu_mode::LAYER, kv_info,
                                                     nullptr, 0, ggml_sycl::host_ledger_budget());

    if (plan.layer_blocks.size() != 2) {
        printf("FAIL: expected two layer blocks after fastest-device capacity spill, got %zu\n",
               plan.layer_blocks.size());
        return false;
    }
    const auto & first  = plan.layer_blocks[0];
    const auto & second = plan.layer_blocks[1];
    if (first.execution_device == second.execution_device) {
        printf("FAIL: expected cross-device block boundary, got both blocks on %d\n", first.execution_device);
        return false;
    }

    const size_t expected_bytes = static_cast<size_t>(hidden_dim) * static_cast<size_t>(tokens) * sizeof(float);
    if (first.boundary_to_next_bytes != expected_bytes || second.boundary_from_prev_bytes != expected_bytes) {
        printf("FAIL: expected boundary bytes %zu, got out=%zu in=%zu\n", expected_bytes, first.boundary_to_next_bytes,
               second.boundary_from_prev_bytes);
        return false;
    }
    if (first.boundary_batch_tokens != tokens || second.boundary_batch_tokens != tokens ||
        first.boundary_activation_hidden_dim != hidden_dim || second.boundary_activation_hidden_dim != hidden_dim) {
        printf("FAIL: boundary shape metadata mismatch tokens=[%u,%u] hidden=[%lld,%lld]\n",
               first.boundary_batch_tokens, second.boundary_batch_tokens,
               (long long) first.boundary_activation_hidden_dim, (long long) second.boundary_activation_hidden_dim);
        return false;
    }
    if (first.next_execution_device != second.execution_device ||
        second.previous_execution_device != first.execution_device) {
        printf("FAIL: boundary adjacency mismatch first.next=%d second.prev=%d\n", first.next_execution_device,
               second.previous_execution_device);
        return false;
    }
    if (first.boundary_to_next_est_us <= 0.0 || second.boundary_from_prev_est_us <= 0.0) {
        printf("FAIL: expected positive boundary transfer estimate, got out=%.2f in=%.2f\n",
               first.boundary_to_next_est_us, second.boundary_from_prev_est_us);
        return false;
    }

    printf("PASS: multi-device planner records boundary activation metadata and transfer cost\n");
    return true;
}

static bool run_multi_device_moe_i8_executor_support_test() {
    constexpr size_t mib       = 1024u * 1024u;
    constexpr int    n_experts = 2;
    constexpr int    ncols     = 2880;
    constexpr int    nrows     = 2880;

    auto make_mxfp4 = [&](const char * name) {
        ggml_sycl::placement_tensor_info tensor;
        tensor.name  = name;
        tensor.type  = GGML_TYPE_MXFP4;
        tensor.ne[0] = ncols;
        tensor.ne[1] = nrows;
        tensor.ne[2] = n_experts;
        tensor.ne[3] = 1;
        tensor.size =
            ggml_row_size(GGML_TYPE_MXFP4, ncols) * static_cast<size_t>(nrows) * static_cast<size_t>(n_experts);
        return tensor;
    };

    const std::vector<ggml_sycl::placement_tensor_info> inventory = {
        make_mxfp4("blk.0.ffn_gate_exps.weight"),
        make_mxfp4("blk.0.ffn_up_exps.weight"),
        make_mxfp4("blk.0.ffn_down_exps.weight"),
    };
    const std::vector<ggml_sycl::device_budget> devices = {
        { 0, 512u * mib, 512u * mib, 4.0, true },
        { 1, 1u * mib,   1u * mib,   1.0, true },
    };

    ggml_sycl::placement_kv_info kv_info{};
    kv_info.n_ubatch = 512;
    auto plan = ggml_sycl::compute_multi_device_plan(devices, inventory, 1, ggml_sycl::multi_gpu_mode::EXPERT, kv_info,
                                                     nullptr, n_experts, ggml_sycl::host_ledger_budget());

    for (int e = 0; e < n_experts; ++e) {
        const auto down = plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::DOWN);
        if (!down.found() || !down.on_device || down.target_device != 0) {
            printf("FAIL: expected down expert %d to stay on primary device0, found=%d on_device=%d target=%d\n", e,
                   down.found() ? 1 : 0, down.on_device ? 1 : 0, down.target_device);
            return false;
        }
        if (down.layout == GGML_LAYOUT_MXFP4_I8) {
            printf("FAIL: multi-device planner must not static-plan MXFP4_I8 down without executor support\n");
            return false;
        }

        const auto gate = plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::GATE);
        const auto up   = plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::UP);
        if (!gate.found() || !up.found() || !gate.on_device || !up.on_device || gate.target_device != 0 ||
            up.target_device != 0) {
            printf("FAIL: expected gate/up expert %d to stay on primary device0, gate=%d/%d/%d up=%d/%d/%d\n", e,
                   gate.found() ? 1 : 0, gate.on_device ? 1 : 0, gate.target_device, up.found() ? 1 : 0,
                   up.on_device ? 1 : 0, up.target_device);
            return false;
        }
        if (gate.layout == GGML_LAYOUT_XMX_TILED || up.layout == GGML_LAYOUT_XMX_TILED) {
            printf("FAIL: multi-device planner must not static-plan XMX_TILED gate/up without executor support\n");
            return false;
        }
    }

    printf("PASS: multi-device MoE planner does not advertise I8/XMX layouts without executor support\n");
    return true;
}

// The synthetic MoE layer both halves of the single-device MoE PP layout test plan and probe: one layer of MXFP4
// gate/up/down at GPT-OSS's 2880x2880, two experts. The MMID pool tests plan the same layer as NVFP4 too (2880 is a
// multiple of QK_NVFP4), the expert type the direct route admits.
static constexpr int moe_pp_n_experts = 2;
static constexpr int moe_pp_ncols     = 2880;
static constexpr int moe_pp_nrows     = 2880;

static std::vector<ggml_sycl::placement_tensor_info> moe_pp_inventory(ggml_type type = GGML_TYPE_MXFP4) {
    auto make_expert = [type](const char * name) {
        ggml_sycl::placement_tensor_info tensor;
        tensor.name  = name;
        tensor.type  = type;
        tensor.ne[0] = moe_pp_ncols;
        tensor.ne[1] = moe_pp_nrows;
        tensor.ne[2] = moe_pp_n_experts;
        tensor.ne[3] = 1;
        tensor.size  = ggml_row_size(type, moe_pp_ncols) * static_cast<size_t>(moe_pp_nrows) *
                      static_cast<size_t>(moe_pp_n_experts);
        return tensor;
    };
    return {
        make_expert("blk.0.ffn_gate_exps.weight"),
        make_expert("blk.0.ffn_up_exps.weight"),
        make_expert("blk.0.ffn_down_exps.weight"),
    };
}

// The single-device MoE plan's layout contract for MXFP4 gate/up/down, under one state of the planner's XMX_TILED
// grouped-DPAS PP route. Each expectation names the function that decides it; the test asserts what the planner
// materializes, one layout owner per weight (CLAUDE.md "THE LOADED LAYOUT IS THE ANSWER").
//
// - Gate/up start XMX_TILED on this mock: planner_default_device_layout() takes planner_mxfp4_xmx_tiled_supported(),
//   whose capability chokepoint (ggml_sycl_select_mxfp4_moe_layout) picks XMX_TILED for an int8-XMX device and a
//   QK_MXFP4-aligned shape.
// - Down starts SOA: planner_mxfp4_xmx_tiled_supported() admits only GATE/UP, so down falls to
//   layout_policy::get_optimal(MXFP4, MOE_EXPERT_WEIGHT), which is SOA.
// - Route active: planner_moe_layout_needs_pp_soa_on_device() returns !pp_supported for an XMX_TILED primary, and
//   planner_moe_primary_executor_supports_pp_layout_on_device() proves PP here (the mock caps can chunk the grouped-DPAS
//   row list), so prepare_single_moe_pp_gate_up_primary_layouts_for_pack() promotes nothing and
//   add_single_moe_pp_executable_alternates() reserves no SOA copy. A duplicate SOA reservation next to an XMX_TILED
//   primary would give the weight two layout owners.
// - Route inactive: the same predicate returns true, so gate/up primaries are rewritten to SOA before packing and the
//   plan records moe_pp_soa_promoted.
// - Down under ggml_sycl_moe_pp_onednn_batched_route_selected() (default on, pinned below):
//   maybe_upgrade_moe_down_layouts_to_i8() returns before upgrading, so down keeps its SOA primary and carries no
//   MXFP4_I8 copy. With that route opted out (GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED=0), the same function upgrades down
//   to an MXFP4_I8 primary and keeps the SOA bytes as its PP alternate. That arm is derived from the code and does not
//   run at default.
//
// Ambient env the route override does not neutralize, each of which changes these expectations:
// - GGML_SYCL_XMX_TILED_PP_PROOF=1 keeps XMX_TILED in the inactive arm.
// - GGML_SYCL_MOE_GATEUP_BUNDLE4=1 starts gate/up as XMX_TILED_BUNDLE4.
// - GGML_SYCL_XMX_MOE_TILED=0 starts gate/up as SOA.
// - GGML_SYCL_XMX_MOE=1 skips the pre-pack SOA promotion (planner_xmx_moe_forced()). Together with
//   GGML_SYCL_MOE_GATEUP_SINGLE_XMX and GGML_SYCL_XMX_MOE_ALLOW_UNSAFE_PP=1 it admits the single-XMX gate/up policy
//   (planner_single_xmx_gateup_policy(), which reads the same variable through planner_moe_xmx_moe_forced()), and
//   that policy reserves no SOA in either arm.
static bool run_single_device_moe_pp_plan_route_test(bool xmx_tiled_pp_route_active) {
    constexpr size_t mib = 1024u * 1024u;

    const char * route_name = xmx_tiled_pp_route_active ? "on" : "off";

    ggml_sycl::test_xmx_tiled_pp_route_override_guard route_guard(xmx_tiled_pp_route_active);

    // Planned with the MMID direct route reachable. The workspace pool is scoped to the expert types the route admits
    // (Q1_0, NVFP4), so this MXFP4 layer carries none whether the route is open or not, and the totals below hold in
    // both states; run_single_device_moe_mmid_pool_charge_test() plans an NVFP4 layer that does carry one.
    ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/true);

    const std::vector<ggml_sycl::placement_tensor_info> inventory = moe_pp_inventory();

    const std::vector<ggml_sycl::device_budget> devices = {
        { 0, 1024u * mib, 1024u * mib, 4.0, true },
    };

    ggml_sycl::placement_kv_info kv_info{};
    kv_info.n_ubatch      = 512;
    kv_info.n_expert_used = 4;
    auto plan = ggml_sycl::compute_multi_device_plan(devices, inventory, 1, ggml_sycl::multi_gpu_mode::EXPERT, kv_info,
                                                     nullptr, moe_pp_n_experts, ggml_sycl::host_ledger_budget());

    auto has_layout_on_target = [](const ggml_sycl::expert_placement_result & placement, ggml_layout_mode layout) {
        if (placement.layout == layout) {
            return true;
        }
        for (const auto & alt : placement.alternate_layouts) {
            const int alt_target = alt.target_device >= 0 ? alt.target_device : placement.target_device;
            if (alt.layout == layout && alt_target == placement.target_device) {
                return true;
            }
        }
        return false;
    };

    const ggml_layout_mode want_gate_up     = xmx_tiled_pp_route_active ? GGML_LAYOUT_XMX_TILED : GGML_LAYOUT_SOA;
    const bool             down_batched     = ggml_sycl_moe_pp_onednn_batched_route_selected();
    const ggml_layout_mode want_down        = down_batched ? GGML_LAYOUT_SOA : GGML_LAYOUT_MXFP4_I8;
    const size_t           want_down_n_alts = down_batched ? 0 : 1;

    // The down expectation follows the predicate the planner branches on, so pin its default here: a flipped default
    // must fail, not be followed silently into the unexecuted I8 arm.
    if (std::getenv("GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED") == nullptr && !down_batched) {
        printf("FAIL: route %s: the oneDNN batched MoE PP route is no longer selected by default\n", route_name);
        return false;
    }

    for (int e = 0; e < moe_pp_n_experts; ++e) {
        const auto gate = plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::GATE);
        const auto up   = plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::UP);
        const auto down = plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::DOWN);
        if (!gate.found() || !up.found() || !down.found() || !gate.on_device || !up.on_device || !down.on_device ||
            gate.target_device != 0 || up.target_device != 0 || down.target_device != 0) {
            printf(
                "FAIL: route %s: expected complete local MoE triplet for expert %d, gate=%d/%d/%d up=%d/%d/%d "
                "down=%d/%d/%d\n",
                route_name, e, gate.found() ? 1 : 0, gate.on_device ? 1 : 0, gate.target_device, up.found() ? 1 : 0,
                up.on_device ? 1 : 0, up.target_device, down.found() ? 1 : 0, down.on_device ? 1 : 0,
                down.target_device);
            return false;
        }
        if (gate.layout != want_gate_up || up.layout != want_gate_up) {
            printf("FAIL: route %s: gate/up expert %d primaries must be layout %d, gate=%d up=%d\n", route_name, e,
                   (int) want_gate_up, (int) gate.layout, (int) up.layout);
            return false;
        }
        if (!gate.alternate_layouts.empty() || !up.alternate_layouts.empty()) {
            printf(
                "FAIL: route %s: gate/up expert %d must have one layout owner, got %zu/%zu alternates (gate SOA=%d "
                "up SOA=%d)\n",
                route_name, e, gate.alternate_layouts.size(), up.alternate_layouts.size(),
                has_layout_on_target(gate, GGML_LAYOUT_SOA) ? 1 : 0, has_layout_on_target(up, GGML_LAYOUT_SOA) ? 1 : 0);
            return false;
        }
        if (down.layout != want_down || down.alternate_layouts.size() != want_down_n_alts ||
            !has_layout_on_target(down, GGML_LAYOUT_SOA)) {
            printf(
                "FAIL: route %s: down expert %d must be layout %d with %zu alternate(s) and SOA PP coverage "
                "(oneDNN batched route=%d), got layout=%d alternates=%zu soa=%d\n",
                route_name, e, (int) want_down, want_down_n_alts, down_batched ? 1 : 0, (int) down.layout,
                down.alternate_layouts.size(), has_layout_on_target(down, GGML_LAYOUT_SOA) ? 1 : 0);
            return false;
        }
    }
    // Totals both the roomy and the tight plan must satisfy. The layout charge is the sum of every on-device layout the
    // plan holds, so with no gate/up alternates it excludes any SOA copy of an XMX_TILED primary, and it must equal
    // weight_vram_bytes. vram_bytes is the single-device total: weights, KV and the KV context room. No MoE MMID
    // workspace pool is planned or charged, because the direct route, its only consumer, admits no MXFP4 expert.
    // The pre-pack promotion runs before packing, so both plans carry the arm's moe_pp_soa_promoted.
    auto check_plan_totals = [&](const ggml_sycl::placement_plan & p, size_t budget, const char * arm) {
        const size_t charge    = planned_weight_charge_for_device(p, 0);
        const size_t vram_want = p.weight_vram_bytes + p.kv_vram_bytes + p.kv_context_reserve_bytes;
        if (p.weight_vram_bytes != charge || p.vram_bytes != vram_want) {
            printf(
                "FAIL: route %s, %s plan: planner under/over-counted MoE layout charge, plan weight=%zu actual=%zu; "
                "vram=%zu want weight+kv=%zu+room=%zu (mmid pool=%zu)\n",
                route_name, arm, p.weight_vram_bytes, charge, p.vram_bytes, p.kv_vram_bytes, p.kv_context_reserve_bytes,
                p.moe_mmid_device_pool_bytes);
            return false;
        }
        if (p.moe_mmid_device_pool_bytes != 0 || p.moe_mmid_host_pool_bytes != 0 || !p.moe_mmid_workspaces.empty()) {
            printf(
                "FAIL: route %s, %s plan: an MXFP4 expert layer planned an MMID workspace pool, device=%zu host=%zu "
                "workspaces=%zu\n",
                route_name, arm, p.moe_mmid_device_pool_bytes, p.moe_mmid_host_pool_bytes,
                p.moe_mmid_workspaces.size());
            return false;
        }
        if (p.moe_pp_soa_promoted != !xmx_tiled_pp_route_active) {
            printf("FAIL: route %s, %s plan: moe_pp_soa_promoted=%d, want %d\n", route_name, arm,
                   p.moe_pp_soa_promoted ? 1 : 0, xmx_tiled_pp_route_active ? 0 : 1);
            return false;
        }
        if (p.vram_bytes > budget) {
            printf("FAIL: route %s, %s plan: planner charged beyond device budget, charged=%zu budget=%zu\n",
                   route_name, arm, p.vram_bytes, budget);
            return false;
        }
        return true;
    };

    if (!check_plan_totals(plan, devices[0].vram_budget, "roomy")) {
        return false;
    }

    // One MiB short of the layout charge: the expert pack cannot hold every triplet, so the pack boundary is hit.
    const size_t                                planned_charge = planned_weight_charge_for_device(plan, 0);
    const std::vector<ggml_sycl::device_budget> tight_devices  = {
        { 0, planned_charge - mib, planned_charge - mib, 4.0, true },
    };
    auto tight_plan =
        ggml_sycl::compute_multi_device_plan(tight_devices, inventory, 1, ggml_sycl::multi_gpu_mode::EXPERT, kv_info,
                                             nullptr, moe_pp_n_experts, ggml_sycl::host_ledger_budget());
    if (!check_plan_totals(tight_plan, tight_devices[0].vram_budget, "tight")) {
        return false;
    }
    const size_t tight_charge = planned_weight_charge_for_device(tight_plan, 0);
    if (tight_charge == 0 || tight_charge >= planned_charge) {
        printf("FAIL: route %s: tight budget did not reach the pack boundary, charged=%zu roomy=%zu\n", route_name,
               tight_charge, planned_charge);
        return false;
    }
    // At the boundary the pack keeps exactly one complete triplet on device (each triplet is half the layout charge)
    // and the other wholly on host, and the device triplet keeps the roomy plan's gate/up contract. Its down is SOA with
    // no alternates in either batched-route state: maybe_upgrade_moe_down_layouts_to_i8() skips a down tensor unless
    // every expert of it is on device, and this plan holds one of two.
    int tight_device_triplets = 0;
    for (int e = 0; e < moe_pp_n_experts; ++e) {
        const auto gate      = tight_plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::GATE);
        const auto up        = tight_plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::UP);
        const auto down      = tight_plan.lookup_expert_placement(0, e, ggml_sycl::expert_tensor_role::DOWN);
        const int  on_device = (gate.on_device ? 1 : 0) + (up.on_device ? 1 : 0) + (down.on_device ? 1 : 0);
        if (!gate.found() || !up.found() || !down.found() || (on_device != 0 && on_device != 3)) {
            printf("FAIL: route %s: tight-budget expert %d is not one placement domain, found=%d/%d/%d on_device=%d\n",
                   route_name, e, gate.found() ? 1 : 0, up.found() ? 1 : 0, down.found() ? 1 : 0, on_device);
            return false;
        }
        if (on_device == 0) {
            continue;
        }
        tight_device_triplets++;
        if (gate.target_device != 0 || up.target_device != 0 || down.target_device != 0 ||
            gate.layout != want_gate_up || up.layout != want_gate_up || !gate.alternate_layouts.empty() ||
            !up.alternate_layouts.empty() || down.layout != GGML_LAYOUT_SOA || !down.alternate_layouts.empty()) {
            printf(
                "FAIL: route %s: tight-budget device expert %d must keep gate/up layout %d and down SOA with no "
                "alternates, got target=%d/%d/%d layout=%d/%d/%d alternates=%zu/%zu/%zu\n",
                route_name, e, (int) want_gate_up, gate.target_device, up.target_device, down.target_device,
                (int) gate.layout, (int) up.layout, (int) down.layout, gate.alternate_layouts.size(),
                up.alternate_layouts.size(), down.alternate_layouts.size());
            return false;
        }
    }
    if (tight_device_triplets != 1) {
        printf("FAIL: route %s: tight budget should keep exactly one complete triplet on device, got %d\n", route_name,
               tight_device_triplets);
        return false;
    }

    printf("PASS: single-device MoE plan with the XMX_TILED PP route %s: gate/up %s, %s\n", route_name,
           xmx_tiled_pp_route_active ? "stay XMX_TILED with no SOA copy" : "promoted to SOA primaries",
           down_batched ? "down SOA with no I8 copy" : "down MXFP4_I8 with an SOA PP alternate");
    return true;
}

static bool run_single_device_moe_pp_layout_test() {
    const auto & info = ggml_sycl_info();
    if (info.device_count <= 0 ||
        !xmx_capabilities_match_int8_tile(info.devices[0].xmx_caps, GGML_SYCL_MXFP4_MOE_XMX_M,
                                          GGML_SYCL_MXFP4_MOE_XMX_N, GGML_SYCL_MXFP4_MOE_XMX_K) ||
        !xmx_capabilities_support_sub_group(info.devices[0].xmx_caps, GGML_SYCL_MXFP4_MOE_XMX_SG)) {
        printf("PASS: single-device XMX PP alternate test skipped on non-XMX device\n");
        return true;
    }

    // Both route states run, each reporting its own line, before either result decides this case.
    const bool route_on_ok  = run_single_device_moe_pp_plan_route_test(/*xmx_tiled_pp_route_active=*/true);
    const bool route_off_ok = run_single_device_moe_pp_plan_route_test(/*xmx_tiled_pp_route_active=*/false);
    if (!route_on_ok || !route_off_ok) {
        return false;
    }

    ggml_tensor down_tensor{};
    down_tensor.type  = GGML_TYPE_MXFP4;
    down_tensor.ne[0] = moe_pp_ncols;
    down_tensor.ne[1] = moe_pp_nrows;
    down_tensor.ne[2] = moe_pp_n_experts;
    down_tensor.ne[3] = 1;
    ggml_set_name(&down_tensor, "blk.0.ffn_down_exps.weight");

    struct probe_override_guard {
        ~probe_override_guard() { ggml_sycl::test_clear_moe_planned_layout_probe_overrides(); }
    } probe_guard;

    ggml_sycl::test_clear_moe_planned_layout_probe_overrides();
    ggml_sycl::test_set_moe_planned_layout_probe_override(&down_tensor, 0, GGML_LAYOUT_MXFP4_I8, moe_pp_n_experts, 0, 0,
                                                          0);
    if (ggml_sycl::test_prompt_down_specialized_layout_proven(&down_tensor, 0, GGML_LAYOUT_MXFP4_I8,
                                                              /*n_tokens=*/512)) {
        printf("FAIL: prompt-down I8 should not be proven without complete SOA fallback coverage\n");
        return false;
    }
    if (ggml_sycl::test_moe_layout_for_selected_rows(&down_tensor, 0, GGML_LAYOUT_MXFP4_I8,
                                                     /*selected_rows=*/512, /*exact_override=*/false,
                                                     /*n_tokens=*/512) != GGML_LAYOUT_SOA) {
        printf("FAIL: prompt-down I8 should fall back to SOA until specialized and SOA layouts are complete\n");
        return false;
    }

    ggml_sycl::test_set_moe_planned_layout_probe_override(&down_tensor, 0, GGML_LAYOUT_SOA, moe_pp_n_experts, 0, 0, 0);
    if (!ggml_sycl::test_prompt_down_specialized_layout_proven(&down_tensor, 0, GGML_LAYOUT_MXFP4_I8,
                                                               /*n_tokens=*/512)) {
        printf("FAIL: prompt-down I8 should be proven when I8 and SOA coverage are both complete\n");
        return false;
    }
    if (ggml_sycl::test_moe_layout_for_selected_rows(&down_tensor, 0, GGML_LAYOUT_MXFP4_I8,
                                                     /*selected_rows=*/512, /*exact_override=*/false,
                                                     /*n_tokens=*/512) != GGML_LAYOUT_MXFP4_I8) {
        printf("FAIL: prompt-down I8 should remain selected after proof-gated SOA fallback coverage is complete\n");
        return false;
    }

    ggml_sycl::test_clear_moe_planned_layout_probe_overrides();
    ggml_sycl::test_set_moe_planned_layout_probe_override(&down_tensor, 0, GGML_LAYOUT_MXFP4_DPAS, moe_pp_n_experts, 0,
                                                          0, 0);
    if (ggml_sycl::test_prompt_down_specialized_layout_proven(&down_tensor, 0, GGML_LAYOUT_MXFP4_DPAS,
                                                              /*n_tokens=*/512)) {
        printf("FAIL: prompt-down DPAS should not be proven without complete SOA fallback coverage\n");
        return false;
    }
    if (ggml_sycl::test_moe_layout_for_selected_rows(&down_tensor, 0, GGML_LAYOUT_MXFP4_DPAS,
                                                     /*selected_rows=*/512, /*exact_override=*/false,
                                                     /*n_tokens=*/512) != GGML_LAYOUT_SOA) {
        printf("FAIL: prompt-down DPAS should fall back to SOA until specialized and SOA layouts are complete\n");
        return false;
    }

    ggml_sycl::test_set_moe_planned_layout_probe_override(&down_tensor, 0, GGML_LAYOUT_SOA, moe_pp_n_experts, 0, 0, 0);
    if (!ggml_sycl::test_prompt_down_specialized_layout_proven(&down_tensor, 0, GGML_LAYOUT_MXFP4_DPAS,
                                                               /*n_tokens=*/512)) {
        printf("FAIL: prompt-down DPAS should be proven when DPAS and SOA coverage are both complete\n");
        return false;
    }
    if (ggml_sycl::test_moe_layout_for_selected_rows(&down_tensor, 0, GGML_LAYOUT_MXFP4_DPAS,
                                                     /*selected_rows=*/512, /*exact_override=*/false,
                                                     /*n_tokens=*/512) != GGML_LAYOUT_MXFP4_DPAS) {
        printf("FAIL: prompt-down DPAS should remain selected after proof-gated SOA fallback coverage is complete\n");
        return false;
    }

    ggml_tensor gate_tensor{};
    gate_tensor.type  = GGML_TYPE_MXFP4;
    gate_tensor.ne[0] = moe_pp_ncols;
    gate_tensor.ne[1] = moe_pp_nrows;
    gate_tensor.ne[2] = moe_pp_n_experts;
    gate_tensor.ne[3] = 1;
    ggml_set_name(&gate_tensor, "blk.0.ffn_gate_exps.weight");

    // test_xmx_moe_allow_unsafe_pp_from_env() is only the two legacy names' lookup. The production default is decided
    // by ggml_sycl_xmx_moe_allow_unsafe_pp(), which reads GGML_SYCL_XMX_TILED_PP first and is ON when all three names
    // are unset, so these checks pin the legacy names' precedence, not the route's default.
    if (ggml_sycl::test_xmx_moe_allow_unsafe_pp_from_env(nullptr, nullptr)) {
        printf("FAIL: the legacy unsafe-PP name lookup must return false when both names are unset\n");
        return false;
    }
    if (ggml_sycl::test_xmx_moe_allow_unsafe_pp_from_env("0", "1")) {
        printf("FAIL: explicit unsafe-PP env=0 must override legacy env=1\n");
        return false;
    }
    if (!ggml_sycl::test_xmx_moe_allow_unsafe_pp_from_env("1", nullptr) ||
        !ggml_sycl::test_xmx_moe_allow_unsafe_pp_from_env(nullptr, "1")) {
        printf("FAIL: the legacy unsafe-PP name lookup should honor either name set to 1\n");
        return false;
    }

    // Prompt gate XMX_TILED keeps XMX only when the prompt route is on AND an authoritative planner residency proves a
    // complete XMX cover (ggml_sycl_moe_layout_for_selected_rows). This process has no planner residency, and the
    // opt-outs below apply if the route's latched env read has not happened yet, so either way prompt falls to SOA.
    setenv("GGML_SYCL_XMX_MOE_ALLOW_UNSAFE_PP", "0", 1);
    setenv("GGML_SYCL_XMX_MOE_PP", "0", 1);
    ggml_sycl::test_clear_moe_planned_layout_probe_overrides();
    ggml_sycl::test_set_moe_planned_layout_probe_override(&gate_tensor, 0, GGML_LAYOUT_XMX_TILED, moe_pp_n_experts, 0,
                                                          0, 0);
    ggml_sycl::test_set_moe_planned_layout_probe_override(&gate_tensor, 0, GGML_LAYOUT_SOA, moe_pp_n_experts, 0, 0, 0);
    if (ggml_sycl::test_moe_layout_for_selected_rows(&gate_tensor, 0, GGML_LAYOUT_XMX_TILED,
                                                     /*selected_rows=*/512, /*exact_override=*/false,
                                                     /*n_tokens=*/512) != GGML_LAYOUT_SOA) {
        printf("FAIL: prompt gate XMX_TILED without a proven planned XMX cover should fall back to planned SOA\n");
        return false;
    }
    if (ggml_sycl::test_moe_layout_for_selected_rows(&gate_tensor, 0, GGML_LAYOUT_XMX_TILED,
                                                     /*selected_rows=*/4, /*exact_override=*/false,
                                                     /*n_tokens=*/1) != GGML_LAYOUT_XMX_TILED) {
        printf("FAIL: decode gate XMX_TILED should preserve the planned XMX primary\n");
        return false;
    }

    printf("PASS: single-device MoE prompt layout selection is proof-gated on complete planned SOA coverage\n");
    return true;
}

// The MoE MMID workspace pool is planned, charged and re-planned only where the MMID direct route can run
// (llama.cpp-84ck): for an expert of a type the route admits (Q1_0, NVFP4), and only when the route is reachable. Every
// pool byte the planner charges is a byte no expert can use, so a pool nothing consumes moves experts to the host for
// nothing, and a pool the plan rejected must not drive the runtime re-plan into a growth refusal (which the runtime
// transaction answers by demoting KV or refusing the context). The fixture is the GPT-OSS-shaped layer of the PP
// layout test, planned with n_expert_used set: as NVFP4 under both answers of
// ggml_sycl_moe_mmid_route_reachable_in_build(), and as MXFP4 (GPT-OSS's expert type) with the route open.
static bool run_single_device_moe_mmid_pool_charge_test() {
    constexpr size_t mib = 1024u * 1024u;

    const auto & info = ggml_sycl_info();
    if (info.device_count <= 0) {
        printf("PASS: single-device MoE MMID pool charge test skipped with no device\n");
        return true;
    }

    constexpr int n_expert_used = 4;

    const std::vector<ggml_sycl::placement_tensor_info> inventory       = moe_pp_inventory(GGML_TYPE_NVFP4);
    const std::vector<ggml_sycl::placement_tensor_info> mxfp4_inventory = moe_pp_inventory(GGML_TYPE_MXFP4);
    ggml_sycl::placement_kv_info                        kv_info{};
    kv_info.n_ubatch      = 512;
    kv_info.n_expert_used = n_expert_used;

    auto plan_inventory_on = [&](const std::vector<ggml_sycl::placement_tensor_info> & inv, size_t budget) {
        const std::vector<ggml_sycl::device_budget> devices = {
            { 0, budget, budget, 4.0, true },
        };
        return ggml_sycl::compute_multi_device_plan(devices, inv, 1, ggml_sycl::multi_gpu_mode::EXPERT, kv_info,
                                                    nullptr, moe_pp_n_experts, ggml_sycl::host_ledger_budget());
    };
    auto plan_on = [&](size_t budget) {
        return plan_inventory_on(inventory, budget);
    };
    auto vram_composed = [](const ggml_sycl::placement_plan & p) {
        return p.weight_vram_bytes + p.kv_vram_bytes + p.kv_context_reserve_bytes + p.moe_mmid_device_pool_bytes;
    };
    // The runtime re-plan of a plan whose KV did not change. It must accept, and leave the plan's charge and pool alone.
    auto expect_stable_replan_of = [&](const ggml_sycl::placement_plan &                     p,
                                       const std::vector<ggml_sycl::placement_tensor_info> & inv, const char * arm) {
        ggml_sycl::placement_plan          replanned = p;
        ggml_sycl::moe_mmid_runtime_reason reason    = ggml_sycl::moe_mmid_runtime_reason::OK;
        const bool ok = ggml_sycl::replan_moe_mmid_workspaces_for_runtime(replanned, inv, n_expert_used, &reason);
        if (!ok || reason != ggml_sycl::moe_mmid_runtime_reason::OK || replanned.vram_bytes != p.vram_bytes ||
            replanned.moe_mmid_device_pool_bytes != p.moe_mmid_device_pool_bytes ||
            replanned.moe_mmid_workspaces.size() != p.moe_mmid_workspaces.size()) {
            printf(
                "FAIL: %s: runtime MMID re-plan of an unchanged plan must accept it as is, got ok=%d reason=%s "
                "vram=%zu->%zu pool=%zu->%zu workspaces=%zu->%zu\n",
                arm, ok ? 1 : 0, ggml_sycl::moe_mmid_runtime_reason_name(reason), p.vram_bytes, replanned.vram_bytes,
                p.moe_mmid_device_pool_bytes, replanned.moe_mmid_device_pool_bytes, p.moe_mmid_workspaces.size(),
                replanned.moe_mmid_workspaces.size());
            return false;
        }
        return true;
    };
    auto expect_stable_replan = [&](const ggml_sycl::placement_plan & p, const char * arm) {
        return expect_stable_replan_of(p, inventory, arm);
    };

    bool ok = true;

    // Route open: the NVFP4 pool is planned and charged on top of weights, KV and room. This is the positive control
    // that the zeros below are not vacuous: the same layer does carry a pool when the route can consume it.
    size_t roomy_charge = 0;
    {
        ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/true);

        const auto plan = plan_on(1024u * mib);
        roomy_charge    = planned_weight_charge_for_device(plan, 0);
        bool arm_ok     = true;
        if (!plan.moe_mmid_workspace_valid || plan.moe_mmid_device_pool_bytes == 0 ||
            plan.moe_mmid_workspaces.empty() || plan.vram_bytes != vram_composed(plan)) {
            printf(
                "FAIL: open MMID route, roomy plan: expected a charged workspace pool, valid=%d pool=%zu "
                "workspaces=%zu vram=%zu want weight=%zu+kv=%zu+room=%zu+mmid=%zu\n",
                plan.moe_mmid_workspace_valid ? 1 : 0, plan.moe_mmid_device_pool_bytes, plan.moe_mmid_workspaces.size(),
                plan.vram_bytes, plan.weight_vram_bytes, plan.kv_vram_bytes, plan.kv_context_reserve_bytes,
                plan.moe_mmid_device_pool_bytes);
            arm_ok = false;
        }
        arm_ok = expect_stable_replan(plan, "open MMID route, roomy plan") && arm_ok;
        if (arm_ok) {
            printf(
                "PASS: open MMID route, roomy plan (positive control): pool=%zu charged, vram=%zu = weight %zu + kv "
                "%zu + room %zu + pool, and the runtime re-plan keeps it\n",
                plan.moe_mmid_device_pool_bytes, plan.vram_bytes, plan.weight_vram_bytes, plan.kv_vram_bytes,
                plan.kv_context_reserve_bytes);
        }
        ok = arm_ok && ok;
    }

    // Route open, MXFP4 experts (GPT-OSS's type): the route admits no MXFP4 operand, so nothing is planned or charged,
    // and the plan stays valid. Without the planner's type scope this layer carried the same pool as the NVFP4 one.
    {
        ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/true);

        const auto plan   = plan_inventory_on(mxfp4_inventory, 1024u * mib);
        bool       arm_ok = true;
        if (!plan.moe_mmid_workspace_valid || plan.moe_mmid_device_pool_bytes != 0 ||
            plan.moe_mmid_host_pool_bytes != 0 || !plan.moe_mmid_workspaces.empty() ||
            plan.vram_bytes != vram_composed(plan)) {
            printf(
                "FAIL: open MMID route, MXFP4 experts: expected no workspace pool, valid=%d device pool=%zu host "
                "pool=%zu workspaces=%zu vram=%zu want weight=%zu+kv=%zu+room=%zu\n",
                plan.moe_mmid_workspace_valid ? 1 : 0, plan.moe_mmid_device_pool_bytes, plan.moe_mmid_host_pool_bytes,
                plan.moe_mmid_workspaces.size(), plan.vram_bytes, plan.weight_vram_bytes, plan.kv_vram_bytes,
                plan.kv_context_reserve_bytes);
            arm_ok = false;
        }
        arm_ok = expect_stable_replan_of(plan, mxfp4_inventory, "open MMID route, MXFP4 experts") && arm_ok;
        if (arm_ok) {
            printf(
                "PASS: open MMID route, MXFP4 experts: valid with no pool, vram=%zu = weight %zu + kv %zu + room %zu, "
                "and the runtime re-plan keeps it\n",
                plan.vram_bytes, plan.weight_vram_bytes, plan.kv_vram_bytes, plan.kv_context_reserve_bytes);
        }
        ok = arm_ok && ok;
    }

    // Route closed: nothing is planned even for NVFP4, so nothing is charged, and the plan stays valid.
    {
        ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/false);

        const auto plan   = plan_on(1024u * mib);
        bool       arm_ok = true;
        if (!plan.moe_mmid_workspace_valid || plan.moe_mmid_device_pool_bytes != 0 ||
            plan.moe_mmid_host_pool_bytes != 0 || !plan.moe_mmid_workspaces.empty() ||
            plan.vram_bytes != vram_composed(plan)) {
            printf(
                "FAIL: closed MMID route, roomy plan: expected no workspace pool, valid=%d device pool=%zu host "
                "pool=%zu workspaces=%zu vram=%zu want weight=%zu+kv=%zu+room=%zu\n",
                plan.moe_mmid_workspace_valid ? 1 : 0, plan.moe_mmid_device_pool_bytes, plan.moe_mmid_host_pool_bytes,
                plan.moe_mmid_workspaces.size(), plan.vram_bytes, plan.weight_vram_bytes, plan.kv_vram_bytes,
                plan.kv_context_reserve_bytes);
            arm_ok = false;
        }
        arm_ok = expect_stable_replan(plan, "closed MMID route, roomy plan") && arm_ok;
        if (arm_ok) {
            printf(
                "PASS: closed MMID route, roomy plan: valid with no pool, vram=%zu = weight %zu + kv %zu + room %zu, "
                "and the runtime re-plan keeps it\n",
                plan.vram_bytes, plan.weight_vram_bytes, plan.kv_vram_bytes, plan.kv_context_reserve_bytes);
        }
        ok = arm_ok && ok;
    }

    if (roomy_charge <= mib) {
        printf("FAIL: MMID pool charge fixture: roomy layout charge %zu is too small to build the tight budget\n",
               roomy_charge);
        return false;
    }
    // One MiB short of the layout charge: the pack keeps part of the experts on device and leaves far less than the
    // pool free, so with the route open the plan rejects the pool (reject_moe_mmid_workspaces()).
    const size_t tight_budget = roomy_charge - mib;
    {
        ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/true);

        const auto   plan         = plan_on(tight_budget);
        const size_t tight_charge = planned_weight_charge_for_device(plan, 0);
        bool         arm_ok       = true;
        // Precondition of the case: the pool was rejected with experts still on device. Without it the re-plan below
        // proves nothing about a rejected pool, so it is not run.
        if (tight_charge == 0 || tight_charge >= roomy_charge || plan.moe_mmid_workspace_valid ||
            plan.moe_mmid_device_pool_bytes != 0 || !plan.moe_mmid_workspaces.empty()) {
            printf(
                "FAIL: open MMID route, tight plan: expected a rejected pool with some experts on device, charged=%zu "
                "roomy=%zu valid=%d pool=%zu workspaces=%zu\n",
                tight_charge, roomy_charge, plan.moe_mmid_workspace_valid ? 1 : 0, plan.moe_mmid_device_pool_bytes,
                plan.moe_mmid_workspaces.size());
            arm_ok = false;
        } else {
            // The rejected pool stays rejected: the re-plan must not ask the growth admission for it, so it must not
            // return GROWTH_BUDGET_EXCEEDED.
            arm_ok = expect_stable_replan(plan, "open MMID route, tight plan with a rejected pool");
        }
        if (arm_ok) {
            printf(
                "PASS: open MMID route, tight plan: pool rejected with %zu of %zu layout bytes on device, and the "
                "runtime re-plan accepts the plan without asking the growth admission\n",
                tight_charge, roomy_charge);
        }
        ok = arm_ok && ok;
    }
    {
        ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/false);

        const auto plan   = plan_on(tight_budget);
        bool       arm_ok = true;
        if (!plan.moe_mmid_workspace_valid || plan.moe_mmid_device_pool_bytes != 0 ||
            !plan.moe_mmid_workspaces.empty() || plan.vram_bytes != vram_composed(plan)) {
            printf(
                "FAIL: closed MMID route, tight plan: expected no workspace pool, valid=%d pool=%zu workspaces=%zu "
                "vram=%zu want weight=%zu+kv=%zu+room=%zu\n",
                plan.moe_mmid_workspace_valid ? 1 : 0, plan.moe_mmid_device_pool_bytes, plan.moe_mmid_workspaces.size(),
                plan.vram_bytes, plan.weight_vram_bytes, plan.kv_vram_bytes, plan.kv_context_reserve_bytes);
            arm_ok = false;
        }
        arm_ok = expect_stable_replan(plan, "closed MMID route, tight plan") && arm_ok;
        if (arm_ok) {
            printf(
                "PASS: closed MMID route, tight plan: valid with no pool (not rejected), vram=%zu = weight %zu + "
                "kv %zu + room %zu, and the runtime re-plan keeps it\n",
                plan.vram_bytes, plan.weight_vram_bytes, plan.kv_vram_bytes, plan.kv_context_reserve_bytes);
        }
        ok = arm_ok && ok;
    }

    // The pool's host bytes are sized into the WEIGHT host zone, which no graph boundary checks: its registry context
    // holds it for the model's plan, past every graph. In STAGING every graph boundary found it live and refused. The
    // same NVFP4 layer is planned with the route open (a pool) and closed (none): the open plan's WEIGHT host zone is
    // larger by exactly the pool, and its STAGING and SCRATCH host zones are the closed plan's.
    const auto host_zones = [](const ggml_sycl::placement_plan & p) {
        char text[160];
        snprintf(text, sizeof(text), "weight=%zu staging=%zu scratch=%zu", p.host_zone_weight_bytes,
                 p.host_zone_staging_bytes, p.host_zone_scratch_bytes);
        return std::string(text);
    };
    ggml_sycl::placement_plan closed_nvfp4;
    {
        ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/false);
        closed_nvfp4 = plan_on(1024u * mib);
    }
    {
        ggml_sycl::placement_plan open_nvfp4;
        {
            ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/true);
            open_nvfp4 = plan_on(1024u * mib);
        }
        const size_t pool   = open_nvfp4.moe_mmid_host_pool_bytes;
        bool         arm_ok = true;
        if (pool == 0 || closed_nvfp4.moe_mmid_host_pool_bytes != 0 ||
            open_nvfp4.weight_host_bytes != closed_nvfp4.weight_host_bytes) {
            printf(
                "FAIL: MMID host pool zone: precondition, want a host pool only with the route open and the same host "
                "weights, got pool open=%zu closed=%zu weight_host open=%zu closed=%zu\n",
                pool, closed_nvfp4.moe_mmid_host_pool_bytes, open_nvfp4.weight_host_bytes,
                closed_nvfp4.weight_host_bytes);
            arm_ok = false;
        } else if (open_nvfp4.host_zone_weight_bytes != closed_nvfp4.host_zone_weight_bytes + pool ||
                   open_nvfp4.host_zone_staging_bytes != closed_nvfp4.host_zone_staging_bytes ||
                   open_nvfp4.host_zone_scratch_bytes != closed_nvfp4.host_zone_scratch_bytes) {
            printf(
                "FAIL: MMID host pool zone: the %zu-byte host pool must be in the WEIGHT host zone and in neither "
                "STAGING nor SCRATCH, got open %s, closed %s\n",
                pool, host_zones(open_nvfp4).c_str(), host_zones(closed_nvfp4).c_str());
            arm_ok = false;
        }
        if (arm_ok) {
            printf(
                "PASS: MMID host pool zone: the %zu-byte host pool is in the WEIGHT host zone only (open %s, "
                "closed %s)\n",
                pool, host_zones(open_nvfp4).c_str(), host_zones(closed_nvfp4).c_str());
        }
        ok = arm_ok && ok;
    }
    // The runtime re-plan's growth goes to the same zone: the closed plan re-planned with the route open grows by the
    // pool in WEIGHT, and STAGING and SCRATCH stay as they were.
    {
        ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/true);
        ggml_sycl::placement_plan                               grown  = closed_nvfp4;
        ggml_sycl::moe_mmid_runtime_reason                      reason = ggml_sycl::moe_mmid_runtime_reason::OK;
        const bool                                              replanned =
            ggml_sycl::replan_moe_mmid_workspaces_for_runtime(grown, inventory, n_expert_used, &reason);
        const size_t pool   = grown.moe_mmid_host_pool_bytes;
        bool         arm_ok = true;
        if (!replanned || reason != ggml_sycl::moe_mmid_runtime_reason::OK || pool == 0) {
            printf(
                "FAIL: MMID host pool zone, runtime growth: precondition, want an accepted re-plan that grows a host "
                "pool, got ok=%d reason=%s pool=%zu\n",
                replanned ? 1 : 0, ggml_sycl::moe_mmid_runtime_reason_name(reason), pool);
            arm_ok = false;
        } else if (grown.host_zone_weight_bytes != closed_nvfp4.host_zone_weight_bytes + pool ||
                   grown.host_zone_staging_bytes != closed_nvfp4.host_zone_staging_bytes ||
                   grown.host_zone_scratch_bytes != closed_nvfp4.host_zone_scratch_bytes) {
            printf(
                "FAIL: MMID host pool zone, runtime growth: the %zu-byte growth must go to the WEIGHT host zone only, "
                "got %s from %s\n",
                pool, host_zones(grown).c_str(), host_zones(closed_nvfp4).c_str());
            arm_ok = false;
        }
        if (arm_ok) {
            printf(
                "PASS: MMID host pool zone, runtime growth: the %zu-byte host pool grows the WEIGHT host zone only "
                "(%s from %s)\n",
                pool, host_zones(grown).c_str(), host_zones(closed_nvfp4).c_str());
        }
        ok = arm_ok && ok;
    }
    // A model without a Q1_0/NVFP4 expert plans no pool, so its host zones are the same with the route open or closed.
    {
        ggml_sycl::placement_plan open_mxfp4, closed_mxfp4;
        {
            ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/true);
            open_mxfp4 = plan_inventory_on(mxfp4_inventory, 1024u * mib);
        }
        {
            ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/false);
            closed_mxfp4 = plan_inventory_on(mxfp4_inventory, 1024u * mib);
        }
        if (open_mxfp4.moe_mmid_host_pool_bytes != 0 ||
            open_mxfp4.host_zone_weight_bytes != closed_mxfp4.host_zone_weight_bytes ||
            open_mxfp4.host_zone_staging_bytes != closed_mxfp4.host_zone_staging_bytes ||
            open_mxfp4.host_zone_scratch_bytes != closed_mxfp4.host_zone_scratch_bytes) {
            printf(
                "FAIL: MMID host pool zone, MXFP4 experts: want no pool and the same host zones, got pool=%zu open "
                "%s closed %s\n",
                open_mxfp4.moe_mmid_host_pool_bytes, host_zones(open_mxfp4).c_str(), host_zones(closed_mxfp4).c_str());
            ok = false;
        } else {
            printf("PASS: MMID host pool zone, MXFP4 experts: no pool, host zones unchanged (%s)\n",
                   host_zones(open_mxfp4).c_str());
        }
    }

    if (ok) {
        printf(
            "PASS: MoE MMID workspace pool is charged only for a reachable route and an expert type it admits, and a "
            "rejected pool stays out of the runtime re-plan\n");
    }
    return ok;
}

// The context's host-tier KV leaves the MMID device pool its VRAM (llama.cpp-fqis): the pool is charged to the plan
// after the planner's running remainder was last cut, so the estimate takes it off the VRAM the plan leaves free. One
// NVFP4 layer with the route open carries a pool, and a 1% fill refuses its one FULL layer's room by price. A context
// that fills the free VRAM exactly takes nothing from an expert or the pool, so its room is held for free
// (llama.cpp-idar) and it stays on the device. One that also takes the pool's bytes must be refused, keep the pool and
// go to the host; a certificate that left the pool out would hold that room and lose the pool (llama.cpp-c9vv).
static bool run_kv_context_host_bytes_mmid_pool_test() {
    constexpr size_t mib    = 1024u * 1024u;
    constexpr size_t cell   = 512;  // 128 K and 128 V f16 elements a cell
    constexpr size_t budget = 1024u * mib;
    const size_t     slack  = ggml_sycl::kv_host_alloc_slack_per_layer;

    const auto & info = ggml_sycl_info();
    if (info.device_count <= 0) {
        printf("PASS: the MMID pool's context host-tier KV test skipped with no device\n");
        return true;
    }
    ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/true);

    std::vector<ggml_sycl::placement_tensor_info> inventory = moe_pp_inventory(GGML_TYPE_NVFP4);
    inventory.push_back({ "blk.0.attn_q.weight", 64 * 1024 });
    const auto plan_at = [&](uint32_t n_ctx_context) {
        ggml_sycl::placement_kv_info kv{};
        kv.n_layer        = 1;
        kv.n_embd_k_gqa   = 128;
        kv.n_embd_v_gqa   = 128;
        kv.n_ctx          = 512;
        kv.n_ubatch       = 512;
        kv.n_ctx_context  = n_ctx_context;
        kv.n_expert_used  = 4;
        kv.ctx_fill_pct   = 1.0;
        kv.host_attn_gbps = 30.0;
        kv.host_split_us  = 0.0;
        kv.layer_kind     = { GGML_SYCL_KV_LAYER_FULL };
        kv.layer_k_width  = { 128 };
        kv.layer_v_width  = { 128 };
        return ggml_sycl::compute_placement_plan(inventory, budget, 0, kv, nullptr, moe_pp_n_experts,
                                                 ggml_sycl::host_ledger_budget());
    };

    const auto   probe     = plan_at(512);
    const size_t pool      = probe.moe_mmid_device_pool_bytes;
    const size_t free_vram = budget > probe.vram_bytes ? budget - probe.vram_bytes : 0;
    if (pool < cell || free_vram == 0 || probe.kv_context_reserve_bytes != 0 || probe.get_kv_device(0) != 0) {
        printf(
            "FAIL: the MMID pool's context host-tier KV: vacuous fixture: pool %zu, free VRAM %zu, held room %zu "
            "(want 0), kv device %d (want 0)\n",
            pool, free_vram, probe.kv_context_reserve_bytes, probe.get_kv_device(0));
        return false;
    }
    bool ok = true;
    for (const bool over : { false, true }) {
        const uint32_t n_ctx = static_cast<uint32_t>(512 + (over ? free_vram + pool : free_vram) / cell);
        const auto     plan  = plan_at(n_ctx);
        const size_t   want  = over ? n_ctx * cell + slack : 0;
        const size_t   room  = over ? 0 : (n_ctx - 512) * cell;
        if (plan.vram_bytes != probe.vram_bytes + room || plan.moe_mmid_device_pool_bytes != pool ||
            plan.kv_context_reserve_bytes != room || plan.kv_context_host_bytes != want) {
            printf(
                "FAIL: the MMID pool's context host-tier KV at n_ctx %u (%s): host-tier KV %zu (want %zu); vram %zu "
                "(probe %zu), pool %zu (probe %zu), held room %zu (want %zu)\n",
                n_ctx, over ? "the free VRAM and the pool" : "the free VRAM", plan.kv_context_host_bytes, want,
                plan.vram_bytes, probe.vram_bytes, plan.moe_mmid_device_pool_bytes, pool, plan.kv_context_reserve_bytes,
                room);
            ok = false;
        }
    }
    if (ok) {
        printf(
            "PASS: the context's host-tier KV leaves the MMID device pool (%zu bytes) its VRAM: a context that fills "
            "the %zu free bytes stays on the device and one that takes the pool's goes to the host\n",
            pool, free_vram);
    }
    return ok;
}

// The bound unified_alloc() holds a request that may not grow its host zone to (forbid_host_zone_growth: the MMID
// workspace host pool, the SYCL host pool, the prompt pipeline's stage buffers). The WEIGHT arm is the Inkling B70
// load: the plan places no host weight, so WEIGHT is reserved at 64 MiB plus the 128 KiB MMID host pool, the model
// load grows it by twelve 2 GiB chunks for the host weights it places through the SYCL host buffer type, and the
// pool then asks for 128 KiB of a zone that has 2.77 GB free.
static bool run_host_zone_no_growth_bound_test() {
    constexpr size_t mib      = 1024ull * 1024ull;
    constexpr size_t gib      = 1024ull * mib;
    constexpr size_t pool     = 128ull * 1024ull;
    const size_t     reserved = 64ull * mib + pool;
    const size_t     grown    = reserved + 12ull * 2ull * gib;
    const size_t     used     = static_cast<size_t>(21.29 * static_cast<double>(gib));
    bool             ok       = true;

    const size_t weight_bound = ggml_sycl::host_zone_no_growth_bound(ggml_sycl::host_zone_id::WEIGHT, reserved, grown);
    if (weight_bound == 0 || used + pool > weight_bound) {
        printf(
            "FAIL: host zone no-growth bound, WEIGHT grown by the load: want room for the %zu-byte MMID host pool in "
            "the zone's %zu bytes with %zu used, got bound %zu (reserved %zu)\n",
            pool, grown, used, weight_bound, reserved);
        ok = false;
    }
    if (ggml_sycl::host_zone_no_growth_bound(ggml_sycl::host_zone_id::WEIGHT, reserved, reserved) != reserved) {
        printf("FAIL: host zone no-growth bound, WEIGHT not grown: want the reservation\n");
        ok = false;
    }
    // Every tenant of STAGING is planned: a growth-allowed request that grew it does not widen a no-growth request's
    // room past the plan.
    const size_t staging_reserved = 2ull * gib;
    for (const ggml_sycl::host_zone_id zone :
         { ggml_sycl::host_zone_id::STAGING, ggml_sycl::host_zone_id::SCRATCH, ggml_sycl::host_zone_id::KV }) {
        const size_t bound =
            ggml_sycl::host_zone_no_growth_bound(zone, staging_reserved, staging_reserved + 2ull * gib);
        if (bound != staging_reserved) {
            printf("FAIL: host zone no-growth bound, %s grown: want the reservation %zu, got %zu\n",
                   ggml_sycl::host_zone_name(zone), staging_reserved, bound);
            ok = false;
        }
    }

    // The host pool's refusal names the condition its allocation missed on.
    using M = ggml_sycl::host_zone_alloc_miss;
    using R = ggml_sycl::moe_mmid_materialize_refusal;

    const struct {
        M            miss;
        R            want;
        const char * name;
    } cases[] = {
        { M::NONE,                 R::HOST_POOL_ALLOCATION_FAILED,    "host-pool-allocation-failed"    },
        { M::ZONES_NOT_CONFIGURED, R::HOST_POOL_ZONES_NOT_CONFIGURED, "host-pool-zones-not-configured" },
        { M::OVER_NO_GROWTH_BOUND, R::HOST_POOL_OVER_NO_GROWTH_BOUND, "host-pool-over-no-growth-bound" },
        { M::NO_CONTIGUOUS_BLOCK,  R::HOST_POOL_NO_CONTIGUOUS_BLOCK,  "host-pool-no-contiguous-block"  },
        { M::GROWTH_FAILED,        R::HOST_POOL_ALLOCATION_FAILED,    "host-pool-allocation-failed"    },
    };

    for (const auto & c : cases) {
        const R got = ggml_sycl::moe_mmid_host_pool_refusal(c.miss);
        if (got != c.want || std::strcmp(ggml_sycl::moe_mmid_materialize_refusal_name(got), c.name) != 0) {
            printf("FAIL: MMID host pool refusal for miss %s: want %s, got %s\n",
                   ggml_sycl::host_zone_alloc_miss_name(c.miss), c.name,
                   ggml_sycl::moe_mmid_materialize_refusal_name(got));
            ok = false;
        }
    }

    if (ok) {
        printf(
            "PASS: host zone no-growth bound: WEIGHT grown by the load holds the MMID host pool (bound %zu, used "
            "%zu), STAGING/SCRATCH/KV keep their reservation, and the pool's refusal names its host-zone miss\n",
            weight_bound, used);
    }
    return ok;
}

static bool run_moe_decode_down_phase_split_policy_test() {
    ggml_sycl::test_moe_decode_down_layout_policy_input in{};
    in.n_tokens                          = 1;
    in.selected_dpas_materialize_enabled = true;
    in.effective_layout_is_dpas          = false;
    in.explicit_decode_dpas_enabled      = false;
    auto result = ggml_sycl::test_moe_decode_down_layout_policy(in);
    if (result.layout != GGML_LAYOUT_SOA || std::strcmp(result.reason, "decode-dpas-requires-explicit-env") != 0) {
        printf("FAIL: selected DPAS materialization alone must not select decode DPAS, got layout=%d reason=%s\n",
               (int) result.layout, result.reason);
        return false;
    }

    in.selected_dpas_materialize_enabled = false;
    in.effective_layout_is_dpas          = true;
    result                               = ggml_sycl::test_moe_decode_down_layout_policy(in);
    if (result.layout != GGML_LAYOUT_SOA || std::strcmp(result.reason, "decode-dpas-requires-explicit-env") != 0) {
        printf("FAIL: effective planner DPAS alone must not select decode DPAS, got layout=%d reason=%s\n",
               (int) result.layout, result.reason);
        return false;
    }

    in.explicit_decode_dpas_enabled = true;
    result                          = ggml_sycl::test_moe_decode_down_layout_policy(in);
    if (result.layout != GGML_LAYOUT_MXFP4_DPAS || std::strcmp(result.reason, "decode-dpas-explicit") != 0) {
        printf("FAIL: explicit decode DPAS env should allow eligible DPAS, got layout=%d reason=%s\n",
               (int) result.layout, result.reason);
        return false;
    }

    in.dpas_shape_eligible = false;
    result                 = ggml_sycl::test_moe_decode_down_layout_policy(in);
    if (result.layout != GGML_LAYOUT_SOA || std::strcmp(result.reason, "decode-dpas-shape") != 0) {
        printf("FAIL: explicit decode DPAS must still reject ineligible shape, got layout=%d reason=%s\n",
               (int) result.layout, result.reason);
        return false;
    }

    in.dpas_shape_eligible               = true;
    in.decode_i8_candidate               = true;
    in.effective_layout_is_dpas          = false;
    in.selected_dpas_materialize_enabled = false;
    in.explicit_decode_dpas_enabled      = false;
    result                               = ggml_sycl::test_moe_decode_down_layout_policy(in);
    if (result.layout != GGML_LAYOUT_MXFP4_I8 || std::strcmp(result.reason, "decode-i8-selected") != 0) {
        printf("FAIL: existing decode I8 candidate should remain selected, got layout=%d reason=%s\n",
               (int) result.layout, result.reason);
        return false;
    }

    in.selected_dpas_materialize_enabled = true;
    in.explicit_decode_dpas_enabled      = true;
    result                               = ggml_sycl::test_moe_decode_down_layout_policy(in);
    if (result.layout != GGML_LAYOUT_MXFP4_DPAS || std::strcmp(result.reason, "decode-dpas-explicit") != 0) {
        printf("FAIL: explicit decode DPAS should take precedence over I8 candidate, got layout=%d reason=%s\n",
               (int) result.layout, result.reason);
        return false;
    }

    printf("PASS: MoE decode down layout policy requires the explicit DPAS env and keeps an I8 candidate\n");
    return true;
}

static bool run_multi_device_no_p2p_cohesive_moe_layer_test() {
    constexpr size_t mib       = 1024u * 1024u;
    constexpr int    n_experts = 2;
    constexpr int    ncols     = 4096;
    constexpr int    nrows     = 1928;

    auto make_dense = [](const char * name) {
        constexpr int hidden_dim = 4096;
        constexpr int tokens     = 512;

        ggml_sycl::placement_tensor_info tensor;
        tensor.name  = name;
        tensor.type  = GGML_TYPE_F16;
        tensor.ne[0] = hidden_dim;
        tensor.ne[1] = tokens;
        tensor.size  = ggml_row_size(GGML_TYPE_F16, hidden_dim) * static_cast<size_t>(tokens);
        return tensor;
    };

    auto make_mxfp4 = [&](const char * name) {
        ggml_sycl::placement_tensor_info tensor;
        tensor.name  = name;
        tensor.type  = GGML_TYPE_MXFP4;
        tensor.ne[0] = ncols;
        tensor.ne[1] = nrows;
        tensor.ne[2] = n_experts;
        tensor.ne[3] = 1;
        tensor.size =
            ggml_row_size(GGML_TYPE_MXFP4, ncols) * static_cast<size_t>(nrows) * static_cast<size_t>(n_experts);
        return tensor;
    };

    const std::vector<ggml_sycl::placement_tensor_info> inventory = {
        make_dense("blk.0.attn_q.weight"),      make_mxfp4("blk.0.ffn_gate_exps.weight"),
        make_mxfp4("blk.0.ffn_up_exps.weight"), make_mxfp4("blk.0.ffn_down_exps.weight"),
        make_dense("blk.1.attn_q.weight"),      make_mxfp4("blk.1.ffn_gate_exps.weight"),
        make_mxfp4("blk.1.ffn_up_exps.weight"), make_mxfp4("blk.1.ffn_down_exps.weight"),
    };
    const std::vector<ggml_sycl::device_budget> devices = {
        { 0, 128u * mib, 128u * mib, 1.0, true },
        { 1, 40u * mib,  40u * mib,  4.0, true },
    };

    ggml_sycl::placement_kv_info kv_info{};
    kv_info.n_ubatch = 512;
    auto plan = ggml_sycl::compute_multi_device_plan(devices, inventory, 2, ggml_sycl::multi_gpu_mode::EXPERT, kv_info,
                                                     nullptr, n_experts, ggml_sycl::host_ledger_budget());

    if (plan.fastest_dense_device != 1) {
        printf("FAIL: expected fastest dense device 1, got %d\n", plan.fastest_dense_device);
        return false;
    }
    if (plan.get_layer_device(0) != 0 || plan.get_layer_device(1) != 0) {
        printf("FAIL: expected no-P2P cohesive layer set to stay on primary [0,0], got [%d,%d]\n",
               plan.get_layer_device(0), plan.get_layer_device(1));
        return false;
    }
    if (plan.layer_blocks.size() != 1 || plan.layer_blocks[0].dense_device != 0) {
        printf("FAIL: expected one primary cohesive layer block for no-P2P fit, blocks=%zu device=%d\n",
               plan.layer_blocks.size(), plan.layer_blocks.empty() ? -1 : plan.layer_blocks[0].dense_device);
        return false;
    }

    for (int layer = 0; layer < 2; ++layer) {
        const int expected_device = plan.get_layer_device(layer);
        for (int expert = 0; expert < n_experts; ++expert) {
            for (ggml_sycl::expert_tensor_role role :
                 { ggml_sycl::expert_tensor_role::GATE, ggml_sycl::expert_tensor_role::UP,
                   ggml_sycl::expert_tensor_role::DOWN }) {
                const auto placement = plan.lookup_expert_placement(layer, expert, role);
                if (!placement.found() || !placement.on_device || placement.target_device != expected_device) {
                    printf("FAIL: layer %d expert %d role %d expected target %d, found=%d on_device=%d target=%d\n",
                           layer, expert, static_cast<int>(role), expected_device, placement.found() ? 1 : 0,
                           placement.on_device ? 1 : 0, placement.target_device);
                    return false;
                }
            }
        }
    }

    printf("PASS: no-P2P multi-device MoE planner keeps dense/KV/experts cohesive by layer block\n");
    return true;
}

// llama.cpp-n8da: with two physical GPUs the backend exposes only device 0 to the registry by default, yet the
// multi-device planner budgets both, so experts may land on device 1. An MMID workspace is admitted only by a backend
// context on its owner, and no backend context can exist for a hidden device, so the plan must not carry a workspace
// for device 1, nor refuse the pool because device 1's experts have no owner. The second arm exposes both devices (a
// split mode) and is the control that the rule keys on exposure, not on "secondary".
//
// The experts are NVFP4, a type the direct route admits: no other type draws a pool, so no other type can name an
// owner at all. No secondary executor runs them, so they never reach device 1 as a replica (the route the MXFP4 form
// of this fixture took, an SOA alternate there). They reach it as a primary through the no-P2P cohesive placement:
// two layers that together fit neither device, each layer (dense weight and experts) fitting either, so layer 0 goes
// to the faster device 1 and layer 1 to device 0, each with its experts.
static bool run_multi_device_mmid_owner_exposure_test() {
    constexpr size_t mib           = 1024u * 1024u;
    constexpr int    n_expert_used = 4;
    constexpr int    hidden_dim    = 4096;
    constexpr int    dense_rows    = 49152;  // 384 MiB of F16 per layer

    auto make_dense = [](const char * name) {
        ggml_sycl::placement_tensor_info tensor;
        tensor.name  = name;
        tensor.type  = GGML_TYPE_F16;
        tensor.ne[0] = hidden_dim;
        tensor.ne[1] = dense_rows;
        tensor.size  = ggml_row_size(GGML_TYPE_F16, hidden_dim) * static_cast<size_t>(dense_rows);
        return tensor;
    };
    auto make_expert = [](const char * name) {
        ggml_sycl::placement_tensor_info tensor;
        tensor.name  = name;
        tensor.type  = GGML_TYPE_NVFP4;
        tensor.ne[0] = moe_pp_ncols;
        tensor.ne[1] = moe_pp_nrows;
        tensor.ne[2] = moe_pp_n_experts;
        tensor.ne[3] = 1;
        tensor.size  = ggml_row_size(GGML_TYPE_NVFP4, moe_pp_ncols) * static_cast<size_t>(moe_pp_nrows) *
                      static_cast<size_t>(moe_pp_n_experts);
        return tensor;
    };
    const std::vector<ggml_sycl::placement_tensor_info> inventory = {
        make_dense("blk.0.attn_q.weight"),       make_expert("blk.0.ffn_gate_exps.weight"),
        make_expert("blk.0.ffn_up_exps.weight"), make_expert("blk.0.ffn_down_exps.weight"),
        make_dense("blk.1.attn_q.weight"),       make_expert("blk.1.ffn_gate_exps.weight"),
        make_expert("blk.1.ffn_up_exps.weight"), make_expert("blk.1.ffn_down_exps.weight"),
    };
    const std::vector<ggml_sycl::device_budget> devices = {
        { 0, 700u * mib, 700u * mib, 1.0, true },
        { 1, 700u * mib, 700u * mib, 4.0, true },
    };
    ggml_sycl::placement_kv_info kv_info{};
    kv_info.n_ubatch      = 512;
    kv_info.n_expert_used = n_expert_used;

    ggml_sycl::test_moe_mmid_route_reachable_override_guard mmid_guard(/*reachable=*/true);

    auto plan_with_exposed = [&](int exposed) {
        ggml_sycl_device_info info = make_mock_sycl_info(2);
        info.device_count          = exposed;  // total_gpu_count stays 2
        ggml_sycl::test_sycl_info_override_guard info_guard(info);
        return ggml_sycl::compute_multi_device_plan(devices, inventory, 2, ggml_sycl::multi_gpu_mode::EXPERT, kv_info,
                                                    nullptr, moe_pp_n_experts, ggml_sycl::host_ledger_budget());
    };
    // Expert entries whose on-device placement, or one of whose alternates, targets `device`.
    auto experts_on = [](const ggml_sycl::placement_plan & plan, int device) {
        size_t count = 0;
        for (const auto & entry : plan.entries) {
            if (entry.expert_id < 0) {
                continue;
            }
            bool on = entry.on_device && entry.target_device == device;
            for (const auto & alternate : entry.alternate_layouts) {
                const int target = alternate.target_device >= 0 ? alternate.target_device : entry.target_device;
                on               = on || target == device;
            }
            count += on ? 1 : 0;
        }
        return count;
    };
    auto has_owner = [](const ggml_sycl::placement_plan & plan, int device) {
        for (const auto & workspace : plan.moe_mmid_workspaces) {
            if (workspace.valid && workspace.owner_device == device) {
                return true;
            }
        }
        return false;
    };
    // Re-runs the planner's workspace pass (the runtime re-plan reuses plan_moe_mmid_workspaces) on `replanned` with
    // every device exposed. When it succeeds, a workspace on a device means the placement gives that device an
    // executable expert owner, so a tree that ignored exposure would have planned one at load. The re-plan also
    // re-checks the budgets, so a refusal says nothing about ownership; the caller reports it on its own.
    auto replan_all_exposed = [&](ggml_sycl::placement_plan & replanned, ggml_sycl::moe_mmid_runtime_reason * reason) {
        ggml_sycl_device_info info = make_mock_sycl_info(2);
        info.device_count          = 2;
        ggml_sycl::test_sycl_info_override_guard info_guard(info);
        return ggml_sycl::replan_moe_mmid_workspaces_for_runtime(replanned, inventory, n_expert_used, reason);
    };

    bool ok = true;
    {
        const auto                         plan          = plan_with_exposed(1);
        const size_t                       on0           = experts_on(plan, 0);
        const size_t                       on1           = experts_on(plan, 1);
        bool                               arm           = true;
        // Positive control: this placement gives device 1 an EXECUTABLE expert owner (an on-device expert or an
        // executable alternate there), not just an entry naming it, so a tree that ignored exposure would plan a
        // workspace on device 1 and fail below.
        ggml_sycl::placement_plan          replanned     = plan;
        ggml_sycl::moe_mmid_runtime_reason replan_reason = ggml_sycl::moe_mmid_runtime_reason::OK;
        if (!replan_all_exposed(replanned, &replan_reason)) {
            printf(
                "FAIL: MMID owner exposure, 1 of 2 exposed: the all-exposed re-plan refused (reason=%s), so whether "
                "device 1 has an executable expert owner is unknown\n",
                ggml_sycl::moe_mmid_runtime_reason_name(replan_reason));
            arm = false;
        } else if (on1 == 0 || !has_owner(replanned, 1)) {
            printf(
                "FAIL: MMID owner exposure, 1 of 2 exposed: vacuous fixture, no executable expert owner on device 1 "
                "(entries targeting device1=%zu, all-exposed re-plan owner1=%d)\n",
                on1, has_owner(replanned, 1) ? 1 : 0);
            arm = false;
        }
        for (const auto & workspace : plan.moe_mmid_workspaces) {
            if (workspace.owner_device != 0) {
                printf(
                    "FAIL: MMID owner exposure, 1 of 2 exposed: workspace planned for hidden device %d "
                    "(no backend context can bind or admit it)\n",
                    workspace.owner_device);
                arm = false;
            }
        }
        if (!plan.moe_mmid_workspace_valid || (on0 > 0 && !has_owner(plan, 0))) {
            printf(
                "FAIL: MMID owner exposure, 1 of 2 exposed: primary pool not planned, valid=%d owner0=%d "
                "experts on device0=%zu device1=%zu\n",
                plan.moe_mmid_workspace_valid ? 1 : 0, has_owner(plan, 0) ? 1 : 0, on0, on1);
            arm = false;
        }
        if (arm) {
            printf(
                "PASS: MMID owner exposure, 1 of 2 exposed: %zu expert entries on hidden device 1, an executable "
                "owner there, and no workspace there; %zu workspace(s), primary owner=%d\n",
                on1, plan.moe_mmid_workspaces.size(), has_owner(plan, 0) ? 1 : 0);
        }
        ok = arm && ok;
    }
    {
        const auto plan = plan_with_exposed(2);
        const bool arm  = experts_on(plan, 1) > 0 && plan.moe_mmid_workspace_valid && has_owner(plan, 1);
        if (arm) {
            printf(
                "PASS: MMID owner exposure, 2 of 2 exposed (control): device 1 is an exposed owner and keeps its "
                "workspace\n");
        } else {
            printf(
                "FAIL: MMID owner exposure, 2 of 2 exposed (control): expected a workspace for device 1, "
                "experts on device1=%zu valid=%d owner1=%d\n",
                experts_on(plan, 1), plan.moe_mmid_workspace_valid ? 1 : 0, has_owner(plan, 1) ? 1 : 0);
        }
        ok = arm && ok;
    }
    return ok;
}

static bool run_regression_guard_policy_test() {
    if (ggml_sycl::test_moe_primary_uses_expert_handles(
            /*planner_primary_fastpath_guard_active=*/false,
            /*planner_has_moe_plan_for_primary=*/true,
            /*is_moe_expert_weight=*/true)) {
        printf("FAIL: single-GPU MoE should keep direct resolve instead of forcing expert handles\n");
        return false;
    }
    if (!ggml_sycl::test_moe_primary_uses_expert_handles(
            /*planner_primary_fastpath_guard_active=*/true,
            /*planner_has_moe_plan_for_primary=*/true,
            /*is_moe_expert_weight=*/true)) {
        printf("FAIL: planner-owned multi-device MoE should use expert handles\n");
        return false;
    }
    if (ggml_sycl::test_moe_primary_uses_expert_handles(
            /*planner_primary_fastpath_guard_active=*/true,
            /*planner_has_moe_plan_for_primary=*/false,
            /*is_moe_expert_weight=*/true)) {
        printf("FAIL: MoE expert handles require an active primary plan\n");
        return false;
    }
    if (ggml_sycl::test_moe_primary_uses_expert_handles(
            /*planner_primary_fastpath_guard_active=*/true,
            /*planner_has_moe_plan_for_primary=*/true,
            /*is_moe_expert_weight=*/false)) {
        printf("FAIL: non-MoE tensors should not use MoE expert handles\n");
        return false;
    }

    constexpr size_t mib                  = 1024ull * 1024ull;
    constexpr size_t b50_total            = 16304ull * mib;
    constexpr size_t caller_reserved      = 565ull * mib;
    constexpr size_t safe_headroom        = 576ull * mib;
    constexpr size_t b50_public_budget    = b50_total - caller_reserved;
    const size_t     b50_full_headroom    = b50_total / 10;
    const size_t     b50_clamped_headroom = ggml_sycl::test_arena_external_headroom_bytes(b50_total, b50_public_budget);
    if (b50_clamped_headroom != safe_headroom) {
        printf("FAIL: arena headroom should raise undersized caller slack to the safe floor, got %zu expected %zu\n",
               b50_clamped_headroom, safe_headroom);
        return false;
    }
    const size_t b50_default_headroom = ggml_sycl::test_arena_external_headroom_bytes(b50_total, b50_total);
    if (b50_default_headroom != b50_full_headroom) {
        printf("FAIL: arena headroom should use proportional B50 default, got %zu expected %zu\n", b50_default_headroom,
               b50_full_headroom);
        return false;
    }
    constexpr size_t b580_total         = 12288ull * mib;
    constexpr size_t b580_public_budget = b580_total - 512ull * mib;
    const size_t     b580_headroom      = ggml_sycl::test_arena_external_headroom_bytes(b580_total, b580_public_budget);
    if (b580_headroom != safe_headroom) {
        printf("FAIL: arena headroom should not leave only the exact graph scratch floor, got %zu expected %zu\n",
               b580_headroom, safe_headroom);
        return false;
    }
    if (ggml_sycl::test_arena_external_headroom_bytes(0, b50_total) != 0) {
        printf("FAIL: zero VRAM total should opt out of arena headroom capping\n");
        return false;
    }

    // llama.cpp-o3h1: unified_cache_max_external_headroom() must mirror the
    // FULL composition unified_cache::arena_reserve() applies -- NOT just
    // arena_default_external_headroom()'s own term, but that term maxed with
    // the oneDNN batched-pipeline-aware floor from vram-headroom.hpp (queried
    // with the pipeline conservatively assumed planned, since
    // compute_vram_budget_for_plan() runs before that flag is decided for the
    // current model). Derive "expected" from the same two component
    // functions the implementation composes, rather than hand-rounded
    // literals, so this test tracks the real formula.
    const size_t b50_expected_max =
        std::max(ggml_sycl::test_arena_external_headroom_bytes(b50_total, 0),
                 ggml_sycl::vram_external_headroom_bytes(b50_total, /*onednn_pipeline_planned=*/true));
    const size_t b50_max_headroom = ggml_sycl::unified_cache_max_external_headroom(b50_total);
    if (b50_max_headroom != b50_expected_max) {
        printf("FAIL: max external headroom should equal the composed default, got %zu expected %zu\n",
               b50_max_headroom, b50_expected_max);
        return false;
    }

    // Tiny device: the pipeline-aware 1 GiB floor (vram_external_headroom_bytes)
    // dominates arena_default_external_headroom()'s own (smaller) safe floor.
    constexpr size_t tiny_total = 4096ull * mib;  // 4 GiB
    const size_t     tiny_expected =
        std::max(ggml_sycl::test_arena_external_headroom_bytes(tiny_total, 0),
                 ggml_sycl::vram_external_headroom_bytes(tiny_total, /*onednn_pipeline_planned=*/true));
    const size_t tiny_headroom = ggml_sycl::unified_cache_max_external_headroom(tiny_total);
    if (tiny_headroom != tiny_expected) {
        printf("FAIL: tiny-device max headroom mismatch, got %zu expected %zu\n", tiny_headroom, tiny_expected);
        return false;
    }

    // Huge device: the pipeline-aware 6% term is UNCAPPED and exceeds
    // arena_default_external_headroom()'s 2 GiB cap -- the composition (not
    // either term alone) is what must be tested here.
    constexpr size_t huge_total = 65536ull * mib;  // 64 GiB
    const size_t     huge_expected =
        std::max(ggml_sycl::test_arena_external_headroom_bytes(huge_total, 0),
                 ggml_sycl::vram_external_headroom_bytes(huge_total, /*onednn_pipeline_planned=*/true));
    const size_t huge_headroom = ggml_sycl::unified_cache_max_external_headroom(huge_total);
    if (huge_headroom != huge_expected) {
        printf("FAIL: huge-device max headroom mismatch, got %zu expected %zu\n", huge_headroom, huge_expected);
        return false;
    }
    if (huge_headroom <= 2048ull * mib) {
        printf("FAIL: huge-device max headroom should exceed the 2 GiB cap via the pipeline-aware term, got %zu MiB\n",
               huge_headroom / mib);
        return false;
    }

    // Divergence: the max-headroom (budget_bytes=0, pipeline conservatively
    // assumed) form must return a value at least as large as a caller-
    // supplied-budget form whose caller-reserve clamp binds
    // (b50_clamped_headroom above == the safe floor, well below the composed
    // default). This is exactly the gap that starved FLASH_ATTN_EXT/
    // MUL_MAT_ID at GGML_SYCL_VRAM_BUDGET_PCT=100 before this fix: the
    // planner's budget computation must use the max form, not a
    // budget-dependent one.
    if (b50_max_headroom < b50_clamped_headroom) {
        printf("FAIL: max external headroom (%zu) must be >= the caller-clamped headroom (%zu) for the same device\n",
               b50_max_headroom, b50_clamped_headroom);
        return false;
    }

    constexpr size_t weight_slot = 64ull * mib;
    constexpr size_t act_slot    = 16ull * mib;
    constexpr size_t out_slot    = 32ull * mib;
    if (ggml_sycl::test_pp_moe_onednn_runtime_ring_depth(0) != 1) {
        printf("FAIL: missing PP MoE oneDNN scratch plan should fall back to one serialized slot\n");
        return false;
    }
    if (ggml_sycl::test_pp_moe_onednn_runtime_ring_depth(2) != 2) {
        printf("FAIL: explicit PP MoE oneDNN scratch plan should be preserved\n");
        return false;
    }
    if (ggml_sycl::test_pp_moe_onednn_effective_ring_depth(4) != 1) {
        printf("FAIL: serialized PP MoE oneDNN scratch should budget one reusable slot\n");
        return false;
    }
    const size_t planned_pp_moe_scratch =
        ggml_sycl::test_pp_moe_onednn_planned_scratch_bytes(weight_slot, act_slot, out_slot, 4);
    const size_t expected_pp_moe_scratch = weight_slot + act_slot + out_slot;
    if (planned_pp_moe_scratch != expected_pp_moe_scratch) {
        printf("FAIL: PP MoE oneDNN scratch should not reserve unused future slots, got %zu expected %zu\n",
               planned_pp_moe_scratch, expected_pp_moe_scratch);
        return false;
    }
    constexpr int planned_scratch_device = 0;
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(planned_scratch_device, weight_slot, act_slot, out_slot,
                                                               4);
    if (ggml_sycl::unified_cache_get_planned_pp_moe_onednn_ring_depth(planned_scratch_device) != 1) {
        printf("FAIL: planned PP MoE oneDNN scratch should store the effective serialized ring depth\n");
        return false;
    }
    if (ggml_sycl::unified_cache_get_planned_pp_moe_onednn_scratch_bytes(planned_scratch_device) !=
        expected_pp_moe_scratch) {
        printf("FAIL: planned PP MoE oneDNN scratch bytes should match one reusable slot\n");
        return false;
    }
    if (ggml_sycl::unified_cache_get_planned_pp_moe_onednn_weight_slot_bytes(planned_scratch_device) != weight_slot ||
        ggml_sycl::unified_cache_get_planned_pp_moe_onednn_activation_slot_bytes(planned_scratch_device) != act_slot ||
        ggml_sycl::unified_cache_get_planned_pp_moe_onednn_output_slot_bytes(planned_scratch_device) != out_slot) {
        printf("FAIL: planned PP MoE oneDNN scratch should preserve per-slot byte sizes\n");
        return false;
    }
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(planned_scratch_device, 0, 0, 0, 0);

    const uint32_t same_phase_actions = ggml_sycl::test_graph_boundary_policy_actions(
        /*active_graph_valid=*/true,
        /*same_phase=*/true,
        /*graph_key_matches=*/true);
    if (same_phase_actions != ggml_sycl::TEST_GRAPH_BOUNDARY_DRAIN_RETAINED) {
        printf("FAIL: same-phase graph replay must drain retained handles without resetting scratch, got 0x%x\n",
               same_phase_actions);
        return false;
    }

    const uint32_t phase_change_actions = ggml_sycl::test_graph_boundary_policy_actions(
        /*active_graph_valid=*/true,
        /*same_phase=*/false,
        /*graph_key_matches=*/true);
    const uint32_t clear_and_reset =
        ggml_sycl::TEST_GRAPH_BOUNDARY_CLEAR_ACTIVE | ggml_sycl::TEST_GRAPH_BOUNDARY_RESET_ARENAS;
    if (phase_change_actions != clear_and_reset) {
        printf("FAIL: graph phase change must clear active graph and reset scratch, got 0x%x expected 0x%x\n",
               phase_change_actions, clear_and_reset);
        return false;
    }

    const uint32_t signature_miss_actions = ggml_sycl::test_graph_boundary_policy_actions(
        /*active_graph_valid=*/true,
        /*same_phase=*/true,
        /*graph_key_matches=*/false);
    if (signature_miss_actions != clear_and_reset) {
        printf("FAIL: graph signature miss must clear active graph and reset scratch, got 0x%x expected 0x%x\n",
               signature_miss_actions, clear_and_reset);
        return false;
    }

    const uint32_t no_graph_actions = ggml_sycl::test_graph_boundary_policy_actions(
        /*active_graph_valid=*/false,
        /*same_phase=*/false,
        /*graph_key_matches=*/false);
    if (no_graph_actions != ggml_sycl::TEST_GRAPH_BOUNDARY_RESET_ARENAS) {
        printf("FAIL: graph entry without an active replay graph must reset scratch, got 0x%x\n", no_graph_actions);
        return false;
    }

    if (ggml_sycl::test_moe_block_graphlet_requested_size_from_env(nullptr, nullptr) != 0 ||
        ggml_sycl::test_moe_block_graphlet_requested_size_from_env("0", "4") != 0) {
        printf("FAIL: MoE block graphlets must be opt-in even when a size is configured\n");
        return false;
    }
    if (ggml_sycl::test_moe_block_graphlet_requested_size_from_env("1", nullptr) != 2) {
        printf("FAIL: MoE block graphlets should default to block size 2 once explicitly enabled\n");
        return false;
    }
    if (ggml_sycl::test_moe_block_graphlet_requested_size_from_env("1", "4") != 4 ||
        ggml_sycl::test_moe_block_graphlet_requested_size_from_env("1", "0") != 1) {
        printf("FAIL: MoE block graphlet size override should clamp to at least one block\n");
        return false;
    }
    if (!ggml_sycl::test_moe_block_graphlet_bulk_xmx_phase_disabled_from_env("1", "1", "1") ||
        ggml_sycl::test_moe_block_graphlet_bulk_xmx_phase_disabled_from_env("0", "1", "1") ||
        ggml_sycl::test_moe_block_graphlet_bulk_xmx_phase_disabled_from_env("1", "0", "1") ||
        ggml_sycl::test_moe_block_graphlet_bulk_xmx_phase_disabled_from_env("1", "1", "0") ||
        ggml_sycl::test_moe_block_graphlet_bulk_xmx_phase_disabled_from_env("1", nullptr, "1") ||
        ggml_sycl::test_moe_block_graphlet_bulk_xmx_phase_disabled_from_env("1", "1", nullptr)) {
        printf("FAIL: MoE block graphlets must be disabled only for bulk-XMX phase materialization\n");
        return false;
    }

    uint8_t               abi_a = 0;
    uint8_t               abi_b = 0;
    ggml_sycl_cache_id    id    = ggml_sycl::test_make_cache_id(&abi_a);
    ggml_sycl::mem_handle weight_a = ggml_sycl::mem_handle::from_weight_lease_snapshot(
        id, 0, &abi_a, GGML_LAYOUT_SOA, true, nullptr, {}, false, sycl::event{});
    ggml_sycl::mem_handle weight_b = ggml_sycl::mem_handle::from_weight_lease_snapshot(
        id, 0, &abi_b, GGML_LAYOUT_SOA, true, nullptr, {}, false, sycl::event{});
    if (weight_a.hash() == weight_b.hash()) {
        printf("FAIL: test setup expected distinct ABI pointer hashes for moved weight handles\n");
        return false;
    }
    if (weight_a.stable_identity_hash() != weight_b.stable_identity_hash() ||
        !weight_a.stable_identity_equal(weight_b) || !weight_a.has_stable_owner_identity()) {
        printf("FAIL: MoE graphlet signatures must use stable weight identity, not resolved ABI pointers\n");
        return false;
    }

    printf("PASS: SYCL regression guards preserve single-GPU MoE resolve and arena headroom\n");
    return true;
}

static bool run_layout_choice_test() {
    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        printf("SKIP: SYCL backend unavailable\n");
        return true;
    }

    ggml_backend_buffer_type_t host_buft = ggml_backend_sycl_host_buffer_type();
    ggml_backend_buffer_type_t dev_buft  = ggml_backend_get_default_buffer_type(backend);
    if (!host_buft || !dev_buft) {
        printf("SKIP: buffer types unavailable\n");
        ggml_backend_free(backend);
        return true;
    }

    ggml_init_params params = {
        16 * 1024 * 1024,
        nullptr,
        true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        printf("FAIL: ggml_init failed\n");
        ggml_backend_free(backend);
        return false;
    }

    const int ncols   = 1024;
    const int nrows   = 128;
    const int ntokens = 1;

    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, ncols, nrows);
    ggml_set_name(weight, "layout_choice_weight");
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, ntokens);
    ggml_set_name(input, "layout_choice_input");
    ggml_tensor * output = ggml_mul_mat(ctx, weight, input);
    ggml_set_name(output, "layout_choice_output");

    const size_t weight_size = ggml_backend_buft_get_alloc_size(host_buft, weight);
    const size_t input_size  = ggml_backend_buft_get_alloc_size(dev_buft, input);
    const size_t output_size = ggml_backend_buft_get_alloc_size(dev_buft, output);

    ggml_backend_buffer_t weight_buf = ggml_backend_buft_alloc_buffer(host_buft, weight_size);
    ggml_backend_buffer_t input_buf  = ggml_backend_buft_alloc_buffer(dev_buft, input_size);
    ggml_backend_buffer_t output_buf = ggml_backend_buft_alloc_buffer(dev_buft, output_size);

    if (!weight_buf || !input_buf || !output_buf) {
        printf("FAIL: buffer allocation failed\n");
        if (weight_buf) {
            ggml_backend_buffer_free(weight_buf);
        }
        if (input_buf) {
            ggml_backend_buffer_free(input_buf);
        }
        if (output_buf) {
            ggml_backend_buffer_free(output_buf);
        }
        ggml_free(ctx);
        ggml_backend_free(backend);
        return false;
    }

    ggml_backend_buffer_set_usage(weight_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(input_buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    ggml_backend_buffer_set_usage(output_buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

    ggml_backend_tensor_alloc(weight_buf, weight, ggml_backend_buffer_get_base(weight_buf));
    ggml_backend_tensor_alloc(input_buf, input, ggml_backend_buffer_get_base(input_buf));
    ggml_backend_tensor_alloc(output_buf, output, ggml_backend_buffer_get_base(output_buf));

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev) {
        ggml_backend_sycl_register_host_weight_tensor(dev, weight);
    }

    std::vector<uint8_t> weight_data(ggml_nbytes(weight), 0);
    std::vector<float>   input_data(ncols * ntokens, 0.1f);

    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size());
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));

    void * pre_cached = ggml_sycl_get_weight_layout_ptr(weight, 0, GGML_LAYOUT_COALESCED);
    if (!pre_cached) {
        printf("SKIP: coalesced layout unavailable, cannot validate purge\n");
        ggml_backend_buffer_free(weight_buf);
        ggml_backend_buffer_free(input_buf);
        ggml_backend_buffer_free(output_buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        return true;
    }

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        printf("FAIL: graph compute failed\n");
        ggml_backend_buffer_free(weight_buf);
        ggml_backend_buffer_free(input_buf);
        ggml_backend_buffer_free(output_buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        return false;
    }

    auto        resolved_layout = ggml_sycl_resolve(weight, 0);
    layout_mode chosen_layout   = resolved_layout ? static_cast<layout_mode>(resolved_layout.layout) : GGML_LAYOUT_AOS;
    if (!resolved_layout) {
        printf("FAIL: missing cache entry for weight after finalize\n");
        ggml_backend_buffer_free(weight_buf);
        ggml_backend_buffer_free(input_buf);
        ggml_backend_buffer_free(output_buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        return false;
    }
    if (chosen_layout != GGML_LAYOUT_SOA) {
        printf("FAIL: expected SoA layout choice, got %d\n", (int) chosen_layout);
        ggml_backend_buffer_free(weight_buf);
        ggml_backend_buffer_free(input_buf);
        ggml_backend_buffer_free(output_buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        return false;
    }

    sycl::queue &              q     = dpct::dev_mgr::instance().get_device(0).default_queue();
    ggml_sycl::unified_cache * cache = ggml_sycl::get_unified_cache(q);
    if (!cache) {
        printf("SKIP: unified cache unavailable\n");
        ggml_backend_buffer_free(weight_buf);
        ggml_backend_buffer_free(input_buf);
        ggml_backend_buffer_free(output_buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        return true;
    }

    ggml_sycl_cache_id key        = ggml_backend_sycl_get_weight_cache_key(weight, 0);
    const bool         soa_cached = key.valid && cache->is_cached(key, GGML_LAYOUT_SOA);
    const bool         coa_cached = key.valid && cache->is_cached(key, GGML_LAYOUT_COALESCED);

    ggml_backend_buffer_free(weight_buf);
    ggml_backend_buffer_free(input_buf);
    ggml_backend_buffer_free(output_buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    if (!soa_cached) {
        printf("FAIL: expected SoA layout cached after finalize\n");
        return false;
    }
    if (coa_cached) {
        printf("FAIL: coalesced layout should be purged after finalize\n");
        return false;
    }

    printf("PASS: layout choice enforced (SoA only)\n");
    return true;
}

// Regression guard for llama.cpp-zozu.
//
// The FUSED gate+up expert tensor "blk.N.ffn_gate_up_exps.weight" contains
// neither "ffn_gate_exps" nor "ffn_up_exps", so both name classifiers returned
// UNKNOWN.  build_index() drops UNKNOWN roles from the expert placement index, so
// lookup_expert_placement() missed, the route resolver set plan_missing=1, and
// MUL_MAT_ID aborted with "[MOE-ROUTE] unresolved planner expert".  This test
// pins the exact failing call: lookup BY NAME, which is what the resolver does.
static bool run_fused_gate_up_role_test() {
    // Wall 1: infer_tensor_usage() in common.hpp.  Returning anything but
    // MOE_EXPERT_WEIGHT makes the planner take the "dense weight,
    // expert_id = -1" branch and build no per-expert entries at all.
    if (infer_tensor_usage("blk.0.ffn_gate_up_exps.weight") != tensor_usage::MOE_EXPERT_WEIGHT) {
        printf("FAIL: fused ffn_gate_up_exps must infer as MOE_EXPERT_WEIGHT\n");
        return false;
    }
    // The matching .bias is a small per-expert vector, not a weight -- it must
    // stay MOE_INTERMEDIATE exactly like the split roles' biases.
    if (infer_tensor_usage("blk.0.ffn_gate_up_exps.bias") != tensor_usage::MOE_INTERMEDIATE) {
        printf("FAIL: fused ffn_gate_up_exps.bias must infer as MOE_INTERMEDIATE\n");
        return false;
    }
    // The split trio must still classify as before.
    if (infer_tensor_usage("blk.0.ffn_gate_exps.weight") != tensor_usage::MOE_EXPERT_WEIGHT ||
        infer_tensor_usage("blk.0.ffn_down_exps.weight") != tensor_usage::MOE_EXPERT_WEIGHT) {
        printf("FAIL: split expert usage classification regressed\n");
        return false;
    }

    // Wall 2: expert_tensor_role_from_tensor_name() in unified-cache.hpp.
    if (ggml_sycl::expert_tensor_role_from_tensor_name("blk.3.ffn_gate_up_exps.weight") !=
        ggml_sycl::expert_tensor_role::GATE_UP) {
        printf("FAIL: fused ffn_gate_up_exps must classify as GATE_UP\n");
        return false;
    }
    // The split trio must be unchanged -- a fused-first match order must not
    // swallow them.
    if (ggml_sycl::expert_tensor_role_from_tensor_name("blk.3.ffn_gate_exps.weight") !=
            ggml_sycl::expert_tensor_role::GATE ||
        ggml_sycl::expert_tensor_role_from_tensor_name("blk.3.ffn_up_exps.weight") !=
            ggml_sycl::expert_tensor_role::UP ||
        ggml_sycl::expert_tensor_role_from_tensor_name("blk.3.ffn_down_exps.weight") !=
            ggml_sycl::expert_tensor_role::DOWN) {
        printf("FAIL: split gate/up/down roles regressed\n");
        return false;
    }

    // A fused layer is gate_up + down (2 roles), not gate + up + down (3).
    ggml_sycl::placement_plan fused;
    const int                 n_experts = 4;
    for (int e = 0; e < n_experts; ++e) {
        fused.entries.push_back({ "blk.0.ffn_gate_up_exps.weight", 2048, 2048, 0, ggml_sycl::placement_priority::MOE_UP,
                                  0, e, ggml_sycl::expert_tensor_role::GATE_UP, true, 0 });
        fused.entries.push_back({ "blk.0.ffn_down_exps.weight", 1024, 1024, 0, ggml_sycl::placement_priority::MOE_DOWN,
                                  0, e, ggml_sycl::expert_tensor_role::DOWN, true, 0 });
    }
    fused.build_index();

    for (int e = 0; e < n_experts; ++e) {
        // This is the exact call ggml_sycl_resolve_moe_expert_route() makes.
        const auto by_name = fused.lookup_expert_placement("blk.0.ffn_gate_up_exps.weight", e);
        if (!by_name.found() || !by_name.on_device || by_name.target_device != 0) {
            printf("FAIL: fused gate_up expert %d not resolvable by name (found=%d)\n", e, by_name.found() ? 1 : 0);
            return false;
        }
        if (by_name.role != ggml_sycl::expert_tensor_role::GATE_UP) {
            printf("FAIL: fused gate_up expert %d resolved with role %d\n", e, static_cast<int>(by_name.role));
            return false;
        }
    }

    const auto summary = fused.summarize_expert_placements(1, n_experts);
    if (summary.unclassified != 0) {
        printf("FAIL: fused entries counted as unclassified (%zu)\n", summary.unclassified);
        return false;
    }
    // 2 roles per layer, not 3 -- a hardcoded 3 reports a spurious `missing`.
    if (summary.expected != static_cast<size_t>(n_experts) * 2u || summary.missing != 0) {
        printf("FAIL: fused expected/missing wrong (expected=%zu missing=%zu)\n", summary.expected, summary.missing);
        return false;
    }

    printf("PASS: fused ffn_gate_up_exps classifies as GATE_UP and resolves by name\n");
    return true;
}

// llama.cpp-os8k (P4 launch-overhead, phase 1): regression guard for the
// tied-embedding output-head layout fix.
//
// Root cause: infer_tensor_usage() classifies purely by tensor NAME.  A
// non-tied model has two distinct tensors ("token_embd.weight" and
// "output.weight"), so EMBEDDING (row-gather-optimized) and OUTPUT_WEIGHT
// (matmul-optimized) never collide.  A TIED-embedding model (gemma4 among
// others) reuses the SAME tensor -- named "token_embd.weight" -- for BOTH
// the GET_ROWS lookup AND the final MUL_MAT projection, so at the MUL_MAT
// dispatch call site ggml_sycl_get_tensor_usage() still sees the literal
// name "token_embd.weight" and resolves EMBEDDING, never reaching the
// OUTPUT_WEIGHT branch at all -- regardless of which op is actually
// consuming it on this call. Measured on a B70 (gemma4-E4B-it Q8_0, tg64):
// this cost the tied output head its coalesced-layout MUL_MAT kernel,
// landing it on AOS at 3.49x its own bandwidth floor while every other
// Q8_0 dense weight in the model (classified FFN_WEIGHT/ATTENTION_WEIGHT,
// never touching this EMBEDDING branch) ran COALESCED at-or-under floor.
//
// The fix routes EMBEDDING through the same is_coalesced_supported() gate
// OUTPUT_WEIGHT already used, scoped to Q8_0 only (getrows.cpp has a
// production GGML_LAYOUT_COALESCED gather kernel for Q8_0 --
// get_rows_q8_0_coalesced_sycl -- so this is not asking GET_ROWS to do
// something it cannot; Q4_0/Q6_K keep their prior AOS embedding behavior
// pending the same kind of measurement this one got).
static bool run_tied_embedding_output_layout_test() {
    // Documents WHY the collision happens: a literal "token_embd.weight"
    // name is EMBEDDING regardless of which op dispatches it -- this is the
    // fact that makes the MUL_MAT-context call site indistinguishable from
    // the GET_ROWS-context one by name alone.
    if (infer_tensor_usage("token_embd.weight") != tensor_usage::EMBEDDING) {
        printf("FAIL: token_embd.weight must infer as EMBEDDING (this is the root cause, not the fix)\n");
        return false;
    }

    // The fix: a Q8_0 EMBEDDING-classified tensor (which is what a tied
    // output head resolves to) is no longer locked out of the
    // matmul-optimal layout its MUL_MAT consumer needs.
    if (layout_policy::get_optimal(GGML_TYPE_Q8_0, tensor_usage::EMBEDDING) != GGML_LAYOUT_COALESCED) {
        printf("FAIL: Q8_0 EMBEDDING should resolve to COALESCED after the tied-output-head fix\n");
        return false;
    }

    // A non-tied model's separate "output.weight" is a dense projection: SOA by
    // default (llama.cpp-2zsc; GGML_SYCL_Q8_DENSE_LAYOUT=coalesced opts out).
    if (layout_policy::get_optimal(GGML_TYPE_Q8_0, tensor_usage::OUTPUT_WEIGHT) != GGML_LAYOUT_SOA) {
        printf("FAIL: Q8_0 OUTPUT_WEIGHT must resolve SOA at the default setting\n");
        return false;
    }

    // Scope guard: the fix is Q8_0-only. Q4_0's EMBEDDING path (which also
    // has a getrows.cpp COALESCED kernel, get_rows_sycl reorder path) was
    // deliberately left untouched pending its own measurement, and must
    // still return AOS -- this pins the scope so a future edit cannot widen
    // it silently.
    if (layout_policy::get_optimal(GGML_TYPE_Q4_0, tensor_usage::EMBEDDING) != GGML_LAYOUT_AOS) {
        printf("FAIL: Q4_0 EMBEDDING must remain AOS (fix is scoped to Q8_0 only)\n");
        return false;
    }

    // Non-quantized embeddings (F32/F16 token_embd, common on small models)
    // must be unaffected -- the fix only touches the ggml_is_quantized(qtype)
    // arm of the EMBEDDING branch.
    if (layout_policy::get_optimal(GGML_TYPE_F32, tensor_usage::EMBEDDING) != GGML_LAYOUT_AOS) {
        printf("FAIL: non-quantized EMBEDDING must remain AOS\n");
        return false;
    }

    // Regression guard for the scope leak this fix's first GPU verification
    // round caught: infer_tensor_usage()'s EMBEDDING match is a bare
    // strstr(name, "token_embd"), so it also matches
    // "per_layer_token_embd.weight" (gemma3n/gemma4's per-layer-embedding
    // table) -- a different, much larger tensor (K=10752 vs 2560 for
    // gemma4-E4B's true vocab table) with no tied-output role. Letting THAT
    // tensor reach non-AOS aborted model load: its CPU reorder-staging
    // request (~2.79 GB) exceeded what ggml_sycl_staging_pool() had ever been
    // asked for, since it had always been AOS (and thus never reorder-staged)
    // before this fix widened EMBEDDING's Q8_0 layout choice. Pin both sides:
    // the canonical name stays eligible for non-AOS, everything else sharing
    // the "token_embd" substring is forced back to AOS regardless of what
    // layout_policy::get_optimal() alone would pick.
    {
        // The scoping predicate both the runtime adjust site and the planner
        // consult, asserted directly so the two cannot drift apart silently.
        if (!ggml_sycl_is_canonical_tied_embedding_name("token_embd.weight") ||
            ggml_sycl_is_canonical_tied_embedding_name("per_layer_token_embd.weight") ||
            ggml_sycl_is_canonical_tied_embedding_name("blk.0.token_embd.weight") ||
            ggml_sycl_is_canonical_tied_embedding_name(nullptr)) {
            printf("FAIL: ggml_sycl_is_canonical_tied_embedding_name must accept exactly \"token_embd.weight\"\n");
            return false;
        }

        ggml_tensor vocab_embd{};
        vocab_embd.type  = GGML_TYPE_Q8_0;
        vocab_embd.ne[0] = 2560;
        vocab_embd.ne[1] = 262144;
        vocab_embd.ne[2] = 1;
        vocab_embd.ne[3] = 1;
        ggml_set_name(&vocab_embd, "token_embd.weight");
        const layout_mode vocab_layout =
            ggml_sycl_adjust_layout_for_tensor(&vocab_embd, GGML_LAYOUT_COALESCED, /*device=*/-1);
        // The point of this assertion is only that the canonical head is no
        // longer forced to AOS. Which non-AOS layout it lands on (SOA today,
        // via the tile-alignment net: blocks_per_row 80 % 32 != 0) is that
        // guard's own tradeoff and deliberately not pinned here.
        if (vocab_layout == GGML_LAYOUT_AOS) {
            printf("FAIL: canonical token_embd.weight must not be forced to AOS at the adjust site\n");
            return false;
        }

        ggml_tensor per_layer_embd{};
        per_layer_embd.type  = GGML_TYPE_Q8_0;
        per_layer_embd.ne[0] = 10752;
        per_layer_embd.ne[1] = 262144;
        per_layer_embd.ne[2] = 1;
        per_layer_embd.ne[3] = 1;
        ggml_set_name(&per_layer_embd, "per_layer_token_embd.weight");
        const layout_mode per_layer_layout =
            ggml_sycl_adjust_layout_for_tensor(&per_layer_embd, GGML_LAYOUT_COALESCED, /*device=*/-1);
        if (per_layer_layout != GGML_LAYOUT_AOS) {
            printf("FAIL: per_layer_token_embd.weight must be forced to AOS (scope-leak guard), got %d\n",
                   (int) per_layer_layout);
            return false;
        }
    }

    printf("PASS: tied-embedding Q8_0 output head is not forced to AOS, scope and non-quantized paths unchanged\n");
    return true;
}

// llama.cpp-pktr, llama.cpp-2zsc: dense ATTENTION_WEIGHT/FFN_WEIGHT/OUTPUT_WEIGHT
// Q8_0 projections resolve SOA at the default setting whether the row is
// tile-misaligned (gemma4-E4B's K=2560, 80 blocks/row) or tile-aligned
// (Mistral's K=4096/14336). An EMBEDDING keeps the tile rule.
// device=-1 is safe here: the Q8_0 dense-usage branch this test exercises
// never reads ggml_sycl_info().devices[device] (only the MXFP4/XMX branches
// above it do, and this test never resolves to those), the same property
// run_tied_embedding_output_layout_test() above already relies on.
static bool run_dense_attention_ffn_layout_test() {
    auto make_dense_weight = [](const char * name, int64_t ne00, int64_t ne01) {
        ggml_tensor t{};
        t.type  = GGML_TYPE_Q8_0;
        t.ne[0] = ne00;
        t.ne[1] = ne01;
        t.ne[2] = 1;
        t.ne[3] = 1;
        ggml_set_name(&t, name);
        return t;
    };

    // gemma4-E4B q/k/v/o and gate/up (K=2560, 80 blocks/row): NOT a multiple
    // of MMVQ_COALESCED_TILE_BLOCKS (32) -- must resolve SOA.
    {
        ggml_tensor attn_q = make_dense_weight("blk.0.attn_q.weight", 2560, 2048);
        if (infer_tensor_usage(attn_q.name) != tensor_usage::ATTENTION_WEIGHT) {
            printf("FAIL: blk.0.attn_q.weight must infer as ATTENTION_WEIGHT\n");
            return false;
        }
        const layout_mode attn_q_layout =
            ggml_sycl_adjust_layout_for_tensor(&attn_q, GGML_LAYOUT_COALESCED, /*device=*/-1);
        if (attn_q_layout != GGML_LAYOUT_SOA) {
            printf(
                "FAIL: Q8_0 ATTENTION_WEIGHT with ne00=2560 (80 blocks/row, tile-misaligned) must resolve SOA, "
                "got %d\n",
                (int) attn_q_layout);
            return false;
        }

        ggml_tensor ffn_gate = make_dense_weight("blk.0.ffn_gate.weight", 2560, 10240);
        if (infer_tensor_usage(ffn_gate.name) != tensor_usage::FFN_WEIGHT) {
            printf("FAIL: blk.0.ffn_gate.weight must infer as FFN_WEIGHT\n");
            return false;
        }
        const layout_mode ffn_gate_layout =
            ggml_sycl_adjust_layout_for_tensor(&ffn_gate, GGML_LAYOUT_COALESCED, /*device=*/-1);
        if (ffn_gate_layout != GGML_LAYOUT_SOA) {
            printf(
                "FAIL: Q8_0 FFN_WEIGHT with ne00=2560 (80 blocks/row, tile-misaligned) must resolve SOA, "
                "got %d\n",
                (int) ffn_gate_layout);
            return false;
        }
    }

    // Mistral 7B attn/ffn (K=4096, 128 blocks/row) and ffn (K=14336, 448
    // blocks/row): both exact multiples of 32 -- SOA by default too.
    {
        ggml_tensor       attn_q = make_dense_weight("blk.0.attn_q.weight", 4096, 4096);
        const layout_mode attn_q_layout =
            ggml_sycl_adjust_layout_for_tensor(&attn_q, GGML_LAYOUT_COALESCED, /*device=*/-1);
        if (attn_q_layout != GGML_LAYOUT_SOA) {
            printf(
                "FAIL: Q8_0 ATTENTION_WEIGHT with ne00=4096 (128 blocks/row, tile-aligned) must resolve SOA, "
                "got %d\n",
                (int) attn_q_layout);
            return false;
        }

        ggml_tensor       ffn_down = make_dense_weight("blk.0.ffn_down.weight", 14336, 4096);
        const layout_mode ffn_down_layout =
            ggml_sycl_adjust_layout_for_tensor(&ffn_down, GGML_LAYOUT_COALESCED, /*device=*/-1);
        if (ffn_down_layout != GGML_LAYOUT_SOA) {
            printf(
                "FAIL: Q8_0 FFN_WEIGHT with ne00=14336 (448 blocks/row, tile-aligned) must resolve SOA, "
                "got %d\n",
                (int) ffn_down_layout);
            return false;
        }
    }

    // Aligned non-Q8_0 dense weight is untouched by the pktr net (round 11,
    // replacing an unsound negative control -- see below). A Q4_0
    // ATTENTION_WEIGHT at K=2048 (64 blocks/row, a multiple of
    // MMVQ_COALESCED_TILE_BLOCKS) must stay COALESCED: the pktr block in
    // ggml_sycl_adjust_layout_for_tensor's dense-usage branch is gated on
    // `tensor->type == GGML_TYPE_Q8_0` and a Q4_0 tensor never enters it, so
    // this case passes GGML_LAYOUT_COALESCED as the target and exercises
    // ggml_sycl_adjust_layout_for_tensor validating/demoting a caller-
    // supplied target with the type guard simply out of the way (the
    // function never calls get_optimal()).
    {
        ggml_tensor q4_0_attn_q{};
        q4_0_attn_q.type  = GGML_TYPE_Q4_0;
        q4_0_attn_q.ne[0] = 2048;
        q4_0_attn_q.ne[1] = 2048;
        q4_0_attn_q.ne[2] = 1;
        q4_0_attn_q.ne[3] = 1;
        ggml_set_name(&q4_0_attn_q, "blk.0.attn_q.weight");
        const layout_mode q4_0_attn_q_layout =
            ggml_sycl_adjust_layout_for_tensor(&q4_0_attn_q, GGML_LAYOUT_COALESCED, /*device=*/-1);
        if (q4_0_attn_q_layout != GGML_LAYOUT_COALESCED) {
            printf(
                "FAIL: Q4_0 ATTENTION_WEIGHT with ne00=2048 (64 blocks/row, tile-aligned) must stay COALESCED, "
                "got %d\n",
                (int) q4_0_attn_q_layout);
            return false;
        }
    }

    // No Q4_0 negative control exists for the pktr type guard itself, and it
    // cannot: ggml_sycl_layout_supports_coalesced()'s non-Q8_0 branch
    // (common.hpp) already requires `blocks_per_row % MMVQ_COALESCED_TILE_BLOCKS
    // == 0` for every type it supports, Q4_0 included -- the identical
    // arithmetic the pktr predicate applies to Q8_0. So any Q4_0 K the pktr
    // net would have demoted is already demoted upstream by that
    // pre-existing, unrelated check (at ggml-sycl.cpp's
    // `resolved == GGML_LAYOUT_COALESCED && !ggml_sycl_layout_supports_coalesced(tensor)`
    // gate, which runs before the pktr block and is not gated on Q8_0), and
    // any K it would have kept is kept by both. Deleting the pktr type guard
    // is therefore unobservable through the layout outcome for Q4_0 -- the
    // guard is still correct to keep (it documents intent and scopes the
    // Q8_0-specific trace/decline path), just not testable this way. The
    // round-5 version of this test used K=2560 (80 blocks/row, NOT a
    // multiple of 32) as a "negative control", asserting COALESCED; that
    // shape is demoted to SOA by the pre-existing check above regardless of
    // the pktr guard, so the assertion was never true and the test was
    // simply wrong -- caught only now because the ctest binary was rebuilt
    // and actually run (round 10 build), not because anything changed.

    // The setting covers OUTPUT_WEIGHT and leaves EMBEDDING on the tile rule.
    {
        ggml_tensor       vocab_embd = make_dense_weight("token_embd.weight", 2560, 262144);
        const layout_mode vocab_layout =
            ggml_sycl_adjust_layout_for_tensor(&vocab_embd, GGML_LAYOUT_COALESCED, /*device=*/-1);
        if (vocab_layout != GGML_LAYOUT_SOA) {
            printf("FAIL: canonical tied token_embd.weight (K=2560) must still resolve SOA, got %d\n",
                   (int) vocab_layout);
            return false;
        }

        ggml_tensor       output_w = make_dense_weight("output.weight", 4096, 32000);
        const layout_mode output_layout =
            ggml_sycl_adjust_layout_for_tensor(&output_w, GGML_LAYOUT_COALESCED, /*device=*/-1);
        if (output_layout != GGML_LAYOUT_SOA) {
            printf("FAIL: OUTPUT_WEIGHT with ne00=4096 (tile-aligned) must resolve SOA, got %d\n", (int) output_layout);
            return false;
        }

        ggml_tensor       aligned_embd = make_dense_weight("token_embd.weight", 4096, 32000);
        const layout_mode aligned_embd_layout =
            ggml_sycl_adjust_layout_for_tensor(&aligned_embd, GGML_LAYOUT_COALESCED, /*device=*/-1);
        if (aligned_embd_layout != GGML_LAYOUT_COALESCED) {
            printf("FAIL: tied token_embd.weight with ne00=4096 (tile-aligned) must stay COALESCED, got %d\n",
                   (int) aligned_embd_layout);
            return false;
        }
    }

    printf(
        "PASS: dense Q8_0 ATTENTION/FFN/OUTPUT weights resolve SOA at every width, EMBEDDING keeps the tile "
        "rule\n");
    return true;
}

// llama.cpp-1bx9: the draft-state projection of an MTP head takes one activation row per hyper-connection stream, so
// one token feeds its MUL_MAT several rows, and each per-token activation figure of the plan counts all of them.
static ggml_sycl::placement_tensor_info make_eh_proj(ggml_type type, uint32_t rows_per_token) {
    ggml_sycl::placement_tensor_info tensor{ "blk.60.nextn.eh_proj.weight", 0 };
    tensor.type           = type;
    tensor.ne[0]          = 4096;
    tensor.ne[1]          = 2048;
    tensor.ne[2]          = 1;
    tensor.ne[3]          = 1;
    tensor.size           = ggml_row_size(type, tensor.ne[0]) * static_cast<size_t>(tensor.ne[1]);
    tensor.rows_per_token = rows_per_token;
    return tensor;
}

static bool run_rows_per_token_plan_test() {
    static constexpr ggml_type types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_BF16 };

    bool ok = true;
    for (const ggml_type type : types) {
        const auto one  = ggml_sycl::unified_cache_adapt_zone_inventory({ make_eh_proj(type, 1) });
        const auto four = ggml_sycl::unified_cache_adapt_zone_inventory({ make_eh_proj(type, 4) });
        if (one.size() != 1 || four.size() != 1) {
            printf("FAIL: the %s projection must reach the plan\n", ggml_type_name(type));
            return false;
        }

        const struct {
            const char * figure;
            size_t       one_row;
            size_t       four_rows;
        } figures[] = {
            { "Q8_1 src1",         one[0].mmq_src1_bytes_per_token,                       four[0].mmq_src1_bytes_per_token         },
            { "f16 src1",          one[0].dequant_f16_src1_bytes_per_token,               four[0].dequant_f16_src1_bytes_per_token },
            { "f16 src1 fallback", one[0].dequant_f16_if_unsupplied_src1_bytes_per_token,
             four[0].dequant_f16_if_unsupplied_src1_bytes_per_token                                                                },
            { "oneDNN pair src1",  one[0].onednn_pp_src1_bytes_per_token,                 four[0].onednn_pp_src1_bytes_per_token   },
            { "bf16 src1",         one[0].bf16_onednn_src1_bytes_per_token,               four[0].bf16_onednn_src1_bytes_per_token },
        };

        size_t drawn = 0;
        for (const auto & f : figures) {
            drawn += f.one_row != 0;
            if (f.four_rows != 4 * f.one_row) {
                printf("FAIL: %s %s is %zu B per token for four rows, expected %zu\n", ggml_type_name(type), f.figure,
                       f.four_rows, 4 * f.one_row);
                ok = false;
            }
        }
        if (drawn == 0) {
            printf("FAIL: the %s projection is marked for no activation buffer\n", ggml_type_name(type));
            ok = false;
        }
    }

    // The reported graph: a 4096-wide Q8_0 projection over four streams beside an 8192-wide dense weight. Its src1 copy
    // at 512 tokens is 4096 x 4 x 512 f16 values, twice what the widest K alone needs.
    ggml_sycl::placement_tensor_info wide{ "blk.0.ffn_down.weight", ggml_row_size(GGML_TYPE_Q8_0, 8192) * 2048 };
    wide.type         = GGML_TYPE_Q8_0;
    wide.ne[0]        = 8192;
    wide.ne[1]        = 2048;
    wide.ne[2]        = 1;
    wide.ne[3]        = 1;
    const auto maxima = ggml_sycl::zone_scoped_maxima(
        ggml_sycl::unified_cache_adapt_zone_inventory({ wide, make_eh_proj(GGML_TYPE_Q8_0, 4) }));
    size_t src0_bytes = 0;
    size_t src1_bytes = 0;
    if (!ggml_sycl::zone_dequant_f16_plan_bytes(
            maxima.dequant_f16_weight_bytes, maxima.dequant_f16_src1_bytes_per_token, 512, &src0_bytes, &src1_bytes) ||
        src1_bytes != size_t{ 4096 } * 4 * 512 * sizeof(ggml_fp16_t)) {
        printf("FAIL: the f16 src1 plan at 512 tokens is %zu B, the projection's op needs %zu\n", src1_bytes,
               size_t{ 4096 } * 4 * 512 * sizeof(ggml_fp16_t));
        ok = false;
    }
    if (ok) {
        printf("PASS: the per-token activation figures count a weight's rows per token\n");
    }
    return ok;
}

// llama.cpp-2ca6: a dense weight whose name gives no usage (attn_gate, a shared-expert FFN) still has a layout that the
// loader gives it, and the plan must ask for that layout before it reserves an f16 weight copy for the weight.
struct unnamed_dense_case {
    const char * name;
    int64_t      k;
    int64_t      n;
};

static constexpr unnamed_dense_case unnamed_dense_cases[] = {
    { "blk.0.attn_gate.weight",      6656, 4096 },
    { "blk.0.ffn_gate_shexp.weight", 2560, 4096 },
};

// The f16 weight bytes the plan reserves for one dense Q8_0 weight, expected to be `want`.
static bool expect_planned_f16_weight(const unnamed_dense_case & c, size_t want) {
    if (infer_tensor_usage(c.name) != tensor_usage::UNKNOWN) {
        printf("FAIL: %s is expected to have no usage by name\n", c.name);
        return false;
    }
    ggml_sycl::placement_tensor_info tensor{ c.name, static_cast<size_t>(c.k / 32 * 34 * c.n) };
    tensor.type      = GGML_TYPE_Q8_0;
    tensor.ne[0]     = c.k;
    tensor.ne[1]     = c.n;
    tensor.ne[2]     = 1;
    tensor.ne[3]     = 1;
    const auto zones = ggml_sycl::unified_cache_adapt_zone_inventory({ tensor });
    if (zones.size() != 1 || zones[0].dequant_f16_src1_bytes_per_token == 0) {
        printf("FAIL: %s must be planned as a dense Q8_0 MUL_MAT operand\n", c.name);
        return false;
    }
    if (zones[0].dequant_f16_weight_bytes != want) {
        printf("FAIL: %s plans %zu f16 weight bytes, expected %zu\n", c.name, zones[0].dequant_f16_weight_bytes, want);
        return false;
    }
    return true;
}

// At the default settings the loader gives these weights SOA, the stored int8 plane the WoQ int8 arm reads, so no f16
// copy is reserved for them.
static bool run_unnamed_dense_f16_plan_test() {
    bool ok = true;
    for (const unnamed_dense_case & c : unnamed_dense_cases) {
        ok = expect_planned_f16_weight(c, 0) && ok;
    }
    if (ok) {
        printf("PASS: a dense Q8_0 weight with no usage by name plans no f16 copy when the loader gives it SOA\n");
    }
    return ok;
}

// Under GGML_SYCL_Q8_DENSE_AOS=1 the loader's role for these weights (attention or FFN) loads them AOS, which the name
// does not show: the plan must keep the f16 copy. Its own ctest, as the setting is read once per process.
static bool run_unnamed_dense_f16_plan_under_aos_test() {
    bool ok = true;
    for (const unnamed_dense_case & c : unnamed_dense_cases) {
        ok = expect_planned_f16_weight(c, static_cast<size_t>(c.k * c.n) * 2) && ok;
    }
    if (ok) {
        printf("PASS: a dense Q8_0 weight with no usage by name keeps its f16 copy where its role may load it AOS\n");
    }
    return ok;
}

// llama.cpp-o3h1: unit coverage for compute_vram_budget_authority(), THE
// single source of truth six previously-independent sites (placement
// planning, arena_reserve()'s physical budget, arena_reserve()'s own since-
// removed headroom composition, the multi-GPU dev_budget line, and two
// diagnostic sites that disagreed on the default pct -- 100 vs 90) now all
// either call directly or read published off a unified_cache instance.
static bool run_vram_budget_authority_test() {
    constexpr size_t mib = 1024ull * 1024ull;

    // Basic case, no env override: default_pct=100 is honored, base_mem
    // passes through unchanged (host_unified=false), external_headroom
    // equals unified_cache_max_external_headroom(base_mem) exactly (the
    // authority must not invent a separate headroom formula), and
    // budget_bytes = min(base_mem*pct, free floored to the 64 MiB grid) - external_headroom.
    {
        env_var_scope_guard guard("GGML_SYCL_VRAM_BUDGET_PCT");
        unsetenv("GGML_SYCL_VRAM_BUDGET_PCT");

        constexpr size_t total    = 16304ull * mib;
        constexpr size_t free_now = 16250ull * mib;
        const auto       authority =
            ggml_sycl::compute_vram_budget_authority(/*host_unified=*/false, total, free_now,
                                                     /*free_vram_at_init_in=*/free_now, /*default_pct=*/100);
        if (authority.budget_pct != 100) {
            printf("FAIL: authority should honor default_pct=100 when no env override is set, got %d\n",
                   authority.budget_pct);
            return false;
        }
        if (authority.base_mem != total) {
            printf("FAIL: authority base_mem mismatch (host_unified=false should pass total through), got %zu\n",
                   authority.base_mem);
            return false;
        }
        const size_t expected_headroom = ggml_sycl::unified_cache_max_external_headroom(authority.base_mem);
        if (authority.external_headroom != expected_headroom) {
            printf(
                "FAIL: authority external_headroom must equal unified_cache_max_external_headroom(base_mem) "
                "exactly (no separate formula), got %zu expected %zu\n",
                authority.external_headroom, expected_headroom);
            return false;
        }
        // 16250 MiB is not on the 64 MiB grid: the cap is the figure rounded down, 16192 MiB.
        const size_t free_floored    = free_now / (64ull * mib) * (64ull * mib);
        const size_t expected_budget = free_floored > expected_headroom ? free_floored - expected_headroom : 0;
        if (authority.free_floored != free_floored) {
            printf("FAIL: authority free_floored mismatch, got %zu expected %zu\n", authority.free_floored,
                   free_floored);
            return false;
        }
        if (authority.budget_bytes != expected_budget) {
            printf("FAIL: authority budget_bytes mismatch, got %zu expected %zu\n", authority.budget_bytes,
                   expected_budget);
            return false;
        }
    }

    // default_pct is honored when no env var is set -- this is the
    // g_unified_cache_budget_pct programmatic-override wiring (the public
    // set_unified_cache_budget_pct() API); losing this would silently break
    // that API since nothing else in create_cache_for_device() reads the
    // global directly any more.
    {
        env_var_scope_guard guard("GGML_SYCL_VRAM_BUDGET_PCT");
        unsetenv("GGML_SYCL_VRAM_BUDGET_PCT");
        const auto authority = ggml_sycl::compute_vram_budget_authority(false, 16304ull * mib, 16250ull * mib,
                                                                        16250ull * mib, /*default_pct=*/42);
        if (authority.budget_pct != 42) {
            printf("FAIL: authority should honor a non-100 default_pct when env is unset, got %d expected 42\n",
                   authority.budget_pct);
            return false;
        }
    }

    // GGML_SYCL_VRAM_BUDGET_PCT always wins over default_pct when set --
    // matches every site's pre-authority behavior.
    {
        env_var_scope_guard guard("GGML_SYCL_VRAM_BUDGET_PCT");
        setenv("GGML_SYCL_VRAM_BUDGET_PCT", "37", 1);
        const auto authority = ggml_sycl::compute_vram_budget_authority(false, 16304ull * mib, 16250ull * mib,
                                                                        16250ull * mib, /*default_pct=*/100);
        if (authority.budget_pct != 37) {
            printf("FAIL: env override should win over default_pct, got %d expected 37\n", authority.budget_pct);
            return false;
        }
    }

    // Out-of-range env values clamp to [1,100] rather than propagating.
    {
        env_var_scope_guard guard("GGML_SYCL_VRAM_BUDGET_PCT");
        setenv("GGML_SYCL_VRAM_BUDGET_PCT", "500", 1);
        const auto over =
            ggml_sycl::compute_vram_budget_authority(false, 16304ull * mib, 16250ull * mib, 16250ull * mib, 100);
        if (over.budget_pct != 100) {
            printf("FAIL: pct=500 should clamp to 100, got %d\n", over.budget_pct);
            return false;
        }
        setenv("GGML_SYCL_VRAM_BUDGET_PCT", "-5", 1);
        const auto under =
            ggml_sycl::compute_vram_budget_authority(false, 16304ull * mib, 16250ull * mib, 16250ull * mib, 100);
        if (under.budget_pct != 1) {
            printf("FAIL: pct=-5 should clamp to 1, got %d\n", under.budget_pct);
            return false;
        }
    }

    // free_vram_at_init caps the budget BEFORE headroom is subtracted (the
    // "Capping budget from ... (pre-probe free VRAM)" step every site used to
    // duplicate) -- a small free_vram_at_init must win over a large base_mem.
    {
        env_var_scope_guard guard("GGML_SYCL_VRAM_BUDGET_PCT");
        unsetenv("GGML_SYCL_VRAM_BUDGET_PCT");
        constexpr size_t total      = 16304ull * mib;
        constexpr size_t tight_free = 2000ull * mib;
        const auto   authority = ggml_sycl::compute_vram_budget_authority(false, total, tight_free, tight_free, 100);
        const size_t headroom  = ggml_sycl::unified_cache_max_external_headroom(total);
        // 2000 MiB is not on the 64 MiB grid: the cap is 1984 MiB.
        const size_t capped    = tight_free / (64ull * mib) * (64ull * mib);
        const size_t expected  = capped > headroom ? capped - headroom : 0;
        if (authority.budget_bytes != expected) {
            printf(
                "FAIL: free_vram_at_init should cap the budget before headroom is subtracted, got %zu expected "
                "%zu\n",
                authority.budget_bytes, expected);
            return false;
        }
    }

    // total_mem_in=0 falls back to free_mem_in for base_mem, so a caller that
    // could not determine total VRAM still gets a sane (not zero) budget.
    {
        env_var_scope_guard guard("GGML_SYCL_VRAM_BUDGET_PCT");
        unsetenv("GGML_SYCL_VRAM_BUDGET_PCT");
        const auto authority = ggml_sycl::compute_vram_budget_authority(false, /*total_mem_in=*/0,
                                                                        /*free_mem_in=*/8000ull * mib, 0, 100);
        if (authority.base_mem != 8000ull * mib) {
            printf("FAIL: base_mem should fall back to free_mem_in when total_mem_in is 0, got %zu\n",
                   authority.base_mem);
            return false;
        }
    }

    printf("PASS: VRAM budget authority arithmetic\n");
    return true;
}

// The authority floors the driver's free figure to a 64 MiB grid before it caps the budget. The figure moves by tens of
// kilobytes between runs on an idle card; on the B70 it sat on the arena's 2 MiB rounding step, so the arena came out
// 2 MiB apart run to run, about three experts moved between host and device, a different kernel computed them, and the
// generated text parted. These cases hold the floor's arithmetic.
static bool run_vram_budget_free_floor_test() {
    constexpr size_t mib  = 1024ull * 1024ull;
    constexpr size_t kib  = 1024ull;
    // The authority's grid (k_vram_budget_free_grid, unified-cache.cpp).
    constexpr size_t grid = 64ull * mib;

    env_var_scope_guard guard("GGML_SYCL_VRAM_BUDGET_PCT");
    unsetenv("GGML_SYCL_VRAM_BUDGET_PCT");

    auto authority_at = [](bool host_unified, size_t total, size_t reading) {
        return ggml_sycl::compute_vram_budget_authority(host_unified, total, reading, reading, 100);
    };
    // The budget without the grid: min(base, reading) less the headroom, and 0 at least. A reading of 0 is no cap.
    auto unfloored_budget = [](size_t base, size_t reading) {
        const size_t headroom = ggml_sycl::unified_cache_max_external_headroom(base);
        const size_t capped   = (reading > 0 && reading < base) ? reading : base;
        return capped > headroom ? capped - headroom : size_t(0);
    };

    // Two readings 64 KiB apart on either side of a 2 MiB step give one budget.
    {
        constexpr size_t total = 16304ull * mib;
        constexpr size_t step  = 16250ull * mib;  // an even MiB count: a 2 MiB step
        const auto       below = authority_at(false, total, step - 32ull * kib);
        const auto       above = authority_at(false, total, step + 32ull * kib);
        if (below.budget_bytes != above.budget_bytes || below.free_floored != above.free_floored) {
            printf("FAIL: free grid: readings 64 KiB apart across a 2 MiB step gave budgets %zu and %zu\n",
                   below.budget_bytes, above.budget_bytes);
            return false;
        }
    }

    // The B70's two readings of the same idle card (total 32656 MiB, free 31947.9 and 31948.0 MiB), which gave
    // arenas of 29898 and 29900 MB before the grid, now give one budget: 31936 MiB less the headroom.
    {
        constexpr size_t total     = 32656ull * mib;
        constexpr size_t reading_a = 33499801190ull;  // 31947.9 MiB
        constexpr size_t reading_b = 33499906048ull;  // 31948.0 MiB
        constexpr size_t on_grid   = 31936ull * mib;
        const auto       a         = authority_at(false, total, reading_a);
        const auto       b         = authority_at(false, total, reading_b);
        const size_t     headroom  = ggml_sycl::unified_cache_max_external_headroom(total);
        if (a.free_floored != on_grid || b.free_floored != on_grid) {
            printf("FAIL: free grid: B70 readings floored to %zu and %zu, expected %zu\n", a.free_floored,
                   b.free_floored, on_grid);
            return false;
        }
        if (a.budget_bytes != b.budget_bytes || a.budget_bytes != on_grid - headroom) {
            printf("FAIL: free grid: B70 budgets %zu and %zu, expected both %zu\n", a.budget_bytes, b.budget_bytes,
                   on_grid - headroom);
            return false;
        }
    }

    // The grid never raises a budget, and takes off less than one step.
    {
        constexpr size_t total      = 32656ull * mib;
        const size_t     readings[] = { 1ull * mib,           63ull * mib + 999ull, 64ull * mib,    64ull * mib + 1,
                                        2000ull * mib + 7ull, 16250ull * mib,       31947ull * mib, 31999ull * mib,
                                        32655ull * mib,       32656ull * mib,       40000ull * mib };
        for (const size_t reading : readings) {
            const size_t got  = authority_at(false, total, reading).budget_bytes;
            const size_t want = unfloored_budget(total, reading);
            if (got > want || got + grid <= want) {
                printf("FAIL: free grid: free=%zu gave budget %zu, outside (%zu - one step, %zu]\n", reading, got, want,
                       want);
                return false;
            }
        }
    }

    // A reading exactly on a grid step is used unchanged.
    {
        constexpr size_t total   = 32656ull * mib;
        constexpr size_t reading = 500ull * grid;
        const auto       a       = authority_at(false, total, reading);
        if (a.free_floored != reading || a.budget_bytes != unfloored_budget(total, reading)) {
            printf("FAIL: free grid: a reading on the grid moved: floored %zu budget %zu\n", a.free_floored,
                   a.budget_bytes);
            return false;
        }
    }

    // A reading below one step is used as it is and still caps: flooring it to 0 would read as "no reading" and
    // switch the cap off, giving the whole card's budget.
    {
        constexpr size_t total   = 16304ull * mib;
        constexpr size_t reading = 40ull * mib;
        const auto       a       = authority_at(false, total, reading);
        if (a.free_floored != reading || a.budget_bytes != unfloored_budget(total, reading)) {
            printf("FAIL: free grid: a reading below one step: floored %zu budget %zu, expected %zu and %zu\n",
                   a.free_floored, a.budget_bytes, reading, unfloored_budget(total, reading));
            return false;
        }
        if (a.budget_bytes >= unfloored_budget(total, 0)) {
            printf("FAIL: free grid: a reading below one step switched the cap off (budget %zu)\n", a.budget_bytes);
            return false;
        }
    }

    // A reading of 0 keeps meaning "no reading": no cap, the budget follows the total.
    {
        constexpr size_t total = 16304ull * mib;
        const auto       a     = authority_at(false, total, 0);
        if (a.free_floored != 0 || a.budget_bytes != unfloored_budget(total, 0)) {
            printf("FAIL: free grid: free=0 gave floored %zu budget %zu, expected 0 and %zu\n", a.free_floored,
                   a.budget_bytes, unfloored_budget(total, 0));
            return false;
        }
    }

    // A host-unified device keeps its own base (a fixed modest share of host memory); only the reading that caps it
    // is floored. That base follows this host's available memory, so the reading is placed halfway between the
    // headroom and the base, off the grid: then the floored reading caps the budget and the floor changes it. If the
    // host leaves too little room for that, the case says NOT TESTED rather than passing on equal budgets.
    bool host_unified_tested = false;
    {
        constexpr size_t raw_total = 231700ull * mib;
        const auto       probe     = authority_at(true, raw_total, 0);
        if (probe.base_mem == raw_total) {
            printf("FAIL: free grid: a host-unified device's base passed the raw total through\n");
            return false;
        }
        const size_t probe_headroom = ggml_sycl::unified_cache_max_external_headroom(probe.base_mem);
        const size_t room           = probe.base_mem > probe_headroom ? probe.base_mem - probe_headroom : 0;
        const size_t reading        = probe_headroom + room / 2 + 12345ull;
        const size_t on_grid        = reading / grid * grid;
        const auto   a              = authority_at(true, raw_total, reading);
        const size_t headroom       = ggml_sycl::unified_cache_max_external_headroom(a.base_mem);
        if (reading % grid == 0 || reading >= a.base_mem || on_grid <= headroom) {
            printf(
                "NOT TESTED: free grid: host-unified base %zu with headroom %zu leaves no reading the floor would "
                "change (reading %zu)\n",
                a.base_mem, headroom, reading);
        } else {
            host_unified_tested = true;
            if (a.free_floored != on_grid || a.budget_bytes != unfloored_budget(a.base_mem, on_grid)) {
                printf("FAIL: free grid: host-unified floored %zu budget %zu, expected %zu and %zu\n", a.free_floored,
                       a.budget_bytes, on_grid, unfloored_budget(a.base_mem, on_grid));
                return false;
            }
            if (a.budget_bytes >= unfloored_budget(a.base_mem, reading)) {
                printf("FAIL: free grid: host-unified budget %zu was not lowered by the floor\n", a.budget_bytes);
                return false;
            }
        }
    }

    // The authority reports the reading it floored: the init reading when there is one, else the free figure.
    {
        constexpr size_t total    = 32656ull * mib;
        constexpr size_t live     = 30000ull * mib + 777ull;
        constexpr size_t at_init  = 31000ull * mib + 555ull;
        const auto       hinted   = ggml_sycl::compute_vram_budget_authority(false, total, live, at_init, 100);
        const auto       unhinted = ggml_sycl::compute_vram_budget_authority(false, total, live, 0, 100);
        if (hinted.free_reading != at_init || hinted.free_floored != at_init / grid * grid) {
            printf(
                "FAIL: free grid: with an init reading the authority reported free %zu floored %zu, expected %zu "
                "and %zu\n",
                hinted.free_reading, hinted.free_floored, at_init, at_init / grid * grid);
            return false;
        }
        if (unhinted.free_reading != live || unhinted.free_floored != live / grid * grid) {
            printf(
                "FAIL: free grid: without an init reading the authority reported free %zu floored %zu, expected "
                "%zu and %zu\n",
                unhinted.free_reading, unhinted.free_floored, live, live / grid * grid);
            return false;
        }
    }

    // The summary names an untested case, so the pass line cannot be read as covering it.
    if (host_unified_tested) {
        printf("PASS: VRAM budget authority floors the free reading to a 64 MiB grid\n");
    } else {
        printf("PASS: VRAM budget authority floors the free reading to a 64 MiB grid (host-unified case NOT TESTED)\n");
    }
    return true;
}

// llama.cpp-o3h1 commit 2: ggml_sycl_is_resource_exhaustion_error_code()
// (common.hpp) is the exact predicate that decides whether
// ggml_sycl_compute_forward's catch block attempts the CPU-fallback recovery
// (true) or falls through to the unchanged exit(1) path (false) -- pure
// logic, no device needed, so every code that matters is exercised directly
// rather than trusting the two-line inline check by inspection.
static bool run_resource_exhaustion_error_code_test() {
    // The two codes the recovery path must catch.
    if (!ggml_sycl_is_resource_exhaustion_error_code(39)) {
        printf("FAIL: error code 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY) should trigger CPU fallback\n");
        return false;
    }
    if (!ggml_sycl_is_resource_exhaustion_error_code(40)) {
        printf("FAIL: error code 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES) should trigger CPU fallback\n");
        return false;
    }
    // Neighboring/unrelated codes must NOT trigger it -- this is the
    // narrowness guarantee that keeps a genuine correctness or driver bug
    // from being silently treated as "handled". 0 is the conventional
    // "no error" sentinel and must never match.
    const int must_not_match[] = { 0, 1, 38, 41, -1, 1000 };
    for (int code : must_not_match) {
        if (ggml_sycl_is_resource_exhaustion_error_code(code)) {
            printf("FAIL: error code %d must NOT trigger CPU fallback (narrowness guarantee), but it did\n", code);
            return false;
        }
    }
    printf("PASS: resource-exhaustion error code predicate is narrow and exact\n");
    return true;
}

// llama.cpp-o3h1 commit 4: the test above proved the NUMERIC predicate is
// narrow and exact -- it never proved a real Level Zero backend exception
// actually PRODUCES 39/40 from code().value(). Commit 3's hardware
// exercise found it does not (b50-catch-exercise-756be1d6f.log:1470):
// DPC++ maps Level Zero backend errors through sycl::errc, not the raw UR
// result code, so the numeric predicate was tested against itself, not
// against the oracle. ggml_sycl_is_resource_exhaustion_message() is the
// second, independently-reliable axis (common.hpp) -- a plain
// `const char *` predicate, directly testable host-side with synthetic
// messages, with no live device or sycl::exception construction required.
// ggml_sycl_is_resource_exhaustion_exception() (the sycl::exception ||
// combinator of both axes) is deliberately NOT separately unit-tested
// here: it is a trivial OR of two already-tested predicates, and
// constructing a live sycl::exception host-side to exercise it would add
// test complexity without covering any additional logic.
static bool run_resource_exhaustion_message_test() {
    // The exact literal forms observed on hardware, and the two the team
    // lead's fix cycle asked for explicitly: the UR result name (survives
    // regardless of what code() maps to) and the plugin's numeric
    // "error: NN (" text form, anchored with the trailing "(" that the
    // real L0 plugin message always has immediately after the number (in
    // case some message carries the number+paren without the UR name
    // elsewhere in the string).
    const char * must_match[] = {
        "level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)",
        "level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)",
        "UR_RESULT_ERROR_OUT_OF_RESOURCES",
        "UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY",
        "some prefix text ... error: 40 (something) ... some suffix text",
        "some prefix text ... error: 39 (something) ... some suffix text",
    };
    for (const char * msg : must_match) {
        if (!ggml_sycl_is_resource_exhaustion_message(msg)) {
            printf("FAIL: message should be classified as resource exhaustion: \"%s\"\n", msg);
            return false;
        }
    }
    // Narrowness guarantee, same discipline as the numeric predicate:
    // a neighboring UR result name, an unrelated error, null, and empty
    // must NOT match -- this is what keeps a genuine correctness/driver
    // bug from being silently treated as "handled".
    //
    // The digit-prefix cases below are the hole the team lead's review
    // caught before this landed: a bare "error: 39"/"error: 40" substring
    // (no anchor) also matches "error: 390", "error: 400", "error: 403",
    // ... -- any longer error number sharing that two-digit prefix -- which
    // would silently CPU-fallback an unrelated failure behind "graceful"
    // recovery. All of these must be rejected by the anchored predicate.
    const char * must_not_match[] = {
        "UR_RESULT_ERROR_INVALID_ARGUMENT",
        "UR_RESULT_ERROR_INVALID_KERNEL_ARGS",
        "some completely unrelated exception message",
        "",
        "level_zero backend failed with error: 400 (UR_RESULT_ERROR_UNKNOWN)",
        "level_zero backend failed with error: 403 (UR_RESULT_ERROR_UNKNOWN)",
        "level_zero backend failed with error: 390 (UR_RESULT_ERROR_UNKNOWN)",
        "level_zero backend failed with error: 39x (UR_RESULT_ERROR_UNKNOWN)",
        "level_zero backend failed with error: 40x (UR_RESULT_ERROR_UNKNOWN)",
        // "error: 40"/"error: 39" present, but with no "(" immediately
        // after -- e.g. no parenthesized UR name at all, or one separated
        // by more than the expected single space.
        "level_zero backend failed with error: 40",
        "level_zero backend failed with error: 39",
        "level_zero backend failed with error: 40  (UR_RESULT_ERROR_UNKNOWN)",
    };
    for (const char * msg : must_not_match) {
        if (ggml_sycl_is_resource_exhaustion_message(msg)) {
            printf("FAIL: message must NOT be classified as resource exhaustion: \"%s\"\n", msg);
            return false;
        }
    }
    if (ggml_sycl_is_resource_exhaustion_message(nullptr)) {
        printf("FAIL: a null message must not be classified as resource exhaustion\n");
        return false;
    }
    printf("PASS: resource-exhaustion message predicate is narrow and exact\n");
    return true;
}

// llama.cpp-76os: one fact, two sources. The planner took its layout from
// layout_policy::get_optimal, whose default is "SOA is safe for all quantized
// types", while the runtime clamps SOA to AOS for every type without an AOS->SOA
// reorder (ggml_sycl_layout_supports_soa). The planner then charged and placed
// IQ*/Q2_0 expert weights as SOA, a layout the fill cannot materialize. For every
// quantized type, whatever layout the planner picks must be one the fill can
// build: SOA only for a type in the reorder table, COALESCED only for a type
// with a coalesced reorder, tiled MXFP4 layouts only for MXFP4.
static bool planned_layout_materializable(ggml_type type, ggml_layout_mode layout) {
    switch (layout) {
        case GGML_LAYOUT_AOS:
            return true;
        case GGML_LAYOUT_SOA:
            return ggml_sycl_soa_reorder_supported_type(type);
        case GGML_LAYOUT_COALESCED:
            return is_coalesced_supported(type);
        default:
            return type == GGML_TYPE_MXFP4;
    }
}

static bool run_planned_layout_materializable_test() {
    constexpr int64_t  n_experts = 2;
    int                checked   = 0;
    int                soa_seen  = 0;
    int                aos_iq    = 0;
    const tensor_usage usages[]  = { tensor_usage::UNKNOWN,    tensor_usage::ATTENTION_WEIGHT,
                                     tensor_usage::FFN_WEIGHT, tensor_usage::MOE_EXPERT_WEIGHT,
                                     tensor_usage::MOE_GATE,   tensor_usage::MOE_INTERMEDIATE,
                                     tensor_usage::EMBEDDING,  tensor_usage::OUTPUT_WEIGHT,
                                     tensor_usage::NORM };
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const ggml_type type = (ggml_type) t;
        if (!ggml_is_quantized(type) || ggml_blck_size(type) <= 0) {
            continue;
        }
        // layout_policy::get_optimal is the planner's layout source.
        for (const tensor_usage usage : usages) {
            const layout_mode layout = layout_policy::get_optimal(type, usage);
            if (!planned_layout_materializable(type, layout)) {
                printf("FAIL: get_optimal(%s, usage %d) = layout %d, which the fill cannot materialize\n",
                       ggml_type_name(type), (int) usage, (int) layout);
                return false;
            }
            ++checked;
        }

        // The real planner, per-expert entries of a routed expert tensor.
        const int64_t ne0 = (int64_t) ggml_blck_size(type) * 8;
        const int64_t ne1 = 64;
        ggml_sycl::placement_tensor_info tensor{ "blk.0.ffn_gate_exps.weight", 1 };
        tensor.type  = type;
        tensor.ne[0] = ne0;
        tensor.ne[1] = ne1;
        tensor.ne[2] = n_experts;
        tensor.size  = ggml_row_size(type, ne0) * (size_t) ne1 * (size_t) n_experts;
        const std::vector<ggml_sycl::placement_tensor_info> inventory = { tensor };

        ggml_sycl::placement_kv_info kv_info{};
        const auto plan = ggml_sycl::compute_placement_plan(inventory, 64ull * 1024ull * 1024ull * 1024ull, 0, kv_info,
                                                            nullptr, (int) n_experts, ggml_sycl::host_ledger_budget());
        size_t n_entries = 0;
        for (const ggml_sycl::placement_entry & entry : plan.entries) {
            if (entry.expert_id < 0) {
                continue;
            }
            ++n_entries;
            if (!planned_layout_materializable(type, entry.layout)) {
                printf("FAIL: planner placed %s expert entry in layout %d, which the fill cannot materialize\n",
                       ggml_type_name(type), (int) entry.layout);
                return false;
            }
            soa_seen += entry.layout == GGML_LAYOUT_SOA ? 1 : 0;
            aos_iq += (entry.layout == GGML_LAYOUT_AOS && !ggml_sycl_soa_reorder_supported_type(type)) ? 1 : 0;
        }
        if (n_entries != (size_t) n_experts) {
            printf("FAIL: planner produced %zu expert entries for %s, expected %lld\n", n_entries,
                   ggml_type_name(type), (long long) n_experts);
            return false;
        }
    }
    // The other direction: the clamp must not demote a type that HAS a reorder. A sweep that only
    // asks "is the planned layout materializable" passes if SOA is withdrawn from a table type too
    // (AOS is always materializable), so pin the table types that plan SOA today. Q4_0 MoE experts are
    // AOS by design (the MMVQ _id kernels are AoS-only) and Q4_K is AOS everywhere; both are pinned as
    // such so a change to either is a decision, not a drift.
    const struct {
        ggml_type    type;
        tensor_usage usage;
        layout_mode  want;
        const char * name;
    } pinned[] = {
        { GGML_TYPE_Q6_K,  tensor_usage::MOE_EXPERT_WEIGHT, GGML_LAYOUT_SOA, "q6_K moe" },
        { GGML_TYPE_Q6_K,  tensor_usage::OUTPUT_WEIGHT,     GGML_LAYOUT_SOA, "q6_K output" },
        { GGML_TYPE_Q6_K,  tensor_usage::UNKNOWN,           GGML_LAYOUT_SOA, "q6_K unknown" },
        { GGML_TYPE_Q8_0,  tensor_usage::MOE_EXPERT_WEIGHT, GGML_LAYOUT_SOA, "q8_0 moe" },
        { GGML_TYPE_Q8_0,  tensor_usage::UNKNOWN,           GGML_LAYOUT_SOA, "q8_0 unknown" },
        { GGML_TYPE_MXFP4, tensor_usage::MOE_EXPERT_WEIGHT, GGML_LAYOUT_SOA, "mxfp4 moe" },
        { GGML_TYPE_MXFP4, tensor_usage::UNKNOWN,           GGML_LAYOUT_SOA, "mxfp4 unknown" },
        { GGML_TYPE_Q4_0,  tensor_usage::OUTPUT_WEIGHT,     GGML_LAYOUT_SOA, "q4_0 output" },
        { GGML_TYPE_Q4_0,  tensor_usage::UNKNOWN,           GGML_LAYOUT_SOA, "q4_0 unknown" },
        { GGML_TYPE_Q4_0,  tensor_usage::MOE_EXPERT_WEIGHT, GGML_LAYOUT_AOS, "q4_0 moe (AoS-only _id)" },
        { GGML_TYPE_Q4_K,  tensor_usage::MOE_EXPERT_WEIGHT, GGML_LAYOUT_AOS, "q4_K moe (AoS-only)" },
        { GGML_TYPE_Q4_K,  tensor_usage::UNKNOWN,           GGML_LAYOUT_AOS, "q4_K unknown (AoS-only)" },
        { GGML_TYPE_IQ3_XXS, tensor_usage::MOE_EXPERT_WEIGHT, GGML_LAYOUT_AOS, "iq3_xxs moe (no reorder)" },
        { GGML_TYPE_IQ2_XXS, tensor_usage::MOE_EXPERT_WEIGHT, GGML_LAYOUT_AOS, "iq2_xxs moe (no reorder)" },
        { GGML_TYPE_IQ2_XS, tensor_usage::MOE_EXPERT_WEIGHT, GGML_LAYOUT_AOS, "iq2_xs moe (no reorder)" },
        { GGML_TYPE_IQ2_S, tensor_usage::MOE_EXPERT_WEIGHT, GGML_LAYOUT_AOS, "iq2_s moe (no reorder)" },
        { GGML_TYPE_IQ3_S, tensor_usage::MOE_EXPERT_WEIGHT, GGML_LAYOUT_AOS, "iq3_s moe (no reorder)" },
        { GGML_TYPE_IQ3_S, tensor_usage::UNKNOWN,           GGML_LAYOUT_AOS, "iq3_s unknown (no reorder)" },
        { GGML_TYPE_Q5_K,  tensor_usage::OUTPUT_WEIGHT,     GGML_LAYOUT_AOS, "q5_K output (no reorder)" },
    };
    for (const auto & pin : pinned) {
        const layout_mode got = layout_policy::get_optimal(pin.type, pin.usage);
        if (got != pin.want) {
            printf("FAIL: get_optimal for %s = layout %d, want %d\n", pin.name, (int) got, (int) pin.want);
            return false;
        }
    }
    // Positive controls: the sweep saw SOA entries (so the SOA arm is not vacuous)
    // and AOS entries for types outside the reorder table (the clamp's effect).
    if (checked == 0 || soa_seen == 0 || aos_iq == 0) {
        printf("FAIL: vacuous sweep checked=%d soa_entries=%d aos_nonreorder_entries=%d\n", checked, soa_seen, aos_iq);
        return false;
    }
    printf("PASS: planner layouts are materializable for every quantized type (%d get_optimal cases)\n", checked);
    return true;
}

// llama.cpp-fqkw: decode reads an expert in the layout the planner gave it, so every (type, layout) the planner gives a
// device-resident expert of an admitted MUL_MAT_ID type needs a row in moe_mmvq_capability_supports_layout, or decode
// is refused at the first token. Swept through the real planner: one card with and without XMX, and two cards. A pair
// with no row is listed here, and the change that writes its kernel deletes the line.
struct expert_decode_gap {
    ggml_type        type;
    ggml_layout_mode layout;
};

// The planner loads a second card's Q4_0 experts SOA for the secondary executor; the card's own retained-decode table
// has no SOA kernel for them.
static constexpr expert_decode_gap k_secondary_card_decode_gaps[] = {
    { GGML_TYPE_Q4_0, GGML_LAYOUT_SOA },
};

static bool run_planned_expert_layout_has_decode_kernel_test() {
    constexpr int     n_layers = 4;
    constexpr int     n_exps   = 4;
    constexpr int64_t nrows    = 64;
    constexpr size_t  budget   = 64ull * 1024ull * 1024ull * 1024ull;

    bool   ok                                                = true;
    size_t primary_seen                                      = 0;
    size_t second_seen                                       = 0;
    bool   gap_seen[std::size(k_secondary_card_decode_gaps)] = {};

    const auto check = [&](const ggml_sycl::placement_plan & plan, ggml_type type, const char * where) {
        for (const ggml_sycl::placement_entry & entry : plan.entries) {
            if (entry.expert_id < 0 || !entry.on_device) {
                continue;
            }
            const bool secondary = entry.target_device != 0;
            (secondary ? second_seen : primary_seen)++;
            if (moe_mmvq_capability_supports_layout(type, entry.layout)) {
                continue;
            }
            bool listed = false;
            for (size_t g = 0; secondary && g < std::size(k_secondary_card_decode_gaps); ++g) {
                if (k_secondary_card_decode_gaps[g].type == type &&
                    k_secondary_card_decode_gaps[g].layout == entry.layout) {
                    gap_seen[g] = true;
                    listed      = true;
                }
            }
            if (!listed) {
                printf("FAIL: %s: the planner gives card %d a %s expert in layout %d, which decode has no kernel for\n",
                       where, entry.target_device, ggml_type_name(type), (int) entry.layout);
                ok = false;
                return;
            }
        }
    };

    for (const bool xmx : { true, false }) {
        ggml_sycl_device_info info = make_mock_sycl_info(2);
        for (int d = 0; d < 2; ++d) {
            info.devices[d].xmx_caps.supported = xmx;
        }
        ggml_sycl::test_sycl_info_override_guard info_guard(info);

        for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
            const ggml_type type = static_cast<ggml_type>(t);
            if (!moe_mmvq_admission_supports_type(type)) {
                continue;
            }
            const int64_t ncols = static_cast<int64_t>(ggml_blck_size(type)) * 8;

            std::vector<ggml_sycl::placement_tensor_info> inventory;
            for (int il = 0; il < n_layers; ++il) {
                for (const char * role : { "gate", "up", "down" }) {
                    ggml_sycl::placement_tensor_info tensor(
                        "blk." + std::to_string(il) + ".ffn_" + role + "_exps.weight", 0);
                    tensor.type  = type;
                    tensor.ne[0] = ncols;
                    tensor.ne[1] = nrows;
                    tensor.ne[2] = n_exps;
                    tensor.ne[3] = 1;
                    tensor.size  = ggml_row_size(type, ncols) * static_cast<size_t>(nrows) * n_exps;
                    inventory.push_back(tensor);
                }
            }

            ggml_sycl::placement_kv_info kv_info{};
            kv_info.n_ubatch = 512;
            check(ggml_sycl::compute_placement_plan(inventory, budget, 0, kv_info, nullptr, n_exps,
                                                    ggml_sycl::host_ledger_budget()),
                  type, xmx ? "one card with XMX" : "one card without XMX");

            const std::vector<ggml_sycl::device_budget> devices = {
                { 0, budget, budget, 1.0, true },
                { 1, budget, budget, 1.0, true },
            };
            check(ggml_sycl::compute_multi_device_plan(devices, inventory, n_layers, ggml_sycl::multi_gpu_mode::LAYER,
                                                       kv_info, nullptr, n_exps, ggml_sycl::host_ledger_budget()),
                  type, xmx ? "two cards with XMX" : "two cards without XMX");

            // A first card that holds only half the experts, so the second card gets some.
            size_t total = 0;
            for (const ggml_sycl::placement_tensor_info & tensor : inventory) {
                total += tensor.size;
            }
            const std::vector<ggml_sycl::device_budget> split = {
                { 0, total / 2, total / 2, 1.0, true },
                { 1, budget,    budget,    1.0, true },
            };
            check(ggml_sycl::compute_multi_device_plan(split, inventory, n_layers, ggml_sycl::multi_gpu_mode::LAYER,
                                                       kv_info, nullptr, n_exps, ggml_sycl::host_ledger_budget()),
                  type, xmx ? "two cards, first one short, with XMX" : "two cards, first one short, without XMX");
        }
    }

    // Positive controls: both cards held experts, and every listed gap is still one the planner makes.
    if (primary_seen == 0 || second_seen == 0) {
        printf("FAIL: vacuous expert sweep: %zu primary-card entries, %zu second-card entries\n", primary_seen,
               second_seen);
        ok = false;
    }
    for (size_t g = 0; g < std::size(k_secondary_card_decode_gaps); ++g) {
        if (!gap_seen[g]) {
            printf("FAIL: %s layout %d is no longer a second-card decode gap; delete it from the list\n",
                   ggml_type_name(k_secondary_card_decode_gaps[g].type), (int) k_secondary_card_decode_gaps[g].layout);
            ok = false;
        }
    }
    if (ok) {
        printf("PASS: every planned expert layout has a decode kernel (%zu entries, %zu on a second card)\n",
               primary_seen + second_seen, second_seen);
    }
    return ok;
}

int main(int argc, char ** argv) {
    // ctest sycl-layout-choice-q8-dense-aos runs this case alone, under GGML_SYCL_Q8_DENSE_AOS=1.
    if (argc > 1 && std::strcmp(argv[1], "unnamed-dense-under-aos") == 0) {
        const ggml_sycl_device_info              mock_info = make_mock_sycl_info();
        ggml_sycl::test_sycl_info_override_guard info_guard(mock_info);
        return run_unnamed_dense_f16_plan_under_aos_test() ? 0 : 1;
    }
    if (!run_fused_gate_up_role_test()) {
        return 1;
    }
    if (!run_tied_embedding_output_layout_test()) {
        return 1;
    }
    if (!run_dense_attention_ffn_layout_test()) {
        return 1;
    }
    if (!run_resource_exhaustion_error_code_test()) {
        return 1;
    }
    if (!run_resource_exhaustion_message_test()) {
        return 1;
    }
    if (!run_vram_budget_authority_test()) {
        return 1;
    }
    if (!run_vram_budget_free_floor_test()) {
        return 1;
    }
    // Every case in the mocked-device block prints its own PASS or FAIL, and a failure does not stop the run: a stale
    // expectation in one case once hid every case after it. The binary still fails at the end.
    bool mock_ok = true;
    {
        const ggml_sycl_device_info              mock_info = make_mock_sycl_info();
        ggml_sycl::test_sycl_info_override_guard info_guard(mock_info);

        mock_ok = run_planned_layout_materializable_test() && mock_ok;
        mock_ok = run_unnamed_dense_f16_plan_test() && mock_ok;
        mock_ok = run_rows_per_token_plan_test() && mock_ok;
        mock_ok = run_mxfp4_moe_policy_test() && mock_ok;
        mock_ok = run_mxfp4_grouped_dpas_policy_test() && mock_ok;
        mock_ok = run_moe_device_policy_mock_test() && mock_ok;
        mock_ok = run_moe_triplet_planner_test() && mock_ok;
        mock_ok = run_kv_context_room_before_experts_test() && mock_ok;
        mock_ok = run_explicit_ubatch_ring_placement_test() && mock_ok;
        mock_ok = run_kv_context_room_cost_is_net_test() && mock_ok;
        mock_ok = run_explicit_ubatch_cost_is_net_test() && mock_ok;
        mock_ok = run_kv_context_room_follows_the_requested_context_test() && mock_ok;
        mock_ok = run_kv_context_room_is_cost_based_test() && mock_ok;
        mock_ok = run_kv_context_host_bytes_device_room_test() && mock_ok;
        mock_ok = run_kv_context_host_bytes_lazy_storage_share_test() && mock_ok;
        mock_ok = run_moe_stream_ring_room_before_experts_test() && mock_ok;
        mock_ok = run_expert_charge_is_staged_bytes_test() && mock_ok;
        mock_ok = run_multi_device_expert_charge_is_staged_bytes_test() && mock_ok;
        mock_ok = run_moe_stream_ring_pins_host_experts_test() && mock_ok;
        mock_ok = run_kv_context_host_bytes_keep_experts_mapped_test() && mock_ok;
        mock_ok = run_moe_stream_ring_room_fused_nvfp4_test() && mock_ok;
        mock_ok = run_moe_stream_ring_room_converges_test() && mock_ok;
        mock_ok = run_moe_stream_ring_room_cap_refuses_test() && mock_ok;
        mock_ok = run_moe_spread_order_test() && mock_ok;
        mock_ok = run_moe_spread_fits_whole_test() && mock_ok;
        mock_ok = run_moe_spread_swap_headroom_test() && mock_ok;
        mock_ok = run_moe_spread_swap_headroom_lazy_storage_test() && mock_ok;
        mock_ok = run_moe_spread_swap_headroom_context_host_kv_test() && mock_ok;
        mock_ok = run_moe_spread_stay_mapped_holds_no_headroom_test() && mock_ok;
        mock_ok = run_dense_weights_before_kv_test() && mock_ok;
        mock_ok = embd_host_case::run_gather_only_table_goes_to_host_first_test() && mock_ok;
        mock_ok = run_kv_slot_lives_with_its_layer_test() && mock_ok;
        mock_ok = run_kv_slot_of_host_layer_test() && mock_ok;
        mock_ok = run_kv_slot_modulo_map_test() && mock_ok;
        mock_ok = run_kv_slot_identity_map_test() && mock_ok;
        mock_ok = run_multi_device_kv_slot_block_test() && mock_ok;
        mock_ok = run_kv_slot_map_intake_test() && mock_ok;
        mock_ok = run_multi_device_layer_block_plan_test() && mock_ok;
        mock_ok = run_multi_device_layer_boundary_metadata_test() && mock_ok;
        mock_ok = run_multi_device_moe_i8_executor_support_test() && mock_ok;
        mock_ok = run_single_device_moe_pp_layout_test() && mock_ok;
        mock_ok = run_single_device_moe_mmid_pool_charge_test() && mock_ok;
        mock_ok = run_kv_context_host_bytes_mmid_pool_test() && mock_ok;
        mock_ok = run_host_zone_no_growth_bound_test() && mock_ok;
        mock_ok = run_moe_decode_down_phase_split_policy_test() && mock_ok;
        mock_ok = run_multi_device_no_p2p_cohesive_moe_layer_test() && mock_ok;
        mock_ok = run_regression_guard_policy_test() && mock_ok;
    }
    // Its own device infos, with and without XMX, so it runs outside the shared mock's guard.
    mock_ok = run_planned_expert_layout_has_decode_kernel_test() && mock_ok;
    // Its own device-info overrides (1 and 2 exposed of 2 physical), so it runs outside the shared mock's guard.
    mock_ok = run_multi_device_mmid_owner_exposure_test() && mock_ok;
    // Its own device info with a direct peer path, for the same reason.
    mock_ok = run_multi_device_moe_spread_keeps_layer_first_test() && mock_ok;
    // The ledger's own stores, no device involved.
    mock_ok = run_host_ledger_budget_limits_test() && mock_ok;
    if (!mock_ok) {
        return 1;
    }

    const char * run_backend_layout_test = std::getenv("GGML_SYCL_TEST_LAYOUT_CHOICE_BACKEND");
    if (!run_backend_layout_test || std::atoi(run_backend_layout_test) == 0) {
        printf("SKIP: backend layout choice purge requires GGML_SYCL_TEST_LAYOUT_CHOICE_BACKEND=1\n");
        return 0;
    }
    if (!std::getenv("GGML_SYCL_VRAM_BUDGET_PCT")) {
        setenv("GGML_SYCL_VRAM_BUDGET_PCT", "20", 0);
    }
    ggml_sycl::test_layout_override_guard guard(GGML_LAYOUT_SOA);
    bool                                  ok = run_layout_choice_test();
    return ok ? 0 : 1;
}
