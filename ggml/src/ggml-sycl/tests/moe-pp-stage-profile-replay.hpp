// Model-free stage profile of a resident Qwen4 prompt layer-batch (llama.cpp-66tw, G2). Included by
// test-moe-pp-batched-dequant. The only capture input is test-fixed-prefix's prompt-routes.bin (token, layer, rank).
// Weights and activations are generated; the routing, the packed layout and the row table are the capture's own.
//
// What it prices, for four sampled layer-batches (the smallest, median and largest 512-token one by packed rows, and
// the median 230-token tail of layers 0-24), in the three roles of a layer (gate and up share one shape and count
// twice, down counts once): the batched Q8_0 dequant, the oneDNN GEMM groups, the gather and the scatter. Each stage
// runs alone, k1 and then k2 repetitions back to back between two idle queues, and its service time is the slope
// (w2 - w1) / (k2 - k1) of the host wall time, so the one-off launch and submission cost lands in the intercept
// and oneDNN's completion-only event stamps are not read as service. The chain runs the stages as the executor
// submits them (gather, then per phase the dequant and its GEMM groups, then the scatter) and is timed the same way.
// docs/backend/data/qwen4-b70-stage-profile.md holds the command, the reading of each line and the decision table.
//
// The dequant and the GEMM are the executor's own calls. The gather and the scatter are mirrors of the static
// k_copy_src1_to_packed_f16 and k_copy_dst_from_packed in ggml-sycl.cpp (same work-group size rule, one work-group
// per row-table entry): a change to those kernels is not seen here until the mirror follows it.
#pragma once

namespace stage_profile {

constexpr size_t k_reps_lo = 2, k_reps_hi = 6, k_trials = 5;

struct role_geometry {
    const char * name;
    size_t       ne00, ne01, ne11, times;  // times: how many projections of a layer run this shape
};

constexpr role_geometry k_roles[2] = {
    { "gu",   2048, 512,  1, 2 },
    { "down", 512,  2048, 8, 1 }
};

struct stage_time {
    double service_ms = 0, intercept_ms = 0, submit_ms = 0, event_ms = -1;
};

enum stage_id { st_dequant, st_gemm, st_gather, st_scatter, st_chain, st_count };

constexpr const char * k_stage_names[st_count] = { "dequant", "gemm", "gather", "scatter", "chain" };

}  // namespace stage_profile

template <typename Alloc, typename Upload>
void bench_stage_profile(ggml_backend_sycl_context & ctx,
                         ggml_sycl::unified_cache &  cache,
                         const char *                path,
                         size_t                      group_experts,
                         Alloc                       alloc_dev,
                         Upload                      upload) {
    using namespace stage_profile;
    using clock               = std::chrono::steady_clock;
    using ms                  = std::chrono::duration<double, std::milli>;
    using profiling           = sycl::property::queue::enable_profiling;
    constexpr size_t n_tokens = 1766, n_layers = 40, n_ids = 8, n_experts = 256, elems = 2048 * 512;
    constexpr size_t wbytes = elems + elems / 16;  // Q8_0 SOA: one signed byte plane, then one half per 32
    auto &           q      = cache.get_queue();
    const int        device = ctx.device;
    require(q == *ctx.stream() && q.is_in_order(), "expected the ordered compute queue");
    require(group_experts >= 1 && group_experts <= GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS, "bad --group-experts");
    require(ggml_sycl_dequant_batch_supports_layout(GGML_TYPE_Q8_0, GGML_LAYOUT_SOA),
            "the batched Q8_0 SOA dequant is off (GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED=0 turns it off)");
    const auto failures = ggml_sycl_async_failure_snapshot(device);

    std::vector<int32_t> routes(n_tokens * n_layers * n_ids);
    {
        std::ifstream input(path, std::ios::binary);
        require(
            input.read(reinterpret_cast<char *>(routes.data()), routes.size() * sizeof(int32_t)) && input.peek() == EOF,
            "expected a 1766 x 40 x 8 Qwen4 prompt route capture");
    }
    const std::vector<size_t>                  micro = { 512, 512, 512, 230 };
    std::vector<ggml_sycl::moe_pp_stage_shape> shapes;
    require(ggml_sycl::moe_pp_stage_shapes(routes, n_tokens, n_layers, n_experts, micro, 0, 25, &shapes) &&
                shapes.size() == 100,
            "expected the 100 layer-batches of layers 0-24");
    ggml_sycl::moe_pp_stage_pick pick;
    require(ggml_sycl::moe_pp_stage_pick_shapes(shapes, 512, &pick), "no sample shapes");
    const char * labels[4]  = { "min", "median", "max", "tail" };
    const size_t sample[4]  = { pick.min_i, pick.median_i, pick.max_i, pick.tail_i };
    size_t       max_packed = 0;
    for (const size_t i : sample) {
        max_packed = std::max(max_packed, shapes[i].packed_rows);
    }

    // One Q8_0 SOA weight set for all 256 experts: each expert's bytes start at its own offset into a random pattern.
    // Both roles read it; a role's shape only changes how the planes are walked.
    std::mt19937         rng(66);
    std::vector<uint8_t> pattern(1 << 20);
    for (auto & b : pattern) {
        b = static_cast<uint8_t>(int(rng() % 15) - 7);
    }
    std::vector<uint8_t> host_weights(n_experts * wbytes);
    const auto           scale = ggml_fp32_to_fp16(1.0f / 16);
    for (size_t e = 0; e < n_experts; ++e) {
        uint8_t * base  = host_weights.data() + e * wbytes;
        size_t    start = (e * 4099) % pattern.size();
        for (size_t i = 0; i < elems; ++i) {
            base[i] = pattern[(start + i) % pattern.size()];
        }
        for (size_t b = 0; b < elems / 32; ++b) {
            std::memcpy(base + elems + b * 2, &scale, 2);
        }
    }
    std::vector<float> host_src(512 * 8 * 512);
    for (auto & x : host_src) {
        x = (int(rng() % 63) - 31) / 128.0f;
    }
    auto weights = alloc_dev(host_weights.size());
    auto half    = alloc_dev(2 * group_experts * elems * sizeof(sycl::half));
    auto act     = alloc_dev(max_packed * 2048 * sizeof(sycl::half));
    auto out     = alloc_dev(max_packed * 2048 * sizeof(float));
    auto src1    = alloc_dev(host_src.size() * sizeof(float));
    auto dst     = alloc_dev(512 * 8 * 2048 * sizeof(float));
    auto rowmap  = alloc_dev(4096 * sizeof(mmid_row_mapping));
    auto table   = alloc_dev(4096 * sizeof(ggml_sycl::moe_pp_packed_row));
    upload(weights, host_weights.data(), host_weights.size()).wait_and_throw();
    upload(src1, host_src.data(), host_src.size() * sizeof(float)).wait_and_throw();
    ggml_sycl::mem_fill_async(act, 0, max_packed * 2048 * sizeof(sycl::half), q).wait_and_throw();
    ggml_sycl::mem_fill_async(out, 0, max_packed * 2048 * sizeof(float), q).wait_and_throw();
    ggml_sycl::mem_fill_async(dst, 0, 512 * 8 * 2048 * sizeof(float), q).wait_and_throw();
    ggml_sycl::mem_fill_async(half, 0, 2 * group_experts * elems * sizeof(sycl::half), q).wait_and_throw();
    const auto * dev_w   = static_cast<const uint8_t *>(weights.resolve(device).ptr);
    auto *       dev_h   = static_cast<sycl::half *>(half.resolve(device).ptr);
    auto *       dev_a   = static_cast<sycl::half *>(act.resolve(device).ptr);
    auto *       dev_o   = static_cast<float *>(out.resolve(device).ptr);
    const auto * dev_s   = static_cast<const char *>(src1.resolve(device).ptr);
    auto *       dev_d   = static_cast<char *>(dst.resolve(device).ptr);
    const auto * dev_map = static_cast<const mmid_row_mapping *>(rowmap.resolve(device).ptr);
    const auto * dev_tab = static_cast<const ggml_sycl::moe_pp_packed_row *>(table.resolve(device).ptr);

    // The copy kernels' work-group size, as the executor derives it from the device's limits.
    const unsigned max_wg_device = ggml_sycl_info().max_work_group_sizes[device];
    const auto &   xmx_caps      = ggml_sycl_info().devices[device].xmx_caps;
    const unsigned preferred_sg =
        static_cast<unsigned>(xmx_caps.preferred_sub_group_size ? xmx_caps.preferred_sub_group_size : WARP_SIZE);
    auto copy_wg = [&](int64_t cols) -> unsigned {
        const unsigned sg             = std::max(1u, preferred_sg);
        const unsigned max_wg         = std::max(sg, std::max(1u, max_wg_device));
        const unsigned subgroup_lanes = std::max(sg, max_wg / 4);
        const unsigned row_lanes =
            cols > 0 ? static_cast<unsigned>(((static_cast<uint64_t>(cols) + sg - 1) / sg) * sg) : sg;
        unsigned wg = std::min(max_wg, std::min(subgroup_lanes, row_lanes));
        wg          = std::max(sg, wg);
        wg          = (wg / sg) * sg;
        return std::max(sg, wg);
    };

    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const bool event_stamps = q.has_property<profiling>();
    using events_t          = std::vector<sycl::event> *;

    // Times one repetition function: k_reps_lo and k_reps_hi repetitions back to back from an idle queue, k_trials
    // times each, interleaved. A stage that the host submits no faster than the device runs it reads as submission,
    // so the host's time to return from the submits is kept next to the slope.
    auto measure = [&](const std::function<void(events_t)> & rep) {
        rep(nullptr);
        q.wait_and_throw();
        std::vector<double> lo, hi, submit;
        for (size_t t = 0; t < k_trials; ++t) {
            for (const size_t reps : { k_reps_lo, k_reps_hi }) {
                q.wait_and_throw();
                const auto begin = clock::now();
                for (size_t r = 0; r < reps; ++r) {
                    rep(nullptr);
                }
                const auto submitted = clock::now();
                q.wait_and_throw();
                (reps == k_reps_lo ? lo : hi).push_back(ms(clock::now() - begin).count());
                if (reps == k_reps_hi) {
                    submit.push_back(ms(submitted - begin).count() / static_cast<double>(reps));
                }
            }
        }
        stage_time              result;
        ggml_sycl::moe_pp_slope slope;
        require(ggml_sycl::moe_pp_stage_slope(k_reps_lo, median(lo), k_reps_hi, median(hi), &slope),
                "a stage's repetition timings do not form a slope");
        result.service_ms   = slope.service_ms;
        result.intercept_ms = slope.intercept_ms;
        result.submit_ms    = median(submit);
        if (event_stamps) {
            std::vector<sycl::event> events;
            rep(&events);
            q.wait_and_throw();
            using namespace sycl::info::event_profiling;
            double total = 0;
            for (auto & e : events) {
                total += (e.get_profiling_info<command_end>() - e.get_profiling_info<command_start>()) / 1e6;
            }
            result.event_ms = total;
        }
        return result;
    };

    struct role_result {
        stage_time time[st_count];
        double     flops = 0, bytes[st_count] = {};
    };

    std::vector<std::array<role_result, 2>> measured(4);
    for (size_t s = 0; s < 4; ++s) {
        const auto & shape       = shapes[sample[s]];
        // The shape's row map and row table, rebuilt as the executor builds them: experts largest first, ties by id,
        // each expert's rows token after token.
        size_t       first_token = 0;
        for (size_t m = 0; m < shape.micro; ++m) {
            first_token += micro[m];
        }
        std::vector<std::vector<mmid_row_mapping>> by_id(n_experts);
        for (size_t t = first_token; t < first_token + shape.tokens; ++t) {
            for (size_t r = 0; r < n_ids; ++r) {
                by_id[routes[(t * n_layers + shape.layer) * n_ids + r]].push_back(
                    { int32_t(r), int32_t(t - first_token) });
            }
        }
        std::vector<size_t> order;
        for (size_t e = 0; e < n_experts; ++e) {
            if (!by_id[e].empty()) {
                order.push_back(e);
            }
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) { return by_id[a].size() > by_id[b].size(); });
        std::vector<mmid_row_mapping>          maps;
        std::vector<std::pair<size_t, size_t>> spans;
        for (const size_t e : order) {
            spans.emplace_back(maps.size(), maps.size() + by_id[e].size());
            maps.insert(maps.end(), by_id[e].begin(), by_id[e].end());
        }
        std::vector<ggml_sycl::moe_pp_packed_row> rows;
        require(order.size() == shape.experts && maps.size() == shape.routed_rows &&
                    ggml_sycl::moe_pp_pack_row_table(spans, shape.pack, &rows) && rows.size() == maps.size(),
                "the rebuilt row table does not match the shape");
        upload(rowmap, maps.data(), maps.size() * sizeof(maps[0])).wait_and_throw();
        upload(table, rows.data(), rows.size() * sizeof(rows[0])).wait_and_throw();
        const size_t phases = (shape.experts + group_experts - 1) / group_experts;

        for (size_t ri = 0; ri < 2; ++ri) {
            const auto &  role = k_roles[ri];
            const int64_t ne00 = role.ne00, ne01 = role.ne01, ne10 = ne00, ne0 = ne01, ne11 = role.ne11;
            const size_t  nb11 = ne10 * sizeof(float), nb12 = ne11 * nb11, nb1 = ne0 * sizeof(float), nb2 = 8 * nb1;
            const size_t  routed = rows.size();

            auto submit_dequant = [&](events_t ev) {
                for (size_t p = 0; p < phases; ++p) {
                    const size_t lo = p * group_experts, hi = std::min(lo + group_experts, shape.experts);
                    const void * srcs[GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS];
                    for (size_t i = lo; i < hi; ++i) {
                        srcs[i - lo] = dev_w + order[i] * wbytes;
                    }
                    auto e =
                        ggml_sycl_dequant_batch_to_fp16(q, GGML_TYPE_Q8_0, GGML_LAYOUT_SOA, srcs, hi - lo,
                                                        dev_h + (p % 2) * group_experts * elems, elems, ne00, ne01, {});
                    require(e.has_value(), "batched dequant declined");
                    if (ev) {
                        ev->push_back(*e);
                    }
                }
            };
            auto submit_gemm_phase = [&](size_t p, events_t ev) {
                const size_t lo = p * group_experts, hi = std::min(lo + group_experts, shape.experts);
                for (const auto & group : shape.pack.groups) {
                    const size_t first = std::max(lo, group.begin), end = std::min(hi, group.end);
                    if (first >= end) {
                        continue;
                    }
                    const size_t base = shape.pack.slot_base_row[first];
                    auto         e    = DnnlGemmWrapper::gemm_batch_strided(
                        ctx, true, false, ne01, group.n_rows, ne00, 1.0f,
                        dev_h + (p % 2) * group_experts * elems + (first - lo) * elems,
                        DnnlGemmWrapper::to_dt<sycl::half>(), ne00, elems, dev_a + base * ne10,
                        DnnlGemmWrapper::to_dt<sycl::half>(), ne10, group.n_rows * ne10, 0.0f, dev_o + base * ne0,
                        DnnlGemmWrapper::to_dt<float>(), ne0, group.n_rows * ne0, end - first, &q);
                    require(e.has_value(), "resident GEMM declined");
                    if (ev) {
                        ev->push_back(*e);
                    }
                }
            };
            auto submit_gemm = [&](events_t ev) {
                for (size_t p = 0; p < phases; ++p) {
                    submit_gemm_phase(p, ev);
                }
            };
            // Mirror of k_copy_src1_to_packed_f16: one work-group per row-table entry.
            auto submit_gather = [&](events_t ev) {
                sycl::range<3> block(1, 1, copy_wg(ne10)), grid(1, 1, routed);
                auto           e = q.submit([&](sycl::handler & cgh) {
                    const char * src = dev_s;
                    sycl::half * a   = dev_a;
                    auto         rm  = dev_map;
                    auto         tb  = dev_tab;
                    cgh.parallel_for(sycl::nd_range<3>(grid * block, block), [=](sycl::nd_item<3> it) {
                        const auto    entry = tb[it.get_group(2)];
                        const auto    map   = rm[entry.map_row];
                        const float * row   = (const float *) (src + (map.i1 % ne11) * nb11 + map.i2 * nb12);
                        sycl::half *  arow  = a + static_cast<int64_t>(entry.packed_row) * ne10;
                        for (int j = it.get_local_id(2); j < ne10; j += it.get_local_range(2)) {
                            arow[j] = sycl::half(row[j]);
                        }
                    });
                });
                if (ev) {
                    ev->push_back(e);
                }
            };
            // Mirror of k_copy_dst_from_packed.
            auto submit_scatter = [&](events_t ev) {
                sycl::range<3> block(1, 1, copy_wg(ne0)), grid(1, 1, routed);
                auto           e = q.submit([&](sycl::handler & cgh) {
                    const float * o  = dev_o;
                    char *        d  = dev_d;
                    auto          rm = dev_map;
                    auto          tb = dev_tab;
                    cgh.parallel_for(sycl::nd_range<3>(grid * block, block), [=](sycl::nd_item<3> it) {
                        const auto    entry = tb[it.get_group(2)];
                        const auto    map   = rm[entry.map_row];
                        const float * orow  = o + static_cast<int64_t>(entry.packed_row) * ne0;
                        float *       drow  = (float *) (d + map.i1 * nb1 + map.i2 * nb2);
                        for (int j = it.get_local_id(2); j < ne0; j += it.get_local_range(2)) {
                            drow[j] = orow[j];
                        }
                    });
                });
                if (ev) {
                    ev->push_back(e);
                }
            };
            // The chain in the executor's order: gather, then per phase its dequant and GEMM groups, then scatter.
            auto submit_chain = [&](events_t ev) {
                submit_gather(ev);
                for (size_t p = 0; p < phases; ++p) {
                    const size_t lo = p * group_experts, hi = std::min(lo + group_experts, shape.experts);
                    const void * srcs[GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS];
                    for (size_t i = lo; i < hi; ++i) {
                        srcs[i - lo] = dev_w + order[i] * wbytes;
                    }
                    auto e =
                        ggml_sycl_dequant_batch_to_fp16(q, GGML_TYPE_Q8_0, GGML_LAYOUT_SOA, srcs, hi - lo,
                                                        dev_h + (p % 2) * group_experts * elems, elems, ne00, ne01, {});
                    require(e.has_value(), "batched dequant declined");
                    if (ev) {
                        ev->push_back(*e);
                    }
                    submit_gemm_phase(p, ev);
                }
                submit_scatter(ev);
            };

            auto & r            = measured[s][ri];
            r.time[st_dequant]  = measure(submit_dequant);
            r.time[st_gemm]     = measure(submit_gemm);
            r.time[st_gather]   = measure(submit_gather);
            r.time[st_scatter]  = measure(submit_scatter);
            r.time[st_chain]    = measure(submit_chain);
            r.flops             = ggml_sycl::moe_pp_stage_gemm_flops(shape.pack, ne01, ne00);
            r.bytes[st_dequant] = ggml_sycl::moe_pp_stage_dequant_bytes(shape.experts, elems);
            r.bytes[st_gemm]    = 0;
            r.bytes[st_gather]  = ggml_sycl::moe_pp_stage_copy_bytes(routed, ne10, 4, 2);
            r.bytes[st_scatter] = ggml_sycl::moe_pp_stage_copy_bytes(routed, ne0, 4, 4);
            require(!ggml_sycl_async_failure_since(failures), "stage profile asynchronous failure");
            for (int st = 0; st < st_count; ++st) {
                const auto & t    = r.time[st];
                const double rate = st == st_gemm  ? ggml_sycl::moe_pp_stage_rate(r.flops, t.service_ms) :
                                    st == st_chain ? 0.0 :
                                                     ggml_sycl::moe_pp_stage_rate(r.bytes[st], t.service_ms);
                std::fprintf(stderr,
                             "STAGE_PROFILE shape=%s layer=%zu micro=%zu tokens=%zu role=%s times=%zu stage=%s "
                             "experts=%zu routed=%zu packed=%zu groups=%zu phases=%zu group_experts=%zu "
                             "service_ms=%.4f intercept_ms=%.4f submit_ms=%.4f event_ms=%.4f%s rate=%.1f unit=%s\n",
                             labels[s], shape.layer, shape.micro, shape.tokens, role.name, role.times,
                             k_stage_names[st], shape.experts, shape.routed_rows, shape.packed_rows, shape.groups,
                             phases, group_experts, t.service_ms, t.intercept_ms, t.submit_ms, t.event_ms,
                             st == st_gemm || st == st_chain ? " completion_only=1" : "", rate,
                             st == st_gemm  ? "GFLOPs" :
                             st == st_chain ? "none" :
                                              "GBs");
            }
        }
    }

    // One layer-batch is two gate/up shapes and one down. Per stage, sum those, then scale the four samples to the
    // 100 layer-batches by the count each stage follows.
    using ggml_sycl::moe_pp_stage_key;
    auto layer_ms = [&](size_t s, int st) {
        double total = 0;
        for (size_t ri = 0; ri < 2; ++ri) {
            total += measured[s][ri].time[st].service_ms * static_cast<double>(k_roles[ri].times);
        }
        return total;
    };
    auto total_for = [&](int st, moe_pp_stage_key key) {
        std::vector<std::pair<double, double>> pts;
        for (size_t s = 0; s < 3; ++s) {
            pts.emplace_back(ggml_sycl::moe_pp_stage_key_of(shapes[sample[s]], key), layer_ms(s, st));
        }
        return ggml_sycl::moe_pp_stage_total(
            shapes, 512, ggml_sycl::moe_pp_stage_points(pts),
            { ggml_sycl::moe_pp_stage_key_of(shapes[sample[3]], key), layer_ms(3, st) }, key);
    };
    ggml_sycl::moe_pp_stage_totals totals;
    totals.dequant_ms = total_for(st_dequant, moe_pp_stage_key::experts);
    totals.gemm_ms    = total_for(st_gemm, moe_pp_stage_key::packed_rows);
    totals.gather_ms  = total_for(st_gather, moe_pp_stage_key::routed_rows);
    totals.scatter_ms = total_for(st_scatter, moe_pp_stage_key::routed_rows);
    totals.chain_ms   = total_for(st_chain, moe_pp_stage_key::packed_rows);
    for (const auto & shape : shapes) {
        totals.routed_rows += static_cast<double>(shape.routed_rows);
        totals.packed_rows += static_cast<double>(shape.packed_rows);
    }
    totals.gemm_gflops_min = 1e300;
    for (size_t s = 0; s < 3; ++s) {
        double flops = 0;
        for (size_t ri = 0; ri < 2; ++ri) {
            flops += measured[s][ri].flops * static_cast<double>(k_roles[ri].times);
        }
        const double rate      = ggml_sycl::moe_pp_stage_rate(flops, layer_ms(s, st_gemm));
        totals.gemm_gflops_min = std::min(totals.gemm_gflops_min, rate);
        totals.gemm_gflops_max = std::max(totals.gemm_gflops_max, rate);
        std::fprintf(stderr,
                     "STAGE_LAYER shape=%s packed=%zu dequant_ms=%.4f gemm_ms=%.4f gather_ms=%.4f scatter_ms=%.4f "
                     "chain_ms=%.4f gemm_gflops=%.1f\n",
                     labels[s], shapes[sample[s]].packed_rows, layer_ms(s, st_dequant), layer_ms(s, st_gemm),
                     layer_ms(s, st_gather), layer_ms(s, st_scatter), layer_ms(s, st_chain), rate);
    }
    std::fprintf(stderr,
                 "STAGE_LAYER shape=tail packed=%zu dequant_ms=%.4f gemm_ms=%.4f gather_ms=%.4f scatter_ms=%.4f "
                 "chain_ms=%.4f\n",
                 shapes[sample[3]].packed_rows, layer_ms(3, st_dequant), layer_ms(3, st_gemm), layer_ms(3, st_gather),
                 layer_ms(3, st_scatter), layer_ms(3, st_chain));
    std::fprintf(
        stderr,
        "STAGE_TOTALS layer_batches=100 dequant_ms=%.1f gemm_ms=%.1f gather_ms=%.1f scatter_ms=%.1f "
        "chain_ms=%.1f submission_ms=%.1f traced_ms=%.1f unexplained_ms=%.1f dequant_traced_ms=%.1f routed_rows=%.0f "
        "packed_rows=%.0f "
        "gemm_gflops_min=%.0f gemm_gflops_max=%.0f\n",
        totals.dequant_ms, totals.gemm_ms, totals.gather_ms, totals.scatter_ms, totals.chain_ms,
        std::max(0.0, totals.chain_ms - (totals.dequant_ms + totals.gemm_ms + totals.gather_ms + totals.scatter_ms)),
        totals.measured_ms, totals.measured_ms - totals.chain_ms, totals.dequant_traced_ms, totals.routed_rows, totals.packed_rows, totals.gemm_gflops_min, totals.gemm_gflops_max);
    const auto decision = ggml_sycl::moe_pp_stage_classify(totals);
    std::fprintf(stderr, "STAGE_VERDICT limiting=%s follow_up=%s admitted=%d reason=\"%s\"\n",
                 decision.limiting.c_str(), decision.follow_up.c_str(), int(decision.admitted),
                 decision.reason.c_str());
}
