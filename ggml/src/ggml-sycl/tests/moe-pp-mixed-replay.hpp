// Model-free replay of Qwen4's full ring ubatches. Included by test-moe-pp-batched-dequant.
// The only capture input is test-fixed-prefix's prompt-routes.bin (token, layer, rank).
// Use generated weights and activations; no graph, model weights, routing, gather or scatter.
#pragma once

struct mixed_q8_expert {
    size_t id;
    size_t map;
    size_t rows;
    size_t base;
};

struct mixed_q8_layer {
    std::vector<mixed_q8_expert>    experts;
    std::vector<mmid_row_mapping>   maps;
    ggml_sycl::moe_pp_packed_layout pack;
    size_t                          resident = 0;
    size_t                          rows     = 0;
};

std::vector<mixed_q8_layer> mixed_q8_routes(const char * path, bool split) {
    std::ifstream        input(path, std::ios::binary);
    std::vector<int32_t> routes(1766 * 40 * 8);
    require(input.read(reinterpret_cast<char *>(routes.data()), routes.size() * sizeof(int32_t)) && input.peek() == EOF,
            "expected a 1766 x 40 x 8 Qwen4 prompt route capture");
    std::vector<mixed_q8_layer> layers;
    size_t                      dots = 0, rows = 0, windows = 0, empty = 0;
    // The 230-token tail and layer 39 went to the CPU. Layer 25 owns device ids [0,204).
    for (size_t batch = 0; batch < 3; ++batch) {
        for (size_t layer = 25; layer < 39; ++layer) {
            std::vector<std::vector<mmid_row_mapping>> by_id(256);
            for (int t = 0; t < 512; ++t) {
                for (int rank = 0; rank < 8; ++rank) {
                    const auto id = routes[((batch * 512 + t) * 40 + layer) * 8 + rank];
                    require(id >= 0 && id < 256, "invalid expert");
                    auto & v = by_id[id];
                    require(v.empty() || v.back().i2 != t, "duplicate expert");
                    v.push_back({ rank, t });
                }
            }
            layers.emplace_back();
            auto & l = layers.back();
            for (size_t id = 0; id < by_id.size(); ++id) {
                const auto & v = by_id[id];
                if (v.empty()) {
                    continue;
                }
                l.experts.push_back({ id, l.maps.size(), v.size(), 0 });
                l.maps.insert(l.maps.end(), v.begin(), v.end());
                if (layer == 25 && id < 204) {
                    ++l.resident;
                } else {
                    ++dots;
                    rows += v.size();
                }
            }
            std::sort(l.experts.begin(), l.experts.begin() + l.resident,
                      [](const auto & a, const auto & b) { return a.rows > b.rows; });
            if (split) {
                // One copy per expert, not per row. Put the most reused weights on the device.
                std::stable_sort(l.experts.begin() + l.resident, l.experts.end(),
                                 [](const auto & a, const auto & b) { return a.rows > b.rows; });
            }
            std::vector<size_t> counts;
            for (size_t i = 0; i < l.resident; ++i) {
                counts.push_back(l.experts[i].rows);
            }
            if (l.resident) {
                require(ggml_sycl::moe_pp_pack_gemm_groups(counts, &l.pack), "resident layout");
            }
            l.rows = l.pack.packed_rows;
            for (size_t i = 0; i < l.experts.size(); ++i) {
                auto & e = l.experts[i];
                e.base   = i < l.resident ? l.pack.slot_base_row[i] : l.rows;
                if (i >= l.resident) {
                    l.rows += e.rows;
                }
            }
            windows += (l.experts.size() + 33) / 34;
            empty += l.resident / 34;
        }
    }
    require(dots == 6927 && rows == 161966 && windows == 233 && empty == 9, "unexpected Qwen4 route census");
    return layers;
}

template <typename Alloc, typename Upload, typename Download>
void bench_q8_mixed(ggml_backend_sycl_context & ctx,
                    ggml_sycl::unified_cache &  cache,
                    const char *                path,
                    bool                        split,
                    Alloc                       alloc_dev,
                    Upload                      upload,
                    Download                    download) {
    using clock            = std::chrono::steady_clock;
    using ms               = std::chrono::duration<double, std::milli>;
    using profiling        = sycl::property::queue::enable_profiling;
    constexpr size_t slots = 34, elems = 2048 * 512, bytes = elems / 32 * sizeof(block_q8_0);
    auto &           q      = cache.get_queue();
    auto &           bcs    = cache.get_bcs_queue();
    const int        device = ctx.device;
    require(q == *ctx.stream() && q != bcs && q.is_in_order() && bcs.is_in_order() && !bcs.has_property<profiling>(),
            "expected ordered compute and unprofiled BCS queues");
    require(ggml_sycl::pp_q8_dot_supported(ggml_sycl_info().devices[device].xmx_caps, 64), "unsupported Q8 tile");
    const bool timed    = q.has_property<profiling>();
    const auto failures = ggml_sycl_async_failure_snapshot(device);
    const auto layers   = mixed_q8_routes(path, split);
    if (split) {
        require(!timed && !cache.host_zones_configured(), "split replay needs unprofiled queues and fresh zones");
        constexpr size_t mib = 1024 * 1024;
        cache.configure_host_zones(512 * mib, 2 * mib, 128 * mib, 2 * mib);
    }
    size_t max_rows = 0;
    for (const auto & l : layers) {
        max_rows = std::max(max_rows, l.rows);
    }
    ggml_cpu_init();
    ggml_sycl::CpuRowWorkers workers;
    workers.start(ggml_sycl_cpu_row_loop_threads());
    auto   host    = q8_window_source(cache, device, 256 * bytes);
    auto * weights = static_cast<block_q8_0 *>(host.resolve().ptr);
    require(weights && !host.resolve().on_device, "missing pinned Q8 weights");
    std::mt19937         rng(815);
    std::vector<uint8_t> soa(204 * bytes);
    for (size_t id = 0; id < 256; ++id) {
        for (size_t b = 0; b < elems / 32; ++b) {
            auto &     block = weights[id * (elems / 32) + b];
            const auto scale = ggml_fp32_to_fp16(1.0f / 16);
            std::memcpy(&block.d, &scale, sizeof(scale));
            for (auto & x : block.qs) {
                x = int(rng() % 15) - 7;
            }
        }
        // One scale plane serves the three roles, which read an expert as [512][2048] or [2048][512]: that works
        // because every scale is the same. The conversion cost does not depend on the scale values.
        if (id < 204) {
            ggml_sycl_q8_0_aos_to_soa_kbn_host(soa.data() + id * bytes, weights + id * (elems / 32), 2048, 512, 512);
        }
    }
    // Each activation block has amax 127/128. Quantization is exact, as are the FP16 inputs
    // and FP32 partial sums, so the CPU control checks resident GEMMs as well as staged dots.
    std::vector<float> x(512 * 8 * 512);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (i % 32 == 0 ? 127 : int(rng() % 63) - 31) / 128.0f;
    }
    auto resident = alloc_dev(soa.size());
    auto ring     = alloc_dev(2 * slots * bytes);
    auto half     = alloc_dev(slots * elems * sizeof(sycl::half));
    auto input    = alloc_dev(x.size() * sizeof(float));
    auto mapping  = alloc_dev(4096 * sizeof(mmid_row_mapping));
    auto packed   = alloc_dev(max_rows * (2048 + 512) * sizeof(sycl::half));
    auto output   = alloc_dev(max_rows * 3072 * sizeof(float));
    upload(resident, soa.data(), soa.size()).wait_and_throw();
    upload(input, x.data(), x.size() * sizeof(float)).wait_and_throw();
    const auto *       dev    = static_cast<const uint8_t *>(resident.resolve(device).ptr);
    const auto *       staged = static_cast<const uint8_t *>(ring.resolve(device).ptr);
    const auto *       src    = static_cast<const char *>(input.resolve(device).ptr);
    const auto *       ids    = static_cast<const mmid_row_mapping *>(mapping.resolve(device).ptr);
    auto *             act    = static_cast<sycl::half *>(packed.resolve(device).ptr);
    auto *             dw     = static_cast<sycl::half *>(half.resolve(device).ptr);
    auto *             dst    = static_cast<float *>(output.resolve(device).ptr);
    std::vector<float> expected(max_rows * 3072), actual(expected.size()), cpu_output(split ? 0 : expected.size());
    auto               staging = [&](size_t count) {
        ggml_sycl::alloc_request req{};
        req.queue                               = &q;
        req.device                              = device;
        req.size                                = count * sizeof(float);
        req.intent.role                         = ggml_sycl::alloc_role::STAGING;
        req.intent.category                     = ggml_sycl::runtime_category::OTHER;
        req.intent.constraints.must_host_pinned = true;
        req.intent.constraints.use_pinned_pool  = true;
        auto                      mem           = ggml_sycl::unified_allocate(req);
        ggml_sycl::alloc_metadata owner{};
        require(mem.valid() && mem.owner_metadata(&owner) && owner.tier == ggml_sycl::alloc_tier::HOST_PINNED &&
                                  owner.host_zone == ggml_sycl::host_zone_id::STAGING && owner.device == device,
                              "expected pinned STAGING owner");
        return mem;
    };
    ggml_sycl::mem_handle hx, hy;
    if (split) {
        hx = staging(x.size());
        hy = staging(expected.size());
    }
    auto * xin  = split ? static_cast<float *>(hx.resolve().ptr) : x.data();
    auto * yout = split ? static_cast<float *>(hy.resolve().ptr) : cpu_output.data();

    struct arm_config {
        const char * name;
        size_t       gpu_percent;
        bool         serial = false;
        bool         late   = false;
    };

    struct result {
        double wall = 0, submit = 0, cpu = 0, gap = 0, dot = 0;
        size_t checked = 0, copies = 0, windows = 0, empty = 0, groups = 0, boundaries = 0;
        size_t cpu_rows = 0, gpu_rows = 0;
    };

    const arm_config        cpu_only{ "cpu", 0 }, early{ "early", 100 }, late{ "late", 100, false, true };
    const arm_config        hybrid{ "67", 67 };
    std::vector<arm_config> arms = { cpu_only, early, late };
    if (split) {
        arms = {
            cpu_only, { "serial67", 67, true },
             hybrid, { "72", 72 },
             { "77", 77 },
             { "82", 82 },
             { "gpu", 100 }
        };
    }
    const auto forward = arms;
    arms.insert(arms.end(), forward.rbegin(), forward.rend());
    std::vector<result> totals[2] = { std::vector<result>(arms.size()), std::vector<result>(arms.size()) };
    for (size_t li = 0; li < layers.size(); ++li) {
        const auto & l      = layers[li];
        const size_t phases = (l.experts.size() + slots - 1) / slots;
        upload(mapping, l.maps.data(), l.maps.size() * sizeof(l.maps[0])).wait_and_throw();
        std::vector<sycl::half>      packed_x(l.pack.packed_rows * (2048 + 512));
        std::vector<cpu_expert_task> tasks[3];
        for (size_t role = 0; role < 3; ++role) {
            const size_t k = role == 2 ? 512 : 2048, n = elems / k;
            for (size_t i = 0; i < l.experts.size(); ++i) {
                const auto & e = l.experts[i];
                for (size_t row = 0; row < e.rows; ++row) {
                    const auto    m = l.maps[e.map + row];
                    const float * a = x.data() + (role == 2 ? 8 * m.i2 + m.i1 : m.i2) * k;
                    if (i < l.resident) {
                        auto * p = packed_x.data() + (role == 2 ? 2048 * l.pack.packed_rows : 0);
                        std::copy_n(a, k, p + (e.base + row) * k);
                    }
                    cpu_expert_task task{};
                    task.weight_host = weights + e.id * (elems / 32);
                    task.act_host    = a;
                    task.output_host = expected.data() + role * 512 * l.rows + (e.base + row) * n;
                    task.type        = GGML_TYPE_Q8_0;
                    task.K           = k;
                    task.N           = n;
                    tasks[role].push_back(std::move(task));
                }
            }
        }
        if (!packed_x.empty()) {
            upload(packed, packed_x.data(), packed_x.size() * sizeof(sycl::half)).wait_and_throw();
        }
        const size_t host_rows = l.rows - l.pack.packed_rows;
        std::fill(expected.begin(), expected.end(), NAN);
        for (auto & batch : tasks) {
            ggml_sycl_cpu_expert_mul_mat_batched(batch.data(), int(batch.size()), workers);
            for (auto & task : batch) {
                task.output_host = yout + (task.output_host - expected.data());
                task.act_host    = xin + (task.act_host - x.data());
            }
        }
        auto run = [&](arm_config mode, result & stats) {
            size_t stop = l.resident, gpu_rows = 0;
            while (stop < l.experts.size() && gpu_rows * 100 < host_rows * mode.gpu_percent) {
                gpu_rows += l.experts[stop++].rows;
            }
            const size_t cpu_rows = host_rows - gpu_rows;
            const bool   cpu      = mode.gpu_percent == 0;
            stats.cpu_rows += cpu_rows;
            stats.gpu_rows += gpu_rows;
            const size_t size = l.rows * 3072;
            std::fill_n(yout, size, NAN);
            if (split) {
                std::fill_n(xin, x.size(), NAN);
            }
            ggml_sycl::mem_fill_async(output, 0xff, size * sizeof(float), q).wait_and_throw();
            std::vector<sycl::event>                  copies[2];
            std::optional<sycl::event>                reader[2];
            std::vector<std::pair<sycl::event, bool>> dots;
            size_t                                    next_region = 0;
            auto                                      stage       = [&](size_t window) {
                if (cpu || window == 3 * phases) {
                    return;
                }
                const size_t lo = (window % phases) * slots;
                const size_t hi = std::min(lo + slots, stop);
                if (hi <= l.resident || lo >= hi) {
                    return;
                }
                auto & events = copies[next_region];
                events.clear();
                std::vector<sycl::event> deps;
                if (reader[next_region]) {
                    deps.push_back(*reader[next_region]);
                }
                const size_t first = std::max(lo, l.resident);
                for (size_t i = first; i < hi; ++i) {
                    events.push_back(ggml_sycl::mem_copy_async(ring, (next_region * slots + i - first) * bytes, host,
                                                                                                          l.experts[i].id * bytes, bytes, bcs, deps));
                    ++stats.copies;
                }
                next_region ^= 1;
            };
            const auto staged_before = ggml_sycl::mem_copy_staged_wait_census_this_thread();
            auto       compute_cpu   = [&](size_t role) {
                const auto start = clock::now();
                auto &     batch = tasks[role];
                ggml_sycl_cpu_expert_mul_mat_batched(batch.data() + batch.size() - cpu_rows, int(cpu_rows), workers);
                return ms(clock::now() - start).count();
            };
            // A fresh host job per projection is charged to both split controls. Only this job waits
            // for the input and returns its contiguous suffix. No CPU write aliases a GPU output.
            auto launch_cpu = [&](size_t role) {
                const size_t count = role == 2 ? 512 * 8 * 512 : 512 * 2048;
                auto         ready = ggml_sycl::mem_copy_async(hx, input, count * sizeof(float), bcs);
                return std::async(std::launch::async, [&, role, ready]() mutable {
                    const auto before = ggml_sycl::mem_copy_staged_wait_census_this_thread().staged_h2d;
                    ready.wait_and_throw();
                    const double work   = compute_cpu(role);
                    const size_t n      = role == 2 ? 2048 : 512;
                    const size_t offset = (role * 512 * l.rows + (l.rows - cpu_rows) * n) * sizeof(float);
                    ggml_sycl::mem_copy_async(output, offset, hy, offset, cpu_rows * n * sizeof(float), bcs)
                        .wait_and_throw();
                    require(ggml_sycl::mem_copy_staged_wait_census_this_thread().staged_h2d == before,
                            "CPU output took a host bounce");
                    return work;
                });
            };
            const auto begin     = clock::now();
            auto       submitted = begin;
            try {
                auto submit_windows = [&](size_t first_window, size_t end_window) {
                    stage(first_window);
                    for (size_t w = first_window; w < end_window; ++w) {
                        const size_t role = w / phases, lo = w % phases * slots;
                        const size_t hi = std::min(lo + slots, split ? stop : l.experts.size());
                        if (lo >= hi) {
                            break;
                        }
                        const size_t k = role == 2 ? 512 : 2048, n = elems / k;
                        auto *       out    = dst + role * 512 * l.rows;
                        const size_t region = next_region ^ 1;
                        if (!cpu && !mode.late && w + 1 < end_window) {
                            stage(w + 1);
                        }
                        ++stats.windows;
                        stats.empty += hi <= l.resident;
                        if (!cpu && hi > l.resident) {
                            q.ext_oneapi_submit_barrier(copies[region]);
                        }
                        for (size_t i = lo; i < hi; ++i) {
                            const auto & e = l.experts[i];
                            if (i < l.resident) {
                                dequantize_row_q8_0_soa_kbn_to_fp16_rowmajor(dev + e.id * bytes, dw + (i - lo) * elems,
                                                                             k / 32, n, n, &q, nullptr);
                            } else if (!cpu) {
                                const size_t j = i - std::max(lo, l.resident);
                                auto         ev =
                                    ggml_sycl::pp_q8_dot(q, staged + (region * slots + j) * bytes, src, ids + e.map,
                                                         out + e.base * n, e.rows, k, n, role == 2 ? 8 : 1,
                                                         k * sizeof(float), (role == 2 ? 8 : 1) * k * sizeof(float));
                                if (timed) {
                                    dots.emplace_back(ev, j == 0);
                                }
                            }
                        }
                        if (!cpu) {
                            auto done = q.ext_oneapi_submit_barrier();
                            if (hi > l.resident) {
                                reader[region] = done;
                            }
                        }
                        if (mode.late && w + 1 < end_window) {
                            stage(w + 1);
                        }
                        for (const auto & group : l.pack.groups) {
                            const size_t first = std::max(lo, group.begin), end = std::min(hi, group.end);
                            if (first >= end) {
                                continue;
                            }
                            const size_t base = l.pack.slot_base_row[first];
                            auto *       a    = act + (role == 2 ? 2048 * l.pack.packed_rows : 0);
                            auto         ev   = DnnlGemmWrapper::gemm_batch_strided(
                                ctx, true, false, n, group.n_rows, k, 1.0f, dw + (first - lo) * elems,
                                DnnlGemmWrapper::to_dt<sycl::half>(), k, elems, a + base * k,
                                DnnlGemmWrapper::to_dt<sycl::half>(), k, group.n_rows * k, 0.0f, out + base * n,
                                DnnlGemmWrapper::to_dt<float>(), n, group.n_rows * n, end - first, &q);
                            require(ev.has_value(), "resident GEMM declined");
                            ++stats.groups;
                        }
                        if (!split && cpu && hi == l.experts.size()) {
                            stats.cpu += compute_cpu(role);
                        }
                    }
                };
                if (split) {
                    // Do not overlap different projections. In the serial control only the join moves.
                    for (size_t role = 0; role < 3; ++role) {
                        std::future<double> job;
                        if (cpu_rows) {
                            job = launch_cpu(role);
                            if (mode.serial) {
                                stats.cpu += job.get();
                            }
                        }
                        submit_windows(role * phases, (role + 1) * phases);
                        q.wait_and_throw();
                        if (job.valid()) {
                            stats.cpu += job.get();
                        }
                        bcs.wait_and_throw();
                    }
                } else {
                    submit_windows(0, 3 * phases);
                }
                submitted = clock::now();
                q.wait_and_throw();
                bcs.wait_and_throw();
            } catch (...) {
                q.wait();
                bcs.wait();
                throw;
            }
            stats.wall += ms(clock::now() - begin).count();
            const auto staged_after = ggml_sycl::mem_copy_staged_wait_census_this_thread();
            require(staged_after.staged_h2d == staged_before.staged_h2d &&
                        staged_after.staged_d2h == staged_before.staged_d2h,
                    "mixed replay took a host bounce");
            stats.submit += ms(submitted - begin).count();
            require(!ggml_sycl_async_failure_since(failures), "mixed replay asynchronous failure");
            download(actual.data(), output, size * sizeof(float));
            for (size_t role = 0; role < 3; ++role) {
                const size_t n = role == 2 ? 2048 : 512;
                for (size_t i = 0; i < l.experts.size(); ++i) {
                    const auto & e      = l.experts[i];
                    const size_t offset = role * 512 * l.rows + e.base * n;
                    const auto & values = !split && cpu && i >= l.resident ? cpu_output : actual;
                    for (size_t j = offset; j < offset + e.rows * n; ++j) {
                        if (!std::isfinite(expected[j]) || values[j] != expected[j]) {
                            throw std::runtime_error("mixed parity failure layer " + std::to_string(li) + " float " +
                                                     std::to_string(j));
                        }
                        ++stats.checked;
                    }
                }
            }
            using namespace sycl::info::event_profiling;
            uint64_t previous = 0;
            for (const auto & dot : dots) {
                const auto start = dot.first.get_profiling_info<command_start>();
                const auto end   = dot.first.get_profiling_info<command_end>();
                require(start && start >= previous && end >= start, "invalid dot timeline");
                if (previous && dot.second) {
                    stats.gap += (start - previous) / 1e6;
                    ++stats.boundaries;
                }
                stats.dot += (end - start) / 1e6;
                previous = end;
            }
        };
        if (l.resident || li == 1) {
            result warm{};
            run(early, warm);
            run(split ? hybrid : late, warm);
            run(cpu_only, warm);
        }
        for (size_t arm = 0; arm < arms.size(); ++arm) {
            run(arms[arm], totals[l.resident != 0][arm]);
        }
    }
    for (int mixed = 0; mixed < 2; ++mixed) {
        for (size_t arm = 0; arm < arms.size(); ++arm) {
            const auto & t = totals[mixed][arm];
            if (split) {
                const auto & other = totals[1 - mixed][arm];
                require(t.checked + other.checked == 528482304 && t.groups + other.groups == 96 &&
                            t.cpu_rows + t.gpu_rows + other.cpu_rows + other.gpu_rows == 161966,
                        "split replay census");
                std::fprintf(stderr,
                             "Q8_SPLIT mixed=%d arm=%zu mode=%s copies=%zu groups=%zu checked=%zu "
                             "cpu_rows=%zu gpu_rows=%zu cpu_ms=%.3f wall_ms=%.3f parity=PASS\n",
                             mixed, arm, arms[arm].name, t.copies, t.groups, t.checked, t.cpu_rows, t.gpu_rows, t.cpu,
                             t.wall);
                continue;
            }
            std::fprintf(stderr,
                         "Q8_MIXED mixed=%d arm=%zu mode=%s windows=%zu empty=%zu groups=%zu copies=%zu "
                         "checked=%zu submit_ms=%.3f cpu_ms=%.3f wall_ms=%.3f profiling=%d dot_ms=%.3f "
                         "boundaries=%zu gap_ms=%.3f parity=PASS\n",
                         mixed, arm, arms[arm].name, t.windows, t.empty, t.groups, t.copies, t.checked, t.submit, t.cpu,
                         t.wall, int(timed), t.dot, t.boundaries, t.gap);
        }
    }
}
