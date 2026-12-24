// The Q8_0 SOA batched dequant variants against their reference kernel (llama.cpp-66tw, G2). Included by
// test-moe-pp-batched-dequant for --dequant-variants. No model and no capture: the dequant's launch shape is only an
// expert count and a weight count, so the shapes here are the executor's (a 2048 x 512 or 512 x 2048 projection, 34
// experts a launch in the production phase, fewer in a thin one) plus tails that fill no sub-group step.
//
// 1. Parity. Each variant runs on an aligned layout and is compared bit for bit with the reference, over scales of
//    every 16-bit pattern (subnormals, negative zero, infinity, NaN) and random quant bytes, and the bytes around its
//    output must stay untouched. The variant must be
//    admitted by the host check there, so a silent fallback to the reference cannot pass. On a misaligned layout the
//    host check must refuse and the output must still equal the reference.
//    A second pass gives each expert several rows and compares every kernel with ggml's conversion of each block's
//    own scale (check_dequant_variant_rows): with one row the two scale orders cannot be told apart.
// 2. Time. The reference and each variant are timed with the slope method of --stage-profile (k_reps_lo and
//    k_reps_hi repetitions, the slope of the host wall time), interleaved in a rotating order per trial. A plain
//    device copy of the same bytes and a read-only pass over the quants are timed the same way as the ceiling.
// 3. Verdict, fixed before any run: a variant wins if its time is at most 85% of the reference's on every timing
//    shape. The best such variant (lowest worst-case ratio) is named; if none wins the verdict is keep. The run
//    fails if the variant production launches does not win: parity alone cannot tell a dispatch that always runs the
//    reference.
#pragma once

namespace dequant_variants {

constexpr size_t k_reps_lo = 2, k_reps_hi = 8, k_trials = 7;
constexpr double k_win_ratio = 0.85;

struct shape {
    const char * name;
    size_t       n_experts;
    size_t       elems;
    bool         timed;
};

constexpr shape k_shapes[] = {
    { "production-34x1M", 34, 2048 * 512, true  },
    { "thin-8x1M",        8,  2048 * 512, true  },
    { "one-1x1M",         1,  2048 * 512, true  },
    { "tail-5x3936",      5,  3840 + 96,  false },
    { "tail-3x544",       3,  544,        false },
    { "tail-2x96",        2,  96,         false },
};

// VALUES with more than one row. The parity above lays each expert out as one row, where the plane of
// q8-scale-plane.hpp and a plane in block order give block b the same element. Here the plane is written by hand, block
// (row, kb) at element kb * rows + row, and the expected halves are ggml's float-to-half of scale times quant, so no
// expected value goes through the index functions the kernels call. Every source and output is aligned, so each
// variant the device supports runs its own kernel. The row lengths are no multiple of a block kernel's step, except
// the 2048-wide one.
struct row_shape {
    size_t blocks_per_row;
    size_t rows;
    size_t n_experts;
};

constexpr row_shape k_row_shapes[] = {
    { 5,  96,  3  },
    { 3,  160, 3  },
    { 5,  9,   34 },
    { 2,  37,  2  },
    { 64, 17,  2  },
};

template <typename Alloc, typename Upload, typename Download, typename Run>
bool check_dequant_variant_rows(sycl::queue & q,
                                int           device,
                                uint32_t      mask,
                                Alloc         alloc_dev,
                                Upload        upload,
                                Download      download,
                                Run           run) {
    using ggml_sycl::q8_soa_dequant_variant;
    constexpr int n_var = static_cast<int>(q8_soa_dequant_variant::count);
    bool          ok    = true;
    for (const row_shape & s : k_row_shapes) {
        const size_t          ncols  = s.blocks_per_row * 32;
        const size_t          nb     = s.blocks_per_row * s.rows;
        const size_t          elems  = nb * 32;
        const size_t          stride = (elems + nb * 2 + 15) / 16 * 16;
        std::vector<uint8_t>  host(s.n_experts * stride, 0);
        std::vector<uint16_t> expected(s.n_experts * elems);
        for (size_t e = 0; e < s.n_experts; ++e) {
            uint8_t * base = host.data() + e * stride;
            for (size_t i = 0; i < elems; ++i) {
                base[i] = static_cast<uint8_t>(i * 29 + e * 31 + i / 32 * 53);
            }
            // Element i of the plane: a scale of four significant bits, so that every product with an int8 is exact.
            for (size_t i = 0; i < nb; ++i) {
                const size_t n = i + e * 11;
                const float  v = ((n / 56) % 2 ? -1.0f : 1.0f) * (1.0f + float(n % 8) / 8.0f) *
                                std::ldexp(1.0f, int((n / 8) % 7) - 3);
                const ggml_fp16_t d = ggml_fp32_to_fp16(v);
                std::memcpy(base + elems + i * 2, &d, 2);
            }
            size_t old_order_differs = 0;
            for (size_t row = 0; row < s.rows; ++row) {
                for (size_t kb = 0; kb < s.blocks_per_row; ++kb) {
                    const size_t b = row * s.blocks_per_row + kb;
                    ggml_fp16_t  d, d_block_order;
                    std::memcpy(&d, base + elems + (kb * s.rows + row) * 2, 2);
                    std::memcpy(&d_block_order, base + elems + b * 2, 2);
                    old_order_differs += d != d_block_order;
                    for (size_t j = 0; j < 32; ++j) {
                        const auto quant = static_cast<int8_t>(base[b * 32 + j]);
                        expected[e * elems + b * 32 + j] =
                            ggml_fp32_to_fp16(ggml_fp16_to_fp32(d) * static_cast<float>(quant));
                    }
                }
            }
            require(old_order_differs > 0, "the multi-row fixture cannot tell the scale orders apart");
        }
        auto src_h = alloc_dev(host.size());
        auto dst_h = alloc_dev(expected.size() * 2);
        upload(src_h, host.data(), host.size()).wait_and_throw();
        const auto *              src_base = static_cast<const uint8_t *>(src_h.resolve(device).ptr);
        auto *                    dst      = dst_h.resolve(device).ptr;
        std::vector<const void *> srcs(s.n_experts);
        for (size_t e = 0; e < s.n_experts; ++e) {
            srcs[e] = src_base + e * stride;
        }
        std::vector<uint16_t> got(expected.size());
        for (int vi = 0; vi < n_var; ++vi) {
            const auto v   = static_cast<q8_soa_dequant_variant>(vi);
            const auto shp = ggml_sycl::q8_soa_variant_shape_of(v);
            if (vi > 0) {
                if ((mask & ggml_sycl::q8_soa_sub_group_bit(shp.sub_group)) == 0) {
                    continue;
                }
                require(ggml_sycl::q8_soa_dequant_variant_usable(v, srcs.data(), s.n_experts, dst,
                                                                 static_cast<int64_t>(elems), mask),
                        "the multi-row layout is not admitted, so its kernel would not run");
            }
            ggml_sycl::mem_fill_async(dst_h, 0x5a, got.size() * 2, q).wait_and_throw();
            run(v, srcs, dst, static_cast<int64_t>(elems), static_cast<int64_t>(ncols), static_cast<int64_t>(s.rows))
                .wait_and_throw();
            download(got.data(), dst_h, got.size() * 2);
            size_t mismatches = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                mismatches += got[i] != expected[i];
            }
            std::fprintf(stderr, "%s: values ne00=%zu ne01=%zu experts=%zu %s mismatches=%zu\n",
                         mismatches == 0 ? "PASS" : "FAIL", ncols, s.rows, s.n_experts, shp.name, mismatches);
            ok &= mismatches == 0;
        }
    }
    return ok;
}

}  // namespace dequant_variants

template <typename Alloc, typename Upload, typename Download>
bool bench_dequant_variants(ggml_sycl::unified_cache & cache, Alloc alloc_dev, Upload upload, Download download) {
    using namespace dequant_variants;
    using clock = std::chrono::steady_clock;
    using ms    = std::chrono::duration<double, std::milli>;
    using ggml_sycl::q8_soa_dequant_variant;
    auto &           q      = cache.get_queue();
    const int        device = ggml_sycl_get_device_id_from_queue(q);
    const uint32_t   mask   = ggml_sycl_q8_soa_dequant_sub_group_mask(q);
    constexpr int    n_var  = static_cast<int>(q8_soa_dequant_variant::count);
    const auto       begin  = clock::now();
    bool             ok     = true;
    std::mt19937     rng(66);

    // The slice of a launch: sources `stride` bytes apart from `src_off`, destination `dst_off` bytes into the buffer.
    auto round16 = [](size_t x) { return (x + 15) / 16 * 16; };

    auto run_rows = [&](q8_soa_dequant_variant v, const std::vector<const void *> & srcs, void * dst, int64_t elems,
                        int64_t ne00, int64_t ne01) {
        auto ev = ggml_sycl_dequant_batch_to_fp16(q, GGML_TYPE_Q8_0, GGML_LAYOUT_SOA, srcs.data(), srcs.size(),
                                                  static_cast<sycl::half *>(dst), elems, ne00, ne01, {}, v);
        require(ev.has_value(), "the batched Q8_0 SOA dequant refused the launch");
        return *ev;
    };
    // One row of the whole expert, for the scale-pattern parity and the timing.
    auto run = [&](q8_soa_dequant_variant v, const std::vector<const void *> & srcs, void * dst, const shape & s) {
        return run_rows(v, srcs, dst, static_cast<int64_t>(s.elems), static_cast<int64_t>(s.elems), 1);
    };

    // Parity on every shape, on the aligned layout and on a layout 2 bytes off.
    std::vector<bool> scale_seen(65536, false);
    for (const shape & s : k_shapes) {
        const size_t wbytes = s.elems + s.elems / 16;
        const size_t stride = round16(wbytes);
        std::vector<uint8_t> host(s.n_experts * stride + 64, 0);
        for (size_t e = 0; e < s.n_experts; ++e) {
            uint8_t * base = host.data() + e * stride;
            for (size_t i = 0; i < s.elems; ++i) {
                base[i] = static_cast<uint8_t>(rng());
            }
            for (size_t b = 0; b < s.elems / 32; ++b) {
                const uint16_t bits = static_cast<uint16_t>((b * 7919 + e * 31 + 13) & 0xffff);  // every pattern recurs
                std::memcpy(base + s.elems + b * 2, &bits, 2);
            }
        }
        // The large shapes reach every pattern by themselves. A tail shape has few blocks, so every second one gets a
        // special scale; the others keep their ordinary one.
        const uint16_t special[] = { 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x7bff, 0x7c00, 0xfc00, 0x7e00, 0xfe01 };
        for (size_t e = 0; e < s.n_experts && !s.timed; ++e) {
            for (size_t b = 0; b < s.elems / 32; b += 2) {
                std::memcpy(host.data() + e * stride + s.elems + b * 2, &special[(b / 2 + e) % 10], 2);
            }
        }
        for (size_t e = 0; e < s.n_experts; ++e) {
            for (size_t b = 0; b < s.elems / 32; ++b) {
                uint16_t bits;
                std::memcpy(&bits, host.data() + e * stride + s.elems + b * 2, 2);
                scale_seen[bits] = true;
            }
        }
        for (const bool aligned : { true, false }) {
            const size_t off      = aligned ? 0 : 2;
            const size_t src_size = host.size() + 16;
            auto         src_h    = alloc_dev(src_size);
            const size_t out_n    = s.n_experts * s.elems;
            auto         ref_h    = alloc_dev(out_n * 2 + 64);
            auto         var_h    = alloc_dev(out_n * 2 + 64);
            upload(src_h, host.data(), host.size()).wait_and_throw();
            auto * src_base = static_cast<uint8_t *>(src_h.resolve(device).ptr);
            // An expert's plane at e * stride + off: moving it by 2 bytes keeps its scales readable and its address off.
            std::vector<const void *> srcs(s.n_experts);
            std::vector<uint8_t>      moved(host.size() + 16, 0);
            std::memcpy(moved.data() + off, host.data(), host.size());
            if (off != 0) {
                upload(src_h, moved.data(), moved.size()).wait_and_throw();
            }
            for (size_t e = 0; e < s.n_experts; ++e) {
                srcs[e] = src_base + e * stride + off;
            }
            auto * ref_dst = static_cast<uint8_t *>(ref_h.resolve(device).ptr) + (aligned ? 0 : 8);
            auto * var_dst = static_cast<uint8_t *>(var_h.resolve(device).ptr) + (aligned ? 0 : 8);
            const size_t         dst_off = aligned ? 0 : 8;
            std::vector<uint8_t> ref_buf(out_n * 2 + 64), var_buf(out_n * 2 + 64);
            ggml_sycl::mem_fill_async(ref_h, 0, out_n * 2 + 64, q).wait_and_throw();
            run(q8_soa_dequant_variant::reference, srcs, ref_dst, s).wait_and_throw();
            download(ref_buf.data(), ref_h, ref_buf.size());
            for (int vi = 1; vi < n_var; ++vi) {
                const auto v      = static_cast<q8_soa_dequant_variant>(vi);
                const auto shp    = ggml_sycl::q8_soa_variant_shape_of(v);
                const bool usable = ggml_sycl::q8_soa_dequant_variant_usable(
                    v, srcs.data(), s.n_experts, var_dst, static_cast<int64_t>(s.elems), mask);
                const bool sg_ok  = (mask & ggml_sycl::q8_soa_sub_group_bit(shp.sub_group)) != 0;
                // The aligned layout must admit every variant the device's sub-group sizes allow; the misaligned one none.
                const bool want = aligned && sg_ok;
                if (usable != want) {
                    std::fprintf(stderr, "FAIL: %s %s: the host check %s the launch\n", s.name, shp.name,
                                 usable ? "admitted" : "refused");
                    ok = false;
                    continue;
                }
                ggml_sycl::mem_fill_async(var_h, 0x5a, out_n * 2 + 64, q).wait_and_throw();
                run(v, srcs, var_dst, s).wait_and_throw();
                download(var_buf.data(), var_h, var_buf.size());
                const bool same = std::memcmp(ref_buf.data() + dst_off, var_buf.data() + dst_off, out_n * 2) == 0;
                // The bytes around the output still hold the fill: nothing was written outside it.
                const auto is_fill = [](uint8_t b) { return b == 0x5a; };
                const bool inside  = std::all_of(var_buf.begin(), var_buf.begin() + dst_off, is_fill) &&
                                    std::all_of(var_buf.begin() + dst_off + out_n * 2, var_buf.end(), is_fill);
                std::fprintf(stderr, "%s: %s %s %s %s%s\n", same && inside ? "PASS" : "FAIL", s.name,
                             aligned ? "aligned" : "off2", shp.name, usable ? "variant" : "fallback",
                             inside ? "" : " (wrote outside its output)");
                ok &= same && inside;
            }
        }
    }
    const auto n_seen = std::count(scale_seen.begin(), scale_seen.end(), true);
    std::fprintf(stderr, "parity covered %td of 65536 scale patterns\n", n_seen);
    require(n_seen == 65536, "the parity shapes do not cover every scale pattern");
    if (!ok) {
        std::fprintf(stderr, "FAIL: a variant differs from the reference or the host check misjudged a layout\n");
        return false;
    }

    if (!check_dequant_variant_rows(q, device, mask, alloc_dev, upload, download, run_rows)) {
        std::fprintf(stderr, "FAIL: a kernel gives a block another block's scale when an expert has several rows\n");
        return false;
    }

    // Timing.
    struct arm_time {
        std::vector<double> lo, hi;
    };
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const int n_arms = n_var + 2;  // the variants (0 = reference), a plain copy, a read-only pass
    std::vector<std::vector<double>> ratio(n_var);
    for (const shape & s : k_shapes) {
        if (!s.timed) {
            continue;
        }
        const size_t wbytes = s.elems + s.elems / 16;
        const size_t stride = round16(wbytes);
        std::vector<uint8_t> host(s.n_experts * stride, 0);
        for (auto & b : host) {
            b = static_cast<uint8_t>(rng());
        }
        for (size_t e = 0; e < s.n_experts; ++e) {
            const uint16_t one = 0x3000;
            for (size_t b = 0; b < s.elems / 32; ++b) {
                std::memcpy(host.data() + e * stride + s.elems + b * 2, &one, 2);
            }
        }
        const size_t out_bytes = s.n_experts * s.elems * 2;
        auto         src_h     = alloc_dev(host.size());
        auto         dst_h     = alloc_dev(out_bytes);
        auto         cpy_h     = alloc_dev(out_bytes);
        auto         sink_h    = alloc_dev(64);
        upload(src_h, host.data(), host.size()).wait_and_throw();
        const auto * src_base = static_cast<const uint8_t *>(src_h.resolve(device).ptr);
        auto *       dst      = dst_h.resolve(device).ptr;
        auto *       sink     = static_cast<uint32_t *>(sink_h.resolve(device).ptr);
        std::vector<const void *> srcs(s.n_experts);
        for (size_t e = 0; e < s.n_experts; ++e) {
            srcs[e] = src_base + e * stride;
        }
        const size_t quant_vec = s.n_experts * stride / 16;
        auto         rep       = [&](int arm) {
            if (arm < n_var) {
                run(static_cast<q8_soa_dequant_variant>(arm), srcs, dst, s);
            } else if (arm == n_var) {
                ggml_sycl::mem_copy_async(cpy_h, dst_h, out_bytes, q);
            } else {
                const auto * words = reinterpret_cast<const sycl::vec<uint32_t, 4> *>(src_base);
                q.parallel_for(sycl::range<1>(quant_vec), [=](sycl::id<1> i) {
                    const auto w = words[i[0]];
                    if ((w[0] ^ w[1] ^ w[2] ^ w[3]) == 0x12345678u) {
                        *sink = 1;
                    }
                });
            }
        };
        std::vector<arm_time> times(n_arms);
        for (int arm = 0; arm < n_arms; ++arm) {
            if (arm >= 1 && arm < n_var) {
                const auto shp = ggml_sycl::q8_soa_variant_shape_of(static_cast<q8_soa_dequant_variant>(arm));
                if ((mask & ggml_sycl::q8_soa_sub_group_bit(shp.sub_group)) == 0) {
                    continue;
                }
            }
            rep(arm);
        }
        q.wait_and_throw();
        for (size_t t = 0; t < k_trials; ++t) {
            for (int k = 0; k < n_arms; ++k) {
                const int arm = static_cast<int>((k + t) % n_arms);  // rotate the order per trial
                if (arm >= 1 && arm < n_var) {
                    const auto shp = ggml_sycl::q8_soa_variant_shape_of(static_cast<q8_soa_dequant_variant>(arm));
                    if ((mask & ggml_sycl::q8_soa_sub_group_bit(shp.sub_group)) == 0) {
                        continue;
                    }
                }
                for (const size_t reps : { k_reps_lo, k_reps_hi }) {
                    q.wait_and_throw();
                    const auto t0 = clock::now();
                    for (size_t r = 0; r < reps; ++r) {
                        rep(arm);
                    }
                    q.wait_and_throw();
                    (reps == k_reps_lo ? times[arm].lo : times[arm].hi).push_back(ms(clock::now() - t0).count());
                }
            }
        }
        std::vector<double> service(n_arms, -1.0);
        for (int arm = 0; arm < n_arms; ++arm) {
            if (times[arm].lo.empty()) {
                continue;
            }
            service[arm] = (median(times[arm].hi) - median(times[arm].lo)) / static_cast<double>(k_reps_hi - k_reps_lo);
        }
        require(service[0] > 0, "the reference's slope is not positive");
        const double moved_gb = static_cast<double>(s.n_experts * (wbytes + s.elems * 2)) / 1e9;
        std::fprintf(stderr, "SHAPE %s: %zu experts x %zu weights, %.1f MB moved per launch (read %zu B + write %zu B per weight set)\n",
                     s.name, s.n_experts, s.elems, moved_gb * 1e3, wbytes, s.elems * 2);
        for (int arm = 0; arm < n_arms; ++arm) {
            if (service[arm] <= 0) {
                std::fprintf(stderr, "  %-14s no time (sub-group size missing, or the slope is not positive)\n",
                             arm < n_var ?
                                 ggml_sycl::q8_soa_variant_shape_of(static_cast<q8_soa_dequant_variant>(arm)).name :
                             arm == n_var ? "device-copy" :
                                            "read-only");
                continue;
            }
            const char * name = arm < n_var ? ggml_sycl::q8_soa_variant_shape_of(static_cast<q8_soa_dequant_variant>(arm)).name :
                                arm == n_var ? "device-copy" :
                                               "read-only";
            const double bytes = arm < n_var ? moved_gb * 1e9 : arm == n_var ? 2.0 * out_bytes : static_cast<double>(s.n_experts * stride);
            std::fprintf(stderr, "  %-14s %8.3f ms  %7.1f GB/s\n", name, service[arm], bytes / (service[arm] * 1e6));
            if (arm < n_var && arm > 0) {
                ratio[arm].push_back(service[arm] / service[0]);
                std::fprintf(stderr, "    ratio to reference %.3f\n", ratio[arm].back());
            }
        }
    }
    int    best       = -1;
    double best_worst = 1e9;
    size_t n_timed    = 0;
    for (const shape & s : k_shapes) {
        n_timed += s.timed;
    }
    for (int arm = 1; arm < n_var; ++arm) {
        if (ratio[arm].size() != n_timed) {
            continue;
        }
        const double worst = *std::max_element(ratio[arm].begin(), ratio[arm].end());
        if (worst <= k_win_ratio && worst < best_worst) {
            best       = arm;
            best_worst = worst;
        }
    }
    const double elapsed = ms(clock::now() - begin).count() / 1e3;
    if (best > 0) {
        std::fprintf(stderr, "VERDICT: adopt %s (worst-shape time %.3f of the reference, rule: at most %.2f on every shape); production constant is %s; %.1f s\n",
                     ggml_sycl::q8_soa_variant_shape_of(static_cast<q8_soa_dequant_variant>(best)).name, best_worst,
                     k_win_ratio,
                     ggml_sycl::q8_soa_variant_shape_of(ggml_sycl::k_q8_soa_dequant_variant).name, elapsed);
    } else {
        std::fprintf(stderr, "VERDICT: keep (no variant is at most %.2f of the reference on every shape); production constant is %s; %.1f s\n",
                     k_win_ratio, ggml_sycl::q8_soa_variant_shape_of(ggml_sycl::k_q8_soa_dequant_variant).name, elapsed);
    }
    const int prod = static_cast<int>(ggml_sycl::k_q8_soa_dequant_variant);
    if (prod != 0 &&
        (ratio[prod].size() != n_timed || *std::max_element(ratio[prod].begin(), ratio[prod].end()) > k_win_ratio)) {
        std::fprintf(stderr, "FAIL: the production kernel is not faster than the reference on every shape\n");
        return false;
    }
    return true;
}
