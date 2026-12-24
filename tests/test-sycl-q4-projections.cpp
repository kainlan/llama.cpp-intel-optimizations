// Exercise the production grouped MMVQ kernel with changing activations and guarded output slices.
#include "ggml-alloc.h"
#include "ggml-sycl/gpu-arch.hpp"
#include "ggml-sycl/mmvq.hpp"
#include "ggml-sycl/sycl-q4-norm-pack.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

static void check(sycl::queue & q, int count, int width = 6656) {
    const int     blocks = width / QK_K;
    constexpr int guard  = 16;
    const int     rows[] = { count == 1 ? 6656 : count == 2 ? 19968 : 4096, count == 2 ? 19968 : 256, 256, 4096 };
    int           total  = 0;
    for (int j = 0; j < count; ++j) {
        total += rows[j];
    }

    std::vector<block_q4_K> weights(total * blocks);
    std::vector<block_q8_1> activation(blocks * QK_K / QK8_1);
    std::vector<float>      output(total + (count + 1) * guard);
    const auto              release = [&](void * p) {
        sycl::free(p, q);
    };
    std::unique_ptr<block_q4_K, decltype(release)> x(sycl::malloc_device<block_q4_K>(weights.size(), q), release);
    std::unique_ptr<block_q8_1, decltype(release)> y(sycl::malloc_device<block_q8_1>(activation.size(), q), release);
    std::unique_ptr<float, decltype(release)>      dst(sycl::malloc_device<float>(output.size(), q), release);
    if (!x || !y || !dst) {
        throw std::bad_alloc();
    }

    // Exact integer dots. Include a nonzero minimum on the first group for O and down.
    ggml_sycl_q4_projection slices[4];
    int                     offset = 0;
    for (int j = 0; j < count; ++j) {
        slices[j] = { x.get() + offset * blocks, dst.get() + offset + (j + 1) * guard, rows[j] };
        for (int r = 0; r < rows[j]; ++r) {
            for (int b = 0; b < blocks; ++b) {
                auto & w = weights[(offset + r) * blocks + b];
                w.dm     = sycl::half2(1, count == 1 ? 1 : 0);
                std::memset(w.scales, 0, sizeof(w.scales));
                w.scales[0] = w.scales[1] = w.scales[4] = 1;
                std::memset(w.qs, 0, sizeof(w.qs));
                w.qs[0] = uint8_t(((j + 1) << 4) | (r % 15 + 1));
            }
        }
        offset += rows[j];
    }
    q.copy(weights.data(), x.get(), weights.size()).wait_and_throw();
    sycl_ex::command_graph graph(q, { sycl_ex::property::graph::assume_buffer_outlives_graph{} });
    graph.begin_recording(q);
    ggml_sycl_mmvq_q4_projections(q, y.get(), blocks, slices, count);
    graph.end_recording(q);
    auto exec = graph.finalize();
    for (int value : { 3, -7 }) {
        for (auto & a : activation) {
            a.ds = sycl::half2(1, value * QK8_1);
            std::memset(a.qs, value, sizeof(a.qs));
        }
        q.copy(activation.data(), y.get(), activation.size());
        q.fill(dst.get(), -123456.f, output.size());
        q.ext_oneapi_graph(exec);
        q.copy(dst.get(), output.data(), output.size()).wait_and_throw();
        size_t i = 0;
        for (int j = 0; j <= count; ++j) {
            for (int g = 0; g < guard; ++g) {
                if (output[i++] != -123456.f) {
                    throw std::runtime_error("overwritten output guard");
                }
            }
            if (j == count) {
                break;
            }
            for (int r = 0; r < rows[j]; ++r) {
                if (output[i++] != blocks * value * (r % 15 + 1 + j + 1 - (count == 1 ? 32 : 0))) {
                    throw std::runtime_error("incorrect or stale projection");
                }
            }
        }
    }
    if (count == 1 && blocks != 78) {
        return;
    }

    // Distinguish the four accumulators and all three down tail additions.
    // For siblings, compare the lane planes against the ordinary Q8_1 replay.
    const bool                                           planes = count > 1;
    std::unique_ptr<ggml_sycl_q4_rhs, decltype(release)> storage(
        planes ? sycl::malloc_device<ggml_sycl_q4_rhs>(blocks + 2, q) : nullptr, release);
    if (planes && !storage) {
        throw std::bad_alloc();
    }
    sycl_ex::command_graph packed(q, { sycl_ex::property::graph::assume_buffer_outlives_graph{} });
    if (planes) {
        auto * rhs = storage.get() + 1;
        auto * src = y.get();
        packed.begin_recording(q);
        q.parallel_for(sycl::nd_range<1>(width, 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int block = it.get_group_linear_id();
            ggml_sycl_q4_pack_rhs(it.get_sub_group(), rhs, block, src[block].qs[it.get_local_linear_id()],
                                  src[block].ds[0]);
        });
        ggml_sycl_mmvq_q4_projections(q, src, blocks, slices, count, rhs);
        packed.end_recording(q);
    }
    auto     candidate = planes ? packed.finalize() : exec;
    uint32_t state     = 42;
    auto     next      = [&] {
        state = state * 1664525u + 1013904223u;
        return state >> 16;
    };
    for (auto & w : weights) {
        w.dm = sycl::half2(float(next()) / 65536.f, float(next()) / 65536.f);
        for (auto & scale : w.scales) {
            scale = uint8_t(next());
        }
        for (auto & code : w.qs) {
            code = uint8_t(next());
        }
    }
    q.copy(weights.data(), x.get(), weights.size());
    std::vector<float> reference(output.size());
    for (int pass = 0; pass < 2; ++pass) {
        for (auto & a : activation) {
            int sum = 0;
            for (auto & code : a.qs) {
                code = int(next() % 255) - 127;
                sum += code;
            }
            const float d = float(next()) / 65536.f;
            a.ds          = sycl::half2(d, d * sum);
        }
        q.copy(activation.data(), y.get(), activation.size());
        q.fill(dst.get(), -123456.f, output.size());
        if (planes) {
            q.ext_oneapi_graph(exec);
            q.memset(storage.get(), 0xa5, (blocks + 2) * sizeof(ggml_sycl_q4_rhs));
        } else {
            for (int base : { 0, total / 2 }) {
                const ggml_sycl_q4_projection part{ x.get() + base * blocks, dst.get() + guard + base, total / 2 };
                ggml_sycl_mmvq_q4_projections(q, y.get(), blocks, &part, 1);
            }
        }
        q.copy(dst.get(), reference.data(), reference.size());
        for (int j = 0; j < count; ++j) {
            q.fill(slices[j].dst, 123456.f, rows[j]);
        }
        q.ext_oneapi_graph(candidate);
        q.copy(dst.get(), output.data(), output.size()).wait_and_throw();
        if (std::memcmp(reference.data(), output.data(), output.size() * sizeof(float))) {
            throw std::runtime_error("projection changed lane arithmetic or guards");
        }
        if (planes) {
            std::vector<ggml_sycl_q4_rhs> got(blocks + 2), expected(blocks + 2);
            q.copy(storage.get(), got.data(), got.size()).wait_and_throw();
            std::memset(expected.data(), 0xa5, expected.size() * sizeof(expected[0]));
            for (int b = 0; b < blocks; ++b) {
                auto & p = expected[b + 1].plane;
                for (int lane = 0; lane < 16; ++lane) {
                    for (int side = 0; side < 2; ++side) {
                        const auto & a   = activation[8 * b + 2 * (lane / 4) + side];
                        int          sum = 0;
                        for (int word = 0; word < 2; ++word) {
                            const int8_t * src = a.qs + 16 * word + 4 * (lane % 4);
                            std::memcpy(&p[2 * side + word][lane], src, 4);
                            sum += src[0] + src[1] + src[2] + src[3];
                        }
                        p[4 + side][lane] = sycl::bit_cast<uint16_t>(sycl::half(a.ds[0])) | (uint32_t(sum) << 16);
                    }
                }
            }
            if (std::memcmp(got.data(), expected.data(), got.size() * sizeof(got[0]))) {
                throw std::runtime_error("incorrect lane words, scale, signed sum or guards");
            }
        }
    }
}

namespace ggml_sycl {
uint64_t test_backend_graph_replay_count(ggml_backend_t backend);
void     test_stage_decode_input(ggml_backend_t backend, const ggml_tensor * input);
uint64_t test_decode_graph_key(ggml_backend_t backend, const ggml_cgraph * graph, uint64_t & structure);
}  // namespace ggml_sycl

// A projection keeps the same input slice when a preceding normalization is rebound.
// The old graph still reads the old scale unless the key covers the producer's bindings.
static void check_norm_bindings(ggml_backend_t backend,
                                ggml_cgraph *  graph,
                                ggml_tensor *  x,
                                ggml_tensor *  scale,
                                ggml_tensor *  alternate,
                                ggml_tensor *  mul,
                                ggml_tensor *  out,
                                ggml_tensor *  late) {
    const int          k = int(x->ne[0]);
    std::vector<float> values(k, -1.f);
    ggml_backend_tensor_set(alternate, values.data(), 0, ggml_nbytes(alternate));
    std::fill(values.begin(), values.end(), 1.f);
    ggml_backend_tensor_set(scale, values.data(), 0, ggml_nbytes(scale));
    out->src[1]        = mul;
    uint64_t previous  = 0;
    uint64_t structure = 0;
    for (int pass = 0; pass < 2; ++pass) {
        mul->src[1] = pass ? alternate : scale;
        ggml_graph_clear(graph);
        ggml_build_forward_expand(graph, out);
        uint64_t   shape = 0;
        const auto key   = ggml_sycl::test_decode_graph_key(backend, graph, shape);
        GGML_ASSERT(graph->n_nodes == 10 && graph->n_leafs == 4);
        const auto before = ggml_sycl::test_backend_graph_replay_count(backend);
        for (int step = 0; step < 5; ++step) {
            // Require fresh intermediates and a fresh write to every output row on replay.
            std::fill(values.begin(), values.end(), step % 2 ? -1.f : 1.f);
            ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
            std::fill(values.begin(), values.end(), 0.f);
            ggml_backend_tensor_set(out, values.data(), 0, ggml_nbytes(out));
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
            const bool negative = (step % 2) != pass;
            const bool correct  = std::all_of(values.begin(), values.begin() + out->ne[0], [negative](float v) {
                return negative ? v < -25.f && v > -27.f : v > 25.f && v < 27.f;
            });
            if (!correct || (pass && (shape != structure || key == previous))) {
                std::fprintf(stderr, "norm rebind pass=%d step=%d first=%g stale_key=%d\n", pass, step, values[0],
                             int(key == previous));
                throw std::runtime_error("stale projection input");
            }
        }
        GGML_ASSERT(ggml_sycl::test_backend_graph_replay_count(backend) > before);
        previous  = key;
        structure = shape;
    }

    // The scheduler's view borrows the parent graph's use counts. A new consumer
    // outside the split requires the RMS output even with identical bindings.
    auto split = ggml_graph_view(graph, 0, graph->n_nodes);
    GGML_ASSERT(ggml_can_fuse_subgraph(&split, 7, { GGML_OP_RMS_NORM, GGML_OP_MUL }, { 8 }));
    const auto fused = ggml_sycl::test_decode_graph_key(backend, &split, structure);
    ggml_build_forward_expand(graph, late);
    GGML_ASSERT(!ggml_can_fuse_subgraph(&split, 7, { GGML_OP_RMS_NORM, GGML_OP_MUL }, { 8 }));
    uint64_t   shape = 0;
    const auto live  = ggml_sycl::test_decode_graph_key(backend, &split, shape);
    if (shape != structure || live == fused) {
        throw std::runtime_error("stale split liveness key");
    }
}

// Exercise equal-shape rebinding separately from arithmetic: the cast, position, per-head scale and
// row index can all move while the projections retain exactly the same bindings.
static void check_head_keys(ggml_backend_t backend) {
    auto * ctx = ggml_init({ 24 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true });
    GGML_ASSERT(ctx);
    auto * graph       = ggml_new_graph_custom(ctx, 16, false);
    auto * q           = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 32);
    auto * rms         = ggml_rms_norm(ctx, q, 1e-5f);
    auto * scale       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
    auto * mul         = ggml_mul(ctx, rms, scale);
    auto * pos         = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    auto * rope        = ggml_rope(ctx, mul, pos, 128, GGML_ROPE_TYPE_NORMAL);
    auto * cast        = ggml_cast(ctx, rope, GGML_TYPE_F16);
    auto * other_cast  = ggml_cast(ctx, rope, GGML_TYPE_F16);
    auto * row         = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    auto * cache       = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 4);
    auto * index       = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    auto * store       = ggml_set_rows(ctx, cache, row, index);
    auto * other_index = ggml_dup_tensor(ctx, index);
    auto * other_pos   = ggml_dup_tensor(ctx, pos);
    auto * other_scale = ggml_dup_tensor(ctx, scale);
    auto * late        = ggml_add(ctx, rms, q);
    auto * buffer      = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_sycl_buffer_type(0));
    GGML_ASSERT(buffer);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    auto build = [&](ggml_tensor * dst) {
        ggml_graph_clear(graph);
        ggml_build_forward_expand(graph, dst);
        ggml_build_forward_expand(graph, store);
    };
    build(cast);
    uint64_t   structure = 0;
    const auto key       = ggml_sycl::test_decode_graph_key(backend, graph, structure);
    for (int i = 0; i < 4; ++i) {
        mul->src[1]   = i == 0 ? other_scale : scale;
        rope->src[1]  = i == 1 ? other_pos : pos;
        store->src[1] = i == 2 ? other_index : index;
        build(i == 3 ? other_cast : cast);
        uint64_t   shape   = 0;
        const auto changed = ggml_sycl::test_decode_graph_key(backend, graph, shape);
        GGML_ASSERT(shape == structure && changed != key);
    }
    build(cast);
    auto       split  = ggml_graph_view(graph, 0, graph->n_nodes);
    uint64_t   shape  = 0;
    const auto before = ggml_sycl::test_decode_graph_key(backend, &split, structure);
    ggml_build_forward_expand(graph, late);
    const auto after = ggml_sycl::test_decode_graph_key(backend, &split, shape);
    GGML_ASSERT(before != after && shape == structure);

    // CPU buffers have no SYCL owner. Name and shape stay fixed while staging switches
    // from one device copy to another. Refreshing the same copy must not cause a miss.
    auto * host = ggml_init({ 4 * ggml_tensor_overhead(), nullptr, true });
    GGML_ASSERT(host);
    ggml_tensor * positions[] = { ggml_dup_tensor(host, pos), ggml_dup_tensor(host, pos) };
    ggml_tensor * indices[]   = { ggml_dup_tensor(host, index), ggml_dup_tensor(host, index) };
    auto *        cpu         = ggml_backend_alloc_ctx_tensors_from_buft(host, ggml_backend_cpu_buffer_type());
    GGML_ASSERT(cpu);
    for (auto * t : { positions[0], positions[1], indices[0], indices[1] }) {
        ggml_set_name(t, t->type == GGML_TYPE_I32 ? "positions" : "indices");
        ggml_set_input(t);
        std::memset(t->data, 0, ggml_nbytes(t));
        ggml_sycl::test_stage_decode_input(backend, t);
    }
    auto staged_key = [&](int p, int i) {
        rope->src[1]  = positions[p];
        store->src[1] = indices[i];
        build(cast);
        return ggml_sycl::test_decode_graph_key(backend, graph, shape);
    };
    const auto staged = staged_key(0, 0);
    structure         = shape;
    GGML_ASSERT(staged_key(1, 0) != staged && shape == structure);
    GGML_ASSERT(staged_key(0, 1) != staged && shape == structure);
    *static_cast<int64_t *>(indices[0]->data) = 2;
    ggml_sycl::test_stage_decode_input(backend, indices[0]);
    GGML_ASSERT(staged_key(0, 0) == staged && shape == structure);
    ggml_backend_buffer_free(cpu);
    ggml_free(host);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

// The kernel test above submits one executable directly. Exercise the backend's choice of executable
// too: keep all slices live, swap equally shaped K/V weights and move only V's destination.
// Then append the attention gate and rebind only that fourth destination.
static void check_bindings(bool pinned, std::vector<block_q4_K> (&uploads)[4]) {
    constexpr int k       = 6656;
    constexpr int n       = 256;
    auto *        weights = ggml_init({ 4 * ggml_tensor_overhead(), nullptr, true });
    auto * ctx     = ggml_init({ 26 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true });
    auto * backend = ggml_backend_sycl_init(0);
    GGML_ASSERT(weights && ctx && backend);
    auto * x     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    auto * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    ggml_set_input(x);
    ggml_set_input(scale);
    // Seven identity multiplies plus Q/K/V reach the default ten-node recording threshold.
    auto * act = x;
    for (int i = 0; i < 7; ++i) {
        act = ggml_mul(ctx, act, scale);
    }
    // Keep both norm scales separate from the seven multiplies: changing the leaf count
    // would force a structural miss even if the binding were ignored.
    auto * norm_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    auto * alternate  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    ggml_set_input(norm_scale);
    ggml_set_input(alternate);
    auto *        sigmoid    = ggml_sigmoid(ctx, norm_scale);
    auto *        glu        = ggml_swiglu_split(ctx, norm_scale, x);
    auto *        normalized = ggml_mul(ctx, ggml_rms_norm(ctx, act, 1e-5f), norm_scale);
    auto *        late       = ggml_add(ctx, normalized->src[0], x);
    ggml_tensor * w[4];
    ggml_tensor * out[6];
    const char *  names[] = { "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
                              "blk.0.attn_gate.weight" };
    for (int j = 0; j < 4; ++j) {
        w[j] = ggml_new_tensor_2d(weights, GGML_TYPE_Q4_K, k, j == 0 || j == 3 ? 4096 : n);
        ggml_set_name(w[j], names[j]);
        out[j] = ggml_mul_mat(ctx, w[j], act);
    }
    out[4]            = ggml_mul_mat(ctx, w[1], act);
    out[5]            = ggml_mul_mat(ctx, w[3], act);
    auto * graph      = ggml_new_graph_custom(ctx, 16, false);
    auto * buft       = ggml_backend_sycl_buffer_type(0);
    auto * weight_buf = pinned ? ggml_backend_sycl_host_buffer_type() : buft;
    auto * wb         = ggml_backend_alloc_ctx_tensors_from_buft(weights, weight_buf);
    auto * gb         = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    GGML_ASSERT(wb && gb && ggml_backend_buffer_is_host(wb) == pinned);
    std::fprintf(stderr, "Q4_K replay bindings: %s\n", ggml_backend_buffer_name(wb));
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(gb, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    for (int j = 0; j < 4; ++j) {
        std::vector<block_q4_K> host_blocks;
        auto &                  blocks = pinned ? host_blocks : uploads[j];
        blocks.resize(ggml_nelements(w[j]) / QK_K);
        std::memset(blocks.data(), 0, ggml_nbytes(w[j]));
        for (auto & b : blocks) {
            b.dm        = sycl::half2(1, 0);
            b.scales[0] = 1;
            b.qs[0]     = uint8_t(j + 1);
        }
        ggml_backend_tensor_set(w[j], blocks.data(), 0, ggml_nbytes(w[j]));
    }
    std::vector<float> values(k, 1.f);
    ggml_backend_tensor_set(scale, values.data(), 0, ggml_nbytes(scale));
    bool     ok        = true;
    uint64_t structure = 0;
    uint64_t previous  = 0;
    for (int stage = 0; stage < 5 && ok; ++stage) {
        if (stage == 1) {
            std::swap(out[1]->src[0], out[2]->src[0]);
        }
        // Build after the swap: otherwise the moved-output graph has a duplicate weight and one
        // fewer leaf, so a purely structural key would miss without checking the destination.
        ggml_graph_clear(graph);
        const int v    = stage >= 2 ? 4 : 2;
        const int gate = stage < 3 ? -1 : (stage == 3 ? 3 : 5);
        for (int j : { 0, 1, v, gate }) {
            if (j >= 0) {
                ggml_set_output(out[j]);
                ggml_build_forward_expand(graph, out[j]);
            }
        }
        GGML_ASSERT(graph->n_nodes == 10 + (gate >= 0) && graph->n_leafs == 5 + (gate >= 0));
        uint64_t   shape = 0;
        const auto key   = ggml_sycl::test_decode_graph_key(backend, graph, shape);
        // Only adding the gate changes the shape; every rebind must change the key.
        if (stage > 0 && ((shape != structure) != (stage == 3) || key == previous)) {
            std::fprintf(stderr, "stage=%d unexpected structure or stale binding key\n", stage);
            ok = false;
            break;
        }
        structure         = shape;
        previous          = key;
        // The unplanned pinned weights must stay on CPU even after the recording warmup.
        const auto before = ggml_sycl::test_backend_graph_replay_count(backend);
        for (int pass = 0; pass < 5 && ok; ++pass) {
            const int value = pass % 2 ? -127 : 127;
            std::fill(values.begin(), values.end(), float(value));
            ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
            std::fill(values.begin(), values.end(), -123456.f);
            for (int j = 0; j < 6; ++j) {
                ggml_backend_tensor_set(out[j], values.data(), 0, ggml_nbytes(out[j]));
            }
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            const auto replays = ggml_sycl::test_backend_graph_replay_count(backend) - before;
            if (((pinned || pass == 0) && replays != 0) || (!pinned && pass == 4 && replays == 0)) {
                std::fprintf(stderr, "stage=%d pass=%d unexpected replays=%llu\n", stage, pass,
                             (unsigned long long) replays);
                ok = false;
            }
            for (int j = 0; j < 6; ++j) {
                ggml_backend_tensor_get(out[j], values.data(), 0, ggml_nbytes(out[j]));
                const bool  unused   = j != 0 && j != 1 && j != v && j != gate;
                const int   factor   = 1 + int(std::find(w, w + 4, out[j]->src[0]) - w);
                const float expected = unused ? -123456.f : float(value * (k / QK_K) * factor);
                for (int i = 0; i < out[j]->ne[0]; ++i) {
                    if (values[i] != expected) {
                        std::fprintf(stderr, "stage=%d pass=%d output=%d row=%d got=%g expected=%g\n", stage, pass, j,
                                     i, values[i], expected);
                        ok = false;
                        break;
                    }
                }
            }
        }
    }
    if (ok && !pinned) {
        check_head_keys(backend);
        check_norm_bindings(backend, graph, x, norm_scale, alternate, normalized, out[0], late);
        // Ordinary launches also capture the gate, even at widths where grouping declines.
        for (auto * producer : { sigmoid, glu }) {
            ggml_graph_clear(graph);
            ggml_build_forward_expand(graph, producer);
            uint64_t   shape    = 0;
            const auto original = ggml_sycl::test_decode_graph_key(backend, graph, shape);
            for (int s = 0; s < (producer == glu ? 2 : 1); ++s) {
                auto * saved     = producer->src[s];
                producer->src[s] = alternate;
                ggml_graph_clear(graph);
                ggml_build_forward_expand(graph, producer);
                uint64_t   rebound_shape = 0;
                const auto rebound       = ggml_sycl::test_decode_graph_key(backend, graph, rebound_shape);
                GGML_ASSERT(rebound_shape == shape && rebound != original);
                producer->src[s] = saved;
            }
        }
    }
    ggml_backend_free(backend);
    ggml_backend_buffer_free(gb);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx);
    ggml_free(weights);
    if (!ok) {
        throw std::runtime_error("incorrect projection replay binding");
    }
}

int main() try {
    for (const auto & device : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (ggml_sycl::family_from_device(device) == ggml_sycl::sycl_gpu_family::ARC_BATTLEMAGE) {
            sycl::queue q(device, sycl::property::queue::in_order{});
            check(q, 1, 4096);
            check(q, 1, 19968);
            check(q, 2);
            check(q, 3);
            check(q, 4);
            std::vector<block_q4_K> uploads[4];
            check_bindings(false, uploads);
            // set_tensor borrows its source only during upload. Keep the bytes live but wrong so a
            // lookup by the previous model's names fails deterministically instead of reading freed memory.
            for (auto & blocks : uploads) {
                std::memset(blocks.data(), 0, blocks.size() * sizeof(block_q4_K));
            }
            check_bindings(true, uploads);
            std::puts("Q4_K projection replay: PASS");
            return 0;
        }
    }
    std::puts("SKIP: no Battlemage device");
    return 77;
} catch (const std::exception & e) {
    std::fprintf(stderr, "Q4_K projection replay failed: %s\n", e.what());
    return 1;
}
