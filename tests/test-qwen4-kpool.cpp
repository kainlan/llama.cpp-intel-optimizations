// Host only. Exercise the real scheduler copy cut and, separately, run the arithmetic on CPU.
#include "../src/models/qwen4-kpool.h"
#include "dummy-sched-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int width = 128;

static void check_split(bool pack, bool cut, bool reserve) {
    auto gpu                   = dummy_sched_backend::make(1 << 27);
    auto cpu                   = dummy_sched_backend::make(1 << 27);
    gpu->device.iface.get_type = [](ggml_backend_dev_t) {
        return GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    ggml_backend_t             backends[] = { &gpu->backend, &cpu->backend };
    ggml_backend_buffer_type_t types[]    = { &gpu->buffer_type, &cpu->buffer_type };
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(backends, types, 2, 64, false, false));
    int                        replans = 0;
    ggml_backend_sched_set_realloc_callback(
        sched.get(), [](ggml_backend_sched_t, ggml_cgraph *, bool, bool, void * p) { ++*static_cast<int *>(p); },
        &replans);
    size_t allocations = 0;
    for (int count : { 512, 129, 1, 130, 58 }) {
        const bool       expected = pack && count <= 129;
        ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
        auto *           graph = ggml_new_graph_custom(ctx.get(), 64, false);
        auto *           keys  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width, 4 * count);
        auto *           ids   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4 * count);
        auto *           rows  = ggml_get_rows(ctx.get(), keys, ids);
        auto *           mean  = qwen4_kpool_mean(ctx.get(), rows, 4, pack);
        ggml_build_forward_expand(graph, mean);
        // Pin only the two endpoints, not the intermediates whose placement we are testing.
        for (auto * t : { keys, ids, rows }) {
            ggml_backend_sched_set_tensor_backend(sched.get(), t, backends[cut ? 1 : 0]);
        }
        ggml_backend_sched_set_tensor_backend(sched.get(), mean, backends[0]);
        if (reserve && count == 512) {
            // A large regroup uses a reshape. Smaller batches may need an allocating CONT.
            GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
            allocations = gpu->requests.size() + cpu->requests.size();
            ggml_backend_sched_reset(sched.get());
            continue;
        }
        std::vector<ggml_tensor *> before;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            for (auto * src : node->src) {
                before.push_back(src);
            }
        }
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
        GGML_ASSERT(ggml_backend_sched_get_n_splits(sched.get()) == (cut ? 2 : 1));
        size_t inputs = 0, bytes = 0, index = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            for (auto * src : node->src) {
                auto * orig = before[index++];
                if (src != orig) {
                    GGML_ASSERT(expected ? orig == rows : orig->view_src == rows);
                    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), node) == backends[0]);
                    GGML_ASSERT(ggml_nbytes(orig) == ggml_nbytes(src));
                    ++inputs;
                    bytes += ggml_nbytes(src);
                }
            }
        }
        const size_t row  = width * sizeof(float);
        size_t       peak = 0, limit = 0;
        GGML_ASSERT(ggml_backend_sched_get_reserved_chunk_peaks(sched.get(), backends[0], &peak, 1, &limit) == 1);
        std::fprintf(stderr, "cut=%d pack=%d count=%d inputs=%zu bytes=%zu peak=%zu replans=%d\n", cut, pack, count,
                     inputs, bytes, peak, replans);
        GGML_ASSERT(peak > 0 && peak <= ggml_backend_sched_get_buffer_size(sched.get(), backends[0]));
        GGML_ASSERT(!reserve || allocations == gpu->requests.size() + cpu->requests.size());
        GGML_ASSERT(inputs == (cut ? (expected ? 1u : 4u) : 0u));
        GGML_ASSERT(bytes == (cut ? 4 * row * (expected ? count : 4 * count - 3) : 0u));
        ggml_backend_sched_reset(sched.get());
    }
}

// Pin the slice order too: swapping the first two operands can pass a numeric comparison.
static void check_layout(ggml_type type, int dim, int members, bool expected) {
    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    auto *           rows = ggml_new_tensor_2d(ctx.get(), type, dim, members * 58);
    auto *           mean = qwen4_kpool_mean(ctx.get(), rows, members, true);
    GGML_ASSERT(mean->op == GGML_OP_SCALE);
    auto * sum = mean->src[0];
    for (int i = members - 1; i >= 0; --i) {
        GGML_ASSERT(sum->op == (i ? GGML_OP_ADD : GGML_OP_CONT));
        auto * slice = sum->src[i ? 1 : 0];
        GGML_ASSERT(slice->op == GGML_OP_VIEW && slice->view_offs == i * rows->nb[1]);
        GGML_ASSERT(slice->nb[1] == members * rows->nb[1]);
        auto * groups = slice->src[0];
        GGML_ASSERT(groups->op == (expected ? GGML_OP_CONT : GGML_OP_RESHAPE) && groups->src[0] == rows);
        sum = sum->src[0];
    }
}

static void check_math(int count, int members) {
    ggml_context_ptr ctx(ggml_init({ 16 << 20, nullptr, false }));
    auto *           graph  = ggml_new_graph_custom(ctx.get(), 64, false);
    const int        n      = members * count;
    auto *           keys   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 2 * width, n);
    auto *           ids    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n);
    auto *           raw    = ggml_view_2d(ctx.get(), keys, width, n, keys->nb[1], 0);
    auto *           rows   = ggml_get_rows(ctx.get(), raw, ids);
    auto *           legacy = qwen4_kpool_mean(ctx.get(), rows, members, false);
    auto *           packed = qwen4_kpool_mean(ctx.get(), rows, members, true);
    ggml_build_forward_expand(graph, legacy);
    ggml_build_forward_expand(graph, packed);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < n; ++i) {
            static_cast<int32_t *>(ids->data)[i] = pass ? n - 1 - i : i;
            for (int j = 0; j < 2 * width; ++j) {
                const float values[] = { 32768.f, 0.0001f, -32768.f, float(i + pass + 1) };
                const float value    = j >= width ? -99.f : values[(i + j) % 4];
                static_cast<ggml_fp16_t *>(keys->data)[2 * width * i + j] = ggml_fp32_to_fp16(value);
            }
        }
        GGML_ASSERT(ggml_graph_compute_with_ctx(ctx.get(), graph, 2) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(std::memcmp(legacy->data, packed->data, ggml_nbytes(legacy)) == 0);
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < width; ++j) {
                float sum = 0;
                for (int k = 0; k < members; ++k) {
                    const int id = static_cast<int32_t *>(ids->data)[members * i + k];
                    sum += ggml_fp16_to_fp32(static_cast<ggml_fp16_t *>(keys->data)[2 * width * id + j]);
                }
                GGML_ASSERT(static_cast<float *>(packed->data)[width * i + j] == sum / members);
            }
        }
    }
}

int main() {
    for (bool pack : { false, true }) {
        check_split(pack, true, false);
        check_split(pack, false, true);
        check_split(pack, true, true);
    }
    for (int count : { 1, 58, 129, 130 }) {
        check_math(count, 4);
    }
    check_layout(GGML_TYPE_F32, width, 4, true);
    check_layout(GGML_TYPE_F32, width / 2, 4, false);
    check_layout(GGML_TYPE_F32, width, 2, false);
    check_layout(GGML_TYPE_F16, width, 4, false);
    check_math(58, 2);
    return 0;
}
