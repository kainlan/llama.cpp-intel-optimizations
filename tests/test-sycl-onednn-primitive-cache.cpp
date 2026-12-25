// Host test of the two contracts of DnnlPrimitiveCache (ggml-sycl/gemm.hpp, llama.cpp-3rgf), on oneDNN CPU engines:
// an entry a caller holds stays usable after another engine's call replaces it, a failed creation replaces nothing, and
// a creation failure is remembered only when it says that the descriptor cannot be built: by its status, or by being a
// runtime_error three times in a row. It submits no GPU work: ctest pins ONEAPI_DEVICE_SELECTOR=opencl:cpu.

#include "gemm.hpp"
#include "ggml.h"
#include "test-skip.h"  // LLAMA_TEST_EXIT_SKIP: the one definition of "77 means skip"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

// A 2 x 3 by 3 x 2 f32 matmul.
struct test_matmul {
    dnnl::memory::desc   a_md = dnnl::memory::desc({ 2, 3 }, dnnl::memory::data_type::f32, { 3, 1 });
    dnnl::memory::desc   b_md = dnnl::memory::desc({ 3, 2 }, dnnl::memory::data_type::f32, { 2, 1 });
    dnnl::memory::desc   c_md = dnnl::memory::desc({ 2, 2 }, dnnl::memory::data_type::f32, { 2, 1 });
    dnnl::primitive_attr attr;
    DnnlPrimitiveKey     key{};

    test_matmul() {
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        key.m = 2;
        key.n = 2;
        key.k = 3;
    }
};

static void execute_and_check(const DnnlCachedPrimitive & entry, const dnnl::engine & eng) {
    std::vector<float> a = { 1, 2, 3, 4, 5, 6 };
    std::vector<float> b = { 1, 0, 0, 1, 1, 1 };
    std::vector<float> c(4, 0.0f);

    dnnl::memory a_mem(entry.a_md, eng);
    dnnl::memory b_mem(entry.b_md, eng);
    dnnl::memory c_mem(entry.c_md, eng);
    dnnl::stream stream(eng);

    // map_data works whatever memory object the CPU engine's runtime gives a memory.
    float * map = a_mem.map_data<float>();
    std::copy(a.begin(), a.end(), map);
    a_mem.unmap_data(map);
    map = b_mem.map_data<float>();
    std::copy(b.begin(), b.end(), map);
    b_mem.unmap_data(map);

    std::unordered_map<int, dnnl::memory> args = {
        { DNNL_ARG_SRC,     a_mem },
        { DNNL_ARG_WEIGHTS, b_mem },
        { DNNL_ARG_DST,     c_mem },
    };
    if (entry.scratchpad_size > 0) {
        args.insert({ DNNL_ARG_SCRATCHPAD, dnnl::memory(entry.scratchpad_md, eng) });
    }
    entry.primitive.execute(stream, args);
    stream.wait();

    map = c_mem.map_data<float>();
    std::copy(map, map + 4, c.begin());
    c_mem.unmap_data(map);
    CHECK(c[0] == 4.0f && c[1] == 5.0f && c[2] == 10.0f && c[3] == 11.0f);
}

// Engine A holds an entry, engine B asks for the same key and replaces it, A's holder then uses what it holds.
static void test_held_entry_outlives_replacement(const dnnl::engine & eng_a, const dnnl::engine & eng_b) {
    DnnlPrimitiveCache cache;
    test_matmul        mm;

    const auto held = cache.get_or_create("test", mm.key, eng_a, mm.a_md, mm.b_md, mm.c_md, mm.attr);
    CHECK(held);
    const auto other = cache.get_or_create("test", mm.key, eng_b, mm.a_md, mm.b_md, mm.c_md, mm.attr);
    CHECK(other);
    CHECK(cache.size() == 1);
    CHECK(&*held != &*other);
    CHECK(held->engine == eng_a);
    CHECK(other->engine == eng_b);
    execute_and_check(*held, eng_a);

    // the same after the cache drops everything
    cache.clear();
    CHECK(other->engine == eng_b);
    execute_and_check(*other, eng_b);
}

static void test_status_decision() {
    CHECK(ggml_sycl_dnnl_status_is_unbuildable(dnnl_unimplemented));
    CHECK(ggml_sycl_dnnl_status_is_unbuildable(dnnl_invalid_arguments));

    CHECK(!ggml_sycl_dnnl_status_is_unbuildable(dnnl_success));
    CHECK(!ggml_sycl_dnnl_status_is_unbuildable(dnnl_out_of_memory));
    CHECK(!ggml_sycl_dnnl_status_is_unbuildable(dnnl_runtime_error));
    CHECK(!ggml_sycl_dnnl_status_is_unbuildable(dnnl_last_impl_reached));
    CHECK(!ggml_sycl_dnnl_status_is_unbuildable(dnnl_not_required));
    CHECK(!ggml_sycl_dnnl_status_is_unbuildable(dnnl_invalid_graph));
    CHECK(!ggml_sycl_dnnl_status_is_unbuildable(dnnl_invalid_graph_op));
    CHECK(!ggml_sycl_dnnl_status_is_unbuildable(dnnl_invalid_shape));
    CHECK(!ggml_sycl_dnnl_status_is_unbuildable(dnnl_invalid_data_type));
}

// Engine B's creation fails: engine A's entry is still the one the cache holds.
static void test_failed_replacement_keeps_the_entry(const dnnl::engine & eng_a, const dnnl::engine & eng_b) {
    DnnlPrimitiveCache cache;
    test_matmul        mm;
    const auto         held = cache.get_or_create("test", mm.key, eng_a, mm.a_md, mm.b_md, mm.c_md, mm.attr);
    CHECK(held);

    for (const dnnl_status_t status : { dnnl_out_of_memory, dnnl_runtime_error, dnnl_unimplemented }) {
        CHECK(!cache.get_or_create_with("test", mm.key, eng_b,
                                        [&]() -> DnnlCachedPrimitive { throw dnnl::error(status, "injected"); }));
        int        attempts = 0;
        const auto again    = cache.get_or_create_with("test", mm.key, eng_a, [&]() -> DnnlCachedPrimitive {
            ++attempts;
            throw dnnl::error(dnnl_out_of_memory, "injected");
        });
        CHECK(attempts == 0);
        CHECK(again && &*again == &*held);
        CHECK(cache.size() == 1);
    }
}

// One creation of the test's matmul that fails with `status`.
static void fail_once(DnnlPrimitiveCache & cache,
                      const test_matmul &  mm,
                      const dnnl::engine & eng,
                      dnnl_status_t        status) {
    CHECK(!cache.get_or_create_with("test", mm.key, eng,
                                    [&]() -> DnnlCachedPrimitive { throw dnnl::error(status, "injected"); }));
}

// A runtime_error may pass, or may be this shape's every time: three in a row are remembered.
static void test_repeated_runtime_error_is_remembered(const dnnl::engine & eng_a, const dnnl::engine & eng_b) {
    test_matmul mm;
    {
        DnnlPrimitiveCache cache;
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        // the count is per engine
        fail_once(cache, mm, eng_b, dnnl_runtime_error);
        fail_once(cache, mm, eng_b, dnnl_runtime_error);
        CHECK(!cache.creation_failed(mm.key, eng_a));
        CHECK(!cache.creation_failed(mm.key, eng_b));
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        CHECK(cache.creation_failed(mm.key, eng_a));
        CHECK(!cache.creation_failed(mm.key, eng_b));
        cache.clear();
        fail_once(cache, mm, eng_b, dnnl_runtime_error);
        CHECK(!cache.creation_failed(mm.key, eng_b));
    }
    {
        // a success resets the count; engine B then takes the entry, so that engine A creates again
        DnnlPrimitiveCache cache;
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        CHECK(cache.get_or_create("test", mm.key, eng_a, mm.a_md, mm.b_md, mm.c_md, mm.attr));
        CHECK(cache.get_or_create("test", mm.key, eng_b, mm.a_md, mm.b_md, mm.c_md, mm.attr));
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        CHECK(!cache.creation_failed(mm.key, eng_a));
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        CHECK(cache.creation_failed(mm.key, eng_a));
    }
    {
        // another failure breaks the row, and out_of_memory is never remembered however often it comes
        DnnlPrimitiveCache cache;
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        fail_once(cache, mm, eng_a, dnnl_out_of_memory);
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        fail_once(cache, mm, eng_a, dnnl_runtime_error);
        CHECK(!cache.creation_failed(mm.key, eng_a));
        for (int i = 0; i < 10; ++i) {
            fail_once(cache, mm, eng_a, dnnl_out_of_memory);
        }
        CHECK(!cache.creation_failed(mm.key, eng_a));
    }
}

static std::vector<std::string> g_warnings;

static void collect_warnings(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_WARN) {
        g_warnings.emplace_back(text);
    }
}

// One WARN per key and engine for a passing failure, however many keys fail, and it names the caller.
static void test_passing_failure_warns_once_per_key_and_engine(const dnnl::engine & eng_a, const dnnl::engine & eng_b) {
    DnnlPrimitiveCache cache;
    test_matmul        mm;
    auto               fail = []() -> DnnlCachedPrimitive {
        throw dnnl::error(dnnl_out_of_memory, "injected");
    };

    ggml_log_set(collect_warnings, nullptr);
    g_warnings.clear();
    for (int i = 0; i < 20; ++i) {
        mm.key.m = 100 + i;
        for (int again = 0; again < 3; ++again) {
            CHECK(!cache.get_or_create_with("bf16_expert", mm.key, eng_a, fail));
        }
    }
    CHECK(g_warnings.size() == 20);
    CHECK(g_warnings.front().find("bf16_expert") != std::string::npos);
    CHECK(!cache.get_or_create_with("f16_dot4", mm.key, eng_b, fail));
    CHECK(g_warnings.size() == 21);
    CHECK(g_warnings.back().find("f16_dot4") != std::string::npos);
    ggml_log_set(nullptr, nullptr);
}

// What the cache does with a failed creation, the creation itself injected.
static void test_transient_failure_is_not_remembered(const dnnl::engine & eng) {
    for (const dnnl_status_t status : { dnnl_out_of_memory, dnnl_runtime_error }) {
        DnnlPrimitiveCache cache;
        test_matmul        mm;
        int                attempts = 0;
        auto               fail     = [&]() -> DnnlCachedPrimitive {
            ++attempts;
            throw dnnl::error(status, "injected");
        };

        CHECK(!cache.get_or_create_with("test", mm.key, eng, fail));
        CHECK(!cache.creation_failed(mm.key, eng));
        CHECK(!cache.get_or_create_with("test", mm.key, eng, fail));
        CHECK(attempts == 2);
        // the next request after the condition has passed gets the primitive
        CHECK(cache.get_or_create("test", mm.key, eng, mm.a_md, mm.b_md, mm.c_md, mm.attr));
        CHECK(!cache.creation_failed(mm.key, eng));
    }
}

static void test_unbuildable_failure_is_remembered(const dnnl::engine & eng_a, const dnnl::engine & eng_b) {
    for (const dnnl_status_t status : { dnnl_unimplemented, dnnl_invalid_arguments }) {
        DnnlPrimitiveCache cache;
        test_matmul        mm;
        CHECK(!cache.get_or_create_with("test", mm.key, eng_a,
                                        [&]() -> DnnlCachedPrimitive { throw dnnl::error(status, "injected"); }));
        CHECK(cache.creation_failed(mm.key, eng_a));
        CHECK(!cache.creation_failed(mm.key, eng_b));
        cache.clear();
        CHECK(!cache.creation_failed(mm.key, eng_a));
    }

    // a descriptor oneDNN itself rejects: K of src and weights differ
    DnnlPrimitiveCache       cache;
    test_matmul              mm;
    const dnnl::memory::desc wrong_k({ 4, 2 }, dnnl::memory::data_type::f32, { 2, 1 });
    CHECK(!cache.get_or_create("test", mm.key, eng_a, mm.a_md, wrong_k, mm.c_md, mm.attr));
    CHECK(cache.creation_failed(mm.key, eng_a));
}

int main() {
    if (dnnl::engine::get_count(dnnl::engine::kind::cpu) == 0) {
        std::fprintf(stderr, "SKIP: no oneDNN CPU engine\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    // two engine objects of one device compare unequal, as two contexts' engines do
    const dnnl::engine eng_a(dnnl::engine::kind::cpu, 0);
    const dnnl::engine eng_b(dnnl::engine::kind::cpu, 0);
    CHECK(!(eng_a == eng_b));

    test_status_decision();
    test_held_entry_outlives_replacement(eng_a, eng_b);
    test_failed_replacement_keeps_the_entry(eng_a, eng_b);
    test_transient_failure_is_not_remembered(eng_a);
    test_repeated_runtime_error_is_remembered(eng_a, eng_b);
    test_passing_failure_warns_once_per_key_and_engine(eng_a, eng_b);
    test_unbuildable_failure_is_remembered(eng_a, eng_b);
    std::printf("PASS\n");
    return 0;
}
