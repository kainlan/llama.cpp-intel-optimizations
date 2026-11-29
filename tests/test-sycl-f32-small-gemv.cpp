#include "ggml-sycl/f32-small-gemv.hpp"

#undef NDEBUG
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

ggml_tensor make_f32_tensor(int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                            size_t nb0 = sizeof(float),
                            size_t nb1 = 0, size_t nb2 = 0, size_t nb3 = 0) {
    ggml_tensor t{};
    t.type  = GGML_TYPE_F32;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = ne3;
    t.nb[0] = nb0;
    t.nb[1] = nb1 ? nb1 : nb0 * static_cast<size_t>(ne0);
    t.nb[2] = nb2 ? nb2 : t.nb[1] * static_cast<size_t>(ne1);
    t.nb[3] = nb3 ? nb3 : t.nb[2] * static_cast<size_t>(ne2);
    return t;
}

void test_positive_admissibility_and_geometry() {
    // Inkling depth-mixing shapes: m = 1..5, 8, 16, k = 2304, ne11 = 1, single and batched
    for (int64_t m : { int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(5), int64_t(8), int64_t(16) }) {
        for (int64_t b2 : { int64_t(1), int64_t(3) }) {
            for (int64_t b3 : { int64_t(1), int64_t(2) }) {
                const ggml_tensor src0 = make_f32_tensor(2304, m, b2, b3);
                const ggml_tensor src1 = make_f32_tensor(2304, 1, b2, b3);
                const ggml_tensor dst  = make_f32_tensor(m, 1, b2, b3);
                ggml_sycl_f32_small_gemv_geom geom{};
                assert(ggml_sycl_mul_mat_f32_small_gemv_admits(&src0, &src1, &dst, &geom));
                assert(geom.ne00 == 2304);
                assert(geom.ne01 == m);
                assert(geom.ne12 == b2);
                assert(geom.ne13 == b3);
                assert(geom.sa1 == 2304);
                assert(geom.sa2 == 2304 * m);
                assert(geom.sa3 == 2304 * m * b2);
                assert(geom.sb2 == 2304);
                assert(geom.sb3 == 2304 * b2);
                assert(geom.sd2 == m);
                assert(geom.sd3 == m * b2);
                assert(geom.total_outputs == m * b2 * b3);
            }
        }
    }

    // Non-contiguous outer dims (all multiples of sizeof(float))
    {
        const ggml_tensor src0 = make_f32_tensor(17, 4, 3, 2, 4, 24 * 4, 120 * 4, 400 * 4);
        const ggml_tensor src1 = make_f32_tensor(17, 1, 3, 2, 4, 20 * 4, 32 * 4, 128 * 4);
        const ggml_tensor dst  = make_f32_tensor(4, 1, 3, 2, 4, 8 * 4, 12 * 4, 48 * 4);
        ggml_sycl_f32_small_gemv_geom geom{};
        assert(ggml_sycl_mul_mat_f32_small_gemv_admits(&src0, &src1, &dst, &geom));
        assert(geom.sa1 == 24);
        assert(geom.sa2 == 120);
        assert(geom.sa3 == 400);
        assert(geom.sb2 == 32);
        assert(geom.sb3 == 128);
        assert(geom.sd2 == 12);
        assert(geom.sd3 == 48);
        assert(geom.total_outputs == 24);
    }

    // Null geom_out is permitted
    {
        const ggml_tensor src0 = make_f32_tensor(1, 1, 1, 1);
        const ggml_tensor src1 = make_f32_tensor(1, 1, 1, 1);
        const ggml_tensor dst  = make_f32_tensor(1, 1, 1, 1);
        assert(ggml_sycl_mul_mat_f32_small_gemv_admits(&src0, &src1, &dst));
    }

    // Boundary: total_outputs == INT_MAX / 32
    {
        const int64_t max_out = static_cast<int64_t>(INT_MAX) / 32;
        const ggml_tensor src0 = make_f32_tensor(4, 1, max_out, 1);
        const ggml_tensor src1 = make_f32_tensor(4, 1, max_out, 1);
        const ggml_tensor dst  = make_f32_tensor(1, 1, max_out, 1);
        ggml_sycl_f32_small_gemv_geom geom{};
        assert(ggml_sycl_mul_mat_f32_small_gemv_admits(&src0, &src1, &dst, &geom));
        assert(geom.total_outputs == max_out);
    }
}

void test_negative_admissibility() {
    const ggml_tensor good0 = make_f32_tensor(64, 4, 2, 2);
    const ggml_tensor good1 = make_f32_tensor(64, 1, 2, 2);
    const ggml_tensor goodd = make_f32_tensor(4, 1, 2, 2);

    // Null tensor pointers
    assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(nullptr, &good1, &goodd));
    assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&good0, nullptr, &goodd));
    assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&good0, &good1, nullptr));

    // Type mismatches
    for (int which = 0; which < 3; ++which) {
        ggml_tensor s0 = good0, s1 = good1, d = goodd;
        if (which == 0) s0.type = GGML_TYPE_F16;
        if (which == 1) s1.type = GGML_TYPE_F16;
        if (which == 2) d.type  = GGML_TYPE_F16;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&s0, &s1, &d));
    }

    // ne11 != 1
    {
        ggml_tensor s1 = make_f32_tensor(64, 2, 2, 2);
        ggml_tensor d  = make_f32_tensor(4, 2, 2, 2);
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&good0, &s1, &d));
        s1.ne[1] = 0;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&good0, &s1, &goodd));
    }

    // ne01 out of [1, 16]
    {
        ggml_tensor s0 = make_f32_tensor(64, 17, 2, 2);
        ggml_tensor d  = make_f32_tensor(17, 1, 2, 2);
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&s0, &good1, &d));
        s0.ne[1] = 0;
        d.ne[0]  = 0;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&s0, &good1, &d));
    }

    // ne00 < 1 or ne00 != ne10
    {
        ggml_tensor s0 = make_f32_tensor(0, 4, 2, 2);
        ggml_tensor s1 = make_f32_tensor(0, 1, 2, 2);
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&s0, &s1, &goodd));
        s0 = make_f32_tensor(64, 4, 2, 2);
        s1 = make_f32_tensor(32, 1, 2, 2);
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&s0, &s1, &goodd));
    }

    // Non-contiguous inner dimension (nb0 != sizeof(float))
    {
        ggml_tensor s0 = good0; s0.nb[0] = 8;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&s0, &good1, &goodd));
        ggml_tensor s1 = good1; s1.nb[0] = 8;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&good0, &s1, &goodd));
        ggml_tensor d = goodd; d.nb[0] = 8;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&good0, &good1, &d));
    }

    // Batch dimension mismatches and invalid zero batches
    {
        ggml_tensor s0 = make_f32_tensor(64, 4, 1, 2);
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&s0, &good1, &goodd));
        s0 = make_f32_tensor(64, 4, 2, 1);
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&s0, &good1, &goodd));
        s0 = make_f32_tensor(64, 4, 0, 2);
        ggml_tensor s1 = make_f32_tensor(64, 1, 0, 2);
        ggml_tensor d  = make_f32_tensor(4, 1, 0, 2);
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&s0, &s1, &d));
    }

    // dst dimension mismatches
    {
        ggml_tensor d = goodd; d.ne[0] = 5;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&good0, &good1, &d));
        d = goodd; d.ne[1] = 2;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&good0, &good1, &d));
        d = goodd; d.ne[2] = 1;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&good0, &good1, &d));
        d = goodd; d.ne[3] = 1;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&good0, &good1, &d));
    }

    // Each of the 8 outer byte strides not a multiple of sizeof(float)
    for (int idx = 0; idx < 8; ++idx) {
        ggml_tensor s0 = good0, s1 = good1, d = goodd;
        switch (idx) {
            case 0: s0.nb[1] += 2; break;
            case 1: s0.nb[2] += 2; break;
            case 2: s0.nb[3] += 2; break;
            case 3: s1.nb[2] += 2; break;
            case 4: s1.nb[3] += 2; break;
            case 5: d.nb[1]  += 2; break;
            case 6: d.nb[2]  += 2; break;
            case 7: d.nb[3]  += 2; break;
        }
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&s0, &s1, &d));
    }

    // Overflow guard: total_outputs > INT_MAX / 32, and huge ne12 * ne13 without signed overflow
    {
        const int64_t over = static_cast<int64_t>(INT_MAX) / 32 + 1;
        const ggml_tensor s0 = make_f32_tensor(4, 1, over, 1);
        const ggml_tensor s1 = make_f32_tensor(4, 1, over, 1);
        const ggml_tensor d  = make_f32_tensor(1, 1, over, 1);
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&s0, &s1, &d));

        const int64_t huge = INT64_MAX / 2;
        const ggml_tensor hs0 = make_f32_tensor(4, 2, huge, 4);
        const ggml_tensor hs1 = make_f32_tensor(4, 1, huge, 4);
        const ggml_tensor hd  = make_f32_tensor(2, 1, huge, 4);
        assert(!ggml_sycl_mul_mat_f32_small_gemv_admits(&hs0, &hs1, &hd));
    }
}

void test_environment_admissibility() {
    assert(!ggml_sycl_mul_mat_f32_small_gemv_env_admits(ggml_sycl_mul_mat_f32_small_gemv_env{}));

    ggml_sycl_mul_mat_f32_small_gemv_env env{};
    env.on_device = true;
    env.src0_aos  = true;
    env.src1_aos  = true;
    assert(ggml_sycl_mul_mat_f32_small_gemv_env_admits(env));

    // Native SYCL parallel_for is graph-recordable
    {
        auto e = env;
        e.recording = true;
        assert(ggml_sycl_mul_mat_f32_small_gemv_env_admits(e));
    }
    // Device-resident AOS F32 weights (e.g. post-D1b direct weight src1) are admitted
    {
        auto e = env;
        e.has_weight = true;
        assert(ggml_sycl_mul_mat_f32_small_gemv_env_admits(e));
        e.recording = true;
        assert(ggml_sycl_mul_mat_f32_small_gemv_env_admits(e));
    }
    // Any single disqualifier declines
    {
        auto e = env; e.on_device = false;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_env_admits(e));
    }
    {
        auto e = env; e.src0_aos = false;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_env_admits(e));
    }
    {
        auto e = env; e.src1_aos = false;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_env_admits(e));
    }
    {
        auto e = env; e.split = true;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_env_admits(e));
    }
    {
        auto e = env; e.tensor_parallel = true;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_env_admits(e));
    }
    // Multi-plane non-weight, non-recording belongs to f32_batched and its decline fallback
    {
        auto e = env; e.multi_plane = true;
        assert(!ggml_sycl_mul_mat_f32_small_gemv_env_admits(e));
        e.has_weight = true;
        assert(ggml_sycl_mul_mat_f32_small_gemv_env_admits(e));
        e.has_weight = false;
        e.recording = true;
        assert(ggml_sycl_mul_mat_f32_small_gemv_env_admits(e));
    }
}

struct float4_ref {
    float x, y, z, w;
};

// Exact CPU simulation of the GPU kernel's indexing, vec4/scalar branching, and 32-lane reduction
void simulate_kernel(const float * a,
                     const float * b,
                     float *       c,
                     const ggml_sycl_f32_small_gemv_geom & g,
                     bool *        used_vec4_any,
                     bool *        used_scalar_any) {
    constexpr int wg_size = 32;
    for (int64_t out_idx = 0; out_idx < g.total_outputs; ++out_idx) {
        const int64_t m   = out_idx % g.ne01;
        const int64_t rem = out_idx / g.ne01;
        const int64_t i2  = rem % g.ne12;
        const int64_t i3  = rem / g.ne12;

        const float * row_a = a + i3 * g.sa3 + i2 * g.sa2 + m * g.sa1;
        const float * row_b = b + i3 * g.sb3 + i2 * g.sb2;

        const bool vec4_ok =
            (g.ne00 % 4 == 0) &&
            (((reinterpret_cast<uintptr_t>(row_a) | reinterpret_cast<uintptr_t>(row_b)) & 15u) == 0);
        if (vec4_ok) {
            *used_vec4_any = true;
        } else {
            *used_scalar_any = true;
        }

        float lane_sums[wg_size] = {};
        for (int lane = 0; lane < wg_size; ++lane) {
            float sum = 0.0f;
            if (vec4_ok) {
                const int64_t n4 = g.ne00 / 4;
                for (int64_t k4 = lane; k4 < n4; k4 += wg_size) {
                    float4_ref va{}, vb{};
                    std::memcpy(&va, row_a + k4 * 4, sizeof(float4_ref));
                    std::memcpy(&vb, row_b + k4 * 4, sizeof(float4_ref));
                    sum += va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
                }
            } else {
                for (int64_t k = lane; k < g.ne00; k += wg_size) {
                    sum += row_a[k] * row_b[k];
                }
            }
            lane_sums[lane] = sum;
        }

        float total = 0.0f;
        for (int lane = 0; lane < wg_size; ++lane) {
            total += lane_sums[lane];
        }
        c[i3 * g.sd3 + i2 * g.sd2 + m] = total;
    }
}

float det_val(int64_t idx, int64_t salt) {
    const uint64_t h = static_cast<uint64_t>(idx * 2654435761LL + salt * 40503LL) % 1000003ULL;
    return -1.0f + 2.0f * static_cast<float>(h) / 1000003.0f;
}

void run_math_case(int64_t ne00, int64_t ne01, int64_t ne12, int64_t ne13,
                   size_t pad_a1, size_t pad_a2, size_t pad_b2, size_t pad_d2,
                   size_t offset_elems_a, size_t offset_elems_b,
                   bool expect_vec4, bool expect_scalar) {
    const size_t nb01 = (static_cast<size_t>(ne00) + pad_a1) * sizeof(float);
    const size_t nb02 = nb01 * static_cast<size_t>(ne01) + pad_a2 * sizeof(float);
    const size_t nb03 = nb02 * static_cast<size_t>(ne12) + 4 * sizeof(float);
    const size_t nb12 = (static_cast<size_t>(ne00) + pad_b2) * sizeof(float);
    const size_t nb13 = nb12 * static_cast<size_t>(ne12) + 4 * sizeof(float);
    const size_t nbd2 = (static_cast<size_t>(ne01) + pad_d2) * sizeof(float);
    const size_t nbd3 = nbd2 * static_cast<size_t>(ne12) + 3 * sizeof(float);

    const ggml_tensor src0 = make_f32_tensor(ne00, ne01, ne12, ne13, sizeof(float), nb01, nb02, nb03);
    const ggml_tensor src1 = make_f32_tensor(ne00, 1,    ne12, ne13, sizeof(float), nb12, nb12, nb13);
    const ggml_tensor dst  = make_f32_tensor(ne01, 1,    ne12, ne13, sizeof(float), nbd2, nbd2, nbd3);

    ggml_sycl_f32_small_gemv_geom geom{};
    assert(ggml_sycl_mul_mat_f32_small_gemv_admits(&src0, &src1, &dst, &geom));

    // Allocate aligned buffers (+ 16-byte alignment padding)
    struct alignas(16) aligned_f32 { float v[4]; };
    const size_t a_elems = offset_elems_a + static_cast<size_t>(geom.sa3 * ne13) + 16;
    const size_t b_elems = offset_elems_b + static_cast<size_t>(geom.sb3 * ne13) + 16;
    const size_t c_elems = static_cast<size_t>(geom.sd3 * ne13) + 16;

    std::vector<aligned_f32> a_storage((a_elems + 3) / 4);
    std::vector<aligned_f32> b_storage((b_elems + 3) / 4);
    std::vector<float> c_buf(c_elems, -777.0f);

    float * a_base = reinterpret_cast<float *>(a_storage.data()) + offset_elems_a;
    float * b_base = reinterpret_cast<float *>(b_storage.data()) + offset_elems_b;

    for (size_t i = 0; i < a_elems - offset_elems_a; ++i) {
        a_base[i] = det_val(static_cast<int64_t>(i), 3);
    }
    for (size_t i = 0; i < b_elems - offset_elems_b; ++i) {
        b_base[i] = det_val(static_cast<int64_t>(i), 7);
    }

    bool used_vec4 = false, used_scalar = false;
    simulate_kernel(a_base, b_base, c_buf.data(), geom, &used_vec4, &used_scalar);
    assert(used_vec4 == expect_vec4);
    assert(used_scalar == expect_scalar);

    // Verify outputs against double-precision reference and verify canary padding untouched
    const double tol = static_cast<double>(ne00 + 1) * std::ldexp(1.0, -24);
    std::vector<bool> written(c_elems, false);
    for (int64_t i3 = 0; i3 < ne13; ++i3) {
        for (int64_t i2 = 0; i2 < ne12; ++i2) {
            for (int64_t m = 0; m < ne01; ++m) {
                double ref = 0.0, scale = 0.0;
                for (int64_t k = 0; k < ne00; ++k) {
                    const double va = a_base[i3 * geom.sa3 + i2 * geom.sa2 + m * geom.sa1 + k];
                    const double vb = b_base[i3 * geom.sb3 + i2 * geom.sb2 + k];
                    ref   += va * vb;
                    scale += std::fabs(va * vb);
                }
                scale = scale > 0.0 ? scale : 1.0;
                const size_t out_at = static_cast<size_t>(i3 * geom.sd3 + i2 * geom.sd2 + m);
                written[out_at] = true;
                const double got = c_buf[out_at];
                assert(std::isfinite(got));
                assert(std::fabs(got - ref) / scale <= tol);
            }
        }
    }
    for (size_t i = 0; i < c_elems; ++i) {
        if (!written[i]) {
            assert(c_buf[i] == -777.0f);
        }
    }
}

void test_strided_indexing_and_dot_math() {
    // Aligned vec4 path with strided outer dims
    run_math_case(256, 5, 3, 2, /*pad_a1=*/4, /*pad_a2=*/8, /*pad_b2=*/4, /*pad_d2=*/3,
                  /*off_a=*/0, /*off_b=*/0, /*expect_vec4=*/true, /*expect_scalar=*/false);

    // Unaligned base pointer (offset by 1 float = 4 bytes) -> must fall back to scalar path even when ne00 % 4 == 0
    run_math_case(256, 4, 2, 2, /*pad_a1=*/0, /*pad_a2=*/0, /*pad_b2=*/0, /*pad_d2=*/0,
                  /*off_a=*/1, /*off_b=*/0, /*expect_vec4=*/false, /*expect_scalar=*/true);

    // Odd row stride (pad_a1 = 1 float) -> even rows aligned (vec4), odd rows unaligned (scalar)
    run_math_case(128, 4, 2, 1, /*pad_a1=*/1, /*pad_a2=*/0, /*pad_b2=*/0, /*pad_d2=*/0,
                  /*off_a=*/0, /*off_b=*/0, /*expect_vec4=*/true, /*expect_scalar=*/true);

    // Tail k < 32 and not divisible by 4 -> scalar path
    run_math_case(13, 3, 2, 2, /*pad_a1=*/2, /*pad_a2=*/1, /*pad_b2=*/3, /*pad_d2=*/1,
                  /*off_a=*/0, /*off_b=*/0, /*expect_vec4=*/false, /*expect_scalar=*/true);
}

}  // namespace

int main() {
    test_positive_admissibility_and_geometry();
    test_negative_admissibility();
    test_environment_admissibility();
    test_strided_indexing_and_dot_math();
    std::printf("PASS: test-sycl-f32-small-gemv (all admissibility, environment, and strided math checks passed)\n");
    return 0;
}
