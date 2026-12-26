#include "cpy.hpp"

#include "dequantize.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml-sycl/presets.hpp"
#include "ggml.h"
#include "sycl-kernel-profiler.hpp"

#include <float.h>

#include <algorithm>
#include <utility>

static bool ggml_sycl_cpy_alloc_host_stage(size_t                  bytes,
                                           sycl::queue &           queue,
                                           int                     device,
                                           const char *            cohort_id,
                                           ggml_sycl::mem_handle & owner) {
    owner = {};
    if (bytes == 0) {
        return true;
    }

    ggml_sycl::alloc_request req{};
    req.queue                                    = &queue;
    req.device                                   = device;
    req.size                                     = bytes;
    req.intent.role                              = ggml_sycl::alloc_role::EXPERT_STAGING;
    req.intent.category                          = ggml_sycl::runtime_category::STAGING;
    req.intent.cohort_id                         = cohort_id;
    req.intent.constraints.must_host_pinned      = true;
    req.intent.constraints.use_pinned_pool       = true;
    req.intent.constraints.require_host_usm_base = true;
    req.suppress_failure_log                     = true;

    owner = ggml_sycl::unified_allocate(req);
    if (!owner.valid()) {
        return false;
    }

    auto resolved = owner.resolve(device);
    if (!resolved || !resolved.ptr || resolved.on_device) {
        owner = {};
        return false;
    }
    return true;
}

static void cpy_1_f32_f32(const char * cxi, char * cdsti) {
    const float * xi   = (const float *) cxi;
    float *       dsti = (float *) cdsti;

    *dsti = *xi;
}

static void cpy_1_f32_f16(const char * cxi, char * cdsti) {
    const float * xi   = (const float *) cxi;
    sycl::half *  dsti = (sycl::half *) cdsti;

    *dsti = sycl::vec<float, 1>(*xi).convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

static void cpy_1_f16_f16(const char * cxi, char * cdsti) {
    const sycl::half * xi   = (const sycl::half *) cxi;
    sycl::half *       dsti = (sycl::half *) cdsti;

    *dsti = *xi;
}

static void cpy_1_f16_f32(const char * cxi, char * cdsti) {
    const sycl::half * xi   = (const sycl::half *) cxi;
    float *            dsti = (float *) cdsti;

    *dsti = *xi;
}

static void cpy_1_i16_i16(const char * cxi, char * cdsti) {
    const int16_t * xi   = (const int16_t *) cxi;
    int16_t *       dsti = (int16_t *) cdsti;

    *dsti = *xi;
}

static void cpy_1_i32_i32(const char * cxi, char * cdsti) {
    const int32_t * xi   = (const int32_t *) cxi;
    int32_t *       dsti = (int32_t *) cdsti;

    *dsti = *xi;
}

static void cpy_1_f32_i32(const char * cxi, char * cdsti) {
    const float * xi   = (const float *) cxi;
    int32_t *     dsti = (int32_t *) cdsti;

    *dsti = static_cast<int32_t>(*xi);
}

static void cpy_1_i32_f32(const char * cxi, char * cdsti) {
    const int32_t * xi   = (const int32_t *) cxi;
    float *         dsti = (float *) cdsti;

    *dsti = static_cast<float>(*xi);
}

static void cpy_1_f32_bf16(const char * cxi, char * cdsti) {
    const float *                 xi   = (const float *) cxi;
    sycl::ext::oneapi::bfloat16 * dsti = (sycl::ext::oneapi::bfloat16 *) cdsti;

    *dsti = sycl::ext::oneapi::bfloat16(*xi);
}

static void cpy_1_f16_bf16(const char * cxi, char * cdsti) {
    const sycl::half *            xi   = (const sycl::half *) cxi;
    sycl::ext::oneapi::bfloat16 * dsti = (sycl::ext::oneapi::bfloat16 *) cdsti;

    *dsti = sycl::ext::oneapi::bfloat16(static_cast<float>(*xi));
}

static void cpy_1_bf16_bf16(const char * cxi, char * cdsti) {
    const sycl::ext::oneapi::bfloat16 * xi   = (const sycl::ext::oneapi::bfloat16 *) cxi;
    sycl::ext::oneapi::bfloat16 *       dsti = (sycl::ext::oneapi::bfloat16 *) cdsti;

    *dsti = *xi;
}

static void cpy_1_bf16_f16(const char * cxi, char * cdsti) {
    const sycl::ext::oneapi::bfloat16 * xi   = (const sycl::ext::oneapi::bfloat16 *) cxi;
    sycl::half *                        dsti = (sycl::half *) cdsti;

    *dsti = sycl::half(static_cast<float>(*xi));
}

static void cpy_1_bf16_f32(const char * cxi, char * cdsti) {
    const sycl::ext::oneapi::bfloat16 * xi   = (const sycl::ext::oneapi::bfloat16 *) cxi;
    float *                             dsti = (float *) cdsti;

    *dsti = static_cast<float>(*xi);
}

template <cpy_kernel_t cpy_1>
static void cpy_f32_f16(const char *             cx,
                        char *                   cdst,
                        const int                ne,
                        const int                ne00,
                        const int                ne01,
                        const int                ne02,
                        const int                nb00,
                        const int                nb01,
                        const int                nb02,
                        const int                nb03,
                        const int                ne10,
                        const int                ne11,
                        const int                ne12,
                        const int                nb10,
                        const int                nb11,
                        const int                nb12,
                        const int                nb13,
                        const sycl::nd_item<3> & item_ct1) {
    const int i = item_ct1.get_local_range(2) * item_ct1.get_group(2) + item_ct1.get_local_id(2);

    if (i >= ne) {
        return;
    }

    // determine indices i02/i12, i01/i11, i00/i10 as a function of index i of flattened tensor
    // then combine those indices with the corresponding byte offsets to get the total offsets
    const int i03      = i / (ne00 * ne01 * ne02);
    const int i02      = (i - i03 * ne00 * ne01 * ne02) / (ne00 * ne01);
    const int i01      = (i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00) / ne00;
    const int i00      = i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00 - i01 * ne00;
    const int x_offset = i00 * nb00 + i01 * nb01 + i02 * nb02 + i03 * nb03;

    const int i13        = i / (ne10 * ne11 * ne12);
    const int i12        = (i - i13 * ne10 * ne11 * ne12) / (ne10 * ne11);
    const int i11        = (i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11) / ne10;
    const int i10        = i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11 - i11 * ne10;
    const int dst_offset = i10 * nb10 + i11 * nb11 + i12 * nb12 + i13 * nb13;

    cpy_1(cx + x_offset, cdst + dst_offset);
}

// Row-granular fast path for type-converting copies whose innermost dimension is
// densely packed on both sides (plain scalar types, no quantized blocks). The
// generic kernel above re-derives every index with a div/mod chain per element;
// here the row base offset is computed once per row and the remaining ne00
// elements are walked with a plain stride, so a permuted-view copy no longer
// pays 32-bit integer division per element.
template <cpy_kernel_t cpy_1>
static void cpy_row_contig(const char *             cx,
                           char *                   cdst,
                           const int64_t            ne00,
                           const int64_t            ne01,
                           const int64_t            ne02,
                           const int64_t            nb00,
                           const int64_t            nb01,
                           const int64_t            nb02,
                           const int64_t            nb03,
                           const int64_t            nb10,
                           const int64_t            nb11,
                           const int64_t            nb12,
                           const int64_t            nb13,
                           const sycl::nd_item<3> & item_ct1) {
    const int64_t row = item_ct1.get_group(1);

    const int64_t i03 = row / (ne01 * ne02);
    const int64_t i02 = (row - i03 * ne01 * ne02) / ne01;
    const int64_t i01 = row - i03 * ne01 * ne02 - i02 * ne01;

    const char * row_src = cx + i01 * nb01 + i02 * nb02 + i03 * nb03;
    char *       row_dst = cdst + i01 * nb11 + i02 * nb12 + i03 * nb13;

    for (int64_t i00 = item_ct1.get_local_id(2); i00 < ne00; i00 += item_ct1.get_local_range(2)) {
        cpy_1(row_src + i00 * nb00, row_dst + i00 * nb10);
    }
}

/* quantized type same copy */
template <typename T> static void cpy_blck_q_q(const char * cxi, char * cdsti) {
    const T * xi   = (const T *) cxi;
    T *       dsti = (T *) cdsti;
    *dsti          = *xi;
}

static void cpy_blck_q8_0_f32(const char * cxi, char * cdsti) {
    float * cdstf = (float *) (cdsti);

    for (int j = 0; j < QK8_0; j += 2) {
        dfloat2 dq;
        dequantize_q8_0(cxi, 0, j, dq);
        *(cdstf + j)     = dq.x();
        *(cdstf + j + 1) = dq.y();
    }
}

template <dequantize_kernel_t dequant, int qk> static void cpy_blck_q_f32(const char * cxi, char * cdsti) {
    float * cdstf = (float *) (cdsti);

    for (int j = 0; j < qk / 2; j++) {
        dfloat2 dq;
        dequant(cxi, 0, j, dq);
        *(cdstf + j)          = dq.x();
        *(cdstf + j + qk / 2) = dq.y();
    }
}

template <typename T, int qk>
static void cpy_q_q(const char *             cx,
                    char *                   cdst,
                    const int                ne,
                    const int                ne00,
                    const int                ne01,
                    const int                ne02,
                    const int                nb00,
                    const int                nb01,
                    const int                nb02,
                    const int                nb03,
                    const int                ne10,
                    const int                ne11,
                    const int                ne12,
                    const int                nb10,
                    const int                nb11,
                    const int                nb12,
                    const int                nb13,
                    const sycl::nd_item<3> & item_ct1) {
    const int i = (item_ct1.get_local_range(2) * item_ct1.get_group(2) + item_ct1.get_local_id(2)) * qk;

    if (i >= ne) {
        return;
    }

    const int i03      = i / (ne00 * ne01 * ne02);
    const int i02      = (i - i03 * ne00 * ne01 * ne02) / (ne00 * ne01);
    const int i01      = (i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00) / ne00;
    const int i00      = i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00 - i01 * ne00;
    const int x_offset = (i00 / qk) * nb00 + i01 * nb01 + i02 * nb02 + i03 * nb03;

    const int i13        = i / (ne10 * ne11 * ne12);
    const int i12        = (i - i13 * ne10 * ne11 * ne12) / (ne10 * ne11);
    const int i11        = (i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11) / ne10;
    const int i10        = i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11 - i11 * ne10;
    const int dst_offset = (i10 / qk) * nb10 + i11 * nb11 + i12 * nb12 + i13 * nb13;

    cpy_blck_q_q<T>(cx + x_offset, cdst + dst_offset);
}

template <cpy_kernel_t cpy_blck, int qk>
static void cpy_f32_q(const char *             cx,
                      char *                   cdst,
                      const int                ne,
                      const int                ne00,
                      const int                ne01,
                      const int                ne02,
                      const int                nb00,
                      const int                nb01,
                      const int                nb02,
                      const int                nb03,
                      const int                ne10,
                      const int                ne11,
                      const int                ne12,
                      const int                nb10,
                      const int                nb11,
                      const int                nb12,
                      const int                nb13,
                      const sycl::nd_item<3> & item_ct1) {
    const int i = (item_ct1.get_local_range(2) * item_ct1.get_group(2) + item_ct1.get_local_id(2)) * qk;

    if (i >= ne) {
        return;
    }

    const int i03      = i / (ne00 * ne01 * ne02);
    const int i02      = (i - i03 * ne00 * ne01 * ne02) / (ne00 * ne01);
    const int i01      = (i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00) / ne00;
    const int i00      = i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00 - i01 * ne00;
    const int x_offset = i00 * nb00 + i01 * nb01 + i02 * nb02 + i03 * nb03;

    const int i13        = i / (ne10 * ne11 * ne12);
    const int i12        = (i - i13 * ne10 * ne11 * ne12) / (ne10 * ne11);
    const int i11        = (i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11) / ne10;
    const int i10        = i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11 - i11 * ne10;
    const int dst_offset = (i10 / qk) * nb10 + i11 * nb11 + i12 * nb12 + i13 * nb13;

    cpy_blck(cx + x_offset, cdst + dst_offset);
}

template <cpy_kernel_t cpy_blck, int qk>
static void cpy_q_f32(const char *             cx,
                      char *                   cdst,
                      const int                ne,
                      const int                ne00,
                      const int                ne01,
                      const int                ne02,
                      const int                nb00,
                      const int                nb01,
                      const int                nb02,
                      const int                nb03,
                      const int                ne10,
                      const int                ne11,
                      const int                ne12,
                      const int                nb10,
                      const int                nb11,
                      const int                nb12,
                      const int                nb13,
                      const sycl::nd_item<3> & item_ct1) {
    const int i = (item_ct1.get_local_range(2) * item_ct1.get_group(2) + item_ct1.get_local_id(2)) * qk;

    if (i >= ne) {
        return;
    }

    const int i03      = i / (ne00 * ne01 * ne02);
    const int i02      = (i - i03 * ne00 * ne01 * ne02) / (ne00 * ne01);
    const int i01      = (i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00) / ne00;
    const int i00      = i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00 - i01 * ne00;
    const int x_offset = (i00 / qk) * nb00 + i01 * nb01 + i02 * nb02 + i03 * nb03;

    const int i13        = i / (ne10 * ne11 * ne12);
    const int i12        = (i - i13 * ne10 * ne11 * ne12) / (ne10 * ne11);
    const int i11        = (i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11) / ne10;
    const int i10        = i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11 - i11 * ne10;
    const int dst_offset = i10 * nb10 + i11 * nb11 + i12 * nb12 + i13 * nb13;

    cpy_blck(cx + x_offset, cdst + dst_offset);
}

static void ggml_cpy_f16_f32_sycl(const char * cx,
                                  char *       cdst,
                                  const int    ne,
                                  const int    ne00,
                                  const int    ne01,
                                  const int    ne02,
                                  const int    nb00,
                                  const int    nb01,
                                  const int    nb02,
                                  const int    nb03,
                                  const int    ne10,
                                  const int    ne11,
                                  const int    ne12,
                                  const int    nb10,
                                  const int    nb11,
                                  const int    nb12,
                                  const int    nb13,
                                  queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    {
        dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

        ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                                  sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
                [=](sycl::nd_item<3> item_ct1) {
                    cpy_f32_f16<cpy_1_f16_f32>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                               nb10, nb11, nb12, nb13, item_ct1);
                });
        });
    }
}

static void ggml_cpy_f32_f32_sycl(const char * cx,
                                  char *       cdst,
                                  const int    ne,
                                  const int    ne00,
                                  const int    ne01,
                                  const int    ne02,
                                  const int    nb00,
                                  const int    nb01,
                                  const int    nb02,
                                  const int    nb03,
                                  const int    ne10,
                                  const int    ne11,
                                  const int    ne12,
                                  const int    nb10,
                                  const int    nb11,
                                  const int    nb12,
                                  const int    nb13,
                                  queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    {
        dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

        ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                                  sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
                [=](sycl::nd_item<3> item_ct1) {
                    cpy_f32_f16<cpy_1_f32_f32>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                               nb10, nb11, nb12, nb13, item_ct1);
                });
        });
    }
}

static void ggml_cpy_f32_f16_sycl(const char * cx,
                                  char *       cdst,
                                  const int    ne,
                                  const int    ne00,
                                  const int    ne01,
                                  const int    ne02,
                                  const int    nb00,
                                  const int    nb01,
                                  const int    nb02,
                                  const int    nb03,
                                  const int    ne10,
                                  const int    ne11,
                                  const int    ne12,
                                  const int    nb10,
                                  const int    nb11,
                                  const int    nb12,
                                  const int    nb13,
                                  queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    {
        dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

        ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                                  sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
                [=](sycl::nd_item<3> item_ct1) {
                    cpy_f32_f16<cpy_1_f32_f16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                               nb10, nb11, nb12, nb13, item_ct1);
                });
        });
    }
}

// Work-items per row-kernel workgroup: one group is launched per row, and its
// work-items stride across ne00 elements, so this bounds both the group size
// and (via std::min against ne00) how many of them actually do useful work.
constexpr size_t SYCL_CPY_ROW_BLOCK_SIZE = 128;

template <cpy_kernel_t cpy_1>
static void ggml_cpy_row_contig_sycl(const char *  cx,
                                     char *        cdst,
                                     const int64_t ne00,
                                     const int64_t ne01,
                                     const int64_t ne02,
                                     const int64_t ne03,
                                     const int64_t nb00,
                                     const int64_t nb01,
                                     const int64_t nb02,
                                     const int64_t nb03,
                                     const int64_t nb10,
                                     const int64_t nb11,
                                     const int64_t nb12,
                                     const int64_t nb13,
                                     queue_ptr     stream) {
    const int64_t nrows = ne01 * ne02 * ne03;
    if (nrows == 0 || ne00 == 0) {
        return;
    }
    const size_t local_x = std::min<int64_t>(ne00, SYCL_CPY_ROW_BLOCK_SIZE);

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, (size_t) nrows, local_x), sycl::range<3>(1, 1, local_x)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_row_contig<cpy_1>(cx, cdst, ne00, ne01, ne02, nb00, nb01, nb02, nb03, nb10, nb11, nb12, nb13,
                                      item_ct1);
            });
    });
}

static void ggml_cpy_f32_f32_row_sycl(const char *  cx,
                                      char *        cdst,
                                      const int64_t ne00,
                                      const int64_t ne01,
                                      const int64_t ne02,
                                      const int64_t ne03,
                                      const int64_t nb00,
                                      const int64_t nb01,
                                      const int64_t nb02,
                                      const int64_t nb03,
                                      const int64_t nb10,
                                      const int64_t nb11,
                                      const int64_t nb12,
                                      const int64_t nb13,
                                      queue_ptr     stream) {
    ggml_cpy_row_contig_sycl<cpy_1_f32_f32>(cx, cdst, ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03, nb10, nb11, nb12,
                                            nb13, stream);
}

static void ggml_cpy_f32_f16_row_sycl(const char *  cx,
                                      char *        cdst,
                                      const int64_t ne00,
                                      const int64_t ne01,
                                      const int64_t ne02,
                                      const int64_t ne03,
                                      const int64_t nb00,
                                      const int64_t nb01,
                                      const int64_t nb02,
                                      const int64_t nb03,
                                      const int64_t nb10,
                                      const int64_t nb11,
                                      const int64_t nb12,
                                      const int64_t nb13,
                                      queue_ptr     stream) {
    ggml_cpy_row_contig_sycl<cpy_1_f32_f16>(cx, cdst, ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03, nb10, nb11, nb12,
                                            nb13, stream);
}

static void ggml_cpy_f16_f32_row_sycl(const char *  cx,
                                      char *        cdst,
                                      const int64_t ne00,
                                      const int64_t ne01,
                                      const int64_t ne02,
                                      const int64_t ne03,
                                      const int64_t nb00,
                                      const int64_t nb01,
                                      const int64_t nb02,
                                      const int64_t nb03,
                                      const int64_t nb10,
                                      const int64_t nb11,
                                      const int64_t nb12,
                                      const int64_t nb13,
                                      queue_ptr     stream) {
    ggml_cpy_row_contig_sycl<cpy_1_f16_f32>(cx, cdst, ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03, nb10, nb11, nb12,
                                            nb13, stream);
}

static void ggml_cpy_f16_f16_row_sycl(const char *  cx,
                                      char *        cdst,
                                      const int64_t ne00,
                                      const int64_t ne01,
                                      const int64_t ne02,
                                      const int64_t ne03,
                                      const int64_t nb00,
                                      const int64_t nb01,
                                      const int64_t nb02,
                                      const int64_t nb03,
                                      const int64_t nb10,
                                      const int64_t nb11,
                                      const int64_t nb12,
                                      const int64_t nb13,
                                      queue_ptr     stream) {
    ggml_cpy_row_contig_sycl<cpy_1_f16_f16>(cx, cdst, ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03, nb10, nb11, nb12,
                                            nb13, stream);
}

static void ggml_cpy_f32_q8_0_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    GGML_ASSERT(ne % QK8_0 == 0);
    const int num_blocks = ne / QK8_0;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks), sycl::range<3>(1, 1, 1)),
                                    [=](sycl::nd_item<3> item_ct1) {
                                        cpy_f32_q<cpy_blck_f32_q8_0, QK8_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                                                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                                            nb12, nb13, item_ct1);
                                    });
    });
}

static void ggml_cpy_q8_0_f32_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    const int num_blocks = ne;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks), sycl::range<3>(1, 1, 1)),
                                    [=](sycl::nd_item<3> item_ct1) {
                                        cpy_q_f32<cpy_blck_q8_0_f32, QK8_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                                                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                                            nb12, nb13, item_ct1);
                                    });
    });
}

static void ggml_cpy_f32_q4_0_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    GGML_ASSERT(ne % QK4_0 == 0);
    const int num_blocks = ne / QK4_0;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks), sycl::range<3>(1, 1, 1)),
                                    [=](sycl::nd_item<3> item_ct1) {
                                        cpy_f32_q<cpy_blck_f32_q4_0, QK4_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                                                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                                            nb12, nb13, item_ct1);
                                    });
    });
}

static void ggml_cpy_q4_0_f32_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    const int num_blocks = ne;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks), sycl::range<3>(1, 1, 1)),
                                    [=](sycl::nd_item<3> item_ct1) {
                                        cpy_q_f32<cpy_blck_q_f32<dequantize_q4_0, QK4_0>, QK4_0>(
                                            cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                            nb10, nb11, nb12, nb13, item_ct1);
                                    });
    });
}

static void ggml_cpy_f32_q4_1_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    GGML_ASSERT(ne % QK4_1 == 0);
    const int num_blocks = ne / QK4_1;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks), sycl::range<3>(1, 1, 1)),
                                    [=](sycl::nd_item<3> item_ct1) {
                                        cpy_f32_q<cpy_blck_f32_q4_1, QK4_1>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                                                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                                            nb12, nb13, item_ct1);
                                    });
    });
}

static void ggml_cpy_q4_1_f32_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    const int num_blocks = ne;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks), sycl::range<3>(1, 1, 1)),
                                    [=](sycl::nd_item<3> item_ct1) {
                                        cpy_q_f32<cpy_blck_q_f32<dequantize_q4_1, QK4_1>, QK4_1>(
                                            cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                            nb10, nb11, nb12, nb13, item_ct1);
                                    });
    });
}

static void ggml_cpy_f32_q5_0_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    GGML_ASSERT(ne % QK5_0 == 0);
    const int num_blocks = ne / QK5_0;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks), sycl::range<3>(1, 1, 1)),
                                    [=](sycl::nd_item<3> item_ct1) {
                                        cpy_f32_q<cpy_blck_f32_q5_0, QK5_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                                                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                                            nb12, nb13, item_ct1);
                                    });
    });
}

static void ggml_cpy_q5_0_f32_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    const int num_blocks = ne;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks), sycl::range<3>(1, 1, 1)),
                                    [=](sycl::nd_item<3> item_ct1) {
                                        cpy_q_f32<cpy_blck_q_f32<dequantize_q5_0, QK5_0>, QK5_0>(
                                            cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                            nb10, nb11, nb12, nb13, item_ct1);
                                    });
    });
}

static void ggml_cpy_f32_q5_1_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    GGML_ASSERT(ne % QK5_1 == 0);
    const int num_blocks = ne / QK5_1;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks), sycl::range<3>(1, 1, 1)),
                                    [=](sycl::nd_item<3> item_ct1) {
                                        cpy_f32_q<cpy_blck_f32_q5_1, QK5_1>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                                                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                                            nb12, nb13, item_ct1);
                                    });
    });
}

static void ggml_cpy_q5_1_f32_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    const int num_blocks = ne;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks), sycl::range<3>(1, 1, 1)),
                                    [=](sycl::nd_item<3> item_ct1) {
                                        cpy_q_f32<cpy_blck_q_f32<dequantize_q5_1, QK5_1>, QK5_1>(
                                            cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                            nb10, nb11, nb12, nb13, item_ct1);
                                    });
    });
}

static void ggml_cpy_f32_iq4_nl_sycl(const char * cx,
                                     char *       cdst,
                                     const int    ne,
                                     const int    ne00,
                                     const int    ne01,
                                     const int    ne02,
                                     const int    nb00,
                                     const int    nb01,
                                     const int    nb02,
                                     const int    nb03,
                                     const int    ne10,
                                     const int    ne11,
                                     const int    ne12,
                                     const int    nb10,
                                     const int    nb11,
                                     const int    nb12,
                                     const int    nb13,
                                     queue_ptr    stream) {
    GGML_ASSERT(ne % QK4_NL == 0);
    const int num_blocks = ne / QK4_NL;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks), sycl::range<3>(1, 1, 1)),
                                    [=](sycl::nd_item<3> item_ct1) {
                                        cpy_f32_q<cpy_blck_f32_iq4_nl, QK4_NL>(cx, cdst, ne, ne00, ne01, ne02, nb00,
                                                                               nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                                                               nb11, nb12, nb13, item_ct1);
                                    });
    });
}

static void ggml_cpy_f16_f16_sycl(const char * cx,
                                  char *       cdst,
                                  const int    ne,
                                  const int    ne00,
                                  const int    ne01,
                                  const int    ne02,
                                  const int    nb00,
                                  const int    nb01,
                                  const int    nb02,
                                  const int    nb03,
                                  const int    ne10,
                                  const int    ne11,
                                  const int    ne12,
                                  const int    nb10,
                                  const int    nb11,
                                  const int    nb12,
                                  const int    nb13,
                                  queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    {
        dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

        ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                                  sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
                [=](sycl::nd_item<3> item_ct1) {
                    cpy_f32_f16<cpy_1_f16_f16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                               nb10, nb11, nb12, nb13, item_ct1);
                });
        });
    }
}

static void ggml_cpy_i16_i16_sycl(const char * cx,
                                  char *       cdst,
                                  const int    ne,
                                  const int    ne00,
                                  const int    ne01,
                                  const int    ne02,
                                  const int    nb00,
                                  const int    nb01,
                                  const int    nb02,
                                  const int    nb03,
                                  const int    ne10,
                                  const int    ne11,
                                  const int    ne12,
                                  const int    nb10,
                                  const int    nb11,
                                  const int    nb12,
                                  const int    nb13,
                                  queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    {
        // dpct::has_capability_or_fail(stream->get_device(),
        //                              {sycl::aspect::fp16});

        ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                                  sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
                [=](sycl::nd_item<3> item_ct1) {
                    cpy_f32_f16<cpy_1_i16_i16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                               nb10, nb11, nb12, nb13, item_ct1);
                });
        });
    }
}

static void ggml_cpy_i32_i32_sycl(const char * cx,
                                  char *       cdst,
                                  const int    ne,
                                  const int    ne00,
                                  const int    ne01,
                                  const int    ne02,
                                  const int    nb00,
                                  const int    nb01,
                                  const int    nb02,
                                  const int    nb03,
                                  const int    ne10,
                                  const int    ne11,
                                  const int    ne12,
                                  const int    nb10,
                                  const int    nb11,
                                  const int    nb12,
                                  const int    nb13,
                                  queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    {
        // dpct::has_capability_or_fail(stream->get_device(),
        //                              {sycl::aspect::fp16});

        ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                                  sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
                [=](sycl::nd_item<3> item_ct1) {
                    cpy_f32_f16<cpy_1_i32_i32>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                               nb10, nb11, nb12, nb13, item_ct1);
                });
        });
    }
}

static void ggml_cpy_f32_i32_sycl(const char * cx,
                                  char *       cdst,
                                  const int    ne,
                                  const int    ne00,
                                  const int    ne01,
                                  const int    ne02,
                                  const int    nb00,
                                  const int    nb01,
                                  const int    nb02,
                                  const int    nb03,
                                  const int    ne10,
                                  const int    ne11,
                                  const int    ne12,
                                  const int    nb10,
                                  const int    nb11,
                                  const int    nb12,
                                  const int    nb13,
                                  queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_f32_f16<cpy_1_f32_i32>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                           nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

static void ggml_cpy_i32_f32_sycl(const char * cx,
                                  char *       cdst,
                                  const int    ne,
                                  const int    ne00,
                                  const int    ne01,
                                  const int    ne02,
                                  const int    nb00,
                                  const int    nb01,
                                  const int    nb02,
                                  const int    nb03,
                                  const int    ne10,
                                  const int    ne11,
                                  const int    ne12,
                                  const int    nb10,
                                  const int    nb11,
                                  const int    nb12,
                                  const int    nb13,
                                  queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_f32_f16<cpy_1_i32_f32>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                           nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

static void ggml_cpy_f32_bf16_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_f32_f16<cpy_1_f32_bf16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                            nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

static void ggml_cpy_f16_bf16_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_f32_f16<cpy_1_f16_bf16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                            nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

static void ggml_cpy_bf16_bf16_sycl(const char * cx,
                                    char *       cdst,
                                    const int    ne,
                                    const int    ne00,
                                    const int    ne01,
                                    const int    ne02,
                                    const int    nb00,
                                    const int    nb01,
                                    const int    nb02,
                                    const int    nb03,
                                    const int    ne10,
                                    const int    ne11,
                                    const int    ne12,
                                    const int    nb10,
                                    const int    nb11,
                                    const int    nb12,
                                    const int    nb13,
                                    queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_f32_f16<cpy_1_bf16_bf16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                             nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

static void ggml_cpy_bf16_f16_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_f32_f16<cpy_1_bf16_f16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                            nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

static void ggml_cpy_bf16_f32_sycl(const char * cx,
                                   char *       cdst,
                                   const int    ne,
                                   const int    ne00,
                                   const int    ne01,
                                   const int    ne02,
                                   const int    nb00,
                                   const int    nb01,
                                   const int    nb02,
                                   const int    nb03,
                                   const int    ne10,
                                   const int    ne11,
                                   const int    ne12,
                                   const int    nb10,
                                   const int    nb11,
                                   const int    nb12,
                                   const int    nb13,
                                   queue_ptr    stream) {
    const int num_blocks = (ne + SYCL_CPY_BLOCK_SIZE - 1) / SYCL_CPY_BLOCK_SIZE;
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_f32_f16<cpy_1_bf16_f32>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                            nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

static void ggml_cpy_q8_0_q8_0(const char * cx,
                               char *       cdst,
                               const int    ne,
                               const int    ne00,
                               const int    ne01,
                               const int    ne02,
                               const int    nb00,
                               const int    nb01,
                               const int    nb02,
                               const int    nb03,
                               const int    ne10,
                               const int    ne11,
                               const int    ne12,
                               const int    nb10,
                               const int    nb11,
                               const int    nb12,
                               const int    nb13,
                               queue_ptr    stream) {
    const int num_blocks = ceil_div(ne, SYCL_CPY_BLOCK_SIZE);
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_q_q<block_q8_0, QK8_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                           nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

static void ggml_cpy_q5_0_q5_0(const char * cx,
                               char *       cdst,
                               const int    ne,
                               const int    ne00,
                               const int    ne01,
                               const int    ne02,
                               const int    nb00,
                               const int    nb01,
                               const int    nb02,
                               const int    nb03,
                               const int    ne10,
                               const int    ne11,
                               const int    ne12,
                               const int    nb10,
                               const int    nb11,
                               const int    nb12,
                               const int    nb13,
                               queue_ptr    stream) {
    const int num_blocks = ceil_div(ne, SYCL_CPY_BLOCK_SIZE);
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_q_q<block_q5_0, QK5_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                           nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

static void ggml_cpy_q5_1_q5_1(const char * cx,
                               char *       cdst,
                               const int    ne,
                               const int    ne00,
                               const int    ne01,
                               const int    ne02,
                               const int    nb00,
                               const int    nb01,
                               const int    nb02,
                               const int    nb03,
                               const int    ne10,
                               const int    ne11,
                               const int    ne12,
                               const int    nb10,
                               const int    nb11,
                               const int    nb12,
                               const int    nb13,
                               queue_ptr    stream) {
    const int num_blocks = ceil_div(ne, SYCL_CPY_BLOCK_SIZE);

    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_q_q<block_q5_1, QK5_1>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                           nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

static void ggml_cpy_q4_0_q4_0(const char * cx,
                               char *       cdst,
                               const int    ne,
                               const int    ne00,
                               const int    ne01,
                               const int    ne02,
                               const int    nb00,
                               const int    nb01,
                               const int    nb02,
                               const int    nb03,
                               const int    ne10,
                               const int    ne11,
                               const int    ne12,
                               const int    nb10,
                               const int    nb11,
                               const int    nb12,
                               const int    nb13,
                               queue_ptr    stream) {
    const int num_blocks = ceil_div(ne, SYCL_CPY_BLOCK_SIZE);
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_q_q<block_q4_0, QK4_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                           nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

static void ggml_cpy_q4_1_q4_1(const char * cx,
                               char *       cdst,
                               const int    ne,
                               const int    ne00,
                               const int    ne01,
                               const int    ne02,
                               const int    nb00,
                               const int    nb01,
                               const int    nb02,
                               const int    nb03,
                               const int    ne10,
                               const int    ne11,
                               const int    ne12,
                               const int    nb10,
                               const int    nb11,
                               const int    nb12,
                               const int    nb13,
                               queue_ptr    stream) {
    const int num_blocks = ceil_div(ne, SYCL_CPY_BLOCK_SIZE);
    ggml_sycl_profile_op(*stream, "sycl.cpy", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                cpy_q_q<block_q4_1, QK4_1>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                           nb10, nb11, nb12, nb13, item_ct1);
            });
    });
}

// Row-contig fast path is eligible when the outer shape matches element-for-
// element between src0 and src1 and each tensor's innermost dimension is
// densely packed (nb[0] == its own element size -- true for plain scalar
// types, never true for quantized blocks). That is exactly what lets a row's
// base offset be computed once instead of every element re-deriving it.
static bool ggml_sycl_cpy_row_contig_eligible(const ggml_tensor * src0, const ggml_tensor * src1) {
    if (src0->ne[0] != src1->ne[0] || src0->ne[1] != src1->ne[1] || src0->ne[2] != src1->ne[2] ||
        src0->ne[3] != src1->ne[3]) {
        return false;
    }
    return (size_t) src0->nb[0] == ggml_type_size(src0->type) && (size_t) src1->nb[0] == ggml_type_size(src1->type);
}

void ggml_sycl_cpy(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) try {
    const ggml_tensor * src0 = dst.src(0).raw();
    const ggml_tensor * src1 = dst.raw();

    scope_op_debug_print scope_dbg_print(__func__, src1, /*num_src=*/0, debug_get_tensor_str("\tsrc0", src0));
    const int64_t        ne = ggml_nelements(src0);
    GGML_ASSERT(ne == ggml_nelements(src1));
    // the cpy kernels index in 32-bit
    GGML_ASSERT(ne <= INT32_MAX);

    GGML_TENSOR_BINARY_OP_LOCALS01;

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr     main_stream = ctx.stream();
    const int     device      = ctx.device;
    // Debug: check if stream is using TP context
    sycl::queue * tp_queue    = ggml_sycl_get_tp_queue(device);
    GGML_SYCL_DEBUG("[CPY] device=%d main_stream=%p tp_queue=%p (match=%d)\n", device, (void *) main_stream,
                    (void *) tp_queue, main_stream == tp_queue);

    // Use device-specific pointers for TP mode (KV cache is allocated per-device)
    char * src0_ddc = (char *) ggml_sycl_get_data_ptr(src0, device);
    char * src1_ddc = (char *) ggml_sycl_get_data_ptr(src1, device);

    // Check memory types. Staging allocation below uses the TP queue when one
    // is active so host-pinned USM is allocated from the shared TP context.
    // Fast path: if data_device is cached, the pointer is device USM.
    // Avoids expensive sycl::get_pointer_type() driver round-trips.
    auto fast_alloc = [device](const ggml_tensor * t, const void * ptr) -> sycl::usm::alloc {
        if (t && t->extra) {
            auto * extra = static_cast<ggml_tensor_extra_gpu *>(t->extra);
            if (extra->data_device_ptr(device) != nullptr) {
                return sycl::usm::alloc::device;
            }
        }
        return ptr ? ggml_sycl_get_alloc_type(const_cast<void *>(ptr)) : sycl::usm::alloc::unknown;
    };
    sycl::usm::alloc src0_type = fast_alloc(src0, src0_ddc);
    sycl::usm::alloc src1_type = fast_alloc(src1, src1_ddc);
    GGML_SYCL_DEBUG("[CPY DEBUG] device=%d src0=%s(%p, usm=%d) -> src1=%s(%p, usm=%d) size=%zu\n", device,
                    src0->name[0] ? src0->name : "?", (void *) src0_ddc, (int) src0_type,
                    src1->name[0] ? src1->name : "?", (void *) src1_ddc, (int) src1_type, ggml_nbytes(src0));

    // Handle non-USM source memory (regular CPU memory that device can't access directly)
    // This can happen with graph input tensors in TP mode
    // In TP mode with shared-context queues, tensors still pointing at the raw
    // host storage field (mmap'd/CPU memory) can't be accessed and need staging.
    // The pointer type check is unreliable because Level Zero may report mmap'd memory
    // as "host" type. Instead, check if the source came from the raw host field
    // rather than a GPU-specific device pointer.
    char *                staged_src = nullptr;
    ggml_sycl::mem_handle staged_owner{};
    bool                  dst_is_device = (src1_type == sycl::usm::alloc::device);

    // Source needs staging if:
    // 1. We're in TP mode with shared-context queues
    // 2. Source is using the raw host field (not GPU-specific extra->data_device)
    // 3. Destination is device memory
    bool src_is_from_tensor_data = (src0_ddc == static_cast<const char *>(ggml_sycl_host_data(src0)));
    bool needs_staging =
        (src_is_from_tensor_data && dst_is_device && g_sycl_tp_config.enabled && g_sycl_tp_config.world_size > 1);
    GGML_SYCL_DEBUG("[CPY STAGING CHECK] device=%d needs_staging=%d src0_type=%d dst_is_device=%d\n", device,
                    needs_staging, (int) src0_type, dst_is_device);
    if (needs_staging) {
        // Source is not USM, destination is USM - stage through host-pinned USM
        // owned by unified_alloc/mem_handle. In TP mode, prefer the TP queue so
        // the allocation uses the shared TP context.
        size_t nbytes = ggml_nbytes(src0);
        GGML_SYCL_DEBUG("[CPY] Staging %zu bytes for device %d\n", nbytes, device);

        sycl::queue * alloc_stream = tp_queue ? tp_queue : main_stream;
        if (!alloc_stream ||
            !ggml_sycl_cpy_alloc_host_stage(nbytes, *alloc_stream, device, "cpy_staging", staged_owner)) {
            GGML_LOG_ERROR("[CPY] Failed to allocate staging buffer: %.1f MB for device %d\n",
                           nbytes / (1024.0 * 1024.0), device);
            return;
        }
        auto resolved = staged_owner.resolve(device);
        staged_src    = static_cast<char *>(resolved.ptr);
        GGML_SYCL_DEBUG("[CPY] Allocated staging buffer at %p for device %d\n", (void *) staged_src, device);
        // Copy from CPU memory to USM memory
        std::memcpy(staged_src, src0_ddc, nbytes);
        GGML_SYCL_DEBUG("[CPY] memcpy to staging buffer completed\n");
        // Use staged buffer as source for the rest of the copy
        src0_ddc = staged_src;
    }

    if ((src0->type == src1->type) && (ggml_is_contiguous(src0) && ggml_is_contiguous(src1))) {
        GGML_SYCL_DEBUG("[CPY device=%d] memcpy path: %p -> %p (%zu bytes)\n", device, (void *) src0_ddc,
                        (void *) src1_ddc, ggml_nbytes(src0));
        ggml_sycl_graph_safe_memcpy(*main_stream, src1_ddc, src0_ddc, ggml_nbytes(src0));
        GGML_SYCL_DEBUG("[CPY device=%d] memcpy submitted\n", device);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        if (ggml_sycl_cpy_row_contig_eligible(src0, src1)) {
            ggml_cpy_f32_f32_row_sycl(src0_ddc, src1_ddc, ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03, nb10, nb11,
                                      nb12, nb13, main_stream);
        } else {
            ggml_cpy_f32_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                  nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F16) {
        if (ggml_sycl_cpy_row_contig_eligible(src0, src1)) {
            ggml_cpy_f32_f16_row_sycl(src0_ddc, src1_ddc, ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03, nb10, nb11,
                                      nb12, nb13, main_stream);
        } else {
            ggml_cpy_f32_f16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                  nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_Q8_0) {
        ggml_cpy_f32_q8_0_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_Q4_0) {
        ggml_cpy_f32_q4_0_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_Q4_1) {
        ggml_cpy_f32_q4_1_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32) {
        if (ggml_sycl_cpy_row_contig_eligible(src0, src1)) {
            ggml_cpy_f16_f32_row_sycl(src0_ddc, src1_ddc, ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03, nb10, nb11,
                                      nb12, nb13, main_stream);
        } else {
            ggml_cpy_f16_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                  nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16) {
        if (ggml_sycl_cpy_row_contig_eligible(src0, src1)) {
            ggml_cpy_f16_f16_row_sycl(src0_ddc, src1_ddc, ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03, nb10, nb11,
                                      nb12, nb13, main_stream);
        } else {
            ggml_cpy_f16_f16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                  nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_I16 && src1->type == GGML_TYPE_I16) {
        ggml_cpy_i16_i16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32) {
        ggml_cpy_i32_i32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I32) {
        ggml_cpy_f32_i32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_i32_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_BF16) {
        ggml_cpy_f32_bf16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_BF16) {
        ggml_cpy_f16_bf16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16) {
        ggml_cpy_bf16_bf16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F16) {
        ggml_cpy_bf16_f16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_bf16_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_0 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q4_0_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_1 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q4_1_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q8_0_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_Q5_0) {
        ggml_cpy_f32_q5_0_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_0 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q5_0_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_Q5_1) {
        ggml_cpy_f32_q5_1_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_1 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q5_1_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_IQ4_NL) {
        ggml_cpy_f32_iq4_nl_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                 nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_Q8_0) {
        ggml_cpy_q8_0_q8_0(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                           nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_0 && src1->type == GGML_TYPE_Q5_0) {
        ggml_cpy_q5_0_q5_0(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                           nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_1 && src1->type == GGML_TYPE_Q5_1) {
        ggml_cpy_q5_1_q5_1(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                           nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_0 && src1->type == GGML_TYPE_Q4_0) {
        ggml_cpy_q4_0_q4_0(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                           nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_1 && src1->type == GGML_TYPE_Q4_1) {
        ggml_cpy_q4_1_q4_1(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                           nb11, nb12, nb13, main_stream);
    } else {
        GGML_LOG_ERROR("%s: unsupported type combination (%s to %s)\n", __func__, ggml_type_name(src0->type),
                       ggml_type_name(src1->type));
        GGML_ABORT("fatal error");
    }

    // Free staging buffer if used (need to wait for kernel to complete first)
    if (staged_src != nullptr) {
        main_stream->wait();
        staged_owner = {};
    }
} catch (const sycl::exception & exc) {
    // llama.cpp-o3h1 commit 6 (spec review F2, c-53u5): the commit-3
    // census stopped at ggml-sycl.cpp; this CPY dispatch catch is
    // the identical print-then-end-the-process shape the census was
    // supposed to reach. ctx is directly available; dst.raw() is
    // const ggml_tensor* by sycl_tensor's design (it wraps a const
    // pointer unconditionally, not just when the sycl_tensor object
    // itself is const), but the object it was actually built from
    // (ggml_sycl_compute_forward's safe_dst, ggml-sycl.cpp) wraps the
    // outer, genuinely non-const `ggml_tensor * dst` -- so recovering
    // that constness here is not UB, just undoing sycl_tensor's read-only
    // view for the one call (ggml_sycl_cpu_fallback_graph, downstream of
    // the shared helper) that legitimately needs to write dst's result.
    if (ggml_sycl_try_dispatch_resource_exhaustion_fallback(ctx, const_cast<ggml_tensor *>(dst.raw()), exc)) {
        return;
    }
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    ggml_sycl_fatal_exit(ggml_sycl_fatal_exit_code(exc.what()), "ggml_sycl_cpy");
}

void ggml_sycl_dup(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_cpy(ctx, ggml_sycl::sycl_tensor(dst, ctx.device));
}
