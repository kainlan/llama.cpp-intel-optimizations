//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#include "ggml.h"

#include "concat.hpp"
#include "sycl-kernel-profiler.hpp"

static inline size_t elem_size(ggml_type t) {
    return ggml_type_size(t) / ggml_blck_size(t);
}

template <typename T>
static void concat_T_dim0(const T *x, const T *y, T *dst,
                            const int ne0, const int ne00,
                            const sycl::nd_item<3> &item_ct1) {
  int nidx = item_ct1.get_local_id(2) +
             item_ct1.get_group(2) * item_ct1.get_local_range(2);
  if (nidx >= ne0) {
    return;
  }
  // operation
  int offset_dst = nidx + item_ct1.get_group(1) * ne0 +
                   item_ct1.get_group(0) * ne0 * item_ct1.get_group_range(1);
  if (nidx < ne00) { // src0
    int offset_src = nidx + item_ct1.get_group(1) * ne00 +
                     item_ct1.get_group(0) * ne00 * item_ct1.get_group_range(1);
    dst[offset_dst] = x[offset_src];
  } else {
    int offset_src =
        nidx - ne00 + item_ct1.get_group(1) * (ne0 - ne00) +
        item_ct1.get_group(0) * (ne0 - ne00) * item_ct1.get_group_range(1);
    dst[offset_dst] = y[offset_src];
  }
}

template <typename T>
static void concat_T_dim1(const T *x, const T *y, T *dst,
                            const int ne0, const int ne01,
                            const sycl::nd_item<3> &item_ct1) {
  int nidx = item_ct1.get_local_id(2) +
             item_ct1.get_group(2) * item_ct1.get_local_range(2);
  if (nidx >= ne0) {
    return;
  }
  // operation
  int offset_dst = nidx + item_ct1.get_group(1) * ne0 +
                   item_ct1.get_group(0) * ne0 * item_ct1.get_group_range(1);
  if (item_ct1.get_group(1) < (size_t) ne01) { // src0
    int offset_src =
        nidx + item_ct1.get_group(1) * ne0 + item_ct1.get_group(0) * ne0 * ne01;
    dst[offset_dst] = x[offset_src];
  } else {
    int offset_src =
        nidx + (item_ct1.get_group(1) - ne01) * ne0 +
        item_ct1.get_group(0) * ne0 * (item_ct1.get_group_range(1) - ne01);
    dst[offset_dst] = y[offset_src];
  }
}

template <typename T>
static void concat_T_dim2(const T *x, const T *y, T *dst,
                            const int ne0, const int ne02,
                            const sycl::nd_item<3> &item_ct1) {
  int nidx = item_ct1.get_local_id(2) +
             item_ct1.get_group(2) * item_ct1.get_local_range(2);
  if (nidx >= ne0) {
    return;
  }
  // operation
  int offset_dst = nidx + item_ct1.get_group(1) * ne0 +
                   item_ct1.get_group(0) * ne0 * item_ct1.get_group_range(1);
  if (item_ct1.get_group(0) < (size_t) ne02) { // src0
    int offset_src = nidx + item_ct1.get_group(1) * ne0 +
                     item_ct1.get_group(0) * ne0 * item_ct1.get_group_range(1);
    dst[offset_dst] = x[offset_src];
  } else {
    int offset_src =
        nidx + item_ct1.get_group(1) * ne0 +
        (item_ct1.get_group(0) - ne02) * ne0 * item_ct1.get_group_range(1);
    dst[offset_dst] = y[offset_src];
  }
}

template <typename T>
static void concat_T_sycl(const T *x, const T *y, T *dst,
                            int ne00, int ne01, int ne02, int ne0, int ne1,
                            int ne2, int dim, queue_ptr stream) {
  int num_blocks = (ne0 + SYCL_CONCAT_BLOCK_SIZE - 1) / SYCL_CONCAT_BLOCK_SIZE;
  sycl::range<3> gridDim(ne2, ne1, num_blocks);
  switch (dim) {
  case 0:
      ggml_sycl_profile_op(*stream, "sycl.concat", [&] {
          return stream->parallel_for(
              sycl::nd_range<3>(gridDim * sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE),
                                sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE)),
              [=](sycl::nd_item<3> item_ct1) { concat_T_dim0<T>(x, y, dst, ne0, ne00, item_ct1); });
      });
      break;
  case 1:
      ggml_sycl_profile_op(*stream, "sycl.concat", [&] {
          return stream->parallel_for(
              sycl::nd_range<3>(gridDim * sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE),
                                sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE)),
              [=](sycl::nd_item<3> item_ct1) { concat_T_dim1<T>(x, y, dst, ne0, ne01, item_ct1); });
      });
      break;
  // dim >=2 will be dispatched to the default path
  default:
      ggml_sycl_profile_op(*stream, "sycl.concat", [&] {
          return stream->parallel_for(
              sycl::nd_range<3>(gridDim * sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE),
                                sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE)),
              [=](sycl::nd_item<3> item_ct1) { concat_T_dim2<T>(x, y, dst, ne0, ne02, item_ct1); });
      });
      break;
  }
}

// non-contiguous kernel (slow)
template<typename T>
static void concat_T_sycl_non_cont(
    queue_ptr stream, const char *src0, const char *src1, char *dst,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, uint64_t nb00,
    uint64_t nb01, uint64_t nb02, uint64_t nb03, int64_t /*ne10*/,
    int64_t /*ne11*/, int64_t /*ne12*/, int64_t /*ne13*/, uint64_t nb10,
    uint64_t nb11, uint64_t nb12, uint64_t nb13, int64_t ne0, int64_t ne1,
    int64_t ne2, int64_t ne3, uint64_t nb0, uint64_t nb1, uint64_t nb2,
    uint64_t nb3, int32_t dim) {
  sycl::range<3> gridDim(ne3, ne2, ne1);
  // One work-group of SYCL_CONCAT_BLOCK_SIZE lanes per (i3, i2, i1) row; the kernel strides i0 by the local range.
  // (1,1,1) ran every row on a single lane.
  ggml_sycl_profile_op(*stream, "sycl.concat", [&] {
      return stream->parallel_for(
          sycl::nd_range<3>(gridDim * sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE),
                            sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE)),
          [=](sycl::nd_item<3> item_ct1) {
              int64_t i3 = item_ct1.get_group(0);
              int64_t i2 = item_ct1.get_group(1);
              int64_t i1 = item_ct1.get_group(2);

              int64_t o[4] = { 0, 0, 0, 0 };
              o[dim]       = dim == 0 ? ne00 : (dim == 1 ? ne01 : (dim == 2 ? ne02 : ne03));

              const T * x;

              for (int i0 = item_ct1.get_local_id(2); i0 < ne0; i0 += item_ct1.get_local_range(2)) {
                  if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
                      x = (const T *) (src0 + (i3) *nb03 + (i2) *nb02 + (i1) *nb01 + (i0) *nb00);
                  } else {
                      x = (const T *) (src1 + (i3 - o[3]) * nb13 + (i2 - o[2]) * nb12 + (i1 - o[1]) * nb11 +
                                       (i0 - o[0]) * nb10);
                  }

                  T * y = (T *) (dst + i3 * nb3 + i2 * nb2 + i1 * nb1 + i0 * nb0);

                  *y = *x;
              }
          });
  });
}

template <typename T>
void concat_impl_sycl(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst.raw(), /*num_src=*/2);
    auto                 src0   = dst.src(0);
    auto                 src1   = dst.src(1);
    queue_ptr            stream = ctx.stream();

    const int32_t dim = static_cast<const int32_t *>(dst.op_params())[0];

    if (src0.is_contiguous() && src1.is_contiguous()) {
        const T * src0_d = src0.resolve_as<const T>();
        const T * src1_d = src1.resolve_as<const T>();
        T * dst_d = dst.resolve_as<T>();
        size_t type_size = elem_size(dst.type());
        if (dim != 3) {
            for (int i3 = 0; i3 < dst.ne(3); i3++) {
                concat_T_sycl<T>(src0_d + i3 * (src0.nb(3) / type_size), src1_d + i3 * (src1.nb(3) / type_size),
                                dst_d + i3 * (dst.nb(3) / type_size), src0.ne(0), src0.ne(1), src0.ne(2), dst.ne(0),
                                dst.ne(1), dst.ne(2), dim, stream);
            }
        } else {
            const size_t size0 = src0.nbytes();
            const size_t size1 = src1.nbytes();

            // No host wait: the compute stream is in-order, so whatever consumes dst is ordered after
            // both copies. A wait here is what kept CONCAT out of recorded graphs (llama.cpp-qhfp).
            // The assert keeps that order a checked fact rather than an assumption, the way the planned-scratch
            // path does it: check_queue_order (ggml-sycl.cpp, the block-exec dense path) aborts unless copies and
            // kernels share one in-order queue, and that precedent is why a slice may be reused with no wait.
            GGML_ASSERT(stream->has_property<sycl::property::queue::in_order>());
            SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_graph_safe_memcpy(*stream, dst_d, src0_d, size0)));
            SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_graph_safe_memcpy(*stream, dst_d + size0 / type_size, src1_d, size1)));
        }
    } else {
        concat_T_sycl_non_cont<T>(stream, static_cast<const char *>(src0.resolve_ptr()),
                                 static_cast<const char *>(src1.resolve_ptr()), static_cast<char *>(dst.resolve_ptr()),
                                 src0.ne(0), src0.ne(1), src0.ne(2), src0.ne(3), src0.nb(0), src0.nb(1),
                                 src0.nb(2), src0.nb(3), src1.ne(0), src1.ne(1), src1.ne(2), src1.ne(3),
                                 src1.nb(0), src1.nb(1), src1.nb(2), src1.nb(3), dst.ne(0), dst.ne(1), dst.ne(2),
                                 dst.ne(3), dst.nb(0), dst.nb(1), dst.nb(2), dst.nb(3), dim);
    }
}

// Mirror of the type switch in ggml_sycl_op_concat below, for
// ggml_backend_sycl_device_supports_op.  It lives HERE, in the same translation
// unit, on purpose: GGML_SYCL_HAS_BF16 is defined per-TU (convert.cpp:14-19 is
// the only #define in the tree, and nothing concat.cpp includes pulls it in), so
// a copy of this switch written in ggml-sycl.cpp could disagree with the one
// that actually runs.  Compiled side by side, the two cannot drift.
//
// Anything outside this set reaches the trailing `GGML_ASSERT(false)` and aborts
// the process rather than deferring to another backend.  CUDA implements the
// quantized cases (ggml-cuda.cu:4809-4831 admits any quantized type whose
// sources are contiguous and block-aligned), so declining them is a real SYCL
// capability gap, recorded on llama.cpp-oin0 -- not merely an assert mismatch.
bool ggml_sycl_concat_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
#endif
        case GGML_TYPE_I32:
        case GGML_TYPE_I16:
        case GGML_TYPE_I64:
        case GGML_TYPE_I8:
            return true;
        default:
            return false;
    }
}

void ggml_sycl_op_concat(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {

    switch (dst.type()) {
    case GGML_TYPE_F32:
        concat_impl_sycl<float>(ctx, dst);
        break;
    case GGML_TYPE_F16:
        concat_impl_sycl<sycl::half>(ctx, dst);
        break;
#ifdef GGML_SYCL_HAS_BF16
    case GGML_TYPE_BF16:
        concat_impl_sycl<sycl::ext::oneapi::bfloat16>(ctx, dst);
        break;
#endif
    case GGML_TYPE_I32:
        concat_impl_sycl<int32_t>(ctx, dst);
        break;
    case GGML_TYPE_I16:
        concat_impl_sycl<int16_t>(ctx, dst);
        break;
    case GGML_TYPE_I64:
        concat_impl_sycl<int64_t>(ctx, dst);
        break;
    case GGML_TYPE_I8:
        concat_impl_sycl<int8_t>(ctx, dst);
        break;
    default:
        fprintf(stderr, "%s: unsupported types: dst: %s\n", __func__, ggml_type_name(dst.type()));
        GGML_ASSERT(false);
    }
}
