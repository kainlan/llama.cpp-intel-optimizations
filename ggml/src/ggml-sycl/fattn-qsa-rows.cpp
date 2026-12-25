//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//
// Flash attention over a K/V row list: a work-group takes one (query row, K/V head, split of the list) and reads only
// the listed cells, TILE at a time. Its query heads are one subgroup each. Lane l of a subgroup scores entry l of the
// tile and accumulates the output elements j * 16 + l. A list longer than one split is merged by a second kernel.
#include "fattn-qsa-rows-kernel.hpp"
#include "sycl-kernel-profiler.hpp"

#include <limits>

namespace ggml_sycl {
namespace qsa_rows {

template <typename T, int HeadDim> class kernel_score;
class kernel_merge;

template <typename T, int HeadDim>
static sycl::event launch_score(sycl::queue & queue, const plan & p, const args & a) {
    constexpr int K_ROW = HeadDim + K_PAD;
    constexpr int ACC   = HeadDim / SUBGROUP;

    return ggml_sycl_profile_op(queue, "fattn.qsa_rows", [&] {
        return queue.submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1>   q_slm(sycl::range<1>(p.group * HeadDim), cgh);
            sycl::local_accessor<T, 1>       k_slm(sycl::range<1>(TILE * K_ROW), cgh);
            sycl::local_accessor<T, 1>       v_slm(sycl::range<1>(TILE * HeadDim), cgh);
            sycl::local_accessor<int32_t, 1> c_slm(sycl::range<1>(TILE), cgh);

            const size_t local  = (size_t) p.group * SUBGROUP;
            const size_t global = (size_t) p.n_work_groups * local;

            cgh.parallel_for<kernel_score<T, HeadDim>>(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(local)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const sycl::sub_group sg   = it.get_sub_group();
                    const int             lid  = (int) it.get_local_linear_id();
                    const int             lane = (int) sg.get_local_linear_id();
                    const int             g    = (int) sg.get_group_linear_id();

                    const int wg     = (int) it.get_group_linear_id();
                    const int split  = wg % p.n_splits;
                    const int kvh    = (wg / p.n_splits) % p.n_head_kv;
                    const int r      = wg / p.n_splits / p.n_head_kv;
                    const int stream = r / p.n_batch;
                    const int row    = r % p.n_batch;
                    const int head   = kvh * p.group + g;

                    for (int i = lid; i < p.group * HeadDim; i += (int) local) {
                        const char * src =
                            a.q + row * a.qnb1 + (kvh * p.group + i / HeadDim) * a.qnb2 + stream * a.qnb3;
                        q_slm[i] = a.q_f16 ? (float) ((const sycl::half *) src)[i % HeadDim] :
                                             ((const float *) src)[i % HeadDim];
                    }

                    const char * list   = a.rows + stream * a.rnb1;
                    const char * bias   = a.mask + row * a.mnb1 + (head % a.mne2) * a.mnb2 + (stream % a.mne3) * a.mnb3;
                    constexpr float NEG = -std::numeric_limits<float>::infinity();
                    float           max_s = NEG;
                    float           sum_w = 0.0f;
                    float           acc[ACC];
                    for (int j = 0; j < ACC; ++j) {
                        acc[j] = 0.0f;
                    }

                    const int64_t tile0 = split * p.tiles_per_split;
                    const int64_t tile1 = sycl::min(tile0 + p.tiles_per_split, p.n_tiles);
                    for (int64_t t = tile0; t < tile1; ++t) {
                        sycl::group_barrier(it.get_group());
                        if (lid < TILE) {
                            const int64_t e = t * TILE + lid;
                            int32_t       c = -1;
                            if (e < p.n_cells) {
                                c = ((const int32_t *) list)[e];
                            }
                            c_slm[lid] = c >= 0 && c < a.n_kv ? c : -1;
                        }
                        sycl::group_barrier(it.get_group());
                        for (int i = lid; i < TILE * HeadDim; i += (int) local) {
                            const int     entry = i / HeadDim;
                            const int     d     = i % HeadDim;
                            const int32_t c     = c_slm[entry];
                            if (c >= 0) {
                                k_slm[entry * K_ROW + d] = ((const T *) (a.k + c * a.knb1 + kvh * a.knb2))[d];
                                v_slm[i]                 = ((const T *) (a.v + c * a.vnb1 + kvh * a.vnb2))[d];
                            }
                        }
                        sycl::group_barrier(it.get_group());

                        float score = NEG;
                        if (c_slm[lane] >= 0) {
                            const float m =
                                (float) *(const sycl::half *) (bias + (t * TILE + lane) * sizeof(sycl::half));
                            if (m != NEG) {
                                float dot = 0.0f;
                                for (int d = 0; d < HeadDim; ++d) {
                                    dot += q_slm[g * HeadDim + d] * (float) k_slm[lane * K_ROW + d];
                                }
                                score = dot * a.scale + m;
                            }
                        }

                        const float tile_max = sycl::reduce_over_group(sg, score, sycl::maximum<float>());
                        if (tile_max == NEG) {
                            continue;
                        }
                        const float new_max = sycl::max(max_s, tile_max);
                        const float keep    = max_s == NEG ? 0.0f : sycl::exp(max_s - new_max);
                        const float w       = score == NEG ? 0.0f : sycl::exp(score - new_max);
                        max_s               = new_max;
                        sum_w               = sum_w * keep + sycl::reduce_over_group(sg, w, sycl::plus<float>());
                        for (int j = 0; j < ACC; ++j) {
                            acc[j] *= keep;
                        }
                        for (int l = 0; l < TILE; ++l) {
                            const float wl = sycl::group_broadcast(sg, w, l);
                            // a dead entry has no staged V
                            if (wl != 0.0f) {
                                for (int j = 0; j < ACC; ++j) {
                                    acc[j] += wl * (float) v_slm[l * HeadDim + j * SUBGROUP + lane];
                                }
                            }
                        }
                    }

                    if (p.n_splits == 1) {
                        float * out = a.dst + (size_t) (r * p.n_head + head) * HeadDim;
                        for (int j = 0; j < ACC; ++j) {
                            out[j * SUBGROUP + lane] = sum_w > 0.0f ? acc[j] / sum_w : 0.0f;
                        }
                    } else {
                        float * out = a.partial + (size_t) ((r * p.n_head + head) * p.n_splits + split) * (HeadDim + 2);
                        if (lane < 2) {
                            out[lane] = lane == 0 ? max_s : sum_w;
                        }
                        for (int j = 0; j < ACC; ++j) {
                            out[2 + j * SUBGROUP + lane] = acc[j];
                        }
                    }
                });
        });
    });
}

static sycl::event launch_merge(sycl::queue & queue, const plan & p, const args & a, sycl::event score) {
    return ggml_sycl_profile_op(queue, "fattn.qsa_merge", [&] {
        return queue.submit([&](sycl::handler & cgh) {
            cgh.depends_on(score);
            const sycl::range<2> items((size_t) p.n_query_rows * p.n_head, p.head_dim);
            cgh.parallel_for<kernel_merge>(items, [=](sycl::item<2> it) {
                const size_t    rh     = it.get_id(0);
                const size_t    d      = it.get_id(1);
                const size_t    stride = p.head_dim + 2;
                const float *   part   = a.partial + rh * p.n_splits * stride;
                constexpr float NEG    = -std::numeric_limits<float>::infinity();

                float max_s = NEG;
                for (int s = 0; s < p.n_splits; ++s) {
                    max_s = sycl::max(max_s, part[s * stride]);
                }
                float sum_w = 0.0f;
                float acc   = 0.0f;
                for (int s = 0; s < p.n_splits; ++s) {
                    const float m = part[s * stride];
                    if (m != NEG) {
                        const float keep = sycl::exp(m - max_s);
                        sum_w += keep * part[s * stride + 1];
                        acc += keep * part[s * stride + 2 + d];
                    }
                }
                a.dst[rh * p.head_dim + d] = sum_w > 0.0f ? acc / sum_w : 0.0f;
            });
        });
    });
}

sycl::event launch(sycl::queue & queue, const plan & p, const args & a) {
    sycl::event score;
    switch (p.head_dim) {
        case 64:
            score = launch_score<sycl::half, 64>(queue, p, a);
            break;
        case 128:
            score = launch_score<sycl::half, 128>(queue, p, a);
            break;
        default:
            score = launch_score<sycl::half, 256>(queue, p, a);
            break;
    }
    return p.n_splits == 1 ? score : launch_merge(queue, p, a, score);
}

}  // namespace qsa_rows
}  // namespace ggml_sycl
