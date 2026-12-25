//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//
// Flash attention over a K/V row list: only the listed cells are read. A list cut into several splits is merged by a
// second kernel.
//
// SG16: a work-group takes one (query row, K/V head, split of the list) and reads TILE cells at a time. Its query heads
// are one subgroup each. Lane l of a subgroup scores entry l of the tile and accumulates the output elements j * 16 + l.
//
// The ESIMD variants: a thread takes one or two query heads and a part of the list and runs the online softmax of the
// masked kernel over it, one row of K and V in registers ahead. The threads of a work-group that hold the same heads
// merge their parts in SLM. A cell that is negative, past the K/V or masked -inf for every head of the thread is neither
// loaded nor prefetched.
#include "fattn-esimd-f16.hpp"
#include "fattn-qsa-rows-kernel.hpp"
#include "sycl-kernel-profiler.hpp"

#include <cfloat>
#include <limits>

namespace ggml_sycl {
namespace qsa_rows {

template <typename T, int HeadDim> class kernel_score;
template <typename T, int HeadDim, int Heads, int Slots, bool Prefetch, bool Share> class kernel_esimd;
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

constexpr int WINDOW     = 32;  // list entries gathered at once; a thread holds two windows
constexpr int CHUNK      = 64;  // lanes of one arithmetic step, so that a row of floats does not spill
constexpr int SLOT_EXTRA = 16;  // floats after the weighted sums of an SLM slot: max, weight sum, padding

static_assert(PREFETCH_CELLS < WINDOW, "the prefetched entry must lie in the two windows");

// Fills the window of list entries [base, base + WINDOW) at cw[at..]: the cell, -1 where the entry is past the list,
// negative, past the K/V or masked -inf for every head; and the mask value of each head.
template <int Heads>
static inline void qsa_load_window(esimd::simd<int, 2 * WINDOW> &           cw,
                                   esimd::simd<float, Heads * 2 * WINDOW> & mw,
                                   int                                      at,
                                   int                                      base,
                                   int                                      n_cells,
                                   int                                      n_kv,
                                   const int32_t *                          list,
                                   const sycl::half * const (&bias)[Heads]) {
    const esimd::simd<int, WINDOW>      entry(base, 1);
    const esimd::simd_mask<WINDOW>      in_list = entry < n_cells;
    const esimd::simd<uint32_t, WINDOW> index   = esimd::convert<uint32_t>(entry);

    esimd::simd<int, WINDOW> cell = esimd::gather<int32_t, WINDOW>(list, index * (uint32_t) sizeof(int32_t), in_list,
                                                                   esimd::simd<int32_t, WINDOW>(-1));
    const esimd::simd_mask<WINDOW> listed = (cell >= 0) & (cell < n_kv);
    esimd::simd_mask<WINDOW>       read   = 0;
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        const esimd::simd<float, WINDOW> m = esimd::convert<float>(
            esimd::gather<sycl::half, WINDOW>(bias[h], index * (uint32_t) sizeof(sycl::half), in_list));
        read = read | (m != -std::numeric_limits<float>::infinity());

        mw.template select<WINDOW, 1>(h * 2 * WINDOW + at) = m;
    }
    cell.merge(-1, !(listed & read));
    cw.template select<WINDOW, 1>(at) = cell;
}

// A prefetch hint into L1 and L2 of one row of HeadDim two-byte elements.
template <int HeadDim> static inline void qsa_prefetch_row(const char * row) {
    constexpr auto props = esimd::properties{ esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::cached> };

    const uint64_t * addr = (const uint64_t *) ((uintptr_t) row & ~(uintptr_t) 7);
    esimd::prefetch<uint64_t, HeadDim / 4>(addr, 0, esimd::simd_mask<1>(1), props);
}

// Heads: query heads of one K/V head a thread scores. Slots: SLM slots of a work-group, one per thread.
template <typename T, int HeadDim, int Heads, int Slots, bool Prefetch, bool Share>
static sycl::event launch_esimd(sycl::queue & queue, const plan & p, const args & a, int splits) {
    constexpr int SLOT_FLOATS = HeadDim + SLOT_EXTRA;
    constexpr int SLM_BYTES   = Slots * Heads * SLOT_FLOATS * (int) sizeof(float);

    const int sets     = p.group / Heads;                  // head sets of one K/V head
    const int wg_sets  = Share ? sets : 1;                 // head sets of one work-group
    const int parts    = Share ? Slots / wg_sets : Slots;  // threads of one head set
    const int wg_count = sets / wg_sets * splits;          // work-groups of one (query row, K/V head)

    return ggml_sycl_profile_op(queue, "fattn.qsa_rows", [&] {
        return queue.submit([&](sycl::handler & cgh) {
            const size_t local  = (size_t) wg_sets * parts;
            const size_t global = (size_t) p.n_query_rows * p.n_head_kv * wg_count * local;

            cgh.parallel_for<kernel_esimd<T, HeadDim, Heads, Slots, Prefetch, Share>>(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(local)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace esimd;
                    slm_init<SLM_BYTES>();

                    const int lid    = (int) it.get_local_id(0);
                    const int wg     = (int) it.get_group(0);
                    const int sub    = wg % wg_count;
                    const int kvh    = (wg / wg_count) % p.n_head_kv;
                    const int r      = wg / wg_count / p.n_head_kv;
                    const int stream = r / p.n_batch;
                    const int row    = r % p.n_batch;
                    const int split  = sub % splits;
                    const int gi     = lid % wg_sets;
                    const int part   = lid / wg_sets;
                    const int head0  = kvh * p.group + (sub / splits + gi) * Heads;

                    const int64_t n_parts = (int64_t) splits * parts;
                    const int64_t per     = (p.n_cells + n_parts - 1) / n_parts;
                    const int64_t first   = (int64_t) (split * parts + part) * per;  // no sycl::min in ESIMD
                    const int     start   = (int) (first < p.n_cells ? first : p.n_cells);
                    const int     end     = (int) (start + per < p.n_cells ? start + per : p.n_cells);
                    const int     n_cells = (int) p.n_cells;
                    const int     n_kv    = (int) a.n_kv;

                    const int32_t * list = (const int32_t *) (a.rows + stream * a.rnb1);

                    simd<float, Heads * HeadDim> query;
                    simd<float, Heads * HeadDim> acc = 0.0f;
                    const sycl::half *           bias[Heads];
                    float                        max_s[Heads];
                    float                        sum_w[Heads];
#pragma unroll
                    for (int h = 0; h < Heads; ++h) {
                        const int    head = head0 + h;
                        const char * src  = a.q + row * a.qnb1 + head * a.qnb2 + stream * a.qnb3;
                        if (a.q_f16) {
                            const simd<sycl::half, HeadDim> q =
                                block_load<sycl::half, HeadDim>((const sycl::half *) src);
                            query.template select<HeadDim, 1>(h * HeadDim) = convert<float>(q) * a.scale;
                        } else {
                            const simd<float, HeadDim> q = block_load<float, HeadDim>((const float *) src);
                            query.template select<HeadDim, 1>(h * HeadDim) = q * a.scale;
                        }
                        bias[h]  = (const sycl::half *) (a.mask + row * a.mnb1 + (head % a.mne2) * a.mnb2 +
                                                        (stream % a.mne3) * a.mnb3);
                        max_s[h] = -FLT_MAX;
                        sum_w[h] = 0.0f;
                    }

                    if (start < end) {
                        // the two windows: cell numbers (-1 for a cell no head reads) and mask values per head
                        simd<int, 2 * WINDOW>           cw;
                        simd<float, Heads * 2 * WINDOW> mw;
                        simd<T, HeadDim>                k_next;
                        simd<T, HeadDim>                v_next;
                        int                             base = start;  // list entry of cw[0]

                        qsa_load_window<Heads>(cw, mw, 0, base, n_cells, n_kv, list, bias);
                        qsa_load_window<Heads>(cw, mw, WINDOW, base + WINDOW, n_cells, n_kv, list, bias);
                        {
                            const int c = cw[0];
                            if (c >= 0) {
                                k_next = block_load<T, HeadDim>((const T *) (a.k + c * a.knb1 + kvh * a.knb2));
                                v_next = block_load<T, HeadDim>((const T *) (a.v + c * a.vnb1 + kvh * a.vnb2));
                            }
                        }
                        if constexpr (Prefetch) {
                            for (int i = 1; i < PREFETCH_CELLS && start + i < end; ++i) {
                                const int c = cw[i];
                                if (c >= 0) {
                                    qsa_prefetch_row<HeadDim>(a.k + c * a.knb1 + kvh * a.knb2);
                                    qsa_prefetch_row<HeadDim>(a.v + c * a.vnb1 + kvh * a.vnb2);
                                }
                            }
                        }

                        for (int e = start; e < end; ++e) {
                            int rel = e - base;
                            if (rel == WINDOW) {
                                cw.template select<WINDOW, 1>(0) =
                                    simd<int, WINDOW>(cw.template select<WINDOW, 1>(WINDOW));
#pragma unroll
                                for (int h = 0; h < Heads; ++h) {
                                    mw.template select<WINDOW, 1>(h * 2 * WINDOW) =
                                        simd<float, WINDOW>(mw.template select<WINDOW, 1>(h * 2 * WINDOW + WINDOW));
                                }
                                base += WINDOW;
                                qsa_load_window<Heads>(cw, mw, WINDOW, base + WINDOW, n_cells, n_kv, list, bias);
                                rel = 0;
                            }
                            const int        cell  = cw[rel];
                            simd<T, HeadDim> k_row = k_next;  // not const: select() needs a non-const simd
                            simd<T, HeadDim> v_row = v_next;
                            if (e + 1 < end) {
                                const int c = cw[rel + 1];
                                if (c >= 0) {
                                    k_next = block_load<T, HeadDim>((const T *) (a.k + c * a.knb1 + kvh * a.knb2));
                                    v_next = block_load<T, HeadDim>((const T *) (a.v + c * a.vnb1 + kvh * a.vnb2));
                                }
                            }
                            if constexpr (Prefetch) {
                                if (e + PREFETCH_CELLS < end) {
                                    const int c = cw[rel + PREFETCH_CELLS];
                                    if (c >= 0) {
                                        qsa_prefetch_row<HeadDim>(a.k + c * a.knb1 + kvh * a.knb2);
                                        qsa_prefetch_row<HeadDim>(a.v + c * a.vnb1 + kvh * a.vnb2);
                                    }
                                }
                            }
                            if (cell < 0) {
                                continue;
                            }
#pragma unroll
                            for (int h = 0; h < Heads; ++h) {
                                const float m = mw[h * 2 * WINDOW + rel];
                                if (m == -std::numeric_limits<float>::infinity()) {
                                    continue;
                                }
                                simd<float, CHUNK> prod = 0.0f;
#pragma unroll
                                for (int o = 0; o < HeadDim; o += CHUNK) {
                                    prod += query.template select<CHUNK, 1>(h * HeadDim + o) *
                                            convert<float>(simd<T, CHUNK>(k_row.template select<CHUNK, 1>(o)));
                                }
                                const float score = esimd::detail::sum<float, float, CHUNK>(prod) + m;

                                // the online softmax of the masked kernel: a NaN score is not flushed
                                float keep = 1.0f;
                                float w    = 1.0f;
                                if (score <= max_s[h]) {
                                    w = esimd_exp_ftz(score - max_s[h]);
                                } else {
                                    keep     = esimd_exp_ftz(max_s[h] - score);
                                    max_s[h] = score;
                                }
                                sum_w[h] = sum_w[h] * keep + w;
#pragma unroll
                                for (int o = 0; o < HeadDim; o += CHUNK) {
                                    const simd<float, CHUNK> val =
                                        convert<float>(simd<T, CHUNK>(v_row.template select<CHUNK, 1>(o)));
                                    const simd<float, CHUNK> old = acc.template select<CHUNK, 1>(h * HeadDim + o);
                                    acc.template select<CHUNK, 1>(h * HeadDim + o) = old * keep + val * w;
                                }
                            }
                        }
                    }

                    // the threads of one head set merge their parts, pairwise
                    const int slot = gi * parts + part;
#pragma unroll
                    for (int h = 0; h < Heads; ++h) {
                        const uint32_t at = (uint32_t) (slot * Heads + h) * SLOT_FLOATS * sizeof(float);
                        slm_block_store<float, HeadDim>(
                            at, simd<float, HeadDim>(acc.template select<HeadDim, 1>(h * HeadDim)));
                        slm_scalar_store<float>(at + HeadDim * sizeof(float), max_s[h]);
                        slm_scalar_store<float>(at + (HeadDim + 1) * sizeof(float), sum_w[h]);
                    }
                    barrier();
                    for (int stride = 1; stride < parts; stride *= 2) {
                        if (part % (2 * stride) == 0 && part + stride < parts) {
#pragma unroll
                            for (int h = 0; h < Heads; ++h) {
                                const uint32_t at = (uint32_t) (slot * Heads + h) * SLOT_FLOATS * sizeof(float);
                                const uint32_t from =
                                    (uint32_t) ((slot + stride) * Heads + h) * SLOT_FLOATS * sizeof(float);
                                const float other_max = slm_scalar_load<float>(from + HeadDim * sizeof(float));
                                const float other_sum = slm_scalar_load<float>(from + (HeadDim + 1) * sizeof(float));
                                float       my_max    = slm_scalar_load<float>(at + HeadDim * sizeof(float));
                                float       my_sum    = slm_scalar_load<float>(at + (HeadDim + 1) * sizeof(float));

                                float keep = 1.0f;
                                float w    = 1.0f;
                                if (other_max <= my_max) {
                                    w = esimd_exp_ftz(other_max - my_max);
                                } else {
                                    keep   = esimd_exp_ftz(my_max - other_max);
                                    my_max = other_max;
                                }
                                my_sum = my_sum * keep + other_sum * w;

                                const simd<float, HeadDim> mine  = slm_block_load<float, HeadDim>(at);
                                const simd<float, HeadDim> other = slm_block_load<float, HeadDim>(from);
                                slm_block_store<float, HeadDim>(at, simd<float, HeadDim>(mine * keep + other * w));
                                slm_scalar_store<float>(at + HeadDim * sizeof(float), my_max);
                                slm_scalar_store<float>(at + (HeadDim + 1) * sizeof(float), my_sum);
                            }
                        }
                        barrier();
                    }
                    if (part != 0) {
                        return;
                    }
#pragma unroll
                    for (int h = 0; h < Heads; ++h) {
                        const uint32_t at = (uint32_t) (slot * Heads + h) * SLOT_FLOATS * sizeof(float);
                        const size_t   rh = (size_t) r * p.n_head + head0 + h;
                        const float    mx = slm_scalar_load<float>(at + HeadDim * sizeof(float));
                        const float    sm = slm_scalar_load<float>(at + (HeadDim + 1) * sizeof(float));

                        const simd<float, HeadDim> sums = slm_block_load<float, HeadDim>(at);
                        if (splits == 1) {
                            simd<float, HeadDim> out = 0.0f;
                            if (sm != 0.0f) {
                                out = sums / sm;
                            }
                            block_store(a.dst + rh * HeadDim, out);
                        } else {
                            float * out = a.partial + (rh * splits + split) * (HeadDim + 2);
                            out[0]      = mx;
                            out[1]      = sm;
                            block_store(out + 2, sums);
                        }
                    }
                });
        });
    });
}

static sycl::event launch_merge(sycl::queue & queue, const plan & p, const args & a, int splits, sycl::event score) {
    return ggml_sycl_profile_op(queue, "fattn.qsa_merge", [&] {
        return queue.submit([&](sycl::handler & cgh) {
            cgh.depends_on(score);
            const sycl::range<2> items((size_t) p.n_query_rows * p.n_head, p.head_dim);
            cgh.parallel_for<kernel_merge>(items, [=](sycl::item<2> it) {
                const size_t    rh     = it.get_id(0);
                const size_t    d      = it.get_id(1);
                const size_t    stride = p.head_dim + 2;
                const float *   part   = a.partial + rh * splits * stride;
                constexpr float NEG    = -std::numeric_limits<float>::infinity();

                float max_s = NEG;
                for (int s = 0; s < splits; ++s) {
                    max_s = sycl::max(max_s, part[s * stride]);
                }
                float sum_w = 0.0f;
                float acc   = 0.0f;
                for (int s = 0; s < splits; ++s) {
                    const float m = part[s * stride];
                    if (m != NEG) {
                        const float keep = sycl::exp(m - max_s);
                        sum_w += keep * part[s * stride + 1];
                        acc += keep * part[s * stride + 2 + d];
                    }
                }
                a.dst[rh * p.head_dim + d] = sum_w != 0.0f ? acc / sum_w : 0.0f;
            });
        });
    });
}

template <typename T, int HeadDim>
static sycl::event launch_first(sycl::queue & queue, const plan & p, const args & a, variant v) {
    const int splits = variant_splits(p, v);
    switch (v) {
        case variant::SG16:
            return launch_score<T, HeadDim>(queue, p, a);
        case variant::P32:
            return launch_esimd<T, HeadDim, 1, 32, false, false>(queue, p, a, splits);
        case variant::P32_PF:
            return launch_esimd<T, HeadDim, 1, 32, true, false>(queue, p, a, splits);
        case variant::P64_PF:
            return launch_esimd<T, HeadDim, 1, 64, true, false>(queue, p, a, splits);
        case variant::H2_PF:
            // an odd group has no pairs
            return p.group % 2 == 0 ? launch_esimd<T, HeadDim, 2, 32, true, false>(queue, p, a, splits) :
                                      launch_esimd<T, HeadDim, 1, 32, true, false>(queue, p, a, splits);
        case variant::L1_SHARE:
            return launch_esimd<T, HeadDim, 1, SHARE_THREADS, true, true>(queue, p, a, splits);
    }
    GGML_ABORT("fattn-qsa-rows: unknown variant %d", (int) v);
}

sycl::event launch(sycl::queue & queue, const plan & p, const args & a, variant v, sycl::event * first) {
    sycl::event score;
    switch (p.head_dim) {
        case 64:
            score = launch_first<sycl::half, 64>(queue, p, a, v);
            break;
        case 128:
            score = launch_first<sycl::half, 128>(queue, p, a, v);
            break;
        default:
            score = launch_first<sycl::half, 256>(queue, p, a, v);
            break;
    }
    if (first) {
        *first = score;
    }
    const int splits = variant_splits(p, v);
    return splits == 1 ? score : launch_merge(queue, p, a, splits, score);
}

}  // namespace qsa_rows
}  // namespace ggml_sycl
