//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//
// Flash attention over a K/V row list: only the listed cells are read.
//
// A work-group takes one (query row, query head). Its THREADS threads each take a part of the list and run the online
// softmax of the masked kernel over it, one row of K and V in registers ahead, then merge their parts in SLM. A cell that
// is negative, past the K/V or masked -inf is not loaded. There is no software prefetch: it cost time on both cards.
#include "fattn-esimd-f16.hpp"
#include "fattn-qsa-rows-kernel.hpp"
#include "nvfp4-row.hpp"
#include "sycl-kernel-profiler.hpp"

#include <cfloat>
#include <limits>

namespace ggml_sycl {
namespace qsa_rows {

template <typename T, int HeadDim> class kernel_rows;

constexpr int WINDOW     = 32;  // list entries gathered at once; a thread holds two windows
constexpr int CHUNK      = 64;  // lanes of one arithmetic step, so that a row of floats does not spill
constexpr int SLOT_EXTRA = 16;  // floats after the weighted sums of an SLM slot: max, weight sum, padding

// Fills the window of list entries [base, base + WINDOW) at cw[at..]: the cell, -1 where the entry is past the list,
// negative, past the K/V or masked -inf; and its mask value.
static inline void qsa_load_window(esimd::simd<int, 2 * WINDOW> &   cw,
                                   esimd::simd<float, 2 * WINDOW> & mw,
                                   int                              at,
                                   int                              base,
                                   int                              n_cells,
                                   int                              n_kv,
                                   const int32_t *                  list,
                                   const sycl::half *               bias) {
    const esimd::simd<int, WINDOW>      entry(base, 1);
    const esimd::simd_mask<WINDOW>      in_list = entry < n_cells;
    const esimd::simd<uint32_t, WINDOW> index   = esimd::convert<uint32_t>(entry);

    esimd::simd<int, WINDOW> cell = esimd::gather<int32_t, WINDOW>(list, index * (uint32_t) sizeof(int32_t), in_list,
                                                                   esimd::simd<int32_t, WINDOW>(-1));
    const esimd::simd_mask<WINDOW>   listed = (cell >= 0) & (cell < n_kv);
    const esimd::simd<float, WINDOW> m =
        esimd::convert<float>(esimd::gather<sycl::half, WINDOW>(bias, index * (uint32_t) sizeof(sycl::half), in_list));

    mw.template select<WINDOW, 1>(at) = m;
    cell.merge(-1, !(listed & (m != -std::numeric_limits<float>::infinity())));
    cw.template select<WINDOW, 1>(at) = cell;
}

// One row of K or V in registers, in the form the cache has it: load() reads it, begin() comes once before the first
// chunk(), and chunk() gives CHUNK of its values from offset o as floats. T is sycl::half, or nvfp4_block.
template <typename T, int HeadDim> struct qsa_row {
    esimd::simd<T, HeadDim> data;

    void load(const char * src) { data = esimd::block_load<T, HeadDim>((const T *) src); }

    void begin() {}

    esimd::simd<float, CHUNK> chunk(int o) {
        return esimd::convert<float>(esimd::simd<T, CHUNK>(data.template select<CHUNK, 1>(o)));
    }
};

struct nvfp4_block {};  // names the NVFP4 form of qsa_row

// Loads N dwords in as few block messages as the hardware has sizes for. src is dword-aligned.
template <int N> static inline esimd::simd<uint32_t, N> qsa_load_dwords(const uint32_t * src) {
    constexpr int PART = N >= 64 ? 64 : N >= 32 ? 32 : N >= 16 ? 16 : N >= 8 ? 8 : N >= 4 ? 4 : N;
    if constexpr (PART == N) {
        return esimd::block_load<uint32_t, N>(src, esimd::overaligned_tag<4>{});
    } else {
        esimd::simd<uint32_t, N> out;
        out.template select<PART, 1>(0)        = qsa_load_dwords<PART>(src);
        out.template select<N - PART, 1>(PART) = qsa_load_dwords<N - PART>(src + PART);
        return out;
    }
}

// A row of NVFP4 blocks (nvfp4-row.hpp): per block, the four scale codes in one dword and the 4-bit values in eight.
// Decoding is exact, so a kernel over NVFP4 computes what the F16 one computes over the decoded values.
//
// The length of the decode sets the kernel's time, not the bytes read: the values are decoded in 16-bit lanes without
// flags and the scales of a row at once, which took a decode step's call from 104 to 57 us on a B70 (F16: 27).
template <int HeadDim> struct qsa_row<nvfp4_block, HeadDim> {
    static_assert(CHUNK == nvfp4::BLOCK_VALUES, "a chunk is one block");
    static constexpr int BLOCKS = HeadDim / nvfp4::BLOCK_VALUES;
    static constexpr int STRIDE = nvfp4::BLOCK_BYTES / sizeof(uint32_t);  // dwords of a block, the scale codes first
    static constexpr int SCALES = BLOCKS * nvfp4::N_SUB;

    esimd::simd<uint32_t, BLOCKS * STRIDE> data;
    esimd::simd<float, SCALES>             scales;

    void load(const char * src) { data = qsa_load_dwords<BLOCKS * STRIDE>((const uint32_t *) src); }

    // Not in load(): using the loaded data there would wait for it, and the row is loaded one step ahead.
    void begin() {
        // nvfp4::scale_value() of the codes, as vectors: the vector backend cannot compile the switch LLVM makes of
        // its branches
        esimd::simd<uint32_t, BLOCKS> packed = data.template select<BLOCKS, (BLOCKS > 1 ? STRIDE : 1)>(0);
        esimd::simd<uint32_t, SCALES> code   = packed.template bit_cast_view<uint8_t>();

        const esimd::simd<uint32_t, SCALES> exp = (code >> 3) & 0xF;
        const esimd::simd<uint32_t, SCALES> man = code & 0x7;

        esimd::simd<uint32_t, SCALES> pow2((exp + (127 - 11)) << 23);  // not const: it is viewed as float
        scales = esimd::convert<float>(esimd::simd<uint32_t, SCALES>(man + 8)) * pow2.template bit_cast_view<float>();
        scales.merge(esimd::simd<float, SCALES>(esimd::convert<float>(man) * (1.0f / 1024.0f)), exp == 0);
        scales.merge(esimd::simd<float, SCALES>(0.0f), code == 0x7F);
    }

    esimd::simd<float, CHUNK> chunk(int o) {
        constexpr int HALF  = nvfp4::SUB_VALUES / 2;  // value bytes of a sub-block
        constexpr int BYTES = CHUNK / 2;

        const int                         b     = o / CHUNK;
        esimd::simd<uint32_t, STRIDE - 1> block = data.template select<STRIDE - 1, 1>(b * STRIDE + 1);
        const esimd::simd<int16_t, BYTES> pair  = block.template bit_cast_view<uint8_t>();

        // byte j of a sub-block holds its values j (low nibble) and j + 8 (high)
        esimd::simd<int16_t, BYTES> low  = pair & 0xF;  // not const: select() needs a non-const simd
        esimd::simd<int16_t, BYTES> high = pair >> 4;
        esimd::simd<int16_t, CHUNK> nibble;
#pragma unroll
        for (int s = 0; s < nvfp4::N_SUB; ++s) {
            nibble.template select<HALF, 1>(s * nvfp4::SUB_VALUES)        = low.template select<HALF, 1>(s * HALF);
            nibble.template select<HALF, 1>(s * nvfp4::SUB_VALUES + HALF) = high.template select<HALF, 1>(s * HALF);
        }

        // nvfp4::table_value(): 0 1 2 3 4 6 8 12 by the low three bits is the largest of three lines; the fourth bit
        // negates
        const esimd::simd<int16_t, CHUNK> i     = nibble & 0x7;
        const esimd::simd<int16_t, CHUNK> to8   = i * 2 - 4;
        const esimd::simd<int16_t, CHUNK> to12  = i * 5 - 23;
        const esimd::simd<int16_t, CHUNK> mag   = esimd::max(esimd::max(i, to8), to12);
        const esimd::simd<int16_t, CHUNK> value = mag * (1 - ((nibble & 0x8) >> 2));

        esimd::simd<float, CHUNK> out = esimd::convert<float>(value);
#pragma unroll
        for (int s = 0; s < nvfp4::N_SUB; ++s) {
            out.template select<nvfp4::SUB_VALUES, 1>(s * nvfp4::SUB_VALUES) *=
                static_cast<float>(scales[b * nvfp4::N_SUB + s]);
        }
        return out;
    }
};

template <typename T, int HeadDim> static sycl::event launch_rows(sycl::queue & queue, const plan & p, const args & a) {
    constexpr int SLOT_FLOATS = HeadDim + SLOT_EXTRA;
    constexpr int SLM_BYTES   = THREADS * SLOT_FLOATS * (int) sizeof(float);

    ggml_sycl_profile_label label{};
    label.name       = "fattn.qsa_rows";
    label.category   = "op";
    label.queue_kind = "compute";
    if (ggml_sycl_kernel_profile_enabled()) {
        label.device = ggml_sycl_get_device_id_from_queue(queue);
    }
    return ggml_sycl_profile_submit(queue, label, [&](sycl::queue &) {
        return queue.submit([&](sycl::handler & cgh) {
            const size_t global = (size_t) p.n_work_groups * THREADS;

            cgh.parallel_for<kernel_rows<T, HeadDim>>(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(THREADS)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace esimd;
                    slm_init<SLM_BYTES>();

                    const int part   = (int) it.get_local_id(0);
                    const int wg     = (int) it.get_group(0);  // (query row, head), the order of dst
                    const int head   = wg % p.n_head;
                    const int kvh    = head / p.group;
                    const int r      = wg / p.n_head;
                    const int stream = r / p.n_batch;
                    const int row    = r % p.n_batch;

                    const int64_t per     = (p.n_cells + THREADS - 1) / THREADS;
                    const int64_t first   = (int64_t) part * per;  // no sycl::min in ESIMD
                    const int     start   = (int) (first < p.n_cells ? first : p.n_cells);
                    const int     end     = (int) (start + per < p.n_cells ? start + per : p.n_cells);
                    const int     n_cells = (int) p.n_cells;
                    const int     n_kv    = (int) a.n_kv;

                    const int32_t * list = (const int32_t *) (a.rows + stream * a.rnb1);
                    const char *    src  = a.q + row * a.qnb1 + head * a.qnb2 + stream * a.qnb3;

                    const sycl::half * bias = (const sycl::half *) (a.mask + row * a.mnb1 + (head % a.mne2) * a.mnb2 +
                                                                    (stream % a.mne3) * a.mnb3);

                    simd<float, HeadDim> query;
                    simd<float, HeadDim> acc   = 0.0f;
                    float                max_s = -FLT_MAX;
                    float                sum_w = 0.0f;
                    if (a.q_f16) {
                        const simd<sycl::half, HeadDim> q = block_load<sycl::half, HeadDim>((const sycl::half *) src);
                        query                             = convert<float>(q) * a.scale;
                    } else {
                        const simd<float, HeadDim> q = block_load<float, HeadDim>((const float *) src);
                        query                        = q * a.scale;
                    }

                    if (start < end) {
                        // the two windows: cell numbers (-1 for a cell that is not read) and mask values
                        simd<int, 2 * WINDOW>   cw;
                        simd<float, 2 * WINDOW> mw;
                        qsa_row<T, HeadDim>     k_next;
                        qsa_row<T, HeadDim>     v_next;
                        int                     base = start;  // list entry of cw[0]

                        qsa_load_window(cw, mw, 0, base, n_cells, n_kv, list, bias);
                        qsa_load_window(cw, mw, WINDOW, base + WINDOW, n_cells, n_kv, list, bias);
                        {
                            const int c = cw[0];
                            if (c >= 0) {
                                k_next.load(a.k + c * a.knb1 + kvh * a.knb2);
                                v_next.load(a.v + c * a.vnb1 + kvh * a.vnb2);
                            }
                        }

                        for (int e = start; e < end; ++e) {
                            int rel = e - base;
                            if (rel == WINDOW) {
                                cw.template select<WINDOW, 1>(0) =
                                    simd<int, WINDOW>(cw.template select<WINDOW, 1>(WINDOW));
                                mw.template select<WINDOW, 1>(0) =
                                    simd<float, WINDOW>(mw.template select<WINDOW, 1>(WINDOW));
                                base += WINDOW;
                                qsa_load_window(cw, mw, WINDOW, base + WINDOW, n_cells, n_kv, list, bias);
                                rel = 0;
                            }
                            const int           cell  = cw[rel];
                            qsa_row<T, HeadDim> k_row = k_next;  // not const: select() needs a non-const simd
                            qsa_row<T, HeadDim> v_row = v_next;
                            if (e + 1 < end) {
                                const int c = cw[rel + 1];
                                if (c >= 0) {
                                    k_next.load(a.k + c * a.knb1 + kvh * a.knb2);
                                    v_next.load(a.v + c * a.vnb1 + kvh * a.vnb2);
                                }
                            }
                            if (cell < 0) {
                                continue;
                            }
                            k_row.begin();
                            v_row.begin();
                            const float        m    = mw[rel];
                            simd<float, CHUNK> prod = 0.0f;
#pragma unroll
                            for (int o = 0; o < HeadDim; o += CHUNK) {
                                prod += query.template select<CHUNK, 1>(o) * k_row.chunk(o);
                            }
                            const float score = esimd::detail::sum<float, float, CHUNK>(prod) + m;

                            // the online softmax of the masked kernel: a NaN score is not flushed
                            float keep = 1.0f;
                            float w    = 1.0f;
                            if (score <= max_s) {
                                w = esimd_exp_ftz(score - max_s);
                            } else {
                                keep  = esimd_exp_ftz(max_s - score);
                                max_s = score;
                            }
                            sum_w = sum_w * keep + w;
#pragma unroll
                            for (int o = 0; o < HeadDim; o += CHUNK) {
                                const simd<float, CHUNK> val     = v_row.chunk(o);
                                const simd<float, CHUNK> old     = acc.template select<CHUNK, 1>(o);
                                acc.template select<CHUNK, 1>(o) = old * keep + val * w;
                            }
                        }
                    }

                    // the threads merge their parts, pairwise
                    {
                        const uint32_t at = (uint32_t) part * SLOT_FLOATS * sizeof(float);
                        slm_block_store<float, HeadDim>(at, acc);
                        slm_scalar_store<float>(at + HeadDim * sizeof(float), max_s);
                        slm_scalar_store<float>(at + (HeadDim + 1) * sizeof(float), sum_w);
                    }
                    barrier();
                    for (int stride = 1; stride < THREADS; stride *= 2) {
                        if (part % (2 * stride) == 0 && part + stride < THREADS) {
                            const uint32_t at        = (uint32_t) part * SLOT_FLOATS * sizeof(float);
                            const uint32_t from      = (uint32_t) (part + stride) * SLOT_FLOATS * sizeof(float);
                            const float    other_max = slm_scalar_load<float>(from + HeadDim * sizeof(float));
                            const float    other_sum = slm_scalar_load<float>(from + (HeadDim + 1) * sizeof(float));
                            float          my_max    = slm_scalar_load<float>(at + HeadDim * sizeof(float));
                            float          my_sum    = slm_scalar_load<float>(at + (HeadDim + 1) * sizeof(float));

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
                        barrier();
                    }
                    if (part != 0) {
                        return;
                    }
                    const float                sm   = slm_scalar_load<float>((HeadDim + 1) * sizeof(float));
                    const simd<float, HeadDim> sums = slm_block_load<float, HeadDim>(0);
                    simd<float, HeadDim>       out  = 0.0f;
                    if (sm != 0.0f) {
                        out = sums / sm;
                    }
                    block_store(a.dst + (size_t) wg * HeadDim, out);
                });
        });
    });
}

template <typename T> static sycl::event launch_form(sycl::queue & queue, const plan & p, const args & a) {
    switch (p.head_dim) {
        case 64:
            return launch_rows<T, 64>(queue, p, a);
        case 128:
            return launch_rows<T, 128>(queue, p, a);
        default:
            return launch_rows<T, 256>(queue, p, a);
    }
}

sycl::event launch(sycl::queue & queue, const plan & p, const args & a) {
    return p.kv_nvfp4 ? launch_form<nvfp4_block>(queue, p, a) : launch_form<sycl::half>(queue, p, a);
}

}  // namespace qsa_rows
}  // namespace ggml_sycl
