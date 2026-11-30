// fattn-rel.hpp against the rule written in ggml.h for ggml_flash_attn_ext_set_rel_bias. Host only (Inkling Task 30f,
// llama.cpp-vuw7).
#include "fattn-rel.hpp"

#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

// the API comment, written out: d = q - kv in int64; d when kv >= 0 and 0 <= d < n_bucket - 1, else the last bucket
static int32_t ref_bucket(int32_t q, int32_t kv, int32_t n_bucket) {
    if (kv < 0) {
        return n_bucket - 1;
    }
    const long long d = (long long) q - (long long) kv;
    return (d >= 0 && d < n_bucket - 1) ? (int32_t) d : n_bucket - 1;
}

int main() {
    for (int32_t nb : { 1, 2, 1025 }) {
        for (int32_t q = -3; q < 2100; q += 7) {
            for (int32_t kv = -2; kv < 2100; ++kv) {
                CHECK(fattn_rel_bucket(q, kv, nb) == ref_bucket(q, kv, nb));
            }
        }
    }
    // int64 distance: no overflow at the int32 limits
    CHECK(fattn_rel_bucket(INT32_MAX, INT32_MIN + 1, 1025) == 1024);  // kv < 0: last bucket
    CHECK(fattn_rel_bucket(INT32_MIN, INT32_MAX, 1025) == 1024);      // d < 0
    CHECK(fattn_rel_bucket(INT32_MAX, 0, 1025) == 1024);              // d past the table

    // row lookup: table [n_bucket=5, n_head=3, n_q=4, ne3=2], value = flat index
    const int32_t        nb = 5, nh = 3, nq = 4, ns = 2, nkv = 6;
    std::vector<float>   table(nb * nh * nq * ns);
    std::vector<int32_t> q_pos(nq * ns), kv_pos(nkv * ns);
    for (size_t i = 0; i < table.size(); ++i) {
        table[i] = (float) i;
    }
    for (int32_t s = 0; s < ns; ++s) {
        for (int32_t i = 0; i < nq; ++i) {
            q_pos[s * nq + i] = 10 * s + i + 2;
        }
        for (int32_t j = 0; j < nkv; ++j) {
            kv_pos[s * nkv + j] = j == 4 ? -1 : 10 * s + j;
        }
    }
    fattn_rel_args rel;
    rel.table = table.data(), rel.q_pos = q_pos.data(), rel.kv_pos = kv_pos.data();
    rel.n_bucket = nb, rel.n_head = nh, rel.n_q = nq, rel.n_kv = nkv;
    for (int32_t s = 0; s < ns; ++s) {
        for (int32_t h = 0; h < nh; ++h) {
            for (int32_t i = 0; i < nq; ++i) {
                const fattn_rel_row r = fattn_rel_row_at(rel, h, i, s);
                for (int32_t j = 0; j < nkv; ++j) {
                    const int32_t b = ref_bucket(q_pos[s * nq + i], kv_pos[s * nkv + j], nb);
                    CHECK(fattn_rel_bias_at(r, j) == table[((s * nq + i) * nh + h) * nb + b]);
                }
            }
        }
    }
    CHECK(fattn_rel_row_at(rel, 0, nq, 0).row == nullptr);  // a query past n_q (a padded tile row) adds nothing
    CHECK(fattn_rel_bias_at(fattn_rel_row_at(fattn_rel_args{}, 0, 0, 0), 3) == 0.0f);  // no table: 0

    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
