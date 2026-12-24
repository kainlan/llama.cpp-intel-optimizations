#include "norm-plan.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check_condition(bool ok) {
    if (!ok) {
        std::abort();
    }
}

static glimmer_norm_tensor matrix_tensor(uint64_t lo) {
    glimmer_norm_tensor t;
    t.f32        = true;
    t.contiguous = true;
    t.ne0        = glimmer_norm_cols;
    t.ne1        = glimmer_norm_rows;
    t.rows       = glimmer_norm_rows;
    t.lo         = lo;
    t.bytes      = uint64_t(glimmer_norm_cols) * glimmer_norm_rows * 4;
    return t;
}

static glimmer_norm_tensor weight_tensor(uint64_t lo) {
    glimmer_norm_tensor t = matrix_tensor(lo);
    t.ne1                 = 1;
    t.rows                = 1;
    t.bytes               = uint64_t(glimmer_norm_cols) * 4;
    return t;
}

// The valid case: five distinct matrices, two weights, the half scratch and the group's side buffer apart.
static glimmer_norm_facts valid_facts() {
    const uint64_t     M = uint64_t(glimmer_norm_cols) * glimmer_norm_rows * 4;
    glimmer_norm_facts f;
    f.chain                 = true;
    // Readers per node: n0 -> n1, n1 -> n2, n2 -> n3 plus the next layer's reader, n3 -> n4, n4 -> the group.
    const int uses[5]       = { 1, 1, 2, 1, 3 };
    const int chain_uses[5] = { 1, 1, 1, 1, 0 };
    for (int j = 0; j < 5; ++j) {
        f.uses[j]       = uses[j];
        f.chain_uses[j] = chain_uses[j];
    }
    f.group_reads_of_a = 3;
    f.x                = matrix_tensor(0x10000000);
    f.res              = matrix_tensor(0x10000000 + M);
    f.r                = matrix_tensor(0x10000000 + 2 * M);
    f.a                = matrix_tensor(0x10000000 + 3 * M);
    f.w_post           = weight_tensor(0x20000000);
    f.w_pre            = weight_tensor(0x20010000);
    f.eps_post         = 1e-8f;
    f.eps_pre          = 1e-5f;
    f.half_lo          = 0x30000000;
    f.half_bytes       = M / 2;
    f.side_lo          = 0x40000000;
    f.side_bytes       = M;
    f.group_ok         = true;
    return f;
}

static int check_reason(const char * what, const glimmer_norm_facts & f, glimmer_norm_decline want) {
    const glimmer_norm_plan p  = glimmer_norm_decide(f);
    const bool              ok = p.reason == want;
    printf("%-34s %s (want %s)\n", what, glimmer_norm_decline_name(p.reason), glimmer_norm_decline_name(want));
    check_condition(ok);
    return ok;
}

static void check_decisions() {
    const glimmer_norm_facts base = valid_facts();
    const glimmer_norm_plan  ok   = glimmer_norm_decide(base);
    check_condition(ok.reason == GLIMMER_NORM_OK);
    check_condition(ok.eps_post == 1e-8f && ok.eps_pre == 1e-5f);
    check_condition(ok.half_bytes == uint64_t(glimmer_norm_cols) * glimmer_norm_rows * 2);

    // r computed in place over x or over res is the one overlap the kernel supports.
    {
        glimmer_norm_facts f = base;
        f.r                  = matrix_tensor(f.x.lo);
        check_reason("r over x, identical", f, GLIMMER_NORM_OK);
        f.r = matrix_tensor(base.res.lo);
        check_reason("r over res, identical", f, GLIMMER_NORM_OK);
    }

    glimmer_norm_facts f;
    f           = base;
    f.observers = true;
    check_reason("observer", f, GLIMMER_NORM_OBSERVER);
    f       = base;
    f.chain = false;
    check_reason("chain mismatch (cvec/adapter)", f, GLIMMER_NORM_CHAIN);

    // A dead intermediate read by something else, or marked as an output, must keep running the old path.
    for (int j = 0; j < 5; ++j) {
        if (j == 2) {
            continue;
        }
        f = base;
        f.uses[j] += 1;
        check_reason("extra reader of a dead node", f, GLIMMER_NORM_CONSUMER);
        f           = base;
        f.output[j] = true;
        check_reason("dead node is a graph output", f, GLIMMER_NORM_CONSUMER);
    }
    f         = base;
    f.uses[2] = 0;
    check_reason("r has no reader in the chain", f, GLIMMER_NORM_CONSUMER);
    f                  = base;
    f.group_reads_of_a = 0;
    f.uses[4]          = 0;
    check_reason("a has no group reader", f, GLIMMER_NORM_CONSUMER);

    f        = base;
    f.x.ne1  = 1;
    f.x.rows = 1;
    check_reason("gather shape", f, GLIMMER_NORM_SHAPE);
    f       = base;
    f.r.ne0 = 7168;
    check_reason("other width", f, GLIMMER_NORM_SHAPE);
    f            = base;
    f.w_post.ne1 = 2;
    check_reason("weight is not one row", f, GLIMMER_NORM_SHAPE);

    f         = base;
    f.res.f32 = false;
    check_reason("residual not F32", f, GLIMMER_NORM_TYPE);
    f           = base;
    f.w_pre.f32 = false;
    check_reason("weight not F32", f, GLIMMER_NORM_TYPE);

    f        = base;
    f.x.view = true;
    check_reason("x is a view", f, GLIMMER_NORM_STRIDE);
    f                = base;
    f.res.contiguous = false;
    check_reason("res not contiguous", f, GLIMMER_NORM_STRIDE);

    for (const float bad : { 0.f, -1e-8f, INFINITY, NAN }) {
        f          = base;
        f.eps_post = bad;
        check_reason("bad post epsilon", f, GLIMMER_NORM_EPS);
        f         = base;
        f.eps_pre = bad;
        check_reason("bad pre epsilon", f, GLIMMER_NORM_EPS);
    }

    f      = base;
    f.x.lo = 0;
    check_reason("x unresolved", f, GLIMMER_NORM_UNRESOLVED);
    f = base;
    f.w_post.lo += 2;
    check_reason("weight misaligned", f, GLIMMER_NORM_UNRESOLVED);

    f         = base;
    f.half_lo = 0;
    check_reason("no half scratch", f, GLIMMER_NORM_SCRATCH);
    f = base;
    f.half_bytes -= 64;
    check_reason("short half scratch", f, GLIMMER_NORM_SCRATCH);
    f = base;
    f.half_lo += 32;
    check_reason("misaligned half scratch", f, GLIMMER_NORM_SCRATCH);

    // In-place overlap mutation: r shifted by one element over x is not the identical range.
    f      = base;
    f.r.lo = base.x.lo + 4;
    check_reason("r overlaps x at an offset", f, GLIMMER_NORM_ALIAS);
    f      = base;
    f.r.lo = base.res.lo + 4;
    check_reason("r overlaps res at an offset", f, GLIMMER_NORM_ALIAS);
    f      = base;
    f.r.lo = base.w_post.lo;  // a write over a weight, even where it fits, is never admitted
    check_reason("r over a weight", f, GLIMMER_NORM_ALIAS);
    f         = base;
    f.half_lo = base.x.lo;
    check_reason("half scratch over x", f, GLIMMER_NORM_ALIAS);
    f         = base;
    f.half_lo = base.r.lo;
    check_reason("half scratch over r", f, GLIMMER_NORM_ALIAS);
    f         = base;
    f.side_lo = base.half_lo + 64;
    check_reason("half scratch over group side", f, GLIMMER_NORM_ALIAS);

    f          = base;
    f.group_ok = false;
    check_reason("group would decline", f, GLIMMER_NORM_GROUP);
}

// Host model of the kernel's reduction tree: one work-group of 1024, per-thread strided fma chain,
// XOR butterfly inside each sub-group of 32, 32 partials, a second butterfly.
enum order_mode { ORDER_REFERENCE, ORDER_SEQUENTIAL, ORDER_PAIRWISE };

static float butterfly(float * lane) {
    for (int off = 16; off > 0; off >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) {
            next[l] = lane[l] + lane[l ^ off];
        }
        std::memcpy(lane, next, sizeof(next));
    }
    return lane[0];
}

static float sum_squares(const float * v, int n, order_mode mode) {
    if (mode == ORDER_SEQUENTIAL) {
        float s = 0.f;
        for (int i = 0; i < n; ++i) {
            s = std::fmaf(v[i], v[i], s);
        }
        return s;
    }
    if (mode == ORDER_PAIRWISE) {
        std::vector<float> t(n);
        for (int i = 0; i < n; ++i) {
            t[i] = v[i] * v[i];
        }
        for (int w = n; w > 1; w = (w + 1) / 2) {
            for (int i = 0; i < w / 2; ++i) {
                t[i] = t[2 * i] + t[2 * i + 1];
            }
            if (w & 1) {
                t[w / 2] = t[w - 1];
            }
        }
        return t[0];
    }
    float partial[32];
    for (int wg = 0; wg < 32; ++wg) {
        float lane[32];
        for (int l = 0; l < 32; ++l) {
            float tmp = 0.f;
            for (int col = wg * 32 + l; col < n; col += 1024) {
                tmp = std::fmaf(v[col], v[col], tmp);
            }
            lane[l] = tmp;
        }
        partial[wg] = butterfly(lane);
    }
    return butterfly(partial);
}

static float row_scale(const float * v, int n, float eps, order_mode mode) {
    const float rcp = 1.0f / float(n);
    return 1.0f / std::sqrt(std::fmaf(sum_squares(v, n, mode), rcp, eps));
}

static uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

static void check_numeric_controls() {
    const int          n = glimmer_norm_cols;
    std::vector<float> row(n);
    uint32_t           seed = 12345;
    for (int i = 0; i < n; ++i) {
        seed   = seed * 1664525u + 1013904223u;
        row[i] = (float(seed >> 8) / float(1 << 24) - 0.5f) * (i % 7 == 0 ? 40.f : 1.f);
    }
    // The order is judged on the sum itself: the final scale rounds a one-ulp difference away.
    const float ref = sum_squares(row.data(), n, ORDER_REFERENCE);
    // Positive control: the model is deterministic.
    check_condition(bits(ref) == bits(sum_squares(row.data(), n, ORDER_REFERENCE)));
    // Negative controls: each changed property must change the bits, or the check could not see it.
    // The epsilon swap needs an input small enough for 1e-8 and 1e-5 to matter.
    std::vector<float> tiny(n, 1e-4f);
    const float        eps_a        = row_scale(tiny.data(), n, 1e-8f, ORDER_REFERENCE);
    const float        eps_b        = row_scale(tiny.data(), n, 1e-5f, ORDER_REFERENCE);
    const bool         eps_differs  = bits(eps_a) != bits(eps_b);
    const bool         seq_differs  = bits(ref) != bits(sum_squares(row.data(), n, ORDER_SEQUENTIAL));
    const bool         pair_differs = bits(ref) != bits(sum_squares(row.data(), n, ORDER_PAIRWISE));
    printf("negative controls: eps_swap=%d sequential=%d pairwise=%d\n", eps_differs, seq_differs, pair_differs);
    check_condition(eps_differs && seq_differs && pair_differs);
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    check_decisions();
    check_numeric_controls();
    printf("check-norm OK (%d reasons)\n", int(GLIMMER_NORM_COUNT) - 1);
    return 0;
}
