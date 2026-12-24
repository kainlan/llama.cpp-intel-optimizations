// Host-only check of the fused post norm, residual, pre norm and half cast decision (norm-prompt-plan.hpp).
// Every refusal reason is exercised with one mutation of a valid case, and each refusal must name the tensor and
// the condition (a decline with no text cannot be diagnosed in a real model).
#include "norm-prompt-plan.hpp"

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

static constexpr int full_rows = 512;

static ggml_sycl_norm_tensor matrix_tensor(uint64_t lo, int rows = full_rows) {
    ggml_sycl_norm_tensor t;
    t.f32        = true;
    t.contiguous = true;
    t.ne0        = ggml_sycl_norm_cols;
    t.ne1        = rows;
    t.rows       = rows;
    t.lo         = lo;
    t.bytes      = uint64_t(ggml_sycl_norm_cols) * rows * 4;
    return t;
}

static ggml_sycl_norm_tensor weight_tensor(uint64_t lo) {
    ggml_sycl_norm_tensor t = matrix_tensor(lo);
    t.ne1                   = 1;
    t.rows                  = 1;
    t.bytes                 = uint64_t(ggml_sycl_norm_cols) * 4;
    return t;
}

// The valid case: five distinct matrices, two weights, the half scratch and the group's side buffer apart.
static ggml_sycl_norm_facts valid_facts(int rows = full_rows) {
    const uint64_t       M = uint64_t(ggml_sycl_norm_cols) * rows * 4;
    ggml_sycl_norm_facts f;
    f.rows                  = rows;
    f.chain                 = true;
    // Readers per node: n0 -> n1, n1 -> n2, n2 -> n3 plus the next layer's reader, n3 -> n4, n4 -> the group.
    const int uses[5]       = { 1, 1, 2, 1, 3 };
    const int chain_uses[5] = { 1, 1, 1, 1, 0 };
    for (int j = 0; j < 5; ++j) {
        f.uses[j]       = uses[j];
        f.chain_uses[j] = chain_uses[j];
    }
    f.group_reads_of_a = 3;
    f.x                = matrix_tensor(0x10000000, rows);
    f.res              = matrix_tensor(0x10000000 + M, rows);
    f.r                = matrix_tensor(0x10000000 + 2 * M, rows);
    f.a                = matrix_tensor(0x10000000 + 3 * M, rows);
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

static int check_reason(const char * what, const ggml_sycl_norm_facts & f, ggml_sycl_norm_decline want) {
    const ggml_sycl_norm_plan p  = ggml_sycl_norm_decide(f);
    const bool                ok = p.reason == want;
    printf("%-34s %s (want %s): %s\n", what, ggml_sycl_norm_decline_name(p.reason), ggml_sycl_norm_decline_name(want),
           p.detail);
    check_condition(ok);
    // Every refusal says which tensor and which condition; a verdict of OK carries no text.
    check_condition((p.reason == GGML_SYCL_NORM_OK) == (p.detail[0] == 0));
    return ok;
}

static void check_decisions() {
    const ggml_sycl_norm_facts base = valid_facts();
    const ggml_sycl_norm_plan  ok   = ggml_sycl_norm_decide(base);
    check_condition(ok.reason == GGML_SYCL_NORM_OK);
    check_condition(ok.eps_post == 1e-8f && ok.eps_pre == 1e-5f);
    check_condition(ok.rows == 512 && ok.half_bytes == uint64_t(ggml_sycl_norm_cols) * 512 * 2);

    // The row range of the path: the floor, counts that are no multiple of 32, one under and at 512.
    for (const int rows : { 64, 65, 128, 257, 448, 511, 512 }) {
        const ggml_sycl_norm_facts some = valid_facts(rows);
        check_reason("row count inside the range", some, GGML_SYCL_NORM_OK);
        const ggml_sycl_norm_plan plan = ggml_sycl_norm_decide(some);
        check_condition(plan.rows == rows && plan.half_bytes == uint64_t(ggml_sycl_norm_cols) * rows * 2);
    }
    for (const int rows : { 1, 63, 513, 1024 }) {
        check_reason("row count outside the range", valid_facts(rows), GGML_SYCL_NORM_SHAPE);
    }
    // Every matrix has the rows of the batch: one with another count refuses.
    {
        ggml_sycl_norm_facts some = valid_facts(448);
        some.res                  = matrix_tensor(some.res.lo, 447);
        check_reason("res has other rows", some, GGML_SYCL_NORM_SHAPE);
        some      = valid_facts(448);
        some.rows = 512;
        check_reason("matrices shorter than the batch", some, GGML_SYCL_NORM_SHAPE);
    }

    // r computed in place over x or over res is the one overlap the kernel supports.
    {
        ggml_sycl_norm_facts f = base;
        f.r                    = matrix_tensor(f.x.lo);
        check_reason("r over x, identical", f, GGML_SYCL_NORM_OK);
        f.r = matrix_tensor(base.res.lo);
        check_reason("r over res, identical", f, GGML_SYCL_NORM_OK);
    }

    ggml_sycl_norm_facts f;
    f           = base;
    f.observers = true;
    check_reason("observer", f, GGML_SYCL_NORM_OBSERVER);
    f       = base;
    f.chain = false;
    check_reason("chain mismatch (cvec/adapter)", f, GGML_SYCL_NORM_CHAIN);
    f.chain_detail = "the caller's own text";
    check_condition(ggml_sycl_norm_decide(f).detail == f.chain_detail);

    // A dead intermediate read by something else, or marked as an output, must keep running the old path.
    for (int j = 0; j < 5; ++j) {
        if (j == 2) {
            continue;
        }
        f = base;
        f.uses[j] += 1;
        check_reason("extra reader of a dead node", f, GGML_SYCL_NORM_CONSUMER);
        f           = base;
        f.output[j] = true;
        check_reason("dead node is a graph output", f, GGML_SYCL_NORM_CONSUMER);
    }
    f         = base;
    f.uses[2] = 0;
    check_reason("r has no reader in the chain", f, GGML_SYCL_NORM_CONSUMER);
    f                  = base;
    f.group_reads_of_a = 0;
    f.uses[4]          = 0;
    check_reason("a has no group reader", f, GGML_SYCL_NORM_CONSUMER);

    f        = base;
    f.x.ne1  = 1;
    f.x.rows = 1;
    check_reason("gather shape", f, GGML_SYCL_NORM_SHAPE);
    f       = base;
    f.r.ne0 = 7168;
    check_reason("other width", f, GGML_SYCL_NORM_SHAPE);
    f            = base;
    f.w_post.ne1 = 2;
    check_reason("weight is not one row", f, GGML_SYCL_NORM_SHAPE);

    f         = base;
    f.res.f32 = false;
    check_reason("residual not F32", f, GGML_SYCL_NORM_TYPE);
    f           = base;
    f.w_pre.f32 = false;
    check_reason("weight not F32", f, GGML_SYCL_NORM_TYPE);

    f        = base;
    f.x.view = true;
    check_reason("x is a view", f, GGML_SYCL_NORM_STRIDE);
    f                = base;
    f.res.contiguous = false;
    check_reason("res not contiguous", f, GGML_SYCL_NORM_STRIDE);

    for (const float bad : { 0.f, -1e-8f, INFINITY, NAN }) {
        f          = base;
        f.eps_post = bad;
        check_reason("bad post epsilon", f, GGML_SYCL_NORM_EPS);
        f         = base;
        f.eps_pre = bad;
        check_reason("bad pre epsilon", f, GGML_SYCL_NORM_EPS);
    }

    f      = base;
    f.x.lo = 0;
    check_reason("x unresolved", f, GGML_SYCL_NORM_UNRESOLVED);
    f = base;
    f.w_post.lo += 2;
    check_reason("weight misaligned", f, GGML_SYCL_NORM_UNRESOLVED);

    f         = base;
    f.half_lo = 0;
    check_reason("no half scratch", f, GGML_SYCL_NORM_SCRATCH);
    f = base;
    f.half_bytes -= 64;
    check_reason("short half scratch", f, GGML_SYCL_NORM_SCRATCH);
    f = base;
    f.half_lo += 32;
    check_reason("misaligned half scratch", f, GGML_SYCL_NORM_SCRATCH);

    // In-place overlap mutation: r shifted by one element over x is not the identical range.
    f      = base;
    f.r.lo = base.x.lo + 4;
    check_reason("r overlaps x at an offset", f, GGML_SYCL_NORM_ALIAS);
    f      = base;
    f.r.lo = base.res.lo + 4;
    check_reason("r overlaps res at an offset", f, GGML_SYCL_NORM_ALIAS);
    f      = base;
    f.r.lo = base.w_post.lo;  // a write over a weight, even where it fits, is never admitted
    check_reason("r over a weight", f, GGML_SYCL_NORM_ALIAS);
    f         = base;
    f.half_lo = base.x.lo;
    check_reason("half scratch over x", f, GGML_SYCL_NORM_ALIAS);
    f         = base;
    f.half_lo = base.r.lo;
    check_reason("half scratch over r", f, GGML_SYCL_NORM_ALIAS);
    f         = base;
    f.side_lo = base.half_lo + 64;
    check_reason("half scratch over group side", f, GGML_SYCL_NORM_ALIAS);

    // The edges of the overlap test: one element (4 bytes) of overlap refuses, ranges that only touch are disjoint.
    {
        const uint64_t M    = uint64_t(ggml_sycl_norm_cols) * full_rows * 4;
        const uint64_t half = uint64_t(ggml_sycl_norm_cols) * full_rows * 2;
        f                   = base;
        f.r.lo              = base.x.lo + M - 4;
        check_reason("r overlaps the end of x by 4 bytes", f, GGML_SYCL_NORM_ALIAS);
        f      = base;
        f.r.lo = base.x.lo - M + 4;
        check_reason("r overlaps the start of x by 4 bytes", f, GGML_SYCL_NORM_ALIAS);
        f      = base;
        f.r.lo = base.x.lo - M;
        check_reason("r touches the start of x", f, GGML_SYCL_NORM_OK);
        f        = base;
        f.r.lo   = base.x.lo + M;
        f.res.lo = f.r.lo + M;
        check_reason("r touches the end of x", f, GGML_SYCL_NORM_OK);

        f            = base;
        f.half_bytes = half;
        check_reason("half scratch exactly sized", f, GGML_SYCL_NORM_OK);
        f.half_bytes = half - 1;
        check_reason("half scratch short by 1 byte", f, GGML_SYCL_NORM_SCRATCH);
        f.half_bytes = half - 2;
        check_reason("half scratch short by 2 bytes", f, GGML_SYCL_NORM_SCRATCH);

        f            = base;
        f.half_bytes = half;
        f.half_lo    = base.side_lo - half;
        check_reason("half scratch touches the group scratch", f, GGML_SYCL_NORM_OK);
        f.half_lo = base.side_lo - half + 64;
        check_reason("half scratch overlaps the group scratch by 64", f, GGML_SYCL_NORM_ALIAS);
        f.half_lo = base.side_lo + base.side_bytes - 64;
        check_reason("half scratch overlaps the group scratch tail by 64", f, GGML_SYCL_NORM_ALIAS);
    }

    f          = base;
    f.group_ok = false;
    check_reason("group would decline", f, GGML_SYCL_NORM_GROUP);
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    check_decisions();
    printf("test-sycl-norm-prompt-plan OK (%d reasons)\n", int(GGML_SYCL_NORM_COUNT) - 1);
    return 0;
}
