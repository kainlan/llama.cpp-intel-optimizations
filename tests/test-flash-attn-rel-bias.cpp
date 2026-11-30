// ggml_flash_attn_ext_set_rel_bias: the API (Inkling Task 30c, llama.cpp-39ed) and, from Inkling Task 30d, the CPU
// kernel against the dense construction Inkling used before (a per-head F32 mask from a gathered table, softmax
// outside FA). CPU only: no device is enumerated.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#ifdef __linux__
#    include <sys/prctl.h>
#endif
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

struct rel_shape {
    int64_t D, n_q, n_head, n_head_kv, n_kv, ne3, n_bucket;
};

struct fa_tensors {
    ggml_tensor * q;
    ggml_tensor * k;
    ggml_tensor * v;
    ggml_tensor * mask;
    ggml_tensor * out;
    ggml_tensor * table;
    ggml_tensor * q_pos;
    ggml_tensor * kv_pos;
};

static fa_tensors make_fa(ggml_context * ctx, const rel_shape & s) {
    fa_tensors t;
    t.q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.D, s.n_q, s.n_head, s.ne3);
    t.k      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
    t.v      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
    t.mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.n_kv, s.n_q, 1, s.ne3);
    t.out    = ggml_flash_attn_ext(ctx, t.q, t.k, t.v, t.mask, 1.0f / std::sqrt((float) s.D), 0.0f, 0.0f);
    t.table  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.n_bucket, s.n_head, s.n_q, s.ne3);
    t.q_pos  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_q, s.ne3);
    t.kv_pos = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_kv, s.ne3);
    return t;
}

static ggml_context * meta_ctx() {
    const ggml_init_params ip = { ggml_tensor_overhead() * 32, nullptr, true };
    return ggml_init(ip);
}

static const rel_shape SMALL = { 128, 7, 24, 8, 1536, 2, 1025 };

using fa_case = std::function<void(ggml_context *, fa_tensors &)>;

struct child_result {
    int         status;
    std::string err;  // the child's stderr
};

// Runs fn on a fresh SMALL op in a child process and collects its exit status and stderr.
static child_result run_child(const fa_case & fn) {
    child_result r = { -1, "" };
    int          fds[2];
    if (pipe(fds) != 0) {
        return r;
    }
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        return r;
    }
    if (pid == 0) {
#ifdef __linux__
        prctl(PR_SET_DUMPABLE, 0);  // no core dump: apport would take one for each deliberate abort
#endif
        close(fds[0]);
        dup2(fds[1], STDERR_FILENO);
        ggml_context * ctx = meta_ctx();
        fa_tensors     t   = make_fa(ctx, SMALL);
        fn(ctx, t);
        _exit(0);
    }
    close(fds[1]);
    char buf[512];
    for (;;) {
        const ssize_t n = read(fds[0], buf, sizeof(buf));
        if (n > 0) {
            r.err.append(buf, (size_t) n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    close(fds[0]);
    while (waitpid(pid, &r.status, 0) < 0 && errno == EINTR) {
    }
    return r;
}

// true when fn ran to the end in the child
static bool returns(const fa_case & fn) {
    const child_result r = run_child(fn);
    return WIFEXITED(r.status) && WEXITSTATUS(r.status) == 0;
}

// true when the child died of SIGABRT in the GGML_ASSERT whose condition text contains `cond`
static bool aborts_at(const char * cond, const fa_case & fn) {
    const child_result r = run_child(fn);
    if (!(WIFSIGNALED(r.status) && WTERMSIG(r.status) == SIGABRT)) {
        return false;
    }
    const size_t at = r.err.find("GGML_ASSERT(");
    return at != std::string::npos && r.err.find(cond, at) != std::string::npos;
}

static void test_api() {
    ggml_context * ctx = meta_ctx();
    fa_tensors     t   = make_fa(ctx, SMALL);
    CHECK(!ggml_flash_attn_ext_has_rel_bias(t.out));
    ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, t.kv_pos);
    CHECK(t.out->src[6] == t.table && t.out->src[7] == t.q_pos && t.out->src[8] == t.kv_pos);
    CHECK(ggml_flash_attn_ext_has_rel_bias(t.out));
    CHECK(!ggml_flash_attn_ext_has_rel_bias(ggml_add(ctx, t.q, t.q)));
    ggml_free(ctx);

    using T = fa_tensors;
    // the control: the same call in a child runs to the end
    CHECK(returns([](ggml_context *, T & t) { ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, t.kv_pos); }));
    // each shape or type mismatch aborts in its own assert
    CHECK(aborts_at("table->type == GGML_TYPE_F32", [](ggml_context * c, T & t) {
        ggml_tensor * tt = ggml_new_tensor_4d(c, GGML_TYPE_F16, SMALL.n_bucket, SMALL.n_head, SMALL.n_q, SMALL.ne3);
        ggml_flash_attn_ext_set_rel_bias(t.out, tt, t.q_pos, t.kv_pos);
    }));
    CHECK(aborts_at("ggml_is_contiguous(table)", [](ggml_context * c, T & t) {
        ggml_tensor * tt = ggml_new_tensor_4d(c, GGML_TYPE_F32, SMALL.n_bucket, SMALL.n_q, SMALL.n_head, SMALL.ne3);
        ggml_flash_attn_ext_set_rel_bias(t.out, ggml_permute(c, tt, 0, 2, 1, 3), t.q_pos, t.kv_pos);
    }));
    CHECK(aborts_at("table->ne[1] == q->ne[2]", [](ggml_context * c, T & t) {  // KV heads, not query heads
        ggml_tensor * tt = ggml_new_tensor_4d(c, GGML_TYPE_F32, SMALL.n_bucket, SMALL.n_head_kv, SMALL.n_q, SMALL.ne3);
        ggml_flash_attn_ext_set_rel_bias(t.out, tt, t.q_pos, t.kv_pos);
    }));
    CHECK(aborts_at("table->ne[3] == q->ne[3]", [](ggml_context * c, T & t) {
        ggml_tensor * tt = ggml_new_tensor_4d(c, GGML_TYPE_F32, SMALL.n_bucket, SMALL.n_head, SMALL.n_q, 1);
        ggml_flash_attn_ext_set_rel_bias(t.out, tt, t.q_pos, t.kv_pos);
    }));
    CHECK(aborts_at("q_pos->type == GGML_TYPE_I32", [](ggml_context * c, T & t) {
        ggml_tensor * qp = ggml_new_tensor_2d(c, GGML_TYPE_F32, SMALL.n_q, SMALL.ne3);
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, qp, t.kv_pos);
    }));
    CHECK(aborts_at("q_pos->ne[0] == q->ne[1]", [](ggml_context * c, T & t) {
        ggml_tensor * qp = ggml_new_tensor_2d(c, GGML_TYPE_I32, SMALL.n_q + 1, SMALL.ne3);
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, qp, t.kv_pos);
    }));
    CHECK(aborts_at("kv_pos->type == GGML_TYPE_I32", [](ggml_context * c, T & t) {
        ggml_tensor * kp = ggml_new_tensor_2d(c, GGML_TYPE_F32, SMALL.n_kv, SMALL.ne3);
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, kp);
    }));
    CHECK(aborts_at("kv_pos->ne[0] == k->ne[1]", [](ggml_context * c, T & t) {
        ggml_tensor * kp = ggml_new_tensor_2d(c, GGML_TYPE_I32, SMALL.n_kv - 1, SMALL.ne3);
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, kp);
    }));
    CHECK(aborts_at("kv_pos->ne[1] == q->ne[3]", [](ggml_context * c, T & t) {  // one stream for two
        ggml_tensor * kp = ggml_new_tensor_2d(c, GGML_TYPE_I32, SMALL.n_kv, 1);
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, kp);
    }));
    CHECK(aborts_at("a rel bias is already set", [](ggml_context *, T & t) {  // twice
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, t.kv_pos);
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, t.kv_pos);
    }));
    CHECK(aborts_at("a->op == GGML_OP_FLASH_ATTN_EXT", [](ggml_context * c, T & t) {  // not a FLASH_ATTN_EXT
        ggml_flash_attn_ext_set_rel_bias(ggml_add(c, t.q, t.q), t.table, t.q_pos, t.kv_pos);
    }));
    // with kv_rows: ggml_flash_attn_ext_rows accepts k1 and rows, so the death is set_rel_bias's own src[5] assert
    CHECK(aborts_at("a->src[5] == NULL", [](ggml_context * c, T & t) {
        ggml_tensor * k1   = ggml_new_tensor_4d(c, GGML_TYPE_F16, SMALL.D, SMALL.n_kv, SMALL.n_head_kv, 1);
        ggml_tensor * rows = ggml_new_tensor_2d(c, GGML_TYPE_I32, SMALL.n_kv, SMALL.ne3);
        ggml_tensor * fa   = ggml_flash_attn_ext_rows(c, t.q, k1, k1, t.mask, rows, 1.0f, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_rel_bias(fa, t.table, t.q_pos, t.kv_pos);
    }));
}

int main() {
    // the death children inherit it: the abort path would otherwise attach a debugger
    setenv("GGML_NO_BACKTRACE", "1", 1);
    // the death cases fork, so they must run before any CPU compute starts threads
    test_api();
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
