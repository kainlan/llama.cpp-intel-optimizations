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

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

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

struct rel_case {
    const char * name;
    int64_t      n_kv, n_q, ne3;
    bool         sinks;
    int32_t      q_base;    // position of query 0 of stream 0; stream s adds s
    float        softcap;   // FA's logit_softcap; 0 = off
    float        max_bias;  // FA's ALiBi max_bias; 0 = off (slope 1)
};

// The test's own bucket rule, written from the API comment, not shared with the kernel.
static int64_t ref_bucket(int32_t qp, int32_t kvp, int64_t n_bucket) {
    if (kvp < 0) {
        return n_bucket - 1;
    }
    const int64_t d = (int64_t) qp - kvp;
    return (d >= 0 && d < n_bucket - 1) ? d : n_bucket - 1;
}

struct host_data {
    std::vector<float>       q, table, sinks;
    std::vector<ggml_fp16_t> k, v, mask;
    std::vector<int32_t>     q_pos, kv_pos;
};

// Every 97th cell is empty (kv_pos -1) and masked, except cell 13, which stays unmasked so that an empty cell reads
// the last bucket. A cell after the query is masked (causal), except the last cell, which gets position q + 3 and
// stays unmasked so that a negative distance is read. Every query sees at least cell 13. Cell j of stream s sits at
// position j + s, so a kernel that drops kv_pos's stream stride reads the wrong row. With ALiBi (max_bias > 0) an
// unmasked cell's mask is a finite value in (-2, 0], so slope*mask differs from mask; otherwise it is 0.
static host_data make_data(const rel_shape & s, const rel_case & c, bool zero_table, uint32_t seed) {
    std::mt19937                          rng(seed);
    std::mt19937                          rng_mask(seed + 1);  // its own stream: the other inputs do not move
    std::uniform_real_distribution<float> u1(-1.0f, 1.0f), u2(-2.0f, 2.0f), u3(0.0f, 2.0f);
    host_data                             h;
    h.q.resize(s.D * s.n_q * s.n_head * s.ne3);
    h.k.resize(s.D * s.n_kv * s.n_head_kv * s.ne3);
    h.v.resize(h.k.size());
    h.table.resize(s.n_bucket * s.n_head * s.n_q * s.ne3);
    h.sinks.resize(s.n_head);
    for (auto & x : h.q) {
        x = u1(rng);
    }
    for (auto & x : h.k) {
        x = ggml_fp32_to_fp16(u1(rng));
    }
    for (auto & x : h.v) {
        x = ggml_fp32_to_fp16(u1(rng));
    }
    for (auto & x : h.table) {
        x = zero_table ? 0.0f : u2(rng);
    }
    for (auto & x : h.sinks) {
        x = u2(rng);
    }
    h.q_pos.resize(s.n_q * s.ne3);
    h.kv_pos.resize(s.n_kv * s.ne3);
    h.mask.resize(s.n_kv * s.n_q * s.ne3);
    for (int64_t sq = 0; sq < s.ne3; ++sq) {
        // positions first
        for (int64_t i = 0; i < s.n_q; ++i) {
            h.q_pos[sq * s.n_q + i] = c.q_base + (int32_t) sq + (int32_t) i;
        }
        for (int64_t j = 0; j < s.n_kv; ++j) {
            h.kv_pos[sq * s.n_kv + j] = (j % 97 == 13) ? -1 : (int32_t) (j + sq);
        }
        h.kv_pos[sq * s.n_kv + s.n_kv - 1] = h.q_pos[sq * s.n_q + s.n_q - 1] + 3;  // after every query
        // then the mask, from the final positions
        for (int64_t i = 0; i < s.n_q; ++i) {
            const int32_t qp = h.q_pos[sq * s.n_q + i];
            for (int64_t j = 0; j < s.n_kv; ++j) {
                const int32_t kvp                     = h.kv_pos[sq * s.n_kv + j];
                const bool    alive                   = j == 13 || j == s.n_kv - 1 || (kvp >= 0 && kvp <= qp);
                const float   live                    = c.max_bias > 0.0f ? -u3(rng_mask) : 0.0f;
                h.mask[(sq * s.n_q + i) * s.n_kv + j] = ggml_fp32_to_fp16(alive ? live : -INFINITY);
            }
        }
    }
    return h;
}

static ggml_backend_t g_cpu = nullptr;

// Runs the graph built by `build` on the CPU backend; returns the output's floats.
static std::vector<float> run(const std::function<ggml_tensor *(ggml_context *, ggml_context *)> & build,
                              const std::function<void(ggml_context *)> &                          upload) {
    const ggml_init_params ip_in = { ggml_tensor_overhead() * 32, nullptr, true };
    const ggml_init_params ip_g  = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context *         cin   = ggml_init(ip_in);
    ggml_context *         cg    = ggml_init(ip_g);
    ggml_tensor *          out   = build(cin, cg);
    ggml_backend_buffer_t  buf   = ggml_backend_alloc_ctx_tensors(cin, g_cpu);
    upload(cin);
    ggml_cgraph * gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_cpu));
    CHECK(ggml_gallocr_alloc_graph(ga, gf));
    CHECK(ggml_backend_graph_compute(g_cpu, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_gallocr_free(ga);
    ggml_backend_buffer_free(buf);
    ggml_free(cg);
    ggml_free(cin);
    return res;
}

static double nmse(const std::vector<float> & a, const std::vector<float> & ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - ref[i];
        num += d * d;
        den += (double) ref[i] * ref[i];
    }
    return den > 0.0 ? num / den : num;
}

static void set_named(ggml_context * cin, const char * name, const void * data) {
    ggml_tensor * t = ggml_get_tensor(cin, name);
    if (t != nullptr) {
        ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
    }
}

// every input the two graphs may declare; a graph that does not declare one skips it
static void upload_all(ggml_context * cin, const host_data & h) {
    set_named(cin, "q", h.q.data());
    set_named(cin, "k", h.k.data());
    set_named(cin, "v", h.v.data());
    set_named(cin, "m", h.mask.data());
    set_named(cin, "s", h.sinks.data());
    set_named(cin, "t", h.table.data());
    set_named(cin, "qp", h.q_pos.data());
    set_named(cin, "kp", h.kv_pos.data());
}

// FA with the rel bias (with_rel) or without it
static std::vector<float> run_fa(const rel_shape & s, const host_data & h, const rel_case & c, bool with_rel) {
    return run(
        [&](ggml_context * cin, ggml_context * cg) {
            ggml_tensor * q = ggml_new_tensor_4d(cin, GGML_TYPE_F32, s.D, s.n_q, s.n_head, s.ne3);
            ggml_set_name(q, "q");
            ggml_tensor * k = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
            ggml_set_name(k, "k");
            ggml_tensor * v = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
            ggml_set_name(v, "v");
            ggml_tensor * m = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.n_kv, s.n_q, 1, s.ne3);
            ggml_set_name(m, "m");
            ggml_tensor * sk = ggml_new_tensor_1d(cin, GGML_TYPE_F32, s.n_head);
            ggml_set_name(sk, "s");
            ggml_tensor * t = ggml_new_tensor_4d(cin, GGML_TYPE_F32, s.n_bucket, s.n_head, s.n_q, s.ne3);
            ggml_set_name(t, "t");
            ggml_tensor * qp = ggml_new_tensor_2d(cin, GGML_TYPE_I32, s.n_q, s.ne3);
            ggml_set_name(qp, "qp");
            ggml_tensor * kp = ggml_new_tensor_2d(cin, GGML_TYPE_I32, s.n_kv, s.ne3);
            ggml_set_name(kp, "kp");
            ggml_tensor * out =
                ggml_flash_attn_ext(cg, q, k, v, m, 1.0f / std::sqrt((float) s.D), c.max_bias, c.softcap);
            ggml_flash_attn_ext_set_sinks(out, c.sinks ? sk : nullptr);
            if (with_rel) {
                ggml_flash_attn_ext_set_rel_bias(out, t, qp, kp);
            }
            ggml_prec_set_acc(out, GGML_PREC_F32);
            return out;
        },
        [&](ggml_context * cin) { upload_all(cin, h); });
}

// The dense side with softcap and ALiBi, in the order the API states: softcap(scale*kq), then the rel bias, then
// slope*mask. The bias is gathered per head into an F32 tensor and added with ggml_add, and soft_max_ext (scale 1)
// adds slope*mask, so the slope multiplies the mask and not the bias.
static std::vector<float> run_dense_capped(const rel_shape & s, const host_data & h, const rel_case & c) {
    std::vector<float> rel(s.n_kv * s.n_q * s.n_head * s.ne3);
    for (int64_t sq = 0; sq < s.ne3; ++sq) {
        for (int64_t hd = 0; hd < s.n_head; ++hd) {
            for (int64_t i = 0; i < s.n_q; ++i) {
                const int32_t qp  = h.q_pos[sq * s.n_q + i];
                const float * row = &h.table[((sq * s.n_q + i) * s.n_head + hd) * s.n_bucket];
                for (int64_t j = 0; j < s.n_kv; ++j) {
                    rel[((sq * s.n_head + hd) * s.n_q + i) * s.n_kv + j] =
                        row[ref_bucket(qp, h.kv_pos[sq * s.n_kv + j], s.n_bucket)];
                }
            }
        }
    }
    return run(
        [&](ggml_context * cin, ggml_context * cg) {
            ggml_tensor * q = ggml_new_tensor_4d(cin, GGML_TYPE_F32, s.D, s.n_q, s.n_head, s.ne3);
            ggml_set_name(q, "q");
            ggml_tensor * k = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
            ggml_set_name(k, "k");
            ggml_tensor * v = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
            ggml_set_name(v, "v");
            ggml_tensor * m = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.n_kv, s.n_q, 1, s.ne3);
            ggml_set_name(m, "m");
            ggml_tensor * sk = ggml_new_tensor_1d(cin, GGML_TYPE_F32, s.n_head);
            ggml_set_name(sk, "s");
            ggml_tensor * r = ggml_new_tensor_4d(cin, GGML_TYPE_F32, s.n_kv, s.n_q, s.n_head, s.ne3);
            ggml_set_name(r, "rel");
            const float   scale = 1.0f / std::sqrt((float) s.D);
            ggml_tensor * kq    = ggml_mul_mat(cg, k, q);  // [n_kv, n_q, n_head, ne3]
            if (c.softcap != 0.0f) {
                // softcap first, as FA applies it: softcap * tanh(scale * kq / softcap)
                kq = ggml_scale(cg, ggml_tanh(cg, ggml_scale(cg, kq, scale / c.softcap)), c.softcap);
            } else {
                kq = ggml_scale(cg, kq, scale);
            }
            kq = ggml_add(cg, kq, r);                             // then the rel bias
            kq = ggml_soft_max_ext(cg, kq, m, 1.0f, c.max_bias);  // then slope*mask
            if (c.sinks) {
                ggml_soft_max_add_sinks(kq, sk);
            }
            ggml_tensor * vt  = ggml_cont(cg, ggml_permute(cg, v, 1, 0, 2, 3));  // [n_kv, D, n_head_kv, ne3]
            ggml_tensor * kqv = ggml_mul_mat(cg, vt, kq);                        // [D, n_q, n_head, ne3]
            return ggml_cont(cg, ggml_permute(cg, kqv, 0, 2, 1, 3));             // [D, n_head, n_q, ne3] as FA's dst
        },
        [&](ggml_context * cin) {
            upload_all(cin, h);
            set_named(cin, "rel", rel.data());
        });
}

// The dense construction Inkling used before Inkling Task 30i: the bias gathered per head into an F32 mask, softmax
// outside FA. With softcap or ALiBi the case takes run_dense_capped.
static std::vector<float> run_dense(const rel_shape & s, const host_data & h, const rel_case & c) {
    if (c.softcap != 0.0f || c.max_bias != 0.0f) {
        return run_dense_capped(s, h, c);
    }
    const bool         sinks = c.sinks;
    std::vector<float> bias(s.n_kv * s.n_q * s.n_head * s.ne3);
    for (int64_t sq = 0; sq < s.ne3; ++sq) {
        for (int64_t hd = 0; hd < s.n_head; ++hd) {
            for (int64_t i = 0; i < s.n_q; ++i) {
                const int32_t qp  = h.q_pos[sq * s.n_q + i];
                const float * row = &h.table[((sq * s.n_q + i) * s.n_head + hd) * s.n_bucket];
                for (int64_t j = 0; j < s.n_kv; ++j) {
                    const float mv = ggml_fp16_to_fp32(h.mask[(sq * s.n_q + i) * s.n_kv + j]);
                    bias[((sq * s.n_head + hd) * s.n_q + i) * s.n_kv + j] =
                        mv == -INFINITY ? -INFINITY : row[ref_bucket(qp, h.kv_pos[sq * s.n_kv + j], s.n_bucket)] + mv;
                }
            }
        }
    }
    return run(
        [&](ggml_context * cin, ggml_context * cg) {
            ggml_tensor * q = ggml_new_tensor_4d(cin, GGML_TYPE_F32, s.D, s.n_q, s.n_head, s.ne3);
            ggml_set_name(q, "q");
            ggml_tensor * k = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
            ggml_set_name(k, "k");
            ggml_tensor * v = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
            ggml_set_name(v, "v");
            ggml_tensor * sk = ggml_new_tensor_1d(cin, GGML_TYPE_F32, s.n_head);
            ggml_set_name(sk, "s");
            ggml_tensor * b = ggml_new_tensor_4d(cin, GGML_TYPE_F32, s.n_kv, s.n_q, s.n_head, s.ne3);
            ggml_set_name(b, "bias");
            ggml_tensor * kq = ggml_mul_mat(cg, k, q);  // [n_kv, n_q, n_head, ne3]
            kq               = ggml_soft_max_ext(cg, kq, b, 1.0f / std::sqrt((float) s.D), 0.0f);
            if (sinks) {
                ggml_soft_max_add_sinks(kq, sk);
            }
            ggml_tensor * vt  = ggml_cont(cg, ggml_permute(cg, v, 1, 0, 2, 3));  // [n_kv, D, n_head_kv, ne3]
            ggml_tensor * kqv = ggml_mul_mat(cg, vt, kq);                        // [D, n_q, n_head, ne3]
            return ggml_cont(cg, ggml_permute(cg, kqv, 0, 2, 1, 3));             // [D, n_head, n_q, ne3] as FA's dst
        },
        [&](ggml_context * cin) {
            upload_all(cin, h);
            set_named(cin, "bias", bias.data());
        });
}

// The names say which CPU path the shape selects (ggml_compute_forward_flash_attn_ext_f16: use_split_kv_path for
// neq1 == 1 && neq3 == 1 && nek1 >= 512, use_tiled for neq1 >= the Q tile); the test cannot observe the path.
static const rel_case CASES[] = {
    { "decode-split-kv  n_kv 1536 n_q 1",        1536, 1,   1, true,  1535, 0.0f, 0.0f },
    { "decode-ne3-2     n_kv 4096 n_q 1",        4096, 1,   2, true,  4095, 0.0f, 0.0f },
    { "one-chunk        n_kv 4096 n_q 7",        4096, 7,   1, true,  4089, 0.0f, 0.0f },
    { "one-chunk-ne3-2  n_kv 1536 n_q 7 nosink", 1536, 7,   2, false, 1529, 0.0f, 0.0f },
    { "tiled            n_kv 1536 n_q 512",      1536, 512, 1, true,  1024, 0.0f, 0.0f },
    { "beyond-extent    n_kv 1536 n_q 7",        1536, 7,   1, true,  2000, 0.0f, 0.0f },
    // q_base 0: the live empty cell 13 has a distance inside the table, so only the kv_pos >= 0 clause sends it to the
    // last bucket (mirrors test-backend-ops' q_base 0 cases)
    { "empty-cell-near  n_kv 1536 n_q 7",        1536, 7,   1, true,  0,    0.0f, 0.0f },
    { "empty-cell-near  n_kv 1536 n_q 1",        1536, 1,   1, true,  0,    0.0f, 0.0f },
    { "empty-cell-near  n_kv 1536 n_q 512",      1536, 512, 1, true,  0,    0.0f, 0.0f },
    // the bias sits after the softcap and outside the ALiBi slope
    { "softcap-alibi    n_kv 1536 n_q 7",        1536, 7,   1, true,  1529, 2.0f, 8.0f },
    { "softcap-alibi-tiled n_kv 1536 n_q 512",   1536, 512, 1, true,  1024, 2.0f, 8.0f },
    { "softcap-alibi-decode n_kv 1536 n_q 1",    1536, 1,   1, true,  1535, 2.0f, 8.0f },
};

// K or V rows as kv_type stores them: the F16 values as they are, or NVFP4 blocks of them. The sub-blocks of the
// NVFP4 rows are scaled apart so that their scale bytes differ, and one row is zero.
static std::vector<uint8_t> kv_data(ggml_type kv_type, const std::vector<ggml_fp16_t> & src) {
    std::vector<uint8_t> out(ggml_row_size(kv_type, (int64_t) src.size()));
    if (kv_type == GGML_TYPE_F16) {
        std::memcpy(out.data(), src.data(), out.size());
        return out;
    }
    std::vector<float> f(src.size());
    ggml_fp16_to_fp32_row(src.data(), f.data(), (int64_t) src.size());
    for (size_t i = 0; i < f.size(); ++i) {
        f[i] = i / 256 == 3 ? 0.0f : std::ldexp(f[i], (int) ((i / 16 + i / 256) % 5) - 2);
    }
    ggml_get_type_traits(kv_type)->from_float_ref(f.data(), out.data(), (int64_t) f.size());
    return out;
}

// The row kernel must match one_chunk bit for bit, including the partial query group at each head boundary.
// Relative bias, sinks and softcap must still take the general path, as must one query.
static void test_prompt(ggml_type kv_type, int64_t n_q) {
    const rel_shape          s = { 256, n_q, 8, 2, 256, 1, 33 };
    const rel_case           c = { "prompt", s.n_kv, s.n_q, 1, false, 100, 0.0f, 0.0f };
    host_data                h = make_data(s, c, false, 218);
    std::vector<ggml_fp16_t> q(h.q.size());
    ggml_fp32_to_fp16_row(h.q.data(), q.data(), q.size());
    for (int i = 0; i < s.n_kv; ++i) {
        h.mask[i] = ggml_fp32_to_fp16(-INFINITY);
    }
    if (s.n_q > 1) {
        h.mask[s.n_kv + 1] = ggml_fp32_to_fp16(-0.125f);
    }
    const std::vector<uint8_t> k_rows = kv_data(kv_type, h.k), v_rows = kv_data(kv_type, h.v);

    for (int variant = 0; variant < 4; ++variant) {
        auto compute = [&](bool ref) {
            ggml_backend_cpu_set_use_ref(g_cpu, ref);
            return run(
                [&](ggml_context * cin, ggml_context * cg) {
                    auto input = [&](const char * name, ggml_type type, int64_t n, int64_t heads) {
                        auto * x = ggml_new_tensor_3d(cin, type, s.D, heads, n);
                        ggml_set_name(x, name);
                        return ggml_permute(cg, x, 0, 2, 1, 3);
                    };
                    auto * m = ggml_new_tensor_2d(cin, GGML_TYPE_F16, s.n_kv, s.n_q);
                    ggml_set_name(m, "m");
                    auto * out = ggml_flash_attn_ext(
                        cg, input("q16", GGML_TYPE_F16, s.n_q, s.n_head), input("k", kv_type, s.n_kv, s.n_head_kv),
                        input("v", kv_type, s.n_kv, s.n_head_kv), m, 0.0625f, 0.0f, variant == 3 ? 2.0f : 0.0f);
                    if (variant == 1) {
                        auto * table = ggml_new_tensor_3d(cin, GGML_TYPE_F32, s.n_bucket, s.n_head, s.n_q);
                        auto * qp    = ggml_new_tensor_2d(cin, GGML_TYPE_I32, s.n_q, 1);
                        auto * kp    = ggml_new_tensor_2d(cin, GGML_TYPE_I32, s.n_kv, 1);
                        ggml_flash_attn_ext_set_rel_bias(out, ggml_set_name(table, "t"), ggml_set_name(qp, "qp"),
                                                         ggml_set_name(kp, "kp"));
                    } else if (variant == 2) {
                        auto * sinks = ggml_new_tensor_1d(cin, GGML_TYPE_F32, s.n_head);
                        ggml_flash_attn_ext_set_sinks(out, ggml_set_name(sinks, "s"));
                    }
                    return out;
                },
                [&](ggml_context * cin) {
                    upload_all(cin, h);
                    set_named(cin, "q16", q.data());
                    set_named(cin, "k", k_rows.data());
                    set_named(cin, "v", v_rows.data());
                });
        };
        const auto ref = compute(true);
        const auto got = compute(false);
        CHECK(!ref.empty() && ref.size() == got.size() &&
              memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
    }
}

// The same kernel over K/V row lists (ggml_flash_attn_ext_rows), one list per slice of n_q queries: 8 as a prompt builds
// them, 1 as a wide step of many sequences does. A list holds cells in no order, one of them twice, and padding (-1).
static void test_prompt_rows(ggml_type kv_type) {
    for (const int64_t n_q : { 8, 1 }) {
        const int64_t   n_slice = 128 / n_q;
        const int64_t   n_res   = 90;
        const int64_t   n_pad   = 7;
        const rel_shape s       = { 256, n_q, 8, 2, 256, n_slice, 1 };
        const rel_case           c       = { "prompt rows", s.n_kv, n_q, 1, false, 100, 0.0f, 0.0f };
        const host_data h       = make_data({ s.D, n_q * n_slice, s.n_head, s.n_head_kv, s.n_kv, 1, 1 }, c, false, 219);
        std::vector<ggml_fp16_t> q(h.q.size());
        ggml_fp32_to_fp16_row(h.q.data(), q.data(), q.size());
        const std::vector<uint8_t> k_rows = kv_data(kv_type, h.k), v_rows = kv_data(kv_type, h.v);

        std::mt19937             rng(220);
        std::vector<int32_t>     cells(n_res * n_slice, -1);
        std::vector<ggml_fp16_t> mask(n_res * n_q * n_slice, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t is = 0; is < n_slice; ++is) {
            std::vector<int32_t> all(s.n_kv);
            for (int32_t i = 0; i < s.n_kv; ++i) {
                all[i] = i;
            }
            std::shuffle(all.begin(), all.end(), rng);
            all[1] = all[0];
            std::copy(all.begin(), all.begin() + n_res - n_pad, cells.begin() + is * n_res);
            for (int64_t iq = 0; iq < n_q; ++iq) {
                // the last query of the last slice completes it: every entry of its row is -inf
                for (int64_t i = 0; i < n_res - n_pad && is * n_q + iq + 1 < n_q * n_slice; ++i) {
                    const float m                     = rng() % 4 == 0 ? -INFINITY : rng() % 4 == 0 ? -0.125f : 0.0f;
                    mask[(is * n_q + iq) * n_res + i] = ggml_fp32_to_fp16(m);
                }
            }
        }
        auto compute = [&](bool ref) {
            ggml_backend_cpu_set_use_ref(g_cpu, ref);
            return run(
                [&](ggml_context * cin, ggml_context * cg) {
                    auto input = [&](const char * name, ggml_type type, int64_t n, int64_t heads, int64_t slices) {
                        auto * x = ggml_new_tensor_4d(cin, type, s.D, heads, n, slices);
                        ggml_set_name(x, name);
                        return ggml_permute(cg, x, 0, 2, 1, 3);
                    };
                    auto * m = ggml_new_tensor_4d(cin, GGML_TYPE_F16, n_res, n_q, 1, n_slice);
                    auto * r = ggml_new_tensor_2d(cin, GGML_TYPE_I32, n_res, n_slice);
                    return ggml_flash_attn_ext_rows(
                        cg, input("q16", GGML_TYPE_F16, n_q, s.n_head, n_slice),
                        input("k", kv_type, s.n_kv, s.n_head_kv, 1), input("v", kv_type, s.n_kv, s.n_head_kv, 1),
                        ggml_set_name(m, "rows-mask"), ggml_set_name(r, "rows"), 0.0625f, 0.0f, 0.0f);
                },
                [&](ggml_context * cin) {
                    upload_all(cin, h);
                    set_named(cin, "q16", q.data());
                    set_named(cin, "k", k_rows.data());
                    set_named(cin, "v", v_rows.data());
                    set_named(cin, "rows", cells.data());
                    set_named(cin, "rows-mask", mask.data());
                });
        };
        const auto ref = compute(true);
        const auto got = compute(false);
        CHECK(!ref.empty() && ref.size() == got.size() &&
              memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
    }
}

static void test_cpu_kernel() {
    g_cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(g_cpu, 4);
    for (const ggml_type kv_type : { GGML_TYPE_F16, GGML_TYPE_NVFP4 }) {
        test_prompt(kv_type, 131);
        test_prompt(kv_type, 1);
        test_prompt_rows(kv_type);
    }
    for (const rel_case & c : CASES) {
        const rel_shape s = { 128, c.n_q, 24, 8, c.n_kv, c.ne3, 1025 };
        const host_data h = make_data(s, c, false, 1234);
        const double    e = nmse(run_fa(s, h, c, true), run_dense(s, h, c));
        std::printf("%-40s nmse %.3e\n", c.name, e);
        CHECK(e < 1e-6);
        // control: a zero table adds exactly 0.0f, so FA with it is bit-equal to FA without it
        const host_data h0 = make_data(s, c, true, 1234);
        const auto      a0 = run_fa(s, h0, c, true);
        const auto      b0 = run_fa(s, h0, c, false);
        CHECK(a0.size() == b0.size() && std::memcmp(a0.data(), b0.data(), a0.size() * sizeof(float)) == 0);
    }
    ggml_backend_free(g_cpu);
    g_cpu = nullptr;
}

int main() {
    // the death children inherit it: the abort path would otherwise attach a debugger
    setenv("GGML_NO_BACKTRACE", "1", 1);
    // the death cases fork, so they must run before any CPU compute starts threads
    test_api();
    test_cpu_kernel();
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
