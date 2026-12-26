// llama.cpp-2jim: the compute-extra recycling pool (ggml/src/ggml-sycl/compute-extra-recycle.hpp), on the host.
//
// A SYCL compute buffer created one ggml_tensor_extra_gpu per activation tensor on every graph rebuild and released
// them two rebuilds later; with a graph that alternates shape that churn cost ~11 ms per shape change on a 52-layer
// model. The pool lets the reset park the stale extras and init_tensor adopt them for the tensor with the same plan-slot
// key. This test drives the pool with the same generation rule buffer_reset applies and checks:
//   1. the key separates what must not share an extra (name, op, shape, strides, offset, view offset) and matches the
//      same tensor of a rebuilt graph;
//   2. a park is refused for an extra with no noted key, and adopt hands out each parked extra once;
//   3. alternating two graph shapes, the steady state creates no extra and releases none, every extra is released
//      exactly once by the end, and the buffer holds at most three graphs' worth;
//   4. a graph that changes every time adopts nothing, but init_tensor takes a parked extra and resets it
//      (llama.cpp-lre8), so it creates two graphs' worth in all and holds at most three;
//   5. an extra that names storage outside its own buffer, on this or another device, does not qualify for parking.
// No device, no SYCL runtime, no model: safe at any parallelism.

#include "ggml-sycl/compute-extra-recycle.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

struct fake_extra {
    int      id;
    uint64_t alloc_generation = 0;
    bool     released         = false;
};

ggml_tensor make_tensor(const char * name, char * data, int64_t ne0, int64_t ne1) {
    ggml_tensor t;
    std::memset(&t, 0, sizeof(t));
    std::strncpy(t.name, name, GGML_MAX_NAME - 1);
    t.type  = GGML_TYPE_F32;
    t.op    = GGML_OP_ADD;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = 1;
    t.ne[3] = 1;
    t.nb[0] = sizeof(float);
    t.nb[1] = t.nb[0] * ne0;
    t.nb[2] = t.nb[1] * ne1;
    t.nb[3] = t.nb[2];
    t.data  = data;
    return t;
}

void test_key() {
    static char buf[1 << 16];
    ggml_tensor a = make_tensor("attn_norm-0", buf + 256, 64, 8);
    ggml_tensor b = make_tensor("attn_norm-0", buf + 256, 64, 8);  // the same tensor of a rebuilt graph

    ggml_sycl_compute_extra_key ka{}, kb{};
    CHECK(ggml_sycl_compute_extra_key_make(&a, a.data, buf, sizeof(buf), &ka));
    CHECK(ggml_sycl_compute_extra_key_make(&b, b.data, buf, sizeof(buf), &kb));
    CHECK(ka == kb);
    CHECK(ka.hash() == kb.hash());
    CHECK(ka.offset == 256);

    auto differs = [&](ggml_tensor t) {
        ggml_sycl_compute_extra_key k{};
        if (!ggml_sycl_compute_extra_key_make(&t, t.data, buf, sizeof(buf), &k)) {
            return true;
        }
        return !(k == ka);
    };
    ggml_tensor c = a;
    std::strncpy(c.name, "attn_norm-1", GGML_MAX_NAME - 1);
    CHECK(differs(c));
    c    = a;
    c.op = GGML_OP_MUL;
    CHECK(differs(c));
    c       = a;
    c.ne[1] = 1;  // the decode graph's tensor of the same name
    CHECK(differs(c));
    c       = a;
    c.nb[1] = c.nb[1] * 2;
    CHECK(differs(c));
    c      = a;
    c.data = buf + 512;
    CHECK(differs(c));
    c      = a;
    c.type = GGML_TYPE_F16;
    CHECK(differs(c));
    c       = a;
    c.flags = GGML_TENSOR_FLAG_OUTPUT;
    CHECK(differs(c));

    // a view: keyed by its own address and its offset into the source
    ggml_tensor src  = make_tensor("kq-0", buf + 1024, 64, 8);
    ggml_tensor view = make_tensor("kq-0 (view)", nullptr, 32, 8);
    view.view_src    = &src;
    view.view_offs   = 128;
    ggml_sycl_compute_extra_key kv{};
    CHECK(
        ggml_sycl_compute_extra_key_make(&view, static_cast<char *>(src.data) + view.view_offs, buf, sizeof(buf), &kv));
    CHECK(kv.is_view == 1 && kv.view_offs == 128 && kv.offset == 1024 + 128);
    ggml_sycl_compute_extra_key other = kv;
    other.is_view                     = 0;
    CHECK(!(other == kv));
    other           = kv;
    other.view_offs = 0;
    CHECK(!(other == kv));

    // data outside the buffer takes no part
    ggml_tensor                 out = make_tensor("x", buf + sizeof(buf), 4, 4);
    ggml_sycl_compute_extra_key ko{};
    CHECK(!ggml_sycl_compute_extra_key_make(&out, out.data, buf, sizeof(buf), &ko));
    CHECK(!ggml_sycl_compute_extra_key_make(&a, nullptr, buf, sizeof(buf), &ko));
}

// The hash leaves out type, flags, strides and is_view, so adopt() must compare the whole key, not trust the bucket.
void test_adopt_compares_the_key() {
    static char                 buf[4096];
    ggml_tensor                 t = make_tensor("a", buf, 4, 4);
    ggml_sycl_compute_extra_key k{};
    CHECK(ggml_sycl_compute_extra_key_make(&t, t.data, buf, sizeof(buf), &k));
    ggml_sycl_compute_extra_key type = k, flags = k, stride = k, view = k;
    type.type    = GGML_TYPE_I32;
    flags.flags  = GGML_TENSOR_FLAG_OUTPUT;
    stride.nb[1] = k.nb[1] * 2;
    view.is_view = 1;

    ggml_sycl_compute_extra_pool<fake_extra> pool;
    fake_extra                               e{ 1 };
    pool.note(&e, k);
    CHECK(pool.park(&e));
    for (const auto & wrong : { type, flags, stride, view }) {
        CHECK(wrong.hash() == k.hash());  // same bucket: only the comparison can refuse it
        CHECK(pool.adopt(wrong) == nullptr);
    }
    CHECK(pool.parked() == 1);
    CHECK(pool.adopt(k) == &e);
}

void test_pool_basics() {
    static char                              buf[4096];
    ggml_sycl_compute_extra_pool<fake_extra> pool;
    fake_extra                               e1{ 1 }, e2{ 2 }, e3{ 3 };
    ggml_tensor                              t1 = make_tensor("a", buf, 4, 4);
    ggml_tensor                              t2 = make_tensor("a", buf, 4, 4);  // same key as t1 (two identical views)
    ggml_sycl_compute_extra_key              k1{};
    CHECK(ggml_sycl_compute_extra_key_make(&t1, t1.data, buf, sizeof(buf), &k1));
    ggml_sycl_compute_extra_key k2{};
    CHECK(ggml_sycl_compute_extra_key_make(&t2, t2.data, buf, sizeof(buf), &k2));

    CHECK(!pool.park(&e3));  // never noted: the caller releases it
    pool.note(&e1, k1);
    pool.note(&e2, k2);
    CHECK(pool.park(&e1));
    CHECK(pool.park(&e2));
    CHECK(pool.parked() == 2);
    fake_extra * a = pool.adopt(k1);
    fake_extra * b = pool.adopt(k1);
    CHECK(a != nullptr && b != nullptr && a != b);
    CHECK(pool.adopt(k1) == nullptr);
    CHECK(pool.parked() == 0);
    CHECK(pool.noted() == 2);  // the adopters keep the key

    pool.forget(&e1);
    CHECK(!pool.park(&e1));
    CHECK(pool.park(&e2));
    int drained = 0;
    pool.drain([&](fake_extra * e) {
        CHECK(e == &e2);
        ++drained;
    });
    CHECK(drained == 1 && pool.parked() == 0 && pool.noted() == 0);
}

// The buffer: tensor_extras plus the pool, with buffer_reset's generation rule and init_tensor's adopt-or-create.
struct fake_buffer {
    std::vector<fake_extra *>                tensor_extras;
    ggml_sycl_compute_extra_pool<fake_extra> pool;
    uint64_t                                 gen     = 0;
    int                                      created = 0;
    int                                      adopted = 0;
    int                                      reused  = 0;  // parked extras of another tensor, reset and handed on
    int                                      freed   = 0;
    int                                      next_id = 0;
    std::vector<fake_extra *>                all;
    char                                     base[1 << 16];

    void release(fake_extra * e) {
        CHECK(!e->released);  // released exactly once
        e->released = true;
        ++freed;
    }

    void reset() {
        ++gen;
        pool.drain([&](fake_extra * e) { release(e); });
        for (size_t i = 0; i < tensor_extras.size();) {
            fake_extra * e = tensor_extras[i];
            if (e->alloc_generation + 1 < gen) {
                if (!pool.park(e)) {
                    pool.forget(e);
                    release(e);
                }
                tensor_extras[i] = tensor_extras.back();
                tensor_extras.pop_back();
            } else {
                ++i;
            }
        }
    }

    void init_tensor(ggml_tensor * t) {
        ggml_sycl_compute_extra_key key{};
        CHECK(ggml_sycl_compute_extra_key_make(t, t->data, base, sizeof(base), &key));
        fake_extra * e = pool.parked() > 0 ? pool.adopt(key) : nullptr;
        if (e != nullptr) {
            ++adopted;
        } else if ((e = pool.take_any()) != nullptr) {
            ++reused;  // the backend resets it here
        } else {
            e = new fake_extra{ next_id++ };
            all.push_back(e);
            ++created;
        }
        tensor_extras.push_back(e);
        e->alloc_generation = gen;
        pool.note(e, key);
    }

    // a rebuilt graph: fresh tensor structs, the plan of `shape` (n tensors of n_rows rows each)
    void build(int n, int64_t n_rows) {
        reset();
        for (int i = 0; i < n; ++i) {
            std::string name = "t-" + std::to_string(i);
            ggml_tensor t    = make_tensor(name.c_str(), base + 64 * i * n_rows, 4, n_rows);
            init_tensor(&t);
        }
    }

    size_t held() const { return tensor_extras.size() + pool.parked(); }

    void destroy() {
        for (fake_extra * e : tensor_extras) {
            release(e);
        }
        tensor_extras.clear();
        pool.drain([&](fake_extra * e) { release(e); });
        for (fake_extra * e : all) {
            CHECK(e->released);
            delete e;
        }
        all.clear();
    }
};

void test_alternating_shapes() {
    const int   n = 40;
    fake_buffer b;
    size_t      max_held = 0;
    // prompt (8 rows) and decode (1 row) alternate, as a chat does
    for (int round = 0; round < 10; ++round) {
        const int created_before = b.created;
        b.build(n, 8);
        if (round >= 1) {
            CHECK(b.created == created_before);  // the prompt graph's extras come back
        }
        max_held              = std::max(max_held, b.held());
        const int created_mid = b.created;
        b.build(n, 1);
        if (round >= 1) {
            CHECK(b.created == created_mid);  // and so do the decode graph's
        }
        max_held = std::max(max_held, b.held());
    }
    CHECK(b.created == 2 * n);
    CHECK(b.adopted == 18 * n);
    CHECK(max_held <= 3 * (size_t) n);
    b.destroy();
}

void test_changing_shapes() {
    const int   n = 16;
    fake_buffer b;
    size_t      max_held = 0;
    for (int round = 0; round < 12; ++round) {
        b.build(n, 1 + round);  // never the same shape twice
        max_held = std::max(max_held, b.held());
    }
    CHECK(b.adopted == 0);
    CHECK(b.created == 2 * n);  // the two graphs that are live; every later build reuses the one before them
    CHECK(b.reused == 10 * n);
    CHECK(max_held <= 3 * (size_t) n);
    b.destroy();
}

// Decode steps whose row count and tensor count vary for a long time: the live extras and the noted keys stay bounded,
// and every extra is released once.
void test_varying_shapes_do_not_grow() {
    const int   rows[]   = { 1, 4, 2, 4, 3, 1, 1, 8 };
    const int   counts[] = { 24, 30, 24, 18, 30 };
    fake_buffer b;
    size_t      max_held = 0;
    for (int round = 0; round < 500; ++round) {
        b.build(counts[round % 5], rows[round % 8]);
        max_held = std::max(max_held, b.held());
        CHECK(b.created - b.freed == (int) b.held());  // nothing is live outside the buffer
        CHECK(b.pool.noted() <= b.held());
    }
    CHECK(max_held <= 3 * 30);
    b.destroy();
}

// take_any() hands out each parked extra once, whatever its key, and adopt() never returns one it handed out.
void test_take_any() {
    char                        base[256];
    ggml_tensor                 t1 = make_tensor("a", base, 4, 1);
    ggml_tensor                 t2 = make_tensor("b", base + 32, 4, 1);
    ggml_sycl_compute_extra_key k1{};
    ggml_sycl_compute_extra_key k2{};
    CHECK(ggml_sycl_compute_extra_key_make(&t1, t1.data, base, sizeof(base), &k1));
    CHECK(ggml_sycl_compute_extra_key_make(&t2, t2.data, base, sizeof(base), &k2));

    fake_extra                               e1{ 1 };
    fake_extra                               e2{ 2 };
    ggml_sycl_compute_extra_pool<fake_extra> pool;
    CHECK(pool.take_any() == nullptr);
    pool.note(&e1, k1);
    pool.note(&e2, k2);
    CHECK(pool.park(&e1));
    CHECK(pool.park(&e2));
    fake_extra * first  = pool.take_any();
    fake_extra * second = pool.take_any();
    CHECK(first != nullptr && second != nullptr && first != second);
    CHECK(pool.parked() == 0);
    CHECK(pool.take_any() == nullptr);
    CHECK(pool.adopt(k1) == nullptr);
    CHECK(pool.adopt(k2) == nullptr);
}

}  // namespace

// An extra that names storage outside its own buffer must not reach another graph.
void test_holds_only_own_storage() {
    struct fake_handle {
        bool set = false;

        bool valid() const { return set; }
    };

    struct fake_storage {
        void *      data_device[4] = {};
        fake_handle data_handle[4];
    };

    static char buf[256];
    static char elsewhere[16];
    const auto  ok = [](const fake_storage & e) {
        return ggml_sycl_compute_extra_holds_only_own_storage(e, 1, 4, buf, sizeof(buf));
    };
    fake_storage own;
    own.data_device[1]     = buf + 64;
    own.data_handle[1].set = true;
    CHECK(ok(own));
    fake_storage e   = own;
    e.data_device[0] = elsewhere;  // a copy published on another device
    CHECK(!ok(e));
    e                    = own;
    e.data_handle[3].set = true;  // the same, by handle only, in the last slot
    CHECK(!ok(e));
    e                = own;
    e.data_device[1] = elsewhere;  // a replacement on the buffer's own device
    CHECK(!ok(e));
    e.data_device[1] = buf + sizeof(buf);
    CHECK(!ok(e));
    e.data_device[1] = nullptr;
    CHECK(!ok(e));
}

int main() {
    test_holds_only_own_storage();
    test_key();
    test_adopt_compares_the_key();
    test_pool_basics();
    test_alternating_shapes();
    test_changing_shapes();
    test_varying_shapes_do_not_grow();
    test_take_any();
    if (g_failures != 0) {
        std::fprintf(stderr, "test-sycl-compute-extra-recycle: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-sycl-compute-extra-recycle: OK\n");
    return 0;
}
