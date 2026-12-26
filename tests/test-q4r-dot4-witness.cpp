// Host-only. Compile with C++17, without a backend or model.
#include "../ggml/src/ggml-sycl/tests/q4r-dot4-witness.hpp"

#include <cstdio>
#include <cstdlib>

#define CHECK(x)                                                 \
    do {                                                         \
        if (!(x)) {                                              \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
            std::exit(1);                                        \
        }                                                        \
    } while (0)

using namespace q4r;

static int             weight, other, stream;
static constexpr owner model{ 1, 2, 0, 3 };
static const binding   live{ model, 4, &stream, 0 };

static void arm(witness & w, bool serial = true) {
    CHECK(w.configure(serial ? "serial-reference" : "tiled-replay", !serial));
    CHECK(w.bind(model, &weight));
    CHECK(w.begin(0, 1766));
}

static void submit(witness & w, int step, int ordinal, int width) {
    const int      t     = step ? 1 : (ordinal == 3 ? 230 : 512);
    const uint64_t graph = 10 + ordinal * 2;
    CHECK(w.start(live, &weight, graph, t, step ? 8192 : 2048, true) == width);
    size_t bytes = (size_t(t) * width * 8 + 255) / 256 * 256;
    for (int first = 0; first < 8192; first += width) {
        CHECK(w.executed(first, width, bytes));
    }
    CHECK(w.submitted());
    w.drain(live, graph, false);
}

int main() {
    for (bool serial : { true, false }) {
        witness w;
        CHECK(w.configure(serial ? "serial-reference" : "tiled-replay", !serial));
        CHECK(w.walk(0, budget, budget, 0));
        CHECK(w.acquire(0, budget, 1, budget, 1, 0));
        CHECK(w.bind(model, &weight));
        int calls = 0;
        for (int i = 0; i < 128; ++i) {
            CHECK(w.begin(i, i ? 1 : 1766));
            for (int j = 0; j < (i ? 1 : 4); ++j) {
                submit(w, i, calls++, i ? 8192 : (serial ? 1 : 2048));
            }
            CHECK(w.end());
        }
        CHECK(w.complete());
        CHECK(w.rows()[3].tokens == 230 && w.rows()[3].bytes == (serial ? 2048u : 3768320u));
        CHECK(w.rows()[130].tokens == 1 && w.rows()[130].count == 1);
        CHECK(!w.begin(128, 1) && !w.complete());
    }
    for (auto role : { "", "tiled", "serial-reference ", "tiled-replay" }) {
        witness w;
        CHECK(!w.configure(role, false));
        CHECK(!w.configure("serial-reference", false));
    }
    for (int fault = 0; fault < 20; ++fault) {
        witness w;
        arm(w, false);
        binding b = live;
        if (fault == 0) {
            b.model.generation++;
        }
        if (fault == 1) {
            b.device++;
        }
        if (fault == 2) {
            b.queue = nullptr;
        }
        if (fault == 3) {
            b.context = 0;
        }
        if (fault == 4) {
            w.begin(1, 1);
        }
        if (fault == 5) {
            w.configure("serial-reference", false);
        }
        if (fault == 6) {
            w.walk(0, budget, budget + 1, 0);
        }
        if (fault == 7) {
            w.acquire(0, budget, budget, budget - 1, 1, 0);
        }
        if (fault == 8) {
            w.acquire(0, budget, 1, budget, 2, 0);
        }
        if (fault == 9) {
            w.acquire(0, budget, 1, budget, 1, 1);
        }
        w.start(b, fault == 10 ? &other : &weight, 2, fault == 11 ? 230 : 512, fault == 12 ? 8192 : 2048, fault != 13);
        for (int j = 0; j < 4; ++j) {
            if (fault == 14 && j == 2) {
                continue;
            }
            w.executed((fault == 15 && j == 1) ? 0 : j * 2048, fault == 16 ? 1 : 2048, fault == 17 ? 4096 : budget);
        }
        if (fault != 18) {
            w.submitted();
        }
        if (fault == 19) {
            w.fail();
        }
        // A missing finish can only be diagnosed at the end of the step.
        CHECK(w.valid() == (fault == 18));
        CHECK(!w.end() && !w.valid());
    }
    for (int fault = 0; fault < 6; ++fault) {
        witness w;
        arm(w, false);
        for (int j = 0; j < 3; ++j) {
            submit(w, 0, j, 2048);
        }
        CHECK(w.start(live, &weight, 16, 230, 2048, true) == 2048);
        for (int j = 0; j < 4; ++j) {
            CHECK(w.executed(j * 2048, 2048, 3768320));
        }
        CHECK(w.submitted());
        binding b = live;
        if (fault == 0) {
            b.queue = &other;
        }
        if (fault == 1) {
            b.context++;
        }
        if (fault == 2) {
            b.model.txn++;
        }
        if (fault != 3) {
            w.drain(b, fault == 4 ? 15 : 16, fault == 5);
        }
        CHECK(!w.end() && !w.valid());
    }
    std::puts("Q4R DOT4 witness: pass");
}
