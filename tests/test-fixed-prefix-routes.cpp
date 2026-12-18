#include "fixed-prefix-routes.hpp"

#include <cstdio>

#define CHECK(expr)                                      \
    do {                                                 \
        if (!(expr)) {                                   \
            std::fprintf(stderr, "failed: %s\n", #expr); \
            return 1;                                    \
        }                                                \
    } while (0)

int main() {
    prompt_routes p(5, 3, 2, 8);
    const int32_t data[]      = { 3, 6, 7, 1, 4, 5, 2, 6, 3, 0, 7, 6 };
    const int32_t duplicate[] = { 4, 4 };
    CHECK(!p.add(1, 1, data, 4));
    CHECK(p.add(0, 3, data, 4));
    CHECK(!p.add(1, 4, data, 4));
    CHECK(p.add(1, 3, data, 4));
    CHECK(!p.add(1, 3, data, 4));
    CHECK(p.add(2, 1, data, 4));
    CHECK(!p.complete());
    CHECK(p.add(0, 2, data, 4));
    CHECK(!p.add(1, 2, data, 1));
    CHECK(p.add(1, 2, data, 4));
    CHECK(!p.complete());
    CHECK(!p.add(2, 1, duplicate, 2));
    CHECK(p.add(2, 1, data, 4));
    CHECK(p.complete());
    CHECK(!p.add(0, 1, data, 4));
    CHECK(p.ids[4] == -1 && p.ids[6] == 4 && p.ids[16] == 3 && p.ids[28] == 3);

    // No final-layer output from the first micro-batch.
    prompt_routes cropped(2, 2, 2, 8);
    CHECK(cropped.add(0, 1, data, 2));
    CHECK(cropped.add(0, 1, data, 2));
    CHECK(cropped.add(1, 1, data, 2));
    CHECK(cropped.complete() && cropped.ids[2] == -1);

    // Five tokens in two logical batches, each split into smaller micro-batches. A later
    // requested row must not hide a missing final-layer callback at the first boundary.
    prompt_routes missing(5, 2, 2, 8, 3);
    CHECK(missing.add(0, 2, data, 2));
    CHECK(missing.add(0, 1, data, 2));
    CHECK(!missing.complete_through(3));
    CHECK(!missing.add(0, 2, data, 2));
    CHECK(missing.add(1, 1, data, 2));
    CHECK(missing.complete_through(3));
    CHECK(!missing.complete_through(4));
    CHECK(missing.add(0, 2, data, 2));
    CHECK(missing.add(1, 1, data, 2));
    CHECK(missing.complete());
    return 0;
}
