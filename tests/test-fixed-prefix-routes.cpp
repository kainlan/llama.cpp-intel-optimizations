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
    CHECK(trace_layer_index("ffn_moe_topk-0", "ffn_moe_topk-") == 0);
    CHECK(trace_layer_index("l_last-39", "l_last-") == 39);
    for (auto name : { "ffn_moe_topk-4294967297", "ffn_moe_topk-", "ffn_moe_topk-1x", "ffn_moe_topk--0",
                       "ffn_moe_topk- 1", "ffn_moe_topk-01", "ffn_moe_topk-+1", "l_last-1" }) {
        CHECK(trace_layer_index(name, "ffn_moe_topk-") == -1);
    }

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

    // Each decode call needs its own ordered, single-row witness, even after a complete call.
    decode_routes step(3);
    CHECK(!step.complete());
    CHECK(step.add(0, 1, {}));
    CHECK(!step.add(2, 1, {}));
    CHECK(!step.add(1, 1, {}));  // later callbacks cannot repair a bad step
    CHECK(!step.complete());

    step = decode_routes(3);
    CHECK(step.add(0, 1, {}));
    CHECK(!step.add(0, 1, {}));  // a second layer zero must not restart the step
    CHECK(!step.complete());

    step = decode_routes(3);
    CHECK(step.add(0, 1, {}));
    CHECK(step.add(1, 1, {}));
    CHECK(!step.complete());  // missing final layer
    CHECK(step.add(2, 1, {}));
    CHECK(step.complete());
    CHECK(!step.add(2, 1, {}));
    CHECK(!step.complete());

    step = decode_routes(3);
    CHECK(!step.complete());
    CHECK(!step.add(0, 1, { 3, 6 }));  // stale prompt or previous decode IDs
    CHECK(!step.complete());
    CHECK(!decode_routes(3).add(0, 2, {}));
    CHECK(!decode_routes(3).add(0, 0, {}));
    CHECK(!decode_routes(3).add(1, 1, {}));
    return 0;
}
