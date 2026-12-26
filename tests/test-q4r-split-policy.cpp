// Host-only. Compile with C++17, without a backend or model: the Q4R split policy on a synthetic capture shaped like
// the plain Qwen4 run (101 splits per step, 51 on the device, 41 keyed, ten indexer splits re-keyed at step 27).
#include "../ggml/src/ggml-sycl/tests/q4r-split-policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

#define CHECK(x)                                                 \
    do {                                                         \
        if (!(x)) {                                              \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
            std::exit(1);                                        \
        }                                                        \
    } while (0)

using q4r::split_mode;

static constexpr int n_splits = 101;  // even ids on the device, odd ids on the CPU
static constexpr int length   = 20;   // nodes per split
static constexpr int steps    = 128;

static bool device_split(int s) {
    return s % 2 == 0;
}

static bool profitable(int s) {
    return s % 10 != 8;  // the indexer top-k splits: one op, nothing worth a graph
}

static bool indexer_q(int s) {
    return s % 10 == 6;  // splits 6, 16, ..., 96: layers 3, 7, ..., 39
}

struct run {
    std::string            fault;
    q4r::split_policy      policy;
    std::vector<uintptr_t> memory = std::vector<uintptr_t>(n_splits * length);  // the graph's node array
    std::map<std::pair<int, int>, split_mode> modes;                            // (step, split) -> mode

    const void * at(int s, int offset) const { return &memory[size_t(s) * length + size_t(offset)]; }

    bool planted(const char * name, int step, int s, int want_step, int want_split) const {
        return fault == name && step == want_step && s == want_split;
    }

    // One backend compute call per piece; the first piece of a split also reports its plan.
    bool split(int step, int s, bool prompt, bool last_ubatch) {
        std::vector<int> cuts   = { 7, 13 };
        std::vector<int> fusion = { 4, 15 };
        if (planted("cut-pair", step, s, 1, 2) || planted("cut-control", step, s, 2, 2) ||
            planted("prefill-cut", step, s, 0, 2)) {
            fusion.push_back(7);
        }
        std::vector<std::pair<int, int>> pieces;
        int                              start = 0;
        for (int c : cuts) {
            pieces.push_back({ start, c });
            start = c;
        }
        pieces.push_back({ start, length });
        if (planted("lost-start", step, s, 5, 20)) {
            pieces.erase(pieces.begin());
        }
        if (planted("lost-unfinished", step, s, 5, 20)) {
            pieces.pop_back();
        }
        if (planted("unfinished-end", step, s, 5, n_splits - 1)) {
            pieces.pop_back();  // no later split of this step to notice it
        }
        if (planted("past-end", step, s, 5, 20)) {
            pieces.back().second++;
        }
        if (planted("cut-at-start", step, s, 5, 20)) {
            fusion.push_back(0);
        }
        if (planted("cut-at-end", step, s, 5, 20)) {
            fusion.push_back(length);
        }
        for (const auto & range : pieces) {
            q4r::split_policy::piece piece;
            const void *             base = at(s, range.first);
            if (planted("unknown", step, s, 9, 40) && range.first == 0) {
                static uintptr_t stray[length];
                base = stray;
            }
            if (!policy.enter(base, range.second - range.first, piece)) {
                return false;
            }
            split_mode mode = piece.mode;
            if (piece.first) {
                q4r::split_plan plan;
                plan.nodes.assign(&memory[size_t(s) * length], &memory[size_t(s) * length] + length);
                if (planted("piece-key", step, s, 4, 30)) {
                    plan.nodes.resize(size_t(range.second));
                }
                plan.decode        = !prompt || (last_ubatch && s == n_splits - 1);
                plan.profitable    = profitable(s) && !planted("counter", step, s, 6, 12);
                plan.key.signature = uint64_t(s) + (indexer_q(s) && step >= 27 ? 1000 : 0);
                if (fault == "rewarm-missing" && indexer_q(s)) {
                    plan.key.signature = uint64_t(s);
                }
                if (fault == "rewarm-extra" && s == 0 && step >= 27) {
                    plan.key.signature = 1000;
                }
                if (fault == "wrong-step" && step >= 2) {
                    plan.key.storage = 1;  // storage that does not survive into the second step
                }
                plan.key.names = uint64_t(s);
                if (fault == "shared-key" && s == 4) {
                    plan.key.signature = plan.key.names = 2;  // two splits on one key
                }
                plan.key.n_nodes   = length;
                plan.key.device    = 0;
                plan.key.is_decode = plan.decode;
                plan.fusable_cuts  = fusion;
                bool ok            = false;
                mode               = policy.plan(plan, ok);
                if (!ok) {
                    return false;
                }
                modes[{ step, s }] = mode;
            }
            // compute_impl reports whether it walked the piece node by node.
            if (planted("not-executed", step, s, 3, 0)) {
                continue;
            }
            const bool per_node = mode == split_mode::PER_NODE || planted("prefill-per-node", step, s, 0, 0);
            if (!policy.executed(per_node)) {
                return false;
            }
        }
        return true;
    }

    // graph_optimize for every device split of a freshly built graph, then the pieces in split order.
    bool graph(int step, bool prompt, bool last_ubatch) {
        for (size_t i = 0; i < memory.size(); ++i) {
            memory[i] = 0x1000 + i;
        }
        for (int s = 0; s < n_splits; ++s) {
            if (device_split(s)) {
                policy.note_split(at(s, 0), &memory[size_t(s) * length], length);
            }
        }
        if (fault == "stale" && step == 7) {
            memory[size_t(50) * length + 3] ^= 1;  // a node replaced after graph_optimize
        }
        for (int s = 0; s < n_splits; ++s) {
            if (device_split(s) && !split(step, s, prompt, last_ubatch)) {
                return false;
            }
        }
        return true;
    }

    bool all() {
        if (!policy.arm(q4r::plain_split_profile())) {
            return false;
        }
        for (int step = 0; step < steps; ++step) {
            const int tokens = step ? 1 : 1766;
            CHECK(!policy.complete());  // a capture that stops here is not a complete one
            if (!policy.begin_step(step, tokens)) {
                return false;
            }
            for (int ubatch = 0; ubatch < (step ? 1 : 4); ++ubatch) {
                if (!graph(step, step == 0, ubatch == 3)) {
                    return false;
                }
            }
            if (!policy.end_step(step)) {
                return false;
            }
        }
        return policy.complete();
    }
};

static int count(const run & r, int step, split_mode mode) {
    int n = 0;
    for (int s = 0; s < n_splits; ++s) {
        const auto it = r.modes.find({ step, s });
        n += it != r.modes.end() && it->second == mode;
    }
    return n;
}

static void expect_failure(const char * fault, const char * reason) {
    run r;
    r.fault = fault;
    CHECK(!r.all());
    CHECK(r.policy.failed());
    if (r.policy.reason() != reason) {
        std::fprintf(stderr, "%s: failed with '%s', expected '%s'\n", fault, r.policy.reason().c_str(), reason);
        std::exit(1);
    }
    std::printf("RED   %-16s %s\n", fault, r.policy.reason().c_str());
}

int main() {
    for (const char * fault : { "", "cut-control" }) {
        run r;
        r.fault = fault;
        CHECK(r.all());
        // Prompt: never changed, the last ubatch's decode-shaped split included.
        CHECK(count(r, 0, split_mode::PASS) == 51 && r.policy.history()[0].keyed == 0);
        // Prediction 2 warms every keyed split up fused; prediction 3 records them, so it walks every node.
        CHECK(count(r, 1, split_mode::FUSED) == 41 && count(r, 1, split_mode::PASS) == 10);
        CHECK(count(r, 2, split_mode::PER_NODE) == 41 && count(r, 2, split_mode::FUSED) == 0);
        CHECK(count(r, 26, split_mode::PER_NODE) == 41);
        // Prediction 28: only the ten re-keyed indexer_q splits run fused again; prediction 29 records them.
        CHECK(count(r, 27, split_mode::FUSED) == 10 && count(r, 27, split_mode::PER_NODE) == 31);
        for (int s = 6; s < n_splits; s += 10) {
            CHECK((r.modes[std::make_pair(27, s)] == split_mode::FUSED &&
                   r.modes[std::make_pair(28, s)] == split_mode::PER_NODE));
        }
        CHECK(count(r, 28, split_mode::PER_NODE) == 41 && count(r, 127, split_mode::PER_NODE) == 41);
        const auto & h = r.policy.history();
        CHECK(h.size() == steps && h[1].warmups == 41 && h[2].records == 41 && h[27].warmups == 10 &&
              h[28].records == 10 && h[3].replays == 41 && h[27].replays == 31);
        CHECK(h[2].pieces[int(split_mode::PER_NODE)] == 41 * 3 && h[2].pieces[int(split_mode::PASS)] == 10 * 3);
        std::printf("GREEN %-16s %s\n", *fault ? fault : "plain", r.policy.step_line(27).c_str());
    }
    expect_failure("lost-start", "piece starts inside a split: key lost in slicing");
    expect_failure("lost-unfinished", "split left unfinished: key lost in slicing");
    expect_failure("piece-key", "split changed after graph_optimize");
    expect_failure("stale", "split changed after graph_optimize");
    expect_failure("wrong-step", "step counters differ from the plain profile");
    expect_failure("shared-key", "step counters differ from the plain profile");
    expect_failure("rewarm-missing", "step counters differ from the plain profile");
    expect_failure("rewarm-extra", "step counters differ from the plain profile");
    expect_failure("counter", "step counters differ from the plain profile");
    expect_failure("prefill-per-node", "per-node execution without a per-node decision");
    expect_failure("prefill-cut", "callback cut a fusion pair");
    expect_failure("cut-pair", "callback cut a fusion pair");
    expect_failure("unknown", "unknown split");
    expect_failure("not-executed", "per-node decision not executed");
    expect_failure("unfinished-end", "split left unfinished at step end");
    expect_failure("past-end", "piece runs past its split");
    expect_failure("cut-at-start", "invalid fusion cut");
    expect_failure("cut-at-end", "invalid fusion cut");

    // Arming is once per process, and nothing runs outside a step.
    q4r::split_policy p;
    CHECK(p.arm(q4r::plain_split_profile()) && !p.arm(q4r::plain_split_profile()) && p.failed());
    q4r::split_policy        q;
    q4r::split_policy::piece piece;
    uintptr_t                node = 1;
    CHECK(q.arm(q4r::plain_split_profile()));
    q.note_split(&node, &node, 1);
    CHECK(!q.enter(&node, 1, piece) && q.reason() == "compute outside a step");

    // Steps come in order, once each. Two tokens are already a prompt step.
    q4r::split_policy skip, repeat, two, one;
    CHECK(skip.arm(q4r::plain_split_profile()) && !skip.begin_step(1, 1) && skip.reason() == "invalid step");
    CHECK(two.arm(q4r::plain_split_profile()) && two.begin_step(0, 2) && two.end_step(0) && !two.complete());
    CHECK(one.arm(q4r::plain_split_profile()) && one.begin_step(0, 1) && !one.end_step(0));
    CHECK(repeat.arm(q4r::plain_split_profile()) && repeat.begin_step(0, 2) && repeat.end_step(0) &&
          !repeat.begin_step(0, 2) && repeat.reason() == "invalid step");

    // A new split in reused memory replaces an older one it overlaps, also when it starts elsewhere.
    q4r::split_policy moved;
    uintptr_t         nodes[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    CHECK(moved.arm(q4r::plain_split_profile()) && moved.begin_step(0, 2));
    moved.note_split(&nodes[0], &nodes[0], 5);
    moved.note_split(&nodes[3], &nodes[3], 5);
    CHECK(!moved.enter(&nodes[0], 5, piece) && moved.reason() == "unknown split");
    return 0;
}
