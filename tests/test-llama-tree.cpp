// llama.cpp-d9ds: decode a tree of candidate tokens that follow one sequence in one pass, then keep one path of it
//
// llama.cpp-t2kv: a draft of a sequence can be rolled back on a sliding-window model, whatever the others decoded
//
// The model is a tiny Muse Glimmer (one full-attention layer and one sliding-window layer, window of 8 tokens). The
// oracle is an ordinary chain: the logits of a tree entry must equal those of a plain decode of the prefix followed by
// the path from the root of the tree to that entry.
//
// Without arguments it runs on the CPU. "--device NAME" runs it on that device instead, which is GPU work.

#include "../src/llama-arch.h"
#include "../src/llama-kv-cache-iswa.h"
#include "common.h"
#include "llama-cpp.h"
#include "sampling.h"
#include "test-tiny-model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static const uint32_t N_VOCAB  = 128;
static const uint32_t N_WINDOW = 8;
static const uint32_t N_CTX    = 1024;
static const uint32_t N_BATCH  = 64;
static const uint32_t N_UBATCH = 32;

static int    n_fail    = 0;
static float  tolerance = 1e-4f;
static float  diff_max  = 0.0f;

// the compact sliding-window cache (false, the server's default) is the one that runs out of empty cells first. the
// full-size one reuses the cells outside the window too, when its head reaches them
static bool   swa_full  = false;

static ggml_backend_dev_t devices[2] = { nullptr, nullptr };

#define CHECK(cond, ...)                                      \
    do {                                                      \
        if (!(cond)) {                                        \
            n_fail++;                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                     \
            fprintf(stderr, "\n");                            \
        }                                                     \
    } while (0)

// the errors logged since the last refusal check, to tell which rule refused
static std::string errors;
static std::string warnings;

static void check_refused_by(const char * what, const char * reason) {
    CHECK(errors.find(reason) != std::string::npos,
          "%s: not refused for '%s', the log says: %s", what, reason, errors.c_str());
    errors.clear();
}

struct entry {
    llama_seq_id seq;
    llama_token  token;
    llama_pos    pos;
    int32_t      parent;  // index in the batch, -1 for none
};

struct tree {
    std::vector<llama_token> token;   // entry 0 is the root
    std::vector<int32_t>     parent;  // -1 for the root
    std::vector<int32_t>     depth;

    int32_t n() const {
        return (int32_t) token.size();
    }

    // the entries from the root down to i
    std::vector<int32_t> path(int32_t i) const {
        std::vector<int32_t> res;
        for (; i >= 0; i = parent[i]) {
            res.push_back(i);
        }
        std::reverse(res.begin(), res.end());
        return res;
    }

    std::vector<int32_t> children(int32_t i) const {
        std::vector<int32_t> res;
        for (int32_t j = i + 1; j < n(); ++j) {
            if (parent[j] == i) {
                res.push_back(j);
            }
        }
        return res;
    }
};

using logits_t = std::vector<std::vector<float>>;

static llama_token random_token(std::mt19937 & rng) {
    return 1 + rng() % (N_VOCAB - 1);
}

static std::vector<llama_token> random_tokens(std::mt19937 & rng, size_t n) {
    std::vector<llama_token> res(n);
    for (auto & t : res) {
        t = random_token(rng);
    }
    return res;
}

// parents are picked at random among the earlier entries, so the depths are in no order
static tree random_tree(std::mt19937 & rng, int32_t n, int32_t depth_max) {
    tree res;

    res.token  = { random_token(rng) };
    res.parent = { -1 };
    res.depth  = { 0 };

    while (res.n() < n) {
        const int32_t p = rng() % res.n();
        if (res.depth[p] >= depth_max) {
            continue;
        }
        res.token .push_back(random_token(rng));
        res.parent.push_back(p);
        res.depth .push_back(res.depth[p] + 1);
    }

    return res;
}

// the entries of a tree whose root is at pos0, placed at offset off of the batch
static std::vector<entry> tree_entries(const tree & t, llama_seq_id seq, llama_pos pos0, int32_t off = 0) {
    std::vector<entry> res;
    for (int32_t i = 0; i < t.n(); ++i) {
        res.push_back({ seq, t.token[i], pos0 + t.depth[i], t.parent[i] < 0 ? -1 : off + t.parent[i] });
    }
    return res;
}

static std::vector<entry> chain_entries(llama_seq_id seq, const std::vector<llama_token> & tokens, llama_pos pos0) {
    std::vector<entry> res;
    for (size_t i = 0; i < tokens.size(); ++i) {
        res.push_back({ seq, tokens[i], pos0 + (llama_pos) i, -1 });
    }
    return res;
}

// decode one batch, every entry is an output
static int32_t decode(llama_context * ctx, const std::vector<entry> & entries, logits_t * logits = nullptr) {
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));

    for (const auto & e : entries) {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), e.seq, e.token);
        GGML_ASSERT(idx >= 0);
        llama_batch_ext_set_pos(batch.get(), idx, &e.pos);
        llama_batch_ext_set_output_logits(batch.get(), idx, true);
        if (e.parent >= 0) {
            GGML_ASSERT(llama_batch_ext_set_parent(batch.get(), idx, e.parent));
        }
    }

    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc != 0 || !logits) {
        return rc;
    }

    logits->clear();
    for (size_t i = 0; i < entries.size(); ++i) {
        const float * data = llama_get_logits_ith(ctx, i);
        GGML_ASSERT(data);
        logits->emplace_back(data, data + N_VOCAB);
    }

    return rc;
}

// decode an ordinary sequence from position pos0 in batches, keep the logits of the last n_keep tokens
static logits_t decode_chain(llama_context * ctx, llama_seq_id seq, const std::vector<llama_token> & tokens,
        llama_pos pos0, size_t n_keep) {
    logits_t res;

    for (size_t i = 0; i < tokens.size(); i += N_UBATCH) {
        const std::vector<llama_token> part(tokens.begin() + i, tokens.begin() + std::min(i + N_UBATCH, tokens.size()));

        logits_t logits;
        const int32_t rc = decode(ctx, chain_entries(seq, part, pos0 + (llama_pos) i), &logits);
        CHECK(rc == 0, "chain decode failed, rc = %d", rc);
        if (rc != 0) {
            break;
        }

        for (size_t j = 0; j < part.size(); ++j) {
            if (i + j + n_keep >= tokens.size()) {
                res.push_back(logits[j]);
            }
        }
    }

    return res;
}

static float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float res = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        res = std::isnan(d) ? INFINITY : std::max(res, d);
    }
    return res;
}

static void check_logits(
        const std::vector<float> & got,
        const std::vector<float> & want,
        const char               * what,
        int32_t                    i) {
    const float d = max_diff(got, want);
    diff_max = std::max(diff_max, d);
    CHECK(d <= tolerance, "%s: entry %d differs from the chain by %g", what, i, d);
}

// compare every entry of a decoded tree with an ordinary decode of its path in a clean context
static void check_tree(llama_context * ref, const std::vector<llama_token> & prefix, const tree & t,
        const logits_t & got, const char * what) {
    std::vector<bool> done(t.n(), false);

    for (int32_t leaf = t.n() - 1; leaf >= 0; --leaf) {
        if (done[leaf]) {
            continue;
        }

        const std::vector<int32_t> path = t.path(leaf);

        std::vector<llama_token> tokens = prefix;
        for (int32_t i : path) {
            tokens.push_back(t.token[i]);
        }

        llama_memory_clear(llama_get_memory(ref), true);
        const logits_t want = decode_chain(ref, 0, tokens, 0, path.size());

        for (size_t k = 0; k < path.size() && k < want.size(); ++k) {
            if (!done[path[k]]) {
                done[path[k]] = true;
                check_logits(got[path[k]], want[k], what, path[k]);
            }
        }
    }
}

// a random path from the root, as the target's picks would take it
static int32_t random_leaf(std::mt19937 & rng, const tree & t) {
    int32_t res = 0;
    while (true) {
        const std::vector<int32_t> next = t.children(res);
        if (next.empty() || rng() % 4 == 0) {
            return res;
        }
        res = next[rng() % next.size()];
    }
}

static llama_context_params context_params(bool fa, uint32_t n_seq = 1, bool unified = true) {
    llama_context_params cp = llama_context_default_params();

    cp.n_ctx           = N_CTX*(unified ? 1 : n_seq);
    cp.n_batch         = N_BATCH;
    cp.n_ubatch        = N_UBATCH;
    cp.n_seq_max       = n_seq;
    cp.kv_unified      = unified;
    cp.swa_full        = swa_full;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;

    return cp;
}

static llama_context_ptr make_context(llama_model * model, const llama_context_params & cp) {
    llama_context_ptr res(llama_init_from_model(model, cp));
    GGML_ASSERT(res);

    return res;
}

static llama_context_ptr make_context(llama_model * model, bool fa, uint32_t n_seq = 1, bool unified = true) {
    return make_context(model, context_params(fa, n_seq, unified));
}

// random trees after prefixes shorter and longer than the window
static void test_trees(llama_model * model, bool fa) {
    llama_context_ptr ctx = make_context(model, fa);
    llama_context_ptr ref = make_context(model, fa);

    std::mt19937 rng(1);

    const size_t n_prefix[] = { 0, 3, 7, 8, 9, 20, 41 };

    for (size_t round = 0; round < 21; ++round) {
        const std::vector<llama_token> prefix = random_tokens(rng, n_prefix[round % 7]);
        const tree t = random_tree(rng, 2 + rng() % 15, 1 + rng() % 6);

        llama_memory_clear(llama_get_memory(ctx.get()), true);
        decode_chain(ctx.get(), 0, prefix, 0, 0);

        logits_t got;
        const int32_t rc = decode(ctx.get(), tree_entries(t, 0, prefix.size()), &got);
        CHECK(rc == 0, "tree decode failed, rc = %d", rc);
        if (rc != 0) {
            continue;
        }

        check_tree(ref.get(), prefix, t, got, "random tree");
    }
}

// rounds of a tree and a random accepted path, long enough for the compact sliding-window cache of 256 cells to wrap
static void test_rounds(llama_model * model, bool fa) {
    llama_context_ptr ctx = make_context(model, fa);
    llama_context_ptr ref = make_context(model, fa);

    llama_memory_t mem = llama_get_memory(ctx.get());

    std::mt19937 rng(2);

    std::vector<llama_token> accepted = random_tokens(rng, 230);
    decode_chain(ctx.get(), 0, accepted, 0, 0);

    for (int round = 0; round < 24; ++round) {
        const tree t = random_tree(rng, 16, 2 + rng() % 5);
        const llama_pos pos0 = accepted.size();

        logits_t got;
        const int32_t rc = decode(ctx.get(), tree_entries(t, 0, pos0), &got);
        CHECK(rc == 0, "round %d: tree decode failed, rc = %d", round, rc);
        if (rc != 0) {
            return;
        }

        check_tree(ref.get(), accepted, t, got, "accepted rounds");

        const int32_t leaf = round % 5 == 0 ? 0 : random_leaf(rng, t);

        CHECK(llama_memory_seq_commit_path(ctx.get(), 0, pos0 + t.depth[leaf] + 1, leaf),
              "round %d: commit failed", round);

        for (int32_t i : t.path(leaf)) {
            accepted.push_back(t.token[i]);
        }

        CHECK(llama_memory_seq_pos_max(mem, 0) == (llama_pos) accepted.size() - 1, "round %d: pos_max = %d, want %d",
                round, llama_memory_seq_pos_max(mem, 0), (int) accepted.size() - 1);
    }

    CHECK(accepted.size() > 256 + N_WINDOW, "the rounds did not wrap the window cache, %zu tokens", accepted.size());

    // the next tokens see the accepted path only
    const std::vector<llama_token> next = random_tokens(rng, 3);
    const logits_t got = decode_chain(ctx.get(), 0, next, accepted.size(), next.size());

    std::vector<llama_token> all = accepted;
    all.insert(all.end(), next.begin(), next.end());

    llama_memory_clear(llama_get_memory(ref.get()), true);
    const logits_t want = decode_chain(ref.get(), 0, all, 0, next.size());

    for (size_t i = 0; i < next.size() && i < got.size() && i < want.size(); ++i) {
        check_logits(got[i], want[i], "after the rounds", i);
    }
}

// a tree of one sequence shares the batch with ordinary tokens of another, and the other sequence decodes between a
// tree and its commit: it must not take cells that the first one still needs
static void test_two_sequences(llama_model * model, bool fa) {
    llama_context_ptr ctx = make_context(model, fa, 3, true);
    llama_context_ptr ref = make_context(model, fa);

    std::mt19937 rng(3);

    std::vector<llama_token> seq0 = random_tokens(rng, 60);
    std::vector<llama_token> seq1 = random_tokens(rng, 30);

    decode_chain(ctx.get(), 0, seq0, 0, 0);
    decode_chain(ctx.get(), 1, seq1, 0, 0);

    for (int round = 0; round < 20; ++round) {
        const tree t = random_tree(rng, 14, 6);
        const llama_pos pos0 = seq0.size();

        // two entries of the other sequence, before and after the tree
        const std::vector<llama_token> other = random_tokens(rng, 2);

        std::vector<entry> entries = { { 1, other[0], (llama_pos) seq1.size(), -1 } };
        for (const auto & e : tree_entries(t, 0, pos0, 1)) {
            entries.push_back(e);
        }
        entries.push_back({ 1, other[1], (llama_pos) seq1.size() + 1, -1 });

        logits_t got;
        int32_t rc = decode(ctx.get(), entries, &got);
        CHECK(rc == 0, "round %d: mixed decode failed, rc = %d", round, rc);
        if (rc != 0) {
            return;
        }

        check_tree(ref.get(), seq0, t, logits_t(got.begin() + 1, got.end() - 1), "tree beside another sequence");

        std::vector<llama_token> want1 = seq1;
        want1.insert(want1.end(), other.begin(), other.end());

        llama_memory_clear(llama_get_memory(ref.get()), true);
        const logits_t ref1 = decode_chain(ref.get(), 0, want1, 0, 2);
        check_logits(got.front(), ref1[0], "other sequence", 0);
        check_logits(got.back(),  ref1[1], "other sequence", 1);
        seq1 = want1;

        // the other sequence moves on while the tree is pending
        const std::vector<llama_token> more = random_tokens(rng, 24);
        decode_chain(ctx.get(), 1, more, seq1.size(), 0);
        seq1.insert(seq1.end(), more.begin(), more.end());

        // accept the root only, so the next tokens need the oldest cells that a pending tree could give away
        const int32_t leaf = round % 2 == 0 ? 0 : random_leaf(rng, t);

        // the tree starts at entry 1 of the batch
        CHECK(llama_memory_seq_commit_path(ctx.get(), 0, pos0 + t.depth[leaf] + 1, 1 + leaf),
              "round %d: commit failed", round);

        for (int32_t i : t.path(leaf)) {
            seq0.push_back(t.token[i]);
        }

        const std::vector<llama_token> next = random_tokens(rng, 1);
        const logits_t got0 = decode_chain(ctx.get(), 0, next, seq0.size(), 1);
        seq0.push_back(next[0]);

        llama_memory_clear(llama_get_memory(ref.get()), true);
        const logits_t want0 = decode_chain(ref.get(), 0, seq0, 0, 1);
        if (!got0.empty() && !want0.empty()) {
            check_logits(got0[0], want0[0], "after a commit beside another sequence", round);
        }
    }
}

// while a tree is pending, another sequence decodes more tokens than the sliding-window cache of 256 cells holds. the
// cells that the pending sequence needs after its commit must survive: the bound is the root, not the deepest entry
static void test_slot_bound(llama_model * model, bool fa) {
    llama_context_ptr ctx = make_context(model, fa, 2, true);
    llama_context_ptr ref = make_context(model, fa);

    std::mt19937 rng(5);

    // a chain of six below the root, and one sibling so that the tree is pending
    tree t;
    t.token  = random_tokens(rng, 8);
    t.parent = { -1, 0, 1, 2, 3, 4, 5, 0 };
    t.depth  = {  0, 1, 2, 3, 4, 5, 6, 1 };

    for (const size_t n_history : { 100, 200, 250 }) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);

        std::vector<llama_token> seq0 = random_tokens(rng, n_history);
        decode_chain(ctx.get(), 0, seq0, 0, 0);

        CHECK(decode(ctx.get(), tree_entries(t, 0, seq0.size())) == 0, "tree decode failed");

        decode_chain(ctx.get(), 1, random_tokens(rng, 300), 0, 0);

        CHECK(llama_memory_seq_commit_path(ctx.get(), 0, seq0.size() + 1, 0), "commit failed");
        seq0.push_back(t.token[0]);

        const std::vector<llama_token> next = random_tokens(rng, 1);
        const logits_t got = decode_chain(ctx.get(), 0, next, seq0.size(), 1);
        seq0.push_back(next[0]);

        llama_memory_clear(llama_get_memory(ref.get()), true);
        const logits_t want = decode_chain(ref.get(), 0, seq0, 0, 1);

        if (!got.empty() && !want.empty()) {
            check_logits(got[0], want[0], "after another sequence filled the cache", n_history);
        }
    }
}

// equal runs of two sequences give the mask one slice per sequence, while the cells are in one stream
static void test_two_trees(llama_model * model, bool fa) {
    llama_context_ptr ctx = make_context(model, fa, 2, true);
    llama_context_ptr ref = make_context(model, fa);

    std::mt19937 rng(7);

    const std::vector<llama_token> s0 = random_tokens(rng, 20);
    const std::vector<llama_token> s1 = random_tokens(rng, 11);
    decode_chain(ctx.get(), 0, s0, 0, 0);
    decode_chain(ctx.get(), 1, s1, 0, 0);

    const tree a = random_tree(rng, 8, 3);
    const tree b = random_tree(rng, 8, 3);

    std::vector<entry> entries = tree_entries(a, 0, s0.size());
    for (const auto & e : tree_entries(b, 1, s1.size(), a.n())) {
        entries.push_back(e);
    }

    logits_t got;
    const int32_t rc = decode(ctx.get(), entries, &got);
    CHECK(rc == 0, "two trees: decode failed, rc = %d", rc);
    if (rc == 0) {
        check_tree(ref.get(), s0, a, logits_t(got.begin(), got.begin() + a.n()), "first tree");
        check_tree(ref.get(), s1, b, logits_t(got.begin() + a.n(), got.end()), "second tree");
    }
}

// the same two slices with an ordinary chain of the other sequence in front of the tree
static void test_beside_chain(llama_model * model, bool fa) {
    llama_context_ptr ctx = make_context(model, fa, 2, true);
    llama_context_ptr ref = make_context(model, fa);

    std::mt19937 rng(8);

    const std::vector<llama_token> s0 = random_tokens(rng, 20);
    std::vector<llama_token>       s1 = random_tokens(rng, 11);
    decode_chain(ctx.get(), 0, s0, 0, 0);
    decode_chain(ctx.get(), 1, s1, 0, 0);

    const tree t = random_tree(rng, 8, 3);
    const std::vector<llama_token> next = random_tokens(rng, t.n());

    std::vector<entry> entries = chain_entries(1, next, s1.size());
    for (const auto & e : tree_entries(t, 0, s0.size(), next.size())) {
        entries.push_back(e);
    }

    logits_t got;
    const int32_t rc = decode(ctx.get(), entries, &got);
    CHECK(rc == 0, "tree beside a chain: decode failed, rc = %d", rc);
    if (rc != 0) {
        return;
    }

    check_tree(ref.get(), s0, t, logits_t(got.begin() + next.size(), got.end()), "tree beside a chain");

    s1.insert(s1.end(), next.begin(), next.end());

    llama_memory_clear(llama_get_memory(ref.get()), true);
    const logits_t want = decode_chain(ref.get(), 0, s1, 0, next.size());

    for (size_t i = 0; i < next.size() && i < want.size(); ++i) {
        check_logits(got[i], want[i], "chain beside a tree", i);
    }
}

// a copy within one stream ends the destination's record: the record of a removed tree must not bound the cell search
// for the rows that the copy brought
static void test_copy_old_tree(llama_model * model, bool fa) {
    llama_context_ptr ctx = make_context(model, fa, 2, true);
    llama_memory_t    mem = llama_get_memory(ctx.get());

    std::mt19937 rng(9);

    decode_chain(ctx.get(), 0, random_tokens(rng, 20), 0, 0);
    CHECK(decode(ctx.get(), tree_entries(random_tree(rng, 8, 3), 0, 20)) == 0, "tree decode failed");
    llama_memory_seq_rm(mem, 0, -1, -1);

    llama_pos pos = 250;
    decode_chain(ctx.get(), 1, random_tokens(rng, pos), 0, 0);
    llama_memory_seq_cp(mem, 1, 0, -1, -1);

    for (int i = 0; i < 12; ++i) {
        const int32_t rc = decode(ctx.get(), chain_entries(1, random_tokens(rng, N_UBATCH), pos));
        CHECK(rc == 0, "batch %d after the copy: rc = %d", i, rc);
        if (rc != 0) {
            return;
        }
        pos += N_UBATCH;
    }
}

// a copy onto a sequence with a pending tree replaces its record, so that tree has to go, all but its root
static void test_copy_pending(llama_model * model, bool fa) {
    llama_context_ptr ctx = make_context(model, fa, 2, true);
    llama_memory_t    mem = llama_get_memory(ctx.get());

    std::mt19937 rng(10);

    decode_chain(ctx.get(), 0, random_tokens(rng, 20), 0, 0);
    decode_chain(ctx.get(), 1, random_tokens(rng, 20), 0, 0);

    // sequence 0: three entries below the root and a sibling. sequence 1: two siblings below the root
    const tree a = { random_tokens(rng, 5), { -1, 0, 1, 2, 0 }, { 0, 1, 2, 3, 1 } };
    const tree b = { random_tokens(rng, 3), { -1, 0, 0 },       { 0, 1, 1 }       };

    CHECK(decode(ctx.get(), tree_entries(a, 0, 20)) == 0, "first tree decode failed");
    CHECK(decode(ctx.get(), tree_entries(b, 1, 20)) == 0, "second tree decode failed");

    llama_memory_seq_cp(mem, 1, 0, -1, -1);

    // the copy is pending: keep the root of the copied tree
    CHECK(llama_memory_seq_commit_path(ctx.get(), 0, 21, 0), "commit of the copied tree failed");
    CHECK(llama_memory_seq_pos_max(mem, 0) == 20, "rows of the destination's own tree are left, pos_max = %d",
          llama_memory_seq_pos_max(mem, 0));
}

// a position shift of a pending tree, here of one entry off the path to be kept: commit must not succeed and leave the
// moved entry behind
static void test_shifted_tree(llama_model * model, bool fa) {
    llama_context_ptr ctx = make_context(model, fa);
    llama_memory_t    mem = llama_get_memory(ctx.get());

    std::mt19937 rng(11);

    decode_chain(ctx.get(), 0, random_tokens(rng, 20), 0, 0);

    const tree t = { random_tokens(rng, 4), { -1, 0, 0, 2 }, { 0, 1, 1, 2 } };
    CHECK(decode(ctx.get(), tree_entries(t, 0, 20)) == 0, "tree decode failed");

    llama_memory_seq_add(mem, 0, 22, -1, 5);

    CHECK(!llama_memory_seq_commit_path(ctx.get(), 0, 22, 1), "committed a shifted tree");
    CHECK(llama_memory_seq_pos_max(mem, 0) == 27, "the memory changed, pos_max = %d",
          llama_memory_seq_pos_max(mem, 0));

    errors.clear();
    CHECK(decode(ctx.get(), { { 0, 1, 28, -1 } }) < 0, "accepted: a decode after a shifted tree");
    check_refused_by("a decode after a shifted tree", "holds an uncommitted token tree");

    // a copy onto a pending tree that was moved down removes it as well
    llama_context_ptr ctx2 = make_context(model, fa, 2, true);
    llama_memory_t    mem2 = llama_get_memory(ctx2.get());

    decode_chain(ctx2.get(), 0, random_tokens(rng, 20), 0, 0);
    decode_chain(ctx2.get(), 1, random_tokens(rng, 5), 0, 0);
    CHECK(decode(ctx2.get(), tree_entries(t, 0, 20)) == 0, "tree decode failed");

    llama_memory_seq_rm (mem2, 0, 0, 10);
    llama_memory_seq_add(mem2, 0, 10, -1, -10);
    llama_memory_seq_cp (mem2, 1, 0, -1, -1);

    CHECK(llama_memory_seq_pos_max(mem2, 0) == 10, "rows of the moved tree are left, pos_max = %d",
          llama_memory_seq_pos_max(mem2, 0));
}

// the parent links are input data: a chain and trees of the same width run on one graph
static void test_graph_reuse(llama_model * model, bool fa) {
    llama_context_ptr ctx = make_context(model, fa);
    llama_context_ptr ref = make_context(model, fa);

    std::mt19937 rng(6);

    const std::vector<llama_token> prefix = random_tokens(rng, 20);
    decode_chain(ctx.get(), 0, prefix, 0, 0);

    CHECK(decode(ctx.get(), chain_entries(0, random_tokens(rng, 16), 20)) == 0, "chain decode failed");
    llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 20, -1);

    for (int round = 0; round < 4; ++round) {
        const tree t = random_tree(rng, 16, 2 + round);

        const int32_t n_reused = llama_perf_context(ctx.get()).n_reused;

        logits_t got;
        const int32_t rc = decode(ctx.get(), tree_entries(t, 0, 20), &got);
        CHECK(rc == 0, "tree decode failed, rc = %d", rc);
        CHECK(llama_perf_context(ctx.get()).n_reused == n_reused + 1, "round %d: the graph was not reused", round);
        if (rc == 0) {
            check_tree(ref.get(), prefix, t, got, "reused graph");
        }

        llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 20, -1);
    }
}

// parent links that form a chain give the logits of an ordinary batch, bit for bit
static void test_chain(llama_model * model, bool fa) {
    llama_context_ptr ctx = make_context(model, fa);

    std::mt19937 rng(4);

    const std::vector<llama_token> tokens = random_tokens(rng, 20);

    std::vector<entry> entries = chain_entries(0, tokens, 0);

    logits_t plain;
    CHECK(decode(ctx.get(), entries, &plain) == 0, "plain decode failed");

    for (size_t i = 1; i < entries.size(); ++i) {
        entries[i].parent = i - 1;
    }

    llama_memory_clear(llama_get_memory(ctx.get()), true);

    logits_t linked;
    CHECK(decode(ctx.get(), entries, &linked) == 0, "linked decode failed");
    CHECK(plain == linked, "a chain with parent links differs from the same chain without");

    // a chain has no position twice, so nothing needs to be committed
    CHECK(decode(ctx.get(), { { 0, 1, 20, -1 } }) == 0, "decode after a linear chain failed");
}

// A draft is rolled back with llama_memory_seq_rm(). The window before the kept token must still be there, although
// other sequences have filled the sliding-window cache since (llama.cpp-t2kv).

static bool warned_window() {
    return warnings.find("the sliding window before position") != std::string::npos;
}

// the logits of one more token of a sequence
static std::vector<float> one_more(llama_context * ctx, llama_seq_id seq, llama_token token, llama_pos pos) {
    const std::vector<entry> row = {
        { seq, token, pos, -1 }
    };
    logits_t res;

    const int32_t rc = decode(ctx, row, &res);
    CHECK(rc == 0, "decode of one token failed, rc = %d", rc);

    return res.empty() ? std::vector<float>(N_VOCAB, 0.0f) : res[0];
}

// decode in one llama_decode(), whatever its size
static void decode_at_once(llama_context * ctx, const std::vector<entry> & entries) {
    const int32_t rc = decode(ctx, entries);
    CHECK(rc == 0, "decode of %d rows failed, rc = %d", (int) entries.size(), rc);
}

static std::vector<llama_token> first_n(const std::vector<llama_token> & tokens, size_t n) {
    return std::vector<llama_token>(tokens.begin(), tokens.begin() + n);
}

// the script runs on a context of its own twice: with the other sequences and without. both must give the same logits
// for sequence 0, or for the copy of it that the script returns
static void check_rollback(llama_model *                                                    model,
                           const llama_context_params &                                     cp,
                           const char *                                                     what,
                           const std::function<std::vector<float>(llama_context *, bool)> & script,
                           const std::vector<llama_token> *                                 accepted = nullptr) {
    llama_context_ptr ctx = make_context(model, cp);
    llama_context_ptr ref = make_context(model, cp);

    warnings.clear();
    const std::vector<float> got = script(ctx.get(), true);
    CHECK(!warned_window(), "%s: a warning about the window: %s", what, warnings.c_str());

    const std::vector<float> want = script(ref.get(), false);
    check_logits(got, want, what, 0);

    // and without the other sequences it must be what a plain decode of the accepted tokens gives
    if (accepted) {
        llama_context_ptr plain = make_context(model, cp);
        const logits_t    chain = decode_chain(plain.get(), 0, *accepted, 0, 1);
        CHECK(chain.size() == 1, "%s: the plain decode failed", what);
        if (chain.size() == 1) {
            check_logits(want, chain[0], what, 1);
        }
    }
}

static void test_rollback(llama_model * model, bool fa) {
    llama_context_params cp = context_params(fa, 3);
    cp.n_batch              = 512;

    std::mt19937 rng(13);

    const std::vector<llama_token> history = random_tokens(rng, 100);
    const std::vector<llama_token> draft   = random_tokens(rng, 100);  // the accepted token, then drafted ones
    const std::vector<llama_token> filler  = random_tokens(rng, 300);  // more than the sliding-window cache holds
    const llama_token              next    = random_token(rng);

    std::vector<llama_token> accepted = history;
    accepted.push_back(draft[0]);
    accepted.push_back(next);

    // a draft of n_rows, another sequence, rollback to the accepted token
    const auto plain = [&](size_t n_rows, bool in_one_decode) {
        return [&, n_rows, in_one_decode](llama_context * ctx, bool other) {
            decode_chain(ctx, 0, history, 0, 0);

            std::vector<entry> rows = chain_entries(0, first_n(draft, n_rows), 100);
            if (in_one_decode && other) {
                for (const entry & e : chain_entries(1, filler, 0)) {
                    rows.push_back(e);
                }
            }
            decode_at_once(ctx, rows);

            if (!in_one_decode && other) {
                decode_chain(ctx, 1, filler, 0, 0);
            }

            llama_memory_seq_rm(llama_get_memory(ctx), 0, 101, -1);

            return one_more(ctx, 0, next, 101);
        };
    };

    check_rollback(model, cp, "rollback", plain(7, false), &accepted);
    check_rollback(model, cp, "rollback, one llama_decode", plain(7, true), &accepted);
    check_rollback(model, cp, "rollback over several micro-batches", plain(65, false), &accepted);

    // control: no draft
    check_rollback(model, cp, "one token, no draft", plain(1, false), &accepted);

    // a copy of the sequence can be rolled back as well
    check_rollback(model, cp, "rollback of a copy", [&](llama_context * ctx, bool other) {
        llama_memory_t mem = llama_get_memory(ctx);

        decode_chain(ctx, 0, history, 0, 0);
        decode_at_once(ctx, chain_entries(0, first_n(draft, 7), 100));
        llama_memory_seq_cp(mem, 0, 2, -1, -1);
        llama_memory_seq_rm(mem, 0, -1, -1);

        if (other) {
            decode_chain(ctx, 1, filler, 0, 0);
        }

        llama_memory_seq_rm(mem, 2, 101, -1);

        return one_more(ctx, 2, next, 101);
    });

    check_rollback(model, cp, "rollback after seq_keep", [&](llama_context * ctx, bool other) {
        llama_memory_t mem = llama_get_memory(ctx);

        decode_chain(ctx, 0, history, 0, 0);
        decode_at_once(ctx, chain_entries(0, first_n(draft, 7), 100));
        llama_memory_seq_keep(mem, 0);

        if (other) {
            decode_chain(ctx, 1, filler, 0, 0);
        }

        llama_memory_seq_rm(mem, 0, 101, -1);

        return one_more(ctx, 0, next, 101);
    });

    // the record of what can be rolled back moves with the positions
    check_rollback(model, cp, "rollback after seq_add", [&](llama_context * ctx, bool other) {
        llama_memory_t mem = llama_get_memory(ctx);

        decode_chain(ctx, 0, history, 0, 0);
        decode_at_once(ctx, chain_entries(0, first_n(draft, 7), 100));
        llama_memory_seq_rm(mem, 0, 0, 20);
        llama_memory_seq_add(mem, 0, 20, -1, -20);

        if (other) {
            decode_chain(ctx, 1, filler, 0, 0);
        }

        llama_memory_seq_rm(mem, 0, 81, -1);

        return one_more(ctx, 0, next, 81);
    });

    check_rollback(model, cp, "rollback after seq_div", [&](llama_context * ctx, bool other) {
        llama_memory_t mem = llama_get_memory(ctx);

        decode_chain(ctx, 0, history, 0, 0);
        decode_at_once(ctx, chain_entries(0, first_n(draft, 7), 100));
        llama_memory_seq_div(mem, 0, 0, -1, 2);

        if (other) {
            decode_chain(ctx, 1, filler, 0, 0);
        }

        llama_memory_seq_rm(mem, 0, 51, -1);

        return one_more(ctx, 0, next, 51);
    });

    // a decode that finds no room changes nothing. under a unified cache a state can be loaded into a sequence that the
    // cache was not sized for, and 33 of them leave less than a micro-batch of 256 cells
    check_rollback(model, cp, "rollback after a decode that failed", [&](llama_context * ctx, bool other) {
        llama_memory_t mem = llama_get_memory(ctx);

        decode_chain(ctx, 0, history, 0, 0);
        decode_at_once(ctx, chain_entries(0, first_n(draft, 7), 100));

        if (other) {
            llama_context_ptr src = make_context(model, cp);
            decode_chain(src.get(), 0, first_n(filler, N_WINDOW - 1), 0, 0);

            std::vector<uint8_t> state(llama_state_seq_get_size(src.get(), 0));
            CHECK(llama_state_seq_get_data(src.get(), state.data(), state.size(), 0) == state.size(), "cannot save");
            for (llama_seq_id s = 3; s < 36; ++s) {
                CHECK(llama_state_seq_set_data(ctx, state.data(), state.size(), s) == state.size(), "cannot load");
            }

            const int32_t rc = decode(ctx, chain_entries(0, first_n(filler, N_UBATCH), 107));
            // with swa_full the cache is as large as the base cache, and there is room
            CHECK(rc == (swa_full ? 0 : 1), "a decode beside 33 loaded sequences returned %d", rc);
            if (rc == 0) {
                llama_memory_seq_rm(mem, 0, 107, -1);
            }
            for (llama_seq_id s = 3; s < 36; ++s) {
                llama_memory_seq_rm(mem, s, -1, -1);
            }

            decode_chain(ctx, 1, filler, 0, 0);
        }

        llama_memory_seq_rm(mem, 0, 101, -1);

        return one_more(ctx, 0, next, 101);
    });

    // a loaded state comes from no decode. here a long one, which is not held, was in its place
    {
        llama_context_ptr src = make_context(model, cp);
        llama_context_ptr ctx = make_context(model, cp);

        decode_chain(src.get(), 0, random_tokens(rng, 240), 0, 0);

        std::vector<uint8_t> state(llama_state_seq_get_size(src.get(), 0));
        CHECK(llama_state_seq_get_data(src.get(), state.data(), state.size(), 0) == state.size(), "cannot save");

        decode_at_once(ctx.get(), chain_entries(0, draft, 0));
        CHECK(llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 0) == state.size(), "cannot load");

        warnings.clear();
        llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 236, -1);
        CHECK(!warned_window(), "rows of a loaded state, a warning about the decode before it: %s", warnings.c_str());
    }

    // more drafted tokens than are kept: the rollback can lose part of the window, and then it says so. 65 rows are a
    // token and the longest draft that is kept, 66 are one row too many
    for (const size_t n_rows : { 65, 66, 100 }) {
        for (const bool other : { false, true }) {
            llama_context_ptr ctx = make_context(model, cp);

            decode_chain(ctx.get(), 0, history, 0, 0);
            decode_at_once(ctx.get(), chain_entries(0, first_n(draft, n_rows), 100));
            if (other) {
                decode_chain(ctx.get(), 1, filler, 0, 0);
            }

            warnings.clear();
            llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 101, -1);
            CHECK(warned_window() == (n_rows > 65 && other && !swa_full), "a draft of %d rows, other = %d: warned = %d",
                  (int) n_rows, other, warned_window());
        }
    }

    // an ordinary long chunk is not held, and there is nothing to say about it while no window is missing
    {
        llama_context_ptr ctx = make_context(model, cp);
        llama_memory_t    mem = llama_get_memory(ctx.get());

        decode_at_once(ctx.get(), chain_entries(0, filler, 0));

        warnings.clear();
        llama_memory_seq_rm(mem, 0, 300, -1);  // past the end
        llama_memory_seq_rm(mem, 0, 297, -1);  // the window before is all there
        CHECK(!warned_window(), "the end of a long chunk, a warning: %s", warnings.c_str());

        // no row is left to remove
        llama_memory_seq_rm(mem, 0, -1, -1);
        llama_memory_seq_rm(mem, 0, 50, -1);
        llama_memory_seq_rm(mem, -1, 50, -1);
        CHECK(!warned_window(), "rows removed from an empty sequence, a warning: %s", warnings.c_str());
    }
}

// Separate streams: a copy to another stream takes the record of what can be taken back with it
static void test_rollback_streams(llama_model * model, bool fa) {
    llama_context_params cp = context_params(fa, 2, false);
    cp.n_batch              = 512;

    std::mt19937 rng(19);

    const std::vector<llama_token> history = random_tokens(rng, 100);
    const std::vector<llama_token> draft   = random_tokens(rng, 65);
    const std::vector<llama_token> chunk   = random_tokens(rng, 300);  // more than a stream of the cache holds
    const llama_token              next    = random_token(rng);

    std::vector<llama_token> accepted = history;
    accepted.push_back(draft[0]);
    accepted.push_back(next);

    check_rollback(
        model, cp, "rollback of a copy in another stream",
        [&](llama_context * ctx, bool other) {
            llama_memory_t mem = llama_get_memory(ctx);

            decode_chain(ctx, 0, history, 0, 0);
            decode_at_once(ctx, chain_entries(0, draft, 100));
            llama_memory_seq_cp(mem, 0, 1, -1, -1);

            if (other) {
                decode_chain(ctx, 0, chunk, 165, 0);  // the source goes on
            }

            llama_memory_seq_rm(mem, 1, 101, -1);

            return one_more(ctx, 1, next, 101);
        },
        &accepted);

    // a chunk that is not held, copied: the copy says so
    llama_context_ptr ctx = make_context(model, cp);
    llama_memory_t    mem = llama_get_memory(ctx.get());

    decode_at_once(ctx.get(), chain_entries(0, chunk, 0));
    llama_memory_seq_cp(mem, 0, 1, -1, -1);

    warnings.clear();
    llama_memory_seq_rm(mem, 1, llama_memory_seq_pos_min(mem, 1) + 1, -1);
    CHECK(warned_window() == !swa_full, "a copy of a long chunk rolled back past its window: warned = %d",
          warned_window());
}

// A tree of more rows than can be taken back is held while it is pending, and its commit releases it
static void test_rollback_tree_commit(llama_model * model, bool fa) {
    llama_context_params cp = context_params(fa, 3);
    cp.n_batch              = 512;
    cp.n_ubatch             = 128;  // a tree is processed in one micro-batch

    std::mt19937 rng(23);

    const std::vector<llama_token> history = random_tokens(rng, 100);
    const std::vector<llama_token> draft   = random_tokens(rng, 100);
    const std::vector<llama_token> filler  = random_tokens(rng, 600);  // more than the sliding-window cache holds
    const llama_token              next    = random_token(rng);

    std::vector<llama_token> accepted = history;
    accepted.insert(accepted.end(), { draft[0], draft[1], next });

    llama_context_ptr plain = make_context(model, cp);
    const logits_t    want  = decode_chain(plain.get(), 0, accepted, 0, 1);

    for (const int32_t n_rows : { 20, 100 }) {
        llama_context_ptr ctx = make_context(model, cp);
        llama_memory_t    mem = llama_get_memory(ctx.get());

        decode_chain(ctx.get(), 0, history, 0, 0);

        // the root at position 100, a path of three below it, and more children of the root
        std::vector<entry> rows = {
            { 0, draft[0], 100, -1 },
        };
        for (int32_t i = 1; i < n_rows; ++i) {
            rows.push_back({ 0, draft[i], i <= 3 ? 100 + i : 101, i <= 3 ? i - 1 : 0 });
        }
        decode_at_once(ctx.get(), rows);
        CHECK(llama_memory_seq_commit_path(ctx.get(), 0, 104, 3), "cannot commit a tree of %d rows", n_rows);

        decode_chain(ctx.get(), 1, filler, 0, 0);

        warnings.clear();
        llama_memory_seq_rm(mem, 0, 102, -1);

        if (n_rows <= 65) {
            CHECK(!warned_window(), "a committed tree of %d rows, a warning: %s", n_rows, warnings.c_str());
            const std::vector<float> got = one_more(ctx.get(), 0, next, 102);
            if (want.size() == 1) {
                check_logits(got, want[0], "rollback in a committed tree", n_rows);
            }
        } else {
            CHECK(warned_window() == !swa_full, "a committed tree of %d rows: warned = %d", n_rows, warned_window());
        }
    }
}

// Micro-batches shorter than the longest draft that is kept: the cache of one sequence still has room for the draft.
// The model's window is wide enough for the padding to 256 cells not to make that room by itself
static void test_rollback_small_ubatch(llama_model * model, bool fa) {
    llama_context_params cp = context_params(fa);
    cp.n_batch              = 512;
    cp.n_ubatch             = 8;

    std::mt19937 rng(29);

    const std::vector<llama_token> history = random_tokens(rng, 300);
    const std::vector<llama_token> draft   = random_tokens(rng, 65);
    const llama_token              next    = random_token(rng);

    std::vector<llama_token> accepted = history;
    accepted.push_back(draft[0]);
    accepted.push_back(next);

    check_rollback(
        model, cp, "rollback with micro-batches of 8",
        [&](llama_context * ctx, bool /*other*/) {
            decode_chain(ctx, 0, history, 0, 0);
            decode_at_once(ctx, chain_entries(0, draft, 300));
            llama_memory_seq_rm(llama_get_memory(ctx), 0, 301, -1);

            return one_more(ctx, 0, next, 301);
        },
        &accepted);
}

// every sequence holds the longest draft that is kept, then a full micro-batch is decoded
static void test_rollback_room(llama_model * model, bool fa) {
    const llama_seq_id n_seq = 8;

    llama_context_params cp = context_params(fa, n_seq);
    cp.n_batch              = 512;

    std::mt19937 rng(17);

    const std::vector<llama_token> history = random_tokens(rng, 20);
    const std::vector<llama_token> draft   = random_tokens(rng, 65);
    const std::vector<llama_token> more    = random_tokens(rng, N_UBATCH);
    const llama_token              next    = random_token(rng);

    llama_context_ptr ctx = make_context(model, cp);
    llama_memory_t    mem = llama_get_memory(ctx.get());

    for (llama_seq_id s = 0; s < n_seq; ++s) {
        decode_at_once(ctx.get(), chain_entries(s, history, 0));
    }
    for (llama_seq_id s = 0; s < n_seq; ++s) {
        decode_at_once(ctx.get(), chain_entries(s, draft, 20));
    }
    decode_at_once(ctx.get(), chain_entries(0, more, 85));

    std::vector<llama_token> accepted = history;
    accepted.push_back(draft[0]);
    accepted.push_back(next);

    llama_context_ptr plain = make_context(model, cp);
    const logits_t    want  = decode_chain(plain.get(), 0, accepted, 0, 1);

    for (llama_seq_id s = 1; s < n_seq; ++s) {
        llama_memory_seq_rm(mem, s, 21, -1);
        const std::vector<float> got = one_more(ctx.get(), s, next, 21);
        if (want.size() == 1) {
            check_logits(got, want[0], "rollback with every sequence drafting", s);
        }
    }
}

// the cells of the sliding-window cache: the windows, the rows that are held for a rollback, and a micro-batch
static void test_rollback_sizes() {
    const uint32_t base = 1u << 20;

    const auto check = [&](uint32_t n_swa, uint32_t n_seq_max, bool unified, uint32_t n_ubatch, uint32_t want) {
        const uint32_t got = llama_kv_cache_iswa_size_swa(base, n_swa, n_seq_max, unified, n_ubatch);
        CHECK(got == want, "size for n_swa %u, n_seq_max %u, unified %d, n_ubatch %u is %u, not %u", n_swa, n_seq_max,
              unified, n_ubatch, got, want);
    };

    check(2048, 1, true, 512, 2560);   // one sequence: a micro-batch is room enough
    check(2048, 4, true, 512, 8960);   // 4*(2048 + 64) + 512
    check(2048, 4, false, 512, 2560);  // a stream per sequence
    check(1000, 1, true, 1, 1280);     // 1000 + 64 for a draft decoded one row per micro-batch
}

// a greedy or top_k backend chain keeps nothing of the sequence, so it takes from the own row of every entry of a tree:
// the highest logit, or the k highest (all of them for a k above the vocabulary). The row itself is not copied
static void test_sampled_tree(llama_model * model, bool fa, int32_t k) {
    const int32_t kept = std::min<int32_t>(k, N_VOCAB);

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, k == 1 ? llama_sampler_init_greedy() : llama_sampler_init_top_k(k));

    llama_sampler_seq_config config = { 0, smpl };

    llama_context_params cp  = context_params(fa);
    cp.samplers              = &config;
    cp.n_samplers            = 1;
    cp.n_outputs_max_per_seq = N_UBATCH;

    {
        llama_context_ptr ctx = make_context(model, cp);
        llama_context_ptr ref = make_context(model, fa);

        std::mt19937 rng(11);

        for (int round = 0; round < 8; ++round) {
            const std::vector<llama_token> prefix = random_tokens(rng, 3 + round*4);

            llama_memory_clear(llama_get_memory(ctx.get()), true);
            CHECK(decode(ctx.get(), chain_entries(0, prefix, 0)) == 0, "round %d: prefix decode failed", round);

            const tree t = random_tree(rng, 2 + rng() % 15, 1 + rng() % 6);
            const int32_t rc = decode(ctx.get(), tree_entries(t, 0, prefix.size()));
            CHECK(rc == 0, "round %d: tree decode failed, rc = %d", round, rc);
            if (rc != 0) {
                continue;
            }

            for (int32_t i = 0; i < t.n(); ++i) {
                // the accessor gives what the sampler kept: nothing after greedy, and no row of logits
                const float * kept_logits = llama_get_sampled_logits_ith(ctx.get(), i);
                CHECK(llama_get_logits_ith(ctx.get(), i) == kept_logits && (kept_logits != nullptr) == (k > 1),
                        "round %d: entry %d copied its logits", round, i);

                std::vector<llama_token> tokens = prefix;
                for (int32_t j : t.path(i)) {
                    tokens.push_back(t.token[j]);
                }

                llama_memory_clear(llama_get_memory(ref.get()), true);
                const logits_t want = decode_chain(ref.get(), 0, tokens, 0, 1);
                if (want.empty()) {
                    continue;
                }

                // the lowest logit of the entry's row that may be taken
                std::vector<float> sorted = want[0];
                std::sort(sorted.begin(), sorted.end(), std::greater<float>());
                const float least = sorted[kept - 1] - tolerance;

                if (k == 1) {
                    const llama_token got = llama_get_sampled_token_ith(ctx.get(), i);

                    CHECK(got >= 0 && got < (llama_token) N_VOCAB && want[0][got] >= least,
                            "round %d: entry %d picked token %d, which is not the highest of its row", round, i, got);
                    continue;
                }

                const llama_token * got = llama_get_sampled_candidates_ith(ctx.get(), i);
                CHECK(got != nullptr && llama_get_sampled_candidates_count_ith(ctx.get(), i) == (uint32_t) kept,
                        "round %d: entry %d has no %d candidates", round, i, kept);
                if (got == nullptr) {
                    continue;
                }

                for (int32_t c = 0; c < kept; ++c) {
                    CHECK(got[c] >= 0 && got[c] < (llama_token) N_VOCAB && want[0][got[c]] >= least,
                            "round %d: entry %d kept token %d, which is not among the highest of its row",
                            round, i, got[c]);
                }
            }
        }
    }

    llama_sampler_free(smpl);
}

// seq 0 has a chain that takes the highest logit, seq 1 has no sampler: its rows are read back whole, and the count
// that goes with a row says so
static void test_plain_beside_sampled(llama_model * model, bool fa) {
    llama_sampler_ptr smpl(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(smpl.get(), llama_sampler_init_greedy());

    llama_sampler_seq_config config = { 0, smpl.get() };

    llama_context_params cp  = context_params(fa, 2, true);
    cp.samplers              = &config;
    cp.n_samplers            = 1;
    cp.n_outputs_max_per_seq = N_UBATCH;

    llama_context_ptr ctx = make_context(model, cp);
    llama_context_ptr ref = make_context(model, fa);

    std::mt19937 rng(12);

    std::vector<llama_token> s1;

    // seq 1 in a batch of its own, then behind an entry of seq 0
    for (const bool beside : { false, true }) {
        const std::vector<llama_token> next = random_tokens(rng, 6);

        std::vector<entry> entries;
        if (beside) {
            entries = chain_entries(0, random_tokens(rng, 1), 0);
        }
        const size_t off = entries.size();
        for (const auto & e : chain_entries(1, next, s1.size())) {
            entries.push_back(e);
        }
        s1.insert(s1.end(), next.begin(), next.end());

        const int32_t rc = decode(ctx.get(), entries);
        CHECK(rc == 0, "a plain sequence beside a sampled one: decode failed, rc = %d", rc);
        if (rc != 0) {
            return;
        }

        llama_memory_clear(llama_get_memory(ref.get()), true);
        const logits_t want = decode_chain(ref.get(), 0, s1, 0, next.size());

        for (size_t i = 0; i < next.size() && i < want.size(); ++i) {
            const int32_t  idx  = off + i;
            const float *  data = llama_get_logits_ith(ctx.get(), idx);
            const uint32_t n    = llama_get_sampled_logits_count_ith(ctx.get(), idx);

            CHECK(data != nullptr && n == N_VOCAB, "beside=%d row %zu: logits %s, count %u", beside, i,
                  data ? "there" : "missing", n);
            if (data != nullptr) {
                check_logits(std::vector<float>(data, data + N_VOCAB), want[i], "plain beside sampled", idx);
            }
        }
    }

    // a ubatch of the sampled sequence alone reads back the token and no row
    CHECK(decode(ctx.get(), chain_entries(0, random_tokens(rng, 1), 1)) == 0, "sampled sequence: decode failed");
    CHECK(llama_get_logits_ith(ctx.get(), 0) == nullptr && llama_get_sampled_logits_count_ith(ctx.get(), 0) == 0,
          "a row that only the sampler read has logits or a count");
    CHECK(llama_get_sampled_token_ith(ctx.get(), 0) >= 0, "no token of the sampled sequence");

    // common_sampler_sample() takes that token without a row of logits
    common_params_sampling params;
    params.temp = 0.0f;
    common_sampler_ptr host(common_sampler_init(model, params));
    CHECK(common_sampler_sample(host.get(), ctx.get(), 0) == llama_get_sampled_token_ith(ctx.get(), 0),
          "common_sampler_sample() did not take the sampled token");
}

// the token that a chain which runs on the CPU takes from the logits of the ids, in their order
static llama_token sample_row(llama_sampler *                  smpl,
                              const std::vector<float> &       logits,
                              const std::vector<llama_token> & ids) {
    std::vector<llama_token_data> data;
    for (const llama_token id : ids) {
        data.push_back({ id, logits[id], 0.0f });
    }

    llama_token_data_array cur = { data.data(), data.size(), -1, false };
    llama_sampler_apply(smpl, &cur);
    GGML_ASSERT(cur.selected >= 0);

    const llama_token res = data[cur.selected].id;
    llama_sampler_accept(smpl, res);

    return res;
}

// llama.h: a chain with a dist stage chooses for every row of its sequence, and each row takes one draw. The candidates
// of a top_k on the device are in no order (ggml.h), so the CPU draw is made over the same list
static void test_rows_beyond_chains_dist(llama_model * model, bool fa) {
    const uint32_t k = 4;

    llama_sampler_ptr smpl(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(smpl.get(), llama_sampler_init_top_k(k));
    llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(1));

    llama_sampler_ptr cpu(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(cpu.get(), llama_sampler_init_dist(1));

    llama_sampler_seq_config config = { 0, smpl.get() };

    llama_context_params cp  = context_params(fa);
    cp.n_ubatch              = N_BATCH;
    cp.samplers              = &config;
    cp.n_samplers            = 1;
    cp.n_outputs_max_per_seq = 40;

    llama_context_ptr ctx = make_context(model, cp);
    llama_context_ptr ref = make_context(model, fa);

    std::mt19937 rng(15);

    llama_pos pos = 0;

    // the rows of the second ubatch get the draws of the CPU chain only if each row of the first one took one
    for (const size_t n : { (size_t) 36, (size_t) 8 }) {
        const std::vector<llama_token> tokens = random_tokens(rng, n);

        const int32_t rc = decode(ctx.get(), chain_entries(0, tokens, pos));
        CHECK(rc == 0, "rows of a dist chain: decode failed, rc = %d", rc);
        if (rc != 0) {
            return;
        }

        const logits_t want = decode_chain(ref.get(), 0, tokens, pos, n);
        pos += (llama_pos) n;

        for (size_t i = 0; i < n && i < want.size(); ++i) {
            const llama_token chosen = llama_get_sampled_token_ith(ctx.get(), i);
            CHECK(chosen >= 0, "row %zu of %zu: no token from the sampler", i, n);
            if (chosen < 0) {
                return;
            }

            const llama_token * data   = llama_get_sampled_candidates_ith(ctx.get(), i);
            const uint32_t      n_data = llama_get_sampled_candidates_count_ith(ctx.get(), i);
            CHECK(data != nullptr && n_data == k, "row %zu of %zu: %u candidates", i, n, n_data);
            if (data == nullptr || n_data != k) {
                return;
            }

            const std::vector<llama_token> ids(data, data + n_data);
            std::vector<float>             sorted = want[i];
            std::sort(sorted.begin(), sorted.end(), std::greater<float>());
            for (const llama_token id : ids) {
                CHECK(want[i][id] >= sorted[k - 1] - tolerance, "row %zu of %zu: candidate %d is not in the top %u", i,
                      n, id, k);
            }

            const llama_token got = llama_sampler_sample(smpl.get(), ctx.get(), i);
            const llama_token exp = sample_row(cpu.get(), want[i], ids);
            CHECK(got == exp, "row %zu of %zu: token %d, the chain on the CPU takes %d", i, n, got, exp);
        }
    }
}

// llama.h: a chain of greedy and top_k chooses for at most 32 rows of its sequence in a ubatch
static void test_rows_beyond_chains(llama_model * model, bool fa) {
    const size_t n_chosen = 32;
    const size_t n_rows   = 36;

    llama_sampler_ptr smpl(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(smpl.get(), llama_sampler_init_greedy());

    llama_sampler_seq_config config = { 0, smpl.get() };

    llama_context_params cp  = context_params(fa);
    cp.n_ubatch              = N_BATCH;
    cp.samplers              = &config;
    cp.n_samplers            = 1;
    cp.n_outputs_max_per_seq = 40;

    llama_context_ptr ctx = make_context(model, cp);
    llama_context_ptr ref = make_context(model, fa);

    std::mt19937 rng(13);

    const std::vector<llama_token> tokens = random_tokens(rng, n_rows);

    const int32_t rc = decode(ctx.get(), chain_entries(0, tokens, 0));
    CHECK(rc == 0, "rows beyond the chains: decode failed, rc = %d", rc);
    if (rc != 0) {
        return;
    }

    const logits_t want = decode_chain(ref.get(), 0, tokens, 0, n_rows);

    for (size_t i = 0; i < n_rows && i < want.size(); ++i) {
        const llama_token got = llama_get_sampled_token_ith(ctx.get(), i);

        if (i < n_chosen) {
            CHECK(got >= 0 && want[i][got] >= *std::max_element(want[i].begin(), want[i].end()) - tolerance,
                  "row %zu: token %d is not the highest of its row", i, got);
            continue;
        }

        const float * data = llama_get_logits_ith(ctx.get(), i);
        CHECK(got == LLAMA_TOKEN_NULL && data != nullptr, "row %zu: token %d, logits %s", i, got,
              data ? "there" : "missing");
        if (data != nullptr) {
            check_logits(std::vector<float>(data, data + N_VOCAB), want[i], "row beyond the chains", i);

            // the chain of the context takes such a row too, with the stages the graph ran for the others
            const llama_token id = llama_sampler_sample(smpl.get(), ctx.get(), i);
            CHECK(id >= 0 && want[i][id] >= *std::max_element(want[i].begin(), want[i].end()) - tolerance,
                  "row %zu: the chain itself gives %d, not the highest", i, id);
        }
    }
}

// a reserve that fails with a sampler set gives -2 and leaves nothing behind: without the sampler the same batch decodes
static void test_failed_reserve(llama_model * model, bool fa) {
    static bool reserve_fails = false;

    static llama_sampler_i failing_sampler_i = {
        /* .name              = */ [](const llama_sampler *) { return "failing"; },
        /* .accept            = */ nullptr,
        /* .apply             = */ [](llama_sampler *, llama_token_data_array *) {},
        /* .reset             = */ nullptr,
        /* .clone             = */ nullptr,
        /* .free              = */ nullptr,
        /* .backend_init      = */ [](llama_sampler *, ggml_backend_buffer_type_t, uint32_t) { return true; },
        /* .backend_accept    = */ nullptr,
        /* .backend_apply     = */
        [](llama_sampler *, ggml_context *, ggml_cgraph *, llama_sampler_data *) {
            if (reserve_fails) {
                throw std::runtime_error("no room for the sampler");
            }
        },
        /* .backend_set_input = */ nullptr,
        /* .backend_reset     = */ nullptr,
        /* .copy_state        = */ nullptr,
    };

    llama_sampler_ptr smpl(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(smpl.get(), llama_sampler_init(&failing_sampler_i, nullptr));

    // room for the rows of the sampled batch, or the decode refuses it before any reserve
    llama_context_params cp  = context_params(fa);
    cp.n_outputs_max_per_seq = 8;

    llama_context_ptr ctx = make_context(model, cp);
    llama_context_ptr ref = make_context(model, fa);

    std::mt19937                   rng(14);
    const std::vector<llama_token> prefix = random_tokens(rng, 5);
    const std::vector<llama_token> next   = random_tokens(rng, 4);

    CHECK(decode(ctx.get(), chain_entries(0, prefix, 0)) == 0, "prefix decode failed");
    // the chain builds a probe graph here, so the flag is still off
    CHECK(llama_set_sampler(ctx.get(), 0, smpl.get()), "the sampler was refused");

    reserve_fails    = true;
    const int32_t rc = decode(ctx.get(), chain_entries(0, next, prefix.size()));
    reserve_fails    = false;
    CHECK(rc == -2, "a failed reserve gave rc = %d", rc);

    llama_set_sampler(ctx.get(), 0, nullptr);

    logits_t got;
    CHECK(decode(ctx.get(), chain_entries(0, next, prefix.size()), &got) == 0, "the retry failed");

    decode_chain(ref.get(), 0, prefix, 0, prefix.size());
    const logits_t want = decode_chain(ref.get(), 0, next, prefix.size(), next.size());

    CHECK(got.size() == want.size(), "the retry gave %zu rows, the chain %zu", got.size(), want.size());
    for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
        check_logits(got[i], want[i], "after a failed reserve", i);
    }
}

static void test_refusals(llama_model * model) {
    llama_context_ptr ctx = make_context(model, false, 3, true);
    llama_memory_t mem = llama_get_memory(ctx.get());

    decode_chain(ctx.get(), 0, { 1, 2, 3, 4 }, 0, 0);
    decode_chain(ctx.get(), 1, { 5, 6 }, 0, 0);

    {
        llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
        llama_batch_ext_add_token(batch.get(), 0, 1);
        llama_batch_ext_add_token(batch.get(), 0, 2);

        CHECK(!llama_batch_ext_set_parent(batch.get(), 1,  1), "an entry is its own parent");
        CHECK(!llama_batch_ext_set_parent(batch.get(), 0,  1), "a parent after its child");
        CHECK(!llama_batch_ext_set_parent(batch.get(), 2,  0), "an entry that does not exist");
        CHECK(!llama_batch_ext_set_parent(batch.get(), 1, -2), "a parent below -1");
        CHECK( llama_batch_ext_set_parent(batch.get(), 0, -1), "no parent");
        CHECK( llama_batch_ext_set_parent(batch.get(), 1,  0), "an ordinary parent");
    }

    // every refusal leaves the memory as it was, so the same context takes the next case
    const auto refused = [&](const char * what, const std::vector<entry> & entries, const char * reason) {
        errors.clear();
        CHECK(decode(ctx.get(), entries) < 0, "accepted: %s", what);
        check_refused_by(what, reason);
        CHECK(llama_memory_seq_pos_max(mem, 0) == 3, "%s: the memory changed", what);
    };

    refused("a child that is not one position after its parent", { { 0, 1, 4, -1 }, { 0, 2, 6, 0 } },
            "a child is one position after its parent");
    refused("a sibling at its parent's position", { { 0, 1, 4, -1 }, { 0, 2, 4, 0 } },
            "a child is one position after its parent");
    refused("a parent in another sequence", { { 1, 1, 2, -1 }, { 0, 2, 3, 0 } },
            "the same single sequence");
    refused("a second entry without a parent", { { 0, 1, 4, -1 }, { 0, 2, 5, 0 }, { 0, 3, 5, -1 } },
            "must have a parent in it");

    {
        llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
        const llama_pos pos[] = { 4, 5 };
        llama_batch_ext_add_token(batch.get(), 0, 1);
        llama_batch_ext_add_token(batch.get(), 0, 2);
        llama_batch_ext_add_seq(batch.get(), 1, 2);
        llama_batch_ext_set_pos(batch.get(), 0, &pos[0]);
        llama_batch_ext_set_pos(batch.get(), 1, &pos[1]);
        llama_batch_ext_set_parent(batch.get(), 1, 0);
        errors.clear();
        CHECK(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) < 0, "accepted: a shared tree entry");
        check_refused_by("a shared tree entry", "the same single sequence");
    }

    {
        std::vector<entry> entries = { { 0, 1, 4, -1 } };
        while (entries.size() < N_UBATCH + 1) {
            entries.push_back({ 0, 2, 5, 0 });
        }
        refused("a tree larger than one micro-batch", entries, "does not fit in one micro-batch");
    }

    CHECK(llama_supports_token_tree(ctx.get()), "a tree is not supported by an ordinary context");

    llama_set_causal_attn(ctx.get(), false);
    CHECK(!llama_supports_token_tree(ctx.get()), "a tree is supported without causal attention");
    refused("non-causal attention", { { 0, 1, 4, -1 }, { 0, 2, 5, 0 } }, "attention is not causal");
    llama_set_causal_attn(ctx.get(), true);

    // a pending tree
    const std::vector<entry> pending = { { 0, 1, 4, -1 }, { 0, 2, 5, 0 }, { 0, 3, 5, 0 }, { 0, 4, 6, 2 } };

    CHECK(decode(ctx.get(), pending) == 0, "tree decode failed");

    errors.clear();
    CHECK(decode(ctx.get(), { { 0, 1, 7, -1 } }) < 0, "accepted: a decode after an uncommitted tree");
    check_refused_by("a decode after an uncommitted tree", "holds an uncommitted token tree");
    CHECK(llama_state_seq_get_size(ctx.get(), 0) == 0, "accepted: saving an uncommitted tree");
    check_refused_by("saving an uncommitted tree", "holds an uncommitted token tree");
    CHECK(llama_state_get_size(ctx.get()) == 0, "accepted: saving a context with an uncommitted tree");
    check_refused_by("saving a context with an uncommitted tree", "holds an uncommitted token tree");
    CHECK(llama_state_seq_get_size(ctx.get(), 1) > 0, "cannot save another sequence");
    CHECK(decode(ctx.get(), { { 1, 1, 2, -1 } }) == 0, "cannot decode another sequence");

    CHECK(!llama_memory_seq_commit_path(ctx.get(), 1, 6, 1), "committed the wrong sequence");
    CHECK(!llama_memory_seq_commit_path(ctx.get(), 0, 5, 1), "committed with the wrong next position");
    CHECK(!llama_memory_seq_commit_path(ctx.get(), 0, 6, 9), "committed an entry that is not in the tree");
    CHECK(!llama_memory_seq_commit_path(ctx.get(), 9, 6, 1), "committed a sequence that does not exist");

    // a copy of a pending tree is pending too
    llama_memory_seq_cp(mem, 0, 2, -1, -1);
    CHECK(decode(ctx.get(), { { 2, 1, 7, -1 } }) < 0, "accepted: a decode after a copied tree");

    CHECK(llama_memory_seq_commit_path(ctx.get(), 0, 7, 3), "commit failed");
    CHECK(llama_memory_seq_pos_max(mem, 0) == 6, "wrong pos_max after the commit");
    CHECK(!llama_memory_seq_commit_path(ctx.get(), 0, 7, 3), "committed twice");
    CHECK(decode(ctx.get(), { { 0, 1, 7, -1 } }) == 0, "cannot decode after the commit");
    CHECK(llama_state_seq_get_size(ctx.get(), 0) > 0, "cannot save after the commit");

    // removing the rows is another way out
    CHECK(decode(ctx.get(), { { 2, 1, 7, -1 } }) < 0, "accepted: a decode after a copied tree");
    CHECK(llama_memory_seq_rm(mem, 2, 5, -1), "seq_rm failed");
    CHECK(decode(ctx.get(), { { 2, 1, 5, -1 } }) == 0, "cannot decode after the rows were removed");

    // leaf -1 removes a suffix, as after an ordinary decode
    CHECK(llama_memory_seq_commit_path(ctx.get(), 0, 6, -1), "suffix removal failed");
    CHECK(llama_memory_seq_pos_max(mem, 0) == 5, "wrong pos_max after the suffix removal");

    // nothing is pending after a clear
    CHECK(decode(ctx.get(), { { 0, 1, 6, -1 }, { 0, 2, 7, 0 }, { 0, 3, 7, 0 } }) == 0, "tree decode failed");
    llama_memory_clear(mem, true);
    CHECK(!llama_memory_seq_commit_path(ctx.get(), 0, 8, 1), "committed after a clear");
    CHECK(decode(ctx.get(), { { 0, 1, 0, -1 } }) == 0, "cannot decode after a clear");

    // separate streams hold a tree only when the batch has one sequence
    llama_context_ptr split = make_context(model, false, 2, false);
    errors.clear();
    CHECK(decode(split.get(), { { 0, 1, 0, -1 }, { 0, 2, 1, 0 }, { 0, 3, 1, 0 }, { 1, 4, 0, -1 } }) < 0,
            "accepted: a tree beside another sequence without a unified cache");
    check_refused_by("a tree beside another sequence without a unified cache", "needs a unified KV cache");
    CHECK(decode(split.get(), { { 1, 1, 0, -1 }, { 1, 2, 1, 0 }, { 1, 3, 1, 0 } }) == 0, "tree decode failed");
    CHECK(llama_memory_seq_commit_path(split.get(), 1, 2, 2), "commit failed");
    CHECK(decode(split.get(), { { 1, 1, 2, -1 }, { 0, 1, 0, -1 } }) == 0, "cannot decode after the commit");

    const std::vector<entry> small_tree = { { 0, 1, 0, -1 }, { 0, 2, 1, 0 }, { 0, 3, 1, 0 } };

    // pooled embeddings
    {
        llama_context_params cp = context_params(false);
        cp.embeddings   = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;

        llama_context_ptr pooled = make_context(model, cp);
        CHECK(!llama_supports_token_tree(pooled.get()), "a tree is supported with pooled embeddings");
        errors.clear();
        CHECK(decode(pooled.get(), small_tree) < 0, "accepted: a tree with pooled embeddings");
        check_refused_by("a tree with pooled embeddings", "pooled embeddings");
    }

    // a sampler that runs inside the graph and may keep a history of the sequence
    {
        llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(1));

        llama_sampler_seq_config config = { 0, smpl };

        llama_context_params cp = context_params(false);
        cp.samplers   = &config;
        cp.n_samplers = 1;

        {
            llama_context_ptr sampled = make_context(model, cp);

            // one output, more are refused for any batch
            llama_batch_ext_ptr batch(llama_batch_ext_init(sampled.get()));
            for (int32_t i = 0; i < 3; ++i) {
                const llama_pos pos = i == 0 ? 0 : 1;
                llama_batch_ext_add_token(batch.get(), 0, 1);
                llama_batch_ext_set_pos(batch.get(), i, &pos);
                if (i > 0) {
                    llama_batch_ext_set_parent(batch.get(), i, 0);
                }
            }
            llama_batch_ext_set_output_logits(batch.get(), 2, true);

            errors.clear();
            CHECK(llama_process(sampled.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) < 0,
                  "accepted: a tree with a backend sampler");
            check_refused_by("a tree with a backend sampler", "has a backend sampler");
        }

        llama_sampler_free(smpl);
    }
}

static llama_model_ptr make_model(llm_arch arch, uint32_t n_window = N_WINDOW) {
    gguf_context_ptr gguf = get_gguf_ctx(arch, moe_mandatory(arch));
    if (arch == LLM_ARCH_MUSE_GLIMMER) {
        gguf_set_val_u32(gguf.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW).c_str(), n_window);
    }

    llama_model_params mp = llama_model_default_params();
    mp.progress_callback  = silent_model_load_progress;
    mp.devices            = devices;
    mp.n_gpu_layers       = devices[0] ? -1 : 0;
    mp.load_mode          = LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts    = devices[0] != nullptr;

    tensor_data_params tp = { 1234, 0.1f };
    llama_model_ptr res(llama_model_init_from_user(gguf.get(), set_tensor_data, &tp, mp));
    GGML_ASSERT(res);

    return res;
}

// a memory that cannot hold a tree
static void test_recurrent() {
    llama_model_ptr model = make_model(LLM_ARCH_MAMBA);
    llama_context_ptr ctx = make_context(model.get(), false);

    errors.clear();
    CHECK(decode(ctx.get(), { { 0, 1, 0, -1 }, { 0, 2, 1, 0 }, { 0, 3, 1, 0 } }) < 0,
          "accepted: a tree in a recurrent memory");
    check_refused_by("a tree in a recurrent memory", "cannot hold a token tree");
    CHECK(!llama_supports_token_tree(ctx.get()), "a tree is supported by a recurrent memory");
    CHECK(decode(ctx.get(), { { 0, 1, 0, -1 }, { 0, 2, 1, -1 } }) == 0, "ordinary decode failed");
    CHECK(!llama_memory_seq_commit_path(ctx.get(), 0, 1, 0), "committed a tree in a recurrent memory");
}

// M-RoPE positions have four parts, a parent link says nothing about three of them
static void test_mrope() {
    llama_model_ptr model = make_model(LLM_ARCH_QWEN3VL);
    llama_context_ptr ctx = make_context(model.get(), false);

    errors.clear();
    CHECK(decode(ctx.get(), { { 0, 1, 0, -1 }, { 0, 2, 1, 0 }, { 0, 3, 1, 0 } }) < 0, "accepted: a tree with M-RoPE");
    check_refused_by("a tree with M-RoPE", "not supported with M-RoPE");
    CHECK(!llama_supports_token_tree(ctx.get()), "a tree is supported with M-RoPE");
    CHECK(decode(ctx.get(), { { 0, 1, 0, -1 }, { 0, 2, 1, -1 } }) == 0, "ordinary decode failed");
}

int main(int argc, char ** argv) {
    llama_backend_init();

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            devices[0] = ggml_backend_dev_by_name(argv[++i]);
            if (!devices[0]) {
                fprintf(stderr, "no device '%s'\n", argv[i]);
                return 1;
            }
            tolerance = 1e-2f;
        } else {
            fprintf(stderr, "usage: %s [--device NAME]\n", argv[0]);
            return 1;
        }
    }

    llama_log_set(
        [](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_WARN) {
                warnings += text;
            }
            if (level == GGML_LOG_LEVEL_ERROR) {
                errors += text;
                if (getenv("LLAMA_TEST_VERBOSE")) {
                    fputs(text, stderr);
                }
            }
        },
        nullptr);

    {
        llama_model_ptr model = make_model(LLM_ARCH_MUSE_GLIMMER);
        llama_model_ptr wide  = make_model(LLM_ARCH_MUSE_GLIMMER, 240);

        const auto run = [&](const char * name, void (*test)(llama_model *, bool), llama_model * other = nullptr) {
            for (const bool full : { false, true }) {
                for (const bool fa : { false, true }) {
                    const int before = n_fail;
                    swa_full = full;
                    diff_max = 0.0f;
                    test(other ? other : model.get(), fa);
                    printf("%-14s swa_full=%d fa=%d %s, max diff %g\n",
                            name, full, fa, n_fail == before ? "ok" : "FAIL", diff_max);
                    fflush(stdout);
                }
            }
            swa_full = false;
        };

        run("trees",         test_trees);
        run("rounds",        test_rounds);
        run("two_sequences", test_two_sequences);
        run("slot_bound",    test_slot_bound);
        run("chain",         test_chain);
        run("graph_reuse",   test_graph_reuse);
        run("two_trees",     test_two_trees);
        run("beside_chain",  test_beside_chain);
        run("copy_old_tree", test_copy_old_tree);
        run("copy_pending",  test_copy_pending);
        run("shifted_tree",  test_shifted_tree);
        run("greedy_tree",   [](llama_model * m, bool fa) { test_sampled_tree(m, fa, 1); });
        run("top_k_tree",    [](llama_model * m, bool fa) { test_sampled_tree(m, fa, 4); });
        run("top_k_all",     [](llama_model * m, bool fa) { test_sampled_tree(m, fa, N_VOCAB + 1); });
        run("plain_beside", test_plain_beside_sampled);
        run("beyond_chains_dist", test_rows_beyond_chains_dist);
        run("beyond_chains", test_rows_beyond_chains);
        run("failed_reserve", test_failed_reserve);
        run("rollback", test_rollback);
        run("rollback_room", test_rollback_room);
        run("rollback_streams", test_rollback_streams);
        run("rollback_commit", test_rollback_tree_commit);
        run("rollback_ubatch", test_rollback_small_ubatch, wide.get());

        const int before = n_fail;
        test_refusals(model.get());
        printf("%-18s      %s\n", "refusals", n_fail == before ? "ok" : "FAIL");
    }

    {
        const int before = n_fail;
        test_rollback_sizes();
        printf("%-18s      %s\n", "rollback sizes", n_fail == before ? "ok" : "FAIL");
    }

    {
        const int before = n_fail;
        test_recurrent();
        printf("%-18s      %s\n", "recurrent", n_fail == before ? "ok" : "FAIL");
    }

    {
        const int before = n_fail;
        test_mrope();
        printf("%-18s      %s\n", "mrope", n_fail == before ? "ok" : "FAIL");
    }

    llama_backend_free();

    printf("%s\n", n_fail == 0 ? "OK" : "FAILED");

    return n_fail == 0 ? 0 : 1;
}
