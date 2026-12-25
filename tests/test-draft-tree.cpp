// The tree of drafted candidates and the walk over it (common/draft-tree.h). No model, no device.

#include "test-draft-tree-data.h"

#ifdef NDEBUG
#    undef NDEBUG
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

// selector rows as the builder reads them, with `pad` floats after each row that it must skip
struct table {
    size_t             n_pos;
    size_t             k;
    size_t             stride;
    std::vector<float> rows;

    table(size_t n_pos, size_t k, size_t pad = 0) :
        n_pos(n_pos),
        k(k),
        stride(k + k * k + pad),
        rows(n_pos * stride, 0.0f) {
        for (size_t d = 0; d < n_pos; ++d) {
            for (size_t c = 0; c < k; ++c) {
                id(d, c) = (float) (100 * (d + 1) + c);
            }
        }
    }

    float & id(size_t d, size_t c) { return rows[d * stride + c]; }

    float & score(size_t d, size_t p, size_t c) { return rows[d * stride + k + p * k + c]; }

    void randomize(std::mt19937 & rng) {
        std::uniform_real_distribution<float> dist(0.0f, 4.0f);
        for (size_t d = 0; d < n_pos; ++d) {
            for (size_t p = 0; p < k; ++p) {
                for (size_t c = 0; c < k; ++c) {
                    // at the first position every predecessor row is the same
                    score(d, p, c) = d == 0 && p > 0 ? score(d, 0, c) : dist(rng);
                }
            }
        }
    }

    common_draft_tree build(size_t n_nodes, size_t max_depth, float temp) const {
        return common_draft_tree_build(rows.data(), stride, n_pos, k, n_nodes, max_depth, temp);
    }
};

// the candidate indices from the anchor to a node, one character each
static std::vector<std::string> paths(const common_draft_tree & tree) {
    std::vector<std::string> res;
    for (const auto & node : tree) {
        res.push_back((node.parent < 0 ? std::string() : res[node.parent]) + (char) ('a' + node.cand));
    }
    return res;
}

static void check_order(const common_draft_tree & tree, table & t, size_t max_depth) {
    std::set<std::pair<int32_t, llama_token>> siblings;

    for (size_t i = 0; i < tree.size(); ++i) {
        const auto & node = tree[i];

        assert(node.parent >= -1 && node.parent < (int32_t) i);
        assert(node.depth == (node.parent < 0 ? 1 : tree[node.parent].depth + 1));
        assert(i == 0 || node.depth >= tree[i - 1].depth);
        assert(node.depth <= (int32_t) std::min(t.n_pos, max_depth));
        assert(node.cand >= 0 && node.cand < (int32_t) t.k);
        assert(node.token == (llama_token) t.id(node.depth - 1, node.cand));
        assert(siblings.insert({ node.parent, node.token }).second);
    }
}

// every node of the full tree with the product of the probabilities on its path
struct full_node {
    int         parent;
    double      p;
    std::string path;
};

static std::vector<full_node> full_tree(table & t, float temp) {
    std::vector<full_node> res;

    size_t beg = 0;
    for (size_t d = 0; d < t.n_pos; ++d) {
        const size_t end = res.size();
        for (size_t i = beg; i < (d == 0 ? beg + 1 : end); ++i) {
            const int    parent = d == 0 ? -1 : (int) i;
            const size_t pred   = d == 0 ? 0 : (size_t) (res[i].path.back() - 'a');

            double sum = 0.0;
            for (size_t c = 0; c < t.k; ++c) {
                sum += std::exp((double) t.score(d, pred, c) / temp);
            }
            for (size_t c = 0; c < t.k; ++c) {
                const double p = std::exp((double) t.score(d, pred, c) / temp) / sum;
                res.push_back({ parent, (parent < 0 ? 1.0 : res[parent].p) * p,
                                (parent < 0 ? std::string() : res[parent].path) + (char) ('a' + c) });
            }
        }
        beg = end;
    }

    return res;
}

// every set of n_nodes nodes that holds the parent of each of its nodes; parents come before children in `all`
static void brute_force(const std::vector<full_node> & all,
                        size_t                         n_nodes,
                        size_t                         from,
                        std::vector<char> &            chosen,
                        std::vector<size_t> &          set,
                        double                         sum,
                        double &                       best,
                        std::vector<size_t> &          best_set) {
    if (set.size() == n_nodes) {
        if (sum > best) {
            best     = sum;
            best_set = set;
        }
        return;
    }
    for (size_t i = from; i < all.size(); ++i) {
        if (all[i].parent >= 0 && !chosen[all[i].parent]) {
            continue;
        }
        chosen[i] = 1;
        set.push_back(i);
        brute_force(all, n_nodes, i + 1, chosen, set, sum + all[i].p, best, best_set);
        set.pop_back();
        chosen[i] = 0;
    }
}

static void test_brute_force() {
    std::mt19937 rng(1);

    // clang-format off
    const std::pair<size_t, size_t> shapes[] = { { 3, 3 }, { 2, 4 }, { 4, 2 } }; // k, positions
    // clang-format on

    size_t n_case = 0;
    for (const auto & shape : shapes) {
        for (int round = 0; round < 20; ++round) {
            table t(shape.second, shape.first, 3);
            t.randomize(rng);

            const float temp = 0.5f + 0.25f * (round % 7);
            const auto  all  = full_tree(t, temp);

            for (size_t n_nodes = 1; n_nodes <= 7; ++n_nodes) {
                std::vector<char>   chosen(all.size(), 0);
                std::vector<size_t> set;
                std::vector<size_t> best_set;
                double              best = -1.0;
                brute_force(all, n_nodes, 0, chosen, set, 0.0, best, best_set);

                const auto tree = t.build(n_nodes, t.n_pos, temp);
                check_order(tree, t, t.n_pos);

                std::set<std::string> want;
                for (const size_t i : best_set) {
                    want.insert(all[i].path);
                }
                const auto got = paths(tree);
                assert(std::set<std::string>(got.begin(), got.end()) == want);
                n_case++;
            }
        }
    }

    printf("%s: %zu cases\n", __func__, n_case);
}

static void test_chain() {
    std::mt19937 rng(2);

    table t(7, 1);
    t.randomize(rng);

    // clang-format off
    const struct { size_t n_nodes, max_depth, size; } cases[] = {
        { 15, 7, 7 }, { 4, 7, 4 }, { 15, 3, 3 }, { 15, 99, 7 },
    };

    // clang-format on

    for (const auto & c : cases) {
        const auto tree = t.build(c.n_nodes, c.max_depth, 1.0f);
        assert(tree.size() == c.size);
        for (size_t i = 0; i < tree.size(); ++i) {
            assert(tree[i].parent == (int32_t) i - 1);
            assert(tree[i].depth == (int32_t) i + 1);
            assert(tree[i].token == (llama_token) (100 * (i + 1)));
        }
    }

    printf("%s: OK\n", __func__);
}

static void test_ties() {
    table t(3, 3);  // every score is 0

    // equal probabilities: the shallower node first, then the earlier parent, then the earlier candidate
    const auto tree = t.build(5, 3, 1.0f);
    assert((paths(tree) == std::vector<std::string>{ "a", "b", "c", "aa", "ab" }));

    // a certain candidate is as probable as its parent, which still comes first
    table sure(3, 2);
    for (size_t d = 0; d < 3; ++d) {
        for (size_t p = 0; p < 2; ++p) {
            sure.score(d, p, 1) = 1000.0f;
        }
    }
    assert((paths(sure.build(3, 3, 1.0f)) == std::vector<std::string>{ "b", "bb", "bbb" }));

    // the only likely child of `a` is as probable as `b`: the shallower node is taken
    table level(2, 2);
    level.score(1, 0, 0) = 1000.0f;
    assert((paths(level.build(2, 2, 1.0f)) == std::vector<std::string>{ "a", "b" }));

    printf("%s: OK\n", __func__);
}

static void test_few_candidates() {
    std::mt19937 rng(3);

    table t(2, 2);
    t.randomize(rng);

    assert(t.build(15, 7, 1.0f).size() == 6);
    assert(t.build(15, 1, 1.0f).size() == 2);
    assert(t.build(15, 0, 1.0f).empty());
    assert(t.build(0, 7, 1.0f).empty());
    assert(common_draft_tree_build(t.rows.data(), t.stride, 0, 2, 15, 7, 1.0f).empty());

    // the same token twice among the candidates of a position gives one sibling
    table dup(2, 3);
    dup.randomize(rng);
    dup.id(0, 1) = dup.id(0, 0);
    dup.id(1, 2) = dup.id(1, 0);

    const auto tree = dup.build(15, 7, 1.0f);
    assert(tree.size() == 2 + 2 * 2);
    check_order(tree, dup, 7);
    for (const auto & node : tree) {
        const size_t d = node.depth - 1;
        const size_t p = node.parent < 0 ? 0 : tree[node.parent].cand;
        for (size_t c = 0; c < dup.k; ++c) {
            assert(dup.id(d, c) != dup.id(d, node.cand) || dup.score(d, p, c) <= dup.score(d, p, node.cand));
        }
    }

    printf("%s: OK\n", __func__);
}

static void test_order() {
    std::mt19937 rng(4);

    for (int round = 0; round < 200; ++round) {
        table t(7, 16, 5);
        t.randomize(rng);

        const size_t n_nodes = 1 + round % 31;
        const auto   tree    = t.build(n_nodes, 7, 2.0f);
        assert(tree.size() == n_nodes);
        check_order(tree, t, 7);
    }

    printf("%s: OK\n", __func__);
}

static const llama_token EOG = 2;

static bool is_eog(llama_token token) {
    return token == EOG;
}

// walks the tree with a target that says `says[i]` at the i-th time it is asked, and records the rows asked for
static common_draft_tree_accepted walk(const common_draft_tree & tree,
                                       const llama_tokens &      says,
                                       std::vector<size_t> &     rows) {
    rows.clear();
    const auto pick = [&](size_t row) {
        rows.push_back(row);
        assert(rows.size() <= says.size());
        return says[rows.size() - 1];
    };
    return common_draft_tree_walk(tree, pick, is_eog);
}

static void test_walk() {
    // clang-format off
    // the anchor has the children 10 and 11, 10 has 20 and 21, and 21 has 30
    const common_draft_tree tree = {
        { 10, -1, 1, 0 },
        { 11, -1, 1, 1 },
        { 20,  0, 2, 0 },
        { 21,  0, 2, 1 },
        { 30,  3, 3, 0 },
    };

    std::vector<size_t> rows;

    const auto check = [&](const common_draft_tree & t, const llama_tokens & says, const std::vector<int32_t> & path,
                           const std::vector<size_t> & asked) {
        const auto res = walk(t, says, rows);
        assert(res.path == path);
        assert(rows == asked);
        assert(res.tokens == llama_tokens(says.begin(), says.begin() + asked.size()));
    };

    check(tree, { 11, 99 },         { 1 },       { 0, 2 });        // a sibling
    check(tree, { 10, 20, 99 },     { 0, 2 },    { 0, 1, 3 });     // a leaf above the last depth
    check(tree, { 10, 21, 30, 99 }, { 0, 3, 4 }, { 0, 1, 4, 5 });  // the last depth
    check(tree, { 55 },             {},          { 0 });           // nowhere
    check(tree, { 10, 30 },         { 0 },       { 0, 1 });        // a token of another branch
    check({},   { 10 },             {},          { 0 });           // no tree

    // nothing is asked after an end-of-generation token that has drafted tokens below it
    common_draft_tree eog = tree;
    eog[3].token = EOG;
    check(eog, { 10, EOG },        { 0 },       { 0, 1 });
    // on a leaf it is taken as any other token, as at the end of a chain
    eog = tree;
    eog[4].token = EOG;
    check(eog, { 10, 21, EOG, 99 }, { 0, 3, 4 }, { 0, 1, 4, 5 });
    // only its own children hold the walk back, wherever they stand behind it
    eog = tree; eog[0].token = EOG; check(eog, { EOG },     {},    { 0 });
    eog = tree; eog[1].token = EOG; check(eog, { EOG, 99 }, { 1 }, { 0, 2 });
    // clang-format on

    printf("%s: OK\n", __func__);
}

// the loop of common_sampler_sample_and_accept_n, which needs a llama_context, with the sampler replaced by `says`
static llama_tokens chain_accept(const llama_tokens & draft, const llama_tokens & says) {
    llama_tokens result;

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = says[result.size()];
        result.push_back(id);
        if (draft[i] != id || (is_eog(id) && i + 1 < draft.size())) {
            break;
        }
    }
    if (i == draft.size()) {
        result.push_back(says[result.size()]);
    }

    return result;
}

// every chain of up to 4 drafted tokens against every answer of the target, over three tokens
static void test_walk_chain() {
    const size_t n_max = 4;

    size_t n_case = 0;
    for (size_t n = 0; n <= n_max; ++n) {
        const size_t n_digit = n + n + 1;

        size_t n_comb = 1;
        for (size_t i = 0; i < n_digit; ++i) {
            n_comb *= 3;
        }

        for (size_t comb = 0; comb < n_comb; ++comb) {
            llama_tokens draft;
            llama_tokens says;
            size_t       rest = comb;
            for (size_t i = 0; i < n_digit; ++i, rest /= 3) {
                (i < n ? draft : says).push_back((llama_token) (rest % 3 + 1));
            }

            common_draft_tree tree;
            for (size_t i = 0; i < n; ++i) {
                tree.push_back({ draft[i], (int32_t) i - 1, (int32_t) i + 1, 0 });
            }

            std::vector<size_t> rows;
            const auto          res = walk(tree, says, rows);
            assert(res.tokens == chain_accept(draft, says));
            assert(res.path.size() + 1 == res.tokens.size());
            for (size_t i = 0; i < rows.size(); ++i) {
                assert(rows[i] == i);
            }
            n_case++;
        }
    }

    printf("%s: %zu cases\n", __func__, n_case);
}

// rounds of a real candidate dump against the offline replay script
static void test_reference() {
    size_t n_case = 0;
    for (const auto & round : REF_ROUNDS) {
        for (const auto & ref : round.trees) {
            const auto tree = common_draft_tree_build(round.rows[0], REF_K + REF_K * REF_K, REF_N_POS, REF_K,
                                                      REF_N_NODE, REF_N_POS, ref.temp);
            assert(tree.size() == REF_N_NODE);
            for (size_t i = 0; i < tree.size(); ++i) {
                assert(tree[i].token == ref.nodes[i].token);
                assert(tree[i].parent == ref.nodes[i].parent);
                assert(tree[i].depth == ref.nodes[i].depth);
                assert(tree[i].cand == ref.nodes[i].cand);
            }

            const auto pick = [&](size_t row) {
                return round.truth[row == 0 ? 0 : tree[row - 1].depth];
            };
            const auto res = common_draft_tree_walk(tree, pick, is_eog);
            assert(res.path.size() == ref.n_accepted);
            assert(res.tokens == llama_tokens(round.truth, round.truth + ref.n_accepted + 1));
            n_case++;
        }
    }

    printf("%s: %zu trees\n", __func__, n_case);
}

int main() {
    test_brute_force();
    test_chain();
    test_ties();
    test_few_candidates();
    test_order();
    test_walk();
    test_walk_chain();
    test_reference();

    return 0;
}
