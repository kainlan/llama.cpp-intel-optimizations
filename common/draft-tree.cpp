#include "draft-tree.h"

#include <algorithm>
#include <cmath>
#include <queue>

namespace {

// the anchor or a taken node: its score row after ranking, from which its children are offered one at a time
struct draft_tree_parent {
    std::vector<int32_t> order;  // candidates by falling score, one per token
    std::vector<double>  logp;   // per candidate, of the path that ends on it
};

// the best child of a parent that is not taken yet
struct draft_tree_offer {
    double  logp;
    int32_t depth;
    int32_t parent;  // index of the taken node, -1 is the anchor
    int32_t rank;    // in the parent's order

    // for std::priority_queue: true if this is taken after o
    bool operator<(const draft_tree_offer & o) const {
        if (logp != o.logp) {
            return logp < o.logp;
        }
        if (depth != o.depth) {
            return depth > o.depth;
        }
        if (parent != o.parent) {
            return parent > o.parent;
        }
        return rank > o.rank;
    }
};

// ids and scores are one row of a position: k ids, and the k scores after one predecessor
draft_tree_parent draft_tree_rank(const float * ids, const float * scores, size_t k, double logp, float temp) {
    draft_tree_parent res;

    const float max = *std::max_element(scores, scores + k);

    double sum = 0.0;
    for (size_t c = 0; c < k; ++c) {
        sum += std::exp((double) (scores[c] - max) / temp);
    }

    res.logp.resize(k);
    res.order.resize(k);
    for (size_t c = 0; c < k; ++c) {
        res.logp[c]  = logp + (double) (scores[c] - max) / temp - std::log(sum);
        res.order[c] = (int32_t) c;
    }

    std::stable_sort(res.order.begin(), res.order.end(),
                     [scores](int32_t a, int32_t b) { return scores[a] > scores[b]; });

    // two siblings never carry the same token: the better of the two stays
    size_t n = 0;
    for (size_t i = 0; i < k; ++i) {
        const int32_t c = res.order[i];

        bool seen = false;
        for (size_t j = 0; j < n; ++j) {
            seen = seen || ids[res.order[j]] == ids[c];
        }
        if (!seen) {
            res.order[n++] = c;
        }
    }
    res.order.resize(n);

    return res;
}

}  // namespace

common_draft_tree common_draft_tree_build(const float * rows,
                                          size_t        stride,
                                          size_t        n_pos,
                                          size_t        k,
                                          size_t        n_nodes,
                                          size_t        max_depth,
                                          float         temp) {
    GGML_ASSERT(temp > 0.0f);

    const int32_t depth_max = (int32_t) std::min(n_pos, max_depth);

    if (depth_max == 0 || k == 0) {
        return {};
    }

    // best first: take the most probable offer, then offer its next sibling and its best child
    common_draft_tree                     taken;    // parents come first, but not yet breadth first
    std::vector<draft_tree_parent>        parents;  // [i + 1] belongs to taken[i], [0] to the anchor
    std::priority_queue<draft_tree_offer> offers;

    const auto offer = [&](int32_t parent, int32_t depth, int32_t rank) {
        const draft_tree_parent & p = parents[parent + 1];
        if (rank < (int32_t) p.order.size()) {
            offers.push({ p.logp[p.order[rank]], depth, parent, rank });
        }
    };

    parents.push_back(draft_tree_rank(rows, rows + k, k, 0.0, temp));
    offer(-1, 1, 0);

    while (taken.size() < n_nodes && !offers.empty()) {
        const draft_tree_offer best = offers.top();
        offers.pop();

        const float * row  = rows + (best.depth - 1) * stride;
        const int32_t cand = parents[best.parent + 1].order[best.rank];

        taken.push_back({ (llama_token) row[cand], best.parent, best.depth, cand });
        offer(best.parent, best.depth, best.rank + 1);

        parents.emplace_back();
        if (best.depth < depth_max) {
            parents.back() = draft_tree_rank(row + stride, row + stride + k + cand * k, k, best.logp, temp);
            offer((int32_t) taken.size() - 1, best.depth + 1, 0);
        }
    }

    // breadth first; siblings keep the order in which they were taken, which is by falling probability
    common_draft_tree    res;
    std::vector<int32_t> order = { -1 };  // index in `taken` of the anchor and of each node of the result
    res.reserve(taken.size());
    for (size_t head = 0; head < order.size(); ++head) {
        for (size_t i = 0; i < taken.size(); ++i) {
            if (taken[i].parent == order[head]) {
                res.push_back({ taken[i].token, (int32_t) head - 1, taken[i].depth, taken[i].cand });
                order.push_back((int32_t) i);
            }
        }
    }

    return res;
}

common_draft_tree_accepted common_draft_tree_walk(const common_draft_tree &                  tree,
                                                  const std::function<llama_token(size_t)> & pick,
                                                  const std::function<bool(llama_token)> &   is_eog) {
    common_draft_tree_accepted res;

    int32_t node = -1;
    while (true) {
        const llama_token token = pick((size_t) (node + 1));
        res.tokens.push_back(token);

        int32_t child = -1;
        for (size_t i = node + 1; i < tree.size(); ++i) {
            if (tree[i].parent == node && tree[i].token == token) {
                child = (int32_t) i;
                break;
            }
        }
        if (child < 0) {
            break;
        }

        // a drafted end-of-generation token with tokens below it ends the walk, as it ends a chain
        bool has_child = false;
        for (size_t i = child + 1; i < tree.size(); ++i) {
            has_child = has_child || tree[i].parent == child;
        }
        if (has_child && is_eog(token)) {
            break;
        }

        res.path.push_back(child);
        node = child;
    }

    return res;
}
