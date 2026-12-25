// A tree of drafted candidates, verified by the target in one pass (llama.cpp-d9ds).
//
// The pass has one row for the anchor and one per node: row 0 is the anchor, row i + 1 is node i of the tree.

#pragma once

#include "common.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

struct common_draft_tree_node {
    llama_token token;
    int32_t     parent;  // index in the tree, -1 is the anchor
    int32_t     depth;   // positions after the anchor, 1 for its children
    int32_t     cand;    // index among the candidates of its position
};

// breadth first: a parent comes before its children and depths never decrease
using common_draft_tree = std::vector<common_draft_tree_node>;

// The n_nodes most probable nodes, where a node's probability is the product along its path of the softmax of its
// score row divided by temp. It has fewer nodes only if the candidates to max_depth do not give as many.
//
// rows: one DFlash-2 selector row per drafted position, stride floats apart: k token ids (as floats), then k x k scores,
// score[p*k + c] = candidate c after candidate p of the position before. At the first position every p reads the same.
common_draft_tree common_draft_tree_build(const float * rows,
                                          size_t        stride,
                                          size_t        n_pos,
                                          size_t        k,
                                          size_t        n_nodes,
                                          size_t        max_depth,
                                          float         temp);

struct common_draft_tree_accepted {
    std::vector<int32_t> path;    // the accepted nodes from the anchor down, always tokens.size() - 1 of them
    llama_tokens         tokens;  // the target's picks: the tokens of the path, then the last pick
};

// Follow the target through the tree. pick(row) is the target's token after that row of the pass; with a real sampler it
// samples and accepts, so that it is asked once per returned token, in order, as common_sampler_sample_and_accept_n
// does for a chain. Like there, nothing is asked after an end-of-generation token that has drafted tokens below it.
common_draft_tree_accepted common_draft_tree_walk(const common_draft_tree &                  tree,
                                                  const std::function<llama_token(size_t)> & pick,
                                                  const std::function<bool(llama_token)> &   is_eog);
