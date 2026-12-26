#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

// The copies ggml_backend_sched makes between backends in a graph it allocated. ggml_backend_sched_split_graph
// replaces a computed node's source with a copy when the node runs on another backend than the source. Take the
// sources before the allocation and count after it; a graph that is computed again keeps its copies.
struct llama_sched_copies {
    size_t n_input = 0;  // of a graph input or a view of one
    size_t n_kv    = 0;  // of a memory's cache tensor (its name starts with cache_) or a view of one
    size_t n_other = 0;

    std::string names;  // " <name>:<bytes>" per copy, with the name of the tensor copied or of the tensor it views

    size_t n() const { return n_input + n_kv + n_other; }
};

static inline std::vector<const ggml_tensor *> llama_sched_copies_sources(ggml_cgraph * gf) {
    std::vector<const ggml_tensor *> res;
    const int                        n_nodes = ggml_graph_n_nodes(gf);
    res.reserve((size_t) n_nodes * GGML_MAX_SRC);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        res.insert(res.end(), node->src, node->src + GGML_MAX_SRC);
    }
    return res;
}

static inline llama_sched_copies llama_sched_copies_count(ggml_cgraph *                            gf,
                                                          const std::vector<const ggml_tensor *> & before) {
    llama_sched_copies               res;
    std::vector<const ggml_tensor *> seen;
    const int                        n_nodes = ggml_graph_n_nodes(gf);
    GGML_ASSERT(before.size() == (size_t) n_nodes * GGML_MAX_SRC);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src  = node->src[j];
            const ggml_tensor * orig = before[(size_t) i * GGML_MAX_SRC + j];
            if (src == orig || std::find(seen.begin(), seen.end(), src) != seen.end()) {
                continue;  // not replaced, or a copy that another node reads too
            }
            seen.push_back(src);
            const ggml_tensor * root = orig->view_src ? orig->view_src : orig;
            if (root->flags & GGML_TENSOR_FLAG_INPUT) {
                res.n_input++;
            } else if (std::strncmp(root->name, "cache_", 6) == 0) {
                res.n_kv++;
            } else {
                res.n_other++;
            }
            res.names += ' ';
            res.names += root->name;
            res.names += ':';
            res.names += std::to_string(ggml_nbytes(orig));
        }
    }
    return res;
}
