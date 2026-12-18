#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Single-sequence, token-major prompt history. Qwen can crop the final layer to output rows.
// An absent last-layer decision must never count as an expert hit or a migration opportunity.
struct prompt_routes {
    size_t               tokens;
    size_t               layers;
    size_t               used;
    int32_t              experts;
    std::vector<int32_t> ids;

    prompt_routes(size_t tokens, size_t layers, size_t used, int32_t experts) :
        tokens(tokens),
        layers(layers),
        used(used),
        experts(experts) {
        if (!tokens || layers < 2 || !used || experts <= 0 || used > size_t(experts) ||
            tokens > ids.max_size() / layers / used) {
            throw std::invalid_argument("invalid prompt route dimensions");
        }
        ids.assign(tokens * layers * used, -1);
    }

    bool add(size_t layer, size_t count, const int32_t * src, size_t stride) {
        if (!src || !count || stride < used || layer >= layers) {
            return false;
        }
        if (layer == 0) {
            if ((next != 0 && next != layers && next != layers - 1) || count > tokens - end) {
                return false;
            }
        } else if (layer != next || (count != batch && !(layer == layers - 1 && count == 1))) {
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            const auto * row = src + i * stride;
            for (size_t k = 0; k < used; ++k) {
                if (row[k] < 0 || row[k] >= experts || std::find(row, row + k, row[k]) != row + k) {
                    return false;
                }
            }
        }
        if (layer == 0) {
            batch = count;
            end += count;
        }
        for (size_t i = 0; i < count; ++i) {
            std::copy_n(src + i * stride, used, ids.data() + ((end - count + i) * layers + layer) * used);
        }
        next = layer + 1;
        return true;
    }

    bool complete() const { return end == tokens && next == layers; }

  private:
    size_t end   = 0;
    size_t batch = 0;
    size_t next  = 0;
};
