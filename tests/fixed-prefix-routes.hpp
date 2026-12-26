#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

// Match graph_get_cb's canonical nonnegative decimal suffix. A wrapping scanf conversion
// could otherwise make a malformed callback satisfy a missing layer.
inline int trace_layer_index(std::string_view name, std::string_view prefix) {
    if (name.substr(0, prefix.size()) != prefix) {
        return -1;
    }
    name.remove_prefix(prefix.size());
    if (name.empty() || name.front() == '-' || (name.size() > 1 && name.front() == '0')) {
        return -1;
    }
    int        index;
    const auto end    = name.data() + name.size();
    const auto result = std::from_chars(name.data(), end, index);
    return result.ec == std::errc{} && result.ptr == end ? index : -1;
}

// One witness per single-token decode. Only the caller can start a new step, never a callback.
struct decode_routes {
    explicit decode_routes(size_t layers) : layers(layers) {}

    bool add(size_t layer, size_t count, const std::vector<int32_t> & ids) {
        if (invalid || layer != next || layer >= layers || count != 1 || !ids.empty()) {
            invalid = true;
            return false;
        }
        ++next;
        return true;
    }

    bool complete() const { return !invalid && layers > 0 && next == layers; }

  private:
    size_t layers;
    size_t next    = 0;
    bool   invalid = false;
};

// Single-sequence, token-major prompt history. Qwen can crop the final layer to output rows.
// An absent last-layer decision must never count as an expert hit or a migration opportunity.
struct prompt_routes {
    size_t               tokens;
    size_t               layers;
    size_t               used;
    int32_t              experts;
    std::vector<int32_t> ids;

    prompt_routes(size_t tokens, size_t layers, size_t used, int32_t experts, size_t logical_batch = 0) :
        tokens(tokens),
        layers(layers),
        used(used),
        experts(experts),
        logical_batch(logical_batch ? logical_batch : tokens) {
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
            const bool cropped = next == layers - 1 && end % logical_batch != 0;
            if ((next != 0 && next != layers && !cropped) || count > tokens - end ||
                count > logical_batch - end % logical_batch) {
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

    bool complete_through(size_t position) const { return end == position && next == layers; }

    bool complete() const { return complete_through(tokens); }

  private:
    size_t logical_batch;
    size_t end   = 0;
    size_t batch = 0;
    size_t next  = 0;
};
