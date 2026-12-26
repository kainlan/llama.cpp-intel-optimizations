// the shadow of one step of the decode KV room (llama_kv_room::shadow_step), a diagnostic that
// GGML_SYCL_KV_DECODE_ROOM_SHADOW turns on

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>

namespace {

struct shadow_value {
    ggml_type            type  = GGML_TYPE_F32;
    int64_t              ne[4] = { 0, 0, 0, 0 };
    std::vector<uint8_t> data;    // the rows, packed
    std::string          weight;  // of a product: the type of its first operand and the backend of its result
};

struct shadow_capture {
    std::map<std::string, shadow_value>         values;           // by node name
    const std::map<std::string, shadow_value> * force = nullptr;  // gated attention outputs to go on with
};

// the nodes of a layer that the passes keep, each named "<name>-<il>", and the logits
bool shadow_named(const char * name) {
    static const char * const names[] = {
        "Qcur",          "Kcur",          "Vcur",        "indexer_pool_k_new",
        "indexer_score", "indexer_top_k", "indexer_sel", "indexer_sel_rows",
        "attn_pregate",  "attn_gated",    "attn_output",
    };
    if (std::strcmp(name, "result_output") == 0) {
        return true;
    }
    const char * dash = std::strrchr(name, '-');
    if (dash == nullptr || std::isdigit((unsigned char) dash[1]) == 0) {
        return false;
    }
    const std::string base(name, dash);
    return std::any_of(std::begin(names), std::end(names), [&](const char * n) { return base == n; });
}

// copies the rows of t to data, or from data with `write`
void shadow_rows(ggml_tensor * t, uint8_t * data, bool write) {
    GGML_ASSERT(t->nb[0] == ggml_type_size(t->type));
    const size_t row = ggml_row_size(t->type, t->ne[0]);
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1, data += row) {
                const size_t offset = i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                if (write) {
                    ggml_backend_tensor_set(t, data, offset, row);
                } else {
                    ggml_backend_tensor_get(t, data, offset, row);
                }
            }
        }
    }
}

bool shadow_eval(ggml_tensor * t, bool ask, void * user_data) {
    if (ask) {
        return shadow_named(t->name);
    }

    auto * capture = static_cast<shadow_capture *>(user_data);

    shadow_value & v = capture->values[t->name];
    v.type           = t->type;
    std::copy(t->ne, t->ne + 4, v.ne);
    v.data.resize(ggml_nelements(t) * ggml_type_size(t->type));
    shadow_rows(t, v.data.data(), /* write */ false);
    if (t->op == GGML_OP_MUL_MAT && t->buffer != nullptr) {
        v.weight = std::string(ggml_type_name(t->src[0]->type)) + " on " + ggml_backend_buffer_name(t->buffer);
    }

    if (capture->force != nullptr && std::strncmp(t->name, "attn_gated-", 11) == 0) {
        const auto it = capture->force->find(t->name);
        if (it != capture->force->end() && it->second.data.size() == v.data.size()) {
            shadow_rows(t, const_cast<uint8_t *>(it->second.data.data()), /* write */ true);
        }
    }

    return true;
}

std::vector<float> shadow_floats(const shadow_value & v) {
    const size_t       n = v.data.size() / ggml_type_size(v.type);
    std::vector<float> res(n);
    if (v.type == GGML_TYPE_F32) {
        std::memcpy(res.data(), v.data.data(), n * sizeof(float));
    } else {
        GGML_ASSERT(v.type == GGML_TYPE_F16);
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(v.data.data()), res.data(), n);
    }
    return res;
}

using shadow_values = std::map<std::string, shadow_value>;

const shadow_value * shadow_find(const shadow_values & values, const std::string & name) {
    const auto it = values.find(name);
    return it == values.end() ? nullptr : &it->second;
}

// the bytes of one node in both passes
const char * shadow_same(const shadow_values & a, const shadow_values & b, const std::string & name) {
    const shadow_value * x = shadow_find(a, name);
    const shadow_value * y = shadow_find(b, name);
    if (x == nullptr && y == nullptr) {
        return "absent";
    }
    return x != nullptr && y != nullptr && x->data == y->data ? "equal" : "DIFFERS";
}

// how far the float values of one node are apart
std::string shadow_drift(const shadow_values & a, const shadow_values & b, const std::string & name) {
    const shadow_value * x = shadow_find(a, name);
    const shadow_value * y = shadow_find(b, name);
    if (x == nullptr || y == nullptr || x->data.size() != y->data.size()) {
        return "not compared";
    }
    const std::vector<float> fx = shadow_floats(*x);
    const std::vector<float> fy = shadow_floats(*y);

    size_t n_differ = 0;
    float  max      = 0.0f;
    for (size_t i = 0; i < fx.size(); ++i) {
        if (std::memcmp(&fx[i], &fy[i], sizeof(float)) != 0) {
            const float d = std::fabs(fx[i] - fy[i]);
            max           = std::isnan(d) ? INFINITY : std::max(max, d);
            n_differ++;
        }
    }
    return format("%zu of %zu values differ, max %.3g", n_differ, fx.size(), max);
}

// the blocks of one node that still differ once both are rounded to Q8_0, as a CPU product rounds its activations
std::string shadow_rounded(const shadow_values & a, const shadow_values & b, const std::string & name) {
    const shadow_value * x       = shadow_find(a, name);
    const shadow_value * y       = shadow_find(b, name);
    const int64_t        n_block = ggml_blck_size(GGML_TYPE_Q8_0);
    if (x == nullptr || y == nullptr || x->data.size() != y->data.size() || x->ne[0] % n_block != 0) {
        return "not compared";
    }
    const std::vector<float> fx = shadow_floats(*x);
    const std::vector<float> fy = shadow_floats(*y);

    const int64_t n_rows     = fx.size() / x->ne[0];
    const size_t  block_size = ggml_type_size(GGML_TYPE_Q8_0);
    const size_t  n_blocks   = fx.size() / n_block;

    std::vector<uint8_t> qx(n_blocks * block_size);
    std::vector<uint8_t> qy(n_blocks * block_size);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, fx.data(), qx.data(), 0, n_rows, x->ne[0], nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, fy.data(), qy.data(), 0, n_rows, y->ne[0], nullptr);

    size_t n_differ = 0;
    for (size_t i = 0; i < n_blocks; ++i) {
        n_differ += std::memcmp(&qx[i * block_size], &qy[i * block_size], block_size) != 0;
    }
    return format("%zu of %zu blocks differ", n_differ, n_blocks);
}

// The cells each token of layer il attends, from the mask over all cells or from the row lists of its group. Empty if
// the layer has no selection.
std::vector<std::set<int32_t>> shadow_attended(const shadow_values & values, int il) {
    const std::string    suffix = "-" + std::to_string(il);
    const shadow_value * sel    = shadow_find(values, "indexer_sel" + suffix);
    const shadow_value * top    = shadow_find(values, "indexer_top_k" + suffix);
    const shadow_value * rows   = shadow_find(values, "indexer_sel_rows" + suffix);
    if (sel == nullptr || top == nullptr) {
        return {};
    }

    const std::vector<float> mask  = shadow_floats(*sel);
    const int64_t            n_res = sel->ne[0];
    const int64_t            group = rows != nullptr ? sel->ne[1] / rows->ne[1] : 1;
    const int32_t *          lists = rows != nullptr ? reinterpret_cast<const int32_t *>(rows->data.data()) : nullptr;

    std::vector<std::set<int32_t>> res(top->ne[1]);
    for (size_t t = 0; t < res.size(); ++t) {
        for (int64_t e = 0; e < n_res; ++e) {
            const int32_t cell = lists != nullptr ? lists[(t / group) * n_res + e] : (int32_t) e;
            if (cell >= 0 && mask[t * n_res + e] != -INFINITY) {
                res[t].insert(cell);
            }
        }
    }
    return res;
}

// the picked pools of each token, which top_k leaves in no order
std::vector<std::vector<int32_t>> shadow_picks(const shadow_values & values, int il) {
    const shadow_value * top = shadow_find(values, "indexer_top_k-" + std::to_string(il));
    if (top == nullptr) {
        return {};
    }
    const int32_t * p = reinterpret_cast<const int32_t *>(top->data.data());

    std::vector<std::vector<int32_t>> res(top->ne[1]);
    for (auto & row : res) {
        row.assign(p, p + top->ne[0]);
        std::sort(row.begin(), row.end());
        p += top->ne[0];
    }
    return res;
}

void shadow_report_layer(const shadow_values & room, const shadow_values & host, int il) {
    const std::string s = "-" + std::to_string(il);

    const auto attended_room = shadow_attended(room, il);
    const auto attended_host = shadow_attended(host, il);
    size_t     n_attended    = 0;
    for (const auto & cells : attended_room) {
        n_attended += cells.size();
    }
    const char * cells = attended_room.empty() && attended_host.empty() ? "absent" :
                         attended_room == attended_host                 ? "equal" :
                                                                          "DIFFERS";
    const char * picks =
        shadow_find(room, "indexer_top_k" + s) == nullptr && shadow_find(host, "indexer_top_k" + s) == nullptr ?
            "absent" :
        shadow_picks(room, il) == shadow_picks(host, il) ? "equal" :
                                                           "DIFFERS";

    const shadow_value * out = shadow_find(room, "attn_output" + s);

    LLAMA_LOG_WARN(
        "llama_kv_room: shadow layer %d: Q %s, K %s, V %s, pooled rows %s, scores %s, picks %s, attended cells %s "
        "(%zu); "
        "attention %s; gated %s, rounded %s; next product %s\n",
        il, shadow_same(room, host, "Qcur" + s), shadow_same(room, host, "Kcur" + s),
        shadow_same(room, host, "Vcur" + s), shadow_same(room, host, "indexer_pool_k_new" + s),
        shadow_same(room, host, "indexer_score" + s), picks, cells, n_attended,
        shadow_drift(room, host, "attn_pregate" + s).c_str(), shadow_drift(room, host, "attn_gated" + s).c_str(),
        shadow_rounded(room, host, "attn_gated" + s).c_str(),
        out != nullptr && !out->weight.empty() ? out->weight.c_str() : "unknown");
}

std::vector<uint8_t> shadow_get(const ggml_tensor * t, size_t size) {
    std::vector<uint8_t> res(size);
    ggml_backend_tensor_get(t, res.data(), 0, size);
    return res;
}

// the rows that differ between two copies of the same cells
size_t shadow_rows_apart(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, size_t row) {
    size_t res = 0;
    for (size_t at = 0; at < a.size(); at += row) {
        res += std::memcmp(a.data() + at, b.data() + at, row) != 0;
    }
    return res;
}

}  // namespace

bool llama_kv_room::shadow_due() {
    if (form != LLAMA_KV_FORM_ROOM || n_in_room >= shadow_at) {
        return false;
    }
    return ++n_in_room == shadow_at;
}

void llama_kv_room::shadow_step(const std::vector<ggml_tensor *> & state, const shadow_pass_t & pass) {
    // this step's cells are marked already: the marks come back when the passes are done
    const std::set<uint32_t> marks = room_marks;
    if (!copy_back()) {
        LLAMA_LOG_ERROR("llama_kv_room: shadow: not run, the KV could not be copied back\n");
        return;
    }

    std::vector<std::vector<uint8_t>> saved;
    for (ggml_tensor * t : state) {
        saved.push_back(shadow_get(t, ggml_nbytes(t)));
    }
    // the cells of the room, the same on both sides before the passes
    std::vector<std::vector<uint8_t>> before;
    for (const twin & t : twins) {
        before.push_back(shadow_get(t.host, n_cells * t.host->nb[1]));
    }

    shadow_capture room;
    shadow_capture host;
    shadow_capture again;
    host.force = &room.values;

    const auto run = [&](llama_kv_form side, shadow_capture & capture) {
        const bool ok = pass(side, shadow_eval, &capture) && sync();
        for (size_t i = 0; i < state.size(); ++i) {
            ggml_backend_tensor_set(state[i], saved[i].data(), 0, saved[i].size());
        }
        return ok;
    };

    queued        = true;
    const bool ok = run(LLAMA_KV_FORM_ROOM, room) && run(LLAMA_KV_FORM_HOST, host) && run(LLAMA_KV_FORM_ROOM, again);

    room_marks = marks;
    queued     = true;

    if (!ok) {
        LLAMA_LOG_ERROR("llama_kv_room: shadow: not run, a pass failed\n");
        return;
    }

    std::set<int> layers;
    for (const auto & [name, value] : room.values) {
        if (name.rfind("attn_gated-", 0) == 0) {
            layers.insert(std::atoi(name.c_str() + 11));
        }
    }
    for (const int il : layers) {
        shadow_report_layer(room.values, host.values, il);
    }

    // what the room pass wrote into the room against what the host pass wrote into the host tensors
    size_t n_equal = 0;
    size_t n_room  = 0;
    size_t n_host  = 0;
    for (size_t i = 0; i < twins.size(); ++i) {
        const size_t row     = twins[i].host->nb[1];
        const auto   in_room = shadow_get(twins[i].room, before[i].size());
        const auto   in_host = shadow_get(twins[i].host, before[i].size());

        n_room += shadow_rows_apart(before[i], in_room, row);
        n_host += shadow_rows_apart(before[i], in_host, row);
        if (in_room == in_host) {
            n_equal++;
        } else {
            LLAMA_LOG_WARN("llama_kv_room: shadow: %s DIFFERS in %zu rows\n", twins[i].host->name,
                           shadow_rows_apart(in_room, in_host, row));
        }
    }

    LLAMA_LOG_WARN(
        "llama_kv_room: shadow: step %u in room form, %zu layers; K and V: %zu of %zu tensors equal over %u cells, "
        "rows "
        "the step changed: room %zu, host %zu; logits of the room pass repeated %s, of the host pass going on with the "
        "room's attention %s\n",
        shadow_at, layers.size(), n_equal, twins.size(), n_cells, n_room, n_host,
        shadow_same(room.values, again.values, "result_output"),
        shadow_same(room.values, host.values, "result_output"));
}
