// The fused ranges of a resident Qwen4 recurrent layer (ggml-sycl/qwen4-decode-gdn.cpp) on a device, against the
// separate kernels and the CPU backend. Synthetic weights in the shipped shapes, no model load.
//
// One graph shape per (sequences, tokens per sequence) with at most four rows, built with the ops
// llama_model_qwen4exp::graph::build_layer_attn_linear uses. Three arms compute it: the CPU backend, SYCL with unnamed
// nodes (which the fused path declines) and SYCL with the builder's names (which it takes). Each arm keeps its own
// convolution and delta net state of four sequences on the host, so an error in a state carries into the later steps.
//
// The last part runs one-row steps on a fresh pair of contexts, whose graphs are recorded into command graphs and
// replayed, and reads the count of stage outcomes the fused context logs at its end: every stage it met must have run.
// No load plan exists here, so the fused stages claim their scratch at the first stage that asks.
//
// --swap is the control of the comparison: the fused arm reads each state as it was before its last write, the effect
// of the state write and the state read changing places. It must exit 3 (the stale states were detected); 0 cannot
// happen, and 1 says the control measured nothing.
//
// GPU work, lead session only:
//   source /opt/intel/oneapi/setvars.sh --force
//   ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-qwen4-decode-gdn [--swap]

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int HEAD_DIM   = 128;
constexpr int KQ_HEADS   = 16;
constexpr int V_HEADS    = 32;
constexpr int N_CHANNELS = HEAD_DIM * (2 * KQ_HEADS + V_HEADS);
constexpr int N_EMBD     = 2048;
constexpr int CONV_K     = 4;
constexpr int OUT_IN     = HEAD_DIM * V_HEADS;
constexpr int MAX_ROWS   = 4;
constexpr int N_SLOTS    = 4;
constexpr int N_STEPS    = 64;

constexpr int N_ONE_ROW_STEPS = 32;
constexpr int LAYER           = 3;

constexpr size_t CONV_STATE = static_cast<size_t>(CONV_K - 1) * N_CHANNELS;
constexpr size_t HEAD_STATE = static_cast<size_t>(HEAD_DIM) * HEAD_DIM;
constexpr size_t GDN_STATE  = HEAD_STATE * V_HEADS;

constexpr float SENTINEL = 12345.0f;

int g_failures = 0;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __func__, __LINE__, #cond); \
            ++g_failures;                                               \
        }                                                               \
    } while (0)

std::vector<float> random_normal(std::mt19937 & rng, const size_t n, const float mean, const float sd) {
    std::normal_distribution<float> dist(mean, sd);
    std::vector<float>              out(n);
    for (float & x : out) {
        x = dist(rng);
    }
    return out;
}

// The host data of every weight, the same bytes for the SYCL and the CPU copy.
struct weight_data {
    struct item {
        const char *         name;
        ggml_type            type;
        int64_t              ne0;
        int64_t              ne1;
        std::vector<uint8_t> bytes;
    };

    std::vector<item> items;

    void add(const char *               name,
             const ggml_type            type,
             const int64_t              ne0,
             const int64_t              ne1,
             const std::vector<float> & values) {
        item it{ name, type, ne0, ne1, {} };
        it.bytes.resize(ggml_row_size(type, ne0) * static_cast<size_t>(ne1));
        if (type == GGML_TYPE_F32) {
            std::memcpy(it.bytes.data(), values.data(), it.bytes.size());
        } else {
            ggml_quantize_chunk(type, values.data(), it.bytes.data(), 0, ne1, ne0, nullptr);
        }
        items.push_back(std::move(it));
    }
};

enum weight_role { W_QKVZ = 0, W_CONV, W_BA, W_DT, W_A, W_NORM, W_OUT, W_COUNT };

weight_data make_weights(std::mt19937 & rng) {
    weight_data w;
    w.add("blk.3.attn_qkv_gate.weight", GGML_TYPE_Q8_0, N_EMBD, N_CHANNELS + OUT_IN,
          random_normal(rng, static_cast<size_t>(N_EMBD) * (N_CHANNELS + OUT_IN), 0.0f, 0.02f));
    w.add("blk.3.ssm_conv1d.weight", GGML_TYPE_F32, CONV_K, N_CHANNELS,
          random_normal(rng, static_cast<size_t>(CONV_K) * N_CHANNELS, 0.0f, 0.3f));
    w.add("blk.3.ssm_beta_alpha.weight", GGML_TYPE_Q8_0, N_EMBD, 2 * V_HEADS,
          random_normal(rng, static_cast<size_t>(N_EMBD) * 2 * V_HEADS, 0.0f, 0.02f));
    w.add("blk.3.ssm_dt.bias", GGML_TYPE_F32, V_HEADS, 1, random_normal(rng, V_HEADS, 0.0f, 1.0f));
    std::vector<float> a = random_normal(rng, V_HEADS, 0.0f, 0.2f);
    for (float & x : a) {
        x = -std::fabs(x) - 0.01f;  // a decay: the state stays bounded
    }
    w.add("blk.3.ssm_a", GGML_TYPE_F32, V_HEADS, 1, a);
    w.add("blk.3.ssm_norm.weight", GGML_TYPE_F32, HEAD_DIM, 1, random_normal(rng, HEAD_DIM, 1.0f, 0.1f));
    w.add("blk.3.ssm_out.weight", GGML_TYPE_Q8_0, OUT_IN, N_EMBD,
          random_normal(rng, static_cast<size_t>(OUT_IN) * N_EMBD, 0.0f, 0.02f));
    return w;
}

// The weight tensors of one backend.
struct weight_set {
    ggml_context *                     ctx        = nullptr;
    ggml_tensor *                      t[W_COUNT] = {};
    std::vector<ggml_backend_buffer_t> buffers;

    void free() {
        for (ggml_backend_buffer_t b : buffers) {
            ggml_backend_buffer_free(b);
        }
        buffers.clear();
        ggml_free(ctx);
        ctx = nullptr;
    }
};

bool make_weight_set(weight_set & set, const weight_data & data, ggml_backend_buffer_type_t buft) {
    ggml_init_params params = { 1024 * 1024, nullptr, true };
    set.ctx                 = ggml_init(params);
    for (int r = 0; r < W_COUNT; r++) {
        const weight_data::item & it = data.items[r];
        ggml_tensor *             t  = it.ne1 == 1 ? ggml_new_tensor_1d(set.ctx, it.type, it.ne0) :
                                                     ggml_new_tensor_2d(set.ctx, it.type, it.ne0, it.ne1);
        ggml_set_name(t, it.name);
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, t));
        if (!buf) {
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf));
        set.buffers.push_back(buf);
        set.t[r] = t;
    }
    return true;
}

// `writes` > 1 splits each upload. The SYCL set_tensor reorders a quantized weight in a device buffer when one write
// covers it, and the fused path binds only the canonical layout.
void set_weight_data(const weight_set & set, const weight_data & data, const int writes = 1) {
    for (int r = 0; r < W_COUNT; r++) {
        const std::vector<uint8_t> & bytes = data.items[r].bytes;
        const size_t                 half  = writes > 1 ? bytes.size() / 2 : bytes.size();
        ggml_backend_tensor_set(set.t[r], bytes.data(), 0, half);
        if (half < bytes.size()) {
            ggml_backend_tensor_set(set.t[r], bytes.data() + half, half, bytes.size() - half);
        }
    }
}

struct step_graph {
    ggml_context *        ctx = nullptr;
    ggml_cgraph *         gf  = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    ggml_tensor * input    = nullptr;  // [N_EMBD, rows]
    ggml_tensor * conv_in  = nullptr;  // [CONV_K - 1, N_CHANNELS, S]
    ggml_tensor * conv_out = nullptr;  // [(CONV_K - 1) * N_CHANNELS, S]
    ggml_tensor * gdn_in   = nullptr;  // [HEAD_DIM, HEAD_DIM, V_HEADS, S]
    ggml_tensor * gdn_out  = nullptr;
    ggml_tensor * out      = nullptr;  // [N_EMBD, rows]

    // A tensor of each fused range that the kernels consume without writing it.
    ggml_tensor * ba    = nullptr;
    ggml_tensor * gated = nullptr;

    int computes = 0;
};

void build(step_graph &       g,
           const weight_set & w,
           ggml_backend_t     backend,
           const int64_t      S,
           const int64_t      T,
           const bool         named) {
    ggml_init_params params = { 1024 * 1024, nullptr, true };
    g.ctx                   = ggml_init(params);
    ggml_context * c        = g.ctx;
    g.gf                    = ggml_new_graph_custom(c, 256, false);
    const int64_t rows      = S * T;

    const auto name = [&](ggml_tensor * t, const char * base, const int layer) {
        if (named) {
            ggml_format_name(t, "%s-%d", base, layer);
        }
    };

    g.input    = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, rows);
    g.conv_in  = ggml_new_tensor_3d(c, GGML_TYPE_F32, CONV_K - 1, N_CHANNELS, S);
    g.conv_out = ggml_new_tensor_2d(c, GGML_TYPE_F32, CONV_STATE, S);
    g.gdn_in   = ggml_new_tensor_4d(c, GGML_TYPE_F32, HEAD_DIM, HEAD_DIM, V_HEADS, S);
    g.gdn_out  = ggml_new_tensor_4d(c, GGML_TYPE_F32, HEAD_DIM, HEAD_DIM, V_HEADS, S);

    ggml_tensor * cur = ggml_neg(c, g.input);
    name(cur, "l_last", LAYER - 1);

    ggml_tensor * qkvz       = ggml_mul_mat(c, w.t[W_QKVZ], cur);
    ggml_tensor * qkv_mixed  = ggml_view_3d(c, qkvz, N_CHANNELS, T, S, qkvz->nb[1], qkvz->nb[1] * T, 0);
    ggml_tensor * conv_input = ggml_concat(c, g.conv_in, ggml_transpose(c, qkv_mixed), 0);
    ggml_build_forward_expand(g.gf, ggml_cpy(c,
                                             ggml_view_3d(c, conv_input, CONV_K - 1, N_CHANNELS, S, conv_input->nb[1],
                                                          conv_input->nb[2], T * conv_input->nb[0]),
                                             ggml_view_2d(c, g.conv_out, CONV_STATE, S, g.conv_out->nb[1], 0)));

    g.ba = ggml_mul_mat(c, w.t[W_BA], cur);
    ggml_tensor * beta =
        ggml_view_4d(c, g.ba, 1, V_HEADS, T, S, ggml_element_size(g.ba), g.ba->nb[1], g.ba->nb[1] * T, 0);
    ggml_tensor * alpha =
        ggml_view_3d(c, g.ba, V_HEADS, T, S, g.ba->nb[1], g.ba->nb[1] * T, ggml_row_size(g.ba->type, V_HEADS));
    beta = ggml_sigmoid(c, beta);
    ggml_tensor * gate =
        ggml_reshape_4d(c, ggml_mul(c, ggml_softplus(c, ggml_add(c, alpha, w.t[W_DT])), w.t[W_A]), 1, V_HEADS, T, S);

    ggml_tensor * conv = ggml_ssm_conv(c, conv_input, w.t[W_CONV]);
    name(conv, "conv_output_raw", LAYER);
    ggml_tensor * silu = ggml_silu(c, conv);

    const size_t nb1  = ggml_row_size(silu->type, N_CHANNELS);
    const auto   part = [&](const int heads, const size_t offset) {
        return ggml_view_4d(c, silu, HEAD_DIM, heads, T, S, ggml_row_size(silu->type, HEAD_DIM), nb1, nb1 * T,
                              offset * sizeof(float));
    };
    const auto l2_norm = [&](ggml_tensor * x) {
        return ggml_scale(c, ggml_rms_norm(c, x, 1e-6f / HEAD_DIM), 1.0f / std::sqrt(float(HEAD_DIM)));
    };
    ggml_tensor * q = l2_norm(part(KQ_HEADS, 0));
    ggml_tensor * k = l2_norm(part(KQ_HEADS, static_cast<size_t>(HEAD_DIM) * KQ_HEADS));
    ggml_tensor * v = part(V_HEADS, static_cast<size_t>(2 * HEAD_DIM) * KQ_HEADS);

    ggml_tensor * state = ggml_reshape_4d(c, g.gdn_in, HEAD_DIM, HEAD_DIM, V_HEADS, S);
    ggml_tensor * result =
        ggml_gated_delta_net_ext(c, q, k, v, gate, beta, state, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor * output    = ggml_view_4d(c, result, HEAD_DIM, V_HEADS, T, S, ggml_row_size(result->type, HEAD_DIM),
                                           ggml_row_size(result->type, HEAD_DIM * V_HEADS),
                                           ggml_row_size(result->type, HEAD_DIM * V_HEADS * T), 0);
    ggml_tensor * new_state = ggml_view_4d(
        c, result, HEAD_DIM, HEAD_DIM, V_HEADS, S, ggml_row_size(result->type, HEAD_DIM),
        ggml_row_size(result->type, HEAD_DIM * HEAD_DIM), ggml_row_size(result->type, HEAD_DIM * HEAD_DIM * V_HEADS),
        ggml_row_size(result->type, HEAD_DIM * V_HEADS * rows));
    ggml_build_forward_expand(g.gf, result);
    ggml_build_forward_expand(g.gf, ggml_cpy(c, new_state, g.gdn_out));

    ggml_tensor * z_2d = ggml_view_2d(c, qkvz, OUT_IN, rows, qkvz->nb[1], N_CHANNELS * sizeof(float));
    ggml_tensor * z   = ggml_view_4d(c, z_2d, HEAD_DIM, V_HEADS, T, S, ggml_row_size(z_2d->type, HEAD_DIM), z_2d->nb[1],
                                     z_2d->nb[1] * T, 0);
    ggml_tensor * rms = ggml_rms_norm(c, output, 1e-6f);
    name(rms, "norm", LAYER);
    g.gated = ggml_mul(c, ggml_mul(c, rms, w.t[W_NORM]), ggml_sigmoid(c, z));
    g.out   = ggml_mul_mat(c, w.t[W_OUT], ggml_reshape_2d(c, g.gated, OUT_IN, rows));
    ggml_build_forward_expand(g.gf, g.out);

    g.buf = ggml_backend_alloc_ctx_tensors(c, backend);
    if (g.buf) {
        ggml_backend_buffer_set_usage(g.buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    }
}

struct step_result {
    std::vector<float> out;                 // rows of N_EMBD
    std::vector<float> conv;                // S rows of CONV_STATE
    std::vector<float> gdn;                 // S rows of GDN_STATE
    bool               ba_kept    = false;  // the sentinel was left everywhere
    bool               gated_kept = false;
    bool               ba_gone    = false;  // the sentinel was left nowhere
    bool               gated_gone = false;
    double             ms         = 0.0;
};

struct arm {
    ggml_backend_t                            backend = nullptr;
    const weight_set *                        weights = nullptr;
    bool                                      named   = false;
    bool                                      stale   = false;  // read each state as it was before its last write
    std::map<std::pair<int, int>, step_graph> graphs;
    std::vector<std::vector<float>>           conv_slot   = std::vector<std::vector<float>>(N_SLOTS);
    std::vector<std::vector<float>>           gdn_slot    = std::vector<std::vector<float>>(N_SLOTS);
    std::vector<std::vector<float>>           conv_before = std::vector<std::vector<float>>(N_SLOTS);
    std::vector<std::vector<float>>           gdn_before  = std::vector<std::vector<float>>(N_SLOTS);

    void reset_state() {
        for (int s = 0; s < N_SLOTS; s++) {
            conv_slot[s].assign(CONV_STATE, 0.0f);
            gdn_slot[s].assign(GDN_STATE, 0.0f);
            conv_before[s] = conv_slot[s];
            gdn_before[s]  = gdn_slot[s];
        }
    }

    void free() {
        for (auto & it : graphs) {
            ggml_backend_buffer_free(it.second.buf);
            ggml_free(it.second.ctx);
        }
        graphs.clear();
    }
};

void fill(ggml_tensor * t, const float value) {
    const std::vector<float> data(static_cast<size_t>(ggml_nelements(t)), value);
    ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
}

size_t count_of(const ggml_tensor * t, const float value) {
    std::vector<float> data(static_cast<size_t>(ggml_nelements(t)));
    ggml_backend_tensor_get(t, data.data(), 0, data.size() * sizeof(float));
    return static_cast<size_t>(std::count(data.begin(), data.end(), value));
}

std::vector<float> read_f32(const ggml_tensor * t) {
    std::vector<float> data(static_cast<size_t>(ggml_nelements(t)));
    ggml_backend_tensor_get(t, data.data(), 0, data.size() * sizeof(float));
    return data;
}

// One step of the sequences in `slots`, T tokens each.
bool run_step(arm & a, const std::vector<int> & slots, const int T, const std::vector<float> & input, step_result & r) {
    const int    S = static_cast<int>(slots.size());
    step_graph & g = a.graphs[{ S, T }];
    if (!g.ctx) {
        build(g, *a.weights, a.backend, S, T, a.named);
        if (!g.buf) {
            return false;
        }
    }

    std::vector<float> conv(CONV_STATE * S);
    std::vector<float> gdn(GDN_STATE * S);
    for (int s = 0; s < S; s++) {
        const std::vector<float> & cs = a.stale ? a.conv_before[slots[s]] : a.conv_slot[slots[s]];
        const std::vector<float> & gs = a.stale ? a.gdn_before[slots[s]] : a.gdn_slot[slots[s]];
        std::copy(cs.begin(), cs.end(), conv.begin() + CONV_STATE * s);
        std::copy(gs.begin(), gs.end(), gdn.begin() + GDN_STATE * s);
    }
    ggml_backend_tensor_set(g.input, input.data(), 0, input.size() * sizeof(float));
    ggml_backend_tensor_set(g.conv_in, conv.data(), 0, conv.size() * sizeof(float));
    ggml_backend_tensor_set(g.gdn_in, gdn.data(), 0, gdn.size() * sizeof(float));
    fill(g.ba, SENTINEL);
    fill(g.gated, SENTINEL);
    ggml_backend_synchronize(a.backend);

    const auto start = std::chrono::steady_clock::now();
    if (ggml_backend_graph_compute(a.backend, g.gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_synchronize(a.backend);
    const auto stop = std::chrono::steady_clock::now();
    // The first compute of a shape carries one-off work.
    r.ms            = g.computes++ > 0 ? std::chrono::duration<double, std::milli>(stop - start).count() : -1.0;

    r.out  = read_f32(g.out);
    r.conv = read_f32(g.conv_out);
    r.gdn  = read_f32(g.gdn_out);

    const size_t ba_left    = count_of(g.ba, SENTINEL);
    const size_t gated_left = count_of(g.gated, SENTINEL);
    r.ba_kept               = ba_left == static_cast<size_t>(ggml_nelements(g.ba));
    r.gated_kept            = gated_left == static_cast<size_t>(ggml_nelements(g.gated));
    r.ba_gone               = ba_left == 0;
    r.gated_gone            = gated_left == 0;

    for (int s = 0; s < S; s++) {
        a.conv_before[slots[s]] = a.conv_slot[slots[s]];
        a.gdn_before[slots[s]]  = a.gdn_slot[slots[s]];
        a.conv_slot[slots[s]].assign(r.conv.begin() + CONV_STATE * s, r.conv.begin() + CONV_STATE * (s + 1));
        a.gdn_slot[slots[s]].assign(r.gdn.begin() + GDN_STATE * s, r.gdn.begin() + GDN_STATE * (s + 1));
    }
    return true;
}

// The largest relative L2 distance of a chunk of `chunk` floats from the reference; infinite for a value that is not
// finite.
double error_of(const std::vector<float> & got, const std::vector<float> & ref, const size_t chunk) {
    if (got.size() != ref.size()) {
        return INFINITY;
    }
    double worst = 0.0;
    for (size_t at = 0; at < got.size(); at += chunk) {
        double diff = 0.0;
        double norm = 0.0;
        for (size_t i = at; i < at + chunk; i++) {
            if (!std::isfinite(got[i])) {
                return INFINITY;
            }
            const double d = static_cast<double>(got[i]) - ref[i];
            diff += d * d;
            norm += static_cast<double>(ref[i]) * ref[i];
        }
        worst = std::max(worst, std::sqrt(diff) / std::max(std::sqrt(norm), 1e-6 * std::sqrt(double(chunk))));
    }
    return worst;
}

struct spread {
    const char * what;
    size_t       chunk;
    double       today = 0.0;  // the largest over all steps
    double       fused = 0.0;

    bool check(const std::vector<float> & t, const std::vector<float> & f, const std::vector<float> & cpu) {
        const double e_today = error_of(t, cpu, chunk);
        const double e_fused = error_of(f, cpu, chunk);
        today                = std::max(today, e_today);
        fused                = std::max(fused, e_fused);
        // Within the spread of the ordinary path: twice its distance, with a floor for steps where it is near zero.
        return e_fused <= std::max(2.0 * e_today, 1e-3);
    }
};

struct timing {
    double sum = 0.0;
    int    n   = 0;

    void add(const double ms) {
        if (ms >= 0.0) {
            sum += ms;
            n++;
        }
    }

    double mean() const { return n > 0 ? sum / n : 0.0; }
};

// Keeps the stage count a context logs when it ends, and passes every line on.
struct count_capture {
    ggml_log_callback next      = nullptr;
    void *            next_data = nullptr;
    std::string       line;
};

void keep_count_line(const ggml_log_level level, const char * text, void * user_data) {
    count_capture & capture = *static_cast<count_capture *>(user_data);
    if (std::strstr(text, "[QWEN4-GDN] stages by outcome") != nullptr) {
        capture.line += text;
    }
    capture.next(level, text, capture.next_data);
}

// Frees the backend and returns the count line its context logged; empty when it counted no stage.
std::string free_and_read_counts(ggml_backend_t backend) {
    count_capture capture;
    ggml_log_get(&capture.next, &capture.next_data);
    ggml_log_set(keep_count_line, &capture);
    ggml_backend_free(backend);
    ggml_log_set(capture.next, capture.next_data);
    return capture.line;
}

// The line has a "recorded conv" and a "recorded out" group, and no group holds an outcome other than "ran".
bool every_stage_ran_and_some_recorded(const std::string & line) {
    const size_t at = line.find("): ");
    if (at == std::string::npos) {
        return false;
    }
    bool               conv = false;
    bool               out  = false;
    std::istringstream groups(line.substr(at + 3));
    for (std::string group; std::getline(groups, group, ';');) {
        std::istringstream words(group);
        std::string        mode;
        std::string        stage;
        words >> mode >> stage;
        for (std::string outcome; words >> outcome;) {
            if (outcome.rfind("ran=", 0) != 0) {
                return false;
            }
        }
        conv = conv || (mode == "recorded" && stage == "conv");
        out  = out || (mode == "recorded" && stage == "out");
    }
    return conv && out;
}

// The line counts one recorded conv stage: a replay is not counted again, so a step that records anew adds one.
bool one_recorded_conv_stage(const std::string & line) {
    const std::string group = "recorded conv ran=1";
    const size_t      at    = line.find(group);
    return at != std::string::npos && at + group.size() < line.size() &&
           (line[at + group.size()] == ';' || line[at + group.size()] == ' ');
}

// One row per step on contexts that have computed nothing else, so each records its one graph and replays it.
void run_recorded(ggml_backend_t cpu_backend, const weight_set & sycl_w, const weight_set & cpu_w, std::mt19937 & rng) {
    ggml_backend_t today_backend = ggml_backend_sycl_init(0);
    ggml_backend_t fused_backend = ggml_backend_sycl_init(0);
    if (!today_backend || !fused_backend) {
        std::printf("FAIL: no backend for the recorded steps\n");
        ++g_failures;
        ggml_backend_free(today_backend);
        ggml_backend_free(fused_backend);
        return;
    }
    arm cpu;
    cpu.backend = cpu_backend;
    cpu.weights = &cpu_w;
    arm today;
    today.backend = today_backend;
    today.weights = &sycl_w;
    arm fused;
    fused.backend = fused_backend;
    fused.weights = &sycl_w;
    fused.named   = true;
    cpu.reset_state();
    today.reset_state();
    fused.reset_state();

    spread   out{ "output", N_EMBD };
    spread   conv{ "conv state", CONV_STATE };
    spread   gdn{ "delta net state", HEAD_STATE };
    uint64_t submits = 0;
    int      bad     = 0;
    for (int step = 0; step < N_ONE_ROW_STEPS; step++) {
        const std::vector<float> input = random_normal(rng, N_EMBD, 0.0f, 1.0f);
        step_result              r_cpu;
        step_result              r_today;
        step_result              r_fused;
        bool           computed = run_step(cpu, { 0 }, 1, input, r_cpu) && run_step(today, { 0 }, 1, input, r_today);
        const uint64_t submits_before = ggml_backend_sycl_graph_exec_submits();
        computed                      = computed && run_step(fused, { 0 }, 1, input, r_fused);
        submits += ggml_backend_sycl_graph_exec_submits() - submits_before;
        if (!computed) {
            std::printf("FAIL: recorded step %d did not compute\n", step);
            ++g_failures;
            break;
        }
        CHECK(r_fused.ba_kept && r_fused.gated_kept);
        const bool out_ok  = out.check(r_today.out, r_fused.out, r_cpu.out);
        const bool conv_ok = conv.check(r_today.conv, r_fused.conv, r_cpu.conv);
        const bool gdn_ok  = gdn.check(r_today.gdn, r_fused.gdn, r_cpu.gdn);
        bad += out_ok && conv_ok && gdn_ok ? 0 : 1;
    }
    CHECK(bad == 0);
    CHECK(submits >= N_ONE_ROW_STEPS - 1);  // every step but the first, which runs eagerly

    cpu.free();
    today.free();
    fused.free();
    ggml_backend_free(today_backend);
    const std::string counts = free_and_read_counts(fused_backend);
    CHECK(every_stage_ran_and_some_recorded(counts));
    CHECK(one_recorded_conv_stage(counts));
    std::printf("recorded one-row steps %d: far %d, command graphs submitted %llu, stage counts: %s", N_ONE_ROW_STEPS,
                bad, static_cast<unsigned long long>(submits), counts.empty() ? "none\n" : counts.c_str());
    for (const spread * s : { &out, &conv, &gdn }) {
        std::printf("largest relative L2 against the CPU, recorded %s: ordinary %.3e, fused %.3e\n", s->what, s->today,
                    s->fused);
    }
}

int run(ggml_backend_t     sycl_backend,
        ggml_backend_t     cpu_backend,
        const weight_set & sycl_w,
        const weight_set & cpu_w,
        const bool         swap) {
    arm cpu;
    cpu.backend = cpu_backend;
    cpu.weights = &cpu_w;
    arm today;
    today.backend = sycl_backend;
    today.weights = &sycl_w;
    arm fused;
    fused.backend = sycl_backend;
    fused.weights = &sycl_w;
    fused.named   = true;
    fused.stale   = swap;
    cpu.reset_state();
    today.reset_state();
    fused.reset_state();

    spread out{ "output", N_EMBD };
    spread conv{ "conv state", CONV_STATE };
    spread gdn{ "delta net state", HEAD_STATE };
    timing t_today;
    timing t_fused;

    std::mt19937 rng(20261225);
    int          bad_steps   = 0;
    int          not_fused   = 0;
    int          fused_today = 0;
    for (int step = 0; step < N_STEPS; step++) {
        const int S = 1 + static_cast<int>(rng() % MAX_ROWS);
        const int T = 1 + static_cast<int>(rng() % (MAX_ROWS / S));

        std::vector<int> slots = { 0, 1, 2, 3 };
        std::shuffle(slots.begin(), slots.end(), rng);
        slots.resize(S);
        const std::vector<float> input = random_normal(rng, static_cast<size_t>(N_EMBD) * S * T, 0.0f, 1.0f);

        step_result r_cpu;
        step_result r_today;
        step_result r_fused;
        const bool  computed = run_step(cpu, slots, T, input, r_cpu) && run_step(today, slots, T, input, r_today) &&
                              run_step(fused, slots, T, input, r_fused);
        if (!computed) {
            std::printf("FAIL: step %d (%d x %d) did not compute\n", step, S, T);
            ++g_failures;
            break;
        }
        // The two probes are unwritten only by the fused kernels, and the ordinary path writes both.
        not_fused += r_fused.ba_kept && r_fused.gated_kept ? 0 : 1;
        fused_today += r_today.ba_gone && r_today.gated_gone ? 0 : 1;

        const bool out_ok  = out.check(r_today.out, r_fused.out, r_cpu.out);
        const bool conv_ok = conv.check(r_today.conv, r_fused.conv, r_cpu.conv);
        const bool gdn_ok  = gdn.check(r_today.gdn, r_fused.gdn, r_cpu.gdn);
        if (!out_ok || !conv_ok || !gdn_ok) {
            if (bad_steps++ < 4) {
                std::printf("%s step %d (%d x %d): conv state %s, delta net state %s, output %s\n",
                            swap ? "far:" : "FAIL:", step, S, T, conv_ok ? "ok" : "far", gdn_ok ? "ok" : "far",
                            out_ok ? "ok" : "far");
            }
        }
        t_today.add(r_today.ms);
        t_fused.add(r_fused.ms);
    }
    CHECK(not_fused == 0);
    CHECK(fused_today == 0);
    std::printf("steps %d: far %d, not fused %d, ordinary arm not ordinary %d\n", N_STEPS, bad_steps, not_fused,
                fused_today);
    for (const spread * s : { &out, &conv, &gdn }) {
        std::printf("largest relative L2 against the CPU, %s: ordinary %.3e, fused %.3e\n", s->what, s->today,
                    s->fused);
    }
    std::printf("mean step: ordinary %.3f ms (%d), fused %.3f ms (%d)\n", t_today.mean(), t_today.n, t_fused.mean(),
                t_fused.n);
    if (swap) {
        // The comparison is proven only if the fused kernels ran and it saw what they read.
        const bool detected = g_failures == 0 && bad_steps > 0;
        std::printf("--swap: %d of %d steps far, %d not fused: %s\n", bad_steps, N_STEPS, not_fused,
                    detected ? "stale states detected" : "control INVALID");
        cpu.free();
        today.free();
        fused.free();
        return detected ? 3 : 1;
    }
    CHECK(bad_steps == 0);

    // One row per step, the shape of a decode: the mixed shapes above say little about it.
    {
        cpu.reset_state();
        today.reset_state();
        fused.reset_state();
        timing one_today;
        timing one_fused;
        for (int step = 0; step < N_ONE_ROW_STEPS; step++) {
            const std::vector<float> input = random_normal(rng, N_EMBD, 0.0f, 1.0f);
            step_result              r_cpu;
            step_result              r_today;
            step_result              r_fused;
            if (!run_step(cpu, { 0 }, 1, input, r_cpu) || !run_step(today, { 0 }, 1, input, r_today) ||
                !run_step(fused, { 0 }, 1, input, r_fused)) {
                std::printf("FAIL: one-row step %d did not compute\n", step);
                ++g_failures;
                break;
            }
            CHECK(r_fused.ba_kept && r_fused.gated_kept);
            CHECK(out.check(r_today.out, r_fused.out, r_cpu.out));
            CHECK(conv.check(r_today.conv, r_fused.conv, r_cpu.conv));
            CHECK(gdn.check(r_today.gdn, r_fused.gdn, r_cpu.gdn));
            one_today.add(r_today.ms);
            one_fused.add(r_fused.ms);
        }
        std::printf("mean one-row step: ordinary %.3f ms (%d), fused %.3f ms (%d)\n", one_today.mean(), one_today.n,
                    one_fused.mean(), one_fused.n);
    }

    // Five rows: the fused path declines, so the named graph is computed by the ordinary kernels.
    {
        cpu.reset_state();
        today.reset_state();
        fused.reset_state();
        const std::vector<float> input = random_normal(rng, static_cast<size_t>(N_EMBD) * 5, 0.0f, 1.0f);
        step_result              r_cpu;
        step_result              r_today;
        step_result              r_fused;
        CHECK(run_step(cpu, { 0 }, 5, input, r_cpu));
        CHECK(run_step(today, { 0 }, 5, input, r_today));
        CHECK(run_step(fused, { 0 }, 5, input, r_fused));
        CHECK(r_fused.ba_gone && r_fused.gated_gone);
        CHECK(out.check(r_today.out, r_fused.out, r_cpu.out));
        CHECK(gdn.check(r_today.gdn, r_fused.gdn, r_cpu.gdn));
    }

    cpu.free();
    today.free();
    fused.free();

    run_recorded(cpu_backend, sycl_w, cpu_w, rng);
    return g_failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv) {
    sycl_test_selector_fallback(argv, "level_zero:1");
    bool swap = false;
    for (int i = 1; i < argc; i++) {
        swap = swap || std::strcmp(argv[i], "--swap") == 0;
    }
    // Read once, at the first graph compute.
    setenv("GGML_SYCL_QWEN4_FUSED_DECODE", "2", 1);

    if (ggml_backend_sycl_get_device_count() != 1) {
        std::printf("SKIP: the fused recurrent layer path takes exactly one SYCL device\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    ggml_backend_t sycl_backend = ggml_backend_sycl_init(0);
    if (!sycl_backend) {
        std::printf("SKIP: no SYCL backend\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu_backend, 8);

    std::mt19937      rng(7);
    const weight_data data = make_weights(rng);

    weight_set cpu_w;
    weight_set sycl_w;
    if (!make_weight_set(cpu_w, data, ggml_backend_get_default_buffer_type(cpu_backend)) ||
        !make_weight_set(sycl_w, data, ggml_backend_sycl_buffer_type(0))) {
        std::printf("FAIL: weight buffers\n");
        return 1;
    }
    set_weight_data(cpu_w, data);

    // The fused path takes a weight from a SYCL or a mapped buffer. A default load serves dense weights from a mapped
    // one, which only a load plan over a mapped file can make, so these are in a device buffer. Their resident copies
    // are made by a model load, so the upload runs inside one.
    ggml_sycl_load_txn    load{};
    ggml_sycl_model_token model{};
    if (ggml_backend_sycl_model_load_begin(&load) != GGML_SYCL_LIFECYCLE_OK) {
        std::printf("FAIL: model_load_begin\n");
        return 1;
    }
    for (ggml_tensor * t : sycl_w.t) {
        ggml_backend_sycl_register_host_weight_tensor(ggml_backend_get_device(sycl_backend), t);
    }
    set_weight_data(sycl_w, data, 2);
    if (ggml_backend_sycl_model_load_end(load, true, &model) != GGML_SYCL_LIFECYCLE_OK) {
        std::printf("FAIL: model_load_end\n");
        return 1;
    }

    const int rc = run(sycl_backend, cpu_backend, sycl_w, cpu_w, swap);

    // The context first: its recording holds leases on the weights.
    // The weights registered above keep a lease each until the model is unloaded, so freeing their device buffer logs one
    // "leaked mem_handle" line per weight. The unload releases all of them ("7 registry rows").
    ggml_backend_free(sycl_backend);
    sycl_w.free();
    cpu_w.free();
    (void) ggml_backend_sycl_model_unloaded_token(model);
    ggml_backend_free(cpu_backend);
    std::printf("test-sycl-qwen4-decode-gdn%s: %s\n", swap ? " --swap" : "", rc == (swap ? 3 : 0) ? "OK" : "FAILED");
    return rc;
}
