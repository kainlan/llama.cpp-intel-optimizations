#pragma once

// "Few rows, decode route" (llama.cpp-g7v8): which mixture-of-experts passes of more than one row run the decode
// expert kernels on the expert layouts as they are stored (gate and up XMX_TILED, down SOA), with rows times
// experts-per-row batches in one launch for each role, instead of the prompt route. Today: GPT-OSS with MXFP4 experts.
//
// The prompt route repacks the active experts' weights every pass and runs one GEMM per expert, which is a fixed cost
// that a pass of a few rows does not repay (measured on the B70, GPT-OSS 20B: a pass of 1 row 16.8 ms, of 2 rows
// 53.8 ms). At default settings the expert kernels of a rows-route pass compute each row as they compute that row alone
// on the same input: the activation is quantized block by block within its own row, and the gate-up and down kernels
// reduce one (row, expert) batch at a time. Opt-in kernels that exist for one row only can differ
// (docs/backend/sycl-env-vars.md, GGML_SYCL_MOE_DECODE_ROWS). The packed activation is device scratch that grows with
// the rows, about 0.2 MiB a row on GPT-OSS 20B (3.2 MiB at the default bound of 16 rows), not in the load plan's count.
//
// SYCL-free on purpose, so tests/test-sycl-moe-rows-decode.cpp runs it without a device.

#include "ggml.h"  // ggml_type and ggml_glu_op, the enum values alone

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ggml_sycl {

// The most rows a pass may have and still take the decode route. GGML_SYCL_MOE_DECODE_ROWS overrides it (0 or 1 turns
// the route off); it is read once.
//
// The default is measured: GPT-OSS 20B on the B70, total generation t/s of that many busy slots, with the bound at 32
// against the route off (two runs each, equal within 0.6 %):
//   slots     8    12    16    20    24    32
//   route   154   157   166   163   168   168
//   off      95   120   144   166   190   229
// The route pays through 16 rows and is about even at 20: its time grows with the rows, the prompt route's hardly does.
// B50, bound 16 against off, at 2, 4, 8, 12 and 16 slots: 51, 63, 69, 70 and 71 t/s against 18, 29, 44, 55 and 67.
constexpr int MOE_DECODE_ROWS_MAX_DEFAULT = 16;

// The largest override accepted: a prompt micro-batch.
constexpr int MOE_DECODE_ROWS_MAX_LIMIT = 512;

struct moe_decode_rows_env {
    int  rows_max = MOE_DECODE_ROWS_MAX_DEFAULT;
    bool invalid  = false;  // the variable holds something else than 0..MOE_DECODE_ROWS_MAX_LIMIT
};

// Unset and empty give the default. A value that is not a whole decimal number in range gives the default too, marked
// invalid so the caller can say so once.
inline moe_decode_rows_env moe_decode_rows_parse(const char * env) {
    moe_decode_rows_env out;
    if (env == nullptr || env[0] == '\0') {
        return out;
    }
    if (env[0] < '0' || env[0] > '9') {
        out.invalid = true;
        return out;
    }
    errno            = 0;
    char *     end   = nullptr;
    const long value = std::strtol(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0' || value < 0 || value > MOE_DECODE_ROWS_MAX_LIMIT) {
        out.invalid = true;
        return out;
    }
    out.rows_max = static_cast<int>(value);
    return out;
}

// The kinds of model the rows rules below tell apart. A kind is read from what a layer's experts are.
enum moe_rows_model_kind : int {
    MOE_ROWS_MODEL_OTHER = 0,  // no rule: every pass keeps its route
    MOE_ROWS_MODEL_GPT_OSS,    // MXFP4 experts, the OpenAI SwiGLU and a bias on gate and up
};

// MiniMax-M3 shares GPT-OSS's activation and has no expert biases.
inline moe_rows_model_kind moe_rows_model_kind_of(ggml_type expert_type, ggml_glu_op glu_op, bool expert_biases) {
    if (expert_type == GGML_TYPE_MXFP4 && glu_op == GGML_GLU_OP_SWIGLU_OAI && expert_biases) {
        return MOE_ROWS_MODEL_GPT_OSS;
    }
    return MOE_ROWS_MODEL_OTHER;
}

struct moe_rows_decode_request {
    int64_t             rows              = 0;      // src1 rows of the pass (ne11 * ne12 as one batch)
    int                 rows_max          = 0;      // MOE_DECODE_ROWS_MAX_DEFAULT or the override
    moe_rows_model_kind model_kind        = MOE_ROWS_MODEL_OTHER;
    bool                gate_node         = false;  // the node is the layer's gate projection
    bool                graph_recording   = false;  // a command graph is being recorded on this thread
    bool                layout_override   = false;  // an environment variable forces a weight layout
    bool                xmx_forced        = false;  // GGML_SYCL_XMX_MOE_FORCE
    bool                multi_device      = false;  // the two-card expert split is active
    bool                phase_layouts     = false;  // the placement swaps expert layouts between prompt and decode
    bool                activation_packed = false;  // one activation per row (src1 ne1 == 1), rows back to back
};

// The one place that says which passes of more than one row take the route: a caller asks here and tests no row count
// of its own. Each model kind has its own rule about rows. A rule that needs something only the caller knows (a mark on
// the batch) gets a field in the request and reads it in its own case.
inline bool moe_rows_decode_admissible(const moe_rows_decode_request & r) {
    if (!r.gate_node || !r.activation_packed || r.graph_recording || r.layout_override || r.xmx_forced ||
        r.multi_device || r.phase_layouts) {
        return false;
    }
    switch (r.model_kind) {
        case MOE_ROWS_MODEL_GPT_OSS:
            // By rows alone. The last rows of a prompt take the route too, as a small last micro-batch or as the output
            // rows the last layer keeps of a larger one: they are computed as decode rows are, and it spares them the
            // prompt route's repack.
            return r.rows > 1 && r.rows <= r.rows_max;
        case MOE_ROWS_MODEL_OTHER:
            break;
    }
    return false;
}

// The row count the phase tests of the expert route read. A pass on the rows route is a decode pass to every one of
// them, however many rows it has.
inline int64_t moe_rows_decode_phase_rows(int64_t rows, bool rows_route) {
    return rows_route ? 1 : rows;
}

// The tensor a pointer table is built for.
enum moe_ptr_table_role : int { MOE_PTR_TABLE_GATE = 0, MOE_PTR_TABLE_UP, MOE_PTR_TABLE_DOWN };

// The key under which the decode pair dispatch remembers a table build that failed, so that it is not tried again for
// every token. A pass of several rows has keys of its own: ggml_sycl_update_moe_ptr_table converts fewer layouts when
// the ids have several rows (selected_decode_materializable), so its failure must not stop the one-row decode from
// building the same table.
inline int64_t moe_ptr_table_fail_key(int layer, int device, moe_ptr_table_role role, bool rows_route) {
    const int64_t rows_bit = rows_route ? (INT64_C(1) << 49) : 0;
    const int64_t down_bit = role == MOE_PTR_TABLE_DOWN ? (INT64_C(1) << 48) : 0;
    const int64_t up_bit   = role == MOE_PTR_TABLE_UP ? 1 : 0;
    return rows_bit | down_bit | (static_cast<int64_t>(layer) << 8) | (static_cast<int64_t>(device) << 1) | up_bit;
}

// The part of the decode Q8 artifact's key that the row count changes. mmvq.cpp's reuse store compares it together
// with the device, layer, role, source and layout.
struct moe_q8_artifact_shape {
    int64_t ne0         = 0;  // activation row length
    int64_t rows        = 0;  // rows of the pass (gate-up) or (row, expert) batches (down)
    int64_t ne0_padded  = 0;
    int64_t q8_row_size = 0;
    size_t  q8_bytes    = 0;
};

inline bool moe_q8_artifact_shape_matches(const moe_q8_artifact_shape & held, const moe_q8_artifact_shape & wanted) {
    return held.ne0 == wanted.ne0 && held.rows == wanted.rows && held.ne0_padded == wanted.ne0_padded &&
           held.q8_row_size == wanted.q8_row_size && held.q8_bytes >= wanted.q8_bytes;
}

// What a decode reuse buffer (the Q8 artifact buffer, the packed DPAS scratch) does for a request of `required`
// bytes.
enum moe_reuse_buffer_action : int {
    MOE_REUSE_BUFFER_REUSE = 0,          // it is large enough and on this device
    MOE_REUSE_BUFFER_GROW_BEHIND_QUEUE,  // release it after the work already queued, then allocate a larger one
    MOE_REUSE_BUFFER_REPLACE,            // release it after its own ready event, if it has one, then allocate
};

inline moe_reuse_buffer_action moe_reuse_buffer_action_for(bool   held,
                                                           bool   same_device,
                                                           size_t capacity,
                                                           size_t required,
                                                           bool   graph_recording) {
    if (!held || !same_device) {
        return MOE_REUSE_BUFFER_REPLACE;
    }
    if (capacity >= required) {
        return MOE_REUSE_BUFFER_REUSE;
    }
    // A barrier submitted while a graph is recorded becomes a node of that graph.
    return graph_recording ? MOE_REUSE_BUFFER_REPLACE : MOE_REUSE_BUFFER_GROW_BEHIND_QUEUE;
}

}  // namespace ggml_sycl
