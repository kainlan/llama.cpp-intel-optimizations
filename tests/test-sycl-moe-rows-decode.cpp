// A GPT-OSS (MXFP4 MoE) pass of 2 to R rows runs the decode expert kernels on the expert layouts as stored
// (llama.cpp-g7v8). ggml-sycl/moe-rows-decode.hpp decides which passes those are and names the decode state that the
// row count keys. It takes only enum values from ggml.h, so this test links nothing and opens no device.
#include "ggml-sycl/moe-rows-decode.hpp"

#include <cstdio>
#include <set>

#define CHECK(cond, msg)                      \
    do {                                      \
        if (!(cond)) {                        \
            std::printf("FAILED: %s\n", msg); \
            return 1;                         \
        }                                     \
    } while (0)

using ggml_sycl::moe_decode_rows_parse;
using ggml_sycl::moe_q8_artifact_shape;
using ggml_sycl::moe_q8_artifact_shape_matches;
using ggml_sycl::moe_reuse_buffer_action_for;
using ggml_sycl::moe_rows_decode_admissible;
using ggml_sycl::moe_rows_decode_phase_rows;
using ggml_sycl::moe_rows_decode_request;
using ggml_sycl::MOE_ROWS_MODEL_GPT_OSS;
using ggml_sycl::moe_rows_model_kind_of;
using ggml_sycl::MOE_ROWS_MODEL_OTHER;

static int test_env_parse() {
    CHECK(ggml_sycl::MOE_DECODE_ROWS_MAX_DEFAULT == 16,
          "B70, GPT-OSS 20B: the route beats the prompt route through 16 rows and is about even with it at 20");
    CHECK(moe_decode_rows_parse(nullptr).rows_max == 16 && !moe_decode_rows_parse(nullptr).invalid,
          "unset: the default");
    CHECK(moe_decode_rows_parse("").rows_max == 16 && !moe_decode_rows_parse("").invalid, "empty: the default");
    CHECK(moe_decode_rows_parse("2").rows_max == 2, "2");
    CHECK(moe_decode_rows_parse("24").rows_max == 24, "24");
    CHECK(moe_decode_rows_parse("0").rows_max == 0 && !moe_decode_rows_parse("0").invalid, "0 turns the route off");
    CHECK(moe_decode_rows_parse("1").rows_max == 1 && !moe_decode_rows_parse("1").invalid, "1 turns the route off");
    const char * bad[] = { "-1", "8x", "x", " 4", "+4", "4 ", "513", "99999999999999999999" };
    for (const char * s : bad) {
        const auto parsed = moe_decode_rows_parse(s);
        CHECK(parsed.invalid && parsed.rows_max == 16, "a value that is not a row count: the default, marked invalid");
    }
    return 0;
}

// A request the route takes: a GPT-OSS gate node, `rows` rows, nothing that keeps it off.
static moe_rows_decode_request request(int64_t rows, int rows_max = 16) {
    moe_rows_decode_request r;
    r.rows              = rows;
    r.rows_max          = rows_max;
    r.model_kind        = MOE_ROWS_MODEL_GPT_OSS;
    r.gate_node         = true;
    r.activation_packed = true;
    return r;
}

static int test_admission_rows() {
    CHECK(!moe_rows_decode_admissible(request(0)), "no rows");
    CHECK(!moe_rows_decode_admissible(request(1)), "one row keeps the one-row route, which is already a decode route");
    for (int rows = 2; rows <= 16; ++rows) {
        CHECK(moe_rows_decode_admissible(request(rows)), "2 to R rows take the decode route");
    }
    CHECK(!moe_rows_decode_admissible(request(17)), "above R nothing changes");
    CHECK(!moe_rows_decode_admissible(request(512)), "a full prompt micro-batch keeps the prompt route");
    CHECK(moe_rows_decode_admissible(request(24, 24)), "R is the override's value");
    CHECK(!moe_rows_decode_admissible(request(9, 8)), "a smaller override ends the route earlier");
    CHECK(!moe_rows_decode_admissible(request(2, 0)), "R = 0: off");
    CHECK(!moe_rows_decode_admissible(request(2, 1)), "R = 1: off");
    return 0;
}

static int test_admission_conditions() {
    moe_rows_decode_request r = request(4);
    r.model_kind              = MOE_ROWS_MODEL_OTHER;
    CHECK(!moe_rows_decode_admissible(r), "a model kind with no rule keeps its route");
    moe_rows_decode_request unnamed;
    unnamed.rows              = 4;
    unnamed.rows_max          = 16;
    unnamed.gate_node         = true;
    unnamed.activation_packed = true;
    CHECK(!moe_rows_decode_admissible(unnamed), "a request that names no model kind is not admitted");
    r           = request(4);
    r.gate_node = false;
    CHECK(!moe_rows_decode_admissible(r), "the route starts at the gate node and computes up and down with it");
    r                 = request(4);
    r.graph_recording = true;
    CHECK(!moe_rows_decode_admissible(r), "not while a command graph is recorded");
    r                 = request(4);
    r.layout_override = true;
    CHECK(!moe_rows_decode_admissible(r), "a forced layout keeps the prompt route's override handling");
    r            = request(4);
    r.xmx_forced = true;
    CHECK(!moe_rows_decode_admissible(r), "a forced XMX path is a diagnostic of the other route");
    r               = request(4);
    r.phase_layouts = true;
    CHECK(!moe_rows_decode_admissible(r), "experts that are in another layout for a prompt are not converted for it");
    r              = request(4);
    r.multi_device = true;
    CHECK(!moe_rows_decode_admissible(r), "the two-card split is left as it is");
    r                   = request(4);
    r.activation_packed = false;
    CHECK(!moe_rows_decode_admissible(r), "the decode quantizer reads rows that follow one another in memory");
    return 0;
}

// GPT-OSS is MXFP4 experts with the OpenAI SwiGLU and a bias on gate and up. Every other model kind has no rule.
static int test_model_kind() {
    CHECK(moe_rows_model_kind_of(GGML_TYPE_MXFP4, GGML_GLU_OP_SWIGLU_OAI, true) == MOE_ROWS_MODEL_GPT_OSS, "GPT-OSS");
    CHECK(moe_rows_model_kind_of(GGML_TYPE_MXFP4, GGML_GLU_OP_SWIGLU_OAI, false) == MOE_ROWS_MODEL_OTHER,
          "the same activation without expert biases is another model (MiniMax-M3)");
    CHECK(moe_rows_model_kind_of(GGML_TYPE_MXFP4, GGML_GLU_OP_SWIGLU, true) == MOE_ROWS_MODEL_OTHER,
          "the plain SwiGLU is another model (Qwen)");
    CHECK(moe_rows_model_kind_of(GGML_TYPE_Q8_0, GGML_GLU_OP_SWIGLU_OAI, true) == MOE_ROWS_MODEL_OTHER,
          "another expert type");
    CHECK(moe_rows_model_kind_of(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, false) == MOE_ROWS_MODEL_OTHER, "NVFP4");
    return 0;
}

static int test_phase_rows() {
    CHECK(moe_rows_decode_phase_rows(4, true) == 1, "on the rows route every phase test reads one row: decode");
    CHECK(moe_rows_decode_phase_rows(4, false) == 4, "otherwise the pass keeps its row count");
    CHECK(moe_rows_decode_phase_rows(1, false) == 1, "one row is one row");
    return 0;
}

// The shape half of the decode Q8 artifact key: a pass of 2 rows after a pass of 1 row, and back, matches nothing
// that the other pass left in the buffer.
static moe_q8_artifact_shape shape(int64_t rows) {
    moe_q8_artifact_shape s;
    s.ne0         = 2880;
    s.rows        = rows;
    s.ne0_padded  = 2880;
    s.q8_row_size = 3060;
    s.q8_bytes    = static_cast<size_t>(rows) * 3060;
    return s;
}

static int test_artifact_shape_order() {
    const moe_q8_artifact_shape one = shape(1);
    const moe_q8_artifact_shape two = shape(2);
    CHECK(moe_q8_artifact_shape_matches(one, one), "one row finds its own artifact");
    CHECK(moe_q8_artifact_shape_matches(two, two), "two rows find their own artifact");
    CHECK(!moe_q8_artifact_shape_matches(one, two), "after 1 row, 2 rows must quantize again");
    CHECK(!moe_q8_artifact_shape_matches(two, one), "after 2 rows, 1 row must quantize again");
    moe_q8_artifact_shape bigger = one;
    bigger.q8_bytes += 3060;
    CHECK(moe_q8_artifact_shape_matches(bigger, one), "an artifact stored with more bytes than asked for is usable");
    CHECK(!moe_q8_artifact_shape_matches(one, bigger), "one stored with fewer bytes is not");
    moe_q8_artifact_shape wider = one;
    wider.ne0                   = 4096;
    CHECK(!moe_q8_artifact_shape_matches(one, wider), "another row length is another artifact");
    wider            = one;
    wider.ne0_padded = 4096;
    CHECK(!moe_q8_artifact_shape_matches(one, wider), "another padded length is another artifact");
    wider             = one;
    wider.q8_row_size = 4352;
    CHECK(!moe_q8_artifact_shape_matches(one, wider), "another row stride is another artifact");
    return 0;
}

// The decode pair dispatch remembers a pointer-table build that failed. The builder converts fewer layouts for a pass of
// several rows than for one, so what a rows pass remembers must not stop the one-row decode from building.
static int test_table_fail_key() {
    using ggml_sycl::moe_ptr_table_fail_key;
    std::set<int64_t> keys;
    for (const int layer : { 0, 1, 23, 127 }) {
        for (int device = 0; device < 4; ++device) {
            for (const auto role :
                 { ggml_sycl::MOE_PTR_TABLE_GATE, ggml_sycl::MOE_PTR_TABLE_UP, ggml_sycl::MOE_PTR_TABLE_DOWN }) {
                const int64_t one_row = moe_ptr_table_fail_key(layer, device, role, false);
                const int64_t rows    = moe_ptr_table_fail_key(layer, device, role, true);
                CHECK(rows != one_row, "a rows pass's failed build is not the one-row decode's");
                keys.insert(one_row);
                keys.insert(rows);
            }
        }
    }
    CHECK(keys.size() == 4 * 4 * 3 * 2, "every layer, device, role and row route has its own key");
    return 0;
}

// A decode reuse buffer grows when a pass has more rows than any before it. The old buffer may still be read by queued
// kernels, so it is released behind them.
static int test_buffer_action() {
    using ggml_sycl::MOE_REUSE_BUFFER_GROW_BEHIND_QUEUE;
    using ggml_sycl::MOE_REUSE_BUFFER_REPLACE;
    using ggml_sycl::MOE_REUSE_BUFFER_REUSE;
    CHECK(moe_reuse_buffer_action_for(true, true, 3060, 3060, false) == MOE_REUSE_BUFFER_REUSE, "large enough");
    CHECK(moe_reuse_buffer_action_for(true, true, 24480, 3060, false) == MOE_REUSE_BUFFER_REUSE,
          "1 row after 8 rows keeps the buffer");
    CHECK(moe_reuse_buffer_action_for(true, true, 3060, 6120, false) == MOE_REUSE_BUFFER_GROW_BEHIND_QUEUE,
          "2 rows after 1 row: release the old buffer behind the queue");
    CHECK(moe_reuse_buffer_action_for(true, true, 3060, 6120, true) == MOE_REUSE_BUFFER_REPLACE,
          "no barrier while a graph is recorded");
    CHECK(moe_reuse_buffer_action_for(true, false, 3060, 3060, false) == MOE_REUSE_BUFFER_REPLACE,
          "a buffer of another device");
    CHECK(moe_reuse_buffer_action_for(false, false, 0, 3060, false) == MOE_REUSE_BUFFER_REPLACE, "no buffer yet");
    return 0;
}

int main() {
    if (test_env_parse() != 0 || test_admission_rows() != 0 || test_admission_conditions() != 0 ||
        test_model_kind() != 0 || test_phase_rows() != 0 || test_artifact_shape_order() != 0 ||
        test_table_fail_key() != 0 || test_buffer_action() != 0) {
        return 1;
    }
    std::printf("PASS: moe rows decode policy\n");
    return 0;
}
