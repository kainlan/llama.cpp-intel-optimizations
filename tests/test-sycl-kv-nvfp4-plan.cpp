// An NVFP4 KV cache without a device (llama.cpp-o6kh).
//
// The kernels and the CPU write the same KV, so the block the SYCL backend computes (ggml-sycl/nvfp4-row.hpp) has to be
// the block ggml's CPU quantizer writes, byte for byte, and read back to the same floats. The planner has to count an
// NVFP4 layer at its own size: 576 B a layer and cell for 8 heads of 64, against 2,048 B in F16. And the row-list
// attention has to take K and V that are both NVFP4, or both F16, and no mix of the two.
//
// The load has to learn of an NVFP4 context before there is one, or the planner holds no decode room for it: -ctk/-ctv
// are followed through the load's parameters and inventory to the room the planner decides on.

#include "arg.h"
#include "common.h"

// libllama's header read, an undecorated internal reached the way tests/test-sycl-plan-dry-run-args.cpp reaches it.
#include "../src/llama-model.h"
#include "fattn-qsa-rows.hpp"
#include "ggml-sycl.h"
#include "ggml.h"
#include "gguf.h"
#include "nvfp4-row.hpp"
#include "unified-cache.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace nvfp4 = ggml_sycl::nvfp4;

static int n_fail = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++n_fail;
    }
}

// Every block of `values` as the reference writes it and as the header does.
static void check_blocks(const std::vector<float> & values, const char * what) {
    const int64_t n      = static_cast<int64_t>(values.size());
    const int     blocks = static_cast<int>(n / nvfp4::BLOCK_VALUES);

    std::vector<uint8_t> ref(blocks * nvfp4::BLOCK_BYTES);
    std::vector<uint8_t> own(blocks * nvfp4::BLOCK_BYTES);
    ggml_quantize_chunk(GGML_TYPE_NVFP4, values.data(), ref.data(), 0, 1, n, nullptr);
    for (int b = 0; b < blocks; ++b) {
        nvfp4::encode_block(values.data() + b * nvfp4::BLOCK_VALUES, own.data() + b * nvfp4::BLOCK_BYTES);
    }

    for (int b = 0; b < blocks; ++b) {
        const size_t at = b * nvfp4::BLOCK_BYTES;
        if (std::memcmp(ref.data() + at, own.data() + at, nvfp4::BLOCK_BYTES) == 0) {
            continue;
        }
        std::printf("FAIL: %s: block %d differs from the reference quantizer\n", what, b);
        for (int i = 0; i < static_cast<int>(nvfp4::BLOCK_BYTES); ++i) {
            if (ref[at + i] != own[at + i]) {
                const int sub  = i < nvfp4::N_SUB ? i : (i - nvfp4::N_SUB) / (nvfp4::SUB_VALUES / 2);
                float     amax = 0;
                for (int j = 0; j < nvfp4::SUB_VALUES; ++j) {
                    amax = std::max(amax, std::fabs(values[b * nvfp4::BLOCK_VALUES + sub * nvfp4::SUB_VALUES + j]));
                }
                std::printf("  byte %d: reference 0x%02x, got 0x%02x (sub-block %d, amax %a)\n", i, ref[at + i],
                            own[at + i], sub, amax);
            }
        }
        ++n_fail;
        return;
    }

    // and the floats the two read back from the same block
    std::vector<float> ref_values(n);
    ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(ref.data(), ref_values.data(), n);
    std::vector<float> own_values(n);
    for (int b = 0; b < blocks; ++b) {
        nvfp4::decode_block(ref.data() + b * nvfp4::BLOCK_BYTES, own_values.data() + b * nvfp4::BLOCK_VALUES);
    }
    check(std::memcmp(ref_values.data(), own_values.data(), n * sizeof(float)) == 0, what);
}

// One sub-block per value of `firsts`: that value, then values around the table entries of the scale it gives.
static std::vector<float> sub_blocks_around(const std::vector<float> & firsts) {
    std::vector<float> out;
    for (float first : firsts) {
        const float amax = std::fabs(first);
        const float d    = nvfp4::scale_value(nvfp4::scale_code(nvfp4::bits_of(amax)));
        out.push_back(first);
        // the midpoints of neighbouring table entries, where the reference keeps the lower one, and a float either side
        const float mids[5] = { 0.5f, 2.5f, 5.0f, 7.0f, 10.0f };
        for (float mid : mids) {
            const float x = mid * d < amax ? mid * d : 0.0f;
            out.push_back(x);
            out.push_back(-std::nextafter(x, FLT_MAX));
            out.push_back(std::nextafter(x, 0.0f));
        }
    }
    while (out.size() % nvfp4::BLOCK_VALUES != 0) {
        out.push_back(0.0f);
    }
    return out;
}

static void test_codec() {
    const float inf  = std::numeric_limits<float>::infinity();
    const float nan  = std::numeric_limits<float>::quiet_NaN();
    const float tiny = std::numeric_limits<float>::denorm_min();

    std::vector<float> special = { 0.0f,    -0.0f,    tiny,   -tiny,   FLT_MIN, -FLT_MIN, inf,   -inf,   nan,  -nan,
                                   FLT_MAX, -FLT_MAX, 448.0f, -448.0f, 2687.9f, 2688.0f,  1e20f, 1e-20f, 1.0f, -1.0f };
    {
        // each special value alone among zeros, then mixed with ordinary ones
        std::vector<float> values;
        for (float s : special) {
            std::vector<float> block(nvfp4::BLOCK_VALUES, 0.0f);
            block[0]  = s;
            block[1]  = -s;
            block[16] = s;
            block[17] = 1.5f;
            block[18] = -0.25f;
            block[32] = s;
            block[33] = nan;
            block[34] = inf;
            block[48] = 1e-6f;
            block[49] = s;
            values.insert(values.end(), block.begin(), block.end());
        }
        check_blocks(values, "special values");
    }

    // The scale code: every float within 4 of 6 times a code's value, or of 6 times the midpoint of two codes.
    std::vector<float> firsts;
    for (int code = 0; code < 0x7F; ++code) {
        const float lo = 2.0f * nvfp4::scale_value(static_cast<uint8_t>(code));
        const float hi = 2.0f * nvfp4::scale_value(static_cast<uint8_t>(code + 1));
        for (float scale : { lo, 0.5f * (lo + hi) }) {
            float x = scale * 6.0f;
            for (int k = 0; k < 4 && x > 0.0f; ++k) {
                x = std::nextafter(x, 0.0f);
            }
            for (int k = 0; k < 9; ++k) {
                firsts.push_back(k % 2 == 0 ? x : -x);
                x = std::nextafter(x, FLT_MAX);
            }
        }
    }
    // the subnormal codes turn over at (man - 1/2) * 2^-9
    for (int man = 1; man < 10; ++man) {
        float x = (man - 0.5f) / 512.0f * 6.0f;
        for (int k = 0; k < 4; ++k) {
            x = std::nextafter(x, 0.0f);
        }
        for (int k = 0; k < 9; ++k) {
            firsts.push_back(x);
            x = std::nextafter(x, FLT_MAX);
        }
    }
    check_blocks(sub_blocks_around(firsts), "scale code and table boundaries");

    std::mt19937                            rng(1234);
    std::uniform_int_distribution<uint32_t> any_bits;
    std::normal_distribution<float>         normal(0.0f, 1.0f);
    std::uniform_int_distribution<int>      exp2(-30, 12);
    std::vector<float>                      random_bits;
    std::vector<float>                      random_kv;
    for (int i = 0; i < 64 * 20000; ++i) {
        random_bits.push_back(nvfp4::float_of(any_bits(rng)));
    }
    for (int i = 0; i < 20000; ++i) {
        const float scale = std::ldexp(1.0f, exp2(rng));
        for (int j = 0; j < 64; ++j) {
            random_kv.push_back(normal(rng) * scale);
        }
    }
    check_blocks(random_bits, "random bit patterns");
    check_blocks(random_kv, "random normal values");

    // the integer division against the float one the reference does, over a swath of amax
    for (int i = 0; i < 400000; ++i) {
        const uint32_t bits = any_bits(rng) & 0x7fffffffu;
        if (bits > 0x7f800000u) {
            continue;
        }
        const float    amax = nvfp4::float_of(bits);
        const float    q    = amax / 6.0f;
        const uint32_t ref  = q > 0.0f ?
                                  [&] {
                                     // ggml_fp32_to_ue4m3(), from a block whose first value is amax
                                     float   in[64] = { amax };
                                     uint8_t out[36];
                                     ggml_quantize_chunk(GGML_TYPE_NVFP4, in, out, 0, 1, 64, nullptr);
                                     return static_cast<uint32_t>(out[0]);
                                 }() :
                                  0u;
        if (ref != nvfp4::scale_code(bits)) {
            std::printf("FAIL: scale code of amax %a: reference 0x%02x, got 0x%02x\n", amax, ref,
                        nvfp4::scale_code(bits));
            ++n_fail;
            break;
        }
    }
}

// The planner's KV bytes for one layer of 8 KV heads of 64, at 1,000 cells.
static void test_planner_bytes() {
    constexpr uint32_t width = 8 * 64;
    constexpr uint32_t n_ctx = 1000;

    for (const ggml_type type : { GGML_TYPE_F16, GGML_TYPE_NVFP4 }) {
        const size_t per_cell = type == GGML_TYPE_NVFP4 ? 576 : 2048;

        ggml_sycl::placement_kv_info info;
        info.n_layer       = 1;
        info.n_embd_k_gqa  = width;
        info.n_embd_v_gqa  = width;
        info.n_ctx         = n_ctx;
        info.type_k        = type;
        info.type_v        = type;
        info.layer_kind    = { GGML_SYCL_KV_LAYER_FULL };
        info.layer_k_width = { width };
        info.layer_v_width = { width };

        check(info.kv_bytes_for_layer_at(0, n_ctx) == per_cell * n_ctx, "per-layer KV bytes");
        check(info.kv_bytes_per_layer(n_ctx) == per_cell * n_ctx, "uniform KV bytes");

        ggml_sycl::placement_plan plan;
        plan.layer_kind     = info.layer_kind;
        plan.layer_k_width  = info.layer_k_width;
        plan.layer_v_width  = info.layer_v_width;
        plan.planner_n_ctx  = n_ctx;
        plan.planner_type_k = type;
        plan.planner_type_v = type;
        check(plan.kv_size_for_layer(0) == per_cell * n_ctx, "planned KV bytes");

        // the indexer keys beside the K/V stay F16: 128 elements a cell
        plan.layer_idx_k_width = { 128 };
        check(plan.kv_size_for_layer(0) == (per_cell + 256) * n_ctx, "planned KV bytes with indexer keys");
    }

    // mixed types, and a type the planner has no size for, are counted by what each half is
    ggml_sycl::placement_kv_info info;
    info.n_layer       = 1;
    info.n_embd_k_gqa  = width;
    info.n_embd_v_gqa  = width;
    info.n_ctx         = n_ctx;
    info.type_k        = GGML_TYPE_NVFP4;
    info.type_v        = GGML_TYPE_F16;
    info.layer_kind    = { GGML_SYCL_KV_LAYER_FULL };
    info.layer_k_width = { width };
    info.layer_v_width = { width };
    check(info.kv_bytes_for_layer_at(0, n_ctx) == (288 + 1024) * n_ctx, "NVFP4 keys beside F16 values");
    info.type_k = GGML_TYPE_Q8_0;
    check(info.kv_bytes_for_layer_at(0, n_ctx) == 2048 * n_ctx, "other types keep the F16 estimate");
}

// The row-list attention of one query row of `n_head` heads over K and V of the given types.
static ggml_sycl::qsa_rows::plan row_list_plan(ggml_type type_k,
                                               ggml_type type_v,
                                               int64_t   head_dim,
                                               int64_t   n_head,
                                               int64_t   n_head_kv) {
    constexpr int64_t n_kv    = 256;  // cells of the cache
    constexpr int64_t n_cells = 100;  // cells the list names

    ggml_init_params params = { 1024 * 1024, nullptr, true };
    ggml_context *   ctx    = ggml_init(params);

    ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, 1, n_head, 1);
    ggml_tensor * k    = ggml_new_tensor_3d(ctx, type_k, head_dim, n_kv, n_head_kv);
    ggml_tensor * v    = ggml_new_tensor_3d(ctx, type_v, head_dim, n_kv, n_head_kv);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_cells, 1);
    ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_cells, 1);

    const auto plan =
        ggml_sycl::qsa_rows::make_plan(ggml_flash_attn_ext_rows(ctx, q, k, v, mask, rows, 1.0f / 8.0f, 0.0f, 0.0f));
    ggml_free(ctx);
    return plan;
}

static void test_row_list_plan() {
    using ggml_sycl::qsa_rows::reason;

    for (const int64_t head_dim : { 64, 128, 256 }) {
        for (const ggml_type type : { GGML_TYPE_F16, GGML_TYPE_NVFP4 }) {
            const auto plan = row_list_plan(type, type, head_dim, 8, 2);
            check(plan.accepted, "row list: K and V of one type are accepted");
            check(plan.kv_nvfp4 == (type == GGML_TYPE_NVFP4), "row list: the plan names the K and V form");
        }
        check(row_list_plan(GGML_TYPE_F16, GGML_TYPE_NVFP4, head_dim, 8, 2).why == reason::TYPE,
              "row list: F16 K beside NVFP4 V is declined");
        check(row_list_plan(GGML_TYPE_NVFP4, GGML_TYPE_F16, head_dim, 8, 2).why == reason::TYPE,
              "row list: NVFP4 K beside F16 V is declined");
    }
}

// A GGUF with the hparams the llama loader requires and one tensor: enough for the header read to hand out the
// inventory the load's own builder makes.
static bool write_header_gguf(const std::string & path) {
    ggml_init_params params = { 1024 * 1024, nullptr, false };
    ggml_context *   ctx    = ggml_init(params);
    ggml_tensor *    tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    ggml_set_name(tensor, "token_embd.weight");
    std::memset(tensor->data, 0, ggml_nbytes(tensor));
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "llama");
    gguf_set_val_u32(gguf, "llama.context_length", 64);
    gguf_set_val_u32(gguf, "llama.embedding_length", 16);
    gguf_set_val_u32(gguf, "llama.block_count", 1);
    gguf_set_val_u32(gguf, "llama.feed_forward_length", 32);
    gguf_set_val_u32(gguf, "llama.attention.head_count", 1);
    gguf_set_val_f32(gguf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_add_tensor(gguf, tensor);
    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    gguf_free(gguf);
    ggml_free(ctx);
    return ok;
}

static void record_hints(const ggml_sycl_tensor_inventory * inventory,
                         const ggml_sycl_placement_envelope *,
                         void * user_data) {
    *static_cast<int *>(user_data) = inventory != nullptr ? inventory->kv_decode_room_hints : -1;
}

// From the command line to the decode room: one full-attention layer of 8 KV heads of 64 whose weights are on the
// device and whose KV the plan puts in host memory, at a 16,384-cell context.
static void test_context_types_reach_the_room() {
    const std::string path = (std::filesystem::temp_directory_path() / "test-sycl-kv-nvfp4-plan.gguf").string();
    if (!write_header_gguf(path)) {
        check(false, "the header GGUF was written");
        return;
    }

    const struct {
        const char * type_k;
        const char * type_v;
        bool         held;
        size_t       row_bytes;  // of one cell's K, and of its V, as the plan sizes the context's KV
    } cases[] = {
        { "f16",   "f16",   true,  1024 },
        { "nvfp4", "nvfp4", true,  288  },
        { "nvfp4", "f16",   false, 1024 },
        { "f16",   "nvfp4", false, 1024 },
        { "q8_0",  "q8_0",  false, 1024 },
    };

    constexpr uint32_t width = 8 * 64;
    constexpr uint32_t n_ctx = 16384;

    for (const auto & c : cases) {
        const std::string what = std::string("-ctk ") + c.type_k + " -ctv " + c.type_v;

        std::vector<std::string> words = { "test", "-m", path, "-ctk", c.type_k, "-ctv", c.type_v };
        std::vector<char *>      argv;
        for (std::string & word : words) {
            argv.push_back(&word[0]);
        }
        common_params params;
        if (!common_params_parse(static_cast<int>(argv.size()), argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
            check(false, (what + ": the arguments parse").c_str());
            continue;
        }

        int hints = -1;
        check(llama_model_sycl_header_inventory(path.c_str(), common_model_params_to_llama(params), record_hints,
                                                &hints) &&
                  hints >= 0,
              (what + ": the header read hands out an inventory").c_str());

        ggml_sycl::placement_kv_info kv;
        kv.n_layer           = 1;
        kv.n_embd_k_gqa      = width;
        kv.n_embd_v_gqa      = width;
        kv.n_ctx             = n_ctx;
        kv.n_ctx_context     = n_ctx;
        kv.layer_kind        = { GGML_SYCL_KV_LAYER_FULL };
        kv.layer_k_width     = { width };
        kv.layer_v_width     = { width };
        kv.decode_room_cells = ggml_sycl::KV_DECODE_ROOM_CELLS;
        ggml_sycl::placement_kv_apply_hints(kv, static_cast<uint8_t>(hints));

        ggml_sycl::placement_plan plan;
        plan.layer_device = {
            { 0, 0 }
        };
        plan.kv_device = {
            { 0, -1 }
        };

        const ggml_sycl::kv_decode_room room = ggml_sycl::kv_decode_room_plan(
            ggml_sycl::placement_kv_decode_room_input(plan, kv, 0, size_t(1) << 30, SIZE_MAX));

        check(room.held() == c.held,
              (what + ": the room is " + ggml_sycl::kv_decode_room_refusal_name(room.refusal)).c_str());
        if (room.held()) {
            check(room.slots.size() == 1 && room.slots[0].k_bytes == 8192 * c.row_bytes &&
                      room.slots[0].v_bytes == 8192 * c.row_bytes,
                  (what + ": the room's rows are of the context's types").c_str());
            check(kv.kv_bytes_for_layer_at(0, n_ctx) == 2 * c.row_bytes * n_ctx,
                  (what + ": the layer's KV is counted in the context's types").c_str());
        }
    }
    std::filesystem::remove(path);
}

int main() {
    ggml_init_params params = { 16 * 1024 * 1024, nullptr, false };
    ggml_free(ggml_init(params));  // initializes ggml's tables

    test_codec();
    test_planner_bytes();
    test_row_list_plan();
    test_context_types_reach_the_room();

    std::printf("%s\n", n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
