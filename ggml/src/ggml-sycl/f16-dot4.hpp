#pragma once

// Policy of the four-term F16 dot kernel behind GGML_SYCL_F16_DOT4 (Qwen4's PLE convolution as MUL_MAT): which mode
// is on, how many output channels one GEMM takes, and the activation scratch that needs. The load planner, the
// graph-entry walk and the kernel ask these same functions (llama.cpp-u1qn). Host only.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ggml_sycl {

enum class f16_dot4_mode { off, decode, scalar, batched, capture, tiled };

struct f16_dot4_setting {
    f16_dot4_mode mode    = f16_dot4_mode::tiled;
    bool          unknown = false;  // a value that names no mode: the default applies and the caller warns
};

// The value of GGML_SYCL_F16_DOT4. Unset or empty: tiled. "0": off.
inline f16_dot4_setting f16_dot4_parse(const char * value) {
    f16_dot4_setting s;
    if (!value || !*value || std::strcmp(value, "tiled") == 0) {
        return s;
    }
    if (std::strcmp(value, "0") == 0) {
        s.mode = f16_dot4_mode::off;
    } else if (std::strcmp(value, "1") == 0) {
        s.mode = f16_dot4_mode::decode;
    } else if (std::strcmp(value, "scalar") == 0) {
        s.mode = f16_dot4_mode::scalar;
    } else if (std::strcmp(value, "batched") == 0) {
        s.mode = f16_dot4_mode::batched;
    } else if (std::strcmp(value, "capture") == 0) {
        s.mode = f16_dot4_mode::capture;
    } else {
        s.unknown = true;
    }
    return s;
}

// The process's setting, read once.
inline const f16_dot4_setting & f16_dot4_env() {
    static const f16_dot4_setting setting = f16_dot4_parse(std::getenv("GGML_SYCL_F16_DOT4"));
    return setting;
}

// The tiled mode converts the activations of more rows than this in four channel groups; at or below it, all channels
// at once.
constexpr int64_t f16_dot4_untiled_rows = 128;

// Output channels of one GEMM, for `channels` kernels over `rows` activation rows. Only Qwen4's 8192 channels tile.
inline int64_t f16_dot4_batch(f16_dot4_mode mode, int64_t channels, int64_t rows) {
    return mode == f16_dot4_mode::tiled && channels == 8192 && rows > f16_dot4_untiled_rows ? channels / 4 : channels;
}

// Bytes of f16 activation scratch per row when the op has `rows` rows: four terms per channel of one GEMM.
inline size_t f16_dot4_src1_row_bytes(f16_dot4_mode mode, int64_t channels, int64_t rows) {
    return 4 * sizeof(uint16_t) * static_cast<size_t>(f16_dot4_batch(mode, channels, rows));
}

// Whether a weight is Qwen4's PLE convolution, an F16 kernel of 4 taps multiplied as MUL_MAT, and if so the two
// activation rows the load plans for it (zone_tensor_desc::dequant_f16_src1_bytes_per_token and its head). Every route
// converts the activations into the planned src1 scratch; only the dot4 modes differ in how many channels at once.
// The file names the shape {4, channels}, which the early plan reads; the model tensor is {4, 1, channels}.
inline bool f16_dot4_conv_plan_rows(f16_dot4_mode   mode,
                                    const char *    name,
                                    bool            is_f16,
                                    const int64_t * ne,
                                    size_t *        per_token,
                                    size_t *        head) {
    if (!name || !is_f16 || ne[0] != 4 || (ne[1] > 1 && ne[2] > 1) || ne[1] * ne[2] <= 1 || ne[3] > 1 ||
        !std::strstr(name, "ple_conv1d")) {
        return false;
    }
    const int64_t channels = ne[1] * ne[2];
    *per_token             = f16_dot4_src1_row_bytes(mode, channels, f16_dot4_untiled_rows + 1);
    *head                  = f16_dot4_src1_row_bytes(mode, channels, 1);
    return true;
}

}  // namespace ggml_sycl
