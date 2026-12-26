// A prompt whose last micro-batch has a few rows gives the right result (llama.cpp-g7v8). On GPT-OSS with MXFP4
// experts the full micro-batches of a prompt take the prompt route and a last micro-batch of 2 to 16 rows takes the
// decode expert route (ggml-sycl/moe-rows-decode.hpp), so one llama_decode goes from the one to the other.
//
// For tails of 2, 3, 4, 8, 12 and 16 rows the same tokens are decoded twice from an empty memory: as one batch, and as
// the full micro-batch followed by the tail one token at a time. The log has to show the tail on the route in every
// layer, down included, in the first arm.
//
// A tail row's logits need not be equal in the two arms. The router values of the arms already differ slightly before
// any expert has run for the tail (seen at layer 0; which operation does it is not known), and a row whose 4th and 5th
// experts are nearly tied can then pick another expert. So an error is judged against how much two neighbouring
// positions differ: each row's error has to be under 5 % of that distance, and the sum of a tail's errors under 1 % of
// the sum of its distances. Measured on GPT-OSS 20B at a tail of 16 rows: the largest row is at 1.42 % with the route
// on and 1.21 % with it off (GGML_SYCL_MOE_DECODE_ROWS=0), the sum at 0.27 % and 0.21 %. As a control, row i of the
// first arm judged by the same rule against row i + 1 of the second has to be refused. That the expert kernels give a
// row the bits they give it alone is not judged here: test-sycl-moe-rows-decode-device does that.
//
// It loads a model onto the GPU, so it is for the lead session, one run at a time, on a GPT-OSS MXFP4 GGUF:
//
//   source /opt/intel/oneapi/setvars.sh --force
//   ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-moe-rows-prompt-tail /models/gpt-oss-20b-mxfp4.gguf
//   echo "rc=$?"
//
// rc 0 = every tail agreed; 77 = nothing was measured (no model named, not GPT-OSS, or no SYCL GPU); 1 = a failure.

#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "test-skip.h"

#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int N_UBATCH = 32;  // the full micro-batch: above the route's row limit, so it takes the prompt route
constexpr int MAX_TAIL = 16;  // the default bound of the route

// Of a row's distance to its neighbouring position, and of the sum of a tail's distances for the sum of its errors.
constexpr double ROW_LIMIT = 0.05;
constexpr double SUM_LIMIT = 0.01;

// Gate nodes the decode route took with their down projection, by row count.
int g_route_rows[MAX_TAIL + 1];

void count_route_lines(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (std::strstr(text, "[MOE-ROUTE] decode rows") && std::strstr(text, " down=1")) {
        const char * at   = std::strstr(text, " rows=");
        const int    rows = at ? std::atoi(at + 6) : 0;
        if (rows >= 0 && rows <= MAX_TAIL) {
            g_route_rows[rows]++;
        }
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

// The SYCL backend enumerates GPUs only.
bool have_sycl_gpu() {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("SYCL");
    return reg && ggml_backend_reg_dev_count(reg) > 0;
}

// Decodes tokens[from, from + count) at those positions of sequence 0, and appends the logits of the rows from
// `logits_from` on.
bool decode(llama_context *                   ctx,
            const std::vector<llama_token> &  tokens,
            int                               from,
            int                               count,
            int                               logits_from,
            std::vector<std::vector<float>> & out) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (int i = 0; i < count; ++i) {
        const int32_t   idx = llama_batch_ext_add_token(batch, 0, tokens[from + i]);
        const llama_pos pos = from + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, pos >= logits_from);
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    if (rc != 0) {
        std::printf("FAIL: the decode of %d tokens at %d returned %d\n", count, from, rc);
        return false;
    }
    llama_synchronize(ctx);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    for (int i = 0; i < count; ++i) {
        if (from + i < logits_from) {
            continue;
        }
        const float * logits = llama_get_logits_ith(ctx, i);
        if (!logits) {
            std::printf("FAIL: no logits for position %d\n", from + i);
            return false;
        }
        out.emplace_back(logits, logits + n_vocab);
    }
    return true;
}

double nmse(const std::vector<float> & got, const std::vector<float> & reference) {
    double error = 0.0;
    double norm  = 0.0;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(reference[i]);
        error += d * d;
        norm += static_cast<double>(reference[i]) * static_cast<double>(reference[i]);
    }
    return norm > 0.0 ? error / norm : 1.0;
}

size_t argmax(const std::vector<float> & v) {
    size_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

struct row_judgement {
    double error;
    double neighbour;
    bool   ok;
};

// The one judgement of a row, for the check (`against` == `row`) and for its control (`against` == `row` + 1). The
// distance is that of position `row` to its neighbour in the one-at-a-time arm, whatever the row is judged against.
row_judgement judge_row(const std::vector<std::vector<float>> & in_one_batch,
                        const std::vector<std::vector<float>> & one_at_a_time,
                        int                                     row,
                        int                                     against) {
    const double error     = nmse(in_one_batch[row], one_at_a_time[against]);
    const double neighbour = nmse(one_at_a_time[row], one_at_a_time[row == 0 ? 1 : row - 1]);
    return { error, neighbour, error < ROW_LIMIT * neighbour };
}

// The tail's rows in both arms, at least two of them. Returns the number of failures.
int judge_tail(const std::vector<std::vector<float>> & in_one_batch,
               const std::vector<std::vector<float>> & one_at_a_time) {
    const int tail          = static_cast<int>(one_at_a_time.size());
    int       failures      = 0;
    double    sum_error     = 0.0;
    double    sum_neighbour = 0.0;
    for (int i = 0; i < tail; ++i) {
        const row_judgement row = judge_row(in_one_batch, one_at_a_time, i, i);
        std::printf(
            "%s: tail of %d rows, row %d: error %.3g, neighbouring positions %.3g, ratio %.3g %% (limit %g %%), "
            "top token %zu against %zu\n",
            row.ok ? "OK" : "FAIL", tail, i, row.error, row.neighbour, 100.0 * row.error / row.neighbour,
            100.0 * ROW_LIMIT, argmax(in_one_batch[i]), argmax(one_at_a_time[i]));
        failures += row.ok ? 0 : 1;
        sum_error += row.error;
        sum_neighbour += row.neighbour;
    }
    const bool sum_ok = sum_error < SUM_LIMIT * sum_neighbour;
    std::printf("%s: tail of %d rows, sum: errors %.3g, neighbouring positions %.3g, ratio %.3g %% (limit %g %%)\n",
                sum_ok ? "OK" : "FAIL", tail, sum_error, sum_neighbour, 100.0 * sum_error / sum_neighbour,
                100.0 * SUM_LIMIT);
    failures += sum_ok ? 0 : 1;

    // The control: a rule that accepts the next position's row would accept a wrong result.
    int    accepted = 0;
    double closest  = 0.0;
    for (int i = 0; i + 1 < tail; ++i) {
        const row_judgement row   = judge_row(in_one_batch, one_at_a_time, i, i + 1);
        const double        ratio = row.error / row.neighbour;
        closest                   = i == 0 || ratio < closest ? ratio : closest;
        accepted += row.ok ? 1 : 0;
    }
    std::printf(
        "%s: tail of %d rows, control: %d of %d rows accepted against the next position's row, the closest at "
        "%.3g %%\n",
        accepted == 0 ? "OK" : "FAIL", tail, accepted, tail - 1, 100.0 * closest);
    failures += accepted == 0 ? 0 : 1;
    return failures;
}

// One tail width. Returns the number of failures.
int run_tail(llama_context * ctx, const std::vector<llama_token> & tokens, int tail) {
    const int                       total = N_UBATCH + tail;
    std::vector<std::vector<float>> in_one_batch;
    std::vector<std::vector<float>> one_at_a_time;

    llama_memory_clear(llama_get_memory(ctx), true);
    const int route_rows_before = g_route_rows[tail];
    if (!decode(ctx, tokens, 0, total, N_UBATCH, in_one_batch)) {
        return 1;
    }
    const int route_lines = g_route_rows[tail] - route_rows_before;

    llama_memory_clear(llama_get_memory(ctx), true);
    if (!decode(ctx, tokens, 0, N_UBATCH, N_UBATCH, one_at_a_time)) {
        return 1;
    }
    for (int i = 0; i < tail; ++i) {
        if (!decode(ctx, tokens, N_UBATCH + i, 1, N_UBATCH, one_at_a_time)) {
            return 1;
        }
    }

    int       failures = 0;
    // The 20B model fits a card with every expert, so each layer's gate node takes the route once: the full micro-batch
    // has no output rows and keeps none in the last layer.
    const int n_layer  = llama_model_n_layer(llama_get_model(ctx));
    if (route_lines != n_layer) {
        std::printf("FAIL: a tail of %d rows took the decode expert route on %d of %d layers\n", tail, route_lines,
                    n_layer);
        ++failures;
    }
    return failures + judge_tail(in_one_batch, one_at_a_time);
}

}  // namespace

int main(int argc, char ** argv) {
    // Same re-exec as the other SYCL device tests: a setenv() here is too late for libsycl's selector, and an unpinned
    // run claims the integrated GPU.
    if (!std::getenv("ONEAPI_DEVICE_SELECTOR")) {
        if (setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:1", 1) == 0) {
            execv("/proc/self/exe", argv);
        }
        std::fprintf(stderr, "warning: re-exec failed (%s); run with ONEAPI_DEVICE_SELECTOR=level_zero:1 set\n",
                     std::strerror(errno));
    }
    // Both are read once, at first use.
    setenv("GGML_SYCL_MOE_ROUTE_LOG", "1", 1);
    setenv("GGML_SYCL_MOE_DECODE_ROWS", "16", 1);

    const char * model_path = common_get_model_or_exit(argc, argv);

    llama_log_set(count_route_lines, nullptr);
    llama_backend_init();
    if (!have_sycl_gpu()) {
        std::printf("SKIP: no SYCL GPU device available\n");
        return LLAMA_TEST_EXIT_SKIP;
    }

    llama_model_params vocab_only = llama_model_default_params();
    vocab_only.vocab_only         = true;
    llama_model * probe           = llama_model_load_from_file(model_path, vocab_only);
    if (!probe) {
        std::printf("FAIL: cannot read %s\n", model_path);
        return 1;
    }
    char arch[64] = { 0 };
    llama_model_meta_val_str(probe, "general.architecture", arch, sizeof(arch));
    llama_model_free(probe);
    if (std::strcmp(arch, "gpt-oss") != 0) {
        std::printf("SKIP: the model is '%s', the route is for gpt-oss\n", arch);
        return LLAMA_TEST_EXIT_SKIP;
    }

    llama_model * model = llama_model_load_from_file(model_path, llama_model_default_params());
    if (!model) {
        std::printf("FAIL: cannot load %s\n", model_path);
        return 1;
    }
    llama_context_params params = llama_context_default_params();
    params.n_ctx                = 512;
    params.n_batch              = 512;
    params.n_ubatch             = N_UBATCH;
    llama_context * ctx         = llama_init_from_model(model, params);
    if (!ctx) {
        std::printf("FAIL: cannot create a context\n");
        llama_model_free(model);
        return 1;
    }

    const std::string text =
        "The lighthouse keeper wrote in his log every evening: the hour the lamp was lit, the direction of the wind, "
        "the ships that passed and the ones that did not answer. After forty years the books filled a whole shelf, and "
        "a reader could follow the weather of half a century by turning the pages one after another.";
    std::vector<llama_token> tokens(text.size() + 2);
    const int n_tokens = llama_tokenize(llama_model_get_vocab(model), text.c_str(), static_cast<int32_t>(text.size()),
                                        tokens.data(), static_cast<int32_t>(tokens.size()), true, false);

    int failures = 0;
    if (n_tokens < N_UBATCH + MAX_TAIL) {
        std::printf("FAIL: the text gives %d tokens, %d are needed\n", n_tokens, N_UBATCH + MAX_TAIL);
        ++failures;
    } else {
        for (const int tail : { 2, 3, 4, 8, 12, MAX_TAIL }) {
            failures += run_tail(ctx, tokens, tail);
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    if (failures > 0) {
        std::printf("FAIL: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS: a prompt with a few-row last micro-batch matches the same tokens decoded one at a time\n");
    return 0;
}
