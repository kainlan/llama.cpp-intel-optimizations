// The draft-mtp default of common_spec_default_mtp_resolve(): when a Qwen4 file drafts without --spec-type.

#include "arg.h"
#include "common.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "speculative.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

static const std::vector<common_speculative_type> MTP = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };

static common_spec_default_mtp_facts applies() {
    common_spec_default_mtp_facts f;
    f.program      = LLAMA_EXAMPLE_SERVER;
    f.arch         = "qwen4exp";
    f.has_mtp_head = true;
    f.on_sycl      = true;
    return f;
}

static void test_rule() {
    using facts = common_spec_default_mtp_facts;

    struct row {
        const char *                 name;
        std::function<void(facts &)> change;
        bool                         expected;
    };

    const std::vector<row> rows = {
        { "server",      [](facts &) {},                                                  true  },
        { "cli",         [](facts & f) { f.program                = LLAMA_EXAMPLE_CLI; }, true  },
        { "bench",       [](facts & f) { f.program = LLAMA_EXAMPLE_BENCH; },              false },
        { "completion",  [](facts & f) { f.program = LLAMA_EXAMPLE_COMPLETION; },         false },
        { "speculative", [](facts & f) { f.program = LLAMA_EXAMPLE_SPECULATIVE; },        false },
        { "explicit",    [](facts & f) { f.explicit_type = true; },                       false },
        { "draft file",  [](facts & f) { f.has_draft_model = true; },                     false },
        { "embedding",   [](facts & f) { f.embedding = true; },                           false },
        { "other arch",  [](facts & f) { f.arch = "gpt-oss"; },                           false },
        { "qwen3 moe",   [](facts & f) { f.arch = "qwen3moe"; },                          false },
        { "no head",     [](facts & f) { f.has_mtp_head = false; },                       false },
        { "not on sycl", [](facts & f) { f.on_sycl = false; },                            false },
    };
    for (const auto & r : rows) {
        facts f = applies();
        r.change(f);
        const bool got = common_spec_default_mtp(f);
        if (got != r.expected) {
            fprintf(stderr, "rule '%s': expected %d, got %d\n", r.name, r.expected, got);
        }
        assert(got == r.expected);
    }
}

static void test_apply() {
    common_params_speculative spec;
    spec.draft.n_max = 9;  // not marked as the user's
    spec.draft.p_min = 0.5f;
    common_spec_default_mtp_apply(spec);
    assert(spec.types == MTP);
    assert(spec.types_defaulted);
    assert(spec.draft.n_max == COMMON_SPEC_DEFAULT_MTP_N_MAX);
    assert(spec.draft.p_min == COMMON_SPEC_DEFAULT_MTP_P_MIN);

    common_params_speculative user;
    user.draft.n_max     = 7;
    user.draft.n_max_set = true;
    user.draft.p_min     = 0.6f;
    user.draft.p_min_set = true;
    common_spec_default_mtp_apply(user);
    assert(user.draft.n_max == 7);
    assert(user.draft.p_min == 0.6f);
}

static common_params parse(std::vector<std::string> args) {
    args.insert(args.begin(), "test-spec-default");
    std::vector<char *> argv;
    for (auto & a : args) {
        argv.push_back(a.data());
    }
    common_params params;
    const bool    ok = common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER);
    assert(ok);
    return params;
}

static bool is_explicit(const common_params & params) {
    return common_spec_default_mtp_read(params, LLAMA_EXAMPLE_SERVER).explicit_type;
}

static void test_explicit() {
    assert(!is_explicit(parse({})));
    assert(is_explicit(parse({ "--spec-type", "none" })));
    assert(is_explicit(parse({ "--spec-type", "draft-mtp" })));
    assert(is_explicit(parse({ "--spec-type", "ngram-mod" })));
    assert(is_explicit(parse({ "--spec-default" })));
    assert(parse({ "--spec-draft-n-max", "5" }).speculative.draft.n_max_set);
    assert(parse({ "--spec-draft-p-min", "0.6" }).speculative.draft.p_min_set);

    // a resume from sleep reads params that already hold the default
    common_params resumed;
    common_spec_default_mtp_apply(resumed.speculative);
    assert(!is_explicit(resumed));

#ifndef _WIN32
    setenv("LLAMA_ARG_SPEC_TYPE", "none", true);
    assert(is_explicit(parse({})));
    unsetenv("LLAMA_ARG_SPEC_TYPE");
#endif
}

struct header {
    const char * arch        = "qwen4exp";
    uint32_t     nextn       = 1;
    bool         tensor      = true;
    uint16_t     split_count = 0;
};

static common_spec_default_mtp_facts read_file(const header & h) {
    const std::string path = (std::filesystem::temp_directory_path() / "test-spec-default.gguf").string();

    ggml_init_params  ip = { 1024 * 1024, nullptr, false };
    ggml_context_ptr  ctx(ggml_init(ip));
    gguf_context_ptr  gguf(gguf_init_empty());
    const std::string arch = h.arch;
    gguf_set_val_str(gguf.get(), "general.architecture", h.arch);
    gguf_set_val_u32(gguf.get(), (arch + ".block_count").c_str(), 3);
    if (h.nextn > 0) {
        gguf_set_val_u32(gguf.get(), (arch + ".nextn_predict_layers").c_str(), h.nextn);
    }
    if (h.split_count > 0) {
        gguf_set_val_u16(gguf.get(), "split.count", h.split_count);
    }
    if (h.tensor) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
        ggml_set_zero(t);
        ggml_set_name(t, "blk.2.nextn.eh_proj.weight");
        gguf_add_tensor(gguf.get(), t);
    }
    const bool written = gguf_write_to_file(gguf.get(), path.c_str(), false);
    assert(written);

    common_params params;
    params.model.path = path;
    const auto facts  = common_spec_default_mtp_read(params, LLAMA_EXAMPLE_CLI);
    std::filesystem::remove(path);
    return facts;
}

static void test_read() {
    const auto f = read_file({});
    assert(f.program == LLAMA_EXAMPLE_CLI);
    assert(f.arch == "qwen4exp");
    assert(f.has_mtp_head);
    assert(!f.explicit_type && !f.has_draft_model && !f.embedding);

    header no_key;
    no_key.nextn = 0;
    assert(!read_file(no_key).has_mtp_head);

    header stripped;  // the key without the head's weights
    stripped.tensor = false;
    assert(!read_file(stripped).has_mtp_head);

    header split      = stripped;  // the weights can be in a later file
    split.split_count = 2;
    assert(read_file(split).has_mtp_head);

    header other;
    other.arch = "llama";
    assert(read_file(other).arch == "llama");

    common_params params;
    params.embedding = true;
    assert(common_spec_default_mtp_read(params, LLAMA_EXAMPLE_SERVER).embedding);
    params.embedding    = false;
    params.pooling_type = LLAMA_POOLING_TYPE_MEAN;
    assert(common_spec_default_mtp_read(params, LLAMA_EXAMPLE_SERVER).embedding);
    params.speculative.draft.mparams.path = "draft.gguf";
    assert(common_spec_default_mtp_read(params, LLAMA_EXAMPLE_SERVER).has_draft_model);

    common_params cpu_only;
    cpu_only.n_gpu_layers = 0;
    assert(!common_spec_default_mtp_read(cpu_only, LLAMA_EXAMPLE_SERVER).on_sycl);
}

int main() {
    common_init();
    test_rule();
    test_apply();
    test_explicit();
    test_read();
    printf("OK\n");
    return 0;
}
