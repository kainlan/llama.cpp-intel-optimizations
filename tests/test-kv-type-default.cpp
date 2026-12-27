// The KV cache types of a target context given no -ctk/-ctv, and the planner hint that has to agree with them.
// No model is loaded and no device is opened: the model is a GGUF header and the SYCL device is a stand-in.

#include "../ggml/src/ggml-backend-impl.h"
#include "arg.h"
#include "common.h"
#include "gguf.h"
#include "speculative.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int n_failed = 0;

#define CHECK(x)                                                                  \
    do {                                                                          \
        if (!(x)) {                                                               \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
            n_failed++;                                                           \
        }                                                                         \
    } while (0)

static ggml_backend_reg fake_reg(char * name) {
    ggml_backend_reg reg = {};
    reg.api_version      = GGML_BACKEND_API_VERSION;
    reg.context          = name;
    reg.iface.get_name   = [](ggml_backend_reg_t r) {
        return (const char *) r->context;
    };
    return reg;
}

static ggml_backend_device fake_gpu(ggml_backend_reg_t reg) {
    ggml_backend_device dev = {};
    dev.reg                 = reg;
    dev.iface.get_type      = [](ggml_backend_dev_t) {
        return GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    return dev;
}

struct key_u32 {
    const char * name;  // without the architecture
    uint32_t     value;
};

static std::string write_header(const char * arch, const char * tag = "", const std::vector<key_u32> & keys = {}) {
    const std::string path = std::string("test-kv-type-default-") + arch + tag + ".gguf";
    gguf_context *    ctx  = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", arch);
    for (const auto & key : keys) {
        gguf_set_val_u32(ctx, (std::string(arch) + "." + key.name).c_str(), key.value);
    }
    if (!gguf_write_to_file(ctx, path.c_str(), /* only_meta */ true)) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        exit(1);
    }
    gguf_free(ctx);
    return path;
}

struct result {
    ggml_type type_k;
    ggml_type type_v;
    uint32_t  hint;  // the KV type bits of kv_hint
};

static result resolve(common_params params) {
    const auto mparams = common_model_params_to_llama(params);
    const auto cparams = common_context_params_to_llama(params);
    return { cparams.type_k, cparams.type_v, mparams.kv_hint & (LLAMA_KV_HINT_NOT_F16 | LLAMA_KV_HINT_NVFP4) };
}

static bool is(const result & r, ggml_type k, ggml_type v) {
    const uint32_t hint = (k != GGML_TYPE_F16 || v != GGML_TYPE_F16 ? LLAMA_KV_HINT_NOT_F16 : 0) |
                          (k == GGML_TYPE_NVFP4 && v == GGML_TYPE_NVFP4 ? LLAMA_KV_HINT_NVFP4 : 0);
    return r.type_k == k && r.type_v == v && r.hint == hint;
}

static bool parse(common_params & params, std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto & arg : args) {
        argv.push_back(arg.data());
    }
    return common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_COMMON);
}

int main() {
    const ggml_type F16   = GGML_TYPE_F16;
    const ggml_type NVFP4 = GGML_TYPE_NVFP4;
    const ggml_type Q8_0  = GGML_TYPE_Q8_0;

    char name_sycl[]  = "SYCL";
    char name_other[] = "Vulkan";

    ggml_backend_reg    reg_sycl  = fake_reg(name_sycl);
    ggml_backend_reg    reg_other = fake_reg(name_other);
    ggml_backend_device dev_sycl  = fake_gpu(&reg_sycl);
    ggml_backend_device dev_other = fake_gpu(&reg_other);

    const std::string qwen4 = write_header("qwen4exp");
    const std::string llama = write_header("llama");

    common_params base;
    base.model.path = qwen4;
    base.devices    = { &dev_sycl, nullptr };

    CHECK(is(resolve(base), NVFP4, NVFP4));

    // architecture
    {
        auto p = base;

        p.model.path = llama;
        CHECK(is(resolve(p), F16, F16));
        p.model.path = "test-kv-type-default-missing.gguf";
        CHECK(is(resolve(p), F16, F16));
    }
    // a head that is not a whole number of NVFP4 blocks: the context would refuse NVFP4, so the default is F16
    {
        const struct {
            std::vector<key_u32> keys;
            ggml_type            type;
        } cases[] = {
            { { { "attention.key_length", 128 }, { "attention.value_length", 128 } }, NVFP4 },
            { { { "attention.key_length", 96 }, { "attention.value_length", 128 } },  F16   },
            { { { "attention.key_length", 128 }, { "attention.value_length", 80 } },  F16   },
            // no lengths in the file: embedding / heads, as the model loader does
            { { { "embedding_length", 2048 }, { "attention.head_count", 16 } },       NVFP4 },
            { { { "embedding_length", 1536 }, { "attention.head_count", 16 } },       F16   },
            // a length in the file goes before embedding / heads
            { { { "embedding_length", 1536 },
                { "attention.head_count", 16 },
                { "attention.key_length", 128 },
                { "attention.value_length", 128 } },
             NVFP4                                                                          },
        };

        for (const auto & c : cases) {
            auto p       = base;
            p.model.path = write_header("qwen4exp", "-head", c.keys);
            CHECK(is(resolve(p), c.type, c.type));
            p.cache_type_k = NVFP4;
            p.cache_type_v = NVFP4;
            CHECK(is(resolve(p), NVFP4, NVFP4));  // a named type is not changed
            remove(p.model.path.c_str());
        }
    }
    // backend, and a KV that does not live on the SYCL device
    {
        auto p = base;

        p.devices = { nullptr };  // -dev none
        CHECK(is(resolve(p), F16, F16));
        p.devices = { &dev_other, nullptr };
        CHECK(is(resolve(p), F16, F16));

        p = base;

        p.n_gpu_layers = 0;
        CHECK(is(resolve(p), F16, F16));

        p = base;

        p.no_kv_offload = true;
        CHECK(is(resolve(p), F16, F16));

        p = base;

        p.split_mode = LLAMA_SPLIT_MODE_TENSOR;
        CHECK(is(resolve(p), F16, F16));
    }
    // NVFP4 V needs flash attention
    {
        auto p = base;

        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        CHECK(is(resolve(p), F16, F16));
    }
    // explicit K, explicit V, both: an explicit type wins, and the other stays F16
    {
        auto p = base;

        p.cache_type_k = Q8_0;
        CHECK(is(resolve(p), Q8_0, F16));

        p = base;

        p.cache_type_v = Q8_0;
        CHECK(is(resolve(p), F16, Q8_0));

        p = base;

        p.cache_type_k = F16;
        CHECK(is(resolve(p), F16, F16));

        p = base;

        p.cache_type_k = F16;
        p.cache_type_v = F16;
        CHECK(is(resolve(p), F16, F16));

        p = base;

        p.model.path   = llama;
        p.cache_type_k = NVFP4;
        p.cache_type_v = NVFP4;
        CHECK(is(resolve(p), NVFP4, NVFP4));
    }
    // the command line tells an explicit f16 from nothing given
    {
        common_params p;
        CHECK(parse(p, { "test", "-m", qwen4, "-ctk", "f16" }));
        p.devices = { &dev_sycl, nullptr };
        CHECK(is(resolve(p), F16, F16));

        common_params q;
        CHECK(parse(q, { "test", "-m", qwen4 }));
        q.devices = { &dev_sycl, nullptr };
        CHECK(is(resolve(q), NVFP4, NVFP4));
    }
    // a draft or MTP context takes its own types, F16 unless -ctkd/-ctvd name one
    {
        auto p = base;

        CHECK(is(resolve(common_base_params_to_speculative(p)), F16, F16));
        p.speculative.draft.mparams.path = qwen4;
        CHECK(is(resolve(common_base_params_to_speculative(p)), F16, F16));
        p.speculative.draft.cache_type_k = NVFP4;
        p.speculative.draft.cache_type_v = NVFP4;
        CHECK(is(resolve(common_base_params_to_speculative(p)), NVFP4, NVFP4));
    }

    remove(qwen4.c_str());
    remove(llama.c_str());

    printf("test-kv-type-default: %s\n", n_failed == 0 ? "OK" : "FAILED");
    return n_failed == 0 ? 0 : 1;
}
