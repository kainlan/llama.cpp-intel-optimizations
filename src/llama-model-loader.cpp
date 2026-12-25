#include "llama-model-loader.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
#    include "ggml-sycl.h"
#endif
#include "gguf.h"
#include "llama-hparams.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <future>
#include <regex>
#include <stdexcept>
#include <unordered_set>

static const size_t kiB = 1024;
static const size_t MiB = 1024*kiB;
static const size_t GiB = 1024*MiB;

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
struct llama_model_loader_sycl_hooks {
    ggml_backend_reg_t                                       reg                         = nullptr;
    decltype(&ggml_backend_sycl_weights_evictable)           weights_evictable           = nullptr;
    decltype(&ggml_backend_sycl_planned_target_device)        planned_target_device       = nullptr;
    decltype(&ggml_backend_sycl_host_buffer_type_for_device) host_buffer_type_for_device = nullptr;
    decltype(&ggml_backend_sycl_register_host_weight_tensor) register_host_weight        = nullptr;
    decltype(&ggml_backend_sycl_register_weight_identity)    register_identity           = nullptr;
    decltype(&ggml_backend_sycl_register_gguf_file_identity) register_file_identity      = nullptr;
    decltype(&ggml_backend_sycl_try_register_weight_usage)   try_register_usage          = nullptr;

    // design 5efe §4.3: the backing a weight is planned with, and the mapped host buffer type that serves the
    // file-backed ones in place
    decltype(&ggml_backend_sycl_planned_host_backing)          planned_host_backing          = nullptr;
    decltype(&ggml_backend_sycl_mapped_buffer_type_for_device) mapped_buffer_type_for_device = nullptr;
};

// The SYCL registry when `reg` is it and device backends are enabled, else nullptr: the one gate in front of every proc
// the loader resolves. A caller that needs a single proc, or only the gate's answer, asks this rather than building
// the whole hook table.
static ggml_backend_reg_t llama_model_loader_sycl_reg(ggml_backend_reg_t reg) {
    if (ggml_backend_device_backends_disabled() || !reg || std::strcmp(ggml_backend_reg_name(reg), "SYCL") != 0) {
        return nullptr;
    }
    return reg;
}

static ggml_backend_reg_t llama_model_loader_sycl_reg_for(ggml_backend_dev_t dev) {
    return llama_model_loader_sycl_reg(dev ? ggml_backend_dev_backend_reg(dev) : nullptr);
}

static llama_model_loader_sycl_hooks llama_model_loader_sycl_hooks_for_reg(ggml_backend_reg_t reg) {
    llama_model_loader_sycl_hooks hooks;
    hooks.reg = llama_model_loader_sycl_reg(reg);
    if (!hooks.reg) {
        return hooks;
    }
#    define LOAD_SYCL_PROC(field, name) \
        hooks.field = reinterpret_cast<decltype(hooks.field)>(ggml_backend_reg_get_proc_address(hooks.reg, name))
    LOAD_SYCL_PROC(weights_evictable, "ggml_backend_sycl_weights_evictable");
    LOAD_SYCL_PROC(planned_target_device, "ggml_backend_sycl_planned_target_device");
    LOAD_SYCL_PROC(host_buffer_type_for_device, "ggml_backend_sycl_host_buffer_type_for_device");
    LOAD_SYCL_PROC(register_host_weight, "ggml_backend_sycl_register_host_weight_tensor");
    LOAD_SYCL_PROC(register_identity, "ggml_backend_sycl_register_weight_identity");
    LOAD_SYCL_PROC(register_file_identity, "ggml_backend_sycl_register_gguf_file_identity");
    LOAD_SYCL_PROC(try_register_usage, "ggml_backend_sycl_try_register_weight_usage");
    LOAD_SYCL_PROC(planned_host_backing, "ggml_backend_sycl_planned_host_backing");
    LOAD_SYCL_PROC(mapped_buffer_type_for_device, "ggml_backend_sycl_mapped_buffer_type_for_device");
#    undef LOAD_SYCL_PROC
    return hooks;
}

static llama_model_loader_sycl_hooks llama_model_loader_sycl_hooks_for(ggml_backend_dev_t dev) {
    return llama_model_loader_sycl_hooks_for_reg(dev ? ggml_backend_dev_backend_reg(dev) : nullptr);
}
#endif

const char * llama_file_version_name(llama_fver version) {
    switch (version) {
        case GGUF_FILE_VERSION_V1: return "GGUF V1 (support until nov 2023)";
        case GGUF_FILE_VERSION_V2: return "GGUF V2";
        case GGUF_FILE_VERSION_V3: return "GGUF V3 (latest)";
    }

    return "unknown";
}

#define LLAMA_FTYPE_PREFIX "(guessed) "

const char * llama_ftype_name(llama_ftype ftype) {
    static constexpr size_t guessed_prefix_len = sizeof(LLAMA_FTYPE_PREFIX) - 1;
    const char * name;
    switch ((enum llama_ftype) (ftype & ~LLAMA_FTYPE_GUESSED)) {
        case LLAMA_FTYPE_ALL_F32:          name = LLAMA_FTYPE_PREFIX "all F32"; break;
        case LLAMA_FTYPE_MOSTLY_F16:       name = LLAMA_FTYPE_PREFIX "F16"; break;
        case LLAMA_FTYPE_MOSTLY_BF16:      name = LLAMA_FTYPE_PREFIX "BF16"; break;
        case LLAMA_FTYPE_MOSTLY_Q1_0:      name = LLAMA_FTYPE_PREFIX "Q1_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_0:      name = LLAMA_FTYPE_PREFIX "Q2_0"; break;
        case LLAMA_FTYPE_MOSTLY_F8_E4M3:   name = LLAMA_FTYPE_PREFIX "F8_E4M3"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_0:      name = LLAMA_FTYPE_PREFIX "Q4_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_1:      name = LLAMA_FTYPE_PREFIX "Q4_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_0:      name = LLAMA_FTYPE_PREFIX "Q5_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_1:      name = LLAMA_FTYPE_PREFIX "Q5_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q8_0:      name = LLAMA_FTYPE_PREFIX "Q8_0"; break;
        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: name = LLAMA_FTYPE_PREFIX "MXFP4 MoE"; break;
        case LLAMA_FTYPE_MOSTLY_NVFP4:     name = LLAMA_FTYPE_PREFIX "NVFP4"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K:      name = LLAMA_FTYPE_PREFIX "Q2_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:    name = LLAMA_FTYPE_PREFIX "Q2_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_S:    name = LLAMA_FTYPE_PREFIX "Q3_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_M:    name = LLAMA_FTYPE_PREFIX "Q3_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_L:    name = LLAMA_FTYPE_PREFIX "Q3_K - Large"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_S:    name = LLAMA_FTYPE_PREFIX "Q4_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_M:    name = LLAMA_FTYPE_PREFIX "Q4_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_S:    name = LLAMA_FTYPE_PREFIX "Q5_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_M:    name = LLAMA_FTYPE_PREFIX "Q5_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q6_K:      name = LLAMA_FTYPE_PREFIX "Q6_K"; break;
        case LLAMA_FTYPE_MOSTLY_TQ1_0:     name = LLAMA_FTYPE_PREFIX "TQ1_0 - 1.69 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_TQ2_0:     name = LLAMA_FTYPE_PREFIX "TQ2_0 - 2.06 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_PTQ1_0:    name = LLAMA_FTYPE_PREFIX "PTQ1_0 - 1.75 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS:   name = LLAMA_FTYPE_PREFIX "IQ2_XXS - 2.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:    name = LLAMA_FTYPE_PREFIX "IQ2_XS - 2.3125 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_S:     name = LLAMA_FTYPE_PREFIX "IQ2_S - 2.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_M:     name = LLAMA_FTYPE_PREFIX "IQ2_M - 2.7 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:    name = LLAMA_FTYPE_PREFIX "IQ3_XS - 3.3 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS:   name = LLAMA_FTYPE_PREFIX "IQ3_XXS - 3.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_S:     name = LLAMA_FTYPE_PREFIX "IQ1_S - 1.5625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_M:     name = LLAMA_FTYPE_PREFIX "IQ1_M - 1.75 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL:    name = LLAMA_FTYPE_PREFIX "IQ4_NL - 4.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS:    name = LLAMA_FTYPE_PREFIX "IQ4_XS - 4.25 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_S:     name = LLAMA_FTYPE_PREFIX "IQ3_S - 3.4375 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_M:     name = LLAMA_FTYPE_PREFIX "IQ3_S mix - 3.66 bpw"; break;
        default:                           name = LLAMA_FTYPE_PREFIX "unknown, may not work"; break;
    }
    return (ftype & LLAMA_FTYPE_GUESSED) ? name : name + guessed_prefix_len;
}

#undef LLAMA_FTYPE_PREFIX

// return a list of splits for a given path
// for example, given "<name>-00002-of-00004.gguf", returns list of all 4 splits
static std::vector<std::string> llama_get_list_splits(const std::string & path, const int idx, const int n_split) {
    std::vector<std::string> paths;
    std::string split_prefix;
    std::vector<char> buf(path.size() + 1, 0);

    {
        int ret = llama_split_prefix(buf.data(), buf.size(), path.c_str(), idx, n_split);
        if (!ret) {
            throw std::runtime_error(format("invalid split file name: %s", path.c_str()));
        }
        split_prefix = std::string(buf.data(), ret);
    }

    if (split_prefix.empty()) {
        throw std::runtime_error(format("invalid split file: %s", path.c_str()));
    }

    for (int idx = 0; idx < n_split; ++idx) {
        int ret = llama_split_path(buf.data(), buf.size(), split_prefix.c_str(), idx, n_split);
        paths.push_back(std::string(buf.data(), ret));
    }

    return paths;
}

namespace GGUFMeta {
    template <typename T, gguf_type gt_, T (*gfun)(const gguf_context *, const int64_t)>
    struct GKV_Base_Type {
        static constexpr gguf_type gt = gt_;

        static T getter(const gguf_context * ctx, const int kid) {
            return gfun(ctx, kid);
        }
    };

    template<typename T> struct GKV_Base;

    template<> struct GKV_Base<bool        >: GKV_Base_Type<bool,         GGUF_TYPE_BOOL,    gguf_get_val_bool> {};
    template<> struct GKV_Base<uint8_t     >: GKV_Base_Type<uint8_t,      GGUF_TYPE_UINT8,   gguf_get_val_u8  > {};
    template<> struct GKV_Base<uint16_t    >: GKV_Base_Type<uint16_t,     GGUF_TYPE_UINT16,  gguf_get_val_u16 > {};
    template<> struct GKV_Base<uint32_t    >: GKV_Base_Type<uint32_t,     GGUF_TYPE_UINT32,  gguf_get_val_u32 > {};
    template<> struct GKV_Base<uint64_t    >: GKV_Base_Type<uint64_t,     GGUF_TYPE_UINT64,  gguf_get_val_u64 > {};
    template<> struct GKV_Base<int8_t      >: GKV_Base_Type<int8_t,       GGUF_TYPE_INT8,    gguf_get_val_i8  > {};
    template<> struct GKV_Base<int16_t     >: GKV_Base_Type<int16_t,      GGUF_TYPE_INT16,   gguf_get_val_i16 > {};
    template<> struct GKV_Base<int32_t     >: GKV_Base_Type<int32_t,      GGUF_TYPE_INT32,   gguf_get_val_i32 > {};
    template<> struct GKV_Base<int64_t     >: GKV_Base_Type<int64_t,      GGUF_TYPE_INT64,   gguf_get_val_i64 > {};
    template<> struct GKV_Base<float       >: GKV_Base_Type<float,        GGUF_TYPE_FLOAT32, gguf_get_val_f32 > {};
    template<> struct GKV_Base<double      >: GKV_Base_Type<double,       GGUF_TYPE_FLOAT64, gguf_get_val_f64 > {};
    template<> struct GKV_Base<const char *>: GKV_Base_Type<const char *, GGUF_TYPE_STRING,  gguf_get_val_str > {};

    template<> struct GKV_Base<std::string> {
        static constexpr gguf_type gt = GGUF_TYPE_STRING;

        static std::string getter(const gguf_context * ctx, const int kid) {
            return gguf_get_val_str(ctx, kid);
        }
    };

    struct ArrayInfo {
        const gguf_type gt;
        const size_t length;
        const void * data;
    };

    template<> struct GKV_Base<ArrayInfo> {
        public:
        static constexpr gguf_type gt = GGUF_TYPE_ARRAY;
        static ArrayInfo getter(const gguf_context *ctx, const int k) {
            const enum gguf_type arr_type = gguf_get_arr_type(ctx, k);
            return ArrayInfo {
                arr_type,
                gguf_get_arr_n(ctx, k),
                arr_type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx, k),
            };
        }
    };

    template<typename T>
    class GKV : public GKV_Base<T> {
        GKV() = delete;

        public:
        static T get_kv(const gguf_context * ctx, const int k) {
            const enum gguf_type kt = gguf_get_kv_type(ctx, k);

            if (kt != GKV::gt) {
                throw std::runtime_error(format("key %s has wrong type %s but expected type %s",
                    gguf_get_key(ctx, k), gguf_type_name(kt), gguf_type_name(GKV::gt)));
            }
            return GKV::getter(ctx, k);
        }

        static const char * override_type_to_str(const llama_model_kv_override_type ty) {
            switch (ty) {
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:  return "bool";
                case LLAMA_KV_OVERRIDE_TYPE_INT:   return "int";
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: return "float";
                case LLAMA_KV_OVERRIDE_TYPE_STR:   return "str";
            }
            return "unknown";
        }

        static bool validate_override(const llama_model_kv_override_type expected_type, const struct llama_model_kv_override * ovrd) {
            if (!ovrd) { return false; }
            if (ovrd->tag == expected_type) {
                LLAMA_LOG_INFO("%s: Using metadata override (%5s) '%s' = ",
                    __func__, override_type_to_str(ovrd->tag), ovrd->key);
                switch (ovrd->tag) {
                    case LLAMA_KV_OVERRIDE_TYPE_BOOL:  {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_bool ? "true" : "false");
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_INT:   {
                        LLAMA_LOG_INFO("%" PRId64 "\n", ovrd->val_i64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_FLOAT: {
                        LLAMA_LOG_INFO("%.6f\n", ovrd->val_f64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_STR: {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_str);
                    } break;
                    default:
                        // Shouldn't be possible to end up here, but just in case...
                        throw std::runtime_error(
                            format("Unsupported attempt to override %s type for metadata key %s\n",
                                override_type_to_str(ovrd->tag), ovrd->key));
                }
                return true;
            }
            LLAMA_LOG_WARN("%s: Warning: Bad metadata override type for key '%s', expected %s but got %s\n",
                __func__, ovrd->key, override_type_to_str(expected_type), override_type_to_str(ovrd->tag));
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, bool>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_BOOL, ovrd)) {
                target = ovrd->val_bool;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<!std::is_same<OT, bool>::value && std::is_integral<OT>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_INT, ovrd)) {
                target = ovrd->val_i64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_floating_point<OT>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_FLOAT, ovrd)) {
                target = ovrd->val_f64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, std::string>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_STR, ovrd)) {
                target = ovrd->val_str;
                return true;
            }
            return false;
        }

        static bool set(const gguf_context * ctx, const int k, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            if (try_override<T>(target, ovrd)) {
                return true;
            }
            if (k < 0) { return false; }
            target = get_kv(ctx, k);
            return true;
        }

        static bool set(const gguf_context * ctx, const char * key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, gguf_find_key(ctx, key), target, ovrd);
        }

        static bool set(const gguf_context * ctx, const std::string & key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, key.c_str(), target, ovrd);
        }
    };
}

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(const std::string & key, T & result, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);


        result = arr_info.length;
        return true;
    }

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(enum llm_kv kid, T & result, bool required) {
        return get_arr_n(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr_n(enum llm_kv kid, uint32_t & result, bool required);
    template std::enable_if<std::is_integral<uint32_t>::value, bool>::type
    llama_model_loader::get_arr_n<uint32_t>(const std::string & key, uint32_t & result, bool required);

    template<typename T>
    bool llama_model_loader::get_arr(const std::string & key, std::vector<T> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);
            result.clear();

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result.emplace_back(value);
            }
        } else {
            result.resize(arr_info.length);
            result.assign((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length);
        }

        return true;
    }

    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_BOOL:
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if (arr_info.length > N_MAX) {
            throw std::runtime_error(format("array length %u for key %s exceeds max %u", (uint32_t) arr_info.length, key.c_str(), (uint32_t) N_MAX));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result[i] = value;
            }
        } else {
            if (arr_info.gt == GGUF_TYPE_BOOL) {
                const int8_t * values = (const int8_t *) arr_info.data;
                std::transform(values, values + arr_info.length, result.begin(), [](int8_t x) {
                    return static_cast<T>(x != 0);
                });
            } else {
                std::copy((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length, result.begin());
            }
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_arr(enum llm_kv kid, T & result, bool required) {
        return get_arr(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr<float>(const std::string & key, std::vector<float> & result, bool required);

    template bool llama_model_loader::get_arr<std::vector<std::string>>(enum llm_kv kid, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<int32_t, 512>>(enum llm_kv kid, std::array<int32_t, 512> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<float, 3>>(enum llm_kv kid, std::array<float, 3> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<int32_t>>(enum llm_kv kid, std::vector<int32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint32_t, LLAMA_MAX_LAYERS>>(enum llm_kv kid, std::array<uint32_t, LLAMA_MAX_LAYERS> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint32_t>>(enum llm_kv kid, std::vector<uint32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint64_t>>(enum llm_kv kid, std::vector<uint64_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_HEADS>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_HEADS> & result, bool required);

    template<typename T>
    bool llama_model_loader::get_key(const std::string & key, T & result, bool required) {
        auto it = kv_overrides.find(key);

        const struct llama_model_kv_override * override =
            it != kv_overrides.end() ? &it->second : nullptr;

        const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);

        if (required && !found) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }

        return found;
    }

    template<typename T>
    bool llama_model_loader::get_key(enum llm_kv kid, T & result, bool required) {
        return get_key(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_key<bool>       (enum llm_kv kid, bool & result,        bool required);
    template bool llama_model_loader::get_key<float>      (enum llm_kv kid, float & result,       bool required);
    template bool llama_model_loader::get_key<uint32_t>   (enum llm_kv kid, uint32_t & result,    bool required);
    template bool llama_model_loader::get_key<int32_t>    (enum llm_kv kid, int32_t & result,     bool required);
    template bool llama_model_loader::get_key<std::string>(enum llm_kv kid, std::string & result, bool required);

    template<>
    bool llama_model_loader::get_key(enum llm_kv kid, enum llama_pooling_type & result, bool required) {
        uint32_t tmp;
        const bool found = get_key(kid, tmp, required);
        if (found) {
            if (tmp > LLAMA_POOLING_TYPE_RANK) {
                throw std::runtime_error(format("invalid pooling type %u for key %s", tmp, llm_kv(kid).c_str()));
            }
            result = (enum llama_pooling_type) tmp;
        } else {
            result = LLAMA_POOLING_TYPE_UNSPECIFIED;
        }
        return found;
    }

    // get array of n <= N_MAX elements, or a single element repeated n times
    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        if (n > N_MAX) {
            throw std::runtime_error(format("n > N_MAX: %u > %u for key %s", n, (uint32_t) N_MAX, key.c_str()));
        }

        if (gguf_get_kv_type(metadata, kid) == GGUF_TYPE_ARRAY) {
            struct GGUFMeta::ArrayInfo arr_info =
                GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);

            if (n != arr_info.length) {
                throw std::runtime_error(format("key %s has wrong array length; expected %u, got %u", key.c_str(), n, (uint32_t) arr_info.length));
            }

            return get_arr(key, result, required);
        }

        T value;

        bool ok = get_key(key, value, required);
        if (!ok) {
            return false;
        }

        for (uint32_t i = 0; i < n; i++) {
            result[i] = value;
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required) {
        return get_key_or_arr(llm_kv(kid), result, n, required);
    }

    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required) {
        const std::string key = llm_kv(kid);

        const int id = gguf_find_key(metadata, key.c_str());

        if (id < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        // throw and error if type is an array
        if (gguf_get_kv_type(metadata, id) == GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("expected scalar, found array for key: %s", key.c_str()));
            }
            return false;
        }

        return get_key(key, result, required);
    }

    // TODO: this is not very clever - figure out something better
    template bool llama_model_loader::get_key_or_arr<std::array<int,      4>>  (enum llm_kv kid, std::array<int,      4>   & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<uint32_t, 512>>(enum llm_kv kid, std::array<uint32_t, 512> & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<float,    512>>(enum llm_kv kid, std::array<float,    512> & result, uint32_t n, bool required);


llama_model_loader::llama_model_loader(
        struct gguf_context * meta,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits,
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p)
        : metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {
    lazy.record = &lazy_record;

    int trace = 0;
    if (getenv("LLAMA_TRACE")) {
        trace = atoi(getenv("LLAMA_TRACE"));
    }

    if (param_overrides_p != nullptr) {
        for (const struct llama_model_kv_override * p = param_overrides_p; p->key[0] != 0; p++) {
            kv_overrides.insert({std::string(p->key), *p});
        }
    }

    tensor_buft_overrides = param_tensor_buft_overrides_p;

    this->use_mmap      = load_mode == LLAMA_LOAD_MODE_MMAP || load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK || load_mode == LLAMA_LOAD_MODE_AUTO;
    this->use_direct_io = load_mode == LLAMA_LOAD_MODE_DIRECT_IO;

    if (!fname.empty()) {
        // Load the main GGUF
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from %s", __func__, fname.c_str()));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        file_paths.emplace_back(fname);
        contexts.emplace_back(ctx);

        // Save tensors data offset of the main file.
        // For subsidiary files, `meta` tensor data offset must not be used,
        // so we build a unified tensors index for weights.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
        auto paths = splits;
        uint16_t n_split = 0;
        size_t n_backbone = 1;
        const std::string kv_split_no = llm_kv(LLM_KV_SPLIT_NO);
        get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);

        if (n_split > 1) {
            uint16_t idx = 0;
            get_key(kv_split_no, idx);
            if (idx != 0) {
                throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split", idx, fname.c_str()));
            }

            std::vector<char> prefix(fname.size() + 1, 0);
            if (paths.empty() || llama_split_prefix(prefix.data(), prefix.size(), fname.c_str(), idx, n_split)) {
                auto backbone = llama_get_list_splits(fname, idx, n_split);
                auto file_name = [](const std::string & path) {
                    return path.substr(path.find_last_of("/\\") + 1);
                };
                std::vector<std::string> extras;
                for (const auto & path : paths) {
                    auto it = std::find_if(backbone.begin(), backbone.end(), [&](const std::string & b) {
                        return file_name(b) == file_name(path);
                    });
                    if (it != backbone.end()) {
                        *it = path; // given path wins, splits can be in different dirs
                    } else {
                        extras.push_back(path);
                    }
                }
                paths = std::move(backbone);
                paths.insert(paths.end(), extras.begin(), extras.end());
            } else if (paths.size() != n_split) {
                throw std::runtime_error(format("invalid split count, given: %zu splits, but expected %d", paths.size(), n_split));
            }
            n_backbone = n_split;
        } else if (paths.empty()) {
            paths.push_back(fname);
        }

        if (paths.size() > UINT16_MAX) {
            throw std::runtime_error("too many model files");
        }
        const bool has_extras = paths.size() > n_backbone;

        // special case for PLE-only GGUFs: no need to follow the exact split numbering (allow flexibility)
        // ref: https://github.com/ggml-org/llama.cpp/pull/31185
        auto is_ple_only = [](const gguf_context * ctx) {
            return gguf_get_n_tensors(ctx) == 1 && std::strcmp(gguf_get_tensor_name(ctx, 0), "per_layer_token_embd.weight") == 0;
        };
        bool skip_shard_order_validation = false;
        for (size_t idx = n_backbone; idx < paths.size(); idx++) {
            struct gguf_init_params probe_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ nullptr,
            };
            gguf_context_ptr probe { gguf_init_from_file(paths[idx].c_str(), probe_params) };
            skip_shard_order_validation |= probe && is_ple_only(probe.get());
        }

        size_t n_skipped = 0;
        size_t n_backbone_files = 1;
        int n_backbone_tensors = gguf_get_n_tensors(metadata);
        for (size_t idx = 1; idx < paths.size(); idx++) {
            const char * fname_split = paths[idx].c_str();
            if (skip_shard_order_validation && idx < n_backbone) {
                FILE * f = ggml_fopen(fname_split, "rb");
                if (f == nullptr) {
                    LLAMA_LOG_INFO("%s: GGUF split %s not found, assuming it only holds the per-layer embedding table\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                fclose(f);
            }
            ctx = nullptr; // still owned by contexts, not set by gguf on failure
            struct gguf_init_params split_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ &ctx,
            };
            gguf_context_ptr ctx_gguf { gguf_init_from_file(fname_split, split_params) };
            ggml_context_ptr ctx_ptr(ctx);
            if (!ctx_gguf) {
                throw std::runtime_error(format("%s: failed to load GGUF split from %s", __func__, fname_split));
            }

            bool allow_override_tensor = false;
            if (idx < n_backbone) {
                const int kid = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str());
                if (kid < 0) {
                    throw std::runtime_error(format("missing key %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_UINT16) {
                    throw std::runtime_error(format("invalid type for %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                const uint16_t idx_gguf = gguf_get_val_u16(ctx_gguf.get(), kid);
                if (idx_gguf != idx) {
                    throw std::runtime_error(format("invalid split file idx: %d (file: %s), expected %zu", idx_gguf, fname_split, idx));
                }
                if (skip_shard_order_validation && is_ple_only(ctx_gguf.get())) {
                    LLAMA_LOG_INFO("%s: skipping GGUF split %s, per-layer embedding table given separately\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                n_backbone_tensors += gguf_get_n_tensors(ctx_gguf.get());
            } else {
                // an external PLE table replaces the one in the model, if any
                allow_override_tensor = is_ple_only(ctx_gguf.get());
                const bool numbered = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_COUNT).c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str()) >= 0;
                LLAMA_LOG_INFO("%s: appended extra GGUF shard %s%s\n", __func__, fname_split,
                    numbered ? " (declared split numbering ignored)" : "");
            }

            files.emplace_back(new llama_file(fname_split, "rb", use_direct_io));
            file_paths.emplace_back(fname_split);
            contexts.emplace_back(std::move(ctx_ptr));
            if (idx < n_backbone) {
                n_backbone_files = files.size();
            }

            // skipped splits are not in files, so idx != file index
            const uint16_t file_idx = files.size() - 1;
            for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
                const std::string tensor_name = cur->name;
                auto it = weights_map.find(tensor_name);
                if (it != weights_map.end()) {
                    // only override tensors of the model, not of another extra shard
                    if (!allow_override_tensor || it->second.idx >= n_backbone_files) {
                        throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                    }
                    LLAMA_LOG_INFO("%s: tensor '%s' overridden by %s\n", __func__, tensor_name.c_str(), fname_split);
                    n_elements -= ggml_nelements(it->second.tensor);
                    n_bytes    -= ggml_nbytes(it->second.tensor);
                    weights_map.erase(it);
                }
                n_elements += ggml_nelements(cur);
                n_bytes    += ggml_nbytes(cur);
                weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), file_idx, ctx_gguf.get(), cur));
            }
        }

        if (n_skipped > 0) {
            // the external table can only replace one tensor of the numbered set
            int declared_tensors = 0;
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors);
            if (n_skipped != 1 || n_backbone_tensors + 1 != declared_tensors) {
                throw std::runtime_error(format("incomplete model: %zu split(s) skipped, %d of %d tensors found in the split files", n_skipped, n_backbone_tensors, declared_tensors));
            }
        }
        if (n_split > 1 || has_extras) {
            int declared_tensors = gguf_get_n_tensors(metadata);
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors, n_split > 1 && !has_extras);
            if (declared_tensors != (int) weights_map.size()) {
                if (n_split > 1 && !has_extras) {
                    throw std::runtime_error(format("corrupted model: %d tensors expected but %zu found", declared_tensors, weights_map.size()));
                }
                LLAMA_LOG_INFO("%s: using %zu registered tensors instead of %d declared tensors\n", __func__, weights_map.size(), declared_tensors);
            }
        }
        if (files.size() > 1) {
            LLAMA_LOG_INFO("%s: additional %zu GGUFs metadata loaded.\n", __func__, files.size() - 1);
        }
    } else if (file != nullptr) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file_ptr(file, params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from file pointer", __func__));
        }

        // mmap places tensors at their file offsets, so an embedded GGUF must be aligned in the file too
        const size_t tensor_align = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        if (use_mmap && gguf_get_data_offset(metadata) % tensor_align != 0) {
            throw std::runtime_error(format("%s: GGUF data section at file offset %zu is not %zu byte aligned, cannot mmap",
                __func__, gguf_get_data_offset(metadata), tensor_align));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(file));
        file_paths.emplace_back();  // loaded from an open handle: no path to identify the file by
        contexts.emplace_back(ctx);

        // Save tensors data offset info of the main file.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
    } else {
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));
    }

    n_kv      = gguf_get_n_kv(metadata);
    n_tensors = weights_map.size();

    fver = (enum llama_fver) gguf_get_version(metadata);

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, fname.empty() ? "(file*)" : fname.c_str(), llama_file_version_name(fver));

    // determine file type based on the number of tensors for each quantization and print meta data
    // TODO: make optional
    {
        std::map<enum ggml_type, uint32_t> n_type;

        uint32_t n_type_max = 0;
        enum ggml_type type_max = GGML_TYPE_F32;

        for (const auto & it : weights_map) {
            const llama_tensor_weight & w = it.second;
            const ggml_tensor * tensor = w.tensor;

            enum ggml_type type = tensor->type;

            n_type[type]++;

            if (n_type_max < n_type[type]) {
                n_type_max = n_type[type];
                type_max   = type;
            }

            if (trace > 0) {
                const uint16_t sid = w.idx;
                LLAMA_LOG_INFO("%s: - tensor split %2d: %32s %-8s [ %s ] %8.2f MiB\n", __func__,
                        sid, ggml_get_name(tensor), ggml_type_name(type), llama_format_tensor_shape(tensor).c_str(),
                        ggml_nbytes(tensor)/1024.0f/1024.0f);
            }
        }

        switch (type_max) {
            case GGML_TYPE_F32:     ftype = LLAMA_FTYPE_ALL_F32;        break;
            case GGML_TYPE_F16:     ftype = LLAMA_FTYPE_MOSTLY_F16;     break;
            case GGML_TYPE_BF16:    ftype = LLAMA_FTYPE_MOSTLY_BF16;    break;
            case GGML_TYPE_Q4_0:    ftype = LLAMA_FTYPE_MOSTLY_Q4_0;    break;
            case GGML_TYPE_Q4_1:    ftype = LLAMA_FTYPE_MOSTLY_Q4_1;    break;
            case GGML_TYPE_Q5_0:    ftype = LLAMA_FTYPE_MOSTLY_Q5_0;    break;
            case GGML_TYPE_Q5_1:    ftype = LLAMA_FTYPE_MOSTLY_Q5_1;    break;
            case GGML_TYPE_Q8_0:    ftype = LLAMA_FTYPE_MOSTLY_Q8_0;    break;
            case GGML_TYPE_Q2_K:    ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;
            case GGML_TYPE_Q3_K:    ftype = LLAMA_FTYPE_MOSTLY_Q3_K_M;  break;
            case GGML_TYPE_Q4_K:    ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;  break;
            case GGML_TYPE_Q5_K:    ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;  break;
            case GGML_TYPE_Q6_K:    ftype = LLAMA_FTYPE_MOSTLY_Q6_K;    break;
            case GGML_TYPE_TQ1_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ1_0;   break;
            case GGML_TYPE_TQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ2_0;   break;
            case GGML_TYPE_PTQ1_0:  ftype = LLAMA_FTYPE_MOSTLY_PTQ1_0;  break;
            case GGML_TYPE_IQ2_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS; break;
            case GGML_TYPE_IQ2_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS;  break;
            case GGML_TYPE_IQ2_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_S;   break;
            case GGML_TYPE_IQ3_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS; break;
            case GGML_TYPE_IQ1_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_S;   break;
            case GGML_TYPE_IQ1_M:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_M;   break;
            case GGML_TYPE_IQ4_NL:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL;  break;
            case GGML_TYPE_IQ4_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS;  break;
            case GGML_TYPE_IQ3_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_S;   break;
            case GGML_TYPE_NVFP4:   ftype = LLAMA_FTYPE_MOSTLY_NVFP4;   break;
            case GGML_TYPE_Q1_0:    ftype = LLAMA_FTYPE_MOSTLY_Q1_0;    break;
            case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;
            case GGML_TYPE_F8_E4M3: ftype = LLAMA_FTYPE_MOSTLY_F8_E4M3; break;
            default:
                {
                    LLAMA_LOG_WARN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
                    ftype = LLAMA_FTYPE_ALL_F32;
                } break;
        }

        // this is a way to mark that we have "guessed" the file type
        ftype = (llama_ftype) (ftype | LLAMA_FTYPE_GUESSED);

        {
            uint32_t ftype_val = 0;
            if (get_key(LLM_KV_GENERAL_FILE_TYPE, ftype_val, false)) {
                ftype = (llama_ftype) ftype_val;
            }
        }

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", __func__);

        for (int i = 0; i < n_kv; i++) {
            const char * name           = gguf_get_key(metadata, i);
            const enum gguf_type type   = gguf_get_kv_type(metadata, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(metadata, i)), gguf_get_arr_n(metadata, i))
                : gguf_type_name(type);

            const size_t MAX_VALUE_LEN = 40;
            std::string value          = gguf_kv_to_str(metadata, i, MAX_VALUE_LEN);
            if (value.size() > MAX_VALUE_LEN) {
                value = format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str());
            }
            replace_all(value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), value.c_str());
        }

        // print type counts
        for (auto & kv : n_type) {
            if (kv.second == 0) {
                continue;
            }

            LLAMA_LOG_INFO("%s: - type %4s: %4d tensors\n", __func__, ggml_type_name(kv.first), kv.second);
        }
    }

    if (this->use_mmap && !llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not supported on this platform\n", __func__);
        this->use_mmap = false;
    }

    this->check_tensors = check_tensors;
    this->no_alloc = no_alloc;
    this->load_mtp = load_mtp;
}

std::string llama_model_loader::get_arch_name() const {
    return arch_name;
}

enum llm_arch llama_model_loader::get_arch() const {
    return llm_kv.arch;
}

const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    auto pos = weights_map.find(name);
    if (pos != weights_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    if (!weight) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return *weight;
}

struct ggml_tensor * llama_model_loader::get_tensor_meta(const char * name) const {
    const auto * weight = get_weight(name);
    if (!weight) {
        return nullptr;
    }
    return weight->tensor;
}

struct ggml_tensor * llama_model_loader::require_tensor_meta(const std::string & name) const {
    struct ggml_tensor * tensor = get_tensor_meta(name.c_str());
    if (!tensor) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }
    return tensor;
}

const struct ggml_tensor * llama_model_loader::check_tensor_dims(
        const std::string & name,
        const std::vector<int64_t> & ne,
        bool required,
        bool allow_reshape) const {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());

    if (cur == NULL) {
        if (!required) {
            return NULL;
        }
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }

    bool is_ok = true;

    if (allow_reshape) {
        // check total number of elements only
        const int64_t ncur = ggml_nelements(cur);
        int64_t nexp = 1;
        for (size_t i = 0; i < ne.size(); ++i) {
            nexp *= ne[i];
        }
        if (ncur != nexp) {
            is_ok = false;
        }
    } else {
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            if ((i < ne.size() && ne[i] != cur->ne[i]) || (i >= ne.size() && cur->ne[i] != 1)) {
                is_ok = false;
                break;
            }
        }
    }

    if (!is_ok) {
        throw std::runtime_error(
                format("%s: tensor '%s' has wrong shape; expected %s, got %s",
                    __func__, name.c_str(),
                    llama_format_tensor_shape(ne).c_str(),
                    llama_format_tensor_shape(cur).c_str()));
    }

    return cur;
}

// checks if the weight tensor can be used with the specified buffer type and device
static bool weight_buft_supported(const llama_hparams & hparams, ggml_tensor * w, const ggml_tensor * scale_meta, ggml_op op, ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev) {
    GGML_ASSERT(w != nullptr);

    if (op == GGML_OP_NONE) {
        return true;
    }

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    const auto sycl_hooks = llama_model_loader_sycl_hooks_for(dev);
    if (sycl_hooks.reg && sycl_hooks.weights_evictable && sycl_hooks.host_buffer_type_for_device &&
        sycl_hooks.weights_evictable()) {
        ggml_backend_buffer_type_t host_buft = sycl_hooks.host_buffer_type_for_device(dev);
        if (host_buft && buft == host_buft) {
            return true;
        }
        // the mapped host buffer type holds the same weights, in place in the file's mapping (design 5efe §4.3)
        ggml_backend_buffer_type_t mapped_buft =
            sycl_hooks.mapped_buffer_type_for_device ? sycl_hooks.mapped_buffer_type_for_device(dev) : nullptr;
        if (mapped_buft && buft == mapped_buft) {
            return true;
        }
    }
#endif

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (!ctx_ptr) {
        throw std::runtime_error(format("failed to create ggml context"));
    }
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * op_tensor = nullptr;

    switch (op) {
        case GGML_OP_GET_ROWS:
            {
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_get_rows(ctx, w, b);
            } break;
        case GGML_OP_SET_ROWS:
            {
                // w holds the row indices (e.g. d2t)
                ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                op_tensor = ggml_set_rows(ctx, a, b, w);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], 512, w->ne[2], w->ne[3]);
                ggml_tensor * s = scale_meta ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, scale_meta->ne) : nullptr;
                op_tensor = ggml_mul_mat_ext(ctx, w, b, s, nullptr);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                // Used for either MoE expert routing or embedded adapter routing
                const int n_ids_used = hparams.router_layer >= 0 ? 1 : hparams.n_expert_used_max();
                GGML_ASSERT(n_ids_used > 0);
                ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_ids_used, 512);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids_used, 512);
                ggml_tensor * s = scale_meta ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, scale_meta->ne) : nullptr;
                op_tensor = ggml_mul_mat_id_ext(ctx, w, b, ids, s, nullptr);
            } break;
        case GGML_OP_ADD:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_add(ctx, a, w);
            } break;
        case GGML_OP_ADD_ID:
            {
                const int n_expert_used = hparams.n_expert_used_max();
                GGML_ASSERT(n_expert_used > 0);
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_expert_used, 512);
                ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, 512);
                op_tensor = ggml_add_id(ctx, a, w, c);
            } break;
        case GGML_OP_MUL:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_mul(ctx, a, w);
            } break;
        case GGML_OP_DIV:
            {
                ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, w->ne[0]);
                op_tensor = ggml_div(ctx, a, w);
            } break;
        case GGML_OP_ROPE:
            {
                const int n_embd_head = hparams.n_embd_head_v();
                const int n_head = hparams.n_head();
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_head, n_head, 512);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_rope_ext(
                    ctx, a, b, w,
                    0, 0, 0, 0, 0,
                    0, 0, 0, 0
                );

            } break;
        case GGML_OP_SSM_CONV:
            {
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * conv_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0] - 1 + n_seq_tokens, w->ne[1], n_seqs);
                op_tensor = ggml_ssm_conv(ctx, conv_x, w);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                // w is ssm_a, which is used to distinguish Mamba-1 and Mamba-2
                const int64_t d_state      = w->ne[0] == 1 ? hparams.ssm_d_state : w->ne[0];
                const int64_t n_head       = w->ne[1];
                const int64_t head_dim     = hparams.ssm_d_inner / n_head;
                const int64_t n_group      = hparams.ssm_n_group ? hparams.ssm_n_group : 1;
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, n_seqs);
                ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * dt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * B   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * C   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                op_tensor = ggml_ssm_scan(ctx, s, x, dt, w, B, C, ids, /*K=*/1);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                // FIXME
                const int64_t S = 123;
                const int64_t H = 123;
                const int64_t n_tokens = 123;
                const int64_t n_seqs = 123;
                ggml_tensor  * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * tf = w;
                ggml_tensor  * td = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, n_seqs, S, H);
                op_tensor = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, state);
            } break;
        case GGML_OP_IM2COL:
            {
                const int n_embd_inp = hparams.n_embd_inp();
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd_inp, w->ne[1], 1, 1);
                op_tensor = ggml_im2col(ctx, w, b, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            } break;
        case GGML_OP_SCALE:
            {
                op_tensor = ggml_scale(ctx, w, 1.0f);
            } break;
        default:
            GGML_ABORT("%s: missing test for op %s for tensor %s", __func__, ggml_op_name(op), w->name);
    }

    // create a temporary dummy buffer for the weight so that supports_op can check the buffer type
    GGML_ASSERT(w->buffer == nullptr);
    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);
    ggml_backend_buffer_free(w->buffer);
    w->buffer = nullptr;

    return op_supported;
}

// Whether `buft` is a SYCL device's mapped host buffer type (design 5efe §4.3). A list walk binds it only for a weight
// the plan backs FILE_MAPPED, never because it heads buft_list_cpu on a load that maps files. The walks ask this per
// list entry per tensor, so it resolves the one proc it needs rather than the whole hook table.
static bool buft_is_sycl_mapped(ggml_backend_buffer_type_t buft) {
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    ggml_backend_reg_t reg = llama_model_loader_sycl_reg_for(dev);
    if (!reg) {
        return false;
    }
    const auto mapped_for_device = reinterpret_cast<decltype(&ggml_backend_sycl_mapped_buffer_type_for_device)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_mapped_buffer_type_for_device"));
    return mapped_for_device && buft == mapped_for_device(dev);
#else
    GGML_UNUSED(buft);
    return false;
#endif
}

// find the first buffer type in the list that can use the tensor (and its weight scale, scale_meta, when it has
// one). planned_file_mapped is the plan's answer for this weight, which create_tensor asks once (design 5efe §4.3).
static ggml_backend_buffer_type_t select_weight_buft(const llama_hparams & hparams,
                                                     ggml_tensor *         tensor,
                                                     const ggml_tensor *   scale_meta,
                                                     ggml_op               op,
                                                     const buft_list_t *   buft_list,
                                                     bool                  prefer_host_weights,
                                                     bool                  planned_file_mapped) {
    GGML_ASSERT(!buft_list->empty());
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    if (prefer_host_weights) {
        ggml_backend_dev_t dev = buft_list->front().first;
        const auto         sycl_hooks = llama_model_loader_sycl_hooks_for(dev);
        // A load that maps files binds the mapped host buffer type for every weight the plan backs FILE_MAPPED
        // (design 5efe §4.3, the select_weight_buft row); any other backing keeps SYCL_Host as before.
        if (planned_file_mapped && sycl_hooks.reg && sycl_hooks.mapped_buffer_type_for_device) {
            ggml_backend_buffer_type_t mapped_buft = sycl_hooks.mapped_buffer_type_for_device(dev);
            if (mapped_buft && weight_buft_supported(hparams, tensor, scale_meta, op, mapped_buft, dev)) {
                return mapped_buft;
            }
        }
        if (sycl_hooks.reg && sycl_hooks.host_buffer_type_for_device) {
            ggml_backend_buffer_type_t host_buft = sycl_hooks.host_buffer_type_for_device(dev);
            if (host_buft && ggml_backend_buft_is_host(host_buft) &&
                weight_buft_supported(hparams, tensor, scale_meta, op, host_buft, dev)) {
                return host_buft;
            }
        }

        for (const auto & cur : *buft_list) {
            ggml_backend_dev_t         cur_dev  = cur.first;
            ggml_backend_buffer_type_t cur_buft = cur.second;
            if (!ggml_backend_buft_is_host(cur_buft)) {
                continue;
            }
            if (!planned_file_mapped && buft_is_sycl_mapped(cur_buft)) {
                continue;
            }
            if (weight_buft_supported(hparams, tensor, scale_meta, op, cur_buft, cur_dev)) {
                return cur_buft;
            }
        }
    }
#else
    GGML_UNUSED(prefer_host_weights);
    GGML_UNUSED(planned_file_mapped);
#endif

    for (const auto & cur : *buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (!planned_file_mapped && buft_is_sycl_mapped(cur_buft)) {
            continue;
        }
        if (weight_buft_supported(hparams, tensor, scale_meta, op, cur_buft, cur_dev)) {
            return cur_buft;
        }
    }

    return nullptr;
}

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
// llama.cpp-ir18. Pick the best buffer type in `buft_list` that is OWNED BY THE CPU
// BACKEND, skipping the host buffer types that other backends expose.
//
// The distinction the caller needs is NOT ggml_backend_buft_is_host(): SYCL_Host is
// host memory too, which is exactly why `-ot <pat>=CPU` silently resolves to it (see
// the llama.cpp-lufn counter below). Host-ness says where the bytes live; the owning
// DEVICE says who materializes and repacks them. Only the CPU device's extra buffer
// types repack a weight into the AVX layout its kernels want, and make_cpu_buft_list()
// orders those extras ahead of the plain CPU buft, so a first-match walk here yields
// CPU_REPACK when one applies and plain CPU otherwise.
//
// GGML_SYCL_HOST_WEIGHT_LAYOUT selects among three behaviours so that a correctness
// failure can be attributed to the right one of them without rebuilding:
//   "cpu"   (default) -- first supporting CPU-device buft, i.e. CPU_REPACK where it
//                        applies. This is the layout the CPU kernels want.
//   "plain" -- last supporting CPU-device buft, i.e. the un-repacked plain CPU buft.
//              Still CPU-device-owned, so it isolates the REPACK from the OWNERSHIP.
//   "off"   -- do not intervene at all; the planner's host intent is served by
//              SYCL_Host exactly as it was before llama.cpp-ir18. The control arm.
enum llama_host_weight_layout {
    LLAMA_HOST_WEIGHT_LAYOUT_OFF,
    LLAMA_HOST_WEIGHT_LAYOUT_PLAIN,
    LLAMA_HOST_WEIGHT_LAYOUT_CPU,
};

static llama_host_weight_layout host_weight_layout() {
    static const llama_host_weight_layout cached = []() {
        const char * v = getenv("GGML_SYCL_HOST_WEIGHT_LAYOUT");
        if (v == nullptr) {
            return LLAMA_HOST_WEIGHT_LAYOUT_CPU;
        }
        if (strcmp(v, "off") == 0 || strcmp(v, "0") == 0) {
            return LLAMA_HOST_WEIGHT_LAYOUT_OFF;
        }
        if (strcmp(v, "plain") == 0) {
            return LLAMA_HOST_WEIGHT_LAYOUT_PLAIN;
        }
        return LLAMA_HOST_WEIGHT_LAYOUT_CPU;
    }();
    return cached;
}

static ggml_backend_buffer_type_t select_weight_buft_cpu_owned(const llama_hparams & hparams,
                                                               ggml_tensor *         tensor,
                                                               const ggml_tensor *   scale_meta,
                                                               ggml_op               op,
                                                               const buft_list_t *   buft_list,
                                                               bool                  prefer_extras) {
    ggml_backend_buffer_type_t last = nullptr;
    for (const auto & cur : *buft_list) {
        ggml_backend_dev_t         cur_dev  = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (cur_dev == nullptr || ggml_backend_dev_type(cur_dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        if (!weight_buft_supported(hparams, tensor, scale_meta, op, cur_buft, cur_dev)) {
            continue;
        }
        if (prefer_extras) {
            return cur_buft;
        }
        // make_cpu_buft_list() orders the repacking extras ahead of the plain CPU
        // buft, so the LAST supporting CPU-device entry is the un-repacked one.
        last = cur_buft;
    }
    return last;
}
#endif

uint8_t llama_model_loader::host_weight_layout_sycl() {
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    switch (host_weight_layout()) {
        case LLAMA_HOST_WEIGHT_LAYOUT_CPU:
            return GGML_SYCL_HOST_WEIGHT_LAYOUT_CPU;
        case LLAMA_HOST_WEIGHT_LAYOUT_PLAIN:
            return GGML_SYCL_HOST_WEIGHT_LAYOUT_PLAIN;
        case LLAMA_HOST_WEIGHT_LAYOUT_OFF:
            return GGML_SYCL_HOST_WEIGHT_LAYOUT_OFF;
    }
    return GGML_SYCL_HOST_WEIGHT_LAYOUT_OFF;
#else
    // No SYCL planner reads the layout in this build; 0 (off) is the value a zeroed inventory carries.
    return 0;
#endif
}

ggml_backend_buffer_type_t llama_model_loader::lazy_read::buft() {
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error("no CPU backend found");
    }
    return ggml_backend_dev_buffer_type(cpu_dev);
}

bool llama_lazy_eligible(enum llama_lazy_mode mode, size_t nbytes, bool mmap_supported) {
    if (!mmap_supported) {
        return false;
    }

    switch (mode) {
        case LLAMA_LAZY_MODE_OFF:
            return false;
        case LLAMA_LAZY_MODE_AUTO:
            // do not lazy-read small tensors, it has significant overhead and is not worth it
            return nbytes > 4ull * 1024 * 1024 * 1024;
        case LLAMA_LAZY_MODE_ON:
            return true;
    }

    // a mode outside the enum fails closed: never eligible (it used to fall to
    // AUTO's size floor before the predicate was extracted)
    return false;
}

bool llama_model_loader::lazy_read::add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w) {
    GGML_UNUSED(t);

    // the caller ran the drift check first, so the tensor has a row; deferral() aborts on one that does not
    GGML_ASSERT(record != nullptr);
    if (record->deferral(name) != LLAMA_LAZY_DEFERRAL_LAZY_READ) {
        return false;
    }

    if (w) {
        tensors.insert(name);
    }

    return true;
}

struct ggml_tensor * llama_model_loader::create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    // set below, before buft_for_tensor() runs
    bool is_lazy = false;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        const ctx_key key { buft, is_lazy };

        auto it = ctx_map.find(key);
        if (it == ctx_map.end()) {
            // one ggml context per buffer type
            int max_n_tensors = n_tensors;
            max_n_tensors += 1;                   // duplicated output tensor
            max_n_tensors += hparams.n_layer()*2; // duplicated rope freq tensors
            if (files.empty()) {
                max_n_tensors += hparams.n_layer()*256; // this should be well above what any model actually uses
            }
            const size_t ctx_size = ggml_tensor_overhead()*max_n_tensors;

            ggml_init_params params = {
                /*.mem_size   =*/ ctx_size,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error(format("failed to create ggml context"));
            }

            ctx_map.emplace(key, ctx);

            return ctx;
        }
        return it->second.get();
    };

    ggml_backend_dev_t         selected_final_dev  = nullptr;
    ggml_backend_buffer_type_t selected_final_buft = nullptr;
    // The device whose buft_list this tensor was selected FROM -- the SYCL device for any
    // offloaded layer. selected_final_dev is where it LANDED, which is the CPU device once
    // a planner-host dense weight is given a CPU-owned buft, and resolving the SYCL hooks
    // from that is what drops those tensors out of the published plan. Placement decides
    // the executor; it does not move who owns the placement plan.
    ggml_backend_dev_t         selected_layer_dev  = nullptr;
    llm_tensor                 selected_tn_tensor  = tn.tensor;
    bool               selected_bias      = false;

    auto buft_for_tensor = [&](ggml_tensor * t_meta) -> ggml_backend_buffer_type_t {
        if (!t_meta) {
            if (flags & TENSOR_NOT_REQUIRED) {
                return nullptr;
            }
            throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
        }

        // some models use the token embedding tensor as the output, but since these are used in different layers and with different ops
        // the tensor is duplicated
        // to handle this, we check if the tensor is duplicated, and if so, we assume that it is being loaded as the output tensor
        llm_tensor tn_tensor = tn.tensor;
        if (tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & TENSOR_DUPLICATED)) {
            tn_tensor = LLM_TENSOR_OUTPUT;
        } else if (tn.tensor == LLM_TENSOR_OUTPUT && (flags & TENSOR_DUPLICATED)) {
            // The mirror of the case above: codeshell reuses output.weight AS the token
            // embedding when the GGUF omits token_embd.weight (src/models/codeshell.cpp:15-19).
            // The op must follow the USE, not the name -- llama-arch.cpp maps TOKEN_EMBD to
            // GGML_OP_GET_ROWS and OUTPUT to GGML_OP_MUL_MAT, so probed as MUL_MAT a
            // repacking CPU buft accepts it and reorders blocks at set_tensor that GET_ROWS
            // then reads unreordered.
            tn_tensor = LLM_TENSOR_TOKEN_EMBD;
        }

        llm_tensor_info info;
        try {
            info = llm_tensor_info_for(tn_tensor);
        } catch (const std::out_of_range & e) {
            throw std::runtime_error(format("missing tensor info mapping for %s", tn.str().c_str()));
        }

        // skip unused tensors
        if (info.op == GGML_OP_NONE || (flags & TENSOR_SKIP)) {
            const size_t nbytes = ggml_nbytes(t_meta);
            LLAMA_LOG_WARN("model has unused tensor %s (size = %zu bytes) -- ignoring\n", tn.str().c_str(), nbytes);

            size_data -= nbytes;
            n_created++;

            return nullptr;
        }

        const bool is_matmul = info.op == GGML_OP_MUL_MAT || info.op == GGML_OP_MUL_MAT_ID;
        const bool is_matmul_weight = is_matmul && tn.suffix != nullptr && strcmp(tn.suffix, "weight") == 0 && !(flags & TENSOR_NO_SCALE);
        const bool is_matmul_scale  = is_matmul && tn.suffix != nullptr &&
            (strcmp(tn.suffix, "scale") == 0 || strcmp(tn.suffix, "input_scale") == 0);

        if ((flags & TENSOR_NO_SCALE) && ggml_needs_scale(t_meta->type)) {
            throw std::runtime_error(format("tensor '%s' takes no weight scale, so type %s is not supported; re-convert the model",
                tn.str().c_str(), ggml_type_name(t_meta->type)));
        }

        // the scale is a source of the matmul, so it goes where the weight is
        if (is_matmul_scale) {
            const auto it = matmul_weight_bufts.find(LLM_TN_IMPL(tn.arch, tn.tensor, "weight", tn.bid, tn.xid).str());
            if (it != matmul_weight_bufts.end()) {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(it->second);
                // CPU extra buffers (repack, AMX, KleidiAI) only hold the layouts of their weights
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(it->second)) {
                    return ggml_backend_dev_buffer_type(dev);
                }
                return it->second;
            }
        }

        // tensors with "bias" suffix are always used with GGML_OP_ADD or GGML_OP_ADD_ID;
        // embedded-adapter ".lora_a"/".lora_b" tensors are always used with GGML_OP_MUL_MAT_ID
        ggml_op op;
        if (tn.suffix != nullptr && strcmp(tn.suffix, "bias") == 0) {
            op = info.op == GGML_OP_MUL_MAT_ID ? GGML_OP_ADD_ID : GGML_OP_ADD;
        } else if (is_matmul_scale) {
            // scale without a weight
            op = GGML_OP_MUL;
        } else if (hparams.router_layer >= 0 && tn.suffix != nullptr &&
                (strcmp(tn.suffix, "lora_a") == 0 || strcmp(tn.suffix, "lora_b") == 0)) {
            op = GGML_OP_MUL_MAT_ID;
        } else {
            op = info.op;
        }

        // sanity checks
        if (info.layer == LLM_TENSOR_LAYER_INPUT || info.layer == LLM_TENSOR_LAYER_OUTPUT) {
            if (tn.bid != -1) {
                GGML_ABORT("input/output layer tensor %s used with a layer number", tn.str().c_str());
            }
        } else {
            if (tn.bid == -1) {
                GGML_ABORT("repeating layer tensor %s used without a layer number", tn.str().c_str());
            }
        }

        const ggml_tensor * scale_meta = nullptr;
        ggml_tensor user_scale_meta = {};
        if (is_matmul_weight && (op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID)) {
            const std::string scale_name = LLM_TN_IMPL(tn.arch, tn.tensor, "scale", tn.bid, tn.xid).str();
            scale_meta = get_tensor_meta(scale_name.c_str());
            if (!scale_meta && files.empty()) {
                const int64_t tid = gguf_find_tensor(metadata, scale_name.c_str());
                if (tid != -1) {
                    user_scale_meta.type = gguf_get_tensor_type(metadata, tid);
                    memcpy(user_scale_meta.ne, gguf_get_tensor_ne(metadata, tid), sizeof(user_scale_meta.ne));
                    scale_meta = &user_scale_meta;
                }
            }
            if (!scale_meta && ggml_needs_scale(t_meta->type)) {
                throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing; re-convert the model",
                    tn.str().c_str(), ggml_type_name(t_meta->type), scale_name.c_str()));
            }
            if (scale_meta && op == GGML_OP_MUL_MAT && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[1])) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar or have one value per output channel", scale_name.c_str()));
            }
            if (scale_meta && op == GGML_OP_MUL_MAT_ID && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[2]) &&
                    !(scale_meta->ne[0] == t_meta->ne[1] && scale_meta->ne[1] == t_meta->ne[2] && scale_meta->ne[2] == 1 && scale_meta->ne[3] == 1)) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar, per expert or per output channel and expert", scale_name.c_str()));
            }
        }

        if (is_lazy) {
            if (is_matmul_weight) {
                matmul_weight_bufts[tn.str()] = lazy_read::buft();
            }
            return lazy_read::buft();
        }

        // select the buffer type for this tensor
        const buft_list_t * buft_list;
        switch (info.layer) {
            case LLM_TENSOR_LAYER_INPUT:
                buft_list = buft_list_input;
                break;
            case LLM_TENSOR_LAYER_OUTPUT:
                buft_list = buft_list_output;
                break;
            case LLM_TENSOR_LAYER_REPEATING:
                GGML_ASSERT(buft_list_layer != nullptr);
                buft_list = buft_list_layer;
                break;
            default:
                GGML_ABORT("invalid layer %d for tensor %s", info.layer, tn.str().c_str());
        }

        ggml_backend_dev_t layer_dev = buft_list->front().first;
        selected_layer_dev           = layer_dev;
        selected_tn_tensor           = tn_tensor;
        // upstream b10630 folded the old `bool bias` local into the op
        // selection chain above; recompute the same predicate here for the
        // fork's capture (Phase C merge).
        selected_bias                = tn.suffix != nullptr && strcmp(tn.suffix, "bias") == 0;

        bool prefer_host_weights = false;
        // The plan's backing for this weight, asked once: select_weight_buft, the layout block below and
        // weight_maps_files read this answer (design 5efe §4.3). No staged plan answers PINNED.
        bool planned_file_mapped = false;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        const auto layer_sycl_hooks = llama_model_loader_sycl_hooks_for(layer_dev);
        if (layer_sycl_hooks.reg && layer_sycl_hooks.weights_evictable) {
            prefer_host_weights = layer_sycl_hooks.weights_evictable();
        }
        ggml_sycl_host_backing planned_backing = GGML_SYCL_HOST_BACKING_PINNED;
        if (layer_sycl_hooks.reg && layer_sycl_hooks.planned_host_backing) {
            planned_backing = layer_sycl_hooks.planned_host_backing(tn.str().c_str());
        }
        planned_file_mapped = planned_backing == GGML_SYCL_HOST_BACKING_FILE_MAPPED;
#endif

        ggml_backend_buffer_type_t buft = nullptr;

        // check overrides
        if (tensor_buft_overrides) {
            std::string tensor_name = tn.str();
            for (const auto * overrides = tensor_buft_overrides; overrides->pattern != nullptr; ++overrides) {
                std::regex pattern(overrides->pattern);
                if (std::regex_search(tensor_name, pattern)) {
                    if (overrides->buft == ggml_backend_cpu_buffer_type()) {
                        // when overriding to a CPU buffer, consider the extra buffer types
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
                        // An overridden weight's host buffer type comes from the plan's backing like every other
                        // weight's (design 5efe §4.3): CPU_OWNED binds a CPU-owned buffer type as the layout block
                        // below does, and select_weight_buft binds SYCL_Mapped for FILE_MAPPED only, never by its place
                        // at the head of buft_list_cpu. The plan answers every weight of a load that maps files: a
                        // device-planned weight's backing is FILE_MAPPED, its staging source (§4.4), so it keeps the
                        // mapping it is staged from rather than a pinned copy the plan never charged.
                        if (planned_backing == GGML_SYCL_HOST_BACKING_CPU_OWNED) {
                            buft = select_weight_buft_cpu_owned(hparams, t_meta, scale_meta, op, buft_list_cpu,
                                                                host_weight_layout() == LLAMA_HOST_WEIGHT_LAYOUT_CPU);
                        }
#endif
                        if (!buft) {
                            buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list_cpu, false,
                                                      planned_file_mapped);
                        }
                        // llama.cpp-lufn: honour it or say so. buft_list_cpu leads with the
                        // GPU's host buffer type, so this resolves to SYCL_Host for every op
                        // the SYCL device accepts and the request is silently not honoured.
                        // Ask which DEVICE owns the result -- not ggml_backend_buft_is_host(),
                        // which is true of SYCL_Host too and would report every downgrade as a
                        // success. Placement itself is left alone (owner decision: loud refusal
                        // only); this only makes the no-op visible.
                        if (buft) {
                            ggml_backend_dev_t ovr_dev = ggml_backend_buft_get_device(buft);
                            if (ovr_dev == nullptr ||
                                ggml_backend_dev_type(ovr_dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                                if (n_cpu_override_downgraded == 0) {
                                    first_cpu_override_downgraded_name = tensor_name;
                                    first_cpu_override_downgraded_buft = buft;
                                }
                                n_cpu_override_downgraded++;
                                cpu_override_downgraded_bytes += ggml_nbytes(t_meta);
                            }
                        }
                        if (weight_maps_files(buft, planned_file_mapped)) {
                            static std::once_flag once;
                            std::call_once(once, [] {
                                LLAMA_LOG_WARN("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance\n");
                            });
                        }
                    } else {
                        buft = overrides->buft;
                    }

                    LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
                            tensor_name.c_str(),
                            ggml_nbytes(t_meta) / 1024 / 1024, ggml_type_name(t_meta->type),
                            buft ? ggml_backend_buft_name(buft) : "none");
                    break;
                }
            }
        }

        // llama.cpp-ir18: LAYOUT FOLLOWS RESIDENCY for planner-host dense weights.
        //
        // The SYCL placement plan is computed BEFORE create_tensor (llama-model.cpp's
        // "SYCL early placement plan ... (computed pre-create_tensor)"), so by the time
        // we choose a buffer type the planner has already decided which dense weights
        // live on the host -- and ggml_backend_sched then executes those layers on the
        // CPU backend, measured, without any further prompting. What was missing is the
        // companion half of the owner ruling: a weight the CPU executes must be
        // materialized in the CPU's layout. Left in SYCL_Host it is laid out for the
        // GPU and ggml-cpu reads it through generic type traits; handed to the CPU
        // device's repacking buft it arrives in the AVX layout its kernels want. That
        // layout difference -- not the choice of processor -- is what `-ot <pat>=CPU`
        // was actually buying (measured 21.4 -> 23.42 pp256, Qwen3.6-27B/B50).
        //
        // Ask the plan, never a local heuristic: it is the single authority for
        // placement, and re-deriving residency here would be the "one fact, two
        // sources" defect the fork's dispatch ruling names. A user `-ot` override is
        // honoured ahead of this, so an explicit request still wins. MoE experts are
        // not name-indexed in the plan and return NO_PLAN, so they fall through
        // untouched to the CpuExpertPool path.
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        if (!buft && layer_sycl_hooks.reg && layer_sycl_hooks.planned_target_device &&
            host_weight_layout() != LLAMA_HOST_WEIGHT_LAYOUT_OFF) {
            const int  planned_dev   = layer_sycl_hooks.planned_target_device(tn.str().c_str());
            const bool want_repacked = host_weight_layout() == LLAMA_HOST_WEIGHT_LAYOUT_CPU;
            // A load that maps files serves a host dense weight read in the file layout (=plain) from SYCL_Mapped in
            // place, so only a CPU_OWNED weight takes a CPU-owned buffer here (design 5efe §4.4).
            if (planned_dev == -1 && !planned_file_mapped) {
                ggml_backend_buffer_type_t cpu_buft =
                    select_weight_buft_cpu_owned(hparams, t_meta, scale_meta, op, buft_list_cpu, want_repacked);
                if (cpu_buft) {
                    if (n_host_planned_cpu_owned == 0) {
                        first_host_planned_cpu_owned_name = tn.str();
                        first_host_planned_cpu_owned_buft = cpu_buft;
                    }
                    n_host_planned_cpu_owned++;
                    host_planned_cpu_owned_bytes += ggml_nbytes(t_meta);
                    buft = cpu_buft;
                }
                // cpu_buft == nullptr means no CPU-owned buffer type can hold this
                // weight; fall through to the normal selection rather than failing the
                // load, and the planner's host intent is then served by SYCL_Host as
                // before -- correct, just not CPU-optimal.
            }
        }
#endif

        if (!buft) {
            buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list, prefer_host_weights, planned_file_mapped);
            if (!buft) {
                throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", tn.str().c_str()));
            }
        }

        // avoid using a host buffer when using mmap
        auto * buft_dev = ggml_backend_buft_get_device(buft);
        bool   allow_host_buft_with_mmap = false;
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        const auto final_sycl_hooks = llama_model_loader_sycl_hooks_for(buft_dev);
        if (final_sycl_hooks.reg && final_sycl_hooks.weights_evictable && final_sycl_hooks.weights_evictable()) {
            allow_host_buft_with_mmap = true;
        }
#endif
        if (weight_maps_files(buft, planned_file_mapped) && buft_dev &&
            buft == ggml_backend_dev_host_buffer_type(buft_dev) && !allow_host_buft_with_mmap) {
            auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu_dev) {
                throw std::runtime_error("no CPU backend found");
            }
            buft = ggml_backend_dev_buffer_type(cpu_dev);
        }

#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        // A weight the plan backs with the file's mapping that still lands in another SYCL host buffer type (the
        // device's SYCL_Mapped absent or declining it) is a pinned copy the plan never charged (design 5efe §4.3).
        // Counted on the loader, so done_getting_tensors() reports it once for this load.
        if (planned_file_mapped && ggml_backend_buft_is_host(buft) && !buft_is_sycl_mapped(buft) &&
            llama_model_loader_sycl_reg_for(ggml_backend_buft_get_device(buft))) {
            if (n_planned_mapped_unserved == 0) {
                first_planned_mapped_unserved_name = tn.str();
                first_planned_mapped_unserved_buft = buft;
            }
            n_planned_mapped_unserved++;
            planned_mapped_unserved_bytes += ggml_nbytes(t_meta);
        }
#endif

        selected_final_buft = buft;
        selected_final_dev  = ggml_backend_buft_get_device(buft);

        if (buft != buft_list->front().second) {
            if (n_tensors_moved == 0) {
                first_tensor_moved_name = t_meta->name;
                first_tensor_moved_type_name = ggml_type_name(t_meta->type);
                first_moved_from_buft = buft_list->front().second;
                first_moved_to_buft   = buft;
            }
            n_tensors_moved++;
        }

        if (is_matmul_weight) {
            matmul_weight_bufts[tn.str()] = buft;
        }

        return buft;
    };

    auto register_sycl_tensor_metadata = [&](ggml_tensor * tensor) {
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
        if (!tensor || !selected_final_buft || !selected_final_dev || !selected_layer_dev) {
            return;
        }
        const auto sycl_hooks = llama_model_loader_sycl_hooks_for(selected_layer_dev);
        if (!sycl_hooks.reg || !sycl_hooks.weights_evictable || !sycl_hooks.register_host_weight ||
            !sycl_hooks.register_identity || !sycl_hooks.try_register_usage) {
            return;
        }

        const auto weight = weights_map.find(ggml_get_name(tensor));
        if (weight != weights_map.end()) {
            // Publish the split's own identity before the tensor's, so the
            // weight key can be keyed on the file rather than on a split index
            // that every model has. Idempotent, hence the unconditional call.
            const size_t idx = weight->second.idx;
            if (sycl_hooks.register_file_identity && idx < files.size() && idx < file_paths.size() &&
                !file_paths[idx].empty()) {
                sycl_hooks.register_file_identity(weight->second.idx, file_paths[idx].c_str(),
                                                  (uint64_t) files[idx]->size());
            }
            sycl_hooks.register_identity(tensor, weight->second.idx, weight->second.offs, ggml_nbytes(tensor), 0);
        }
        // Host-weight registration hands the tensor to the SYCL preload, which treats
        // tensor->extra as a ggml_tensor_extra_gpu. That is true only when the tensor LANDED
        // in a SYCL-owned buft. A planner-host weight given a CPU-owned buft (CPU_REPACK)
        // carries ggml-cpu's repack tensor_traits in extra, and registering it made the
        // preload move-assign a mem_handle into that object (SIGBUS at load, llama.cpp-ir18).
        // Identity and usage above are name-keyed and stay registered from the layer device.
        if (sycl_hooks.weights_evictable() && llama_model_loader_sycl_hooks_for(selected_final_dev).reg) {
            sycl_hooks.register_host_weight(selected_final_dev, tensor);
        }

        auto usage_from_tensor = [](llm_tensor t) -> ggml_backend_sycl_tensor_usage {
            switch (t) {
                case LLM_TENSOR_ATTN_Q:
                case LLM_TENSOR_ATTN_K:
                case LLM_TENSOR_ATTN_V:
                case LLM_TENSOR_ATTN_QKV:
                case LLM_TENSOR_ATTN_OUT:
                case LLM_TENSOR_ATTN_GATE:
                case LLM_TENSOR_ATTN_Q_A:
                case LLM_TENSOR_ATTN_Q_B:
                case LLM_TENSOR_ATTN_KV_A_MQA:
                case LLM_TENSOR_ATTN_KV_B:
                case LLM_TENSOR_ATTN_K_B:
                case LLM_TENSOR_ATTN_V_B:
                case LLM_TENSOR_DEC_ATTN_Q:
                case LLM_TENSOR_DEC_ATTN_K:
                case LLM_TENSOR_DEC_ATTN_V:
                case LLM_TENSOR_DEC_ATTN_OUT:
                case LLM_TENSOR_DEC_CROSS_ATTN_Q:
                case LLM_TENSOR_DEC_CROSS_ATTN_K:
                case LLM_TENSOR_DEC_CROSS_ATTN_V:
                case LLM_TENSOR_DEC_CROSS_ATTN_OUT:
                case LLM_TENSOR_ENC_ATTN_Q:
                case LLM_TENSOR_ENC_ATTN_K:
                case LLM_TENSOR_ENC_ATTN_V:
                case LLM_TENSOR_ENC_ATTN_OUT:
                case LLM_TENSOR_POS_NET_ATTN_Q:
                case LLM_TENSOR_POS_NET_ATTN_K:
                case LLM_TENSOR_POS_NET_ATTN_V:
                case LLM_TENSOR_POS_NET_ATTN_OUT:
                case LLM_TENSOR_VISEXP_ATTN_QKV:
                case LLM_TENSOR_VISEXP_ATTN_OUT:
                    return GGML_SYCL_TENSOR_USAGE_ATTENTION_WEIGHT;

                case LLM_TENSOR_FFN_GATE:
                case LLM_TENSOR_FFN_DOWN:
                case LLM_TENSOR_FFN_UP:
                case LLM_TENSOR_FFN_ACT:
                case LLM_TENSOR_FFN_GATE_SHEXP:
                case LLM_TENSOR_FFN_DOWN_SHEXP:
                case LLM_TENSOR_FFN_UP_SHEXP:
                case LLM_TENSOR_FFN_LATENT_DOWN:
                case LLM_TENSOR_FFN_LATENT_UP:
                case LLM_TENSOR_DEC_FFN_GATE:
                case LLM_TENSOR_DEC_FFN_DOWN:
                case LLM_TENSOR_DEC_FFN_UP:
                case LLM_TENSOR_ENC_FFN_GATE:
                case LLM_TENSOR_ENC_FFN_DOWN:
                case LLM_TENSOR_ENC_FFN_UP:
                case LLM_TENSOR_VISEXP_FFN_GATE:
                case LLM_TENSOR_VISEXP_FFN_DOWN:
                case LLM_TENSOR_VISEXP_FFN_UP:
                    return GGML_SYCL_TENSOR_USAGE_FFN_WEIGHT;

                case LLM_TENSOR_FFN_GATE_INP:
                case LLM_TENSOR_FFN_GATE_INP_SHEXP:
                    return GGML_SYCL_TENSOR_USAGE_MOE_GATE;

                case LLM_TENSOR_FFN_DOWN_EXP:
                case LLM_TENSOR_FFN_GATE_EXP:
                case LLM_TENSOR_FFN_UP_EXP:
                case LLM_TENSOR_FFN_NORM_EXPS:
                case LLM_TENSOR_FFN_DOWN_EXPS:
                case LLM_TENSOR_FFN_GATE_EXPS:
                case LLM_TENSOR_FFN_UP_EXPS:
                case LLM_TENSOR_FFN_GATE_UP_EXPS:
                case LLM_TENSOR_FFN_DOWN_CHEXPS:
                case LLM_TENSOR_FFN_GATE_CHEXPS:
                case LLM_TENSOR_FFN_UP_CHEXPS:
                    return GGML_SYCL_TENSOR_USAGE_MOE_EXPERT_WEIGHT;

                case LLM_TENSOR_TOKEN_EMBD:
                case LLM_TENSOR_POS_EMBD:
                case LLM_TENSOR_TOKEN_TYPES:
                case LLM_TENSOR_PER_LAYER_TOKEN_EMBD:
                case LLM_TENSOR_NEXTN_EMBED_TOKENS:
                    return GGML_SYCL_TENSOR_USAGE_EMBEDDING;

                // gemma3n/gemma4 per-layer-embedding family. PER_LAYER_PROJ and
                // PER_LAYER_INP_GATE are per-layer dense MUL_MAT weights (same
                // role as the FFN gate/up/down trio). PER_LAYER_MODEL_PROJ is
                // the single (non-per-layer) projection that
                // project_per_layer_inputs() runs once before the layer loop,
                // every token; left unclassified it falls to UNKNOWN -> FFN
                // placement priority and competes with the bulk of the
                // model's real FFN/MoE weights for VRAM despite being tiny,
                // which can push it to host and force the whole per-layer-
                // embedding subgraph onto the CPU (see infer_tensor_usage()
                // in ggml-sycl/common.hpp for the matching string-based
                // classification, which is what the SYCL placement planner
                // actually consults). PER_LAYER_PROJ_NORM/PER_LAYER_POST_NORM
                // are norm weights; LAYER_OUT_SCALE is a per-layer {1} scalar
                // -- both tiny, classify like other norms.
                case LLM_TENSOR_PER_LAYER_PROJ:
                case LLM_TENSOR_PER_LAYER_INP_GATE:
                    return GGML_SYCL_TENSOR_USAGE_FFN_WEIGHT;

                case LLM_TENSOR_PER_LAYER_MODEL_PROJ:
                case LLM_TENSOR_PER_LAYER_PROJ_NORM:
                case LLM_TENSOR_PER_LAYER_POST_NORM:
                case LLM_TENSOR_LAYER_OUT_SCALE:
                    return GGML_SYCL_TENSOR_USAGE_NORM;

                case LLM_TENSOR_TOKEN_EMBD_NORM:
                case LLM_TENSOR_OUTPUT_NORM:
                case LLM_TENSOR_OUTPUT_NORM_LFM2:
                case LLM_TENSOR_ATTN_NORM:
                case LLM_TENSOR_ATTN_NORM_2:
                case LLM_TENSOR_ATTN_Q_NORM:
                case LLM_TENSOR_ATTN_K_NORM:
                case LLM_TENSOR_ATTN_Q_A_NORM:
                case LLM_TENSOR_ATTN_KV_A_NORM:
                case LLM_TENSOR_ATTN_OUT_NORM:
                case LLM_TENSOR_ATTN_POST_NORM:
                case LLM_TENSOR_ATTN_SUB_NORM:
                case LLM_TENSOR_FFN_NORM:
                case LLM_TENSOR_FFN_POST_NORM:
                case LLM_TENSOR_FFN_POST_NORM_1:
                case LLM_TENSOR_FFN_POST_NORM_2:
                case LLM_TENSOR_FFN_PRE_NORM_2:
                case LLM_TENSOR_FFN_SUB_NORM:
                case LLM_TENSOR_LAYER_OUT_NORM:
                case LLM_TENSOR_FFN_POST_SHEXP_NORM:
                case LLM_TENSOR_ENGRAM_LOOKUP_NORM:
                case LLM_TENSOR_DFLASH_CTX_NORM:
                case LLM_TENSOR_DFLASH_ATTN_K_CTX_NORM:
                case LLM_TENSOR_DSPARK_MARKOV_CTX_NORM:
                case LLM_TENSOR_DEC_ATTN_NORM:
                case LLM_TENSOR_DEC_CROSS_ATTN_NORM:
                case LLM_TENSOR_DEC_FFN_NORM:
                case LLM_TENSOR_DEC_OUTPUT_NORM:
                case LLM_TENSOR_ENC_ATTN_NORM:
                case LLM_TENSOR_ENC_FFN_NORM:
                case LLM_TENSOR_ENC_OUTPUT_NORM:
                case LLM_TENSOR_CLS_NORM:
                case LLM_TENSOR_CONVNEXT_NORM:
                case LLM_TENSOR_POS_NET_NORM:
                case LLM_TENSOR_POS_NET_NORM1:
                case LLM_TENSOR_POS_NET_NORM2:
                case LLM_TENSOR_POS_NET_ATTN_NORM:
                case LLM_TENSOR_INDEXER_K_NORM:
                case LLM_TENSOR_NEXTN_ENORM:
                case LLM_TENSOR_NEXTN_HNORM:
                case LLM_TENSOR_NEXTN_SHARED_HEAD_NORM:
                    return GGML_SYCL_TENSOR_USAGE_NORM;

                case LLM_TENSOR_OUTPUT:
                    return GGML_SYCL_TENSOR_USAGE_UNKNOWN;

                default:
                    return GGML_SYCL_TENSOR_USAGE_UNKNOWN;
            }
        };

        if (!sycl_hooks.try_register_usage(ggml_get_name(tensor), usage_from_tensor(selected_tn_tensor))) {
            throw std::runtime_error("SYCL rejected weight-usage metadata for " + std::string(ggml_get_name(tensor)));
        }
#else
        GGML_UNUSED(tensor);
#endif
    };

    if (files.empty()) {
        if (flags & TENSOR_SKIP_IF_VIRTUAL) {
            return nullptr;
        }
        ggml_type type = GGML_TYPE_F32;
        const int64_t tid = gguf_find_tensor(metadata, tn.str().c_str());
        if (tid != -1) {
            type = gguf_get_tensor_type(metadata, tid);
        }

        // for tensors that are not required some of the dimensions can be invalid:
        if (flags & TENSOR_NOT_REQUIRED) {
            for (size_t dim = 0; dim < ne.size(); dim++) {
                if (ne.begin()[dim] <= 0) {
                    return nullptr;
                }
            }
        }

        ggml_tensor t_meta;
        memset(&t_meta, 0, sizeof(ggml_tensor));
        t_meta.type = type;
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            GGML_ASSERT(t_meta.ne[dim] >= 1);
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.nb[dim-1]*t_meta.ne[dim-1];
            }
            GGML_ASSERT(t_meta.nb[dim] >= 1);
        }
        ggml_set_name(&t_meta, tn.str().c_str());

        ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
        GGML_ASSERT(buft != nullptr);
        ggml_context * ctx = ctx_for_buft(buft);
        ggml_tensor * ret = ggml_dup_tensor(ctx, &t_meta);
        ggml_set_name(ret, tn.str().c_str());
        register_sycl_tensor_metadata(ret);
        return ret;
    }

    LLAMA_LOG_DEBUG("%s: loading tensor %s\n", __func__, tn.str().c_str());
    const struct ggml_tensor * cur = check_tensor_dims(tn.str(), ne, !(flags & TENSOR_NOT_REQUIRED), flags & TENSOR_ALLOW_RESHAPE);
    if (cur == NULL) {
        return NULL;
    }

    // the record was filled before the early plan, from the arch's declaration; a tensor
    // flagged lazy that it does not declare, or declared and not flagged, is drift in
    // that declaration and aborts in every load mode
    llama_lazy_range_check_create(lazy_record, get_arch(), tn.str(), (flags & TENSOR_READ_LAZY) != 0);

    if (flags & TENSOR_READ_LAZY) {
        // a STORAGE row is the SYCL storage tier's, not lazy_read's: refused for an arch with no consumer, and
        // otherwise kept out of buft_for_tensor(), which would make it an ordinary input-layer weight in host memory
        llama_lazy_range_check_storage(lazy_record, get_arch(), tn.str());
        if (llama_lazy_range_is_storage(lazy_record, tn.str())) {
            return create_storage_tensor(tn.str(), cur);
        }

        // the decision must not depend on the load mode, or the memory-fit pass (no_alloc, no mmap)
        is_lazy = lazy.add(tn.str(), cur, no_alloc ? nullptr : &require_weight(tn.str().c_str()));
    }

    ggml_tensor t_meta = *cur;
    if (flags & TENSOR_ALLOW_RESHAPE) {
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(t_meta.type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(t_meta.type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.ne[dim-1]*t_meta.nb[dim-1];
            }
        }
    }

    GGML_ASSERT(ggml_nbytes(&t_meta) == ggml_nbytes(cur));

    ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
    if (buft == nullptr) {
        return nullptr;
    }

    ggml_context * ctx = ctx_for_buft(buft);

    // llama.cpp-lx7v: the kind resolved above, not the name, says whether this is a gathered table: a tied or reused
    // weight takes the kind of its use, and one file name is different kinds under different architectures
    const bool gathered = llm_tensor_info_for(selected_tn_tensor).op == GGML_OP_GET_ROWS;

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one
    if (flags & TENSOR_DUPLICATED) {
        ggml_tensor * t = ggml_get_tensor(ctx, tn.str().c_str());
        if (t) {
            register_sycl_tensor_metadata(t);
            if (gathered) {
                gather_tables.push_back(t);
            }
            return t;
        }
    }

    const bool duplicated = flags & TENSOR_DUPLICATED;

    struct ggml_tensor * tensor = ggml_dup_tensor(ctx, &t_meta);
    ggml_set_name(tensor, ggml_get_name(&t_meta));

    if (duplicated) {
        size_data += ggml_nbytes(&t_meta);
    } else {
        n_created++;
    }

    register_sycl_tensor_metadata(tensor);
    if (gathered) {
        gather_tables.push_back(tensor);
    }
    return tensor;
}

ggml_tensor * llama_model_loader::create_storage_tensor(const std::string & name, const ggml_tensor * cur) {
    if (!storage_ctx) {
        // every STORAGE tensor has a row, so the record's row count bounds how many this context holds
        const size_t     n_max  = std::max<size_t>(1, lazy_record.rows().size());
        ggml_init_params params = {
            /*.mem_size   =*/n_max * ggml_tensor_overhead(),
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
        };
        storage_ctx.reset(ggml_init(params));
        if (!storage_ctx) {
            throw std::runtime_error("failed to create the STORAGE tensors' context");
        }
    }
    ggml_tensor * t = ggml_dup_tensor(storage_ctx.get(), cur);
    ggml_set_name(t, name.c_str());
    // never read in full, so not part of the load's progress: load_all_data's last-tensor cleanup waits for
    // size_done to reach size_data
    size_data -= ggml_nbytes(cur);
    n_created++;
    return t;
}

void llama_model_loader::done_getting_tensors(bool partial) const {
    std::unordered_set<std::string> created;
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            created.insert(ggml_get_name(t));
        }
    }
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            if (!ggml_needs_scale(t->type)) {
                continue;
            }
            std::string scale_name = ggml_get_name(t);
            if (scale_name.size() > 7 && scale_name.compare(scale_name.size() - 7, 7, ".weight") == 0) {
                scale_name.resize(scale_name.size() - 7);
            }
            scale_name += ".scale";
            if (!created.count(scale_name)) {
                throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing or not used by this architecture; re-convert the model",
                    ggml_get_name(t), ggml_type_name(t->type), scale_name.c_str()));
            }
        }
    }

    if (n_created > n_tensors) {
        throw std::runtime_error(format("%s: too many tensors created; expected %d, got %d", __func__, n_tensors, n_created));
    }
    if (n_created < n_tensors) {
        if (!partial) {
            throw std::runtime_error(format("%s: wrong number of tensors; expected %d, got %d", __func__, n_tensors, n_created));
        }
        LLAMA_LOG_INFO("%s: partial load — used %d of %d tensors in the file (rest belong to a sibling model on the same .gguf)\n",
                __func__, n_created, n_tensors);
    }
    if (n_tensors_moved > 0) {
        LLAMA_LOG_DEBUG("%s: tensor '%s' (%s) (and %zu others) cannot be used with preferred buffer type %s, using %s instead\n",
            __func__, first_tensor_moved_name.c_str(), first_tensor_moved_type_name.c_str(), n_tensors_moved - 1,
            ggml_backend_buft_name(first_moved_from_buft), ggml_backend_buft_name(first_moved_to_buft));
    }

    // llama.cpp-lufn. WARN, not INFO: GGML_LOG_INFO/LLAMA_LOG_INFO is below the default
    // verbosity threshold in every tool, so an INFO here would leave the unhonoured request
    // exactly as invisible as it is today -- which is the whole defect.
    // llama.cpp-ir18. INFO, not WARN: this is the design working, and it sits beside
    // llama.cpp's own model-buffer-size lines, which are INFO too. The independent
    // evidence that it took effect is a CPU_REPACK entry in those buffer lines -- so
    // this line is a convenience, not the proof, and `-v` shows both together.
    if (n_host_planned_cpu_owned > 0) {
        LLAMA_LOG_INFO("%s: %zu planner-host dense tensor(s) (%.1f MiB) materialized in '%s' so the CPU "
            "backend that executes them also owns their layout (first: '%s')\n",
            __func__, n_host_planned_cpu_owned, host_planned_cpu_owned_bytes / (1024.0 * 1024.0),
            ggml_backend_buft_name(first_host_planned_cpu_owned_buft),
            first_host_planned_cpu_owned_name.c_str());
    }

    // WARN: memory the plan never charged, which the plan's own host totals cannot show.
    if (n_planned_mapped_unserved > 0) {
        LLAMA_LOG_WARN(
            "%s: %zu tensor(s) (%.1f MiB) the SYCL plan backs with the model file's mapping were bound to "
            "'%s' instead of the device's mapped buffer type, a pinned copy the plan did not charge "
            "(first: '%s')\n",
            __func__, n_planned_mapped_unserved, planned_mapped_unserved_bytes / (1024.0 * 1024.0),
            ggml_backend_buft_name(first_planned_mapped_unserved_buft), first_planned_mapped_unserved_name.c_str());
    }

    if (n_cpu_override_downgraded > 0) {
        // The memory is the backing the plan's fact bound: SYCL_Mapped holds a FILE_MAPPED weight in the file's pages.
        const char * held_in = buft_is_sycl_mapped(first_cpu_override_downgraded_buft) ? "file-mapped" : "pinned";
        LLAMA_LOG_WARN(
            "%s: -ot ...=CPU NOT HONOURED for %zu tensor(s) (%.1f MiB) -- they were placed in "
            "'%s', which belongs to a non-CPU device, so the GPU still executes them from %s host "
            "memory. The CPU override list leads with that device's host buffer types; pass --no-host to "
            "drop them and reach the CPU backend. First affected tensor: '%s'\n",
            __func__, n_cpu_override_downgraded, cpu_override_downgraded_bytes / (1024.0 * 1024.0),
            ggml_backend_buft_name(first_cpu_override_downgraded_buft), held_in,
            first_cpu_override_downgraded_name.c_str());
    }
}

void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps) {
    // note: read_lazy also requires mmap; this condition make sure it's usable even when --load-mode is not set to mmap
    if (use_mmap || lazy.any()) {
        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());
        for (uint32_t idx = 0; idx < files.size(); idx++) {
            const auto & file = files[idx];

            bool is_numa = false;

            auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (dev) {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                auto * is_numa_fn = (decltype(ggml_is_numa) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_is_numa");
                if (is_numa_fn) {
                    is_numa = is_numa_fn();
                }
            }

            const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;

            std::unique_ptr<llama_mmap> mapping =
                std::make_unique<llama_mmap>(file.get(), prefetch_size, is_numa, lazy_record.excluded_for_file(idx));
            mmaps_used.emplace_back(mapping->size(), 0);
            if (mlock_mmaps) {
                std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
                mlock_mmap->init(mapping->addr());
                mlock_mmaps->emplace_back(std::move(mlock_mmap));
            }
            mappings.emplace_back(std::move(mapping));
        }
    }

    // compute the total size of all tensors for progress reporting
    for (const auto & it : weights_map) {
        size_data += ggml_nbytes(it.second.tensor);
    }
}

using mapping_ranges = std::vector<llama_model_loader::mapping_range>;

// merge a list of [first, last) ranges into a sorted, non-overlapping list
static mapping_ranges merge_ranges(mapping_ranges ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    mapping_ranges res;
    for (const auto & range : ranges) {
        if (!res.empty() && range.first <= res.back().last) {
            res.back().last = std::max(res.back().last, range.last);
        } else {
            res.push_back(range);
        }
    }

    return res;
}

// subtract the sorted, non-overlapping ranges 'sub' from 'a'
static mapping_ranges sub_ranges(const mapping_ranges & a, const mapping_ranges & sub) {
    mapping_ranges res;

    for (const auto & x : a) {
        size_t cur = x.first;
        for (const auto & y : sub) {
            if (y.last <= cur || y.first >= x.last) {
                continue;
            }
            if (y.first > cur) {
                res.push_back({ cur, y.first });
            }
            cur = std::max(cur, y.last);
        }
        if (cur < x.last) {
            res.push_back({ cur, x.last });
        }
    }

    return res;
}

std::vector<llama_model_loader::mapping_range> llama_model_loader::get_mapping_ranges(uint32_t idx, ggml_context * ctx) const {
    GGML_ASSERT(idx < mappings.size());

    // data of this context, and data of the other contexts that share the same file
    // a weight that is mapped in several contexts (e.g. the token embedding) is not foreign data
    std::unordered_set<const llama_tensor_weight *> own;
    mapping_ranges own_ranges;
    mapping_ranges other;

    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
        const auto * weight = get_weight(ggml_get_name(tensor));
        if (!weight || weight->idx != idx) {
            continue;
        }
        own.insert(weight);
        own_ranges.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
    }

    for (const auto & it : ctx_map) {
        if (!it.second || it.second.get() == ctx) {
            continue;
        }

        for (ggml_tensor * tensor = ggml_get_first_tensor(it.second.get()); tensor; tensor = ggml_get_next_tensor(it.second.get(), tensor)) {
            const auto * weight = get_weight(ggml_get_name(tensor));
            if (!weight || weight->idx != idx || own.count(weight)) {
                continue;
            }
            other.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
        }
    }

    return sub_ranges(merge_ranges(std::move(own_ranges)), merge_ranges(std::move(other)));
}

void llama_model_loader::unmap_weight(const llama_tensor_weight & w) const {
    if (!use_mmap) { return; }
    mappings.at(w.idx)->unmap_fragment(w.offs, w.offs + ggml_nbytes(w.tensor));
}

const void * llama_model_loader::load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const {
    GGML_ASSERT(offs + size <= ggml_nbytes(w.tensor));

    const void * data = buf;

    if (use_mmap) {
        data = (const uint8_t *) mappings.at(w.idx)->addr() + w.offs + offs;
    } else {
        GGML_ASSERT(buf != nullptr);
        GGML_ASSERT(w.idx < files.size());
        const auto & file = files.at(w.idx);
        file->seek(w.offs + offs, SEEK_SET);
        file->read_raw(buf, size);
    }

    if (check_tensors && !ggml_validate_row_data(w.tensor->type, data, size)) {
        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(w.tensor)));
    }

    return data;
}

bool llama_model_loader::sycl_load_maps_files() const {
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    if (!sycl_load_plan_staged) {
        return false;
    }
    // The transaction default, which the backend answers from the bound load's staged plan.
    const auto hooks = llama_model_loader_sycl_hooks_for_reg(ggml_backend_reg_by_name("SYCL"));
    return hooks.planned_host_backing && hooks.planned_host_backing(nullptr) == GGML_SYCL_HOST_BACKING_FILE_MAPPED;
#else
    return false;
#endif
}

bool llama_model_loader::weight_maps_files(ggml_backend_buffer_type_t buft, bool planned_file_mapped) const {
#if defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)
    ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    if (sycl_load_plan_staged && llama_model_loader_sycl_reg_for(dev)) {
        return planned_file_mapped;
    }
#else
    GGML_UNUSED(buft);
    GGML_UNUSED(planned_file_mapped);
#endif
    return use_mmap;
}

bool llama_model_loader::load_all_data(
        struct ggml_context * ctx,
        std::vector<ggml_backend_buffer_t> & bufs,
        llama_mlocks * lmlocks,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    if (files.empty()) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            set_tensor_data(t, set_tensor_data_ud);
        }
        return true;
    }
    GGML_ASSERT(size_data != 0 && "call init_mappings() first");

    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;

    // the record's deferred ranges per file, for the ranged lock below
    std::map<uint32_t, llama_mmap::ranges> lock_deferred;

    // 4 staging buffers for async uploads, each sized 1MB seems to be a good default for single NVMe drives.
    // NVMe raid configurations might require more / larger buffers.
    constexpr size_t n_buffers = 4;

    size_t alignment = 1;
    for (const auto & file : files) {
        alignment = std::max(file->read_alignment(), alignment);
    }

    // Buffer size: balance between memory usage and I/O efficiency
    const size_t buffer_size = alignment != 1 ? LLAMA_DIRECT_IO_BUFFER_SIZE + 2 * alignment : 1 * 1024 * 1024;

    std::vector<ggml_backend_buffer_t> host_buffers;
    std::vector<ggml_backend_event_t> events;
    std::vector<void *> host_ptrs;
    size_t buffer_idx = 0; // buffer to use for async loads
    ggml_backend_t upload_backend = [&](const char * func) -> ggml_backend_t {
        if (use_mmap || check_tensors) {
            return nullptr;
        }
        // When not using mmaped io use async uploads from pinned memory to GPU memory.
        // First determine if the backend supports the necessary features for async uploads.
        auto * buf = bufs.empty() ? nullptr : bufs[0];
        if (!buf) {
            LLAMA_LOG_DEBUG("%s: no buffer found for async uploads\n", func);
            return nullptr;
        }

        auto * buft = ggml_backend_buffer_get_type(buf);
        auto * dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            LLAMA_LOG_DEBUG("%s: no device found for buffer type %s for async uploads\n", func,
                ggml_backend_buft_name(buft));
            return nullptr;
        }

        if (buft != ggml_backend_dev_buffer_type(dev)) {
            LLAMA_LOG_DEBUG("%s: buffer type %s is not the default buffer type for device %s for async uploads\n", func,
                ggml_backend_buft_name(buft), ggml_backend_dev_name(dev));
            return nullptr;
        }

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
            LLAMA_LOG_DEBUG("%s: device %s does not support async, host buffers or events\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            LLAMA_LOG_DEBUG("%s: no host buffer type found for device %s\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        // If the backend is supported, create pinned memory buffers and events for synchronisation.
        for (size_t idx = 0; idx < n_buffers; ++idx) {
            auto * buf = ggml_backend_buft_alloc_buffer(host_buft, buffer_size);

            if (!buf) {
                LLAMA_LOG_DEBUG("%s: failed to allocate host buffer for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            host_buffers.emplace_back(buf);
            host_ptrs.emplace_back(ggml_backend_buffer_get_base(buf));

            auto * event = ggml_backend_event_new(dev);
            if (!event) {
                LLAMA_LOG_DEBUG("%s: failed to create event for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            events.emplace_back(event);
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LLAMA_LOG_DEBUG("%s: failed to initialize backend for device %s for async uploads\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        return backend;
    }(__func__);

    if (upload_backend) {
        LLAMA_LOG_DEBUG("%s: using async uploads for device %s, buffer type %s, backend %s\n", __func__,
            ggml_backend_dev_name(ggml_backend_get_device(upload_backend)),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(bufs[0])),
            ggml_backend_name(upload_backend));
    }

    std::vector<ggml_tensor *> tensors;
    for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
        tensors.push_back(cur);
    }

    // without mmap, tensors in non-host buffers are staged through a temporary buffer sized like the tensor
    // load them biggest-first so the largest staging buffer is allocated while the fewest weights are resident
    if (!use_mmap) {
        std::stable_sort(tensors.begin(), tensors.end(), [](const ggml_tensor * a, const ggml_tensor * b) {
            const bool staged_a = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
            const bool staged_b = b->buffer && !ggml_backend_buffer_is_host(b->buffer);
            if (staged_a != staged_b) {
                return staged_a;
            }
            return staged_a && ggml_nbytes(a) > ggml_nbytes(b);
        });
    }

    // staging buffer for non-host buffers without async uploads, reused because a fresh allocation per tensor page faults on every load
    // allocated from the CPU buffer type, which uses vm_allocate on Apple platforms, so freeing it returns its pages to the OS right away
    ggml_backend_buffer_ptr read_buf;
    for (struct ggml_tensor * cur : tensors) {
        const auto * weight = get_weight(ggml_get_name(cur));
        if (weight == nullptr) {
            // this can happen with split experts models
            continue;
        }

        if (progress_callback) {
            if (!progress_callback((float) size_done / size_data, progress_callback_user_data)) {
                return false;
            }
        }

        size_t n_size = ggml_nbytes(cur);

        // A SYCL_Mapped tensor lives in its buffer's own mapping of the file (design 5efe §4.3): address it from that
        // buffer's base, never the loader's mapping. The tier locks what -lm mlock locks, so neither the loader's lock
        // nor mmaps_used grows for it. A SYCL_Mapped context holds one such buffer per file it has tensors in.
        if (!sycl_mapped_base_offsets.empty() && cur->data == nullptr) {
            ggml_backend_buffer_t buf_mapped  = nullptr;
            uint64_t              base_offset = 0;
            for (ggml_backend_buffer_t buf : bufs) {
                const auto mapped = sycl_mapped_base_offsets.find(buf);
                if (mapped != sycl_mapped_base_offsets.end() && mapped->second.idx == weight->idx) {
                    buf_mapped  = buf;
                    base_offset = mapped->second.offset;
                    break;
                }
            }
            if (buf_mapped != nullptr) {
                GGML_ASSERT(weight->offs >= base_offset);
                uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf_mapped);
                ggml_backend_tensor_alloc(buf_mapped, cur, base + (weight->offs - base_offset));
                if (check_tensors) {
                    const uint8_t * data = (const uint8_t *) cur->data;
                    validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {
                        return std::make_pair(cur, ggml_validate_row_data(cur->type, data, n_size));
                    }));
                }
                size_done += n_size;
                continue;
            }
        }

        const bool from_mapping = use_mmap || lazy.has(cur);

        if (from_mapping) {
            const auto & mapping = mappings.at(weight->idx);
            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

            // the tensors of a file can be spread across several buffers - find the one containing this tensor's data
            ggml_backend_buffer_t buf_mmap = nullptr;
            for (const auto & buf : bufs) {
                const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
                if (base && base <= data && data + n_size <= base + ggml_backend_buffer_get_size(buf)) {
                    buf_mmap = buf;
                    break;
                }
            }

            if (check_tensors) {
                validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {
                    return std::make_pair(cur, ggml_validate_row_data(cur->type, data, n_size));
                }));
            }

            GGML_ASSERT(buf_mmap || cur->data); // either we have a buffer to allocate the tensor in, or it is already allocated
            if (buf_mmap && cur->data == nullptr) {
                ggml_backend_tensor_alloc(buf_mmap, cur, data);

                // locking a lazy tensor would fault all of it in, which is what lazy avoids
                // The tensor's own range, never the prefix up to it: a lazy range before this tensor must stay unlocked,
                // and so must the page of it that this tensor shares.
                if (lmlocks && !lazy.has(cur)) {
                    const auto & lmlock = lmlocks->at(weight->idx);
                    auto         found  = lock_deferred.find(weight->idx);
                    if (found == lock_deferred.end()) {
                        found = lock_deferred.emplace(weight->idx, lazy_record.excluded_for_file(weight->idx)).first;
                    }
                    lmlock->lock_range(weight->offs, n_size, found->second);
                }

                auto & mmap_used = mmaps_used[weight->idx];
                mmap_used.first  = std::min(mmap_used.first,  weight->offs);
                mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);
            } else {
                ggml_backend_tensor_set(cur, data, 0, n_size);
            }
        } else {
            const auto & file = files.at(weight->idx);

            if (ggml_backend_buffer_is_host(cur->buffer)) {
                file->seek(weight->offs, SEEK_SET);
                file->read_raw(cur->data, n_size);
                if (check_tensors) {
                    validation_result.emplace_back(std::async(std::launch::async, [cur, n_size] {
                        return std::make_pair(cur, ggml_validate_row_data(cur->type, cur->data, n_size));
                    }));
                }
            } else {
                // If upload_backend is valid load the tensor in chunks to pinned memory and upload the buffers asynchronously to the GPU.
                if (upload_backend) {
                    size_t offset = weight->offs;
                    alignment = file->read_alignment();
                    size_t aligned_offset = offset & ~(alignment - 1);
                    size_t offset_from_alignment = offset - aligned_offset;
                    file->seek(aligned_offset, SEEK_SET);

                    // Calculate aligned read boundaries
                    size_t read_start = aligned_offset;
                    size_t read_end = (offset + n_size + alignment - 1) & ~(alignment - 1);

                    size_t bytes_read = 0;
                    size_t data_read = 0;  // Actual tensor data copied (excluding padding)

                    while (bytes_read < read_end - read_start) {
                        size_t read_size = std::min<size_t>(buffer_size, read_end - read_start - bytes_read);

                        // Align the destination pointer within the pinned buffer
                        uintptr_t ptr_dest_aligned = (reinterpret_cast<uintptr_t>(host_ptrs[buffer_idx]) + alignment - 1) & ~(alignment - 1);

                        // Wait for previous upload to complete before reusing buffer
                        ggml_backend_event_synchronize(events[buffer_idx]);

                        // Read aligned chunk from file
                        file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);

                        // Calculate actual data portion (excluding alignment padding)
                        uintptr_t ptr_data = ptr_dest_aligned;
                        size_t data_to_copy = read_size;

                        // Skip alignment padding at start of first chunk
                        if (bytes_read == 0) {
                            ptr_data += offset_from_alignment;
                            data_to_copy -= offset_from_alignment;
                        }

                        // Trim alignment padding at end of last chunk
                        if (aligned_offset + bytes_read + read_size > offset + n_size) {
                            data_to_copy -= (read_end - (offset + n_size));
                        }

                        // Async upload actual data to GPU
                        ggml_backend_tensor_set_async(upload_backend, cur,
                                                      reinterpret_cast<void *>(ptr_data), data_read, data_to_copy);
                        ggml_backend_event_record(events[buffer_idx], upload_backend);

                        data_read += data_to_copy;
                        bytes_read += read_size;

                        ++buffer_idx;
                        buffer_idx %= n_buffers;
                    }
                } else {
                    // with direct IO read the aligned range around the tensor and use the data inside it, so no bounce buffer is needed
                    const size_t align          = file->read_alignment();
                    const size_t aligned_offset = weight->offs & ~(align - 1);
                    const size_t pad            = weight->offs - aligned_offset;
                    const size_t read_size      = (pad + n_size + align - 1) & ~(align - 1);
                    const size_t buf_size       = read_size + align - 1;

                    // tensors come biggest-first: shrink the buffer when it gets too large, so peak memory stays close to one tensor
                    const size_t read_buf_size = read_buf ? ggml_backend_buffer_get_size(read_buf.get()) : 0;
                    if (!read_buf || read_buf_size < buf_size || read_buf_size > 2*buf_size) {
                        // free the old buffer first, so only one is alive
                        read_buf.reset();
                        read_buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), buf_size));
                        if (!read_buf) {
                            throw std::runtime_error(format("failed to allocate a %zu-byte staging buffer", buf_size));
                        }
                    }
                    uint8_t * read_dst = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(read_buf.get()), align);
                    file->seek(aligned_offset, SEEK_SET);
                    file->read_raw_unsafe(read_dst, read_size);

                    const uint8_t * data = read_dst + pad;
                    ggml_backend_tensor_set(cur, data, 0, n_size);
                    if (check_tensors && !ggml_validate_row_data(cur->type, data, n_size)) {
                        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                    }
                }
            }
        }

        size_done += n_size;
    }

    // free temporary resources used for async uploads
    for (auto * event : events) {
        ggml_backend_event_synchronize(event);
        ggml_backend_event_free(event);
    }
    for (auto * buf : host_buffers) {
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_free(upload_backend);

    // check validation results
    bool validation_failed = false;
    for (auto & future : validation_result) {
        auto result = future.get();
        if (!result.second) {
            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(result.first));
            validation_failed = true;
        }
    }
    if (validation_failed) {
        throw std::runtime_error("found tensors with invalid data");
    }

    // check if this is the last call and do final cleanup
    if (size_done >= size_data) {
        // unmap offloaded tensors and metadata
        if (use_mmap) {
            for (uint32_t idx = 0; idx < mappings.size(); idx++) {
                const auto & mmap_used = mmaps_used.at(idx);
                auto & mapping = mappings.at(idx);
                mapping->unmap_fragment(0, mmap_used.first);
                if (mmap_used.second != 0) {
                    mapping->unmap_fragment(mmap_used.second, mapping->size());
                }
            }
        }
        if (progress_callback) {
            // Even though the model is done loading, we still honor
            // cancellation since we need to free allocations.
            return progress_callback(1.0f, progress_callback_user_data);
        }
    }

    return true;
}

std::string llama_model_loader::ftype_name() const {
    return llama_ftype_name(ftype);
}

void llama_model_loader::print_info() const {
    LLAMA_LOG_INFO("%s: file format = %s\n", __func__, llama_file_version_name(fver));
    LLAMA_LOG_INFO("%s: file type   = %s\n", __func__, llama_ftype_name(ftype));
    if (n_bytes < GiB) {
        LLAMA_LOG_INFO("%s: file size   = %.2f MiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0,        n_bytes*8.0/n_elements);
    } else {
        LLAMA_LOG_INFO("%s: file size   = %.2f GiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0/1024.0, n_bytes*8.0/n_elements);
    }
}
