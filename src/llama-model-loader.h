#pragma once

#include "llama.h"

#include "llama-impl.h"
#include "llama-arch.h"
#include "llama-hparams.h"
#include "llama-lazy-range-record.h"
#include "llama-mmap.h"

#include "ggml-cpp.h"

#include <cstddef>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// lists of buffer types used for each layer
using buft_list_t = std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_type_t>>;

enum llama_fver {
    GGUF_FILE_VERSION_V1 = 1,
    GGUF_FILE_VERSION_V2 = 2,
    GGUF_FILE_VERSION_V3 = 3,
};

const char * llama_file_version_name(llama_fver version);

// Whether a TENSOR_READ_LAZY tensor of `nbytes` is read lazily, as a function of
// the lazy mode and of whether mmap is supported (llama.cpp-th32 T6a, design
// DLM (a)). It is the one eligibility rule: nothing is eligible without mmap,
// OFF never is, AUTO only above 4 GiB, ON always. A mode outside the enum (the
// field is public C API, and only the CLI validates it) is never eligible. The
// lazy-range record's pre-fill is the only caller: lazy_read::add() and the other
// consumers read the deferral the record holds and none restates the rule.
bool llama_lazy_eligible(enum llama_lazy_mode mode, size_t nbytes, bool mmap_supported);

struct llama_model_loader {
    // Holds information on a model weight
    struct llama_tensor_weight {
        uint16_t  idx; // source file index
        size_t   offs; // tensor data offset in the original file

        ggml_tensor * tensor;

        llama_tensor_weight(const llama_file * file, uint16_t idx, const struct gguf_context * gguf_ctx, ggml_tensor * tensor) : idx(idx), tensor(tensor) {
            const int tensor_idx = gguf_find_tensor(gguf_ctx,  ggml_get_name(tensor));
            if (tensor_idx < 0) {
                throw std::runtime_error(format("tensor '%s' not found in the model", ggml_get_name(tensor)));
            }

            offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
            if (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size()) {
                throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", ggml_get_name(tensor)));
            }
        }
    };

    // custom comparator to sort weights more nicely by layer
    struct weight_name_comparer {
        bool operator()(const std::string & a, const std::string & b) const {
            int a_layer = -1;
            int b_layer = -1;
            sscanf(a.c_str(), "blk.%d.", &a_layer);
            sscanf(b.c_str(), "blk.%d.", &b_layer);
            if (a_layer != b_layer) {
                return a_layer < b_layer;
            }
            return a < b;
        }
    };

    static const int TENSOR_NOT_REQUIRED    = 1 << 0;
    static const int TENSOR_DUPLICATED      = 1 << 1;
    static const int TENSOR_SKIP            = 1 << 2;
    static const int TENSOR_SKIP_IF_VIRTUAL = 1 << 3;
    static const int TENSOR_ALLOW_RESHAPE   = 1 << 4;
    static const int TENSOR_READ_LAZY       = 1 << 5; // read rows on demand instead of loading whole tensor; requires mmap for now
    static const int TENSOR_NO_SCALE        = 1 << 6; // this weight takes no dequantization scale

    int n_kv      = 0;
    int n_tensors = 0;
    int n_created = 0;

    // the created tensors whose kind is read with ggml_get_rows() (llm_tensor_info_for), for the model to keep
    std::vector<struct ggml_tensor *> gather_tables;

    uint64_t n_elements = 0;
    size_t   n_bytes    = 0;

    bool use_mmap = false;
    bool use_direct_io = false;

    // Set once load_tensors() has staged this load's early SYCL plan, which holds the host-backing fact (design 5efe
    // §4.3). false on a load with no SYCL transaction, or before the plan, which keeps today's use_mmap answers.
    bool sycl_load_plan_staged = false;

    // Each SYCL_Mapped buffer's file and base file offset: a tensor of file idx at file offset offs lives at
    // base + (offs - offset). load_all_data gets a context's buffers as a list, so the file picks the buffer.
    struct sycl_mapped_base {
        uint32_t idx;
        uint64_t offset;
    };

    std::unordered_map<ggml_backend_buffer_t, sycl_mapped_base> sycl_mapped_base_offsets;

    bool check_tensors;
    bool no_alloc;
    bool load_mtp;

    // The rows of every TENSOR_READ_LAZY tensor the architecture declares and the file
    // carries, filled once by load_tensors() before the early plan (llama.cpp-5efe C1).
    // Whether a table is lazy, who reads it and where it sits in its file are read from
    // here; no consumer keeps a copy.
    llama_lazy_range_record lazy_record;

    // handle TENSOR_READ_LAZY
    // use case: keep PLE / engrams embd tensors on disk, read them on demand
    struct lazy_read {
        // set by the caller before the create_tensor() calls
        enum llama_lazy_mode mode = LLAMA_LAZY_MODE_OFF;

        // the record whose LAZY_READ rows this reads (set by the loader)
        const llama_lazy_range_record * record = nullptr;

        // Whether this tensor is read lazily through the CPU mapping: exactly when its
        // row in the record is LAZY_READ. It reads `deferral` and decides nothing (the
        // mode, the size floor and mmap support were the pre-fill's); a STORAGE row is
        // another consumer's and answers false. The answer does not depend on the load
        // mode or on `w`: the memory-fit pass (no_alloc, no mmap) passes no weight and
        // must size a lazy table as the real load will leave it, unread.
        // Pass w to also make the tensor a member, or nullptr to only ask.
        bool add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w);

        // membership: the tensors this load really maps lazily
        bool any() const {
            return !tensors.empty();
        }

        bool has(const ggml_tensor * t) const {
            return tensors.count(ggml_get_name(t)) > 0;
        }

        size_t n_bytes() const {
            size_t res = 0;
            for (const auto & name : tensors) {
                res += record->value(name).size;
            }
            return res;
        }

        // lazy tensors are gathered on the host, so no offload setting applies to them
        static ggml_backend_buffer_type_t buft();

    private:
        std::set<std::string> tensors;
    } lazy;

    llama_files files;
    // Path of each entry in `files`, same order and length. Empty when the model
    // was loaded from an already-open handle and has no path. Backends key their
    // weight caches on a whole-file identity built from this plus the file size,
    // which is what keeps two models' splits from answering to one identity.
    std::vector<std::string> file_paths;
    llama_ftype ftype;
    llama_fver  fver;

    llama_mmaps mappings;

    std::map<std::string, llama_tensor_weight, weight_name_comparer> weights_map;
    std::unordered_map<std::string, llama_model_kv_override> kv_overrides;
    const llama_model_tensor_buft_override * tensor_buft_overrides;

    gguf_context_ptr metadata_ptr;
    struct gguf_context * metadata; // either metadata_ptr.get() or externally set
    llama_model_set_tensor_data_t set_tensor_data;
    void * set_tensor_data_ud;
    std::vector<ggml_context_ptr> contexts;

    std::string arch_name;
    LLM_KV      llm_kv    = LLM_KV(LLM_ARCH_UNKNOWN);

    size_t size_done = 0;
    size_t size_data = 0;
    std::vector<std::pair<size_t, size_t>> mmaps_used;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };

    // lazy tensors need dedicated context
    struct ctx_key {
        ggml_backend_buffer_type_t buft;
        bool lazy;
    };

    struct ctx_key_comparator {
        bool operator()(const ctx_key & lhs, const ctx_key & rhs) const {
            if (lhs.lazy != rhs.lazy) {
                return lhs.lazy < rhs.lazy;
            }
            return strcmp(ggml_backend_buft_name(lhs.buft), ggml_backend_buft_name(rhs.buft)) < 0;
        }
    };

    std::map<ctx_key, ggml_context_ptr, ctx_key_comparator> ctx_map;

    // The STORAGE tables' tensors: metadata only, in no buffer, so neither a buffer allocation, the load's measure nor
    // load_all_data ever sees them. Kept out of ctx_map for that reason, and moved to the model in load_tensors.
    ggml_context_ptr storage_ctx;
    ggml_tensor *    create_storage_tensor(const std::string & name, const ggml_tensor * cur);

    // buffer types of the matmul weights, their scales are placed with them
    std::unordered_map<std::string, ggml_backend_buffer_type_t> matmul_weight_bufts;

    // track tensors that had to be moved for debugging:
    size_t n_tensors_moved = 0;
    std::string first_tensor_moved_name;
    std::string first_tensor_moved_type_name;
    ggml_backend_buffer_type_t first_moved_from_buft = nullptr;
    ggml_backend_buffer_type_t first_moved_to_buft = nullptr;

    // llama.cpp-lufn: `-ot <pattern>=CPU` is resolved through make_cpu_buft_list(), whose
    // FIRST entries are the first device's host buffer types -- SYCL_Host on this fork, after
    // SYCL_Mapped on a load that maps files -- ahead of the CPU_REPACK extras and the plain CPU
    // buft. select_weight_buft() returns the first entry whose device accepts the op (SYCL_Mapped
    // only for a weight the plan backs FILE_MAPPED), so a CPU override silently lands in host
    // memory that the GPU still executes from, pinned or file-mapped, and reaches the CPU backend
    // only for the ops the SYCL device declines. Nothing said so: two runs asking for 96 and 144 layers
    // both put the same 45 MB on CPU. Count the downgrades here so done_getting_tensors()
    // can refuse loudly. Note `ggml_backend_buft_is_host()` cannot be the discriminator --
    // SYCL_Host IS host memory; the question is which DEVICE owns the buffer type.
    size_t                     n_cpu_override_downgraded      = 0;
    size_t                     cpu_override_downgraded_bytes  = 0;
    std::string                first_cpu_override_downgraded_name;
    ggml_backend_buffer_type_t first_cpu_override_downgraded_buft = nullptr;

    // llama.cpp-ir18: dense weights the SYCL planner destined for the host that we
    // therefore materialized in a CPU-BACKEND-owned buffer type (CPU_REPACK where it
    // applies) instead of SYCL_Host, so the processor that executes them also chose
    // their layout. Reported once by done_getting_tensors().
    size_t                     n_host_planned_cpu_owned     = 0;
    size_t                     host_planned_cpu_owned_bytes = 0;
    std::string                first_host_planned_cpu_owned_name;
    ggml_backend_buffer_type_t first_host_planned_cpu_owned_buft = nullptr;

    // Weights the SYCL plan backs FILE_MAPPED that create_tensor still bound to another SYCL host buffer type: a
    // pinned copy the plan never charged (design 5efe §4.3). Counted per load, reported once by done_getting_tensors().
    size_t                     n_planned_mapped_unserved     = 0;
    size_t                     planned_mapped_unserved_bytes = 0;
    std::string                first_planned_mapped_unserved_name;
    ggml_backend_buffer_type_t first_planned_mapped_unserved_buft = nullptr;

    llama_model_loader(
        struct gguf_context * metadata,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits, // optional, only need if the split does not follow naming scheme
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(const std::string & key, T & result, bool required = true);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_arr(const std::string & key, std::vector<T> & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required = true);

    template<typename T>
    bool get_arr(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_key(const std::string & key, T & result, bool required = true);

    template<typename T>
    bool get_key(enum llm_kv kid, T & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required = true);

    template<typename T>
    bool get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required = true);

    bool get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required = true);

    std::string get_arch_name() const;

    enum llm_arch get_arch() const;

    const llama_tensor_weight * get_weight(const char * name) const;

    const llama_tensor_weight & require_weight(const char * name) const;

    struct ggml_tensor * get_tensor_meta(const char * name) const;

    struct ggml_tensor * require_tensor_meta(const std::string & name) const;

    const struct ggml_tensor * check_tensor_dims(
            const std::string & name,
            const std::vector<int64_t> & ne,
            bool required,
            bool allow_reshape) const;

    struct ggml_tensor * create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    void done_getting_tensors(bool partial = false) const;

    // Whether this SYCL load maps its model files: the fact on the bound load's staged plan, which the staging proc
    // derived from the inventory's resolved use_mmap (design 5efe §4.3). false before the plan is staged.
    bool sycl_load_maps_files() const;

    // Whether a weight bound to `buft` is served from the model file's mapping: for a SYCL buffer type, once this load
    // staged a plan, the plan's backing for that weight (planned_file_mapped, which create_tensor asks once); use_mmap
    // otherwise. create_tensor never consults use_mmap for a SYCL weight (design 5efe §4.3).
    bool weight_maps_files(ggml_backend_buffer_type_t buft, bool planned_file_mapped) const;

    // The value GGML_SYCL_HOST_WEIGHT_LAYOUT resolved to, as the SYCL inventory carries it (enum
    // ggml_sycl_host_weight_layout: off, cpu, the default, where a planner-host dense weight is repacked into a
    // CPU-owned buffer, or plain, a CPU-owned buffer in the file layout). Carried in the inventory, so the planner
    // charges the buffers this loader binds instead of reading the variable itself.
    static uint8_t host_weight_layout_sycl();

    void init_mappings(bool prefetch = true, llama_mlocks * mlock_mmaps = nullptr);

    // byte range within a mapped file
    struct mapping_range {
        size_t first; // inclusive
        size_t last;  // exclusive
    };

    // sorted, non-overlapping ranges of file 'idx' that back the tensors of 'ctx'
    // ranges owned by other contexts are excluded, so that a buffer wrapping them won't pin
    // data that this context never reads (lazy tensors, -cmoe tensors, ...)
    std::vector<mapping_range> get_mapping_ranges(uint32_t idx, ggml_context * ctx) const;

    // release a weight's mmap pages
    void unmap_weight(const llama_tensor_weight & w) const;

    // read a byte range of a weight's data
    // with mmap, returns a pointer into the mapping, otherwise reads into buf and returns buf
    const void * load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const;

    // Returns false if cancelled by progress_callback
    bool load_all_data(
            struct ggml_context * ctx,
            std::vector<ggml_backend_buffer_t> & bufs,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);

    std::string ftype_name() const;

    void print_info() const;
};
