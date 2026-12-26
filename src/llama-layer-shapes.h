#pragma once

#include "ggml.h"
#include "llama-cparams.h"
#include "llama-hparams.h"
#include "llama-memory.h"

#include <cstdint>
#include <string>
#include <vector>

// The shapes the memory's layer layout is published as (zhcn C7g, moua L4 "On the llama side, one function
// produces the shape").
//
// Which memory a model gets, and which layers each of its caches holds, is decided once, by
// llama_model::memory_policy(). llama_model::create_memory builds from that policy.
//
//   KV layers         one source: the caches decide each layer through llama_kv_layer_decide(), and
//                     llama_kv_layer_shapes() reads the same function, so the two cannot differ.
//   indexer layers    the same source: llama_memory_hybrid_idx builds its indexer key cache from
//                     llama_kv_idx_hparams(), and llama_kv_layer_shapes() decides those layers through
//                     llama_kv_layer_decide() with the same hparams and the policy's filter_idx.
//   recurrent layers  two statements of one rule: llama_memory_recurrent's constructor writes its own
//                     ggml_new_tensor_2d(type, hparams.n_embd_r() / n_embd_s(), n_rows) calls, and
//                     llama_rs_layer_shapes_for() restates the policy filter, the row count and the
//                     widths. Nothing in the build ties them; tests/test-layer-shapes.cpp does, by
//                     comparing every published layer with the r/s tensors the memory created
//                     (extent, element type and row count), and it counts the layers it compared so a run
//                     that compared none fails.
//
// tests/test-layer-shapes.cpp compares both against the tensors of every kind it can build.

struct llama_model;

// The memory classes create_memory chooses between.
enum llama_memory_kind {
    LLAMA_MEMORY_KIND_NONE,         // no memory (encoder-only and diffusion architectures)
    LLAMA_MEMORY_KIND_KV,           // llama_kv_cache
    LLAMA_MEMORY_KIND_ISWA,         // llama_kv_cache_iswa
    LLAMA_MEMORY_KIND_MSA,          // llama_kv_cache_msa
    LLAMA_MEMORY_KIND_DSA,          // llama_kv_cache_dsa
    LLAMA_MEMORY_KIND_DSA_ISWA,     // llama_kv_cache_dsa_iswa
    LLAMA_MEMORY_KIND_DSV4,         // llama_kv_cache_dsv4
    LLAMA_MEMORY_KIND_RECURRENT,    // llama_memory_recurrent
    LLAMA_MEMORY_KIND_HYBRID,       // llama_memory_hybrid
    LLAMA_MEMORY_KIND_HYBRID_ISWA,  // llama_memory_hybrid_iswa
    LLAMA_MEMORY_KIND_HYBRID_IDX,   // llama_memory_hybrid_idx
};

// What create_memory builds: the memory class, and the callbacks that class is constructed with. The
// callbacks capture the model and values copied out of the caller's arguments, never the arguments
// themselves, so a policy outlives the call that made it.
//
//   KV, ISWA          filter, and for ISWA also reuse, share and mem_other; KV also swa_type (the
//                     model's, or a single sliding-window cache for a model that masks every layer)
//   MSA               filter_idx
//   DSA, DSA_ISWA     filter (the MLA cache) and filter_aux (the indexer cache); DSA also reuse
//   RECURRENT         none: every layer
//   HYBRID*           filter (attention), filter_aux (recurrent), and for HYBRID_IDX filter_idx
struct llama_memory_policy {
    llama_memory_kind kind = LLAMA_MEMORY_KIND_NONE;

    llama_memory_i::layer_filter_cb filter;
    llama_memory_i::layer_filter_cb filter_aux;
    llama_memory_i::layer_filter_cb filter_idx;
    llama_memory_i::layer_reuse_cb  reuse;
    llama_memory_i::layer_share_cb  share;
    llama_memory_t                  mem_other = nullptr;
    llama_swa_type                  swa_type  = LLAMA_SWA_TYPE_NONE;
};

// Non-null for a kind the shape structs cannot describe, which create_memory's measure form (its no_alloc
// argument) refuses too: the name a refusal quotes. Null for every kind that has both forms. These kinds
// still build on dummy buffers for a model loaded with llama_model_params::no_alloc (params.no_alloc).
const char * llama_memory_kind_unsupported(llama_memory_kind kind);

// The hparams llama_memory_hybrid_idx's indexer key cache is built with: one key head of indexer_head_size per
// layer, no rotation (the cached keys are raw), and an MLA-shaped cache so it holds no V.
llama_hparams llama_kv_idx_hparams(const llama_hparams & hparams);

// The element type of the indexer key cache of a context whose K type is `type_k`. qwen4exp caches its keys and pooled
// keys in f16 whatever -ctk says, as its k-pool kernels and saved state read them so; the other indexers follow type_k.
ggml_type llama_kv_idx_type(llm_arch arch, ggml_type type_k);

// One layer of one llama_kv_cache.
struct llama_kv_layer_shape {
    uint32_t n_embd_k_gqa  = 0;
    uint32_t n_embd_v_gqa  = 0;  // after the V-cache padding; 0 for an MLA layer, which has no V
    uint32_t n_head_kv     = 0;
    uint32_t n_embd_head_k = 0;
    bool     has_kv        = false;  // false: filtered, shared, reused, or the model has no KV there
    bool     is_swa        = false;
};

// What llama_kv_cache's constructor does with one layer.
enum llama_kv_layer_role {
    LLAMA_KV_LAYER_NO_KV,     // hparams.has_kv(il) is false
    LLAMA_KV_LAYER_FILTERED,  // the cache's filter refuses it
    LLAMA_KV_LAYER_SHARED,    // it views the tensors of the layer `il_share` of another cache
    LLAMA_KV_LAYER_OWN,       // the cache creates K (and V) for it
};

struct llama_kv_layer_decision {
    llama_kv_layer_role  role     = LLAMA_KV_LAYER_NO_KV;
    int32_t              il_share = -1;
    llama_kv_layer_shape shape;  // meaningful for OWN
};

// The decision llama_kv_cache's constructor takes for layer `il`, and the widths it creates the tensors
// with. `has_other` is whether the cache has a source cache (mem_other) to share from.
llama_kv_layer_decision llama_kv_layer_decide(const llama_hparams &                   hparams,
                                              uint32_t                                il,
                                              bool                                    v_trans,
                                              const llama_memory_i::layer_filter_cb & filter,
                                              const llama_memory_i::layer_share_cb &  share,
                                              bool                                    has_other);

struct llama_kv_layer_shapes_result {
    ggml_type type_k   = GGML_TYPE_F16;
    ggml_type type_v   = GGML_TYPE_F16;
    ggml_type type_idx = GGML_TYPE_F16;  // llama_kv_idx_type() of the arch and type_k
    bool      v_trans  = false;
    bool      no_alloc = false;
    bool      sidecar  = false;  // the backend, not llama, knows whether it keeps a packed-K sidecar
    uint32_t  n_stream = 1;

    // Non-empty: the memory kind has tensors these shapes cannot describe, and `layers` is empty. A
    // publisher must refuse by this name, never publish a guess.
    std::string unsupported;

    // indexed by the model's layer index, size n_layer_all (empty when there is no KV cache)
    std::vector<llama_kv_layer_shape> layers;

    // The indexer key cache of a llama_memory_hybrid_idx: K only (n_embd_v_gqa 0), of type_idx, over the same
    // cells and streams as `layers`. Indexed like `layers`; empty when the memory has no indexer cache.
    std::vector<llama_kv_layer_shape> layers_idx;
};

// The KV layers of the memory create_memory builds for these arguments. Pure: it reads the model's
// hyperparameters and the policy, creates nothing and touches no device.
llama_kv_layer_shapes_result llama_kv_layer_shapes(const llama_model &         model,
                                                   const llama_memory_params & params_mem,
                                                   const llama_cparams &       cparams);

// Which layers own K/V in the memory a default context of this model builds (llama.cpp-8ecj): what the SYCL placement
// inventory publishes as each layer's KV kind, so the planner charges KV for exactly the layers the KV cache holds.
// `modelled` is false for the kinds llama_kv_layer_shapes() does not model (MSA, DSA, DSA_ISWA, DSV4), and the caller
// keeps hparams.has_kv(). When it is true, a layer whose `owns` is false has no K/V of its own: filtered (a hybrid
// model's recurrent layers), reused or shared, or the memory has no KV cache at all (a recurrent or encoder model).
// Which layers a cache owns does not depend on the cache type, the sequence count or flash attention, so the default
// context's answer holds for every main context of the model. It does depend on mem_other, which the default context
// leaves null: a context built over another context's memory does not own the layers it shares from there, so a
// Gemma 4 assistant context, which shares every layer from its target, owns none, while this answer says it owns them
// all, the same over-count. For such a model the SYCL inventory still charges KV its context will not allocate.
struct llama_kv_layer_owners {
    bool              modelled = false;
    std::vector<bool> owns;  // indexed by the model's layer index, size n_layer_all when modelled
    // The key width of the layer's indexer key cache (llama_memory_hybrid_idx, layers_idx above), 0 where the memory
    // keeps none: a second KV buffer over the same cells, which the SYCL inventory publishes beside the K/V widths so
    // the planner budgets it. Indexed like `owns`.
    std::vector<uint32_t> idx_k_width;
};

llama_kv_layer_owners llama_kv_layer_owners_default(const llama_model & model);

// One recurrent-state layer: exactly the arguments llama_memory_recurrent passes to ggml_new_tensor_2d
// for r_l and s_l.
struct llama_rs_layer_shape {
    uint32_t il       = 0;
    int32_t  type_r   = 0;
    int32_t  type_s   = 0;
    uint32_t n_embd_r = 0;
    uint32_t n_embd_s = 0;
    uint32_t n_rows   = 0;  // mem_size * (1 + n_rs_seq)
};

struct llama_rs_layer_shapes_result {
    std::string                       unsupported;  // as for the KV shapes
    std::vector<llama_rs_layer_shape> layers;
};

// The recurrent-state layers of the memory create_memory builds: those the policy keeps. `on_arena`
// says whether a layer's state lives on an arena device (a SYCL device); a layer that does not is left
// out, and with `offload` false the state lives on the CPU and the list is empty.
llama_rs_layer_shapes_result llama_rs_layer_shapes_for(const llama_model &         model,
                                                       const llama_memory_params & params_mem,
                                                       const llama_cparams &       cparams,
                                                       bool                        offload,
                                                       bool (*on_arena)(const llama_model &, uint32_t il));

// The same with the SYCL arena rule: the layer's device is a SYCL device.
llama_rs_layer_shapes_result llama_rs_layer_shapes(const llama_model &         model,
                                                   const llama_memory_params & params_mem,
                                                   const llama_cparams &       cparams,
                                                   bool                        offload);
