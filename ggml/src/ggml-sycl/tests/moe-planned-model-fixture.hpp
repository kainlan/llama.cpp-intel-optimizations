// What the planned-model MoE prompt device tests share: test-moe-pp-batched-dequant.cpp, which runs one MUL_MAT_ID
// prompt op per expert type on such a model, test-moe-pp-staging-refusal.cpp, whose --direct-reentry mode runs two
// prompt nodes on its NVFP4 gate, and test-moe-bf16-grouped-device.cpp, which runs BF16 prompt nodes on the grouped
// arm beside an NVFP4 companion. It holds the model's shape, its quantized experts, the inventory libllama stages for
// it with the PP MoE ring fields libllama computes for that shape, and the model's lifecycle as libllama drives it
// through the public entry points. Each test keeps its own shape, tensor names, cases, main() and every skip path, and
// includes it once.
#pragma once

#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace moe_planned_fixture {

inline void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

inline size_t align_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// A planned model's expert tensors and the context its load is planned for: `count` tensors (at most 3) named `names`,
// each `n_experts` experts of `n_out` rows of `n_in` values of `type`, sharing one shape, so the first of them, the one
// the tests run, is representative.
//
// A companion, when `companion_type` names one, is one more expert tensor of the same shape, named `companion_name`,
// of that type, filled with zero bytes and never run. The load plans the PP MoE oneDNN ring only for a model with an
// expert of a type a ring consumer runs (ggml_sycl_inventory_ring_has_consumer), so a model of BF16 experts, which no
// consumer runs, plans none; a companion of such a type (NVFP4, say) makes the load plan the ring an Inkling 2 Mini
// load plans for its NVFP4 layers. It draws nothing from the test's generator, so the experts' bytes do not change.
struct planned_shape {
    ggml_type            type;
    int                  n_experts;
    int                  n_used;
    int                  n_in;   // k: the expert weight's row length, the activation's width
    int                  n_out;  // m: output rows per expert
    const char * const * names;
    int                  count;
    uint32_t             n_ctx;
    uint32_t             n_ubatch;
    ggml_type            companion_type = GGML_TYPE_COUNT;  // GGML_TYPE_COUNT: no companion
    const char *         companion_name = nullptr;
    const char *         router_name    = nullptr;          // Optional dense F32 [n_in, n_experts], not another expert.
    bool                 decode_only    = false;            // Single-token fixture without a prompt scratch ring.
};

inline bool planned_has_companion(const planned_shape & shape) {
    return shape.companion_type != GGML_TYPE_COUNT;
}

// The expert tensors and the companion, if any.
inline int planned_tensor_count(const planned_shape & shape) {
    return shape.count + (planned_has_companion(shape) ? 1 : 0);
}

// Tensor `i` of the model, below planned_tensor_count: an expert tensor below `count`, the companion at `count`.
inline ggml_type planned_tensor_type(const planned_shape & shape, int i) {
    return i == shape.count ? shape.companion_type : shape.type;
}

inline const char * planned_tensor_name(const planned_shape & shape, int i) {
    return i == shape.count ? shape.companion_name : shape.names[i];
}

inline size_t planned_tensor_bytes(const planned_shape & shape, int i) {
    return ggml_row_size(planned_tensor_type(shape, i), shape.n_in) * shape.n_out * shape.n_experts;
}

// One expert tensor's quantized bytes at `shape`, from values drawn uniformly in [-0.5, 0.5) from `rng`, with no
// importance matrix.
inline std::vector<uint8_t> planned_expert_bytes(const planned_shape & shape, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float>                    weight_f32(size_t(shape.n_experts) * shape.n_out * shape.n_in);
    for (float & v : weight_f32) {
        v = 0.5f * dist(rng);
    }
    std::vector<uint8_t> bytes(ggml_row_size(shape.type, shape.n_in) * shape.n_out * shape.n_experts);
    const size_t         written = ggml_quantize_chunk(shape.type, weight_f32.data(), bytes.data(), 0,
                                                       int64_t(shape.n_experts) * shape.n_out, shape.n_in, nullptr);
    require(written == bytes.size(), std::string("quantize wrote a short buffer for ") + ggml_type_name(shape.type));
    return bytes;
}

// libllama's WOQ weight slot for one expert of `n_out` rows of `n_in` values of `type`
// (llama_model_sycl_populate_inventory): the nibble plane, then the scale plane, each 256-aligned. NVFP4's scales are
// f16, one per 16 values; every other type plans MXFP4's e8m0 scales, one byte per 32 values.
inline size_t planned_woq_slot_bytes(ggml_type type, int n_in, int n_out) {
    const size_t scale_bytes =
        type == GGML_TYPE_NVFP4 ? size_t(n_in / 16) * n_out * sizeof(ggml_fp16_t) : size_t(n_in / 32) * n_out;
    return align_256(size_t(n_out) * (n_in / 2)) + align_256(scale_bytes);
}

// The inventory libllama stages for a planned model: its expert tensors, with the PP MoE ring fields libllama computes
// for them with GGML_SYCL_MOE_PP_WOQ at its default (on): weight slots sized for the largest WOQ slot of any of its
// expert tensors, the companion included, about a quarter of every expert in f16.
struct planned_inventory {
    ggml_sycl_tensor_info        tensors[5]{};  // Three expert tensors, optional companion and dense router.
    ggml_sycl_tensor_inventory   inventory{};
    ggml_sycl_placement_envelope envelope{};

    explicit planned_inventory(const planned_shape & shape) {
        require(shape.count >= 1 && shape.count <= 3, "a planned model holds one to three expert tensors");
        require(!planned_has_companion(shape) || shape.companion_name != nullptr, "a companion tensor needs a name");
        envelope = ggml_sycl_placement_envelope{ shape.n_ctx, shape.n_ubatch, 1, -1 };
        for (int i = 0; i < planned_tensor_count(shape); ++i) {
            tensors[i].name  = planned_tensor_name(shape, i);
            tensors[i].type  = planned_tensor_type(shape, i);
            tensors[i].ne[0] = shape.n_in;
            tensors[i].ne[1] = shape.n_out;
            tensors[i].ne[2] = shape.n_experts;
            tensors[i].ne[3] = 1;
            tensors[i].size  = planned_tensor_bytes(shape, i);
            inventory.total_size += tensors[i].size;
        }
        inventory.tensors       = tensors;
        inventory.count         = planned_tensor_count(shape);
        if (shape.router_name) {
            // A plan containing only expert entries has no dense layer placement for the router.
            auto & router = tensors[inventory.count++];
            router.name   = shape.router_name;
            router.type   = GGML_TYPE_F32;
            router.ne[0]  = shape.n_in;
            router.ne[1]  = shape.n_experts;
            router.ne[2] = router.ne[3] = 1;
            router.size                 = ggml_row_size(router.type, shape.n_in) * shape.n_experts;
            inventory.total_size += router.size;
        }
        inventory.n_expert      = shape.n_experts;
        inventory.n_expert_used = shape.n_used;
        inventory.n_layer       = 1;
        inventory.n_ctx         = shape.n_ctx;
        inventory.n_ubatch      = shape.n_ubatch;
        if (shape.decode_only) {
            require(shape.n_ubatch == 1, "decode-only inventory requires a single-token microbatch");
            return;
        }

        // libllama plans the largest WOQ slot over every expert tensor, each by its own type and shape, so a BF16 model
        // with an NVFP4 companion plans NVFP4's slot.
        size_t woq_slot = 0;
        for (int i = 0; i < planned_tensor_count(shape); ++i) {
            woq_slot = std::max(woq_slot,
                                planned_woq_slot_bytes(tensors[i].type, int(tensors[i].ne[0]), int(tensors[i].ne[1])));
        }
        inventory.pp_moe_onednn_weight_slot_bytes        = woq_slot * shape.n_experts;
        // One scratch row: n_in half floats in, n_out floats out. The backend sizes the activation and output slots
        // from these and the expert counts, so the loader leaves both slots 0 and plans only the weight slot.
        inventory.pp_moe_onednn_activation_bytes_per_row = size_t(shape.n_in) * sizeof(ggml_fp16_t);
        inventory.pp_moe_onednn_output_bytes_per_row     = size_t(shape.n_out) * sizeof(float);
        inventory.pp_moe_onednn_activation_slot_bytes    = 0;
        inventory.pp_moe_onednn_output_slot_bytes        = 0;
        inventory.pp_moe_onednn_ring_depth               = 1;
        inventory.pp_moe_onednn_scratch_bytes            = inventory.pp_moe_onednn_weight_slot_bytes;
    }
};

// A planned model's lifecycle, as libllama drives it through the public entry points: stage the inventory plan,
// register and fill the weights while the load is open, commit (its preload materializes the experts on the card in
// the layout the planner chose), activate the plan, and bind an execution context and the runtime context to a backend
// on the pinned card. As in libllama, the execution context and its backend die before the model.
struct planned_model {
    ggml_backend_t            backend = nullptr;
    ggml_sycl_load_txn        load{};
    bool                      load_open = false;
    ggml_sycl_model_token     model{};
    ggml_sycl_exec_context_id context{};
    ggml_context *            weight_ctx    = nullptr;
    ggml_backend_buffer_t     weight_buffer = nullptr;
    ggml_tensor *             gate          = nullptr;  // the first expert tensor, the one the tests run
    ggml_tensor *             companion     = nullptr;  // the companion tensor, when the shape names one
    ggml_tensor *             router        = nullptr;  // dense router in the same model slot
    std::vector<uint8_t>      gate_bytes;               // the first expert tensor's bytes, for the CPU reference

    // `split_path` names the model's one split: a test that loads several models in one process names each its own, so
    // no two share a file identity. `rewrite`, where set, edits the quantized bytes before they fill the tensors.
    planned_model(const planned_shape &                               shape,
                  const std::string &                                 split_path,
                  std::mt19937 &                                      rng,
                  const std::function<void(std::vector<uint8_t> &)> & rewrite     = {},
                  const std::vector<float> &                          router_data = {}) {
        require(router_data.size() == (shape.router_name ? size_t(shape.n_in) * shape.n_experts : 0),
                "router data does not match inventory");
        try {
            require(ggml_backend_sycl_model_load_begin(&load) == GGML_SYCL_LIFECYCLE_OK, "load begin failed");
            load_open = true;
            planned_inventory fixture(shape);
            const auto        stage =
                ggml_backend_sycl_stage_load_inventory_plan(&fixture.inventory, &fixture.envelope, false);
            require(stage == GGML_SYCL_LIFECYCLE_OK,
                    "inventory staging result=" + std::to_string(static_cast<int>(stage)));
            // Staging uses temporary backends; the retained backend is created after it, so load_end's exact-queue
            // lookup cannot observe a transient context that was cleared.
            backend = ggml_backend_sycl_init(0);
            require(backend != nullptr, "ggml_backend_sycl_init(0) returned null");
            load_weights(shape, fixture, split_path, rng, rewrite, router_data);
            const auto commit = ggml_backend_sycl_model_load_end(load, true, &model);
            if (commit != GGML_SYCL_LIFECYCLE_BUSY) {
                load_open = false;
            }
            require(commit == GGML_SYCL_LIFECYCLE_OK, "load commit result=" + std::to_string(static_cast<int>(commit)));
            require(ggml_backend_sycl_activate_model_plan(model) == GGML_SYCL_LIFECYCLE_OK, "plan activation failed");
            require(ggml_backend_sycl_execution_context_create(&context) == GGML_SYCL_EXECUTION_OK,
                    "context create failed");
            require(ggml_backend_sycl_execution_context_bind_backend(backend, context) == GGML_SYCL_EXECUTION_OK,
                    "context bind failed");
            require(
                ggml_backend_sycl_set_runtime_context_for_model(backend, model, shape.n_ctx, shape.n_ubatch, 1,
                                                                /*kv_unified=*/false, /*swa_full=*/false,
                                                                /*flash_attn_enabled=*/true) == GGML_SYCL_LIFECYCLE_OK,
                "runtime context bind failed");
        } catch (...) {
            cleanup();
            throw;
        }
    }

    // What libllama's loader does for each weight, in its order: create the tensor and register its split's file
    // identity, its own identity, its host-weight row (only while weights are evictable, as the loader gates it) and
    // its usage while the load is open (register_sycl_tensor_metadata in src/llama-model-loader.cpp), allocate the
    // tensors in the device's SYCL host buffer type, then fill them. One quantization serves every tensor: only the
    // first runs, and the single-threaded IQ quantizers (IQ2_S, IQ1_M) dominate a test's time.
    void load_weights(const planned_shape &                               shape,
                      const planned_inventory &                           fixture,
                      const std::string &                                 split_path,
                      std::mt19937 &                                      rng,
                      const std::function<void(std::vector<uint8_t> &)> & rewrite,
                      const std::vector<float> &                          router_data) {
        const int        n_tensors = int(fixture.inventory.count);
        ggml_init_params params    = { size_t(n_tensors) * ggml_tensor_overhead(), nullptr, true };
        weight_ctx                 = ggml_init(params);
        require(weight_ctx != nullptr, "ggml_init for the weights failed");
        ggml_backend_dev_t dev        = ggml_backend_get_device(backend);
        ggml_tensor *      tensors[5] = {};
        // Use the staged dimensions and offsets for the entire split, including the optional router.
        const uint64_t     file_size  = fixture.inventory.total_size;
        size_t             offset     = 0;
        for (int i = 0; i < n_tensors; ++i) {
            const auto & info      = fixture.tensors[i];
            const char * name      = info.name;
            const bool   is_router = i == planned_tensor_count(shape);
            tensors[i]             = ggml_new_tensor_3d(weight_ctx, info.type, info.ne[0], info.ne[1], info.ne[2]);
            ggml_set_name(tensors[i], name);
            const size_t nbytes = ggml_nbytes(tensors[i]);
            ggml_backend_sycl_register_gguf_file_identity(0, split_path.c_str(), file_size);
            ggml_backend_sycl_register_weight_identity(tensors[i], 0, offset, nbytes, 0);
            if (ggml_backend_sycl_weights_evictable()) {
                ggml_backend_sycl_register_host_weight_tensor(dev, tensors[i]);
            }
            const auto usage = is_router ? GGML_SYCL_TENSOR_USAGE_MOE_GATE : GGML_SYCL_TENSOR_USAGE_MOE_EXPERT_WEIGHT;
            require(ggml_backend_sycl_try_register_weight_usage(name, usage),
                    std::string("usage registration refused for ") + name);
            offset += nbytes;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_sycl_host_buffer_type_for_device(dev);
        require(buft != nullptr, "no SYCL host buffer type for the pinned card");
        weight_buffer = ggml_backend_alloc_ctx_tensors_from_buft(weight_ctx, buft);
        require(weight_buffer != nullptr, "host weight buffer allocation failed");
        ggml_backend_buffer_set_usage(weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        gate_bytes = planned_expert_bytes(shape, rng);
        if (rewrite) {
            rewrite(gate_bytes);
        }
        for (int i = 0; i < shape.count; ++i) {
            ggml_backend_tensor_set(tensors[i], gate_bytes.data(), 0, gate_bytes.size());
        }
        gate = tensors[0];
        if (planned_has_companion(shape)) {
            companion = tensors[shape.count];
            const std::vector<uint8_t> zeros(ggml_nbytes(companion), 0);
            ggml_backend_tensor_set(companion, zeros.data(), 0, zeros.size());
        }
        if (shape.router_name) {
            router = tensors[planned_tensor_count(shape)];
            require(ggml_nbytes(router) == router_data.size() * sizeof(float), "router size mismatch");
            ggml_backend_tensor_set(router, router_data.data(), 0, ggml_nbytes(router));
        }
    }

    bool cleanup() noexcept {
        bool ok = true;
        if (context.value) {
            // Match llama_context_sycl_exec_drain_and_close: quiesce before taking the ticket, then
            // retire recorded graphs while a new epoch cannot start. A queue sync alone keeps leases.
            ggml_sycl_exec_drain_ticket             ticket{};
            ggml_sycl_exec_control_host_alloc_batch batch{};
            const auto rc = ggml_backend_sycl_execution_context_drain_terminal_events(context);
            if (rc == GGML_SYCL_EXECUTION_OK &&
                ggml_backend_sycl_execution_context_begin_drain(context, &ticket) == GGML_SYCL_EXECUTION_OK) {
                const auto wait = ggml_backend_sycl_execution_context_drain_terminal_events(context);
                ok              = false;
                if (ggml_backend_sycl_execution_context_extract_control_host_allocs(&ticket, &batch) ==
                    GGML_SYCL_EXECUTION_OK) {
                    const auto release =
                        ggml_backend_sycl_execution_context_release_control_host_allocs(ticket, &batch);
                    const auto finish = ggml_backend_sycl_execution_context_finish_drain(ticket, &batch);
                    ok                = wait == GGML_SYCL_EXECUTION_OK && release == GGML_SYCL_EXECUTION_OK &&
                         finish == GGML_SYCL_EXECUTION_OK;
                }
            } else {
                ok = rc == GGML_SYCL_EXECUTION_STALE;
            }
            context = {};
        }
        // Backend destruction drains the last prompt scratch claim and drops keyed segment owners.
        if (backend) {
            ggml_backend_free(backend);
            backend = nullptr;
        }
        // libllama frees the model's buffers before it reports the model unloaded (llama_model's destructor).
        if (weight_buffer) {
            ggml_backend_buffer_free(weight_buffer);
            weight_buffer = nullptr;
        }
        if (weight_ctx) {
            ggml_free(weight_ctx);
            weight_ctx = nullptr;
        }
        gate      = nullptr;
        companion = nullptr;
        router    = nullptr;
        if (model.model_id) {
            ok    = ggml_backend_sycl_model_unloaded_token(model) == GGML_SYCL_LIFECYCLE_OK && ok;
            model = {};
        } else if (load_open) {
            (void) ggml_backend_sycl_model_load_end(load, false, nullptr);
            load_open = false;
        }
        return ok;
    }

    ~planned_model() { cleanup(); }

    planned_model(const planned_model &)             = delete;
    planned_model & operator=(const planned_model &) = delete;
};

}  // namespace moe_planned_fixture
