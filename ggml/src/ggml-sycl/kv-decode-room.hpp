#pragma once

// The device room of the decode KV (design section 8 of docs/design/sycl-kv-commits-with-fill.md): for the KV layers
// whose KV goes to host memory, one bounded device slot each for the K, V and indexer rows of the cells decode writes.
// The planner takes the room before it places routed experts, so it is charged once, in the same ledger as every other
// term. SYCL-free, so test-kv-runtime-demotion drives it (link kv-runtime-demotion.cpp for plan_device_kv_fit).

#include "kv-runtime-demotion.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ggml_sycl {

static constexpr uint32_t KV_DECODE_ROOM_CELLS     = 8192;  // the cells a layer gets when the context has them
static constexpr uint32_t KV_DECODE_ROOM_CELL_STEP = 256;   // llama's KV cell padding
// Every tensor of a room buffer starts at this; ggml-sycl.cpp asserts it equals its buffer base alignment. A row
// tensor of a whole number of cell steps is a multiple of it, so a layer's padded bytes are the plain sum of its rows.
static constexpr size_t   KV_DECODE_ROOM_ALIGNMENT = 128;
static_assert(KV_DECODE_ROOM_CELL_STEP % KV_DECODE_ROOM_ALIGNMENT == 0, "a room row tensor needs no padding");

// What the caller already knows about the context that makes llama_kv_room::create refuse it: the bits of
// ggml_sycl_tensor_inventory::kv_decode_room_hints. A clear bit is "not known", never "fine to refuse".
static constexpr uint8_t KV_DECODE_ROOM_HINT_SPLIT_STREAMS = 1;  // more than one KV stream
static constexpr uint8_t KV_DECODE_ROOM_HINT_NO_FLASH_ATTN = 2;  // the V cache is transposed
static constexpr uint8_t KV_DECODE_ROOM_HINT_NOT_F16       = 4;  // K or V is not F16
static constexpr uint8_t KV_DECODE_ROOM_HINT_NVFP4         = 8;  // K and V are both NVFP4

enum class kv_decode_room_refusal {
    NONE,           // held
    OFF,            // nobody asked
    NO_CONTEXT,     // the context is smaller than one cell step
    KV_ON_DEVICE,   // no layer's attention KV goes to host memory
    SWA_LAYER,      // a sliding-window layer would need a slot; the room holds full-attention layers only
    MULTI_DEVICE,   // a multi-device plan holds no room
    DOES_NOT_FIT,   // the bytes are not reservable before the experts
    SPLIT_STREAMS,  // the context will have more than one KV stream
    NO_FLASH_ATTN,  // the context runs without flash attention
    KV_TYPE,        // the context's K and V are neither both F16 nor both NVFP4
};

inline const char * kv_decode_room_refusal_name(kv_decode_room_refusal r) {
    switch (r) {
        case kv_decode_room_refusal::NONE:
            return "held";
        case kv_decode_room_refusal::OFF:
            return "off";
        case kv_decode_room_refusal::NO_CONTEXT:
            return "context smaller than one 256-cell step";
        case kv_decode_room_refusal::KV_ON_DEVICE:
            return "no attention KV goes to host memory";
        case kv_decode_room_refusal::SWA_LAYER:
            return "a sliding-window layer would need a slot";
        case kv_decode_room_refusal::MULTI_DEVICE:
            return "the plan uses more than one device";
        case kv_decode_room_refusal::DOES_NOT_FIT:
            return "the room does not fit the free device budget";
        case kv_decode_room_refusal::SPLIT_STREAMS:
            return "the context will have more than one KV stream";
        case kv_decode_room_refusal::NO_FLASH_ATTN:
            return "the context runs without flash attention";
        case kv_decode_room_refusal::KV_TYPE:
            return "the context's K and V are neither both F16 nor both NVFP4";
    }
    return "unknown";
}

// The room's cells a layer: `wanted`, or the context when it is smaller, down to a multiple of the cell step.
inline uint32_t kv_decode_room_cells(uint32_t n_ctx, uint32_t wanted) {
    return std::min(n_ctx, wanted) / KV_DECODE_ROOM_CELL_STEP * KV_DECODE_ROOM_CELL_STEP;
}

// The cells a layer's room is planned with; 0 asks for none. `env` is GGML_SYCL_KV_DECODE_ROOM: only `0`
// turns the room off (llama.cpp-s3fq). `arch_has_room` is libllama's answer that the model's architecture builds one.
inline uint32_t kv_decode_room_wanted_cells(const char * env, bool arch_has_room) {
    return arch_has_room && (env == nullptr || std::strcmp(env, "0") != 0) ? KV_DECODE_ROOM_CELLS : 0;
}

struct kv_decode_room_slot {
    uint32_t slot      = 0;  // the KV cache slot it serves
    size_t   k_bytes   = 0;
    size_t   v_bytes   = 0;
    size_t   idx_bytes = 0;

    size_t bytes() const { return k_bytes + v_bytes + idx_bytes; }
};

struct kv_decode_room {
    uint32_t                         n_cells = 0;  // cells a layer; 0 = no room
    size_t                           bytes   = 0;  // every slot
    std::vector<kv_decode_room_slot> slots;
    kv_decode_room_refusal           refusal = kv_decode_room_refusal::OFF;

    bool held() const { return refusal == kv_decode_room_refusal::NONE; }
};

// llama's KV room serves one stream (llama_kv_room::create), so a context with more takes no room.
inline bool kv_decode_room_serves(bool kv_unified, uint32_t n_seq_max) {
    return kv_unified || n_seq_max <= 1;
}

// The room's bytes a live free figure of `device` must not count as free: the planned room of `room_device`, for a
// context that takes it, while its slots are not held. Held slots are allocations, so the free figure is net of them
// already, and a context that joins them takes nothing more.
inline size_t kv_decode_room_unheld_bytes(const kv_decode_room & room,
                                          int                    room_device,
                                          int                    device,
                                          bool                   slots_held,
                                          bool                   serves) {
    return room.held() && serves && !slots_held && device == room_device ? room.bytes : 0;
}

// The slot allocations kv_decode_room_unheld_bytes() counts, in the order they are made.
inline std::vector<size_t> kv_decode_room_unheld_slot_bytes(const kv_decode_room & room,
                                                            int                    room_device,
                                                            int                    device,
                                                            bool                   slots_held,
                                                            bool                   serves) {
    std::vector<size_t> bytes;
    if (kv_decode_room_unheld_bytes(room, room_device, device, slots_held, serves) != 0) {
        for (const kv_decode_room_slot & slot : room.slots) {
            bytes.push_back(slot.bytes());
        }
    }
    return bytes;
}

// One KV cache slot, indexed by slot in kv_decode_room_input::slots.
struct kv_decode_room_slot_input {
    bool   executes_on_device = false;  // its weight layer is on the planning device
    bool   swa                = false;
    size_t kv_bytes           = 0;      // K, V and indexer at the context's n_ctx; 0 = no KV of its own
    int    kv_device          = -1;     // where the plan placed its KV at the planning n_ctx, -1 = host
    size_t k_row              = 0;      // bytes per cell of its K, V and indexer rows
    size_t v_row              = 0;
    size_t idx_row            = 0;
};

struct kv_decode_room_input {
    uint32_t wanted_cells  = 0;         // 0 = the switch is off
    uint8_t  hints         = 0;         // KV_DECODE_ROOM_HINT_* bits of the context the model opens with
    uint32_t n_ctx_context = 0;         // the context the model opens with
    int      device        = -1;        // the planning device
    size_t   kv_capacity   = 0;         // the KV the plan already charges on the device, its context room included
    size_t   remaining     = 0;         // the budget left before the routed experts
    size_t   pack_bound    = SIZE_MAX;  // at most what the routed experts charge; SIZE_MAX = unknown
    std::vector<kv_decode_room_slot_input> slots;
};

// The slots whose attention KV the context will hold on the host tier while their layer runs on the device, when a
// room of `room_bytes` is taken: the runtime context transaction's own demotion (plan_device_kv_fit) against the KV
// the plan charges plus what the experts leave free.
inline std::vector<uint32_t> kv_decode_room_host_slots(const kv_decode_room_input & in, size_t room_bytes) {
    const size_t left = in.remaining > room_bytes ? in.remaining - room_bytes : 0;
    const size_t free = in.pack_bound == SIZE_MAX || left <= in.pack_bound ? 0 : left - in.pack_bound;

    kv_device_fit_input fit;
    fit.device     = in.device;
    fit.capacity   = in.kv_capacity > SIZE_MAX - free ? SIZE_MAX : in.kv_capacity + free;
    fit.demote_swa = true;
    for (const kv_decode_room_slot_input & s : in.slots) {
        fit.kv_device.push_back(s.kv_device);
        fit.layer_kv_bytes.push_back(s.kv_bytes);
        fit.swa_layer_mask.push_back(s.swa ? 1 : 0);
    }
    const std::vector<int> after = kv_device_after_demotion(fit.kv_device, plan_device_kv_fit(fit).demoted_layers);

    std::vector<uint32_t> host;
    for (size_t i = 0; i < in.slots.size(); ++i) {
        if (in.slots[i].executes_on_device && in.slots[i].kv_bytes > 0 && after[i] < 0) {
            host.push_back(static_cast<uint32_t>(i));
        }
    }
    return host;
}

inline kv_decode_room kv_decode_room_plan(const kv_decode_room_input & in) {
    kv_decode_room room;
    if (in.wanted_cells == 0) {
        return room;
    }
    auto refuse = [](kv_decode_room_refusal why) {
        kv_decode_room r;
        r.refusal = why;
        return r;
    };
    if (in.hints & KV_DECODE_ROOM_HINT_SPLIT_STREAMS) {
        return refuse(kv_decode_room_refusal::SPLIT_STREAMS);
    }
    if (in.hints & KV_DECODE_ROOM_HINT_NO_FLASH_ATTN) {
        return refuse(kv_decode_room_refusal::NO_FLASH_ATTN);
    }
    if ((in.hints & KV_DECODE_ROOM_HINT_NOT_F16) != 0 && (in.hints & KV_DECODE_ROOM_HINT_NVFP4) == 0) {
        return refuse(kv_decode_room_refusal::KV_TYPE);
    }
    const uint32_t cells = kv_decode_room_cells(in.n_ctx_context, in.wanted_cells);
    if (cells == 0) {
        return refuse(kv_decode_room_refusal::NO_CONTEXT);
    }
    std::vector<uint32_t> host = kv_decode_room_host_slots(in, 0);
    if (host.empty()) {
        return refuse(kv_decode_room_refusal::KV_ON_DEVICE);
    }
    // The room takes budget from the KV fit, which can move more layers to the host; each gets a slot too. The set
    // only grows, so this ends.
    for (;;) {
        room = kv_decode_room();
        for (const uint32_t i : host) {
            const kv_decode_room_slot_input & s = in.slots[i];
            if (s.swa) {
                return refuse(kv_decode_room_refusal::SWA_LAYER);
            }
            kv_decode_room_slot slot;
            slot.slot      = i;
            slot.k_bytes   = s.k_row * cells;
            slot.v_bytes   = s.v_row * cells;
            slot.idx_bytes = s.idx_row * cells;
            room.bytes += slot.bytes();
            room.slots.push_back(slot);
        }
        if (room.bytes > in.remaining) {
            return refuse(kv_decode_room_refusal::DOES_NOT_FIT);
        }
        std::vector<uint32_t> next = kv_decode_room_host_slots(in, room.bytes);
        if (next.size() == host.size()) {
            break;
        }
        host = std::move(next);
    }
    room.n_cells = cells;
    room.refusal = kv_decode_room_refusal::NONE;
    return room;
}

}  // namespace ggml_sycl
