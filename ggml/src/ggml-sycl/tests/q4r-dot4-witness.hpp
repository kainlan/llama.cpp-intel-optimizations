#pragma once

// Private single-capture diagnostic. Only the submitting thread touches this ledger;
// asynchronous errors reach it at the backend's existing synchronize boundary.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace q4r {
constexpr size_t       budget   = 8 * 1024 * 1024;
constexpr const char * ple_name = "blk.1.ple_conv1d.weight";

struct owner {
    uint64_t model, txn;
    uint32_t slot;
    uint64_t generation;

    bool operator==(const owner & b) const {
        return model == b.model && txn == b.txn && slot == b.slot && generation == b.generation;
    }
};

struct binding {
    owner        model;
    uint64_t     context;
    const void * queue;
    int          device;

    bool operator==(const binding & b) const {
        return model == b.model && context == b.context && queue == b.queue && device == b.device;
    }
};

struct record {
    uint64_t graph, drain;
    int      tokens, width, count;
    size_t   bytes;
};

class witness {
  public:
    bool configure(const char * role, bool replay) {
        if (enabled_ || !role || std::strcmp(role, replay ? "tiled-replay" : "serial-reference") != 0) {
            return fail();
        }
        enabled_ = true;
        serial_  = !replay;
        return valid_;
    }

    bool bind(owner model, const void * weight) {
        if (!enabled_ || weight_ || !weight || !model.model || !model.txn || model.slot == UINT32_MAX ||
            !model.generation) {
            return fail();
        }
        engine_.model = model;
        weight_       = weight;
        return valid_;
    }

    bool begin(int step, int tokens) {
        if (!weight_ || active_ || step != step_ || step >= 128 || tokens != (step ? 1 : 1766)) {
            return fail();
        }
        active_ = true;
        return valid_;
    }

    bool walk(int device, size_t planned, size_t demand, size_t held) {
        return (valid_ && device == 0 && planned == budget && demand <= budget && (held == 0 || held == budget)) ||
               fail();
    }

    bool acquire(int device, size_t planned, size_t request, size_t held, unsigned allocs, unsigned growths) {
        return (walk(device, planned, request, held) && request && held == budget && allocs == 1 && growths == 0) ||
               fail();
    }

    // Zero denotes refusal. Never let the observed graph or the caller choose the expected tile size.
    int start(binding b, const void * weight, uint64_t graph, int64_t tokens, int64_t normal_batch, bool direct) {
        if (!valid_ || !active_ || open_ || submitted_ >= expected() || !direct || weight != weight_ ||
            !(b.model == engine_.model) || !b.context || !b.queue || b.device != 0 || !graph ||
            (submitted_ && (!(b == engine_) || graph <= rows_[submitted_ - 1].graph)) ||
            tokens != (step_           ? 1 :
                       submitted_ == 3 ? 230 :
                                         512) ||
            normal_batch != (step_ ? 8192 : 2048)) {
            fail();
            return 0;
        }
        engine_            = b;
        const int    width = step_ ? 8192 : serial_ ? 1 : 2048;
        const size_t bytes = (size_t(tokens) * width * 8 + 255) / 256 * 256;
        rows_[submitted_]  = { graph, 0, int(tokens), width, 0, bytes };
        open_              = true;
        return width;
    }

    bool executed(int64_t first, int64_t width, size_t bytes) {
        if (!valid_ || !open_) {
            return fail();
        }
        auto & r = rows_[submitted_];
        if (width != r.width || first != r.width * r.count || first >= 8192 || bytes != r.bytes) {
            return fail();
        }
        ++r.count;
        return true;
    }

    bool submitted() {
        if (!valid_ || !open_ || rows_[submitted_].count * rows_[submitted_].width != 8192) {
            return fail();
        }
        open_ = false;
        ++submitted_;
        return true;
    }

    // Only a successful full stream drain covers the submitted prefix. A scheduler
    // split can synchronize before a PLE call, or several splits after one.
    void drain(binding b, uint64_t graph, bool deferred) {
        if (!active_ || deferred || !(b == engine_)) {
            return;
        }
        while (completed_ < submitted_ && rows_[completed_].graph <= graph) {
            rows_[completed_++].drain = graph;
        }
    }

    bool end() {
        if (!valid_ || !active_ || open_ || submitted_ != expected() || completed_ != submitted_) {
            return fail();
        }
        ++step_;
        active_ = false;
        return true;
    }

    bool fail() {
        valid_ = false;
        return false;
    }

    bool complete() const { return valid_ && !active_ && step_ == 128; }

    bool enabled() const { return enabled_; }

    bool active() const { return active_; }

    bool valid() const { return valid_; }

    bool matches(const void * weight) const { return active_ && weight == weight_; }

    const binding & engine() const { return engine_; }

    const std::array<record, 131> & rows() const { return rows_; }

  private:
    friend struct opportunity;

    size_t expected() const { return size_t(step_) + 4; }

    bool                    enabled_ = false, valid_ = true, active_ = false, serial_ = false, open_ = false;
    int                     step_      = 0;
    size_t                  submitted_ = 0, completed_ = 0;
    const void *            weight_ = nullptr;
    binding                 engine_{};
    std::array<record, 131> rows_{};
};

// Bracket the outer dispatch, including exits before the small-dot admission test.
// A declined or misrouted PLE must not disappear from an otherwise complete history.
struct opportunity {
    opportunity(witness & w, const void * weight, const char * name, bool decode) : ledger(w) {
        if (!w.active()) {
            return;
        }
        const bool named = name && std::strcmp(name, ple_name) == 0;
        if (named != w.matches(weight) || (named && decode != (w.step_ != 0))) {
            w.fail();
        }
        if (named) {
            target = w.submitted_ + 1;
        }
    }

    ~opportunity() {
        if (target && ledger.submitted_ != target) {
            ledger.fail();
        }
    }

  private:
    witness & ledger;
    size_t    target = 0;
};

// Defined once by the embedded backend, never exported by the ordinary library.
extern witness capture;
bool           clean_teardown();
}  // namespace q4r
