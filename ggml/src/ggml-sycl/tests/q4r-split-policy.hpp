#pragma once

// Private Q4R capture policy (llama.cpp-26jm). Host-only: no SYCL and no ggml types, so every rule here is tested
// without a device (tests/test-q4r-split-policy.cpp).
//
// The plain reference ran each decode split whole. A keyed split (graph_segment_cache) runs direct and fused on the
// first sight of its key, then records and replays its segments, which walk the split node by node and fuse nothing.
// The capture's eval callback slices every split into pieces, and the capture runs with graphs off, so without this
// policy every piece runs direct and fused. The policy gives each original split the arithmetic the plain run gave it:
//
//   - The scheduler hands the backend every whole split through graph_optimize before it computes any piece. The
//     backend registers it here (note_split). A piece is then located inside its registered split (enter): the first
//     piece must start at the split's first node, and each later one where the previous ended.
//   - On the first piece the backend builds the plain key on the whole split (the key function the plain run used)
//     and reports the phase and whether the split has a run worth a graph (plan). A payload-free copy of the plain
//     state machine then names the plain action: WARMUP or DIRECT -> FUSED, RECORD or REPLAY -> PER_NODE.
//   - The plain run keyed exactly the profitable decode splits of its decode steps: its counters show no unprofitable
//     key (so keyed splits were profitable) and 41 keyed calls in each decode step, and every capture step must find
//     that many profitable decode splits. A split under the backend's graph minimum never reaches a slot, so the
//     backend reports it as not profitable. Prompt steps are never changed (PASS).
//
// Every inconsistency latches a failure that names its cause. The plain profile below is an oracle: decisions never
// read it, and each step's counters must match it.

#include "../graph-segment-cache.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace q4r {

enum class split_mode {
    PASS,      // prompt step or a split the plain run did not key: run as the capture always did
    FUSED,     // keyed WARMUP or DIRECT: the plain run computed it direct, with adjacent fusions
    PER_NODE,  // keyed RECORD or REPLAY: the plain run walked it node by node
};

inline const char * split_mode_name(split_mode m) {
    switch (m) {
        case split_mode::PASS:
            return "pass";
        case split_mode::FUSED:
            return "fused";
        case split_mode::PER_NODE:
            return "per-node";
    }
    return "?";
}

// Steps whose keyed calls were not all replays. Every other decode step replays all `keyed` splits.
struct split_step_change {
    int step;  // zero-based capture step
    int warmups;
    int records;
};

struct split_profile {
    int                            steps = 0;  // capture steps, step 0 the prompt
    int                            keyed = 0;  // keyed calls in each decode step
    std::vector<split_step_change> changes;
};

// The archived plain run q4r-ple-8d264ae8b0/ple-replay (stderr SHA-256 20d93208..., profile 952829b6...):
// prediction 2 warmed 41 keys, prediction 3 recorded them, prediction 28 warmed the ten indexer_q splits again and
// prediction 29 recorded those. docs/backend/data/qwen4-b70-drift.py derives this table from the archive and checks it
// against this text.
inline split_profile plain_split_profile() {
    return {
        128, 41, { { 1, 41, 0 }, { 2, 0, 41 }, { 27, 10, 0 }, { 28, 0, 10 } }
    };
}

// What the backend reports for a split on its first piece, built on the whole split.
struct split_plan {
    std::vector<uintptr_t>              nodes;               // the split's node identities now, in order
    bool                                decode     = false;
    bool                                profitable = false;  // has a run worth a graph (the plain profitability)
    ggml_sycl::graph_segment_cache::key key{};               // the plain slot key; read only when keyed
    std::vector<int> fusable_cuts;  // positions c: nodes c-1 and c could be fused, so no piece may start at c
};

struct split_counts {
    int splits = 0, keyed = 0, warmups = 0, records = 0, replays = 0, directs = 0;
    int pieces[3] = { 0, 0, 0 };  // by split_mode
};

class split_policy {
  public:
    // Arms the policy for one capture whose profile the plain run produced. Once per process.
    bool arm(split_profile profile) {
        if (armed_ || profile.steps <= 0 || profile.keyed <= 0) {
            return fail("arm");
        }
        armed_   = true;
        profile_ = std::move(profile);
        return true;
    }

    bool armed() const { return armed_; }

    bool failed() const { return failed_; }

    const std::string & reason() const { return reason_; }

    // graph_optimize: one whole split, before any piece of it computes. A new split replaces every older one whose
    // node range it overlaps (a new graph in reused memory).
    void note_split(const void * base, const uintptr_t * nodes, int n) {
        if (!armed_ || failed_) {
            return;
        }
        if (!base || !nodes || n <= 0) {
            fail("invalid split");
            return;
        }
        const uintptr_t begin = reinterpret_cast<uintptr_t>(base);
        const uintptr_t end   = begin + size_t(n) * sizeof(void *);
        for (size_t i = 0; i < entries_.size();) {
            const entry & e = entries_[i];
            if (e.begin < end && begin < e.end()) {
                if (open_ == int(i)) {
                    fail("split replaced while open");
                    return;
                }
                entries_.erase(entries_.begin() + std::ptrdiff_t(i));
                if (open_ > int(i)) {
                    open_--;
                }
                continue;
            }
            ++i;
        }
        entries_.push_back({ begin, n, std::vector<uintptr_t>(nodes, nodes + n) });
    }

    struct piece {
        split_mode   mode  = split_mode::PASS;
        bool         first = false;  // the caller must call plan() before it computes
        const void * base  = nullptr;
        int          n     = 0;      // the whole split, when first
    };

    // One backend compute call while armed. False on a piece that is not the next one of a registered split.
    bool enter(const void * base, int n, piece & out) {
        out = piece{};
        if (!armed_ || failed_) {
            return false;
        }
        if (step_ < 0) {
            return fail("compute outside a step");
        }
        if (awaiting_plan_) {
            return fail("first piece without a plan");
        }
        if (awaiting_exec_) {
            return fail("per-node decision not executed");
        }
        if (!base || n <= 0) {
            return fail("invalid piece");
        }
        const uintptr_t at = reinterpret_cast<uintptr_t>(base);
        if (open_ >= 0) {
            const entry & e = entries_[size_t(open_)];
            if (at != e.begin + size_t(next_) * sizeof(void *)) {
                return fail("split left unfinished: key lost in slicing");
            }
            if (next_ + n > e.n) {
                return fail("piece runs past its split");
            }
            if (mode_ != split_mode::PER_NODE && is_fusable_cut(next_)) {
                return fail("callback cut a fusion pair");
            }
            return advance(n, out);
        }
        for (size_t i = entries_.size(); i-- > 0;) {
            const entry & e = entries_[i];
            if (at == e.begin) {
                if (n > e.n) {
                    return fail("piece runs past its split");
                }
                open_          = int(i);
                next_          = 0;
                piece_n_       = n;
                awaiting_plan_ = true;
                out.first      = true;
                out.base       = base;
                out.n          = e.n;
                return true;
            }
            if (e.begin < at && at < e.end()) {
                return fail("piece starts inside a split: key lost in slicing");
            }
        }
        return fail("unknown split");
    }

    // After enter() set first: the plain state for the whole split. Returns the mode of all its pieces.
    split_mode plan(const split_plan & p, bool & ok) {
        ok = false;
        if (!armed_ || failed_ || !awaiting_plan_) {
            fail("plan without a first piece");
            return split_mode::PASS;
        }
        const entry & e = entries_[size_t(open_)];
        if (p.nodes != e.nodes) {
            fail("split changed after graph_optimize");
            return split_mode::PASS;
        }
        for (int c : p.fusable_cuts) {
            if (c <= 0 || c >= e.n) {
                fail("invalid fusion cut");
                return split_mode::PASS;
            }
        }
        cuts_          = p.fusable_cuts;
        awaiting_plan_ = false;
        now_.splits++;
        mode_ = split_mode::PASS;
        if (!prompt_ && p.decode && p.profitable) {
            namespace gsc = ggml_sycl::graph_segment_cache;
            now_.keyed++;
            switch (shadow_.begin(p.key)) {
                case gsc::action::WARMUP:
                    now_.warmups++;
                    mode_ = split_mode::FUSED;
                    break;
                case gsc::action::RECORD:
                    // Plain records a profitable split's graph runs and keeps them.
                    now_.records++;
                    shadow_.record_succeeded(p.key, char{});
                    mode_ = split_mode::PER_NODE;
                    break;
                case gsc::action::REPLAY:
                    now_.replays++;
                    mode_ = split_mode::PER_NODE;
                    break;
                case gsc::action::DIRECT:
                    now_.directs++;
                    mode_ = split_mode::FUSED;
                    break;
            }
        }
        // The first piece was counted before the plan named its mode.
        piece out;
        if (!advance(piece_n_, out)) {
            return split_mode::PASS;
        }
        ok = true;
        return mode_;
    }

    // From the backend's direct compute, at most once per piece: whether it walked the piece node by node.
    bool executed(bool per_node) {
        if (!armed_ || failed_) {
            return false;
        }
        if (executed_) {
            return fail("piece executed twice");
        }
        if (per_node != (last_mode_ == split_mode::PER_NODE)) {
            return fail(per_node ? "per-node execution without a per-node decision" :
                                   "fused execution of a per-node decision");
        }
        executed_      = true;
        awaiting_exec_ = false;
        return true;
    }

    // tokens: the step's input tokens. More than one is a prompt step, which the policy never changes.
    bool begin_step(int step, int tokens) {
        if (!armed_ || failed_ || step_ >= 0 || step != ended_ + 1 || step >= profile_.steps || tokens <= 0) {
            return fail("invalid step");
        }
        step_   = step;
        prompt_ = tokens > 1;
        now_    = split_counts{};
        return true;
    }

    bool end_step(int step) {
        if (!armed_ || failed_ || step != step_) {
            return fail("invalid step end");
        }
        if (open_ >= 0 || awaiting_plan_ || awaiting_exec_) {
            return fail("split left unfinished at step end");
        }
        const auto & st = shadow_.stats();
        if (st.failures || st.unprofitable || st.evictions || shadow_.churned()) {
            return fail("plain slot counters left their profile");
        }
        int warmups = 0, records = 0;
        for (const auto & c : profile_.changes) {
            if (c.step == step) {
                warmups = c.warmups;
                records = c.records;
            }
        }
        const int keyed = prompt_ ? 0 : profile_.keyed;
        if (prompt_ != (step == 0) || now_.keyed != keyed || now_.warmups != warmups || now_.records != records ||
            now_.replays != keyed - warmups - records || now_.directs) {
            return fail("step counters differ from the plain profile");
        }
        history_.push_back(now_);
        ended_ = step;
        step_  = -1;
        return true;
    }

    // Every profiled step ended without a failure.
    bool complete() const { return armed_ && !failed_ && step_ < 0 && ended_ == profile_.steps - 1; }

    const std::vector<split_counts> & history() const { return history_; }

    std::string step_line(int step) const {
        if (step < 0 || size_t(step) >= history_.size()) {
            return {};
        }
        const split_counts & c = history_[size_t(step)];
        return "[Q4R-SPLIT-POLICY] step=" + std::to_string(step) + " splits=" + std::to_string(c.splits) +
               " keyed=" + std::to_string(c.keyed) + " warmups=" + std::to_string(c.warmups) +
               " records=" + std::to_string(c.records) + " replays=" + std::to_string(c.replays) +
               " directs=" + std::to_string(c.directs) + " pass_pieces=" + std::to_string(c.pieces[0]) +
               " fused_pieces=" + std::to_string(c.pieces[1]) + " per_node_pieces=" + std::to_string(c.pieces[2]);
    }

    bool fail(const char * why) {
        if (!failed_) {
            failed_ = true;
            reason_ = why;
        }
        return false;
    }

  private:
    struct entry {
        uintptr_t              begin;
        int                    n;
        std::vector<uintptr_t> nodes;

        uintptr_t end() const { return begin + size_t(n) * sizeof(void *); }
    };

    bool is_fusable_cut(int c) const {
        for (int x : cuts_) {
            if (x == c) {
                return true;
            }
        }
        return false;
    }

    // Counts one piece of the open split and closes the split after its last node.
    bool advance(int n, piece & out) {
        const entry & e = entries_[size_t(open_)];
        next_ += n;
        now_.pieces[int(mode_)]++;
        last_mode_     = mode_;
        executed_      = false;
        awaiting_exec_ = mode_ == split_mode::PER_NODE;
        out.mode       = mode_;
        if (next_ == e.n) {
            open_ = -1;
            next_ = 0;
            cuts_.clear();
        }
        return true;
    }

    bool                                             armed_  = false;
    bool                                             failed_ = false;
    std::string                                      reason_;
    split_profile                                    profile_;
    std::vector<entry>                               entries_;
    ggml_sycl::graph_segment_cache::slot_cache<char> shadow_;
    std::vector<int>                                 cuts_;
    int                                              open_          = -1;
    int                                              next_          = 0;
    int                                              piece_n_       = 0;
    bool                                             awaiting_plan_ = false;
    bool                                             awaiting_exec_ = false;
    bool                                             executed_      = false;
    split_mode                                       mode_          = split_mode::PASS;
    split_mode                                       last_mode_     = split_mode::PASS;
    int                                              step_          = -1;
    int                                              ended_         = -1;
    bool                                             prompt_        = false;
    split_counts                                     now_;
    std::vector<split_counts>                        history_;
};

extern split_policy splits;

}  // namespace q4r
