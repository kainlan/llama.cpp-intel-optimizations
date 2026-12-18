// Which resident expert of a MoE block leaves and which host expert enters, decided at one graph boundary, as a pure
// function of the routed-expert counts. No SYCL, no ggml, no allocation through the cache, no logging, no global or
// static state: the caller owns one moe_swap_state and passes it in. The driver that reads the counters and the
// ADMIT/EVICT transaction that executes the proposals are other code.
//
// The rule, its numbers and its form are the simulated ones: scripts/moe-cache-sim.py, `_adapt`, with the results in
// docs/backend/moe-expert-cache-findings.md. The policy keeps a decayed usage value per (block, expert), fed with the
// routed pairs the counters saw since it last looked. Every `period` decode tokens it proposes swaps and then
// multiplies every usage by `decay`. A swap pairs, inside one block, a host expert with a resident expert: the k-th
// hottest host expert with the k-th coldest resident one, k = 0, 1, ..., and stops at the first pair that fails. A
// pair is proposed only if the host expert's usage is at least `min_usage` and at least the resident expert's usage
// plus `margin` (an additive margin, as simulated). Its gain is the difference of the two usages. All blocks' pairs
// are ranked by gain and the best `max_swaps` are returned, so the cap keeps the best.
//   - A block's slot count is its number of resident flags: a block with a free slot is outside this rule, which only
//     exchanges one resident expert for one host expert, so no swap changes a block's resident count. A block with
//     no resident expert has nothing to evict and a block with no host expert nothing to admit: both are skipped. A
//     block the caller marks not eligible (fully resident, a loan outstanding, ...) is skipped for proposals but
//     still follows its counts and still decays, so its usage is current when it becomes eligible.
//   - The two sets that make a pair are disjoint (host and resident), and each expert is in at most one pair, so an
//     expert is never both admitted and evicted in one call and never proposed twice.
//   - When a swap lands and which swaps count as in flight is the driver's business: the header takes one `in_flight`
//     flag and never learns of a swap's progress.
//   - While the caller reports swaps in flight, a period boundary proposes nothing and does not decay, and that
//     boundary is not made up: the next one is `period` tokens later. The counts it did not absorb are absorbed by
//     the next boundary, so nothing is lost.
//   - A prompt pass seeds usage and proposes nothing: its counts are absorbed with no decay, it does not count toward
//     the period, so the first decode boundary after a prompt starts from the prompt's routing.
//   - The default prompt boundary. A prompt pass leaves a boundary pending. The next decode call that carries a gate
//     K > 0 (`prompt_gate`, which the driver sets to 2 x the CPU's expert rate / the host-to-device rate) takes it at
//     once, whatever the period says: it absorbs, proposes every pair whose host expert's usage is at least the
//     resident expert's plus G = max(margin, K), with no min_usage and no max_swaps, and does not decay. A pair that
//     clears G pays for its copy: the prompt's routing says the host expert would cost more on the CPU over the next
//     tokens than its move costs once. The token still counts toward the period, so the decode rule's next boundary
//     is where it would have been. While swaps are in flight that call is IN_FLIGHT and the prompt boundary stays
//     pending for the next one. A decode call with K <= 0 or NaN (an unprobed device) spends it: the decode rule
//     follows. A driver that could move only part of the batch calls moe_swap_prompt_boundary_defer, and the next
//     decode call takes the prompt boundary again for the rest.
//   - The diagnostic FREEZE and CAPPED arms instead rank only cumulative prompt hits at that boundary, with a
//     one-hit margin. CAPPED keeps at most 96 pairs globally and later uses the ordinary decayed usage rule at
//     16 pairs per 16 decode graphs; FREEZE takes no periodic boundary. Neither retries a trimmed prompt pass.
//   - A host expert the caller marks not admissible (its `admissible` flag zero: a file-mapped copy, say) is no
//     candidate under either rule. Its usage is still followed and decayed.
//
// Inputs are cumulative counts, as the route counters keep them, not deltas: the state remembers the counts it last
// saw and absorbs the difference. A count that is lower than the remembered one means the counter restarted, and
// its new value is taken as the difference. Usage is a sum of differences and decay only happens at a boundary, so
// absorbing the counts at the boundary instead of at every token gives the value an eager absorb would, as long as
// no counter restarts and then passes its old value between two boundaries: a counter that read 1000 at the last
// absorb, was reset, and reached 1200 by the next one looks like a plain increase of 200, which is what is absorbed.
// A call that reaches no boundary has nothing to read.
//
// Determinism. The same state and the same inputs give the same output. Ties in usage go to the lower expert index,
// the proposals are totally ordered by gain (higher first), then by admitted expert (lower first), then by block
// (lower first), then by evicted expert (lower first). That tie order is this header's own; the simulator sorts equal
// gains by block and then by rank, so the two differ only on exactly equal gains. Nothing depends on addresses,
// threads or time.
//
// Cost as measured on the host by tests/test-sycl-moe-swap-policy.cpp at 48 x 512 with 92 resident experts per block:
// about 90 us a boundary (one boundary every `period` = 4 tokens) and under 0.1 us for every other call. The terms,
// for a model of B blocks of E experts (Qwen3.8 Flash Next: 48 x 512 = 24576 cells), R resident experts per
// block and P proposals before the cap (P is at most B * min(R, max_swaps)):
//   - a call that reaches no boundary does O(1) work and allocates nothing;
//   - a prompt call and a boundary absorb the counts: two passes over the B * E counters;
//   - a boundary adds one pass over the usage per block for the candidates, a partial sort of the candidates and of
//     the residents of each block that has a candidate, one pass over the usage to decay, and one partial sort of the
//     P proposals: O(B * E + B * (R + c log R) + P log max_swaps), c the candidates above min_usage of a block;
//   - a boundary that has no candidate allocates nothing. The scratch vectors are sized for E experts when the state
//     is built and the proposal pool grows only the first times a boundary has more proposals than before, so a
//     boundary allocates only until its scratch has been as large as it gets. The caller's output vector is cleared
//     and refilled, so it allocates only when it grows past its own capacity (never above max_swaps entries at a
//     decode boundary; a prompt boundary has no cap, so its output can reach B * min(R, E - R) entries);
//   - moe_swap_peek does O(1) work and allocates nothing.
// State is 24 bytes per cell (usage and the two remembered counts).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ggml_sycl {

// CURRENT is the original cost-gated rule. The two diagnostic profiles take a single prompt-only
// ranking pass using the route table's cumulative prompt counts, not the first decode's hits.
enum class moe_swap_profile { CURRENT, FREEZE, CAPPED, INVALID };

// The five numbers of the decode rule. The defaults are the simulated ones. The contract: decay in [0, 1],
// max_swaps >= 0, min_usage and margin finite and margin >= 0. moe_swap_step refuses (MOE_SWAP_STATUS_REJECTED, no
// state touched) a NaN or out-of-range decay, a NaN or negative margin and a NaN min_usage. A period below 1 and a
// max_swaps at or below 0 are not errors: the first never reaches a boundary, the second never proposes.
struct moe_swap_params {
    int    period    = 4;    // decode tokens between boundaries; a value below 1 never reaches one
    double decay     = 0.7;  // usage is multiplied by this at every boundary that was not skipped
    int    max_swaps = 96;   // proposals per boundary over the whole model
    double min_usage = 2.0;  // a host expert below this is not a candidate
    double margin    = 1.5;  // a host expert must exceed the resident expert it replaces by at least this much

    moe_swap_profile profile = moe_swap_profile::CURRENT;
};

inline moe_swap_params moe_swap_profile_params(moe_swap_profile profile) {
    moe_swap_params p;
    p.profile = profile;
    if (profile == moe_swap_profile::FREEZE) {
        p.period = 0;
    } else if (profile == moe_swap_profile::CAPPED) {
        p.period    = 16;
        p.max_swaps = 16;
    }
    return p;
}

// One proposed swap: evict `evict_expert` from `block` and admit `admit_expert` into it.
struct moe_swap_proposal {
    int    block        = 0;
    int    evict_expert = 0;
    int    admit_expert = 0;
    double gain         = 0.0;  // usage of the admitted expert minus usage of the evicted one
};

// A block as the caller sees it at this boundary. The count arrays hold n_experts cumulative counts each; a null
// array is a block whose counts did not change. A block with a null `resident` is not eligible.
// The two count arrays are a SNAPSHOT the caller took for this call. The route counters are atomic arrays read one
// cell at a time, so the caller copies them into plain arrays it owns and reuses call after call; the policy must
// never be handed memory another thread is writing. The statement that a boundary without a candidate allocates
// nothing assumes the caller reuses that buffer.
struct moe_swap_block_input {
    const uint64_t * decode_counts = nullptr;  // cumulative routed (token, expert) pairs of the decode route
    const uint64_t * prompt_counts = nullptr;  // the same for the prompt route
    const uint8_t *  resident      = nullptr;  // n_experts flags, nonzero = the expert is resident
    const uint8_t *  admissible    = nullptr;  // n_experts flags, zero = this host expert cannot enter; null = all can
    bool             eligible      = false;    // may this block take part in a swap now
};

// One call at a graph boundary.
struct moe_swap_call {
    const moe_swap_block_input * blocks       = nullptr;  // n_blocks entries
    int                          n_blocks     = 0;
    int                          n_experts    = 0;        // experts per block, which must equal the state's
    int                          n_tokens     = 1;  // decode tokens this boundary stands for; ignored after a prompt
    bool                         in_flight    = false;  // an earlier swap has not finished
    bool                         after_prompt = false;  // this boundary follows a prompt pass, not a decode token
    double                       prompt_gate  = 0.0;    // K: > 0 takes a pending prompt boundary; <= 0 or NaN does not
};

enum moe_swap_status {
    MOE_SWAP_STATUS_WAITING,    // a decode token that did not reach a period boundary: nothing was read
    MOE_SWAP_STATUS_SEEDED,     // a prompt pass: counts absorbed, no decay, no proposal
    MOE_SWAP_STATUS_IN_FLIGHT,  // a period or prompt boundary skipped because swaps are in flight: no absorb, no decay
    MOE_SWAP_STATUS_ADAPTED,    // a boundary taken: proposals (possibly none) returned; a period boundary decays
    MOE_SWAP_STATUS_REJECTED,   // a shape or parameter that does not fit the contract: nothing was touched
};

namespace moe_swap_detail {

// A usage value with its expert, for ranking inside one block.
struct moe_swap_ranked {
    double usage  = 0.0;
    int    expert = 0;
};

// Usage below this would reach denormal numbers after a few thousand periods, where a multiply is slow, so a decay
// flushes it to zero. Values below it are all zero afterwards and tie by expert index, which is far under any
// min_usage and below any difference that matters to the margin.
constexpr double MOE_SWAP_USAGE_FLOOR = 1e-12;

}  // namespace moe_swap_detail

// Everything the policy remembers between calls. Built once for a model's dimensions and owned by the caller. A state
// with no block or no expert is not a model: every step on it returns MOE_SWAP_STATUS_REJECTED.
struct moe_swap_state {
    moe_swap_state(int n_blocks_, int n_experts_) :
        n_blocks(n_blocks_ > 0 ? n_blocks_ : 0),
        n_experts(n_experts_ > 0 ? n_experts_ : 0) {
        const size_t cells = static_cast<size_t>(n_blocks) * static_cast<size_t>(n_experts);
        usage.assign(cells, 0.0);
        last_decode.assign(cells, 0);
        last_prompt.assign(cells, 0);
        cands.reserve(static_cast<size_t>(n_experts));
        victs.reserve(static_cast<size_t>(n_experts));
    }

    int                                           n_blocks  = 0;
    int                                           n_experts = 0;
    uint64_t                                      tokens    = 0;  // decode tokens seen, the period's clock
    bool                                          prompt_pending = false;  // a prompt pass left its boundary untaken
    std::vector<double>                           usage;  // decayed usage per (block, expert), as of the last absorb
    std::vector<uint64_t>                         last_decode;  // cumulative decode counts at the last absorb
    std::vector<uint64_t>                         last_prompt;  // cumulative prompt counts at the last absorb
    std::vector<moe_swap_detail::moe_swap_ranked> cands;        // scratch: host experts of one block above min_usage
    std::vector<moe_swap_detail::moe_swap_ranked> victs;        // scratch: resident experts of one block
    std::vector<moe_swap_proposal>                pool;         // scratch: every block's proposals before the cap

    // The usage of one cell as of the last absorb; zero for a cell the state does not hold.
    double usage_of(int block, int expert) const {
        if (block < 0 || block >= n_blocks || expert < 0 || expert >= n_experts) {
            return 0.0;
        }
        return usage[static_cast<size_t>(block) * static_cast<size_t>(n_experts) + static_cast<size_t>(expert)];
    }
};

namespace moe_swap_detail {

// Add what `cur` counted since `last` to `usage` and remember `cur`. A count below the remembered one is a counter
// that restarted: its value is the difference.
inline void moe_swap_absorb_row(double * usage, uint64_t * last, const uint64_t * cur, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint64_t c = cur[i];
        const uint64_t l = last[i];
        usage[i] += static_cast<double>(c >= l ? c - l : c);
        last[i] = c;
    }
}

inline void moe_swap_absorb(moe_swap_state & s, const moe_swap_block_input * blocks) {
    const size_t ne = static_cast<size_t>(s.n_experts);
    for (int b = 0; b < s.n_blocks; ++b) {
        const size_t base = static_cast<size_t>(b) * ne;
        if (blocks[b].decode_counts != nullptr) {
            moe_swap_absorb_row(s.usage.data() + base, s.last_decode.data() + base, blocks[b].decode_counts, ne);
        }
        if (blocks[b].prompt_counts != nullptr) {
            moe_swap_absorb_row(s.usage.data() + base, s.last_prompt.data() + base, blocks[b].prompt_counts, ne);
        }
    }
}

// The proposals of one block, appended to s.pool. Host candidates (admissible, usage at least `usage_floor`) are
// ranked hottest first and residents coldest first, both with ties to the lower expert index; the k-th candidate meets
// the k-th resident, for at most `cap` pairs. Candidates fall and residents rise along the ranking, so the first pair
// whose candidate is below its resident plus `margin` ends the block. The decode rule passes min_usage, margin and
// max_swaps; the prompt boundary passes its gate as usage_floor and margin, and no cap.
inline void moe_swap_collect_block(moe_swap_state & s,
                                   int              block,
                                   const uint8_t *  resident,
                                   const uint8_t *  admissible,
                                   double           usage_floor,
                                   double           margin,
                                   size_t           cap,
                                   bool             prompt_only = false) {
    const size_t ne    = static_cast<size_t>(s.n_experts);
    const size_t base  = static_cast<size_t>(block) * ne;
    auto         usage = [&](size_t e) {
        return prompt_only ? double(s.last_prompt[base + e]) : s.usage[base + e];
    };

    s.cands.clear();
    size_t n_res = 0;
    for (size_t e = 0; e < ne; ++e) {
        if (resident[e] != 0) {
            ++n_res;
        } else if (usage(e) >= usage_floor && (admissible == nullptr || admissible[e] != 0)) {
            s.cands.push_back({ usage(e), static_cast<int>(e) });
        }
    }
    if (n_res == 0 || s.cands.empty()) {
        return;
    }

    const size_t k = std::min(std::min(s.cands.size(), n_res), cap);
    std::partial_sort(s.cands.begin(), s.cands.begin() + static_cast<std::ptrdiff_t>(k), s.cands.end(),
                      [](const moe_swap_ranked & a, const moe_swap_ranked & b) {
                          return a.usage != b.usage ? a.usage > b.usage : a.expert < b.expert;
                      });

    s.victs.clear();
    for (size_t e = 0; e < ne; ++e) {
        if (resident[e] != 0) {
            s.victs.push_back({ usage(e), static_cast<int>(e) });
        }
    }
    std::partial_sort(s.victs.begin(), s.victs.begin() + static_cast<std::ptrdiff_t>(k), s.victs.end(),
                      [](const moe_swap_ranked & a, const moe_swap_ranked & b) {
                          return a.usage != b.usage ? a.usage < b.usage : a.expert < b.expert;
                      });

    for (size_t i = 0; i < k; ++i) {
        if (!(s.cands[i].usage >= s.victs[i].usage + margin)) {
            break;
        }
        s.pool.push_back({ block, s.victs[i].expert, s.cands[i].expert, s.cands[i].usage - s.victs[i].usage });
    }
}

// The order proposals are returned in: best gain first, ties to the lower admitted expert, then the lower block, then
// the lower evicted expert. Two proposals never share (block, admitted expert), so the order is total.
inline bool moe_swap_proposal_before(const moe_swap_proposal & a, const moe_swap_proposal & b) {
    if (a.gain != b.gain) {
        return a.gain > b.gain;
    }
    if (a.admit_expert != b.admit_expert) {
        return a.admit_expert < b.admit_expert;
    }
    if (a.block != b.block) {
        return a.block < b.block;
    }
    return a.evict_expert < b.evict_expert;
}

// A prompt gate takes the prompt boundary only when it is a positive number: NaN compares false.
inline bool moe_swap_gate_on(double gate) {
    return gate > 0.0;
}

// The decode tokens a call stands for.
inline uint64_t moe_swap_call_tokens(const moe_swap_call & c) {
    return static_cast<uint64_t>(c.n_tokens > 0 ? c.n_tokens : 0);
}

// What a call does, decided without touching the state: the status it returns and, through *prompt, whether an
// ADAPTED call is the prompt boundary. The step acts on this answer and moe_swap_peek returns it, so the two cannot
// disagree.
inline moe_swap_status moe_swap_decide(const moe_swap_state &  s,
                                       const moe_swap_params & p,
                                       const moe_swap_call &   c,
                                       bool *                  prompt) {
    *prompt = false;
    if (p.profile == moe_swap_profile::INVALID || !(p.decay >= 0.0 && p.decay <= 1.0) || !(p.margin >= 0.0) ||
        p.min_usage != p.min_usage) {
        return MOE_SWAP_STATUS_REJECTED;
    }
    if (s.n_blocks == 0 || s.n_experts == 0 || c.n_blocks != s.n_blocks || c.n_experts != s.n_experts ||
        c.blocks == nullptr) {
        return MOE_SWAP_STATUS_REJECTED;
    }
    if (c.after_prompt) {
        return MOE_SWAP_STATUS_SEEDED;
    }
    const uint64_t n = moe_swap_call_tokens(c);
    if (s.prompt_pending && n != 0 && moe_swap_gate_on(c.prompt_gate)) {
        if (c.in_flight) {
            return MOE_SWAP_STATUS_IN_FLIGHT;
        }
        *prompt = true;
        return MOE_SWAP_STATUS_ADAPTED;
    }
    const uint64_t before = s.tokens;
    if (p.period < 1 || (before + n) / static_cast<uint64_t>(p.period) == before / static_cast<uint64_t>(p.period)) {
        return MOE_SWAP_STATUS_WAITING;
    }
    return c.in_flight ? MOE_SWAP_STATUS_IN_FLIGHT : MOE_SWAP_STATUS_ADAPTED;
}

}  // namespace moe_swap_detail

// What moe_swap_step would return for this call, with nothing changed and nothing allocated; *prompt says whether an
// ADAPTED answer is the prompt boundary. A driver asks first so it reads the counters only for a call that absorbs.
inline moe_swap_status moe_swap_peek(const moe_swap_state &  s,
                                     const moe_swap_params & p,
                                     const moe_swap_call &   c,
                                     bool *                  prompt) {
    bool local = false;
    return moe_swap_detail::moe_swap_decide(s, p, c, prompt != nullptr ? prompt : &local);
}

// The driver moved only part of a prompt boundary's proposals (its host room held no more): the next decode call that
// carries a gate takes the prompt boundary again, for what is left.
inline void moe_swap_prompt_boundary_defer(moe_swap_state & s) {
    s.prompt_pending = true;
}

// One call at a graph boundary. `out` is cleared, and holds the proposals in execution order when the status is
// MOE_SWAP_STATUS_ADAPTED. The caller applies them (a proposal whose block it can no longer swap it may drop; the
// rest are independent of each other).
// A call that stands for several decode tokens (n_tokens > 1) that cross more than one period boundary is ONE
// boundary: one absorb, one proposal pass, one decay. A call with n_tokens <= 0 stands for no token. A call that is
// refused (MOE_SWAP_STATUS_REJECTED) changes nothing in the state; the parameter checks are a few compares.
inline moe_swap_status moe_swap_step(moe_swap_state &                 s,
                                     const moe_swap_params &          p,
                                     const moe_swap_call &            c,
                                     std::vector<moe_swap_proposal> & out) {
    out.clear();
    bool                  prompt = false;
    const moe_swap_status st     = moe_swap_detail::moe_swap_decide(s, p, c, &prompt);
    if (st == MOE_SWAP_STATUS_REJECTED) {
        return st;
    }
    if (st == MOE_SWAP_STATUS_SEEDED) {
        moe_swap_detail::moe_swap_absorb(s, c.blocks);
        s.prompt_pending = true;
        return st;
    }

    const uint64_t n = moe_swap_detail::moe_swap_call_tokens(c);
    s.tokens += n;
    // A decode token spends a pending prompt boundary, unless that token's gate found swaps in flight.
    if (n != 0 && !(st == MOE_SWAP_STATUS_IN_FLIGHT && moe_swap_detail::moe_swap_gate_on(c.prompt_gate))) {
        s.prompt_pending = false;
    }
    if (st != MOE_SWAP_STATUS_ADAPTED) {
        return st;
    }

    moe_swap_detail::moe_swap_absorb(s, c.blocks);

    s.pool.clear();
    if (prompt) {
        const bool   prompt_only = p.profile != moe_swap_profile::CURRENT;
        const double gate        = prompt_only ? 1.0 : std::max(p.margin, c.prompt_gate);
        for (int b = 0; b < s.n_blocks; ++b) {
            if (c.blocks[b].eligible && c.blocks[b].resident != nullptr) {
                moe_swap_detail::moe_swap_collect_block(s, b, c.blocks[b].resident, c.blocks[b].admissible, gate, gate,
                                                        static_cast<size_t>(s.n_experts), prompt_only);
            }
        }
        std::sort(s.pool.begin(), s.pool.end(), moe_swap_detail::moe_swap_proposal_before);
        // Apply the startup cap globally after ranking across blocks, before the driver's room check.
        if (p.profile == moe_swap_profile::CAPPED && s.pool.size() > 96) {
            s.pool.resize(96);
        }
        out.assign(s.pool.begin(), s.pool.end());
        return st;
    }

    if (p.max_swaps > 0) {
        for (int b = 0; b < s.n_blocks; ++b) {
            if (c.blocks[b].eligible && c.blocks[b].resident != nullptr) {
                moe_swap_detail::moe_swap_collect_block(s, b, c.blocks[b].resident, c.blocks[b].admissible, p.min_usage,
                                                        p.margin, static_cast<size_t>(p.max_swaps));
            }
        }
    }

    for (double & x : s.usage) {
        const double v = x * p.decay;
        x              = v < moe_swap_detail::MOE_SWAP_USAGE_FLOOR ? 0.0 : v;
    }

    if (!s.pool.empty()) {
        const size_t k = std::min(s.pool.size(), static_cast<size_t>(p.max_swaps));
        std::partial_sort(s.pool.begin(), s.pool.begin() + static_cast<std::ptrdiff_t>(k), s.pool.end(),
                          moe_swap_detail::moe_swap_proposal_before);
        out.assign(s.pool.begin(), s.pool.begin() + static_cast<std::ptrdiff_t>(k));
    }
    return st;
}

}  // namespace ggml_sycl
