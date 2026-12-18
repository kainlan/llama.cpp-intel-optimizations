// The decode-boundary swap driver (ggml-sycl/moe-swap-driver.hpp) as a pure function: a plan view, the route counters,
// the policy state and a fake transaction. SYCL-free: no device, no model, no cache. The view stands for the published
// plan, and the rig updates it after each boundary from what the transaction moved, as a republished plan would.
#include "ggml-sycl/moe-swap-driver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

using ggml_sycl::moe_swap_driver_call;
using ggml_sycl::moe_swap_driver_state;
using ggml_sycl::moe_swap_driver_status;
using ggml_sycl::moe_swap_move;
using ggml_sycl::moe_swap_move_kind;
using ggml_sycl::moe_swap_move_outcome;
using ggml_sycl::moe_swap_params;
using ggml_sycl::moe_swap_plan_view;
using ggml_sycl::moe_swap_txn_cost;

using ggml_sycl::MOE_SWAP_DRIVER_HELD;
using ggml_sycl::MOE_SWAP_DRIVER_IDLE;
using ggml_sycl::MOE_SWAP_DRIVER_OFF;
using ggml_sycl::MOE_SWAP_DRIVER_SENT;
using ggml_sycl::MOE_SWAP_MOVE_ADMIT;
using ggml_sycl::MOE_SWAP_MOVE_BUSY;
using ggml_sycl::MOE_SWAP_MOVE_EVICT;
using ggml_sycl::MOE_SWAP_MOVE_MOVED;
using ggml_sycl::MOE_SWAP_MOVE_REFUSED;

static int g_failed = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); \
            ++g_failed;                                                \
        }                                                              \
    } while (0)

// Every heap allocation of this binary is counted, so a test can say a boundary allocated nothing. One thread. While
// g_fail_allocs is set every allocation fails, as the heap does when it is exhausted: a test arms it right after a
// transaction has answered, to say the step needs no allocation to record what the transaction moved.
static size_t g_allocs      = 0;
static bool   g_fail_allocs = false;

void * operator new(std::size_t n) {
    ++g_allocs;
    if (g_fail_allocs) {
        throw std::bad_alloc();
    }
    if (void * p = std::malloc(n != 0 ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void operator delete(void * p) noexcept {
    std::free(p);
}

void operator delete(void * p, std::size_t) noexcept {
    std::free(p);
}

static bool same(const char * a, const char * b) {
    return a && b && std::strcmp(a, b) == 0;
}

static bool contains(const std::string & text, const char * part) {
    return text.find(part) != std::string::npos;
}

// The caller's side of the driver: the plan view, the cumulative counters, the host room, and a transaction whose
// answers the test scripts. A rule answers the moves it matches, first match first, `times` times (forever when < 0),
// and may mark a final evict refusal as one that latches the block; a move no rule matches moves, 3 bytes. Each pair
// costs 3 bytes of host room unless a test says otherwise. `throw_after` >= 0 makes the next transaction answer that
// many moves, publish what they moved, and throw, as the named move does when a submit throws part way. `room_epoch`
// is the device zone's room epoch every boundary is handed: a test moves it to say the zone could have gained room.
// answer_zone_full() scripts the BUSY answer of an admit the zone had no room for, with the cause the move gives it.
// Each transaction that returns moves the epoch by `txn_self_moves`, which it reports as its own give-backs, and by
// `txn_outside_moves`, room from elsewhere while it ran, which it does not report and which is spent by one
// transaction.
struct rig {
    struct rule {
        moe_swap_move_kind             kind;
        int                            block;
        int                            expert;
        moe_swap_move_outcome          outcome;
        const char *                   reason;
        int                            times;
        bool                           latch;
        ggml_sycl::moe_swap_busy_cause cause;
    };

    int                                     nb;
    int                                     ne;
    moe_swap_plan_view                      view;
    std::vector<uint64_t>                   decode;
    std::vector<uint64_t>                   prompt;
    size_t                                  room = static_cast<size_t>(-1);
    std::vector<rule>                       rules;
    std::vector<std::vector<moe_swap_move>> calls;  // every batch the transaction got, with its answers
    int                                     counts_reads      = 0;
    int                                     room_reads        = 0;
    int                                     throw_after       = -1;
    int                                     throws            = 0;
    bool                                    fail_allocs       = false;  // the next transaction arms g_fail_allocs
    int                                     alloc_failures    = 0;      // boundaries that ended in bad_alloc
    uint64_t                                room_epoch        = 0;
    uint64_t                                txn_self_moves    = 0;
    uint64_t                                txn_outside_moves = 0;
    moe_swap_txn_cost                       txn_cost;                    // what the next transaction reports it cost
    const uint64_t *                        counts_decode_at = nullptr;  // the arrays the counts callback was handed
    const uint64_t *                        counts_prompt_at = nullptr;
    moe_swap_driver_state                   d;

    rig(int n_blocks, int n_experts, int resident_per_block, const moe_swap_params & p = moe_swap_params{}) :
        nb(n_blocks),
        ne(n_experts),
        d(n_blocks, n_experts, p) {
        const size_t cells = static_cast<size_t>(nb) * static_cast<size_t>(ne);
        view.n_blocks      = nb;
        view.n_experts     = ne;
        view.resident.assign(cells, 0);
        view.admissible.assign(cells, 0);
        view.eligible.assign(static_cast<size_t>(nb), 1);
        view.pair_bytes.assign(static_cast<size_t>(nb), 3);
        view.device_held   = true;
        view.single_device = true;
        for (int b = 0; b < nb; ++b) {
            for (int e = 0; e < ne; ++e) {
                const bool res = e < resident_per_block;

                cell(view.resident, b, e)   = res ? 1 : 0;
                cell(view.admissible, b, e) = res ? 0 : 1;
            }
        }
        decode.assign(cells, 0);
        prompt.assign(cells, 0);
        recount();
    }

    // The view's per-block admissible counts, as moe_swap_plan_view_build leaves them; after a test edits cells.
    void recount() { ggml_sycl::moe_swap_plan_view_count_admissible(view); }

    size_t index(int b, int e) const {
        return static_cast<size_t>(b) * static_cast<size_t>(ne) + static_cast<size_t>(e);
    }

    uint8_t & cell(std::vector<uint8_t> & v, int b, int e) { return v[index(b, e)]; }

    void answer(moe_swap_move_kind    kind,
                int                   block,
                int                   expert,
                moe_swap_move_outcome outcome,
                const char *          reason,
                int                   times = -1,
                bool                  latch = false) {
        rules.push_back(
            { kind, block, expert, outcome, reason, times, latch, ggml_sycl::MOE_SWAP_BUSY_CAUSE_TRANSIENT });
    }

    void answer_zone_full(int block, int expert, int times = -1) {
        rules.push_back({ MOE_SWAP_MOVE_ADMIT, block, expert, MOE_SWAP_MOVE_BUSY, "WEIGHT zone full", times, false,
                          ggml_sycl::MOE_SWAP_BUSY_CAUSE_ZONE_ROOM });
    }

    void reply(moe_swap_move & m) {
        for (rule & r : rules) {
            if (r.times == 0 || r.kind != m.kind || r.block != m.block || r.expert != m.expert) {
                continue;
            }
            if (r.times > 0) {
                --r.times;
            }
            m.outcome       = r.outcome;
            m.reason        = r.reason;
            m.bytes         = 0;
            m.latches_block = r.latch;
            m.busy_cause    = r.cause;
            return;
        }
        m.outcome = MOE_SWAP_MOVE_MOVED;
        m.reason  = "OK";
        m.bytes   = 3;
    }

    // The plan the transaction publishes: a moved evict leaves the card for pinned host storage, a moved admit enters.
    void publish(const std::vector<moe_swap_move> & batch) {
        for (const moe_swap_move & m : batch) {
            if (m.outcome != MOE_SWAP_MOVE_MOVED) {
                continue;
            }
            const bool in = m.kind == MOE_SWAP_MOVE_ADMIT;

            cell(view.resident, m.block, m.expert)   = in ? 1 : 0;
            cell(view.admissible, m.block, m.expert) = in ? 0 : 1;
        }
        recount();
    }

    moe_swap_driver_status boundary(int    n_tokens     = 1,
                                    bool   after_prompt = false,
                                    double gate         = 0.0,
                                    bool   loans        = false,
                                    bool   settled      = true) {
        moe_swap_driver_call c;
        c.after_prompt      = after_prompt;
        c.n_tokens          = n_tokens;
        c.loans_outstanding = loans;
        c.cache_settled     = settled;
        c.prompt_gate       = gate;
        c.room_epoch        = room_epoch;

        const size_t           before = calls.size();
        moe_swap_driver_status st     = MOE_SWAP_DRIVER_SENT;
        try {
            st = ggml_sycl::moe_swap_driver_step(
                d, view, c,
                [&](uint64_t * dc, uint64_t * pc) {
                    ++counts_reads;
                    counts_decode_at = dc;
                    counts_prompt_at = pc;
                    std::copy(decode.begin(), decode.end(), dc);
                    std::copy(prompt.begin(), prompt.end(), pc);
                },
                [&]() {
                    ++room_reads;
                    return room;
                },
                [&](std::vector<moe_swap_move> & batch) {
                    const size_t answered =
                        throw_after >= 0 ? std::min(batch.size(), static_cast<size_t>(throw_after)) : batch.size();
                    for (size_t i = 0; i < answered; ++i) {
                        reply(batch[i]);
                    }
                    calls.push_back(batch);
                    g_fail_allocs = fail_allocs;
                    if (throw_after >= 0) {
                        throw_after = -1;
                        throw std::runtime_error("submit failed");
                    }
                    room_epoch += txn_self_moves + txn_outside_moves;
                    txn_outside_moves = 0;
                    return ggml_sycl::moe_swap_txn_room{ room_epoch, txn_self_moves, txn_cost };
                });
        } catch (const std::runtime_error &) {
            ++throws;  // the step rethrew; what the moves answered before it is published below, as the move does
        } catch (const std::bad_alloc &) {
            ++alloc_failures;  // the step needed memory after the transaction had moved something
        }
        g_fail_allocs = false;
        fail_allocs   = false;
        for (size_t i = before; i < calls.size(); ++i) {
            publish(calls[i]);
        }
        return st;
    }

    // The decode boundaries up to and including the next period boundary of the default period (4).
    moe_swap_driver_status to_period(bool settled = true) {
        moe_swap_driver_status st = MOE_SWAP_DRIVER_IDLE;
        do {
            st = boundary(1, false, 0.0, false, settled);
        } while (d.policy.tokens % 4 != 0);
        return st;
    }

    const std::vector<moe_swap_move> & last() const { return calls.back(); }

    size_t count(moe_swap_move_kind kind) const {
        size_t n = 0;
        for (const std::vector<moe_swap_move> & batch : calls) {
            for (const moe_swap_move & m : batch) {
                n += m.kind == kind ? 1 : 0;
            }
        }
        return n;
    }

    // How many times a move of `kind` for this triplet was sent, over every batch.
    size_t count_of(moe_swap_move_kind kind, int block, int expert) const {
        size_t n = 0;
        for (const std::vector<moe_swap_move> & batch : calls) {
            for (const moe_swap_move & m : batch) {
                n += m.kind == kind && m.block == block && m.expert == expert ? 1 : 0;
            }
        }
        return n;
    }
};

static uint64_t reasons(const std::vector<ggml_sycl::moe_swap_reason_count> & v, const char * reason) {
    return ggml_sycl::moe_swap_reason_count_of(v, reason);
}

// ---------------------------------------------------------------------------------------------------------------------

// A period boundary with a pair to move sends its evicts and nothing else; each moved evict's admit is pending.
static void test_a_period_boundary_sends_its_evicts_alone() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);
    CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);
    CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);
    CHECK(r.calls.empty());
    CHECK(r.counts_reads == 0);  // no boundary of the policy yet, so the counters were not read
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.calls.size() == 1);
    if (r.calls.size() == 1) {
        CHECK(r.last().size() == 1);
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_EVICT && r.last()[0].block == 0 && r.last()[0].expert == 0);
    }
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(r.d.pending[0].admit_expert == 5 && r.d.pending[0].evict_expert == 0 && !r.d.pending[0].restore);
    }
    CHECK(r.d.stats.evicts == 1 && r.d.stats.evict_bytes == 3);
    CHECK(r.d.stats.pending_high_water == 1);
}

// The next boundary sends the pending admits and only them, before the policy is consulted, and while any is pending
// the policy is in flight: a period boundary then proposes nothing and absorbs nothing.
static void test_pending_admits_go_first_and_hold_the_policy_in_flight() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.to_period();
    CHECK(r.count(MOE_SWAP_MOVE_EVICT) == 1);

    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 5, MOE_SWAP_MOVE_BUSY, "graph active", 4);
    r.decode[r.index(0, 6)] = 50;  // a pair the policy would take, were it not in flight
    for (int i = 0; i < 4; ++i) {
        CHECK(r.boundary(1, false, 0.0, false, /*settled=*/false) == MOE_SWAP_DRIVER_SENT);
        CHECK(r.last().size() == 1);
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_ADMIT && r.last()[0].expert == 5);
    }
    CHECK(r.d.policy.tokens == 8);
    CHECK(r.count(MOE_SWAP_MOVE_EVICT) == 1);     // the period boundary at token 8 moved nothing
    CHECK(r.d.policy.usage_of(0, 6) == 0.0);      // and absorbed nothing
    CHECK(reasons(r.d.stats.busy, "graph active") == 4);
    CHECK(r.d.pending.size() == 1);               // unsettled boundaries never drop a pending admit

    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // token 9: the admit lands
    CHECK(r.d.pending.empty());
    CHECK(r.d.stats.admits == 1 && r.d.stats.admit_bytes == 3);
    CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);  // token 12: the policy proposes again
    CHECK(r.last().size() == 1 && r.last()[0].kind == MOE_SWAP_MOVE_EVICT);
    CHECK(r.d.pending.size() == 1 && r.d.pending[0].admit_expert == 6);
}

// A refused evict makes no pending admit. It latches its block only when the transaction marks the refusal as one
// every evict of the block would meet; any other final refusal drops that pair alone, counted, and the block is
// proposed again. A busy evict makes no pending admit either, and the policy proposes the pair again later.
static void test_a_refused_evict_makes_no_pending_admit_and_latches_its_block() {
    {
        rig r(1, 8, 4);
        r.decode[r.index(0, 5)] = 10;
        r.answer(MOE_SWAP_MOVE_EVICT, 0, 0, MOE_SWAP_MOVE_REFUSED, "shared storage", -1, /*latch=*/true);
        CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);
        CHECK(r.d.pending.empty());
        CHECK(r.d.latched[0] != 0);
        CHECK(reasons(r.d.stats.refused, "shared storage") == 1);
        CHECK(r.d.stats.transactions_evict == 0);  // a transaction that moved nothing published nothing
        r.decode[r.index(0, 5)] = 40;
        r.to_period();
        CHECK(r.calls.size() == 1);  // the latched block is not proposed again
    }
    {
        // The same block refused finally for a reason of that triplet alone: no latch, and it is proposed again.
        rig r(1, 8, 4);
        r.decode[r.index(0, 5)] = 10;
        r.answer(MOE_SWAP_MOVE_EVICT, 0, 0, MOE_SWAP_MOVE_REFUSED, "host copy not pinned", 1);
        CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);
        CHECK(r.d.pending.empty());
        CHECK(r.d.latched[0] == 0);
        CHECK(reasons(r.d.stats.refused, "host copy not pinned") == 1);
        r.decode[r.index(0, 5)] = 40;
        CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);
        CHECK(r.calls.size() == 2 && r.last()[0].kind == MOE_SWAP_MOVE_EVICT && r.last()[0].block == 0);
        CHECK(r.d.pending.size() == 1);
    }
    {
        rig r(1, 8, 4);
        r.decode[r.index(0, 5)] = 10;
        r.answer(MOE_SWAP_MOVE_EVICT, 0, 0, MOE_SWAP_MOVE_BUSY, "host pinned pool exhausted", 1);
        CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);
        CHECK(r.d.pending.empty());
        CHECK(r.d.latched[0] == 0);
        CHECK(reasons(r.d.stats.busy, "host pinned pool exhausted") == 1);
        CHECK(r.d.stats.transactions_evict == 0);
        r.decode[r.index(0, 5)] = 40;
        CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);
        CHECK(r.calls.size() == 2 && r.last()[0].kind == MOE_SWAP_MOVE_EVICT && r.last()[0].expert == 0);
        CHECK(r.d.pending.size() == 1);
        CHECK(r.d.stats.transactions_evict == 1 && r.d.stats.transactions_admit == 0);
    }
}

// Residency is the view's at each boundary: a triplet that left the card by other means is no victim.
static void test_residency_comes_from_the_view_at_each_boundary() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.to_period();                        // evicts 0
    r.boundary();                         // admits 5
    CHECK(r.d.pending.empty());
    r.cell(r.view.resident, 0, 1)   = 0;  // expert 1 went to the host by another path
    r.cell(r.view.admissible, 0, 1) = 1;
    r.recount();
    r.decode[r.index(0, 6)] = 40;
    CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.last().size() == 1);
    if (!r.last().empty()) {
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_EVICT && r.last()[0].expert == 2);  // the coldest resident now
    }
}

// A block the view marks not eligible is never proposed.
static void test_nothing_is_proposed_for_an_ineligible_block() {
    rig r(2, 8, 4);
    r.view.eligible[1]      = 0;
    r.decode[r.index(0, 5)] = 10;
    r.decode[r.index(1, 5)] = 90;
    CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.last().size() == 1);
    if (!r.last().empty()) {
        CHECK(r.last()[0].block == 0);
    }
}

// A pending admit refused finally becomes a restore: the next boundary admits the triplet its pair evicted.
static void test_a_finally_refused_admit_sends_a_restore() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 5, MOE_SWAP_MOVE_REFUSED, "host copy not pinned");
    r.to_period();  // evicts 0
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.last().size() == 1 && r.last()[0].expert == 5);
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(r.d.pending[0].restore && r.d.pending[0].evict_expert == 0);
    }
    CHECK(r.d.latched[0] != 0);
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.last().size() == 1);
    if (!r.last().empty()) {
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_ADMIT && r.last()[0].expert == 0);
    }
    CHECK(r.d.pending.empty());
    CHECK(r.d.stats.restores == 1);
    CHECK(r.d.stats.open_slots == 0);
    CHECK(r.cell(r.view.resident, 0, 0) == 1);  // the slot is filled again
}

// A restore dropped by the bounded-busy rule leaves the slot open: counted, and never filled by a new evict.
static void test_a_dropped_restore_is_one_open_slot() {
    rig r(2, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 5, MOE_SWAP_MOVE_BUSY, "graph active");
    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 0, MOE_SWAP_MOVE_BUSY, "graph active");
    r.to_period();     // token 4: evicts 0
    for (int i = 0; i < ggml_sycl::MOE_SWAP_PENDING_DROP_STREAK; ++i) {
        r.boundary();  // tokens 5 to 8: the admit busy at four settled boundaries
    }
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(r.d.pending[0].restore);
    }
    CHECK(reasons(r.d.stats.dropped, "graph active") == 1);
    for (int i = 0; i < ggml_sycl::MOE_SWAP_PENDING_DROP_STREAK; ++i) {
        r.boundary();  // tokens 9 to 12: the restore busy at four more
    }
    CHECK(r.d.pending.empty());
    CHECK(reasons(r.d.stats.dropped, "graph active") == 2);
    CHECK(r.d.stats.open_slots == 1);
    CHECK(r.d.open_slots[0] == 1);

    // Block 0 keeps a hot host expert, and block 1 gets one: only block 1 is proposed.
    r.decode[r.index(0, 6)] = 90;
    r.decode[r.index(1, 6)] = 30;
    CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.last().size() == 1);
    if (!r.last().empty()) {
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_EVICT && r.last()[0].block == 1);
    }
}

// The drop counts settled boundaries in a row with one reason: an unsettled boundary or another reason starts it over.
static void test_the_drop_streak_counts_settled_boundaries_with_one_reason() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 5, MOE_SWAP_MOVE_BUSY, "graph active", 3);
    r.to_period();
    for (int i = 0; i < 3; ++i) {
        r.boundary();  // three settled
    }
    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 5, MOE_SWAP_MOVE_BUSY, "plan changed", 1);
    r.boundary();                                         // another reason: the streak starts over at 1
    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 5, MOE_SWAP_MOVE_BUSY, "plan changed", 3);
    r.boundary(1, false, 0.0, false, /*settled=*/false);  // unsettled: starts over
    r.boundary();
    r.boundary();
    CHECK(r.d.pending.size() == 1);  // two settled in a row so far
    if (r.d.pending.size() == 1) {
        CHECK(!r.d.pending[0].restore && r.d.pending[0].busy_streak == 2);
    }
    CHECK(r.d.stats.dropped.empty());
    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 5, MOE_SWAP_MOVE_BUSY, "plan changed", 2);
    r.boundary();
    r.boundary();  // the fourth settled boundary in a row with one reason
    CHECK(reasons(r.d.stats.dropped, "plan changed") == 1);
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(r.d.pending[0].restore && r.d.pending[0].busy_streak == 0);
    }
}

// While loans are outstanding the driver sends nothing: a pending admit waits, and the policy is held in flight.
static void test_loans_outstanding_hold_every_transaction() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.to_period();  // evicts 0
    CHECK(r.boundary(1, false, 0.0, /*loans=*/true) == MOE_SWAP_DRIVER_HELD);
    CHECK(r.calls.size() == 1);
    CHECK(r.d.pending.size() == 1);
    r.boundary();  // admits 5
    r.decode[r.index(0, 6)] = 50;
    for (int i = 0; i < 4; ++i) {
        CHECK(r.boundary(1, false, 0.0, /*loans=*/true) == MOE_SWAP_DRIVER_HELD);
    }
    CHECK(r.calls.size() == 2);
    CHECK(r.d.stats.boundaries_held == 5);
}

// Off on a plan that does not hold the card through anything but experts, or that spans cards: nothing is read and
// nothing is sent, and the summary names why.
static void test_the_driver_is_off_without_a_held_card_or_on_a_multi_device_plan() {
    {
        rig r(1, 8, 4);
        r.decode[r.index(0, 5)] = 10;
        r.view.device_held      = false;
        for (int i = 0; i < 8; ++i) {
            CHECK(r.boundary() == MOE_SWAP_DRIVER_OFF);
        }
        CHECK(r.calls.empty() && r.counts_reads == 0 && r.room_reads == 0);
        CHECK(same(r.d.stats.off_reason, "card held only through experts"));
        CHECK(r.d.stats.boundaries_off == 8);
    }
    {
        rig r(1, 8, 4);
        r.view.single_device = false;
        CHECK(r.boundary() == MOE_SWAP_DRIVER_OFF);
        CHECK(same(r.d.stats.off_reason, "multi-device plan"));
    }
    {
        rig r(1, 8, 4);
        ggml_sycl::moe_swap_driver_note_off(r.d, "multithreaded graphs");
        ggml_sycl::moe_swap_driver_note_skipped(r.d);
        CHECK(same(r.d.stats.off_reason, "multithreaded graphs"));
        CHECK(r.d.stats.boundaries == 2 && r.d.stats.boundaries_off == 1 && r.d.stats.boundaries_skipped == 1);
        CHECK(contains(ggml_sycl::moe_swap_driver_summary_faults(r.d.stats, 0), "off: multithreaded graphs"));
    }
}

// The gate reaches the policy: with K > 0 the first decode boundary after a prompt pass sends the whole gated batch
// at once, uncapped; with K = 0 it waits for the period.
static void test_the_gate_reaches_the_policy() {
    moe_swap_params p;
    p.max_swaps = 1;
    {
        rig r(1, 16, 8, p);
        r.prompt[r.index(0, 8)]  = 40;
        r.prompt[r.index(0, 9)]  = 30;
        r.prompt[r.index(0, 10)] = 20;
        CHECK(r.boundary(0, /*after_prompt=*/true) == MOE_SWAP_DRIVER_IDLE);
        CHECK(r.boundary(1, false, 5.0) == MOE_SWAP_DRIVER_SENT);
        CHECK(r.last().size() == 3);
        CHECK(r.d.stats.prompt_boundaries == 1 && r.d.stats.prompt_proposals == 3);
        CHECK(r.boundary(1, false, 5.0) == MOE_SWAP_DRIVER_SENT);  // the three admits
        CHECK(r.d.stats.prompt_admits == 3 && r.d.stats.admits == 3);
    }
    {
        rig r(1, 16, 8, p);
        r.prompt[r.index(0, 8)] = 40;
        r.boundary(0, true);
        CHECK(r.boundary(1, false, 0.0) == MOE_SWAP_DRIVER_IDLE);
        CHECK(r.calls.empty());
        CHECK(r.d.stats.prompt_boundaries == 0);
    }
}

// The host room bounds the batch: the hottest pairs that fit go, the rest are deferred and counted apart from
// refusals. The room is read once, and only at a boundary with a batch.
static void test_a_batch_is_trimmed_to_the_host_room_hottest_first() {
    rig r(1, 16, 8);
    r.decode[r.index(0, 8)]  = 40;
    r.decode[r.index(0, 9)]  = 30;
    r.decode[r.index(0, 10)] = 20;
    r.room                   = 7;  // two pairs of 3 bytes
    CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.room_reads == 1);
    CHECK(r.last().size() == 2);
    CHECK(r.d.pending.size() == 2);
    if (r.d.pending.size() == 2) {
        CHECK(r.d.pending[0].admit_expert == 8 && r.d.pending[1].admit_expert == 9);
    }
    CHECK(r.d.stats.deferred_room == 1);
    CHECK(r.d.stats.last_room == 7);
    CHECK(r.d.stats.refused.empty() && r.d.stats.busy.empty());
    r.boundary();                                  // the admits
    CHECK(r.room_reads == 1);                      // a boundary that sends admits reads no room
    r.room = 100;
    CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);  // the deferred pair is proposed again
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(r.d.pending[0].admit_expert == 10);
    }
}

// A trimmed prompt batch keeps the prompt boundary: once the admits land, the next boundary takes the prompt rule
// again for the rest, with no period wait.
static void test_a_trimmed_prompt_batch_keeps_the_prompt_boundary() {
    rig r(1, 16, 8);
    r.prompt[r.index(0, 8)] = 40;
    r.prompt[r.index(0, 9)] = 30;
    r.room                  = 3;
    r.boundary(0, true);
    CHECK(r.boundary(1, false, 5.0) == MOE_SWAP_DRIVER_SENT);  // token 1
    CHECK(r.last().size() == 1);
    CHECK(r.d.stats.deferred_room == 1);
    CHECK(r.d.policy.prompt_pending);
    CHECK(r.boundary(1, false, 5.0) == MOE_SWAP_DRIVER_SENT);  // token 2: the admit of 8, the policy in flight
    CHECK(r.last().size() == 1 && r.last()[0].kind == MOE_SWAP_MOVE_ADMIT && r.last()[0].expert == 8);
    CHECK(r.d.policy.prompt_pending);
    CHECK(r.boundary(1, false, 5.0) == MOE_SWAP_DRIVER_SENT);  // token 3: the prompt rule again
    CHECK(r.last().size() == 1 && r.last()[0].kind == MOE_SWAP_MOVE_EVICT);
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(r.d.pending[0].admit_expert == 9 && r.d.pending[0].prompt);
    }
    CHECK(r.d.stats.prompt_boundaries == 2);
}

// No room: nothing is sent and every pair is deferred.
static void test_zero_room_sends_nothing() {
    rig r(1, 16, 8);
    r.decode[r.index(0, 8)] = 40;
    r.decode[r.index(0, 9)] = 30;
    r.room                  = 0;
    CHECK(r.to_period() == MOE_SWAP_DRIVER_IDLE);
    CHECK(r.calls.empty());
    CHECK(r.d.pending.empty());
    CHECK(r.d.stats.deferred_room == 2);
    CHECK(r.d.stats.last_room == 0);
}

// Host experts that are file-mapped have no admissible host side: the driver proposes nothing, evicts nothing, and
// says so with the count it passed over.
static void test_no_admissible_host_expert_proposes_nothing_and_says_so() {
    rig r(1, 8, 4);
    std::fill(r.view.admissible.begin(), r.view.admissible.end(), static_cast<uint8_t>(0));
    r.recount();
    r.view.file_mapped      = 4;
    r.decode[r.index(0, 5)] = 90;
    r.to_period();
    CHECK(r.calls.empty());
    CHECK(r.d.stats.boundaries_no_admissible == 4);
    CHECK(r.d.stats.file_mapped_passed == 4);
    const std::string faults = ggml_sycl::moe_swap_driver_summary_faults(r.d.stats, 0);
    CHECK(contains(faults, "no admissible host expert at 4 boundaries (4 file-mapped triplets passed over)"));
}

// The decode graphs that ran after a boundary that moved something are counted, so their tokens can be timed, and so
// are the accepted transactions, one per direction of the round: each one can make a context drop what it recorded.
static void test_decode_graphs_after_a_move_are_counted() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.to_period();  // moves an evict
    r.boundary(3);  // 3 graphs after it; moves the admit
    r.boundary(5);  // 5 graphs after that; moves nothing
    r.boundary(2);  // 2 graphs after a boundary that moved nothing
    CHECK(r.d.stats.graphs_after_move == 8);
    CHECK(r.d.stats.decode_graphs == 14);
    CHECK(r.d.stats.transactions_evict == 1 && r.d.stats.transactions_admit == 1);
    const std::string faults = ggml_sycl::moe_swap_driver_summary_faults(r.d.stats, 0);
    CHECK(contains(faults, "accepted transactions 2 (evict 1, admit 1) over 14 decode graphs"));
}

// What each transaction cost the boundary thread is summed in the stats and printed in the second summary line, so the
// named move's per-move line can stay at DEBUG: every transaction the driver sends adds its copy submission, id
// remap, metadata lookup and whole time, an accepted one or not, and the line says over how many it summed.
static void test_the_summary_sums_what_the_transactions_cost() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.txn_cost              = moe_swap_txn_cost{ 10, 20, 30, 100, 5, 2 };
    r.to_period();  // the evict
    r.txn_cost = moe_swap_txn_cost{ 1, 2, 3, 4, 7, 1 };
    r.boundary();   // the admit
    CHECK(r.d.stats.txn_sent == 2);
    CHECK(r.d.stats.txn_copy_us == 11);
    CHECK(r.d.stats.txn_remap_us == 22);
    CHECK(r.d.stats.txn_meta_us == 33);
    CHECK(r.d.stats.txn_total_us == 104);
    CHECK(r.d.stats.txn_plan_chunks_cloned == 12);
    CHECK(r.d.stats.txn_view_scan_fallbacks == 3);
    const std::string faults = ggml_sycl::moe_swap_driver_summary_faults(r.d.stats, 0);
    CHECK(contains(faults,
                   "transaction cost over 2: copy submit 11 us, id remap 22 us, meta lookup 33 us, total 104 "
                   "us, plan chunks cloned 12, lent-view table walks 3"));
    rig quiet(1, 8, 4);
    CHECK(contains(ggml_sycl::moe_swap_driver_summary_faults(quiet.d.stats, 0), "transaction cost over 0: "));
}

// The two summary lines carry every figure: moves, prompt boundaries, K, open slots, deferrals, file-mapped triplets,
// the off reason and the refusal, busy and drop reasons.
static void test_the_summary_lines_name_every_figure() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 5, MOE_SWAP_MOVE_REFUSED, "host copy not pinned");
    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 0, MOE_SWAP_MOVE_BUSY, "graph active");
    r.to_period();
    r.boundary();      // the admit refused finally: a restore
    for (int i = 0; i < ggml_sycl::MOE_SWAP_PENDING_DROP_STREAK; ++i) {
        r.boundary();  // the restore dropped: an open slot
    }
    const std::string moves = ggml_sycl::moe_swap_driver_summary_moves(r.d.stats, 1, "off (h2d unprobed, decode rule)");
    const std::string faults = ggml_sycl::moe_swap_driver_summary_faults(r.d.stats, 1);
    CHECK(contains(moves, "[MOE-SWAP] device 1: "));
    CHECK(contains(moves, "boundaries"));
    CHECK(contains(moves, "decode graphs"));
    CHECK(contains(moves, "after a move"));
    CHECK(contains(moves, "1 evicts"));
    CHECK(contains(moves, "0 admits"));
    CHECK(contains(moves, "0 restores"));
    CHECK(contains(moves, "pending high-water 1"));
    CHECK(contains(moves, "prompt boundaries 0"));
    CHECK(contains(moves, "K off (h2d unprobed, decode rule)"));
    CHECK(contains(faults, "[MOE-SWAP] device 1: "));
    // The evict moved; the admit refused finally and the busy restore moved nothing, so neither published.
    CHECK(contains(faults, "accepted transactions 1 (evict 1, admit 0) over 9 decode graphs"));
    CHECK(contains(faults, "open slots 1"));
    CHECK(contains(faults, "deferred for host room 0"));
    CHECK(contains(faults, "held for device room 0"));
    CHECK(contains(faults, "off: none"));
    CHECK(contains(faults, "refused: host copy not pinned x1"));
    CHECK(contains(faults, "busy: graph active x4"));
    CHECK(contains(faults, "dropped pending: graph active x1"));
    CHECK(contains(faults,
                   "settled from the plan after a throw: 0 batches (0 moves moved); unsettled at report: 0 moves"));
    CHECK(!contains(faults, "no single-row decode graph"));
}

// A boundary that reaches no boundary of the policy and has nothing pending allocates nothing.
static void test_a_boundary_with_nothing_to_do_does_not_allocate() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.to_period();
    r.boundary();  // the admit
    const size_t before = g_allocs;
    r.boundary();
    r.boundary();
    CHECK(g_allocs == before);
}

// K is 2 x the CPU rate over the host-to-device rate, and 0, the decode rule, when either rate is not a positive
// number: an unprobed device (0), a rate below zero, or NaN.
static void test_the_prompt_gate_is_zero_unless_both_rates_are_positive() {
    CHECK(ggml_sycl::moe_swap_prompt_gate_of(10.0, 5.0) == 4.0);
    CHECK(ggml_sycl::moe_swap_prompt_gate_of(3.0, 12.0) == 0.5);
    CHECK(ggml_sycl::moe_swap_prompt_gate_of(10.0, 0.0) == 0.0);  // the device's h2d rate is not probed
    CHECK(ggml_sycl::moe_swap_prompt_gate_of(0.0, 5.0) == 0.0);
    CHECK(ggml_sycl::moe_swap_prompt_gate_of(0.0, 0.0) == 0.0);
    CHECK(ggml_sycl::moe_swap_prompt_gate_of(-1.0, 5.0) == 0.0);
    CHECK(ggml_sycl::moe_swap_prompt_gate_of(10.0, -1.0) == 0.0);
    CHECK(ggml_sycl::moe_swap_prompt_gate_of(std::nan(""), 5.0) == 0.0);
    CHECK(ggml_sycl::moe_swap_prompt_gate_of(10.0, std::nan("")) == 0.0);
}

// The route counters are copied into the driver's own snapshot arrays, the ones the policy's block inputs point at.
static void test_the_counts_go_into_the_drivers_own_arrays() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.to_period();
    CHECK(r.counts_reads == 1);
    CHECK(r.counts_decode_at == r.d.decode.data());
    CHECK(r.counts_prompt_at == r.d.prompt.data());
    CHECK(r.d.decode[r.index(0, 5)] == 10);
}

// An evict batch whose transaction threw after one move is held unsettled, and the step rethrows. The next boundary
// settles it from its view before anything else: the evict the plan shows moved leaves its admit pending, the two it
// shows resident are dropped and counted, and the pending admit goes in the same boundary.
static void test_an_evict_batch_that_threw_is_settled_from_the_next_view() {
    rig r(1, 16, 8);
    r.decode[r.index(0, 8)]  = 40;
    r.decode[r.index(0, 9)]  = 30;
    r.decode[r.index(0, 10)] = 20;
    r.throw_after            = 1;
    r.txn_cost               = moe_swap_txn_cost{ 10, 20, 30, 100 };
    r.to_period();
    CHECK(r.throws == 1);
    CHECK(r.d.stats.txn_sent == 0 && r.d.stats.txn_total_us == 0);  // a transaction that threw is not counted
    CHECK(r.calls.size() == 1 && r.last().size() == 3);
    CHECK(r.d.unsettled.size() == 3);
    CHECK(r.d.pending.empty());
    CHECK(r.d.stats.evicts == 0 && r.d.stats.transactions_evict == 0);
    CHECK(r.d.stats.unsettled_moves == 3);
    CHECK(contains(ggml_sycl::moe_swap_driver_summary_faults(r.d.stats, 0), "unsettled at report: 3 moves"));
    if (r.calls.size() != 1 || r.last().size() != 3) {
        return;
    }
    const int moved_evict = r.last()[0].expert;
    CHECK(r.last()[0].outcome == MOE_SWAP_MOVE_MOVED && r.last()[1].outcome == ggml_sycl::MOE_SWAP_MOVE_UNSENT);
    CHECK(r.cell(r.view.resident, 0, moved_evict) == 0);  // the transaction published what moved before it threw

    // Token 5.
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.d.unsettled.empty());
    CHECK(r.d.stats.settled_batches == 1 && r.d.stats.settled_moved == 1);
    CHECK(r.d.stats.evicts == 1 && r.d.stats.transactions_evict == 1);
    CHECK(reasons(r.d.stats.busy, ggml_sycl::MOE_SWAP_UNSETTLED_REASON) == 2);
    CHECK(r.d.stats.graphs_after_move == 1);  // the settled move counts as this boundary's
    CHECK(r.calls.size() == 2 && r.last().size() == 1);
    if (r.calls.size() == 2 && r.last().size() == 1) {
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_ADMIT && r.last()[0].expert == 8);
    }
    CHECK(r.d.pending.empty() && r.d.stats.admits == 1);
    const std::string faults = ggml_sycl::moe_swap_driver_summary_faults(r.d.stats, 0);
    CHECK(contains(faults,
                   "settled from the plan after a throw: 1 batches (1 moves moved); unsettled at report: 0 moves"));
    CHECK(contains(faults, "busy: transaction threw before it answered x2"));
}

// An admit batch whose transaction threw after one move: the next boundary counts the admit the plan shows resident
// as moved, and sends the one it does not show again, under the pending rule.
static void test_an_admit_batch_that_threw_is_settled_from_the_next_view() {
    rig r(1, 16, 8);
    r.decode[r.index(0, 8)] = 40;
    r.decode[r.index(0, 9)] = 30;
    r.to_period();  // token 4: two evicts
    CHECK(r.d.pending.size() == 2);
    r.throw_after = 1;
    r.boundary();  // token 5: the two admits, and the throw after the first
    CHECK(r.throws == 1);
    CHECK(r.d.pending.empty() && r.d.unsettled.size() == 2);
    CHECK(r.d.stats.admits == 0 && r.d.stats.transactions_admit == 0);
    CHECK(r.cell(r.view.resident, 0, 8) == 1 && r.cell(r.view.resident, 0, 9) == 0);

    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // token 6: settles, then sends the admit of 9
    CHECK(r.d.stats.settled_batches == 1 && r.d.stats.settled_moved == 1);
    CHECK(r.calls.size() == 3 && r.last().size() == 1);
    if (r.calls.size() == 3 && r.last().size() == 1) {
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_ADMIT && r.last()[0].expert == 9);
    }
    CHECK(r.d.unsettled.empty() && r.d.pending.empty());
    CHECK(r.d.stats.admits == 2 && r.d.stats.transactions_admit == 2);
    CHECK(reasons(r.d.stats.busy, ggml_sycl::MOE_SWAP_UNSETTLED_REASON) == 2);  // each admit the throw was sent
    CHECK(r.d.stats.dropped.empty());
}

// A pending admit whose every transaction throws is BUSY at each throw and its streak advances: once the streak
// reaches the drop bound, the settle that finds it not moved drops it, counted once, and it becomes a restore.
static void test_an_admit_whose_every_transaction_throws_is_dropped() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.to_period();  // token 4: evicts 0
    CHECK(r.d.pending.size() == 1);
    for (int i = 0; i < ggml_sycl::MOE_SWAP_PENDING_DROP_STREAK; ++i) {
        r.throw_after = 0;
        r.boundary();  // tokens 5 to 8: the admit of 5 is sent and the transaction throws
    }
    CHECK(r.throws == ggml_sycl::MOE_SWAP_PENDING_DROP_STREAK);
    CHECK(r.d.stats.dropped.empty());
    CHECK(r.d.unsettled.size() == 1);
    if (r.d.unsettled.size() == 1) {
        CHECK(r.d.unsettled[0].pair.busy_streak == ggml_sycl::MOE_SWAP_PENDING_DROP_STREAK);
    }
    r.throw_after = 0;
    r.boundary();  // token 9: the settle drops the admit; its restore is sent and throws too
    CHECK(reasons(r.d.stats.dropped, ggml_sycl::MOE_SWAP_UNSETTLED_REASON) == 1);
    CHECK(reasons(r.d.stats.busy, ggml_sycl::MOE_SWAP_UNSETTLED_REASON) == 5);
    CHECK(r.calls.size() == 6 && r.last().size() == 1);
    if (r.calls.size() == 6 && r.last().size() == 1) {
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_ADMIT && r.last()[0].expert == 0);  // the restore
    }
    CHECK(r.d.unsettled.size() == 1);
    if (r.d.unsettled.size() == 1) {
        CHECK(r.d.unsettled[0].pair.restore && r.d.unsettled[0].pair.busy_streak == 1);
    }
}

// A boundary with loans outstanding settles nothing, since a loan publishes lent triplets off the card; the next
// boundary without loans settles the batch.
static void test_a_thrown_batch_is_not_settled_while_loans_are_outstanding() {
    rig r(1, 16, 8);
    r.decode[r.index(0, 8)] = 40;
    r.decode[r.index(0, 9)] = 30;
    r.throw_after           = 1;
    r.to_period();  // token 4: two evicts, the transaction throws after the first
    CHECK(r.throws == 1 && r.d.unsettled.size() == 2);
    if (r.calls.size() != 1 || r.last().size() != 2) {
        return;
    }
    const int unmoved = r.last()[1].expert;

    r.cell(r.view.resident, 0, unmoved) = 0;  // lent to a prompt ring, as the loan's publication shows it
    CHECK(r.boundary(1, false, 0.0, /*loans=*/true) == MOE_SWAP_DRIVER_HELD);
    CHECK(r.d.unsettled.size() == 2 && r.d.stats.settled_batches == 0);
    CHECK(r.d.pending.empty() && r.d.stats.evicts == 0);
    r.cell(r.view.resident, 0, unmoved) = 1;  // the loan came back
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.d.unsettled.empty() && r.d.stats.settled_batches == 1 && r.d.stats.settled_moved == 1);
    CHECK(r.d.stats.evicts == 1);
    CHECK(reasons(r.d.stats.busy, ggml_sycl::MOE_SWAP_UNSETTLED_REASON) == 1);
}

// A replaced route table under the same load and shape takes what the old driver has in flight, and the new driver
// sends it; another shape takes nothing. What cannot be carried is counted as open slots in the old driver's figures.
static void test_a_replaced_table_carries_or_drops_what_is_in_flight() {
    {
        rig r(1, 16, 8);
        r.decode[r.index(0, 8)] = 40;
        r.decode[r.index(0, 9)] = 30;
        r.to_period();
        CHECK(r.d.pending.size() == 2);
        moe_swap_driver_state fresh(1, 16);
        moe_swap_driver_state other(2, 16);
        CHECK(!ggml_sycl::moe_swap_driver_carry(r.d, other));
        CHECK(r.d.pending.size() == 2 && other.pending.empty());
        CHECK(ggml_sycl::moe_swap_driver_carry(r.d, fresh));
        CHECK(r.d.pending.empty() && fresh.pending.size() == 2);
        CHECK(fresh.stats.pending_high_water == 2);
        r.d = fresh;
        CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
        CHECK(r.last().size() == 2 && r.last()[0].kind == MOE_SWAP_MOVE_ADMIT);
        CHECK(r.d.pending.empty() && r.d.stats.admits == 2);
    }
    {
        // Every list in flight moves: the latches, the open slots and an unsettled batch with the pending admits.
        moe_swap_driver_state       from(2, 8);
        moe_swap_driver_state       to(2, 8);
        ggml_sycl::moe_swap_pending p;
        p.block = 0;
        from.pending.push_back(p);
        ggml_sycl::moe_swap_unsettled u;
        u.kind       = MOE_SWAP_MOVE_EVICT;
        u.pair.block = 1;
        from.unsettled.push_back(u);
        from.stats.unsettled_moves = 1;
        from.latched[1]            = 1;
        from.open_slots[0]         = 2;
        CHECK(ggml_sycl::moe_swap_driver_carry(from, to));
        CHECK(to.pending.size() == 1 && to.unsettled.size() == 1 && to.latched[1] == 1 && to.open_slots[0] == 2);
        CHECK(from.pending.empty() && from.unsettled.empty() && from.latched[1] == 0 && from.open_slots[0] == 0);
        CHECK(to.stats.unsettled_moves == 1 && from.stats.unsettled_moves == 0);
    }
    {
        moe_swap_driver_state       d(2, 8);
        ggml_sycl::moe_swap_pending p;
        p.block = 0;
        d.pending.push_back(p);
        ggml_sycl::moe_swap_unsettled u;
        u.kind       = MOE_SWAP_MOVE_EVICT;
        u.pair.block = 1;
        d.unsettled.push_back(u);
        CHECK(ggml_sycl::moe_swap_driver_drop_in_flight(d) == 2);
        CHECK(d.pending.empty() && d.unsettled.empty());
        CHECK(d.open_slots[0] == 1 && d.open_slots[1] == 1 && d.stats.open_slots == 2);
        CHECK(contains(ggml_sycl::moe_swap_driver_summary_faults(d.stats, 0), "open slots 2"));
    }
}

// A prompt batch with room for no pair sends nothing and spends the prompt boundary: the next decode boundary follows
// the decode rule, and no second prompt boundary is counted.
static void test_a_prompt_batch_with_room_for_no_pair_spends_the_prompt_boundary() {
    rig r(1, 16, 8);
    r.prompt[r.index(0, 8)] = 40;
    r.prompt[r.index(0, 9)] = 30;
    // Below one pair of 3 bytes.
    r.room                  = 2;
    r.boundary(0, true);
    CHECK(r.boundary(1, false, 5.0) == MOE_SWAP_DRIVER_IDLE);  // token 1
    CHECK(r.calls.empty());
    CHECK(r.d.stats.prompt_boundaries == 1 && r.d.stats.deferred_room == 2);
    CHECK(!r.d.policy.prompt_pending);
    CHECK(r.boundary(1, false, 5.0) == MOE_SWAP_DRIVER_IDLE);  // token 2: the decode rule, before its period
    CHECK(r.d.stats.prompt_boundaries == 1);
    CHECK(r.room_reads == 1);
}

// The view counts each block's admissible cells once, and a boundary reads that count, not the cells.
static void test_the_boundary_reads_each_blocks_admissible_count() {
    moe_swap_plan_view v;
    v.n_blocks   = 2;
    v.n_experts  = 3;
    v.admissible = { 1, 0, 1, 0, 0, 0 };
    ggml_sycl::moe_swap_plan_view_count_admissible(v);
    CHECK(v.admissible_count.size() == 2);
    if (v.admissible_count.size() == 2) {
        CHECK(v.admissible_count[0] == 2 && v.admissible_count[1] == 0);
    }
    v.admissible.pop_back();  // cells that do not match the shape count as none
    ggml_sycl::moe_swap_plan_view_count_admissible(v);
    CHECK(v.admissible_count.size() == 2 && v.admissible_count[0] == 0);

    {
        rig r(1, 8, 4);
        r.view.admissible_count[0] = 0;  // the cells still say four admissible: the count is what is read
        r.decode[r.index(0, 5)]    = 10;
        r.to_period();
        CHECK(r.d.stats.boundaries_no_admissible == 4);
    }
    {
        rig r(1, 8, 4);
        r.view.admissible_count.clear();
        CHECK(r.boundary() == MOE_SWAP_DRIVER_OFF);
        CHECK(same(r.d.stats.off_reason, "plan view does not match the route table"));
    }
}

// Boundaries that each followed a prompt graph and saw no single-row decode graph, as parallel sequences or
// speculative decoding produce, are named in the summary: the policy was seeded at each and never swapped.
static void test_the_summary_names_a_run_with_no_single_row_decode_graph() {
    rig r(1, 8, 4);
    for (int i = 0; i < 3; ++i) {
        r.boundary(0, /*after_prompt=*/true);
    }
    CHECK(r.d.stats.boundaries_after_prompt == 3 && r.d.stats.decode_graphs == 0);
    const char * note = "no single-row decode graph at 3 boundaries: every one read as a prompt, so nothing swapped";
    CHECK(contains(ggml_sycl::moe_swap_driver_summary_faults(r.d.stats, 0), note));
    r.boundary(1);
    CHECK(!contains(ggml_sycl::moe_swap_driver_summary_faults(r.d.stats, 0), "no single-row decode graph"));
}

// A BUSY answer for device zone room is not sent again while the zone's room epoch is what it was at that answer: the
// admit is held, counted as held, its drop streak stands still and nothing is dropped, and the policy stays in flight.
// A boundary that only holds allocates nothing. A changed epoch sends it once more, and a zone still full holds it
// under the new epoch.
static void test_a_zone_full_admit_is_held_while_the_room_epoch_is_unchanged() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.to_period();                                // token 4: evicts 0
    r.answer_zone_full(0, 5);
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // token 5: the admit meets a full zone
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 5) == 1);
    r.decode[r.index(0, 6)] = 50;                 // a pair the policy would take, were it not in flight
    const size_t allocs     = g_allocs;
    for (int i = 0; i < 4; ++i) {
        CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);    // tokens 6 to 9: settled, the epoch unchanged, nothing sent
    }
    CHECK(g_allocs == allocs);                          // a boundary that only holds allocates nothing
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 5) == 1);  // exactly one admit for that expert in every batch sent
    CHECK(r.calls.size() == 2);                         // the evict and that admit: token 8's period proposed nothing
    CHECK(r.d.policy.usage_of(0, 6) == 0.0);            // and absorbed nothing
    CHECK(r.d.stats.dropped.empty());
    CHECK(reasons(r.d.stats.busy, "WEIGHT zone full") == 1);
    CHECK(r.d.stats.admits_room_held == 4);
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(!r.d.pending[0].restore && r.d.pending[0].busy_streak == 1 && r.d.pending[0].held_streak == 4);
    }
    CHECK(contains(ggml_sycl::moe_swap_driver_summary_faults(r.d.stats, 0), "held for device room 4"));

    r.room_epoch = 1;                             // a block went back to the zone
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // token 10: sent once more
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 5) == 2);
    CHECK(reasons(r.d.stats.busy, "WEIGHT zone full") == 2);
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(r.d.pending[0].busy_streak == 2 && r.d.pending[0].held_streak == 0);
    }
    CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);  // token 11: held under the new epoch
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 5) == 2);
    CHECK(r.d.stats.dropped.empty());
}

// A held admit is given up at the MOE_SWAP_PENDING_HOLD_BOUND-th settled boundary at which no outside room arrived
// (the epoch moved by no more than the boundary's own give-backs): it becomes a restore, which goes at that boundary.
// The restore meets the full zone too, is held the same way and sent only that once, and leaves its slot open; the
// policy then proposes again. An unsettled boundary holds without counting.
static void test_a_held_admit_is_given_up_at_the_hold_bound() {
    const int bound = ggml_sycl::MOE_SWAP_PENDING_HOLD_BOUND;
    rig       r(2, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.answer_zone_full(0, 5);
    r.answer_zone_full(0, 0);
    r.to_period();                                // evicts 0 of block 0
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // the admit of 5 meets a full zone
    CHECK(r.boundary(1, false, 0.0, false, /*settled=*/false) == MOE_SWAP_DRIVER_IDLE);  // held, and not counted
    for (int i = 0; i < bound - 1; ++i) {
        CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);
    }
    CHECK(r.calls.size() == 2 && r.d.stats.dropped.empty());  // one short of the bound: still held
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(!r.d.pending[0].restore && r.d.pending[0].held_streak == bound - 1);
    }

    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // the bound: given up, and its restore goes at this boundary
    CHECK(r.calls.size() == 3 && r.last().size() == 1);
    if (r.calls.size() == 3 && r.last().size() == 1) {
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_ADMIT && r.last()[0].block == 0 && r.last()[0].expert == 0);
    }
    CHECK(reasons(r.d.stats.dropped, "WEIGHT zone full") == 1);
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(r.d.pending[0].restore && r.d.pending[0].room_held && r.d.pending[0].held_streak == 0);
    }
    for (int i = 0; i < bound - 1; ++i) {
        CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);
    }
    CHECK(r.calls.size() == 3 && r.d.pending.size() == 1);  // the restore was sent once, and is still held
    CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);            // the bound again: the restore is given up, nothing sent
    CHECK(r.calls.size() == 3);
    CHECK(r.d.pending.empty());
    CHECK(reasons(r.d.stats.dropped, "WEIGHT zone full") == 2);
    CHECK(reasons(r.d.stats.busy, "WEIGHT zone full") == 2);  // one answer each: no retry
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 5) == 1 && r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 0) == 1);
    CHECK(r.d.stats.open_slots == 1 && r.d.open_slots[0] == 1);
    CHECK(r.d.stats.admits_room_held == 2u * static_cast<unsigned>(bound - 1) + 1u);

    // Nothing is pending, so the policy is out of flight: block 1's hot host expert is proposed at the next period.
    r.decode[r.index(1, 6)] = 30;
    CHECK(r.to_period() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.last().size() == 1);
    if (!r.last().empty()) {
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_EVICT && r.last()[0].block == 1);
    }
}

// A change of the room epoch before the bound sends the held admit again instead of giving it up, and a zone still
// full holds it under the new epoch with the count started over.
static void test_a_room_epoch_change_before_the_bound_sends_the_held_admit_again() {
    const int bound = ggml_sycl::MOE_SWAP_PENDING_HOLD_BOUND;
    rig       r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.answer_zone_full(0, 5, 2);
    r.to_period();  // evicts 0
    r.boundary();   // the admit of 5 meets a full zone
    for (int i = 0; i < bound - 1; ++i) {
        CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);
    }
    r.room_epoch = 7;
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // the bound's boundary, but the epoch changed: sent, not given up
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 5) == 2);
    CHECK(r.d.stats.dropped.empty());
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(!r.d.pending[0].restore && r.d.pending[0].held_streak == 0 && r.d.pending[0].busy_streak == 2);
    }
    for (int i = 0; i < bound - 1; ++i) {
        CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);  // held under the new epoch, counted from nothing
    }
    CHECK(r.d.stats.dropped.empty() && r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 5) == 2);
    r.room_epoch = 8;
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // room at last: the admit lands
    CHECK(r.d.pending.empty() && r.d.stats.admits == 1 && r.d.stats.open_slots == 0);
}

// A zone-full answer that is sent counts toward the drop streak like any BUSY answer: with the epoch changing before
// every boundary nothing is held, and the fourth settled answer in a row drops the admit.
static void test_a_zone_full_admit_sent_at_every_boundary_follows_the_drop_streak() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.answer_zone_full(0, 5);
    r.to_period();  // evicts 0
    for (int i = 0; i < ggml_sycl::MOE_SWAP_PENDING_DROP_STREAK; ++i) {
        r.room_epoch += 1;
        CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
    }
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 5) == static_cast<size_t>(ggml_sycl::MOE_SWAP_PENDING_DROP_STREAK));
    CHECK(reasons(r.d.stats.dropped, "WEIGHT zone full") == 1);
    CHECK(r.d.stats.admits_room_held == 0);
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(r.d.pending[0].restore && !r.d.pending[0].room_held);
    }
}

// A transaction moves the room epoch itself when it gives back the members it minted before the zone refused a later
// one: room the zone had before, not room it gained. An admit refused in such a transaction is still held, under the
// epoch the transaction left. Room from outside while a transaction runs moves the epoch past what the transaction
// gave back, so that answer holds nothing and the admit is sent again.
static void test_a_transaction_that_moves_the_epoch_itself_still_holds_the_admit() {
    rig r(1, 8, 4);
    r.decode[r.index(0, 5)] = 10;
    r.to_period();                                // token 4: evicts 0
    r.answer_zone_full(0, 5);
    r.txn_self_moves = 2;                         // each transaction gives back two members it minted
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // token 5: refused for room, the epoch moved by its own give-backs
    CHECK(r.room_epoch == 2);
    for (int i = 0; i < 3; ++i) {
        CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);  // held: nothing but the transaction moved the epoch
    }
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 5) == 1);
    CHECK(r.d.stats.admits_room_held == 3);
    CHECK(reasons(r.d.stats.busy, "WEIGHT zone full") == 1);
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(r.d.pending[0].room_held && r.d.pending[0].room_epoch == 2 && r.d.pending[0].held_streak == 3);
    }

    r.room_epoch += 1;                            // a block went back between boundaries: the admit is sent
    r.txn_outside_moves = 1;                      // and another goes back while that transaction runs
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // refused again, but the epoch moved by more than its own give-backs
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 5) == 2);
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(!r.d.pending[0].room_held);
    }
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // so it is sent at the next boundary: its own give-backs alone
    CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);  // and held again
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 5) == 3);
    CHECK(r.d.stats.dropped.empty());
    CHECK(r.d.stats.admits_room_held == 4);
}

// A held admit is not in the batch another pending admit is sent in. When that transaction moves the epoch by its own
// give-backs alone, the held admit stays held under the epoch it left; when room from outside arrives while it runs,
// the held admit is sent at the next boundary.
static void test_a_held_admit_follows_the_epoch_past_another_admits_transaction() {
    rig r(1, 16, 8);
    r.decode[r.index(0, 8)] = 40;
    r.decode[r.index(0, 9)] = 30;
    r.to_period();  // two evicts
    CHECK(r.d.pending.size() == 2);
    r.answer_zone_full(0, 8);
    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 9, MOE_SWAP_MOVE_BUSY, "graph active", 2);
    r.txn_self_moves = 3;
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // both admits: 8 meets a full zone, 9 a transient
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // 9 alone, and its transaction moves the epoch by its give-backs
    CHECK(r.last().size() == 1);
    if (!r.last().empty()) {
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_ADMIT && r.last()[0].expert == 9);
    }
    r.txn_outside_moves = 1;
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // 9 alone again, 8 still held; room from outside while it runs
    CHECK(r.last().size() == 1);
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 8) == 1);
    CHECK(r.d.stats.admits == 1);                 // 9 landed
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // the outside room sends 8 again
    CHECK(r.count_of(MOE_SWAP_MOVE_ADMIT, 0, 8) == 2);
    CHECK(r.last().size() == 1);
    if (!r.last().empty()) {
        CHECK(r.last()[0].expert == 8);
    }
    CHECK(r.d.stats.dropped.empty());
}

// A transaction that throws takes only the admits it was sent: a held admit was not in the batch, so it stays pending
// and held, and the sent one waits unsettled.
static void test_a_throw_leaves_a_held_admit_pending() {
    rig r(1, 16, 8);
    r.decode[r.index(0, 8)] = 40;
    r.decode[r.index(0, 9)] = 30;
    r.to_period();  // two evicts
    CHECK(r.d.pending.size() == 2);
    r.answer_zone_full(0, 8);
    r.answer(MOE_SWAP_MOVE_ADMIT, 0, 9, MOE_SWAP_MOVE_BUSY, "graph active", 1);
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);  // both admits: 8 meets a full zone, 9 a transient
    r.throw_after = 0;
    r.boundary();                                 // only the admit of 9 is sent, and the transaction throws
    CHECK(r.throws == 1);
    CHECK(r.last().size() == 1);
    if (!r.last().empty()) {
        CHECK(r.last()[0].kind == MOE_SWAP_MOVE_ADMIT && r.last()[0].expert == 9);
    }
    CHECK(r.d.pending.size() == 1 && r.d.unsettled.size() == 1 && r.d.stats.unsettled_moves == 1);
    if (r.d.pending.size() == 1 && r.d.unsettled.size() == 1) {
        CHECK(r.d.pending[0].admit_expert == 8 && r.d.pending[0].room_held);
        CHECK(r.d.unsettled[0].pair.admit_expert == 9 && !r.d.unsettled[0].pair.room_held);
    }
    CHECK(reasons(r.d.stats.busy, ggml_sycl::MOE_SWAP_UNSETTLED_REASON) == 1);
}

// What a transaction moved is recorded without allocating: the step reserves the lists it records into before it sends
// the batch, since a moved triplet cannot be taken back and an allocation that failed after the move would leave the
// driver not knowing it moved. Every allocation fails from the moment the transaction has answered. The batch holds a
// moved evict, a final refusal and a BUSY one, each of a reason the driver has not counted yet.
static void test_the_evict_batch_is_recorded_without_allocating() {
    rig r(3, 8, 4);
    for (int b = 0; b < 3; ++b) {
        r.decode[r.index(b, 5)] = 10;
    }
    r.answer(MOE_SWAP_MOVE_EVICT, 1, 0, MOE_SWAP_MOVE_REFUSED, "refused for one triplet");
    r.answer(MOE_SWAP_MOVE_EVICT, 2, 0, MOE_SWAP_MOVE_BUSY, "busy for now");
    CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);
    CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);
    CHECK(r.boundary() == MOE_SWAP_DRIVER_IDLE);
    r.fail_allocs = true;
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.alloc_failures == 0);
    CHECK(r.d.stats.evicts == 1);
    CHECK(r.d.pending.size() == 1);
    if (r.d.pending.size() == 1) {
        CHECK(r.d.pending[0].block == 0 && r.d.pending[0].admit_expert == 5 && r.d.pending[0].evict_expert == 0);
    }
    CHECK(reasons(r.d.stats.refused, "refused for one triplet") == 1);
    CHECK(reasons(r.d.stats.busy, "busy for now") == 1);
}

// The same for a batch of pending admits: the answers a boundary counts are a final refusal of a reason not met yet,
// and the drop of an admit that was BUSY at the streak, whose reason the dropped list has not held.
static void test_the_admit_batch_is_recorded_without_allocating() {
    {
        rig r(2, 8, 4);
        r.decode[r.index(0, 5)] = 10;
        r.decode[r.index(1, 5)] = 10;
        r.to_period();
        CHECK(r.d.pending.size() == 2);
        r.answer(MOE_SWAP_MOVE_ADMIT, 0, 5, MOE_SWAP_MOVE_REFUSED, "admit refused for good");
        r.answer(MOE_SWAP_MOVE_ADMIT, 1, 5, MOE_SWAP_MOVE_BUSY, "graph active");
        r.fail_allocs = true;
        CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
        CHECK(r.alloc_failures == 0);
        CHECK(reasons(r.d.stats.refused, "admit refused for good") == 1);
        CHECK(reasons(r.d.stats.busy, "graph active") == 1);
        CHECK(r.d.pending.size() == 2);  // the refused admit became a restore; the busy one stays
    }
    {
        rig r(1, 8, 4);
        r.decode[r.index(0, 5)] = 10;
        r.to_period();
        r.answer(MOE_SWAP_MOVE_ADMIT, 0, 5, MOE_SWAP_MOVE_BUSY, "graph active");
        for (int i = 0; i < ggml_sycl::MOE_SWAP_PENDING_DROP_STREAK - 1; ++i) {
            CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
        }
        CHECK(reasons(r.d.stats.dropped, "graph active") == 0);
        r.fail_allocs = true;
        CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
        CHECK(r.alloc_failures == 0);
        CHECK(reasons(r.d.stats.dropped, "graph active") == 1);
        CHECK(r.d.pending.size() == 1 && r.d.pending[0].restore);
    }
}

// The zone-refusal line names what the refused triplet needed (three slots for a triplet with a slot, its members'
// own bytes summed for one with none), the largest free block the zone had when it refused, and what the zone had
// free after the batch, the sizes in bytes, under the driver's prefix.
static void test_the_zone_refusal_line_names_its_figures() {
    const std::string line =
        ggml_sycl::moe_swap_zone_refusal_line(1, 276, 300, 921856, 3 * 921856, 917504, 331806720, 924928);
    CHECK(line ==
          "[MOE-SWAP] device 1: WEIGHT zone refused 276 of 300 admits for room: a triplet needs 3 x 921856 = 2765568 "
          "bytes, largest free block at refusal 917504 bytes; after the batch zone_available 331806720 bytes, "
          "zone_largest_free 924928 bytes");
    std::printf("  zone-refusal line: %s\n", line.c_str());

    // A Q4_K gate and up beside a Q5_K down: no slot, so the line names the members' own sum, not three of one.
    const size_t      own = 2 * 589824 + 720896;
    const std::string unslotted =
        ggml_sycl::moe_swap_zone_refusal_line(0, 90, 1152, 0, own, 1179648, 201457664, 1179648);
    CHECK(unslotted ==
          "[MOE-SWAP] device 0: WEIGHT zone refused 90 of 1152 admits for room: a triplet needs 1900544 bytes, its "
          "members at their own sizes (no slot), largest free block at refusal 1179648 bytes; after the batch "
          "zone_available 201457664 bytes, zone_largest_free 1179648 bytes");
    CHECK(unslotted.find(" x ") == std::string::npos);
}

// The free-block census names the zone's free blocks and bytes, how many allocations of the refused member's bytes
// they hold (each block whole), and the largest sizes with their counts, largest first, cut at `top` with the rest
// counted.
static void test_the_zone_free_census_line_names_the_largest_sizes() {
    const std::vector<size_t> free_sizes = { 262144, 917504, 2000000, 917504, 262144, 921344, 917504, 262144, 262144 };
    const std::string         line       = ggml_sycl::moe_swap_zone_free_census_line(1, free_sizes, 921856, 921856, 3);
    CHECK(line ==
          "[MOE-SWAP] device 1: WEIGHT zone free blocks at the first refusal: 9 blocks, 6722432 bytes, room for 2 "
          "allocations of the refused member's 921856 bytes; largest: 2000000 x 1, 921344 x 1, 917504 x 3, and 4 "
          "blocks of 1 smaller size");
    std::printf("  zone-census line: %s\n", line.c_str());

    const std::string all = ggml_sycl::moe_swap_zone_free_census_line(0, { 512, 1024, 512 }, 2048, 2048, 8);
    CHECK(all ==
          "[MOE-SWAP] device 0: WEIGHT zone free blocks at the first refusal: 3 blocks, 2048 bytes, room for 0 "
          "allocations of the refused member's 2048 bytes; largest: 1024 x 1, 512 x 2");

    // An unslotted member off the zone's grain (921816 bytes) takes a 921856-byte block, so a 921840-byte block holds
    // none and a block one byte short of two allocations holds one, not the two its own size would divide into.
    const std::string unaligned = ggml_sycl::moe_swap_zone_free_census_line(0, { 1843711, 921840 }, 921816, 921856, 8);
    CHECK(unaligned ==
          "[MOE-SWAP] device 0: WEIGHT zone free blocks at the first refusal: 2 blocks, 2765551 bytes, room for 1 "
          "allocations of the refused member's 921816 bytes; largest: 1843711 x 1, 921840 x 1");

    const std::string none = ggml_sycl::moe_swap_zone_free_census_line(0, {}, 2048, 2048, 8);
    CHECK(none ==
          "[MOE-SWAP] device 0: WEIGHT zone free blocks at the first refusal: 0 blocks, 0 bytes, room for 0 "
          "allocations of the refused member's 2048 bytes; largest: none");
}

// The diagnostic arms rank by prompt counts alone, including single hits. In-flight admits
// still run even with periodic proposals disabled. A new prompt re-arms the prompt pass.
static void test_freeze_and_capped() {
    using ggml_sycl::moe_swap_parse_profile;
    using ggml_sycl::moe_swap_profile;
    using ggml_sycl::moe_swap_profile_params;
    CHECK(moe_swap_parse_profile(nullptr) == moe_swap_profile::CURRENT);
    CHECK(moe_swap_parse_profile("current") == moe_swap_profile::CURRENT);
    CHECK(moe_swap_parse_profile("freeze") == moe_swap_profile::FREEZE);
    CHECK(moe_swap_parse_profile("capped") == moe_swap_profile::CAPPED);
    CHECK(moe_swap_parse_profile("") == moe_swap_profile::INVALID);
    CHECK(moe_swap_parse_profile("capped!") == moe_swap_profile::INVALID);
    rig invalid(1, 8, 2, moe_swap_profile_params(moe_swap_profile::INVALID));
    CHECK(invalid.boundary(0, true) == MOE_SWAP_DRIVER_OFF && invalid.calls.empty());
    CHECK(moe_swap_profile_params(moe_swap_profile::CURRENT).period == 4);
    rig frozen(1, 8, 2, moe_swap_profile_params(moe_swap_profile::FREEZE));
    frozen.prompt[3] = 1;
    frozen.boundary(0, true);
    frozen.decode[4] = 50;
    CHECK(frozen.boundary(1, false, 100.0, true) == MOE_SWAP_DRIVER_HELD);
    CHECK(frozen.boundary() == MOE_SWAP_DRIVER_SENT);
    CHECK(frozen.d.pending.size() == 1 && frozen.d.pending.front().admit_expert == 3);
    CHECK(frozen.boundary() == MOE_SWAP_DRIVER_SENT);
    CHECK(frozen.count_of(MOE_SWAP_MOVE_ADMIT, 0, 3) == 1);
    const int reads = frozen.counts_reads;
    CHECK(frozen.boundary(64) == MOE_SWAP_DRIVER_IDLE);
    CHECK(frozen.counts_reads == reads && frozen.calls.size() == 2);
    frozen.prompt[5] = 10;
    frozen.boundary(0, true);
    CHECK(frozen.boundary() == MOE_SWAP_DRIVER_SENT);
    CHECK(frozen.d.pending.size() == 1 && frozen.d.pending.front().admit_expert == 5);

    const auto capped = moe_swap_profile_params(moe_swap_profile::CAPPED);
    rig        r(2, 128, 64, capped);
    for (int b = 0; b < 2; ++b) {
        for (int e = 64; e < 128; ++e) {
            r.prompt[r.index(b, e)] = 2 + b;
        }
    }
    r.boundary(0, true);
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT);
    CHECK(r.d.pending.size() == 96 && r.d.pending.front().block == 1 && r.d.pending.back().block == 0);
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT && r.d.pending.empty());
    CHECK(r.boundary(13) == MOE_SWAP_DRIVER_IDLE);
    CHECK(r.boundary() == MOE_SWAP_DRIVER_SENT && r.d.pending.size() == 16);
    CHECK(r.d.stats.prompt_proposals == 96 && r.d.stats.prompt_boundaries == 1);

    // A partial room grant must not replenish the 96-pair budget on the next boundary.
    rig small(1, 8, 2, capped);
    small.prompt[3] = small.prompt[4] = 5;
    small.room                        = 3;
    small.boundary(0, true);
    CHECK(small.boundary() == MOE_SWAP_DRIVER_SENT && small.d.pending.size() == 1);
    CHECK(small.boundary() == MOE_SWAP_DRIVER_SENT && small.d.pending.empty());
    CHECK(small.boundary() == MOE_SWAP_DRIVER_IDLE && small.d.stats.deferred_room == 1);
}

int main() {
    test_freeze_and_capped();
    test_a_period_boundary_sends_its_evicts_alone();
    test_pending_admits_go_first_and_hold_the_policy_in_flight();
    test_a_refused_evict_makes_no_pending_admit_and_latches_its_block();
    test_residency_comes_from_the_view_at_each_boundary();
    test_nothing_is_proposed_for_an_ineligible_block();
    test_a_finally_refused_admit_sends_a_restore();
    test_a_dropped_restore_is_one_open_slot();
    test_the_drop_streak_counts_settled_boundaries_with_one_reason();
    test_loans_outstanding_hold_every_transaction();
    test_the_driver_is_off_without_a_held_card_or_on_a_multi_device_plan();
    test_the_gate_reaches_the_policy();
    test_a_batch_is_trimmed_to_the_host_room_hottest_first();
    test_a_trimmed_prompt_batch_keeps_the_prompt_boundary();
    test_zero_room_sends_nothing();
    test_no_admissible_host_expert_proposes_nothing_and_says_so();
    test_decode_graphs_after_a_move_are_counted();
    test_the_summary_lines_name_every_figure();
    test_the_summary_sums_what_the_transactions_cost();
    test_a_boundary_with_nothing_to_do_does_not_allocate();
    test_the_prompt_gate_is_zero_unless_both_rates_are_positive();
    test_the_counts_go_into_the_drivers_own_arrays();
    test_an_evict_batch_that_threw_is_settled_from_the_next_view();
    test_an_admit_batch_that_threw_is_settled_from_the_next_view();
    test_an_admit_whose_every_transaction_throws_is_dropped();
    test_a_thrown_batch_is_not_settled_while_loans_are_outstanding();
    test_a_replaced_table_carries_or_drops_what_is_in_flight();
    test_a_prompt_batch_with_room_for_no_pair_spends_the_prompt_boundary();
    test_the_boundary_reads_each_blocks_admissible_count();
    test_the_summary_names_a_run_with_no_single_row_decode_graph();
    test_a_zone_full_admit_is_held_while_the_room_epoch_is_unchanged();
    test_a_held_admit_is_given_up_at_the_hold_bound();
    test_a_room_epoch_change_before_the_bound_sends_the_held_admit_again();
    test_a_transaction_that_moves_the_epoch_itself_still_holds_the_admit();
    test_a_held_admit_follows_the_epoch_past_another_admits_transaction();
    test_a_zone_full_admit_sent_at_every_boundary_follows_the_drop_streak();
    test_a_throw_leaves_a_held_admit_pending();
    test_the_evict_batch_is_recorded_without_allocating();
    test_the_admit_batch_is_recorded_without_allocating();
    test_the_zone_refusal_line_names_its_figures();
    test_the_zone_free_census_line_names_the_largest_sizes();

    if (g_failed != 0) {
        std::printf("test-sycl-moe-swap-driver: %d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("test-sycl-moe-swap-driver: all checks passed\n");
    return 0;
}
