// Host-only check of the 8-bit FFN activation placement (q4-int8-plan.hpp). Every refusal reason is exercised with
// one mutation of a valid case, each refusal must say which condition failed, and a sweep of the down output over
// both dead buffers checks the property the placement exists for: an accepted plan never touches a kept span, stays
// inside the dead buffers, is 64-byte aligned and keeps the two activations apart.
#include "q4-int8-plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static void check_condition(bool ok) {
    if (!ok) {
        std::abort();
    }
}

static constexpr uint64_t dead_bytes = ggml_sycl_q4_int8_dead_bytes(512);
static constexpr uint64_t down_out   = uint64_t(512) * 6656 * 4;
static constexpr uint64_t half_in    = uint64_t(512) * 6656 * 2;
static constexpr uint64_t side       = uint64_t(512) * 19968 * 2;

// The activation sizes as plain numbers, not as the planner computes them: int8 [512][k], then one float per 256
// columns of each of the 512 rows. K 6656 is gate and up, K 19968 is down.
static constexpr uint64_t up_q_bytes   = 3407872;   // 512 * 6656
static constexpr uint64_t up_d_bytes   = 53248;     // 26 * 512 * 4
static constexpr uint64_t down_q_bytes = 10223616;  // 512 * 19968
static constexpr uint64_t down_d_bytes = 159744;    // 78 * 512 * 4
static constexpr uint64_t up_bytes     = up_q_bytes + up_d_bytes;
static constexpr uint64_t down_bytes   = down_q_bytes + down_d_bytes;

// The valid case: two adjacent dead buffers, the down output apart, the half activation and side buffer apart.
static ggml_sycl_q4_int8_facts valid_facts() {
    ggml_sycl_q4_int8_facts f;
    f.rows    = 512;
    f.dead[0] = { 0x100000000ull, dead_bytes };
    f.dead[1] = { 0x100000000ull + dead_bytes, dead_bytes };
    f.keep[0] = { 0x300000000ull, down_out };
    f.keep[1] = { 0x400000000ull, half_in };
    f.keep[2] = { 0x500000000ull, side };
    return f;
}

static bool disjoint(uint64_t alo, uint64_t abytes, uint64_t blo, uint64_t bbytes) {
    return alo + abytes <= blo || blo + bbytes <= alo;
}

static bool inside_dead(const ggml_sycl_q4_int8_facts & f, uint64_t lo, uint64_t bytes) {
    for (const auto & d : f.dead) {
        if (lo >= d.lo && lo + bytes <= d.lo + d.bytes) {
            return true;
        }
    }
    return false;
}

// An accepted plan is a placement the kernels may use.
static void check_placement(const ggml_sycl_q4_int8_facts & f, const ggml_sycl_q4_int8_plan & p) {
    const uint64_t uq = uint64_t(f.rows) * 6656;
    const uint64_t dq = uint64_t(f.rows) * 19968;
    const uint64_t ub = uq + up_d_bytes;
    const uint64_t db = dq + down_d_bytes;
    check_condition(p.up_act && p.down_act);
    check_condition(!(p.up_act & 63) && !(p.down_act & 63));
    check_condition(!((p.up_act + uq) & 63));
    check_condition(!((p.down_act + dq) & 63));
    check_condition(inside_dead(f, p.up_act, ub) && inside_dead(f, p.down_act, db));
    check_condition(disjoint(p.up_act, ub, p.down_act, db));
    for (const auto & k : f.keep) {
        check_condition(disjoint(p.up_act, ub, k.lo, k.bytes));
        check_condition(disjoint(p.down_act, db, k.lo, k.bytes));
    }
}

static void check_reason(const char * what, const ggml_sycl_q4_int8_facts & f, ggml_sycl_q4_int8_decline want) {
    const ggml_sycl_q4_int8_plan p = ggml_sycl_q4_int8_decide(f);
    printf("%-40s %s (want %s): %s\n", what, ggml_sycl_q4_int8_decline_name(p.reason),
           ggml_sycl_q4_int8_decline_name(want), p.detail);
    check_condition(p.reason == want);
    // A refusal says which condition failed and hands out no address; a verdict of OK carries no text.
    check_condition((p.reason == GGML_SYCL_Q4_INT8_OK) == (p.detail[0] == 0));
    if (p.reason != GGML_SYCL_Q4_INT8_OK) {
        check_condition(!p.up_act && !p.down_act);
    } else {
        check_placement(f, p);
    }
}

// The planner's sizes are the numbers above: a halved scale count or a trimmed quantised row changes where the
// second activation starts and what the kernels read.
static void check_sizes() {
    check_condition(ggml_sycl_q4_int8_act_q_bytes(ggml_sycl_q4_int8_k_up, 512) == up_q_bytes);
    check_condition(ggml_sycl_q4_int8_act_d_bytes(ggml_sycl_q4_int8_k_up) == up_d_bytes);
    check_condition(ggml_sycl_q4_int8_act_bytes(ggml_sycl_q4_int8_k_up, 512) == up_bytes);
    check_condition(ggml_sycl_q4_int8_act_q_bytes(ggml_sycl_q4_int8_k_down, 512) == down_q_bytes);
    check_condition(ggml_sycl_q4_int8_act_d_bytes(ggml_sycl_q4_int8_k_down) == down_d_bytes);
    check_condition(ggml_sycl_q4_int8_act_bytes(ggml_sycl_q4_int8_k_down, 512) == down_bytes);
    check_condition(dead_bytes == uint64_t(40894464));  // 512 * 19968 * 4
    // Fewer rows: the q part and the dead buffer shrink with the rows, the d part does not (its row stride is 512).
    check_condition(ggml_sycl_q4_int8_act_bytes(ggml_sycl_q4_int8_k_up, 65) == 65 * 6656 + up_d_bytes);
    check_condition(ggml_sycl_q4_int8_act_bytes(ggml_sycl_q4_int8_k_down, 65) == 65 * 19968 + down_d_bytes);
    check_condition(ggml_sycl_q4_int8_dead_bytes(65) == uint64_t(65) * 19968 * 4);
}

// An accepted plan at exactly these two addresses.
static void check_at(const char * what, const ggml_sycl_q4_int8_facts & f, uint64_t down_want, uint64_t up_want) {
    const ggml_sycl_q4_int8_plan p = ggml_sycl_q4_int8_decide(f);
    printf("%-40s down %llx (want %llx) up %llx (want %llx)\n", what, (unsigned long long) p.down_act,
           (unsigned long long) down_want, (unsigned long long) p.up_act, (unsigned long long) up_want);
    check_condition(p.reason == GGML_SYCL_Q4_INT8_OK);
    check_placement(f, p);
    check_condition(p.down_act == down_want && p.up_act == up_want);
}

static void check_decisions() {
    const ggml_sycl_q4_int8_facts base = valid_facts();
    check_reason("valid", base, GGML_SYCL_Q4_INT8_OK);

    ggml_sycl_q4_int8_facts f = base;
    f.dead[0].lo              = 0;
    check_reason("first dead buffer unresolved", f, GGML_SYCL_Q4_INT8_UNRESOLVED);
    f            = base;
    f.dead[1].lo = 0;
    check_reason("second dead buffer unresolved", f, GGML_SYCL_Q4_INT8_UNRESOLVED);

    f               = base;
    f.dead[0].bytes = dead_bytes - 4;
    check_reason("first dead buffer short", f, GGML_SYCL_Q4_INT8_DEAD_SHORT);
    f               = base;
    f.dead[1].bytes = 4096;
    check_reason("second dead buffer short", f, GGML_SYCL_Q4_INT8_DEAD_SHORT);

    f = base;
    f.dead[0].lo += 16;
    check_reason("first dead buffer unaligned", f, GGML_SYCL_Q4_INT8_DEAD_ALIGN);
    f = base;
    f.dead[1].lo += 32;
    check_reason("second dead buffer unaligned", f, GGML_SYCL_Q4_INT8_DEAD_ALIGN);

    f            = base;
    f.dead[1].lo = base.dead[0].lo + 64;
    check_reason("dead buffers overlap", f, GGML_SYCL_Q4_INT8_DEAD_OVERLAP);
    f         = base;
    f.dead[1] = base.dead[0];
    check_reason("dead buffers identical", f, GGML_SYCL_Q4_INT8_DEAD_OVERLAP);

    // The rows of the batch: the floor and every count up to 512, whole multiples of 32 or not.
    for (int rows : { 0, -1, 63, 513, 1024 }) {
        f      = base;
        f.rows = rows;
        check_reason("row count outside the range", f, GGML_SYCL_Q4_INT8_ROWS);
    }
    for (int rows : { 64, 65, 448, 511, 512 }) {
        f      = base;
        f.rows = rows;
        check_reason("row count inside the range", f, GGML_SYCL_Q4_INT8_OK);
    }
    // The dead buffers of a batch of 200 rows are the F32 results of 200 rows: one byte less is short.
    f      = base;
    f.rows = 200;
    for (int i = 0; i < 2; ++i) {
        f.dead[i].bytes = ggml_sycl_q4_int8_dead_bytes(200);
    }
    f.dead[1].lo = base.dead[0].lo + f.dead[0].bytes;
    check_reason("dead buffers of 200 rows", f, GGML_SYCL_Q4_INT8_OK);
    f.dead[1].bytes -= 1;
    check_reason("dead buffer of 200 rows short", f, GGML_SYCL_Q4_INT8_DEAD_SHORT);
    // The activations of 200 rows fit their pieces exactly, at sizes of 200 rows.
    f                      = base;
    f.rows                 = 200;
    const uint64_t down200 = uint64_t(200) * 19968 + down_d_bytes;
    const uint64_t up200   = uint64_t(200) * 6656 + up_d_bytes;
    f.keep[0]              = { base.dead[0].lo + down200, 4096 };
    f.keep[1]              = { base.dead[0].lo + down200 + 4096 + up200, half_in };
    check_at("both activations of 200 rows fit exactly", f, base.dead[0].lo, base.dead[0].lo + down200 + 4096);

    // The kept spans take the room: half the first buffer and all the second.
    f         = base;
    f.keep[0] = base.dead[1];
    f.keep[1] = { base.dead[0].lo, dead_bytes - 4096 };
    check_reason("no piece holds the down activation", f, GGML_SYCL_Q4_INT8_NO_ROOM);

    // Room for the down activation only: the gate and up activation is the one refused, and nothing is handed out.
    f         = base;
    f.keep[0] = base.dead[1];
    f.keep[1] = { base.dead[0].lo + down_bytes + 64, dead_bytes - down_bytes - 64 };
    check_reason("no piece holds the gate and up activation", f, GGML_SYCL_Q4_INT8_NO_ROOM);

    // Room is counted in contiguous pieces, not bytes: a kept span in the middle of each buffer leaves 20 MiB halves.
    f         = base;
    f.keep[0] = { base.dead[0].lo + dead_bytes / 2 - 1024 * 1024, 2 * 1024 * 1024 };
    f.keep[1] = { base.dead[1].lo + dead_bytes / 2 - 1024 * 1024, 2 * 1024 * 1024 };
    check_reason("two buffers cut in the middle", f, GGML_SYCL_Q4_INT8_OK);
    // Free bytes are not room: four pieces of 5 MB hold 20 MB and no 10 MB activation.
    const uint64_t five = 5 * 1000 * 1000;
    f                   = base;
    f.keep[0]           = { base.dead[0].lo + five, dead_bytes - 2 * five };
    f.keep[1]           = { base.dead[1].lo + five, dead_bytes - 2 * five };
    check_reason("four pieces under the down size", f, GGML_SYCL_Q4_INT8_NO_ROOM);

    // A dead buffer one byte under the size is refused; the size itself is the valid case above.
    f               = base;
    f.dead[0].bytes = dead_bytes - 1;
    check_reason("first dead buffer one byte short", f, GGML_SYCL_Q4_INT8_DEAD_SHORT);
    f               = base;
    f.dead[1].bytes = dead_bytes - 1;
    check_reason("second dead buffer one byte short", f, GGML_SYCL_Q4_INT8_DEAD_SHORT);

    const uint64_t d0 = base.dead[0].lo;

    // Both activations fit their pieces exactly: the piece is the activation, no byte over.
    f         = base;
    f.keep[0] = { d0 + down_bytes, 4096 };
    f.keep[1] = { d0 + down_bytes + 4096 + up_bytes, half_in };
    check_at("both activations fit exactly", f, d0, d0 + down_bytes + 4096);

    // The kept span starts one byte inside the room the down activation would take: that piece is a byte short for
    // it, so it goes behind the span (at the next line) and the shorter gate and up activation takes the piece.
    f         = base;
    f.keep[0] = { d0 + down_bytes - 1, 4096 };
    check_at("kept span overlaps the piece by 1 byte", f, d0 + down_bytes + 4096, d0);

    // A piece that starts off a 64-byte line is entered at the next line, never the previous one.
    f         = base;
    f.keep[0] = { d0 + down_bytes, 4096 + 1 };
    check_at("piece start 1 past a line", f, d0, d0 + down_bytes + 4096 + 64);
    f         = base;
    f.keep[0] = { d0 + down_bytes, 4096 + 63 };
    check_at("piece start 63 past a line", f, d0, d0 + down_bytes + 4096 + 64);

    // Each kept span is carved out: placed at the start of the first buffer, the plan starts behind it.
    const uint64_t keep_bytes[3] = { down_out, half_in, side };
    for (int k = 0; k < 3; ++k) {
        f         = base;
        f.keep[k] = { d0, keep_bytes[k] };
        check_at(k == 0 ? "down output kept at the start" :
                 k == 1 ? "half activation kept at the start" :
                          "side buffer kept at the start",
                 f, d0 + keep_bytes[k], d0 + keep_bytes[k] + down_bytes);
    }
}

// The down output of the allocator may sit anywhere in either dead buffer, or across their seam.
static void check_sweep() {
    const ggml_sycl_q4_int8_facts base      = valid_facts();
    const int                     rows_of[] = { 64, 65, 128, 257, 448, 511, 512 };
    int                           ok = 0, refused = 0;
    uint64_t                      seed = 1;
    for (int i = 0; i < 4000; ++i) {
        seed                           = seed * 6364136223846793005ull + 1442695040888963407ull;
        ggml_sycl_q4_int8_facts f      = base;
        f.rows                         = rows_of[i % 7];
        const uint64_t dead            = ggml_sycl_q4_int8_dead_bytes(f.rows);
        const uint64_t kept            = uint64_t(f.rows) * 6656 * 4;  // the down output of these rows
        f.dead[0]                      = { base.dead[0].lo, dead };
        f.dead[1]                      = { base.dead[0].lo + dead, dead };
        const uint64_t off             = ((seed >> 20) % (2 * dead - kept)) & ~uint64_t(63);
        f.keep[0]                      = { base.dead[0].lo + off, kept };
        const ggml_sycl_q4_int8_plan p = ggml_sycl_q4_int8_decide(f);
        if (p.reason == GGML_SYCL_Q4_INT8_OK) {
            check_placement(f, p);
            ++ok;
        } else {
            check_condition(p.reason == GGML_SYCL_Q4_INT8_NO_ROOM);
            ++refused;
        }
    }
    // The down output is a third of a dead buffer and cannot split both: one of them always has a whole piece for
    // the down activation.
    printf("sweep: %d placed, %d refused\n", ok, refused);
    check_condition(ok == 4000 && refused == 0);
}

// GGML_SYCL_PP_FFN_INT8: the path is on by default. Unset, empty and "1" are on and silent; "0" turns it off; every
// other value is off and warned about once. The verdict is of the exact text, so "00", "0 " and "false" are not "0".
static void check_switch() {
    struct row {
        const char *             value;
        ggml_sycl_q4_int8_switch want;
    };

    const row rows[] = {
        { nullptr, GGML_SYCL_Q4_INT8_SWITCH_ON  },
        { "",      GGML_SYCL_Q4_INT8_SWITCH_ON  },
        { "0",     GGML_SYCL_Q4_INT8_SWITCH_OFF },
        { "1",     GGML_SYCL_Q4_INT8_SWITCH_ON  },
        { "2",     GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "yes",   GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "on",    GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "off",   GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "false", GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "true",  GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { " ",     GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "00",    GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "01",    GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "0 ",    GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "1 ",    GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "-1",    GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "11",    GGML_SYCL_Q4_INT8_SWITCH_BAD },
    };
    for (const row & r : rows) {
        const ggml_sycl_q4_int8_switch got = ggml_sycl_q4_int8_parse_switch(r.value);
        printf("switch %-8s -> %d (want %d)\n", r.value ? (r.value[0] ? r.value : "<empty>") : "<unset>", int(got),
               int(r.want));
        check_condition(got == r.want);
    }
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    check_switch();
    check_sizes();
    check_decisions();
    check_sweep();
    printf("test-sycl-q4-int8-plan OK (%d reasons)\n", int(GGML_SYCL_Q4_INT8_COUNT) - 1);
    return 0;
}
