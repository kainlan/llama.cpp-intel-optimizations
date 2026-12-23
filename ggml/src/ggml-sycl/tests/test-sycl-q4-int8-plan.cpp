// Host-only check of the 8-bit FFN activation placement (q4-int8-plan.hpp). Every refusal reason is exercised with
// one mutation of a valid case, each refusal must say which condition failed, and a sweep of the down output over
// both dead buffers checks the property the placement exists for: an accepted plan never touches a kept span, stays
// inside the dead buffers, is 64-byte aligned and keeps the two activations apart.
#include "q4-int8-plan.hpp"

#include <cstdio>
#include <cstdlib>

static void check_condition(bool ok) {
    if (!ok) {
        std::abort();
    }
}

static constexpr uint64_t dead_bytes = ggml_sycl_q4_int8_dead_bytes;
static constexpr uint64_t down_out   = uint64_t(512) * 6656 * 4;
static constexpr uint64_t half_in    = uint64_t(512) * 6656 * 2;
static constexpr uint64_t side       = uint64_t(512) * 19968 * 2;

// The valid case: two adjacent dead buffers, the down output apart, the half activation and side buffer apart.
static ggml_sycl_q4_int8_facts valid_facts() {
    ggml_sycl_q4_int8_facts f;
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
    const uint64_t up_bytes   = ggml_sycl_q4_int8_act_bytes(ggml_sycl_q4_int8_k_up);
    const uint64_t down_bytes = ggml_sycl_q4_int8_act_bytes(ggml_sycl_q4_int8_k_down);
    check_condition(p.up_act && p.down_act);
    check_condition(!(p.up_act & 63) && !(p.down_act & 63));
    check_condition(!((p.up_act + ggml_sycl_q4_int8_act_q_bytes(ggml_sycl_q4_int8_k_up)) & 63));
    check_condition(!((p.down_act + ggml_sycl_q4_int8_act_q_bytes(ggml_sycl_q4_int8_k_down)) & 63));
    check_condition(inside_dead(f, p.up_act, up_bytes) && inside_dead(f, p.down_act, down_bytes));
    check_condition(disjoint(p.up_act, up_bytes, p.down_act, down_bytes));
    for (const auto & k : f.keep) {
        check_condition(disjoint(p.up_act, up_bytes, k.lo, k.bytes));
        check_condition(disjoint(p.down_act, down_bytes, k.lo, k.bytes));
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

    // The kept spans take the room: half the first buffer and all the second.
    f         = base;
    f.keep[0] = base.dead[1];
    f.keep[1] = { base.dead[0].lo, dead_bytes - 4096 };
    check_reason("no piece holds the down activation", f, GGML_SYCL_Q4_INT8_NO_ROOM);

    // Room for the down activation only: the gate and up activation is the one refused, and nothing is handed out.
    f         = base;
    f.keep[0] = base.dead[1];
    f.keep[1] = { base.dead[0].lo + ggml_sycl_q4_int8_act_bytes(ggml_sycl_q4_int8_k_down) + 64,
                  dead_bytes - ggml_sycl_q4_int8_act_bytes(ggml_sycl_q4_int8_k_down) - 64 };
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
}

// The down output of the allocator may sit anywhere in either dead buffer, or across their seam.
static void check_sweep() {
    const ggml_sycl_q4_int8_facts base = valid_facts();
    const uint64_t                span = 2 * dead_bytes;
    int                           ok = 0, refused = 0;
    uint64_t                      seed = 1;
    for (int i = 0; i < 4000; ++i) {
        seed                           = seed * 6364136223846793005ull + 1442695040888963407ull;
        ggml_sycl_q4_int8_facts f      = base;
        const uint64_t          off    = ((seed >> 20) % (span - down_out)) & ~uint64_t(63);
        f.keep[0]                      = { base.dead[0].lo + off, down_out };
        const ggml_sycl_q4_int8_plan p = ggml_sycl_q4_int8_decide(f);
        if (p.reason == GGML_SYCL_Q4_INT8_OK) {
            check_placement(f, p);
            ++ok;
        } else {
            check_condition(p.reason == GGML_SYCL_Q4_INT8_NO_ROOM);
            ++refused;
        }
    }
    // The down output cannot split both buffers: there is always a whole one-piece room of 27 MB or more.
    printf("sweep: %d placed, %d refused\n", ok, refused);
    check_condition(ok == 4000 && refused == 0);
}

// GGML_SYCL_PP_FFN_INT8: only "1" turns the path on; unset, empty and "0" are off and silent; every other value is
// off and warned about. The verdict is of the exact text, so "01", "1 " and "true" are not "1".
static void check_switch() {
    struct row {
        const char *              value;
        ggml_sycl_q4_int8_switch  want;
    };
    const row rows[] = {
        { nullptr, GGML_SYCL_Q4_INT8_SWITCH_OFF }, { "", GGML_SYCL_Q4_INT8_SWITCH_OFF },
        { "0", GGML_SYCL_Q4_INT8_SWITCH_OFF },     { "1", GGML_SYCL_Q4_INT8_SWITCH_ON },
        { "2", GGML_SYCL_Q4_INT8_SWITCH_BAD },     { "yes", GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "on", GGML_SYCL_Q4_INT8_SWITCH_BAD },    { "off", GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "false", GGML_SYCL_Q4_INT8_SWITCH_BAD }, { "true", GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { " ", GGML_SYCL_Q4_INT8_SWITCH_BAD },     { "00", GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "01", GGML_SYCL_Q4_INT8_SWITCH_BAD },    { "0 ", GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "1 ", GGML_SYCL_Q4_INT8_SWITCH_BAD },    { "-1", GGML_SYCL_Q4_INT8_SWITCH_BAD },
        { "11", GGML_SYCL_Q4_INT8_SWITCH_BAD },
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
    check_decisions();
    check_sweep();
    printf("test-sycl-q4-int8-plan OK (%d reasons)\n", int(GGML_SYCL_Q4_INT8_COUNT) - 1);
    return 0;
}
