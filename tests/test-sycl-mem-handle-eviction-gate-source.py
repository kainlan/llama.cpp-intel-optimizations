#!/usr/bin/env python3
"""The two in-flight-kernel lease cases of test-mem-handle-eviction must run their logic on the cards they are
registered on, or fail.

They once gated their resident kernel on a system-scope atomic over host USM, which the Battlemage cards do not
advertise, and skipped on every run while the binary reported green. Now the gate is an int in device USM
(device_usm_gate) that the kernel polls with a device-scope acquire load, and a memset on a second queue opens it.

WHAT IT CHECKS (comments stripped from every C++ and CMake region it reads):
  * device_usm_gate: the open queue is its own queue on the kernel queue's context and device; the open is a memset
    on that queue, never on the kernel queue; the flag is device USM, never host USM; the constructor's zeroing memset
    is waited; the destructor waits for the open before it frees the flag.
  * each case: no skip path (no TEST_SKIP, no hand-rolled g_tests_skipped); the capability check is a TEST_ASSERT;
    a device-scope acquire load, no system scope; no host-USM gate; the gate opens after the kernel submit and before
    the kernel wait, and its memset is waited; `out` starts all-ones, so a slot the kernel never wrote fails; the
    spin-bound assertion and the [GATE] line are present, the [GATE] line printed before that assertion so a failing
    run still shows its spins.
  * the spin bound is exactly 16,000,000 (see SPIN_BOUND below), the system-scope helper is gone, main prints
    "PASSED WITH SKIPS" on a skip, and the mem-handle-eviction registration fails a run that prints it.

WHAT A TEXT CONTRACT CANNOT SEE: whether the second queue's memset really executes while the first queue's kernel
holds the engine, how long one spin iteration takes, and whether the kernel observes the store. Only the device run
shows those: each case's [GATE] line (spins used, submit-to-kernel-done time) and its PASSED line.

NOT PINNED (hostile spellings the pins deliberately do not chase): a gate allocated as `sycl::malloc_shared` or as
`sycl::malloc(n, q, sycl::usm::alloc::host)`; a host gate allocated in a helper outside the struct and the two case
regions; an open done from a host_task (or any other host-side store) instead of the second queue's memset. A
reviewer reads for those; the contract catches the honest regressions, not an adversary.

NOT VACUOUS: `--self-test` builds mutants in memory from the real sources, requires each to fail at its named check
and the unmutated sources to pass. A mutant whose anchor no longer matches is reported stale by name, and the rest
still run.
"""
import re
import sys

from sycl_gate import ROOT, body, cmake_strip, finish, gate, norm

EVICT_REL = "ggml/src/ggml-sycl/tests/test-mem-handle-eviction.cpp"
SCM_REL = "ggml/src/ggml-sycl/CMakeLists.txt"

CASE1 = "static bool test_in_flight_kernel_lease_blocks_eviction(sycl::queue & q)"
CASE2 = "static bool test_in_flight_kernel_arena_chunk_lease_blocks_replan(sycl::queue & q)"
CASES = (("case1", CASE1, "static bool test_in_flight_kernel_arena_chunk_lease_blocks_replan"),
         ("case2", CASE2, "int main(int argc"))

# 5 struct checks, 13 per case, 4 file-wide checks.
EXPECTED_CHECKS = 5 + 2 * 13 + 4

# The spin bound is pinned exactly. A larger bound is unsafe: both cards' compute engines run with a 10 s preempt
# timeout and a 10 s job timeout, so a kernel that spins out a stuck gate for longer than that is reset by the driver
# (a GT reset) instead of ending cleanly and failing its assertion (both read from the cards' xe sysfs). At an assumed
# 50-125 ns per device-scope load 16,000,000 spins last ~0.8-2 s; the device run's [GATE] line bounds the real cost
# when its spins figure is above 0.
SPIN_BOUND = "static constexpr uint32_t kInFlightKernelSpinBound = 16000000u;"

# The one host-USM allocation case 1 owns legitimately: the bytes it caches as entry A (matched by its size argument, so
# a renamed local does not break it). Any other host-USM allocation in a case body is a host gate coming back.
CASE1_SOURCE_BYTES = re.compile(r"malloc_host\(entry_bytes")


def section(source: str, begin: str, end: str) -> str:
    start = source.index(begin)
    return source[start:source.index(end, start)]


def first(text: str, needle: str) -> int:
    at = text.find(needle)
    assert at >= 0, needle
    return at


def checks(evict: str, scm: str) -> list:
    """(name, callable) pairs; a callable raises when its check fails."""
    out = []

    def struct_text() -> str:
        text = body(norm(evict), "struct device_usm_gate {")
        assert text, "no device_usm_gate"
        return text

    def c_open_queue():
        assert "open_q(q.get_context(), q.get_device()" in struct_text()

    def c_open_memset():
        s = struct_text()
        assert "open_q.memset(flag, 1" in s
        assert "kernel_q.memset" not in s

    def c_device_usm():
        s = struct_text()
        assert "malloc_device<int>" in s
        assert "malloc_host" not in s

    def c_ctor_zero():
        assert "open_q.memset(flag, 0, sizeof(int)).wait_and_throw();" in struct_text()

    def c_dtor_wait():
        dtor = body(struct_text(), "~device_usm_gate()")
        assert dtor, "no destructor"
        assert first(dtor, "opened.wait();") < first(dtor, "sycl::free(flag")

    out += [
        ("struct: the open queue is a second queue on the kernel queue's context and device", c_open_queue),
        ("struct: the open is a memset on the open queue, not the kernel queue", c_open_memset),
        ("struct: the flag is device USM, not host USM", c_device_usm),
        ("struct: the constructor's zeroing memset is waited", c_ctor_zero),
        ("struct: the destructor waits for the open before the free", c_dtor_wait),
    ]

    for tag, begin, end in CASES:
        def case_text(begin=begin, end=end) -> str:
            return norm(section(evict, begin, end))

        def c_no_skip(case_text=case_text):
            t = case_text()
            assert "TEST_SKIP(" not in t
            assert "g_tests_skipped" not in t

        def c_capability(case_text=case_text):
            assert "TEST_ASSERT(device_supports_device_scope_atomics(q.get_device())" in case_text()

        def c_no_system(case_text=case_text):
            assert "memory_scope::system" not in case_text()

        def c_device_scope(case_text=case_text):
            assert "sycl::memory_scope::device" in case_text()

        def c_acquire(case_text=case_text):
            assert "g.load(sycl::memory_order::acquire)" in case_text()

        def c_no_host_gate(case_text=case_text, tag=tag):
            t = case_text()
            if tag == "case1":
                t, n = CASE1_SOURCE_BYTES.subn("", t)
                assert n == 1, "the source-bytes allocation moved"
            # A call, templated or not; an assertion message may still name malloc_host in prose.
            assert "malloc_host(" not in t
            assert "malloc_host<" not in t

        def c_gate_object(case_text=case_text):
            assert "device_usm_gate gate(q);" in case_text()

        def c_open_order(case_text=case_text):
            t = case_text()
            open_at = first(t, "gate.open();")
            assert first(t, "q.submit(") < open_at < first(t, "ev.wait_and_throw();")

        def c_open_waited(case_text=case_text):
            t = case_text()
            assert first(t, "ev.wait_and_throw();") < first(t, "gate.opened.wait_and_throw();")

        def c_out_all_ones(case_text=case_text):
            assert re.search(r"memset\(\w+, 0xFF", case_text())

        def c_spin_assert(case_text=case_text):
            assert "TEST_ASSERT(out_host[1] < spin_bound" in case_text()

        def c_gate_line(case_text=case_text):
            assert "[GATE] in_flight_kernel_" in case_text()

        def c_gate_line_first(case_text=case_text):
            t = case_text()
            assert first(t, "[GATE] in_flight_kernel_") < first(t, "TEST_ASSERT(out_host[1] < spin_bound")

        out += [
            (tag + ": no skip path", c_no_skip),
            (tag + ": the capability check is a TEST_ASSERT failure", c_capability),
            (tag + ": no system-scope atomic", c_no_system),
            (tag + ": the gate is read at device scope", c_device_scope),
            (tag + ": the gate is read with an acquire load", c_acquire),
            (tag + ": no host-USM gate", c_no_host_gate),
            (tag + ": the gate is a device_usm_gate", c_gate_object),
            (tag + ": the gate opens after the kernel submit and before the kernel wait", c_open_order),
            (tag + ": the open's memset is waited after the kernel", c_open_waited),
            (tag + ": out starts all-ones so an unwritten slot fails", c_out_all_ones),
            (tag + ": the spin-bound assertion is present", c_spin_assert),
            (tag + ": the [GATE] evidence line is printed", c_gate_line),
            (tag + ": the [GATE] line is printed before the spin-bound assertion", c_gate_line_first),
        ]

    def c_helper_gone():
        code = norm(evict)
        assert "device_supports_system_scope_atomics" not in code
        assert "usm_atomic_host_allocations" not in code

    def c_spin_bound():
        assert SPIN_BOUND in norm(evict)

    def c_main_skip_text():
        main = norm(evict[first(evict, "int main(int argc"):])
        branch = body(main, "if (g_tests_skipped > 0)")
        assert branch, "no skip branch in main"
        assert 'fprintf(stderr, "PASSED WITH SKIPS\\n");' in branch

    def c_registration():
        props = section(cmake_strip(scm), "set_tests_properties(mem-handle-eviction PROPERTIES", "\n)\n")
        assert 'FAIL_REGULAR_EXPRESSION "PASSED WITH SKIPS"' in props

    out += [
        ("the system-scope capability helper is gone", c_helper_gone),
        ("the spin bound is exactly 16,000,000", c_spin_bound),
        ("main prints PASSED WITH SKIPS on a skip", c_main_skip_text),
        ("the mem-handle-eviction registration fails a run with a skipped case", c_registration),
    ]
    return out


def failed_checks(evict: str, scm: str) -> list:
    failed = []
    for name, check in checks(evict, scm):
        try:
            check()
        except Exception:  # noqa: BLE001 -- any failure, including a missing anchor, fails this check
            failed.append(name)
    return failed


C1_HEAD = CASE1 + " {\n    TEST_BEGIN(\"in_flight_kernel_lease_blocks_eviction\");\n"
C2_HEAD = CASE2 + " {\n    TEST_BEGIN(\"in_flight_kernel_arena_chunk_lease_blocks_replan\");\n"
CAPABILITY = ("    TEST_ASSERT(device_supports_device_scope_atomics(q.get_device()),\n"
              "                \"device lacks memory_scope::device atomics; the gate cannot run "
              "(a failure, not a skip)\");\n")
SPIN_ASSERT = ("    TEST_ASSERT(out_host[1] < spin_bound,\n"
               "                \"kernel must have observed the gate open: spins == bound means the second "
               "queue's memset of the \"\n"
               "                \"device-USM gate never reached the kernel; 4294967295 means the kernel never "
               "wrote out[1]\");\n")
DEVICE_SCOPE = "sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device,"
OPEN_MEMSET = "opened         = open_q.memset(flag, 1, sizeof(int));"
OUT_INIT = "    q.memset(out, 0xFF, 2 * sizeof(uint32_t)).wait();\n"
REG = '    FAIL_REGULAR_EXPRESSION "PASSED WITH SKIPS"\n'
CASE1_OPEN = ("    gate.open();\n    const auto gate_open_time    = std::chrono::steady_clock::now();\n"
              "    const auto host_side_latency = "
              "std::chrono::duration_cast<std::chrono::milliseconds>(gate_open_time - submit_time);\n\n"
              "    // Step 5")
# Only case 2 reads `read_bytes` right after the gate's flag alias.
CASE2_AFTER_OUT = "    int * const flag = gate.flag;\n\n    constexpr size_t      read_bytes"
CASE1_GATE_PRINT = ("    fprintf(stderr,\n"
                    "            \"  [GATE] in_flight_kernel_lease_blocks_eviction: spins=%u of bound %u, "
                    "submit->kernel-done %lld us\\n\",\n"
                    "            out_host[1], spin_bound,\n"
                    "            (long long) std::chrono::duration_cast<std::chrono::microseconds>(kernel_done_time - "
                    "submit_time).count());\n")
CASE1_LAST_ASSERT = "    TEST_ASSERT(leases_after_drain == 0, \"drain must have released the retained lease\");\n"
CASE1_WAIT = "    ev.wait_and_throw();\n    gate.opened.wait_and_throw();\n    const auto kernel_done_time"

# (label, expected failing check, file, [(old, new, how)]); how = 1 replaces the first occurrence, "all" replaces every
# occurrence and needs at least two.
MUTANTS = (
    ("TEST_SKIP back in case 1", "case1: no skip path", "ev",
     [(C1_HEAD + CAPABILITY,
       C1_HEAD + "    if (!device_supports_device_scope_atomics(q.get_device())) {\n"
       "        TEST_SKIP(\"x\");\n    }\n", 1)]),
    ("hand-rolled skip in case 2", "case2: no skip path", "ev",
     [(C2_HEAD + CAPABILITY,
       C2_HEAD + "    if (!device_supports_device_scope_atomics(q.get_device())) {\n        g_tests_skipped++;\n"
       "        return true;\n    }\n", 1)]),
    ("capability TEST_ASSERT deleted in case 1", "case1: the capability check is a TEST_ASSERT failure", "ev",
     [(C1_HEAD + CAPABILITY, C1_HEAD, 1)]),
    ("system scope back in case 1", "case1: no system-scope atomic", "ev",
     [(DEVICE_SCOPE, DEVICE_SCOPE.replace("device,", "system,"), 1)]),
    ("work_group scope with a comment naming sycl::memory_scope::device", "case1: the gate is read at device scope",
     "ev", [(DEVICE_SCOPE, "// sycl::memory_scope::device was here\n            "
             + DEVICE_SCOPE.replace("device,", "work_group,"), 1)]),
    ("relaxed load", "case1: the gate is read with an acquire load", "ev",
     [("g.load(sycl::memory_order::acquire)", "g.load(sycl::memory_order::relaxed)", "all")]),
    ("gate opened on the kernel's own queue", "struct: the open is a memset on the open queue, not the kernel queue",
     "ev", [(OPEN_MEMSET, OPEN_MEMSET.replace("open_q.", "kernel_q."), 1)]),
    ("open_q aliases the kernel queue",
     "struct: the open queue is a second queue on the kernel queue's context and device", "ev",
     [("open_q(q.get_context(), q.get_device(), sycl::property::queue::in_order{})", "open_q(q)", 1)]),
    ("host-USM gate in the struct with a host store", "struct: the flag is device USM, not host USM", "ev",
     [("flag = sycl::malloc_device<int>(1, kernel_q);", "flag = sycl::malloc_host<int>(1, kernel_q);", 1),
      (OPEN_MEMSET, "*flag = 1;", 1)]),
    ("non-template malloc_host gate in case 1", "case1: no host-USM gate", "ev",
     [("    device_usm_gate gate(q);\n",
       "    device_usm_gate gate(q);\n    int * hg = static_cast<int *>(sycl::malloc_host(sizeof(int), q));\n", 1),
      ("    gate.open();\n", "    *hg = 1;\n    gate.open();\n", 1)]),
    ("spin-bound assertion removed from case 1", "case1: the spin-bound assertion is present", "ev",
     [(SPIN_ASSERT, "", 1)]),
    ("spin-bound assertion removed from both cases", "case2: the spin-bound assertion is present", "ev",
     [(SPIN_ASSERT, "", "all")]),
    ("gate.opened.wait_and_throw() removed", "case1: the open's memset is waited after the kernel", "ev",
     [("    gate.opened.wait_and_throw();\n", "", "all")]),
    ("destructor wait removed", "struct: the destructor waits for the open before the free", "ev",
     [("        if (open_submitted) {\n            opened.wait();\n        }\n", "", 1)]),
    ("constructor zeroing not waited", "struct: the constructor's zeroing memset is waited", "ev",
     [("open_q.memset(flag, 0, sizeof(int)).wait_and_throw();", "open_q.memset(flag, 0, sizeof(int));", 1)]),
    ("FAIL_REGULAR_EXPRESSION removed", "the mem-handle-eviction registration fails a run with a skipped case", "scm",
     [(REG, "", 1)]),
    ("FAIL_REGULAR_EXPRESSION commented out", "the mem-handle-eviction registration fails a run with a skipped case",
     "scm", [(REG, "    # " + REG.lstrip(), 1)]),
    ("gate.open() in case 2 moved into a comment",
     "case2: the gate opens after the kernel submit and before the kernel wait", "ev",
     [("    // (device_usm_gate::open()).\n    gate.open();\n",
       "    // (device_usm_gate::open()). gate.open();\n", 1)]),
    ("spin bound raised to 400,000,000", "the spin bound is exactly 16,000,000", "ev",
     [("kInFlightKernelSpinBound = 16000000u;", "kInFlightKernelSpinBound = 400000000u;", 1)]),
    ("open moved after the kernel wait in case 1",
     "case1: the gate opens after the kernel submit and before the kernel wait", "ev",
     [(CASE1_OPEN, CASE1_OPEN.replace("    gate.open();\n", "", 1), 1),
      (CASE1_WAIT, CASE1_WAIT.replace("    gate.opened", "    gate.open();\n    gate.opened", 1), 1)]),
    ("main prints other text on a skip", "main prints PASSED WITH SKIPS on a skip", "ev",
     [('fprintf(stderr, "PASSED WITH SKIPS\\n");', 'fprintf(stderr, "ALL TESTS PASSED (some skipped)\\n");', 1)]),
    ("out zeroed in case 2", "case2: out starts all-ones so an unwritten slot fails", "ev",
     [(OUT_INIT + CASE2_AFTER_OUT, OUT_INIT.replace("0xFF", "0") + CASE2_AFTER_OUT, 1)]),
    ("[GATE] line dropped from case 2", "case2: the [GATE] evidence line is printed", "ev",
     [('"  [GATE] in_flight_kernel_arena_chunk_lease_blocks_replan',
       '"  in_flight_kernel_arena_chunk_lease_blocks_replan', 1)]),
    ("[GATE] line moved below the assertions in case 1",
     "case1: the [GATE] line is printed before the spin-bound assertion", "ev",
     [(CASE1_GATE_PRINT, "", 1), (CASE1_LAST_ASSERT, CASE1_LAST_ASSERT + CASE1_GATE_PRINT, 1)]),
    ("system-scope helper back", "the system-scope capability helper is gone", "ev",
     [("static bool device_supports_device_scope_atomics(",
       "static bool device_supports_system_scope_atomics(const sycl::device &);\n"
       "static bool device_supports_device_scope_atomics(", 1)]),
)


def apply(text: str, edits: list) -> str:
    for old, new, how in edits:
        count = text.count(old)
        if how == "all":
            if count < 2:
                raise LookupError("anchor found %d times, needs at least 2: %r" % (count, old[:60]))
            text = text.replace(old, new)
        else:
            if count < 1:
                raise LookupError("anchor not found: %r" % old[:60])
            text = text.replace(old, new, 1)
    return text


def self_test(evict: str, scm: str) -> int:
    problems = []
    names = {name for name, _ in checks(evict, scm)}
    for label, expected, target, edits in MUTANTS:
        if expected not in names:
            problems.append(label)
            print("  self-test: mutant '%s' names no check: '%s'" % (label, expected))
            continue
        try:
            mut_evict = apply(evict, edits) if target == "ev" else evict
            mut_scm = apply(scm, edits) if target == "scm" else scm
        except LookupError as error:
            problems.append(label)
            print("  self-test: mutant '%s' is STALE: %s" % (label, error))
            continue
        failed = failed_checks(mut_evict, mut_scm)
        if expected in failed:
            print("  self-test: mutant '%s' caught by '%s'" % (label, expected))
        else:
            problems.append(label)
            print("  self-test: mutant '%s' NOT caught by '%s' (failed: %s)" % (label, expected, failed or "none"))
    clean = failed_checks(evict, scm)
    if clean:
        problems.append("unmutated sources")
        print("  self-test: unmutated sources FAIL: %s" % clean)
    else:
        print("  self-test: unmutated sources pass")
    if problems:
        print("SELF-TEST FAIL: %s" % ", ".join(problems))
        return 1
    print("SELF-TEST PASS: %d mutants caught, unmutated sources pass" % len(MUTANTS))
    return 0


def main(argv: list) -> int:
    evict = (ROOT / EVICT_REL).read_text(encoding="utf-8")
    scm = (ROOT / SCM_REL).read_text(encoding="utf-8")
    if "--self-test" in argv:
        return self_test(evict, scm)
    for name, check in checks(evict, scm):
        with gate(name):
            check()
    finish("mem-handle-eviction gate source contract: PASS", min_checks=EXPECTED_CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
