#!/usr/bin/env python3
"""The two in-flight-kernel lease cases of test-mem-handle-eviction must run their logic on the cards they are
registered on, or fail. They once gated on a system-scope atomic over host USM, which the Battlemage cards do not
advertise, and skipped on every run while the binary reported green. Text-only: reads the test source and its
registration, touches no device.
"""
from pathlib import Path
from sycl_gate import finish, gate

ROOT = Path(__file__).resolve().parents[1]
EVICT = (ROOT / "ggml/src/ggml-sycl/tests/test-mem-handle-eviction.cpp").read_text(encoding="utf-8")
SCM = (ROOT / "ggml/src/ggml-sycl/CMakeLists.txt").read_text(encoding="utf-8")


def section(source: str, begin: str, end: str) -> str:
    start = source.index(begin)
    return source[start:source.index(end, start)]


CASES = (
    ("static bool test_in_flight_kernel_lease_blocks_eviction(sycl::queue & q)",
     "static bool test_in_flight_kernel_arena_chunk_lease_blocks_replan"),
    ("static bool test_in_flight_kernel_arena_chunk_lease_blocks_replan(sycl::queue & q)", "int main(int argc"),
)
for begin, end in CASES:
    body = section(EVICT, begin, end)
    with gate("no skip path in %s" % begin):
        assert "TEST_SKIP(" not in body
    with gate("no system-scope atomic in %s" % begin):
        assert "memory_scope::system" not in body
    with gate("no host-USM gate in %s" % begin):
        assert "malloc_host<int>" not in body
    with gate("device-USM gate opened from a second queue in %s" % begin):
        assert "device_usm_gate gate(q);" in body and "gate.open();" in body
    with gate("device-scope load in %s" % begin):
        assert "sycl::memory_scope::device" in body

with gate("the system-scope capability helper is gone"):
    assert "device_supports_system_scope_atomics" not in EVICT
    assert "usm_atomic_host_allocations" not in EVICT

props = section(SCM, "set_tests_properties(mem-handle-eviction PROPERTIES", "\n)\n")
with gate("a run with any skipped case fails the ctest"):
    assert 'FAIL_REGULAR_EXPRESSION "PASSED WITH SKIPS"' in props

finish("mem-handle-eviction gate source contract: PASS", min_checks=12)
