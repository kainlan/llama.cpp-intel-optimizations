"""Exercise the production zero-alloc check without a SYCL runtime, GPU or model.

Compile just the check and its real phase tracker with a synthetic live registry and
zone counters. Run with `python3 tests/test-sycl-zero-alloc-trace.py`.
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SYCL = Path(__file__).resolve().parents[1] / 'ggml/src/ggml-sycl'


def between(source, start, end):
    begin = source.index(start)
    return source[begin:source.index(end, begin)]


FIXTURE = r'''
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include "host-zone-kinds.hpp"
using namespace ggml_sycl;
#define GGML_LOG_WARN(...) std::printf(__VA_ARGS__)
#define GGML_ASSERT(cond) do { if (!(cond)) std::exit(42); } while (false)
struct alloc_metadata {
    int device;
    uint64_t alloc_id;
    vram_zone_id vram_zone;
    size_t arena_extent;
    alloc_role role = alloc_role::COMPUTE;
    alloc_lifetime lifetime = alloc_lifetime::CONTEXT;
    alloc_owner_ref owner{alloc_owner_kind::BACKEND, 123};
};
enum class runtime_alloc_state { LIVE, RELEASING };
struct runtime_alloc_record {
    alloc_metadata handle;
    std::string cohort_id;
    bool from_arena = true;
    runtime_alloc_state state = runtime_alloc_state::LIVE;
};
std::mutex g_runtime_alloc_mutex;
std::map<int, runtime_alloc_record> g_runtime_alloc_registry;
struct unified_cache {
    size_t bytes[5]{};
    bool arena_active() const { return true; }
    size_t zone_used(vram_zone_id z) const { return bytes[int(z)]; }
} devices[2];
bool unified_cache_mode_is_global() { return std::getenv("SHARED_ARENA") != nullptr; }
unified_cache * get_existing_unified_cache_for_device(int d) {
    std::puts("sample");
    if (std::getenv("FAIL_SAMPLE")) throw std::bad_alloc();
    return &devices[d];
}
size_t unified_cache_get_runtime_bytes(int d) {
    auto & b = devices[d].bytes;
    return b[0] + b[2] + b[3] + b[4];
}
offload_phase phase = offload_phase::PP;
offload_phase offload_stats_current_phase() { return phase; }
'''

DRIVER = r'''
int main() {
    constexpr size_t mib = 1 << 20;
    using Z = vram_zone_id;
    auto check = [](int d) { zero_alloc_check("graph_compute", d); };
    devices[0].bytes[3] = 8*mib;
    g_runtime_alloc_registry[1] = {{0, 1, Z::RUNTIME, 8*mib}, "held"};
    check(0);
    check(1);
    devices[0].bytes[4] = 17;
    check(0); // below warn floor, but fatal in strict mode
    // Reuse one address with a fresh allocation ID. A census of just current
    // rows, or a diff by pointer or cohort instead of ID, loses the return.
    devices[0].bytes[3] = 32*mib;
    devices[0].bytes[4] = 56*mib + 17;
    g_runtime_alloc_registry[1] = {{0, 2, Z::RUNTIME, 32*mib}, "held"};
    g_runtime_alloc_registry[2] = {{0, 3, Z::SCRATCH, 56*mib}, "temp"};
    g_runtime_alloc_registry[3] = {{1, 4, Z::RUNTIME, 100*mib}, "foreign"};
    g_runtime_alloc_registry[4] = {{0, 5, Z::WEIGHT, mib}, "weight"};
    g_runtime_alloc_registry[5] = {{0, 6, Z::RUNTIME, mib}, "raw", false};
    g_runtime_alloc_registry[6] = {{0, 7, Z::SCRATCH, mib}, "releasing", true, runtime_alloc_state::RELEASING};
    check(0);
    // Identical zone totals do not imply identical owners.
    g_runtime_alloc_registry[2].handle.alloc_id = 8;
    for (int i = 1; i < 408; ++i) check(0);
    devices[1].bytes[3] = 100*mib;
    check(1);
    phase = offload_phase::TG;
    check(0);
    devices[0].bytes[0] = mib;
    check(0);
}
'''


class ZeroAllocTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        header = (SYCL / 'unified-cache.hpp').read_text()
        source = (SYCL / 'unified-cache.cpp').read_text()
        program = '\n'.join([
            '#include <cstdint>', '#include <cstddef>',
            between(header, 'enum class vram_zone_id :', '\n};') + '\n};',
            between(header, 'enum class offload_phase :', 'bool                   offload_stats_enabled()'),
            FIXTURE,
            between(source, 'const char * offload_phase_name(offload_phase phase) {', '\n}'), '}',
            between(source, 'static const char * vram_zone_name(vram_zone_id zone) {', '\n}'), '}',
            between(source, '// Standalone zero-alloc check', 'void offload_stats_log_summary('),
            DRIVER,
        ])
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.binary = Path(directory.name) / 'trace'
        subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror=format', '-I', SYCL,
                        '-x', 'c++', '-', '-o', cls.binary], input=program, text=True, check=True)

    def run_check(self, mode='1', trace='1', **extra):
        env = dict(os.environ, GGML_SYCL_ZERO_ALLOC_CHECK=mode, GGML_SYCL_ZERO_ALLOC_TRACE=trace, **extra)
        result = subprocess.run([self.binary], env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 42 if mode == '2' else 0)
        self.assertEqual(result.stdout.count('[SYCL-ZERO-ALLOC-CHECK]'), {'0': 0, '1': 410, '2': 1}[mode])
        return result.stdout

    def test_gates(self):
        self.assertNotIn('sample', self.run_check(trace='0'))
        self.assertEqual('', self.run_check(mode='0'))
        self.assertIn('delta=17', self.run_check(mode='2'))
        self.assertIn('unavailable', self.run_check(mode='2', FAIL_SAMPLE='1'))

    def test_shared_arena(self):
        out = self.run_check(SHARED_ARENA='1')
        self.assertIn('device=0 phase=pp sample=1 zone=RUNTIME added id=4 bytes=104857600 cohort=foreign request_device=1', out)

    def test_live_owners(self):
        out = self.run_check()
        self.assertIn('device=0 phase=pp baseline=8388608', out)
        self.assertIn('device=0 phase=pp sample=1 delta=83886097', out)
        self.assertIn('zone=RUNTIME delta=25165824 registered=25165824 residual=0', out)
        self.assertIn('zone=SCRATCH delta=58720273 registered=58720256 residual=17', out)
        self.assertIn('removed id=1 bytes=8388608 cohort=held', out)
        self.assertIn('added id=2 bytes=33554432 cohort=held', out)
        self.assertIn('sample=1 zone=SCRATCH added id=3 bytes=58720256 cohort=temp', out)
        self.assertIn('sample=2 zone=SCRATCH added id=8 bytes=58720256 cohort=temp', out)
        self.assertIn('owner=2:123', out)
        self.assertEqual(out.count('cohort=foreign'), 1)
        self.assertNotIn('cohort=weight', out)
        self.assertNotIn('cohort=raw', out)
        self.assertNotIn('cohort=releasing', out)
        self.assertIn('device=1 phase=pp sample=1 delta=104857600', out)
        self.assertIn('device=0 phase=tg sample=1 delta=1048576', out)
        self.assertIn('zone=KV delta=1048576 registered=0 residual=1048576', out)
        self.assertEqual(out.count('sample\n'), 7)  # three baselines, four comparisons


if __name__ == '__main__':
    unittest.main()
