// Raw USM that goes back to the driver leaves the allocation registry with it (llama.cpp-otcb).
//
// alloc_registry::lookup reads only the closest base at or below an address. An entry that outlives its memory, lying
// inside a later and larger allocation, therefore hides that allocation from every address past the entry's end, and
// the backend refuses a live device pointer.
//
// The first arms drive the registry alone. The others free real USM through unified_free_record and
// unified_cache_raw_free_device on the opencl:cpu device, so no GPU, model or unified cache is touched. It reports a
// skip when there is no opencl:cpu device.

#include "../../../../tests/test-skip.h"  // LLAMA_TEST_EXIT_SKIP: the one definition of "77 means skip"
#include "../alloc-registry.hpp"
#include "../unified-cache.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <vector>

using ggml_sycl::alloc_registry;
using ggml_sycl::alloc_type;

namespace {

int failures = 0;

void check(bool ok, const char * arm, const char * what) {
    if (!ok) {
        std::printf("FAIL %s: %s\n", arm, what);
        failures++;
    }
}

constexpr size_t kBytes  = 4096;
constexpr int    kDevice = 0;

// The entry is gone while the release runs, so a registration of the same address made during it (the driver handing
// the address to another thread) stays.
void removed_before_the_release() {
    const char * const arm    = "removed-before-release";
    auto &             reg    = alloc_registry::instance();
    auto               mem    = std::make_unique<char[]>(kBytes);
    const size_t       before = reg.total_device_bytes(kDevice);

    reg.register_alloc(mem.get(), kBytes, kDevice, alloc_type::DEVICE);
    reg.release_registered(mem.get(), [&] {
        check(!reg.lookup_copy(mem.get()), arm, "the entry is still there while the memory is released");
        reg.register_alloc(mem.get(), 2 * kBytes, kDevice, alloc_type::DEVICE);
    });
    const auto info = reg.lookup_copy(mem.get());
    check(info && info->size == 2 * kBytes, arm, "the release removed the entry registered during it");
    reg.unregister_alloc(mem.get());
    check(reg.total_device_bytes(kDevice) == before, arm, "the device byte count did not return");
}

// A release that throws leaves the memory allocated, so its entry comes back.
void restored_when_the_release_throws() {
    const char * const arm    = "restored-on-throw";
    auto &             reg    = alloc_registry::instance();
    auto               mem    = std::make_unique<char[]>(kBytes);
    const size_t       before = reg.total_device_bytes(kDevice);

    reg.register_alloc(mem.get(), kBytes, kDevice, alloc_type::DEVICE);
    bool threw = false;
    try {
        reg.release_registered(mem.get(), [] { throw std::runtime_error("release failed"); });
    } catch (const std::runtime_error &) {
        threw = true;
    }
    check(threw, arm, "the release's exception was swallowed");
    const auto info = reg.lookup_copy(mem.get());
    check(info && info->size == kBytes && info->device_id == kDevice && info->type == alloc_type::DEVICE, arm,
          "the entry did not come back as it was");
    check(reg.total_device_bytes(kDevice) == before + kBytes, arm, "the device byte count lost a live allocation");
    reg.unregister_alloc(mem.get());
}

// After `freed` went back to the driver: no entry names it, and a later allocation that lies around that address
// range resolves past the freed entry's end. The registry never reads the memory, so the later range is only numbers.
void check_gone(const char * arm, const void * freed) {
    auto & reg = alloc_registry::instance();
    check(!reg.lookup_copy(freed), arm, "the freed allocation is still registered");

    const char * const around = static_cast<const char *>(freed) - kBytes;
    reg.register_alloc(around, 4 * kBytes, kDevice, alloc_type::DEVICE);
    const auto info = reg.lookup_copy(around + 3 * kBytes);
    check(info && info->base == reinterpret_cast<uintptr_t>(around), arm,
          "a later allocation around the freed one does not resolve past it");
    reg.unregister_alloc(around);
}

void * registered_device_alloc(sycl::queue & q) {
    void * ptr = sycl::malloc_device(kBytes, q);
    if (ptr == nullptr) {
        std::printf("FAIL setup: malloc_device on opencl:cpu returned nullptr\n");
        std::exit(1);
    }
    alloc_registry::instance().register_alloc(ptr, kBytes, kDevice, alloc_type::DEVICE);
    return ptr;
}

uint64_t sycl_frees() {
    uint64_t count = 0;
    ggml_sycl::unified_cache_test_free_branch_counts(nullptr, &count);
    return count;
}

void free_record_of_one_allocation(sycl::queue & q) {
    const char * const arm    = "free-record";
    const size_t       before = alloc_registry::instance().total_device_bytes(kDevice);
    void * const       ptr    = registered_device_alloc(q);
    const uint64_t     frees  = sycl_frees();

    check(ggml_sycl::unified_cache_test_free_raw_record(ptr, kBytes, q, {}), arm, "the release failed");
    check(sycl_frees() == frees + 1, arm, "the release did not reach the sycl::free branch");
    check_gone(arm, ptr);
    check(alloc_registry::instance().total_device_bytes(kDevice) == before, arm,
          "the device byte count did not return");
}

void free_record_of_segments(sycl::queue & q) {
    const char * const        arm    = "free-record-segments";
    const size_t              before = alloc_registry::instance().total_device_bytes(kDevice);
    const std::vector<void *> segments{ registered_device_alloc(q), registered_device_alloc(q) };

    check(ggml_sycl::unified_cache_test_free_raw_record(segments[0], 2 * kBytes, q, segments), arm,
          "the release failed");
    for (const void * segment : segments) {
        check_gone(arm, segment);
    }
    check(alloc_registry::instance().total_device_bytes(kDevice) == before, arm,
          "the device byte count did not return");
}

void raw_free_device(sycl::queue & q) {
    const char * const arm    = "raw-free-device";
    const size_t       before = alloc_registry::instance().total_device_bytes(kDevice);
    void * const       ptr    = registered_device_alloc(q);

    check(ggml_sycl::unified_cache_raw_free_device(ptr, q), arm, "the release failed");
    check_gone(arm, ptr);
    check(alloc_registry::instance().total_device_bytes(kDevice) == before, arm,
          "the device byte count did not return");
}

}  // namespace

int main() {
    removed_before_the_release();
    restored_when_the_release_throws();

    std::unique_ptr<sycl::queue> q;
    try {
        q = std::make_unique<sycl::queue>(sycl::cpu_selector_v);
    } catch (const sycl::exception & e) {
        std::printf("SKIP: no opencl:cpu device (%s); registry arms: %d failure(s)\n", e.what(), failures);
        return failures == 0 ? LLAMA_TEST_EXIT_SKIP : 1;
    }
    free_record_of_one_allocation(*q);
    free_record_of_segments(*q);
    raw_free_device(*q);

    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
