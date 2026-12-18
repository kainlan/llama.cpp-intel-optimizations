// Model-free, one-shot Pin mapping and device-task probe. Lead protocol:
// python3 scripts/check-sycl-vtune-smoke.py --help
#include <level_zero/ze_api.h>
#include <sys/mman.h>

#include <cstdio>
#include <exception>
#include <new>
#include <stdexcept>
#include <sycl/sycl.hpp>

class VtuneSmokeIncrement;

static constexpr size_t bytes = 64 * 1024 * 1024;
static constexpr size_t count = bytes / sizeof(unsigned);

static void check(ze_result_t result, const char * operation) {
    if (result != ZE_RESULT_SUCCESS) {
        std::fprintf(stderr, "%s: 0x%x\n", operation, unsigned(result));
        throw std::runtime_error("Level Zero failure");
    }
}

static void smoke() {
    sycl::queue q(
        sycl::gpu_selector_v,
        [](sycl::exception_list errors) {
            for (const auto & error : errors) {
                std::rethrow_exception(error);
            }
        },
        sycl::property::queue::in_order{});
    constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
    if (q.get_backend() != backend) {
        throw std::runtime_error("expected Level Zero");
    }
    auto ctx = sycl::get_native<backend>(q.get_context());
    auto dev = sycl::get_native<backend>(q.get_device());
    auto pci = q.get_device().get_info<sycl::ext::intel::info::device::pci_address>();
    std::fprintf(stderr, "vtune-smoke context pci=%s\n", pci.c_str());

    // Keep all ranges live together. Only submit work against USM, not raw L0 VM.
    // On any failure terminate this isolated process; no fallback or retry.
    unsigned * host = sycl::malloc_host<unsigned>(count, q);
    unsigned * gpu  = sycl::malloc_device<unsigned>(count, q);
    if (!host || !gpu) {
        throw std::bad_alloc();
    }
    size_t page = 0;
    check(zeVirtualMemQueryPageSize(ctx, dev, bytes, &page), "page size");
    if (!page || bytes % page) {
        throw std::runtime_error("incompatible page size");
    }
    void * vm = nullptr;
    check(zeVirtualMemReserve(ctx, nullptr, bytes, &vm), "reserve");
    ze_physical_mem_desc_t desc   = {};
    desc.stype                    = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
    desc.size                     = bytes;
    ze_physical_mem_handle_t phys = nullptr;
    check(zePhysicalMemCreate(ctx, dev, &desc, &phys), "create");
    check(zeVirtualMemMap(ctx, vm, bytes, phys, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE), "map");

    // Exercise a real post-context app mmap without forcing any address.
    void * mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) {
        throw std::runtime_error("mmap failed");
    }
    auto * reference = static_cast<unsigned *>(mapping);
    for (size_t i = 0; i < count; ++i) {
        host[i]      = unsigned(i);
        reference[i] = unsigned(i) + 2;
    }
    std::fprintf(stderr, "vtune-smoke mapped bytes=%zu\n", bytes);
    q.memcpy(gpu, host, bytes);
    for (int i = 0; i < 2; ++i) {
        q.parallel_for<VtuneSmokeIncrement>(sycl::range<1>(count), [=](sycl::id<1> id) { ++gpu[id[0]]; });
    }
    q.memcpy(host, gpu, bytes);
    q.wait_and_throw();
    for (size_t i = 0; i < count; ++i) {
        if (host[i] != reference[i]) {
            throw std::runtime_error("round-trip mismatch");
        }
    }
    if (munmap(mapping, bytes)) {
        throw std::runtime_error("munmap failed");
    }
    check(zeVirtualMemUnmap(ctx, vm, bytes), "unmap");
    check(zePhysicalMemDestroy(ctx, phys), "destroy");
    check(zeVirtualMemFree(ctx, vm, bytes), "free");
    sycl::free(gpu, q);
    sycl::free(host, q);
}

int main() {
    try {
        smoke();
        std::fprintf(stderr, "vtune-smoke verified h2d=1 kernels=2 d2h=1\n");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "vtune-smoke failed: %s\n", error.what());
        return 1;
    }
}
