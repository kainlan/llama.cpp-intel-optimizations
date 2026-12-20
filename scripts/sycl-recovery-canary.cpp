// Standalone recovery diagnostic, not a benchmark. Run only via sycl-gpu-recover.py.
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <sycl/sycl.hpp>

int main(int argc, char ** argv) try {
    if (argc != 2) {
        return 1;
    }
    sycl::queue q(
        sycl::gpu_selector_v,
        [](sycl::exception_list errors) {
            for (const auto & error : errors) {
                std::rethrow_exception(error);
            }
        },
        sycl::property::queue::in_order{});
    const auto dev = q.get_device();
    if (q.get_backend() != sycl::backend::ext_oneapi_level_zero ||
        dev.get_info<sycl::ext::intel::info::device::pci_address>() != argv[1] ||
        dev.get_info<sycl::info::device::name>().find("B70") == std::string::npos) {
        std::fprintf(stderr, "Unexpected backend or device\n");
        return 1;
    }

    constexpr size_t            count = 65536;
    std::array<uint32_t, count> input, result;
    for (size_t i = 0; i < count; ++i) {
        input[i]  = 17u * i + 3u;
        result[i] = 0xffffffffu;
    }
    sycl::buffer<uint32_t> data{ sycl::range<1>(count) };
    q.submit([&](sycl::handler & h) { h.copy(input.data(), data.get_access<sycl::access_mode::write>(h)); });
    q.submit([&](sycl::handler & h) {
        auto values = data.get_access<sycl::access_mode::read_write>(h);
        h.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) { values[i] = values[i] * 5u + 7u; });
    });
    q.submit([&](sycl::handler & h) { h.copy(data.get_access<sycl::access_mode::read>(h), result.data()); });
    q.wait_and_throw();
    for (size_t i = 0; i < count; ++i) {
        if (result[i] != (17u * i + 3u) * 5u + 7u) {
            std::fprintf(stderr, "Mismatch at %zu\n", i);
            return 1;
        }
    }
    std::printf("EXACT pci=%s words=%zu\n", argv[1], count);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
