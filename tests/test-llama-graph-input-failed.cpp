// A graph input that cannot produce its data reports it, and the result says so.
#include "llama-graph.h"

#include <atomic>
#include <cstdio>
#include <memory>
#include <thread>

struct reporting_input : llm_graph_input_i {
    bool fail;
    explicit reporting_input(bool f) : fail(f) {}
    void set_input(const llama_ubatch *) override {}
    bool set_input_failed() const override { return fail; }
};

int main() {
    llm_graph_result res(64);
    llama_ubatch     ubatch{};
    ubatch.n_tokens = 512;
    std::atomic<int> prepared{ 0 };
    const auto caller = std::this_thread::get_id();
    res.prepare_host_input = [&](const llama_ubatch * batch) {
        if (batch == &ubatch && std::this_thread::get_id() != caller) {
            ++prepared;
        }
    };
    // Allocation failure returns without set_inputs. Its preparation must still be joined.
    if (res.allocate_with_inputs(&ubatch, [] { return false; }) || prepared != 1) {
        std::printf("FAIL: preparation outlived failed allocation\n");
        return 1;
    }
    if (!res.allocate_with_inputs(&ubatch, [] { return true; }) || prepared != 2) {
        std::printf("FAIL: preparation not finished on success\n");
        return 1;
    }
    res.reset();
    if (res.prepare_host_input || !res.allocate_with_inputs(&ubatch, [] { return true; }) || prepared != 2) {
        std::printf("FAIL: preparation survived graph reset\n");
        return 1;
    }
    res.add_input(std::make_unique<reporting_input>(false));
    if (res.inputs_failed()) {
        std::printf("FAIL: a clean input reported a failure\n");
        return 1;
    }
    res.add_input(std::make_unique<reporting_input>(true));
    if (!res.inputs_failed()) {
        std::printf("FAIL: a failed input was not reported\n");
        return 1;
    }
    return 0;
}
