#pragma once

#include "ggml.h"

#include <optional>
#include <sycl/sycl.hpp>

namespace ggml_sycl {

// The converter table has a void ABI. Capture only the actual submission on the calling thread,
// not the queue tail (which can be a retention fence) or a DMA prefetch for a different node.
struct dense_f16_events {
    const sycl::queue *        queue;
    std::optional<sycl::event> activation;
    std::optional<sycl::event> weight;
    const void *               source = nullptr;
    ggml_layout_mode           layout = GGML_LAYOUT_AOS;

    static inline thread_local dense_f16_events * active   = nullptr;
    dense_f16_events *                            previous = active;

    explicit dense_f16_events(const sycl::queue * q) : queue(q) { active = this; }

    ~dense_f16_events() { active = previous; }

    dense_f16_events(const dense_f16_events &)             = delete;
    dense_f16_events & operator=(const dense_f16_events &) = delete;
};

inline void dense_f16_record_conversion(const sycl::queue * queue,
                                        const sycl::event & event,
                                        const void *        source = nullptr,
                                        ggml_layout_mode    layout = GGML_LAYOUT_AOS) {
    auto * sink = dense_f16_events::active;
    if (sink && sink->queue == queue) {
        if (source) {
            sink->weight = event;
            sink->source = source;
            sink->layout = layout;
        } else {
            sink->activation = event;
        }
    }
}

}  // namespace ggml_sycl
