#include "file-mapping-read-pool.hpp"

#include <utility>

// RED: the declarations of this step, with bodies that run nothing; the GREEN commit writes them.

namespace ggml_sycl {

file_mapping_read_pool::~file_mapping_read_pool() {
    stop();
}

void file_mapping_read_pool::start(int n_threads, int spin_us) {
    (void) n_threads;
    (void) spin_us;
}

void file_mapping_read_pool::stop() {}

bool file_mapping_read_pool::submit(job_fn fn, std::shared_future<void> * done) {
    (void) fn;
    (void) done;
    return false;
}

file_mapping_read_pool::stats file_mapping_read_pool::stats_now() const {
    return stats{};
}

void file_mapping_read_pool::worker() {}

}  // namespace ggml_sycl
