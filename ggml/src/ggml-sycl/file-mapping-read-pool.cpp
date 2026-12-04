#include "file-mapping-read-pool.hpp"

#include <algorithm>
#include <utility>

namespace ggml_sycl {

namespace {

// Stops a row-worker set when a start() that made it throws before the pool runs. A pool left stopped does not stop its
// row workers before it is destroyed (stop() returns at once), and a later start() keeps them at the size the failed
// start left: a set that could not make one of its workers reads n_threads() 1 while those it made take slots from 1.
// Armed before CpuRowWorkers::start, because that start keeps the workers it made when a later one cannot be made.
struct row_workers_stop_guard {
    CpuRowWorkers & readers;
    bool            armed = true;

    ~row_workers_stop_guard() {
        if (armed) {
            readers.stop();
        }
    }
};

}  // namespace

file_mapping_read_pool::~file_mapping_read_pool() {
    stop();
}

void file_mapping_read_pool::start(int n_threads, int spin_us) {
    std::lock_guard<std::mutex> stop_lock(stop_mutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (running_) {
            return;
        }
    }
    // The threads before the flag. A thread that cannot be made throws out of here with the pool still stopped, so
    // submit() refuses the jobs no thread would run and stop() finds no thread to join. Until the flag is set the new
    // thread waits on a queue submit() keeps empty.
    const int              n_readers = std::max(n_threads, 1);
    row_workers_stop_guard stop_readers{ readers_ };
    readers_.start(n_readers, spin_us);
    thread_ = std::thread(&file_mapping_read_pool::worker, this);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        running_  = true;
        stopping_ = false;
    }
    stop_readers.armed = false;
    n_threads_.store(readers_.n_threads(), std::memory_order_release);
    active_.store(true, std::memory_order_release);
}

void file_mapping_read_pool::stop() {
    std::lock_guard<std::mutex> stop_lock(stop_mutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_) {
            return;
        }
        stopping_ = true;
        active_.store(false, std::memory_order_release);
    }
    cv_.notify_all();
    // No timeout: a job is one window's reads, bounded by its bytes, and the copies queued behind its device event
    // wait for it whether this thread waits or not. A thread left running would read the pool after it is gone.
    thread_.join();
    readers_.stop();
    n_threads_.store(0, std::memory_order_release);
    std::lock_guard<std::mutex> lock(mutex_);
    running_  = false;
    stopping_ = false;
}

bool file_mapping_read_pool::submit(job_fn fn, std::shared_future<void> * done) {
    queued_job job;
    job.fn                          = std::move(fn);
    job.submitted                   = clock::now();
    std::shared_future<void> future = job.promise.get_future().share();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_ || stopping_) {
            return false;
        }
        queue_.push_back(std::move(job));
    }
    cv_.notify_one();
    *done = std::move(future);
    return true;
}

file_mapping_read_pool::stats file_mapping_read_pool::stats_now() const {
    stats s;
    s.jobs         = jobs_.load(std::memory_order_acquire);
    s.start_lag_ns = start_lag_ns_.load(std::memory_order_acquire);
    s.run_ns       = run_ns_.load(std::memory_order_acquire);
    return s;
}

void file_mapping_read_pool::worker() {
    while (true) {
        queued_job job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
            if (queue_.empty()) {
                return;
            }
            job = std::move(queue_.front());
            queue_.pop_front();
        }
        const clock::time_point start = clock::now();
        job.fn(readers_);
        const clock::time_point end = clock::now();
        const auto              ns  = [](clock::duration d) {
            return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
        };
        start_lag_ns_.fetch_add(ns(start - job.submitted), std::memory_order_relaxed);
        run_ns_.fetch_add(ns(end - start), std::memory_order_relaxed);
        jobs_.fetch_add(1, std::memory_order_acq_rel);
        job.promise.set_value();
    }
}

}  // namespace ggml_sycl
