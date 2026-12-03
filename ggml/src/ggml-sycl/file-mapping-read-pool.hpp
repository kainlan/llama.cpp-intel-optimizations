#pragma once

// The threads that read a window's file-mapped items into its stage (mem_copy_from_file_mapping_window_async,
// mem-ops.cpp), so that neither the thread that submits the window's copies nor a SYCL host_task reads the mapping.
//
// One thread takes the jobs in submission order and runs each over a CpuRowWorkers set it belongs to, so a window is
// one job read by n_threads() threads: its signal, its ring entry and its gate are one each, however many threads read.
// The row workers poll for spin_us after a job's last chunk and then block, as the CPU expert pool's do; the pool's
// own thread blocks on its queue.
//
// The pool owns threads and a queue, no memory. A job's stage and mappings are its submitter's, held by the job as
// mem_handle copies until it returns.
//
// A job is queued only while the pool runs. submit() reads the stopping flag under the queue mutex it pushes under,
// and stop() sets that flag under the same mutex, so a job is queued before stop() began or not at all; the thread
// returns only when it is stopping and its queue is empty, so every queued job runs before stop() returns. A job
// destroyed unrun is one whose submit() refused it. A throw that escapes a job ends the process on the pool's thread
// (std::terminate), as one from a CPU expert pool job does; the job's own handlers decide what unwinds first.
//
// This header names only the standard library, so a host test builds the pool without a device.

#include "cpu-row-workers.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <thread>

namespace ggml_sycl {

class file_mapping_read_pool {
  public:
    // A window's read: runs on the pool's thread, which reads through `readers` (CpuRowWorkers::run).
    using job_fn = std::function<void(CpuRowWorkers & readers)>;

    // Totals since construction: jobs run, and the sums of the time from submit() to a job's start (the wake of the
    // pool's thread included) and of a job's run.
    struct stats {
        uint64_t jobs         = 0;
        uint64_t start_lag_ns = 0;
        uint64_t run_ns       = 0;
    };

    file_mapping_read_pool() = default;
    ~file_mapping_read_pool();

    file_mapping_read_pool(const file_mapping_read_pool &)             = delete;
    file_mapping_read_pool & operator=(const file_mapping_read_pool &) = delete;
    file_mapping_read_pool(file_mapping_read_pool &&)                  = delete;
    file_mapping_read_pool & operator=(file_mapping_read_pool &&)      = delete;

    // Starts the pool's thread and n_threads - 1 row workers that poll for spin_us after a job's last chunk (clamped
    // as CpuRowWorkers::start clamps it). Does nothing while the pool runs; a stopped pool starts again. A start that
    // cannot make a thread throws std::system_error and leaves the pool stopped.
    void start(int n_threads, int spin_us);

    // Stops taking jobs, lets the queued ones run, and joins the threads. Calls from several threads run one after
    // another. Touches nothing outside the pool, so it is safe during static destruction.
    void stop();

    bool is_active() const { return active_.load(std::memory_order_acquire); }

    // Readers of a job, the pool's thread included; 0 while the pool is stopped.
    int n_threads() const { return n_threads_.load(std::memory_order_acquire); }

    // Queues `fn` and returns true, with *done its future, set once fn returns. Returns false, queueing nothing and
    // leaving *done as it was, while the pool is not running or is stopping; fn is then destroyed unrun before the
    // return.
    bool submit(job_fn fn, std::shared_future<void> * done);

    stats stats_now() const;

  private:
    using clock = std::chrono::steady_clock;

    struct queued_job {
        job_fn             fn;
        std::promise<void> promise;
        clock::time_point  submitted;
    };

    void worker();

    std::mutex              stop_mutex_;  // one stop() or start() at a time
    std::mutex              mutex_;       // the queue and the two flags below
    std::condition_variable cv_;
    std::deque<queued_job>  queue_;
    bool                    running_  = false;
    bool                    stopping_ = false;
    std::atomic<bool>       active_{ false };
    std::atomic<int>        n_threads_{ 0 };
    std::thread             thread_;
    CpuRowWorkers           readers_;
    std::atomic<uint64_t>   jobs_{ 0 };
    std::atomic<uint64_t>   start_lag_ns_{ 0 };
    std::atomic<uint64_t>   run_ns_{ 0 };
};

}  // namespace ggml_sycl
