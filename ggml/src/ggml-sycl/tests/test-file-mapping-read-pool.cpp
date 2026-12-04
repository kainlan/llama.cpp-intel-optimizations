// Host tests of file_mapping_read_pool (file-mapping-read-pool.hpp), the threads that read a mapped window into its
// stage.
//
// What this proves: a job runs on the pool's thread, not its submitter's, and reads through n_threads readers; jobs run
// in submission order; a pool that is not running refuses a job and destroys it unrun before submit() returns; stop()
// runs every job queued before it and refuses every job after it, also when submit() races it; a stopped pool starts
// again; a start that cannot make a thread throws and leaves the pool stopped (where RLIMIT_NPROC binds); and the
// totals count every job. What it does not prove: that a window's job signals its device event after its reads (the
// source contract test-sycl-file-mapping-window-source.py and the device case test-sycl-file-mapped-bounce "window"
// do), nor that a failed start stops the row workers it had made: under RLIMIT_NPROC 1 no row worker exists when
// start() throws, so the pool passes here without its stop guard.

#include "file-mapping-read-pool.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <mutex>
#include <set>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__linux__)
#    include <sys/resource.h>
#endif

using ggml_sycl::CpuRowWorkers;
using ggml_sycl::file_mapping_read_pool;

static int g_failures = 0;

static void expect(bool cond, const char * what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

// Bounded, so a broken pool fails the test instead of hanging it. A case that gives up here returns with its job still
// queued or running, and the pool's destructor runs that job to the end (stop() drains the queue), so such a case
// declares its pool after the locals its jobs capture.
static bool ready(const std::shared_future<void> & f) {
    return f.valid() && f.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
}

static void case_job_runs_on_pool_threads() {
    constexpr int                 n_rows = 1000;
    std::vector<std::atomic<int>> seen(n_rows);
    std::thread::id               job_thread;
    std::mutex                    ids_mutex;
    std::set<std::thread::id>     ids;
    std::set<int>                 slots;
    file_mapping_read_pool        pool;
    pool.start(3, 0);
    expect(pool.is_active() && pool.n_threads() == 3, "a pool started with 3 readers does not run 3");
    std::shared_future<void> done;
    const bool               queued = pool.submit(
        [&](CpuRowWorkers & readers) {
            job_thread = std::this_thread::get_id();
            readers.run(n_rows, [&](int first, int end, int slot) {
                for (int r = first; r < end; ++r) {
                    seen[r].fetch_add(1);
                }
                std::lock_guard<std::mutex> lock(ids_mutex);
                ids.insert(std::this_thread::get_id());
                slots.insert(slot);
            });
        },
        &done);
    expect(queued, "a started pool refused a job");
    if (!queued) {
        return;
    }
    expect(ready(done), "a queued job did not finish");
    expect(job_thread != std::thread::id() && job_thread != std::this_thread::get_id(),
           "the job ran on its submitter's thread");
    bool once = true;
    for (int r = 0; r < n_rows; ++r) {
        once = once && seen[r].load() == 1;
    }
    expect(once, "the job's rows were not each read exactly once");
    expect(ids.count(std::this_thread::get_id()) == 0, "a row was read on the submitter's thread");
    expect(!slots.empty() && *slots.rbegin() < 3, "a row was read in a slot past the pool's readers");
}

// One job is read by the pool's row workers as well as its thread: the pool's thread (slot 0) holds its first chunk
// until a row worker has run one, for at most 5 s, so a pool whose row workers never join a job's run fails here
// instead of passing because one thread happened to read every row.
static void case_one_job_reads_on_several_readers() {
    std::atomic<bool>      worker_ran{ false };
    std::atomic<bool>      held{ false };
    file_mapping_read_pool pool;
    pool.start(3, 0);
    std::shared_future<void> done;
    const bool               queued = pool.submit(
        [&](CpuRowWorkers & readers) {
            readers.run(1000, [&](int, int, int slot) {
                if (slot != 0) {
                    worker_ran.store(true);
                    return;
                }
                if (held.exchange(true)) {
                    return;
                }
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!worker_ran.load() && std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::yield();
                }
            });
        },
        &done);
    expect(queued, "a pool started with 3 readers refused a job");
    if (!queued) {
        return;
    }
    expect(ready(done), "a job read by 3 readers did not finish");
    expect(worker_ran.load(), "no row worker read a row of the job: the pool's thread read them all");
}

static void case_refused_when_not_running() {
    file_mapping_read_pool   pool;
    auto                     destroyed = std::make_shared<std::atomic<bool>>(false);
    std::atomic<bool>        ran{ false };
    std::shared_future<void> done;
    {
        struct sentinel {
            std::shared_ptr<std::atomic<bool>> flag;

            ~sentinel() { flag->store(true); }
        };

        auto       guard  = std::make_shared<sentinel>(sentinel{ destroyed });
        const bool queued = pool.submit([guard, &ran](CpuRowWorkers &) { ran.store(true); }, &done);
        guard.reset();
        expect(!queued, "a pool that was never started queued a job");
        expect(destroyed->load(), "a refused job was not destroyed before submit returned");
    }
    expect(!ran.load() && !done.valid(), "a refused job ran or set its future");
}

static void case_fifo() {
    std::atomic<bool>      release{ false };
    std::mutex             order_mutex;
    std::vector<int>       order;
    file_mapping_read_pool pool;
    pool.start(1, 0);
    std::shared_future<void> done[3];
    bool                     queued = true;
    for (int i = 0; i < 3; ++i) {
        queued = pool.submit(
                     [&, i](CpuRowWorkers &) {
                         while (i == 0 && !release.load()) {
                             std::this_thread::yield();
                         }
                         std::lock_guard<std::mutex> lock(order_mutex);
                         order.push_back(i);
                     },
                     &done[i]) &&
                 queued;
    }
    release.store(true);
    expect(queued && ready(done[2]), "three queued jobs did not finish");
    expect(order == std::vector<int>({ 0, 1, 2 }), "jobs did not run in submission order");
}

static void case_stop_drains() {
    file_mapping_read_pool pool;
    pool.start(2, 0);
    std::atomic<bool>        release{ false };
    std::atomic<int>         ran{ 0 };
    std::shared_future<void> blocker;
    const bool               held = pool.submit(
        [&](CpuRowWorkers &) {
            while (!release.load()) {
                std::this_thread::yield();
            }
        },
        &blocker);
    std::vector<std::shared_future<void>> done(5);
    bool                                  queued = held;
    for (auto & d : done) {
        queued = pool.submit([&](CpuRowWorkers &) { ran.fetch_add(1); }, &d) && queued;
    }
    expect(queued, "a running pool refused a job");
    std::thread stopper([&] { pool.stop(); });
    // stop() clears the active flag under the queue mutex before it waits, so from here no job may be queued.
    const auto  deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (pool.is_active() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    std::shared_future<void> late;
    expect(!pool.submit([&](CpuRowWorkers &) { ran.fetch_add(100); }, &late), "a stopping pool queued a job");
    release.store(true);
    stopper.join();
    expect(ran.load() == 5, "stop() returned before every job queued ahead of it ran, or ran a job queued after it");
    bool all = true;
    for (auto & d : done) {
        all = all && d.valid() && d.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }
    expect(all, "a job queued before stop() has no finished future after it");
}

// stop() lands among the submitter's calls, not before its first: each round waits for one accepted job (or a
// refusal, which the check then scores) and then for a stagger that grows with the round. Without the wait, making
// the submitter's thread outlasts the whole stagger, and most rounds stop a pool that no submit has reached yet.
static void case_submit_races_stop() {
    bool exact = true;
    for (int round = 0; round < 200; ++round) {
        file_mapping_read_pool pool;
        pool.start(2, 0);
        std::atomic<int>  ran{ 0 };
        std::atomic<int>  accepted{ 0 };
        std::atomic<bool> refused{ false };
        std::thread       submitter([&] {
            std::shared_future<void> d;
            while (pool.submit([&](CpuRowWorkers &) { ran.fetch_add(1); }, &d)) {
                accepted.fetch_add(1);
            }
            refused.store(true);
        });
        while (accepted.load() == 0 && !refused.load()) {
            std::this_thread::yield();
        }
        for (volatile int spin = 0; spin < round * 50; ++spin) {
        }
        pool.stop();
        submitter.join();
        exact = exact && ran.load() == accepted.load();
    }
    expect(exact, "a job accepted while stop() raced it did not run, or a refused one ran");
}

static void case_restart_and_stats() {
    file_mapping_read_pool pool;
    pool.start(2, 0);
    pool.stop();
    expect(!pool.is_active() && pool.n_threads() == 0, "a stopped pool reads active");
    pool.start(2, 0);
    std::shared_future<void> done[4];
    bool                     queued = true;
    for (auto & d : done) {
        queued = pool.submit([](CpuRowWorkers &) {}, &d) && queued;
    }
    expect(queued && ready(done[3]), "a restarted pool did not run its jobs");
    expect(pool.stats_now().jobs == 4, "the totals do not count every job run");
    pool.stop();
    pool.stop();
}

// A start that cannot make a thread throws and leaves the pool stopped: it refuses a job no thread would run, stop()
// has no thread to join, and a later start runs. A soft RLIMIT_NPROC of 1 makes an unprivileged process's thread
// creation fail at the first thread, so start(1) fails at the pool's own thread and start(3) at its first row worker,
// both with no row worker made. Where the failure cannot be made (root, no limit to read, not Linux), the case says so.
static void case_start_that_cannot_make_a_thread() {
#if defined(__linux__)
    rlimit saved{};
    if (getrlimit(RLIMIT_NPROC, &saved) != 0) {
        std::fprintf(stderr, "note: RLIMIT_NPROC could not be read; a failed start is untested\n");
        return;
    }
    for (const int readers : { 1, 3 }) {
        file_mapping_read_pool pool;
        rlimit                 one = saved;
        one.rlim_cur               = 1;
        bool threw                 = false;
        if (setrlimit(RLIMIT_NPROC, &one) == 0) {
            try {
                pool.start(readers, 0);
            } catch (const std::system_error &) {
                threw = true;
            }
            setrlimit(RLIMIT_NPROC, &saved);
        }
        if (!threw) {
            std::fprintf(stderr, "note: no thread creation failed under RLIMIT_NPROC 1; a failed start is untested\n");
            return;
        }
        std::shared_future<void> done;
        expect(!pool.is_active() && pool.n_threads() == 0, "a pool whose start threw reads active");
        expect(!pool.submit([](CpuRowWorkers &) {}, &done), "a pool whose start threw queued a job no thread runs");
        pool.stop();
        pool.start(readers, 0);
        expect(pool.is_active() && pool.submit([](CpuRowWorkers &) {}, &done) && ready(done),
               "a pool whose start threw does not start again");
    }
#else
    std::fprintf(stderr, "note: the failed-start case runs only on Linux; a failed start is untested\n");
#endif
}

int main() {
    case_job_runs_on_pool_threads();
    case_one_job_reads_on_several_readers();
    case_refused_when_not_running();
    case_fifo();
    case_stop_drains();
    case_submit_races_stop();
    case_restart_and_stats();
    case_start_that_cannot_make_a_thread();
    if (g_failures != 0) {
        std::fprintf(stderr, "test-file-mapping-read-pool: %d failure(s)\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "test-file-mapping-read-pool: OK\n");
    return 0;
}
