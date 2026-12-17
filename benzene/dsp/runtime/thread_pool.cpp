#include "dsp/runtime/thread_pool.h"

#include <atomic>
#include <cstdint>
#include <cstring>

#include <qurt.h>
#include <qurt_futex.h>

#include "dsp/runtime/heap.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

namespace benzene::runtime {
namespace {

constexpr int kMaximumSpawnedThreads = 8;
constexpr int kStackBytes = 65536;
constexpr int kStackAlignment = 128;
constexpr int kPersistentWorkers = kHvxThreads - 1;

constexpr int kIdleSpinIterations = 1500;

HeapArray<uint8_t> allocate_stack() {
    return allocate_array<uint8_t>(kStackBytes, kStackAlignment);
}

Status create_thread(qurt_thread_t * thread, uint8_t * stack, const char * name, void (*entry)(void *),
                     void * argument) {
    qurt_thread_attr_t attributes;
    qurt_thread_attr_init(&attributes);
    qurt_thread_attr_set_stack_addr(&attributes, stack);
    qurt_thread_attr_set_stack_size(&attributes, kStackBytes);
    qurt_thread_attr_set_priority(&attributes, qurt_thread_get_priority(qurt_thread_get_id()));
    qurt_thread_attr_set_name(&attributes, const_cast<char *>(name));
    if (qurt_thread_create(thread, &attributes, entry, argument) != QURT_EOK) return std::unexpected(Error::kFailed);
    return {};
}

int wait_for_next_generation(std::atomic<int> & generation, std::atomic<int> & sleepers, int seen) {
    int spins = 0;
    while (true) {
        const int current = generation.load(std::memory_order_acquire);
        if (current != seen) return current;

        spins++;
        if (spins > kIdleSpinIterations) {
            sleepers.fetch_add(1, std::memory_order_seq_cst);
            if (generation.load(std::memory_order_seq_cst) == seen) qurt_futex_wait(&generation, seen);
            sleepers.fetch_sub(1, std::memory_order_relaxed);
            spins = 0;
        } else {
            asm volatile("pause(#32)" ::: "memory");
        }
    }
}

struct WorkerPool;

struct PoolWorker {
    WorkerPool * pool;
    int thread_index;
    alignas(128) std::atomic<int> generation;
    std::atomic<int> sleepers;
};

struct WorkerPool {
    qurt_thread_t threads[kPersistentWorkers];
    HeapArray<uint8_t> stacks[kPersistentWorkers];
    PoolWorker workers[kPersistentWorkers];
    ThreadFunction worker;
    void * job;
    int quit;
    int started;
    alignas(128) std::atomic<int> finished;
    alignas(128) std::atomic<int> busy;
};

void pool_worker_main(void * argument) {
    auto * pool_worker = static_cast<PoolWorker *>(argument);
    WorkerPool & pool = *pool_worker->pool;
    const int thread_index = pool_worker->thread_index;
    int seen = 0;
    while (true) {
        seen = wait_for_next_generation(pool_worker->generation, pool_worker->sleepers, seen);
        if (pool.quit) break;
        pool.worker(pool.job, thread_index);
        pool.finished.fetch_add(1, std::memory_order_release);
    }
    qurt_thread_exit(0);
}

Status start_pool(WorkerPool & pool) {
    for (int index = pool.started; index < kPersistentWorkers; index++) {
        pool.stacks[index] = allocate_stack();
        if (!pool.stacks[index]) return std::unexpected(Error::kNoMemory);
        pool.workers[index].pool = &pool;
        pool.workers[index].thread_index = index + 1;
        const Status created = create_thread(&pool.threads[index], pool.stacks[index].get(), "benzene_worker",
                                             pool_worker_main, &pool.workers[index]);
        if (!created) return created;
        pool.started = index + 1;
    }
    return {};
}

void stop_pool(WorkerPool & pool) {
    if (pool.started == 0) return;
    pool.quit = 1;
    for (int index = 0; index < pool.started; index++) {
        pool.workers[index].generation.fetch_add(1);
        qurt_futex_wake(&pool.workers[index].generation, 1);
    }
    for (int index = 0; index < pool.started; index++) {
        int status;
        qurt_thread_join(pool.threads[index], &status);
    }
}

struct DriverThread {
    qurt_thread_t thread;
    HeapArray<uint8_t> stack;
    DriverFunction driver;
    void * job;
    int quit;
    int started;
    alignas(128) std::atomic<int> generation;
    std::atomic<int> sleepers;
    alignas(128) std::atomic<int> finished;
    alignas(128) std::atomic<int> busy;
};

void driver_thread_main(void * argument) {
    DriverThread & driver_thread = *static_cast<DriverThread *>(argument);
    int seen = 0;
    while (true) {
        seen = wait_for_next_generation(driver_thread.generation, driver_thread.sleepers, seen);
        if (driver_thread.quit) break;
        driver_thread.driver(driver_thread.job);
        driver_thread.finished.fetch_add(1, std::memory_order_release);
    }
    qurt_thread_exit(0);
}

Status start_driver_thread(DriverThread & driver_thread) {
    driver_thread.stack = allocate_stack();
    if (!driver_thread.stack) return std::unexpected(Error::kNoMemory);
    const Status created = create_thread(&driver_thread.thread, driver_thread.stack.get(), "benzene_driver",
                                         driver_thread_main, &driver_thread);
    if (!created) {
        driver_thread.stack.reset();
        return created;
    }
    driver_thread.started = 1;
    return {};
}

void stop_driver_thread(DriverThread & driver_thread) {
    if (driver_thread.started == 0) return;
    driver_thread.quit = 1;
    driver_thread.generation.fetch_add(1);
    qurt_futex_wake(&driver_thread.generation, 1);
    int status;
    qurt_thread_join(driver_thread.thread, &status);
}

struct ThreadPool {
    WorkerPool pool;
    DriverThread driver_thread;

    ~ThreadPool() {
        stop_pool(pool);
        stop_driver_thread(driver_thread);
    }
};

void launch_driver(DriverThread * driver) {
    if (driver == nullptr) return;
    driver->finished.store(0, std::memory_order_relaxed);
    driver->generation.fetch_add(1, std::memory_order_seq_cst);
    if (driver->sleepers.load(std::memory_order_seq_cst) != 0) qurt_futex_wake(&driver->generation, 1);
}

void release_driver_hmx(void * argument) {
    static_cast<Session *>(argument)->release_held_hmx();
}

struct SpawnedThread {
    ThreadFunction worker;
    void * job;
    int thread_index;
    std::atomic<int> * launch;
    qurt_thread_t handle;
    HeapArray<uint8_t> stack;
};

void spawned_thread_main(void * argument) {
    auto * thread = static_cast<SpawnedThread *>(argument);
    while (thread->launch->load() == 0) qurt_futex_wait(thread->launch, 0);
    if (thread->launch->load() > 0) thread->worker(thread->job, thread->thread_index);
    qurt_thread_exit(0);
}

Status run_on_spawned_threads(int thread_count, ThreadFunction worker, void * job, DriverThread * driver) {
    std::atomic<int> launch{0};
    SpawnedThread threads[kMaximumSpawnedThreads];
    if (thread_count > kMaximumSpawnedThreads) thread_count = kMaximumSpawnedThreads;

    for (int index = 1; index < thread_count; index++) {
        threads[index] = SpawnedThread{worker, job, index, &launch, 0, allocate_stack()};
        if (!threads[index].stack) return std::unexpected(Error::kNoMemory);
    }
    int started = 0;
    Status created;
    for (int index = 1; index < thread_count; index++) {
        SpawnedThread & thread = threads[index];
        created = create_thread(&thread.handle, thread.stack.get(), "benzene", spawned_thread_main, &thread);
        if (!created) break;
        started++;
    }

    if (created) launch_driver(driver);
    launch.store(created ? 1 : -1);
    if (started) qurt_futex_wake(&launch, started);
    if (created) worker(job, 0);
    for (int index = 1; index <= started; index++) {
        int status;
        qurt_thread_join(threads[index].handle, &status);
    }
    return created;
}

Status run_workers(ThreadPool * threads, int thread_count, ThreadFunction worker, void * job, DriverThread * driver) {
    if (thread_count <= 1) {
        launch_driver(driver);
        worker(job, 0);
        return {};
    }

    int idle = 0;
    if (threads == nullptr || thread_count > kHvxThreads ||
        !threads->pool.busy.compare_exchange_strong(idle, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
        return run_on_spawned_threads(thread_count, worker, job, driver);
    }

    WorkerPool & pool = threads->pool;
    if (pool.started < kPersistentWorkers && !start_pool(pool)) {
        pool.busy.store(0);
        return run_on_spawned_threads(thread_count, worker, job, driver);
    }

    const int active_workers = thread_count - 1;
    pool.worker = worker;
    pool.job = job;
    pool.finished.store(0, std::memory_order_relaxed);
    launch_driver(driver);
    for (int index = 0; index < active_workers; index++) {
        PoolWorker & target = pool.workers[index];
        target.generation.fetch_add(1, std::memory_order_seq_cst);
        if (target.sleepers.load(std::memory_order_seq_cst) != 0) qurt_futex_wake(&target.generation, 1);
    }

    worker(job, 0);
    while (pool.finished.load(std::memory_order_acquire) < active_workers) asm volatile("pause(#32)" ::: "memory");
    pool.busy.store(0, std::memory_order_release);
    return {};
}

struct ParallelLoop {
    ItemFunction function;
    void * context;
    int item_count;
    std::atomic<int> next_item;
};

void parallel_loop_thread(void * job, int thread) {
    auto * loop = static_cast<ParallelLoop *>(job);
    while (true) {
        const int item = loop->next_item.fetch_add(1);
        if (item >= loop->item_count) return;
        loop->function(loop->context, item, thread);
    }
}

constexpr size_t kCopyChunkBytes = 65536;
constexpr size_t kParallelCopyThreshold = size_t{1} << 20;
constexpr size_t kPrefetchRowBytes = 4096;

struct CopyJob {
    uint8_t * destination;
    const uint8_t * source;
    size_t bytes;
};

void copy_chunk(void * context, int chunk, int) {
    const auto * copy = static_cast<const CopyJob *>(context);
    const size_t offset = static_cast<size_t>(chunk) * kCopyChunkBytes;
    const size_t remaining = copy->bytes - offset;
    const size_t bytes = remaining < kCopyChunkBytes ? remaining : kCopyChunkBytes;
    const size_t vectors = bytes / 128;

    vector::prefetch_to_l2(copy->source + offset, kPrefetchRowBytes, kPrefetchRowBytes,
                           static_cast<uint32_t>((bytes + kPrefetchRowBytes - 1) / kPrefetchRowBytes));

    uint8_t * destination = copy->destination + offset;
    const uint8_t * source = copy->source + offset;
    for (size_t k = 0; k < vectors; k++)
        store_unaligned(destination + 128 * k, vector::load_unaligned(source + 128 * k));

    const size_t tail_offset = offset + vectors * 128;
    if (bytes % 128 != 0) memcpy(copy->destination + tail_offset, copy->source + tail_offset, bytes % 128);
}

}

Status run_parallel(Session & session, int thread_count, ThreadFunction worker, void * job) {
    return run_workers(thread_count > 1 ? session.state<ThreadPool>() : nullptr, thread_count, worker, job, nullptr);
}

Status run_parallel_with_driver(Session & session, int thread_count, ThreadFunction worker, DriverFunction driver,
                                void * job) {
    ThreadPool * threads = session.state<ThreadPool>();
    if (threads == nullptr) return std::unexpected(Error::kNoMemory);

    DriverThread & driver_thread = threads->driver_thread;
    int idle = 0;
    if (!driver_thread.busy.compare_exchange_strong(idle, 1, std::memory_order_acquire, std::memory_order_relaxed))
        return std::unexpected(Error::kBadParameter);
    if (driver_thread.started == 0) {
        const Status started = start_driver_thread(driver_thread);
        if (!started) {
            driver_thread.busy.store(0);
            return started;
        }
    }

    driver_thread.driver = driver;
    driver_thread.job = job;
    const Status status = run_workers(threads, thread_count, worker, job, &driver_thread);
    if (status) {
        while (driver_thread.finished.load(std::memory_order_acquire) == 0) asm volatile("pause(#32)" ::: "memory");
    }
    driver_thread.busy.store(0, std::memory_order_release);
    return status;
}

HmxHold::HmxHold(Session & session) : session_(session) {
    session_.begin_hmx_hold();
}

HmxHold::~HmxHold() {
    if (!session_.end_hmx_hold()) return;
    ThreadPool * threads = session_.state<ThreadPool>();
    if (threads == nullptr || threads->driver_thread.started == 0) return;
    DriverThread & driver_thread = threads->driver_thread;
    int idle = 0;
    if (!driver_thread.busy.compare_exchange_strong(idle, 1, std::memory_order_acq_rel)) return;
    driver_thread.driver = release_driver_hmx;
    driver_thread.job = &session_;
    launch_driver(&driver_thread);
    while (driver_thread.finished.load(std::memory_order_acquire) == 0) asm volatile("pause(#32)" ::: "memory");
    driver_thread.busy.store(0, std::memory_order_release);
}

void wake_thread_pool(Session & session, int thread_count, bool with_driver) {
    ThreadPool * threads = session.state<ThreadPool>();
    if (threads == nullptr) return;
    if (with_driver && threads->driver_thread.started != 0 && threads->driver_thread.sleepers.load() != 0) {
        qurt_futex_wake(&threads->driver_thread.generation, 1);
    }
    const int active_workers =
        thread_count > kHvxThreads ? kPersistentWorkers : (thread_count > 1 ? thread_count - 1 : 0);
    WorkerPool & pool = threads->pool;
    for (int index = 0; index < active_workers && index < pool.started; index++) {
        PoolWorker & target = pool.workers[index];
        if (target.sleepers.load() != 0) qurt_futex_wake(&target.generation, 1);
    }
}

Status parallel_for(Session & session, int thread_count, int item_count, ItemFunction function, void * context) {
    ParallelLoop loop{function, context, item_count, 0};
    return run_parallel(session, thread_count, parallel_loop_thread, &loop);
}

Status copy_memory(Session & session, void * destination, const void * source, size_t bytes) {
    if (bytes < kParallelCopyThreshold) {
        memcpy(destination, source, bytes);
        return {};
    }
    return copy_memory_parallel(session, destination, source, bytes);
}

Status copy_memory_parallel(Session & session, void * destination, const void * source, size_t bytes) {
    CopyJob copy{static_cast<uint8_t *>(destination), static_cast<const uint8_t *>(source), bytes};
    const int chunks = static_cast<int>((bytes + kCopyChunkBytes - 1) / kCopyChunkBytes);
    return parallel_for(session, kHvxThreads, chunks, copy_chunk, &copy);
}

}
