#pragma once

#include "expert_file_reader.h"
#include "expert_index.h"
#include "virtual_memory.h"

#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <list>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

struct ggml_tensor;

enum class ProjectionKind {
    Gate,
    Up,
    Down,
    GateUp,
};

struct ExpertProjection {
    ggml_tensor * tensor = nullptr;
    ExpertKey key_base;
    ProjectionKind kind = ProjectionKind::Gate;
    uint64_t file_offset = 0;
    size_t bytes_per_expert = 0;
    int expert_count = 0;
    void * stream_base = nullptr;
    void * original_data = nullptr;
};

struct PhysicalExpertCacheStats {
    uint64_t cache_capacity_bytes = 0;
    uint64_t cache_resident_bytes = 0;
    uint64_t cache_entries = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t bytes_evicted = 0;
    uint64_t io_threads = 0;
    uint64_t io_worker_threads_created = 0;
    uint64_t io_jobs = 0;
    double io_wall_ms = 0.0;
    double lookup_wall_ms = 0.0;
    double eviction_wall_ms = 0.0;
};

class PhysicalExpertCache {
public:
    PhysicalExpertCache(uint64_t capacity_bytes, std::vector<ExpertProjection> projections, ExpertSliceReader & reader);
    ~PhysicalExpertCache();

    bool ensureResident(const ExpertKey & key);
    bool ensureResidentBatch(const std::vector<ExpertKey> & keys);
    bool pin(const ExpertKey & key);
    bool pinBatch(const std::vector<ExpertKey> & keys);
    void unpin(const ExpertKey & key);
    void clear();

    uint64_t capacityBytes() const;
    uint64_t residentBytes() const;
    uint64_t entries() const;
    uint64_t hits() const;
    uint64_t misses() const;
    uint64_t bytesEvicted() const;
    PhysicalExpertCacheStats stats() const;

private:
    struct ProjectionSlice {
        uint64_t file_offset = 0;
        size_t bytes = 0;
        void * destination = nullptr;
    };

    struct EntryDescriptor {
        ExpertKey key;
        std::vector<ProjectionSlice> slices;
        std::vector<uintptr_t> pages;
    };

    struct Entry {
        ExpertKey key;
        uint32_t pin_count = 0;
        std::list<ExpertKey>::iterator lru_it;
    };

    void buildDescriptors();
    const EntryDescriptor * descriptorFor(const ExpertKey & key) const;
    bool ensureResidentBatchInternal(const std::vector<ExpertKey> & keys, bool pin);
    uint64_t additionalBytesForEntry(const EntryDescriptor & descriptor) const;
    uint64_t additionalBytesForEntries(const std::vector<const EntryDescriptor *> & descriptors) const;
    bool addPageRefs(const std::vector<uintptr_t> & pages);
    void releasePageRefs(const std::vector<uintptr_t> & pages);
    bool readSlicesParallel(const std::vector<ProjectionSlice> & slices);
    bool admit(const EntryDescriptor & descriptor);
    bool evictOne();

    uint64_t capacity_bytes_;
    uint64_t resident_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t bytes_evicted_ = 0;
    uint64_t io_jobs_ = 0;
    uint64_t io_worker_threads_created_ = 0;
    double io_wall_ms_ = 0.0;
    double lookup_wall_ms_ = 0.0;
    double eviction_wall_ms_ = 0.0;
    uint32_t io_threads_ = 4;
    struct ReadJob {
        ProjectionSlice slice;
    };
    void startWorkers();
    void stopWorkers();
    void ioWorkerLoop();
    std::mutex io_mutex_;
    std::condition_variable io_cv_;
    std::condition_variable io_done_cv_;
    std::deque<ReadJob> io_queue_;
    size_t io_batch_remaining_ = 0;
    bool io_batch_failed_ = false;
    bool io_stopping_ = false;
    std::vector<std::thread> io_workers_;
    std::vector<ExpertProjection> projections_;
    ExpertSliceReader & reader_;
    std::unordered_map<ExpertKey, EntryDescriptor, ExpertKeyHash> descriptors_;
    std::list<ExpertKey> lru_;
    std::unordered_map<ExpertKey, Entry, ExpertKeyHash> entries_;
    std::unordered_map<uintptr_t, uint32_t> page_refs_;
};
