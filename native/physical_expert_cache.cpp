#include "physical_expert_cache.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iterator>
#include <thread>
#include <unordered_set>

PhysicalExpertCache::PhysicalExpertCache(uint64_t capacity_bytes, std::vector<ExpertProjection> projections, ExpertSliceReader & reader)
    : capacity_bytes_(capacity_bytes), projections_(std::move(projections)), reader_(reader) {
    buildDescriptors();
    startWorkers();
}

PhysicalExpertCache::~PhysicalExpertCache() {
    stopWorkers();
    clear();
}

namespace {
uintptr_t alignPageStart(uintptr_t value, size_t page) {
    return value & ~(static_cast<uintptr_t>(page) - 1u);
}

uintptr_t alignPageEnd(uintptr_t value, size_t page) {
    return (value + page - 1u) & ~(static_cast<uintptr_t>(page) - 1u);
}
}

void PhysicalExpertCache::buildDescriptors() {
    const size_t page = pageSize();
    for (const auto & projection : projections_) {
        if (projection.stream_base == nullptr || projection.expert_count <= 0) {
            continue;
        }
        for (int expert = 0; expert < projection.expert_count; ++expert) {
            ExpertKey key{projection.key_base.layer, expert};
            auto & descriptor = descriptors_[key];
            descriptor.key = key;

            char * dst = static_cast<char *>(projection.stream_base) + static_cast<uint64_t>(expert) * projection.bytes_per_expert;
            descriptor.slices.push_back(ProjectionSlice{
                projection.file_offset + static_cast<uint64_t>(expert) * projection.bytes_per_expert,
                projection.bytes_per_expert,
                dst,
            });

            const uintptr_t start = reinterpret_cast<uintptr_t>(dst);
            const uintptr_t page_start = alignPageStart(start, page);
            const uintptr_t page_end = alignPageEnd(start + projection.bytes_per_expert, page);
            std::unordered_set<uintptr_t> existing(descriptor.pages.begin(), descriptor.pages.end());
            for (uintptr_t current = page_start; current < page_end; current += page) {
                if (existing.insert(current).second) {
                    descriptor.pages.push_back(current);
                }
            }
        }
    }
}

const PhysicalExpertCache::EntryDescriptor * PhysicalExpertCache::descriptorFor(const ExpertKey & key) const {
    auto found = descriptors_.find(key);
    return found != descriptors_.end() ? &found->second : nullptr;
}

uint64_t PhysicalExpertCache::additionalBytesForEntry(const EntryDescriptor & descriptor) const {
    const size_t page = pageSize();
    uint64_t total = 0;
    for (uintptr_t page_addr : descriptor.pages) {
        if (page_refs_.find(page_addr) == page_refs_.end()) {
            total += page;
        }
    }
    return total;
}

uint64_t PhysicalExpertCache::additionalBytesForEntries(const std::vector<const EntryDescriptor *> & descriptors) const {
    const size_t page = pageSize();
    std::unordered_set<uintptr_t> pages;
    for (const EntryDescriptor * descriptor : descriptors) {
        if (descriptor == nullptr) {
            continue;
        }
        for (uintptr_t page_addr : descriptor->pages) {
            if (page_refs_.find(page_addr) == page_refs_.end()) {
                pages.insert(page_addr);
            }
        }
    }
    return static_cast<uint64_t>(pages.size()) * page;
}

bool PhysicalExpertCache::addPageRefs(const std::vector<uintptr_t> & pages) {
    std::vector<uintptr_t> added;
    const size_t page = pageSize();
    for (uintptr_t page_addr : pages) {
        auto found = page_refs_.find(page_addr);
        if (found == page_refs_.end()) {
            if (!commitPages(reinterpret_cast<void *>(page_addr), page)) {
                releasePageRefs(added);
                return false;
            }
            page_refs_.emplace(page_addr, 1);
            resident_bytes_ += page;
        } else {
            ++found->second;
        }
        added.push_back(page_addr);
    }
    return true;
}

void PhysicalExpertCache::releasePageRefs(const std::vector<uintptr_t> & pages) {
    const size_t page = pageSize();
    for (uintptr_t page_addr : pages) {
        auto found = page_refs_.find(page_addr);
        if (found == page_refs_.end()) {
            continue;
        }
        if (--found->second == 0) {
            releasePages(reinterpret_cast<void *>(page_addr), page);
            page_refs_.erase(found);
            resident_bytes_ -= page;
            bytes_evicted_ += page;
        }
    }
}

bool PhysicalExpertCache::ensureResident(const ExpertKey & key) {
    return ensureResidentBatch(std::vector<ExpertKey>{key});
}

bool PhysicalExpertCache::ensureResidentBatch(const std::vector<ExpertKey> & keys) {
    return ensureResidentBatchInternal(keys, false);
}

bool PhysicalExpertCache::ensureResidentBatchInternal(const std::vector<ExpertKey> & keys, bool pin) {
    const auto start = std::chrono::steady_clock::now();
    auto record = [&]() {
        const auto end = std::chrono::steady_clock::now();
        lookup_wall_ms_ += std::chrono::duration<double, std::milli>(end - start).count();
    };

    if (keys.empty()) {
        record();
        return true;
    }

    std::unordered_set<ExpertKey, ExpertKeyHash> seen;
    std::vector<const EntryDescriptor *> misses;
    std::vector<Entry *> pinned_hits;
    misses.reserve(keys.size());
    for (const ExpertKey & key : keys) {
        if (!seen.insert(key).second) {
            continue;
        }
        auto found = entries_.find(key);
        if (found != entries_.end()) {
            ++hits_;
            lru_.erase(found->second.lru_it);
            lru_.push_front(key);
            found->second.lru_it = lru_.begin();
            if (pin) {
                ++found->second.pin_count;
                pinned_hits.push_back(&found->second);
            }
            continue;
        }

        ++misses_;
        const EntryDescriptor * descriptor = descriptorFor(key);
        if (descriptor == nullptr || descriptor->pages.empty() || descriptor->slices.empty()) {
            for (Entry * entry : pinned_hits) {
                --entry->pin_count;
            }
            record();
            return false;
        }
        misses.push_back(descriptor);
    }

    if (misses.empty()) {
        record();
        return true;
    }

    uint64_t needed = additionalBytesForEntries(misses);
    if (needed > capacity_bytes_) {
        for (Entry * entry : pinned_hits) {
            --entry->pin_count;
        }
        record();
        return false;
    }
    while (resident_bytes_ + needed > capacity_bytes_) {
        if (!evictOne()) {
            for (Entry * entry : pinned_hits) {
                --entry->pin_count;
            }
            record();
            return false;
        }
        needed = additionalBytesForEntries(misses);
        if (needed > capacity_bytes_) {
            for (Entry * entry : pinned_hits) {
                --entry->pin_count;
            }
            record();
            return false;
        }
    }

    std::vector<const EntryDescriptor *> committed;
    committed.reserve(misses.size());
    for (const EntryDescriptor * descriptor : misses) {
        if (!addPageRefs(descriptor->pages)) {
            for (auto it = committed.rbegin(); it != committed.rend(); ++it) {
                releasePageRefs((*it)->pages);
            }
            for (Entry * entry : pinned_hits) {
                --entry->pin_count;
            }
            record();
            return false;
        }
        committed.push_back(descriptor);
    }

    std::vector<ProjectionSlice> slices;
    for (const EntryDescriptor * descriptor : misses) {
        slices.insert(slices.end(), descriptor->slices.begin(), descriptor->slices.end());
    }
    if (!readSlicesParallel(slices)) {
        for (auto it = committed.rbegin(); it != committed.rend(); ++it) {
            releasePageRefs((*it)->pages);
        }
        for (Entry * entry : pinned_hits) {
            --entry->pin_count;
        }
        record();
        return false;
    }

    for (const EntryDescriptor * descriptor : misses) {
        lru_.push_front(descriptor->key);
        entries_.emplace(descriptor->key, Entry{descriptor->key, pin ? 1u : 0u, lru_.begin()});
    }
    record();
    return true;
}

bool PhysicalExpertCache::pin(const ExpertKey & key) {
    return pinBatch(std::vector<ExpertKey>{key});
}

bool PhysicalExpertCache::pinBatch(const std::vector<ExpertKey> & keys) {
    return ensureResidentBatchInternal(keys, true);
}

void PhysicalExpertCache::unpin(const ExpertKey & key) {
    auto found = entries_.find(key);
    if (found != entries_.end() && found->second.pin_count > 0) {
        --found->second.pin_count;
    }
}

bool PhysicalExpertCache::admit(const EntryDescriptor & descriptor) {
    if (descriptor.pages.empty() || !addPageRefs(descriptor.pages)) {
        return false;
    }

    for (const auto & slice : descriptor.slices) {
        if (!reader_.readExact(slice.file_offset, slice.bytes, slice.destination)) {
            releasePageRefs(descriptor.pages);
            return false;
        }
    }
    lru_.push_front(descriptor.key);
    entries_.emplace(descriptor.key, Entry{descriptor.key, 0, lru_.begin()});
    return true;
}

bool PhysicalExpertCache::readSlicesParallel(const std::vector<ProjectionSlice> & slices) {
    if (slices.empty()) {
        return true;
    }
    const auto start = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(io_mutex_);
        io_batch_remaining_ = slices.size();
        io_batch_failed_ = false;
        for (const ProjectionSlice & slice : slices) {
            io_queue_.push_back(ReadJob{slice});
        }
    }
    io_cv_.notify_all();
    {
        std::unique_lock<std::mutex> lock(io_mutex_);
        io_done_cv_.wait(lock, [this]() { return io_batch_remaining_ == 0; });
    }
    const auto end = std::chrono::steady_clock::now();
    io_jobs_ += static_cast<uint64_t>(slices.size());
    io_wall_ms_ += std::chrono::duration<double, std::milli>(end - start).count();
    std::lock_guard<std::mutex> lock(io_mutex_);
    return !io_batch_failed_;
}

void PhysicalExpertCache::startWorkers() {
    io_workers_.reserve(io_threads_);
    for (uint32_t index = 0; index < io_threads_; ++index) {
        io_workers_.emplace_back(&PhysicalExpertCache::ioWorkerLoop, this);
        ++io_worker_threads_created_;
    }
}

void PhysicalExpertCache::stopWorkers() {
    {
        std::lock_guard<std::mutex> lock(io_mutex_);
        io_stopping_ = true;
    }
    io_cv_.notify_all();
    for (std::thread & worker : io_workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    io_workers_.clear();
}

void PhysicalExpertCache::ioWorkerLoop() {
    for (;;) {
        ReadJob job;
        {
            std::unique_lock<std::mutex> lock(io_mutex_);
            io_cv_.wait(lock, [this]() { return io_stopping_ || !io_queue_.empty(); });
            if (io_queue_.empty()) {
                if (io_stopping_) {
                    return;
                }
                continue;
            }
            job = io_queue_.front();
            io_queue_.pop_front();
        }

        const bool ok = reader_.readExact(job.slice.file_offset, job.slice.bytes, job.slice.destination);
        {
            std::lock_guard<std::mutex> lock(io_mutex_);
            if (!ok) {
                io_batch_failed_ = true;
            }
            if (io_batch_remaining_ > 0) {
                --io_batch_remaining_;
            }
            if (io_batch_remaining_ == 0) {
                io_done_cv_.notify_one();
            }
        }
    }
}

bool PhysicalExpertCache::evictOne() {
    const auto start = std::chrono::steady_clock::now();
    auto record = [&]() {
        const auto end = std::chrono::steady_clock::now();
        eviction_wall_ms_ += std::chrono::duration<double, std::milli>(end - start).count();
    };

    auto victim = lru_.end();
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
        auto found = entries_.find(*it);
        if (found != entries_.end() && found->second.pin_count == 0) {
            victim = std::next(it).base();
            break;
        }
    }
    if (victim == lru_.end()) {
        record();
        return false;
    }
    const ExpertKey key = *victim;
    lru_.erase(victim);
    auto found = entries_.find(key);
    if (found == entries_.end()) {
        record();
        return false;
    }
    const EntryDescriptor * descriptor = descriptorFor(key);
    if (descriptor != nullptr) {
        releasePageRefs(descriptor->pages);
    }
    entries_.erase(found);
    record();
    return true;
}

void PhysicalExpertCache::clear() {
    for (auto & item : entries_) {
        item.second.pin_count = 0;
    }
    while (!lru_.empty()) {
        evictOne();
    }
}

uint64_t PhysicalExpertCache::capacityBytes() const { return capacity_bytes_; }
uint64_t PhysicalExpertCache::residentBytes() const { return resident_bytes_; }
uint64_t PhysicalExpertCache::entries() const { return entries_.size(); }
uint64_t PhysicalExpertCache::hits() const { return hits_; }
uint64_t PhysicalExpertCache::misses() const { return misses_; }
uint64_t PhysicalExpertCache::bytesEvicted() const { return bytes_evicted_; }

PhysicalExpertCacheStats PhysicalExpertCache::stats() const {
    return {capacity_bytes_,
            resident_bytes_,
            static_cast<uint64_t>(entries_.size()),
            hits_,
            misses_,
            bytes_evicted_,
            io_threads_,
            io_worker_threads_created_,
            io_jobs_,
            io_wall_ms_,
            lookup_wall_ms_,
            eviction_wall_ms_};
}
