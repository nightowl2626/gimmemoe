#include "expert_cache.h"

ExpertCache::ExpertCache(uint64_t capacity_bytes) : capacity_bytes_(capacity_bytes) {}

CacheAccess ExpertCache::touch(const ExpertBundle & expert) {
    CacheAccess access;
    auto found = entries_.find(expert.key);
    if (found != entries_.end()) {
        ++hits_;
        access.hit = true;
        lru_.erase(found->second.lru_it);
        lru_.push_front(expert.key);
        found->second.lru_it = lru_.begin();
        return access;
    }

    ++misses_;
    access.admitted.push_back(expert);
    lru_.push_front(expert.key);
    entries_[expert.key] = Entry{expert, lru_.begin()};
    used_bytes_ += expert.total_bytes;

    while (used_bytes_ > capacity_bytes_ && !lru_.empty()) {
        ExpertKey victim_key = lru_.back();
        auto victim = entries_.find(victim_key);
        if (victim == entries_.end()) {
            lru_.pop_back();
            continue;
        }
        access.evicted.push_back(victim->second.bundle);
        used_bytes_ -= victim->second.bundle.total_bytes;
        lru_.pop_back();
        entries_.erase(victim);
    }
    return access;
}

void ExpertCache::clear() {
    used_bytes_ = 0;
    hits_ = 0;
    misses_ = 0;
    lru_.clear();
    entries_.clear();
}

uint64_t ExpertCache::capacityBytes() const { return capacity_bytes_; }
uint64_t ExpertCache::usedBytes() const { return used_bytes_; }
uint64_t ExpertCache::hits() const { return hits_; }
uint64_t ExpertCache::misses() const { return misses_; }

double ExpertCache::hitRate() const {
    const uint64_t total = hits_ + misses_;
    return total == 0 ? 0.0 : static_cast<double>(hits_) / static_cast<double>(total);
}
