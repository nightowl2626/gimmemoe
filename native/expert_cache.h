#pragma once

#include "expert_index.h"

#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

struct CacheAccess {
    bool hit = false;
    std::vector<ExpertBundle> admitted;
    std::vector<ExpertBundle> evicted;
};

class ExpertCache {
public:
    explicit ExpertCache(uint64_t capacity_bytes);

    CacheAccess touch(const ExpertBundle & expert);
    void clear();

    uint64_t capacityBytes() const;
    uint64_t usedBytes() const;
    uint64_t hits() const;
    uint64_t misses() const;
    double hitRate() const;

private:
    struct Entry {
        ExpertBundle bundle;
        std::list<ExpertKey>::iterator lru_it;
    };

    uint64_t capacity_bytes_;
    uint64_t used_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    std::list<ExpertKey> lru_;
    std::unordered_map<ExpertKey, Entry, ExpertKeyHash> entries_;
};
