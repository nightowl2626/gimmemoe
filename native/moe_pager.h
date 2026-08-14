#pragma once

#include "expert_index.h"

#include <cstdint>
#include <string>

struct PagerStats {
    uint64_t expert_miss_bytes_requested = 0;
    uint64_t expert_bytes_prefetched = 0;
    uint64_t expert_bytes_evicted = 0;
};

class MoePager {
public:
    bool openModel(const std::string & path);
    void close();
    bool prefetch(const ExpertBundle & expert);
    bool evict(const ExpertBundle & expert);
    const PagerStats & stats() const;

private:
    PagerStats stats_;
    int fd_ = -1;
    void * mapping_ = nullptr;
    uint64_t mapping_size_ = 0;
};
