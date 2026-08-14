#include "moe_pager.h"

#include <algorithm>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

bool MoePager::openModel(const std::string & path) {
#if defined(__unix__) || defined(__APPLE__)
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        return false;
    }
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
        close();
        return false;
    }
    mapping_size_ = static_cast<uint64_t>(st.st_size);
    mapping_ = ::mmap(nullptr, static_cast<size_t>(mapping_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapping_ == MAP_FAILED) {
        mapping_ = nullptr;
        close();
        return false;
    }
    return true;
#else
    (void) path;
    return true;
#endif
}

void MoePager::close() {
#if defined(__unix__) || defined(__APPLE__)
    if (mapping_ != nullptr) {
        ::munmap(mapping_, static_cast<size_t>(mapping_size_));
        mapping_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    mapping_size_ = 0;
#endif
}

bool MoePager::prefetch(const ExpertBundle & expert) {
    stats_.expert_miss_bytes_requested += expert.total_bytes;
#if defined(__unix__) || defined(__APPLE__)
    if (mapping_ != nullptr) {
        for (const auto & range : expert.ranges) {
            const uint64_t page = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
            const uint64_t start = (range.offset / page) * page;
            const uint64_t end = std::min(mapping_size_, ((range.offset + range.length + page - 1) / page) * page);
            if (end > start) {
                ::madvise(static_cast<char *>(mapping_) + start, static_cast<size_t>(end - start), MADV_WILLNEED);
            }
        }
    }
#endif
    stats_.expert_bytes_prefetched += expert.total_bytes;
    return true;
}

bool MoePager::evict(const ExpertBundle & expert) {
#if defined(__unix__) || defined(__APPLE__)
    if (mapping_ != nullptr) {
        for (const auto & range : expert.ranges) {
            const uint64_t page = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
            const uint64_t start = (range.offset / page) * page;
            const uint64_t end = std::min(mapping_size_, ((range.offset + range.length + page - 1) / page) * page);
            if (end > start) {
                ::madvise(static_cast<char *>(mapping_) + start, static_cast<size_t>(end - start), MADV_DONTNEED);
            }
        }
    }
#endif
    stats_.expert_bytes_evicted += expert.total_bytes;
    return true;
}

const PagerStats & MoePager::stats() const {
    return stats_;
}
