#include "expert_file_reader.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#endif

namespace {
struct DirectBuffer {
    ~DirectBuffer() {
        std::free(ptr);
    }

    bool ensure(size_t alignment, size_t bytes, bool & grew) {
        if (bytes <= capacity && ptr != nullptr) {
            grew = false;
            return true;
        }
        void * next = nullptr;
#if defined(__unix__) || defined(__APPLE__)
        if (::posix_memalign(&next, alignment, bytes) != 0) {
            return false;
        }
#else
        (void) alignment;
        next = std::malloc(bytes);
        if (next == nullptr) {
            return false;
        }
#endif
        std::free(ptr);
        ptr = next;
        capacity = bytes;
        grew = true;
        return true;
    }

    void * ptr = nullptr;
    size_t capacity = 0;
};

thread_local DirectBuffer direct_buffer;
}

ExpertFileReader::~ExpertFileReader() {
    close();
}

bool ExpertFileReader::open(const std::string & path) {
#if defined(__unix__) || defined(__APPLE__)
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        return false;
    }
    if (O_DIRECT != 0) {
        direct_fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    }
    return true;
#else
    (void) path;
    return false;
#endif
}

void ExpertFileReader::close() {
#if defined(__unix__) || defined(__APPLE__)
    if (direct_fd_ >= 0) {
        ::close(direct_fd_);
        direct_fd_ = -1;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
}

bool ExpertFileReader::readExact(uint64_t file_offset, size_t bytes, void * destination) {
    if (bytes == 0) {
        return true;
    }
    const auto start = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        stats_.requested_expert_bytes += bytes;
        ++stats_.expert_reads;
    }
    bool ok = false;
    if (direct_fd_ >= 0 && readExactFd(direct_fd_, file_offset, bytes, destination, true)) {
        ok = true;
    } else {
        ok = fd_ >= 0 && readExactFd(fd_, file_offset, bytes, destination, false);
    }
    const auto end = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        stats_.read_wall_ms += std::chrono::duration<double, std::milli>(end - start).count();
    }
    return ok;
}

bool ExpertFileReader::readExactFd(int fd, uint64_t file_offset, size_t bytes, void * destination, bool aligned) {
#if defined(__unix__) || defined(__APPLE__)
    if (!aligned) {
        char * out = static_cast<char *>(destination);
        size_t done = 0;
        while (done < bytes) {
            ssize_t n = ::pread(fd, out + done, bytes - done, static_cast<off_t>(file_offset + done));
            if (n <= 0) {
                return false;
            }
            done += static_cast<size_t>(n);
        }
        addActualBytes(bytes);
        return true;
    }

    const uint64_t start = (file_offset / alignment_) * alignment_;
    const uint64_t end = ((file_offset + bytes + alignment_ - 1) / alignment_) * alignment_;
    const size_t window = static_cast<size_t>(end - start);
    bool direct_buffer_grew = false;
    if (!direct_buffer.ensure(alignment_, window, direct_buffer_grew)) {
        return false;
    }
    if (direct_buffer_grew) {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        ++stats_.direct_buffer_allocations;
        stats_.direct_buffer_capacity_bytes = std::max<uint64_t>(stats_.direct_buffer_capacity_bytes, direct_buffer.capacity);
    }
    size_t done = 0;
    while (done < window) {
        ssize_t n = ::pread(fd, static_cast<char *>(direct_buffer.ptr) + done, window - done, static_cast<off_t>(start + done));
        if (n <= 0) {
            return false;
        }
        done += static_cast<size_t>(n);
    }
    std::memcpy(destination, static_cast<char *>(direct_buffer.ptr) + (file_offset - start), bytes);
    addActualBytes(window);
    return true;
#else
    (void) fd;
    (void) file_offset;
    (void) bytes;
    (void) destination;
    (void) aligned;
    return false;
#endif
}

void ExpertFileReader::addActualBytes(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    stats_.actual_file_bytes_read += bytes;
}

const ExpertFileReaderStats & ExpertFileReader::stats() const {
    return stats_;
}
