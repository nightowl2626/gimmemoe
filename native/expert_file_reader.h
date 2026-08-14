#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

struct ExpertFileReaderStats {
    uint64_t requested_expert_bytes = 0;
    uint64_t actual_file_bytes_read = 0;
    uint64_t expert_reads = 0;
    uint64_t direct_buffer_allocations = 0;
    uint64_t direct_buffer_capacity_bytes = 0;
    double read_wall_ms = 0.0;
};

class ExpertSliceReader {
public:
    virtual ~ExpertSliceReader() = default;
    virtual bool readExact(uint64_t file_offset, size_t bytes, void * destination) = 0;
};

class ExpertFileReader : public ExpertSliceReader {
public:
    ~ExpertFileReader();

    bool open(const std::string & path);
    void close();
    bool readExact(uint64_t file_offset, size_t bytes, void * destination) override;

    const ExpertFileReaderStats & stats() const;

private:
    bool readExactFd(int fd, uint64_t file_offset, size_t bytes, void * destination, bool aligned);
    void addActualBytes(uint64_t bytes);

    ExpertFileReaderStats stats_;
    std::mutex stats_mutex_;
    int fd_ = -1;
    int direct_fd_ = -1;
    size_t alignment_ = 4096;
};
