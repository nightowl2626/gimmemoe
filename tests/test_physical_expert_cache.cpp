#include "physical_expert_cache.h"

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

void requireAt(bool condition, int line) {
    if (!condition) {
        std::fprintf(stderr, "require failed at line %d\n", line);
        std::abort();
    }
}

#define require(condition) requireAt((condition), __LINE__)

struct FakeReader : ExpertSliceReader {
    std::unordered_map<uint64_t, int> reads;
    std::mutex mutex;

    bool readExact(uint64_t file_offset, size_t bytes, void * destination) override {
        std::lock_guard<std::mutex> lock(mutex);
        ++reads[file_offset];
        std::memset(destination, static_cast<int>(file_offset & 0xff), bytes);
        return true;
    }
};

int main() {
    const size_t page = pageSize();
    void * gate = reserveAddressSpace(page * 4);
    void * up = reserveAddressSpace(page * 4);
    void * down = reserveAddressSpace(page * 4);
    require(gate != nullptr && up != nullptr && down != nullptr);

    std::vector<ExpertProjection> projections{
        {nullptr, ExpertKey{0, 0}, ProjectionKind::Gate, 1000, page, 4, gate, nullptr},
        {nullptr, ExpertKey{0, 0}, ProjectionKind::Up, 2000, page, 4, up, nullptr},
        {nullptr, ExpertKey{0, 0}, ProjectionKind::Down, 3000, page, 4, down, nullptr},
    };

    FakeReader reader;
    PhysicalExpertCache cache(page * 6, projections, reader);
    require(cache.ensureResident({0, 1}));
    require(cache.misses() == 1);
    require(cache.hits() == 0);
    require(cache.residentBytes() == page * 3);
    require(reader.reads[1000 + page] == 1);
    require(reader.reads[2000 + page] == 1);
    require(reader.reads[3000 + page] == 1);

    require(cache.ensureResident({0, 1}));
    require(cache.hits() == 1);
    require(cache.misses() == 1);
    require(reader.reads[1000 + page] == 1);

    require(cache.ensureResident({0, 2}));
    require(cache.residentBytes() == page * 6);
    require(cache.ensureResident({0, 3}));
    require(cache.residentBytes() == page * 6);
    require(cache.entries() == 2);
    require(cache.bytesEvicted() >= page * 3);

    PhysicalExpertCache batch_cache(page * 9, projections, reader);
    require(batch_cache.ensureResidentBatch({ExpertKey{0, 0}, ExpertKey{0, 1}, ExpertKey{0, 1}}));
    require(batch_cache.misses() == 2);
    require(batch_cache.hits() == 0);
    require(batch_cache.residentBytes() == page * 6);
    require(batch_cache.stats().io_threads == 4);
    require(batch_cache.stats().io_worker_threads_created == 4);
    require(batch_cache.stats().io_jobs == 6);
    require(batch_cache.ensureResidentBatch({ExpertKey{0, 0}, ExpertKey{0, 1}}));
    require(batch_cache.hits() == 2);
    require(batch_cache.misses() == 2);
    require(batch_cache.stats().io_worker_threads_created == 4);

    batch_cache.clear();
    cache.clear();
    releaseAddressSpace(gate, page * 4);
    releaseAddressSpace(up, page * 4);
    releaseAddressSpace(down, page * 4);
    return 0;
}
