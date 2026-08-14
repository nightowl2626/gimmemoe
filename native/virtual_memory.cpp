#include "virtual_memory.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
struct Reservation {
    void * base = nullptr;
    size_t bytes = 0;
};

std::unordered_map<void *, Reservation> reservations;

uintptr_t pageStart(uintptr_t value, size_t page) {
    return value & ~(static_cast<uintptr_t>(page) - 1u);
}

uintptr_t pageEnd(uintptr_t value, size_t page) {
    return (value + page - 1u) & ~(static_cast<uintptr_t>(page) - 1u);
}
}

size_t pageSize() {
#if defined(__unix__) || defined(__APPLE__)
    long value = ::sysconf(_SC_PAGESIZE);
    return value > 0 ? static_cast<size_t>(value) : 4096u;
#else
    return 4096u;
#endif
}

void * reserveAddressSpace(size_t bytes) {
#if defined(__unix__) || defined(__APPLE__)
    if (bytes == 0) {
        return nullptr;
    }
    const size_t page = pageSize();
    const size_t total = bytes + 2 * page;
    void * ptr = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return nullptr;
    }
    if (::mprotect(ptr, total, PROT_NONE) != 0) {
        ::munmap(ptr, total);
        return nullptr;
    }
    void * usable = static_cast<char *>(ptr) + page;
    reservations[usable] = Reservation{ptr, total};
    return usable;
#else
    (void) bytes;
    return nullptr;
#endif
}

bool commitPages(void * addr, size_t bytes) {
#if defined(__unix__) || defined(__APPLE__)
    if (addr == nullptr || bytes == 0) {
        return false;
    }
    const size_t page = pageSize();
    const uintptr_t start = pageStart(reinterpret_cast<uintptr_t>(addr), page);
    const uintptr_t end = pageEnd(reinterpret_cast<uintptr_t>(addr) + bytes, page);
    void * remapped = ::mmap(reinterpret_cast<void *>(start), end - start, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (remapped != reinterpret_cast<void *>(start)) {
        return false;
    }
    volatile char * first = reinterpret_cast<volatile char *>(start);
    volatile char * last = reinterpret_cast<volatile char *>(end - 1);
    *first = 0;
    *last = 0;
    return true;
#else
    (void) addr;
    (void) bytes;
    return false;
#endif
}

bool releasePages(void * addr, size_t bytes) {
#if defined(__unix__) || defined(__APPLE__)
    if (addr == nullptr || bytes == 0) {
        return false;
    }
    const size_t page = pageSize();
    const uintptr_t start = pageStart(reinterpret_cast<uintptr_t>(addr), page);
    const uintptr_t end = pageEnd(reinterpret_cast<uintptr_t>(addr) + bytes, page);
    void * aligned = reinterpret_cast<void *>(start);
    const size_t len = end - start;
    ::madvise(aligned, len, MADV_DONTNEED);
    void * remapped = ::mmap(aligned, len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    return remapped == aligned;
#else
    (void) addr;
    (void) bytes;
    return false;
#endif
}

void releaseAddressSpace(void * addr, size_t bytes) {
#if defined(__unix__) || defined(__APPLE__)
    if (addr != nullptr && bytes != 0) {
        auto found = reservations.find(addr);
        if (found != reservations.end()) {
            ::munmap(found->second.base, found->second.bytes);
            reservations.erase(found);
        } else {
            ::munmap(addr, bytes);
        }
    }
#else
    (void) addr;
    (void) bytes;
#endif
}
