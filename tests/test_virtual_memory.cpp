#include "virtual_memory.h"

#include <cstdlib>

void require(bool condition) {
    if (!condition) {
        std::abort();
    }
}

int main() {
    const size_t page = pageSize();
    void * region = reserveAddressSpace(page * 2);
    require(region != nullptr);
    char * bytes = static_cast<char *>(region) + page;
    require(commitPages(bytes, page));
    bytes[0] = 0x5a;
    bytes[page - 1] = 0x5a;
    require(releasePages(bytes, page));
    require(commitPages(bytes, page));
    bytes[0] = static_cast<char>(0xa5);
    bytes[page - 1] = static_cast<char>(0xa5);
    releaseAddressSpace(region, page * 2);
    return 0;
}
