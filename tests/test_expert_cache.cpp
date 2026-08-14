#include "expert_cache.h"

static ExpertBundle bundle(int layer, int expert, uint64_t bytes) {
    ExpertBundle b;
    b.key = {layer, expert};
    b.total_bytes = bytes;
    b.ranges.push_back({static_cast<uint64_t>(layer * 1000 + expert * 100), bytes});
    return b;
}

static int require(bool condition) {
    return condition ? 0 : 1;
}

int main() {
    ExpertCache cache(100);
    auto a = bundle(0, 1, 40);
    auto b = bundle(0, 2, 40);
    auto c = bundle(1, 1, 40);

    if (require(!cache.touch(a).hit)) return 1;
    if (require(cache.touch(a).hit)) return 1;
    if (require(cache.hits() == 1)) return 1;
    if (require(cache.misses() == 1)) return 1;
    if (require(!cache.touch(b).hit)) return 1;
    auto c_access = cache.touch(c);
    if (require(!c_access.hit)) return 1;
    if (require(c_access.evicted.size() == 1)) return 1;
    if (require(c_access.evicted[0].key.layer == 0)) return 1;
    if (require(c_access.evicted[0].key.expert == 1)) return 1;
    if (require(cache.usedBytes() <= cache.capacityBytes())) return 1;

    ExpertCache layers(100);
    if (require(!layers.touch(bundle(0, 7, 40)).hit)) return 1;
    if (require(!layers.touch(bundle(1, 7, 40)).hit)) return 1;
    if (require(layers.usedBytes() == 80)) return 1;
    return 0;
}
