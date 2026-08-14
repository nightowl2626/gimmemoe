#include "runtime.h"

#include <string>

static int require(bool condition) {
    return condition ? 0 : 1;
}

int main() {
    const std::string json = moeTelemetryJson(
        512ull * 1024ull * 1024ull,
        1024ull * 1024ull * 1024ull,
        0.625,
        128ull * 1024ull * 1024ull);

    if (require(json.find("\"cache_used_mb\":512") != std::string::npos)) return 1;
    if (require(json.find("\"cache_capacity_mb\":1024") != std::string::npos)) return 1;
    if (require(json.find("\"cache_hit_rate\":0.625") != std::string::npos)) return 1;
    if (require(json.find("\"miss_bytes_requested_mb_per_token\":128") != std::string::npos)) return 1;
    return 0;
}
