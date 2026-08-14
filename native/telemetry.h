#pragma once

#include <cstdint>
#include <string>

struct MemoryTelemetry {
    double rss_mb = 0.0;
    long major_faults = 0;
    long minor_faults = 0;
};

MemoryTelemetry readMemoryTelemetry();
std::string memoryTelemetryJson(const MemoryTelemetry & mem);
