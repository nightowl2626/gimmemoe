#include "telemetry.h"

#include <sstream>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

MemoryTelemetry readMemoryTelemetry() {
    MemoryTelemetry mem;
#if defined(__unix__) || defined(__APPLE__)
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        mem.major_faults = usage.ru_majflt;
        mem.minor_faults = usage.ru_minflt;
        mem.rss_mb = static_cast<double>(usage.ru_maxrss) / 1024.0;
    }
#endif
    return mem;
}

std::string memoryTelemetryJson(const MemoryTelemetry & mem) {
    std::ostringstream out;
    out << "{\"rss_mb\":" << mem.rss_mb
        << ",\"major_faults\":" << mem.major_faults
        << ",\"minor_faults\":" << mem.minor_faults << "}";
    return out.str();
}
