#include "arm_dotbench.h"

#include <string>

int main() {
    const std::string json = runArmDotBenchJson();
    if (json.find("\"event\":\"arm_bench\"") == std::string::npos) {
        return 1;
    }
    if (json.find("\"shape\":\"2048->768 + 768->2048\"") == std::string::npos) {
        return 1;
    }
    if (json.find("\"scalar_ms\":0,\"") != std::string::npos) {
        return 1;
    }
    if (json.find("\"arm_ms\":0,\"") != std::string::npos) {
        return 1;
    }
    if (json.find("\"kernel\":\"pending_neon_dotprod\"") != std::string::npos) {
        return 1;
    }
    return 0;
}
