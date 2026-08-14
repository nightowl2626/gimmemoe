#include "arm_info.h"

#include <algorithm>
#include <cctype>
#include <sstream>

#if defined(ARMMOE_WITH_LLAMA)
#include "llama.h"
#endif

ArmInfo detectArmInfo() {
    ArmInfo info;
#if defined(__aarch64__) || defined(_M_ARM64)
    info.architecture = "arm64";
    info.neon = true;
#else
    info.architecture = "non-arm64";
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    info.dotprod = true;
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
    info.i8mm = true;
#endif
#if defined(__ARM_FEATURE_SVE)
    info.sve = true;
#endif
#if defined(ARMMOE_WITH_LLAMA)
    info.llama_system_info = llama_print_system_info();
    std::string raw = info.llama_system_info;
    std::transform(raw.begin(), raw.end(), raw.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    info.neon = info.neon || raw.find("NEON = 1") != std::string::npos;
    info.dotprod = info.dotprod || raw.find("DOTPROD = 1") != std::string::npos;
    info.i8mm = info.i8mm || raw.find("MATMUL_INT8 = 1") != std::string::npos || raw.find("I8MM = 1") != std::string::npos;
    info.sve = info.sve || raw.find("SVE = 1") != std::string::npos;
    info.sve2 = info.sve2 || raw.find("SVE2 = 1") != std::string::npos;
    info.sme = info.sme || raw.find("SME = 1") != std::string::npos;
    info.sme2 = info.sme2 || raw.find("SME2 = 1") != std::string::npos;
#else
    info.llama_system_info = "llama.cpp not linked in scaffold build";
#endif
    return info;
}

std::string armInfoJson(const ArmInfo & info) {
    std::ostringstream out;
    out << "{\"event\":\"arm_info\",\"architecture\":\"" << info.architecture
        << "\",\"neon\":" << (info.neon ? "true" : "false")
        << ",\"dotprod\":" << (info.dotprod ? "true" : "false")
        << ",\"i8mm\":" << (info.i8mm ? "true" : "false")
        << ",\"sve\":" << (info.sve ? "true" : "false")
        << ",\"sme\":" << (info.sme ? "true" : "false")
        << ",\"raw_system_info\":\"" << info.llama_system_info << "\"}";
    return out.str();
}
