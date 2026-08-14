#pragma once

#include <string>

struct ArmInfo {
    std::string architecture;
    std::string llama_system_info;
    bool neon = false;
    bool dotprod = false;
    bool i8mm = false;
    bool sve = false;
    bool sve2 = false;
    bool sme = false;
    bool sme2 = false;
};

ArmInfo detectArmInfo();
std::string armInfoJson(const ArmInfo & info);
