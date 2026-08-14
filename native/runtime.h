#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ChatMessageOption {
    std::string role;
    std::string content;
};

struct RuntimeOptions {
    std::string model_path;
    std::string prompt = "Hello";
    int tokens = 16;
    int context = 256;
    int threads = 4;
    uint64_t expert_cache_mb = 2048;
    bool stream = false;
    bool stream_advisory = false;
    bool json_telemetry = false;
    bool arm_info = false;
    bool arm_bench = false;
    bool dump_experts = false;
    bool chat_session = false;
    std::vector<ChatMessageOption> chat_messages;
};

RuntimeOptions parseRuntimeOptions(const std::vector<std::string> & args);
std::string moeTelemetryJson(uint64_t cache_used_bytes, uint64_t cache_capacity_bytes, double cache_hit_rate, uint64_t miss_bytes_requested_per_token);
int runArmMoeCli(const std::vector<std::string> & args);
