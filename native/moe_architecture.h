#pragma once

#include "expert_index.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

enum class MoeModelFamily {
    Qwen,
    PhiMoe,
    Gemma4,
    OpenAiMoe,
    Glm4MoeLite,
    Unsupported,
};

struct GgufTensorView {
    std::string name;
    uint64_t file_offset = 0;
    uint64_t total_bytes = 0;
    std::vector<int64_t> dimensions;
};

struct ExpertTensorDescriptor {
    std::string name;
    uint64_t file_offset = 0;
    uint64_t total_bytes = 0;
    int layer = -1;
    int expert_count = 0;
    int expert_axis = -1;
    ExpertTensorKind kind = ExpertTensorKind::Gate;
    bool contiguous_expert_slices = false;
};

class MoeArchitectureAdapter {
public:
    virtual ~MoeArchitectureAdapter() = default;
    virtual MoeModelFamily family() const = 0;
    virtual std::optional<ExpertTensorDescriptor> describe(const GgufTensorView & tensor) const = 0;
    virtual std::vector<FileRange> rangesForExpert(const ExpertTensorDescriptor & tensor, int expert) const = 0;
};

MoeModelFamily moeFamilyFromArchitecture(const std::string & architecture);
std::unique_ptr<MoeArchitectureAdapter> createMoeArchitectureAdapter(MoeModelFamily family);
