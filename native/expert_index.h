#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct FileRange {
    uint64_t offset = 0;
    uint64_t length = 0;
};

struct ExpertKey {
    int layer = 0;
    int expert = 0;

    bool operator==(const ExpertKey & other) const {
        return layer == other.layer && expert == other.expert;
    }
};

struct ExpertKeyHash {
    size_t operator()(const ExpertKey & key) const;
};

struct ExpertBundle {
    ExpertKey key;
    std::vector<FileRange> ranges;
    uint64_t total_bytes = 0;
};

enum class ExpertTensorKind {
    Gate,
    Up,
    Down,
    GateUp,
};

struct TensorMeta {
    std::string name;
    uint64_t file_offset = 0;
    uint64_t total_bytes = 0;
    int layer = -1;
    int expert_count = 0;
    ExpertTensorKind kind = ExpertTensorKind::Gate;
    int expert_axis = 2;
    bool contiguous_expert_slices = true;
};

struct ParsedExpertTensor {
    int layer = -1;
    ExpertTensorKind kind = ExpertTensorKind::Gate;
};

struct ExpertWorkingSetEstimate {
    uint64_t token_expert_working_set_bytes = 0;
    uint64_t bytes_per_expert = 0;
    int layer_count = 0;
    int experts_per_token = 0;
    bool available = false;
};

using ExpertIndexMap = std::unordered_map<ExpertKey, ExpertBundle, ExpertKeyHash>;

bool parseQwenExpertTensorName(const std::string & name, ParsedExpertTensor & parsed);
ExpertIndexMap buildSyntheticExpertIndex(const std::vector<TensorMeta> & tensors);
FileRange expertSliceRange(const TensorMeta & tensor, int expert);
std::vector<TensorMeta> listGgufExpertTensors(const std::string & model_path);
ExpertWorkingSetEstimate estimateGgufTokenExpertWorkingSet(const std::string & model_path);
ExpertIndexMap buildGgufExpertIndex(const std::string & model_path);
