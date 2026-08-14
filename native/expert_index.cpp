#include "expert_index.h"
#include "moe_architecture.h"

#include <filesystem>
#include <regex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#if defined(ARMMOE_WITH_LLAMA)
#include "gguf.h"
#endif

#if defined(ARMMOE_WITH_LLAMA)
namespace {
std::vector<TensorMeta> loadGgufExpertTensors(const std::string & model_path) {
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = nullptr;
    gguf_context * ctx = gguf_init_from_file(model_path.c_str(), params);
    if (ctx == nullptr) {
        throw std::runtime_error("failed to open GGUF model metadata");
    }

    const int64_t architecture_key = gguf_find_key(ctx, "general.architecture");
    if (architecture_key < 0) {
        gguf_free(ctx);
        throw std::runtime_error("GGUF is missing general.architecture");
    }
    const char * architecture_value = gguf_get_val_str(ctx, architecture_key);
    const std::string architecture = architecture_value != nullptr ? architecture_value : "";
    const MoeModelFamily family = moeFamilyFromArchitecture(architecture);
    auto adapter = createMoeArchitectureAdapter(family);
    if (adapter == nullptr) {
        gguf_free(ctx);
        throw std::runtime_error("unsupported GGUF MoE architecture: " + architecture);
    }

    const uint64_t model_size = std::filesystem::file_size(model_path);
    const uint64_t data_offset = static_cast<uint64_t>(gguf_get_data_offset(ctx));
    std::vector<TensorMeta> tensors;
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        if (name == nullptr) continue;
        const int64_t * ne = gguf_get_tensor_ne(ctx, i);
        GgufTensorView view;
        view.name = name;
        view.file_offset = data_offset + static_cast<uint64_t>(gguf_get_tensor_offset(ctx, i));
        view.total_bytes = static_cast<uint64_t>(gguf_get_tensor_size(ctx, i));
        constexpr size_t ggml_max_dims = 4;
        view.dimensions.assign(ne, ne + ggml_max_dims);
        const auto descriptor = adapter->describe(view);
        if (!descriptor.has_value()) continue;
        if (!descriptor->contiguous_expert_slices || descriptor->expert_count <= 0 ||
            descriptor->expert_axis < 0 || descriptor->expert_axis >= static_cast<int>(view.dimensions.size()) ||
            descriptor->total_bytes == 0 ||
            descriptor->file_offset > model_size ||
            descriptor->total_bytes > model_size - descriptor->file_offset) {
            gguf_free(ctx);
            throw std::runtime_error("unsafe routed expert tensor range: " + descriptor->name);
        }
        TensorMeta meta;
        meta.name = descriptor->name;
        meta.file_offset = descriptor->file_offset;
        meta.total_bytes = descriptor->total_bytes;
        meta.layer = descriptor->layer;
        meta.expert_count = descriptor->expert_count;
        meta.kind = descriptor->kind;
        meta.expert_axis = descriptor->expert_axis;
        meta.contiguous_expert_slices = descriptor->contiguous_expert_slices;
        tensors.push_back(meta);
    }
    gguf_free(ctx);
    if (tensors.empty()) {
        throw std::runtime_error("no proven routed expert tensors found for GGUF architecture " + architecture);
    }
    return tensors;
}
}
#endif

size_t ExpertKeyHash::operator()(const ExpertKey & key) const {
    return (static_cast<size_t>(key.layer) << 32) ^ static_cast<unsigned>(key.expert);
}

bool parseQwenExpertTensorName(const std::string & name, ParsedExpertTensor & parsed) {
    static const std::regex pattern(R"(^blk\.([0-9]+)\.ffn_(gate|up|down|gate_up)_exps\.weight$)");
    std::smatch match;
    if (!std::regex_match(name, match, pattern)) {
        return false;
    }

    parsed.layer = std::stoi(match[1].str());
    const std::string kind = match[2].str();
    if (kind == "gate") {
        parsed.kind = ExpertTensorKind::Gate;
    } else if (kind == "up") {
        parsed.kind = ExpertTensorKind::Up;
    } else if (kind == "down") {
        parsed.kind = ExpertTensorKind::Down;
    } else {
        parsed.kind = ExpertTensorKind::GateUp;
    }
    return true;
}

FileRange expertSliceRange(const TensorMeta & tensor, int expert) {
    if (tensor.expert_count <= 0) {
        throw std::invalid_argument("expert_count must be positive");
    }
    if (expert < 0 || expert >= tensor.expert_count) {
        throw std::out_of_range("expert id outside tensor expert count");
    }
    if (!tensor.contiguous_expert_slices || tensor.total_bytes % static_cast<uint64_t>(tensor.expert_count) != 0) {
        throw std::invalid_argument("tensor bytes do not divide evenly by experts");
    }
    const uint64_t slice = tensor.total_bytes / static_cast<uint64_t>(tensor.expert_count);
    return {tensor.file_offset + static_cast<uint64_t>(expert) * slice, slice};
}

ExpertIndexMap buildSyntheticExpertIndex(const std::vector<TensorMeta> & tensors) {
    ExpertIndexMap index;
    int expected_experts = -1;
    for (const auto & tensor : tensors) {
        if (tensor.layer < 0) {
            throw std::invalid_argument("tensor layer must be set");
        }
        if (expected_experts < 0) {
            expected_experts = tensor.expert_count;
        } else if (expected_experts != tensor.expert_count) {
            throw std::invalid_argument("all MoE tensors must expose the same expert count");
        }
        for (int expert = 0; expert < tensor.expert_count; ++expert) {
            ExpertKey key{tensor.layer, expert};
            auto & bundle = index[key];
            bundle.key = key;
            FileRange range = expertSliceRange(tensor, expert);
            bundle.ranges.push_back(range);
            bundle.total_bytes += range.length;
        }
    }
    return index;
}

ExpertIndexMap buildGgufExpertIndex(const std::string & model_path) {
#if !defined(ARMMOE_WITH_LLAMA)
    (void) model_path;
    throw std::runtime_error("GGUF expert indexing requires -DARMMOE_WITH_LLAMA=ON");
#else
    std::vector<TensorMeta> tensors = loadGgufExpertTensors(model_path);
    int expected_expert_count = -1;
    for (const auto & meta : tensors) {
        if (expected_expert_count < 0) expected_expert_count = meta.expert_count;
        else if (expected_expert_count != meta.expert_count) {
            throw std::runtime_error("inconsistent routed expert counts in GGUF");
        }
    }
    return buildSyntheticExpertIndex(tensors);
#endif
}

std::vector<TensorMeta> listGgufExpertTensors(const std::string & model_path) {
#if !defined(ARMMOE_WITH_LLAMA)
    (void) model_path;
    throw std::runtime_error("GGUF expert tensor metadata requires -DARMMOE_WITH_LLAMA=ON");
#else
    return loadGgufExpertTensors(model_path);
#endif
}

ExpertWorkingSetEstimate estimateGgufTokenExpertWorkingSet(const std::string & model_path) {
#if !defined(ARMMOE_WITH_LLAMA)
    (void) model_path;
    return {};
#else
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = nullptr;
    gguf_context * ctx = gguf_init_from_file(model_path.c_str(), params);
    if (ctx == nullptr) throw std::runtime_error("failed to open GGUF model metadata");

    int experts_per_token = 0;
    const int64_t n_kv = gguf_get_n_kv(ctx);
    for (int64_t i = 0; i < n_kv; ++i) {
        const char * key = gguf_get_key(ctx, i);
        if (key == nullptr) {
            continue;
        }
        const std::string name(key);
        if (name.size() >= 18 && name.compare(name.size() - 18, 18, ".expert_used_count") == 0) {
            const gguf_type type = gguf_get_kv_type(ctx, i);
            if (type == GGUF_TYPE_UINT32) {
                experts_per_token = static_cast<int>(gguf_get_val_u32(ctx, i));
                break;
            }
            if (type == GGUF_TYPE_INT32) {
                experts_per_token = static_cast<int>(gguf_get_val_i32(ctx, i));
                break;
            }
        }
    }

    gguf_free(ctx);
    const std::vector<TensorMeta> tensors = loadGgufExpertTensors(model_path);
    std::unordered_set<int> layers;
    std::unordered_map<int, uint64_t> bytes_by_layer;
    for (const auto & tensor : tensors) {
        if (tensor.total_bytes % static_cast<uint64_t>(tensor.expert_count) != 0) {
            throw std::runtime_error("expert tensor bytes do not divide evenly by experts: " + tensor.name);
        }
        layers.insert(tensor.layer);
        bytes_by_layer[tensor.layer] += tensor.total_bytes / static_cast<uint64_t>(tensor.expert_count);
    }

    ExpertWorkingSetEstimate estimate;
    estimate.experts_per_token = experts_per_token;
    estimate.layer_count = static_cast<int>(layers.size());
    if (experts_per_token <= 0 || bytes_by_layer.empty()) {
        return estimate;
    }
    for (const auto & item : bytes_by_layer) {
        estimate.token_expert_working_set_bytes += item.second * static_cast<uint64_t>(experts_per_token);
    }
    estimate.bytes_per_expert = bytes_by_layer.begin()->second;
    estimate.available = estimate.token_expert_working_set_bytes > 0;
    return estimate;
#endif
}
