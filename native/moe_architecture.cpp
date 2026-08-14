#include "moe_architecture.h"

#include <regex>
#include <stdexcept>

namespace {
class QwenMoeAdapter final : public MoeArchitectureAdapter {
public:
    MoeModelFamily family() const override { return MoeModelFamily::Qwen; }

    std::optional<ExpertTensorDescriptor> describe(const GgufTensorView & tensor) const override {
        ParsedExpertTensor parsed;
        if (!parseQwenExpertTensorName(tensor.name, parsed)) {
            return std::nullopt;
        }
        if (tensor.dimensions.size() <= 2 || tensor.dimensions[2] <= 0) {
            throw std::invalid_argument("Qwen expert tensor has no positive expert dimension: " + tensor.name);
        }
        return ExpertTensorDescriptor{
            tensor.name,
            tensor.file_offset,
            tensor.total_bytes,
            parsed.layer,
            static_cast<int>(tensor.dimensions[2]),
            2,
            parsed.kind,
            true,
        };
    }

    std::vector<FileRange> rangesForExpert(const ExpertTensorDescriptor & tensor, int expert) const override {
        if (!tensor.contiguous_expert_slices || tensor.expert_count <= 0 ||
            expert < 0 || expert >= tensor.expert_count ||
            tensor.total_bytes % static_cast<uint64_t>(tensor.expert_count) != 0) {
            throw std::invalid_argument("Qwen expert tensor cannot be divided into contiguous expert slices: " + tensor.name);
        }
        const uint64_t bytes_per_expert = tensor.total_bytes / static_cast<uint64_t>(tensor.expert_count);
        return {{tensor.file_offset + static_cast<uint64_t>(expert) * bytes_per_expert, bytes_per_expert}};
    }
};

class PhiMoeAdapter final : public MoeArchitectureAdapter {
public:
    MoeModelFamily family() const override { return MoeModelFamily::PhiMoe; }

    std::optional<ExpertTensorDescriptor> describe(const GgufTensorView & tensor) const override {
        static const std::regex pattern(R"(^blk\.([0-9]+)\.ffn_(gate|up|down)_exps\.weight$)");
        std::smatch match;
        if (!std::regex_match(tensor.name, match, pattern)) {
            return std::nullopt;
        }
        if (tensor.dimensions.size() <= 2 || tensor.dimensions[2] <= 0) {
            throw std::invalid_argument("Phi MoE expert tensor has no positive expert dimension: " + tensor.name);
        }
        ExpertTensorKind kind = ExpertTensorKind::Gate;
        if (match[2].str() == "up") kind = ExpertTensorKind::Up;
        if (match[2].str() == "down") kind = ExpertTensorKind::Down;
        return ExpertTensorDescriptor{
            tensor.name,
            tensor.file_offset,
            tensor.total_bytes,
            std::stoi(match[1].str()),
            static_cast<int>(tensor.dimensions[2]),
            2,
            kind,
            true,
        };
    }

    std::vector<FileRange> rangesForExpert(const ExpertTensorDescriptor & tensor, int expert) const override {
        if (!tensor.contiguous_expert_slices || tensor.expert_count <= 0 ||
            expert < 0 || expert >= tensor.expert_count ||
            tensor.total_bytes % static_cast<uint64_t>(tensor.expert_count) != 0) {
            throw std::invalid_argument("Phi MoE expert tensor cannot be divided into contiguous expert slices: " + tensor.name);
        }
        const uint64_t bytes_per_expert = tensor.total_bytes / static_cast<uint64_t>(tensor.expert_count);
        return {{tensor.file_offset + static_cast<uint64_t>(expert) * bytes_per_expert, bytes_per_expert}};
    }
};

class Gemma4MoeAdapter final : public MoeArchitectureAdapter {
public:
    MoeModelFamily family() const override { return MoeModelFamily::Gemma4; }

    std::optional<ExpertTensorDescriptor> describe(const GgufTensorView & tensor) const override {
        static const std::regex pattern(R"(^blk\.([0-9]+)\.ffn_(gate_up|down)_exps\.weight$)");
        std::smatch match;
        if (!std::regex_match(tensor.name, match, pattern)) {
            return std::nullopt;
        }
        if (tensor.dimensions.size() <= 2 || tensor.dimensions[2] <= 0) {
            throw std::invalid_argument("Gemma 4 expert tensor has no positive expert dimension: " + tensor.name);
        }
        return ExpertTensorDescriptor{
            tensor.name,
            tensor.file_offset,
            tensor.total_bytes,
            std::stoi(match[1].str()),
            static_cast<int>(tensor.dimensions[2]),
            2,
            match[2].str() == "gate_up" ? ExpertTensorKind::GateUp : ExpertTensorKind::Down,
            true,
        };
    }

    std::vector<FileRange> rangesForExpert(const ExpertTensorDescriptor & tensor, int expert) const override {
        if (!tensor.contiguous_expert_slices || tensor.expert_count <= 0 ||
            expert < 0 || expert >= tensor.expert_count ||
            tensor.total_bytes % static_cast<uint64_t>(tensor.expert_count) != 0) {
            throw std::invalid_argument("Gemma 4 expert tensor cannot be divided into contiguous expert slices: " + tensor.name);
        }
        const uint64_t bytes_per_expert = tensor.total_bytes / static_cast<uint64_t>(tensor.expert_count);
        return {{tensor.file_offset + static_cast<uint64_t>(expert) * bytes_per_expert, bytes_per_expert}};
    }
};

class OpenAiMoeAdapter final : public MoeArchitectureAdapter {
public:
    MoeModelFamily family() const override { return MoeModelFamily::OpenAiMoe; }

    std::optional<ExpertTensorDescriptor> describe(const GgufTensorView & tensor) const override {
        static const std::regex pattern(R"(^blk\.([0-9]+)\.ffn_(gate|up|down)_exps\.weight$)");
        std::smatch match;
        if (!std::regex_match(tensor.name, match, pattern)) {
            return std::nullopt;
        }
        if (tensor.dimensions.size() <= 2 || tensor.dimensions[2] <= 0) {
            throw std::invalid_argument("gpt-oss expert tensor has no positive expert dimension: " + tensor.name);
        }
        ExpertTensorKind kind = ExpertTensorKind::Gate;
        if (match[2].str() == "up") kind = ExpertTensorKind::Up;
        if (match[2].str() == "down") kind = ExpertTensorKind::Down;
        return ExpertTensorDescriptor{
            tensor.name,
            tensor.file_offset,
            tensor.total_bytes,
            std::stoi(match[1].str()),
            static_cast<int>(tensor.dimensions[2]),
            2,
            kind,
            true,
        };
    }

    std::vector<FileRange> rangesForExpert(const ExpertTensorDescriptor & tensor, int expert) const override {
        if (!tensor.contiguous_expert_slices || tensor.expert_count <= 0 ||
            expert < 0 || expert >= tensor.expert_count ||
            tensor.total_bytes % static_cast<uint64_t>(tensor.expert_count) != 0) {
            throw std::invalid_argument("gpt-oss expert tensor cannot be divided into contiguous expert slices: " + tensor.name);
        }
        const uint64_t bytes_per_expert = tensor.total_bytes / static_cast<uint64_t>(tensor.expert_count);
        return {{tensor.file_offset + static_cast<uint64_t>(expert) * bytes_per_expert, bytes_per_expert}};
    }
};

class Deepseek2MoeAdapter final : public MoeArchitectureAdapter {
public:
    MoeModelFamily family() const override { return MoeModelFamily::Glm4MoeLite; }

    std::optional<ExpertTensorDescriptor> describe(const GgufTensorView & tensor) const override {
        // The published GLM-4.7-Flash GGUF is tagged deepseek2. Shared
        // tensors use the _shexp suffix and remain on the normal mmap path.
        static const std::regex pattern(R"(^blk\.([0-9]+)\.ffn_(gate|up|down)_exps\.weight$)");
        std::smatch match;
        if (!std::regex_match(tensor.name, match, pattern)) return std::nullopt;
        if (tensor.dimensions.size() <= 2 || tensor.dimensions[2] <= 0) {
            throw std::invalid_argument("DeepSeek2/GLM expert tensor has no positive expert dimension: " + tensor.name);
        }
        ExpertTensorKind kind = ExpertTensorKind::Gate;
        if (match[2].str() == "up") kind = ExpertTensorKind::Up;
        if (match[2].str() == "down") kind = ExpertTensorKind::Down;
        return ExpertTensorDescriptor{tensor.name, tensor.file_offset, tensor.total_bytes,
            std::stoi(match[1].str()), static_cast<int>(tensor.dimensions[2]), 2, kind, true};
    }

    std::vector<FileRange> rangesForExpert(const ExpertTensorDescriptor & tensor, int expert) const override {
        if (!tensor.contiguous_expert_slices || tensor.expert_count <= 0 ||
            expert < 0 || expert >= tensor.expert_count ||
            tensor.total_bytes % static_cast<uint64_t>(tensor.expert_count) != 0) {
            throw std::invalid_argument("DeepSeek2/GLM expert tensor cannot be divided into contiguous expert slices: " + tensor.name);
        }
        const uint64_t bytes_per_expert = tensor.total_bytes / static_cast<uint64_t>(tensor.expert_count);
        return {{tensor.file_offset + static_cast<uint64_t>(expert) * bytes_per_expert, bytes_per_expert}};
    }
};

class UnprovenMoeAdapter final : public MoeArchitectureAdapter {
public:
    explicit UnprovenMoeAdapter(MoeModelFamily family) : family_(family) {}

    MoeModelFamily family() const override { return family_; }

    std::optional<ExpertTensorDescriptor> describe(const GgufTensorView &) const override {
        // Non-Qwen layouts are deliberately fail-closed until real GGUF fixtures
        // prove their tensor names, axes, packing and byte ranges.
        return std::nullopt;
    }

    std::vector<FileRange> rangesForExpert(const ExpertTensorDescriptor &, int) const override {
        throw std::invalid_argument("expert layout is not proven for this MoE family");
    }

private:
    MoeModelFamily family_;
};
}

MoeModelFamily moeFamilyFromArchitecture(const std::string & architecture) {
    if (architecture == "qwen2moe" || architecture == "qwen3moe") return MoeModelFamily::Qwen;
    if (architecture == "phimoe") return MoeModelFamily::PhiMoe;
    if (architecture == "gemma4") return MoeModelFamily::Gemma4;
    if (architecture == "gpt-oss" || architecture == "openai-moe") return MoeModelFamily::OpenAiMoe;
    if (architecture == "glm4moe" || architecture == "glm4_moe_lite" || architecture == "deepseek2") return MoeModelFamily::Glm4MoeLite;
    return MoeModelFamily::Unsupported;
}

std::unique_ptr<MoeArchitectureAdapter> createMoeArchitectureAdapter(MoeModelFamily family) {
    switch (family) {
        case MoeModelFamily::Qwen: return std::make_unique<QwenMoeAdapter>();
        case MoeModelFamily::PhiMoe: return std::make_unique<PhiMoeAdapter>();
        case MoeModelFamily::Gemma4: return std::make_unique<Gemma4MoeAdapter>();
        case MoeModelFamily::OpenAiMoe: return std::make_unique<OpenAiMoeAdapter>();
        case MoeModelFamily::Glm4MoeLite:
            return std::make_unique<Deepseek2MoeAdapter>();
        case MoeModelFamily::Unsupported:
            return nullptr;
    }
    return nullptr;
}
