#include "moe_architecture.h"

#include <iostream>

static int require(bool condition, const char * message) {
    if (!condition) std::cerr << message << "\n";
    return condition ? 0 : 1;
}

int main() {
    if (require(moeFamilyFromArchitecture("qwen3moe") == MoeModelFamily::Qwen, "qwen family")) return 1;
    if (require(moeFamilyFromArchitecture("qwen2moe") == MoeModelFamily::Qwen, "qwen2 family")) return 1;
    if (require(moeFamilyFromArchitecture("phimoe") == MoeModelFamily::PhiMoe, "phi family")) return 1;
    if (require(moeFamilyFromArchitecture("gemma4") == MoeModelFamily::Gemma4, "gemma family")) return 1;
    if (require(moeFamilyFromArchitecture("openai-moe") == MoeModelFamily::OpenAiMoe, "openai family")) return 1;
    if (require(moeFamilyFromArchitecture("gpt-oss") == MoeModelFamily::OpenAiMoe, "gpt-oss family")) return 1;
    if (require(moeFamilyFromArchitecture("glm4moe") == MoeModelFamily::Glm4MoeLite, "glm family")) return 1;
    if (require(moeFamilyFromArchitecture("glm4_moe_lite") == MoeModelFamily::Glm4MoeLite, "glm lite family")) return 1;
    if (require(moeFamilyFromArchitecture("deepseek2") == MoeModelFamily::Glm4MoeLite, "deepseek2 GLM family")) return 1;
    if (require(moeFamilyFromArchitecture("unknown") == MoeModelFamily::Unsupported, "unsupported family")) return 1;

    auto qwen = createMoeArchitectureAdapter(MoeModelFamily::Qwen);
    if (require(qwen != nullptr, "qwen adapter")) return 1;
    GgufTensorView view{
        "blk.3.ffn_up_exps.weight",
        1000,
        800,
        {64, 128, 4},
    };
    const auto descriptor = qwen->describe(view);
    if (require(descriptor.has_value(), "qwen descriptor")) return 1;
    if (require(descriptor->layer == 3 && descriptor->expert_count == 4 && descriptor->expert_axis == 2, "qwen descriptor fields")) return 1;
    const auto ranges = qwen->rangesForExpert(*descriptor, 2);
    if (require(ranges.size() == 1 && ranges[0].offset == 1400 && ranges[0].length == 200, "qwen range")) return 1;

    auto phi = createMoeArchitectureAdapter(MoeModelFamily::PhiMoe);
    if (require(phi != nullptr, "phi adapter registry")) return 1;
    GgufTensorView phi_view{
        "blk.31.ffn_down_exps.weight",
        4854455552ull,
        66846208ull,
        {960, 4096, 16, 1},
    };
    const auto phi_descriptor = phi->describe(phi_view);
    if (require(phi_descriptor.has_value(), "phi descriptor")) return 1;
    if (require(phi_descriptor->layer == 31 && phi_descriptor->expert_count == 16 &&
                phi_descriptor->expert_axis == 2 && phi_descriptor->kind == ExpertTensorKind::Down,
                "phi descriptor fields")) return 1;
    const auto phi_ranges = phi->rangesForExpert(*phi_descriptor, 15);
    if (require(phi_ranges.size() == 1 && phi_ranges[0].offset == 4917123872ull &&
                phi_ranges[0].length == 4177888ull, "phi range")) return 1;

    auto gemma = createMoeArchitectureAdapter(MoeModelFamily::Gemma4);
    if (require(gemma != nullptr, "gemma adapter registry")) return 1;
    GgufTensorView gemma_gate_up{
        "blk.0.ffn_gate_up_exps.weight",
        775924224ull,
        285474816ull,
        {2816, 1408, 128, 1},
    };
    const auto gemma_descriptor = gemma->describe(gemma_gate_up);
    if (require(gemma_descriptor.has_value(), "gemma fused descriptor")) return 1;
    if (require(gemma_descriptor->layer == 0 && gemma_descriptor->expert_count == 128 &&
                gemma_descriptor->expert_axis == 2 && gemma_descriptor->kind == ExpertTensorKind::GateUp,
                "gemma fused fields")) return 1;
    const auto gemma_ranges = gemma->rangesForExpert(*gemma_descriptor, 127);
    if (require(gemma_ranges.size() == 1 && gemma_ranges[0].offset == 1059168768ull &&
                gemma_ranges[0].length == 2230272ull, "gemma fused range")) return 1;

    GgufTensorView gemma_down{
        "blk.29.ffn_down_exps.weight",
        13987115936ull,
        142737408ull,
        {704, 2816, 128, 1},
    };
    const auto gemma_down_descriptor = gemma->describe(gemma_down);
    if (require(gemma_down_descriptor.has_value() && gemma_down_descriptor->kind == ExpertTensorKind::Down,
                "gemma down descriptor")) return 1;

    auto gpt_oss = createMoeArchitectureAdapter(MoeModelFamily::OpenAiMoe);
    if (require(gpt_oss != nullptr, "gpt-oss adapter registry")) return 1;
    GgufTensorView gpt_gate{
        "blk.0.ffn_gate_exps.weight",
        1400656896ull,
        141004800ull,
        {2880, 2880, 32, 1},
    };
    const auto gpt_descriptor = gpt_oss->describe(gpt_gate);
    if (require(gpt_descriptor.has_value(), "gpt-oss descriptor")) return 1;
    if (require(gpt_descriptor->layer == 0 && gpt_descriptor->expert_count == 32 &&
                gpt_descriptor->expert_axis == 2 && gpt_descriptor->kind == ExpertTensorKind::Gate,
                "gpt-oss descriptor fields")) return 1;
    const auto gpt_ranges = gpt_oss->rangesForExpert(*gpt_descriptor, 31);
    if (require(gpt_ranges.size() == 1 && gpt_ranges[0].offset == 1537255296ull &&
                gpt_ranges[0].length == 4406400ull, "gpt-oss range")) return 1;

    auto glm = createMoeArchitectureAdapter(MoeModelFamily::Glm4MoeLite);
    if (require(glm != nullptr, "GLM adapter registry")) return 1;
    GgufTensorView glm_gate{
        "blk.1.ffn_gate_exps.weight",
        750455040ull,
        113225728ull,
        {2048, 1536, 64, 1},
    };
    const auto glm_descriptor = glm->describe(glm_gate);
    if (require(glm_descriptor.has_value(), "GLM routed descriptor")) return 1;
    if (require(glm_descriptor->layer == 1 && glm_descriptor->expert_count == 64 &&
                glm_descriptor->expert_axis == 2 && glm_descriptor->kind == ExpertTensorKind::Gate,
                "GLM routed descriptor fields")) return 1;
    const auto glm_ranges = glm->rangesForExpert(*glm_descriptor, 63);
    if (require(glm_ranges.size() == 1 && glm_ranges[0].offset == 861911616ull &&
                glm_ranges[0].length == 1769152ull, "GLM routed range")) return 1;

    GgufTensorView glm_shared{
        "blk.1.ffn_gate_shexp.weight",
        864225536ull,
        12582912ull,
        {2048, 1536, 1, 1},
    };
    if (require(!glm->describe(glm_shared).has_value(), "GLM shared expert remains dense")) return 1;
    return 0;
}
