#include "expert_index.h"

#include <stdexcept>

static int require(bool condition) {
    return condition ? 0 : 1;
}

int main() {
    ParsedExpertTensor parsed;
    if (require(parseQwenExpertTensorName("blk.12.ffn_gate_exps.weight", parsed))) return 1;
    if (require(parsed.layer == 12)) return 1;
    if (require(parsed.kind == ExpertTensorKind::Gate)) return 1;
    if (require(parseQwenExpertTensorName("blk.3.ffn_up_exps.weight", parsed))) return 1;
    if (require(parsed.layer == 3)) return 1;
    if (require(parsed.kind == ExpertTensorKind::Up)) return 1;
    if (require(parseQwenExpertTensorName("blk.4.ffn_down_exps.weight", parsed))) return 1;
    if (require(parsed.layer == 4)) return 1;
    if (require(parsed.kind == ExpertTensorKind::Down)) return 1;
    if (require(parseQwenExpertTensorName("blk.5.ffn_gate_up_exps.weight", parsed))) return 1;
    if (require(parsed.layer == 5)) return 1;
    if (require(parsed.kind == ExpertTensorKind::GateUp)) return 1;
    if (require(!parseQwenExpertTensorName("blk.5.ffn_gate_inp.weight", parsed))) return 1;
    if (require(!parseQwenExpertTensorName("output.weight", parsed))) return 1;

    TensorMeta gate{"blk.0.ffn_gate_exps.weight", 1000, 400, 0, 4};
    FileRange r = expertSliceRange(gate, 2);
    if (require(r.offset == 1200)) return 1;
    if (require(r.length == 100)) return 1;

    auto index = buildSyntheticExpertIndex({gate, {"blk.0.ffn_down_exps.weight", 2000, 800, 0, 4}});
    ExpertKey key{0, 2};
    if (require(index.at(key).ranges.size() == 2)) return 1;
    if (require(index.at(key).total_bytes == 300)) return 1;

    bool threw = false;
    try {
        expertSliceRange({"bad", 0, 10, 0, 3}, 0);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    if (require(threw)) return 1;
    return 0;
}
