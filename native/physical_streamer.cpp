#include "physical_streamer.h"

#include "expert_index.h"

#include <sstream>
#include <unordered_map>

#if defined(ARMMOE_WITH_LLAMA)
#include "ggml.h"
#include "llama.h"
#include "llama-model.h"
#endif

namespace {
ProjectionKind toProjectionKind(ExpertTensorKind kind) {
    switch (kind) {
        case ExpertTensorKind::Gate: return ProjectionKind::Gate;
        case ExpertTensorKind::Up: return ProjectionKind::Up;
        case ExpertTensorKind::Down: return ProjectionKind::Down;
        case ExpertTensorKind::GateUp: return ProjectionKind::GateUp;
    }
    return ProjectionKind::Gate;
}

std::string projectionName(ProjectionKind kind) {
    switch (kind) {
        case ProjectionKind::Gate: return "gate";
        case ProjectionKind::Up: return "up";
        case ProjectionKind::Down: return "down";
        case ProjectionKind::GateUp: return "gate_up";
    }
    return "unknown";
}
}

PhysicalExpertStreamer::~PhysicalExpertStreamer() {
    shutdown();
}

bool PhysicalExpertStreamer::initialize(llama_model * model, const std::string & model_path, uint64_t cache_capacity_bytes, std::string & error) {
#if !defined(ARMMOE_WITH_LLAMA)
    (void) model;
    (void) model_path;
    (void) cache_capacity_bytes;
    error = "physical expert streaming requires -DARMMOE_WITH_LLAMA=ON";
    return false;
#else
    shutdown();
    if (model == nullptr) {
        error = "llama model is null";
        return false;
    }

    std::unordered_map<std::string, ggml_tensor *> live;
    for (const auto & item : llama_internal_get_tensor_map(model)) {
        live.emplace(item.first, item.second);
    }

    std::vector<TensorMeta> metas;
    try {
        metas = listGgufExpertTensors(model_path);
        working_set_ = estimateGgufTokenExpertWorkingSet(model_path);
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
    if (metas.empty()) {
        error = "no routed expert tensors found in GGUF";
        return false;
    }

    for (const auto & meta : metas) {
        auto found = live.find(meta.name);
        if (found == live.end() || found->second == nullptr) {
            error = "live llama tensor not found for " + meta.name;
            return false;
        }
        ggml_tensor * tensor = found->second;
        if (tensor->data == nullptr) {
            error = "live llama tensor has null data for " + meta.name;
            return false;
        }
        const size_t tensor_bytes = ggml_nbytes(tensor);
        if (meta.expert_count <= 0 || tensor_bytes != meta.total_bytes || tensor_bytes % static_cast<size_t>(meta.expert_count) != 0) {
            std::ostringstream out;
            out << "unsupported expert tensor layout for " << meta.name
                << " tensor_bytes=" << tensor_bytes
                << " gguf_bytes=" << meta.total_bytes
                << " experts=" << meta.expert_count;
            error = out.str();
            return false;
        }

        void * stream_base = reserveAddressSpace(tensor_bytes);
        if (stream_base == nullptr) {
            error = "failed to reserve virtual expert tensor address space for " + meta.name;
            return false;
        }

        ExpertProjection projection;
        projection.tensor = tensor;
        projection.key_base = ExpertKey{meta.layer, 0};
        projection.kind = toProjectionKind(meta.kind);
        projection.file_offset = meta.file_offset;
        projection.bytes_per_expert = tensor_bytes / static_cast<size_t>(meta.expert_count);
        projection.expert_count = meta.expert_count;
        projection.stream_base = stream_base;
        projection.original_data = tensor->data;
        projections_.push_back(projection);

        rebinds_.push_back(RebindRecord{meta.layer, projection.kind, tensor->data, stream_base, tensor_bytes});
        tensor->data = stream_base;
    }

    if (projections_.empty()) {
        error = "expert tensor rebound count is zero";
        return false;
    }

    reader_ = std::make_unique<ExpertFileReader>();
    if (!reader_->open(model_path)) {
        error = "failed to open model for physical expert reads";
        return false;
    }
    cache_ = std::make_unique<PhysicalExpertCache>(cache_capacity_bytes, projections_, *reader_);
    return true;
#endif
}

bool PhysicalExpertStreamer::ensureResident(const ExpertKey & key) {
    return cache_ != nullptr && cache_->ensureResident(key);
}

bool PhysicalExpertStreamer::ensureResidentBatch(const std::vector<ExpertKey> & keys) {
    return cache_ != nullptr && cache_->ensureResidentBatch(keys);
}

bool PhysicalExpertStreamer::pinResident(const ExpertKey & key) {
    return cache_ != nullptr && cache_->pin(key);
}

bool PhysicalExpertStreamer::pinResidentBatch(const std::vector<ExpertKey> & keys) {
    return cache_ != nullptr && cache_->pinBatch(keys);
}

void PhysicalExpertStreamer::unpin(const ExpertKey & key) {
    if (cache_ != nullptr) {
        cache_->unpin(key);
    }
}

void PhysicalExpertStreamer::shutdown() {
    if (cache_ != nullptr) {
        cache_->clear();
        cache_.reset();
    }
    if (reader_ != nullptr) {
        reader_->close();
        reader_.reset();
    }
    for (auto & projection : projections_) {
#if defined(ARMMOE_WITH_LLAMA)
        if (projection.tensor != nullptr) {
            projection.tensor->data = projection.original_data;
        }
#endif
        releaseAddressSpace(projection.stream_base, projection.bytes_per_expert * static_cast<size_t>(projection.expert_count));
    }
    projections_.clear();
    rebinds_.clear();
    working_set_ = {};
}

const std::vector<RebindRecord> & PhysicalExpertStreamer::rebinds() const {
    return rebinds_;
}

PhysicalExpertCacheStats PhysicalExpertStreamer::cacheStats() const {
    return cache_ != nullptr ? cache_->stats() : PhysicalExpertCacheStats{};
}

const ExpertFileReaderStats & PhysicalExpertStreamer::readerStats() const {
    static const ExpertFileReaderStats empty;
    return reader_ != nullptr ? reader_->stats() : empty;
}

const ExpertWorkingSetEstimate & PhysicalExpertStreamer::workingSetEstimate() const {
    return working_set_;
}
