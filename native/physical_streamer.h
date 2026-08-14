#pragma once

#include "expert_file_reader.h"
#include "expert_index.h"
#include "physical_expert_cache.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

struct llama_model;

struct RebindRecord {
    int layer = -1;
    ProjectionKind kind = ProjectionKind::Gate;
    void * original = nullptr;
    void * stream = nullptr;
    uint64_t bytes = 0;
};

class PhysicalExpertStreamer {
public:
    ~PhysicalExpertStreamer();

    bool initialize(llama_model * model, const std::string & model_path, uint64_t cache_capacity_bytes, std::string & error);
    bool ensureResident(const ExpertKey & key);
    bool ensureResidentBatch(const std::vector<ExpertKey> & keys);
    bool pinResident(const ExpertKey & key);
    bool pinResidentBatch(const std::vector<ExpertKey> & keys);
    void unpin(const ExpertKey & key);
    void shutdown();

    const std::vector<RebindRecord> & rebinds() const;
    PhysicalExpertCacheStats cacheStats() const;
    const ExpertFileReaderStats & readerStats() const;
    const ExpertWorkingSetEstimate & workingSetEstimate() const;

private:
    std::vector<ExpertProjection> projections_;
    std::vector<RebindRecord> rebinds_;
    std::unique_ptr<ExpertFileReader> reader_;
    std::unique_ptr<PhysicalExpertCache> cache_;
    ExpertWorkingSetEstimate working_set_;
};
