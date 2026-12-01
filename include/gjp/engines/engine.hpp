#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gjp/common/types.hpp>
#include <gjp/engines/dt_sparsebmm/rowbin.cuh>

namespace gjp {

enum class EngineType { ENGINE_DT_SparseBMM, ENGINE_DenseWIT, ENGINE_HGEMM };

inline const char* engine_name(EngineType type) {
    switch (type) {
        case EngineType::ENGINE_DT_SparseBMM: return "DT_SparseBMM";
        case EngineType::ENGINE_DenseWIT: return "DenseWIT";
        case EngineType::ENGINE_HGEMM: return "HGEMM";
    }
    return "unknown";
}

struct EngineInput {
    const CSRMat* R = nullptr;
    const CSRMat* S = nullptr;
    const int* id2v_x = nullptr;
    const int* id2v_z = nullptr;

    double output_estimate = 0.0;
    const dt_sparsebmm::RowbinMetadata* rowbin = nullptr;
    uint64_t products_large = 0;
    uint64_t rowdeg_large = 0;
};

class JoinProjectEngine {
public:
    virtual ~JoinProjectEngine() = default;

    virtual size_t run(const EngineInput& in, std::vector<PairXZ>& out, double& total_ms) = 0;
};

}  // namespace gjp
