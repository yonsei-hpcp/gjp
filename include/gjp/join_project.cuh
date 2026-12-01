#pragma once

#include <optional>
#include <vector>

#include <cuda_runtime.h>

#include <gjp/common/cuda_utils.cuh>
#include <gjp/common/types.hpp>
#include <gjp/cost_model/selector.cuh>
#include <gjp/engines/dense_wit/dense_wit.cuh>
#include <gjp/engines/dt_sparsebmm/dt_sparsebmm.cuh>
#include <gjp/engines/engine.hpp>
#include <gjp/engines/hgemm/hgemm.cuh>

namespace gjp {

inline std::optional<EngineType> chosen_engine(const cost_model::CSRSelectResult& plan) {
    using cost_model::AlgoChoice;
    if (plan.empty_input) return std::nullopt;
    if (plan.choice == AlgoChoice::ALG_Classical) return std::nullopt;
    if (plan.choice == AlgoChoice::ALG_DT_SparseBMM) return EngineType::ENGINE_DT_SparseBMM;
    if (plan.dense_outer_choice == cost_model::DenseOuterChoice::DENSE_HGEMM) return EngineType::ENGINE_HGEMM;
    if (plan.choice == AlgoChoice::ALG_DenseWIT) return EngineType::ENGINE_DenseWIT;
    return std::nullopt;
}

inline EngineInput engine_input(const cost_model::CSRSelectResult& plan) {
    EngineInput in;
    in.R = &plan.R_full;
    in.S = &plan.S_full;
    in.id2v_x = plan.d_ID2V_x;
    in.id2v_z = plan.d_ID2V_z;
    in.output_estimate = plan.outP_est * 1.3;
    in.rowbin = &plan.sparse_rowbin_meta;
    in.products_large = plan.sparse_products_large;
    in.rowdeg_large = plan.sparse_rowdeg_large;
    return in;
}

class JoinProject {
public:
    JoinProject(const cost_model::SelectorOptions& options, cudaStream_t stream)
        : options_(options),
          stream_(stream),
          cublas_(stream),
          dt_sparsebmm_(stream),
          dense_wit_(stream),
          hgemm_(cublas_.get(), stream) {}

    cost_model::CSRSelectResult plan(
        const int* d_Rx, const int* d_Ry, int nR,
        const int* d_Sy, const int* d_Sz, int nS,
        cost_model::SelectorTimes& times) const
    {
        return cost_model::select(d_Rx, d_Ry, nR, d_Sy, d_Sz, nS, options_, times, stream_);
    }

    size_t execute(const cost_model::CSRSelectResult& plan, std::vector<PairXZ>& out, double& engine_ms) {
        out.clear();
        engine_ms = 0.0;
        const auto engine_type = chosen_engine(plan);
        if (!engine_type || plan.nx <= 0 || plan.ny <= 0 || plan.nz <= 0) return 0;
        return engine(*engine_type).run(engine_input(plan), out, engine_ms);
    }

    JoinProjectEngine& engine(EngineType type) {
        switch (type) {
            case EngineType::ENGINE_DT_SparseBMM: return dt_sparsebmm_;
            case EngineType::ENGINE_DenseWIT: return dense_wit_;
            case EngineType::ENGINE_HGEMM: return hgemm_;
        }
        return dt_sparsebmm_;
    }

private:
    cost_model::SelectorOptions options_;
    cudaStream_t stream_;
    CublasHandle cublas_;
    DTSparseBMMEngine dt_sparsebmm_;
    DenseWITEngine dense_wit_;
    HGEMMEngine hgemm_;
};

}  // namespace gjp
