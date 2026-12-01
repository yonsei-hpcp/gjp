#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/block/block_reduce.cuh>

#include <gjp/common/types.hpp>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/cost_model/params.hpp>
#include <gjp/engines/dt_sparsebmm/rowbin.cuh>

namespace gjp::cost_model {

enum class AlgoChoice : int { ALG_DT_SparseBMM = 0, ALG_DenseWIT = 1, ALG_Classical = 2 };
enum class DenseOuterChoice : int { DENSE_DenseWIT = 0, DENSE_HGEMM = 1 };

struct CSRSelectResult {
    int nx=0, ny=0, nz=0;
    size_t R_mapped_size = 0;  // R tuples before deduplication
    size_t S_mapped_size = 0;  // S tuples after the semi-join, before deduplication
    int* d_ID2V_x=nullptr;
    int* d_ID2V_z=nullptr;
    CSRMat R_full;
    CSRMat S_full;

    AlgoChoice choice = AlgoChoice::ALG_DT_SparseBMM;
    DenseOuterChoice dense_outer_choice = DenseOuterChoice::DENSE_DenseWIT;

    // Estimates in ms; the mapping estimate is set only when DT-SparseBMM is compared with Classical (DenseWIT infeasible).
    double est_dense_ms  = 0.0;
    double est_sparse_ms = 0.0;
    double est_sparse_mapping_ms = 0.0;
    double est_hgemm_ms = 0.0;
    double est_classical_ms = 0.0;
    bool   used_classical_or_sparse_path = false;
    bool   skipped_dense_cost_by_shape = false;  // DenseWIT / HGEMM not estimated (work bound)
    double est_dense_bitvector_build_lb_ms = 0.0;

    uint64_t outJ_exact = 0;          // OUT_J of the deduplicated CSRs
    double   outJ_classical_est = 0.0; // OUT_J of the raw input, for Classical
    double   outP_est   = 0.0;

    size_t   dense_bitvector_bytes = 0;
    bool     dense_feasible = true;
    bool     hgemm_feasible = true;

    uint64_t sparse_products_tiny = 0;
    uint64_t sparse_products_small = 0;
    uint64_t sparse_products_medium = 0;
    uint64_t sparse_products_large = 0;
    uint32_t sparse_rows_tiny = 0;
    uint32_t sparse_rows_small = 0;
    uint32_t sparse_rows_medium = 0;
    uint32_t sparse_rows_large = 0;
    uint64_t sparse_rowdeg_large = 0;
    dt_sparsebmm::RowbinMetadata sparse_rowbin_meta;

    bool empty_input = false;  // R or S had no tuples; nothing else is set

    // With SelectorOptions::orientation the CSRs may be built with x and z swapped; the input relations stay R(x,y), S(z,y).
    bool physical_orientation_swapped = false;

    void free_all_async(cudaStream_t stream) {
        R_full.free_async(stream);
        S_full.free_async(stream);
        if (d_ID2V_x) { CHECK_CUDA(cudaFreeAsync(d_ID2V_x, stream)); d_ID2V_x=nullptr; }
        if (d_ID2V_z) { CHECK_CUDA(cudaFreeAsync(d_ID2V_z, stream)); d_ID2V_z=nullptr; }
        sparse_rowbin_meta.free_async(stream);
        *this = CSRSelectResult{};
    }
};

}  // namespace gjp::cost_model
