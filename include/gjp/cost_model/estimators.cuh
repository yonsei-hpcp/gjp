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
#include <gjp/cost_model/result.cuh>
#include <gjp/cost_model/feasibility.cuh>

namespace gjp::cost_model {

inline void estimate_hgemm_cost_from_csr_result(
    CSRSelectResult& out,
    int nnzR, int nnzS,
    const CostParams& P = RTX3090
) {
    const int nx = out.nx;
    const int ny = out.ny;
    const int nz = out.nz;

    const size_t bytes_A = (size_t)nx * (size_t)ny * sizeof(uint16_t);
    const size_t bytes_B = (size_t)ny * (size_t)nz * sizeof(uint16_t);
    const size_t bytes_C = (size_t)nx * (size_t)nz * sizeof(float);
    const size_t hgemm_working_set_bytes = bytes_A + bytes_B + bytes_C;
    out.hgemm_feasible = (double)hgemm_working_set_bytes <= DENSE_MEMORY_BUDGET_FRACTION * outer_selector_memory_budget_bytes();

    const double memset_ms = ((double)(bytes_A + bytes_B) /
        (std::max(1e-9, (double)P.hgemm_memset_GBps) * 1.0e9)) * 1.0e3;
    const double scatter_ms = (((double)nnzR + (double)nnzS) /
        std::max(1e-9, (double)P.hgemm_tuple_scatter_tuples_s)) * 1.0e3;

    const double gemm_ops = 2.0 * (double)nx * (double)ny * (double)nz;
    const double gemm_ms = P.hgemm_base_ms + (gemm_ops / std::max(1e-9, (double)P.hgemm_tc_flops_s)) * 1.0e3;

    const double scan_ms = ((double)bytes_C / (std::max(1e-9, (double)P.hgemm_output_scan_GBps) * 1.0e9)) * 1.0e3;
    const double atomic_ms = (out.outP_est / std::max(1e-9, (double)P.gmem_atomic_add_ops_s_thread)) * 1.0e3;
    const double store_ms = ((out.outP_est * sizeof(PairXZ)) /
        (std::max(1e-9, (double)P.bw_store_pair_GBps) * 1.0e9)) * 1.0e3;
    const double materialize_ms = scan_ms + atomic_ms + store_ms;
    out.est_hgemm_ms = memset_ms + scatter_ms + gemm_ms + materialize_ms;

    if (!out.dense_feasible && out.hgemm_feasible) {
        out.dense_outer_choice = DenseOuterChoice::DENSE_HGEMM;
    } else if (out.dense_feasible && !out.hgemm_feasible) {
        out.dense_outer_choice = DenseOuterChoice::DENSE_DenseWIT;
    } else if (!out.dense_feasible && !out.hgemm_feasible) {
        out.dense_outer_choice = DenseOuterChoice::DENSE_DenseWIT;
    } else {
        out.dense_outer_choice = (out.est_hgemm_ms < out.est_dense_ms)
            ? DenseOuterChoice::DENSE_HGEMM
            : DenseOuterChoice::DENSE_DenseWIT;
    }
}

inline double estimate_dt_sparsebmm_cost_ms_from_rowbins(
    const CSRSelectResult& out,
    int nx,
    const CostParams& P = RTX3090
) {
    double t_sparse_tiny_scan_sec = 0.0;
    double t_sparse_tiny_store_sec = 0.0;
    double t_sparse_tiny_sec = 0.0;
    double t_sparse_small_scan_sec = 0.0;
    double t_sparse_small_store_sec = 0.0;
    double t_sparse_small_sec = 0.0;
    double t_sparse_medium_scan_sec = 0.0;
    double t_sparse_medium_store_sec = 0.0;
    double t_sparse_medium_sec = 0.0;
    double t_sparse_large_scan_sec = 0.0;
    double t_sparse_large_store_sec = 0.0;
    double t_sparse_large_sec = 0.0;

    const double inv_outj = 1.0 / std::max(1.0, (double)out.outJ_exact);
    const double tiny_product_share = std::min(1.0, (double)out.sparse_products_tiny * inv_outj);
    const double small_product_share = std::min(1.0, (double)out.sparse_products_small * inv_outj);
    const double medium_product_share = std::min(1.0, (double)out.sparse_products_medium * inv_outj);
    const double large_product_share =
        (out.outJ_exact > 0)
            ? std::min(1.0, (double)out.sparse_products_large * inv_outj)
            : 0.0;

    // Output pairs of a bin: OUT_P in proportion to the bin's share of the candidate partial products.
    const double tiny_store_pairs_est = out.outP_est * tiny_product_share;
    const double small_store_pairs_est = out.outP_est * small_product_share;
    const double medium_store_pairs_est = out.outP_est * medium_product_share;
    const double large_store_pairs_est = out.outP_est * large_product_share;

    t_sparse_tiny_scan_sec = (double)out.sparse_products_tiny / std::max(1e-9, (double)P.sparse_tiny_scan_products_s);
    t_sparse_tiny_store_sec = tiny_store_pairs_est / std::max(1e-9, (double)P.sparse_tiny_store_pairs_s);
    t_sparse_tiny_sec =
        ((out.sparse_rows_tiny > 0)
             ? std::max(0.0, (double)P.sparse_tiny_base_ms) * 1.0e-3
             : 0.0) +
        t_sparse_tiny_scan_sec + t_sparse_tiny_store_sec;

    t_sparse_small_scan_sec =
        (double)out.sparse_products_small /
        std::max(1e-9, (double)P.sparse_small_scan_products_s);
    t_sparse_small_store_sec = small_store_pairs_est / std::max(1e-9, (double)P.sparse_small_store_pairs_s);
    t_sparse_small_sec =
        ((out.sparse_rows_small > 0)
             ? std::max(0.0, (double)P.sparse_small_base_ms) * 1.0e-3
             : 0.0) +
        t_sparse_small_scan_sec + t_sparse_small_store_sec;

    t_sparse_medium_scan_sec =
        (double)out.sparse_products_medium /
        std::max(1e-9, (double)P.sparse_medium_scan_products_s);
    t_sparse_medium_store_sec = medium_store_pairs_est / std::max(1e-9, (double)P.sparse_medium_store_pairs_s);
    t_sparse_medium_sec =
        ((out.sparse_rows_medium > 0)
             ? std::max(0.0, (double)P.sparse_medium_base_ms) * 1.0e-3
             : 0.0) +
        t_sparse_medium_scan_sec + t_sparse_medium_store_sec;

    t_sparse_large_scan_sec =
        (double)out.sparse_products_large /
        std::max(1e-9, (double)P.sparse_large_scan_products_s);
    t_sparse_large_store_sec = large_store_pairs_est / std::max(1e-9, (double)P.sparse_large_store_pairs_s);
    t_sparse_large_sec =
        ((out.sparse_rows_large > 0)
             ? std::max(0.0, (double)P.sparse_large_base_ms) * 1.0e-3
             : 0.0) +
        t_sparse_large_scan_sec + t_sparse_large_store_sec;

    // Fixed cost of a run (allocations, the row-worklist builds, the overflow checks) + per-row part of the worklist build.
    const double t_sparse_engine_sec =
        (nx > 0)
            ? (std::max(0.0, (double)P.sparse_engine_base_ms) * 1.0e-3 +
               (double)nx / std::max(1e-9, (double)P.sparse_rowbin_build_rows_s))
            : 0.0;
    const double t_sparse_sec =
        t_sparse_engine_sec +
        t_sparse_tiny_sec +
        t_sparse_small_sec +
        t_sparse_medium_sec +
        t_sparse_large_sec;

    return t_sparse_sec * 1.0e3;
}

inline double estimate_classical_outj(
    double outJ_unique, double raw_r, double nnzR, double semijoined_raw_s, double nnzS)
{
    const double dupR = (nnzR > 0.0) ? raw_r / nnzR : 1.0;
    const double dupS = (nnzS > 0.0) ? semijoined_raw_s / nnzS : 1.0;
    return std::max(outJ_unique, outJ_unique * dupR * dupS);
}

inline double estimate_classical_ms(
    double input_tuples_total,
    double outJ,
    const CostParams& P = RTX3090
) {
    if (input_tuples_total <= 0.0) return 0.0;
    if (P.classical_partition_var_tuples_s <= 0.0 ||
        P.classical_est_joinsize_scan_tuples_s <= 0.0 ||
        P.classical_hash_join_pure_tuples_s <= 0.0 ||
        P.classical_gather_tuples_s <= 0.0 ||
        P.classical_thrust_sort_unique_pairs_s <= 0.0) {
        return HUGE_VAL;
    }

    const double t_est_joinsize_ms = input_tuples_total / P.classical_est_joinsize_scan_tuples_s * 1.0e3;
    const double t_partition_ms = input_tuples_total / P.classical_partition_var_tuples_s * 1.0e3;
    const double t_hash_join_ms = input_tuples_total / P.classical_hash_join_pure_tuples_s * 1.0e3;
    const double t_gather_ms = outJ * 2.0 / P.classical_gather_tuples_s * 1.0e3;
    const double t_dedup_ms = outJ / P.classical_thrust_sort_unique_pairs_s * 1.0e3;

    return P.classical_base_ms +
           t_est_joinsize_ms +
           t_partition_ms +
           t_hash_join_ms +
           t_gather_ms +
           t_dedup_ms;
}

// Passes of the mapping and CSR construction over every tuple of R and S:
// two radix sorts per relation, and about 12 linear kernels per tuple (scans, selects, flags, compaction, the semijoin probe).
constexpr double MAPPING_SORTS_PER_TUPLE = 2.0;
constexpr double MAPPING_LINEAR_PASSES_PER_TUPLE = 12.0;

inline double estimate_mapping_ms(
    double input_tuples_total,
    const CostParams& P = RTX3090
) {
    if (input_tuples_total <= 0.0) return 0.0;
    if (P.sparse_mapping_sort_32bit_tuples_s <= 0.0 || P.sparse_mapping_linear_pass_tuples_s <= 0.0) {
        return HUGE_VAL;
    }
    const double sec_per_tuple =
        MAPPING_SORTS_PER_TUPLE / P.sparse_mapping_sort_32bit_tuples_s +
        MAPPING_LINEAR_PASSES_PER_TUPLE / P.sparse_mapping_linear_pass_tuples_s;
    return P.sparse_mapping_base_ms + input_tuples_total * sec_per_tuple * 1.0e3;
}

}  // namespace gjp::cost_model
