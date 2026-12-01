#pragma once

#include <cstdint>

namespace gjp::cost_model {

// Cost-model constants measured with tools/ubench_gpu_parameters.cu.
struct CostParams {
  double bw_store_pair_GBps;

  // DenseWIT
  double dense_direct_probe_words_s;
  double dense_direct_base_ms;

  // DT-SparseBMM
  double sparse_engine_base_ms;
  double sparse_rowbin_build_rows_s;
  double sparse_tiny_base_ms;
  double sparse_tiny_scan_products_s;
  double sparse_tiny_store_pairs_s;
  double sparse_small_base_ms;
  double sparse_small_scan_products_s;
  double sparse_small_store_pairs_s;
  double sparse_medium_base_ms;
  double sparse_medium_scan_products_s;
  double sparse_medium_store_pairs_s;
  double sparse_large_base_ms;
  double sparse_large_scan_products_s;
  double sparse_large_store_pairs_s;

  // Tensor Core HGEMM
  double gmem_atomic_add_ops_s_thread;
  double hgemm_memset_GBps;
  double hgemm_tuple_scatter_tuples_s;
  double hgemm_tc_flops_s;
  double hgemm_output_scan_GBps;
  double hgemm_base_ms;

  // Classical (PHJ-TR + thrust dedup)
  double classical_base_ms;
  double classical_est_joinsize_scan_tuples_s;
  double classical_partition_var_tuples_s;
  double classical_hash_join_pure_tuples_s;
  double classical_gather_tuples_s;
  double classical_thrust_sort_unique_pairs_s;

  // Mapping and CSR construction
  double sparse_mapping_base_ms;
  double sparse_mapping_sort_32bit_tuples_s;
  double sparse_mapping_linear_pass_tuples_s;

  // Effective bandwidth of the PHJ-TR (Wu et al.)
  double phjtr_effective_bw_bytes_s;
};

// Measured on RTX 3090 (SM86)
inline constexpr CostParams RTX3090 = {
  /*bw_store_pair_GBps=*/857.50,

  /*dense_direct_probe_words_s=*/2.193e+11,
  /*dense_direct_base_ms=*/0.22,

  /*sparse_engine_base_ms=*/0.091,
  /*sparse_rowbin_build_rows_s=*/5.513e+10,
  /*sparse_tiny_base_ms=*/1.727,
  /*sparse_tiny_scan_products_s=*/1.477e+10,
  /*sparse_tiny_store_pairs_s=*/3.895e+10,
  /*sparse_small_base_ms=*/2.054,
  /*sparse_small_scan_products_s=*/3.769e+10,
  /*sparse_small_store_pairs_s=*/5.961e+09,
  /*sparse_medium_base_ms=*/1.155,
  /*sparse_medium_scan_products_s=*/6.059e+10,
  /*sparse_medium_store_pairs_s=*/6.119e+11,
  /*sparse_large_base_ms=*/0.033,
  /*sparse_large_scan_products_s=*/5.400e+10,
  /*sparse_large_store_pairs_s=*/1.605e+11,

  /*gmem_atomic_add_ops_s_thread=*/5.794e+10,
  /*hgemm_memset_GBps=*/872.10,
  /*hgemm_tuple_scatter_tuples_s=*/7.286e+09,
  /*hgemm_tc_flops_s=*/6.924e+13,
  /*hgemm_output_scan_GBps=*/873.10,
  /*hgemm_base_ms=*/0.05,

  /*classical_base_ms=*/2.114,
  /*classical_est_joinsize_scan_tuples_s=*/1.221e+11,
  /*classical_partition_var_tuples_s=*/3.199e+09,
  /*classical_hash_join_pure_tuples_s=*/2.048e+10,
  /*classical_gather_tuples_s=*/7.160e+10,
  /*classical_thrust_sort_unique_pairs_s=*/1.891e+09,

  /*sparse_mapping_base_ms=*/0.433,
  /*sparse_mapping_sort_32bit_tuples_s=*/1.199e+10,
  /*sparse_mapping_linear_pass_tuples_s=*/1.071e+11,

  /*phjtr_effective_bw_bytes_s=*/8.000e+11
};

}  // namespace gjp::cost_model
