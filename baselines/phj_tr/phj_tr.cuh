#pragma once

#include <cstdint>
#include <cstdio>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace baselines::phj_tr {

struct JoinResult {
    size_t out_count = 0;
    uint32_t overflow = 0;
    float output_count_d2h_ms = 0.0f;
};

// Projects R join S onto (x, z) without deduplication; the implementation and its source are in phj_tr.cu.
JoinResult join_project_xz(
    const int32_t* d_Ry, const int32_t* d_Rx, int R_size,
    const int32_t* d_Sy, const int32_t* d_Sz, int S_size,
    int32_t* d_out_x, int32_t* d_out_z, size_t out_capacity,
    cudaStream_t stream = cudaStreamDefault,
    bool measure_output_count_d2h = false
);

// Outputs the packed (x, z) key and R.value * S.value of every match of R join S.
JoinResult join_aggregate_value(
    const int32_t* d_Ry, const int32_t* d_Rx, const int32_t* d_Rvalue, int R_size,
    const int32_t* d_Sy, const int32_t* d_Sz, const int32_t* d_Svalue, int S_size,
    std::uint64_t* d_out_group_key, int64_t* d_out_contribution, size_t out_capacity,
    bool swap_group_keys,
    cudaStream_t stream = cudaStreamDefault);

}  // namespace baselines::phj_tr
