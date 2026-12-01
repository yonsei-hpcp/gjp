#pragma once

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <utility>
#include <cub/cub.cuh>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sort.h>
#include <thrust/tuple.h>
#include <thrust/unique.h>

#include <gjp/common/types.hpp>
#include <gjp/common/cuda_utils.cuh>

namespace gjp::hgemm {

__global__ void csr_to_half_kernel(
    const int* __restrict__ csr_rowptr,
    const int* __restrict__ csr_colidx,
    int n_row, int n_col,
    half* __restrict__ out_mat
){
    int cur_row = blockIdx.x;                 // one block per dense row
    if (cur_row >= n_row) return;

    int row_start = csr_rowptr[cur_row];
    int row_end   = csr_rowptr[cur_row+1];

    // row base
    half* mat_row = out_mat + (size_t)cur_row * n_col;

    for (int t = row_start + threadIdx.x; t < row_end; t += blockDim.x) {
        int y = csr_colidx[t];
        mat_row[y] = __float2half(1.0f);
    }
}

}  // namespace gjp::hgemm
