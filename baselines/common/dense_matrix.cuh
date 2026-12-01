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

namespace baselines {

// Convert (x,y) tuples to matrix, column_x -> row, column_y -> col
__global__ void tuple_to_half_kernel(int* input_x, int *input_y, size_t matHeight, size_t matWidth, size_t tupleNum, half *matrix_out){
    unsigned int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= tupleNum) return;

    uint32_t row = input_x[index];
    uint32_t col = input_y[index];
    
    matrix_out[row * matWidth + col] = __float2half(1.0f);
}

template <typename T>
void tuples_to_half_matrix(T *d_row, T *d_col, size_t tupleNum, 
                                size_t MATRIX_ROW, size_t MATRIX_COL, half* &d_matrix_out, cudaStream_t stream = 0){
    
    CHECK_CUDA(cudaMemsetAsync(d_matrix_out, 0, MATRIX_ROW * MATRIX_COL * sizeof(half), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    int blockSize = 512;
    int numBlocks = (tupleNum + blockSize - 1) / blockSize;

    tuple_to_half_kernel<<<numBlocks, blockSize, 0, stream>>>(d_row, d_col, MATRIX_ROW, MATRIX_COL, tupleNum, d_matrix_out);
    
}

}  // namespace baselines
