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

namespace gjp::dense_wit {

__global__ void set_bits_kernel(
    const int* __restrict__ d_rowptr, const int* __restrict__ d_colidx,
    int y_max, int z_max, int aligned_z_max,
    uint32_t *bitvectors, int *dense_id2v_z
    )
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int cur_row = blockIdx.x;
    if (cur_row >= y_max) return;

    int row_start = d_rowptr[cur_row];
    int row_end   = d_rowptr[cur_row + 1];

    for (int i = row_start + threadIdx.x; i < row_end; i += blockDim.x) {
         int row_y = cur_row;
         int col_z = d_colidx[i];
         int word_index = row_y >> 5;
         int bit_index = row_y & 31;
         atomicOr(&bitvectors[(size_t)word_index * aligned_z_max + col_z], (1u << bit_index));
    }

    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = tid; i < z_max; i += stride){
        dense_id2v_z[i] = i;
    }
}

inline void build_bitvectors(
    int *d_S_rowptr, int *d_S_colidx,
    int z_max, int y_max,
    int &dense_bitvector_len, int &aligned_z_max,
    uint32_t *&d_S_bitvectors, int *&d_S_dense_id2v_z,
    cudaStream_t stream = 0
    )
{
    const int Bitsperword = CHAR_BIT * sizeof(int);

    dense_bitvector_len = (y_max / Bitsperword) + (y_max % Bitsperword == 0 ? 0 : 1);
    dense_bitvector_len = (dense_bitvector_len % 8 == 0 ? dense_bitvector_len : (dense_bitvector_len / 8 + 1) * 8);

    aligned_z_max = (z_max + 31) & ~31;

    size_t total_size = (size_t)aligned_z_max * (size_t)dense_bitvector_len;
    CHECK_CUDA(cudaMallocAsync((void**)&d_S_bitvectors, sizeof(uint32_t)*total_size, stream));
    CHECK_CUDA(cudaMemsetAsync(d_S_bitvectors, 0, sizeof(uint32_t)*total_size, stream));

    CHECK_CUDA(cudaMallocAsync((void**)&d_S_dense_id2v_z, sizeof(int)*z_max, stream));
    CHECK_CUDA(cudaMemsetAsync(d_S_dense_id2v_z, -1, sizeof(int)*z_max, stream));

    int blockSize = 512;
    int numBlocks = y_max;
    set_bits_kernel<<<numBlocks, blockSize, 0, stream>>>(
        d_S_rowptr, d_S_colidx,
        y_max, z_max, aligned_z_max,
        d_S_bitvectors, d_S_dense_id2v_z
        );
}

__global__ void set_bits_transposed_kernel(
    const int* __restrict__ d_rowptr, const int* __restrict__ d_colidx,
    int x_max, int aligned_x_max,
    uint32_t* bitvectors, int* dense_id2v_x
    )
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int cur_row = blockIdx.x;
    if (cur_row >= x_max) return;

    int row_start = d_rowptr[cur_row];
    int row_end = d_rowptr[cur_row + 1];

    for (int i = row_start + threadIdx.x; i < row_end; i += blockDim.x) {
        int row_x = cur_row;
        int col_y = d_colidx[i];
        int word_index = col_y >> 5;
        int bit_index = col_y & 31;
        atomicOr(&bitvectors[(size_t)word_index * aligned_x_max + row_x], (1u << bit_index));
    }

    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = tid; i < x_max; i += stride) {
        dense_id2v_x[i] = i;
    }
}

inline void build_bitvectors_transposed(
    const int* d_R_rowptr, const int* d_R_colidx,
    int x_max, int y_max,
    int& dense_bitvector_len, int& aligned_x_max,
    uint32_t*& d_R_bitvectors, int*& d_R_dense_id2v_x,
    cudaStream_t stream = 0
    )
{
    const int Bitsperword = CHAR_BIT * sizeof(int);

    dense_bitvector_len = (y_max / Bitsperword) + (y_max % Bitsperword == 0 ? 0 : 1);
    dense_bitvector_len = (dense_bitvector_len % 8 == 0 ? dense_bitvector_len : (dense_bitvector_len / 8 + 1) * 8);

    aligned_x_max = (x_max + 31) & ~31;
    const int PAD = 32;
    aligned_x_max += PAD;

    size_t total_size = (size_t)aligned_x_max * (size_t)dense_bitvector_len;
    CHECK_CUDA(cudaMallocAsync((void**)&d_R_bitvectors, sizeof(uint32_t) * total_size, stream));
    CHECK_CUDA(cudaMemsetAsync(d_R_bitvectors, 0, sizeof(uint32_t) * total_size, stream));

    CHECK_CUDA(cudaMallocAsync((void**)&d_R_dense_id2v_x, sizeof(int) * x_max, stream));
    CHECK_CUDA(cudaMemsetAsync(d_R_dense_id2v_x, -1, sizeof(int) * x_max, stream));

    const int blockSize = 512;
    const int numBlocks = x_max;
    set_bits_transposed_kernel<<<numBlocks, blockSize, 0, stream>>>(
        d_R_rowptr, d_R_colidx,
        x_max, aligned_x_max,
        d_R_bitvectors, d_R_dense_id2v_x
        );
}

}  // namespace gjp::dense_wit
