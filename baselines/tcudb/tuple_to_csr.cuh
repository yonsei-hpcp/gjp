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

namespace baselines::tcudb {

template <typename T>
__global__ void row_histogram_kernel(const T *array, int num_elements, int *nnz_histrogram){
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_elements){
        atomicAdd(&nnz_histrogram[array[tid]], 1);
    }
}

template <typename T, typename V>
__global__ void fill_csr_kernel(
    const T *row_index, const T *col_index,
    int num_tuples, int *row_offset_counts,
    T *row_ptr,
    T *col, V *values)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_tuples){
        int row = row_index[tid];
        int offset = atomicAdd(&row_offset_counts[row], 1);
        int index = row_ptr[row] + offset;

        col[index] = col_index[tid];
        values[index] = static_cast<V>(1);
    }
}

template <typename T, typename V>
inline void tuples_to_csr(
    T *d_row_index, T *d_col_index, int numTuples,
    int x_max, int y_max,
    T *&d_rowptr, T *&d_col, V *&d_values,
    cudaStream_t stream = 0)
{
    (void)y_max;

    int *d_row_histogram = nullptr;
    CHECK_CUDA(cudaMallocAsync((void**)&d_row_histogram, sizeof(int)*x_max, stream));
    CHECK_CUDA(cudaMemsetAsync(d_row_histogram, 0, sizeof(int)*x_max, stream));
    int blockSize = 512;
    int numBlocks = (numTuples + blockSize - 1) / blockSize;
    row_histogram_kernel<T><<<numBlocks, blockSize, 0, stream>>>(d_row_index, numTuples, d_row_histogram);

    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, d_row_histogram, d_rowptr, x_max, stream);
    CHECK_CUDA(cudaMallocAsync(&d_temp_storage, temp_storage_bytes, stream));
    cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, d_row_histogram, d_rowptr, x_max, stream);
    CHECK_CUDA(cudaFreeAsync(d_temp_storage, stream));

    CHECK_CUDA(cudaMemcpyAsync(d_rowptr + x_max, &numTuples, sizeof(int), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemsetAsync(d_row_histogram, 0, sizeof(int)*x_max, stream));
    numBlocks = (numTuples + blockSize - 1) / blockSize;
    fill_csr_kernel<T, V><<<numBlocks, blockSize, 0, stream>>>(
        d_row_index, d_col_index,
        numTuples, d_row_histogram,
        d_rowptr, d_col, d_values);
    CHECK_CUDA(cudaFreeAsync(d_row_histogram, stream));
}

template <typename T, typename V>
void dedup_tuples_to_csr(
    T *d_row_index, T *d_col_index, int numTuples,
    int row_max, int col_max,
    T *&d_rowptr, T *&d_col, V *&d_values,
    uint32_t &nnz_unique_out,
    cudaStream_t stream = 0
    )
{
    (void)col_max;

    thrust::device_ptr<T> row_begin(d_row_index);
    thrust::device_ptr<T> col_begin(d_col_index);

    auto keys_begin = thrust::make_zip_iterator(thrust::make_tuple(row_begin, col_begin));
    auto keys_end   = thrust::make_zip_iterator(thrust::make_tuple(row_begin + numTuples, col_begin + numTuples));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    auto policy = thrust::cuda::par.on(stream);
    thrust::sort(policy, keys_begin, keys_end);

    auto new_end = thrust::unique(policy, keys_begin, keys_end);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    int nnz_unique = static_cast<int>(new_end - keys_begin);
    nnz_unique_out = nnz_unique;

    CHECK_CUDA(cudaMallocAsync((void**)&d_rowptr, sizeof(T) * (row_max + 1), stream));
    CHECK_CUDA(cudaMallocAsync((void**)&d_col,    sizeof(T) * nnz_unique, stream));
    CHECK_CUDA(cudaMallocAsync((void**)&d_values, sizeof(V) * nnz_unique, stream));

    tuples_to_csr<T, V>(d_row_index, d_col_index, nnz_unique, row_max, col_max, d_rowptr, d_col, d_values, stream);
}

}  // namespace baselines::tcudb
