#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/common/types.hpp>

namespace baselines::phj_tr {

static __global__
void copy_pairs_kernel(const int32_t* __restrict__ x_array, const int32_t* __restrict__ z_array,
                              unsigned long long unique_count,
                              gjp::PairXZ* __restrict__ d_out_pairs)
{
    unsigned int gtid = blockIdx.x * blockDim.x + threadIdx.x;

    for (unsigned long long idx = gtid; idx < unique_count; idx += blockDim.x * gridDim.x) {
        d_out_pairs[idx].x = x_array[idx];
        d_out_pairs[idx].z = z_array[idx];
    }
}

// Deduplicates the (x, z) pairs with thrust sort and unique and writes them as PairXZ.
inline void dedup_pairs(int32_t* d_x_array, int32_t* d_z_array,
                           unsigned long long table_size,
                           gjp::PairXZ* d_out_pairs, uint32_t &h_unique_count)
{
    if (table_size == 0) {
        h_unique_count = 0;
        return;
    }

    thrust::device_ptr<int32_t> row_begin(d_x_array);
    thrust::device_ptr<int32_t> col_begin(d_z_array);

    auto keys_begin = thrust::make_zip_iterator(thrust::make_tuple(row_begin, col_begin));
    auto keys_end   = thrust::make_zip_iterator(thrust::make_tuple(row_begin + table_size, col_begin + table_size));

    thrust::sort(keys_begin, keys_end);

    auto new_end = thrust::unique(keys_begin, keys_end);
    uint32_t nnz_unique = static_cast<uint32_t>(new_end - keys_begin);
    h_unique_count = nnz_unique;

    const unsigned int num_threads = 256;
    const unsigned int num_blocks = static_cast<unsigned int>((nnz_unique + num_threads - 1) / num_threads);

    if (nnz_unique > 0) {
        copy_pairs_kernel<<<num_blocks, num_threads>>>(d_x_array, d_z_array, nnz_unique, d_out_pairs);
        CHECK_CUDA(cudaDeviceSynchronize());
    }
}

}  // namespace baselines::phj_tr
