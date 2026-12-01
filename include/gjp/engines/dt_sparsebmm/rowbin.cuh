#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>
#include <stdio.h>
#include <algorithm>
#include <iostream>
#include <vector>
#include <cub/cub.cuh>

#include <gjp/common/types.hpp>
#include <gjp/common/cuda_utils.cuh>

namespace gjp::dt_sparsebmm {

// Row bins by r_work(x): tiny < 16, small < 64, medium < 512, large otherwise.
constexpr int TINY_PRODUCTS_THRESHOLD = 16;
constexpr int SMALL_PRODUCTS_THRESHOLD = 64;
constexpr int MEDIUM_PRODUCTS_THRESHOLD = 512;

// Row binning uses one block per row when the average R row degree reaches this value.
constexpr int ROWBIN_BLOCK_PARALLEL_MIN_ROW_DEG = 4096;

inline bool use_block_parallel_rowbin(int nx, int nnzR) {
    return nx > 0 && nnzR > 0 && (long long)nnzR >= (long long)nx * (long long)ROWBIN_BLOCK_PARALLEL_MIN_ROW_DEG;
}

struct RowbinMetadata {
    uint8_t* d_flags_storage      = nullptr;
    uint8_t* d_tiny_flags         = nullptr;
    uint8_t* d_small_flags        = nullptr;
    uint8_t* d_medium_flags       = nullptr;
    uint8_t* d_large_flags        = nullptr;

    bool available = false;

    void free_async(cudaStream_t stream) {
        if (d_flags_storage) {
            CHECK_CUDA(cudaFreeAsync(d_flags_storage, stream));
            d_flags_storage = nullptr;
        }
        d_tiny_flags = nullptr;
        d_small_flags = nullptr;
        d_medium_flags = nullptr;
        d_large_flags = nullptr;

        available = false;
    }
};

constexpr int ROW_PRODUCTS_BLOCK_THREADS = 256;

__global__ void row_products_kernel(
    int nx,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_rowptr,
    int* __restrict__ row_products, int* __restrict__ row_deg_R)
{
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= nx) return;

    const int R_start = R_rowptr[x];
    const int R_end = R_rowptr[x + 1];
    row_deg_R[x] = R_end - R_start;

    constexpr int MAX_ROW_PRODUCTS = 0x7fffffff;
    long long fanout_sum = 0;
    for (int p = R_start; p < R_end; ++p) {
        const int y = R_col[p];
        fanout_sum += (long long)(S_rowptr[y + 1] - S_rowptr[y]);
        if (fanout_sum >= (long long)MAX_ROW_PRODUCTS) {
            fanout_sum = (long long)MAX_ROW_PRODUCTS;
            break;
        }
    }
    row_products[x] = (int)fanout_sum;
}

__global__ void row_products_block_kernel(
    int nx,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_rowptr,
    int* __restrict__ row_products, int* __restrict__ row_deg_R)
{
    const int x = (int)blockIdx.x;
    if (x >= nx) return;

    const int R_start = R_rowptr[x];
    const int R_end = R_rowptr[x + 1];
    const int row_deg = R_end - R_start;

    constexpr unsigned long long MAX_ROW_PRODUCTS = 0x7fffffffULL;
    unsigned long long local_sum = 0;
    for (int p = R_start + threadIdx.x; p < R_end; p += blockDim.x) {
        const int y = R_col[p];
        local_sum += (unsigned long long)(S_rowptr[y + 1] - S_rowptr[y]);
        if (local_sum >= MAX_ROW_PRODUCTS) {
            local_sum = MAX_ROW_PRODUCTS;
            break;
        }
    }

    using BlockReduce = cub::BlockReduce<unsigned long long, ROW_PRODUCTS_BLOCK_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    unsigned long long products_sum = BlockReduce(temp_storage).Sum(local_sum);
    if (threadIdx.x == 0) {
        if (products_sum > MAX_ROW_PRODUCTS) products_sum = MAX_ROW_PRODUCTS;
        row_products[x] = (int)products_sum;
        row_deg_R[x] = row_deg;
    }
}

__global__ void mark_row_bins_kernel(
    int nx,
    const int* __restrict__ row_products, const int* __restrict__ row_deg_R,
    int tiny_products_threshold, int small_products_threshold, int medium_products_threshold,
    uint8_t* __restrict__ tiny_flags, uint8_t* __restrict__ small_flags,
    uint8_t* __restrict__ medium_flags, uint8_t* __restrict__ large_flags)
{
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= nx) return;

    const int products = row_products[x];
    const int row_deg = row_deg_R[x];
    const bool nonempty = (products > 0) && (row_deg > 0);
    const bool force_medium = (medium_products_threshold == 2147483647);

    tiny_flags[x] = (nonempty && products < tiny_products_threshold) ? 1u : 0u;
    small_flags[x] = (nonempty && products >= tiny_products_threshold && products < small_products_threshold) ? 1u : 0u;
    medium_flags[x] =
        (nonempty && products >= small_products_threshold &&
         (force_medium || products < medium_products_threshold)) ? 1u : 0u;
    large_flags[x] = (nonempty && !force_medium && products >= medium_products_threshold) ? 1u : 0u;
}

}  // namespace gjp::dt_sparsebmm
