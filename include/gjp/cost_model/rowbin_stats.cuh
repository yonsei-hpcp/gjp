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
#include <gjp/engines/dt_sparsebmm/rowbin.cuh>

namespace gjp::cost_model {

constexpr int SPARSE_ROWBIN_BLOCK_THREADS = 256;

template <bool WRITE_FLAGS = true>
static __device__ __forceinline__ void gjp_set_sparse_rowbin_flags(
    int products, int row_deg,
    int tiny_products_threshold, int small_products_threshold, int medium_products_threshold,
    uint8_t* __restrict__ d_tiny_flags, uint8_t* __restrict__ d_small_flags,
    uint8_t* __restrict__ d_medium_flags, uint8_t* __restrict__ d_large_flags,
    int x
) {
    const bool nonempty = (products > 0) && (row_deg > 0);
    const bool force_medium = (medium_products_threshold == 2147483647);

    if constexpr (WRITE_FLAGS) {
        d_tiny_flags[x] = (nonempty && products < tiny_products_threshold) ? 1u : 0u;
        d_small_flags[x] =
            (nonempty && products >= tiny_products_threshold &&
             products < small_products_threshold) ? 1u : 0u;
        d_medium_flags[x] =
            (nonempty && products >= small_products_threshold &&
             (force_medium || products < medium_products_threshold)) ? 1u : 0u;
        d_large_flags[x] = (nonempty && !force_medium && products >= medium_products_threshold) ? 1u : 0u;
    }
}

static __device__ __forceinline__ void accumulate_rowbin_stats_block(
    int bin, unsigned long long products, unsigned long long row_deg,
    uint32_t* __restrict__ d_row_counts,
    uint64_t* __restrict__ d_product_sums, uint64_t* __restrict__ d_rowdeg_sums)
{
    __shared__ unsigned int s_counts[4];
    __shared__ unsigned long long s_products[4];
    __shared__ unsigned long long s_rowdegs[4];
    if (threadIdx.x < 4) {
        s_counts[threadIdx.x] = 0u;
        s_products[threadIdx.x] = 0ull;
        s_rowdegs[threadIdx.x] = 0ull;
    }
    __syncthreads();

    const unsigned int lane = threadIdx.x & 31u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const bool mine = (bin == b);
        const unsigned int count = __popc(__ballot_sync(0xffffffffu, mine));
        unsigned long long p = mine ? products : 0ull;
        unsigned long long d = mine ? row_deg : 0ull;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            p += __shfl_down_sync(0xffffffffu, p, offset);
            d += __shfl_down_sync(0xffffffffu, d, offset);
        }
        if (lane == 0 && count > 0) {
            atomicAdd(&s_counts[b], count);
            atomicAdd(&s_products[b], p);
            atomicAdd(&s_rowdegs[b], d);
        }
    }
    __syncthreads();

    if (threadIdx.x < 4 && s_counts[threadIdx.x] > 0) {
        atomicAdd(&d_row_counts[threadIdx.x], s_counts[threadIdx.x]);
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_product_sums[threadIdx.x]), s_products[threadIdx.x]);
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_rowdeg_sums[threadIdx.x]), s_rowdegs[threadIdx.x]);
    }
}

static __global__ void find_non_unit_csr_row_degree(
    const int* __restrict__ rowptr, int nrows,
    uint32_t* __restrict__ violation)
{
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row < nrows && rowptr[row + 1] - rowptr[row] != 1) {
        atomicExch(violation, 1u);
    }
}

template <bool WRITE_FLAGS = true>
static __global__ void accumulate_sparse_rowbin_stats_unit_s(
    int nx,
    const int* __restrict__ R_rowptr,
    int tiny_products_threshold, int small_products_threshold, int medium_products_threshold,
    uint32_t* __restrict__ d_row_counts,
    uint64_t* __restrict__ d_product_sums, uint64_t* __restrict__ d_rowdeg_sums,
    uint8_t* __restrict__ d_tiny_flags, uint8_t* __restrict__ d_small_flags,
    uint8_t* __restrict__ d_medium_flags, uint8_t* __restrict__ d_large_flags)
{
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int bin = -1;
    int products = 0;
    int row_deg = 0;

    if (x < nx) {
        row_deg = R_rowptr[x + 1] - R_rowptr[x];
        products = row_deg;
        gjp_set_sparse_rowbin_flags<WRITE_FLAGS>(
            products, row_deg,
            tiny_products_threshold, small_products_threshold, medium_products_threshold,
            d_tiny_flags, d_small_flags, d_medium_flags, d_large_flags,
            x);
        if (products > 0) {
            bin = 3;
            const bool force_medium = (medium_products_threshold == 2147483647);
            if (products < tiny_products_threshold) {
                bin = 0;
            } else if (products < small_products_threshold) {
                bin = 1;
            } else if (force_medium || products < medium_products_threshold) {
                bin = 2;
            }
        }
    }

    accumulate_rowbin_stats_block(
        bin, static_cast<unsigned long long>(products), static_cast<unsigned long long>(row_deg),
        d_row_counts, d_product_sums, d_rowdeg_sums);
}

template <bool WRITE_FLAGS = true>
static __global__ void accumulate_sparse_rowbin_stats_block_degs(
    int nx,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_deg,
    int tiny_products_threshold, int small_products_threshold, int medium_products_threshold,
    uint32_t* __restrict__ d_row_counts,
    uint64_t* __restrict__ d_product_sums, uint64_t* __restrict__ d_rowdeg_sums,
    uint64_t* __restrict__ d_outJ,
    uint8_t* __restrict__ d_tiny_flags, uint8_t* __restrict__ d_small_flags,
    uint8_t* __restrict__ d_medium_flags, uint8_t* __restrict__ d_large_flags
){
    const int x = (int)blockIdx.x;
    if (x >= nx) return;

    const int R_start = R_rowptr[x];
    const int R_end = R_rowptr[x + 1];
    const int row_deg = R_end - R_start;

    constexpr unsigned long long MAX_ROW_PRODUCTS = 0x7fffffffULL;
    unsigned long long local_exact_sum = 0;
    for (int p = R_start + threadIdx.x; p < R_end; p += blockDim.x) {
        const int y = R_col[p];
        local_exact_sum += (unsigned long long)S_deg[y];
        if (d_outJ == nullptr && local_exact_sum >= MAX_ROW_PRODUCTS) {
            local_exact_sum = MAX_ROW_PRODUCTS;
            break;
        }
    }

    using BlockReduce = cub::BlockReduce<unsigned long long, SPARSE_ROWBIN_BLOCK_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    const unsigned long long exact_products_sum = BlockReduce(temp_storage).Sum(local_exact_sum);

    if (threadIdx.x != 0) return;
    if (d_outJ != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(d_outJ), exact_products_sum);
    }
    const int products = static_cast<int>(
        exact_products_sum > MAX_ROW_PRODUCTS
            ? MAX_ROW_PRODUCTS
            : exact_products_sum);

    if (products <= 0 || row_deg <= 0) {
        gjp_set_sparse_rowbin_flags<WRITE_FLAGS>(
            0, row_deg,
            tiny_products_threshold, small_products_threshold, medium_products_threshold,
            d_tiny_flags, d_small_flags, d_medium_flags, d_large_flags,
            x);
        return;
    }

    int bin = 3;
    const bool force_medium = (medium_products_threshold == 2147483647);
    if (products < tiny_products_threshold) {
        bin = 0;
    } else if (products < small_products_threshold) {
        bin = 1;
    } else if (force_medium || products < medium_products_threshold) {
        bin = 2;
    }

    gjp_set_sparse_rowbin_flags<WRITE_FLAGS>(
        products, row_deg,
        tiny_products_threshold, small_products_threshold, medium_products_threshold,
        d_tiny_flags, d_small_flags, d_medium_flags, d_large_flags,
        x);

    atomicAdd(&d_row_counts[bin], 1u);
    atomicAdd((unsigned long long*)&d_product_sums[bin], (unsigned long long)products);
    atomicAdd((unsigned long long*)&d_rowdeg_sums[bin], (unsigned long long)row_deg);
}

template <int BLOCK_THREADS, bool WRITE_FLAGS = true>
static __global__ void accumulate_sparse_rowbin_stats_from_csr_degs(
    int nx,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_deg,
    int tiny_products_threshold, int small_products_threshold, int medium_products_threshold,
    uint32_t* __restrict__ d_row_counts,
    uint64_t* __restrict__ d_product_sums, uint64_t* __restrict__ d_rowdeg_sums,
    uint64_t* __restrict__ d_outJ,
    uint8_t* __restrict__ d_tiny_flags, uint8_t* __restrict__ d_small_flags,
    uint8_t* __restrict__ d_medium_flags, uint8_t* __restrict__ d_large_flags)
{
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    unsigned long long exact_products = 0;
    int bin = -1;
    int products = 0;
    int row_deg = 0;

    if (x < nx) {
        const int R_start = R_rowptr[x];
        const int R_end = R_rowptr[x + 1];
        row_deg = R_end - R_start;
        for (int p = R_start; p < R_end; ++p) {
            exact_products += static_cast<unsigned long long>(S_deg[R_col[p]]);
        }

        constexpr unsigned long long MAX_ROW_PRODUCTS = 0x7fffffffULL;
        products = static_cast<int>(exact_products > MAX_ROW_PRODUCTS ? MAX_ROW_PRODUCTS : exact_products);
        if (products > 0 && row_deg > 0) {
            bin = 3;
            const bool force_medium = (medium_products_threshold == 2147483647);
            if (products < tiny_products_threshold) {
                bin = 0;
            } else if (products < small_products_threshold) {
                bin = 1;
            } else if (force_medium || products < medium_products_threshold) {
                bin = 2;
            }

            gjp_set_sparse_rowbin_flags<WRITE_FLAGS>(
                products, row_deg,
                tiny_products_threshold, small_products_threshold, medium_products_threshold,
                d_tiny_flags, d_small_flags, d_medium_flags, d_large_flags,
                x);
        }
    }

    accumulate_rowbin_stats_block(
        bin, static_cast<unsigned long long>(products), static_cast<unsigned long long>(row_deg),
        d_row_counts, d_product_sums, d_rowdeg_sums);

    using BlockReduce = cub::BlockReduce<unsigned long long, BLOCK_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    const unsigned long long block_outJ = BlockReduce(temp_storage).Sum(exact_products);
    if (threadIdx.x == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(d_outJ), block_outJ);
    }
}

static __global__ void mark_sparse_rowbin_flags_from_csr_degs(
    int nx,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_deg,
    int tiny_products_threshold, int small_products_threshold, int medium_products_threshold,
    uint8_t* __restrict__ d_tiny_flags, uint8_t* __restrict__ d_small_flags,
    uint8_t* __restrict__ d_medium_flags, uint8_t* __restrict__ d_large_flags
){
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= nx) return;

    const int R_start = R_rowptr[x];
    const int R_end = R_rowptr[x + 1];
    const int row_deg = R_end - R_start;

    constexpr int MAX_ROW_PRODUCTS = 0x7fffffff;
    long long fanout_sum = 0;
    for (int p = R_start; p < R_end; ++p) {
        const int y = R_col[p];
        fanout_sum += (long long)S_deg[y];
        if (fanout_sum >= (long long)MAX_ROW_PRODUCTS) {
            fanout_sum = (long long)MAX_ROW_PRODUCTS;
            break;
        }
    }

    gjp_set_sparse_rowbin_flags(
        (int)fanout_sum, row_deg,
        tiny_products_threshold, small_products_threshold, medium_products_threshold,
        d_tiny_flags, d_small_flags, d_medium_flags, d_large_flags,
        x);
}

static __global__ void mark_sparse_rowbin_flags_from_csr_block_degs(
    int nx,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_deg,
    int tiny_products_threshold, int small_products_threshold, int medium_products_threshold,
    uint8_t* __restrict__ d_tiny_flags, uint8_t* __restrict__ d_small_flags,
    uint8_t* __restrict__ d_medium_flags, uint8_t* __restrict__ d_large_flags
){
    const int x = (int)blockIdx.x;
    if (x >= nx) return;

    const int R_start = R_rowptr[x];
    const int R_end = R_rowptr[x + 1];
    const int row_deg = R_end - R_start;

    constexpr unsigned long long MAX_ROW_PRODUCTS = 0x7fffffffULL;
    unsigned long long local_sum = 0;
    for (int p = R_start + threadIdx.x; p < R_end; p += blockDim.x) {
        const int y = R_col[p];
        local_sum += (unsigned long long)S_deg[y];
        if (local_sum >= MAX_ROW_PRODUCTS) {
            local_sum = MAX_ROW_PRODUCTS;
            break;
        }
    }

    using BlockReduce = cub::BlockReduce<unsigned long long, SPARSE_ROWBIN_BLOCK_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    unsigned long long products_sum = BlockReduce(temp_storage).Sum(local_sum);
    if (threadIdx.x == 0) {
        if (products_sum > MAX_ROW_PRODUCTS) products_sum = MAX_ROW_PRODUCTS;
        gjp_set_sparse_rowbin_flags(
            (int)products_sum, row_deg,
            tiny_products_threshold, small_products_threshold, medium_products_threshold,
            d_tiny_flags, d_small_flags, d_medium_flags, d_large_flags,
            x);
    }
}

inline bool csr_has_unit_row_degree(const CSRMat& csr, cudaStream_t stream)
{
    if (csr.nrow <= 0 || csr.d_row_ptr == nullptr ||
        static_cast<uint64_t>(csr.nnz) != static_cast<uint64_t>(csr.nrow)) {
        return false;
    }

    uint32_t* d_violation = nullptr;
    uint32_t h_violation = 0;
    CHECK_CUDA(cudaMallocAsync(&d_violation, sizeof(uint32_t), stream));
    CHECK_CUDA(cudaMemsetAsync(d_violation, 0, sizeof(uint32_t), stream));
    find_non_unit_csr_row_degree<<<div_up(csr.nrow, 256), 256, 0, stream>>>(csr.d_row_ptr, csr.nrow, d_violation);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpyAsync(&h_violation, d_violation, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFreeAsync(d_violation, stream));
    return h_violation == 0;
}

inline void populate_dt_sparsebmm_rowbin_metadata_unit_s(
    CSRSelectResult& out,
    cudaStream_t stream,
    bool retain_rowbin_flags = true)
{
    const int nx = out.nx;
    if (nx <= 0 || out.R_full.d_row_ptr == nullptr) return;

    uint8_t* d_flags = nullptr;
    uint32_t* d_counts = nullptr;
    uint64_t* d_product_sums = nullptr;
    uint64_t* d_rowdeg_sums = nullptr;
    uint32_t h_counts[4] = {0, 0, 0, 0};
    uint64_t h_product_sums[4] = {0, 0, 0, 0};
    uint64_t h_rowdeg_sums[4] = {0, 0, 0, 0};

    if (retain_rowbin_flags) {
        CHECK_CUDA(cudaMallocAsync(&d_flags, sizeof(uint8_t) * (size_t)nx * 4u, stream));
    }
    CHECK_CUDA(cudaMallocAsync(&d_counts, sizeof(uint32_t) * 4u, stream));
    CHECK_CUDA(cudaMallocAsync(&d_product_sums, sizeof(uint64_t) * 4u, stream));
    CHECK_CUDA(cudaMallocAsync(&d_rowdeg_sums, sizeof(uint64_t) * 4u, stream));
    CHECK_CUDA(cudaMemsetAsync(d_counts, 0, sizeof(uint32_t) * 4u, stream));
    CHECK_CUDA(cudaMemsetAsync(d_product_sums, 0, sizeof(uint64_t) * 4u, stream));
    CHECK_CUDA(cudaMemsetAsync(d_rowdeg_sums, 0, sizeof(uint64_t) * 4u, stream));

    uint8_t* d_tiny = retain_rowbin_flags ? d_flags : nullptr;
    uint8_t* d_small = retain_rowbin_flags ? d_tiny + nx : nullptr;
    uint8_t* d_medium = retain_rowbin_flags ? d_small + nx : nullptr;
    uint8_t* d_large = retain_rowbin_flags ? d_medium + nx : nullptr;
    if (retain_rowbin_flags) {
        accumulate_sparse_rowbin_stats_unit_s<true>
            <<<div_up(nx, 256), 256, 0, stream>>>(
                nx,
                out.R_full.d_row_ptr,
                dt_sparsebmm::TINY_PRODUCTS_THRESHOLD,
                dt_sparsebmm::SMALL_PRODUCTS_THRESHOLD,
                dt_sparsebmm::MEDIUM_PRODUCTS_THRESHOLD,
                d_counts, d_product_sums, d_rowdeg_sums,
                d_tiny, d_small, d_medium, d_large);
    } else {
        accumulate_sparse_rowbin_stats_unit_s<false>
            <<<div_up(nx, 256), 256, 0, stream>>>(
                nx,
                out.R_full.d_row_ptr,
                dt_sparsebmm::TINY_PRODUCTS_THRESHOLD,
                dt_sparsebmm::SMALL_PRODUCTS_THRESHOLD,
                dt_sparsebmm::MEDIUM_PRODUCTS_THRESHOLD,
                d_counts, d_product_sums, d_rowdeg_sums,
                nullptr, nullptr, nullptr, nullptr);
    }
    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaMemcpyAsync(h_counts, d_counts, sizeof(h_counts), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_product_sums, d_product_sums, sizeof(h_product_sums), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_rowdeg_sums, d_rowdeg_sums, sizeof(h_rowdeg_sums), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    out.sparse_rows_tiny = h_counts[0];
    out.sparse_rows_small = h_counts[1];
    out.sparse_rows_medium = h_counts[2];
    out.sparse_rows_large = h_counts[3];
    out.sparse_products_tiny = h_product_sums[0];
    out.sparse_products_small = h_product_sums[1];
    out.sparse_products_medium = h_product_sums[2];
    out.sparse_products_large = h_product_sums[3];
    out.sparse_rowdeg_large = h_rowdeg_sums[3];
    if (retain_rowbin_flags) {
        out.sparse_rowbin_meta.d_flags_storage = d_flags;
        out.sparse_rowbin_meta.d_tiny_flags = d_tiny;
        out.sparse_rowbin_meta.d_small_flags = d_small;
        out.sparse_rowbin_meta.d_medium_flags = d_medium;
        out.sparse_rowbin_meta.d_large_flags = d_large;
        out.sparse_rowbin_meta.available = true;
    }

    out.outJ_exact = static_cast<uint64_t>(out.R_full.nnz);
    const double pair_space = static_cast<double>(out.nx) * out.nz;
    const double lambda_pair = static_cast<double>(out.outJ_exact) / std::max(1.0, pair_space);
    out.outP_est = std::min(pair_space, std::max(1.0, pair_space * saturated_poisson_hit_probability(lambda_pair)));
    out.choice = AlgoChoice::ALG_DT_SparseBMM;

    CHECK_CUDA(cudaFreeAsync(d_counts, stream));
    CHECK_CUDA(cudaFreeAsync(d_product_sums, stream));
    CHECK_CUDA(cudaFreeAsync(d_rowdeg_sums, stream));
}

inline void populate_dt_sparsebmm_rowbin_flags_from_csr(CSRSelectResult& out, cudaStream_t stream, const int* d_degS) {
    const int nx = out.nx;
    if (nx <= 0 ||
        out.R_full.d_row_ptr == nullptr ||
        out.R_full.d_col_idx == nullptr ||
        out.S_full.d_row_ptr == nullptr) {
        return;
    }

    uint8_t* d_sparse_rowbin_flags_storage = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_sparse_rowbin_flags_storage, sizeof(uint8_t) * (size_t)nx * 4u, stream));

    uint8_t* d_sparse_tiny_flags = d_sparse_rowbin_flags_storage;
    uint8_t* d_sparse_small_flags = d_sparse_tiny_flags + nx;
    uint8_t* d_sparse_medium_flags = d_sparse_small_flags + nx;
    uint8_t* d_sparse_large_flags = d_sparse_medium_flags + nx;

    const bool use_block_parallel = dt_sparsebmm::use_block_parallel_rowbin(nx, (int)out.R_full.nnz);
    if (use_block_parallel) {
        mark_sparse_rowbin_flags_from_csr_block_degs
            <<<nx, SPARSE_ROWBIN_BLOCK_THREADS, 0, stream>>>(
                nx,
                out.R_full.d_row_ptr, out.R_full.d_col_idx,
                d_degS,
                dt_sparsebmm::TINY_PRODUCTS_THRESHOLD,
                dt_sparsebmm::SMALL_PRODUCTS_THRESHOLD,
                dt_sparsebmm::MEDIUM_PRODUCTS_THRESHOLD,
                d_sparse_tiny_flags, d_sparse_small_flags, d_sparse_medium_flags, d_sparse_large_flags);
    } else {
        mark_sparse_rowbin_flags_from_csr_degs<<<div_up(nx, 256), 256, 0, stream>>>(
            nx,
            out.R_full.d_row_ptr, out.R_full.d_col_idx,
            d_degS,
            dt_sparsebmm::TINY_PRODUCTS_THRESHOLD,
            dt_sparsebmm::SMALL_PRODUCTS_THRESHOLD,
            dt_sparsebmm::MEDIUM_PRODUCTS_THRESHOLD,
            d_sparse_tiny_flags, d_sparse_small_flags, d_sparse_medium_flags, d_sparse_large_flags);
    }
    CHECK_CUDA(cudaGetLastError());

    out.sparse_rowbin_meta.d_flags_storage = d_sparse_rowbin_flags_storage;
    out.sparse_rowbin_meta.d_tiny_flags = d_sparse_tiny_flags;
    out.sparse_rowbin_meta.d_small_flags = d_sparse_small_flags;
    out.sparse_rowbin_meta.d_medium_flags = d_sparse_medium_flags;
    out.sparse_rowbin_meta.d_large_flags = d_sparse_large_flags;
    out.sparse_rowbin_meta.available = (d_sparse_rowbin_flags_storage != nullptr);
}

}  // namespace gjp::cost_model
