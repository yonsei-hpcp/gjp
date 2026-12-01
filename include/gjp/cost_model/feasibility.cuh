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

namespace gjp::cost_model {

inline int align_up(int x, int a) { return ((x + a - 1) / a) * a; }

__global__ void count_sorted_distinct_values(
    const int* __restrict__ sorted_values, int count,
    int* __restrict__ distinct_count)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int is_distinct_head = (i < count && (i == 0 || sorted_values[i] != sorted_values[i - 1])) ? 1 : 0;
    using BlockReduce = cub::BlockReduce<int, 256>;
    __shared__ typename BlockReduce::TempStorage reduce_storage;
    const int block_distinct_count = BlockReduce(reduce_storage).Sum(is_distinct_head);
    if (threadIdx.x == 0 && block_distinct_count > 0) {
        atomicAdd(distinct_count, block_distinct_count);
    }
}

// Distinct values of an outer column, for the orientation selection.
inline int count_distinct_outer_values_gpu(const int* d_values, int count, cudaStream_t stream)
{
    if (d_values == nullptr || count <= 0) return 0;

    int* d_sorted = nullptr;
    int* d_distinct_count = nullptr;
    void* d_sort_temp = nullptr;
    size_t sort_temp_bytes = 0;

    CHECK_CUDA(cudaMallocAsync(&d_sorted, sizeof(int) * (size_t)count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_distinct_count, sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(d_distinct_count, 0, sizeof(int), stream));

    CHECK_CUDA(cub::DeviceRadixSort::SortKeys(nullptr, sort_temp_bytes, d_values, d_sorted, count, 0, 32, stream));
    if (sort_temp_bytes > 0) {
        CHECK_CUDA(cudaMallocAsync(&d_sort_temp, sort_temp_bytes, stream));
    }
    CHECK_CUDA(cub::DeviceRadixSort::SortKeys(d_sort_temp, sort_temp_bytes, d_values, d_sorted, count, 0, 32, stream));

    count_sorted_distinct_values<<<div_up(count, 256), 256, 0, stream>>>(d_sorted, count, d_distinct_count);
    CHECK_CUDA(cudaGetLastError());

    int host_distinct_count = 0;
    CHECK_CUDA(cudaMemcpyAsync(&host_distinct_count, d_distinct_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    if (d_sort_temp != nullptr) CHECK_CUDA(cudaFreeAsync(d_sort_temp, stream));
    CHECK_CUDA(cudaFreeAsync(d_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_distinct_count, stream));
    return host_distinct_count;
}

inline double outer_selector_memory_budget_bytes() {
    return 20.0 * 1024.0 * 1024.0 * 1024.0;
}

constexpr double DENSE_MEMORY_BUDGET_FRACTION = 0.95;

// DenseWIT and HGEMM are not estimated when the dense probe work |X| * |Z| * words exceeds that of a 15000^3 input (Empirical value)
inline bool dense_probe_work_exceeds_reference_crossover(int nx, int ny, int nz) {
    if (nx <= 0 || ny <= 0 || nz <= 0) return false;

    const uint64_t pair_space = (uint64_t)nx * (uint64_t)nz;
    const uint64_t words_y = ((uint64_t)ny + 31u) >> 5;
    const long double dense_probe_words = (long double)pair_space * (long double)words_y;

    constexpr uint64_t DENSE_PROBE_CROSSOVER_DIM = 15000ULL;
    constexpr uint64_t DENSE_PROBE_CROSSOVER_WORDS = (DENSE_PROBE_CROSSOVER_DIM + 31ULL) >> 5;
    constexpr long double DENSE_PROBE_CROSSOVER_WORK =
        (long double)DENSE_PROBE_CROSSOVER_DIM *
        (long double)DENSE_PROBE_CROSSOVER_DIM *
        (long double)DENSE_PROBE_CROSSOVER_WORDS;

    return dense_probe_words >= DENSE_PROBE_CROSSOVER_WORK;
}

// The selector skips DenseWIT and HGEMM when it exceeds the DT-SparseBMM estimate.
inline double estimate_dense_bitvector_build_lower_bound_ms(
    int nx, int ny, int nz,
    int nnzR, int nnzS,
    const CostParams& P = RTX3090
) {
    if (nx <= 0 || ny <= 0 || nz <= 0) return 0.0;

    const int words_y = (ny + 31) >> 5;
    const int dense_words = align_up(words_y, 8);
    const uint64_t aligned_z = (uint64_t)align_up(nz, 32);
    const uint64_t aligned_x = (uint64_t)align_up(nx, 32) + 32ULL;
    const long double bitvector_words = (long double)dense_words * (long double)(aligned_x + aligned_z);
    const long double bitvector_bytes = bitvector_words * (long double)sizeof(uint32_t);

    const double clear_ms =
        (double)(bitvector_bytes /
                 ((long double)std::max(1e-9, (double)P.hgemm_memset_GBps) * 1.0e9L) *
                 1.0e3L);
    const double scatter_ms =
        ((double)std::max(0, nnzR) + (double)std::max(0, nnzS)) /
        std::max(1e-9, (double)P.hgemm_tuple_scatter_tuples_s) * 1.0e3;

    return clear_ms + scatter_ms;
}

constexpr double POISSON_HIT_PROB_SATURATION_LAMBDA = 40.0;

inline double saturated_poisson_hit_probability(double lambda) {
    if (lambda <= 0.0) return 0.0;
    // exp(-40) is ~4e-18, so 1-exp(-lambda) is effectively saturated at 1.0.
    return (lambda >= POISSON_HIT_PROB_SATURATION_LAMBDA) ? 1.0 : -std::expm1(-lambda);
}

}  // namespace gjp::cost_model
