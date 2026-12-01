/*
 * MIT License
 *
 * Copyright (c) 2023 Bowen Wu
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <cuco/hash_functions.cuh>
#include <cuco/operator.hpp>
#include <cuco/pair.cuh>
#include <cuco/probing_scheme.cuh>
#include <cuco/static_set.cuh>

#include <gjp/common/cuda_utils.cuh>

/*
 * Hash group-by (HGB), adapted from src/cuda/operators/groupby/groupby_hash.cu of the authors' code for GROUP BY (x, z) SUM(contribution).
 * We pack the two int32 group columns into the single 8-byte group key of the original and keep only the int64 SUM numerator.
 *
 * Source code: https://github.com/BowenforGit/sigmod25-reprod
 * Reference: Bowen Wu, Dimitrios Koutsoukos, and Gustavo Alonso. 2025. Efficiently Processing Joins and Grouped Aggregations on GPUs.
 *            In Proc. ACM Manag. of Data 3, 1 (SIGMOD '25), https://doi.org/10.1145/3709689
 */

namespace baselines::phj_tr::hgb {

class StreamWallTimer {
public:
    explicit StreamWallTimer(cudaStream_t stream) : stream_(stream)
    {
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        start_ = std::chrono::high_resolution_clock::now();
    }

    double stop()
    {
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - start_).count();
    }

private:
    cudaStream_t stream_;
    std::chrono::high_resolution_clock::time_point start_;
};

__host__ __device__ __forceinline__ std::uint64_t pack_pair(int x, int z)
{
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(x)) << 32) | static_cast<std::uint32_t>(z);
}

__host__ __device__ __forceinline__ int unpack_x(std::uint64_t key)
{
    return static_cast<int>(static_cast<std::uint32_t>(key >> 32));
}

__host__ __device__ __forceinline__ int unpack_z(std::uint64_t key)
{
    return static_cast<int>(static_cast<std::uint32_t>(key));
}

struct HGBSumResult {
    std::uint64_t* d_group_keys = nullptr;
    std::int64_t* d_numerators = nullptr;
    std::size_t group_count = 0;
    double setup_ms = 0.0;
    double group_id_ms = 0.0;
    double aggregation_ms = 0.0;
    double output_count_d2h_ms = 0.0;
    bool used_shared_aggregation = false;

    void free_async(cudaStream_t stream)
    {
        if (d_group_keys != nullptr) CHECK_CUDA(cudaFreeAsync(d_group_keys, stream));
        if (d_numerators != nullptr) CHECK_CUDA(cudaFreeAsync(d_numerators, stream));
        d_group_keys = nullptr;
        d_numerators = nullptr;
        group_count = 0;
    }
};

struct ValueFilterResult {
    std::uint64_t* d_group_keys = nullptr;
    std::int64_t* d_numerators = nullptr;
    std::size_t count = 0;
    std::size_t capacity = 0;
    double filter_ms = 0.0;
    double output_count_d2h_ms = 0.0;

    void free_async(cudaStream_t stream)
    {
        if (d_group_keys != nullptr) CHECK_CUDA(cudaFreeAsync(d_group_keys, stream));
        if (d_numerators != nullptr) CHECK_CUDA(cudaFreeAsync(d_numerators, stream));
        d_group_keys = nullptr;
        d_numerators = nullptr;
        count = 0;
        capacity = 0;
    }
};

__device__ __forceinline__ void hgb_atomic_add_i64(std::int64_t* address, std::int64_t value)
{
    atomicAdd(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value));
}

struct PackedKeyIndexEqual {
    const std::uint64_t* keys;

    __device__ bool operator()(int lhs, int rhs) const
    {
        return keys[lhs] == keys[rhs];
    }
};

struct PackedKeyIndexHasher {
    const std::uint64_t* keys;

    __device__ std::uint64_t operator()(int index) const
    {
        return cuco::default_hash_function<std::uint64_t>{}(keys[index]);
    }
};

template <typename SetRef>
__global__ void compute_packed_group_ids_kernel(
    SetRef set_ref,
    const std::uint64_t* __restrict__ input_keys, std::size_t input_count,
    std::uint64_t* __restrict__ output_keys,
    int* __restrict__ sparse_group_ids, int* __restrict__ group_id_locations,
    unsigned int* __restrict__ num_groups, unsigned int group_capacity,
    unsigned int* __restrict__ overflow)
{
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (index < input_count) {
        auto result = set_ref.insert_and_find(static_cast<int>(index));
        if (result.second) {
            const unsigned int gid = atomicAdd(num_groups, 1u);
            if (gid < group_capacity) {
                sparse_group_ids[index] = static_cast<int>(gid);
                output_keys[gid] = input_keys[index];
            } else {
                atomicExch(overflow, 1u);
            }
        }
        group_id_locations[index] = *result.first;
        index += stride;
    }
}

__global__ void aggregate_sum_global_kernel(
    std::size_t input_count,
    const int* __restrict__ sparse_group_ids, const int* __restrict__ group_id_locations,
    const std::int64_t* __restrict__ contribution,
    std::int64_t* __restrict__ output_numerators)
{
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (index < input_count) {
        const int representative = group_id_locations[index];
        const int gid = sparse_group_ids[representative];
        hgb_atomic_add_i64(&output_numerators[gid], contribution[index]);
        index += stride;
    }
}

__global__ void aggregate_sum_shared_kernel(
    std::size_t input_count, int num_groups,
    const int* __restrict__ sparse_group_ids, const int* __restrict__ group_id_locations,
    const std::int64_t* __restrict__ contribution,
    std::int64_t* __restrict__ output_numerators)
{
    extern __shared__ std::int64_t local_numerators[];
    for (int gid = threadIdx.x; gid < num_groups; gid += blockDim.x) {
        local_numerators[gid] = 0;
    }
    __syncthreads();

    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (index < input_count) {
        const int representative = group_id_locations[index];
        const int gid = sparse_group_ids[representative];
        hgb_atomic_add_i64(&local_numerators[gid], contribution[index]);
        index += stride;
    }
    __syncthreads();

    for (int gid = threadIdx.x; gid < num_groups; gid += blockDim.x) {
        if (local_numerators[gid] != 0) {
            hgb_atomic_add_i64(&output_numerators[gid], local_numerators[gid]);
        }
    }
}

__global__ void filter_value_groups_kernel(
    const std::uint64_t* __restrict__ input_keys, const std::int64_t* __restrict__ input_numerators,
    std::size_t input_count,
    std::uint64_t* __restrict__ output_keys, std::int64_t* __restrict__ output_numerators,
    unsigned long long* __restrict__ output_count)
{
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (index < input_count) {
        const std::uint64_t key = input_keys[index];
        if (unpack_x(key) != unpack_z(key)) {
            const auto out = atomicAdd(output_count, 1ull);
            output_keys[out] = key;
            output_numerators[out] = input_numerators[index];
        }
        index += stride;
    }
}

static inline int grid_for(std::size_t count, int block)
{
    if (count == 0) return 0;
    const std::size_t blocks = (count + block - 1) / block;
    return static_cast<int>(std::min<std::size_t>(blocks, 65535));
}

static inline HGBSumResult run_sum(
    const std::uint64_t* d_group_keys, const std::int64_t* d_contribution, std::size_t input_count,
    std::size_t groups_upper_bound,
    cudaStream_t stream)
{
    HGBSumResult output;
    if (input_count == 0) return output;
    if (input_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("PHJ-TR+HGB value input exceeds the original int32 group-ID limit");
    }
    groups_upper_bound = std::max<std::size_t>(1, std::min(groups_upper_bound, input_count));
    if (groups_upper_bound > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
        throw std::runtime_error("PHJ-TR+HGB value group bound exceeds uint32");
    }

    constexpr long double load_factor = 0.25L;
    const std::size_t map_capacity = static_cast<std::size_t>(std::ceil(
        static_cast<long double>(std::max<std::size_t>(4096, groups_upper_bound)) /
        load_factor));
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    (void)total_bytes;
    const long double footprint =
        static_cast<long double>(input_count) * (2 * sizeof(int)) +
        static_cast<long double>(groups_upper_bound) *
            (sizeof(std::uint64_t) + sizeof(std::int64_t)) +
        static_cast<long double>(map_capacity) * 8.0L;
    if (footprint > static_cast<long double>(free_bytes) * 0.80L) {
        throw std::runtime_error("PHJ-TR+HGB value working set exceeds the 80% memory budget");
    }

    int* d_sparse_group_ids = nullptr;
    int* d_group_id_locations = nullptr;
    unsigned int* d_num_groups = nullptr;
    unsigned int* d_overflow = nullptr;
    StreamWallTimer setup_timer(stream);
    CHECK_CUDA(cudaMallocAsync(&d_sparse_group_ids, sizeof(int) * input_count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_group_id_locations, sizeof(int) * input_count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_num_groups, sizeof(unsigned int), stream));
    CHECK_CUDA(cudaMallocAsync(&d_overflow, sizeof(unsigned int), stream));
    CHECK_CUDA(cudaMallocAsync(&output.d_group_keys, sizeof(std::uint64_t) * groups_upper_bound, stream));
    CHECK_CUDA(cudaMallocAsync(&output.d_numerators, sizeof(std::int64_t) * groups_upper_bound, stream));
    CHECK_CUDA(cudaMemsetAsync(d_num_groups, 0, sizeof(unsigned int), stream));
    CHECK_CUDA(cudaMemsetAsync(d_overflow, 0, sizeof(unsigned int), stream));
    CHECK_CUDA(cudaMemsetAsync(output.d_numerators, 0, sizeof(std::int64_t) * groups_upper_bound, stream));

    constexpr int empty_key = -1;
    using Probing = cuco::linear_probing<1, PackedKeyIndexHasher>;
    cuco::static_set set{
        groups_upper_bound,
        static_cast<double>(load_factor),
        cuco::empty_key{empty_key},
        PackedKeyIndexEqual{d_group_keys},
        Probing{PackedKeyIndexHasher{d_group_keys}}};
    CHECK_CUDA(cudaDeviceSynchronize());
    output.setup_ms = setup_timer.stop();

    constexpr int block = 256;
    const int grid = grid_for(input_count, block);
    StreamWallTimer group_id_timer(stream);
    auto insert_ref = set.ref(cuco::insert_and_find);
    compute_packed_group_ids_kernel<<<grid, block, 0, stream>>>(
        insert_ref, d_group_keys, input_count,
        output.d_group_keys, d_sparse_group_ids, d_group_id_locations,
        d_num_groups, static_cast<unsigned int>(groups_upper_bound), d_overflow);
    CHECK_CUDA(cudaGetLastError());
    output.group_id_ms = group_id_timer.stop();

    unsigned int h_num_groups = 0;
    unsigned int h_overflow = 0;
    StreamWallTimer count_copy_timer(stream);
    CHECK_CUDA(cudaMemcpyAsync(&h_num_groups, d_num_groups, sizeof(h_num_groups), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&h_overflow, d_overflow, sizeof(h_overflow), cudaMemcpyDeviceToHost, stream));
    output.output_count_d2h_ms = count_copy_timer.stop();
    if (h_overflow != 0 || h_num_groups > groups_upper_bound) {
        throw std::runtime_error("PHJ-TR+HGB value groups_upper_bound was too small");
    }
    output.group_count = h_num_groups;

    if (output.group_count > 0) {
        int device = 0;
        int max_shared_bytes = 0;
        CHECK_CUDA(cudaGetDevice(&device));
        CHECK_CUDA(cudaDeviceGetAttribute(&max_shared_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        const std::size_t shared_group_limit = std::min<std::size_t>(
            static_cast<std::size_t>(max_shared_bytes) /
                sizeof(std::int64_t),
            16384);
        output.used_shared_aggregation = output.group_count <= shared_group_limit;
        StreamWallTimer aggregation_timer(stream);
        if (output.used_shared_aggregation) {
            const std::size_t shared_bytes = output.group_count * sizeof(std::int64_t);
            int multiprocessors = 0;
            CHECK_CUDA(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
            int active_blocks = 1;
            if (shared_bytes > 48 * 1024) {
                CHECK_CUDA(cudaFuncSetAttribute(
                    aggregate_sum_shared_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(shared_bytes)));
            }
            CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active_blocks, aggregate_sum_shared_kernel,
                1024, shared_bytes));
            const int aggregate_grid = std::max(1, multiprocessors * active_blocks);
            aggregate_sum_shared_kernel<<<
                aggregate_grid, 1024, shared_bytes, stream>>>(
                    input_count, static_cast<int>(output.group_count),
                    d_sparse_group_ids, d_group_id_locations,
                    d_contribution, output.d_numerators);
        } else {
            aggregate_sum_global_kernel<<<
                grid_for(input_count, 1024), 1024, 0, stream>>>(
                    input_count, d_sparse_group_ids,
                    d_group_id_locations, d_contribution,
                    output.d_numerators);
        }
        CHECK_CUDA(cudaGetLastError());
        output.aggregation_ms = aggregation_timer.stop();
    }

    CHECK_CUDA(cudaFreeAsync(d_sparse_group_ids, stream));
    CHECK_CUDA(cudaFreeAsync(d_group_id_locations, stream));
    CHECK_CUDA(cudaFreeAsync(d_num_groups, stream));
    CHECK_CUDA(cudaFreeAsync(d_overflow, stream));
    return output;
}

static inline ValueFilterResult filter_value_groups(const HGBSumResult& input, cudaStream_t stream)
{
    ValueFilterResult output;
    if (input.group_count == 0) return output;
    StreamWallTimer filter_timer(stream);
    output.capacity = input.group_count;
    CHECK_CUDA(cudaMallocAsync(&output.d_group_keys, sizeof(std::uint64_t) * output.capacity, stream));
    CHECK_CUDA(cudaMallocAsync(&output.d_numerators, sizeof(std::int64_t) * output.capacity, stream));
    unsigned long long* d_count = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_count, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMemsetAsync(d_count, 0, sizeof(unsigned long long), stream));
    filter_value_groups_kernel<<<
        grid_for(input.group_count, 256), 256, 0, stream>>>(
            input.d_group_keys, input.d_numerators,
            input.group_count,
            output.d_group_keys, output.d_numerators, d_count);
    CHECK_CUDA(cudaGetLastError());
    output.filter_ms = filter_timer.stop();

    unsigned long long h_count = 0;
    StreamWallTimer copy_timer(stream);
    CHECK_CUDA(cudaMemcpyAsync(&h_count, d_count, sizeof(h_count), cudaMemcpyDeviceToHost, stream));
    output.output_count_d2h_ms = copy_timer.stop();
    output.count = static_cast<std::size_t>(h_count);
    CHECK_CUDA(cudaFreeAsync(d_count, stream));
    return output;
}

}  // namespace baselines::phj_tr::hgb
