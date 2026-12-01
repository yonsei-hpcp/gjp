#pragma once

#include <cuco/static_map.cuh>
#include <cuco/pair.cuh>
#include <cuco/operator.hpp>
#include <cuco/probing_scheme.cuh>
#include <cuco/hash_functions.cuh>
#include <cuda/atomic>
#include <cuda/std/functional>
#include <cub/block/block_reduce.cuh>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <algorithm>
#include <cmath>

#include <gjp/common/cuda_utils.cuh>

namespace baselines::phj_tr {

// Sampled estimate of |R join S| that sizes the PHJ-TR output buffer; this estimator is not part of the original PHJ-TR.
// It joins the keys selected by a hash sample with cuco::static_map and scales the count, retries a sample with no match at twice the rate, and falls back to a prefix estimate.
inline int div_up_int(int a, int b) { return (a + b - 1) / b; }

inline int cal_sample_bits(std::size_t nS, std::size_t base_sample_size)
{
    int bits = 0;
    while (bits < 30 && (nS >> bits) > base_sample_size) bits++;
    return bits;
}

template<int BLOCK, class MapInsertRef>
__global__ void build_sample_counts_kernel(
    MapInsertRef map_ref,
    const int* __restrict__ d_Sy, std::size_t nS,
    uint32_t sample_mask
){
    cuco::default_hash_function<int> hasher{};

    std::size_t idx = (std::size_t)blockIdx.x * BLOCK + threadIdx.x;
    std::size_t stride = (std::size_t)gridDim.x * BLOCK;

    while (idx < nS) {
        int y = d_Sy[idx];
        uint32_t h = (uint32_t)hasher(y);
        if ((h & sample_mask) == 0u) {
            auto [slot, is_new] = map_ref.insert_and_find(cuco::pair<int, uint32_t>{y, 1u});
            if (!is_new) {
                auto ref = cuda::atomic_ref<uint32_t>{slot->second};
                ref.fetch_add(1u, cuda::memory_order_relaxed);
            }
        }
        idx += stride;
    }
}

template<int BLOCK, class MapFindRef>
__global__ void probe_and_sum_kernel(
    MapFindRef map_ref,
    const int* __restrict__ d_Ry, std::size_t nR,
    uint32_t sample_mask,
    unsigned long long* __restrict__ d_sum
){
    using BlockReduce = cub::BlockReduce<unsigned long long, BLOCK>;
    __shared__ typename BlockReduce::TempStorage temp;

    cuco::default_hash_function<int> hasher{};

    std::size_t idx = (std::size_t)blockIdx.x * BLOCK + threadIdx.x;
    std::size_t stride = (std::size_t)gridDim.x * BLOCK;

    unsigned long long local = 0;

    while (idx < nR) {
        int y = d_Ry[idx];
        uint32_t h = (uint32_t)hasher(y);
        if ((h & sample_mask) == 0u) {
            auto it = map_ref.find(y);
            if (it != map_ref.end()) local += (unsigned long long)it->second;
        }
        idx += stride;
    }

    unsigned long long block_sum = BlockReduce(temp).Sum(local);
    if (threadIdx.x == 0) atomicAdd(d_sum, block_sum);
}

template<int BLOCK, class MapInsertRef>
__global__ void build_counts_prefix_kernel(MapInsertRef map_ref, const int* __restrict__ d_keys, std::size_t n){
    std::size_t idx = (std::size_t)blockIdx.x * BLOCK + threadIdx.x;
    std::size_t stride = (std::size_t)gridDim.x * BLOCK;

    while (idx < n) {
        int k = d_keys[idx];
        auto [slot, is_new] = map_ref.insert_and_find(cuco::pair<int, uint32_t>{k, 1u});
        if (!is_new) {
            auto ref = cuda::atomic_ref<uint32_t>{slot->second};
            ref.fetch_add(1u, cuda::memory_order_relaxed);
        }
        idx += stride;
    }
}

template<int BLOCK, class MapFindRef>
__global__ void probe_sum_prefix_kernel(
    MapFindRef map_ref,
    const int* __restrict__ d_keys, std::size_t n,
    unsigned long long* __restrict__ d_sum
){
    using BlockReduce = cub::BlockReduce<unsigned long long, BLOCK>;
    __shared__ typename BlockReduce::TempStorage temp;

    std::size_t idx = (std::size_t)blockIdx.x * BLOCK + threadIdx.x;
    std::size_t stride = (std::size_t)gridDim.x * BLOCK;

    unsigned long long local = 0;
    while (idx < n) {
        int k = d_keys[idx];
        auto it = map_ref.find(k);
        if (it != map_ref.end()) local += (unsigned long long)it->second;
        idx += stride;
    }

    unsigned long long block_sum = BlockReduce(temp).Sum(local);
    if (threadIdx.x == 0) atomicAdd(d_sum, block_sum);
}

inline unsigned long long run_sample_once(
    const int* d_Ry, std::size_t nR,
    const int* d_Sy, std::size_t nS,
    int sample_bits
){
    uint32_t sample_mask = (sample_bits == 0) ? 0u : ((1u << sample_bits) - 1u);
    std::size_t sample_rate = (std::size_t)1u << sample_bits;

    std::size_t sampled_rows = (nS + sample_rate - 1) / sample_rate;

    constexpr double MAP_LOAD_FACTOR = 0.5;
    std::size_t capacity = (std::size_t)std::ceil((double)sampled_rows / MAP_LOAD_FACTOR);
    capacity = std::max<std::size_t>(capacity, 1);

    using Key   = int;
    using Count = uint32_t;

    Key   constexpr empty_key   = std::numeric_limits<Key>::min();
    Count constexpr empty_value = static_cast<Count>(-1);

    using Probing = cuco::linear_probing<1, cuco::default_hash_function<Key>>;

    cuco::static_map map{
        capacity,
        cuco::empty_key{empty_key},
        cuco::empty_value{empty_value},
        cuda::std::equal_to<Key>{},
        Probing{}
    };

    auto ins_ref  = map.ref(cuco::insert_and_find);
    auto find_ref = map.ref(cuco::find);

    unsigned long long* d_sum = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sum, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_sum, 0, sizeof(unsigned long long)));

    constexpr int BLOCK = 256;
    int gridS = std::min<int>(div_up_int((int)nS, BLOCK), 65535);
    int gridR = std::min<int>(div_up_int((int)nR, BLOCK), 65535);

    build_sample_counts_kernel<BLOCK><<<gridS, BLOCK>>>(ins_ref, d_Sy, nS, sample_mask);
    probe_and_sum_kernel<BLOCK><<<gridR, BLOCK>>>(find_ref, d_Ry, nR, sample_mask, d_sum);

    unsigned long long h_sum = 0;
    CHECK_CUDA(cudaMemcpy(&h_sum, d_sum, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_sum));

    return (sample_bits == 0) ? h_sum : (h_sum << sample_bits);
}

inline unsigned long long run_prefix_fallback(
    const int* d_Ry, std::size_t nR,
    const int* d_Sy, std::size_t nS,
    std::size_t K
){
    std::size_t k = std::min<std::size_t>(K, std::min(nR, nS));
    if (k == 0) return 0ull;

    constexpr double MAP_LOAD_FACTOR = 0.5;
    std::size_t capacity = (std::size_t)std::ceil((double)k / MAP_LOAD_FACTOR);
    capacity = std::max<std::size_t>(capacity, 1);

    using Key   = int;
    using Count = uint32_t;

    Key   constexpr empty_key   = std::numeric_limits<Key>::min();
    Count constexpr empty_value = static_cast<Count>(-1);

    using Probing = cuco::linear_probing<1, cuco::default_hash_function<int>>;

    cuco::static_map map{
        capacity,
        cuco::empty_key{empty_key},
        cuco::empty_value{empty_value},
        cuda::std::equal_to<Key>{},
        Probing{}
    };

    auto ins_ref  = map.ref(cuco::insert_and_find);
    auto find_ref = map.ref(cuco::find);

    unsigned long long* d_sum = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sum, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_sum, 0, sizeof(unsigned long long)));

    constexpr int BLOCK = 256;
    int grid = std::min<int>(div_up_int((int)k, BLOCK), 65535);

    build_counts_prefix_kernel<BLOCK><<<grid, BLOCK>>>(ins_ref, d_Ry, k);
    probe_sum_prefix_kernel<BLOCK><<<grid, BLOCK>>>(find_ref, d_Sy, k, d_sum);

    unsigned long long h_sum = 0;
    CHECK_CUDA(cudaMemcpy(&h_sum, d_sum, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_sum));

    if (h_sum == 0ull) return 0ull;

    double est = (double)h_sum * ((double)nR / (double)k) * ((double)nS / (double)k);
    return (unsigned long long)std::ceil(std::max(0.0, est));
}

inline unsigned long long estimate_join_size_sampled_cuco(
    const int* d_Ry, std::size_t nR,
    const int* d_Sy, std::size_t nS
){
    constexpr std::size_t BASE_SAMPLE_SIZE = (1u << 17);
    constexpr int RETRIES  = 3;
    constexpr int STEP_BITS = 1;
    constexpr int MIN_BITS  = 0;
    constexpr std::size_t PREFIX_K = 8192;
    if (nR == 0 || nS == 0) return 0;

    int bits = cal_sample_bits(nS, BASE_SAMPLE_SIZE);

    int cur = bits;
    for (int t = 0; t <= RETRIES; t++) {
        if (cur < MIN_BITS) break;
        unsigned long long est = run_sample_once(d_Ry, nR, d_Sy, nS, cur);
        if (est != 0ull) return est;
        cur -= STEP_BITS;
    }

    return run_prefix_fallback(d_Ry, nR, d_Sy, nS, PREFIX_K);
}

}  // namespace baselines::phj_tr
