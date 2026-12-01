#pragma once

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

__device__ __forceinline__ bool bitmap_first_hit(unsigned int* __restrict__ bitmap_z, int word, int bit)
{
    const unsigned int mask = 1u << bit;
    const unsigned int old = atomicOr(&bitmap_z[word], mask);
    return !(old & mask);
}

struct RowWorklist {
    int* d_x = nullptr;
    int* d_num = nullptr;
    void* d_temp = nullptr;
    size_t temp_bytes = 0;
    int num = 0;
};

inline void build_row_worklist_async(const uint8_t* d_flags, int nx, cudaStream_t stream, RowWorklist& out)
{
    if (nx <= 0) return;

    CHECK_CUDA(cudaMallocAsync(&out.d_x, sizeof(int) * (size_t)nx, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_num, sizeof(int), stream));

    cub::CountingInputIterator<int> it(0);
    CHECK_CUDA(cub::DeviceSelect::Flagged(nullptr, out.temp_bytes, it, d_flags, out.d_x, out.d_num, nx, stream));
    if (out.temp_bytes > 0) {
        CHECK_CUDA(cudaMallocAsync(&out.d_temp, out.temp_bytes, stream));
    }
    CHECK_CUDA(cub::DeviceSelect::Flagged(out.d_temp, out.temp_bytes, it, d_flags, out.d_x, out.d_num, nx, stream));
    CHECK_CUDA(cudaMemcpyAsync(&out.num, out.d_num, sizeof(int), cudaMemcpyDeviceToHost, stream));
}

inline void destroy_row_worklist(RowWorklist& wl, cudaStream_t stream)
{
    if (wl.d_x) CHECK_CUDA(cudaFreeAsync(wl.d_x, stream));
    if (wl.d_num) CHECK_CUDA(cudaFreeAsync(wl.d_num, stream));
    if (wl.d_temp) CHECK_CUDA(cudaFreeAsync(wl.d_temp, stream));
    wl = RowWorklist{};
}

__host__ __device__ constexpr int log2_pow2(int n) { return n <= 1 ? 0 : 1 + log2_pow2(n / 2); }

// Fibonacci hashing by Knuth
template <int HASH_SLOTS>
__device__ __forceinline__ uint32_t fast_hash(uint32_t x)
{
    static_assert(HASH_SLOTS >= 2 && (HASH_SLOTS & (HASH_SLOTS - 1)) == 0, "HASH_SLOTS must be a power of two");
    return (x * 0x9E3779B9u) >> (32 - log2_pow2(HASH_SLOTS));
}

template <int HASH_SLOTS, int PROBE_LIMIT>
__device__ __forceinline__ int smem_hash_insert_epoch(
    unsigned long long* __restrict__ slots,
    uint32_t z,
    uint32_t epoch)
{
    const uint32_t key = z + 1u;
    const uint32_t h = fast_hash<HASH_SLOTS>(z);

    #pragma unroll 1
    for (int p = 0; p < PROBE_LIMIT; ++p) {
        const int slot = (int)((h + (uint32_t)p) & (uint32_t)(HASH_SLOTS - 1));
        const unsigned long long old = slots[slot];
        const uint32_t old_epoch = (uint32_t)(old >> 32);
        const uint32_t old_key = (uint32_t)old;

        if (old_epoch == epoch) {
            if (old_key == key) return 0;
            continue;
        }

        const unsigned long long value = (static_cast<unsigned long long>(epoch) << 32) | (unsigned long long)key;
        const unsigned long long prev = atomicCAS(&slots[slot], old, value);
        if (prev == old) return 1;

        const uint32_t prev_epoch = (uint32_t)(prev >> 32);
        const uint32_t prev_key = (uint32_t)prev;
        if (prev_epoch == epoch && prev_key == key) return 0;
    }

    return 2;
}

inline int multiprocessor_count()
{
    static const int cached_count = []() {
        int device = 0;
        cudaDeviceProp prop{};
        CHECK_CUDA(cudaGetDevice(&device));
        CHECK_CUDA(cudaGetDeviceProperties(&prop, device));
        return prop.multiProcessorCount;
    }();
    return cached_count;
}

constexpr int TARGET_BLOCKS_PER_SM = 4;

// Maximum dynamic shared memory size that one z-tiled bitmap block may use (an RTX 3090 SM has about 96 KB).
constexpr size_t MAX_SMEM_BYTES = 96 * 1024;

}  // namespace gjp::dt_sparsebmm
