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
#include <gjp/engines/dt_sparsebmm/primitives.cuh>

namespace gjp::dt_sparsebmm {

// ------------------------------------------------------------------------------------------------
// Medium bin: one warp per row with a shared-memory hash set.
// ------------------------------------------------------------------------------------------------
template <int HASH_SLOTS_PER_WARP, int WARPS_PER_BLOCK, int PROBE_LIMIT>
__global__ void warp_hash_kernel(
    int num_x_work, const int* __restrict__ x_worklist,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_rowptr, const int* __restrict__ S_col,
    const int* __restrict__ ID2V_x, const int* __restrict__ ID2V_z,
    PairXZ* __restrict__ out, int* __restrict__ out_count,
    int* __restrict__ g_task_counter,
    int* __restrict__ d_overflow_count, int* __restrict__ d_overflow_x)
{
    static_assert((HASH_SLOTS_PER_WARP & (HASH_SLOTS_PER_WARP - 1)) == 0, "HASH_SLOTS_PER_WARP must be a power of two");

    const unsigned FULL = 0xffffffffu;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    __shared__ unsigned long long sh_slots[WARPS_PER_BLOCK * HASH_SLOTS_PER_WARP];
    __shared__ int sh_unique_z[WARPS_PER_BLOCK * HASH_SLOTS_PER_WARP];
    __shared__ uint32_t sh_epoch[WARPS_PER_BLOCK];
    __shared__ uint32_t sh_cur_epoch[WARPS_PER_BLOCK];
    __shared__ int sh_unique_count[WARPS_PER_BLOCK];
    __shared__ int sh_overflow[WARPS_PER_BLOCK];
    __shared__ int sh_base_out[WARPS_PER_BLOCK];

    for (int i = tid; i < WARPS_PER_BLOCK * HASH_SLOTS_PER_WARP; i += blockDim.x) {
        sh_slots[i] = 0ull;
    }
    if (tid < WARPS_PER_BLOCK) sh_epoch[tid] = 1u;
    __syncthreads();

    unsigned long long* warp_slots = sh_slots + warp_id * HASH_SLOTS_PER_WARP;
    int* warp_unique_z = sh_unique_z + warp_id * HASH_SLOTS_PER_WARP;

    while (true) {
        int work_idx = 0;
        if (lane == 0) work_idx = atomicAdd(g_task_counter, 1);
        work_idx = __shfl_sync(FULL, work_idx, 0);
        if (work_idx >= num_x_work) return;

        const int cur_x = x_worklist[work_idx];
        const int origin_x_val = ID2V_x[cur_x];
        const int R_start = R_rowptr[cur_x];
        const int R_end = R_rowptr[cur_x + 1];

        if (lane == 0) {
            sh_unique_count[warp_id] = 0;
            sh_overflow[warp_id] = 0;

            uint32_t epoch = sh_epoch[warp_id];
            if (epoch == 0u) epoch = 1u;
            sh_cur_epoch[warp_id] = epoch;

            epoch++;
            if (epoch == 0u) epoch = 1u;
            sh_epoch[warp_id] = epoch;
        }
        __syncwarp();

        const uint32_t cur_epoch = sh_cur_epoch[warp_id];

        for (int p = R_start; p < R_end; ++p) {
            if (sh_overflow[warp_id]) break;

            const int y = R_col[p];
            const int S_start = S_rowptr[y];
            const int S_end = S_rowptr[y + 1];

            for (int base_j = S_start; base_j < S_end; base_j += 32) {
                if (sh_overflow[warp_id]) break;

                const int j = base_j + lane;
                const bool valid = (j < S_end);
                const uint32_t z = valid ? (uint32_t)S_col[j] : 0u;

                int rc = 0;
                if (valid) {
                    rc = smem_hash_insert_epoch<HASH_SLOTS_PER_WARP, PROBE_LIMIT>(warp_slots, z, cur_epoch);
                }

                const bool inserted = (rc == 1);
                const bool overflow = (rc == 2);

                const unsigned ov_mask = __ballot_sync(FULL, overflow);
                if (ov_mask) {
                    if (lane == 0) sh_overflow[warp_id] = 1;
                    __syncwarp();
                    break;
                }

                const unsigned ins_mask = __ballot_sync(FULL, inserted);
                const int ins_cnt = __popc(ins_mask);

                int base = 0;
                if (ins_cnt && lane == 0) {
                    base = atomicAdd(&sh_unique_count[warp_id], ins_cnt);
                }
                base = __shfl_sync(FULL, base, 0);

                if (inserted) {
                    const unsigned lower = ins_mask & ((lane == 0) ? 0u : ((1u << lane) - 1u));
                    const int offset = __popc(lower);
                    const int pos = base + offset;

                    if (pos < HASH_SLOTS_PER_WARP) {
                        warp_unique_z[pos] = (int)z;
                    } else {
                        if (lane == 0) sh_overflow[warp_id] = 1;
                        __syncwarp();
                        break;
                    }
                }
            }
        }

        if (sh_overflow[warp_id]) {
            if (lane == 0) {
                const int pos = atomicAdd(d_overflow_count, 1);
                d_overflow_x[pos] = cur_x;
            }
            __syncwarp();
            continue;
        }

        const int nuniq = sh_unique_count[warp_id];
        if (lane == 0) {
            sh_base_out[warp_id] = (nuniq > 0) ? atomicAdd(out_count, nuniq) : 0;
        }
        __syncwarp();

        const int base_out = sh_base_out[warp_id];
        for (int i = lane; i < nuniq; i += 32) {
            const int z = warp_unique_z[i];
            out[base_out + i].x = origin_x_val;
            out[base_out + i].z = ID2V_z[z];
        }
        __syncwarp();
    }
}

// ------------------------------------------------------------------------------------------------
// Retries medium rows whose warp hash overflowed.
// ------------------------------------------------------------------------------------------------
template <int HASH_SLOTS, int LOAD_LIMIT, int PROBE_LIMIT>
__device__ __forceinline__ int smem_hash_insert_u32(uint32_t* __restrict__ slots, uint32_t z)
{
    static_assert((HASH_SLOTS & (HASH_SLOTS - 1)) == 0, "HASH_SLOTS must be a power of two");

    const uint32_t key = z + 1u;
    const uint32_t h = fast_hash<HASH_SLOTS>(z);

    #pragma unroll 1
    for (int p = 0; p < PROBE_LIMIT; ++p) {
        const int slot = (int)((h + (uint32_t)p) & (uint32_t)(HASH_SLOTS - 1));
        const uint32_t old = atomicCAS(&slots[slot], 0u, key);
        if (old == 0u) return 1;
        if (old == key) return 0;
    }

    return 2;
}

template <int HASH_SLOTS, int LOAD_LIMIT, int PROBE_LIMIT>
__global__ void block_hash_kernel(
    int num_x_work, const int* __restrict__ x_worklist,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_rowptr, const int* __restrict__ S_col,
    const int* __restrict__ ID2V_x, const int* __restrict__ ID2V_z,
    PairXZ* __restrict__ out, int* __restrict__ out_count,
    int* __restrict__ d_overflow_count, int* __restrict__ d_overflow_x)
{
    static_assert((HASH_SLOTS & (HASH_SLOTS - 1)) == 0, "HASH_SLOTS must be a power of two");
    static_assert(LOAD_LIMIT > 0 && LOAD_LIMIT <= HASH_SLOTS, "LOAD_LIMIT must be in (0, HASH_SLOTS]");

    extern __shared__ uint32_t sh_slots[];
    const unsigned FULL = 0xffffffffu;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    __shared__ int sh_next_i;
    __shared__ int sh_unique_count;
    __shared__ int sh_overflow;
    __shared__ int sh_base_out;
    __shared__ int sh_emit_count;

    const int work_idx = (int)blockIdx.x;
    if (work_idx >= num_x_work) return;

    for (int i = tid; i < HASH_SLOTS; i += blockDim.x) {
        sh_slots[i] = 0u;
    }

    const int cur_x = x_worklist[work_idx];
    const int origin_x_val = ID2V_x[cur_x];
    const int R_start = R_rowptr[cur_x];
    const int R_end = R_rowptr[cur_x + 1];

    if (tid == 0) {
        sh_next_i = R_start;
        sh_unique_count = 0;
        sh_overflow = 0;
        sh_base_out = 0;
        sh_emit_count = 0;
    }
    __syncthreads();

    while (true) {
        if (__any_sync(FULL, sh_overflow != 0)) break;

        int warp_ptr = 0;
        if (lane == 0) warp_ptr = atomicAdd(&sh_next_i, 1);
        warp_ptr = __shfl_sync(FULL, warp_ptr, 0);
        if (warp_ptr >= R_end) break;

        const int y = R_col[warp_ptr];
        const int S_start = S_rowptr[y];
        const int S_end = S_rowptr[y + 1];

        for (int base_j = S_start; base_j < S_end; base_j += 32) {
            if (__any_sync(FULL, sh_overflow != 0)) break;

            const int j = base_j + lane;
            const bool valid = (j < S_end);
            const uint32_t z = valid ? (uint32_t)S_col[j] : 0u;

            int rc = 0;
            if (valid) {
                rc = smem_hash_insert_u32<HASH_SLOTS, LOAD_LIMIT, PROBE_LIMIT>(sh_slots, z);
            }

            const bool inserted = (rc == 1);
            const bool overflow = (rc == 2);
            const unsigned ov_mask = __ballot_sync(FULL, overflow);
            if (ov_mask) {
                if (lane == 0) sh_overflow = 1;
                break;
            }

            const unsigned ins_mask = __ballot_sync(FULL, inserted);
            const int ins_cnt = __popc(ins_mask);
            int base = 0;
            if (ins_cnt && lane == 0) {
                base = atomicAdd(&sh_unique_count, ins_cnt);
            }
            base = __shfl_sync(FULL, base, 0);

            const unsigned lower = ins_mask & ((lane == 0) ? 0u : ((1u << lane) - 1u));
            const int offset = __popc(lower);
            const bool over_limit = inserted && (base + offset >= LOAD_LIMIT);
            const unsigned limit_mask = __ballot_sync(FULL, over_limit);
            if (limit_mask) {
                if (lane == 0) sh_overflow = 1;
                break;
            }
        }
    }
    __syncthreads();

    if (sh_overflow) {
        if (tid == 0) {
            const int pos = atomicAdd(d_overflow_count, 1);
            d_overflow_x[pos] = cur_x;
        }
        return;
    }

    const int nuniq = sh_unique_count;
    if (tid == 0) {
        sh_base_out = (nuniq > 0) ? atomicAdd(out_count, nuniq) : 0;
    }
    __syncthreads();

    const int base_out = sh_base_out;
    for (int slot = tid; slot < HASH_SLOTS; slot += blockDim.x) {
        const uint32_t key = sh_slots[slot];
        if (key != 0u) {
            const int off = atomicAdd(&sh_emit_count, 1);
            const int z = (int)(key - 1u);
            out[base_out + off].x = origin_x_val;
            out[base_out + off].z = ID2V_z[z];
        }
    }
}

constexpr int BLOCK_HASH_THREADS = 256;

// A Medium row contains fewer than 512 structural products, so a 1K-slot retry hash with a 75% load limit cannot overflow because of capacity.
// Keep the exact fallback for the remaining probe-limit failure case.
constexpr int MEDIUM_RETRY_HASH_SLOTS = 1024;
constexpr int MEDIUM_RETRY_HASH_LOAD_LIMIT = 768;
constexpr int MEDIUM_RETRY_HASH_PROBE_LIMIT = 64;

inline void launch_medium_retry_block_hash(
    int num_x_work, const int* d_x_worklist,
    const int* d_R_rowptr, const int* d_R_col,
    const int* d_S_rowptr, const int* d_S_col,
    const int* d_ID2V_x, const int* d_ID2V_z,
    PairXZ* d_out, int* d_cnt,
    int* d_overflow_count, int* d_overflow_x,
    cudaStream_t stream)
{
    if (num_x_work <= 0) return;

    const size_t smem_size = (size_t)MEDIUM_RETRY_HASH_SLOTS * sizeof(uint32_t);

    CHECK_CUDA(cudaFuncSetAttribute(
        block_hash_kernel<
            MEDIUM_RETRY_HASH_SLOTS,
            MEDIUM_RETRY_HASH_LOAD_LIMIT,
            MEDIUM_RETRY_HASH_PROBE_LIMIT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)smem_size));

    block_hash_kernel<
        MEDIUM_RETRY_HASH_SLOTS,
        MEDIUM_RETRY_HASH_LOAD_LIMIT,
        MEDIUM_RETRY_HASH_PROBE_LIMIT>
        <<<num_x_work, BLOCK_HASH_THREADS, smem_size, stream>>>(
            num_x_work, d_x_worklist,
            d_R_rowptr, d_R_col,
            d_S_rowptr, d_S_col,
            d_ID2V_x, d_ID2V_z,
            d_out, d_cnt,
            d_overflow_count, d_overflow_x);
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace gjp::dt_sparsebmm
