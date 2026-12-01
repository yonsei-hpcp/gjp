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

/*
 * One 32-bit word represents 32 z values.
 * The current cooperative large-bin kernel keeps each thread's partial bitmap in registers and is instantiated with 1, 2, or 4 words, 
 * so nz <= 128 is the current implementation limit.
 */
constexpr int COOPERATIVE_SCAN_THREADS = 256;
constexpr int COOPERATIVE_MAX_GRID_Y = 65535;
 constexpr int COOPERATIVE_MAX_BITMAP_WORDS = 4;

struct CooperativeBitmapPlan {
    bool use_cooperative_bitmap = false;
    int bitmap_words = 0;
    int blocks_per_row = 0;
};

inline uint64_t ceil_div_u64(uint64_t value, uint64_t divisor)
{
    return value == 0 ? 0 : 1 + (value - 1) / divisor;
}

inline CooperativeBitmapPlan
make_cooperative_bitmap_plan(
    int large_rows,
    uint64_t sparse_products_large, uint64_t sparse_rowdeg_large,
    int nz,
    int multiprocessor_count)
{
    CooperativeBitmapPlan plan{};
    if (large_rows <= 0 || nz <= 0 || multiprocessor_count <= 0) return plan;

    plan.bitmap_words =
        (int)ceil_div_u64((uint64_t)nz, uint64_t{32});
    const int target_blocks = std::max(1, multiprocessor_count * TARGET_BLOCKS_PER_SM);
    const int desired_blocks_per_row = (int)ceil_div_u64((uint64_t)target_blocks, (uint64_t)large_rows);
    const uint64_t avg_large_row_degree = ceil_div_u64(sparse_rowdeg_large, (uint64_t)large_rows);

    const uint64_t useful_blocks_per_row = ceil_div_u64(avg_large_row_degree, (uint64_t)COOPERATIVE_SCAN_THREADS);
    plan.blocks_per_row = (int)std::min<uint64_t>((uint64_t)desired_blocks_per_row, useful_blocks_per_row);

    const bool single_block_has_parallel_row = plan.blocks_per_row != 1 || useful_blocks_per_row > 1;
    if (plan.bitmap_words > COOPERATIVE_MAX_BITMAP_WORDS ||
        large_rows > COOPERATIVE_MAX_GRID_Y ||
        plan.blocks_per_row <= 0 ||
        !single_block_has_parallel_row) {
        return plan;
    }

    const uint64_t threads_per_row_round = (uint64_t)plan.blocks_per_row * (uint64_t)COOPERATIVE_SCAN_THREADS;
    const uint64_t rounds_per_row = ceil_div_u64(avg_large_row_degree, threads_per_row_round);

    const uint64_t cooperative_atomics =
        2 * (uint64_t)large_rows * (uint64_t)plan.blocks_per_row * rounds_per_row * (uint64_t)plan.bitmap_words;

    plan.use_cooperative_bitmap = sparse_products_large > cooperative_atomics;
    return plan;
}

__device__ __forceinline__ uint32_t cooperative_bitmap_full_mask(int word, int nz)
{
    const int remaining = nz - word * 32;
    if (remaining >= 32) return 0xffffffffu;
    if (remaining <= 0) return 0u;
    return (1u << remaining) - 1u;
}

/*
 * When the output domain fits the register-resident specialization, one or more blocks scan each selected large row.
 * Multiple blocks scan disjoint row segments; a single block uses the same path to avoid the oversized generic hash and retain full-domain early termination.
 * Candidate z values are combined in registers, then per warp and per block, before one global OR per active bitmap word.
 * The monotonic bitmap permits exact termination once every possible z for that row has been observed.
 */
template <int BITMAP_WORDS>
__global__ void cooperative_bitmap_scan_kernel(
    int num_large_rows, const int* __restrict__ x_worklist,
    int nz,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_rowptr, const int* __restrict__ S_col,
    uint32_t* __restrict__ row_bitmap)
{
    constexpr int WARPS_PER_BLOCK = 8;
    static_assert(
        BITMAP_WORDS == 1 || BITMAP_WORDS == 2 || BITMAP_WORDS == 4,
        "cooperative bitmap has register specializations for 1, 2, or 4 words");

    const int large_row_idx = (int)blockIdx.y;
    if (large_row_idx >= num_large_rows) return;
    const int x = x_worklist[large_row_idx];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int R_start = R_rowptr[x];
    const int R_end = R_rowptr[x + 1];
    const long long row_degree = (long long)R_end - (long long)R_start;
    const long long segment_begin = (long long)R_start + row_degree * (long long)blockIdx.x / (long long)gridDim.x;
    const long long segment_end = (long long)R_start + row_degree * (long long)(blockIdx.x + 1) / (long long)gridDim.x;
    uint32_t* const bitmap = row_bitmap + (size_t)large_row_idx * (size_t)BITMAP_WORDS;

    __shared__ uint32_t sh_warp_bits[WARPS_PER_BLOCK * BITMAP_WORDS];
    __shared__ int sh_word_full[BITMAP_WORDS];
    __shared__ int sh_done;

    for (int round = 0;; ++round) {
        if (tid < BITMAP_WORDS) {
            const uint32_t mask = cooperative_bitmap_full_mask(tid, nz);
            if (mask != 0u) {
                const uint32_t observed = atomicOr(&bitmap[tid], 0u);
                sh_word_full[tid] = ((observed & mask) == mask) ? 1 : 0;
            } else {
                sh_word_full[tid] = 1;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int done = 1;
            #pragma unroll
            for (int word = 0; word < BITMAP_WORDS; ++word) {
                done &= sh_word_full[word];
            }
            sh_done = done;
        }
        __syncthreads();
        if (sh_done) return;

        // Give every block a disjoint contiguous segment.
        const long long base = segment_begin + (long long)round * (long long)blockDim.x;
        if (base >= segment_end) return;

        uint32_t local_bits[BITMAP_WORDS];
        #pragma unroll
        for (int word = 0; word < BITMAP_WORDS; ++word) {
            local_bits[word] = 0u;
        }

        const long long p_ll = base + tid;
        if (p_ll < segment_end) {
            const int y = R_col[(int)p_ll];
            const int S_start = S_rowptr[y];
            const int S_end = S_rowptr[y + 1];

            for (int j = S_start; j < S_end; ++j) {
                const int z = S_col[j];
                if ((unsigned)z < (unsigned)nz) {
                    local_bits[z >> 5] |= 1u << (z & 31);
                }
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            #pragma unroll
            for (int word = 0; word < BITMAP_WORDS; ++word) {
                local_bits[word] |= __shfl_down_sync(0xffffffffu, local_bits[word], offset);
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int word = 0; word < BITMAP_WORDS; ++word) {
                sh_warp_bits[warp_id * BITMAP_WORDS + word] = local_bits[word];
            }
        }
        __syncthreads();

        if (tid < BITMAP_WORDS) {
            uint32_t block_bits = 0u;
            #pragma unroll
            for (int warp = 0; warp < WARPS_PER_BLOCK; ++warp) {
                block_bits |= sh_warp_bits[warp * BITMAP_WORDS + tid];
            }

            const uint32_t mask = cooperative_bitmap_full_mask(tid, nz);
            if (mask != 0u) {
                const uint32_t old = atomicOr(&bitmap[tid], block_bits);
                sh_word_full[tid] = (((old | block_bits) & mask) == mask) ? 1 : 0;
            } else {
                sh_word_full[tid] = 1;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int done = 1;
            #pragma unroll
            for (int word = 0; word < BITMAP_WORDS; ++word) {
                done &= sh_word_full[word];
            }
            sh_done = done;
        }
        __syncthreads();
        if (sh_done) return;
    }
}

template <int BITMAP_WORDS>
__global__ void cooperative_bitmap_emit_kernel(
    int num_large_rows, const int* __restrict__ x_worklist,
    int nz,
    const uint32_t* __restrict__ row_bitmap,
    const int* __restrict__ ID2V_x, const int* __restrict__ ID2V_z,
    PairXZ* __restrict__ out, int* __restrict__ out_count)
{
    const int large_row_idx = (int)blockIdx.x;
    if (large_row_idx >= num_large_rows) return;
    const int x = x_worklist[large_row_idx];

    const int z = threadIdx.x;
    const int lane = z & 31;
    const bool hit = z < nz && ((row_bitmap[(size_t)large_row_idx * BITMAP_WORDS + (z >> 5)] >> (z & 31)) & 1u);
    const unsigned hit_mask = __ballot_sync(0xffffffffu, hit);
    const int hit_count = __popc(hit_mask);

    int base = 0;
    if (hit_count && lane == 0) base = atomicAdd(out_count, hit_count);
    base = __shfl_sync(0xffffffffu, base, 0);

    if (hit) {
        const unsigned lower = hit_mask & ((lane == 0) ? 0u : ((1u << lane) - 1u));
        const int offset = __popc(lower);
        out[base + offset].x = ID2V_x[x];
        out[base + offset].z = ID2V_z[z];
    }
}

template <int BITMAP_WORDS>
inline void launch_cooperative_bitmap(
    int num_large_rows, const int* d_x_worklist,
    int nz,
    int blocks_per_row,
    const int* d_R_rowptr, const int* d_R_col,
    const int* d_S_rowptr, const int* d_S_col,
    const int* d_ID2V_x, const int* d_ID2V_z,
    PairXZ* d_out, int* d_cnt,
    cudaStream_t stream)
{
    if (num_large_rows <= 0 || blocks_per_row <= 0) return;

    uint32_t* d_row_bitmap = nullptr;
    const size_t bitmap_bytes = sizeof(uint32_t) * (size_t)num_large_rows * (size_t)BITMAP_WORDS;
    CHECK_CUDA(cudaMallocAsync((void**)&d_row_bitmap, bitmap_bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(d_row_bitmap, 0, bitmap_bytes, stream));

    const dim3 scan_grid((unsigned)blocks_per_row, (unsigned)num_large_rows);
    cooperative_bitmap_scan_kernel<BITMAP_WORDS>
        <<<scan_grid, COOPERATIVE_SCAN_THREADS, 0, stream>>>(
            num_large_rows, d_x_worklist,
            nz,
            d_R_rowptr, d_R_col,
            d_S_rowptr, d_S_col,
            d_row_bitmap);
    CHECK_CUDA(cudaGetLastError());

    cooperative_bitmap_emit_kernel<BITMAP_WORDS>
        <<<num_large_rows, BITMAP_WORDS * 32, 0, stream>>>(
            num_large_rows, d_x_worklist,
            nz,
            d_row_bitmap,
            d_ID2V_x, d_ID2V_z,
            d_out, d_cnt);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaFreeAsync(d_row_bitmap, stream));
}

// ------------------------------------------------------------------------------------------------
// Persistant kernel with tiled execution using z-dimension bitmap in shared-memory
// ------------------------------------------------------------------------------------------------
__global__ void ztiled_bitmap_kernel(
    int num_x_work, const int* __restrict__ x_worklist,
    int nz,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_rowptr, const int* __restrict__ S_col,
    const int* __restrict__ ID2V_x, const int* __restrict__ ID2V_z,
    int tile_size,
    PairXZ* __restrict__ out, int* __restrict__ out_count,
    int* __restrict__ g_task_counter)
{
    extern __shared__ unsigned int bitmap_z[];
    const int lane = threadIdx.x & 31;

    __shared__ int sh_work_idx;
    __shared__ int sh_next_i;

    while (true) {
        if (threadIdx.x == 0) sh_work_idx = atomicAdd(g_task_counter, 1);
        __syncthreads();

        const int work_idx = sh_work_idx;
        if (work_idx >= num_x_work) return;

        const int cur_x = x_worklist[work_idx];
        const int origin_x_val = ID2V_x[cur_x];
        const int R_start = R_rowptr[cur_x];
        const int R_end = R_rowptr[cur_x + 1];
        if (R_end <= R_start) continue;

        for (int cur_z_start = 0; cur_z_start < nz; cur_z_start += tile_size) {
            const int remain_z = nz - cur_z_start;
            const int num_z_curT = (tile_size < remain_z) ? tile_size : remain_z;
            const int num_words = (num_z_curT + 31) >> 5;

            for (int w = threadIdx.x; w < num_words; w += blockDim.x) {
                bitmap_z[w] = 0u;
            }
            if (threadIdx.x == 0) sh_next_i = R_start;
            __syncthreads();

            while (true) {
                int warp_ptr = 0;
                if (lane == 0) warp_ptr = atomicAdd(&sh_next_i, 1);
                warp_ptr = __shfl_sync(0xffffffff, warp_ptr, 0);
                if (warp_ptr >= R_end) break;

                const int y = R_col[warp_ptr];
                const int S_start = S_rowptr[y];
                const int S_end = S_rowptr[y + 1];

                for (int base_j = S_start; base_j < S_end; base_j += 32) {
                    const int j = base_j + lane;
                    const bool valid = (j < S_end);
                    const int z = valid ? S_col[j] : 0;
                    const bool in_tile = valid && ((unsigned)(z - cur_z_start) < (unsigned)num_z_curT);

                    bool hit = false;
                    if (in_tile) {
                        const int zin = z - cur_z_start;
                        hit = bitmap_first_hit(bitmap_z, zin >> 5, zin & 31);
                    }

                    const unsigned mask = __ballot_sync(0xffffffff, hit);
                    const int count = __popc(mask);
                    int base_out = 0;
                    if (count && lane == 0) base_out = atomicAdd(out_count, count);
                    base_out = __shfl_sync(0xffffffff, base_out, 0);

                    if (hit) {
                        const unsigned lower = mask & ((lane == 0) ? 0u : ((1u << lane) - 1u));
                        const int offset = __popc(lower);
                        out[base_out + offset].x = origin_x_val;
                        out[base_out + offset].z = ID2V_z[z];
                    }
                }
            }
            __syncthreads();
        }
    }
}

inline void launch_ztiled_bitmap(
    int num_x_work, const int* d_x_worklist,
    int nz,
    const int* d_R_rowptr, const int* d_R_col,
    const int* d_S_rowptr, const int* d_S_col,
    const int* d_ID2V_x, const int* d_ID2V_z,
    PairXZ* d_out, int* d_cnt,
    cudaStream_t stream)
{
    if (num_x_work <= 0 || nz <= 0) return;

    const size_t needed_words = (size_t)((nz + 31) >> 5);
    const size_t needed_smem = needed_words * sizeof(uint32_t);
    size_t capped = (needed_smem < MAX_SMEM_BYTES) ? needed_smem : MAX_SMEM_BYTES;
    capped &= ~size_t(3);

    size_t tile_words = capped / sizeof(uint32_t);
    int tile_size = (int)(tile_words * 32);
    if (tile_size < 32) tile_size = 32;

    const size_t smem_size = (size_t)((tile_size + 31) >> 5) * sizeof(uint32_t);

    int* d_task_counter = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_task_counter, sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(d_task_counter, 0, sizeof(int), stream));

    const int blocks = multiprocessor_count() * TARGET_BLOCKS_PER_SM;
    const int threads = 256;

    CHECK_CUDA(cudaFuncSetAttribute(ztiled_bitmap_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_size));

    ztiled_bitmap_kernel<<<blocks, threads, smem_size, stream>>>(
        num_x_work, d_x_worklist,
        nz,
        d_R_rowptr, d_R_col,
        d_S_rowptr, d_S_col,
        d_ID2V_x, d_ID2V_z,
        tile_size,
        d_out, d_cnt,
        d_task_counter);
    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaFreeAsync(d_task_counter, stream));
}

constexpr size_t DIRECT_BITMAP_MAX_BYTES = 64u * 1024u;

inline size_t bitmap_bytes(int nz)
{
    if (nz <= 0) return 0;
    const size_t bitmap_words = ((size_t)nz + 31u) >> 5;
    return bitmap_words * sizeof(uint32_t);
}


/*
 * When the z-dimension bitmap does not fit in shared memory, use a 3-level hierarchical bitmap in global memory.
 * Each row marks its z values in the lowest level, and the upper levels record which words are non-empty.
 * The upper levels let the block emit and clear only the touched words instead of scanning the whole bitmap.
 */
__global__ void hierarchical_bitmap_kernel(
    int num_x_work, const int* __restrict__ x_worklist,
    int nz,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_rowptr, const int* __restrict__ S_col,
    const int* __restrict__ ID2V_x, const int* __restrict__ ID2V_z,
    uint32_t* __restrict__ bitmap_workspace,
    size_t workspace_stride_words,
    int level0_words, int level1_words, int level2_words,
    PairXZ* __restrict__ out, int* __restrict__ out_count,
    int* __restrict__ g_task_counter)
{
    const unsigned FULL = 0xffffffffu;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    uint32_t* const workspace = bitmap_workspace + (size_t)blockIdx.x * workspace_stride_words;
    uint32_t* const level0 = workspace;
    uint32_t* const level1 = level0 + level0_words;
    uint32_t* const level2 = level1 + level1_words;

    __shared__ int sh_work_idx;
    __shared__ int sh_next_i;

    while (true) {
        if (tid == 0) sh_work_idx = atomicAdd(g_task_counter, 1);
        __syncthreads();

        const int work_idx = sh_work_idx;
        if (work_idx >= num_x_work) return;

        const int cur_x = x_worklist[work_idx];
        const int origin_x_val = ID2V_x[cur_x];
        const int R_start = R_rowptr[cur_x];
        const int R_end = R_rowptr[cur_x + 1];

        if (R_end <= R_start) continue;

        if (tid == 0) sh_next_i = R_start;
        __syncthreads();

        while (true) {
            int warp_ptr = 0;
            if (lane == 0) warp_ptr = atomicAdd(&sh_next_i, 1);
            warp_ptr = __shfl_sync(FULL, warp_ptr, 0);
            if (warp_ptr >= R_end) break;

            const int y = R_col[warp_ptr];
            const int S_start = S_rowptr[y];
            const int S_end = S_rowptr[y + 1];

            for (int base_j = S_start; base_j < S_end; base_j += 32) {
                const int j = base_j + lane;
                if (j >= S_end) continue;

                const int z = S_col[j];
                const int l0_word = z >> 5;
                const uint32_t l0_bit = 1u << (z & 31);
                const uint32_t old_l0 = atomicOr(&level0[l0_word], l0_bit);

                // Only the thread that changes an empty child word to non-empty has to propagate that fact to the next level.
                if (old_l0 == 0u) {
                    const int l1_word = l0_word >> 5;
                    const uint32_t l1_bit = 1u << (l0_word & 31);
                    const uint32_t old_l1 = atomicOr(&level1[l1_word], l1_bit);
                    if (old_l1 == 0u) {
                        const int l2_word = l1_word >> 5;
                        const uint32_t l2_bit = 1u << (l1_word & 31);
                        atomicOr(&level2[l2_word], l2_bit);
                    }
                }
            }
        }
        __syncthreads();

        // Each level-2 word is owned by one thread during traversal.
        // Its descendants are therefore also processed and cleared by exactly one thread.
        for (int l2_word = tid; l2_word < level2_words; l2_word += blockDim.x) {
            uint32_t l2_bits = level2[l2_word];
            while (l2_bits != 0u) {
                const int l2_bit_idx = __ffs((int)l2_bits) - 1;
                const int l1_word = (l2_word << 5) + l2_bit_idx;
                l2_bits &= l2_bits - 1u;
                if (l1_word >= level1_words) continue;

                uint32_t l1_bits = level1[l1_word];
                while (l1_bits != 0u) {
                    const int l1_bit_idx = __ffs((int)l1_bits) - 1;
                    const int l0_word = (l1_word << 5) + l1_bit_idx;
                    l1_bits &= l1_bits - 1u;
                    if (l0_word >= level0_words) continue;

                    uint32_t z_bits = level0[l0_word];
                    const int emit_count = __popc(z_bits);
                    const int emit_base = (emit_count > 0) ? atomicAdd(out_count, emit_count) : 0;
                    int emit_offset = 0;
                    while (z_bits != 0u) {
                        const int z_bit_idx = __ffs((int)z_bits) - 1;
                        const int z = (l0_word << 5) + z_bit_idx;
                        z_bits &= z_bits - 1u;
                        if (z < nz) {
                            out[emit_base + emit_offset].x = origin_x_val;
                            out[emit_base + emit_offset].z = ID2V_z[z];
                            ++emit_offset;
                        }
                    }
                    level0[l0_word] = 0u;
                }
                level1[l1_word] = 0u;
            }
            level2[l2_word] = 0u;
        }
        __syncthreads();
    }
}

inline bool launch_hierarchical_bitmap(
    int num_x_work, const int* d_x_worklist,
    int nz, int multiprocessor_count,
    const int* d_R_rowptr, const int* d_R_col,
    const int* d_S_rowptr, const int* d_S_col,
    const int* d_ID2V_x, const int* d_ID2V_z,
    PairXZ* d_out, int* d_cnt,
    int* d_task_counter,
    cudaStream_t stream)
{
    if (num_x_work <= 0 || nz <= 0 || multiprocessor_count <= 0) return true;

    const size_t level0_words = ((size_t)nz + 31u) >> 5;
    const size_t level1_words = (level0_words + 31u) >> 5;
    const size_t level2_words = (level1_words + 31u) >> 5;
    const size_t workspace_stride_words = level0_words + level1_words + level2_words;
    const size_t workspace_bytes = workspace_stride_words * sizeof(uint32_t);

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    (void)total_bytes;
    if (workspace_bytes == 0) return false;

    // Keep the workspace bounded and leave most currently free memory to the mapped inputs and output.
    const size_t workspace_budget = free_bytes / 8u;
    const size_t blocks_by_budget = workspace_budget / workspace_bytes;
    const int desired_blocks = std::min(num_x_work, multiprocessor_count);
    const int blocks = (int)std::min<size_t>((size_t)desired_blocks, blocks_by_budget);
    if (blocks <= 0) return false;

    const size_t total_workspace_words = workspace_stride_words * (size_t)blocks;
    const size_t total_workspace_bytes = total_workspace_words * sizeof(uint32_t);

    uint32_t* d_bitmap_workspace = nullptr;
    const cudaError_t alloc_status = cudaMallocAsync((void**)&d_bitmap_workspace, total_workspace_bytes, stream);
    if (alloc_status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        return false;
    }
    CHECK_CUDA(alloc_status);

    CHECK_CUDA(cudaMemsetAsync(d_bitmap_workspace, 0, total_workspace_bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(d_task_counter, 0, sizeof(int), stream));

    constexpr int THREADS = 256;
    hierarchical_bitmap_kernel
        <<<blocks, THREADS, 0, stream>>>(
            num_x_work, d_x_worklist,
            nz,
            d_R_rowptr, d_R_col,
            d_S_rowptr, d_S_col,
            d_ID2V_x, d_ID2V_z,
            d_bitmap_workspace,
            workspace_stride_words,
            (int)level0_words, (int)level1_words, (int)level2_words,
            d_out, d_cnt,
            d_task_counter);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaFreeAsync(d_bitmap_workspace, stream));
    return true;
}

}  // namespace gjp::dt_sparsebmm
