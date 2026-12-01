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

template <int LANES_PER_ROW, int ROW_CAPACITY, int MAX_WARPS = 8>
__global__ void subwarp_linear_kernel(
    int num_x_work, const int* __restrict__ x_worklist,
    const int* __restrict__ R_rowptr, const int* __restrict__ R_col,
    const int* __restrict__ S_rowptr, const int* __restrict__ S_col,
    const int* __restrict__ ID2V_x, const int* __restrict__ ID2V_z,
    PairXZ* __restrict__ out, int* __restrict__ out_count,
    int* __restrict__ g_task_counter)
{
    static_assert(LANES_PER_ROW > 0 && LANES_PER_ROW <= 32, "LANES_PER_ROW must be in (0, 32]");
    static_assert((32 % LANES_PER_ROW) == 0, "LANES_PER_ROW must divide 32");

    constexpr int GROUPS_PER_WARP = 32 / LANES_PER_ROW;
    constexpr int GROUP_COUNT = MAX_WARPS * GROUPS_PER_WARP;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int group_id = lane / LANES_PER_ROW;
    const int leader_lane = group_id * LANES_PER_ROW;
    const int lane_in_group = lane - leader_lane;
    const int subgroup_id = warp_id * GROUPS_PER_WARP + group_id;
    const unsigned group_mask = (((1u << LANES_PER_ROW) - 1u) << leader_lane);

    __shared__ int sh_unique_z[GROUP_COUNT * ROW_CAPACITY];
    __shared__ int sh_unique_count[GROUP_COUNT];
    __shared__ int sh_base_out[GROUP_COUNT];

    while (true) {
        int work_idx = 0;
        if (lane_in_group == 0) work_idx = atomicAdd(g_task_counter, 1);
        work_idx = __shfl_sync(group_mask, work_idx, leader_lane);
        if (work_idx >= num_x_work) return;

        const int cur_x = x_worklist[work_idx];
        const int origin_x_val = ID2V_x[cur_x];
        const int R_start = R_rowptr[cur_x];
        const int R_end = R_rowptr[cur_x + 1];
        int* subgroup_unique_z = sh_unique_z + subgroup_id * ROW_CAPACITY;

        if (lane_in_group == 0) sh_unique_count[subgroup_id] = 0;
        __syncwarp(group_mask);

        for (int p = R_start; p < R_end; ++p) {
            const int y = R_col[p];
            const int S_start = S_rowptr[y];
            const int S_end = S_rowptr[y + 1];

            for (int base_j = S_start; base_j < S_end; base_j += LANES_PER_ROW) {
                const int j = base_j + lane_in_group;
                const bool valid = (j < S_end);
                const int z = valid ? S_col[j] : 0;
                unsigned active = __ballot_sync(group_mask, valid);

                while (active) {
                    const int src_lane = __ffs((int)active) - 1;
                    const int cand_z = __shfl_sync(group_mask, z, src_lane);

                    if (lane_in_group == 0) {
                        const int nuniq = sh_unique_count[subgroup_id];
                        bool exists = false;
                        for (int i = 0; i < nuniq; ++i) {
                            if (subgroup_unique_z[i] == cand_z) {
                                exists = true;
                                break;
                            }
                        }
                        if (!exists && nuniq < ROW_CAPACITY) {
                            subgroup_unique_z[nuniq] = cand_z;
                            sh_unique_count[subgroup_id] = nuniq + 1;
                        }
                    }

                    active &= (active - 1);
                }
            }
        }

        __syncwarp(group_mask);

        const int nuniq = sh_unique_count[subgroup_id];
        if (lane_in_group == 0) {
            sh_base_out[subgroup_id] = (nuniq > 0) ? atomicAdd(out_count, nuniq) : 0;
        }
        __syncwarp(group_mask);

        const int base_out = sh_base_out[subgroup_id];
        for (int i = lane_in_group; i < nuniq; i += LANES_PER_ROW) {
            const int z = subgroup_unique_z[i];
            out[base_out + i].x = origin_x_val;
            out[base_out + i].z = ID2V_z[z];
        }
    }
}

}  // namespace gjp::dt_sparsebmm
