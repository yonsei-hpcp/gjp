#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <utility>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/execution_policy.h>
#include <thrust/binary_search.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/device_ptr.h>
#include <thrust/unique.h>
#include <cuco/static_map.cuh>
#include <cuco/utility/key_generator.cuh>

#include <gjp/common/types.hpp>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/mapping/primitives.cuh>
#include <gjp/mapping/semijoin.cuh>
#include <gjp/mapping/id_mapping.cuh>

namespace baselines::tensor_core_mm {

template <typename _Tx, typename _Ty, typename _Tz>
void gpu_mapping_sort_unique(_Tx* d_Rx, _Ty* d_Ry, int nR,
                 _Tx* d_Sz, _Ty* d_Sy, int nS,
                 // output device pointer
                 int*& d_Rm_x, int*& d_Rm_y, size_t &R_mapped_size,
                 int*& d_Sm_z, int*& d_Sm_y, size_t &S_mapped_size,
                 int*& d_ID2V_x, int*& d_ID2V_z,
                 int &xmax, int &ymax, int &zmax, cudaStream_t stream) {
    if (nR <= 0 || nS <= 0) {
        R_mapped_size = S_mapped_size = 0;
        xmax = ymax = zmax = -1;
        return;
    }

    gjp::mapping::YMappingResult y_mapping = gjp::mapping::map_y_from_R_sort_unique(d_Ry, d_Rx, nR, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    gjp::mapping::SemijoinSResult Sj = gjp::mapping::semijoin_S_cuco_hash(
        d_Sy, d_Sz, nS, y_mapping.d_y_unique, y_mapping.num_uniq_y, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    gjp::mapping::XZMappingResult xz = gjp::mapping::map_xz_after_y(
        y_mapping.d_raw_Rx_sorted, nR, Sj.d_Sz, Sj.nS, stream);
    CHECK_CUDA(cudaFreeAsync(y_mapping.d_raw_Rx_sorted, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // Results:
    d_Rm_y = y_mapping.d_R_yid;
    d_Sm_y = Sj.d_S_yid;

    d_Rm_x   = xz.x.d_id;       
    d_ID2V_x  = xz.x.d_unique;

    d_Sm_z = xz.z.d_id;
    d_ID2V_z = xz.z.d_unique;

    ymax = y_mapping.num_uniq_y - 1;
    xmax = xz.x.n_unique - 1;
    zmax = xz.z.n_unique - 1;

    R_mapped_size = (size_t) nR;
    S_mapped_size = (size_t) Sj.nS;

}

}  // namespace baselines::tensor_core_mm
