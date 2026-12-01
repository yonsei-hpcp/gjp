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

#include <gjp/common/types.hpp>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/mapping/primitives.cuh>

namespace gjp::mapping {

struct DenseIdResult {
  int* d_id     = nullptr;
  int* d_unique = nullptr;
  int  n_unique = 0;
};

/*
 * Maps keys to dense 0-based IDs (their rank among the distinct keys) with a sort, first-occurrence flags and an inclusive scan.
 * d_id holds each key's ID in the input order, and d_unique maps an ID back to its value.
 */
inline DenseIdResult map_dense_ids_sort_unique(const int* d_keys, int n, cudaStream_t stream = 0) {
    DenseIdResult out;
    if (n <= 0) return out;

    int *d_pos = nullptr, *d_pos_sorted = nullptr;
    int *d_keys_sorted = nullptr;
    int *d_head = nullptr;
    int *d_id_sorted = nullptr;

    CHECK_CUDA(cudaMallocAsync(&d_pos,         sizeof(int) * n, stream));
    CHECK_CUDA(cudaMallocAsync(&d_pos_sorted,  sizeof(int) * n, stream));
    CHECK_CUDA(cudaMallocAsync(&d_keys_sorted, sizeof(int) * n, stream));
    CHECK_CUDA(cudaMallocAsync(&d_head,        sizeof(int) * n, stream));
    CHECK_CUDA(cudaMallocAsync(&d_id_sorted,   sizeof(int) * n, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_id,      sizeof(int) * n, stream));

    {
        int block = 256;
        int grid = div_up(n, block);
        make_sequence<<<grid, block, 0, stream>>>(d_pos, n);
        CHECK_CUDA(cudaGetLastError());
    }

    size_t sort_temp_bytes = 0;
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(nullptr, sort_temp_bytes,
                                                d_keys, d_keys_sorted,
                                                d_pos,  d_pos_sorted,
                                                n, 0, 32, stream));
    void* d_sort_temp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_sort_temp, sort_temp_bytes, stream));
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(d_sort_temp, sort_temp_bytes,
                                                d_keys, d_keys_sorted,
                                                d_pos,  d_pos_sorted,
                                                n, 0, 32, stream));
    CHECK_CUDA(cudaFreeAsync(d_sort_temp, stream));

    {
        int block = 256, grid = div_up(n, block);
        unique_head_flags<<<grid, block, 0, stream>>>(d_keys_sorted, n, d_head);
        CHECK_CUDA(cudaGetLastError());
    }

    size_t scan_temp_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(nullptr, scan_temp_bytes, d_head, d_id_sorted, n, stream));
    void* d_scan_temp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_scan_temp, scan_temp_bytes, stream));
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(d_scan_temp, scan_temp_bytes, d_head, d_id_sorted, n, stream));
    CHECK_CUDA(cudaFreeAsync(d_scan_temp, stream));

    int h_last_inclusive = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_last_inclusive, d_id_sorted + (n - 1), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    out.n_unique = h_last_inclusive;

    {
        int block = 256, grid = div_up(n, block);
        scatter_ids_to_original_order<<<grid, block, 0, stream>>>(d_pos_sorted, d_id_sorted, n, out.d_id);
        CHECK_CUDA(cudaGetLastError());
    }

    CHECK_CUDA(cudaMallocAsync(&out.d_unique, sizeof(int) * out.n_unique, stream));
    int* d_num_selected = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_num_selected, sizeof(int), stream));

    size_t sel_temp_bytes = 0;
    CHECK_CUDA(cub::DeviceSelect::Flagged(nullptr, sel_temp_bytes,
                                        d_keys_sorted, d_head,
                                        out.d_unique, d_num_selected,
                                        n, stream));
    void* d_sel_temp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_sel_temp, sel_temp_bytes, stream));
    CHECK_CUDA(cub::DeviceSelect::Flagged(d_sel_temp, sel_temp_bytes,
                                        d_keys_sorted, d_head,
                                        out.d_unique, d_num_selected,
                                        n, stream));

    CHECK_CUDA(cudaFreeAsync(d_num_selected, stream));
    CHECK_CUDA(cudaFreeAsync(d_sel_temp, stream));
    CHECK_CUDA(cudaFreeAsync(d_pos, stream));
    CHECK_CUDA(cudaFreeAsync(d_pos_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_keys_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_head, stream));
    CHECK_CUDA(cudaFreeAsync(d_id_sorted, stream));

    return out;
}

struct XZMappingResult {
  DenseIdResult x;
  DenseIdResult z;
};

/*
 * Sort-based x and z mapping without CSR construction.
 */
inline XZMappingResult map_xz_after_y(const int* d_Rx, int nR, const int* d_Sz, int nS, cudaStream_t stream = 0) {
    XZMappingResult out;
    out.x = map_dense_ids_sort_unique(d_Rx, nR, stream);
    out.z = map_dense_ids_sort_unique(d_Sz, nS, stream);
    return out;
}

struct YMappingResult {
    int* d_R_yid         = nullptr;
    int* d_y_unique      = nullptr;
    int* d_raw_Rx_sorted = nullptr;
    int  num_uniq_y      = 0;
};

__global__ void subtract_one(int* array, int len){
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < len) array[idx] -= 1;
}

/*
 * Maps R.y to dense 0-based yids: sorts R by y with x carried along and collects the distinct y values.
 */
inline YMappingResult map_y_from_R_sort_unique(const int* d_Ry, const int* d_Rx, int nR, cudaStream_t stream) {
    YMappingResult out;
    if (nR <= 0) return out;

    int *d_y_sorted = nullptr, *d_head = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_y_sorted,      sizeof(int) * nR, stream));
    CHECK_CUDA(cudaMallocAsync(&d_head,          sizeof(int) * nR, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_raw_Rx_sorted, sizeof(int) * nR, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_R_yid,     sizeof(int) * nR, stream));

    size_t temp_bytes = 0;
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, d_Ry, d_y_sorted, d_Rx, out.d_raw_Rx_sorted, nR, 0, 32, stream));
    void* d_temp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_temp, temp_bytes, stream));
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, d_Ry, d_y_sorted, d_Rx, out.d_raw_Rx_sorted, nR, 0, 32, stream));
    CHECK_CUDA(cudaFreeAsync(d_temp, stream));

    int block = 256;
    int grid  = div_up(nR, block);
    unique_head_flags<<<grid, block, 0, stream>>>(d_y_sorted, nR, d_head);

    CHECK_CUDA(cub::DeviceScan::InclusiveSum(nullptr, temp_bytes, d_head, out.d_R_yid, nR, stream));
    CHECK_CUDA(cudaMallocAsync(&d_temp, temp_bytes, stream));
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(d_temp, temp_bytes, d_head, out.d_R_yid, nR, stream));
    CHECK_CUDA(cudaFreeAsync(d_temp, stream));

    int h_last_yid = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_last_yid,  out.d_R_yid + (nR - 1), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    out.num_uniq_y = h_last_yid;

    subtract_one<<<div_up(nR,512), 512, 0, stream>>>(out.d_R_yid, nR);

    CHECK_CUDA(cudaMallocAsync(&out.d_y_unique, sizeof(int) * out.num_uniq_y, stream));
    int* d_num_selected = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_num_selected, sizeof(int), stream));

    CHECK_CUDA(cub::DeviceSelect::Flagged(nullptr, temp_bytes, d_y_sorted, d_head, out.d_y_unique, d_num_selected, nR, stream));
    CHECK_CUDA(cudaMallocAsync(&d_temp, temp_bytes, stream));
    CHECK_CUDA(cub::DeviceSelect::Flagged(d_temp, temp_bytes, d_y_sorted, d_head, out.d_y_unique, d_num_selected, nR, stream));
    CHECK_CUDA(cudaFreeAsync(d_temp, stream));

    CHECK_CUDA(cudaFreeAsync(d_num_selected, stream));
    CHECK_CUDA(cudaFreeAsync(d_y_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_head, stream));

    return out;
}

}  // namespace gjp::mapping
