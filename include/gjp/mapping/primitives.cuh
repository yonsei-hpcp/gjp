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

namespace gjp::mapping {

__global__ void make_sequence(int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = i;
}

__global__ void unique_head_flags(const int* y_sorted, int n, int* head) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (i == 0) head[i] = 1;
  else head[i] = (y_sorted[i] != y_sorted[i - 1]) ? 1 : 0;
}

__global__ void scatter_ids_to_original_order(const int* pos_sorted, const int* id_sorted, int n, int* id_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        id_out[pos_sorted[i]] = id_sorted[i] - 1;
    }
}

__global__ void S_gather_selected(const int* selected_idx, int nKeep,
                                      const int* Sz_in, const int* tmp_yid_in,
                                      int* Sz_out, int* Syid_out) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= nKeep) return;
  
  int j = selected_idx[k];
  Sz_out[k]   = Sz_in[j];
  Syid_out[k] = tmp_yid_in[j];
}

}  // namespace gjp::mapping
