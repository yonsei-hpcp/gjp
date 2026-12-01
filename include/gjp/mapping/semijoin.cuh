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

namespace gjp::mapping {

struct SemijoinSResult {
  int* d_Sz = nullptr;
  int* d_S_yid = nullptr;
  int  nS = 0;
};

template <typename Map>
__global__ void probe_cuco_view(const int* Sy, int nS, Map find_ref, int* flag, int* tmp_yid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nS) return;

    auto it = find_ref.find(Sy[i]);

    if (it != find_ref.end()) {
        tmp_yid[i] = it->second;
        flag[i] = 1;
    }
    else{
        tmp_yid[i] = -1;
        flag[i] = 0;
    }
}

inline std::size_t next_pow2(std::size_t x) {
    if (x <= 1) return 1;
    --x;
    x |= x >> 1;  x |= x >> 2;  x |= x >> 4;
    x |= x >> 8;  x |= x >> 16; x |= x >> 32;
    return x + 1;
}

/*
 * Semi-joins S against R's distinct y values with a hash map from y value to yid.
 * It keeps the S tuples whose y occurs in R and returns their z values and yids, compacted.
 */
inline SemijoinSResult semijoin_S_cuco_hash(const int* d_Sy, const int* d_Sz, int nS,
                                            const int* d_y_unique, int ny,
                                            cudaStream_t stream = 0) {
    SemijoinSResult out;
    if (nS <= 0 || ny <= 0) return out;

    auto constexpr load_factor = 0.5;
    std::size_t capacity = next_pow2((std::size_t)(ny / load_factor));

    using Key_type   = int;
    using Value_type = int;

    Key_type constexpr EMPTY_KEY_SENTINEL   = -1;
    Value_type constexpr EMPTY_VALUE_SENTINEL = -1;

    auto map = cuco::static_map{capacity,
                                cuco::empty_key{EMPTY_KEY_SENTINEL},
                                cuco::empty_value{EMPTY_VALUE_SENTINEL},
                                cuda::std::equal_to<Key_type>{},
                                cuco::linear_probing<1, cuco::default_hash_function<Key_type>>{},
                                {}, {}, {},
                                stream};
    CHECK_CUDA(cudaStreamSynchronize(stream));

    int* d_vals = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_vals, sizeof(int) * ny, stream));
    {
        int block = 256, grid = div_up(ny, block);
        make_sequence<<<grid, block, 0, stream>>>(d_vals, ny);
        CHECK_CUDA(cudaGetLastError());
    }

    auto keys_begin = d_y_unique;
    auto vals_begin = d_vals;
    auto pairs_begin = thrust::make_zip_iterator(thrust::make_tuple(keys_begin, vals_begin));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    map.insert(pairs_begin, pairs_begin + ny, stream);

    int *d_flag = nullptr, *d_tmp_yid = nullptr;
    int *d_idx = nullptr, *d_S_filtered_index = nullptr, *d_num_selected = nullptr;

    CHECK_CUDA(cudaMallocAsync(&d_flag,     sizeof(int) * nS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_tmp_yid,  sizeof(int) * nS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_idx,      sizeof(int) * nS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_S_filtered_index, sizeof(int) * nS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_num_selected, sizeof(int), stream));

    {
        int block = 256, grid = div_up(nS, block);
        make_sequence<<<grid, block, 0, stream>>>(d_idx, nS);
        CHECK_CUDA(cudaGetLastError());
    }

    auto find_ref = map.ref(cuco::find);
    {
        int block = 256, grid = div_up(nS, block);
        probe_cuco_view<<<grid, block, 0, stream>>>(d_Sy, nS, find_ref, d_flag, d_tmp_yid);
        CHECK_CUDA(cudaGetLastError());
    }

    size_t sel_temp_bytes = 0;
    CHECK_CUDA(cub::DeviceSelect::Flagged(nullptr, sel_temp_bytes,
                                        d_idx, d_flag,
                                        d_S_filtered_index, d_num_selected,
                                        nS, stream));
    void* d_sel_temp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_sel_temp, sel_temp_bytes, stream));
    CHECK_CUDA(cub::DeviceSelect::Flagged(d_sel_temp, sel_temp_bytes,
                                        d_idx, d_flag,
                                        d_S_filtered_index, d_num_selected,
                                        nS, stream));
    CHECK_CUDA(cudaFree(d_sel_temp));

    int h_nS_keep = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_nS_keep, d_num_selected, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    out.nS = h_nS_keep;

    CHECK_CUDA(cudaMallocAsync(&out.d_Sz,   sizeof(int) * out.nS, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_S_yid, sizeof(int) * out.nS, stream));

    if (out.nS > 0) {
        int block = 256, grid = div_up(out.nS, block);
        S_gather_selected<<<grid, block, 0, stream>>>(d_S_filtered_index, out.nS,
                                                            d_Sz, d_tmp_yid,
                                                            out.d_Sz, out.d_S_yid);
        CHECK_CUDA(cudaGetLastError());
    }

    CHECK_CUDA(cudaFreeAsync(d_vals, stream));
    CHECK_CUDA(cudaFreeAsync(d_flag, stream));
    CHECK_CUDA(cudaFreeAsync(d_tmp_yid, stream));
    CHECK_CUDA(cudaFreeAsync(d_idx, stream));
    CHECK_CUDA(cudaFreeAsync(d_S_filtered_index, stream));
    CHECK_CUDA(cudaFreeAsync(d_num_selected, stream));

    return out;
}

}  // namespace gjp::mapping
