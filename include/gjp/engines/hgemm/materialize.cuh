#pragma once

#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <vector>

#include <gjp/common/types.hpp>
#include <gjp/common/cuda_utils.cuh>

namespace gjp::hgemm {

constexpr int MATERIALIZE_BLOCK_THREADS = 512;

__global__ void materialize_kernel(
    int dim_x, int dim_z,
    const float* __restrict__ d_matrix_C,
    const int* __restrict__ ID2V_x, const int* __restrict__ ID2V_z,
    PairXZ* __restrict__ out, int* __restrict__ out_count)
{
    using BlockScan = cub::BlockScan<int, MATERIALIZE_BLOCK_THREADS>;
    __shared__ typename BlockScan::TempStorage scan_storage;
    __shared__ int block_output_base;

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t matrix_size = (size_t)dim_x * (size_t)dim_z;
    const bool keep = static_cast<size_t>(idx) < matrix_size && d_matrix_C[idx] > 0.5f;

    int local_offset = 0;
    int block_count = 0;
    BlockScan(scan_storage).ExclusiveSum(keep ? 1 : 0, local_offset, block_count);
    if (threadIdx.x == 0) {
        block_output_base = (block_count > 0) ? atomicAdd(out_count, block_count) : 0;
    }
    __syncthreads();

    if (keep) {
        const int row_id = idx / dim_z;
        const int col_id = idx % dim_z;
        const int pos = block_output_base + local_offset;
        out[pos].x = ID2V_x[row_id];
        out[pos].z = ID2V_z[col_id];
    }
}

inline int materialize_output(
    int dim_x, int dim_z,
    const float* d_matrix_C,
    const int* d_ID2V_x, const int* d_ID2V_z,
    std::vector<PairXZ>& h_result,
    float& HGEMM_materialization_time,
    cudaStream_t stream = 0)
{
    StreamTimer materialization_timer;
    materialization_timer.start_timing(stream);

    const size_t output_max_size = (size_t)dim_x * (size_t)dim_z;
    PairXZ* d_out = nullptr;
    int* d_cnt = nullptr;
    CHECK_CUDA(cudaMallocAsync((void**)&d_out, sizeof(PairXZ) * output_max_size, stream));
    CHECK_CUDA(cudaMallocAsync((void**)&d_cnt, sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(d_cnt, 0, sizeof(int), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    const dim3 block(MATERIALIZE_BLOCK_THREADS);
    const dim3 grid((output_max_size + block.x - 1) / block.x);

    materialize_kernel<<<grid, block, 0, stream>>>(dim_x, dim_z, d_matrix_C, d_ID2V_x, d_ID2V_z, d_out, d_cnt);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    HGEMM_materialization_time = materialization_timer.stop_timing(stream);

    int h_cnt = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    h_result.resize(h_cnt);
    if (h_cnt > 0) {
        CHECK_CUDA(cudaMemcpyAsync(
            h_result.data(), d_out,
            sizeof(PairXZ) * (size_t)h_cnt,
            cudaMemcpyDeviceToHost,
            stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    CHECK_CUDA(cudaFreeAsync(d_out, stream));
    CHECK_CUDA(cudaFreeAsync(d_cnt, stream));

    return h_cnt;
}

}  // namespace gjp::hgemm
