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
#include <gjp/engines/dense_wit/bitvectors.cuh>
#include <gjp/engines/engine.hpp>

namespace gjp::dense_wit {

constexpr int X_TILE = 32;
constexpr int Z_TILE = 32;

union TileHits {
    uint32_t row_hits[X_TILE];
};

__device__ __forceinline__ unsigned int prefix_mask_u32(int count)
{
    if (count <= 0) return 0u;
    if (count >= 32) return 0xffffffffu;
    return (1u << count) - 1u;
}

__global__ void tiled_kernel(
    int dim_x, int dim_z,
    int dim_x_aligned, int dim_z_aligned,
    int dense_bitvector_len,
    const uint32_t* __restrict__ R_bitvectors, const uint32_t* __restrict__ S_bitvectors,
    const int* __restrict__ d_S_dense_id2v_z,
    const int* __restrict__ ID2V_x, const int* __restrict__ ID2V_z,
    PairXZ* __restrict__ out, int* __restrict__ out_count)
{
    __shared__ TileHits s_hits;
    __shared__ int s_x_valid;
    __shared__ int s_z_valid;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int x_base = (int)blockIdx.x * X_TILE;
    const int z_base = (int)blockIdx.y * Z_TILE;
    if (x_base >= dim_x || z_base >= dim_z) return;

    if (tid == 0) {
        s_x_valid = min(X_TILE, dim_x - x_base);
        s_z_valid = min(Z_TILE, dim_z - z_base);
    }
    for (int idx = tid; idx < X_TILE; idx += blockDim.x) {
        s_hits.row_hits[idx] = 0u;
    }
    __syncthreads();

    const int num_warps = blockDim.x >> 5;
    const uint32_t valid_z_mask = prefix_mask_u32(s_z_valid);

    for (int x_local = warp_id; x_local < s_x_valid; x_local += num_warps) {
        uint32_t row_hits = 0u;
        uint32_t pending_mask = valid_z_mask;
        const size_t x_global = (size_t)(x_base + x_local);

        for (int word = 0; word < dense_bitvector_len; ++word) {
            const bool lane_pending = (pending_mask & (1u << lane_id)) != 0u;
            const unsigned int active_mask = __ballot_sync(0xffffffffu, lane_pending);
            if (active_mask == 0u) break;

            uint32_t x_word = 0u;
            if (lane_id == 0) {
                x_word = R_bitvectors[(size_t)word * (size_t)dim_x_aligned + x_global];
            }
            x_word = __shfl_sync(0xffffffffu, x_word, 0);
            if (x_word == 0u) continue;

            bool lane_hit = false;
            if (lane_pending) {
                const size_t z_global = (size_t)(z_base + lane_id);
                const uint32_t z_word = S_bitvectors[(size_t)word * (size_t)dim_z_aligned + z_global];
                lane_hit = (z_word & x_word) != 0u;
            }
            const unsigned int hit_mask = __ballot_sync(0xffffffffu, lane_hit) & pending_mask;
            row_hits |= hit_mask;
            pending_mask &= ~hit_mask;
            if (pending_mask == 0u) break;
        }

        if (lane_id == 0) s_hits.row_hits[x_local] = row_hits;
    }
    __syncthreads();

    for (int base_idx = 0; base_idx < s_x_valid * s_z_valid; base_idx += blockDim.x) {
        const int idx = base_idx + tid;
        bool hit = false;
        int x_local = 0;
        int z_local = 0;
        if (idx < s_x_valid * s_z_valid) {
            x_local = idx / s_z_valid;
            z_local = idx % s_z_valid;
            hit = ((s_hits.row_hits[x_local] >> z_local) & 1u) != 0u;
        }

        const unsigned mask = __ballot_sync(0xffffffffu, hit);
        const int warp_count = __popc(mask);
        if (warp_count) {
            int warp_base = 0;
            if (lane_id == 0) warp_base = atomicAdd(out_count, warp_count);
            warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
            if (hit) {
                const unsigned lt = mask & ((1u << lane_id) - 1u);
                const int off = __popc(lt);
                out[warp_base + off].x = ID2V_x[x_base + x_local];
                out[warp_base + off].z = ID2V_z[d_S_dense_id2v_z[z_base + z_local]];
            }
        }
        __syncthreads();
    }
}

inline void run(
    int dim_x, int dim_z,
    int dim_z_aligned,
    int dense_bitvector_len,
    const int* d_S_dense_id2v_z, const uint32_t* d_S_bitvectors,
    const int* d_ID2V_x, const int* d_ID2V_z,
    std::vector<PairXZ>& h_result,
    float& DenseWIT_time,
    size_t& result_cnt,
    cudaStream_t stream = 0,
    const uint32_t* d_R_bitvectors = nullptr,
    int dim_x_aligned = 0)
{
    StreamTimer total_timer;
    total_timer.start_timing(stream);

    if (dim_x <= 0 || dim_z <= 0) {
        h_result.clear();
        DenseWIT_time = 0.0f;
        result_cnt = 0;
        return;
    }
    if (d_R_bitvectors == nullptr) {
        std::fprintf(stderr, "DenseWIT::run requires prebuilt R dense bitvectors\n");
        CHECK_CUDA(cudaErrorInvalidValue);
    }

    const size_t cap = (size_t)dim_x * (size_t)dim_z;
    PairXZ* d_out = nullptr;
    int* d_cnt = nullptr;
    CHECK_CUDA(cudaMallocAsync((void**)&d_out, sizeof(PairXZ) * cap, stream));
    CHECK_CUDA(cudaMallocAsync((void**)&d_cnt, sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(d_cnt, 0, sizeof(int), stream));

    const dim3 grid(div_up(dim_x, X_TILE), div_up(dim_z, Z_TILE));
    const dim3 block(256);

    tiled_kernel<<<grid, block, 0, stream>>>(
        dim_x, dim_z,
        dim_x_aligned, dim_z_aligned,
        dense_bitvector_len,
        d_R_bitvectors, d_S_bitvectors,
        d_S_dense_id2v_z,
        d_ID2V_x, d_ID2V_z,
        d_out, d_cnt);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(stream));
    const float total_ms = total_timer.stop_timing(stream);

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

    result_cnt = (size_t)h_cnt;
    DenseWIT_time = total_ms;

    CHECK_CUDA(cudaFreeAsync(d_out, stream));
    CHECK_CUDA(cudaFreeAsync(d_cnt, stream));
}

struct CsrRunTimes {
    double bitvector_ms = 0.0;
    double kernel_ms = 0.0;
    double total_ms = 0.0;
};

inline size_t run_on_csr(
    const CSRMat& R, const CSRMat& S,
    const int* d_ID2V_x, const int* d_ID2V_z,
    std::vector<PairXZ>& out,
    CsrRunTimes& t,
    cudaStream_t stream = 0)
{
    const int dim_x = R.nrow;
    const int dim_y = R.ncol;
    const int dim_z = S.ncol;

    HostTimer timer_tuple2dense;
    timer_tuple2dense.start();

    uint32_t* d_S_bitvectors = nullptr;
    int* d_S_dense_id2v_z = nullptr;
    int dense_bitvector_len, aligned_z_max;
    build_bitvectors(S.d_row_ptr, S.d_col_idx, dim_z, dim_y,
                     dense_bitvector_len, aligned_z_max, d_S_bitvectors, d_S_dense_id2v_z, stream);
    uint32_t* d_R_bitvectors = nullptr;
    int* d_R_dense_id2v_x = nullptr;
    int aligned_x_max = 0;
    int dense_bitvector_len_r = 0;
    build_bitvectors_transposed(
        R.d_row_ptr, R.d_col_idx,
        dim_x, dim_y,
        dense_bitvector_len_r, aligned_x_max,
        d_R_bitvectors, d_R_dense_id2v_x,
        stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    const double tuple2dense_time = timer_tuple2dense.ms_elapsed();

    size_t count = 0;
    float kernel_time = 0.0f;
    run(dim_x, dim_z, aligned_z_max, dense_bitvector_len,
        d_S_dense_id2v_z, d_S_bitvectors,
        d_ID2V_x, d_ID2V_z,
        out, kernel_time, count, stream,
        d_R_bitvectors, aligned_x_max);

    t.bitvector_ms = tuple2dense_time;
    t.kernel_ms = kernel_time;
    t.total_ms = t.bitvector_ms + t.kernel_ms;

    if (d_R_bitvectors != nullptr) CHECK_CUDA(cudaFreeAsync(d_R_bitvectors, stream));
    if (d_R_dense_id2v_x != nullptr) CHECK_CUDA(cudaFreeAsync(d_R_dense_id2v_x, stream));
    CHECK_CUDA(cudaFreeAsync(d_S_bitvectors, stream));
    CHECK_CUDA(cudaFreeAsync(d_S_dense_id2v_z, stream));
    return count;
}

}  // namespace gjp::dense_wit

namespace gjp {

class DenseWITEngine final : public JoinProjectEngine {
public:
    explicit DenseWITEngine(cudaStream_t stream) : stream_(stream) {}

    size_t run(const EngineInput& in, std::vector<PairXZ>& out, double& total_ms) override {
        const size_t count = dense_wit::run_on_csr(
            *in.R, *in.S, in.id2v_x, in.id2v_z, out, times_, stream_);
        total_ms = times_.total_ms;
        return count;
    }

private:
    cudaStream_t stream_;
    dense_wit::CsrRunTimes times_;
};

}  // namespace gjp
