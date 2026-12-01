#pragma once

#include <cstddef>
#include <iostream>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <baselines/common/dense_matrix.cuh>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/common/types.hpp>
#include <gjp/engines/hgemm/materialize.cuh>

namespace baselines::tensor_core_mm {

struct Times {
    double malloc_ms = 0.0;
    double to_half_ms = 0.0;
    double gemm_ms = 0.0;
    double materialize_ms = 0.0;
    double total_ms = 0.0;
};

inline size_t run_on_tuples(
    cublasHandle_t handle,
    int* d_Rm_x, int* d_Rm_y, size_t R_mapped_size,
    int* d_Sm_z, int* d_Sm_y, size_t S_mapped_size,
    int dim_x, int dim_y, int dim_z,
    int* d_ID2V_x, int* d_ID2V_z,
    std::vector<gjp::PairXZ>& out,
    Times& t,
    cudaStream_t stream)
{
    out.clear();
    t = Times{};
    if (R_mapped_size == 0 || S_mapped_size == 0 || dim_x <= 0 || dim_y <= 0 || dim_z <= 0) return 0;

    gjp::HostTimer malloc_timer;
    malloc_timer.start();
    half* d_matrix_R = nullptr;
    CHECK_CUDA(cudaMallocAsync((void**)&d_matrix_R, (size_t)dim_x * dim_y * sizeof(half), stream));
    CHECK_CUDA(cudaMemsetAsync(d_matrix_R, 0, (size_t)dim_x * dim_y * sizeof(half), stream));
    half* d_matrix_S = nullptr;
    CHECK_CUDA(cudaMallocAsync((void**)&d_matrix_S, (size_t)dim_z * dim_y * sizeof(half), stream));
    CHECK_CUDA(cudaMemsetAsync(d_matrix_S, 0, (size_t)dim_z * dim_y * sizeof(half), stream));
    float* d_matrix_C = nullptr;
    CHECK_CUDA(cudaMallocAsync((void**)&d_matrix_C, (size_t)dim_x * dim_z * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(d_matrix_C, 0, (size_t)dim_x * dim_z * sizeof(float), stream));
    t.malloc_ms = malloc_timer.ms_elapsed();

    gjp::HostTimer tuple2mat_timer;
    tuple2mat_timer.start();
    tuples_to_half_matrix(d_Rm_x, d_Rm_y, R_mapped_size, dim_x, dim_y, d_matrix_R, stream);
    tuples_to_half_matrix(d_Sm_y, d_Sm_z, S_mapped_size, dim_y, dim_z, d_matrix_S, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    t.to_half_ms = tuple2mat_timer.ms_elapsed();

    gjp::StreamTimer gemm_timer;
    gemm_timer.start_timing(stream);
    float alpha = 1.0f, beta = 0.0f;
    // Column-major cuBLAS: C^T (z by x) = S^T (z by y) * R^T (y by x).
    CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        dim_z, dim_x, dim_y,
        &alpha,
        d_matrix_S, CUDA_R_16F, dim_z,
        d_matrix_R, CUDA_R_16F, dim_y,
        &beta,
        d_matrix_C, CUDA_R_32F, dim_z,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    t.gemm_ms = gemm_timer.stop_timing(stream);

    float materialization_time = 0.0f;
    const size_t count = (size_t)gjp::hgemm::materialize_output(
        dim_x, dim_z, d_matrix_C, d_ID2V_x, d_ID2V_z, out, materialization_time, stream);
    t.materialize_ms = materialization_time;
    t.total_ms = t.malloc_ms + t.to_half_ms + t.gemm_ms + t.materialize_ms;

    CHECK_CUDA(cudaFreeAsync(d_matrix_R, stream));
    CHECK_CUDA(cudaFreeAsync(d_matrix_S, stream));
    CHECK_CUDA(cudaFreeAsync(d_matrix_C, stream));
    return count;
}

}  // namespace baselines::tensor_core_mm
