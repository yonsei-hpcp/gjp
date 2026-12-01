#pragma once

#include <cstddef>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <gjp/common/cuda_utils.cuh>
#include <gjp/common/types.hpp>
#include <gjp/engines/engine.hpp>
#include <gjp/engines/hgemm/csr_to_half.cuh>
#include <gjp/engines/hgemm/materialize.cuh>

namespace gjp {
namespace hgemm {

struct Times {
    double malloc_ms = 0.0;
    double to_half_ms = 0.0;
    double gemm_ms = 0.0;
    double materialize_ms = 0.0;
    double total_ms = 0.0;
};

inline size_t run_on_csr(
    cublasHandle_t handle,
    const CSRMat& R, const CSRMat& S,
    const int* d_ID2V_x, const int* d_ID2V_z,
    std::vector<PairXZ>& out,
    Times& t,
    cudaStream_t stream = 0)
{
    const int dim_x = R.nrow;
    const int dim_y = R.ncol;
    const int dim_z = S.ncol;

    HostTimer malloc_timer;
    malloc_timer.start();
    half* d_matrix_R = nullptr;
    half* d_matrix_S = nullptr;
    float* d_matrix_C = nullptr;
    CHECK_CUDA(cudaMallocAsync((void**)&d_matrix_R, (size_t)dim_x * dim_y * sizeof(half), stream));
    CHECK_CUDA(cudaMemsetAsync(d_matrix_R, 0, (size_t)dim_x * dim_y * sizeof(half), stream));
    CHECK_CUDA(cudaMallocAsync((void**)&d_matrix_S, (size_t)dim_y * dim_z * sizeof(half), stream));
    CHECK_CUDA(cudaMemsetAsync(d_matrix_S, 0, (size_t)dim_y * dim_z * sizeof(half), stream));
    CHECK_CUDA(cudaMallocAsync((void**)&d_matrix_C, (size_t)dim_x * dim_z * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(d_matrix_C, 0, (size_t)dim_x * dim_z * sizeof(float), stream));
    t.malloc_ms = malloc_timer.ms_elapsed();

    HostTimer csr2mat_timer;
    csr2mat_timer.start();
    csr_to_half_kernel<<<R.nrow, 512, 0, stream>>>(R.d_row_ptr, R.d_col_idx, R.nrow, R.ncol, d_matrix_R);
    csr_to_half_kernel<<<S.nrow, 512, 0, stream>>>(S.d_row_ptr, S.d_col_idx, S.nrow, S.ncol, d_matrix_S);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    t.to_half_ms = csr2mat_timer.ms_elapsed();

    StreamTimer hgemm_timer;
    hgemm_timer.start_timing(stream);
    float alpha = 1.0f;
    float beta = 0.0f;
    // Column-major cuBLAS: C^T (z by x) = S^T (z by y) * R^T (y by x).
    CHECK_CUBLAS(cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        dim_z, dim_x, dim_y,
        &alpha,
        d_matrix_S, CUDA_R_16F, dim_z,
        d_matrix_R, CUDA_R_16F, dim_y,
        &beta,
        d_matrix_C, CUDA_R_32F, dim_z,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    t.gemm_ms = hgemm_timer.stop_timing(stream);

    float materialization_time = 0.0f;
    const size_t count = (size_t)materialize_output(
        dim_x, dim_z,
        d_matrix_C,
        const_cast<int*>(d_ID2V_x), const_cast<int*>(d_ID2V_z),
        out,
        materialization_time,
        stream);
    t.materialize_ms = materialization_time;
    t.total_ms = t.malloc_ms + t.to_half_ms + t.gemm_ms + t.materialize_ms;

    CHECK_CUDA(cudaFreeAsync(d_matrix_R, stream));
    CHECK_CUDA(cudaFreeAsync(d_matrix_S, stream));
    CHECK_CUDA(cudaFreeAsync(d_matrix_C, stream));
    return count;
}

}  // namespace hgemm

class HGEMMEngine final : public JoinProjectEngine {
public:
    HGEMMEngine(cublasHandle_t handle, cudaStream_t stream) : handle_(handle), stream_(stream) {}

    size_t run(const EngineInput& in, std::vector<PairXZ>& out, double& total_ms) override {
        const size_t count = hgemm::run_on_csr(handle_, *in.R, *in.S, in.id2v_x, in.id2v_z, out, times_, stream_);
        total_ms = times_.total_ms;
        return count;
    }

private:
    cublasHandle_t handle_;
    cudaStream_t stream_;
    hgemm::Times times_;
};

}  // namespace gjp
