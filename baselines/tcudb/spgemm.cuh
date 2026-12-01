#pragma once

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>

#include <cuda_runtime.h>
#include <cusparse.h>

#include <gjp/common/cuda_utils.cuh>
#include <gjp/common/types.hpp>

/*
 * TCUDB baseline for join-project, sparse path: cuSPARSE SpGEMM of the R and S CSRs, whose nonzeros are written out as the (x, z) pairs.
 * It follows tcuspmm_gbAB in trunk/src/cuda/tcuSpMM.cu of the TCUDB source code.
 *
 * Source code: https://github.com/escalab/TCUDB
 * Reference: Yu-Ching Hu, Yuliang Li, and Hung-Wei Tseng. 2022. TCUDB: Accelerating Database with Tensor Processors.
 *            In Proc. ACM Manag. of Data (SIGMOD '22). https://doi.org/10.1145/3514221.3517869
 */
namespace baselines::tcudb {

#define TCUDB_CHECK_CUSPARSE(func)                                                  \
{                                                                                   \
    cusparseStatus_t status = (func);                                               \
    if (status != CUSPARSE_STATUS_SUCCESS) {                                        \
        printf("CUSPARSE API failed at line %d with error: %s (%d)\n",              \
               __LINE__, cusparseGetErrorString(status), status);                   \
        return EXIT_FAILURE;                                                        \
    }                                                                               \
}

static __global__ void csr_to_xz_pair_kernel(
    int* dC_rowptr, int* dC_colidx, float* dC_values,
    int C_num_rows, size_t C_nnz,
    const int* d_ID2V_x, const int* d_ID2V_z,
    gjp::PairXZ* __restrict__ d_result)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_nnz) return;

    int nnz_idx = static_cast<int>(idx);

    int left = 0;
    int right = C_num_rows;
    while (left < right) {
        int mid = (left + right) >> 1;
        if (dC_rowptr[mid + 1] <= nnz_idx) {
            left = mid + 1;
        } else if (dC_rowptr[mid] > nnz_idx) {
            right = mid;
        } else {
            left = mid;
            break;
        }
    }

    int row = left;
    int col = dC_colidx[nnz_idx];
    if (dC_values[nnz_idx] > 0.5f) {
        d_result[nnz_idx].x = d_ID2V_x[row];
        d_result[nnz_idx].z = d_ID2V_z[col];
    }
}

inline void csr_to_pairs(
    int* dC_rowptr, int* dC_colidx, float* dC_values,
    int C_num_rows, size_t C_nnz,
    const int* d_ID2V_x, const int* d_ID2V_z,
    gjp::PairXZ*& d_result,
    cudaStream_t stream)
{
    CHECK_CUDA(cudaMallocAsync((void**)&d_result, sizeof(gjp::PairXZ) * C_nnz, stream));
    dim3 block(512);
    dim3 grid(((size_t)C_nnz + block.x - 1) / block.x);
    csr_to_xz_pair_kernel<<<grid, block, 0, stream>>>(
        dC_rowptr, dC_colidx, dC_values, C_num_rows, C_nnz, d_ID2V_x, d_ID2V_z, d_result);
}

struct SpGEMMTimes {
    double init_ms = 0.0;         
    double spgemm_ms = 0.0;       
    double materialize_ms = 0.0;  
};

inline int spgemm_join_project(
    int R_num_rows, int R_num_cols, int R_num_tuples,
    int S_num_rows, int S_num_cols, int S_num_tuples,
    int* d_R_rowptr, int* d_R_colidx, float* d_R_values,
    int* d_S_rowptr, int* d_S_colidx, float* d_S_values,
    int* d_ID2V_x, int* d_ID2V_z,
    gjp::PairXZ*& d_result,
    int64_t& join_project_count,
    SpGEMMTimes& times,
    cudaStream_t stream)
{
    cusparseStatus_t error_state = CUSPARSE_STATUS_NOT_INITIALIZED;
    cudaEvent_t start_spgemm;
    cudaEvent_t stop_spgemm;
    cudaEventCreate(&start_spgemm);
    cudaEventCreate(&stop_spgemm);

    cusparseHandle_t handle = NULL;
    cusparseCreate(&handle);
    cusparseSetStream(handle, stream);

    gjp::HostTimer init_timer;
    init_timer.start();
    cusparseOperation_t opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cusparseOperation_t opB = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cudaDataType computeType = CUDA_R_32F;
    cusparseSpMatDescr_t matA, matB, matC;
    void* dBuffer1 = NULL;
    void* dBuffer2 = NULL;
    size_t bufferSize1 = 0, bufferSize2 = 0;
    // CUSPARSE_SPGEMM_ALG2 only
    size_t bufferSize3 = 0;
    void* dBuffer3 = NULL;
    float chunk_fraction = 0.2;

    cusparseCreateCsr(&matA, R_num_rows, R_num_cols, R_num_tuples,
                      d_R_rowptr, d_R_colidx, d_R_values,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    cusparseCreateCsr(&matB, S_num_rows, S_num_cols, S_num_tuples,
                      d_S_rowptr, d_S_colidx, d_S_values,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    cusparseCreateCsr(&matC, R_num_rows, S_num_cols, 0,
                      NULL, NULL, NULL,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);

    float alpha = 1.0f, beta = 0.0f;
    cusparseSpGEMMDescr_t spgemmDesc = NULL;

    CHECK_CUDA(cudaStreamSynchronize(stream));
    times.init_ms = init_timer.ms_elapsed();

    auto release_inputs = [&]() {
        if (spgemmDesc) cusparseSpGEMM_destroyDescr(spgemmDesc);
        cusparseDestroySpMat(matA);
        cusparseDestroySpMat(matB);
        cusparseDestroySpMat(matC);
        cusparseDestroy(handle);
        CHECK_CUDA(cudaFreeAsync(d_R_rowptr, stream));
        CHECK_CUDA(cudaFreeAsync(d_R_colidx, stream));
        CHECK_CUDA(cudaFreeAsync(d_R_values, stream));
        CHECK_CUDA(cudaFreeAsync(d_S_rowptr, stream));
        CHECK_CUDA(cudaFreeAsync(d_S_colidx, stream));
        CHECK_CUDA(cudaFreeAsync(d_S_values, stream));
        cudaEventDestroy(start_spgemm);
        cudaEventDestroy(stop_spgemm);
    };

    cusparseSpGEMMAlg_t alg = CUSPARSE_SPGEMM_DEFAULT;
    for (int attempt = 0; attempt < 2; ++attempt) {
        cudaEventRecord(start_spgemm, stream);
        TCUDB_CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&spgemmDesc));
        if (attempt == 0) {
            TCUDB_CHECK_CUSPARSE( cusparseSpGEMM_workEstimation(handle, opA, opB,
                                        &alpha, matA, matB, &beta, matC,
                                        computeType, alg,
                                        spgemmDesc, &bufferSize1, NULL) );
            CHECK_CUDA(cudaMallocAsync((void**)&dBuffer1, bufferSize1, stream));
            TCUDB_CHECK_CUSPARSE( cusparseSpGEMM_workEstimation(handle, opA, opB,
                                        &alpha, matA, matB, &beta, matC,
                                        computeType, alg,
                                        spgemmDesc, &bufferSize1, dBuffer1) );
            TCUDB_CHECK_CUSPARSE( cusparseSpGEMM_compute(handle, opA, opB,
                                &alpha, matA, matB, &beta, matC,
                                computeType, alg,
                                spgemmDesc, &bufferSize2, NULL) );
            CHECK_CUDA(cudaMallocAsync((void**)&dBuffer2, bufferSize2, stream));
            error_state = cusparseSpGEMM_compute(handle, opA, opB,
                                &alpha, matA, matB, &beta, matC,
                                computeType, alg,
                                spgemmDesc, &bufferSize2, dBuffer2);
            if (error_state == CUSPARSE_STATUS_INSUFFICIENT_RESOURCES) {
                CHECK_CUDA(cudaFreeAsync(dBuffer1, stream));
                CHECK_CUDA(cudaFreeAsync(dBuffer2, stream));
                dBuffer1 = NULL;
                dBuffer2 = NULL;
                cusparseSpGEMM_destroyDescr(spgemmDesc);
                spgemmDesc = NULL;
                alg = CUSPARSE_SPGEMM_ALG2;
                printf("[Retry] Switching algorithm to CUSPARSE_SPGEMM_ALG2...\n");
                continue;
            }
            if (error_state != CUSPARSE_STATUS_SUCCESS) {
                printf("dBuffer1: bufferSize1 = %ld = %.3lfGB\n", bufferSize1, (double)bufferSize1 / 1024 / 1024 / 1024);
                printf("dBuffer2: bufferSize2 = %ld = %.3lfGB\n", bufferSize2, (double)bufferSize2 / 1024 / 1024 / 1024);
                printf("cusparseSpGEMM_compute Return Value : %s\n", cusparseGetErrorString(error_state));
                if (dBuffer1) CHECK_CUDA(cudaFreeAsync(dBuffer1, stream));
                if (dBuffer2) CHECK_CUDA(cudaFreeAsync(dBuffer2, stream));
                release_inputs();
                return EXIT_FAILURE;
            }
            break;
        }

        // ALG2: bounded memory via an estimate of the intermediate products.
        TCUDB_CHECK_CUSPARSE( cusparseSpGEMM_workEstimation(handle, opA, opB,
                                        &alpha, matA, matB, &beta, matC,
                                        computeType, alg,
                                        spgemmDesc, &bufferSize1, NULL) );
        CHECK_CUDA(cudaMallocAsync((void**)&dBuffer1, bufferSize1, stream));
        TCUDB_CHECK_CUSPARSE( cusparseSpGEMM_workEstimation(handle, opA, opB,
                                        &alpha, matA, matB, &beta, matC,
                                        computeType, alg,
                                        spgemmDesc, &bufferSize1, dBuffer1) );
        TCUDB_CHECK_CUSPARSE( cusparseSpGEMM_estimateMemory(handle, opA, opB,
                                        &alpha, matA, matB, &beta, matC,
                                        computeType, alg,
                                        spgemmDesc, chunk_fraction,
                                        &bufferSize3, NULL, NULL) );
        CHECK_CUDA(cudaMallocAsync((void**)&dBuffer3, bufferSize3, stream));
        TCUDB_CHECK_CUSPARSE( cusparseSpGEMM_estimateMemory(handle, opA, opB,
                                        &alpha, matA, matB, &beta, matC,
                                        computeType, alg,
                                        spgemmDesc, chunk_fraction,
                                        &bufferSize3, dBuffer3,
                                        &bufferSize2) );
        CHECK_CUDA(cudaFreeAsync(dBuffer3, stream));
        CHECK_CUDA(cudaMallocAsync((void**)&dBuffer2, bufferSize2, stream));
        error_state = cusparseSpGEMM_compute(handle, opA, opB,
                                        &alpha, matA, matB, &beta, matC,
                                        computeType, alg,
                                        spgemmDesc, &bufferSize2, dBuffer2);
        if (error_state != CUSPARSE_STATUS_SUCCESS) {
            printf("[CUSPARSE_SPGEMM_ALG2] cusparseSpGEMM_compute Return Value : %s\n", cusparseGetErrorString(error_state));
            if (dBuffer1) CHECK_CUDA(cudaFreeAsync(dBuffer1, stream));
            if (dBuffer2) CHECK_CUDA(cudaFreeAsync(dBuffer2, stream));
            release_inputs();
            return EXIT_FAILURE;
        }
    }

    int64_t C_num_rows1, C_num_cols1, C_nnz1;
    cusparseSpMatGetSize(matC, &C_num_rows1, &C_num_cols1, &C_nnz1);
    assert(C_num_rows1 == R_num_rows);

    int* dC_rowptr;
    int* dC_colidx;
    float* dC_values;
    CHECK_CUDA(cudaMallocAsync((void**)&dC_rowptr, (R_num_rows + 1) * sizeof(int), stream));
    CHECK_CUDA(cudaMallocAsync((void**)&dC_colidx, C_nnz1 * sizeof(int), stream));
    CHECK_CUDA(cudaMallocAsync((void**)&dC_values, C_nnz1 * sizeof(float), stream));

    cusparseCsrSetPointers(matC, dC_rowptr, dC_colidx, dC_values);
    cusparseSpGEMM_copy(handle, opA, opB, &alpha, matA, matB, &beta, matC, computeType, alg, spgemmDesc);

    cudaEventRecord(stop_spgemm, stream);
    cudaEventSynchronize(stop_spgemm);
    float spgemm_ms = 0.0f;
    cudaEventElapsedTime(&spgemm_ms, start_spgemm, stop_spgemm);

    CHECK_CUDA(cudaFreeAsync(dBuffer1, stream));
    CHECK_CUDA(cudaFreeAsync(dBuffer2, stream));
    release_inputs();

    gjp::StreamTimer materialize_timer;
    materialize_timer.start_timing(stream);
    csr_to_pairs(dC_rowptr, dC_colidx, dC_values, R_num_rows, C_nnz1, d_ID2V_x, d_ID2V_z, d_result, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    times.materialize_ms = materialize_timer.stop_timing(stream);

    CHECK_CUDA(cudaFreeAsync(dC_rowptr, stream));
    CHECK_CUDA(cudaFreeAsync(dC_colidx, stream));
    CHECK_CUDA(cudaFreeAsync(dC_values, stream));

    times.spgemm_ms = spgemm_ms;
    join_project_count = C_nnz1;
    return EXIT_SUCCESS;
}

}  // namespace baselines::tcudb
