#pragma once

#include <cuda_runtime.h>
#include <cusparse.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <baselines/tcudb/hash_mapping.cuh>
#include <baselines/tcudb/tuple_to_csr.cuh>

#include <bench/multiway/chain.cuh>

namespace bench::multiway {

static inline void check_cusparse_status(cusparseStatus_t status, int line)
{
    if (status != CUSPARSE_STATUS_SUCCESS) {
        throw std::runtime_error(
            "cuSPARSE failure at line " + std::to_string(line) + ": " +
            cusparseGetErrorString(status));
    }
}

#define CHECK_CUSPARSE(call) check_cusparse_status((call), __LINE__)

struct SpGEMMResult {
    int* d_row_ptr = nullptr;
    int* d_col_idx = nullptr;
    float* d_values = nullptr;
    int rows = 0;
    std::size_t nnz = 0;
};

static inline SpGEMMResult run_cusparse_spgemm(
    int rows_R, int shared_dim, int cols_S,
    int nnz_R, int nnz_S,
    int* d_R_row_ptr, int* d_R_col_idx, float* d_R_values,
    int* d_S_row_ptr, int* d_S_col_idx, float* d_S_values,
    cudaStream_t stream)
{
    SpGEMMResult output;
    output.rows = rows_R;

    cusparseHandle_t handle = nullptr;
    cusparseSpMatDescr_t mat_R = nullptr;
    cusparseSpMatDescr_t mat_S = nullptr;
    cusparseSpMatDescr_t mat_C = nullptr;
    cusparseSpGEMMDescr_t descriptor = nullptr;
    void* buffer_1 = nullptr;
    void* buffer_2 = nullptr;
    std::size_t buffer_1_size = 0;
    std::size_t buffer_2_size = 0;

    CHECK_CUSPARSE(cusparseCreate(&handle));
    CHECK_CUSPARSE(cusparseSetStream(handle, stream));
    CHECK_CUSPARSE(cusparseCreateCsr(
        &mat_R,
        rows_R, shared_dim, nnz_R,
        d_R_row_ptr, d_R_col_idx, d_R_values,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO,
        CUDA_R_32F));
    CHECK_CUSPARSE(cusparseCreateCsr(
        &mat_S,
        shared_dim, cols_S, nnz_S,
        d_S_row_ptr, d_S_col_idx, d_S_values,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO,
        CUDA_R_32F));
    CHECK_CUSPARSE(cusparseCreateCsr(
        &mat_C,
        rows_R, cols_S, 0,
        nullptr, nullptr, nullptr,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO,
        CUDA_R_32F));
    CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&descriptor));

    constexpr cusparseOperation_t op = CUSPARSE_OPERATION_NON_TRANSPOSE;
    constexpr cudaDataType compute_type = CUDA_R_32F;
    constexpr cusparseSpGEMMAlg_t algorithm = CUSPARSE_SPGEMM_DEFAULT;
    float alpha = 1.0f;
    float beta = 0.0f;

    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
        handle, op, op, &alpha, mat_R, mat_S, &beta, mat_C,
        compute_type, algorithm, descriptor, &buffer_1_size, nullptr));
    if (buffer_1_size > 0) CHECK_CUDA(cudaMallocAsync(&buffer_1, buffer_1_size, stream));
    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
        handle, op, op, &alpha, mat_R, mat_S, &beta, mat_C,
        compute_type, algorithm, descriptor, &buffer_1_size, buffer_1));

    CHECK_CUSPARSE(cusparseSpGEMM_compute(
        handle, op, op, &alpha, mat_R, mat_S, &beta, mat_C,
        compute_type, algorithm, descriptor, &buffer_2_size, nullptr));
    if (buffer_2_size > 0) CHECK_CUDA(cudaMallocAsync(&buffer_2, buffer_2_size, stream));
    CHECK_CUSPARSE(cusparseSpGEMM_compute(
        handle, op, op, &alpha, mat_R, mat_S, &beta, mat_C,
        compute_type, algorithm, descriptor, &buffer_2_size, buffer_2));

    std::int64_t result_rows = 0;
    std::int64_t result_cols = 0;
    std::int64_t result_nnz = 0;
    CHECK_CUSPARSE(cusparseSpMatGetSize(mat_C, &result_rows, &result_cols, &result_nnz));
    if (result_nnz > INT_MAX) {
        throw std::runtime_error("TCUDB SpGEMM result exceeds int32 CSR capacity");
    }
    output.nnz = static_cast<std::size_t>(result_nnz);
    CHECK_CUDA(cudaMallocAsync(&output.d_row_ptr, sizeof(int) * (static_cast<std::size_t>(rows_R) + 1), stream));
    if (output.nnz > 0) {
        CHECK_CUDA(cudaMallocAsync(&output.d_col_idx, sizeof(int) * output.nnz, stream));
        CHECK_CUDA(cudaMallocAsync(&output.d_values, sizeof(float) * output.nnz, stream));
    }
    CHECK_CUSPARSE(cusparseCsrSetPointers(mat_C, output.d_row_ptr, output.d_col_idx, output.d_values));
    CHECK_CUSPARSE(cusparseSpGEMM_copy(
        handle, op, op, &alpha, mat_R, mat_S, &beta, mat_C,
        compute_type, algorithm, descriptor));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    if (buffer_1 != nullptr) CHECK_CUDA(cudaFreeAsync(buffer_1, stream));
    if (buffer_2 != nullptr) CHECK_CUDA(cudaFreeAsync(buffer_2, stream));
    CHECK_CUSPARSE(cusparseSpGEMM_destroyDescr(descriptor));
    CHECK_CUSPARSE(cusparseDestroySpMat(mat_R));
    CHECK_CUSPARSE(cusparseDestroySpMat(mat_S));
    CHECK_CUSPARSE(cusparseDestroySpMat(mat_C));
    CHECK_CUSPARSE(cusparseDestroy(handle));
    return output;
}

__global__ void csr_to_relation_kernel(
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
    int rows,
    const int* __restrict__ id_to_x, const int* __restrict__ id_to_z,
    bool swap_output,
    int* __restrict__ left, int* __restrict__ right)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    for (int position = row_ptr[row] + threadIdx.x;
         position < row_ptr[row + 1];
         position += blockDim.x) {
        const int column = col_idx[position];
        if (swap_output) {
            left[position] = id_to_z[column];
            right[position] = id_to_x[row];
        } else {
            left[position] = id_to_x[row];
            right[position] = id_to_z[column];
        }
    }
}

class TCUDBExecutor {
public:
    explicit TCUDBExecutor(cudaStream_t stream) : stream_(stream) {}

    DeviceRelation execute(const DeviceRelation& left, const DeviceRelation& right, StageMetrics& metrics, bool)
    {
        const bool swapped = right.size > left.size;
        int* d_Rx = swapped ? right.d_right : left.d_left;
        int* d_Ry = swapped ? right.d_left : left.d_right;
        int* d_Sz = swapped ? left.d_left : right.d_right;
        int* d_Sy = swapped ? left.d_right : right.d_left;
        const std::size_t nR = swapped ? right.size : left.size;
        const std::size_t nS = swapped ? left.size : right.size;

        int* d_Rm_x = nullptr;
        int* d_Rm_y = nullptr;
        int* d_Sm_z = nullptr;
        int* d_Sm_y = nullptr;
        int* d_id_to_x = nullptr;
        int* d_id_to_z = nullptr;
        std::size_t mapped_R = 0;
        std::size_t mapped_S = 0;
        int xmax = -1;
        int ymax = -1;
        int zmax = -1;

        SyncTimer mapping_timer(stream_);
        baselines::tcudb::gpu_mapping_cuco_hash<int, int, int>(
            d_Rx, d_Ry, checked_tuple_count(nR, swapped ? right.name : left.name),
            d_Sz, d_Sy, checked_tuple_count(nS, swapped ? left.name : right.name),
            d_Rm_x, d_Rm_y, mapped_R,
            d_Sm_z, d_Sm_y, mapped_S,
            d_id_to_x, d_id_to_z,
            xmax, ymax, zmax,
            stream_);

        DeviceRelation output;
        output.left_domain = left.left_domain;
        output.right_domain = right.right_domain;
        output.name = left.name + " x " + right.name;

        if (mapped_R == 0 || mapped_S == 0 || xmax < 0 || ymax < 0 || zmax < 0) {
            metrics.mapping_ms = mapping_timer.stop();
            metrics.selected_strategy = "TCUDB-cuSPARSE(empty)";
            free_mapping(d_Rm_x, d_Rm_y, d_Sm_z, d_Sm_y, d_id_to_x, d_id_to_z);
            return output;
        }

        const int dim_x = xmax + 1;
        const int dim_y = ymax + 1;
        const int dim_z = zmax + 1;
        int* d_R_row_ptr = nullptr;
        int* d_R_col_idx = nullptr;
        float* d_R_values = nullptr;
        int* d_S_row_ptr = nullptr;
        int* d_S_col_idx = nullptr;
        float* d_S_values = nullptr;
        std::uint32_t nnz_R = 0;
        std::uint32_t nnz_S = 0;
        baselines::tcudb::dedup_tuples_to_csr<int, float>(
            d_Rm_x, d_Rm_y, checked_tuple_count(mapped_R, "mapped R"),
            dim_x, dim_y,
            d_R_row_ptr, d_R_col_idx, d_R_values,
            nnz_R,
            stream_);
        baselines::tcudb::dedup_tuples_to_csr<int, float>(
            d_Sm_y, d_Sm_z, checked_tuple_count(mapped_S, "mapped S"),
            dim_y, dim_z,
            d_S_row_ptr, d_S_col_idx, d_S_values,
            nnz_S,
            stream_);
        metrics.mapping_ms = mapping_timer.stop();

        metrics.nx = static_cast<std::size_t>(swapped ? dim_z : dim_x);
        metrics.ny = static_cast<std::size_t>(dim_y);
        metrics.nz = static_cast<std::size_t>(swapped ? dim_x : dim_z);
        metrics.nnz_left = swapped ? nnz_S : nnz_R;
        metrics.nnz_right = swapped ? nnz_R : nnz_S;
        metrics.selected_strategy = "TCUDB-cuSPARSE";

        SyncTimer execution_timer(stream_);
        SpGEMMResult product = run_cusparse_spgemm(
            dim_x, dim_y, dim_z,
            static_cast<int>(nnz_R), static_cast<int>(nnz_S),
            d_R_row_ptr, d_R_col_idx, d_R_values,
            d_S_row_ptr, d_S_col_idx, d_S_values,
            stream_);
        metrics.execution_ms = execution_timer.stop();

        SyncTimer materialization_timer(stream_);
        output.size = product.nnz;
        if (output.size > 0) {
            CHECK_CUDA(cudaMallocAsync(&output.d_left, sizeof(int) * output.size, stream_));
            CHECK_CUDA(cudaMallocAsync(&output.d_right, sizeof(int) * output.size, stream_));
            csr_to_relation_kernel<<<product.rows, 256, 0, stream_>>>(
                product.d_row_ptr, product.d_col_idx,
                product.rows,
                d_id_to_x, d_id_to_z,
                swapped,
                output.d_left, output.d_right);
            CHECK_CUDA(cudaGetLastError());
        }
        metrics.materialization_ms = materialization_timer.stop();

        CHECK_CUDA(cudaFreeAsync(product.d_row_ptr, stream_));
        if (product.d_col_idx != nullptr) CHECK_CUDA(cudaFreeAsync(product.d_col_idx, stream_));
        if (product.d_values != nullptr) CHECK_CUDA(cudaFreeAsync(product.d_values, stream_));
        CHECK_CUDA(cudaFreeAsync(d_R_row_ptr, stream_));
        CHECK_CUDA(cudaFreeAsync(d_R_col_idx, stream_));
        CHECK_CUDA(cudaFreeAsync(d_R_values, stream_));
        CHECK_CUDA(cudaFreeAsync(d_S_row_ptr, stream_));
        CHECK_CUDA(cudaFreeAsync(d_S_col_idx, stream_));
        CHECK_CUDA(cudaFreeAsync(d_S_values, stream_));
        free_mapping(d_Rm_x, d_Rm_y, d_Sm_z, d_Sm_y, d_id_to_x, d_id_to_z);
        return output;
    }

    void finish() {}

private:
    void free_mapping(int* d_Rm_x, int* d_Rm_y, int* d_Sm_z, int* d_Sm_y, int* d_id_to_x, int* d_id_to_z)
    {
        if (d_Rm_x != nullptr) CHECK_CUDA(cudaFreeAsync(d_Rm_x, stream_));
        if (d_Rm_y != nullptr) CHECK_CUDA(cudaFreeAsync(d_Rm_y, stream_));
        if (d_Sm_z != nullptr) CHECK_CUDA(cudaFreeAsync(d_Sm_z, stream_));
        if (d_Sm_y != nullptr) CHECK_CUDA(cudaFreeAsync(d_Sm_y, stream_));
        if (d_id_to_x != nullptr) CHECK_CUDA(cudaFreeAsync(d_id_to_x, stream_));
        if (d_id_to_z != nullptr) CHECK_CUDA(cudaFreeAsync(d_id_to_z, stream_));
    }

    cudaStream_t stream_ = nullptr;
};

}  // namespace bench::multiway
