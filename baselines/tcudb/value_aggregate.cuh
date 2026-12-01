#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include <cub/cub.cuh>

#include <baselines/tcudb/value_mapping.cuh>
#include <gjp/common/cuda_utils.cuh>

/*
 * TCUDB baseline for the join-aggregate SUM(R.value * S.value).
 * The sparse path follows tcuspmm_gbAB in trunk/src/cuda/tcuSpMM.cu of the TCUDB source code and uses FP32 cuSPARSE SpGEMM.
 * The dense path follows trunk/src/cuda/tcuJoin.cu of the same code and uses FP16 inputs with FP32 Tensor Core accumulation.
 *
 * Source code: https://github.com/escalab/TCUDB
 * Reference: Yu-Ching Hu, Yuliang Li, and Hung-Wei Tseng. 2022. TCUDB: Accelerating Database with Tensor Processors.
 *            In Proc. ACM Manag. of Data (SIGMOD '22). https://doi.org/10.1145/3514221.3517869
 */
namespace baselines::tcudb::value {

inline void check_cusparse(cusparseStatus_t status, const char* expression, const char* file, int line)
{
    if (status != CUSPARSE_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string("cuSPARSE failure: ") + expression + " at " + file +
            ":" + std::to_string(line) + " (" +
            cusparseGetErrorString(status) + ")");
    }
}

#define TCUDB_CHECK_CUSPARSE(expr) \
    ::baselines::tcudb::value::check_cusparse((expr), #expr, __FILE__, __LINE__)

class Timer {
public:
    explicit Timer(cudaStream_t stream) : stream_(stream)
    {
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        start_ = std::chrono::high_resolution_clock::now();
    }

    double stop()
    {
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - start_).count();
    }

private:
    cudaStream_t stream_;
    std::chrono::high_resolution_clock::time_point start_;
};

struct CellState {
    std::int64_t value_sum;
    std::uint64_t multiplicity;
};

struct AddCellState {
    __host__ __device__ CellState operator()(const CellState& lhs, const CellState& rhs) const {
        return CellState{
            lhs.value_sum + rhs.value_sum,
            lhs.multiplicity + rhs.multiplicity};
    }
};

struct CSR {
    int* d_row_ptr = nullptr;
    int* d_col_idx = nullptr;
    float* d_value_sum = nullptr;
    float* d_multiplicity = nullptr;
    int nrow = 0;
    int ncol = 0;
    std::uint32_t nnz = 0;
    std::uint64_t max_abs_value_sum = 0;
    std::uint64_t max_multiplicity = 0;

    void free_async(cudaStream_t stream)
    {
        if (d_row_ptr != nullptr) CHECK_CUDA(cudaFreeAsync(d_row_ptr, stream));
        if (d_col_idx != nullptr) CHECK_CUDA(cudaFreeAsync(d_col_idx, stream));
        if (d_value_sum != nullptr) CHECK_CUDA(cudaFreeAsync(d_value_sum, stream));
        if (d_multiplicity != nullptr) {
            CHECK_CUDA(cudaFreeAsync(d_multiplicity, stream));
        }
        d_row_ptr = nullptr;
        d_col_idx = nullptr;
        d_value_sum = nullptr;
        d_multiplicity = nullptr;
        nrow = ncol = 0;
        nnz = 0;
    }
};

struct MatrixPair {
    CSR r;
    CSR s;

    void free_async(cudaStream_t stream)
    {
        r.free_async(stream);
        s.free_async(stream);
    }
};

struct PairXZFloatAggregate {
    int x;
    int z;
    float numerator;
    float count;
};

enum class Path {
    CuSparseSpGEMM,
    HGEMM,
};

static inline const char* path_name(Path path)
{
    return path == Path::CuSparseSpGEMM
        ? "TCUDB-cuSPARSE-SpGEMM"
        : "TCUDB-HGEMM";
}

struct RunResult {
    PairXZFloatAggregate* d_output = nullptr;
    std::size_t output_count = 0;
    std::size_t output_capacity = 0;
    Path path = Path::CuSparseSpGEMM;
    double representation_ms = 0.0;
    double output_allocation_ms = 0.0;
    double cusparse_setup_ms = 0.0;
    double numerator_mm_ms = 0.0;
    double count_mm_ms = 0.0;
    double materialization_ms = 0.0;
    bool numeric_exact = false;
    bool positive_sum_count_product_skipped = false;
    std::uint32_t r_unique_nnz = 0;
    std::uint32_t s_unique_nnz = 0;
    std::uint64_t max_mult_r = 0;
    std::uint64_t max_mult_s = 0;

    void free_async(cudaStream_t stream)
    {
        if (d_output != nullptr) CHECK_CUDA(cudaFreeAsync(d_output, stream));
        d_output = nullptr;
        output_count = output_capacity = 0;
    }
};

__global__ void pack_mapped_cells(
    const int* __restrict__ row, const int* __restrict__ col, const std::int32_t* __restrict__ values,
    int count,
    std::uint64_t* __restrict__ keys, CellState* __restrict__ states)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    keys[i] =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(row[i])) << 32) |
        static_cast<std::uint32_t>(col[i]);
    states[i] = CellState{values[i], 1};
}

__global__ void fill_reduced_csr(
    const std::uint64_t* __restrict__ keys, const CellState* __restrict__ states,
    int count,
    int* __restrict__ row_counts, int* __restrict__ col_idx,
    float* __restrict__ value_sum, float* __restrict__ multiplicity,
    unsigned long long* __restrict__ max_abs_value, unsigned long long* __restrict__ max_mult)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    const int row = static_cast<int>(static_cast<std::uint32_t>(keys[i] >> 32));
    col_idx[i] = static_cast<int>(static_cast<std::uint32_t>(keys[i]));
    value_sum[i] = static_cast<float>(states[i].value_sum);
    multiplicity[i] = static_cast<float>(states[i].multiplicity);
    atomicAdd(&row_counts[row], 1);
    const std::uint64_t abs_value = states[i].value_sum < 0
        ? static_cast<std::uint64_t>(-(states[i].value_sum + 1)) + 1
        : static_cast<std::uint64_t>(states[i].value_sum);
    atomicMax(max_abs_value, static_cast<unsigned long long>(abs_value));
    atomicMax(max_mult, static_cast<unsigned long long>(states[i].multiplicity));
}

static inline CSR mapped_tuples_to_csr(
    const int* d_row, const int* d_col, const std::int32_t* d_value, int tuple_count,
    int nrow, int ncol,
    cudaStream_t stream)
{
    CSR output;
    output.nrow = nrow;
    output.ncol = ncol;
    if (tuple_count <= 0) {
        CHECK_CUDA(cudaMallocAsync(&output.d_row_ptr, sizeof(int) * (output.nrow + 1), stream));
        CHECK_CUDA(cudaMemsetAsync(output.d_row_ptr, 0, sizeof(int) * (output.nrow + 1), stream));
        return output;
    }

    std::uint64_t* d_keys = nullptr;
    std::uint64_t* d_sorted_keys = nullptr;
    std::uint64_t* d_unique_keys = nullptr;
    CellState* d_states = nullptr;
    CellState* d_sorted_states = nullptr;
    CellState* d_unique_states = nullptr;
    int* d_num_runs = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_keys, sizeof(std::uint64_t) * tuple_count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_sorted_keys, sizeof(std::uint64_t) * tuple_count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_unique_keys, sizeof(std::uint64_t) * tuple_count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_states, sizeof(CellState) * tuple_count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_sorted_states, sizeof(CellState) * tuple_count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_unique_states, sizeof(CellState) * tuple_count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_num_runs, sizeof(int), stream));
    pack_mapped_cells<<<(tuple_count + 255) / 256, 256, 0, stream>>>(
        d_row, d_col, d_value, tuple_count,
        d_keys, d_states);
    CHECK_CUDA(cudaGetLastError());

    void* sort_temporary = nullptr;
    std::size_t sort_temporary_bytes = 0;
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
        nullptr, sort_temporary_bytes,
        d_keys, d_sorted_keys,
        d_states, d_sorted_states,
        tuple_count, 0, 64, stream));
    if (sort_temporary_bytes > 0) {
        CHECK_CUDA(cudaMallocAsync(&sort_temporary, sort_temporary_bytes, stream));
    }
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
        sort_temporary, sort_temporary_bytes,
        d_keys, d_sorted_keys,
        d_states, d_sorted_states,
        tuple_count, 0, 64, stream));

    void* reduce_temporary = nullptr;
    std::size_t reduce_temporary_bytes = 0;
    CHECK_CUDA(cub::DeviceReduce::ReduceByKey(
        nullptr, reduce_temporary_bytes,
        d_sorted_keys, d_unique_keys,
        d_sorted_states, d_unique_states,
        d_num_runs, AddCellState{}, tuple_count, stream));
    if (reduce_temporary_bytes > 0) {
        CHECK_CUDA(cudaMallocAsync(&reduce_temporary, reduce_temporary_bytes, stream));
    }
    CHECK_CUDA(cub::DeviceReduce::ReduceByKey(
        reduce_temporary, reduce_temporary_bytes,
        d_sorted_keys, d_unique_keys,
        d_sorted_states, d_unique_states,
        d_num_runs, AddCellState{}, tuple_count, stream));
    int unique_count = 0;
    CHECK_CUDA(cudaMemcpyAsync(&unique_count, d_num_runs, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    output.nnz = static_cast<std::uint32_t>(unique_count);
    CHECK_CUDA(cudaMallocAsync(&output.d_row_ptr, sizeof(int) * (output.nrow + 1), stream));
    CHECK_CUDA(cudaMemsetAsync(output.d_row_ptr, 0, sizeof(int) * (output.nrow + 1), stream));
    CHECK_CUDA(cudaMallocAsync(&output.d_col_idx, sizeof(int) * unique_count, stream));
    CHECK_CUDA(cudaMallocAsync(&output.d_value_sum, sizeof(float) * unique_count, stream));
    CHECK_CUDA(cudaMallocAsync(&output.d_multiplicity, sizeof(float) * unique_count, stream));
    int* d_row_counts = nullptr;
    unsigned long long* d_max_abs = nullptr;
    unsigned long long* d_max_mult = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_row_counts, sizeof(int) * output.nrow, stream));
    CHECK_CUDA(cudaMemsetAsync(d_row_counts, 0, sizeof(int) * output.nrow, stream));
    CHECK_CUDA(cudaMallocAsync(&d_max_abs, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMallocAsync(&d_max_mult, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMemsetAsync(d_max_abs, 0, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMemsetAsync(d_max_mult, 0, sizeof(unsigned long long), stream));
    fill_reduced_csr<<<(unique_count + 255) / 256, 256, 0, stream>>>(
        d_unique_keys, d_unique_states, unique_count,
        d_row_counts, output.d_col_idx,
        output.d_value_sum, output.d_multiplicity,
        d_max_abs, d_max_mult);
    CHECK_CUDA(cudaGetLastError());
    void* scan_temporary = nullptr;
    std::size_t scan_temporary_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(
        nullptr, scan_temporary_bytes,
        d_row_counts, output.d_row_ptr + 1, output.nrow, stream));
    if (scan_temporary_bytes > 0) {
        CHECK_CUDA(cudaMallocAsync(&scan_temporary, scan_temporary_bytes, stream));
    }
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(
        scan_temporary, scan_temporary_bytes,
        d_row_counts, output.d_row_ptr + 1, output.nrow, stream));
    CHECK_CUDA(cudaMemcpyAsync(
        &output.max_abs_value_sum, d_max_abs,
        sizeof(output.max_abs_value_sum), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(
        &output.max_multiplicity, d_max_mult,
        sizeof(output.max_multiplicity), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    if (sort_temporary != nullptr) {
        CHECK_CUDA(cudaFreeAsync(sort_temporary, stream));
    }
    if (reduce_temporary != nullptr) {
        CHECK_CUDA(cudaFreeAsync(reduce_temporary, stream));
    }
    if (scan_temporary != nullptr) {
        CHECK_CUDA(cudaFreeAsync(scan_temporary, stream));
    }
    CHECK_CUDA(cudaFreeAsync(d_keys, stream));
    CHECK_CUDA(cudaFreeAsync(d_sorted_keys, stream));
    CHECK_CUDA(cudaFreeAsync(d_unique_keys, stream));
    CHECK_CUDA(cudaFreeAsync(d_states, stream));
    CHECK_CUDA(cudaFreeAsync(d_sorted_states, stream));
    CHECK_CUDA(cudaFreeAsync(d_unique_states, stream));
    CHECK_CUDA(cudaFreeAsync(d_num_runs, stream));
    CHECK_CUDA(cudaFreeAsync(d_row_counts, stream));
    CHECK_CUDA(cudaFreeAsync(d_max_abs, stream));
    CHECK_CUDA(cudaFreeAsync(d_max_mult, stream));
    return output;
}

static inline MatrixPair construct_grouped_matrices(const HashMappedValueInputs& mapped, cudaStream_t stream)
{
    MatrixPair output;
    output.r = mapped_tuples_to_csr(
        mapped.d_rx, mapped.d_ry, mapped.d_r_value,
        static_cast<int>(mapped.mapped_r),
        mapped.nx, mapped.ny, stream);
    output.s = mapped_tuples_to_csr(
        mapped.d_sy, mapped.d_sz, mapped.d_s_value,
        static_cast<int>(mapped.semijoined_s),
        mapped.ny, mapped.nz, stream);
    return output;
}

struct SpGEMMResult {
    int* d_row_ptr = nullptr;
    int* d_col_idx = nullptr;
    float* d_values = nullptr;
    std::int64_t nnz = 0;
    double setup_ms = 0.0;
    double elapsed_ms = 0.0;

    void free_async(cudaStream_t stream)
    {
        if (d_row_ptr != nullptr) CHECK_CUDA(cudaFreeAsync(d_row_ptr, stream));
        if (d_col_idx != nullptr) CHECK_CUDA(cudaFreeAsync(d_col_idx, stream));
        if (d_values != nullptr) CHECK_CUDA(cudaFreeAsync(d_values, stream));
        d_row_ptr = d_col_idx = nullptr;
        d_values = nullptr;
        nnz = 0;
    }
};

static inline SpGEMMResult run_spgemm(
    const CSR& a, const float* a_values,
    const CSR& b, const float* b_values,
    cudaStream_t stream)
{
    SpGEMMResult output;
    cusparseHandle_t handle = nullptr;
    cusparseSpMatDescr_t mat_a = nullptr;
    cusparseSpMatDescr_t mat_b = nullptr;
    cusparseSpMatDescr_t mat_c = nullptr;
    cusparseSpGEMMDescr_t descriptor = nullptr;
    Timer setup_timer(stream);
    TCUDB_CHECK_CUSPARSE(cusparseCreate(&handle));
    TCUDB_CHECK_CUSPARSE(cusparseSetStream(handle, stream));
    TCUDB_CHECK_CUSPARSE(cusparseCreateCsr(
        &mat_a, a.nrow, a.ncol, a.nnz,
        a.d_row_ptr, a.d_col_idx, const_cast<float*>(a_values),
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    TCUDB_CHECK_CUSPARSE(cusparseCreateCsr(
        &mat_b, b.nrow, b.ncol, b.nnz,
        b.d_row_ptr, b.d_col_idx, const_cast<float*>(b_values),
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    TCUDB_CHECK_CUSPARSE(cusparseCreateCsr(
        &mat_c, a.nrow, b.ncol, 0,
        nullptr, nullptr, nullptr,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    TCUDB_CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&descriptor));
    output.setup_ms = setup_timer.stop();
    const float alpha = 1.0f;
    const float beta = 0.0f;
    std::size_t buffer1_bytes = 0;
    std::size_t buffer2_bytes = 0;
    void* buffer1 = nullptr;
    void* buffer2 = nullptr;
    Timer timer(stream);
    TCUDB_CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, mat_a, mat_b, &beta, mat_c,
        CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, descriptor,
        &buffer1_bytes, nullptr));
    if (buffer1_bytes > 0) CHECK_CUDA(cudaMallocAsync(&buffer1, buffer1_bytes, stream));
    TCUDB_CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, mat_a, mat_b, &beta, mat_c,
        CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, descriptor,
        &buffer1_bytes, buffer1));
    TCUDB_CHECK_CUSPARSE(cusparseSpGEMM_compute(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, mat_a, mat_b, &beta, mat_c,
        CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, descriptor,
        &buffer2_bytes, nullptr));
    if (buffer2_bytes > 0) CHECK_CUDA(cudaMallocAsync(&buffer2, buffer2_bytes, stream));
    TCUDB_CHECK_CUSPARSE(cusparseSpGEMM_compute(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, mat_a, mat_b, &beta, mat_c,
        CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, descriptor,
        &buffer2_bytes, buffer2));
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    TCUDB_CHECK_CUSPARSE(cusparseSpMatGetSize(mat_c, &rows, &cols, &output.nnz));
    CHECK_CUDA(cudaMallocAsync(&output.d_row_ptr, sizeof(int) * (a.nrow + 1), stream));
    if (output.nnz > 0) {
        CHECK_CUDA(cudaMallocAsync(&output.d_col_idx, sizeof(int) * output.nnz, stream));
        CHECK_CUDA(cudaMallocAsync(&output.d_values, sizeof(float) * output.nnz, stream));
    }
    TCUDB_CHECK_CUSPARSE(cusparseCsrSetPointers(mat_c, output.d_row_ptr, output.d_col_idx, output.d_values));
    TCUDB_CHECK_CUSPARSE(cusparseSpGEMM_copy(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, mat_a, mat_b, &beta, mat_c,
        CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, descriptor));
    output.elapsed_ms = timer.stop();
    if (buffer1 != nullptr) CHECK_CUDA(cudaFreeAsync(buffer1, stream));
    if (buffer2 != nullptr) CHECK_CUDA(cudaFreeAsync(buffer2, stream));
    TCUDB_CHECK_CUSPARSE(cusparseSpGEMM_destroyDescr(descriptor));
    TCUDB_CHECK_CUSPARSE(cusparseDestroySpMat(mat_a));
    TCUDB_CHECK_CUSPARSE(cusparseDestroySpMat(mat_b));
    TCUDB_CHECK_CUSPARSE(cusparseDestroySpMat(mat_c));
    TCUDB_CHECK_CUSPARSE(cusparseDestroy(handle));
    return output;
}

__global__ void compare_spgemm_structure(
    const int* lhs_row, const int* rhs_row, int rows,
    const int* lhs_col, const int* rhs_col, std::int64_t nnz,
    unsigned int* mismatch)
{
    std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (; i <= rows; i += stride) {
        if (lhs_row[i] != rhs_row[i]) atomicExch(mismatch, 1u);
    }
    for (i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < nnz;
         i += stride) {
        if (lhs_col[i] != rhs_col[i]) atomicExch(mismatch, 1u);
    }
}

__global__ void materialize_sparse(
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
    const float* __restrict__ numerator, const float* __restrict__ count,
    int nrow,
    const int* __restrict__ id2v_x, const int* __restrict__ id2v_z,
    bool exclude_equal_pairs,
    bool use_numerator_for_presence,
    PairXZFloatAggregate* __restrict__ output, unsigned long long* __restrict__ output_count)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= nrow) return;
    for (int pos = row_ptr[row] + threadIdx.x;
         pos < row_ptr[row + 1];
         pos += blockDim.x) {
        const int x = id2v_x[row];
        const int z = id2v_z[col_idx[pos]];
        const bool present = use_numerator_for_presence
            ? numerator[pos] > 0.5f
            : count[pos] > 0.5f;
        if (present && (!exclude_equal_pairs || x != z)) {
            const auto out = atomicAdd(output_count, 1ull);
            output[out] = PairXZFloatAggregate{
                x, z, numerator[pos],
                use_numerator_for_presence ? 0.0f : count[pos]};
        }
    }
}

__global__ void csr_to_half(
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const float* __restrict__ values,
    int nrow, int ncol,
    half* __restrict__ matrix)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= nrow) return;
    for (int pos = row_ptr[row] + threadIdx.x;
         pos < row_ptr[row + 1];
         pos += blockDim.x) {
        matrix[static_cast<std::size_t>(row) * ncol + col_idx[pos]] = __float2half_rn(values[pos]);
    }
}

__global__ void materialize_dense(
    const float* __restrict__ numerator, const float* __restrict__ count,
    std::size_t cells, int nz,
    const int* __restrict__ id2v_x, const int* __restrict__ id2v_z,
    bool exclude_equal_pairs,
    bool use_numerator_for_presence,
    PairXZFloatAggregate* __restrict__ output, unsigned long long* __restrict__ output_count)
{
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (i < cells) {
        const bool present = use_numerator_for_presence
            ? numerator[i] > 0.5f
            : count[i] > 0.5f;
        if (present) {
            const int row = static_cast<int>(i / static_cast<std::size_t>(nz));
            const int col = static_cast<int>(i % static_cast<std::size_t>(nz));
            const int x = id2v_x[row];
            const int z = id2v_z[col];
            if (!exclude_equal_pairs || x != z) {
                const auto out = atomicAdd(output_count, 1ull);
                output[out] = PairXZFloatAggregate{
                    x, z, numerator[i],
                    use_numerator_for_presence ? 0.0f : count[i]};
            }
        }
        i += stride;
    }
}

static inline bool conservative_fp32_exact(const MatrixPair& matrices, int ny)
{
    constexpr long double limit = 16777216.0L;
    const long double numerator_bound =
        static_cast<long double>(ny) * matrices.r.max_abs_value_sum *
        matrices.s.max_abs_value_sum;
    const long double count_bound =
        static_cast<long double>(ny) * matrices.r.max_multiplicity *
        matrices.s.max_multiplicity;
    return matrices.r.max_abs_value_sum <= 16777216ull &&
        matrices.s.max_abs_value_sum <= 16777216ull &&
        matrices.r.max_multiplicity <= 16777216ull &&
        matrices.s.max_multiplicity <= 16777216ull &&
        numerator_bound <= limit && count_bound <= limit;
}

static inline bool conservative_hgemm_exact(const MatrixPair& matrices, int ny)
{
    return matrices.r.max_abs_value_sum <= 2048ull &&
        matrices.s.max_abs_value_sum <= 2048ull &&
        matrices.r.max_multiplicity <= 2048ull &&
        matrices.s.max_multiplicity <= 2048ull &&
        conservative_fp32_exact(matrices, ny);
}

static inline RunResult run_sparse(
    const HashMappedValueInputs& mapped,
    bool exclude_equal_pairs,
    bool omit_count_product,
    cudaStream_t stream)
{
    RunResult output;
    output.path = Path::CuSparseSpGEMM;
    Timer representation_timer(stream);
    MatrixPair matrices = construct_grouped_matrices(mapped, stream);
    output.representation_ms = representation_timer.stop();
    output.r_unique_nnz = matrices.r.nnz;
    output.s_unique_nnz = matrices.s.nnz;
    output.max_mult_r = matrices.r.max_multiplicity;
    output.max_mult_s = matrices.s.max_multiplicity;
    SpGEMMResult numerator = run_spgemm(matrices.r, matrices.r.d_value_sum, matrices.s, matrices.s.d_value_sum, stream);
    SpGEMMResult count;
    if (!omit_count_product) {
        count = run_spgemm(matrices.r, matrices.r.d_multiplicity, matrices.s, matrices.s.d_multiplicity, stream);
    }
    output.numerator_mm_ms = numerator.elapsed_ms;
    output.count_mm_ms = omit_count_product ? 0.0 : count.elapsed_ms;
    output.cusparse_setup_ms = numerator.setup_ms + (omit_count_product ? 0.0 : count.setup_ms);
    output.positive_sum_count_product_skipped = omit_count_product;
    if (!omit_count_product && numerator.nnz != count.nnz) {
        throw std::runtime_error("TCUDB numerator/count SpGEMM structures have different nnz");
    }
    unsigned int* d_mismatch = nullptr;
    if (!omit_count_product) {
        CHECK_CUDA(cudaMallocAsync(&d_mismatch, sizeof(unsigned int), stream));
        CHECK_CUDA(cudaMemsetAsync(d_mismatch, 0, sizeof(unsigned int), stream));
    }
    const int grid = static_cast<int>(std::min<std::int64_t>(
        std::max<std::int64_t>((numerator.nnz + 255) / 256,
                               (mapped.nx + 256) / 256),
        65535));
    if (!omit_count_product && grid > 0) {
        compare_spgemm_structure<<<grid, 256, 0, stream>>>(
            numerator.d_row_ptr, count.d_row_ptr, mapped.nx,
            numerator.d_col_idx, count.d_col_idx, numerator.nnz, d_mismatch);
    }
    unsigned int mismatch = 0;
    if (!omit_count_product) {
        CHECK_CUDA(cudaMemcpyAsync(&mismatch, d_mismatch, sizeof(mismatch), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaFreeAsync(d_mismatch, stream));
    }
    if (mismatch != 0) {
        throw std::runtime_error("TCUDB numerator/count SpGEMM CSR ordering differs");
    }

    Timer allocation_timer(stream);
    output.output_capacity = static_cast<std::size_t>(numerator.nnz);
    if (output.output_capacity > 0) {
        CHECK_CUDA(cudaMallocAsync(&output.d_output, sizeof(PairXZFloatAggregate) * output.output_capacity, stream));
    }
    unsigned long long* d_output_count = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_output_count, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMemsetAsync(d_output_count, 0, sizeof(unsigned long long), stream));
    output.output_allocation_ms = allocation_timer.stop();
    Timer materialization_timer(stream);
    if (mapped.nx > 0 && numerator.nnz > 0) {
        materialize_sparse<<<mapped.nx, 256, 0, stream>>>(
            numerator.d_row_ptr, numerator.d_col_idx,
            numerator.d_values, count.d_values,
            mapped.nx, mapped.d_id2v_x, mapped.d_id2v_z,
            exclude_equal_pairs, omit_count_product,
            output.d_output, d_output_count);
        CHECK_CUDA(cudaGetLastError());
    }
    output.materialization_ms = materialization_timer.stop();
    unsigned long long h_output_count = 0;
    CHECK_CUDA(cudaMemcpyAsync(
        &h_output_count, d_output_count, sizeof(h_output_count),
        cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    output.output_count = static_cast<std::size_t>(h_output_count);
    output.numeric_exact = conservative_fp32_exact(matrices, mapped.ny);
    CHECK_CUDA(cudaFreeAsync(d_output_count, stream));
    numerator.free_async(stream);
    count.free_async(stream);
    matrices.free_async(stream);
    return output;
}

static inline void run_hgemm(cublasHandle_t handle, const half* a, const half* b, float* c, int nx, int ny, int nz)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        nz, nx, ny,
        &alpha,
        b, CUDA_R_16F, nz,
        a, CUDA_R_16F, ny,
        &beta,
        c, CUDA_R_32F, nz,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

static inline RunResult run_dense(
    const HashMappedValueInputs& mapped,
    bool exclude_equal_pairs,
    bool omit_count_product,
    cublasHandle_t handle,
    cudaStream_t stream)
{
    RunResult output;
    output.path = Path::HGEMM;
    const std::size_t r_cells = static_cast<std::size_t>(mapped.nx) * mapped.ny;
    const std::size_t s_cells = static_cast<std::size_t>(mapped.ny) * mapped.nz;
    const std::size_t c_cells = static_cast<std::size_t>(mapped.nx) * mapped.nz;
    half* d_r_value = nullptr;
    half* d_s_value = nullptr;
    half* d_r_count = nullptr;
    half* d_s_count = nullptr;
    float* d_numerator = nullptr;
    float* d_count = nullptr;
    Timer representation_timer(stream);
    MatrixPair matrices = construct_grouped_matrices(mapped, stream);
    output.r_unique_nnz = matrices.r.nnz;
    output.s_unique_nnz = matrices.s.nnz;
    output.max_mult_r = matrices.r.max_multiplicity;
    output.max_mult_s = matrices.s.max_multiplicity;
    CHECK_CUDA(cudaMallocAsync(&d_r_value, sizeof(half) * r_cells, stream));
    CHECK_CUDA(cudaMallocAsync(&d_s_value, sizeof(half) * s_cells, stream));
    if (!omit_count_product) {
        CHECK_CUDA(cudaMallocAsync(&d_r_count, sizeof(half) * r_cells, stream));
        CHECK_CUDA(cudaMallocAsync(&d_s_count, sizeof(half) * s_cells, stream));
    }
    CHECK_CUDA(cudaMallocAsync(&d_numerator, sizeof(float) * c_cells, stream));
    if (!omit_count_product) {
        CHECK_CUDA(cudaMallocAsync(&d_count, sizeof(float) * c_cells, stream));
    }
    CHECK_CUDA(cudaMemsetAsync(d_r_value, 0, sizeof(half) * r_cells, stream));
    CHECK_CUDA(cudaMemsetAsync(d_s_value, 0, sizeof(half) * s_cells, stream));
    if (!omit_count_product) {
        CHECK_CUDA(cudaMemsetAsync(d_r_count, 0, sizeof(half) * r_cells, stream));
        CHECK_CUDA(cudaMemsetAsync(d_s_count, 0, sizeof(half) * s_cells, stream));
    }
    if (mapped.nx > 0) {
        csr_to_half<<<mapped.nx, 256, 0, stream>>>(
            matrices.r.d_row_ptr, matrices.r.d_col_idx,
            matrices.r.d_value_sum, mapped.nx, mapped.ny, d_r_value);
        if (!omit_count_product) {
            csr_to_half<<<mapped.nx, 256, 0, stream>>>(
                matrices.r.d_row_ptr, matrices.r.d_col_idx,
                matrices.r.d_multiplicity, mapped.nx, mapped.ny, d_r_count);
        }
    }
    if (mapped.ny > 0) {
        csr_to_half<<<mapped.ny, 256, 0, stream>>>(
            matrices.s.d_row_ptr, matrices.s.d_col_idx,
            matrices.s.d_value_sum, mapped.ny, mapped.nz, d_s_value);
        if (!omit_count_product) {
            csr_to_half<<<mapped.ny, 256, 0, stream>>>(
                matrices.s.d_row_ptr, matrices.s.d_col_idx,
                matrices.s.d_multiplicity, mapped.ny, mapped.nz, d_s_count);
        }
    }
    CHECK_CUDA(cudaGetLastError());
    output.representation_ms = representation_timer.stop();
    Timer numerator_timer(stream);
    run_hgemm(handle, d_r_value, d_s_value, d_numerator, mapped.nx, mapped.ny, mapped.nz);
    output.numerator_mm_ms = numerator_timer.stop();
    if (!omit_count_product) {
        Timer count_timer(stream);
        run_hgemm(handle, d_r_count, d_s_count, d_count, mapped.nx, mapped.ny, mapped.nz);
        output.count_mm_ms = count_timer.stop();
    }
    output.positive_sum_count_product_skipped = omit_count_product;

    Timer allocation_timer(stream);
    output.output_capacity = c_cells;
    if (c_cells > 0) {
        CHECK_CUDA(cudaMallocAsync(&output.d_output, sizeof(PairXZFloatAggregate) * c_cells, stream));
    }
    unsigned long long* d_output_count = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_output_count, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMemsetAsync(d_output_count, 0, sizeof(unsigned long long), stream));
    output.output_allocation_ms = allocation_timer.stop();
    Timer materialization_timer(stream);
    const int grid = static_cast<int>(std::min<std::size_t>((c_cells + 255) / 256, 65535));
    if (grid > 0) {
        materialize_dense<<<grid, 256, 0, stream>>>(
            d_numerator, d_count, c_cells, mapped.nz,
            mapped.d_id2v_x, mapped.d_id2v_z,
            exclude_equal_pairs, omit_count_product,
            output.d_output, d_output_count);
        CHECK_CUDA(cudaGetLastError());
    }
    output.materialization_ms = materialization_timer.stop();
    unsigned long long h_output_count = 0;
    CHECK_CUDA(cudaMemcpyAsync(
        &h_output_count, d_output_count, sizeof(h_output_count),
        cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    output.output_count = static_cast<std::size_t>(h_output_count);
    output.numeric_exact = conservative_hgemm_exact(matrices, mapped.ny);
    CHECK_CUDA(cudaFreeAsync(d_output_count, stream));
    CHECK_CUDA(cudaFreeAsync(d_r_value, stream));
    CHECK_CUDA(cudaFreeAsync(d_s_value, stream));
    if (d_r_count != nullptr) CHECK_CUDA(cudaFreeAsync(d_r_count, stream));
    if (d_s_count != nullptr) CHECK_CUDA(cudaFreeAsync(d_s_count, stream));
    CHECK_CUDA(cudaFreeAsync(d_numerator, stream));
    if (d_count != nullptr) CHECK_CUDA(cudaFreeAsync(d_count, stream));
    matrices.free_async(stream);
    return output;
}

static inline long double pool_aware_available_bytes()
{
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    (void)total_bytes;
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    cudaMemPool_t pool = nullptr;
    CHECK_CUDA(cudaDeviceGetDefaultMemPool(&pool, device));
    std::uint64_t reserved = 0;
    std::uint64_t used = 0;
    CHECK_CUDA(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
    CHECK_CUDA(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
    const std::uint64_t reusable = reserved > used ? reserved - used : 0ull;
    return static_cast<long double>(free_bytes) + reusable;
}

static inline bool dense_fits_memory(const HashMappedValueInputs& mapped, bool omit_count_product)
{
    const long double r_cells = static_cast<long double>(mapped.nx) * mapped.ny;
    const long double s_cells = static_cast<long double>(mapped.ny) * mapped.nz;
    const long double c_cells = static_cast<long double>(mapped.nx) * mapped.nz;
    const long double input_matrix_copies = omit_count_product ? 1.0L : 2.0L;
    const long double product_matrix_copies = omit_count_product ? 1.0L : 2.0L;
    const long double bytes =
        input_matrix_copies * sizeof(half) * (r_cells + s_cells) +
        product_matrix_copies * sizeof(float) * c_cells +
        sizeof(PairXZFloatAggregate) * c_cells +
        4.0L * sizeof(float) *
            static_cast<long double>(mapped.mapped_r + mapped.semijoined_s) +
        sizeof(int) *
            static_cast<long double>(mapped.nx + mapped.ny + 2);
    return bytes <= pool_aware_available_bytes() * 0.95L;
}

static inline RunResult run(
    const HashMappedValueInputs& mapped,
    bool exclude_equal_pairs,
    bool sum_product_strictly_positive,
    int density_threshold,
    cublasHandle_t cublas_handle,
    cudaStream_t stream)
{
    if (mapped.nx <= 0 || mapped.ny <= 0 || mapped.nz <= 0 || mapped.mapped_r == 0 || mapped.semijoined_s == 0) {
        return RunResult{};
    }
    const bool prefer_dense = mapped.ny <= density_threshold;
    const bool omit_count_product = sum_product_strictly_positive;
    if (prefer_dense) {
        if (!dense_fits_memory(mapped, omit_count_product)) {
            throw std::runtime_error(
                "TCUDB dense path: estimated allocation exceeds the pool-aware 95% GPU memory budget");
        }
        return run_dense(mapped, exclude_equal_pairs, omit_count_product, cublas_handle, stream);
    }
    return run_sparse(mapped, exclude_equal_pairs, omit_count_product, stream);
}

}  // namespace baselines::tcudb::value
