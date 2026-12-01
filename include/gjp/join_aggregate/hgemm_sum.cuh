#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include <cub/block/block_scan.cuh>

#include <gjp/join_aggregate/dt_sparsebmm_sum.cuh>
#include <gjp/common/cuda_utils.cuh>

// SUM Join-Aggregate dense path.
// The original Boolean selector's dense-family decision is implemented with numeric HGEMM because DenseWIT's bitmap popcount cannot carry arbitrary payload products.
namespace gjp::join_aggregate {

__global__ void value_csr_to_half_matrices(
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
    const std::int64_t* __restrict__ values, const std::uint32_t* __restrict__ multiplicities,
    int nrow, int ncol,
    half* __restrict__ value_matrix, half* __restrict__ count_matrix)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= nrow) return;
    for (int pos = row_ptr[row] + threadIdx.x;
         pos < row_ptr[row + 1];
         pos += blockDim.x) {
        const std::size_t cell = static_cast<std::size_t>(row) * ncol + col_idx[pos];
        value_matrix[cell] = __float2half_rn(static_cast<float>(values[pos]));
        if (count_matrix != nullptr) {
            count_matrix[cell] = __float2half_rn(static_cast<float>(multiplicities[pos]));
        }
    }
}

template <int BLOCK_THREADS = 256>
__global__ void hgemm_value_materialize_kernel(
    const float* __restrict__ numerator, const float* __restrict__ count,
    std::size_t matrix_cells, int nz,
    const int* __restrict__ id2v_x, const int* __restrict__ id2v_z,
    bool swap_output,
    bool exclude_equal_pairs,
    bool use_numerator_for_presence,
    PairXZValueSum* __restrict__ output, unsigned long long output_capacity,
    unsigned long long* __restrict__ output_count, unsigned int* __restrict__ overflow)
{
    using BlockScan = cub::BlockScan<int, BLOCK_THREADS>;
    __shared__ typename BlockScan::TempStorage scan_storage;
    __shared__ unsigned long long block_output_base;

    const std::size_t first = static_cast<std::size_t>(blockIdx.x) * BLOCK_THREADS;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * BLOCK_THREADS;
    for (std::size_t tile = first; tile < matrix_cells; tile += stride) {
        const std::size_t index = tile + threadIdx.x;
        float numeric_sum = 0.0f;
        float numeric_count = 0.0f;
        int logical_x = 0;
        int logical_z = 0;
        bool keep = false;
        if (index < matrix_cells) {
            numeric_sum = numerator[index];
            numeric_count = use_numerator_for_presence ? 0.0f : count[index];
            const bool present = use_numerator_for_presence
                ? numeric_sum > 0.5f
                : numeric_count > 0.5f;
            if (present) {
                const int x = static_cast<int>(index / static_cast<std::size_t>(nz));
                const int z = static_cast<int>(index % static_cast<std::size_t>(nz));
                const int original_x = id2v_x[x];
                const int original_z = id2v_z[z];
                logical_x = swap_output ? original_z : original_x;
                logical_z = swap_output ? original_x : original_z;
                keep = !exclude_equal_pairs || logical_x != logical_z;
            }
        }

        int local_offset = 0;
        int aggregate = 0;
        BlockScan(scan_storage).ExclusiveSum(keep ? 1 : 0, local_offset, aggregate);
        if (threadIdx.x == 0) {
            block_output_base = aggregate == 0
                ? 0ull
                : atomicAdd(
                      output_count,
                      static_cast<unsigned long long>(aggregate));
        }
        __syncthreads();

        if (keep) {
            const unsigned long long pos = block_output_base + static_cast<unsigned long long>(local_offset);
            if (pos < output_capacity) {
                const std::int64_t value = static_cast<std::int64_t>(llrintf(numeric_sum));
                output[pos] = PairXZValueSum{logical_x, logical_z, value};
            } else {
                atomicExch(overflow, 1u);
            }
        }
        __syncthreads();
    }
}

static inline std::size_t checked_hgemm_value_cells(int rows, int cols, const char* matrix_name)
{
    if (rows < 0 || cols < 0) {
        throw std::runtime_error(std::string("negative HGEMM-Value dimension for ") + matrix_name);
    }
    const std::size_t lhs = static_cast<std::size_t>(rows);
    const std::size_t rhs = static_cast<std::size_t>(cols);
    if (rhs != 0 && lhs > std::numeric_limits<std::size_t>::max() / rhs) {
        throw std::runtime_error(std::string("HGEMM-Value matrix size overflow for ") + matrix_name);
    }
    return lhs * rhs;
}

static inline long double value_pool_aware_available_bytes()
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

static inline bool hgemm_value_memory_feasible(
    const ValueCSRSelectResult& mapped,
    std::size_t output_capacity,
    bool omit_count_product)
{
    const auto& structure = mapped.structure;
    const long double r_cells = static_cast<long double>(structure.nx) * structure.ny;
    const long double s_cells = static_cast<long double>(structure.ny) * structure.nz;
    const long double c_cells = static_cast<long double>(structure.nx) * structure.nz;

    const long double input_matrix_copies = omit_count_product ? 1.0L : 2.0L;
    const long double product_matrix_copies = omit_count_product ? 1.0L : 2.0L;
    const long double execution_bytes =
        input_matrix_copies * sizeof(half) * (r_cells + s_cells) +
        product_matrix_copies * sizeof(float) * c_cells +
        sizeof(PairXZValueSum) *
            static_cast<long double>(output_capacity);
    return execution_bytes <= 0.95L * value_pool_aware_available_bytes();
}

class HGEMMValueWorkspace {
public:
    void prepare(
        const ValueCSRSelectResult& mapped,
        bool omit_count_product,
        cudaStream_t stream)
    {
        const auto& structure = mapped.structure;
        nx_ = structure.nx;
        ny_ = structure.ny;
        nz_ = structure.nz;
        r_cells_ = checked_hgemm_value_cells(nx_, ny_, "R");
        s_cells_ = checked_hgemm_value_cells(ny_, nz_, "S");
        c_cells_ = checked_hgemm_value_cells(nx_, nz_, "C");

        CHECK_CUDA(cudaMallocAsync(&d_r_value_, sizeof(half) * r_cells_, stream));
        CHECK_CUDA(cudaMallocAsync(&d_s_value_, sizeof(half) * s_cells_, stream));
        if (!omit_count_product) {
            CHECK_CUDA(cudaMallocAsync(&d_r_count_, sizeof(half) * r_cells_, stream));
            CHECK_CUDA(cudaMallocAsync(&d_s_count_, sizeof(half) * s_cells_, stream));
        }
        CHECK_CUDA(cudaMemsetAsync(d_r_value_, 0, sizeof(half) * r_cells_, stream));
        CHECK_CUDA(cudaMemsetAsync(d_s_value_, 0, sizeof(half) * s_cells_, stream));
        if (!omit_count_product) {
            CHECK_CUDA(cudaMemsetAsync(d_r_count_, 0, sizeof(half) * r_cells_, stream));
            CHECK_CUDA(cudaMemsetAsync(d_s_count_, 0, sizeof(half) * s_cells_, stream));
        }

        if (nx_ > 0) {
            value_csr_to_half_matrices<<<nx_, 256, 0, stream>>>(
                structure.R_full.d_row_ptr, structure.R_full.d_col_idx,
                mapped.d_r_value, structure.R_full.d_multiplicity,
                nx_, ny_, d_r_value_, d_r_count_);
        }
        if (ny_ > 0) {
            value_csr_to_half_matrices<<<ny_, 256, 0, stream>>>(
                structure.S_full.d_row_ptr, structure.S_full.d_col_idx,
                mapped.d_s_value, structure.S_full.d_multiplicity,
                ny_, nz_, d_s_value_, d_s_count_);
        }
        CHECK_CUDA(cudaGetLastError());
    }

    void allocate_products(bool omit_count_product, cudaStream_t stream)
    {
        CHECK_CUDA(cudaMallocAsync(&d_numerator_, sizeof(float) * c_cells_, stream));
        if (!omit_count_product) {
            CHECK_CUDA(cudaMallocAsync(&d_count_, sizeof(float) * c_cells_, stream));
        }
    }

    void multiply(cublasHandle_t handle, bool omit_count_product)
    {
        run_gemm(handle, d_r_value_, d_s_value_, d_numerator_);
        if (!omit_count_product) {
            run_gemm(handle, d_r_count_, d_s_count_, d_count_);
        }
    }

    void materialize(
        const ValueCSRSelectResult& mapped,
        bool swap_output,
        bool exclude_equal_pairs,
        bool use_numerator_for_presence,
        PairXZValueSum* output, unsigned long long output_capacity,
        unsigned long long* output_count, unsigned int* overflow,
        cudaStream_t stream) const
    {
        if (c_cells_ == 0) return;
        const int grid = static_cast<int>(std::min<std::size_t>((c_cells_ + 255) / 256, 65535));
        hgemm_value_materialize_kernel<><<<grid, 256, 0, stream>>>(
            d_numerator_, d_count_, c_cells_, nz_,
            mapped.structure.d_ID2V_x, mapped.structure.d_ID2V_z,
            swap_output,
            exclude_equal_pairs,
            use_numerator_for_presence,
            output, output_capacity, output_count, overflow);
        CHECK_CUDA(cudaGetLastError());
    }


    void free_async(cudaStream_t stream)
    {
        if (d_r_value_ != nullptr) CHECK_CUDA(cudaFreeAsync(d_r_value_, stream));
        if (d_s_value_ != nullptr) CHECK_CUDA(cudaFreeAsync(d_s_value_, stream));
        if (d_r_count_ != nullptr) CHECK_CUDA(cudaFreeAsync(d_r_count_, stream));
        if (d_s_count_ != nullptr) CHECK_CUDA(cudaFreeAsync(d_s_count_, stream));
        if (d_numerator_ != nullptr) {
            CHECK_CUDA(cudaFreeAsync(d_numerator_, stream));
        }
        if (d_count_ != nullptr) CHECK_CUDA(cudaFreeAsync(d_count_, stream));
        d_r_value_ = d_s_value_ = d_r_count_ = d_s_count_ = nullptr;
        d_numerator_ = d_count_ = nullptr;
        nx_ = ny_ = nz_ = 0;
        r_cells_ = s_cells_ = c_cells_ = 0;
    }

private:
    void run_gemm(cublasHandle_t handle, const half* r, const half* s, float* output)
    {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        CHECK_CUBLAS(cublasGemmEx(
            handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            nz_, nx_, ny_,
            &alpha,
            s, CUDA_R_16F, nz_,
            r, CUDA_R_16F, ny_,
            &beta,
            output, CUDA_R_32F, nz_,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    half* d_r_value_ = nullptr;
    half* d_s_value_ = nullptr;
    half* d_r_count_ = nullptr;
    half* d_s_count_ = nullptr;
    float* d_numerator_ = nullptr;
    float* d_count_ = nullptr;
    int nx_ = 0;
    int ny_ = 0;
    int nz_ = 0;
    std::size_t r_cells_ = 0;
    std::size_t s_cells_ = 0;
    std::size_t c_cells_ = 0;
};

}  // namespace gjp::join_aggregate
