#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <baselines/tcudb/value_aggregate.cuh>
#include <bench/common/driver.hpp>
#include <gjp/common/cuda_utils.cuh>

#include <bench/data/join_aggregate_datasets.hpp>

namespace bench::join_aggregate::tcudb_detail {

struct DeviceInputs {
    int* d_rx = nullptr;
    int* d_ry = nullptr;
    int* d_sy = nullptr;
    int* d_sz = nullptr;
    std::int32_t* d_r_value = nullptr;
    std::int32_t* d_s_value = nullptr;
    std::size_t r_count = 0;
    std::size_t s_count = 0;

    void free_async(cudaStream_t stream)
    {
        if (d_rx != nullptr) CHECK_CUDA(cudaFreeAsync(d_rx, stream));
        if (d_ry != nullptr) CHECK_CUDA(cudaFreeAsync(d_ry, stream));
        if (d_sy != nullptr) CHECK_CUDA(cudaFreeAsync(d_sy, stream));
        if (d_sz != nullptr) CHECK_CUDA(cudaFreeAsync(d_sz, stream));
        if (d_r_value != nullptr) CHECK_CUDA(cudaFreeAsync(d_r_value, stream));
        if (d_s_value != nullptr) CHECK_CUDA(cudaFreeAsync(d_s_value, stream));
        d_rx = d_ry = d_sy = d_sz = nullptr;
        d_r_value = d_s_value = nullptr;
    }
};

DeviceInputs make_device_inputs(const bench::data::join_aggregate::Dataset& dataset, cudaStream_t stream)
{
    DeviceInputs output;
    output.r_count = dataset.r_xy.size();
    output.s_count = dataset.s_yz.size();
    if (output.r_count > static_cast<std::size_t>(INT_MAX) || output.s_count > static_cast<std::size_t>(INT_MAX)) {
        throw std::runtime_error("TCUDB input tuple count exceeds int32");
    }
    std::vector<int> rx(output.r_count);
    std::vector<int> ry(output.r_count);
    std::vector<int> sy(output.s_count);
    std::vector<int> sz(output.s_count);
    for (std::size_t i = 0; i < output.r_count; ++i) {
        rx[i] = dataset.r_xy[i].first;
        ry[i] = dataset.r_xy[i].second;
    }
    for (std::size_t i = 0; i < output.s_count; ++i) {
        sy[i] = dataset.s_yz[i].first;
        sz[i] = dataset.s_yz[i].second;
    }
    if (output.r_count > 0) {
        CHECK_CUDA(cudaMallocAsync(&output.d_rx, sizeof(int) * output.r_count, stream));
        CHECK_CUDA(cudaMallocAsync(&output.d_ry, sizeof(int) * output.r_count, stream));
        CHECK_CUDA(cudaMallocAsync(&output.d_r_value, sizeof(std::int32_t) * output.r_count, stream));
        CHECK_CUDA(cudaMemcpyAsync(
            output.d_rx, rx.data(), sizeof(int) * output.r_count,
            cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(
            output.d_ry, ry.data(), sizeof(int) * output.r_count,
            cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(
            output.d_r_value, dataset.r_value.data(),
            sizeof(std::int32_t) * output.r_count,
            cudaMemcpyHostToDevice, stream));
    }
    if (output.s_count > 0) {
        CHECK_CUDA(cudaMallocAsync(&output.d_sy, sizeof(int) * output.s_count, stream));
        CHECK_CUDA(cudaMallocAsync(&output.d_sz, sizeof(int) * output.s_count, stream));
        CHECK_CUDA(cudaMallocAsync(&output.d_s_value, sizeof(std::int32_t) * output.s_count, stream));
        CHECK_CUDA(cudaMemcpyAsync(
            output.d_sy, sy.data(), sizeof(int) * output.s_count,
            cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(
            output.d_sz, sz.data(), sizeof(int) * output.s_count,
            cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(
            output.d_s_value, dataset.s_value.data(),
            sizeof(std::int32_t) * output.s_count,
            cudaMemcpyHostToDevice, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return output;
}

__device__ __forceinline__ std::uint64_t pack_pair(int x, int z)
{
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(x)) << 32) | static_cast<std::uint32_t>(z);
}

__device__ __forceinline__ unsigned long long checksum_mix(std::uint64_t key, std::uint64_t value)
{
    std::uint64_t mixed = key + 0x9e3779b97f4a7c15ull;
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ull;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebull;
    mixed ^= mixed >> 31;
    mixed ^= value * 0xd6e8feb86659fd93ull;
    return mixed;
}

__global__ void validate_output(
    const baselines::tcudb::value::PairXZFloatAggregate* __restrict__ output, std::size_t count,
    unsigned long long* __restrict__ checksum,
    unsigned long long* __restrict__ rounded_numerator_sum,
    unsigned long long* __restrict__ rounded_count_sum,
    double* __restrict__ raw_numerator_sum, double* __restrict__ raw_count_sum)
{
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_checksum = 0;
    unsigned long long local_numerator = 0;
    unsigned long long local_count = 0;
    double local_raw_numerator = 0.0;
    double local_raw_count = 0.0;
    while (i < count) {
        const auto value = output[i];
        const std::int64_t numerator = static_cast<std::int64_t>(llrintf(value.numerator));
        const std::uint64_t witness_count = value.count <= 0.0f
            ? 0ull
            : static_cast<std::uint64_t>(llrintf(value.count));
        const std::uint64_t key = pack_pair(value.x, value.z);
        local_checksum += checksum_mix(key, static_cast<std::uint64_t>(numerator));
        local_numerator += static_cast<unsigned long long>(numerator);
        local_count += witness_count;
        local_raw_numerator += static_cast<double>(value.numerator);
        local_raw_count += static_cast<double>(value.count);
        i += stride;
    }
    if (local_checksum != 0) atomicAdd(checksum, local_checksum);
    if (local_numerator != 0) {
        atomicAdd(rounded_numerator_sum, local_numerator);
    }
    if (local_count != 0) atomicAdd(rounded_count_sum, local_count);
    if (local_raw_numerator != 0.0) {
        atomicAdd(raw_numerator_sum, local_raw_numerator);
    }
    if (local_raw_count != 0.0) atomicAdd(raw_count_sum, local_raw_count);
}

struct Validation {
    unsigned long long checksum = 0;
    std::int64_t numerator_sum = 0;
    unsigned long long count_sum = 0;
    double raw_numerator_sum = 0.0;
    double raw_count_sum = 0.0;
};

Validation validate(const baselines::tcudb::value::RunResult& result, cudaStream_t stream)
{
    Validation output;
    if (result.output_count == 0) return output;
    unsigned long long* d_checksum = nullptr;
    unsigned long long* d_numerator = nullptr;
    unsigned long long* d_count = nullptr;
    double* d_raw_numerator = nullptr;
    double* d_raw_count = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_checksum, sizeof(*d_checksum), stream));
    CHECK_CUDA(cudaMallocAsync(&d_numerator, sizeof(*d_numerator), stream));
    CHECK_CUDA(cudaMallocAsync(&d_count, sizeof(*d_count), stream));
    CHECK_CUDA(cudaMallocAsync(&d_raw_numerator, sizeof(*d_raw_numerator), stream));
    CHECK_CUDA(cudaMallocAsync(&d_raw_count, sizeof(*d_raw_count), stream));
    CHECK_CUDA(cudaMemsetAsync(d_checksum, 0, sizeof(*d_checksum), stream));
    CHECK_CUDA(cudaMemsetAsync(d_numerator, 0, sizeof(*d_numerator), stream));
    CHECK_CUDA(cudaMemsetAsync(d_count, 0, sizeof(*d_count), stream));
    CHECK_CUDA(cudaMemsetAsync(d_raw_numerator, 0, sizeof(*d_raw_numerator), stream));
    CHECK_CUDA(cudaMemsetAsync(d_raw_count, 0, sizeof(*d_raw_count), stream));
    const int grid = static_cast<int>(std::min<std::size_t>((result.output_count + 255) / 256, 65535));
    validate_output<<<grid, 256, 0, stream>>>(
        result.d_output, result.output_count,
        d_checksum, d_numerator, d_count,
        d_raw_numerator, d_raw_count);
    CHECK_CUDA(cudaGetLastError());
    unsigned long long numerator_bits = 0;
    CHECK_CUDA(cudaMemcpyAsync(&output.checksum, d_checksum, sizeof(output.checksum), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&numerator_bits, d_numerator, sizeof(numerator_bits), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&output.count_sum, d_count, sizeof(output.count_sum), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(
        &output.raw_numerator_sum, d_raw_numerator,
        sizeof(output.raw_numerator_sum), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(
        &output.raw_count_sum, d_raw_count,
        sizeof(output.raw_count_sum), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    output.numerator_sum = static_cast<std::int64_t>(numerator_bits);
    CHECK_CUDA(cudaFreeAsync(d_checksum, stream));
    CHECK_CUDA(cudaFreeAsync(d_numerator, stream));
    CHECK_CUDA(cudaFreeAsync(d_count, stream));
    CHECK_CUDA(cudaFreeAsync(d_raw_numerator, stream));
    CHECK_CUDA(cudaFreeAsync(d_raw_count, stream));
    return output;
}

void print_summary(
    const bench::data::join_aggregate::Dataset& dataset,
    int iteration,
    int density_threshold,
    const baselines::tcudb::value::HashMappedValueInputs& mapped,
    const baselines::tcudb::value::RunResult& result,
    const Validation& validation)
{
    const double operator_ms =
        result.cusparse_setup_ms +
        result.numerator_mm_ms + result.count_mm_ms +
        result.materialization_ms;
    const double end_to_end = mapped.mapping_ms + result.representation_ms + result.output_allocation_ms + operator_ms;
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "================================\n";
    std::cout << "[OtherOperator Summary]\n";
    std::cout << "================================\n";
    std::cout << "operator                    = join_aggregate\n";
    std::cout << "benchmark                   = " << dataset.benchmark << '\n';
    std::cout << "algorithm                   = TCUDB\n";
    std::cout << "repeat                      = " << iteration << '\n';
    std::cout << "selected_path               = "
              << baselines::tcudb::value::path_name(result.path) << '\n';
    std::cout << "aggregate_function          = sum_product\n";
    std::cout << "aggregate_value_scale       = "
              << dataset.aggregate_value_scale << '\n';
    std::cout << "tcudb_density_threshold     = " << density_threshold << '\n';
    std::cout << "tcudb_precision_mode        = "
              << (result.path == baselines::tcudb::value::Path::HGEMM
                      ? "fp16_input_fp32_accumulate"
                      : "fp32_cusparse")
              << '\n';
    std::cout << "tcudb_numeric_exact         = "
              << (result.numeric_exact ? 1 : 0) << '\n';
    std::cout << "logical_nx                  = "
              << dataset.logical_x_domain_count << '\n';
    std::cout << "logical_nz                  = "
              << dataset.logical_z_domain_count << '\n';
    std::cout << "physical_nx                 = " << mapped.nx << '\n';
    std::cout << "physical_ny                 = " << mapped.ny << '\n';
    std::cout << "physical_nz                 = " << mapped.nz << '\n';
    std::cout << "exclude_equal_pairs         = "
              << (dataset.exclude_equal_pairs ? 1 : 0) << '\n';
    std::cout << "input_r_count               = " << dataset.r_xy.size() << '\n';
    std::cout << "input_s_count               = " << dataset.s_yz.size() << '\n';
    std::cout << "input_r_raw_count           = " << mapped.raw_r << '\n';
    std::cout << "input_s_raw_count           = " << mapped.raw_s << '\n';
    std::cout << "r_unique_nnz                = "
              << result.r_unique_nnz << '\n';
    std::cout << "s_unique_nnz                = "
              << result.s_unique_nnz << '\n';
    std::cout << "max_mult_r                  = "
              << result.max_mult_r << '\n';
    std::cout << "max_mult_s                  = "
              << result.max_mult_s << '\n';
    std::cout << "positive_sum_count_mm_skipped = "
              << (result.positive_sum_count_product_skipped ? 1 : 0) << '\n';
    std::cout << "outJ                        = " << validation.count_sum << '\n';
    std::cout << "bag_outJ                    = " << validation.count_sum << '\n';
    std::cout << "outP_est                    = " << result.output_count << '\n';
    std::cout << "mapping_ms                  = " << mapped.mapping_ms << '\n';
    std::cout << "representation_ms           = "
              << result.representation_ms << '\n';
    std::cout << "output_allocation_ms        = "
              << result.output_allocation_ms << '\n';
    std::cout << "operator_execution_ms       = " << operator_ms << '\n';
    std::cout << "tcudb_cusparse_setup_ms     = "
              << result.cusparse_setup_ms << '\n';
    std::cout << "tcudb_numerator_mm_ms       = "
              << result.numerator_mm_ms << '\n';
    std::cout << "tcudb_count_mm_ms           = "
              << result.count_mm_ms << '\n';
    std::cout << "tcudb_materialization_ms    = "
              << result.materialization_ms << '\n';
    std::cout << "end_to_end_ms               = " << end_to_end << '\n';
    std::cout << "final_output_count          = " << result.output_count << '\n';
    std::cout << "sum_group_counts            = " << validation.count_sum << '\n';
    std::cout << "sum_group_counts_available  = "
              << (result.positive_sum_count_product_skipped ? 0 : 1) << '\n';
    std::cout << "sum_aggregate_numerators    = "
              << validation.numerator_sum << '\n';
    std::cout << "tcudb_raw_group_count_sum   = "
              << validation.raw_count_sum << '\n';
    std::cout << "tcudb_raw_numerator_sum     = "
              << validation.raw_numerator_sum << '\n';
    std::cout << "final_output_checksum       = "
              << validation.checksum << '\n';
}

inline int run_tcudb(int argc, char** argv)
{
    try {
        std::string benchmark;
        std::string dataset_path;
        int repeat = 1;
        int density_threshold = 4096;
        bench::get_arg(argc, argv, "dataset", benchmark);
        bench::get_arg(argc, argv, "path", dataset_path);
        bench::get_arg(argc, argv, "t", repeat);
        bench::get_arg(argc, argv, "threshold", density_threshold);
        if (benchmark.empty() || dataset_path.empty()) {
            throw std::invalid_argument("--dataset and --path are required");
        }
        if (repeat <= 0 || density_threshold <= 0) {
            throw std::invalid_argument("--t and --threshold must be positive");
        }
        bench::data::join_aggregate::Dataset dataset = bench::data::join_aggregate::load(benchmark, dataset_path);

        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaFree(0));
        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream));
        cublasHandle_t cublas_handle = nullptr;
        CHECK_CUBLAS(cublasCreate(&cublas_handle));
        CHECK_CUBLAS(cublasSetStream(cublas_handle, stream));
        CHECK_CUBLAS(cublasSetMathMode(cublas_handle, CUBLAS_TENSOR_OP_MATH));
        cudaMemPool_t pool = nullptr;
        CHECK_CUDA(cudaDeviceGetDefaultMemPool(&pool, 0));
        std::uint64_t release_threshold = UINT64_MAX;
        CHECK_CUDA(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &release_threshold));

        DeviceInputs input = make_device_inputs(dataset, stream);
        for (int iteration = 0; iteration < repeat; ++iteration) {
            baselines::tcudb::value::HashMappedValueInputs mapped =
                baselines::tcudb::value::map_inputs_hash(
                    input.d_rx, input.d_ry, input.d_r_value,
                    static_cast<int>(input.r_count),
                    input.d_sy, input.d_sz, input.d_s_value,
                    static_cast<int>(input.s_count), stream);
            baselines::tcudb::value::RunResult result = baselines::tcudb::value::run(
                mapped, dataset.exclude_equal_pairs,
                dataset.sum_product_strictly_positive,
                density_threshold, cublas_handle, stream);
            Validation validation = validate(result, stream);
            print_summary(dataset, iteration, density_threshold, mapped, result, validation);
            result.free_async(stream);
            mapped.free_async(stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
        }

        input.free_async(stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUBLAS(cublasDestroy(cublas_handle));
        CHECK_CUDA(cudaStreamDestroy(stream));
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "TCUDB Join-Aggregate failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}

}  // namespace bench::join_aggregate::tcudb_detail

namespace bench::join_aggregate {
using tcudb_detail::run_tcudb;
}  // namespace bench::join_aggregate
