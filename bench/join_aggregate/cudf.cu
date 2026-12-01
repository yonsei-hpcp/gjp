#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/join.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/span.hpp>

#include <bench/common/driver.hpp>
#include <gjp/common/cuda_utils.cuh>

#include <bench/data/join_aggregate_datasets.hpp>

namespace bench::join_aggregate {

struct DeviceInputs {
    int* d_rx = nullptr;
    int* d_ry = nullptr;
    int* d_sy = nullptr;
    int* d_sz = nullptr;
    std::int32_t* d_r_value = nullptr;
    std::int32_t* d_s_value = nullptr;
    std::size_t r_count = 0;
    std::size_t s_count = 0;

    void free()
    {
        if (d_rx != nullptr) CHECK_CUDA(cudaFree(d_rx));
        if (d_ry != nullptr) CHECK_CUDA(cudaFree(d_ry));
        if (d_sy != nullptr) CHECK_CUDA(cudaFree(d_sy));
        if (d_sz != nullptr) CHECK_CUDA(cudaFree(d_sz));
        if (d_r_value != nullptr) CHECK_CUDA(cudaFree(d_r_value));
        if (d_s_value != nullptr) CHECK_CUDA(cudaFree(d_s_value));
        d_rx = d_ry = d_sy = d_sz = nullptr;
        d_r_value = d_s_value = nullptr;
    }
};

struct Metrics {
    double join_ms = 0.0;
    double gather_ms = 0.0;
    double groupby_ms = 0.0;
    double filter_ms = 0.0;
    double scalar_d2h_excluded_ms = 0.0;
    double end_to_end_ms = 0.0;
    std::uint64_t out_j = 0;
    std::size_t output_count = 0;
    unsigned long long checksum = 0;
    unsigned long long group_count_sum = 0;
    std::int64_t aggregate_numerator_sum = 0;
};

static cudf::size_type to_cudf_size(std::size_t size, const std::string& relation_name)
{
    if (size > static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max())) {
        throw std::overflow_error("Relation '" + relation_name + "' exceeds cudf::size_type");
    }
    return static_cast<cudf::size_type>(size);
}

static cudf::column_view make_int_column_view(const int* data, cudf::size_type size)
{
    return cudf::column_view(
        cudf::data_type{cudf::type_to_id<int>()},
        size,
        data,
        nullptr,
        0);
}

static DeviceInputs make_device_inputs(const bench::data::join_aggregate::Dataset& dataset)
{
    DeviceInputs input;
    input.r_count = dataset.r_xy.size();
    input.s_count = dataset.s_yz.size();

    std::vector<int> rx(input.r_count);
    std::vector<int> ry(input.r_count);
    std::vector<int> sy(input.s_count);
    std::vector<int> sz(input.s_count);
    for (std::size_t i = 0; i < input.r_count; ++i) {
        rx[i] = dataset.r_xy[i].first;
        ry[i] = dataset.r_xy[i].second;
    }
    for (std::size_t i = 0; i < input.s_count; ++i) {
        sy[i] = dataset.s_yz[i].first;
        sz[i] = dataset.s_yz[i].second;
    }

    if (input.r_count > 0) {
        CHECK_CUDA(cudaMalloc(&input.d_rx, sizeof(int) * input.r_count));
        CHECK_CUDA(cudaMalloc(&input.d_ry, sizeof(int) * input.r_count));
        CHECK_CUDA(cudaMemcpy(input.d_rx, rx.data(), sizeof(int) * input.r_count, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(input.d_ry, ry.data(), sizeof(int) * input.r_count, cudaMemcpyHostToDevice));
    }
    if (input.s_count > 0) {
        CHECK_CUDA(cudaMalloc(&input.d_sy, sizeof(int) * input.s_count));
        CHECK_CUDA(cudaMalloc(&input.d_sz, sizeof(int) * input.s_count));
        CHECK_CUDA(cudaMemcpy(input.d_sy, sy.data(), sizeof(int) * input.s_count, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(input.d_sz, sz.data(), sizeof(int) * input.s_count, cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaMalloc(&input.d_r_value, sizeof(std::int32_t) * input.r_count));
    CHECK_CUDA(cudaMalloc(&input.d_s_value, sizeof(std::int32_t) * input.s_count));
    CHECK_CUDA(cudaMemcpy(
        input.d_r_value, dataset.r_value.data(),
        sizeof(std::int32_t) * input.r_count, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(
        input.d_s_value, dataset.s_value.data(),
        sizeof(std::int32_t) * input.s_count, cudaMemcpyHostToDevice));
    return input;
}

__device__ __forceinline__ unsigned long long checksum_mix(std::uint64_t key, std::uint64_t count)
{
    std::uint64_t value = key + 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    value ^= value >> 31;
    value ^= count * 0xd6e8feb86659fd93ull;
    return value;
}

__global__ void checksum_and_sum_value_kernel(
    const int* __restrict__ x, const int* __restrict__ z,
    const std::int64_t* __restrict__ numerators, const cudf::size_type* __restrict__ counts,
    std::size_t row_count,
    unsigned long long* checksum, unsigned long long* numerator_sum, unsigned long long* count_sum)
{
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_checksum = 0;
    unsigned long long local_numerator = 0;
    unsigned long long local_count = 0;
    while (index < row_count) {
        const std::uint64_t key =
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(x[index]))
             << 32) |
            static_cast<std::uint32_t>(z[index]);
        const std::uint64_t numerator = static_cast<std::uint64_t>(numerators[index]);
        const std::uint64_t count = static_cast<std::uint64_t>(counts[index]);
        local_checksum += checksum_mix(key, numerator);
        local_numerator += numerator;
        local_count += count;
        index += stride;
    }
    if (local_checksum != 0ull) atomicAdd(checksum, local_checksum);
    if (local_numerator != 0ull) atomicAdd(numerator_sum, local_numerator);
    if (local_count != 0ull) atomicAdd(count_sum, local_count);
}

static void compute_validation_values(const cudf::table& output, Metrics& metrics)
{
    if (output.num_columns() != 4) {
        throw std::runtime_error("cuDF join-aggregate output has an unexpected schema");
    }
    metrics.output_count = static_cast<std::size_t>(output.num_rows());
    if (metrics.output_count == 0) return;

    const cudf::table_view view = output.view();
    if (view.column(2).type().id() != cudf::type_id::INT64 || view.column(3).type().id() != cudf::type_id::INT32) {
        throw std::runtime_error("cuDF value aggregate output types mismatch");
    }

    unsigned long long* d_checksum = nullptr;
    unsigned long long* d_sum = nullptr;
    unsigned long long* d_numerator_sum = nullptr;
    gjp::HostTimer validation_timer;
    validation_timer.start();
    CHECK_CUDA(cudaMalloc(&d_checksum, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMalloc(&d_sum, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMalloc(&d_numerator_sum, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_checksum, 0, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_sum, 0, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_numerator_sum, 0, sizeof(unsigned long long)));

    const int grid = static_cast<int>(std::min<std::size_t>((metrics.output_count + 255) / 256, 65535));
    checksum_and_sum_value_kernel<<<grid, 256>>>(
        view.column(0).data<int>(), view.column(1).data<int>(),
        view.column(2).data<std::int64_t>(), view.column(3).data<cudf::size_type>(),
        metrics.output_count,
        d_checksum, d_numerator_sum, d_sum);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(&metrics.checksum, d_checksum, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&metrics.group_count_sum, d_sum, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    unsigned long long numerator_sum = 0;
    CHECK_CUDA(cudaMemcpy(&numerator_sum, d_numerator_sum, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    metrics.aggregate_numerator_sum = static_cast<std::int64_t>(numerator_sum);
    metrics.scalar_d2h_excluded_ms = validation_timer.ms_elapsed();
    CHECK_CUDA(cudaFree(d_checksum));
    CHECK_CUDA(cudaFree(d_sum));
    CHECK_CUDA(cudaFree(d_numerator_sum));
}

static Metrics run_once(const DeviceInputs& input, const bench::data::join_aggregate::Dataset& dataset)
{
    Metrics metrics;
    const cudf::size_type r_rows = to_cudf_size(input.r_count, "R(x,y)");
    const cudf::size_type s_rows = to_cudf_size(input.s_count, "S(y,z)");

    const cudf::column_view r_x = make_int_column_view(input.d_rx, r_rows);
    const cudf::column_view r_y = make_int_column_view(input.d_ry, r_rows);
    const cudf::column_view s_y = make_int_column_view(input.d_sy, s_rows);
    const cudf::column_view s_z = make_int_column_view(input.d_sz, s_rows);
    const cudf::table_view r_keys{{r_y}};
    const cudf::table_view s_keys{{s_y}};
    const cudf::column_view r_value = make_int_column_view(input.d_r_value, r_rows);
    const cudf::column_view s_value = make_int_column_view(input.d_s_value, s_rows);
    const cudf::table_view r_payload{{r_x, r_value}};
    const cudf::table_view s_payload{{s_z, s_value}};

    gjp::HostTimer join_timer;
    join_timer.start();
    auto [r_indices, s_indices] = cudf::inner_join(r_keys, s_keys, cudf::null_equality::EQUAL);
    CHECK_CUDA(cudaDeviceSynchronize());
    metrics.join_ms = join_timer.ms_elapsed();
    metrics.out_j = static_cast<std::uint64_t>(r_indices->size());

    gjp::HostTimer gather_timer;
    gather_timer.start();
    auto gathered_r = cudf::gather(
        r_payload, cudf::device_span<cudf::size_type const>{*r_indices});
    auto gathered_s = cudf::gather(
        s_payload, cudf::device_span<cudf::size_type const>{*s_indices});
    auto r_columns = gathered_r->release();
    auto s_columns = gathered_s->release();
    std::vector<std::unique_ptr<cudf::column>> endpoint_columns;
    endpoint_columns.push_back(std::move(r_columns.at(0)));
    endpoint_columns.push_back(std::move(s_columns.at(0)));
    std::unique_ptr<cudf::column> contributions = cudf::binary_operation(
        r_columns.at(1)->view(), s_columns.at(1)->view(),
        cudf::binary_operator::MUL,
        cudf::data_type{cudf::type_id::INT64});
    auto joined_endpoints = std::make_unique<cudf::table>(std::move(endpoint_columns));
    CHECK_CUDA(cudaDeviceSynchronize());
    metrics.gather_ms = gather_timer.ms_elapsed();
    r_indices.reset();
    s_indices.reset();
    gathered_r.reset();
    gathered_s.reset();

    gjp::HostTimer groupby_timer;
    groupby_timer.start();
    cudf::groupby::groupby groupby(joined_endpoints->view());
    cudf::groupby::aggregation_request request;
    request.values = contributions->view();
    request.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    request.aggregations.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
    std::vector<cudf::groupby::aggregation_request> requests;
    requests.push_back(std::move(request));
    auto [group_keys, aggregation_results] = groupby.aggregate(requests);
    auto grouped_columns = group_keys->release();
    grouped_columns.push_back(std::move(aggregation_results.at(0).results.at(0)));
    grouped_columns.push_back(std::move(aggregation_results.at(0).results.at(1)));
    auto grouped_output = std::make_unique<cudf::table>(std::move(grouped_columns));
    CHECK_CUDA(cudaDeviceSynchronize());
    metrics.groupby_ms = groupby_timer.ms_elapsed();
    joined_endpoints.reset();
    contributions.reset();

    std::unique_ptr<cudf::table> final_output;
    if (dataset.exclude_equal_pairs) {
        gjp::HostTimer filter_timer;
        filter_timer.start();
        const cudf::table_view grouped_view = grouped_output->view();
        auto unequal_mask = cudf::binary_operation(
            grouped_view.column(0), grouped_view.column(1),
            cudf::binary_operator::NOT_EQUAL,
            cudf::data_type{cudf::type_id::BOOL8});
        final_output = cudf::apply_boolean_mask(grouped_view, unequal_mask->view());
        CHECK_CUDA(cudaDeviceSynchronize());
        metrics.filter_ms = filter_timer.ms_elapsed();
    } else {
        final_output = std::move(grouped_output);
    }

    metrics.end_to_end_ms = metrics.join_ms + metrics.gather_ms + metrics.groupby_ms + metrics.filter_ms;
    compute_validation_values(*final_output, metrics);
    return metrics;
}

static void print_result(const bench::data::join_aggregate::Dataset& dataset, int iteration, const Metrics& metrics)
{
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "================================\n";
    std::cout << "[OtherOperator Summary]\n";
    std::cout << "================================\n";
    std::cout << "operator                    = join_aggregate\n";
    std::cout << "benchmark                   = " << dataset.benchmark << '\n';
    std::cout << "algorithm                   = cuDF\n";
    std::cout << "repeat                      = " << iteration << '\n';
    std::cout << "selected_path               = cuDF-inner_join+gather+groupby-sum-count\n";
    std::cout << "aggregate_function          = sum_product\n";
    std::cout << "aggregate_value_scale       = "
              << dataset.aggregate_value_scale << '\n';
    std::cout << "mapping_swapped             = 0\n";
    std::cout << "logical_nx                  = "
              << dataset.logical_x_domain_count << '\n';
    std::cout << "logical_nz                  = "
              << dataset.logical_z_domain_count << '\n';
    std::cout << "physical_nx                 = 0\n";
    std::cout << "physical_ny                 = 0\n";
    std::cout << "physical_nz                 = 0\n";
    std::cout << "bag_rowstats_block_parallel = 0\n";
    std::cout << "exclude_equal_pairs         = "
              << (dataset.exclude_equal_pairs ? 1 : 0) << '\n';
    std::cout << "input_r_count               = " << dataset.r_xy.size() << '\n';
    std::cout << "input_s_count               = " << dataset.s_yz.size() << '\n';
    std::cout << "input_r_raw_count           = " << dataset.r_xy.size() << '\n';
    std::cout << "input_s_raw_count           = " << dataset.s_yz.size() << '\n';
    std::cout << "r_unique_nnz                = 0\n";
    std::cout << "s_unique_nnz                = 0\n";
    std::cout << "max_mult_r                  = 0\n";
    std::cout << "max_mult_s                  = 0\n";
    std::cout << "all_multiplicities_one      = 0\n";
    std::cout << "outJ                        = " << metrics.out_j << '\n';
    std::cout << "support_outJ                = 0\n";
    std::cout << "bag_outJ                    = " << metrics.out_j << '\n';
    std::cout << "outP_est                    = " << metrics.output_count << '\n';
    std::cout << "sparse_work_estimate        = 0\n";
    std::cout << "dense_work_estimate         = 0\n";
    std::cout << "mapping_ms                  = 0\n";
    std::cout << "representation_ms           = " << metrics.gather_ms << '\n';
    std::cout << "output_allocation_ms        = 0\n";
    std::cout << "operator_execution_ms       = " << metrics.join_ms << '\n';
    std::cout << "join_size_estimation_ms     = 0\n";
    std::cout << "phj_ms                      = 0\n";
    std::cout << "hgb_setup_ms                = 0\n";
    std::cout << "hgb_group_id_ms             = 0\n";
    std::cout << "hgb_aggregation_ms          = " << metrics.groupby_ms << '\n';
    std::cout << "threshold_filter_ms         = " << metrics.filter_ms << '\n';
    std::cout << "cudf_join_ms                = " << metrics.join_ms << '\n';
    std::cout << "cudf_gather_ms              = " << metrics.gather_ms << '\n';
    std::cout << "cudf_groupby_ms             = " << metrics.groupby_ms << '\n';
    std::cout << "cudf_filter_ms              = " << metrics.filter_ms << '\n';
    std::cout << "scalar_d2h_excluded_ms      = "
              << metrics.scalar_d2h_excluded_ms << '\n';
    std::cout << "allocation_retry            = 0\n";
    std::cout << "phj_retry                   = 0\n";
    std::cout << "hgb_shared_aggregation      = 0\n";
    std::cout << "end_to_end_ms               = " << metrics.end_to_end_ms << '\n';
    std::cout << "final_output_count          = " << metrics.output_count << '\n';
    std::cout << "sum_group_counts            = "
              << metrics.group_count_sum << '\n';
    std::cout << "sum_group_counts_available  = 1\n";
    std::cout << "sum_aggregate_numerators    = "
              << metrics.aggregate_numerator_sum << '\n';
    std::cout << "final_output_checksum       = " << metrics.checksum << '\n';
    std::cout << std::defaultfloat;
}

static int run(int argc, char** argv)
{
    DeviceInputs input;
    try {
        std::string benchmark;
        std::string dataset_path;
        int repeat = 1;
        bench::get_arg(argc, argv, "dataset", benchmark);
        bench::get_arg(argc, argv, "path", dataset_path);
        bench::get_arg(argc, argv, "t", repeat);
        if (benchmark.empty() || dataset_path.empty()) {
            throw std::invalid_argument("Both --dataset and --path are required");
        }
        if (repeat <= 0) {
            throw std::invalid_argument("--t must be positive");
        }

        bench::data::join_aggregate::Dataset dataset = bench::data::join_aggregate::load(benchmark, dataset_path);

        std::cout << "Other-operator benchmark: " << dataset.benchmark << '\n';
        std::cout << "Description: " << dataset.description << '\n';
        std::cout << "Input contract: "
                  << "fixed-point payload tuples preserved for SUM" << '\n';

        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaFree(0));
        input = make_device_inputs(dataset);
        for (int iteration = 0; iteration < repeat; ++iteration) {
            const Metrics metrics = run_once(input, dataset);
            print_result(dataset, iteration, metrics);
        }
        input.free();
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "cuDF join-aggregate benchmark failed: "
                  << error.what() << '\n';
        input.free();
        return EXIT_FAILURE;
    }
}

}  // namespace bench::join_aggregate

int main(int argc, char** argv)
{
    return bench::join_aggregate::run(argc, argv);
}
