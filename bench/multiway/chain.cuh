#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cub/cub.cuh>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sort.h>
#include <thrust/tuple.h>
#include <thrust/unique.h>

#include <gjp/common/types.hpp>
#include <bench/common/driver.hpp>
#include <gjp/common/cuda_utils.cuh>

#include <bench/data/multiway_datasets.hpp>

namespace bench::multiway {

struct DeviceRelation {
    int* d_left = nullptr;
    int* d_right = nullptr;
    std::size_t size = 0;
    std::size_t left_domain = 0;
    std::size_t right_domain = 0;
    std::string name;

    void free_async(cudaStream_t stream)
    {
        if (d_left != nullptr) CHECK_CUDA(cudaFreeAsync(d_left, stream));
        if (d_right != nullptr) CHECK_CUDA(cudaFreeAsync(d_right, stream));
        d_left = nullptr;
        d_right = nullptr;
        size = 0;
    }
};

struct StageMetrics {
    std::string stage_label;
    std::string operation;
    std::string selected_strategy;
    bool is_final = false;

    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t nz = 0;
    std::size_t nnz_left = 0;
    std::size_t nnz_right = 0;
    std::uint64_t outJ_exact = 0;
    bool has_outJ_exact = false;
    double outP_est = -1.0;
    std::size_t outP_actual = 0;
    double output_density = 0.0;
    double collapse_ratio = 0.0;

    double est_classical_ms = -1.0;
    double est_dt_sparsebmm_ms = -1.0;
    double est_densewit_ms = -1.0;
    double est_hgemm_ms = -1.0;

    double mapping_ms = 0.0;
    double mapping_dictionary_ms = 0.0;
    double csr_build_ms = 0.0;
    double cost_model_ms = 0.0;
    double csr_expansion_ms = 0.0;
    double execution_ms = 0.0;
    double materialization_ms = 0.0;
    double next_stage_conversion_ms = 0.0;
    double output_count_d2h_ms = 0.0;
    double excluded_wall_ms = 0.0;
    double stage_total_ms = 0.0;

    bool phj_retry_occurred = false;
    std::size_t phj_initial_capacity = 0;
    std::size_t phj_retry_capacity = 0;
    double phj_discarded_first_attempt_ms = 0.0;
    double phj_discarded_first_execution_ms = 0.0;
    double phj_discarded_first_count_d2h_ms = 0.0;
    double phj_retry_execution_ms = 0.0;
};

class SyncTimer {
public:
    explicit SyncTimer(cudaStream_t stream) : stream_(stream)
    {
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        start_ = std::chrono::high_resolution_clock::now();
    }

    double stop()
    {
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        const auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - start_).count();
    }

private:
    cudaStream_t stream_;
    std::chrono::high_resolution_clock::time_point start_;
};

static inline int checked_tuple_count(std::size_t count, const std::string& relation_name)
{
    if (count > static_cast<std::size_t>(INT_MAX)) {
        throw std::runtime_error("Relation '" + relation_name + "' exceeds the int32 tuple-count limit");
    }
    return static_cast<int>(count);
}

static inline DeviceRelation make_device_relation(const HostRelation& input, cudaStream_t stream)
{
    DeviceRelation out;
    out.size = input.tuples.size();
    out.left_domain = input.left_domain;
    out.right_domain = input.right_domain;
    out.name = input.name;

    checked_tuple_count(out.size, input.name);
    if (out.size == 0) return out;

    std::vector<int> left(out.size);
    std::vector<int> right(out.size);
    for (std::size_t i = 0; i < out.size; ++i) {
        left[i] = input.tuples[i].first;
        right[i] = input.tuples[i].second;
    }

    CHECK_CUDA(cudaMallocAsync(&out.d_left, sizeof(int) * out.size, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_right, sizeof(int) * out.size, stream));
    CHECK_CUDA(cudaMemcpyAsync(out.d_left, left.data(), sizeof(int) * out.size, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(out.d_right, right.data(), sizeof(int) * out.size, cudaMemcpyHostToDevice, stream));
    // The temporary pageable host columns must remain alive until both copies finish.
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return out;
}

__global__ void pairs_to_soa_kernel(
    const gjp::PairXZ* __restrict__ pairs, std::size_t count,
    int* __restrict__ left, int* __restrict__ right,
    bool swap_pair_columns)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    left[i] = swap_pair_columns ? pairs[i].z : pairs[i].x;
    right[i] = swap_pair_columns ? pairs[i].x : pairs[i].z;
}

static inline DeviceRelation pairs_to_relation(
    gjp::PairXZ* d_pairs, std::size_t count,
    std::size_t left_domain, std::size_t right_domain,
    const std::string& name,
    cudaStream_t stream,
    bool swap_pair_columns = false)
{
    DeviceRelation out;
    out.size = count;
    out.left_domain = left_domain;
    out.right_domain = right_domain;
    out.name = name;
    if (count == 0) return out;

    CHECK_CUDA(cudaMallocAsync(&out.d_left, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_right, sizeof(int) * count, stream));
    const int block = 256;
    const int grid = static_cast<int>((count + block - 1) / block);
    pairs_to_soa_kernel<<<grid, block, 0, stream>>>(d_pairs, count, out.d_left, out.d_right, swap_pair_columns);
    CHECK_CUDA(cudaGetLastError());
    return out;
}

static inline std::size_t deduplicate_relation_in_place(DeviceRelation& relation, cudaStream_t stream)
{
    if (relation.size == 0) return 0;
    thrust::device_ptr<int> left(relation.d_left);
    thrust::device_ptr<int> right(relation.d_right);
    auto begin = thrust::make_zip_iterator(thrust::make_tuple(left, right));
    auto end = begin + relation.size;
    auto policy = thrust::cuda::par.on(stream);
    thrust::sort(policy, begin, end);
    const auto unique_end = thrust::unique(policy, begin, end);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    relation.size = static_cast<std::size_t>(unique_end - begin);
    return relation.size;
}

__device__ __forceinline__ std::uint64_t splitmix64_device(std::uint64_t value)
{
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

__global__ void checksum_relation_kernel(
    const int* __restrict__ left, const int* __restrict__ right, std::size_t count,
    unsigned long long* checksum)
{
    std::uint64_t local = 0;
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < count; i += stride) {
        const std::uint64_t packed =
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left[i])) << 32) |
            static_cast<std::uint32_t>(right[i]);
        local += splitmix64_device(packed);
    }
    if (local != 0) atomicAdd(checksum, static_cast<unsigned long long>(local));
}

static inline std::uint64_t relation_checksum(const DeviceRelation& relation, cudaStream_t stream)
{
    if (relation.size == 0) return 0;
    unsigned long long* d_checksum = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_checksum, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMemsetAsync(d_checksum, 0, sizeof(unsigned long long), stream));
    const int block = 256;
    const int grid = std::min<int>(4096, static_cast<int>((relation.size + block - 1) / block));
    checksum_relation_kernel<<<grid, block, 0, stream>>>(relation.d_left, relation.d_right, relation.size, d_checksum);
    CHECK_CUDA(cudaGetLastError());
    unsigned long long checksum = 0;
    CHECK_CUDA(cudaMemcpyAsync(&checksum, d_checksum, sizeof(checksum), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFreeAsync(d_checksum, stream));
    return static_cast<std::uint64_t>(checksum);
}

static inline void finalize_stage_metrics(StageMetrics& metrics, const DeviceRelation& output)
{
    metrics.outP_actual = output.size;
    const double pair_space = static_cast<double>(metrics.nx) * static_cast<double>(metrics.nz);
    metrics.output_density = (pair_space > 0.0) ? static_cast<double>(output.size) / pair_space : 0.0;
    metrics.collapse_ratio =
        (output.size > 0 && metrics.has_outJ_exact)
            ? static_cast<double>(metrics.outJ_exact) / static_cast<double>(output.size)
            : 0.0;
}

static inline void print_stage_metrics(const MultiwayDataset& dataset, const StageMetrics& metrics)
{
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\n[MultiChain Stage]\n";
    std::cout << "query                  = " << dataset.query_label << '\n';
    std::cout << "order                  = " << dataset.order_label << '\n';
    std::cout << "stage                  = " << metrics.stage_label << '\n';
    std::cout << "operation              = " << metrics.operation << '\n';
    std::cout << "nx                     = " << metrics.nx << '\n';
    std::cout << "ny                     = " << metrics.ny << '\n';
    std::cout << "nz                     = " << metrics.nz << '\n';
    std::cout << "nnz_left               = " << metrics.nnz_left << '\n';
    std::cout << "nnz_right              = " << metrics.nnz_right << '\n';
    if (metrics.has_outJ_exact) {
        std::cout << "outJ_exact             = " << metrics.outJ_exact << '\n';
    } else {
        std::cout << "outJ_exact             = n/a\n";
    }
    if (metrics.outP_est >= 0.0) {
        std::cout << "outP_est               = " << metrics.outP_est << '\n';
    } else {
        std::cout << "outP_est               = n/a\n";
    }
    std::cout << "outP_actual            = " << metrics.outP_actual << '\n';
    std::cout << "output_density         = " << metrics.output_density << '\n';
    std::cout << "collapse_ratio         = " << metrics.collapse_ratio << '\n';
    std::cout << "est_classical_ms       = " << metrics.est_classical_ms << '\n';
    std::cout << "est_dt_sparsebmm_ms    = " << metrics.est_dt_sparsebmm_ms << '\n';
    std::cout << "est_densewit_ms        = " << metrics.est_densewit_ms << '\n';
    std::cout << "est_hgemm_ms           = " << metrics.est_hgemm_ms << '\n';
    std::cout << "selected_strategy      = " << metrics.selected_strategy << '\n';
    std::cout << "mapping_ms             = " << metrics.mapping_ms << '\n';
    std::cout << "mapping_dictionary_ms  = " << metrics.mapping_dictionary_ms << '\n';
    std::cout << "csr_build_ms           = " << metrics.csr_build_ms << '\n';
    std::cout << "cost_model_ms          = " << metrics.cost_model_ms << '\n';
    std::cout << "csr_expansion_ms       = " << metrics.csr_expansion_ms << '\n';
    std::cout << "execution_ms           = " << metrics.execution_ms << '\n';
    std::cout << "materialization_ms     = " << metrics.materialization_ms << '\n';
    std::cout << "next_stage_conversion_ms = " << metrics.next_stage_conversion_ms << '\n';
    std::cout << "output_count_d2h_excluded_ms = " << metrics.output_count_d2h_ms << '\n';
    std::cout << "stage_total_ms         = " << metrics.stage_total_ms << '\n';
    if (metrics.phj_retry_occurred) {
        std::cout << "[PHJ-TR Retry]\n";
        std::cout << "reason                 = output_capacity_overflow\n";
        std::cout << "initial_capacity       = " << metrics.phj_initial_capacity << '\n';
        std::cout << "retry_capacity         = " << metrics.phj_retry_capacity << '\n';
        std::cout << "discarded_first_attempt_ms = "
                  << metrics.phj_discarded_first_attempt_ms << '\n';
        std::cout << "discarded_first_execution_ms = "
                  << metrics.phj_discarded_first_execution_ms << '\n';
        std::cout << "discarded_first_output_count_d2h_ms = "
                  << metrics.phj_discarded_first_count_d2h_ms << '\n';
        std::cout << "retry_execution_ms     = "
                  << metrics.phj_retry_execution_ms << '\n';
    }
    std::cout << std::defaultfloat;
}

template <typename Executor>
struct EvaluationState {
    const MultiwayDataset& dataset;
    std::vector<DeviceRelation>& bases;
    Executor& executor;
    cudaStream_t stream;
    std::vector<StageMetrics> metrics;
};

struct EvaluationValue {
    DeviceRelation relation;
    bool owned = false;
};

template <typename Executor>
static EvaluationValue evaluate_plan_node(int node_index, EvaluationState<Executor>& state)
{
    const PlanNode& node = state.dataset.plan.at(node_index);
    if (node.is_leaf) {
        return EvaluationValue{state.bases.at(node.relation_index), false};
    }

    EvaluationValue left = evaluate_plan_node(node.left, state);
    EvaluationValue right = evaluate_plan_node(node.right, state);
    StageMetrics metrics;
    metrics.stage_label = node.stage_label;
    metrics.operation = node.operation;
    metrics.is_final = node_index == state.dataset.root;

    SyncTimer stage_timer(state.stream);
    DeviceRelation output = state.executor.execute(left.relation, right.relation, metrics, metrics.is_final);
    finalize_stage_metrics(metrics, output);

    if (left.owned) left.relation.free_async(state.stream);
    if (right.owned) right.relation.free_async(state.stream);
    const double raw_stage_total_ms = stage_timer.stop();
    metrics.stage_total_ms = std::max(0.0, raw_stage_total_ms - metrics.excluded_wall_ms);
    state.metrics.push_back(metrics);
    return EvaluationValue{output, true};
}

static inline std::string join_strings(const std::vector<std::string>& values, const std::string& separator)
{
    std::ostringstream out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out << separator;
        out << values[i];
    }
    return out.str();
}

template <typename T>
static inline std::string join_numbers(const std::vector<T>& values, const std::string& separator)
{
    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out << separator;
        out << values[i];
    }
    return out.str();
}

template <typename Executor>
static auto prepare_executor_for_chain(
    Executor& executor,
    const MultiwayDataset& dataset,
    int) -> decltype(executor.prepare(dataset), void())
{
    executor.prepare(dataset);
}

template <typename Executor>
static void prepare_executor_for_chain(Executor&, const MultiwayDataset&, long)
{
}

template <typename Executor>
static auto executor_dedup_planner_ms(const Executor& executor, int) -> decltype(executor.dedup_planner_ms())
{
    return executor.dedup_planner_ms();
}

template <typename Executor>
static double executor_dedup_planner_ms(const Executor&, long)
{
    return 0.0;
}

template <typename Executor>
static auto print_executor_planner_summary(
    const Executor& executor,
    const MultiwayDataset& dataset,
    int) -> decltype(executor.print_planner_summary(dataset), void())
{
    executor.print_planner_summary(dataset);
}

template <typename Executor>
static void print_executor_planner_summary(const Executor&, const MultiwayDataset&, long)
{
}

template <typename Executor>
int run_multiway_benchmark(int argc, char** argv)
{
    try {
        std::string dataset_name;
        std::string dataset_path;
        int repeat = 1;
        bench::get_arg(argc, argv, "path", dataset_path);
        bench::get_arg(argc, argv, "dataset", dataset_name);
        bench::get_arg(argc, argv, "t", repeat);
        if (dataset_name.empty() || dataset_path.empty()) {
            throw std::runtime_error("Both --dataset and --path are required");
        }
        if (repeat <= 0) throw std::runtime_error("--t must be positive");

        MultiwayDataset dataset = load_multiway_dataset(dataset_name, dataset_path);
        std::cout << "Multiway benchmark: " << dataset.benchmark_name << '\n';
        std::cout << "Query: " << dataset.query_label
                  << ", order: " << dataset.order_label << '\n';

        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaFree(0));
        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream));
        cudaMemPool_t pool = nullptr;
        CHECK_CUDA(cudaDeviceGetDefaultMemPool(&pool, 0));
        std::uint64_t release_threshold = UINT64_MAX;
        CHECK_CUDA(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &release_threshold));

        Executor executor(stream);

        for (int iteration = 0; iteration < repeat; ++iteration) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemPoolTrimTo(pool, 0));

            std::vector<DeviceRelation> bases;
            bases.reserve(dataset.relations.size());
            for (const HostRelation& relation : dataset.relations) {
                bases.push_back(make_device_relation(relation, stream));
            }

            EvaluationState<Executor> state{
                dataset, bases, executor, stream, {}};
            SyncTimer chain_timer(stream);
            prepare_executor_for_chain(executor, dataset, 0);
            EvaluationValue final_value = evaluate_plan_node(dataset.root, state);
            const double raw_chain_execution_ms = chain_timer.stop();
            const std::uint64_t checksum = relation_checksum(final_value.relation, stream);
            const double dedup_planner_ms = executor_dedup_planner_ms(executor, 0);

            print_executor_planner_summary(executor, dataset, 0);
            for (const StageMetrics& metrics : state.metrics) {
                print_stage_metrics(dataset, metrics);
            }

            std::vector<std::string> strategies;
            std::vector<std::size_t> intermediate_counts;
            std::vector<double> intermediate_densities;
            std::vector<double> stage_times;
            double execution_only_ms = 0.0;
            double excluded_wall_ms = 0.0;
            double output_count_d2h_ms = 0.0;
            double retry_discarded_ms = 0.0;
            for (const StageMetrics& metrics : state.metrics) {
                strategies.push_back(metrics.selected_strategy);
                stage_times.push_back(metrics.stage_total_ms);
                execution_only_ms += metrics.execution_ms;
                excluded_wall_ms += metrics.excluded_wall_ms;
                output_count_d2h_ms += metrics.output_count_d2h_ms;
                retry_discarded_ms += metrics.phj_discarded_first_attempt_ms;
                if (!metrics.is_final) {
                    intermediate_counts.push_back(metrics.outP_actual);
                    intermediate_densities.push_back(metrics.output_density);
                }
            }
            const double chain_execution_ms = std::max(0.0, raw_chain_execution_ms - excluded_wall_ms);

            std::cout << std::fixed << std::setprecision(6);
            std::cout << "================================\n";
            std::cout << "[MultiChain Summary]\n";
            std::cout << "================================\n";
            std::cout << "benchmark              = " << dataset.benchmark_name << '\n';
            std::cout << "query                  = " << dataset.query_label << '\n';
            std::cout << "order                  = " << dataset.order_label << '\n';
            std::cout << "repeat                 = " << iteration << '\n';
            std::cout << "strategy_sequence      = "
                      << join_strings(strategies, " | ") << '\n';
            std::cout << "intermediate_counts    = "
                      << join_numbers(intermediate_counts, " | ") << '\n';
            std::cout << "intermediate_densities = "
                      << join_numbers(intermediate_densities, " | ") << '\n';
            std::cout << "stage_times_ms         = "
                      << join_numbers(stage_times, " | ") << '\n';
            std::cout << "dedup_planner_ms       = " << dedup_planner_ms << '\n';
            std::cout << "chain_execution_only_ms = " << execution_only_ms << '\n';
            std::cout << "chain_execution_ms     = " << chain_execution_ms << '\n';
            std::cout << "output_count_d2h_excluded_ms = " << output_count_d2h_ms << '\n';
            std::cout << "retry_discarded_excluded_ms = " << retry_discarded_ms << '\n';
            std::cout << "end_to_end_ms          = " << chain_execution_ms << '\n';
            std::cout << "final_output_count     = " << final_value.relation.size << '\n';
            std::cout << "final_output_checksum  = " << checksum << '\n';
            std::cout << "================================================================\n\n";
            std::cout << std::defaultfloat;

            if (final_value.owned) final_value.relation.free_async(stream);
            for (DeviceRelation& base : bases) base.free_async(stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
        }

        executor.finish();
        CHECK_CUDA(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Multiway benchmark failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}

}  // namespace bench::multiway
