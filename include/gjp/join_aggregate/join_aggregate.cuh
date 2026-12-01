#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

#include <gjp/join_aggregate/hgemm_sum.cuh>
#include <gjp/join_aggregate/dt_sparsebmm_sum.cuh>
#include <gjp/join_aggregate/selector.cuh>
#include <gjp/cost_model/selector.cuh>
#include <gjp/common/cuda_utils.cuh>

namespace gjp::join_aggregate {

enum class AggregatePath {
    DTSparseValueSum,
    HGEMMValueSum,
};

struct RunOptions {
    bool swap_output = false;
    bool exclude_equal_pairs = false;
    bool sum_product_strictly_positive = false;
};

struct RunResult {
    PairXZValueSum* d_sum_output = nullptr;
    std::size_t output_count = 0;
    AggregatePath path = AggregatePath::DTSparseValueSum;
    double output_allocation_ms = 0.0;
    double representation_ms = 0.0;
    double execution_ms = 0.0;
    double output_count_d2h_ms = 0.0;
    bool allocation_retry = false;
    unsigned long long sparse_work_estimate = 0;
    unsigned long long dense_work_estimate = 0;
    DTSparseValueStats dt_sparse_value_stats;
    bool positive_sum_count_product_skipped = false;

    void free_async(cudaStream_t stream)
    {
        if (d_sum_output != nullptr) {
            CHECK_CUDA(cudaFreeAsync(d_sum_output, stream));
        }
        d_sum_output = nullptr;
        output_count = 0;
    }
};

class EventTimer {
public:
    explicit EventTimer(cudaStream_t stream) : stream_(stream)
    {
        CHECK_CUDA(cudaEventCreate(&start_));
        CHECK_CUDA(cudaEventCreate(&stop_));
        CHECK_CUDA(cudaEventRecord(start_, stream_));
    }

    float stop()
    {
        CHECK_CUDA(cudaEventRecord(stop_, stream_));
        CHECK_CUDA(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start_, stop_));
        CHECK_CUDA(cudaEventDestroy(start_));
        CHECK_CUDA(cudaEventDestroy(stop_));
        start_ = nullptr;
        stop_ = nullptr;
        return ms;
    }

    ~EventTimer()
    {
        if (start_ != nullptr) cudaEventDestroy(start_);
        if (stop_ != nullptr) cudaEventDestroy(stop_);
    }

private:
    cudaStream_t stream_;
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
};

static inline std::size_t checked_output_capacity(long double requested, std::size_t pair_space)
{
    const long double capped = std::min<long double>(
        static_cast<long double>(pair_space),
        std::max<long double>(requested, 1.0L));
    if (capped > static_cast<long double>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("GJP other-operator capacity exceeds size_t");
    }
    return static_cast<std::size_t>(std::ceil(capped));
}

static inline std::size_t checked_pair_space(int nx, int nz)
{
    const long double cells = static_cast<long double>(nx) * static_cast<long double>(nz);
    if (cells > static_cast<long double>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("GJP output pair space exceeds size_t");
    }
    return static_cast<std::size_t>(cells);
}

template <typename Output>
static inline void allocate_value_output(Output*& output, std::size_t capacity, cudaStream_t stream)
{
    const long double required = static_cast<long double>(capacity) * sizeof(Output);
    if (required > 0.95L * value_pool_aware_available_bytes()) {
        throw std::runtime_error("GJP value Join-Aggregate output exceeds the pool-aware 95% memory budget");
    }
    CHECK_CUDA(cudaMallocAsync(&output, sizeof(Output) * capacity, stream));
}

struct LaunchState {
    unsigned long long* d_count = nullptr;
    unsigned int* d_overflow = nullptr;

    void allocate(cudaStream_t stream)
    {
        CHECK_CUDA(cudaMallocAsync(&d_count, sizeof(unsigned long long), stream));
        CHECK_CUDA(cudaMallocAsync(&d_overflow, sizeof(unsigned int), stream));
    }

    void reset(cudaStream_t stream)
    {
        CHECK_CUDA(cudaMemsetAsync(d_count, 0, sizeof(unsigned long long), stream));
        CHECK_CUDA(cudaMemsetAsync(d_overflow, 0, sizeof(unsigned int), stream));
    }

    void free_async(cudaStream_t stream)
    {
        if (d_count != nullptr) CHECK_CUDA(cudaFreeAsync(d_count, stream));
        if (d_overflow != nullptr) CHECK_CUDA(cudaFreeAsync(d_overflow, stream));
        d_count = nullptr;
        d_overflow = nullptr;
    }
};

static inline void copy_launch_state(
    const LaunchState& state,
    unsigned long long& count, unsigned int& overflow,
    double& d2h_ms,
    cudaStream_t stream)
{
    EventTimer timer(stream);
    CHECK_CUDA(cudaMemcpyAsync(&count, state.d_count, sizeof(count), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&overflow, state.d_overflow, sizeof(overflow), cudaMemcpyDeviceToHost, stream));
    d2h_ms += timer.stop();
}

static inline RunResult run_join_aggregate_value_sparse(
    const ValueCSRSelectResult& mapped,
    const RunOptions& options,
    cudaStream_t stream)
{
    using Output = PairXZValueSum;
    RunResult result;
    result.path = AggregatePath::DTSparseValueSum;
    const auto& structure = mapped.structure;
    if (structure.nx <= 0 || structure.ny <= 0 || structure.nz <= 0 || structure.bag_outJ_exact == 0ull) {
        return result;
    }
    result.sparse_work_estimate = structure.bag_outJ_exact;
    result.dense_work_estimate = static_cast<unsigned long long>(structure.nx) * structure.nz
        * ((static_cast<unsigned long long>(structure.ny) + 31ull) / 32ull);

    const std::size_t pair_space = checked_pair_space(structure.nx, structure.nz);
    const long double estimate = std::max<long double>(structure.outP_est, 1.0L);
    std::size_t capacity = checked_output_capacity(estimate * 1.30L + 4096.0L, pair_space);
    Output* output = nullptr;
    EventTimer allocation_timer(stream);
    allocate_value_output(output, capacity, stream);
    result.output_allocation_ms += allocation_timer.stop();

    LaunchState state;
    EventTimer state_timer(stream);
    state.allocate(stream);
    result.output_allocation_ms += state_timer.stop();
    DTSparseValueExecutor executor;
    EventTimer prepare_timer(stream);
    executor.prepare(mapped, result.dt_sparse_value_stats, stream);
    result.execution_ms += prepare_timer.stop();
    executor.collect_prepare_stats(result.dt_sparse_value_stats);

    auto launch_once = [&](std::size_t current_capacity) {
        state.reset(stream);
        executor.launch(
            mapped,
            options.swap_output,
            options.exclude_equal_pairs,
            output, static_cast<unsigned long long>(current_capacity),
            state.d_count, state.d_overflow,
            result.dt_sparse_value_stats,
            stream);
        CHECK_CUDA(cudaGetLastError());
    };

    EventTimer execution_timer(stream);
    launch_once(capacity);
    result.execution_ms += execution_timer.stop();
    executor.collect_launch_stats(result.dt_sparse_value_stats);

    unsigned long long actual = 0;
    unsigned int overflow = 0;
    copy_launch_state(state, actual, overflow, result.output_count_d2h_ms, stream);
    if (overflow != 0u || actual > capacity) {
        result.allocation_retry = true;
        CHECK_CUDA(cudaFreeAsync(output, stream));
        output = nullptr;
        capacity = checked_output_capacity(static_cast<long double>(actual), pair_space);
        EventTimer retry_allocation_timer(stream);
        allocate_value_output(output, capacity, stream);
        result.output_allocation_ms += retry_allocation_timer.stop();
        EventTimer retry_timer(stream);
        launch_once(capacity);
        result.execution_ms += retry_timer.stop();
        executor.collect_launch_stats(result.dt_sparse_value_stats);
        actual = 0;
        overflow = 0;
        copy_launch_state(state, actual, overflow, result.output_count_d2h_ms, stream);
        if (overflow != 0u || actual > capacity) {
            throw std::runtime_error("value Join-Aggregate exact-size retry overflowed");
        }
    }
    result.output_count = static_cast<std::size_t>(actual);
    result.d_sum_output = output;
    executor.free_async(stream);
    state.free_async(stream);
    return result;
}

static inline std::size_t hgemm_value_output_capacity(const BagCSRSelectResult& structure)
{
    const std::size_t pair_space = checked_pair_space(structure.nx, structure.nz);
    const long double estimate = std::max<long double>(structure.outP_est, 1.0L);
    return checked_output_capacity(estimate * 1.30L + 4096.0L, pair_space);
}

// Run HGEMM-Value-SUM when the half-precision cells stay finite and the dense matrices fit in memory.
// Otherwise a dense-family choice runs the sparse engine.
static inline bool hgemm_value_runnable(const ValueCSRSelectResult& mapped, const RunOptions& options)
{
    const auto& structure = mapped.structure;
    const bool omit_count_product = options.sum_product_strictly_positive;
    constexpr long double HALF_MAX_FINITE = 65504.0L;
    const long double max_r_cell = static_cast<long double>(mapped.max_abs_r_input) * structure.max_mult_r;
    const long double max_s_cell = static_cast<long double>(mapped.max_abs_s_input) * structure.max_mult_s;
    const bool half_values_finite = max_r_cell <= HALF_MAX_FINITE && max_s_cell <= HALF_MAX_FINITE;
    const bool half_counts_finite = omit_count_product ||
        (structure.max_mult_r <= 65504u &&
         structure.max_mult_s <= 65504u);
    return half_values_finite && half_counts_finite &&
        hgemm_value_memory_feasible(mapped, hgemm_value_output_capacity(structure), omit_count_product);
}

static inline std::optional<RunResult> try_run_join_aggregate_value_hgemm(
    const ValueCSRSelectResult& mapped,
    const RunOptions& options,
    cublasHandle_t cublas_handle,
    cudaStream_t stream)
{
    using Output = PairXZValueSum;
    RunResult result;
    result.path = AggregatePath::HGEMMValueSum;
    const auto& structure = mapped.structure;
    if (structure.nx <= 0 || structure.ny <= 0 || structure.nz <= 0 || structure.bag_outJ_exact == 0ull) {
        return result;
    }

    result.sparse_work_estimate = structure.bag_outJ_exact;
    result.dense_work_estimate = static_cast<unsigned long long>(structure.nx) * structure.nz
        * ((static_cast<unsigned long long>(structure.ny) + 31ull) / 32ull);

    const std::size_t pair_space = checked_pair_space(structure.nx, structure.nz);
    std::size_t capacity = hgemm_value_output_capacity(structure);
    const bool omit_count_product = options.sum_product_strictly_positive;
    result.positive_sum_count_product_skipped = omit_count_product;
    if (!hgemm_value_runnable(mapped, options)) {
        return std::nullopt;
    }

    HGEMMValueWorkspace workspace;
    EventTimer representation_timer(stream);
    workspace.prepare(mapped, omit_count_product, stream);
    result.representation_ms += representation_timer.stop();

    Output* output = nullptr;
    EventTimer allocation_timer(stream);
    allocate_value_output(output, capacity, stream);
    LaunchState state;
    state.allocate(stream);
    result.output_allocation_ms += allocation_timer.stop();

    EventTimer product_allocation_timer(stream);
    workspace.allocate_products(omit_count_product, stream);
    result.representation_ms += product_allocation_timer.stop();

    auto materialize_once = [&](std::size_t current_capacity) {
        state.reset(stream);
        workspace.materialize(
            mapped,
            options.swap_output,
            options.exclude_equal_pairs,
            omit_count_product,
            output, static_cast<unsigned long long>(current_capacity),
            state.d_count, state.d_overflow,
            stream);
    };

    EventTimer execution_timer(stream);
    workspace.multiply(cublas_handle, omit_count_product);
    materialize_once(capacity);
    result.execution_ms += execution_timer.stop();

    unsigned long long actual = 0;
    unsigned int overflow = 0;
    copy_launch_state(state, actual, overflow, result.output_count_d2h_ms, stream);
    if (overflow != 0u || actual > capacity) {
        result.allocation_retry = true;
        CHECK_CUDA(cudaFreeAsync(output, stream));
        output = nullptr;
        capacity = checked_output_capacity(static_cast<long double>(actual), pair_space);
        EventTimer retry_allocation_timer(stream);
        allocate_value_output(output, capacity, stream);
        result.output_allocation_ms += retry_allocation_timer.stop();
        EventTimer retry_timer(stream);
        materialize_once(capacity);
        result.execution_ms += retry_timer.stop();
        actual = 0;
        overflow = 0;
        copy_launch_state(state, actual, overflow, result.output_count_d2h_ms, stream);
        if (overflow != 0u || actual > capacity) {
            throw std::runtime_error("HGEMM-Value exact-size retry overflowed");
        }
    }
    result.output_count = static_cast<std::size_t>(actual);
    result.d_sum_output = output;
    workspace.free_async(stream);
    state.free_async(stream);
    return result;
}

static inline RunResult run_join_aggregate_value(
    const ValueCSRSelectResult& mapped,
    const RunOptions& options,
    cublasHandle_t cublas_handle,
    cudaStream_t stream)
{
    // A value aggregate cannot execute Boolean DenseWIT, so the dense-family decision dispatches to numeric HGEMM.
    if (mapped.structure.base_choice == cost_model::AlgoChoice::ALG_DenseWIT) {
        auto hgemm = try_run_join_aggregate_value_hgemm(mapped, options, cublas_handle, stream);
        if (hgemm.has_value()) return std::move(*hgemm);
    }
    return run_join_aggregate_value_sparse(mapped, options, stream);
}

static inline const char* path_name(AggregatePath path)
{
    switch (path) {
        case AggregatePath::DTSparseValueSum:
            return "DT-SparseAggregate-SUM";
        case AggregatePath::HGEMMValueSum:
            return "HGEMM-Value-SUM";
    }
    return "Unknown-Aggregate-Path";
}

}  // namespace gjp::join_aggregate
