#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <gjp/join_aggregate/join_aggregate.cuh>
#include <baselines/phj_tr/hgb_groupby.cuh>
#include <baselines/phj_tr/phj_tr.cuh>
#include <bench/common/driver.hpp>
#include <gjp/common/cuda_utils.cuh>

#include <bench/data/join_aggregate_datasets.hpp>
#include <bench/multiway/phj_tr_executor.cuh>

namespace bench::join_aggregate {

enum class Algorithm {
    GJP,
    PHJTR_HGB,
};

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
        r_count = s_count = 0;
    }
};

static inline DeviceInputs make_device_inputs(const bench::data::join_aggregate::Dataset& dataset, cudaStream_t stream)
{
    DeviceInputs out;
    out.r_count = dataset.r_xy.size();
    out.s_count = dataset.s_yz.size();
    bench::multiway::checked_tuple_count(out.r_count, "R(x,y)");
    bench::multiway::checked_tuple_count(out.s_count, "S(y,z)");

    std::vector<int> rx(out.r_count);
    std::vector<int> ry(out.r_count);
    std::vector<int> sy(out.s_count);
    std::vector<int> sz(out.s_count);
    for (std::size_t i = 0; i < out.r_count; ++i) {
        rx[i] = dataset.r_xy[i].first;
        ry[i] = dataset.r_xy[i].second;
    }
    for (std::size_t i = 0; i < out.s_count; ++i) {
        sy[i] = dataset.s_yz[i].first;
        sz[i] = dataset.s_yz[i].second;
    }

    if (out.r_count > 0) {
        CHECK_CUDA(cudaMallocAsync(&out.d_rx, sizeof(int) * out.r_count, stream));
        CHECK_CUDA(cudaMallocAsync(&out.d_ry, sizeof(int) * out.r_count, stream));
        CHECK_CUDA(cudaMemcpyAsync(out.d_rx, rx.data(), sizeof(int) * out.r_count, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(out.d_ry, ry.data(), sizeof(int) * out.r_count, cudaMemcpyHostToDevice, stream));
    }
    if (out.s_count > 0) {
        CHECK_CUDA(cudaMallocAsync(&out.d_sy, sizeof(int) * out.s_count, stream));
        CHECK_CUDA(cudaMallocAsync(&out.d_sz, sizeof(int) * out.s_count, stream));
        CHECK_CUDA(cudaMemcpyAsync(out.d_sy, sy.data(), sizeof(int) * out.s_count, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(out.d_sz, sz.data(), sizeof(int) * out.s_count, cudaMemcpyHostToDevice, stream));
    }
    CHECK_CUDA(cudaMallocAsync(&out.d_r_value, sizeof(std::int32_t) * out.r_count, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_s_value, sizeof(std::int32_t) * out.s_count, stream));
    CHECK_CUDA(cudaMemcpyAsync(
        out.d_r_value, dataset.r_value.data(),
        sizeof(std::int32_t) * out.r_count,
        cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(
        out.d_s_value, dataset.s_value.data(),
        sizeof(std::int32_t) * out.s_count,
        cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return out;
}

__device__ __forceinline__ unsigned long long checksum_mix(std::uint64_t key, std::uint64_t numerator)
{
    std::uint64_t value = key + 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    value ^= value >> 31;
    value ^= numerator * 0xd6e8feb86659fd93ull;
    return value;
}

__global__ void checksum_gjp_sum_kernel(
    const gjp::join_aggregate::PairXZValueSum* __restrict__ values, std::size_t count,
    unsigned long long* checksum)
{
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    unsigned long long local = 0;
    while (index < count) {
        const auto value = values[index];
        local += checksum_mix(
            baselines::phj_tr::hgb::pack_pair(value.x, value.z),
            static_cast<std::uint64_t>(value.numerator));
        index += stride;
    }
    if (local != 0ull) atomicAdd(checksum, local);
}

__global__ void sum_gjp_sum_states_kernel(
    const gjp::join_aggregate::PairXZValueSum* __restrict__ values, std::size_t count,
    unsigned long long* numerator_sum)
{
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_numerator = 0;
    while (index < count) {
        local_numerator += static_cast<unsigned long long>(values[index].numerator);
        index += stride;
    }
    if (local_numerator != 0ull) {
        atomicAdd(numerator_sum, local_numerator);
    }
}

__global__ void checksum_hgb_value_kernel(
    const std::uint64_t* __restrict__ keys, const std::int64_t* __restrict__ numerators, std::size_t count,
    unsigned long long* checksum)
{
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    unsigned long long local = 0;
    while (index < count) {
        local += checksum_mix(keys[index], static_cast<std::uint64_t>(numerators[index]));
        index += stride;
    }
    if (local != 0ull) atomicAdd(checksum, local);
}

__global__ void sum_hgb_numerators_kernel(
    const std::int64_t* __restrict__ numerators, std::size_t count,
    unsigned long long* numerator_sum)
{
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_numerator = 0;
    while (index < count) {
        local_numerator += static_cast<unsigned long long>(numerators[index]);
        index += stride;
    }
    if (local_numerator != 0) {
        atomicAdd(numerator_sum, local_numerator);
    }
}

template <typename Launch>
static inline unsigned long long compute_checksum(Launch launch, cudaStream_t stream)
{
    unsigned long long* d_checksum = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_checksum, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMemsetAsync(d_checksum, 0, sizeof(unsigned long long), stream));
    launch(d_checksum);
    CHECK_CUDA(cudaGetLastError());
    unsigned long long checksum = 0;
    CHECK_CUDA(cudaMemcpyAsync(&checksum, d_checksum, sizeof(checksum), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFreeAsync(d_checksum, stream));
    return checksum;
}

static inline unsigned long long compute_sum_value_state_sum(
    const gjp::join_aggregate::PairXZValueSum* values, std::size_t count,
    cudaStream_t stream)
{
    unsigned long long* d_numerator = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_numerator, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMemsetAsync(d_numerator, 0, sizeof(unsigned long long), stream));
    const int grid = static_cast<int>(std::min<std::size_t>((count + 255) / 256, 65535));
    if (grid > 0) {
        sum_gjp_sum_states_kernel<<<grid, 256, 0, stream>>>(values, count, d_numerator);
        CHECK_CUDA(cudaGetLastError());
    }
    unsigned long long numerator = 0;
    CHECK_CUDA(cudaMemcpyAsync(&numerator, d_numerator, sizeof(numerator), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFreeAsync(d_numerator, stream));
    return numerator;
}

struct Metrics {
    std::string selected_path;
    std::string aggregate_function = "sum_product";
    std::int64_t aggregate_value_scale = 1;
    double mapping_ms = 0.0;
    double mapping_kernel_ms = 0.0;
    double csr_construction_ms = 0.0;
    double cost_model_ms = 0.0;
    double representation_ms = 0.0;
    double output_allocation_ms = 0.0;
    double operator_execution_ms = 0.0;
    double join_size_estimation_ms = 0.0;
    double phj_ms = 0.0;
    double hgb_setup_ms = 0.0;
    double hgb_group_id_ms = 0.0;
    double hgb_aggregation_ms = 0.0;
    // x != z group filter of PHJ-TR+HGB (printed as threshold_filter_ms).
    double threshold_filter_ms = 0.0;
    double excluded_scalar_d2h_ms = 0.0;
    double end_to_end_ms = 0.0;
    std::uint64_t out_j = 0;
    std::uint64_t support_out_j = 0;
    std::uint64_t bag_out_j = 0;
    std::uint64_t input_r_raw_count = 0;
    std::uint64_t input_s_raw_count = 0;
    std::uint64_t r_unique_nnz = 0;
    std::uint64_t s_unique_nnz = 0;
    std::uint32_t max_mult_r = 0;
    std::uint32_t max_mult_s = 0;
    bool all_multiplicities_one = true;
    bool positive_sum_count_product_skipped = false;
    double out_p_est = 0.0;
    std::size_t output_count = 0;
    unsigned long long checksum = 0;
    unsigned long long group_count_sum = 0;
    bool group_count_sum_available = true;
    std::int64_t aggregate_numerator_sum = 0;
    bool allocation_retry = false;
    bool phj_retry = false;
    bool hgb_shared = false;
    bool mapping_swapped = false;
    bool bag_rowstats_block_parallel = false;
    std::uint64_t logical_nx = 0;
    std::uint64_t logical_nz = 0;
    int physical_nx = 0;
    int physical_ny = 0;
    int physical_nz = 0;
    unsigned long long sparse_work = 0;
    unsigned long long dense_work = 0;
    // The dt_count_* fields are part of the result-file schema read by experiments/plotting; SUM never runs the COUNT kernels, so they stay zero.
    int dt_count_tiny_rows = 0;
    int dt_count_small_rows = 0;
    int dt_count_medium_rows = 0;
    int dt_count_large_rows = 0;
    int dt_count_medium_overflow_rows = 0;
    int dt_count_cooperative_rows = 0;
    int dt_count_large_hash_overflow_rows = 0;
    int dt_count_large_hash_slots = 0;
    unsigned long long dt_count_fallback_tile_tasks = 0;
    double dt_count_worklist_ms = 0.0;
    double dt_count_tiny_ms = 0.0;
    double dt_count_small_ms = 0.0;
    double dt_count_medium_ms = 0.0;
    double dt_count_large_ms = 0.0;
    double dt_count_cooperative_ms = 0.0;
    double dt_count_medium_retry_ms = 0.0;
    double dt_count_overflow_ms = 0.0;
    int dt_value_tiny_rows = 0;
    int dt_value_small_rows = 0;
    int dt_value_medium_rows = 0;
    int dt_value_large_rows = 0;
    int dt_value_cooperative_rows = 0;
    int dt_value_cooperative_blocks_per_row = 0;
    int dt_value_hash_overflow_rows = 0;
    int dt_value_large_hash_slots = 0;
    unsigned long long dt_value_fallback_tile_tasks = 0;
    unsigned long long dt_value_overflow_bitmap_words = 0;
    unsigned long long dt_value_overflow_compact_groups = 0;
    int dt_value_overflow_blocks_per_row = 0;
    double dt_value_worklist_ms = 0.0;
    double dt_value_tiny_ms = 0.0;
    double dt_value_small_ms = 0.0;
    double dt_value_medium_ms = 0.0;
    double dt_value_large_ms = 0.0;
    double dt_value_cooperative_ms = 0.0;
    double dt_value_overflow_ms = 0.0;
};

static inline Metrics run_phjtr_hgb(
    const DeviceInputs& input,
    const bench::data::join_aggregate::Dataset& dataset,
    cudaStream_t stream);

// Physical orientation, value mapping and cost-model selection of the GJP join-aggregate.
struct GJPSelection {
    gjp::join_aggregate::ValueCSRSelectResult mapped;
    gjp::join_aggregate::RunOptions options;
    bool swapped = false;
    std::size_t value_mapped_r = 0;
    std::size_t value_mapped_s = 0;
    float mapping_kernel_ms = 0.0f;
    float csr_ms = 0.0f;
    float cost_model_ms = 0.0f;
    double mapping_ms = 0.0;
};

static inline GJPSelection select_gjp(
    const DeviceInputs& input,
    bool exclude_equal_pairs,
    std::size_t logical_x_domain_count, std::size_t logical_z_domain_count,
    std::uint64_t max_abs_r_value, std::uint64_t max_abs_s_value,
    bool sum_product_strictly_positive,
    cudaStream_t stream)
{
    GJPSelection sel;
    float& mapping_kernel_ms = sel.mapping_kernel_ms;
    float& csr_ms = sel.csr_ms;
    float& cost_model_ms = sel.cost_model_ms;

    // Maximize the physical row domain so long-row execution has enough independent blocks.
    const bool tuple_count_swapped = input.s_count > input.r_count;
    const bool swapped =
        logical_z_domain_count > logical_x_domain_count ||
        (logical_z_domain_count == logical_x_domain_count &&
         tuple_count_swapped);
    const int* d_rx = swapped ? input.d_sz : input.d_rx;
    const int* d_ry = swapped ? input.d_sy : input.d_ry;
    const int* d_sy = swapped ? input.d_ry : input.d_sy;
    const int* d_sz = swapped ? input.d_rx : input.d_sz;
    const std::int32_t* d_r_value = swapped
        ? input.d_s_value : input.d_r_value;
    const std::int32_t* d_s_value = swapped
        ? input.d_r_value : input.d_s_value;
    const std::uint64_t physical_max_abs_r = swapped
        ? max_abs_s_value : max_abs_r_value;
    const std::uint64_t physical_max_abs_s = swapped
        ? max_abs_r_value : max_abs_s_value;
    const std::size_t r_count = swapped ? input.s_count : input.r_count;
    const std::size_t s_count = swapped ? input.r_count : input.s_count;

    sel.swapped = swapped;
    gjp::join_aggregate::RunOptions& options = sel.options;
    options.exclude_equal_pairs = exclude_equal_pairs;
    options.swap_output = swapped;
    options.sum_product_strictly_positive = sum_product_strictly_positive;

    bench::multiway::SyncTimer mapping_timer(stream);
    sel.mapped =
        gjp::join_aggregate::value_mapping::costmodel_selector(
            d_rx, d_ry, d_r_value, bench::multiway::checked_tuple_count(r_count, "value R(x,y,v)"),
            d_sy, d_sz, d_s_value, bench::multiway::checked_tuple_count(s_count, "value S(y,z,u)"),
            physical_max_abs_r, physical_max_abs_s,
            sel.value_mapped_r, sel.value_mapped_s,
            stream,
            mapping_kernel_ms, csr_ms, cost_model_ms);
    sel.mapping_ms = mapping_timer.stop();
    return sel;
}

static inline Metrics run_gjp(
    const DeviceInputs& input,
    const bench::data::join_aggregate::Dataset& dataset,
    bool exclude_equal_pairs,
    std::size_t logical_x_domain_count, std::size_t logical_z_domain_count,
    std::int64_t aggregate_value_scale,
    std::uint64_t max_abs_r_value, std::uint64_t max_abs_s_value,
    bool sum_product_strictly_positive,
    cublasHandle_t cublas_handle,
    cudaStream_t stream)
{
    Metrics metrics;
    metrics.input_r_raw_count = input.r_count;
    metrics.input_s_raw_count = input.s_count;
    metrics.logical_nx = logical_x_domain_count;
    metrics.logical_nz = logical_z_domain_count;
    metrics.aggregate_value_scale = aggregate_value_scale;
    GJPSelection selection = select_gjp(
        input, exclude_equal_pairs, logical_x_domain_count, logical_z_domain_count,
        max_abs_r_value, max_abs_s_value, sum_product_strictly_positive, stream);
    metrics.mapping_swapped = selection.swapped;
    metrics.mapping_ms = selection.mapping_ms;
    const bool swapped = selection.swapped;
    gjp::join_aggregate::RunOptions& options = selection.options;
    gjp::join_aggregate::ValueCSRSelectResult& mapped = selection.mapped;
    const float mapping_kernel_ms = selection.mapping_kernel_ms;
    const float csr_ms = selection.csr_ms;
    const float cost_model_ms = selection.cost_model_ms;
    const auto& structure = mapped.structure;
    metrics.r_unique_nnz = swapped
        ? structure.S_full.nnz : structure.R_full.nnz;
    metrics.s_unique_nnz = swapped
        ? structure.R_full.nnz : structure.S_full.nnz;
    metrics.support_out_j = structure.support_outJ_exact;
    metrics.bag_out_j = structure.bag_outJ_exact;
    metrics.out_j = structure.bag_outJ_exact;
    metrics.out_p_est = structure.outP_est;
    metrics.max_mult_r = swapped
        ? structure.max_mult_s : structure.max_mult_r;
    metrics.max_mult_s = swapped
        ? structure.max_mult_r : structure.max_mult_s;
    metrics.all_multiplicities_one = structure.all_multiplicities_one;
    metrics.bag_rowstats_block_parallel = structure.bag_rowstats_block_parallel;
    metrics.physical_nx = structure.nx;
    metrics.physical_ny = structure.ny;
    metrics.physical_nz = structure.nz;
    // These are the mapping selector's internal phase timers.
    // mapping_ms remains the enclosing end-to-end mapping wall time used by existing experiments; the split fields expose where PS1/PS2 spend that time.
    metrics.mapping_kernel_ms = mapping_kernel_ms;
    metrics.csr_construction_ms = csr_ms;
    metrics.cost_model_ms = cost_model_ms;

    // Classical: the selector estimates it over the raw input tuples, so the raw input runs through PHJ-TR+HGB, the same path as the PHJ-TR+HGB baseline.
    if (structure.base_choice == gjp::cost_model::AlgoChoice::ALG_Classical) {
        mapped.free_all_async(stream);
        const Metrics classical = run_phjtr_hgb(input, dataset, stream);
        metrics.selected_path = classical.selected_path;
        metrics.join_size_estimation_ms = classical.join_size_estimation_ms;
        metrics.phj_ms = classical.phj_ms;
        metrics.hgb_setup_ms = classical.hgb_setup_ms;
        metrics.hgb_group_id_ms = classical.hgb_group_id_ms;
        metrics.hgb_aggregation_ms = classical.hgb_aggregation_ms;
        metrics.threshold_filter_ms = classical.threshold_filter_ms;
        metrics.excluded_scalar_d2h_ms = classical.excluded_scalar_d2h_ms;
        metrics.phj_retry = classical.phj_retry;
        metrics.hgb_shared = classical.hgb_shared;
        metrics.output_count = classical.output_count;
        metrics.checksum = classical.checksum;
        metrics.aggregate_numerator_sum = classical.aggregate_numerator_sum;
        metrics.group_count_sum = classical.group_count_sum;
        metrics.group_count_sum_available = classical.group_count_sum_available;
        metrics.end_to_end_ms = metrics.mapping_ms + classical.end_to_end_ms;
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return metrics;
    }

    gjp::join_aggregate::RunResult result =
        gjp::join_aggregate::run_join_aggregate_value(
            mapped, options, cublas_handle, stream);
    metrics.selected_path = gjp::join_aggregate::path_name(result.path);
    metrics.representation_ms = result.representation_ms;
    metrics.output_allocation_ms = result.output_allocation_ms;
    metrics.operator_execution_ms = result.execution_ms;
    metrics.excluded_scalar_d2h_ms = result.output_count_d2h_ms;
    metrics.output_count = result.output_count;
    metrics.allocation_retry = result.allocation_retry;
    metrics.sparse_work = result.sparse_work_estimate;
    metrics.dense_work = result.dense_work_estimate;
    metrics.positive_sum_count_product_skipped = result.positive_sum_count_product_skipped;
    metrics.dt_value_tiny_rows = result.dt_sparse_value_stats.tiny_rows;
    metrics.dt_value_small_rows = result.dt_sparse_value_stats.small_rows;
    metrics.dt_value_medium_rows = result.dt_sparse_value_stats.medium_rows;
    metrics.dt_value_large_rows = result.dt_sparse_value_stats.large_rows;
    metrics.dt_value_cooperative_rows = result.dt_sparse_value_stats.cooperative_rows;
    metrics.dt_value_cooperative_blocks_per_row = result.dt_sparse_value_stats.cooperative_blocks_per_row;
    metrics.dt_value_hash_overflow_rows = result.dt_sparse_value_stats.hash_overflow_rows;
    metrics.dt_value_large_hash_slots = result.dt_sparse_value_stats.large_hash_slots;
    metrics.dt_value_fallback_tile_tasks = result.dt_sparse_value_stats.fallback_tile_tasks;
    metrics.dt_value_overflow_bitmap_words = result.dt_sparse_value_stats.overflow_bitmap_words;
    metrics.dt_value_overflow_compact_groups = result.dt_sparse_value_stats.overflow_compact_groups;
    metrics.dt_value_overflow_blocks_per_row = result.dt_sparse_value_stats.overflow_blocks_per_row;
    metrics.dt_value_worklist_ms = result.dt_sparse_value_stats.worklist_ms;
    metrics.dt_value_tiny_ms = result.dt_sparse_value_stats.tiny_ms;
    metrics.dt_value_small_ms = result.dt_sparse_value_stats.small_ms;
    metrics.dt_value_medium_ms = result.dt_sparse_value_stats.medium_ms;
    metrics.dt_value_large_ms = result.dt_sparse_value_stats.large_ms;
    metrics.dt_value_cooperative_ms = result.dt_sparse_value_stats.cooperative_ms;
    metrics.dt_value_overflow_ms = result.dt_sparse_value_stats.overflow_ms;

    const int grid = static_cast<int>(std::min<std::size_t>((result.output_count + 255) / 256, 65535));
    if (grid > 0) {
        metrics.checksum = compute_checksum(
            [&](unsigned long long* d_checksum) {
                checksum_gjp_sum_kernel<<<grid, 256, 0, stream>>>(result.d_sum_output, result.output_count, d_checksum);
            },
            stream);
        metrics.aggregate_numerator_sum =
            static_cast<std::int64_t>(compute_sum_value_state_sum(
                result.d_sum_output, result.output_count,
                stream));
        metrics.group_count_sum_available = false;
    }
    result.free_async(stream);
    mapped.free_all_async(stream);

    metrics.end_to_end_ms =
        metrics.mapping_ms + metrics.representation_ms +
        metrics.output_allocation_ms + metrics.operator_execution_ms;
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return metrics;
}

struct PHJValueWitnesses {
    std::uint64_t* d_group_keys = nullptr;
    std::int64_t* d_contribution = nullptr;
    std::size_t size = 0;

    void free_async(cudaStream_t stream)
    {
        if (d_group_keys != nullptr) {
            CHECK_CUDA(cudaFreeAsync(d_group_keys, stream));
        }
        if (d_contribution != nullptr) {
            CHECK_CUDA(cudaFreeAsync(d_contribution, stream));
        }
        d_group_keys = nullptr;
        d_contribution = nullptr;
        size = 0;
    }
};

static inline PHJValueWitnesses run_phj_value_stage(
    const DeviceInputs& input,
    const bench::data::join_aggregate::Dataset& dataset,
    bench::multiway::PHJStageTiming& timing,
    cudaStream_t stream)
{
    PHJValueWitnesses output;
    if (input.r_count == 0 || input.s_count == 0) return output;
    const bool build_from_right = input.s_count < input.r_count;
    const int* build_key = build_from_right ? input.d_sy : input.d_ry;
    const int* probe_key = build_from_right ? input.d_ry : input.d_sy;
    const std::size_t build_count = build_from_right ? input.s_count : input.r_count;
    const std::size_t probe_count = build_from_right ? input.r_count : input.s_count;

    std::size_t schema_upper_bound = std::numeric_limits<std::size_t>::max();
    if (dataset.r_join_key_unique) {
        schema_upper_bound = std::min(schema_upper_bound, input.s_count);
    }
    const bool has_schema_upper_bound = schema_upper_bound != std::numeric_limits<std::size_t>::max();
    std::size_t capacity = 0;
    if (has_schema_upper_bound) {
        // This is the original PHJ join_hint unique_left/unique_right rule:
        // the opposite relation cardinality is a safe PK-FK output bound.
        capacity = schema_upper_bound;
        timing.estimate_ms = 0.0;
    } else {
        bench::multiway::SyncTimer estimate_timer(stream);
        const unsigned long long estimate = bench::multiway::phj_estimate_join_size(
            build_key, build_count, probe_key, probe_count, stream);
        capacity = static_cast<std::size_t>(std::ceil(static_cast<double>(estimate) * 1.3)) + 4096;
        timing.estimate_ms = estimate_timer.stop();
    }
    capacity = std::max<std::size_t>(capacity, 1);
    if (capacity > static_cast<std::size_t>(INT_MAX)) {
        throw std::runtime_error("PHJ-TR value output exceeds its int32 capacity limit");
    }
    auto allocate_output = [&](std::size_t count) {
        CHECK_CUDA(cudaMallocAsync(&output.d_group_keys, sizeof(std::uint64_t) * count, stream));
        CHECK_CUDA(cudaMallocAsync(&output.d_contribution, sizeof(std::int64_t) * count, stream));
    };
    allocate_output(capacity);
    timing.initial_capacity = capacity;

    auto execute_once = [&](std::size_t output_capacity) {
        if (!build_from_right) {
            return baselines::phj_tr::join_aggregate_value(
                input.d_ry, input.d_rx, input.d_r_value,
                bench::multiway::checked_tuple_count(input.r_count, "R(x,y,value)"),
                input.d_sy, input.d_sz, input.d_s_value,
                bench::multiway::checked_tuple_count(input.s_count, "S(y,z,value)"),
                output.d_group_keys, output.d_contribution,
                output_capacity,
                false, stream);
        }
        return baselines::phj_tr::join_aggregate_value(
            input.d_sy, input.d_sz, input.d_s_value,
            bench::multiway::checked_tuple_count(input.s_count, "S(y,z,value)"),
            input.d_ry, input.d_rx, input.d_r_value,
            bench::multiway::checked_tuple_count(input.r_count, "R(x,y,value)"),
            output.d_group_keys, output.d_contribution,
            output_capacity,
            true, stream);
    };

    bench::multiway::SyncTimer first_attempt_timer(stream);
    baselines::phj_tr::JoinResult result = execute_once(capacity);
    const double first_attempt_ms = first_attempt_timer.stop();
    if (result.overflow != 0) {
        timing.retry_occurred = true;
        timing.discarded_first_attempt_ms = first_attempt_ms;
        timing.discarded_first_count_d2h_ms = result.output_count_d2h_ms;
        timing.discarded_first_execution_ms = std::max(0.0, first_attempt_ms - result.output_count_d2h_ms);
        timing.excluded_wall_ms += first_attempt_ms;
        output.free_async(stream);
        capacity = std::max<std::size_t>(result.out_count, 1);
        if (capacity > static_cast<std::size_t>(INT_MAX)) {
            throw std::runtime_error("PHJ-TR value retry exceeds its int32 capacity limit");
        }
        allocate_output(capacity);
        timing.retry_capacity = capacity;
        bench::multiway::SyncTimer retry_timer(stream);
        result = execute_once(capacity);
        if (result.overflow != 0) {
            throw std::runtime_error("PHJ-TR value overflow persisted after exact-size retry");
        }
        const double retry_wall_ms = retry_timer.stop();
        timing.output_count_d2h_ms = result.output_count_d2h_ms;
        timing.excluded_wall_ms += timing.output_count_d2h_ms;
        timing.retry_execution_ms = std::max(0.0, retry_wall_ms - timing.output_count_d2h_ms);
        timing.join_ms = timing.retry_execution_ms;
    } else {
        timing.output_count_d2h_ms = result.output_count_d2h_ms;
        timing.excluded_wall_ms += timing.output_count_d2h_ms;
        timing.join_ms = std::max(0.0, first_attempt_ms - timing.output_count_d2h_ms);
    }
    timing.raw_count = result.out_count;
    output.size = result.out_count;
    return output;
}

static inline Metrics run_phjtr_hgb(
    const DeviceInputs& input,
    const bench::data::join_aggregate::Dataset& dataset,
    cudaStream_t stream)
{
    Metrics metrics;
    metrics.aggregate_value_scale = dataset.aggregate_value_scale;
    metrics.logical_nx = dataset.logical_x_domain_count;
    metrics.logical_nz = dataset.logical_z_domain_count;
    metrics.input_r_raw_count = input.r_count;
    metrics.input_s_raw_count = input.s_count;

    bench::multiway::PHJStageTiming phj_timing;
    PHJValueWitnesses witnesses = run_phj_value_stage(input, dataset, phj_timing, stream);
    metrics.join_size_estimation_ms = phj_timing.estimate_ms;
    metrics.phj_ms = phj_timing.join_ms;
    metrics.excluded_scalar_d2h_ms = phj_timing.output_count_d2h_ms;
    metrics.phj_retry = phj_timing.retry_occurred;
    metrics.out_j = phj_timing.raw_count;
    metrics.bag_out_j = phj_timing.raw_count;

    std::size_t group_hint = dataset.hgb_groups_upper_bound_hint;
    if (group_hint == 0) group_hint = witnesses.size;
    group_hint = std::max<std::size_t>(1, std::min(group_hint, witnesses.size));
    baselines::phj_tr::hgb::HGBSumResult grouped = baselines::phj_tr::hgb::run_sum(
        witnesses.d_group_keys, witnesses.d_contribution,
        witnesses.size, group_hint, stream);
    metrics.hgb_setup_ms = grouped.setup_ms;
    metrics.hgb_group_id_ms = grouped.group_id_ms;
    metrics.hgb_aggregation_ms = grouped.aggregation_ms;
    metrics.excluded_scalar_d2h_ms += grouped.output_count_d2h_ms;
    metrics.hgb_shared = grouped.used_shared_aggregation;
    metrics.out_p_est = static_cast<double>(grouped.group_count);

    const std::uint64_t* final_keys = grouped.d_group_keys;
    const std::int64_t* final_numerators = grouped.d_numerators;
    std::size_t final_count = grouped.group_count;
    baselines::phj_tr::hgb::ValueFilterResult filtered;
    if (dataset.exclude_equal_pairs) {
        filtered = baselines::phj_tr::hgb::filter_value_groups(grouped, stream);
        metrics.threshold_filter_ms = filtered.filter_ms;
        metrics.excluded_scalar_d2h_ms += filtered.output_count_d2h_ms;
        final_keys = filtered.d_group_keys;
        final_numerators = filtered.d_numerators;
        final_count = filtered.count;
    }
    metrics.output_count = final_count;
    metrics.end_to_end_ms =
        metrics.join_size_estimation_ms + metrics.phj_ms +
        metrics.hgb_setup_ms + metrics.hgb_group_id_ms +
        metrics.hgb_aggregation_ms + metrics.threshold_filter_ms;
    metrics.selected_path = grouped.used_shared_aggregation
        ? "PHJ-TR+HGB-SUM(shared)"
        : "PHJ-TR+HGB-SUM(global)";

    const int grid = static_cast<int>(std::min<std::size_t>((final_count + 255) / 256, 65535));
    if (grid > 0) {
        metrics.checksum = compute_checksum(
            [&](unsigned long long* d_checksum) {
                checksum_hgb_value_kernel<<<grid, 256, 0, stream>>>(
                    final_keys, final_numerators, final_count, d_checksum);
            },
            stream);
        unsigned long long* d_numerator_sum = nullptr;
        CHECK_CUDA(cudaMallocAsync(&d_numerator_sum, sizeof(unsigned long long), stream));
        CHECK_CUDA(cudaMemsetAsync(d_numerator_sum, 0, sizeof(unsigned long long), stream));
        sum_hgb_numerators_kernel<<<grid, 256, 0, stream>>>(final_numerators, final_count, d_numerator_sum);
        CHECK_CUDA(cudaGetLastError());
        unsigned long long numerator_sum = 0;
        CHECK_CUDA(cudaMemcpyAsync(
            &numerator_sum, d_numerator_sum, sizeof(numerator_sum),
            cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        metrics.aggregate_numerator_sum = static_cast<std::int64_t>(numerator_sum);
        CHECK_CUDA(cudaFreeAsync(d_numerator_sum, stream));
    }
    // SUM has no per-group COUNT state.
    // Before an x!=z filter the sum of group multiplicities is exactly the PHJ output count.
    if (dataset.exclude_equal_pairs) {
        metrics.group_count_sum_available = false;
    } else {
        metrics.group_count_sum = phj_timing.raw_count;
    }

    filtered.free_async(stream);
    grouped.free_async(stream);
    witnesses.free_async(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return metrics;
}

static inline const char* algorithm_name(Algorithm algorithm)
{
    return algorithm == Algorithm::GJP ? "GJP" : "PHJ_TR_HGB";
}

static inline void print_result(
    const bench::data::join_aggregate::Dataset& dataset,
    Algorithm algorithm,
    int iteration,
    const Metrics& metrics)
{
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "================================\n";
    std::cout << "[OtherOperator Summary]\n";
    std::cout << "================================\n";
    std::cout << "operator                    = join_aggregate\n";
    std::cout << "benchmark                   = " << dataset.benchmark << '\n';
    std::cout << "algorithm                   = " << algorithm_name(algorithm) << '\n';
    std::cout << "repeat                      = " << iteration << '\n';
    std::cout << "selected_path               = " << metrics.selected_path << '\n';
    std::cout << "aggregate_function          = " << metrics.aggregate_function << '\n';
    std::cout << "aggregate_value_scale       = "
              << metrics.aggregate_value_scale << '\n';
    std::cout << "mapping_swapped             = "
              << (metrics.mapping_swapped ? 1 : 0) << '\n';
    std::cout << "logical_nx                  = " << metrics.logical_nx << '\n';
    std::cout << "logical_nz                  = " << metrics.logical_nz << '\n';
    std::cout << "physical_nx                 = " << metrics.physical_nx << '\n';
    std::cout << "physical_ny                 = " << metrics.physical_ny << '\n';
    std::cout << "physical_nz                 = " << metrics.physical_nz << '\n';
    std::cout << "bag_rowstats_block_parallel = "
              << (metrics.bag_rowstats_block_parallel ? 1 : 0) << '\n';
    std::cout << "exclude_equal_pairs         = "
              << (dataset.exclude_equal_pairs ? 1 : 0) << '\n';
    std::cout << "input_r_count               = " << dataset.r_xy.size() << '\n';
    std::cout << "input_s_count               = " << dataset.s_yz.size() << '\n';
    std::cout << "input_r_raw_count           = " << metrics.input_r_raw_count << '\n';
    std::cout << "input_s_raw_count           = " << metrics.input_s_raw_count << '\n';
    std::cout << "r_unique_nnz                = " << metrics.r_unique_nnz << '\n';
    std::cout << "s_unique_nnz                = " << metrics.s_unique_nnz << '\n';
    std::cout << "max_mult_r                  = " << metrics.max_mult_r << '\n';
    std::cout << "max_mult_s                  = " << metrics.max_mult_s << '\n';
    std::cout << "all_multiplicities_one      = "
              << (metrics.all_multiplicities_one ? 1 : 0) << '\n';
    std::cout << "positive_sum_count_mm_skipped = "
              << (metrics.positive_sum_count_product_skipped ? 1 : 0) << '\n';
    std::cout << "outJ                        = " << metrics.out_j << '\n';
    std::cout << "support_outJ                = " << metrics.support_out_j << '\n';
    std::cout << "bag_outJ                    = " << metrics.bag_out_j << '\n';
    std::cout << "outP_est                    = " << metrics.out_p_est << '\n';
    std::cout << "sparse_work_estimate        = " << metrics.sparse_work << '\n';
    std::cout << "dense_work_estimate         = " << metrics.dense_work << '\n';
    std::cout << "dt_count_tiny_rows          = " << metrics.dt_count_tiny_rows << '\n';
    std::cout << "dt_count_small_rows         = " << metrics.dt_count_small_rows << '\n';
    std::cout << "dt_count_medium_rows        = " << metrics.dt_count_medium_rows << '\n';
    std::cout << "dt_count_large_rows         = " << metrics.dt_count_large_rows << '\n';
    std::cout << "dt_count_medium_overflow_rows = "
              << metrics.dt_count_medium_overflow_rows << '\n';
    std::cout << "dt_count_cooperative_rows     = "
              << metrics.dt_count_cooperative_rows << '\n';
    std::cout << "dt_count_large_hash_overflow_rows = "
              << metrics.dt_count_large_hash_overflow_rows << '\n';
    std::cout << "dt_count_large_hash_slots    = "
              << metrics.dt_count_large_hash_slots << '\n';
    std::cout << "dt_count_fallback_tile_tasks = "
              << metrics.dt_count_fallback_tile_tasks << '\n';
    std::cout << "mapping_ms                  = " << metrics.mapping_ms << '\n';
    std::cout << "mapping_kernel_ms           = "
              << metrics.mapping_kernel_ms << '\n';
    std::cout << "csr_construction_ms         = "
              << metrics.csr_construction_ms << '\n';
    std::cout << "cost_model_ms               = "
              << metrics.cost_model_ms << '\n';
    std::cout << "representation_ms           = " << metrics.representation_ms << '\n';
    std::cout << "output_allocation_ms        = " << metrics.output_allocation_ms << '\n';
    std::cout << "operator_execution_ms       = " << metrics.operator_execution_ms << '\n';
    std::cout << "dt_count_worklist_ms        = " << metrics.dt_count_worklist_ms << '\n';
    std::cout << "dt_count_tiny_ms            = " << metrics.dt_count_tiny_ms << '\n';
    std::cout << "dt_count_small_ms           = " << metrics.dt_count_small_ms << '\n';
    std::cout << "dt_count_medium_ms          = " << metrics.dt_count_medium_ms << '\n';
    std::cout << "dt_count_large_ms           = " << metrics.dt_count_large_ms << '\n';
    std::cout << "dt_count_cooperative_ms     = "
              << metrics.dt_count_cooperative_ms << '\n';
    std::cout << "dt_count_medium_retry_ms    = "
              << metrics.dt_count_medium_retry_ms << '\n';
    std::cout << "dt_count_overflow_ms        = " << metrics.dt_count_overflow_ms << '\n';
    std::cout << "dt_value_tiny_rows          = " << metrics.dt_value_tiny_rows << '\n';
    std::cout << "dt_value_small_rows         = " << metrics.dt_value_small_rows << '\n';
    std::cout << "dt_value_medium_rows        = " << metrics.dt_value_medium_rows << '\n';
    std::cout << "dt_value_large_rows         = " << metrics.dt_value_large_rows << '\n';
    std::cout << "dt_value_cooperative_rows   = "
              << metrics.dt_value_cooperative_rows << '\n';
    std::cout << "dt_value_cooperative_blocks_per_row = "
              << metrics.dt_value_cooperative_blocks_per_row << '\n';
    std::cout << "dt_value_hash_overflow_rows = "
              << metrics.dt_value_hash_overflow_rows << '\n';
    std::cout << "dt_value_large_hash_slots   = "
              << metrics.dt_value_large_hash_slots << '\n';
    std::cout << "dt_value_fallback_tile_tasks = "
              << metrics.dt_value_fallback_tile_tasks << '\n';
    std::cout << "dt_value_overflow_bitmap_words = "
              << metrics.dt_value_overflow_bitmap_words << '\n';
    std::cout << "dt_value_overflow_compact_groups = "
              << metrics.dt_value_overflow_compact_groups << '\n';
    std::cout << "dt_value_overflow_blocks_per_row = "
              << metrics.dt_value_overflow_blocks_per_row << '\n';
    std::cout << "dt_value_worklist_ms        = " << metrics.dt_value_worklist_ms << '\n';
    std::cout << "dt_value_tiny_ms            = " << metrics.dt_value_tiny_ms << '\n';
    std::cout << "dt_value_small_ms           = " << metrics.dt_value_small_ms << '\n';
    std::cout << "dt_value_medium_ms          = " << metrics.dt_value_medium_ms << '\n';
    std::cout << "dt_value_large_ms           = " << metrics.dt_value_large_ms << '\n';
    std::cout << "dt_value_cooperative_ms     = "
              << metrics.dt_value_cooperative_ms << '\n';
    std::cout << "dt_value_overflow_ms        = " << metrics.dt_value_overflow_ms << '\n';
    std::cout << "join_size_estimation_ms     = " << metrics.join_size_estimation_ms << '\n';
    std::cout << "phj_ms                      = " << metrics.phj_ms << '\n';
    std::cout << "hgb_setup_ms                = " << metrics.hgb_setup_ms << '\n';
    std::cout << "hgb_group_id_ms             = " << metrics.hgb_group_id_ms << '\n';
    std::cout << "hgb_aggregation_ms          = " << metrics.hgb_aggregation_ms << '\n';
    std::cout << "threshold_filter_ms         = " << metrics.threshold_filter_ms << '\n';
    std::cout << "scalar_d2h_excluded_ms      = " << metrics.excluded_scalar_d2h_ms << '\n';
    std::cout << "allocation_retry            = " << (metrics.allocation_retry ? 1 : 0) << '\n';
    std::cout << "phj_retry                   = " << (metrics.phj_retry ? 1 : 0) << '\n';
    std::cout << "hgb_shared_aggregation      = " << (metrics.hgb_shared ? 1 : 0) << '\n';
    std::cout << "end_to_end_ms               = " << metrics.end_to_end_ms << '\n';
    std::cout << "final_output_count          = " << metrics.output_count << '\n';
    std::cout << "sum_group_counts            = " << metrics.group_count_sum << '\n';
    std::cout << "sum_group_counts_available  = "
              << (metrics.group_count_sum_available ? 1 : 0) << '\n';
    std::cout << "sum_aggregate_numerators    = "
              << metrics.aggregate_numerator_sum << '\n';
    std::cout << "final_output_checksum       = " << metrics.checksum << '\n';
    std::cout << std::defaultfloat;
}

static inline int run(int argc, char** argv, Algorithm algorithm)
{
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

        std::cout << "Join-aggregate benchmark: " << dataset.benchmark << '\n';
        std::cout << "Description: " << dataset.description << '\n';
        std::cout << "Input contract: "
                  << "fixed-point payload tuples preserved for SUM" << '\n';

        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaFree(0));
        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream));
        cublasHandle_t cublas_handle = nullptr;
        if (algorithm == Algorithm::GJP) {
            CHECK_CUBLAS(cublasCreate(&cublas_handle));
            CHECK_CUBLAS(cublasSetStream(cublas_handle, stream));
        }
        cudaMemPool_t pool = nullptr;
        CHECK_CUDA(cudaDeviceGetDefaultMemPool(&pool, 0));
        std::uint64_t release_threshold = UINT64_MAX;
        CHECK_CUDA(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &release_threshold));

        DeviceInputs input = make_device_inputs(dataset, stream);
        for (int iteration = 0; iteration < repeat; ++iteration) {
            Metrics metrics;
            if (algorithm == Algorithm::GJP) {
                metrics = run_gjp(
                    input,
                    dataset,
                    dataset.exclude_equal_pairs,
                    dataset.logical_x_domain_count, dataset.logical_z_domain_count,
                    dataset.aggregate_value_scale,
                    dataset.max_abs_r_value, dataset.max_abs_s_value,
                    dataset.sum_product_strictly_positive,
                    cublas_handle,
                    stream);
            } else {
                metrics = run_phjtr_hgb(input, dataset, stream);
            }
            print_result(dataset, algorithm, iteration, metrics);
        }

        input.free_async(stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (cublas_handle != nullptr) {
            CHECK_CUBLAS(cublasDestroy(cublas_handle));
        }
        CHECK_CUDA(cudaStreamDestroy(stream));
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Join-aggregate benchmark failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}

}  // namespace bench::join_aggregate
