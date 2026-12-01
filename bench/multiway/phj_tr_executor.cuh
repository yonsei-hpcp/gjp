#pragma once

#include <cuda/atomic>
#include <cuda/std/functional>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <cub/block/block_reduce.cuh>
#include <cuco/hash_functions.cuh>
#include <cuco/operator.hpp>
#include <cuco/pair.cuh>
#include <cuco/probing_scheme.cuh>
#include <cuco/static_map.cuh>

#include <baselines/phj_tr/phj_tr.cuh>

#include <bench/multiway/chain.cuh>

namespace bench::multiway {

static inline int phj_div_up(int value, int divisor)
{
    return (value + divisor - 1) / divisor;
}

static inline int phj_sample_bits(std::size_t count, std::size_t target)
{
    int bits = 0;
    while (bits < 30 && (count >> bits) > target) ++bits;
    return bits;
}

template <int BLOCK, typename MapInsertRef>
__global__ void phj_build_sample_counts_kernel(
    MapInsertRef map_ref,
    const int* __restrict__ keys, std::size_t count,
    std::uint32_t sample_mask)
{
    cuco::default_hash_function<int> hasher{};
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * BLOCK;
    while (index < count) {
        const int key = keys[index];
        if ((static_cast<std::uint32_t>(hasher(key)) & sample_mask) == 0u) {
            auto result = map_ref.insert_and_find(cuco::pair<int, std::uint32_t>{key, 1u});
            if (!result.second) {
                auto value = cuda::atomic_ref<std::uint32_t>{result.first->second};
                value.fetch_add(1u, cuda::memory_order_relaxed);
            }
        }
        index += stride;
    }
}

template <int BLOCK, typename MapFindRef>
__global__ void phj_probe_sample_counts_kernel(
    MapFindRef map_ref,
    const int* __restrict__ keys, std::size_t count,
    std::uint32_t sample_mask,
    unsigned long long* total)
{
    using BlockReduce = cub::BlockReduce<unsigned long long, BLOCK>;
    __shared__ typename BlockReduce::TempStorage storage;
    cuco::default_hash_function<int> hasher{};

    std::size_t index = static_cast<std::size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * BLOCK;
    unsigned long long local = 0;
    while (index < count) {
        const int key = keys[index];
        if ((static_cast<std::uint32_t>(hasher(key)) & sample_mask) == 0u) {
            const auto found = map_ref.find(key);
            if (found != map_ref.end()) local += found->second;
        }
        index += stride;
    }
    const unsigned long long block_total = BlockReduce(storage).Sum(local);
    if (threadIdx.x == 0) atomicAdd(total, block_total);
}

template <int BLOCK, typename MapInsertRef>
__global__ void phj_build_prefix_counts_kernel(MapInsertRef map_ref, const int* __restrict__ keys, std::size_t count)
{
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * BLOCK;
    while (index < count) {
        const int key = keys[index];
        auto result = map_ref.insert_and_find(cuco::pair<int, std::uint32_t>{key, 1u});
        if (!result.second) {
            auto value = cuda::atomic_ref<std::uint32_t>{result.first->second};
            value.fetch_add(1u, cuda::memory_order_relaxed);
        }
        index += stride;
    }
}

template <int BLOCK, typename MapFindRef>
__global__ void phj_probe_prefix_counts_kernel(
    MapFindRef map_ref,
    const int* __restrict__ keys, std::size_t count,
    unsigned long long* total)
{
    using BlockReduce = cub::BlockReduce<unsigned long long, BLOCK>;
    __shared__ typename BlockReduce::TempStorage storage;
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * BLOCK;
    unsigned long long local = 0;
    while (index < count) {
        const int key = keys[index];
        const auto found = map_ref.find(key);
        if (found != map_ref.end()) local += found->second;
        index += stride;
    }
    const unsigned long long block_total = BlockReduce(storage).Sum(local);
    if (threadIdx.x == 0) atomicAdd(total, block_total);
}

static inline unsigned long long phj_run_sample_once(
    const int* build_keys, std::size_t build_count,
    const int* probe_keys, std::size_t probe_count,
    int sample_bits,
    cudaStream_t stream)
{
    const std::uint32_t sample_mask = (sample_bits == 0) ? 0u : ((1u << sample_bits) - 1u);
    const std::size_t sample_rate = static_cast<std::size_t>(1u) << sample_bits;
    const std::size_t sampled_rows = (build_count + sample_rate - 1) / sample_rate;
    const std::size_t capacity = std::max<std::size_t>(
        static_cast<std::size_t>(std::ceil(static_cast<double>(sampled_rows) / 0.5)), 1);

    constexpr int empty_key = std::numeric_limits<int>::min();
    constexpr std::uint32_t empty_value = static_cast<std::uint32_t>(-1);
    using Probing = cuco::linear_probing<1, cuco::default_hash_function<int>>;
    cuco::static_map map{
        capacity,
        cuco::empty_key{empty_key},
        cuco::empty_value{empty_value},
        cuda::std::equal_to<int>{},
        Probing{}};

    auto insert_ref = map.ref(cuco::insert_and_find);
    auto find_ref = map.ref(cuco::find);
    unsigned long long* d_total = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_total, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMemsetAsync(d_total, 0, sizeof(unsigned long long), stream));

    constexpr int block = 256;
    const int build_grid = std::min(phj_div_up(static_cast<int>(build_count), block), 65535);
    const int probe_grid = std::min(phj_div_up(static_cast<int>(probe_count), block), 65535);
    phj_build_sample_counts_kernel<block><<<build_grid, block, 0, stream>>>(
        insert_ref, build_keys, build_count, sample_mask);
    phj_probe_sample_counts_kernel<block><<<probe_grid, block, 0, stream>>>(
        find_ref, probe_keys, probe_count, sample_mask, d_total);
    CHECK_CUDA(cudaGetLastError());

    unsigned long long total = 0;
    CHECK_CUDA(cudaMemcpyAsync(&total, d_total, sizeof(total), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFreeAsync(d_total, stream));
    return (sample_bits == 0) ? total : (total << sample_bits);
}

static inline unsigned long long phj_prefix_fallback(
    const int* build_keys, std::size_t build_count,
    const int* probe_keys, std::size_t probe_count,
    cudaStream_t stream)
{
    constexpr std::size_t prefix_limit = 8192;
    const std::size_t count = std::min(prefix_limit, std::min(build_count, probe_count));
    if (count == 0) return 0;
    const std::size_t capacity = std::max<std::size_t>(
        static_cast<std::size_t>(std::ceil(static_cast<double>(count) / 0.5)), 1);

    constexpr int empty_key = std::numeric_limits<int>::min();
    constexpr std::uint32_t empty_value = static_cast<std::uint32_t>(-1);
    using Probing = cuco::linear_probing<1, cuco::default_hash_function<int>>;
    cuco::static_map map{
        capacity,
        cuco::empty_key{empty_key},
        cuco::empty_value{empty_value},
        cuda::std::equal_to<int>{},
        Probing{}};
    auto insert_ref = map.ref(cuco::insert_and_find);
    auto find_ref = map.ref(cuco::find);

    unsigned long long* d_total = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_total, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMemsetAsync(d_total, 0, sizeof(unsigned long long), stream));
    constexpr int block = 256;
    const int grid = std::min(phj_div_up(static_cast<int>(count), block), 65535);
    phj_build_prefix_counts_kernel<block><<<grid, block, 0, stream>>>(insert_ref, build_keys, count);
    phj_probe_prefix_counts_kernel<block><<<grid, block, 0, stream>>>(find_ref, probe_keys, count, d_total);
    CHECK_CUDA(cudaGetLastError());

    unsigned long long total = 0;
    CHECK_CUDA(cudaMemcpyAsync(&total, d_total, sizeof(total), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFreeAsync(d_total, stream));
    if (total == 0) return 0;
    const double scaled =
        static_cast<double>(total) *
        (static_cast<double>(build_count) / count) *
        (static_cast<double>(probe_count) / count);
    return static_cast<unsigned long long>(std::ceil(std::max(0.0, scaled)));
}

static inline unsigned long long phj_estimate_join_size(
    const int* build_keys, std::size_t build_count,
    const int* probe_keys, std::size_t probe_count,
    cudaStream_t stream)
{
    constexpr std::size_t target_sample_size = 1u << 17;
    constexpr int retries = 3;
    int bits = phj_sample_bits(build_count, target_sample_size);
    for (int attempt = 0; attempt <= retries && bits >= 0; ++attempt, --bits) {
        const unsigned long long estimate = phj_run_sample_once(
            build_keys, build_count, probe_keys, probe_count, bits, stream);
        if (estimate != 0) return estimate;
    }
    return phj_prefix_fallback(build_keys, build_count, probe_keys, probe_count, stream);
}

struct PHJStageTiming {
    double estimate_ms = 0.0;
    double join_ms = 0.0;
    double dedup_ms = 0.0;
    double output_count_d2h_ms = 0.0;
    double excluded_wall_ms = 0.0;
    double discarded_first_attempt_ms = 0.0;
    double discarded_first_execution_ms = 0.0;
    double discarded_first_count_d2h_ms = 0.0;
    double retry_execution_ms = 0.0;
    std::size_t raw_count = 0;
    std::size_t initial_capacity = 0;
    std::size_t retry_capacity = 0;
    bool retry_occurred = false;
};

static inline DeviceRelation run_phj_stage(
    const DeviceRelation& left, const DeviceRelation& right,
    bool deduplicate,
    PHJStageTiming& timing,
    cudaStream_t stream)
{
    DeviceRelation output;
    output.left_domain = left.left_domain;
    output.right_domain = right.right_domain;
    output.name = left.name + " x " + right.name;
    if (left.size == 0 || right.size == 0) return output;

    // Match the original PHJ-TR calling convention: R is the smaller shared-memory build relation and S is the larger probe relation.
    // On equal sizes, retain the logical left relation as R.
    const bool build_from_right = right.size < left.size;
    const int* build_key = build_from_right ? right.d_left : left.d_right;
    const int* probe_key = build_from_right ? left.d_right : right.d_left;
    const std::size_t build_count = build_from_right ? right.size : left.size;
    const std::size_t probe_count = build_from_right ? left.size : right.size;

    SyncTimer estimate_timer(stream);
    const unsigned long long estimate = phj_estimate_join_size(build_key, build_count, probe_key, probe_count, stream);
    std::size_t capacity = static_cast<std::size_t>(std::ceil(static_cast<double>(estimate) * 1.3)) + 4096;
    capacity = std::max<std::size_t>(capacity, 1);
    if (capacity > static_cast<std::size_t>(INT_MAX)) {
        throw std::runtime_error("PHJ-TR materialized output exceeds its int32 capacity limit");
    }
    CHECK_CUDA(cudaMallocAsync(&output.d_left, sizeof(int) * capacity, stream));
    CHECK_CUDA(cudaMallocAsync(&output.d_right, sizeof(int) * capacity, stream));
    timing.initial_capacity = capacity;
    timing.estimate_ms = estimate_timer.stop();

    auto execute_once = [&](std::size_t output_capacity) {
        if (!build_from_right) {
            return baselines::phj_tr::join_project_xz(
                reinterpret_cast<const std::int32_t*>(left.d_right),
                reinterpret_cast<const std::int32_t*>(left.d_left),
                checked_tuple_count(left.size, left.name),
                reinterpret_cast<const std::int32_t*>(right.d_left),
                reinterpret_cast<const std::int32_t*>(right.d_right),
                checked_tuple_count(right.size, right.name),
                reinterpret_cast<std::int32_t*>(output.d_left),
                reinterpret_cast<std::int32_t*>(output.d_right),
                output_capacity,
                stream,
                true);
        }
        return baselines::phj_tr::join_project_xz(
            reinterpret_cast<const std::int32_t*>(right.d_left),
            reinterpret_cast<const std::int32_t*>(right.d_right),
            checked_tuple_count(right.size, right.name),
            reinterpret_cast<const std::int32_t*>(left.d_right),
            reinterpret_cast<const std::int32_t*>(left.d_left),
            checked_tuple_count(left.size, left.name),
            reinterpret_cast<std::int32_t*>(output.d_right),
            reinterpret_cast<std::int32_t*>(output.d_left),
            output_capacity,
            stream,
            true);
    };

    SyncTimer first_attempt_timer(stream);
    baselines::phj_tr::JoinResult result = execute_once(capacity);
    const double first_attempt_ms = first_attempt_timer.stop();
    if (result.overflow != 0) {
        timing.retry_occurred = true;
        timing.discarded_first_attempt_ms = first_attempt_ms;
        timing.discarded_first_count_d2h_ms = result.output_count_d2h_ms;
        timing.discarded_first_execution_ms = std::max(0.0, first_attempt_ms - result.output_count_d2h_ms);
        timing.excluded_wall_ms += first_attempt_ms;

        SyncTimer retry_timer(stream);
        output.free_async(stream);
        capacity = std::max<std::size_t>(result.out_count, 1);
        if (capacity > static_cast<std::size_t>(INT_MAX)) {
            throw std::runtime_error("PHJ-TR retry output exceeds its int32 capacity limit");
        }
        CHECK_CUDA(cudaMallocAsync(&output.d_left, sizeof(int) * capacity, stream));
        CHECK_CUDA(cudaMallocAsync(&output.d_right, sizeof(int) * capacity, stream));
        timing.retry_capacity = capacity;
        result = execute_once(capacity);
        if (result.overflow != 0) {
            throw std::runtime_error("PHJ-TR output overflow persisted after exact-size retry");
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

    if (deduplicate && output.size > 0) {
        SyncTimer dedup_timer(stream);
        deduplicate_relation_in_place(output, stream);
        timing.dedup_ms = dedup_timer.stop();
    }
    return output;
}

enum class PHJDedupPolicy {
    Immediate,
    FinalOnly,
};

template <PHJDedupPolicy DedupPolicy>
class PHJExecutor {
public:
    explicit PHJExecutor(cudaStream_t stream) : stream_(stream) {}

    DeviceRelation execute(
        const DeviceRelation& left, const DeviceRelation& right,
        StageMetrics& metrics,
        bool is_final)
    {
        metrics.nx = left.left_domain;
        metrics.ny = left.right_domain;
        metrics.nz = right.right_domain;
        metrics.nnz_left = left.size;
        metrics.nnz_right = right.size;

        const bool deduplicate =
            DedupPolicy == PHJDedupPolicy::Immediate ||
            (DedupPolicy == PHJDedupPolicy::FinalOnly && is_final);
        PHJStageTiming timing;
        DeviceRelation output = run_phj_stage(left, right, deduplicate, timing, stream_);
        metrics.mapping_ms = timing.estimate_ms;
        metrics.execution_ms = timing.join_ms;
        metrics.materialization_ms = timing.dedup_ms;
        metrics.output_count_d2h_ms = timing.output_count_d2h_ms;
        metrics.excluded_wall_ms = timing.excluded_wall_ms;
        metrics.phj_retry_occurred = timing.retry_occurred;
        metrics.phj_initial_capacity = timing.initial_capacity;
        metrics.phj_retry_capacity = timing.retry_capacity;
        metrics.phj_discarded_first_attempt_ms = timing.discarded_first_attempt_ms;
        metrics.phj_discarded_first_execution_ms = timing.discarded_first_execution_ms;
        metrics.phj_discarded_first_count_d2h_ms = timing.discarded_first_count_d2h_ms;
        metrics.phj_retry_execution_ms = timing.retry_execution_ms;
        metrics.outJ_exact = timing.raw_count;
        metrics.has_outJ_exact = true;
        if (DedupPolicy == PHJDedupPolicy::Immediate) {
            metrics.selected_strategy = "PHJ-TR+immediate-dedup";
        } else {
            metrics.selected_strategy = deduplicate
                ? "PHJ-TR+final-dedup"
                : "PHJ-TR+deferred-dedup";
        }
        return output;
    }

    void finish() {}

private:
    cudaStream_t stream_;
};

}  // namespace bench::multiway
