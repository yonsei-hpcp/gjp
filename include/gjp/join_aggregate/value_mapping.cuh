#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <cub/cub.cuh>
#include <cuco/probing_scheme.cuh>
#include <cuco/static_map.cuh>
#include <cuda/std/functional>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>

#include <gjp/join_aggregate/selector.cuh>
#include <gjp/common/cuda_utils.cuh>

// Value-bearing SUM Join-Aggregate mapping.
// The SUM(R.v * S.v) aggregate reduces duplicate structural cells to {value_sum, multiplicity}.
namespace gjp::join_aggregate {

struct ValueCSRSelectResult {
    BagCSRSelectResult structure;
    std::int64_t* d_r_value = nullptr;
    std::int64_t* d_s_value = nullptr;
    std::uint64_t max_abs_r_input = 0;
    std::uint64_t max_abs_s_input = 0;

    void free_all_async(cudaStream_t stream)
    {
        if (d_r_value != nullptr) CHECK_CUDA(cudaFreeAsync(d_r_value, stream));
        if (d_s_value != nullptr) CHECK_CUDA(cudaFreeAsync(d_s_value, stream));
        d_r_value = nullptr;
        d_s_value = nullptr;
        structure.free_all_async(stream);
    }
};

namespace value_mapping_detail {

struct ValueCellState {
    std::int64_t value_sum;
    std::uint32_t multiplicity;
};

static_assert(sizeof(ValueCellState) == 16, "value CSR reduction state layout changed unexpectedly");

struct AddValueCellState {
    __host__ __device__ ValueCellState operator()(const ValueCellState& lhs, const ValueCellState& rhs) const {
        return ValueCellState{
            lhs.value_sum + rhs.value_sum,
            static_cast<std::uint32_t>(lhs.multiplicity + rhs.multiplicity)};
    }
};

static inline int reduce_sorted_value_cells(
    const std::uint64_t* sorted_keys, const ValueCellState* sorted_states,
    int count,
    std::uint64_t* unique_keys, ValueCellState* unique_states,
    cudaStream_t stream)
{
    int* d_num_runs = nullptr;
    void* temporary = nullptr;
    std::size_t temporary_bytes = 0;
    CHECK_CUDA(cudaMallocAsync(&d_num_runs, sizeof(int), stream));
    CHECK_CUDA(cub::DeviceReduce::ReduceByKey(
        nullptr, temporary_bytes,
        sorted_keys, unique_keys,
        sorted_states, unique_states,
        d_num_runs, AddValueCellState{}, count, stream));
    if (temporary_bytes > 0) {
        CHECK_CUDA(cudaMallocAsync(&temporary, temporary_bytes, stream));
    }
    CHECK_CUDA(cub::DeviceReduce::ReduceByKey(
        temporary, temporary_bytes,
        sorted_keys, unique_keys,
        sorted_states, unique_states,
        d_num_runs, AddValueCellState{}, count, stream));
    int unique_count = 0;
    CHECK_CUDA(cudaMemcpyAsync(&unique_count, d_num_runs, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (temporary != nullptr) CHECK_CUDA(cudaFreeAsync(temporary, stream));
    CHECK_CUDA(cudaFreeAsync(d_num_runs, stream));
    return unique_count;
}

struct SortPayload {
    int other;
    std::int32_t value;
};

static_assert(sizeof(SortPayload) == 8, "stable-sort payload must remain 8 bytes");

__global__ void make_sort_payloads(
    const int* __restrict__ other, const std::int32_t* __restrict__ values, int count,
    SortPayload* __restrict__ payloads)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) payloads[i] = SortPayload{other[i], values[i]};
}

__global__ void mark_int_heads(const int* __restrict__ keys, int count, int* __restrict__ heads)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    heads[i] = i == 0 || keys[i] != keys[i - 1] ? 1 : 0;
}

__global__ void fill_unique_int_keys(
    const int* __restrict__ keys,
    const int* __restrict__ heads, const int* __restrict__ ids_plus_one,
    int count,
    int* __restrict__ unique_values)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count || heads[i] == 0) return;
    unique_values[ids_plus_one[i] - 1] = keys[i];
}

__global__ void make_second_sort_inputs(
    const SortPayload* __restrict__ first_sorted,
    const int* __restrict__ mapped_ids_plus_one,
    int count,
    int* __restrict__ second_keys, SortPayload* __restrict__ second_payloads)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    second_keys[i] = first_sorted[i].other;
    second_payloads[i] = SortPayload{
        mapped_ids_plus_one[i] - 1, first_sorted[i].value};
}

__global__ void pack_mapped_pair_states(
    const int* __restrict__ outer_ids_plus_one,
    const SortPayload* __restrict__ sorted_payloads,
    int count,
    std::uint64_t* __restrict__ pair_keys, ValueCellState* __restrict__ states)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    const std::uint32_t outer_id = static_cast<std::uint32_t>(outer_ids_plus_one[i] - 1);
    const std::uint32_t inner_id = static_cast<std::uint32_t>(sorted_payloads[i].other);
    pair_keys[i] = (static_cast<std::uint64_t>(outer_id) << 32) | inner_id;
    states[i] = ValueCellState{sorted_payloads[i].value, 1u};
}

__global__ void pack_existing_outer_pair_states(
    const int* __restrict__ outer_ids,
    const SortPayload* __restrict__ sorted_payloads,
    int count,
    std::uint64_t* __restrict__ pair_keys, ValueCellState* __restrict__ states)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    const std::uint32_t outer_id = static_cast<std::uint32_t>(outer_ids[i]);
    const std::uint32_t inner_id = static_cast<std::uint32_t>(sorted_payloads[i].other);
    pair_keys[i] = (static_cast<std::uint64_t>(outer_id) << 32) | inner_id;
    states[i] = ValueCellState{sorted_payloads[i].value, 1u};
}

__global__ void fill_id2v_from_heads(
    const int* __restrict__ sorted_keys,
    const int* __restrict__ heads, const int* __restrict__ ids_plus_one,
    int count,
    int* __restrict__ id2v)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count && heads[i] != 0) {
        id2v[ids_plus_one[i] - 1] = sorted_keys[i];
    }
}

__global__ void fill_r_value_csr(
    const std::uint64_t* __restrict__ x_yid_keys, const ValueCellState* __restrict__ states,
    int count,
    int* __restrict__ col_idx, std::uint32_t* __restrict__ multiplicity,
    std::int64_t* __restrict__ output_values,
    int* __restrict__ row_counts,
    int* __restrict__ degree_r_y,
    unsigned long long* __restrict__ multiplicity_r_y,
    unsigned int* __restrict__ max_multiplicity)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    std::uint32_t local_max = 0;
    if (i < count) {
        const int xid = static_cast<int>(static_cast<std::uint32_t>(x_yid_keys[i] >> 32));
        col_idx[i] = static_cast<int>(static_cast<std::uint32_t>(x_yid_keys[i]));
        multiplicity[i] = states[i].multiplicity;
        output_values[i] = states[i].value_sum;
        atomicAdd(&row_counts[xid], 1);
        atomicAdd(&degree_r_y[col_idx[i]], 1);
        atomicAdd(&multiplicity_r_y[col_idx[i]], static_cast<unsigned long long>(states[i].multiplicity));
        local_max = states[i].multiplicity;
    }
    using BlockReduce = cub::BlockReduce<std::uint32_t, 256>;
    __shared__ typename BlockReduce::TempStorage temp;
    const std::uint32_t block_max = BlockReduce(temp).Reduce(local_max, cub::Max());
    if (threadIdx.x == 0) atomicMax(max_multiplicity, block_max);
}

__global__ void make_sequence_value(int* output, int count)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) output[i] = i;
}

template <typename MapFindRef>
__global__ void probe_y_dictionary(
    const int* __restrict__ raw_y, int count,
    MapFindRef map,
    int* __restrict__ mapped_y,
    int* __restrict__ flags)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    const auto entry = map.find(raw_y[i]);
    const bool found = entry != map.end();
    mapped_y[i] = found ? entry->second : -1;
    flags[i] = found ? 1 : 0;
}

static inline std::size_t value_mapping_next_power_of_two(std::size_t value)
{
    std::size_t result = 1;
    while (result < value) result <<= 1;
    return result;
}

__global__ void gather_semijoined_value_s(
    const int* __restrict__ selected_indices, int selected_count,
    const int* __restrict__ mapped_y,
    const int* __restrict__ raw_z, const std::int32_t* __restrict__ raw_value,
    int* __restrict__ output_y, int* __restrict__ output_z, std::int32_t* __restrict__ output_value)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= selected_count) return;
    const int source = selected_indices[i];
    output_y[i] = mapped_y[source];
    output_z[i] = raw_z[source];
    output_value[i] = raw_value[source];
}

__global__ void fill_s_value_csr(
    const std::uint64_t* __restrict__ y_zid_keys, const ValueCellState* __restrict__ states,
    int count,
    int* __restrict__ col_idx, std::uint32_t* __restrict__ multiplicity,
    std::int64_t* __restrict__ output_values,
    int* __restrict__ row_counts,
    unsigned long long* __restrict__ multiplicity_s_y,
    unsigned int* __restrict__ max_multiplicity)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    std::uint32_t local_max = 0;
    if (i < count) {
        const int yid = static_cast<int>(static_cast<std::uint32_t>(y_zid_keys[i] >> 32));
        col_idx[i] = static_cast<int>(static_cast<std::uint32_t>(y_zid_keys[i]));
        multiplicity[i] = states[i].multiplicity;
        output_values[i] = states[i].value_sum;
        atomicAdd(&row_counts[yid], 1);
        atomicAdd(&multiplicity_s_y[yid], static_cast<unsigned long long>(states[i].multiplicity));
        local_max = states[i].multiplicity;
    }
    using BlockReduce = cub::BlockReduce<std::uint32_t, 256>;
    __shared__ typename BlockReduce::TempStorage temp;
    const std::uint32_t block_max = BlockReduce(temp).Reduce(local_max, cub::Max());
    if (threadIdx.x == 0) atomicMax(max_multiplicity, block_max);
}

template <typename Value>
static inline void sort_pairs_i32(
    const int* input_keys, int* output_keys,
    const Value* input_values, Value* output_values,
    int count,
    cudaStream_t stream)
{
    void* temporary = nullptr;
    std::size_t temporary_bytes = 0;
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
        nullptr, temporary_bytes,
        input_keys, output_keys, input_values, output_values,
        count, 0, 32, stream));
    if (temporary_bytes > 0) {
        CHECK_CUDA(cudaMallocAsync(&temporary, temporary_bytes, stream));
    }
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
        temporary, temporary_bytes,
        input_keys, output_keys, input_values, output_values,
        count, 0, 32, stream));
    if (temporary != nullptr) CHECK_CUDA(cudaFreeAsync(temporary, stream));
}

struct RValueBuildResult {
    BagCSRMat matrix;
    std::int64_t* d_value = nullptr;
    int* d_id2v_x = nullptr;
    int* d_y_unique = nullptr;
    int* d_degree_y = nullptr;
    unsigned long long* d_multiplicity_y = nullptr;
    unsigned int* d_max_multiplicity = nullptr;
    int ny = 0;
};

static inline RValueBuildResult build_r_value_csr(
    const int* d_x, const int* d_y, const std::int32_t* d_value, int count,
    cudaStream_t stream)
{
    RValueBuildResult result;
    if (count <= 0) return result;
    constexpr int block = 256;
    const int grid = div_up(count, block);

    SortPayload* d_y_payload = nullptr;
    SortPayload* d_y_payload_sorted = nullptr;
    int* d_y_sorted = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_y_payload, sizeof(SortPayload) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_y_payload_sorted, sizeof(SortPayload) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_y_sorted, sizeof(int) * count, stream));
    make_sort_payloads<<<grid, block, 0, stream>>>(d_x, d_value, count, d_y_payload);
    sort_pairs_i32(d_y, d_y_sorted, d_y_payload, d_y_payload_sorted, count, stream);

    int* d_y_heads = nullptr;
    int* d_yids_plus_one = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_y_heads, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_yids_plus_one, sizeof(int) * count, stream));
    mark_int_heads<<<grid, block, 0, stream>>>(d_y_sorted, count, d_y_heads);
    detail::inclusive_sum_int(d_y_heads, d_yids_plus_one, count, stream);
    CHECK_CUDA(cudaMemcpyAsync(&result.ny, d_yids_plus_one + count - 1, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMallocAsync(&result.d_y_unique, sizeof(int) * result.ny, stream));
    fill_unique_int_keys<<<grid, block, 0, stream>>>(d_y_sorted, d_y_heads, d_yids_plus_one, count, result.d_y_unique);

    int* d_x_by_y = nullptr;
    int* d_x_sorted = nullptr;
    SortPayload* d_yid_payload = nullptr;
    SortPayload* d_yid_payload_sorted = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_x_by_y, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_x_sorted, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_yid_payload, sizeof(SortPayload) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_yid_payload_sorted, sizeof(SortPayload) * count, stream));
    make_second_sort_inputs<<<grid, block, 0, stream>>>(
        d_y_payload_sorted, d_yids_plus_one, count,
        d_x_by_y, d_yid_payload);
    sort_pairs_i32(d_x_by_y, d_x_sorted, d_yid_payload, d_yid_payload_sorted, count, stream);

    int* d_x_heads = nullptr;
    int* d_xids_plus_one = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_x_heads, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_xids_plus_one, sizeof(int) * count, stream));
    mark_int_heads<<<grid, block, 0, stream>>>(d_x_sorted, count, d_x_heads);
    detail::inclusive_sum_int(d_x_heads, d_xids_plus_one, count, stream);
    int nx = 0;
    CHECK_CUDA(cudaMemcpyAsync(&nx, d_xids_plus_one + count - 1, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMallocAsync(&result.d_id2v_x, sizeof(int) * nx, stream));
    fill_id2v_from_heads<<<grid, block, 0, stream>>>(d_x_sorted, d_x_heads, d_xids_plus_one, count, result.d_id2v_x);

    std::uint64_t* d_pair_keys = nullptr;
    ValueCellState* d_sorted_states = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_pair_keys, sizeof(std::uint64_t) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_sorted_states, sizeof(ValueCellState) * count, stream));
    pack_mapped_pair_states<<<grid, block, 0, stream>>>(
        d_xids_plus_one, d_yid_payload_sorted, count,
        d_pair_keys, d_sorted_states);
    CHECK_CUDA(cudaGetLastError());

    std::uint64_t* d_final_keys = nullptr;
    ValueCellState* d_final_states = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_final_keys, sizeof(std::uint64_t) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_final_states, sizeof(ValueCellState) * count, stream));
    const int final_count = reduce_sorted_value_cells(
        d_pair_keys, d_sorted_states, count,
        d_final_keys, d_final_states, stream);
    const int final_grid = div_up(final_count, block);

    result.matrix.nrow = nx;
    result.matrix.ncol = result.ny;
    result.matrix.nnz = static_cast<std::uint32_t>(final_count);
    CHECK_CUDA(cudaMallocAsync(&result.matrix.d_row_ptr, sizeof(int) * (nx + 1), stream));
    CHECK_CUDA(cudaMemsetAsync(result.matrix.d_row_ptr, 0, sizeof(int) * (nx + 1), stream));
    CHECK_CUDA(cudaMallocAsync(&result.matrix.d_col_idx, sizeof(int) * final_count, stream));
    CHECK_CUDA(cudaMallocAsync(&result.matrix.d_multiplicity, sizeof(std::uint32_t) * final_count, stream));
    CHECK_CUDA(cudaMallocAsync(&result.d_value, sizeof(std::int64_t) * final_count, stream));
    CHECK_CUDA(cudaMallocAsync(&result.d_degree_y, sizeof(int) * result.ny, stream));
    CHECK_CUDA(cudaMallocAsync(&result.d_multiplicity_y, sizeof(unsigned long long) * result.ny, stream));
    CHECK_CUDA(cudaMemsetAsync(result.d_degree_y, 0, sizeof(int) * result.ny, stream));
    CHECK_CUDA(cudaMemsetAsync(result.d_multiplicity_y, 0, sizeof(unsigned long long) * result.ny, stream));
    CHECK_CUDA(cudaMallocAsync(&result.d_max_multiplicity, sizeof(unsigned int), stream));
    CHECK_CUDA(cudaMemsetAsync(result.d_max_multiplicity, 0, sizeof(unsigned int), stream));
    int* d_row_counts = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_row_counts, sizeof(int) * nx, stream));
    CHECK_CUDA(cudaMemsetAsync(d_row_counts, 0, sizeof(int) * nx, stream));
    fill_r_value_csr<<<final_grid, block, 0, stream>>>(
        d_final_keys, d_final_states, final_count,
        result.matrix.d_col_idx, result.matrix.d_multiplicity, result.d_value,
        d_row_counts,
        result.d_degree_y,
        result.d_multiplicity_y,
        result.d_max_multiplicity);
    detail::inclusive_sum_int(d_row_counts, result.matrix.d_row_ptr + 1, nx, stream);

    CHECK_CUDA(cudaFreeAsync(d_y_payload, stream));
    CHECK_CUDA(cudaFreeAsync(d_y_payload_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_y_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_y_heads, stream));
    CHECK_CUDA(cudaFreeAsync(d_yids_plus_one, stream));
    CHECK_CUDA(cudaFreeAsync(d_x_by_y, stream));
    CHECK_CUDA(cudaFreeAsync(d_x_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_yid_payload, stream));
    CHECK_CUDA(cudaFreeAsync(d_yid_payload_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_pair_keys, stream));
    CHECK_CUDA(cudaFreeAsync(d_sorted_states, stream));
    CHECK_CUDA(cudaFreeAsync(d_final_keys, stream));
    CHECK_CUDA(cudaFreeAsync(d_final_states, stream));
    CHECK_CUDA(cudaFreeAsync(d_x_heads, stream));
    CHECK_CUDA(cudaFreeAsync(d_xids_plus_one, stream));
    CHECK_CUDA(cudaFreeAsync(d_row_counts, stream));
    return result;
}

struct SemijoinValueSResult {
    int* d_yid = nullptr;
    int* d_z = nullptr;
    std::int32_t* d_value = nullptr;
    int count = 0;
};

static inline SemijoinValueSResult semijoin_value_s(
    const int* d_y, const int* d_z, const std::int32_t* d_value, int count,
    const int* d_y_dictionary, int ny,
    cudaStream_t stream)
{
    SemijoinValueSResult result;
    if (count <= 0 || ny <= 0) return result;
    constexpr int block = 256;
    const int grid = div_up(count, block);

    constexpr int empty_key = -1;
    constexpr int empty_value = -1;
    const std::size_t capacity = value_mapping_next_power_of_two(static_cast<std::size_t>(ny) * 2u);
    cuco::static_map y_map{
        capacity,
        cuco::empty_key{empty_key},
        cuco::empty_value{empty_value},
        cuda::std::equal_to<int>{},
        cuco::linear_probing<1, cuco::default_hash_function<int>>{},
        {}, {}, {}, stream};
    int* d_dictionary_ids = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_dictionary_ids, sizeof(int) * ny, stream));
    make_sequence_value<<<div_up(ny, block), block, 0, stream>>>(d_dictionary_ids, ny);
    const auto dictionary_pairs = thrust::make_zip_iterator(thrust::make_tuple(d_y_dictionary, d_dictionary_ids));
    y_map.insert(dictionary_pairs, dictionary_pairs + ny, stream);

    int* d_mapped_y = nullptr;
    int* d_flags = nullptr;
    int* d_indices = nullptr;
    int* d_selected = nullptr;
    int* d_selected_count = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_mapped_y, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_flags, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_indices, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_selected, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_selected_count, sizeof(int), stream));
    probe_y_dictionary<<<grid, block, 0, stream>>>(d_y, count, y_map.ref(cuco::find), d_mapped_y, d_flags);
    CHECK_CUDA(cudaGetLastError());
    make_sequence_value<<<grid, block, 0, stream>>>(d_indices, count);

    void* temporary = nullptr;
    std::size_t temporary_bytes = 0;
    CHECK_CUDA(cub::DeviceSelect::Flagged(
        nullptr, temporary_bytes,
        d_indices, d_flags, d_selected, d_selected_count,
        count, stream));
    if (temporary_bytes > 0) {
        CHECK_CUDA(cudaMallocAsync(&temporary, temporary_bytes, stream));
    }
    CHECK_CUDA(cub::DeviceSelect::Flagged(
        temporary, temporary_bytes,
        d_indices, d_flags, d_selected, d_selected_count,
        count, stream));
    CHECK_CUDA(cudaMemcpyAsync(&result.count, d_selected_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (result.count > 0) {
        CHECK_CUDA(cudaMallocAsync(&result.d_yid, sizeof(int) * result.count, stream));
        CHECK_CUDA(cudaMallocAsync(&result.d_z, sizeof(int) * result.count, stream));
        CHECK_CUDA(cudaMallocAsync(&result.d_value, sizeof(std::int32_t) * result.count, stream));
        gather_semijoined_value_s
            <<<div_up(result.count, block), block, 0, stream>>>(
                d_selected, result.count,
                d_mapped_y, d_z, d_value,
                result.d_yid, result.d_z, result.d_value);
    }
    if (temporary != nullptr) CHECK_CUDA(cudaFreeAsync(temporary, stream));
    CHECK_CUDA(cudaFreeAsync(d_dictionary_ids, stream));
    CHECK_CUDA(cudaFreeAsync(d_mapped_y, stream));
    CHECK_CUDA(cudaFreeAsync(d_flags, stream));
    CHECK_CUDA(cudaFreeAsync(d_indices, stream));
    CHECK_CUDA(cudaFreeAsync(d_selected, stream));
    CHECK_CUDA(cudaFreeAsync(d_selected_count, stream));
    return result;
}

struct SValueBuildResult {
    BagCSRMat matrix;
    std::int64_t* d_value = nullptr;
    int* d_id2v_z = nullptr;
    int* d_degree_y = nullptr;
    unsigned long long* d_multiplicity_y = nullptr;
    unsigned int* d_max_multiplicity = nullptr;
};

static inline SValueBuildResult build_s_value_csr(
    const int* d_yid, const int* d_raw_z, const std::int32_t* d_value, int count,
    int ny,
    cudaStream_t stream)
{
    SValueBuildResult result;
    result.matrix.nrow = ny;
    if (count <= 0) {
        CHECK_CUDA(cudaMallocAsync(&result.matrix.d_row_ptr, sizeof(int) * (ny + 1), stream));
        CHECK_CUDA(cudaMemsetAsync(result.matrix.d_row_ptr, 0, sizeof(int) * (ny + 1), stream));
        return result;
    }
    constexpr int block = 256;
    const int grid = div_up(count, block);

    SortPayload* d_z_payload = nullptr;
    SortPayload* d_z_payload_sorted = nullptr;
    int* d_z_sorted = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_z_payload, sizeof(SortPayload) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_z_payload_sorted, sizeof(SortPayload) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_z_sorted, sizeof(int) * count, stream));
    make_sort_payloads<<<grid, block, 0, stream>>>(d_yid, d_value, count, d_z_payload);
    sort_pairs_i32(d_raw_z, d_z_sorted, d_z_payload, d_z_payload_sorted, count, stream);

    int* d_z_heads = nullptr;
    int* d_zids_plus_one = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_z_heads, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_zids_plus_one, sizeof(int) * count, stream));
    mark_int_heads<<<grid, block, 0, stream>>>(d_z_sorted, count, d_z_heads);
    detail::inclusive_sum_int(d_z_heads, d_zids_plus_one, count, stream);
    int nz = 0;
    CHECK_CUDA(cudaMemcpyAsync(&nz, d_zids_plus_one + count - 1, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    result.matrix.ncol = nz;
    CHECK_CUDA(cudaMallocAsync(&result.d_id2v_z, sizeof(int) * nz, stream));
    fill_unique_int_keys<<<grid, block, 0, stream>>>(d_z_sorted, d_z_heads, d_zids_plus_one, count, result.d_id2v_z);

    int* d_y_by_z = nullptr;
    int* d_y_sorted = nullptr;
    SortPayload* d_zid_payload = nullptr;
    SortPayload* d_zid_payload_sorted = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_y_by_z, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_y_sorted, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_zid_payload, sizeof(SortPayload) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_zid_payload_sorted, sizeof(SortPayload) * count, stream));
    make_second_sort_inputs<<<grid, block, 0, stream>>>(
        d_z_payload_sorted, d_zids_plus_one, count,
        d_y_by_z, d_zid_payload);
    sort_pairs_i32(d_y_by_z, d_y_sorted, d_zid_payload, d_zid_payload_sorted, count, stream);

    std::uint64_t* d_y_zid_keys = nullptr;
    ValueCellState* d_sorted_states = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_y_zid_keys, sizeof(std::uint64_t) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_sorted_states, sizeof(ValueCellState) * count, stream));
    pack_existing_outer_pair_states<<<grid, block, 0, stream>>>(
        d_y_sorted, d_zid_payload_sorted, count,
        d_y_zid_keys, d_sorted_states);
    CHECK_CUDA(cudaGetLastError());

    std::uint64_t* d_final_keys = nullptr;
    ValueCellState* d_final_states = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_final_keys, sizeof(std::uint64_t) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_final_states, sizeof(ValueCellState) * count, stream));
    const int final_count = reduce_sorted_value_cells(
        d_y_zid_keys, d_sorted_states, count,
        d_final_keys, d_final_states, stream);
    const int final_grid = div_up(final_count, block);

    CHECK_CUDA(cudaMallocAsync(&result.matrix.d_row_ptr, sizeof(int) * (ny + 1), stream));
    CHECK_CUDA(cudaMemsetAsync(result.matrix.d_row_ptr, 0, sizeof(int) * (ny + 1), stream));
    CHECK_CUDA(cudaMallocAsync(&result.matrix.d_col_idx, sizeof(int) * final_count, stream));
    CHECK_CUDA(cudaMallocAsync(&result.matrix.d_multiplicity, sizeof(std::uint32_t) * final_count, stream));
    CHECK_CUDA(cudaMallocAsync(&result.d_value, sizeof(std::int64_t) * final_count, stream));
    CHECK_CUDA(cudaMallocAsync(&result.d_multiplicity_y, sizeof(unsigned long long) * ny, stream));
    CHECK_CUDA(cudaMemsetAsync(result.d_multiplicity_y, 0, sizeof(unsigned long long) * ny, stream));
    CHECK_CUDA(cudaMallocAsync(&result.d_max_multiplicity, sizeof(unsigned int), stream));
    CHECK_CUDA(cudaMemsetAsync(result.d_max_multiplicity, 0, sizeof(unsigned int), stream));
    int* d_row_counts = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_row_counts, sizeof(int) * ny, stream));
    CHECK_CUDA(cudaMemsetAsync(d_row_counts, 0, sizeof(int) * ny, stream));
    fill_s_value_csr<<<final_grid, block, 0, stream>>>(
        d_final_keys, d_final_states, final_count,
        result.matrix.d_col_idx, result.matrix.d_multiplicity, result.d_value,
        d_row_counts,
        result.d_multiplicity_y,
        result.d_max_multiplicity);
    detail::inclusive_sum_int(d_row_counts, result.matrix.d_row_ptr + 1, ny, stream);
    result.d_degree_y = d_row_counts;

    CHECK_CUDA(cudaFreeAsync(d_z_payload, stream));
    CHECK_CUDA(cudaFreeAsync(d_z_payload_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_z_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_z_heads, stream));
    CHECK_CUDA(cudaFreeAsync(d_zids_plus_one, stream));
    CHECK_CUDA(cudaFreeAsync(d_y_by_z, stream));
    CHECK_CUDA(cudaFreeAsync(d_y_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_zid_payload, stream));
    CHECK_CUDA(cudaFreeAsync(d_zid_payload_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_y_zid_keys, stream));
    CHECK_CUDA(cudaFreeAsync(d_sorted_states, stream));
    CHECK_CUDA(cudaFreeAsync(d_final_keys, stream));
    CHECK_CUDA(cudaFreeAsync(d_final_states, stream));
    result.matrix.nnz = static_cast<std::uint32_t>(final_count);
    return result;
}

}  // namespace value_mapping_detail

namespace value_mapping {

static inline ValueCSRSelectResult costmodel_selector(
    const int* d_rx, const int* d_ry, const std::int32_t* d_r_value, int nR,
    const int* d_sy, const int* d_sz, const std::int32_t* d_s_value, int nS,
    std::uint64_t max_abs_r_input, std::uint64_t max_abs_s_input,
    std::size_t& R_mapped_size, std::size_t& S_mapped_size,
    cudaStream_t stream,
    float& mapping_time, float& csr_time, float& cost_model_time,
    const cost_model::CostParams& P = cost_model::RTX3090)
{
    ValueCSRSelectResult output;
    output.max_abs_r_input = max_abs_r_input;
    output.max_abs_s_input = max_abs_s_input;
    R_mapped_size = S_mapped_size = 0;
    mapping_time = csr_time = cost_model_time = 0.0f;
    if (nR <= 0 || nS <= 0) return output;

    StreamTimer mapping_timer;
    mapping_timer.start_timing(stream);
    auto r = value_mapping_detail::build_r_value_csr(d_rx, d_ry, d_r_value, nR, stream);
    auto semijoined = value_mapping_detail::semijoin_value_s(d_sy, d_sz, d_s_value, nS, r.d_y_unique, r.ny, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    mapping_time = mapping_timer.stop_timing(stream);

    StreamTimer csr_timer;
    csr_timer.start_timing(stream);
    auto s = value_mapping_detail::build_s_value_csr(
        semijoined.d_yid, semijoined.d_z, semijoined.d_value,
        semijoined.count, r.ny, stream);
    output.structure.R_full = r.matrix;
    output.structure.S_full = s.matrix;
    output.structure.nx = r.matrix.nrow;
    output.structure.ny = r.ny;
    output.structure.nz = s.matrix.ncol;
    output.structure.d_ID2V_x = r.d_id2v_x;
    output.structure.d_ID2V_z = s.d_id2v_z;
    output.d_r_value = r.d_value;
    output.d_s_value = s.d_value;
    CHECK_CUDA(cudaFreeAsync(r.d_y_unique, stream));
    if (semijoined.d_yid != nullptr) {
        CHECK_CUDA(cudaFreeAsync(semijoined.d_yid, stream));
        CHECK_CUDA(cudaFreeAsync(semijoined.d_z, stream));
        CHECK_CUDA(cudaFreeAsync(semijoined.d_value, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    csr_time = csr_timer.stop_timing(stream);
    R_mapped_size = static_cast<std::size_t>(nR);
    S_mapped_size = static_cast<std::size_t>(semijoined.count);

    if (output.structure.nz <= 0 || output.structure.S_full.nnz == 0u) {
        if (r.d_degree_y != nullptr) {
            CHECK_CUDA(cudaFreeAsync(r.d_degree_y, stream));
        }
        if (r.d_multiplicity_y != nullptr) {
            CHECK_CUDA(cudaFreeAsync(r.d_multiplicity_y, stream));
        }
        if (s.d_degree_y != nullptr) {
            CHECK_CUDA(cudaFreeAsync(s.d_degree_y, stream));
        }
        if (s.d_multiplicity_y != nullptr) {
            CHECK_CUDA(cudaFreeAsync(s.d_multiplicity_y, stream));
        }
        if (r.d_max_multiplicity != nullptr) {
            CHECK_CUDA(cudaFreeAsync(r.d_max_multiplicity, stream));
        }
        if (s.d_max_multiplicity != nullptr) {
            CHECK_CUDA(cudaFreeAsync(s.d_max_multiplicity, stream));
        }
        return output;
    }

    StreamTimer model_timer;
    model_timer.start_timing(stream);
    detail::populate_bag_stats_and_rowbins(
        output.structure, stream,
        s.d_degree_y,
        r.d_multiplicity_y, s.d_multiplicity_y,
        r.d_max_multiplicity, s.d_max_multiplicity);
    detail::apply_existing_gjp_model(
        output.structure, nR, nS, semijoined.count,
        r.d_degree_y, s.d_degree_y, stream, P);
    CHECK_CUDA(cudaFreeAsync(r.d_degree_y, stream));
    CHECK_CUDA(cudaFreeAsync(s.d_degree_y, stream));
    CHECK_CUDA(cudaFreeAsync(r.d_multiplicity_y, stream));
    CHECK_CUDA(cudaFreeAsync(s.d_multiplicity_y, stream));
    CHECK_CUDA(cudaFreeAsync(r.d_max_multiplicity, stream));
    CHECK_CUDA(cudaFreeAsync(s.d_max_multiplicity, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    cost_model_time = model_timer.stop_timing(stream);
    return output;
}

}  // namespace value_mapping
}  // namespace gjp::join_aggregate
