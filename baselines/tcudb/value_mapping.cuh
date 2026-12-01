#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>

#include <cub/cub.cuh>
#include <cuco/probing_scheme.cuh>
#include <cuco/static_map.cuh>
#include <cuda/std/functional>

#include <gjp/common/cuda_utils.cuh>

// Hash-based mapping of the TCUDB join-aggregate baseline, as in gpu_mapping_cuco_hash, with the value columns kept aligned with the mapped tuples.
namespace baselines::tcudb::value {

struct HashMappedValueInputs {
    int* d_rx = nullptr;
    int* d_ry = nullptr;
    const std::int32_t* d_r_value = nullptr;

    int* d_sy = nullptr;
    int* d_sz = nullptr;
    std::int32_t* d_s_value = nullptr;

    int* d_id2v_x = nullptr;
    int* d_id2v_z = nullptr;

    int nx = 0;
    int ny = 0;
    int nz = 0;

    std::size_t raw_r = 0;
    std::size_t raw_s = 0;
    std::size_t mapped_r = 0;
    std::size_t semijoined_s = 0;
    double mapping_ms = 0.0;

    void free_async(cudaStream_t stream)
    {
        if (d_rx != nullptr) CHECK_CUDA(cudaFreeAsync(d_rx, stream));
        if (d_ry != nullptr) CHECK_CUDA(cudaFreeAsync(d_ry, stream));
        if (d_sy != nullptr) CHECK_CUDA(cudaFreeAsync(d_sy, stream));
        if (d_sz != nullptr) CHECK_CUDA(cudaFreeAsync(d_sz, stream));
        if (d_s_value != nullptr) CHECK_CUDA(cudaFreeAsync(d_s_value, stream));
        if (d_id2v_x != nullptr) CHECK_CUDA(cudaFreeAsync(d_id2v_x, stream));
        if (d_id2v_z != nullptr) CHECK_CUDA(cudaFreeAsync(d_id2v_z, stream));
        d_rx = d_ry = d_sy = d_sz = nullptr;
        d_s_value = nullptr;
        d_r_value = nullptr;
        d_id2v_x = d_id2v_z = nullptr;
    }
};

namespace hash_mapping_detail {

static inline int divide_up(int value, int divisor)
{
    return (value + divisor - 1) / divisor;
}

static inline std::size_t next_power_of_two(std::size_t value)
{
    std::size_t result = 1;
    while (result < value) result <<= 1;
    return result;
}

template <typename MapInsertRef>
__global__ void dictionary_insert(
    const int* __restrict__ keys, int count,
    MapInsertRef map,
    int* __restrict__ next_id,
    int* __restrict__ mapped,
    int* __restrict__ id2v)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    constexpr int pending = -2;
    auto [entry, inserted] = map.insert_and_find(cuco::pair{keys[i], pending});
    if (inserted) {
        const int id = atomicAdd(next_id, 1);
        entry->second = id;
        mapped[i] = id;
        id2v[id] = keys[i];
    } else {
        mapped[i] = -1;
    }
}

template <typename MapFindRef>
__global__ void dictionary_resolve(const int* __restrict__ keys, int count, MapFindRef map, int* __restrict__ mapped)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count || mapped[i] != -1) return;
    const auto entry = map.find(keys[i]);
    mapped[i] = entry == map.end() ? -1 : entry->second;
}

template <typename MapFindRef>
__global__ void probe_s_y(
    const int* __restrict__ raw_y, int count,
    MapFindRef map,
    int* __restrict__ flags,
    int* __restrict__ mapped_y)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    const auto entry = map.find(raw_y[i]);
    const bool found = entry != map.end();
    flags[i] = found ? 1 : 0;
    mapped_y[i] = found ? entry->second : -1;
}

__global__ void make_sequence(int* output, int count)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) output[i] = i;
}

__global__ void gather_s_with_value(
    const int* __restrict__ selected, int selected_count,
    const int* __restrict__ mapped_y, const int* __restrict__ raw_z,
    const std::int32_t* __restrict__ raw_value,
    int* __restrict__ output_y, int* __restrict__ output_z,
    std::int32_t* __restrict__ output_value)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= selected_count) return;
    const int source = selected[i];
    output_y[i] = mapped_y[source];
    output_z[i] = raw_z[source];
    output_value[i] = raw_value[source];
}

struct DictionaryResult {
    int* d_mapped = nullptr;
    int* d_id2v = nullptr;
    int count = 0;
};

template <typename Map>
static inline DictionaryResult build_dictionary_with_map(const int* keys, int count, Map& map, cudaStream_t stream)
{
    DictionaryResult output;
    if (count <= 0) return output;

    CHECK_CUDA(cudaMallocAsync(&output.d_mapped, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&output.d_id2v, sizeof(int) * count, stream));
    int* d_next_id = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_next_id, sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(d_next_id, 0, sizeof(int), stream));

    const int grid = divide_up(count, 256);
    dictionary_insert<<<grid, 256, 0, stream>>>(
        keys, count, map.ref(cuco::insert_and_find), d_next_id,
        output.d_mapped, output.d_id2v);
    CHECK_CUDA(cudaGetLastError());
    dictionary_resolve<<<grid, 256, 0, stream>>>(keys, count, map.ref(cuco::find), output.d_mapped);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpyAsync(&output.count, d_next_id, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFreeAsync(d_next_id, stream));
    return output;
}

static inline DictionaryResult build_dictionary(const int* keys, int count, cudaStream_t stream)
{
    DictionaryResult output;
    if (count <= 0) return output;
    constexpr int empty_key = -1;
    constexpr int empty_value = -1;
    const std::size_t capacity = next_power_of_two(static_cast<std::size_t>(count) * 2);
    cuco::static_map map{
        capacity,
        cuco::empty_key{empty_key},
        cuco::empty_value{empty_value},
        cuda::std::equal_to<int>{},
        cuco::linear_probing<1, cuco::default_hash_function<int>>{},
        {}, {}, {}, stream};
    return build_dictionary_with_map(keys, count, map, stream);
}

struct SemijoinResult {
    int* d_y = nullptr;
    int* d_z = nullptr;
    std::int32_t* d_value = nullptr;
    int count = 0;
};

template <typename Map>
static inline SemijoinResult semijoin_s(
    const int* raw_y, const int* raw_z, const std::int32_t* raw_value, int count,
    Map& y_map,
    cudaStream_t stream)
{
    SemijoinResult output;
    if (count <= 0) return output;

    int* d_flags = nullptr;
    int* d_mapped_y = nullptr;
    int* d_indices = nullptr;
    int* d_selected = nullptr;
    int* d_selected_count = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_flags, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_mapped_y, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_indices, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_selected, sizeof(int) * count, stream));
    CHECK_CUDA(cudaMallocAsync(&d_selected_count, sizeof(int), stream));

    const int grid = divide_up(count, 256);
    make_sequence<<<grid, 256, 0, stream>>>(d_indices, count);
    probe_s_y<<<grid, 256, 0, stream>>>(raw_y, count, y_map.ref(cuco::find), d_flags, d_mapped_y);
    CHECK_CUDA(cudaGetLastError());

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
    CHECK_CUDA(cudaMemcpyAsync(&output.count, d_selected_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    if (output.count > 0) {
        CHECK_CUDA(cudaMallocAsync(&output.d_y, sizeof(int) * output.count, stream));
        CHECK_CUDA(cudaMallocAsync(&output.d_z, sizeof(int) * output.count, stream));
        CHECK_CUDA(cudaMallocAsync(&output.d_value, sizeof(std::int32_t) * output.count, stream));
        gather_s_with_value<<<divide_up(output.count, 256), 256, 0, stream>>>(
            d_selected, output.count, d_mapped_y, raw_z, raw_value,
            output.d_y, output.d_z, output.d_value);
        CHECK_CUDA(cudaGetLastError());
    }

    if (temporary != nullptr) CHECK_CUDA(cudaFreeAsync(temporary, stream));
    CHECK_CUDA(cudaFreeAsync(d_flags, stream));
    CHECK_CUDA(cudaFreeAsync(d_mapped_y, stream));
    CHECK_CUDA(cudaFreeAsync(d_indices, stream));
    CHECK_CUDA(cudaFreeAsync(d_selected, stream));
    CHECK_CUDA(cudaFreeAsync(d_selected_count, stream));
    return output;
}

}  // namespace hash_mapping_detail

static inline HashMappedValueInputs map_inputs_hash(
    const int* d_rx, const int* d_ry, const std::int32_t* d_r_value, int nR,
    const int* d_sy, const int* d_sz, const std::int32_t* d_s_value, int nS,
    cudaStream_t stream)
{
    HashMappedValueInputs output;
    output.raw_r = nR > 0 ? static_cast<std::size_t>(nR) : 0;
    output.raw_s = nS > 0 ? static_cast<std::size_t>(nS) : 0;
    output.mapped_r = output.raw_r;
    output.d_r_value = d_r_value;

    CHECK_CUDA(cudaStreamSynchronize(stream));
    const auto start = std::chrono::high_resolution_clock::now();
    if (nR <= 0) {
        output.mapping_ms = 0.0;
        return output;
    }

    {
        constexpr int empty_key = -1;
        constexpr int empty_value = -1;
        const std::size_t y_capacity = hash_mapping_detail::next_power_of_two(static_cast<std::size_t>(nR) * 2);
        cuco::static_map y_map{
            y_capacity,
            cuco::empty_key{empty_key},
            cuco::empty_value{empty_value},
            cuda::std::equal_to<int>{},
            cuco::linear_probing<1, cuco::default_hash_function<int>>{},
            {}, {}, {}, stream};

        auto y = hash_mapping_detail::build_dictionary_with_map(d_ry, nR, y_map, stream);
        auto s = hash_mapping_detail::semijoin_s(d_sy, d_sz, d_s_value, nS, y_map, stream);
        auto x = hash_mapping_detail::build_dictionary(d_rx, nR, stream);
        auto z = hash_mapping_detail::build_dictionary(s.d_z, s.count, stream);

        output.d_rx = x.d_mapped;
        output.d_ry = y.d_mapped;
        output.d_sy = s.d_y;
        output.d_sz = z.d_mapped;
        output.d_s_value = s.d_value;
        output.d_id2v_x = x.d_id2v;
        output.d_id2v_z = z.d_id2v;
        output.nx = x.count;
        output.ny = y.count;
        output.nz = z.count;
        output.semijoined_s = static_cast<std::size_t>(s.count);

        if (y.d_id2v != nullptr) CHECK_CUDA(cudaFreeAsync(y.d_id2v, stream));
        if (s.d_z != nullptr) CHECK_CUDA(cudaFreeAsync(s.d_z, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    output.mapping_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - start).count();
    return output;
}

}  // namespace baselines::tcudb::value
