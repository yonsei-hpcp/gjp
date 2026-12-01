#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <utility>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/execution_policy.h>
#include <thrust/binary_search.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/device_ptr.h>
#include <thrust/unique.h>
#include <cuco/static_map.cuh>
#include <cuco/utility/key_generator.cuh>
#include <cuco/probing_scheme.cuh>
#include <cuda/std/functional>

#include <gjp/common/types.hpp>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/mapping/primitives.cuh>
#include <gjp/mapping/semijoin.cuh>
#include <gjp/mapping/id_mapping.cuh>

namespace baselines::tcudb {
inline int div_up(int a, int b) { return (a + b - 1) / b; }

template <typename MapInsertRef>
__global__ void build_dict_pass1(const int* keys, int n,
                                   MapInsertRef map_ref,
                                   int* d_next_id,
                                   int* out_id,
                                   int* out_unique,
                                   int pending_value)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int key = keys[i];
    
    auto [it, is_new] = map_ref.insert_and_find(cuco::pair{key, pending_value});

    if (is_new) {
        int id = atomicAdd(d_next_id, 1);
        it->second = id;        
        out_unique[id] = key;
        out_id[i] = id;
    } else {
        out_id[i] = -1;
    }
}

template <typename MapFindRef>
__global__ void build_dict_pass2(const int* keys, int n, MapFindRef map_ref, int* out_id)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    if (out_id[i] == -1) {
        int key = keys[i];
        auto it = map_ref.find(key);
        if (it != map_ref.end()) {
            out_id[i] = it->second;
        } else {
            out_id[i] = -999;
        }
    }
}

template <typename MapFindRef>
__global__ void probe_S_semijoin(const int* Sy, int nS, MapFindRef map_ref, int* d_flags, int* d_Sy_mapped)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nS) return;

    int key = Sy[i];
    auto it = map_ref.find(key);

    if (it != map_ref.end()) {
        d_flags[i] = 1;
        d_Sy_mapped[i] = it->second;
    } else {
        d_flags[i] = 0;
        d_Sy_mapped[i] = -1;
    }
}

__global__ void gather_S(const int* d_gather_indices, int n_keep,
                           const int* d_Sz_in, const int* d_Sy_mapped_in,
                           int* d_Sz_out, int* d_Sy_mapped_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_keep) return;

    int src_idx = d_gather_indices[i];
    d_Sz_out[i] = d_Sz_in[src_idx];
    d_Sy_mapped_out[i] = d_Sy_mapped_in[src_idx];
}

struct YDictResult_cucohash {
    int* d_Rm_y = nullptr;
    int* d_y_unique = nullptr;
    int  ny = 0;
};

template <typename CucoMap>
inline YDictResult_cucohash build_y_mapping_cuco_hash(const int* d_Ry, int nR, CucoMap& map, cudaStream_t stream)
{
    YDictResult_cucohash out;
    if (nR <= 0) return out;

    int pending_val = -2;
    int block = 256;
    int grid = div_up(nR, block);

    CHECK_CUDA(cudaMallocAsync(&out.d_Rm_y, sizeof(int) * nR, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_y_unique, sizeof(int) * nR, stream));

    int* d_next_id = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_next_id, sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(d_next_id, 0, sizeof(int), stream));

    auto insert_ref = map.ref(cuco::insert_and_find);
    build_dict_pass1<<<grid, block, 0, stream>>>(
        d_Ry, nR, insert_ref, d_next_id, out.d_Rm_y, out.d_y_unique, pending_val
    );

    auto find_ref = map.ref(cuco::find);
    build_dict_pass2<<<grid, block, 0, stream>>>(d_Ry, nR, find_ref, out.d_Rm_y);

    CHECK_CUDA(cudaMemcpyAsync(&out.ny, d_next_id, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaFreeAsync(d_next_id, stream));

    return out;
}

struct SemijoinSResult_cucohash {
    int* d_Sz_filtered = nullptr;
    int* d_Sy_mapped = nullptr;
    int  nS = 0;
};

template <typename CucoMap>
inline SemijoinSResult_cucohash semijoin_S_cuco_probe(const int* d_Sy, const int* d_Sz, int nS,
                                             CucoMap& map,
                                             cudaStream_t stream)
{
    SemijoinSResult_cucohash out;
    if (nS <= 0) return out;

    int* d_flags = nullptr;
    int* d_temp_Sy_mapped = nullptr;
    int* d_gather_indices = nullptr;
    int* d_num_selected = nullptr;

    CHECK_CUDA(cudaMallocAsync(&d_flags, nS * sizeof(int), stream));
    CHECK_CUDA(cudaMallocAsync(&d_temp_Sy_mapped, nS * sizeof(int), stream));
    CHECK_CUDA(cudaMallocAsync(&d_gather_indices, nS * sizeof(int), stream));
    CHECK_CUDA(cudaMallocAsync(&d_num_selected, sizeof(int), stream));

    int block = 256;
    int grid = div_up(nS, block);
    auto find_ref = map.ref(cuco::find);
    probe_S_semijoin<<<grid, block, 0, stream>>>(d_Sy, nS, find_ref, d_flags, d_temp_Sy_mapped);

    thrust::counting_iterator<int> iter(0);
    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    
    cub::DeviceSelect::Flagged(nullptr, temp_storage_bytes, iter, d_flags, d_gather_indices, d_num_selected, nS, stream);
    CHECK_CUDA(cudaMallocAsync(&d_temp_storage, temp_storage_bytes, stream));
    cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes, iter, d_flags, d_gather_indices, d_num_selected, nS, stream);

    CHECK_CUDA(cudaMemcpyAsync(&out.nS, d_num_selected, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_Sz_filtered, sizeof(int) * out.nS, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_Sy_mapped, sizeof(int) * out.nS, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    if (out.nS > 0) {
        grid = div_up(out.nS, block);
        gather_S<<<grid, block, 0, stream>>>(
            d_gather_indices, out.nS, d_Sz, d_temp_Sy_mapped,
            out.d_Sz_filtered, out.d_Sy_mapped
        );
    }

    CHECK_CUDA(cudaFreeAsync(d_flags, stream));
    CHECK_CUDA(cudaFreeAsync(d_temp_Sy_mapped, stream));
    CHECK_CUDA(cudaFreeAsync(d_gather_indices, stream));
    CHECK_CUDA(cudaFreeAsync(d_num_selected, stream));
    CHECK_CUDA(cudaFreeAsync(d_temp_storage, stream));

    return out;
}

// Two-pass hash mapping: the first occurrence of each key takes the next ID, and a probe pass gives that ID to the other occurrences.
inline gjp::mapping::DenseIdResult build_int_dict_2pass(const int* d_keys, int n, 
                                          cudaStream_t stream, double load_factor = 0.5)
{
    gjp::mapping::DenseIdResult out;
    if (n <= 0) return out;

    using Key = int;
    using Value = int;
    constexpr Key EMPTY_KEY = -1;
    constexpr Value EMPTY_VALUE = -1;
    constexpr Value PENDING_VALUE = -2;

    std::size_t cap = gjp::mapping::next_pow2((std::size_t)((double)n / load_factor));
    
    cuco::static_map map{
        cap,
        cuco::empty_key{EMPTY_KEY},
        cuco::empty_value{EMPTY_VALUE},
        cuda::std::equal_to<Key>{},
        cuco::linear_probing<1, cuco::default_hash_function<Key>>{},
        {}, {}, {},
        stream
    };

    CHECK_CUDA(cudaMallocAsync(&out.d_id, sizeof(int) * n, stream));
    CHECK_CUDA(cudaMallocAsync(&out.d_unique, sizeof(int) * n, stream));

    int* d_next_id = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_next_id, sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(d_next_id, 0, sizeof(int), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    auto insert_ref = map.ref(cuco::insert_and_find);
    int block = 256;
    int grid = div_up(n, block);
    build_dict_pass1<<<grid, block, 0, stream>>>(
        d_keys, n, insert_ref, d_next_id, out.d_id, out.d_unique, PENDING_VALUE
    );

    auto find_ref = map.ref(cuco::find);
    build_dict_pass2<<<grid, block, 0, stream>>>(d_keys, n, find_ref, out.d_id);

    CHECK_CUDA(cudaMemcpyAsync(&out.n_unique, d_next_id, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaFreeAsync(d_next_id, stream));

    return out;
}

template <typename MapInsertRef>
__global__ void count_distinct_int_keys(const int* keys, int n, MapInsertRef map_ref, int* distinct_count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    auto [entry, inserted] =
        map_ref.insert_and_find(cuco::pair{keys[i], 0});
    if (inserted) atomicAdd(distinct_count, 1);
}

inline int count_distinct_int_keys_cuco_hash(const int* d_keys, int n, cudaStream_t stream, double load_factor = 0.5)
{
    if (n <= 0) return 0;

    using Key = int;
    using Value = int;
    constexpr Key EMPTY_KEY = -1;
    constexpr Value EMPTY_VALUE = -1;
    const std::size_t capacity =
        gjp::mapping::next_pow2(static_cast<std::size_t>(
            static_cast<double>(n) / load_factor));

    cuco::static_map map{
        capacity,
        cuco::empty_key{EMPTY_KEY},
        cuco::empty_value{EMPTY_VALUE},
        cuda::std::equal_to<Key>{},
        cuco::linear_probing<1, cuco::default_hash_function<Key>>{},
        {}, {}, {},
        stream
    };

    int* d_distinct_count = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_distinct_count, sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(d_distinct_count, 0, sizeof(int), stream));

    constexpr int block = 256;
    const int grid = div_up(n, block);
    count_distinct_int_keys<<<grid, block, 0, stream>>>(d_keys, n, map.ref(cuco::insert_and_find), d_distinct_count);
    CHECK_CUDA(cudaGetLastError());

    int distinct_count = 0;
    CHECK_CUDA(cudaMemcpyAsync(&distinct_count, d_distinct_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFreeAsync(d_distinct_count, stream));
    return distinct_count;
}

inline gjp::mapping::XZMappingResult map_xz_after_y_cuco_hash(const int* d_Rx, int nR,
                                                const int* d_Sz_filtered, int nS_filtered,
                                                cudaStream_t stream,
                                                double load_factor)
{
    gjp::mapping::XZMappingResult out;
    out.x = build_int_dict_2pass(d_Rx, nR, stream, load_factor);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    out.z = build_int_dict_2pass(d_Sz_filtered, nS_filtered, stream, load_factor);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return out;
}

/*
 * Hash-based mapping that the TCUDB baseline runs before building its matrices (TCUDB w/ mapping).
 * It maps R.y with a cuco hash map, semi-joins S against it, and then maps R.x and the semi-joined S.z.
 * With choose_larger_outer_domain_as_rows, the relation with more distinct outer values becomes R; only the column views are swapped.
 */
template <typename _Tx, typename _Ty, typename _Tz>
void gpu_mapping_cuco_hash(_Tx *d_Rx, _Ty *d_Ry, int nR,
                           _Tx *d_Sz, _Ty *d_Sy, int nS,
                           int*& d_Rm_x, int*& d_Rm_y, size_t &R_mapped_size,
                           int*& d_Sm_z, int*& d_Sm_y, size_t &S_mapped_size,
                           int*& d_ID2V_x, int*& d_ID2V_z,
                           int &xmax, int &ymax, int &zmax, cudaStream_t stream,
                           bool choose_larger_outer_domain_as_rows = false)
{
    using Key = int;
    using Value = int;
    constexpr Key EMPTY_KEY = -1;
    constexpr Value EMPTY_VALUE = -1;
    double load_factor = 0.5;

    if (choose_larger_outer_domain_as_rows) {
        const int logical_x_domain_count = count_distinct_int_keys_cuco_hash(d_Rx, nR, stream, load_factor);
        const int logical_z_domain_count = count_distinct_int_keys_cuco_hash(d_Sz, nS, stream, load_factor);
        const bool swapped =
            logical_z_domain_count > logical_x_domain_count ||
            (logical_z_domain_count == logical_x_domain_count && nS > nR);
        if (swapped) {
            std::swap(d_Rx, d_Sz);
            std::swap(d_Ry, d_Sy);
            std::swap(nR, nS);
        }
    }

    YDictResult_cucohash ydict;
    SemijoinSResult_cucohash Sj;

    {
        std::size_t cap_y = gjp::mapping::next_pow2((std::size_t)((double)nR / load_factor));
        cuco::static_map y_map{
            cap_y,
            cuco::empty_key{EMPTY_KEY},
            cuco::empty_value{EMPTY_VALUE},
            cuda::std::equal_to<Key>{},
            cuco::linear_probing<1, cuco::default_hash_function<Key>>{},
            {}, {}, {},
            stream
        };

        ydict = build_y_mapping_cuco_hash(d_Ry, nR, y_map, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        Sj = semijoin_S_cuco_probe(d_Sy, d_Sz, nS, y_map, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    auto xz = map_xz_after_y_cuco_hash(d_Rx, nR, Sj.d_Sz_filtered, Sj.nS, stream, load_factor);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    d_Rm_y = ydict.d_Rm_y;
    CHECK_CUDA(cudaFreeAsync(ydict.d_y_unique, stream));
    ymax = ydict.ny - 1;

    d_Sm_y = Sj.d_Sy_mapped;
    d_Sm_z = xz.z.d_id;
    d_ID2V_z = xz.z.d_unique;
    zmax = xz.z.n_unique - 1;
    S_mapped_size = (size_t)Sj.nS;
    
    CHECK_CUDA(cudaFreeAsync(Sj.d_Sz_filtered, stream));

    d_Rm_x = xz.x.d_id;
    d_ID2V_x = xz.x.d_unique;
    xmax = xz.x.n_unique - 1;
    R_mapped_size = (size_t)nR;
}

}  // namespace baselines::tcudb
