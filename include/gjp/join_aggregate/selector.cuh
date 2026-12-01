#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <cub/cub.cuh>

#include <gjp/cost_model/selector.cuh>
#include <gjp/common/cuda_utils.cuh>

// Bag-semantics CSR structure, statistics and model shared by the SUM Join-Aggregate value mapping.
// The ordinary GJP mapping remains binary: this structure keeps one structural CSR entry per pair and stores the input tuple multiplicity in a separate integer array.
namespace gjp::join_aggregate {

struct BagCSRMat {
    int* d_row_ptr = nullptr;
    int* d_col_idx = nullptr;
    std::uint32_t* d_multiplicity = nullptr;
    std::uint32_t nnz = 0;
    int nrow = 0;
    int ncol = 0;

    void free_async(cudaStream_t stream)
    {
        if (d_row_ptr != nullptr) CHECK_CUDA(cudaFreeAsync(d_row_ptr, stream));
        if (d_col_idx != nullptr) CHECK_CUDA(cudaFreeAsync(d_col_idx, stream));
        if (d_multiplicity != nullptr) {
            CHECK_CUDA(cudaFreeAsync(d_multiplicity, stream));
        }
        d_row_ptr = nullptr;
        d_col_idx = nullptr;
        d_multiplicity = nullptr;
        nnz = 0;
        nrow = 0;
        ncol = 0;
    }
};

struct BagCSRSelectResult {
    BagCSRMat R_full;
    BagCSRMat S_full;
    int nx = 0;
    int ny = 0;
    int nz = 0;
    int* d_ID2V_x = nullptr;
    int* d_ID2V_z = nullptr;

    cost_model::AlgoChoice base_choice = cost_model::AlgoChoice::ALG_DT_SparseBMM;

    std::uint64_t support_outJ_exact = 0;
    std::uint64_t bag_outJ_exact = 0;
    double outP_est = 0.0;
    std::uint32_t max_mult_r = 0;
    std::uint32_t max_mult_s = 0;
    bool all_multiplicities_one = true;
    bool dense_feasible = true;

    double est_sparse_ms = 0.0;
    double est_sparse_mapping_ms = 0.0;
    double est_classical_ms = 0.0;
    std::size_t dense_bitvector_bytes = 0;

    std::uint64_t sparse_products_tiny = 0;
    std::uint64_t sparse_products_small = 0;
    std::uint64_t sparse_products_medium = 0;
    std::uint64_t sparse_products_large = 0;
    std::uint32_t sparse_rows_tiny = 0;
    std::uint32_t sparse_rows_small = 0;
    std::uint32_t sparse_rows_medium = 0;
    std::uint32_t sparse_rows_large = 0;
    std::uint64_t sparse_rowdeg_large = 0;
    bool bag_rowstats_block_parallel = false;
    dt_sparsebmm::RowbinMetadata sparse_rowbin_meta;

    void free_all_async(cudaStream_t stream)
    {
        R_full.free_async(stream);
        S_full.free_async(stream);
        if (d_ID2V_x != nullptr) CHECK_CUDA(cudaFreeAsync(d_ID2V_x, stream));
        if (d_ID2V_z != nullptr) CHECK_CUDA(cudaFreeAsync(d_ID2V_z, stream));
        d_ID2V_x = nullptr;
        d_ID2V_z = nullptr;
        sparse_rowbin_meta.free_async(stream);
    }
};

namespace detail {

static inline void inclusive_sum_int(const int* input, int* output, int count, cudaStream_t stream)
{
    if (count <= 0) return;
    void* d_temp = nullptr;
    std::size_t temp_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(nullptr, temp_bytes, input, output, count, stream));
    if (temp_bytes > 0) CHECK_CUDA(cudaMallocAsync(&d_temp, temp_bytes, stream));
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(d_temp, temp_bytes, input, output, count, stream));
    if (d_temp != nullptr) CHECK_CUDA(cudaFreeAsync(d_temp, stream));
}

template <int BLOCK_THREADS>
__global__ void accumulate_bag_join_cardinality(
    const unsigned long long* __restrict__ mult_r, const unsigned long long* __restrict__ mult_s,
    int ny,
    unsigned long long* __restrict__ bag_outj)
{
    unsigned long long local_sum = 0;
    for (int y = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         y < ny;
         y += static_cast<int>(gridDim.x * blockDim.x)) {
        local_sum += mult_r[y] * mult_s[y];
    }
    using BlockReduce = cub::BlockReduce<unsigned long long, BLOCK_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    const unsigned long long block_sum = BlockReduce(temp_storage).Sum(local_sum);
    if (threadIdx.x == 0) atomicAdd(bag_outj, block_sum);
}

__device__ __forceinline__ int bag_rowbin_index(
    std::uint64_t products,
    int tiny_products_threshold, int small_products_threshold, int medium_products_threshold)
{
    if (products < static_cast<std::uint64_t>(tiny_products_threshold)) {
        return 0;
    }
    if (products < static_cast<std::uint64_t>(small_products_threshold)) {
        return 1;
    }
    if (medium_products_threshold == 2147483647 || products < static_cast<std::uint64_t>(medium_products_threshold)) {
        return 2;
    }
    return 3;
}

__device__ __forceinline__ void store_bag_rowbin_stat(
    int x, int row_degree, std::uint64_t products,
    int tiny_products_threshold, int small_products_threshold, int medium_products_threshold,
    std::uint32_t* __restrict__ row_counts,
    std::uint64_t* __restrict__ product_sums, std::uint64_t* __restrict__ row_degree_sums,
    std::uint64_t* __restrict__ support_outj,
    std::uint8_t* __restrict__ tiny_flags, std::uint8_t* __restrict__ small_flags,
    std::uint8_t* __restrict__ medium_flags, std::uint8_t* __restrict__ large_flags)
{
    if (products == 0 || row_degree == 0) return;
    const int bin = bag_rowbin_index(
        products, tiny_products_threshold, small_products_threshold,
        medium_products_threshold);
    tiny_flags[x] = bin == 0 ? 1u : 0u;
    small_flags[x] = bin == 1 ? 1u : 0u;
    medium_flags[x] = bin == 2 ? 1u : 0u;
    large_flags[x] = bin == 3 ? 1u : 0u;
    atomicAdd(&row_counts[bin], 1u);
    constexpr std::uint64_t max_cost_products = 0x7fffffffULL;
    const std::uint64_t cost_products = products > max_cost_products ? max_cost_products : products;
    atomicAdd(
        reinterpret_cast<unsigned long long*>(&product_sums[bin]),
        static_cast<unsigned long long>(cost_products));
    atomicAdd(
        reinterpret_cast<unsigned long long*>(&row_degree_sums[bin]),
        static_cast<unsigned long long>(row_degree));
    atomicAdd(reinterpret_cast<unsigned long long*>(support_outj), static_cast<unsigned long long>(products));
}

__global__ void accumulate_bag_rowbin_stats_from_csr(
    int nx,
    const int* __restrict__ r_row_ptr, const int* __restrict__ r_col_idx,
    const int* __restrict__ s_degree,
    int tiny_products_threshold, int small_products_threshold, int medium_products_threshold,
    std::uint32_t* __restrict__ row_counts,
    std::uint64_t* __restrict__ product_sums, std::uint64_t* __restrict__ row_degree_sums,
    std::uint64_t* __restrict__ support_outj,
    std::uint8_t* __restrict__ tiny_flags, std::uint8_t* __restrict__ small_flags,
    std::uint8_t* __restrict__ medium_flags, std::uint8_t* __restrict__ large_flags)
{
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= nx) return;
    const int begin = r_row_ptr[x];
    const int end = r_row_ptr[x + 1];
    std::uint64_t products = 0;
    for (int pos = begin; pos < end; ++pos) {
        products += static_cast<std::uint64_t>(s_degree[r_col_idx[pos]]);
    }
    store_bag_rowbin_stat(
        x, end - begin, products,
        tiny_products_threshold, small_products_threshold,
        medium_products_threshold,
        row_counts, product_sums, row_degree_sums,
        support_outj,
        tiny_flags, small_flags, medium_flags, large_flags);
}

__global__ void accumulate_bag_rowbin_stats_from_csr_block(
    int nx,
    const int* __restrict__ r_row_ptr, const int* __restrict__ r_col_idx,
    const int* __restrict__ s_degree,
    int tiny_products_threshold, int small_products_threshold, int medium_products_threshold,
    std::uint32_t* __restrict__ row_counts,
    std::uint64_t* __restrict__ product_sums, std::uint64_t* __restrict__ row_degree_sums,
    std::uint64_t* __restrict__ support_outj,
    std::uint8_t* __restrict__ tiny_flags, std::uint8_t* __restrict__ small_flags,
    std::uint8_t* __restrict__ medium_flags, std::uint8_t* __restrict__ large_flags)
{
    const int x = static_cast<int>(blockIdx.x);
    if (x >= nx) return;
    const int begin = r_row_ptr[x];
    const int end = r_row_ptr[x + 1];
    unsigned long long local_products = 0;
    for (int pos = begin + threadIdx.x; pos < end; pos += blockDim.x) {
        local_products += static_cast<std::uint64_t>(s_degree[r_col_idx[pos]]);
    }
    using BlockReduce = cub::BlockReduce<unsigned long long, cost_model::SPARSE_ROWBIN_BLOCK_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    const unsigned long long products = BlockReduce(temp_storage).Sum(local_products);
    if (threadIdx.x == 0) {
        store_bag_rowbin_stat(
            x, end - begin, products,
            tiny_products_threshold, small_products_threshold,
            medium_products_threshold,
            row_counts, product_sums, row_degree_sums,
            support_outj,
            tiny_flags, small_flags, medium_flags, large_flags);
    }
}

static inline void populate_bag_rowbin_metadata(BagCSRSelectResult& out, const int* d_degree_s, cudaStream_t stream)
{
    const int nx = out.nx;
    std::uint8_t* d_flags = nullptr;
    std::uint32_t* d_counts = nullptr;
    std::uint64_t* d_product_sums = nullptr;
    std::uint64_t* d_rowdeg_sums = nullptr;
    std::uint64_t* d_support_outj = nullptr;

    CHECK_CUDA(cudaMallocAsync(&d_flags, sizeof(std::uint8_t) * static_cast<std::size_t>(nx) * 4u, stream));
    std::uint8_t* d_tiny = d_flags;
    std::uint8_t* d_small = d_tiny + nx;
    std::uint8_t* d_medium = d_small + nx;
    std::uint8_t* d_large = d_medium + nx;
    CHECK_CUDA(cudaMallocAsync(&d_counts, sizeof(std::uint32_t) * 4u, stream));
    CHECK_CUDA(cudaMallocAsync(&d_product_sums, sizeof(std::uint64_t) * 4u, stream));
    CHECK_CUDA(cudaMallocAsync(&d_rowdeg_sums, sizeof(std::uint64_t) * 4u, stream));
    CHECK_CUDA(cudaMallocAsync(&d_support_outj, sizeof(std::uint64_t), stream));
    CHECK_CUDA(cudaMemsetAsync(d_flags, 0, sizeof(std::uint8_t) * static_cast<std::size_t>(nx) * 4u, stream));
    CHECK_CUDA(cudaMemsetAsync(d_counts, 0, sizeof(std::uint32_t) * 4u, stream));
    CHECK_CUDA(cudaMemsetAsync(d_product_sums, 0, sizeof(std::uint64_t) * 4u, stream));
    CHECK_CUDA(cudaMemsetAsync(d_rowdeg_sums, 0, sizeof(std::uint64_t) * 4u, stream));
    CHECK_CUDA(cudaMemsetAsync(d_support_outj, 0, sizeof(std::uint64_t), stream));

    out.bag_rowstats_block_parallel = dt_sparsebmm::use_block_parallel_rowbin(nx, static_cast<int>(out.R_full.nnz));
    if (out.bag_rowstats_block_parallel) {
        accumulate_bag_rowbin_stats_from_csr_block
            <<<nx, cost_model::SPARSE_ROWBIN_BLOCK_THREADS, 0, stream>>>(
                nx,
                out.R_full.d_row_ptr, out.R_full.d_col_idx,
                d_degree_s,
                dt_sparsebmm::TINY_PRODUCTS_THRESHOLD,
                dt_sparsebmm::SMALL_PRODUCTS_THRESHOLD,
                dt_sparsebmm::MEDIUM_PRODUCTS_THRESHOLD,
                d_counts, d_product_sums, d_rowdeg_sums,
                d_support_outj,
                d_tiny, d_small, d_medium, d_large);
    } else {
        accumulate_bag_rowbin_stats_from_csr
            <<<div_up(nx, 256), 256, 0, stream>>>(
                nx,
                out.R_full.d_row_ptr, out.R_full.d_col_idx,
                d_degree_s,
                dt_sparsebmm::TINY_PRODUCTS_THRESHOLD,
                dt_sparsebmm::SMALL_PRODUCTS_THRESHOLD,
                dt_sparsebmm::MEDIUM_PRODUCTS_THRESHOLD,
                d_counts, d_product_sums, d_rowdeg_sums,
                d_support_outj,
                d_tiny, d_small, d_medium, d_large);
    }

    std::uint32_t counts[4] = {0, 0, 0, 0};
    std::uint64_t product_sums[4] = {0, 0, 0, 0};
    std::uint64_t rowdeg_sums[4] = {0, 0, 0, 0};
    CHECK_CUDA(cudaMemcpyAsync(counts, d_counts, sizeof(counts), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(product_sums, d_product_sums, sizeof(product_sums), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(rowdeg_sums, d_rowdeg_sums, sizeof(rowdeg_sums), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(
        &out.support_outJ_exact, d_support_outj, sizeof(std::uint64_t),
        cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    out.sparse_rows_tiny = counts[0];
    out.sparse_rows_small = counts[1];
    out.sparse_rows_medium = counts[2];
    out.sparse_rows_large = counts[3];
    out.sparse_products_tiny = product_sums[0];
    out.sparse_products_small = product_sums[1];
    out.sparse_products_medium = product_sums[2];
    out.sparse_products_large = product_sums[3];
    out.sparse_rowdeg_large = rowdeg_sums[3];
    out.sparse_rowbin_meta.d_flags_storage = d_flags;
    out.sparse_rowbin_meta.d_tiny_flags = d_tiny;
    out.sparse_rowbin_meta.d_small_flags = d_small;
    out.sparse_rowbin_meta.d_medium_flags = d_medium;
    out.sparse_rowbin_meta.d_large_flags = d_large;
    out.sparse_rowbin_meta.available = d_flags != nullptr;

    CHECK_CUDA(cudaFreeAsync(d_counts, stream));
    CHECK_CUDA(cudaFreeAsync(d_product_sums, stream));
    CHECK_CUDA(cudaFreeAsync(d_rowdeg_sums, stream));
    CHECK_CUDA(cudaFreeAsync(d_support_outj, stream));
}

static inline void populate_bag_stats_and_rowbins(
    BagCSRSelectResult& out,
    cudaStream_t stream,
    const int* d_degree_s,
    const unsigned long long* d_mult_r_y, const unsigned long long* d_mult_s_y,
    const unsigned int* d_max_mult_r, const unsigned int* d_max_mult_s)
{
    constexpr int block = 256;
    const int ny = out.ny;
    unsigned long long* d_bag_outj = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_bag_outj, sizeof(unsigned long long), stream));
    CHECK_CUDA(cudaMemsetAsync(d_bag_outj, 0, sizeof(unsigned long long), stream));
    const int bag_grid = std::max(1, std::min(div_up(ny, block), 65535));
    accumulate_bag_join_cardinality<block><<<bag_grid, block, 0, stream>>>(d_mult_r_y, d_mult_s_y, ny, d_bag_outj);
    CHECK_CUDA(cudaMemcpyAsync(
        &out.bag_outJ_exact, d_bag_outj, sizeof(unsigned long long),
        cudaMemcpyDeviceToHost, stream));

    CHECK_CUDA(cudaMemcpyAsync(&out.max_mult_r, d_max_mult_r, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&out.max_mult_s, d_max_mult_s, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));

    populate_bag_rowbin_metadata(out, d_degree_s, stream);
    out.all_multiplicities_one = out.max_mult_r <= 1u && out.max_mult_s <= 1u;

    CHECK_CUDA(cudaFreeAsync(d_bag_outj, stream));
}

static inline cost_model::CSRSelectResult make_model_shadow(const BagCSRSelectResult& out)
{
    cost_model::CSRSelectResult model;
    model.nx = out.nx;
    model.ny = out.ny;
    model.nz = out.nz;
    model.R_full.nrow = out.nx;
    model.R_full.ncol = out.ny;
    model.R_full.nnz = out.R_full.nnz;
    model.R_full.d_row_ptr = out.R_full.d_row_ptr;
    model.R_full.d_col_idx = out.R_full.d_col_idx;
    model.S_full.nrow = out.ny;
    model.S_full.ncol = out.nz;
    model.S_full.nnz = out.S_full.nnz;
    model.S_full.d_row_ptr = out.S_full.d_row_ptr;
    model.S_full.d_col_idx = out.S_full.d_col_idx;
    model.outJ_exact = out.support_outJ_exact;
    model.outP_est = out.outP_est;
    model.sparse_products_tiny = out.sparse_products_tiny;
    model.sparse_products_small = out.sparse_products_small;
    model.sparse_products_medium = out.sparse_products_medium;
    model.sparse_products_large = out.sparse_products_large;
    model.sparse_rows_tiny = out.sparse_rows_tiny;
    model.sparse_rows_small = out.sparse_rows_small;
    model.sparse_rows_medium = out.sparse_rows_medium;
    model.sparse_rows_large = out.sparse_rows_large;
    model.sparse_rowdeg_large = out.sparse_rowdeg_large;
    return model;
}

static inline void apply_existing_gjp_model(
    BagCSRSelectResult& out,
    int raw_r_count, int raw_s_count,
    int semijoined_raw_s_count,
    int* d_degree_r, int* d_degree_s,
    cudaStream_t stream,
    const cost_model::CostParams& P)
{
    const int nx = out.nx;
    const int ny = out.ny;
    const int nz = out.nz;
    const int nnzR = static_cast<int>(out.R_full.nnz);
    const int nnzS = static_cast<int>(out.S_full.nnz);
    const int words_y = (ny + 31) >> 5;
    const int dense_words_aligned = cost_model::align_up(words_y, 8);
    const int aligned_z = cost_model::align_up(nz, 128);
    out.dense_bitvector_bytes = static_cast<std::size_t>(dense_words_aligned) * aligned_z * sizeof(std::uint32_t);
    out.dense_feasible =
        static_cast<double>(out.dense_bitvector_bytes) <=
        cost_model::DENSE_MEMORY_BUDGET_FRACTION * cost_model::outer_selector_memory_budget_bytes();

    const double pair_space = static_cast<double>(nx) * nz;
    const double lambda = static_cast<double>(out.support_outJ_exact) / std::max(1.0, pair_space);
    out.outP_est = std::min(
        pair_space,
        std::max(1.0, pair_space * cost_model::saturated_poisson_hit_probability(lambda)));

    cost_model::CSRSelectResult model = make_model_shadow(out);
    model.dense_bitvector_bytes = out.dense_bitvector_bytes;
    model.dense_feasible = out.dense_feasible;
    model.est_dense_bitvector_build_lb_ms =
        cost_model::estimate_dense_bitvector_build_lower_bound_ms(nx, ny, nz, nnzR, nnzS, P);
    model.est_sparse_ms = cost_model::estimate_dt_sparsebmm_cost_ms_from_rowbins(model, nx, P);

    const bool shape_skip = cost_model::dense_probe_work_exceeds_reference_crossover(nx, ny, nz);
    if (!out.dense_feasible) {
        const double input_total = static_cast<double>(raw_r_count) + raw_s_count;
        const double classical_outj = cost_model::estimate_classical_outj(
            static_cast<double>(out.support_outJ_exact), raw_r_count, nnzR, semijoined_raw_s_count, nnzS);
        out.est_classical_ms = cost_model::estimate_classical_ms(input_total, classical_outj, P);
        out.est_sparse_mapping_ms = cost_model::estimate_mapping_ms(input_total, P);
        out.est_sparse_ms = model.est_sparse_ms;
        out.base_choice = out.est_classical_ms < out.est_sparse_mapping_ms + out.est_sparse_ms
            ? cost_model::AlgoChoice::ALG_Classical : cost_model::AlgoChoice::ALG_DT_SparseBMM;
        return;
    }

    if (shape_skip || (model.est_sparse_ms > 0.0 && model.est_dense_bitvector_build_lb_ms >= model.est_sparse_ms)) {
        out.base_choice = cost_model::AlgoChoice::ALG_DT_SparseBMM;
        out.est_sparse_ms = model.est_sparse_ms;
        return;
    }

    std::uint64_t* d_wsum_rs = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_wsum_rs, sizeof(std::uint64_t) * words_y, stream));
    CHECK_CUDA(cudaMemsetAsync(d_wsum_rs, 0, sizeof(std::uint64_t) * words_y, stream));
    cost_model::word_sums_rs_only_from_ydeg_degS<<<div_up(ny, 256), 256, 0, stream>>>(
        d_degree_r, d_degree_s, ny, d_wsum_rs);

    float* d_rho_word = nullptr;
    float* d_prefix_rho = nullptr;
    float* d_rho_total = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_rho_word, sizeof(float) * words_y, stream));
    CHECK_CUDA(cudaMallocAsync(&d_prefix_rho, sizeof(float) * words_y, stream));
    CHECK_CUDA(cudaMallocAsync(&d_rho_total, sizeof(float), stream));
    std::uint64_t* d_support_outj = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_support_outj, sizeof(std::uint64_t), stream));
    CHECK_CUDA(cudaMemcpyAsync(
        d_support_outj, &out.support_outJ_exact, sizeof(std::uint64_t),
        cudaMemcpyHostToDevice, stream));
    cost_model::make_word_probs<<<div_up(words_y, 256), 256, 0, stream>>>(
        d_wsum_rs, words_y,
        1.0 / std::max(1.0, static_cast<double>(nnzR) * nnzS),
        d_rho_word, d_support_outj, d_rho_total);
    void* d_scan_temp = nullptr;
    std::size_t scan_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_rho_word, d_prefix_rho, words_y, stream));
    if (scan_bytes > 0) CHECK_CUDA(cudaMallocAsync(&d_scan_temp, scan_bytes, stream));
    CHECK_CUDA(cub::DeviceScan::ExclusiveSum(d_scan_temp, scan_bytes, d_rho_word, d_prefix_rho, words_y, stream));

    std::uint32_t* d_cnt_x = nullptr;
    std::uint32_t* d_cnt_z = nullptr;
    std::uint64_t* d_sum_x = nullptr;
    std::uint64_t* d_sum_z = nullptr;
    int* d_z_degree = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_cnt_x, sizeof(std::uint32_t) * cost_model::NBINS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_cnt_z, sizeof(std::uint32_t) * cost_model::NBINS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_sum_x, sizeof(std::uint64_t) * cost_model::NBINS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_sum_z, sizeof(std::uint64_t) * cost_model::NBINS, stream));
    CHECK_CUDA(cudaMemsetAsync(d_cnt_x, 0, sizeof(std::uint32_t) * cost_model::NBINS, stream));
    CHECK_CUDA(cudaMemsetAsync(d_cnt_z, 0, sizeof(std::uint32_t) * cost_model::NBINS, stream));
    CHECK_CUDA(cudaMemsetAsync(d_sum_x, 0, sizeof(std::uint64_t) * cost_model::NBINS, stream));
    CHECK_CUDA(cudaMemsetAsync(d_sum_z, 0, sizeof(std::uint64_t) * cost_model::NBINS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_z_degree, sizeof(int) * nz, stream));
    CHECK_CUDA(cudaMemsetAsync(d_z_degree, 0, sizeof(int) * nz, stream));
    cost_model::hist_rowdeg_bins_from_rowptr<<<div_up(nx, 256), 256, 0, stream>>>(
        out.R_full.d_row_ptr, nx, d_cnt_x, d_sum_x);
    cost_model::build_zdeg<<<div_up(nnzS, 256), 256, 0, stream>>>(out.S_full.d_col_idx, nnzS, nz, d_z_degree);
    cost_model::hist_deg_bins_from_array<<<div_up(nz, 256), 256, 0, stream>>>(d_z_degree, nz, d_cnt_z, d_sum_z);

    double* d_probe_words = nullptr;
    double* d_outp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_probe_words, sizeof(double), stream));
    CHECK_CUDA(cudaMallocAsync(&d_outp, sizeof(double), stream));
    CHECK_CUDA(cudaMemsetAsync(d_probe_words, 0, sizeof(double), stream));
    CHECK_CUDA(cudaMemsetAsync(d_outp, 0, sizeof(double), stream));
    cost_model::est_probe_words_total_bins_wordwise<<<div_up(cost_model::NBINS * cost_model::NBINS, 256), 256, 0, stream>>>(
        d_cnt_x, d_sum_x, d_cnt_z, d_sum_z,
        d_prefix_rho, words_y, d_rho_total,
        d_probe_words, d_outp);

    double h_probe_words = 0.0;
    double h_outp = out.outP_est;
    CHECK_CUDA(cudaMemcpyAsync(&h_probe_words, d_probe_words, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&h_outp, d_outp, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    out.outP_est = h_outp;
    model.outP_est = h_outp;
    model.est_sparse_ms = cost_model::estimate_dt_sparsebmm_cost_ms_from_rowbins(model, nx, P);
    const double probe_mem_ms = (h_probe_words / static_cast<double>(P.dense_direct_probe_words_s)) * 1.0e3;
    const double store_ms = (h_outp * sizeof(PairXZ)) / (static_cast<double>(P.bw_store_pair_GBps) * 1.0e9) * 1.0e3;
    const double launch_ms = std::max(0.0, static_cast<double>(P.dense_direct_base_ms));
    model.est_dense_ms = probe_mem_ms + store_ms + launch_ms;
    cost_model::estimate_hgemm_cost_from_csr_result(model, nnzR, nnzS, P);
    const bool dense_family_feasible = model.dense_feasible || model.hgemm_feasible;
    const double dense_family_ms =
        model.dense_outer_choice == cost_model::DenseOuterChoice::DENSE_HGEMM
        ? model.est_hgemm_ms : model.est_dense_ms;
    model.choice = dense_family_feasible && dense_family_ms < model.est_sparse_ms
        ? cost_model::AlgoChoice::ALG_DenseWIT : cost_model::AlgoChoice::ALG_DT_SparseBMM;

    out.base_choice = model.choice;
    out.est_sparse_ms = model.est_sparse_ms;

    CHECK_CUDA(cudaFreeAsync(d_wsum_rs, stream));
    CHECK_CUDA(cudaFreeAsync(d_rho_word, stream));
    CHECK_CUDA(cudaFreeAsync(d_prefix_rho, stream));
    CHECK_CUDA(cudaFreeAsync(d_rho_total, stream));
    CHECK_CUDA(cudaFreeAsync(d_support_outj, stream));
    if (d_scan_temp != nullptr) CHECK_CUDA(cudaFreeAsync(d_scan_temp, stream));
    CHECK_CUDA(cudaFreeAsync(d_cnt_x, stream));
    CHECK_CUDA(cudaFreeAsync(d_cnt_z, stream));
    CHECK_CUDA(cudaFreeAsync(d_sum_x, stream));
    CHECK_CUDA(cudaFreeAsync(d_sum_z, stream));
    CHECK_CUDA(cudaFreeAsync(d_z_degree, stream));
    CHECK_CUDA(cudaFreeAsync(d_probe_words, stream));
    CHECK_CUDA(cudaFreeAsync(d_outp, stream));
}

}  // namespace detail

}  // namespace gjp::join_aggregate
