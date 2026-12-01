#pragma once

#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

#include <gjp/engines/dense_wit/dense_wit.cuh>
#include <gjp/engines/dt_sparsebmm/dt_sparsebmm.cuh>
#include <gjp/cost_model/selector.cuh>
#include <gjp/engines/hgemm/materialize.cuh>
#include <gjp/engines/dense_wit/bitvectors.cuh>
#include <gjp/engines/hgemm/csr_to_half.cuh>

#include <bench/multiway/gjp_classical_csr.cuh>
#include <bench/multiway/phj_tr_executor.cuh>

namespace bench::multiway {

static inline std::size_t checked_pair_space(int nx, int nz)
{
    if (nx <= 0 || nz <= 0) return 0;
    const std::size_t x = static_cast<std::size_t>(nx);
    const std::size_t z = static_cast<std::size_t>(nz);
    if (x > std::numeric_limits<std::size_t>::max() / z) {
        throw std::runtime_error("GJP output pair space overflows size_t");
    }
    return x * z;
}

static inline std::size_t read_output_count(int* d_count, cudaStream_t stream, double& d2h_ms)
{
    SyncTimer timer(stream);
    int count = 0;
    CHECK_CUDA(cudaMemcpyAsync(&count, d_count, sizeof(count), cudaMemcpyDeviceToHost, stream));
    d2h_ms = timer.stop();
    if (count < 0) throw std::runtime_error("Negative GJP output count");
    return static_cast<std::size_t>(count);
}

static inline DeviceRelation convert_gjp_pairs(
    gjp::PairXZ* d_pairs, std::size_t count,
    const DeviceRelation& left, const DeviceRelation& right,
    bool swapped,
    double& conversion_ms,
    cudaStream_t stream)
{
    SyncTimer timer(stream);
    DeviceRelation output = pairs_to_relation(
        d_pairs, count,
        left.left_domain, right.right_domain,
        left.name + " x " + right.name,
        stream,
        swapped);
    conversion_ms += timer.stop();
    return output;
}

class GJPExecutor {
public:
    explicit GJPExecutor(cudaStream_t stream)
        : stream_(stream)
    {
        CHECK_CUBLAS(cublasCreate(&cublas_));
        CHECK_CUBLAS(cublasSetMathMode(cublas_, CUBLAS_TENSOR_OP_MATH));
        CHECK_CUBLAS(cublasSetStream(cublas_, stream_));
        warmup();
    }

    DeviceRelation execute(const DeviceRelation& left, const DeviceRelation& right, StageMetrics& metrics, bool)
    {
        // Pass the logical R/S views to the selector and let its outer-domain sweep be the sole physical-orientation decision.
        const int* d_Rx = left.d_left;
        const int* d_Ry = left.d_right;
        const int* d_Sy = right.d_left;
        const int* d_Sz = right.d_right;
        const std::size_t nR = left.size;
        const std::size_t nS = right.size;

        float mapping_opt_ms = 0.0f;
        float csr_ms = 0.0f;
        float cost_model_ms = 0.0f;

        SyncTimer mapping_timer(stream_);
        gjp::cost_model::SelectorOptions selector_options;
        selector_options.orientation = true;
        gjp::cost_model::SelectorTimes selector_times;
        gjp::cost_model::CSRSelectResult selector = gjp::cost_model::select(
            d_Rx, d_Ry, checked_tuple_count(nR, left.name),
            d_Sy, d_Sz, checked_tuple_count(nS, right.name),
            selector_options, selector_times, stream_);
        mapping_opt_ms = selector_times.mapping_ms;
        csr_ms = selector_times.csr_ms;
        cost_model_ms = selector_times.cost_model_ms;
        metrics.mapping_ms = mapping_timer.stop();
        metrics.mapping_dictionary_ms = mapping_opt_ms;
        metrics.csr_build_ms = csr_ms;
        metrics.cost_model_ms = cost_model_ms;

        // Restore pair columns according to the selector's physical view.
        const bool output_swapped = selector.physical_orientation_swapped;

        metrics.nx = static_cast<std::size_t>(output_swapped ? selector.nz : selector.nx);
        metrics.ny = static_cast<std::size_t>(selector.ny);
        metrics.nz = static_cast<std::size_t>(output_swapped ? selector.nx : selector.nz);
        metrics.nnz_left = output_swapped
            ? selector.S_full.nnz
            : selector.R_full.nnz;
        metrics.nnz_right = output_swapped
            ? selector.R_full.nnz
            : selector.S_full.nnz;
        metrics.outJ_exact = selector.outJ_exact;
        metrics.has_outJ_exact = true;
        metrics.outP_est = selector.outP_est;
        metrics.est_classical_ms = selector.est_classical_ms;
        metrics.est_dt_sparsebmm_ms = selector.est_sparse_mapping_ms + selector.est_sparse_ms;
        metrics.est_densewit_ms = selector.est_dense_ms;
        metrics.est_hgemm_ms = selector.est_hgemm_ms;

        if (selector.nx <= 0 || selector.ny <= 0 || selector.nz <= 0) {
            DeviceRelation empty;
            set_output_metadata(empty, left, right);
            metrics.selected_strategy = "Empty";
            selector.free_all_async(stream_);
            return empty;
        }

        if (selector.choice == gjp::cost_model::AlgoChoice::ALG_Classical) {
            return run_classical_on_csr(selector, left, right, output_swapped, metrics);
        }

        gjp::PairXZ* d_pairs = nullptr;
        int* d_count = nullptr;
        std::size_t count = 0;
        if (selector.choice == gjp::cost_model::AlgoChoice::ALG_DT_SparseBMM) {
            metrics.selected_strategy = "DT-SparseBMM";
            run_dt_sparsebmm(selector, d_pairs, d_count, count, metrics);
        } else if (selector.dense_outer_choice == gjp::cost_model::DenseOuterChoice::DENSE_HGEMM) {
            metrics.selected_strategy = "HGEMM";
            run_hgemm(selector, d_pairs, d_count, count, metrics);
        } else {
            metrics.selected_strategy = "DenseWIT";
            run_densewit(selector, d_pairs, d_count, count, metrics);
        }

        DeviceRelation output = convert_gjp_pairs(
            d_pairs, count,
            left, right,
            output_swapped,
            metrics.next_stage_conversion_ms,
            stream_);
        if (d_pairs != nullptr) CHECK_CUDA(cudaFreeAsync(d_pairs, stream_));
        if (d_count != nullptr) CHECK_CUDA(cudaFreeAsync(d_count, stream_));
        selector.free_all_async(stream_);
        return output;
    }

    void print_planner_summary(const MultiwayDataset&) const
    {
        std::cout << "[Multiway GJP Configuration]\n";
        std::cout << "binary = gjp_multiway --method=gjp\n";
        std::cout << "classical_on_csr = 1\n";
        std::cout << "selector_orientation = 1\n";
    }

    void finish()
    {
        if (cublas_ != nullptr) {
            CHECK_CUBLAS(cublasDestroy(cublas_));
            cublas_ = nullptr;
        }
    }

private:
    static void set_output_metadata(DeviceRelation& output, const DeviceRelation& left, const DeviceRelation& right)
    {
        output.left_domain = left.left_domain;
        output.right_domain = right.right_domain;
        output.name = left.name + " x " + right.name;
    }

    static void record_phj_timing(const PHJStageTiming& timing, StageMetrics& metrics)
    {
        metrics.execution_ms = timing.estimate_ms + timing.join_ms;
        metrics.materialization_ms += timing.dedup_ms;
        metrics.output_count_d2h_ms = timing.output_count_d2h_ms;
        metrics.excluded_wall_ms += timing.excluded_wall_ms;
        metrics.phj_retry_occurred = timing.retry_occurred;
        metrics.phj_initial_capacity = timing.initial_capacity;
        metrics.phj_retry_capacity = timing.retry_capacity;
        metrics.phj_discarded_first_attempt_ms = timing.discarded_first_attempt_ms;
        metrics.phj_discarded_first_execution_ms = timing.discarded_first_execution_ms;
        metrics.phj_discarded_first_count_d2h_ms = timing.discarded_first_count_d2h_ms;
        metrics.phj_retry_execution_ms = timing.retry_execution_ms;
    }

    DeviceRelation run_classical_on_csr(
        gjp::cost_model::CSRSelectResult& selector,
        const DeviceRelation& left, const DeviceRelation& right,
        bool swapped,
        StageMetrics& metrics)
    {
        metrics.selected_strategy = "Classical-on-CSR(PHJ-TR+dedup)";
        SyncTimer expansion_timer(stream_);
        DeviceRelation encoded_R = expand_classical_csr(selector.R_full, "mapped-R", stream_);
        DeviceRelation encoded_S = expand_classical_csr(selector.S_full, "mapped-S", stream_);
        metrics.csr_expansion_ms = expansion_timer.stop();

        PHJStageTiming timing;
        DeviceRelation encoded_output = run_phj_stage(encoded_R, encoded_S, true, timing, stream_);
        set_output_metadata(encoded_output, left, right);
        if (swapped) std::swap(encoded_output.d_left, encoded_output.d_right);
        record_phj_timing(timing, metrics);
        encoded_R.free_async(stream_);
        encoded_S.free_async(stream_);

        const int* logical_left_dictionary = swapped
            ? selector.d_ID2V_z
            : selector.d_ID2V_x;
        const int* logical_right_dictionary = swapped
            ? selector.d_ID2V_x
            : selector.d_ID2V_z;
        SyncTimer decode_timer(stream_);
        DeviceRelation output = decode_classical_csr_output(
            encoded_output,
            logical_left_dictionary, logical_right_dictionary,
            stream_);
        metrics.next_stage_conversion_ms += decode_timer.stop();
        encoded_output.free_async(stream_);
        selector.free_all_async(stream_);
        return output;
    }

    void run_dt_sparsebmm(
        const gjp::cost_model::CSRSelectResult& selector,
        gjp::PairXZ*& d_pairs, int*& d_count,
        std::size_t& count,
        StageMetrics& metrics)
    {
        const std::size_t pair_space = checked_pair_space(selector.nx, selector.nz);
        const double allocation_hint = selector.outP_est * 1.3;
        const std::size_t capacity = std::max<std::size_t>(
            1, std::min(pair_space, static_cast<std::size_t>(std::ceil(allocation_hint))));
        if (capacity > static_cast<std::size_t>(INT_MAX)) {
            throw std::runtime_error("DT-SparseBMM output capacity exceeds int32 counter");
        }

        SyncTimer allocation_timer(stream_);
        CHECK_CUDA(cudaMallocAsync(&d_pairs, sizeof(gjp::PairXZ) * capacity, stream_));
        CHECK_CUDA(cudaMallocAsync(&d_count, sizeof(int), stream_));
        CHECK_CUDA(cudaMemsetAsync(d_count, 0, sizeof(int), stream_));
        metrics.materialization_ms += allocation_timer.stop();

        SyncTimer execution_timer(stream_);
        gjp::dt_sparsebmm::launch(
            selector.nx, selector.nz, gjp::dt_sparsebmm::multiprocessor_count(),
            selector.R_full.d_row_ptr, selector.R_full.d_col_idx,
            selector.S_full.d_row_ptr, selector.S_full.d_col_idx,
            selector.d_ID2V_x, selector.d_ID2V_z,
            d_pairs, d_count,
            stream_,
            &selector.sparse_rowbin_meta,
            static_cast<int>(selector.R_full.nnz),
            selector.sparse_products_large,
            selector.sparse_rowdeg_large);
        metrics.execution_ms = execution_timer.stop();
        count = read_output_count(d_count, stream_, metrics.output_count_d2h_ms);
        metrics.excluded_wall_ms += metrics.output_count_d2h_ms;
        if (count > capacity) {
            throw std::runtime_error("DT-SparseBMM output estimate was smaller than actual output");
        }
    }

    void warmup()
    {
        constexpr int dim = 16;
        half* d_A = nullptr;
        half* d_B = nullptr;
        float* d_C = nullptr;
        CHECK_CUDA(cudaMallocAsync(&d_A, sizeof(half) * dim * dim, stream_));
        CHECK_CUDA(cudaMallocAsync(&d_B, sizeof(half) * dim * dim, stream_));
        CHECK_CUDA(cudaMallocAsync(&d_C, sizeof(float) * dim * dim, stream_));
        CHECK_CUDA(cudaMemsetAsync(d_A, 0, sizeof(half) * dim * dim, stream_));
        CHECK_CUDA(cudaMemsetAsync(d_B, 0, sizeof(half) * dim * dim, stream_));
        CHECK_CUDA(cudaMemsetAsync(d_C, 0, sizeof(float) * dim * dim, stream_));
        float alpha = 1.0f;
        float beta = 0.0f;
        CHECK_CUBLAS(cublasGemmEx(
            cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
            dim, dim, dim,
            &alpha,
            d_A, CUDA_R_16F, dim,
            d_B, CUDA_R_16F, dim,
            &beta,
            d_C, CUDA_R_32F, dim,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        CHECK_CUDA(cudaFreeAsync(d_A, stream_));
        CHECK_CUDA(cudaFreeAsync(d_B, stream_));
        CHECK_CUDA(cudaFreeAsync(d_C, stream_));
        CHECK_CUDA(cudaStreamSynchronize(stream_));
    }

    void run_densewit(
        const gjp::cost_model::CSRSelectResult& selector,
        gjp::PairXZ*& d_pairs, int*& d_count,
        std::size_t& count,
        StageMetrics& metrics)
    {
        const std::size_t capacity = checked_pair_space(selector.nx, selector.nz);
        if (capacity > static_cast<std::size_t>(INT_MAX)) {
            throw std::runtime_error("DenseWIT output pair space exceeds int32 counter");
        }

        SyncTimer build_timer(stream_);
        std::uint32_t* d_S_bitvectors = nullptr;
        int* d_S_dense_id2v_z = nullptr;
        int dense_words = 0;
        int aligned_z = 0;
        gjp::dense_wit::build_bitvectors(
            selector.S_full.d_row_ptr, selector.S_full.d_col_idx,
            selector.nz, selector.ny,
            dense_words, aligned_z,
            d_S_bitvectors, d_S_dense_id2v_z,
            stream_);
        std::uint32_t* d_R_bitvectors = nullptr;
        int* d_R_dense_id2v_x = nullptr;
        int aligned_x = 0;
        int dense_words_R = 0;
        gjp::dense_wit::build_bitvectors_transposed(
            selector.R_full.d_row_ptr, selector.R_full.d_col_idx,
            selector.nx, selector.ny,
            dense_words_R, aligned_x,
            d_R_bitvectors, d_R_dense_id2v_x,
            stream_);
        if (dense_words != dense_words_R) {
            throw std::runtime_error("DenseWIT R/S bitvector lengths differ");
        }
        CHECK_CUDA(cudaMallocAsync(&d_pairs, sizeof(gjp::PairXZ) * capacity, stream_));
        CHECK_CUDA(cudaMallocAsync(&d_count, sizeof(int), stream_));
        CHECK_CUDA(cudaMemsetAsync(d_count, 0, sizeof(int), stream_));
        metrics.materialization_ms += build_timer.stop();

        SyncTimer execution_timer(stream_);
        const dim3 grid(
            gjp::div_up(selector.nx, gjp::dense_wit::X_TILE),
            gjp::div_up(selector.nz, gjp::dense_wit::Z_TILE));
        gjp::dense_wit::tiled_kernel<<<grid, 256, 0, stream_>>>(
            selector.nx, selector.nz,
            aligned_x, aligned_z, dense_words,
            d_R_bitvectors, d_S_bitvectors,
            d_S_dense_id2v_z,
            selector.d_ID2V_x, selector.d_ID2V_z,
            d_pairs, d_count);
        CHECK_CUDA(cudaGetLastError());
        metrics.execution_ms = execution_timer.stop();
        count = read_output_count(d_count, stream_, metrics.output_count_d2h_ms);
        metrics.excluded_wall_ms += metrics.output_count_d2h_ms;

        CHECK_CUDA(cudaFreeAsync(d_R_bitvectors, stream_));
        CHECK_CUDA(cudaFreeAsync(d_R_dense_id2v_x, stream_));
        CHECK_CUDA(cudaFreeAsync(d_S_bitvectors, stream_));
        CHECK_CUDA(cudaFreeAsync(d_S_dense_id2v_z, stream_));
    }

    void run_hgemm(
        const gjp::cost_model::CSRSelectResult& selector,
        gjp::PairXZ*& d_pairs, int*& d_count,
        std::size_t& count,
        StageMetrics& metrics)
    {
        const std::size_t capacity = checked_pair_space(selector.nx, selector.nz);
        if (capacity > static_cast<std::size_t>(INT_MAX)) {
            throw std::runtime_error("HGEMM output pair space exceeds int32 counter");
        }

        half* d_R = nullptr;
        half* d_S = nullptr;
        float* d_C = nullptr;
        SyncTimer build_timer(stream_);
        CHECK_CUDA(cudaMallocAsync(&d_R, sizeof(half) * static_cast<std::size_t>(selector.nx) * selector.ny, stream_));
        CHECK_CUDA(cudaMallocAsync(&d_S, sizeof(half) * static_cast<std::size_t>(selector.ny) * selector.nz, stream_));
        CHECK_CUDA(cudaMallocAsync(&d_C, sizeof(float) * capacity, stream_));
        CHECK_CUDA(cudaMemsetAsync(
            d_R,
            0,
            sizeof(half) * static_cast<std::size_t>(selector.nx) * selector.ny,
            stream_));
        CHECK_CUDA(cudaMemsetAsync(
            d_S,
            0,
            sizeof(half) * static_cast<std::size_t>(selector.ny) * selector.nz,
            stream_));
        CHECK_CUDA(cudaMemsetAsync(d_C, 0, sizeof(float) * capacity, stream_));
        gjp::hgemm::csr_to_half_kernel<<<selector.nx, 512, 0, stream_>>>(
            selector.R_full.d_row_ptr, selector.R_full.d_col_idx,
            selector.nx, selector.ny,
            d_R);
        gjp::hgemm::csr_to_half_kernel<<<selector.ny, 512, 0, stream_>>>(
            selector.S_full.d_row_ptr, selector.S_full.d_col_idx,
            selector.ny, selector.nz,
            d_S);
        CHECK_CUDA(cudaGetLastError());
        metrics.materialization_ms += build_timer.stop();

        SyncTimer execution_timer(stream_);
        float alpha = 1.0f;
        float beta = 0.0f;
        CHECK_CUBLAS(cublasGemmEx(
            cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
            selector.nz, selector.nx, selector.ny,
            &alpha,
            d_S, CUDA_R_16F, selector.nz,
            d_R, CUDA_R_16F, selector.ny,
            &beta,
            d_C, CUDA_R_32F, selector.nz,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        metrics.execution_ms = execution_timer.stop();

        SyncTimer materialization_timer(stream_);
        CHECK_CUDA(cudaMallocAsync(&d_pairs, sizeof(gjp::PairXZ) * capacity, stream_));
        CHECK_CUDA(cudaMallocAsync(&d_count, sizeof(int), stream_));
        CHECK_CUDA(cudaMemsetAsync(d_count, 0, sizeof(int), stream_));
        const int block = 512;
        const int grid = static_cast<int>((capacity + block - 1) / block);
        gjp::hgemm::materialize_kernel<<<grid, block, 0, stream_>>>(
            selector.nx, selector.nz,
            d_C,
            selector.d_ID2V_x, selector.d_ID2V_z,
            d_pairs, d_count);
        CHECK_CUDA(cudaGetLastError());
        metrics.materialization_ms += materialization_timer.stop();
        count = read_output_count(d_count, stream_, metrics.output_count_d2h_ms);
        metrics.excluded_wall_ms += metrics.output_count_d2h_ms;

        CHECK_CUDA(cudaFreeAsync(d_R, stream_));
        CHECK_CUDA(cudaFreeAsync(d_S, stream_));
        CHECK_CUDA(cudaFreeAsync(d_C, stream_));
    }

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
};

}  // namespace bench::multiway
