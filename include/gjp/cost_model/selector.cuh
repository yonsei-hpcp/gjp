#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/block/block_reduce.cuh>

#include <gjp/common/types.hpp>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/cost_model/params.hpp>
#include <gjp/cost_model/result.cuh>
#include <gjp/cost_model/feasibility.cuh>
#include <gjp/cost_model/stats_kernels.cuh>
#include <gjp/cost_model/estimators.cuh>
#include <gjp/cost_model/rowbin_stats.cuh>
#include <gjp/mapping/primitives.cuh>
#include <gjp/mapping/semijoin.cuh>
#include <gjp/mapping/id_mapping.cuh>
#include <gjp/mapping/csr_builder.cuh>
#include <gjp/engines/dt_sparsebmm/rowbin.cuh>

namespace gjp::cost_model {

struct SelectorOptions {
    bool orientation = false;
    CostParams params = RTX3090;
};

struct SelectorTimes {
    float mapping_ms = 0.0f;
    float csr_ms = 0.0f;
    float cost_model_ms = 0.0f;
    double classical_or_sparse_ms = 0.0;
};

namespace detail {

class SelectorPass {
public:
    SelectorPass(const SelectorOptions& options, cudaStream_t stream)
        : P_(options.params), stream_(stream) {}

    CSRSelectResult run(
        const int* d_Rx, const int* d_Ry, int nR,
        const int* d_Sy, const int* d_Sz, int nS,
        SelectorTimes& times)
    {
        nR_ = nR;
        nS_ = nS;
        if (!map_to_csrs(d_Rx, d_Ry, nR, d_Sy, d_Sz, nS)) return out_;

        cost_model_timer_.start_timing(stream_);
        nx_ = out_.nx;
        ny_ = out_.ny;
        nz_ = out_.nz;
        nnzR_ = (int)out_.R_full.nnz;
        nnzS_ = (int)out_.S_full.nnz;

        check_dense_feasibility();
        if (!out_.dense_feasible) {
            classical_or_sparse(times);
            return out_;
        }
        full_model(times);
        return out_;
    }

private:
    bool map_to_csrs(const int* d_Rx, const int* d_Ry, int nR, const int* d_Sy, const int* d_Sz, int nS)
    {
        y_mapping_timer_.start_timing(stream_);
        if (nR <= 0) return false;

        mapping::YMappingResult y_mapping = mapping::map_y_from_R_sort_unique(d_Ry, d_Rx, nR, stream_);
        out_.ny = y_mapping.num_uniq_y;
        if (out_.ny <= 0) return false;
        y_mapping_timer_.stop_timing_async(stream_);

        R_csr_timer_.start_timing(stream_);
        auto Rcsr = mapping::build_unique_csr_from_y_sorted_rawx(
            y_mapping.d_raw_Rx_sorted, y_mapping.d_R_yid, nR, stream_);
        out_.R_full.d_row_ptr = Rcsr.d_row_ptr;
        out_.R_full.d_col_idx = Rcsr.d_col_idx;
        out_.R_full.nrow      = Rcsr.num_uniq_x;
        out_.R_full.ncol      = out_.ny;
        out_.R_full.nnz       = Rcsr.nnz;
        out_.nx               = Rcsr.num_uniq_x;
        out_.d_ID2V_x         = Rcsr.d_ID2V_x;

        CHECK_CUDA(cudaFreeAsync((void*)y_mapping.d_raw_Rx_sorted, stream_));
        CHECK_CUDA(cudaFreeAsync((void*)y_mapping.d_R_yid, stream_));
        y_mapping.d_raw_Rx_sorted = nullptr;
        y_mapping.d_R_yid = nullptr;

        R_csr_timer_.stop_timing_async(stream_);

        S_semijoin_timer_.start_timing(stream_);

        mapping::SemijoinSResult sj = mapping::semijoin_S_cuco_hash(
            d_Sy, d_Sz, nS, y_mapping.d_y_unique, y_mapping.num_uniq_y, stream_);
        CHECK_CUDA(cudaFreeAsync(y_mapping.d_y_unique, stream_));
        y_mapping.d_y_unique = nullptr;

        S_semijoin_timer_.stop_timing_async(stream_);

        S_csr_timer_.start_timing(stream_);
        mapping::CSR_YxZ_Result Sres = mapping::build_unique_csr_YxZ_from_semijoined_S(
            sj.d_S_yid, sj.d_Sz, sj.nS,
            out_.ny,
            stream_);
        S_csr_timer_.stop_timing_async(stream_);

        cudafree_timer_.start_timing(stream_);

        CHECK_CUDA(cudaFreeAsync(sj.d_S_yid, stream_));
        CHECK_CUDA(cudaFreeAsync(sj.d_Sz, stream_));
        sj.d_S_yid = nullptr;
        sj.d_Sz = nullptr;

        out_.S_full.d_row_ptr = Sres.d_row_ptr;
        out_.S_full.d_col_idx = Sres.d_col_idx;
        out_.S_full.nrow      = out_.ny;
        out_.S_full.ncol      = Sres.nz;
        out_.S_full.nnz       = Sres.nnz;
        out_.nz               = Sres.nz;
        out_.d_ID2V_z         = Sres.d_ID2V_z;

        out_.R_mapped_size = (size_t)nR;
        out_.S_mapped_size = (size_t)sj.nS;
        semijoined_nS_ = sj.nS;

        cudafree_timer_.stop_timing_async(stream_);
        return true;
    }

    void read_mapping_times(SelectorTimes& times) const {
        times.mapping_ms =
            y_mapping_timer_.elapsed_time_after_sync() +
            S_semijoin_timer_.elapsed_time_after_sync() +
            cudafree_timer_.elapsed_time_after_sync();
        times.csr_ms = R_csr_timer_.elapsed_time_after_sync() + S_csr_timer_.elapsed_time_after_sync();
    }

    void finish_timing(SelectorTimes& times) {
        cost_model_timer_.stop_timing_async(stream_);
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        read_mapping_times(times);
        times.cost_model_ms = cost_model_timer_.elapsed_time_after_sync();
    }

    void check_dense_feasibility() {
        words_y_ = (ny_ + 31) >> 5;
        const int dense_bitvector_len_aligned = align_up(words_y_, 8);

        const int dim_z_aligned = align_up(nz_, 128);
        out_.dense_bitvector_bytes = (size_t)dense_bitvector_len_aligned * (size_t)dim_z_aligned * sizeof(uint32_t);
        out_.dense_feasible = (double)out_.dense_bitvector_bytes <= DENSE_MEMORY_BUDGET_FRACTION * outer_selector_memory_budget_bytes();
        out_.est_dense_bitvector_build_lb_ms =
            estimate_dense_bitvector_build_lower_bound_ms(nx_, ny_, nz_, nnzR_, nnzS_, P_);

        skip_dense_cost_model_ =
            dense_probe_work_exceeds_reference_crossover(nx_, ny_, nz_);
        out_.skipped_dense_cost_by_shape = skip_dense_cost_model_;
        unit_degree_s_ = csr_has_unit_row_degree(out_.S_full, stream_);
    }

    void classical_or_sparse(SelectorTimes& times) {
        Scratch s;
        StreamTimer rowbin_stats_timer;
        rowbin_stats_timer.start_timing(stream_);
        rowbin_statistics(s);
        rowbin_stats_timer.stop_timing_async(stream_);
        estimate_output_and_sparse(s);
        out_.hgemm_feasible = false;
        out_.used_classical_or_sparse_path = true;

        out_.outJ_classical_est = estimate_classical_outj(
            static_cast<double>(out_.outJ_exact), nR_, nnzR_, semijoined_nS_, nnzS_);
        const double input_tuples_total = (double)nR_ + (double)nS_;
        out_.est_classical_ms = estimate_classical_ms(input_tuples_total, out_.outJ_classical_est, P_);
        out_.est_sparse_mapping_ms = estimate_mapping_ms(input_tuples_total, P_);
        out_.choice = (out_.est_classical_ms < out_.est_sparse_mapping_ms + out_.est_sparse_ms)
            ? AlgoChoice::ALG_Classical
            : AlgoChoice::ALG_DT_SparseBMM;

        release(s);
        finish_timing(times);

        const double rowbin_stats_time_ms = rowbin_stats_timer.elapsed_time_after_sync();
        times.classical_or_sparse_ms = rowbin_stats_time_ms;
        std::cout<<"Time breakdown"<<": \n"
                    <<"\t rowbin_stats="<<rowbin_stats_time_ms<<" ms\n"
                    <<"\t free time="<<times.cost_model_ms - rowbin_stats_time_ms<<" ms\n"
                    <<"\t total="<<times.classical_or_sparse_ms<<" ms\n";
    }

    // Full model: DT-SparseBMM, then DenseWIT and HGEMM
    struct Scratch {
        int* d_ydeg = nullptr;
        int* d_degS = nullptr;
        uint64_t* d_wsumRS = nullptr;
        uint64_t* d_outJ = nullptr;

        float* d_rho_word = nullptr;
        float* d_prefix_rho = nullptr;
        float* d_rho_total = nullptr;
        uint32_t* d_cntX = nullptr;
        uint32_t* d_cntZ = nullptr;
        uint64_t* d_sumX = nullptr;
        uint64_t* d_sumZ = nullptr;
        int* d_zdeg = nullptr;
        double* d_probe_words_total = nullptr;
        double* d_outP_estimated = nullptr;
        void* d_prefix_tmp = nullptr;
        size_t prefix_tmp_bytes = 0;

        uint8_t* d_sparse_rowbin_flags_storage = nullptr;
        uint8_t* d_sparse_tiny_flags = nullptr;
        uint8_t* d_sparse_small_flags = nullptr;
        uint8_t* d_sparse_medium_flags = nullptr;
        uint8_t* d_sparse_large_flags = nullptr;
        uint32_t* d_sparse_rowbin_counts = nullptr;
        uint64_t* d_sparse_rowbin_product_sums = nullptr;
        uint64_t* d_sparse_rowbin_rowdeg_sums = nullptr;

        double h_outP_estimated = 0.0;
        double h_probe_words_total = 0.0;
        uint64_t h_outJ = 0;
        uint32_t h_sparse_rowbin_counts[4] = {0, 0, 0, 0};
        uint64_t h_sparse_rowbin_product_sums[4] = {0, 0, 0, 0};
        uint64_t h_sparse_rowbin_rowdeg_sums[4] = {0, 0, 0, 0};
    };

    void full_model(SelectorTimes& times) {
        Scratch s;

        rowbin_statistics(s);
        estimate_output_and_sparse(s);

        if (!skip_dense_cost_model_ &&
            out_.est_sparse_ms > 0.0 &&
            out_.est_dense_bitvector_build_lb_ms >= out_.est_sparse_ms) {
            skip_dense_cost_model_ = true;
        }
        out_.skipped_dense_cost_by_shape = skip_dense_cost_model_;

        if (!skip_dense_cost_model_) dense_word_statistics(s);
        decide(s);
        release(s);
        finish_timing(times);
    }

    // OUT_J, the per-bin rows and products, and the per-row bin flags.
    void rowbin_statistics(Scratch& s) {
        const int nx = nx_, ny = ny_, nnzR = nnzR_;
        if (unit_degree_s_) {
            populate_dt_sparsebmm_rowbin_metadata_unit_s(
                out_, stream_, /*retain_rowbin_flags=*/true);
            s.h_outJ = out_.outJ_exact;
            return;
        }
        CHECK_CUDA(cudaMallocAsync(&s.d_degS, sizeof(int) * ny, stream_));
        degS_from_rowptr<<<div_up(ny, 256), 256, 0, stream_>>>(out_.S_full.d_row_ptr, ny, s.d_degS);

        CHECK_CUDA(cudaMallocAsync(&s.d_outJ, sizeof(uint64_t), stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_outJ, 0, sizeof(uint64_t), stream_));

        CHECK_CUDA(cudaMallocAsync(&s.d_sparse_rowbin_flags_storage, sizeof(uint8_t) * (size_t)nx * 4u, stream_));
        s.d_sparse_tiny_flags = s.d_sparse_rowbin_flags_storage;
        s.d_sparse_small_flags = s.d_sparse_tiny_flags + nx;
        s.d_sparse_medium_flags = s.d_sparse_small_flags + nx;
        s.d_sparse_large_flags = s.d_sparse_medium_flags + nx;
        CHECK_CUDA(cudaMallocAsync(&s.d_sparse_rowbin_counts, sizeof(uint32_t) * 4, stream_));
        CHECK_CUDA(cudaMallocAsync(&s.d_sparse_rowbin_product_sums, sizeof(uint64_t) * 4, stream_));
        CHECK_CUDA(cudaMallocAsync(&s.d_sparse_rowbin_rowdeg_sums, sizeof(uint64_t) * 4, stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_sparse_rowbin_flags_storage, 0, sizeof(uint8_t) * (size_t)nx * 4u, stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_sparse_rowbin_counts, 0, sizeof(uint32_t) * 4, stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_sparse_rowbin_product_sums, 0, sizeof(uint64_t) * 4, stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_sparse_rowbin_rowdeg_sums, 0, sizeof(uint64_t) * 4, stream_));

        if (dt_sparsebmm::use_block_parallel_rowbin(nx, nnzR)) {
            accumulate_sparse_rowbin_stats_block_degs<true>
                <<<nx, SPARSE_ROWBIN_BLOCK_THREADS, 0, stream_>>>(
                    nx,
                    out_.R_full.d_row_ptr, out_.R_full.d_col_idx,
                    s.d_degS,
                    dt_sparsebmm::TINY_PRODUCTS_THRESHOLD,
                    dt_sparsebmm::SMALL_PRODUCTS_THRESHOLD,
                    dt_sparsebmm::MEDIUM_PRODUCTS_THRESHOLD,
                    s.d_sparse_rowbin_counts,
                    s.d_sparse_rowbin_product_sums, s.d_sparse_rowbin_rowdeg_sums,
                    s.d_outJ,
                    s.d_sparse_tiny_flags, s.d_sparse_small_flags,
                    s.d_sparse_medium_flags, s.d_sparse_large_flags);
        } else {
            accumulate_sparse_rowbin_stats_from_csr_degs<256, true>
                <<<div_up(nx, 256), 256, 0, stream_>>>(
                    nx,
                    out_.R_full.d_row_ptr, out_.R_full.d_col_idx,
                    s.d_degS,
                    dt_sparsebmm::TINY_PRODUCTS_THRESHOLD,
                    dt_sparsebmm::SMALL_PRODUCTS_THRESHOLD,
                    dt_sparsebmm::MEDIUM_PRODUCTS_THRESHOLD,
                    s.d_sparse_rowbin_counts,
                    s.d_sparse_rowbin_product_sums, s.d_sparse_rowbin_rowdeg_sums,
                    s.d_outJ,
                    s.d_sparse_tiny_flags, s.d_sparse_small_flags,
                    s.d_sparse_medium_flags, s.d_sparse_large_flags);
        }
        CHECK_CUDA(cudaGetLastError());

        CHECK_CUDA(cudaMemcpyAsync(
            s.h_sparse_rowbin_counts, s.d_sparse_rowbin_counts,
            sizeof(uint32_t) * 4, cudaMemcpyDeviceToHost, stream_));
        CHECK_CUDA(cudaMemcpyAsync(
            s.h_sparse_rowbin_product_sums, s.d_sparse_rowbin_product_sums,
            sizeof(uint64_t) * 4, cudaMemcpyDeviceToHost, stream_));
        CHECK_CUDA(cudaMemcpyAsync(
            s.h_sparse_rowbin_rowdeg_sums, s.d_sparse_rowbin_rowdeg_sums,
            sizeof(uint64_t) * 4, cudaMemcpyDeviceToHost, stream_));
        CHECK_CUDA(cudaMemcpyAsync(&s.h_outJ, s.d_outJ, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_));
        CHECK_CUDA(cudaStreamSynchronize(stream_));

        out_.sparse_rows_tiny = s.h_sparse_rowbin_counts[0];
        out_.sparse_rows_small = s.h_sparse_rowbin_counts[1];
        out_.sparse_rows_medium = s.h_sparse_rowbin_counts[2];
        out_.sparse_rows_large = s.h_sparse_rowbin_counts[3];
        out_.sparse_products_tiny = s.h_sparse_rowbin_product_sums[0];
        out_.sparse_products_small = s.h_sparse_rowbin_product_sums[1];
        out_.sparse_products_medium = s.h_sparse_rowbin_product_sums[2];
        out_.sparse_products_large = s.h_sparse_rowbin_product_sums[3];
        out_.sparse_rowdeg_large = s.h_sparse_rowbin_rowdeg_sums[3];
        out_.sparse_rowbin_meta.d_flags_storage = s.d_sparse_rowbin_flags_storage;
        out_.sparse_rowbin_meta.d_tiny_flags = s.d_sparse_tiny_flags;
        out_.sparse_rowbin_meta.d_small_flags = s.d_sparse_small_flags;
        out_.sparse_rowbin_meta.d_medium_flags = s.d_sparse_medium_flags;
        out_.sparse_rowbin_meta.d_large_flags = s.d_sparse_large_flags;
        out_.sparse_rowbin_meta.available = true;
    }

    // OUT_P from the overall join probability
    void estimate_output_and_sparse(Scratch& s) {
        const int nx = nx_, nz = nz_;
        out_.outJ_exact = s.h_outJ;
        const double pair_space = (double)nx * (double)nz;
        const double lambda_pair = (double)s.h_outJ / std::max(1.0, pair_space);
        out_.outP_est = std::min(
            pair_space,
            std::max(1.0, pair_space * saturated_poisson_hit_probability(lambda_pair)));
        out_.est_sparse_ms = estimate_dt_sparsebmm_cost_ms_from_rowbins(out_, nx, P_);
    }

    // Per-word join probabilities and x/z degree groups give the probed words and a OUT_P.
    void dense_word_statistics(Scratch& s) {
        const int nx = nx_, ny = ny_, nz = nz_, nnzR = nnzR_, nnzS = nnzS_;
        const int words_y = words_y_;
        if (!s.d_degS) {
            CHECK_CUDA(cudaMallocAsync(&s.d_degS, sizeof(int) * ny, stream_));
            degS_from_rowptr<<<div_up(ny, 256), 256, 0, stream_>>>(out_.S_full.d_row_ptr, ny, s.d_degS);
        }
        if (!s.d_outJ) {
            CHECK_CUDA(cudaMallocAsync(&s.d_outJ, sizeof(uint64_t), stream_));
            CHECK_CUDA(cudaMemcpyAsync(s.d_outJ, &s.h_outJ, sizeof(uint64_t), cudaMemcpyHostToDevice, stream_));
        }
        CHECK_CUDA(cudaMallocAsync(&s.d_ydeg, sizeof(int) * ny, stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_ydeg, 0, sizeof(int) * ny, stream_));
        CHECK_CUDA(cudaMallocAsync(&s.d_wsumRS, sizeof(uint64_t) * words_y, stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_wsumRS, 0, sizeof(uint64_t) * words_y, stream_));
        hist_ydeg_from_Rcol<<<div_up(nnzR, 256), 256, 0, stream_>>>(out_.R_full.d_col_idx, nnzR, ny, s.d_ydeg);
        word_sums_rs_only_from_ydeg_degS<<<div_up(ny, 256), 256, 0, stream_>>>(s.d_ydeg, s.d_degS, ny, s.d_wsumRS);

        CHECK_CUDA(cudaMallocAsync(&s.d_rho_word, sizeof(float) * words_y, stream_));
        CHECK_CUDA(cudaMallocAsync(&s.d_prefix_rho, sizeof(float) * words_y, stream_));
        CHECK_CUDA(cudaMallocAsync(&s.d_rho_total, sizeof(float), stream_));

        const double nnzR_d = (double)nnzR;
        const double nnzS_d = (double)nnzS;
        const double inv_nnzRnnzS = 1.0 / (nnzR_d * nnzS_d);
        make_word_probs<<<div_up(words_y, 256), 256, 0, stream_>>>(
            s.d_wsumRS, words_y, inv_nnzRnnzS,
            s.d_rho_word, s.d_outJ, s.d_rho_total);
        CHECK_CUDA(cub::DeviceScan::ExclusiveSum(
            nullptr, s.prefix_tmp_bytes, s.d_rho_word, s.d_prefix_rho, words_y, stream_));
        CHECK_CUDA(cudaMallocAsync(&s.d_prefix_tmp, s.prefix_tmp_bytes, stream_));
        CHECK_CUDA(cub::DeviceScan::ExclusiveSum(
            s.d_prefix_tmp, s.prefix_tmp_bytes, s.d_rho_word, s.d_prefix_rho, words_y, stream_));

        CHECK_CUDA(cudaMallocAsync(&s.d_cntX, sizeof(uint32_t) * NBINS, stream_));
        CHECK_CUDA(cudaMallocAsync(&s.d_sumX, sizeof(uint64_t) * NBINS, stream_));
        CHECK_CUDA(cudaMallocAsync(&s.d_cntZ, sizeof(uint32_t) * NBINS, stream_));
        CHECK_CUDA(cudaMallocAsync(&s.d_sumZ, sizeof(uint64_t) * NBINS, stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_cntX, 0, sizeof(uint32_t) * NBINS, stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_sumX, 0, sizeof(uint64_t) * NBINS, stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_cntZ, 0, sizeof(uint32_t) * NBINS, stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_sumZ, 0, sizeof(uint64_t) * NBINS, stream_));

        CHECK_CUDA(cudaMallocAsync(&s.d_zdeg, sizeof(int) * nz, stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_zdeg, 0, sizeof(int) * nz, stream_));

        {
            const int block = 256;
            hist_rowdeg_bins_from_rowptr<<<div_up(nx, block), block, 0, stream_>>>(
                out_.R_full.d_row_ptr, nx, s.d_cntX, s.d_sumX);
            build_zdeg<<<div_up(nnzS, block), block, 0, stream_>>>(out_.S_full.d_col_idx, nnzS, nz, s.d_zdeg);
            hist_deg_bins_from_array<<<div_up(nz, block), block, 0, stream_>>>(s.d_zdeg, nz, s.d_cntZ, s.d_sumZ);
        }

        CHECK_CUDA(cudaMallocAsync(&s.d_probe_words_total, sizeof(double), stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_probe_words_total, 0, sizeof(double), stream_));
        CHECK_CUDA(cudaMallocAsync(&s.d_outP_estimated, sizeof(double), stream_));
        CHECK_CUDA(cudaMemsetAsync(s.d_outP_estimated, 0, sizeof(double), stream_));

        {
            const int Npairs = NBINS * NBINS;
            est_probe_words_total_bins_wordwise<<<div_up(Npairs, 256), 256, 0, stream_>>>(
                s.d_cntX, s.d_sumX, s.d_cntZ, s.d_sumZ,
                s.d_prefix_rho,
                words_y,
                s.d_rho_total,
                s.d_probe_words_total,
                s.d_outP_estimated);
        }

        CHECK_CUDA(cudaMemcpyAsync(&s.h_probe_words_total, s.d_probe_words_total, sizeof(double), cudaMemcpyDeviceToHost, stream_));
        CHECK_CUDA(cudaMemcpyAsync(&s.h_outP_estimated, s.d_outP_estimated, sizeof(double), cudaMemcpyDeviceToHost, stream_));
        CHECK_CUDA(cudaStreamSynchronize(stream_));

        out_.outP_est = s.h_outP_estimated;
        out_.est_sparse_ms = estimate_dt_sparsebmm_cost_ms_from_rowbins(out_, nx, P_);
    }

    // DenseWIT or HGEMM for the dense family, then dense against sparse.
    void decide(const Scratch& s) {
        if (skip_dense_cost_model_) {
            out_.est_dense_ms = HUGE_VAL;
            out_.est_hgemm_ms = HUGE_VAL;
            out_.hgemm_feasible = false;
            out_.choice = AlgoChoice::ALG_DT_SparseBMM;
            return;
        }
        const double probe_mem_ms = (s.h_probe_words_total / (double)P_.dense_direct_probe_words_s) * 1.0e3;
        const double store_ms =
            (s.h_outP_estimated * (double)sizeof(PairXZ)) /
            ((double)P_.bw_store_pair_GBps * 1.0e9) * 1.0e3;
        const double launch_ms = std::max(0.0, (double)P_.dense_direct_base_ms);
        out_.est_dense_ms = probe_mem_ms + store_ms + launch_ms;

        estimate_hgemm_cost_from_csr_result(out_, nnzR_, nnzS_, P_);
        const bool dense_family_feasible = out_.dense_feasible || out_.hgemm_feasible;
        const double dense_family_ms =
            (out_.dense_outer_choice == DenseOuterChoice::DENSE_HGEMM) ? out_.est_hgemm_ms : out_.est_dense_ms;
        if (!dense_family_feasible) {
            out_.choice = AlgoChoice::ALG_DT_SparseBMM;
        } else {
            out_.choice = (dense_family_ms < out_.est_sparse_ms)
                ? AlgoChoice::ALG_DenseWIT
                : AlgoChoice::ALG_DT_SparseBMM;
        }
    }

    void release(Scratch& s) {
        if (s.d_ydeg) CHECK_CUDA(cudaFreeAsync(s.d_ydeg, stream_));
        if (s.d_degS) CHECK_CUDA(cudaFreeAsync(s.d_degS, stream_));
        if (s.d_wsumRS) CHECK_CUDA(cudaFreeAsync(s.d_wsumRS, stream_));
        if (s.d_outJ) CHECK_CUDA(cudaFreeAsync(s.d_outJ, stream_));
        if (s.d_sparse_rowbin_counts) CHECK_CUDA(cudaFreeAsync(s.d_sparse_rowbin_counts, stream_));
        if (s.d_sparse_rowbin_product_sums) CHECK_CUDA(cudaFreeAsync(s.d_sparse_rowbin_product_sums, stream_));
        if (s.d_sparse_rowbin_rowdeg_sums) CHECK_CUDA(cudaFreeAsync(s.d_sparse_rowbin_rowdeg_sums, stream_));
        if (s.d_rho_word) CHECK_CUDA(cudaFreeAsync(s.d_rho_word, stream_));
        if (s.d_prefix_rho) CHECK_CUDA(cudaFreeAsync(s.d_prefix_rho, stream_));
        if (s.d_rho_total) CHECK_CUDA(cudaFreeAsync(s.d_rho_total, stream_));
        if (s.d_cntX) CHECK_CUDA(cudaFreeAsync(s.d_cntX, stream_));
        if (s.d_sumX) CHECK_CUDA(cudaFreeAsync(s.d_sumX, stream_));
        if (s.d_cntZ) CHECK_CUDA(cudaFreeAsync(s.d_cntZ, stream_));
        if (s.d_sumZ) CHECK_CUDA(cudaFreeAsync(s.d_sumZ, stream_));
        if (s.d_zdeg) CHECK_CUDA(cudaFreeAsync(s.d_zdeg, stream_));
        if (s.d_probe_words_total) CHECK_CUDA(cudaFreeAsync(s.d_probe_words_total, stream_));
        if (s.d_outP_estimated) CHECK_CUDA(cudaFreeAsync(s.d_outP_estimated, stream_));
        if (s.d_prefix_tmp) CHECK_CUDA(cudaFreeAsync(s.d_prefix_tmp, stream_));
    }

    CostParams P_;
    cudaStream_t stream_;

    CSRSelectResult out_{};
    int nR_ = 0, nS_ = 0, semijoined_nS_ = 0;
    int nx_ = 0, ny_ = 0, nz_ = 0, nnzR_ = 0, nnzS_ = 0, words_y_ = 0;
    bool skip_dense_cost_model_ = false;
    bool unit_degree_s_ = false;
    StreamTimer y_mapping_timer_;
    StreamTimer R_csr_timer_;
    StreamTimer S_semijoin_timer_;
    StreamTimer S_csr_timer_;
    StreamTimer cudafree_timer_;
    StreamTimer cost_model_timer_;
};

}  // namespace detail

// Runs the selector on the logical R(x,y), S(z,y).
inline CSRSelectResult select(
    const int* d_Rx, const int* d_Ry, int nR,
    const int* d_Sy, const int* d_Sz, int nS,
    const SelectorOptions& options,
    SelectorTimes& times,
    cudaStream_t stream)
{
    if (nR <= 0 || nS <= 0) {
        times = SelectorTimes{};
        CSRSelectResult empty;
        empty.empty_input = true;
        return empty;
    }
    if (!options.orientation) {
        return detail::SelectorPass(options, stream).run(d_Rx, d_Ry, nR, d_Sy, d_Sz, nS, times);
    }

    // Count the distinct x and z values and build the CSRs with the larger domain as rows.
    StreamTimer orientation_timer;
    orientation_timer.start_timing(stream);
    const int logical_x_domain_count = count_distinct_outer_values_gpu(d_Rx, nR, stream);
    const int logical_z_domain_count = count_distinct_outer_values_gpu(d_Sz, nS, stream);
    const bool swapped =
        logical_z_domain_count > logical_x_domain_count ||
        (logical_z_domain_count == logical_x_domain_count && nS > nR);
    const float orientation_selection_ms = orientation_timer.stop_timing(stream);

    CSRSelectResult out;
    if (swapped) {
        // Only the column views passed to the mapper are swapped: logical S(z,y) becomes physical R, logical R(x,y) physical S.
        out = detail::SelectorPass(options, stream).run(d_Sz, d_Sy, nS, d_Ry, d_Rx, nR, times);
    } else {
        out = detail::SelectorPass(options, stream).run(d_Rx, d_Ry, nR, d_Sy, d_Sz, nS, times);
    }

    times.mapping_ms += orientation_selection_ms;
    out.physical_orientation_swapped = swapped;
    return out;
}

}  // namespace gjp::cost_model
