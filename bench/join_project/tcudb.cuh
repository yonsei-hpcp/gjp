#pragma once
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <baselines/common/dense_matrix.cuh>
#include <baselines/tcudb/density.hpp>
#include <baselines/tcudb/hash_mapping.cuh>
#include <baselines/tcudb/hgemm_materialize.cuh>
#include <baselines/tcudb/spgemm.cuh>
#include <baselines/tcudb/tuple_to_csr.cuh>
#include <bench/common/driver.hpp>
#include <bench/common/device.cuh>
#include <bench/data/input.hpp>
#include <gjp/common/cuda_utils.cuh>

namespace bench::join_project::tcudb_detail {

struct SpGEMMRun {
    double mapping_ms = 0.0;
    double tuple2csr_ms = 0.0;
    baselines::tcudb::SpGEMMTimes spgemm;
    double total_ms = 0.0;
};

struct HGEMMRun {
    double mapping_ms = 0.0;
    double init_ms = 0.0;
    double tuple2matrix_ms = 0.0;
    float gemm_ms = 0.0f;
    float materialize_ms = 0.0f;
    double total_ms = 0.0;
};

struct MappedTuples {
    int *d_Rm_x = nullptr, *d_Rm_y = nullptr, *d_Sm_z = nullptr, *d_Sm_y = nullptr;
    int *d_ID2V_x = nullptr, *d_ID2V_z = nullptr;
    size_t R_mapped_size = 0, S_mapped_size = 0;
    int dim_x = 0, dim_y = 0, dim_z = 0;

    void free_tuples(cudaStream_t stream) {
        for (int* p : {d_Rm_x, d_Rm_y, d_Sm_z, d_Sm_y}) {
            if (p != nullptr) CHECK_CUDA(cudaFreeAsync(p, stream));
        }
    }
    void free_dictionaries(cudaStream_t stream) {
        for (int* p : {d_ID2V_x, d_ID2V_z}) {
            if (p != nullptr) CHECK_CUDA(cudaFreeAsync(p, stream));
        }
    }
};

MappedTuples map_relations(const bench::DeviceRelations& rel, bool orientation,
                           double& mapping_ms, cudaStream_t stream) {
    MappedTuples m;
    gjp::HostTimer timer;
    timer.start();
    int xmax = -1, ymax = -1, zmax = -1;
    baselines::tcudb::gpu_mapping_cuco_hash<int, int, int>(
        rel.Rx.data(), rel.Ry.data(), rel.nR,
        rel.Sz.data(), rel.Sy.data(), rel.nS,
        m.d_Rm_x, m.d_Rm_y, m.R_mapped_size,
        m.d_Sm_z, m.d_Sm_y, m.S_mapped_size,
        m.d_ID2V_x, m.d_ID2V_z,
        xmax, ymax, zmax, stream,
        orientation);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    mapping_ms = timer.ms_elapsed();
    m.dim_x = xmax + 1;
    m.dim_y = ymax + 1;
    m.dim_z = zmax + 1;
    return m;
}

bool skip_empty_input(const bench::DeviceRelations& rel, std::vector<gjp::PairXZ>& result) {
    if (rel.nR > 0 && rel.nS > 0) return false;
    result.clear();
    return true;
}

bool run_spgemm(const bench::DeviceRelations& rel, bool orientation, SpGEMMRun& run,
                std::vector<gjp::PairXZ>& result, cudaStream_t stream) {
    if (skip_empty_input(rel, result)) return true;
    MappedTuples m = map_relations(rel, orientation, run.mapping_ms, stream);

    gjp::HostTimer tuple2csr_timer;
    tuple2csr_timer.start();
    int *d_R_rowptr = nullptr, *d_R_colidx = nullptr;
    float* d_R_values = nullptr;
    uint32_t R_nnz_unique = 0;
    baselines::tcudb::dedup_tuples_to_csr<int, float>(
        m.d_Rm_x, m.d_Rm_y, m.R_mapped_size, m.dim_x, m.dim_y,
        d_R_rowptr, d_R_colidx, d_R_values, R_nnz_unique, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    int *d_S_rowptr = nullptr, *d_S_colidx = nullptr;
    float* d_S_values = nullptr;
    uint32_t S_nnz_unique = 0;
    baselines::tcudb::dedup_tuples_to_csr<int, float>(
        m.d_Sm_y, m.d_Sm_z, m.S_mapped_size, m.dim_y, m.dim_z,
        d_S_rowptr, d_S_colidx, d_S_values, S_nnz_unique, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    run.tuple2csr_ms = tuple2csr_timer.ms_elapsed();

    gjp::StreamTimer total_timer;
    total_timer.start_timing(stream);
    int64_t count = 0;
    gjp::PairXZ* d_result = nullptr;
    const int status = baselines::tcudb::spgemm_join_project(
        m.dim_x, m.dim_y, R_nnz_unique,
        m.dim_y, m.dim_z, S_nnz_unique,
        d_R_rowptr, d_R_colidx, d_R_values,
        d_S_rowptr, d_S_colidx, d_S_values,
        m.d_ID2V_x, m.d_ID2V_z,
        d_result, count, run.spgemm, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    run.total_ms = total_timer.stop_timing(stream) + run.tuple2csr_ms;

    result.resize(count);
    if (count > 0 && d_result != nullptr) {
        CHECK_CUDA(cudaMemcpyAsync(result.data(), d_result, sizeof(gjp::PairXZ) * count,
                                   cudaMemcpyDeviceToHost, stream));
    }
    if (d_result != nullptr) CHECK_CUDA(cudaFreeAsync(d_result, stream));
    m.free_tuples(stream);
    m.free_dictionaries(stream);

    if (status != EXIT_SUCCESS) {
        std::cout << "Error occurred during cuSPARSE execution." << std::endl;
        return false;
    }
    return true;
}

void run_hgemm(const bench::DeviceRelations& rel, bool orientation, cublasHandle_t cublas,
               bool warmup, HGEMMRun& run, std::vector<gjp::PairXZ>& result, cudaStream_t stream) {
    if (skip_empty_input(rel, result)) return;
    MappedTuples m = map_relations(rel, orientation, run.mapping_ms, stream);
    const int dim_x = m.dim_x, dim_y = m.dim_y, dim_z = m.dim_z;

    gjp::HostTimer init_timer;
    init_timer.start();
    half* d_matrix_R = nullptr;
    half* d_matrix_S = nullptr;
    float* d_matrix_C = nullptr;
    CHECK_CUDA(cudaMallocAsync((void**)&d_matrix_R, (size_t)dim_x * dim_y * sizeof(half), stream));
    CHECK_CUDA(cudaMallocAsync((void**)&d_matrix_S, (size_t)dim_z * dim_y * sizeof(half), stream));
    CHECK_CUDA(cudaMallocAsync((void**)&d_matrix_C, (size_t)dim_x * dim_z * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(d_matrix_C, 0, (size_t)dim_x * dim_z * sizeof(float), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    run.init_ms = init_timer.ms_elapsed();

    gjp::HostTimer to_half_timer;
    to_half_timer.start();
    baselines::tuples_to_half_matrix(m.d_Rm_x, m.d_Rm_y, m.R_mapped_size, dim_x, dim_y, d_matrix_R, stream);
    baselines::tuples_to_half_matrix(m.d_Sm_y, m.d_Sm_z, m.S_mapped_size, dim_y, dim_z, d_matrix_S, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    run.tuple2matrix_ms = to_half_timer.ms_elapsed();

    // Column-major cuBLAS: C^T (z by x) = S^T (z by y) * R^T (y by x).
    float alpha = 1.0f, beta = 0.0f;
    if (warmup) {
        CHECK_CUBLAS(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, dim_z, dim_x, dim_y, &alpha,
                                  d_matrix_S, CUDA_R_16F, dim_z, d_matrix_R, CUDA_R_16F, dim_y, &beta,
                                  d_matrix_C, CUDA_R_32F, dim_z, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    gjp::StreamTimer gemm_timer;
    gemm_timer.start_timing(stream);
    CHECK_CUBLAS(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, dim_z, dim_x, dim_y, &alpha,
                              d_matrix_S, CUDA_R_16F, dim_z, d_matrix_R, CUDA_R_16F, dim_y, &beta,
                              d_matrix_C, CUDA_R_32F, dim_z, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    run.gemm_ms = gemm_timer.stop_timing(stream);

    result.clear();
    baselines::tcudb::hgemm_materialize_output(
        dim_x, dim_z, d_matrix_C, m.d_ID2V_x, m.d_ID2V_z, result, run.materialize_ms, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    run.total_ms = run.init_ms + run.tuple2matrix_ms + run.gemm_ms + run.materialize_ms;

    m.free_tuples(stream);
    m.free_dictionaries(stream);
    CHECK_CUDA(cudaFreeAsync(d_matrix_R, stream));
    CHECK_CUDA(cudaFreeAsync(d_matrix_S, stream));
    CHECK_CUDA(cudaFreeAsync(d_matrix_C, stream));
}

}  // namespace bench::join_project::tcudb_detail

namespace bench::join_project {

inline int run_tcudb(int argc, char** argv) {
    using namespace tcudb_detail;
    int repeat = 1;
    double threshold = 4096.0;
    int orientation = 0;
    bench::get_arg(argc, argv, "t", repeat);
    bench::get_arg(argc, argv, "threshold", threshold);
    bench::get_arg(argc, argv, "orientation", orientation);

    bench::Relation R, S;
    if (!bench::data::generate_input_dataset(argc, argv, R, S)) return -1;

    const uint32_t distinct_keys = baselines::tcudb::count_distinct_join_keys(R, S);
    const double density = baselines::tcudb::join_key_density(distinct_keys);
    const double density_threshold = 1.0 / threshold;
    const bool use_spgemm = density < density_threshold;
    std::cout << "Number of distinct values in join keys: " << distinct_keys << std::endl;
    std::cout << "density of join keys: " << density << std::endl;
    std::cout << "density : " << density << (use_spgemm ? " < " : " >= ") << density_threshold << std::endl;
    std::cout << std::endl << "=====================================" << std::endl;
    std::cout << " " << (use_spgemm ? "TCUDB - cuSPARSE " : "TCUDB - HGEMM Join-Project") << std::endl;
    std::cout << "=====================================" << std::endl;

    std::vector<SpGEMMRun> spgemm_runs;
    std::vector<HGEMMRun> hgemm_runs;
    bench::DeviceContext device;
    cudaStream_t stream = device.stream();
    bench::DeviceRelations rel = bench::make_device_relations(R, S, stream);

    cublasHandle_t cublas;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUBLAS(cublasSetStream(cublas, stream));
    CHECK_CUBLAS(cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH));

    std::vector<gjp::PairXZ> result;
    const bool empty_input = rel.nR == 0 || rel.nS == 0;
    const char* method = empty_input ? "nothing (empty input)"
                         : use_spgemm ? "TCUDB cuSPARSE SpGEMM"
                                      : "TCUDB HGEMM";
    for (int i = 0; i < repeat; ++i) {
        bool ok = true;
        if (use_spgemm) {
            SpGEMMRun run;
            ok = run_spgemm(rel, orientation != 0, run, result, stream);
            spgemm_runs.push_back(run);
        } else {
            HGEMMRun run;
            run_hgemm(rel, orientation != 0, cublas, /*warmup=*/i == 0, run, result,
                      stream);
            hgemm_runs.push_back(run);
        }
        std::cout << "iter " << i << ": Running " << method << "... ";
        if (ok) {
            std::cout << "Join-project output count: " << result.size() << std::endl;
        } else {
            std::cout << "failed" << std::endl;
        }
    }
    CHECK_CUBLAS(cublasDestroy(cublas));

    std::cout << std::endl << "----------------------------------" << std::endl;
    std::cout << " Summary (ms; one value per iteration)" << std::endl;
    std::cout << "----------------------------------" << std::endl;
    std::cout << "Total join_project counts: " << result.size() << std::endl;

    auto series = [](const auto& runs, auto field) {
        std::vector<double> v;
        for (const auto& r : runs) v.push_back((double)(r.*field));
        return v;
    };
    if (use_spgemm) {
        bench::print_vector("mapping_times", series(spgemm_runs, &SpGEMMRun::mapping_ms));
        bench::print_vector("TCUDB_compute_times", series(spgemm_runs, &SpGEMMRun::total_ms));
        bench::print_vector("\t dedup_tuple2csr_times", series(spgemm_runs, &SpGEMMRun::tuple2csr_ms));
        std::vector<double> init, spgemm, materialize;
        for (const auto& r : spgemm_runs) {
            init.push_back(r.spgemm.init_ms);
            spgemm.push_back(r.spgemm.spgemm_ms);
            materialize.push_back(r.spgemm.materialize_ms);
        }
        bench::print_vector("\t cusp_init_times", init);
        bench::print_vector("\t cusparseSpGEMM_times", spgemm);
        bench::print_vector("\t materialization_times", materialize);
        std::vector<double> end_to_end;
        for (const auto& r : spgemm_runs) end_to_end.push_back(r.mapping_ms + r.total_ms);
        bench::print_vector("end_to_end_times", end_to_end);
    } else {
        bench::print_vector("mapping_times", series(hgemm_runs, &HGEMMRun::mapping_ms));
        bench::print_vector("TCUDB_compute_times", series(hgemm_runs, &HGEMMRun::total_ms));
        bench::print_vector("\t initialization_times", series(hgemm_runs, &HGEMMRun::init_ms));
        bench::print_vector("\t Matrix_conversion_times", series(hgemm_runs, &HGEMMRun::tuple2matrix_ms));
        bench::print_vector("\t HGEMM_compute_times", series(hgemm_runs, &HGEMMRun::gemm_ms));
        bench::print_vector("\t HGEMM_materialization_times", series(hgemm_runs, &HGEMMRun::materialize_ms));
        std::vector<double> end_to_end;
        for (const auto& r : hgemm_runs) end_to_end.push_back(r.mapping_ms + r.total_ms);
        bench::print_vector("end_to_end_times", end_to_end);
    }
    return 0;
}

}  // namespace bench::join_project
