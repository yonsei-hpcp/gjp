#pragma once
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include <baselines/phj_tr/join_size_estimator.cuh>
#include <baselines/phj_tr/phj_tr.cuh>
#include <baselines/phj_tr/thrust_dedup.cuh>
#include <bench/common/driver.hpp>
#include <bench/data/input.hpp>
#include <gjp/common/cuda_utils.cuh>

namespace bench::join_project::phj_tr_detail {

constexpr unsigned long long MAX_JOIN_OUTPUT = 1ull << 30;

int* make_device_column(const std::vector<int>& host) {
    int* d = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&d, host.size() * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d, host.data(), host.size() * sizeof(int), cudaMemcpyHostToDevice));
    return d;
}

}  // namespace bench::join_project::phj_tr_detail

namespace bench::join_project {

struct PHJTRJoinProject {
    unsigned long long estimated_join_count = 0;
    unsigned long long output_capacity = 0;
    size_t matches = 0;
    uint32_t join_project_count = 0;
    double estimation_ms = 0.0;
    double allocation_ms = 0.0;
    double materialization_ms = 0.0;
    double dedup_ms = 0.0;
};

inline bool run_phj_tr_join_project(
    const int* d_Rx, const int* d_Ry, size_t R_size,
    const int* d_Sz, const int* d_Sy, size_t S_size,
    PHJTRJoinProject& run)
{
    using namespace phj_tr_detail;
    run = PHJTRJoinProject{};
    const bool empty_input = R_size == 0 || S_size == 0;
    auto elapsed = [empty_input](const gjp::HostTimer& timer) {
        return empty_input ? 0.0 : timer.ms_elapsed();
    };

    gjp::HostTimer estimation_timer;
    estimation_timer.start();
    run.estimated_join_count = baselines::phj_tr::estimate_join_size_sampled_cuco(d_Ry, R_size, d_Sy, S_size);
    run.estimation_ms = elapsed(estimation_timer);

    run.output_capacity = (unsigned long long)std::ceil(run.estimated_join_count * 1.3) + 4096;
    if (run.output_capacity > MAX_JOIN_OUTPUT) return false;

    gjp::HostTimer allocation_timer;
    allocation_timer.start();
    int32_t* d_join_x = nullptr;
    int32_t* d_join_z = nullptr;
    if (!empty_input) {
        CHECK_CUDA(cudaMalloc((void**)&d_join_x, run.output_capacity * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc((void**)&d_join_z, run.output_capacity * sizeof(int32_t)));
    }
    run.allocation_ms = elapsed(allocation_timer);

    gjp::HostTimer materialization_timer;
    materialization_timer.start();
    auto join = baselines::phj_tr::join_project_xz(
        (const int32_t*)d_Ry, (const int32_t*)d_Rx, (int)R_size,
        (const int32_t*)d_Sy, (const int32_t*)d_Sz, (int)S_size,
        d_join_x, d_join_z, run.output_capacity,
        cudaStreamDefault);
    CHECK_CUDA(cudaDeviceSynchronize());
    run.materialization_ms = elapsed(materialization_timer);

    run.matches = join.out_count;
    if (join.overflow) {
        printf(" => [Error] Join materialization count overflowed!\n");
        exit(-1);
    }

    gjp::HostTimer dedup_timer;
    dedup_timer.start();
    gjp::PairXZ* d_out_pairs = nullptr;
    if (run.matches > 0) {
        CHECK_CUDA(cudaMalloc(&d_out_pairs, run.matches * sizeof(gjp::PairXZ)));
        baselines::phj_tr::dedup_pairs(d_join_x, d_join_z, run.matches, d_out_pairs, run.join_project_count);
    }
    run.dedup_ms = elapsed(dedup_timer);

    if (d_out_pairs != nullptr) CHECK_CUDA(cudaFree(d_out_pairs));
    if (d_join_x != nullptr) CHECK_CUDA(cudaFree(d_join_x));
    if (d_join_z != nullptr) CHECK_CUDA(cudaFree(d_join_z));
    return true;
}

inline int run_phj_tr(int argc, char** argv) {
    using namespace phj_tr_detail;
    int repeat = 1;
    bench::get_arg(argc, argv, "t", repeat);

    bench::Relation R, S;
    if (!bench::data::generate_input_dataset(argc, argv, R, S)) return -1;

    const bool swapped = R.size() > S.size();
    const bench::Relation& build = swapped ? S : R;
    const bench::Relation& probe = swapped ? R : S;
    std::cout << "physical_orientation_swapped = " << (swapped ? 1 : 0) << std::endl;

    std::vector<int> h_Rx(build.size()), h_Ry(build.size()), h_Sz(probe.size()), h_Sy(probe.size());
    for (size_t i = 0; i < build.size(); ++i) { h_Rx[i] = build[i].first; h_Ry[i] = build[i].second; }
    for (size_t i = 0; i < probe.size(); ++i) { h_Sz[i] = probe[i].first; h_Sy[i] = probe[i].second; }

    int* d_Rx = make_device_column(h_Rx);
    int* d_Ry = make_device_column(h_Ry);
    int* d_Sz = make_device_column(h_Sz);
    int* d_Sy = make_device_column(h_Sy);

    std::cout << std::endl << "=====================================" << std::endl;
    std::cout << " Classical Join-Project (PHJ_TR + Thrust deduplication)" << std::endl;
    std::cout << "=====================================" << std::endl;
    std::cout << "R_size = " << build.size() << std::endl;
    std::cout << "S_size = " << probe.size() << std::endl;

    std::vector<double> totals, totals_without_estimation, estimation_times, allocation_times;
    std::vector<double> materialization_times, dedup_times;
    size_t matches = 0;
    uint32_t join_project_count = 0;
    for (int iter = 0; iter < repeat; ++iter) {
        PHJTRJoinProject run;
        const bool fits = run_phj_tr_join_project(d_Rx, d_Ry, build.size(), d_Sz, d_Sy, probe.size(), run);
        if (iter == 0) {
            printf("Estimated intermediate join count : %llu\n", run.estimated_join_count);
            printf("PHJ-TR output allocation size : %llu\n\n", run.output_capacity);
        }
        if (!fits) {
            std::cerr << "PHJ-TR estimated output exceeds max_out limit: estimate=" << run.estimated_join_count
                      << " buffered=" << run.output_capacity << " limit=" << MAX_JOIN_OUTPUT << std::endl;
            return -1;
        }
        matches = run.matches;
        join_project_count = run.join_project_count;

        std::cout << "iter " << iter << ": Running PHJ-TR + deduplication... intermediate join matches: "
                  << matches << ", Join-project output count: " << join_project_count << std::endl;

        estimation_times.push_back(run.estimation_ms);
        allocation_times.push_back(run.allocation_ms);
        materialization_times.push_back(run.materialization_ms);
        dedup_times.push_back(run.dedup_ms);
        totals_without_estimation.push_back(run.materialization_ms + run.dedup_ms);
        totals.push_back(run.estimation_ms + run.allocation_ms + run.materialization_ms + run.dedup_ms);
    }

    std::cout << std::endl << "----------------------------------" << std::endl;
    std::cout << " Summary (ms; one value per iteration)" << std::endl;
    std::cout << "----------------------------------" << std::endl;
    std::cout << "Intermediate join PHJ-TR(GFTR) matches = " << matches << std::endl;
    std::cout << "Total join_project counts: " << join_project_count << std::endl;
    bench::print_vector("mapping_times", std::vector<double>(repeat, 0.0));
    bench::print_vector("gpu_Classical_total_times", totals);
    bench::print_vector("gpu_Classical_total_without_count_estimation_times", totals_without_estimation);
    bench::print_vector("\tjoin_count_estimation_times", estimation_times);
    bench::print_vector("\tjoin_output_allocation_times", allocation_times);
    bench::print_vector("\tJoin_materialization_times", materialization_times);
    bench::print_vector("\tGPU_deduplication_times", dedup_times);

    CHECK_CUDA(cudaFree(d_Rx));
    CHECK_CUDA(cudaFree(d_Ry));
    CHECK_CUDA(cudaFree(d_Sz));
    CHECK_CUDA(cudaFree(d_Sy));
    return 0;
}

}  // namespace bench::join_project
