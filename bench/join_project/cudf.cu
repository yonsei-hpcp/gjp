#include <exception>
#include <iostream>
#include <vector>

#include <baselines/cudf/join_project.hpp>
#include <bench/common/driver.hpp>
#include <bench/data/input.hpp>
#include <gjp/common/cuda_utils.cuh>

namespace {

int* make_device_column(const std::vector<int>& host) {
    int* d = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&d, host.size() * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d, host.data(), host.size() * sizeof(int), cudaMemcpyHostToDevice));
    return d;
}

}  // namespace

int main(int argc, char** argv) {
    int repeat = 1;
    bench::get_arg(argc, argv, "t", repeat);

    std::vector<std::pair<int, int>> R, S;
    if (!bench::data::generate_input_dataset(argc, argv, R, S)) return -1;

    const bool swapped = R.size() > S.size();
    const auto& physical_r = swapped ? S : R;
    const auto& physical_s = swapped ? R : S;
    std::cout << "physical_orientation_swapped = " << (swapped ? 1 : 0) << std::endl;

    std::vector<int> h_Rx(physical_r.size()), h_Ry(physical_r.size());
    std::vector<int> h_Sz(physical_s.size()), h_Sy(physical_s.size());
    for (size_t i = 0; i < physical_r.size(); ++i) { h_Rx[i] = physical_r[i].first; h_Ry[i] = physical_r[i].second; }
    for (size_t i = 0; i < physical_s.size(); ++i) { h_Sz[i] = physical_s[i].first; h_Sy[i] = physical_s[i].second; }

    int* d_Rx = make_device_column(h_Rx);
    int* d_Ry = make_device_column(h_Ry);
    int* d_Sy = make_device_column(h_Sy);
    int* d_Sz = make_device_column(h_Sz);

    std::cout << std::endl << "=====================================" << std::endl;
    std::cout << " cuDF Join-Project (libcudf)" << std::endl;
    std::cout << "=====================================" << std::endl;

    std::vector<double> totals, join_times, materialize_times, dedup_times;
    double init_ms = 0.0;
    try {
        gjp::HostTimer init_timer;
        init_timer.start();
        const auto views = baselines::libcudf::make_input(d_Rx, d_Ry, physical_r.size(), d_Sz, d_Sy, physical_s.size());
        init_ms = init_timer.ms_elapsed();

        for (int iter = 0; iter < repeat; ++iter) {
            std::cout << "R_size = " << physical_r.size() << std::endl;
            std::cout << "S_size = " << physical_s.size() << std::endl;
            const auto run = baselines::libcudf::join_project(views);
            std::cout << "Intermediate join result count: " << run.join_count << std::endl;
            std::cout << "Join-project count: " << run.output_count << std::endl;
            std::cout << "libcudf_join_time: " << run.join_ms << " ms" << std::endl;
            std::cout << "Join_materialization_time: " << run.materialize_ms << " ms" << std::endl;
            std::cout << "GPU_deduplication_time: " << run.dedup_ms << " ms" << std::endl;
            join_times.push_back(run.join_ms);
            materialize_times.push_back(run.materialize_ms);
            dedup_times.push_back(run.dedup_ms);
            totals.push_back(run.join_ms + run.materialize_ms + run.dedup_ms);
        }
    } catch (std::exception const& e) {
        std::cerr << "gpu_cuDF failed: " << e.what() << std::endl;
        CHECK_CUDA(cudaFree(d_Rx));
        CHECK_CUDA(cudaFree(d_Ry));
        CHECK_CUDA(cudaFree(d_Sy));
        CHECK_CUDA(cudaFree(d_Sz));
        return 1;
    }

    std::cout << std::endl << "----------------------------------" << std::endl;
    std::cout << " Summary (ms; one value per iteration)" << std::endl;
    std::cout << "----------------------------------" << std::endl;
    std::cout << "cudf_init_time: " << init_ms << " ms" << std::endl;
    bench::print_vector("gpu_cuDF_dataset_total_times", totals);
    bench::print_vector("\tlibcudf_join_times", join_times);
    bench::print_vector("\tJoin_materialization_times", materialize_times);
    bench::print_vector("\tGPU_deduplication_times", dedup_times);

    CHECK_CUDA(cudaFree(d_Rx));
    CHECK_CUDA(cudaFree(d_Ry));
    CHECK_CUDA(cudaFree(d_Sy));
    CHECK_CUDA(cudaFree(d_Sz));
    return 0;
}
