#pragma once
#include <iostream>
#include <vector>

#include <baselines/tensor_core_mm/sort_unique_mapping.cuh>
#include <baselines/tensor_core_mm/tensor_core_mm.cuh>
#include <bench/common/driver.hpp>
#include <bench/common/device.cuh>
#include <bench/data/input.hpp>
#include <gjp/common/cuda_utils.cuh>

namespace bench::join_project {

inline int run_tensor_core_mm(int argc, char** argv) {
    int repeat = 1;
    bench::get_arg(argc, argv, "t", repeat);

    bench::Relation R, S;
    if (!bench::data::generate_input_dataset(argc, argv, R, S)) return -1;

    bench::DeviceContext device;
    cudaStream_t stream = device.stream();
    bench::DeviceRelations rel = bench::make_device_relations(R, S, stream);
    std::cout << std::endl << "=====================================" << std::endl;
    std::cout << " HGEMM Join-Project" << std::endl;
    std::cout << "=====================================" << std::endl;
    gjp::CublasHandle cublas(stream);

    std::vector<gjp::PairXZ> result;
    std::vector<double> mapping_times, total_times, malloc_times, to_half_times, gemm_times, materialize_times;
    std::vector<double> end_to_end_times;
    size_t join_project_count = 0;
    for (int i = 0; i < repeat; ++i) {
        bench::flush_l2_cache(stream);

        gjp::HostTimer mapping_timer;
        mapping_timer.start();
        int *d_Rm_x = nullptr, *d_Rm_y = nullptr, *d_Sm_z = nullptr, *d_Sm_y = nullptr;
        int *d_ID2V_x = nullptr, *d_ID2V_z = nullptr;
        int xmax = -1, ymax = -1, zmax = -1;
        size_t R_mapped_size = 0, S_mapped_size = 0;
        baselines::tensor_core_mm::gpu_mapping_sort_unique<int, int, int>(
            rel.Rx.data(), rel.Ry.data(), rel.nR,
            rel.Sz.data(), rel.Sy.data(), rel.nS,
            d_Rm_x, d_Rm_y, R_mapped_size,
            d_Sm_z, d_Sm_y, S_mapped_size,
            d_ID2V_x, d_ID2V_z,
            xmax, ymax, zmax, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        mapping_times.push_back(rel.nR == 0 || rel.nS == 0 ? 0.0 : mapping_timer.ms_elapsed());
        const int dim_x = xmax + 1, dim_y = ymax + 1, dim_z = zmax + 1;
        if (i == 0) {
            std::cout << "R_mapped_size = " << R_mapped_size << std::endl;
            std::cout << "S_mapped_size = " << S_mapped_size << std::endl;
            std::cout << "dim_x = " << dim_x << std::endl;
            std::cout << "dim_y = " << dim_y << std::endl;
            std::cout << "dim_z = " << dim_z << std::endl << std::endl;
        }

        baselines::tensor_core_mm::Times t;
        const size_t count = baselines::tensor_core_mm::run_on_tuples(
            cublas.get(),
            d_Rm_x, d_Rm_y, R_mapped_size,
            d_Sm_z, d_Sm_y, S_mapped_size,
            dim_x, dim_y, dim_z,
            d_ID2V_x, d_ID2V_z,
            result, t, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int* p : {d_Rm_x, d_Rm_y, d_Sm_z, d_Sm_y, d_ID2V_x, d_ID2V_z}) {
            if (p != nullptr) CHECK_CUDA(cudaFreeAsync(p, stream));
        }
        total_times.push_back(t.total_ms);
        end_to_end_times.push_back(mapping_times.back() + t.total_ms);
        malloc_times.push_back(t.malloc_ms);
        to_half_times.push_back(t.to_half_ms);
        gemm_times.push_back(t.gemm_ms);
        materialize_times.push_back(t.materialize_ms);

        std::cout << "iter " << i << ": Running "
                  << (rel.nR == 0 || rel.nS == 0 ? "nothing (empty input)" : "Tensor Core HGEMM")
                  << "... Join-project output count: " << count << std::endl;
        join_project_count = count;
    }

    std::cout << std::endl << "----------------------------------" << std::endl;
    std::cout << " Summary (ms; one value per iteration)" << std::endl;
    std::cout << "----------------------------------" << std::endl;
    std::cout << "Total join_project counts: " << join_project_count << std::endl;
    bench::print_vector("mapping_times", mapping_times);
    bench::print_vector("HGEMM_total_times", total_times);
    bench::print_vector("\tmalloc_times", malloc_times);
    bench::print_vector("\tMatrix_conversion_times", to_half_times);
    bench::print_vector("\tHGEMM_compute_times", gemm_times);
    bench::print_vector("\tHGEMM_materialization_times", materialize_times);
    bench::print_vector("end_to_end_times", end_to_end_times);
    return 0;
}

}  // namespace bench::join_project
