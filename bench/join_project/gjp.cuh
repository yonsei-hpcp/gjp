#pragma once
#include <iostream>
#include <string>
#include <vector>

#include <bench/common/driver.hpp>
#include <bench/common/device.cuh>
#include <bench/data/input.hpp>
#include <bench/join_project/phj_tr.cuh>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/join_project.cuh>

namespace bench::join_project {

inline int run_gjp(int argc, char** argv) {
    int repeat = 1;
    int orientation = 0;
    bench::get_arg(argc, argv, "t", repeat);
    bench::get_arg(argc, argv, "orientation", orientation);

    bench::Relation R, S;
    if (!bench::data::generate_input_dataset(argc, argv, R, S)) return -1;

    bench::DeviceContext device;
    cudaStream_t stream = device.stream();
    bench::DeviceRelations rel = bench::make_device_relations(R, S, stream);

    gjp::cost_model::SelectorOptions options;
    options.orientation = orientation != 0;
    gjp::JoinProject gjp_JoinProject(options, stream);

    std::vector<gjp::PairXZ> result;
    std::vector<double> mapping_csr_cost_model_times, mapping_times, csr_times, cost_model_times;
    std::vector<double> join_project_times, end_to_end_times;
    std::vector<double> classical_estimation_times, classical_allocation_times;
    std::vector<double> classical_materialization_times, classical_dedup_times;
    size_t join_project_count = 0;

    for (int i = 0; i < repeat; ++i) {
        result.clear();

        gjp::HostTimer mapping_timer;
        mapping_timer.start();
        gjp::cost_model::SelectorTimes selector_times;
        gjp::cost_model::CSRSelectResult plan = gjp_JoinProject.plan(
            rel.Rx.data(), rel.Ry.data(), rel.nR,
            rel.Sy.data(), rel.Sz.data(), rel.nS,
            selector_times);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        mapping_csr_cost_model_times.push_back(plan.empty_input ? 0.0 : mapping_timer.ms_elapsed());
        mapping_times.push_back(selector_times.mapping_ms);
        csr_times.push_back(selector_times.csr_ms);
        cost_model_times.push_back(selector_times.cost_model_ms);

        if (i == 0) {
            const auto engine = gjp::chosen_engine(plan);
            std::cout << "Chosen algorithm: "
                      << (plan.empty_input ? "None (empty input)" : engine ? gjp::engine_name(*engine) : "Classical")
                      << std::endl << std::endl;
        }
        if (!plan.empty_input && plan.choice == gjp::cost_model::AlgoChoice::ALG_Classical) {
            // Classical runs PHJ-TR + thrust dedup on the raw input, built on the smaller relation as in the PHJ-TR baseline.
            const bool swapped = rel.nR > rel.nS;
            PHJTRJoinProject run;
            const bool fits = swapped
                ? run_phj_tr_join_project(rel.Sz.data(), rel.Sy.data(), rel.nS,
                                          rel.Rx.data(), rel.Ry.data(), rel.nR, run)
                : run_phj_tr_join_project(rel.Rx.data(), rel.Ry.data(), rel.nR,
                                          rel.Sz.data(), rel.Sy.data(), rel.nS, run);
            if (!fits) {
                std::cerr << "PHJ-TR estimated output exceeds max_out limit: estimate=" << run.estimated_join_count
                          << " buffered=" << run.output_capacity
                          << " limit=" << phj_tr_detail::MAX_JOIN_OUTPUT << std::endl;
                return -1;
            }
            join_project_count = run.join_project_count;
            join_project_times.push_back(run.materialization_ms + run.dedup_ms);
            end_to_end_times.push_back(selector_times.classical_or_sparse_ms + join_project_times.back());
            classical_estimation_times.push_back(run.estimation_ms);
            classical_allocation_times.push_back(run.allocation_ms);
            classical_materialization_times.push_back(run.materialization_ms);
            classical_dedup_times.push_back(run.dedup_ms);
            std::cout << "iter " << i << ": Running Classical (PHJ-TR + deduplication)... intermediate join matches: "
                      << run.matches << ", Join-project output count: " << join_project_count << std::endl;
        } else {
            double engine_ms = 0.0;
            join_project_count = gjp_JoinProject.execute(plan, result, engine_ms);
            join_project_times.push_back(engine_ms);
            end_to_end_times.push_back(mapping_csr_cost_model_times.back() + engine_ms);
            const auto engine = gjp::chosen_engine(plan);
            std::cout << "iter " << i << ": Running "
                      << (engine ? gjp::engine_name(*engine) : "nothing (empty input)")
                      << "... Join-project output count: " << join_project_count << std::endl;
        }
        plan.free_all_async(stream);
    }

    std::cout << std::endl << "----------------------------------" << std::endl;
    std::cout << " Summary (ms; one value per iteration)" << std::endl;
    std::cout << "----------------------------------" << std::endl;
    std::cout << "Total join_project counts: " << join_project_count << std::endl;
    bench::print_vector("mapping_csr_cost_model_times", mapping_csr_cost_model_times);
    bench::print_vector("\t mapping_opt_times", mapping_times);
    bench::print_vector("\t csr_conversion_times", csr_times);
    bench::print_vector("\t cost_model_times", cost_model_times);
    bench::print_vector("Join-Project times", join_project_times);
    if (!classical_materialization_times.empty()) {
        bench::print_vector("\t classical_join_size_estimate_times", classical_estimation_times);
        bench::print_vector("\t classical_output_allocation_times", classical_allocation_times);
        bench::print_vector("\t classical_materialization_times", classical_materialization_times);
        bench::print_vector("\t classical_dedup_times", classical_dedup_times);
    }
    bench::print_vector("end_to_end_times", end_to_end_times);
    return 0;
}

}  // namespace bench::join_project
