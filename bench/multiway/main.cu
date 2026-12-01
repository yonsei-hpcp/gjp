#include <cstdlib>
#include <string>

#include <bench/common/driver.hpp>
#include <bench/multiway/gjp_executor.cuh>
#include <bench/multiway/phj_tr_dedup_planner.cuh>
#include <bench/multiway/phj_tr_executor.cuh>
#include <bench/multiway/tcudb_executor.cuh>

namespace {

using namespace bench::multiway;

int run_gjp(int argc, char** argv) {
    return run_multiway_benchmark<GJPExecutor>(argc, argv);
}

int run_phj_tr(int argc, char** argv) {
    std::string dedup;
    if (!bench::get_choice(argc, argv, "dedup", {"immediate", "final", "opt"}, dedup)) {
        return EXIT_FAILURE;
    }
    if (dedup == "immediate") {
        return run_multiway_benchmark<PHJExecutor<PHJDedupPolicy::Immediate>>(argc, argv);
    }
    if (dedup == "final") {
        return run_multiway_benchmark<PHJExecutor<PHJDedupPolicy::FinalOnly>>(argc, argv);
    }
    return run_multiway_benchmark<PHJOptDedupExecutor>(argc, argv);
}

int run_tcudb(int argc, char** argv) {
    return run_multiway_benchmark<TCUDBExecutor>(argc, argv);
}

}  // namespace

int main(int argc, char** argv) {
    static const bench::Method methods[] = {
        {"gjp", run_gjp},
        {"phj_tr", run_phj_tr},
        {"tcudb", run_tcudb},
    };
    return bench::run_method(argc, argv, methods);
}
