#include <cstdlib>
#include <string>

#include <bench/common/driver.hpp>
#include <bench/multiway/cudf_executor.cuh>

int main(int argc, char** argv)
{
    using namespace bench::multiway;
    std::string dedup;
    if (!bench::get_choice(argc, argv, "dedup", {"immediate", "final", "opt"}, dedup)) {
        return EXIT_FAILURE;
    }
    if (dedup == "immediate") {
        return run_multiway_benchmark<CuDFMultiwayExecutor<CuDFDedupPolicy::Immediate>>(argc, argv);
    }
    if (dedup == "final") {
        return run_multiway_benchmark<CuDFMultiwayExecutor<CuDFDedupPolicy::FinalOnly>>(argc, argv);
    }
    return run_multiway_benchmark<CuDFMultiwayExecutor<CuDFDedupPolicy::Optimized>>(argc, argv);
}
