#include <bench/common/driver.hpp>
#include <bench/join_project/gjp.cuh>
#include <bench/join_project/phj_tr.cuh>
#include <bench/join_project/tcudb.cuh>
#include <bench/join_project/tensor_core_mm.cuh>

int main(int argc, char** argv) {
    using namespace bench::join_project;
    static const bench::Method methods[] = {
        {"gjp", run_gjp},
        {"phj_tr", run_phj_tr},
        {"tcudb", run_tcudb},
        {"tensor_core_mm", run_tensor_core_mm},
    };
    return bench::run_method(argc, argv, methods);
}
