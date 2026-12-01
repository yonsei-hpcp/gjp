#include <bench/common/driver.hpp>
#include <bench/join_aggregate/gjp_phj_tr_hgb.cuh>
#include <bench/join_aggregate/tcudb.cuh>

int main(int argc, char** argv)
{
    using namespace bench::join_aggregate;
    static const bench::Method methods[] = {
        {"gjp", [](int c, char** v) { return run(c, v, Algorithm::GJP); }},
        {"phj_tr_hgb", [](int c, char** v) { return run(c, v, Algorithm::PHJTR_HGB); }},
        {"tcudb", run_tcudb},
    };
    return bench::run_method(argc, argv, methods);
}
