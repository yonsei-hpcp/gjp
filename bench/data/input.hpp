#pragma once

#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <bench/common/driver.hpp>
#include <bench/data/real_datasets.hpp>
#include <bench/data/synthetic.hpp>

namespace bench::data {

inline bool generate_input_dataset(
    int argc, char** argv,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S)
{
    std::string dataset;
    if (get_arg(argc, argv, "dataset", dataset)) {
        std::string path;
        get_arg(argc, argv, "path", path);
        if (generate_dataset(dataset, path, R, S) < 0) {
            std::cout << "Dataset generation failed!" << std::endl;
            return false;
        }
    } else {
        generate_synthetic_relations(R, S, synthetic_config_from_args(argc, argv));
    }
    return true;
}

}  // namespace bench::data
