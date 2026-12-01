#pragma once

#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace bench {

using Relation = std::vector<std::pair<int, int>>;

template <typename T>
inline bool get_arg(int argc, char** argv, const char* key, T& value) {
    const std::string prefix = std::string("--") + key + "=";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind(prefix, 0) == 0) {
            std::istringstream iss(arg.substr(prefix.length()));
            iss >> value;
            return !iss.fail();
        }
    }
    return false;
}

inline bool get_choice(int argc, char** argv, const char* key,
                       std::initializer_list<const char*> choices, std::string& value) {
    value.clear();
    get_arg(argc, argv, key, value);
    for (const char* choice : choices) {
        if (value == choice) return true;
    }
    std::cerr << (value.empty() ? std::string("Missing --") + key
                                : std::string("Unknown --") + key + "=" + value)
              << "; choose one of:";
    for (const char* choice : choices) std::cerr << ' ' << choice;
    std::cerr << std::endl;
    return false;
}

struct Method {
    const char* name;
    int (*run)(int argc, char** argv);
};

template <std::size_t N>
int run_method(int argc, char** argv, const Method (&methods)[N]) {
    std::string name;
    get_arg(argc, argv, "method", name);
    for (const Method& method : methods) {
        if (name == method.name) return method.run(argc, argv);
    }
    std::cerr << (name.empty() ? std::string("Missing --method")
                               : std::string("Unknown --method=") + name)
              << "; choose one of:";
    for (const Method& method : methods) std::cerr << ' ' << method.name;
    std::cerr << std::endl;
    return EXIT_FAILURE;
}

template <typename T>
inline void print_vector(const std::string& label, const std::vector<T>& values) {
    std::cout << label << ": ";
    for (const T& v : values) std::cout << v << " ";
    std::cout << std::endl;
}

}  // namespace bench
