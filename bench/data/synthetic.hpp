#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <bench/common/driver.hpp>

namespace bench::data {

inline void cyclic_shuffled_sequence(int* arr, int n, int max_value, std::mt19937& gen) {
    for (int i = 0; i < n; ++i) arr[i] = (i + 1) % max_value;
    for (int i = n - 1; i > 0; --i) {
        std::uniform_int_distribution<int> pick(0, i - 1);
        std::swap(arr[i], arr[pick(gen)]);
    }
}

inline void zipf_sequence(int* arr, int n, int max_value, float alpha, std::mt19937& gen) {
    std::vector<double> probabilities(max_value);
    for (int i = 0; i < max_value; ++i) probabilities[i] = 1.0 / std::pow(i + 1, alpha);
    const double sum = std::accumulate(probabilities.begin(), probabilities.end(), 0.0);
    for (double& p : probabilities) p /= sum;
    std::discrete_distribution<int> zipf(probabilities.begin(), probabilities.end());
    for (int i = 0; i < n; ++i) arr[i] = zipf(gen);
}

inline void generate_column(std::vector<int>& col, int n, int max_value, float alpha, unsigned int seed) {
    col.resize(n);
    std::mt19937 gen(seed);
    if (alpha == 0.0f) {
        const int full_blocks = n / max_value;
        for (int b = 0; b < full_blocks; ++b) {
            cyclic_shuffled_sequence(col.data() + (size_t)b * max_value, max_value, max_value, gen);
        }
        const int remainder = n % max_value;
        if (remainder > 0) {
            cyclic_shuffled_sequence(col.data() + (size_t)full_blocks * max_value, remainder, max_value, gen);
        }
    } else {
        zipf_sequence(col.data(), n, max_value, alpha, gen);
    }
}

inline void create_random_tuples(
    std::vector<std::pair<int, int>>& table,
    int num_tuples, int max_first, int max_second,
    float alpha_first, float alpha_second,
    unsigned int seed_first, unsigned int seed_second)
{
    std::vector<int> first, second;
    generate_column(first, num_tuples, max_first, alpha_first, seed_first);
    generate_column(second, num_tuples, max_second, alpha_second, seed_second);
    table.clear();
    table.reserve(num_tuples);
    for (int i = 0; i < num_tuples; ++i) table.push_back({first[i], second[i]});
}

struct SyntheticConfig {
    int R_size = 100000;
    int S_size = 100000;
    int X_cardinality = 1000;
    int Y_cardinality = 1000;
    int Z_cardinality = 1000;
    float alpha_x = 0.0f;
    float alpha_y = 0.0f;
    float alpha_z = 0.0f;
    // Predicate selectivity on the X and Z domains.
    // After R and S are generated, R keeps the tuples whose x is in the selected X prefix and S the tuples whose z is in the selected Z prefix.
    // Negative means no predicate.
    double xz_filter_selectivity = -1.0;
    unsigned int seed = 42;
};

inline SyntheticConfig synthetic_config_from_args(int argc, char** argv) {
    SyntheticConfig cfg;
    get_arg(argc, argv, "R_size", cfg.R_size);
    get_arg(argc, argv, "S_size", cfg.S_size);
    get_arg(argc, argv, "X_cardinality", cfg.X_cardinality);
    get_arg(argc, argv, "Y_cardinality", cfg.Y_cardinality);
    get_arg(argc, argv, "Z_cardinality", cfg.Z_cardinality);
    get_arg(argc, argv, "zipf_x", cfg.alpha_x);
    get_arg(argc, argv, "zipf_y", cfg.alpha_y);
    get_arg(argc, argv, "zipf_z", cfg.alpha_z);
    get_arg(argc, argv, "xz_filter_selectivity", cfg.xz_filter_selectivity);
    get_arg(argc, argv, "gen_seed", cfg.seed);
    return cfg;
}

inline bool uses_xz_filter(const SyntheticConfig& cfg) {
    return std::isfinite(cfg.xz_filter_selectivity) && cfg.xz_filter_selectivity >= 0.0;
}

inline double clamped_xz_filter_selectivity(const SyntheticConfig& cfg) {
    return std::max(0.0, std::min(1.0, cfg.xz_filter_selectivity));
}

inline int filter_domain_count(int domain_size, const SyntheticConfig& cfg) {
    if (domain_size <= 0) return 0;
    if (!uses_xz_filter(cfg)) return domain_size;
    const long double target = std::round((long double)clamped_xz_filter_selectivity(cfg) * (long double)domain_size);
    if (target <= 0.0L) return 0;
    if (target >= (long double)domain_size) return domain_size;
    return (int)target;
}

inline void keep_first_values_below(std::vector<std::pair<int, int>>& table, int bound) {
    if (bound <= 0) {
        table.clear();
        return;
    }
    size_t out = 0;
    for (size_t i = 0; i < table.size(); ++i) {
        if (table[i].first < bound) table[out++] = table[i];
    }
    table.resize(out);
}

inline void apply_xz_filter(
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S,
    const SyntheticConfig& cfg)
{
    const int kept_x = filter_domain_count(cfg.X_cardinality, cfg);
    const int kept_z = filter_domain_count(cfg.Z_cardinality, cfg);
    const size_t raw_R = R.size();
    const size_t raw_S = S.size();
    keep_first_values_below(R, kept_x);
    keep_first_values_below(S, kept_z);
    std::cout << "Synthetic x_filter_selectivity requested: "
              << clamped_xz_filter_selectivity(cfg) << std::endl;
    std::cout << "Synthetic z_filter_selectivity requested: "
              << clamped_xz_filter_selectivity(cfg) << std::endl;
    std::cout << "Synthetic x predicate kept values: " << kept_x << " / " << cfg.X_cardinality << std::endl;
    std::cout << "Synthetic z predicate kept values: " << kept_z << " / " << cfg.Z_cardinality << std::endl;
    std::cout << "Synthetic R tuples after x predicate: " << R.size() << " / " << raw_R << std::endl;
    std::cout << "Synthetic S tuples after z predicate: " << S.size() << " / " << raw_S << std::endl;
}

inline void generate_synthetic_relations(
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S,
    const SyntheticConfig& cfg)
{
    create_random_tuples(R, cfg.R_size, cfg.X_cardinality, cfg.Y_cardinality, cfg.alpha_x, cfg.alpha_y,
                         cfg.seed + 11u, cfg.seed + 23u);
    create_random_tuples(S, cfg.S_size, cfg.Z_cardinality, cfg.Y_cardinality, cfg.alpha_z, cfg.alpha_y,
                         cfg.seed + 37u, cfg.seed + 53u);
    if (uses_xz_filter(cfg)) apply_xz_filter(R, S, cfg);
}

}  // namespace bench::data
