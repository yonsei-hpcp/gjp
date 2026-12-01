#pragma once

#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

namespace baselines::tcudb {

inline uint32_t count_distinct_join_keys(
    const std::vector<std::pair<int, int>>& R,
    const std::vector<std::pair<int, int>>& S)
{
    std::unordered_set<int> distinct_y;
    for (const auto& t : R) distinct_y.insert(t.second);
    for (const auto& t : S) distinct_y.insert(t.second);
    return (uint32_t)distinct_y.size();
}

inline double join_key_density(uint32_t distinct_keys) {
    return distinct_keys == 0 ? 0.0 : 1.0 / static_cast<double>(distinct_keys);
}

}  // namespace baselines::tcudb
