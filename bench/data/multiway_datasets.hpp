#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <bench/data/real_datasets.hpp>

namespace bench::multiway {

struct HostRelation {
    std::string name;
    std::vector<std::pair<int, int>> tuples;
    std::size_t left_domain = 0;
    std::size_t right_domain = 0;
};

struct PlanNode {
    bool is_leaf = false;
    int relation_index = -1;
    int left = -1;
    int right = -1;
    std::string stage_label;
    std::string operation;
};

struct MultiwayDataset {
    std::string benchmark_name;
    std::string query_label;
    std::string order_label;
    std::vector<HostRelation> relations;
    std::vector<PlanNode> plan;
    int root = -1;
};

static inline std::size_t distinct_small_domain(const std::vector<std::pair<int, int>>& tuples, bool use_first)
{
    std::unordered_set<int> values;
    values.reserve(64);
    for (const auto& tuple : tuples) {
        values.insert(use_first ? tuple.first : tuple.second);
    }
    return values.size();
}

struct Q16PartGroupKey {
    std::string brand;
    std::string type;
    int size = 0;

    bool operator==(const Q16PartGroupKey& other) const
    {
        return size == other.size && brand == other.brand && type == other.type;
    }
};

struct Q16PartGroupKeyHash {
    std::size_t operator()(const Q16PartGroupKey& key) const
    {
        std::size_t seed = std::hash<std::string>{}(key.brand);
        seed ^= std::hash<std::string>{}(key.type) +
                0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2);
        seed ^= std::hash<int>{}(key.size) +
                0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2);
        return seed;
    }
};

static inline bool q16_selected_part_size(int size)
{
    switch (size) {
        case 49:
        case 14:
        case 23:
        case 45:
        case 19:
        case 3:
        case 36:
        case 9:
            return true;
        default:
            return false;
    }
}

static inline bool q16_supplier_is_eligible(const std::string& comment)
{
    const std::size_t customer = comment.find("Customer");
    if (customer == std::string::npos) return true;
    const std::size_t complaints = comment.find("Complaints", customer + 8);
    return complaints == std::string::npos;
}

static inline int add_leaf(MultiwayDataset& out, int relation_index)
{
    PlanNode node;
    node.is_leaf = true;
    node.relation_index = relation_index;
    out.plan.push_back(std::move(node));
    return static_cast<int>(out.plan.size()) - 1;
}

static inline int add_stage(
    MultiwayDataset& out,
    int left, int right,
    const std::string& stage_label,
    const std::string& operation)
{
    PlanNode node;
    node.left = left;
    node.right = right;
    node.stage_label = stage_label;
    node.operation = operation;
    out.plan.push_back(std::move(node));
    return static_cast<int>(out.plan.size()) - 1;
}

static inline bool is_q3_benchmark(const std::string& benchmark)
{
    return benchmark == "tpch_q3_derived_left" || benchmark == "tpch_q3_derived_right";
}

static inline bool is_q2_full_benchmark(const std::string& benchmark)
{
    return benchmark == "tpch_q2_full_derived_o1_left_deep" ||
           benchmark == "tpch_q2_full_derived_o2_center_left" ||
           benchmark == "tpch_q2_full_derived_o3_balanced" ||
           benchmark == "tpch_q2_full_derived_o4_center_right" ||
           benchmark == "tpch_q2_full_derived_o5_right_deep";
}

static inline bool is_q16_benchmark(const std::string& benchmark)
{
    return benchmark == "tpch_q16_derived_left" || benchmark == "tpch_q16_derived_right";
}

static inline bool is_q8_benchmark(const std::string& benchmark)
{
    return benchmark == "tpch_q8_derived_o1_left_deep" ||
           benchmark == "tpch_q8_derived_o2_inner_left" ||
           benchmark == "tpch_q8_derived_o3_balanced" ||
           benchmark == "tpch_q8_derived_o4_inner_right" ||
           benchmark == "tpch_q8_derived_o5_right_deep";
}

static inline void build_q3_plan(MultiwayDataset& out)
{
    const int A = add_leaf(out, 0);
    const int B = add_leaf(out, 1);
    const int C = add_leaf(out, 2);

    if (out.benchmark_name == "tpch_q3_derived_left") {
        out.order_label = "Left";
        const int AB = add_stage(out, A, B, "1", "Customer x Orders");
        out.root = add_stage(out, AB, C, "2-final", "(Customer x Orders) x Lineitem");
    } else {
        out.order_label = "Right";
        const int BC = add_stage(out, B, C, "1", "Orders x Lineitem");
        out.root = add_stage(out, A, BC, "2-final", "Customer x (Orders x Lineitem)");
    }
}

static inline void build_q16_plan(MultiwayDataset& out)
{
    const int A = add_leaf(out, 0);
    const int B = add_leaf(out, 1);
    const int C = add_leaf(out, 2);

    if (out.benchmark_name == "tpch_q16_derived_left") {
        out.order_label = "Left";
        const int AB = add_stage(out, A, B, "1", "PartGroup x Partsupp");
        out.root = add_stage(out, AB, C, "2-final", "(PartGroup x Partsupp) x EligibleSupplier");
    } else {
        out.order_label = "Right";
        const int BC = add_stage(out, B, C, "1", "Partsupp x EligibleSupplier");
        out.root = add_stage(out, A, BC, "2-final", "PartGroup x (Partsupp x EligibleSupplier)");
    }
}

static inline void build_q2_full_plan(MultiwayDataset& out)
{
    const int A = add_leaf(out, 0);
    const int B = add_leaf(out, 1);
    const int C = add_leaf(out, 2);
    const int D = add_leaf(out, 3);

    if (out.benchmark_name == "tpch_q2_full_derived_o1_left_deep") {
        out.order_label = "O1-left-deep";
        const int AB = add_stage(out, A, B, "1", "Part x Partsupp");
        const int ABC = add_stage(out, AB, C, "2", "(Part x Partsupp) x Supplier");
        out.root = add_stage(out, ABC, D, "3-final", "((Part x Partsupp) x Supplier) x Nation");
    } else if (out.benchmark_name == "tpch_q2_full_derived_o2_center_left") {
        out.order_label = "O2-center-first-left";
        const int BC = add_stage(out, B, C, "1", "Partsupp x Supplier");
        const int ABC = add_stage(out, A, BC, "2", "Part x (Partsupp x Supplier)");
        out.root = add_stage(out, ABC, D, "3-final", "(Part x (Partsupp x Supplier)) x Nation");
    } else if (out.benchmark_name == "tpch_q2_full_derived_o3_balanced") {
        out.order_label = "O3-balanced";
        const int AB = add_stage(out, A, B, "1-left", "Part x Partsupp");
        const int CD = add_stage(out, C, D, "1-right", "Supplier x Nation");
        out.root = add_stage(out, AB, CD, "2-final", "(Part x Partsupp) x (Supplier x Nation)");
    } else if (out.benchmark_name == "tpch_q2_full_derived_o4_center_right") {
        out.order_label = "O4-center-first-right";
        const int BC = add_stage(out, B, C, "1", "Partsupp x Supplier");
        const int BCD = add_stage(out, BC, D, "2", "(Partsupp x Supplier) x Nation");
        out.root = add_stage(out, A, BCD, "3-final", "Part x ((Partsupp x Supplier) x Nation)");
    } else {
        out.order_label = "O5-right-deep";
        const int CD = add_stage(out, C, D, "1", "Supplier x Nation");
        const int BCD = add_stage(out, B, CD, "2", "Partsupp x (Supplier x Nation)");
        out.root = add_stage(out, A, BCD, "3-final", "Part x (Partsupp x (Supplier x Nation))");
    }
}

static inline void build_q8_plan(MultiwayDataset& out)
{
    const int A = add_leaf(out, 0);
    const int B = add_leaf(out, 1);
    const int C = add_leaf(out, 2);
    const int D = add_leaf(out, 3);

    if (out.benchmark_name == "tpch_q8_derived_o1_left_deep") {
        out.order_label = "O1-left-deep";
        const int AB = add_stage(out, A, B, "1", "Part x Lineitem");
        const int ABC = add_stage(out, AB, C, "2", "(Part x Lineitem) x Supplier");
        out.root = add_stage(out, ABC, D, "3-final", "((Part x Lineitem) x Supplier) x Nation");
    } else if (out.benchmark_name == "tpch_q8_derived_o2_inner_left") {
        out.order_label = "O2-inner-left";
        const int BC = add_stage(out, B, C, "1", "Lineitem x Supplier");
        const int ABC = add_stage(out, A, BC, "2", "Part x (Lineitem x Supplier)");
        out.root = add_stage(out, ABC, D, "3-final", "(Part x (Lineitem x Supplier)) x Nation");
    } else if (out.benchmark_name == "tpch_q8_derived_o3_balanced") {
        out.order_label = "O3-balanced";
        const int AB = add_stage(out, A, B, "1-left", "Part x Lineitem");
        const int CD = add_stage(out, C, D, "1-right", "Supplier x Nation");
        out.root = add_stage(out, AB, CD, "2-final", "(Part x Lineitem) x (Supplier x Nation)");
    } else if (out.benchmark_name == "tpch_q8_derived_o4_inner_right") {
        out.order_label = "O4-inner-right";
        const int BC = add_stage(out, B, C, "1", "Lineitem x Supplier");
        const int BCD = add_stage(out, BC, D, "2", "(Lineitem x Supplier) x Nation");
        out.root = add_stage(out, A, BCD, "3-final", "Part x ((Lineitem x Supplier) x Nation)");
    } else {
        out.order_label = "O5-right-deep";
        const int CD = add_stage(out, C, D, "1", "Supplier x Nation");
        const int BCD = add_stage(out, B, CD, "2", "Lineitem x (Supplier x Nation)");
        out.root = add_stage(out, A, BCD, "3-final", "Part x (Lineitem x (Supplier x Nation))");
    }
}

static inline MultiwayDataset load_q3_dataset(const std::string& benchmark, const std::string& dataset_path)
{
    MultiwayDataset out;
    out.benchmark_name = benchmark;
    out.query_label = "Q3-derived-modified-pattern";
    out.relations.resize(3);

    std::unordered_map<std::string, int> segment_ids;
    HostRelation& A = out.relations[0];
    A.name = "Customer";
    bench::data::load_tpch_category_i32_pair_columns(
        dataset_path, "customer",
        "C_MKTSEGMENT", "C_CUSTKEY",
        A.tuples, segment_ids);

    HostRelation& B = out.relations[1];
    B.name = "Orders";
    bench::data::load_tpch_i32_pair_columns(dataset_path, "orders", "O_CUSTKEY", "O_ORDERKEY", B.tuples);

    std::unordered_map<std::string, int> shipdate_ids;
    HostRelation& C = out.relations[2];
    C.name = "Lineitem";
    bench::data::load_tpch_category_i32_pair_columns(
        dataset_path, "lineitem",
        "L_SHIPDATE", "L_ORDERKEY",
        C.tuples, shipdate_ids);
    for (auto& tuple : C.tuples) std::swap(tuple.first, tuple.second);

    const std::size_t customer_count = A.tuples.size();
    const std::size_t order_count = B.tuples.size();
    A.left_domain = segment_ids.size();
    A.right_domain = customer_count;
    B.left_domain = customer_count;
    B.right_domain = order_count;
    C.left_domain = order_count;
    C.right_domain = shipdate_ids.size();

    build_q3_plan(out);
    return out;
}

static inline MultiwayDataset load_q16_dataset(const std::string& benchmark, const std::string& dataset_path)
{
    MultiwayDataset out;
    out.benchmark_name = benchmark;
    out.query_label = "Q16-derived-count-distinct";
    out.relations.resize(3);

    HostRelation& A = out.relations[0];
    A.name = "PartGroup";
    const std::string part_path = bench::data::join_path(dataset_path, "part.tbl");
    std::ifstream part_input(part_path);
    if (!part_input) {
        throw std::runtime_error("Cannot open delimited table: " + part_path);
    }
    bench::data::reserve_pair_capacity_from_file(part_path, A.tuples, 160);
    std::unordered_map<Q16PartGroupKey, int, Q16PartGroupKeyHash> group_ids;
    std::string line;
    std::size_t row = 0;
    std::size_t total_part_count = 0;
    while (std::getline(part_input, line)) {
        ++row;
        if (line.empty()) continue;
        ++total_part_count;
        const auto fields = bench::data::split_tpch_fields<9>(line, part_path, row, "PART");
        const int part_key = bench::data::parse_i32_field(
            fields[0].first, fields[0].second,
            "P_PARTKEY", part_path, row);
        const std::string brand(fields[3].first, static_cast<std::size_t>(fields[3].second - fields[3].first));
        const std::string type(fields[4].first, static_cast<std::size_t>(fields[4].second - fields[4].first));
        const int size = bench::data::parse_i32_field(fields[5].first, fields[5].second, "P_SIZE", part_path, row);
        if (brand == "Brand#45" || type.rfind("MEDIUM POLISHED", 0) == 0 || !q16_selected_part_size(size)) {
            continue;
        }

        Q16PartGroupKey group_key{brand, type, size};
        auto inserted = group_ids.emplace(std::move(group_key), static_cast<int>(group_ids.size()));
        A.tuples.emplace_back(inserted.first->second, part_key);
    }

    HostRelation& B = out.relations[1];
    B.name = "Partsupp";
    bench::data::load_tpch_i32_pair_columns(dataset_path, "partsupp", "PS_PARTKEY", "PS_SUPPKEY", B.tuples);

    HostRelation& C = out.relations[2];
    C.name = "EligibleSupplier";
    const std::string supplier_path = bench::data::join_path(dataset_path, "supplier.tbl");
    std::ifstream supplier_input(supplier_path);
    if (!supplier_input) {
        throw std::runtime_error("Cannot open delimited table: " + supplier_path);
    }
    bench::data::reserve_pair_capacity_from_file(supplier_path, C.tuples, 192);
    row = 0;
    std::size_t total_supplier_count = 0;
    while (std::getline(supplier_input, line)) {
        ++row;
        if (line.empty()) continue;
        ++total_supplier_count;
        const auto fields = bench::data::split_tpch_fields<7>(line, supplier_path, row, "SUPPLIER");
        const int supplier_key = bench::data::parse_i32_field(
            fields[0].first, fields[0].second,
            "S_SUPPKEY", supplier_path, row);
        const std::string comment(fields[6].first, static_cast<std::size_t>(fields[6].second - fields[6].first));
        if (q16_supplier_is_eligible(comment)) {
            C.tuples.emplace_back(supplier_key, supplier_key);
        }
    }

    A.left_domain = group_ids.size();
    A.right_domain = total_part_count;
    B.left_domain = total_part_count;
    B.right_domain = total_supplier_count;
    C.left_domain = total_supplier_count;
    C.right_domain = C.tuples.size();

    build_q16_plan(out);
    return out;
}

static inline MultiwayDataset load_q2_full_dataset(const std::string& benchmark, const std::string& dataset_path)
{
    MultiwayDataset out;
    out.benchmark_name = benchmark;
    out.query_label = "Q2-derived-full";
    out.relations.resize(4);

    std::unordered_map<std::string, int> mfgr_ids;
    HostRelation& A = out.relations[0];
    A.name = "Part";
    bench::data::load_tpch_category_i32_pair_columns(dataset_path, "part", "P_MFGR", "P_PARTKEY", A.tuples, mfgr_ids);

    HostRelation& B = out.relations[1];
    B.name = "Partsupp";
    bench::data::load_tpch_i32_pair_columns(dataset_path, "partsupp", "PS_PARTKEY", "PS_SUPPKEY", B.tuples);

    HostRelation& C = out.relations[2];
    C.name = "Supplier";
    bench::data::load_tpch_i32_pair_columns(dataset_path, "supplier", "S_SUPPKEY", "S_NATIONKEY", C.tuples);

    std::unordered_map<std::string, int> nation_name_ids;
    HostRelation& D = out.relations[3];
    D.name = "Nation";
    bench::data::load_tpch_category_i32_pair_columns(
        dataset_path, "nation", "N_NAME", "N_NATIONKEY",
        D.tuples, nation_name_ids);
    for (auto& tuple : D.tuples) std::swap(tuple.first, tuple.second);

    const std::size_t part_count = A.tuples.size();
    const std::size_t supplier_count = C.tuples.size();
    const std::size_t nation_key_count = distinct_small_domain(D.tuples, true);
    A.left_domain = mfgr_ids.size();
    A.right_domain = part_count;
    B.left_domain = part_count;
    B.right_domain = supplier_count;
    C.left_domain = supplier_count;
    C.right_domain = nation_key_count;
    D.left_domain = nation_key_count;
    D.right_domain = nation_name_ids.size();

    build_q2_full_plan(out);
    return out;
}

static inline MultiwayDataset load_q8_dataset(const std::string& benchmark, const std::string& dataset_path)
{
    MultiwayDataset out;
    out.benchmark_name = benchmark;
    out.query_label = "Q8-derived-supplier-side";
    out.relations.resize(4);

    std::unordered_map<std::string, int> part_type_ids;
    HostRelation& A = out.relations[0];
    A.name = "Part";
    bench::data::load_tpch_category_i32_pair_columns(
        dataset_path, "part", "P_TYPE", "P_PARTKEY", A.tuples, part_type_ids);

    HostRelation& B = out.relations[1];
    B.name = "Lineitem";
    bench::data::load_tpch_i32_pair_columns(dataset_path, "lineitem", "L_PARTKEY", "L_SUPPKEY", B.tuples);

    HostRelation& C = out.relations[2];
    C.name = "Supplier";
    bench::data::load_tpch_i32_pair_columns(dataset_path, "supplier", "S_SUPPKEY", "S_NATIONKEY", C.tuples);

    std::unordered_map<std::string, int> nation_name_ids;
    HostRelation& D = out.relations[3];
    D.name = "Nation";
    // The shared category loader emits (category-id, integer).
    // Q8 needs the transpose, (N_NATIONKEY, N_NAME-id), so swap the two columns once on host.
    bench::data::load_tpch_category_i32_pair_columns(
        dataset_path, "nation", "N_NAME", "N_NATIONKEY", D.tuples, nation_name_ids);
    for (auto& tuple : D.tuples) {
        std::swap(tuple.first, tuple.second);
    }

    const std::size_t part_count = A.tuples.size();
    const std::size_t supplier_count = C.tuples.size();
    const std::size_t nation_key_count = distinct_small_domain(D.tuples, true);
    A.left_domain = part_type_ids.size();
    A.right_domain = part_count;
    B.left_domain = part_count;
    B.right_domain = supplier_count;
    C.left_domain = supplier_count;
    C.right_domain = nation_key_count;
    D.left_domain = nation_key_count;
    D.right_domain = nation_name_ids.size();

    build_q8_plan(out);
    return out;
}

static inline MultiwayDataset load_multiway_dataset(const std::string& benchmark, const std::string& dataset_path)
{
    if (is_q3_benchmark(benchmark)) {
        return load_q3_dataset(benchmark, dataset_path);
    }
    if (is_q2_full_benchmark(benchmark)) {
        return load_q2_full_dataset(benchmark, dataset_path);
    }
    if (is_q8_benchmark(benchmark)) {
        return load_q8_dataset(benchmark, dataset_path);
    }
    if (is_q16_benchmark(benchmark)) {
        return load_q16_dataset(benchmark, dataset_path);
    }
    throw std::runtime_error(
        "Unsupported multiway dataset '" + benchmark + "'. Expected one of: "
        "tpch_q3_derived_left, tpch_q3_derived_right, "
        "tpch_q2_full_derived_o1_left_deep, "
        "tpch_q2_full_derived_o2_center_left, "
        "tpch_q2_full_derived_o3_balanced, "
        "tpch_q2_full_derived_o4_center_right, "
        "tpch_q2_full_derived_o5_right_deep, "
        "tpch_q8_derived_o1_left_deep, tpch_q8_derived_o2_inner_left, "
        "tpch_q8_derived_o3_balanced, tpch_q8_derived_o4_inner_right, "
        "tpch_q8_derived_o5_right_deep, "
        "tpch_q16_derived_left, tpch_q16_derived_right");
}

}  // namespace bench::multiway
