#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <bench/data/real_datasets.hpp>

namespace bench::data::join_aggregate {

struct Dataset {
    std::string benchmark;
    std::string description;
    std::string left_attribute;
    std::string right_attribute;
    // R(x,y) and S(y,z) tuples.
    std::vector<std::pair<int, int>> r_xy;
    std::vector<std::pair<int, int>> s_yz;
    // Aligned fixed-point payloads of the SUM Join-Aggregate datasets.
    std::vector<std::int32_t> r_value;
    std::vector<std::int32_t> s_value;
    std::int64_t aggregate_value_scale = 1;
    std::uint64_t max_abs_r_value = 0;
    std::uint64_t max_abs_s_value = 0;
    bool sum_product_strictly_positive = false;
    bool exclude_equal_pairs = false;
    std::size_t hgb_groups_upper_bound_hint = 0;
    bool r_join_key_unique = false;
    std::size_t logical_x_domain_count = 0;
    std::size_t logical_z_domain_count = 0;
};

static inline void set_hgb_pair_domain_upper_bound(Dataset& dataset)
{
    if (dataset.r_xy.empty() || dataset.s_yz.empty()) {
        dataset.logical_x_domain_count = 0;
        dataset.logical_z_domain_count = 0;
        return;
    }

    std::unordered_set<int> x_values;
    std::unordered_set<int> z_values;
    constexpr std::size_t DOMAIN_RESERVE_CAP = 1ull << 20;
    x_values.reserve(std::min(dataset.r_xy.size(), DOMAIN_RESERVE_CAP));
    z_values.reserve(std::min(dataset.s_yz.size(), DOMAIN_RESERVE_CAP));
    for (const auto& pair : dataset.r_xy) x_values.insert(pair.first);
    for (const auto& pair : dataset.s_yz) z_values.insert(pair.second);

    const std::size_t nx = x_values.size();
    const std::size_t nz = z_values.size();
    dataset.logical_x_domain_count = nx;
    dataset.logical_z_domain_count = nz;
    std::size_t pair_domain_bound = 0;
    if (nx != 0 && nz > std::numeric_limits<std::size_t>::max() / nx) {
        pair_domain_bound = std::numeric_limits<std::size_t>::max();
    } else {
        pair_domain_bound = nx * nz;
    }
    if (dataset.hgb_groups_upper_bound_hint == 0) {
        dataset.hgb_groups_upper_bound_hint = pair_domain_bound;
    } else {
        dataset.hgb_groups_upper_bound_hint = std::min(dataset.hgb_groups_upper_bound_hint, pair_domain_bound);
    }
}

static inline std::uint64_t max_abs_payload(const std::vector<std::int32_t>& values)
{
    std::uint64_t maximum = 0;
    for (const std::int32_t value : values) {
        const std::int64_t widened = value;
        const std::uint64_t magnitude = widened < 0
            ? static_cast<std::uint64_t>(-widened)
            : static_cast<std::uint64_t>(widened);
        maximum = std::max(maximum, magnitude);
    }
    return maximum;
}

static inline Dataset load_membership_self_join(const std::string& benchmark, const std::string& dataset_path)
{
    Dataset out;
    out.benchmark = benchmark;
    out.left_attribute = "user_id";
    out.right_attribute = "user_id";

    if (benchmark == "movielens2") {
        bench::data::Table ratings(bench::data::join_path(dataset_path, "ratings"));
        auto user_id = ratings.load_i32_mmap("userId");
        auto item_id = ratings.load_i32_mmap("movieId");
        out.description = "MovieLens 1M movie pairs counted by common users";
        out.left_attribute = "movie_id";
        out.right_attribute = out.left_attribute;
        out.r_xy.reserve(static_cast<std::size_t>(ratings.num_rows));
        out.s_yz.reserve(static_cast<std::size_t>(ratings.num_rows));
        for (int i = 0; i < ratings.num_rows; ++i) {
            // The ratings datasets have one row per (user,movie).
            // Per the benchmark contract, no runtime input deduplication is performed.
            const int entity = item_id.data[i];
            const int member = user_id.data[i];
            out.r_xy.emplace_back(entity, member);
            out.s_yz.emplace_back(member, entity);
        }
        return out;
    }

    if (benchmark == "jokes") {
        bench::data::Table jokes(bench::data::join_path(dataset_path, "edges"));
        auto user_id = jokes.load_i32_mmap("user_id");
        auto joke_id = jokes.load_i32_mmap("joke_id");
        out.description = "Jester common-rated jokes";
        out.hgb_groups_upper_bound_hint = 750000000ull;
        out.r_xy.reserve(static_cast<std::size_t>(jokes.num_rows));
        out.s_yz.reserve(static_cast<std::size_t>(jokes.num_rows));
        for (int i = 0; i < jokes.num_rows; ++i) {
            out.r_xy.emplace_back(user_id.data[i], joke_id.data[i]);
            out.s_yz.emplace_back(joke_id.data[i], user_id.data[i]);
        }
        return out;
    }

    throw std::invalid_argument("Unsupported membership benchmark: " + benchmark);
}

static inline Dataset load_bipartite_self_join(
    const std::string& benchmark,
    const std::string& dataset_path, const std::string& table_name,
    const std::string& entity_column, const std::string& member_column,
    const std::string& entity_attribute,
    const std::string& description)
{
    Dataset out;
    out.benchmark = benchmark;
    out.description = description;
    out.left_attribute = entity_attribute;
    out.right_attribute = entity_attribute;

    bench::data::Table table(bench::data::join_path(dataset_path, table_name));
    auto entity = table.load_i32_mmap(entity_column);
    auto member = table.load_i32_mmap(member_column);
    out.r_xy.reserve(static_cast<std::size_t>(table.num_rows));
    out.s_yz.reserve(static_cast<std::size_t>(table.num_rows));
    for (int i = 0; i < table.num_rows; ++i) {
        out.r_xy.emplace_back(entity.data[i], member.data[i]);
        out.s_yz.emplace_back(member.data[i], entity.data[i]);
    }
    return out;
}

static inline Dataset load_two_hop_edge_join(
    const std::string& benchmark,
    const std::string& dataset_path, const std::string& table_name,
    const std::string& source_column, const std::string& destination_column,
    const std::string& entity_attribute,
    const std::string& description)
{
    Dataset out;
    out.benchmark = benchmark;
    out.description = description;
    out.left_attribute = entity_attribute;
    out.right_attribute = entity_attribute;

    bench::data::Table edges(bench::data::join_path(dataset_path, table_name));
    auto source = edges.load_i32_mmap(source_column);
    auto destination = edges.load_i32_mmap(destination_column);
    out.r_xy.reserve(static_cast<std::size_t>(edges.num_rows));
    out.s_yz.reserve(static_cast<std::size_t>(edges.num_rows));
    for (int i = 0; i < edges.num_rows; ++i) {
        out.r_xy.emplace_back(source.data[i], destination.data[i]);
        out.s_yz.emplace_back(source.data[i], destination.data[i]);
    }
    return out;
}

static inline Dataset load_hetrec_user_bookmark_join(const std::string& benchmark, const std::string& dataset_path)
{
    Dataset out;
    out.benchmark = benchmark;
    out.description = "HetRec users and bookmarks joined through tags";
    out.left_attribute = "user_id";
    out.right_attribute = "bookmark_id";

    bench::data::Table user_tags(bench::data::join_path(dataset_path, "user_taggedbookmarks"));
    bench::data::Table bookmark_tags(bench::data::join_path(dataset_path, "bookmark_tags"));
    auto user_id = user_tags.load_i32_mmap("userID");
    auto user_tag_id = user_tags.load_i32_mmap("tagID");
    auto bookmark_tag_id = bookmark_tags.load_i32_mmap("tagID");
    auto bookmark_id = bookmark_tags.load_i32_mmap("bookmarkID");

    out.r_xy.reserve(static_cast<std::size_t>(user_tags.num_rows));
    out.s_yz.reserve(static_cast<std::size_t>(bookmark_tags.num_rows));
    for (int i = 0; i < user_tags.num_rows; ++i) {
        out.r_xy.emplace_back(user_id.data[i], user_tag_id.data[i]);
    }
    for (int i = 0; i < bookmark_tags.num_rows; ++i) {
        out.s_yz.emplace_back(bookmark_tag_id.data[i], bookmark_id.data[i]);
    }
    return out;
}

static inline Dataset load_real_world(const std::string& benchmark, const std::string& dataset_path)
{
    if (benchmark == "amazon_edges") {
        return load_two_hop_edge_join(
            benchmark, dataset_path, "edges", "src", "dst", "product_id",
            "Amazon products counted by directed two-hop co-purchase paths");
    }
    if (benchmark == "dblp") {
        return load_bipartite_self_join(
            benchmark, dataset_path, "edges", "author_id", "paper_id",
            "author_id",
            "DBLP author pairs counted by common papers");
    }
    if (benchmark == "enron") {
        return load_two_hop_edge_join(
            benchmark, dataset_path, "edges", "src_id", "dst_id", "person_id",
            "Enron people counted by directed two-hop email paths");
    }
    if (benchmark == "hetrec_user_bookmark") {
        return load_hetrec_user_bookmark_join(benchmark, dataset_path);
    }
    if (benchmark == "imdb") {
        return load_bipartite_self_join(
            benchmark, dataset_path, "person_movie", "pid", "mid",
            "person_id",
            "IMDB people counted by common movie appearances");
    }
    if (benchmark == "protein") {
        return load_two_hop_edge_join(
            benchmark, dataset_path, "edges", "protein1_id", "protein2_id",
            "protein_id", "Proteins counted by two-hop interaction paths");
    }
    if (benchmark == "slashdot") {
        return load_two_hop_edge_join(
            benchmark, dataset_path, "edges", "src", "dst", "user_id",
            "Slashdot users counted by directed two-hop friendship paths");
    }
    if (benchmark == "twitter") {
        return load_two_hop_edge_join(
            benchmark, dataset_path, "edges", "src_id", "dst_id", "user_id",
            "Twitter users counted by directed two-hop follow paths");
    }
    if (benchmark == "words_nips") {
        return load_bipartite_self_join(
            benchmark, dataset_path, "edges", "doc_id", "word_id",
            "document_id",
            "NIPS document pairs counted by common words");
    }
    if (benchmark == "roadNet") {
        return load_two_hop_edge_join(
            benchmark, dataset_path, "edges", "src_id", "dst_id", "junction_id",
            "roadNet junctions counted by directed two-hop road paths");
    }
    throw std::invalid_argument("Unsupported real-world benchmark: " + benchmark);
}

static inline void attach_degree_weighted_payloads(Dataset& out)
{
    // Fixed-point encoding of 1/sqrt(raw S-side degree).
    // Degree construction is host-side dataset preparation and therefore remains outside every baseline's timed GPU mapping/join/aggregation region.
    constexpr std::int32_t WEIGHT_SCALE = 2048;
    constexpr std::int64_t AGGREGATE_SCALE = static_cast<std::int64_t>(WEIGHT_SCALE) * WEIGHT_SCALE;
    constexpr std::size_t DEGREE_RESERVE_CAP = 1ull << 23;

    std::unordered_map<int, std::uint64_t> degree;
    degree.reserve(std::min(out.s_yz.size(), DEGREE_RESERVE_CAP));
    for (const auto& pair : out.s_yz) {
        ++degree[pair.first];
    }

    // Reuse the degree map as the encoded-weight lookup to avoid retaining a second large hash table for graph datasets such as Twitter.
    for (auto& entry : degree) {
        const double encoded = static_cast<double>(WEIGHT_SCALE) / std::sqrt(static_cast<double>(entry.second));
        entry.second = static_cast<std::uint64_t>(
            std::max<std::int32_t>(
                1, static_cast<std::int32_t>(std::llround(encoded))));
    }

    out.r_value.resize(out.r_xy.size());
    for (std::size_t i = 0; i < out.r_xy.size(); ++i) {
        const auto found = degree.find(out.r_xy[i].second);
        // An R-only y never participates in the join.
        // Keeping its payload at zero avoids fabricating a degree while preserving the raw input row.
        out.r_value[i] = found == degree.end()
            ? 0
            : static_cast<std::int32_t>(found->second);
    }

    out.s_value.resize(out.s_yz.size());
    for (std::size_t i = 0; i < out.s_yz.size(); ++i) {
        out.s_value[i] = static_cast<std::int32_t>(degree.at(out.s_yz[i].first));
    }

    out.aggregate_value_scale = AGGREGATE_SCALE;
    // Filter diagonal groups only when x and z are from the same logical domain.
    // HetRec groups users by bookmark IDs, so numeric ID equality there is not a semantic self-pair.
    out.exclude_equal_pairs = out.left_attribute == out.right_attribute;
    out.description += " with inverse-S-degree fixed-point Resource-Allocation SUM";
}

static constexpr const char* RESOURCE_ALLOCATION_SUFFIX = "_resource_allocation_sum";

static inline std::string resource_allocation_base(const std::string& benchmark)
{
    static const char* const BASES[] = {
        "amazon_edges", "dblp", "enron", "hetrec_user_bookmark", "imdb",
        "jokes", "movielens2", "protein", "roadNet", "slashdot", "twitter",
        "words_nips",
    };
    for (const char* base : BASES) {
        if (benchmark == std::string(base) + RESOURCE_ALLOCATION_SUFFIX) {
            return base;
        }
    }
    return "";
}

static inline Dataset load_degree_weighted_real_world(const std::string& benchmark, const std::string& dataset_path)
{
    const std::string base = resource_allocation_base(benchmark);
    if (base.empty()) {
        throw std::invalid_argument("Unsupported degree-weighted benchmark: " + benchmark);
    }

    Dataset out = (base == "movielens2" || base == "jokes")
        ? load_membership_self_join(base, dataset_path)
        : load_real_world(base, dataset_path);
    out.benchmark = benchmark;
    attach_degree_weighted_payloads(out);
    return out;
}

static inline bool date_less(const char* lhs_begin, const char* lhs_end, const char* rhs_begin, const char* rhs_end)
{
    const std::size_t lhs_size = static_cast<std::size_t>(lhs_end - lhs_begin);
    const std::size_t rhs_size = static_cast<std::size_t>(rhs_end - rhs_begin);
    const std::size_t common = std::min(lhs_size, rhs_size);
    const int cmp = std::char_traits<char>::compare(lhs_begin, rhs_begin, common);
    return cmp < 0 || (cmp == 0 && lhs_size < rhs_size);
}

using TPCHFieldBounds = std::pair<const char*, const char*>;

static inline bool date_in_half_open_range(const TPCHFieldBounds& field, const char* begin_date, const char* end_date)
{
    constexpr std::size_t DATE_LENGTH = 10;
    return !date_less(
               field.first, field.second,
               begin_date, begin_date + DATE_LENGTH) &&
           date_less(
               field.first, field.second,
               end_date, end_date + DATE_LENGTH);
}

static inline std::int32_t discounted_revenue_cents(
    const std::array<TPCHFieldBounds, 16>& fields,
    const std::string& path,
    std::size_t row)
{
    const std::int64_t extended_price_cents = bench::data::parse_tpch_fixed_2_field(
        fields[5].first, fields[5].second,
        "L_EXTENDEDPRICE", path, row);
    const std::int64_t discount_hundredths = bench::data::parse_tpch_fixed_2_field(
        fields[6].first, fields[6].second,
        "L_DISCOUNT", path, row);
    const std::int64_t numerator = extended_price_cents * (100 - discount_hundredths);
    const std::int64_t rounded = numerator >= 0
        ? (numerator + 50) / 100 : (numerator - 50) / 100;
    if (rounded < std::numeric_limits<std::int32_t>::min() || rounded > std::numeric_limits<std::int32_t>::max()) {
        throw std::runtime_error("Discounted revenue exceeds int32 at " + path + " row " + std::to_string(row));
    }
    return static_cast<std::int32_t>(rounded);
}

static inline Dataset load_tpch_q7_supplier_nation_year_revenue_sum(const std::string& dataset_path)
{
    Dataset out;
    out.benchmark = "tpch_q7_supplier_nation_year_revenue_sum";
    out.description = "TPC-H Q7-derived supplier-nation/year SUM(discounted revenue)";
    out.left_attribute = "S_NATIONKEY";
    out.right_attribute = "L_SHIPYEAR";
    out.aggregate_value_scale = 100;
    out.r_join_key_unique = true;
    bench::data::load_tpch_i32_pair_columns(dataset_path, "supplier", "S_NATIONKEY", "S_SUPPKEY", out.r_xy);
    out.r_value.assign(out.r_xy.size(), 1);

    const std::string path = bench::data::join_path(dataset_path, "lineitem.tbl");
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open delimited table: " + path);
    bench::data::reserve_pair_capacity_from_file(path, out.s_yz, 192);
    out.s_value.reserve(out.s_yz.capacity());
    std::string line;
    std::size_t row = 0;
    while (std::getline(input, line)) {
        ++row;
        if (line.empty()) continue;
        const auto fields = bench::data::split_tpch_fields<16>(line, path, row, "LINEITEM");
        const int year = bench::data::parse_year_field(fields[10].first, fields[10].second, "L_SHIPDATE", path, row);
        if (year != 1995 && year != 1996) continue;
        const int supplier_key = bench::data::parse_i32_field(
            fields[2].first, fields[2].second,
            "L_SUPPKEY", path, row);
        out.s_yz.emplace_back(supplier_key, year);
        out.s_value.push_back(discounted_revenue_cents(fields, path, row));
    }
    out.hgb_groups_upper_bound_hint = out.s_yz.size();
    return out;
}

static inline Dataset load_tpch_q7_q8_customer_supplier_revenue_sum(const std::string& dataset_path)
{
    Dataset out;
    out.benchmark = "tpch_q7_q8_customer_supplier_revenue_sum";
    out.description = "TPC-H Q7/Q8-derived customer/supplier SUM(discounted revenue)";
    out.left_attribute = "O_CUSTKEY";
    out.right_attribute = "L_SUPPKEY";
    out.aggregate_value_scale = 100;
    out.r_join_key_unique = true;
    bench::data::load_tpch_i32_pair_columns(dataset_path, "orders", "O_CUSTKEY", "O_ORDERKEY", out.r_xy);
    out.r_value.assign(out.r_xy.size(), 1);

    const std::string path = bench::data::join_path(dataset_path, "lineitem.tbl");
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open delimited table: " + path);
    bench::data::reserve_pair_capacity_from_file(path, out.s_yz, 192);
    out.s_value.reserve(out.s_yz.capacity());
    std::string line;
    std::size_t row = 0;
    while (std::getline(input, line)) {
        ++row;
        if (line.empty()) continue;
        const auto fields = bench::data::split_tpch_fields<16>(line, path, row, "LINEITEM");
        const int order_key = bench::data::parse_i32_field(fields[0].first, fields[0].second, "L_ORDERKEY", path, row);
        const int supplier_key = bench::data::parse_i32_field(
            fields[2].first, fields[2].second,
            "L_SUPPKEY", path, row);
        out.s_yz.emplace_back(order_key, supplier_key);
        out.s_value.push_back(discounted_revenue_cents(fields, path, row));
    }
    out.hgb_groups_upper_bound_hint = out.s_yz.size();
    return out;
}

static inline Dataset load_tpch_q3_q18_segment_year_order_value_sum(const std::string& dataset_path)
{
    Dataset out;
    out.benchmark = "tpch_q3_q18_segment_year_order_value_sum";
    out.description = "TPC-H Q3/Q18-derived market-segment/year SUM(order total price)";
    out.left_attribute = "C_MKTSEGMENT";
    out.right_attribute = "O_ORDERYEAR";
    out.aggregate_value_scale = 100;
    out.r_join_key_unique = true;

    std::unordered_map<std::string, int> segment_ids;
    bench::data::load_tpch_category_i32_pair_columns(
        dataset_path, "customer", "C_MKTSEGMENT", "C_CUSTKEY",
        out.r_xy, segment_ids);
    out.r_value.assign(out.r_xy.size(), 1);

    const std::string path = bench::data::join_path(dataset_path, "orders.tbl");
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open delimited table: " + path);
    bench::data::reserve_pair_capacity_from_file(path, out.s_yz, 128);
    out.s_value.reserve(out.s_yz.capacity());
    std::string line;
    std::size_t row = 0;
    while (std::getline(input, line)) {
        ++row;
        if (line.empty()) continue;
        const auto fields = bench::data::split_tpch_fields<9>(line, path, row, "ORDERS");
        const int customer_key = bench::data::parse_i32_field(
            fields[1].first, fields[1].second,
            "O_CUSTKEY", path, row);
        const int order_year = bench::data::parse_year_field(
            fields[4].first, fields[4].second,
            "O_ORDERDATE", path, row);
        const std::int32_t total_price = bench::data::parse_tpch_fixed_2_field(
            fields[3].first, fields[3].second,
            "O_TOTALPRICE", path, row);
        out.s_yz.emplace_back(customer_key, order_year);
        out.s_value.push_back(total_price);
    }
    out.hgb_groups_upper_bound_hint = out.s_yz.size();
    return out;
}

static inline Dataset load_tpch_q14_promo_revenue_sum(const std::string& dataset_path)
{
    Dataset out;
    out.benchmark = "tpch_q14_promo_revenue_sum";
    out.description = "TPC-H Q14-derived promo-flag SUM(discounted revenue)";
    out.left_attribute = "P_PROMO_FLAG";
    out.right_attribute = "CONSTANT";
    out.aggregate_value_scale = 100;
    out.r_join_key_unique = true;
    out.hgb_groups_upper_bound_hint = 2;

    const std::string part_path = bench::data::join_path(dataset_path, "part.tbl");
    std::ifstream part(part_path);
    if (!part) throw std::runtime_error("Cannot open delimited table: " + part_path);
    bench::data::reserve_pair_capacity_from_file(part_path, out.r_xy, 160);
    std::string line;
    std::size_t row = 0;
    while (std::getline(part, line)) {
        ++row;
        if (line.empty()) continue;
        const auto fields = bench::data::split_tpch_fields<9>(line, part_path, row, "PART");
        const int part_key = bench::data::parse_i32_field(
            fields[0].first, fields[0].second,
            "P_PARTKEY", part_path, row);
        const bool promo = fields[4].second - fields[4].first >= 5 &&
            std::char_traits<char>::compare(fields[4].first, "PROMO", 5) == 0;
        out.r_xy.emplace_back(promo ? 1 : 0, part_key);
    }
    out.r_value.assign(out.r_xy.size(), 1);

    const std::string lineitem_path = bench::data::join_path(dataset_path, "lineitem.tbl");
    std::ifstream lineitem(lineitem_path);
    if (!lineitem) {
        throw std::runtime_error("Cannot open delimited table: " + lineitem_path);
    }
    bench::data::reserve_pair_capacity_from_file(lineitem_path, out.s_yz, 192);
    out.s_value.reserve(out.s_yz.capacity());
    row = 0;
    while (std::getline(lineitem, line)) {
        ++row;
        if (line.empty()) continue;
        const auto fields = bench::data::split_tpch_fields<16>(line, lineitem_path, row, "LINEITEM");
        if (!date_in_half_open_range(fields[10], "1995-09-01", "1995-10-01")) {
            continue;
        }
        const int part_key = bench::data::parse_i32_field(
            fields[1].first, fields[1].second,
            "L_PARTKEY", lineitem_path, row);
        out.s_yz.emplace_back(part_key, 0);
        out.s_value.push_back(discounted_revenue_cents(fields, lineitem_path, row));
    }
    return out;
}

static inline Dataset load_tpch_q9_supplier_year_supplycost_sum(const std::string& dataset_path)
{
    Dataset out;
    out.benchmark = "tpch_q9_supplier_year_supplycost_sum";
    out.description = "TPC-H Q9-derived supplier/year SUM(supply cost * quantity)";
    out.left_attribute = "PS_SUPPKEY";
    out.right_attribute = "L_SHIPYEAR";
    out.aggregate_value_scale = 10000;
    out.r_join_key_unique = true;

    const std::string partsupp_path = bench::data::join_path(dataset_path, "partsupp.tbl");
    std::ifstream partsupp(partsupp_path);
    if (!partsupp) {
        throw std::runtime_error("Cannot open delimited table: " + partsupp_path);
    }
    bench::data::reserve_pair_capacity_from_file(partsupp_path, out.r_xy, 128);
    out.r_value.reserve(out.r_xy.capacity());
    std::unordered_map<std::uint64_t, int> pair_ids;
    pair_ids.max_load_factor(0.8f);
    pair_ids.reserve(out.r_xy.capacity());
    std::string line;
    std::size_t row = 0;
    while (std::getline(partsupp, line)) {
        ++row;
        if (line.empty()) continue;
        const auto fields = bench::data::split_tpch_fields<5>(line, partsupp_path, row, "PARTSUPP");
        const int part_key = bench::data::parse_i32_field(
            fields[0].first, fields[0].second,
            "PS_PARTKEY", partsupp_path, row);
        const int supplier_key = bench::data::parse_i32_field(
            fields[1].first, fields[1].second,
            "PS_SUPPKEY", partsupp_path, row);
        if (pair_ids.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("PARTSUPP composite-key domain exceeds int32");
        }
        const int pair_id = static_cast<int>(pair_ids.size());
        const auto inserted = pair_ids.emplace(bench::data::pack_tpch_i32_pair(part_key, supplier_key), pair_id);
        if (!inserted.second) {
            throw std::runtime_error(
                "Duplicate PARTSUPP primary key at " + partsupp_path +
                " row " + std::to_string(row));
        }
        const std::int32_t supply_cost = bench::data::parse_tpch_fixed_2_field(
            fields[3].first, fields[3].second,
            "PS_SUPPLYCOST", partsupp_path, row);
        out.r_xy.emplace_back(supplier_key, pair_id);
        out.r_value.push_back(supply_cost);
    }

    const std::string lineitem_path = bench::data::join_path(dataset_path, "lineitem.tbl");
    std::ifstream lineitem(lineitem_path);
    if (!lineitem) {
        throw std::runtime_error("Cannot open delimited table: " + lineitem_path);
    }
    bench::data::reserve_pair_capacity_from_file(lineitem_path, out.s_yz, 192);
    out.s_value.reserve(out.s_yz.capacity());
    row = 0;
    while (std::getline(lineitem, line)) {
        ++row;
        if (line.empty()) continue;
        const auto fields = bench::data::split_tpch_fields<16>(line, lineitem_path, row, "LINEITEM");
        const int part_key = bench::data::parse_i32_field(
            fields[1].first, fields[1].second,
            "L_PARTKEY", lineitem_path, row);
        const int supplier_key = bench::data::parse_i32_field(
            fields[2].first, fields[2].second,
            "L_SUPPKEY", lineitem_path, row);
        const auto found = pair_ids.find(bench::data::pack_tpch_i32_pair(part_key, supplier_key));
        if (found == pair_ids.end()) {
            throw std::runtime_error(
                "LINEITEM references missing PARTSUPP key at " +
                lineitem_path + " row " + std::to_string(row));
        }
        const int z = bench::data::parse_year_field(
            fields[10].first, fields[10].second,
            "L_SHIPDATE", lineitem_path, row);
        const std::int32_t quantity = bench::data::parse_tpch_fixed_2_field(
            fields[4].first, fields[4].second,
            "L_QUANTITY", lineitem_path, row);
        out.s_yz.emplace_back(found->second, z);
        out.s_value.push_back(quantity);
    }
    out.hgb_groups_upper_bound_hint = out.s_yz.size();
    return out;
}

static inline Dataset load(const std::string& benchmark, const std::string& dataset_path)
{
    Dataset out;
    if (!resource_allocation_base(benchmark).empty()) {
        out = load_degree_weighted_real_world(benchmark, dataset_path);
    } else if (benchmark == "tpch_q7_supplier_nation_year_revenue_sum") {
        out = load_tpch_q7_supplier_nation_year_revenue_sum(dataset_path);
    } else if (benchmark == "tpch_q7_q8_customer_supplier_revenue_sum") {
        out = load_tpch_q7_q8_customer_supplier_revenue_sum(dataset_path);
    } else if (benchmark == "tpch_q3_q18_segment_year_order_value_sum") {
        out = load_tpch_q3_q18_segment_year_order_value_sum(dataset_path);
    } else if (benchmark == "tpch_q14_promo_revenue_sum") {
        out = load_tpch_q14_promo_revenue_sum(dataset_path);
    } else if (benchmark == "tpch_q9_supplier_year_supplycost_sum") {
        out = load_tpch_q9_supplier_year_supplycost_sum(dataset_path);
    } else {
        throw std::invalid_argument("Unknown other-operator benchmark: " + benchmark);
    }
    if (out.r_value.size() != out.r_xy.size() || out.s_value.size() != out.s_yz.size()) {
        throw std::runtime_error("Value payload columns are not aligned for benchmark " + benchmark);
    }
    out.max_abs_r_value = max_abs_payload(out.r_value);
    out.max_abs_s_value = max_abs_payload(out.s_value);
    out.sum_product_strictly_positive =
        std::all_of(
            out.r_value.begin(), out.r_value.end(),
            [](std::int32_t value) { return value > 0; }) &&
        std::all_of(
            out.s_value.begin(), out.s_value.end(),
            [](std::int32_t value) { return value > 0; });
    set_hgb_pair_domain_upper_bound(out);
    return out;
}

}  // namespace bench::data::join_aggregate
