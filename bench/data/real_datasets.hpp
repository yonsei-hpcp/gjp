#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <nlohmann/json.hpp>

namespace bench::data {

struct MMapRegion {
    void*  addr  = nullptr;
    size_t bytes = 0;
    int    fd    = -1;

    MMapRegion() = default;
    MMapRegion(const MMapRegion&) = delete;
    MMapRegion& operator=(const MMapRegion&) = delete;

    MMapRegion(MMapRegion&& o) noexcept {
        addr = o.addr; bytes = o.bytes; fd = o.fd;
        o.addr = nullptr; o.bytes = 0; o.fd = -1;
    }
    MMapRegion& operator=(MMapRegion&& o) noexcept {
        if (this != &o) {
            close();
            addr = o.addr; bytes = o.bytes; fd = o.fd;
            o.addr = nullptr; o.bytes = 0; o.fd = -1;
        }
        return *this;
    }

    void open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open failed: " + path);

        struct stat st;
        if (fstat(fd, &st) != 0) {
            ::close(fd);
            fd = -1;
            throw std::runtime_error("fstat failed: " + path);
        }

        bytes = static_cast<size_t>(st.st_size);
        addr = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) {
            ::close(fd);
            fd = -1;
            addr = nullptr;
            bytes = 0;
            throw std::runtime_error("mmap failed: " + path);
        }
    }

    void close() {
        if (addr && bytes) {
            munmap(addr, bytes);
        }
        if (fd >= 0) {
            ::close(fd);
        }
        addr = nullptr;
        bytes = 0;
        fd = -1;
    }

    ~MMapRegion() { close(); }
};

template <typename T>
struct MMapColumn {
    const T* data = nullptr;
    size_t   size = 0;      // number of elements
    MMapRegion region;

    MMapColumn() = default;
    MMapColumn(const MMapColumn&) = delete;
    MMapColumn& operator=(const MMapColumn&) = delete;
    MMapColumn(MMapColumn&&) noexcept = default;
    MMapColumn& operator=(MMapColumn&&) noexcept = default;

    void open(const std::string& path) {
        region.open(path);
        if (region.bytes % sizeof(T) != 0) {
            throw std::runtime_error("Bad element size: " + path);
        }
        data = reinterpret_cast<const T*>(region.addr);
        size = region.bytes / sizeof(T);
    }
};

struct Table {
    int num_rows = 0;
    nlohmann::json schema;
    std::string dir;

    explicit Table(std::string table_dir) : dir(std::move(table_dir)) {
        std::ifstream jf(dir + "/schema.json");
        if (!jf) throw std::runtime_error("Cannot open schema.json in " + dir);
        jf >> schema;
        num_rows = schema.at("num_rows").get<int>();
    }

    MMapColumn<int32_t> load_i32_mmap(const std::string& col) const {
        const auto& c = schema.at("columns").at(col);
        std::string f = c.at("files").at("data").get<std::string>();
        MMapColumn<int32_t> m;
        m.open(dir + "/" + f);
        return m;
    }
};


inline std::string join_path(const std::string& dir, const std::string& file) {
    if (dir.empty()) return file;
    if (dir.back() == '/') return dir + file;
    return dir + "/" + file;
}

inline int parse_i32_field(
    const char* begin, const char* end,
    const std::string& field_name,
    const std::string& path,
    size_t row
) {
    if (begin == end) {
        throw std::runtime_error("Empty integer field " + field_name + " at " + path + " row " + std::to_string(row));
    }

    errno = 0;
    char* parse_end = nullptr;
    long value = std::strtol(begin, &parse_end, 10);
    if (parse_end != end || errno == ERANGE ||
        value < std::numeric_limits<int>::min() ||
        value > std::numeric_limits<int>::max()) {
        throw std::runtime_error("Invalid int32 field " + field_name + " at " + path + " row " + std::to_string(row));
    }
    return static_cast<int>(value);
}

inline int parse_tpch_fixed_2_field(
    const char* begin, const char* end,
    const std::string& field_name,
    const std::string& path,
    size_t row
) {
    if (begin == end) {
        throw std::runtime_error("Empty decimal field " + field_name + " at " + path + " row " + std::to_string(row));
    }

    bool negative = false;
    if (*begin == '-' || *begin == '+') {
        negative = *begin == '-';
        ++begin;
    }

    std::int64_t whole = 0;
    int fraction = 0;
    int fraction_digits = 0;
    bool saw_digit = false;
    bool after_decimal = false;
    for (const char* p = begin; p != end; ++p) {
        if (*p == '.' && !after_decimal) {
            after_decimal = true;
            continue;
        }
        if (*p < '0' || *p > '9') {
            throw std::runtime_error(
                "Invalid decimal field " + field_name + " at " + path +
                " row " + std::to_string(row));
        }

        saw_digit = true;
        if (!after_decimal) {
            const int digit = *p - '0';
            if (whole > (std::numeric_limits<std::int64_t>::max() - digit) / 10) {
                throw std::runtime_error(
                    "Decimal field exceeds int64 in " + field_name + " at " +
                    path + " row " + std::to_string(row));
            }
            whole = whole * 10 + digit;
        } else if (fraction_digits < 2) {
            fraction = fraction * 10 + (*p - '0');
            ++fraction_digits;
        } else if (*p != '0') {
            throw std::runtime_error(
                "More than two nonzero decimal places in " + field_name +
                " at " + path + " row " + std::to_string(row));
        }
    }

    if (!saw_digit) {
        throw std::runtime_error("Invalid decimal field " + field_name + " at " + path + " row " + std::to_string(row));
    }
    while (fraction_digits < 2) {
        fraction *= 10;
        ++fraction_digits;
    }
    if (whole > (std::numeric_limits<std::int64_t>::max() - fraction) / 100) {
        throw std::runtime_error(
            "Fixed-point value exceeds int64 in " + field_name + " at " +
            path + " row " + std::to_string(row));
    }

    std::int64_t scaled = whole * 100 + fraction;
    if (negative) scaled = -scaled;
    if (scaled < std::numeric_limits<int>::min() || scaled > std::numeric_limits<int>::max()) {
        throw std::runtime_error(
            "Fixed-point value exceeds int32 in " + field_name + " at " +
            path + " row " + std::to_string(row));
    }
    return static_cast<int>(scaled);
}

inline int parse_year_field(
    const char* begin, const char* end,
    const std::string& field_name,
    const std::string& path,
    size_t row
) {
    if (end - begin < 4) {
        throw std::runtime_error("Invalid date field " + field_name + " at " + path + " row " + std::to_string(row));
    }

    int year = 0;
    for (int i = 0; i < 4; ++i) {
        if (begin[i] < '0' || begin[i] > '9') {
            throw std::runtime_error(
                "Invalid date field " + field_name + " at " + path +
                " row " + std::to_string(row));
        }
        year = year * 10 + (begin[i] - '0');
    }
    return year;
}

inline int parse_category_field(
    const char* begin, const char* end,
    const std::string& field_name,
    const std::string& path,
    size_t row,
    std::unordered_map<std::string, int>& category_ids
) {
    if (begin == end) {
        throw std::runtime_error("Empty category field " + field_name + " at " + path + " row " + std::to_string(row));
    }

    std::string key(begin, static_cast<size_t>(end - begin));
    auto it = category_ids.find(key);
    if (it != category_ids.end()) return it->second;

    int next_id = static_cast<int>(category_ids.size());
    category_ids.emplace(std::move(key), next_id);
    return next_id;
}

inline void reserve_pair_capacity_from_file(
    const std::string& path,
    std::vector<std::pair<int, int>>& out,
    size_t avg_row_bytes
) {
    struct stat st;
    if (::stat(path.c_str(), &st) == 0 && st.st_size > 0 && avg_row_bytes > 0) {
        size_t estimated_rows = static_cast<size_t>(st.st_size) / avg_row_bytes + 1;
        if (estimated_rows > out.capacity()) {
            out.reserve(estimated_rows);
        }
    }
}

template <typename FirstParser, typename SecondParser>
inline void load_delimited_pair_columns_custom(
    const std::string& path,
    int first_col_idx, int second_col_idx,
    const std::string& first_col_name, const std::string& second_col_name,
    std::vector<std::pair<int, int>>& out,
    FirstParser parse_first, SecondParser parse_second,
    char delimiter = '|',
    size_t avg_row_bytes = 128
) {
    if (first_col_idx < 0 || second_col_idx < 0) {
        throw std::runtime_error("Column index must be non-negative for " + path);
    }

    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open delimited table: " + path);
    }

    out.clear();
    reserve_pair_capacity_from_file(path, out, avg_row_bytes);

    const int max_col_idx = std::max(first_col_idx, second_col_idx);
    std::string line;
    size_t row = 0;
    while (std::getline(input, line)) {
        ++row;
        if (line.empty()) continue;

        const char* base = line.c_str();
        const char* field_begin = base;
        bool has_first = false;
        bool has_second = false;
        int first_value = 0;
        int second_value = 0;
        int col_idx = 0;

        for (size_t i = 0; i <= line.size(); ++i) {
            if (i != line.size() && base[i] != delimiter) continue;

            const char* field_end = base + i;
            if (col_idx == first_col_idx) {
                first_value = parse_first(field_begin, field_end, first_col_name, path, row);
                has_first = true;
            }
            if (col_idx == second_col_idx) {
                second_value = parse_second(field_begin, field_end, second_col_name, path, row);
                has_second = true;
            }

            if (col_idx >= max_col_idx && has_first && has_second) break;
            ++col_idx;
            field_begin = base + i + 1;
        }

        if (!has_first || !has_second) {
            throw std::runtime_error("Missing requested column in " + path + " row " + std::to_string(row));
        }
        out.emplace_back(first_value, second_value);
    }
}

inline void load_delimited_i32_pair_columns(
    const std::string& path,
    int first_col_idx, int second_col_idx,
    const std::string& first_col_name, const std::string& second_col_name,
    std::vector<std::pair<int, int>>& out,
    char delimiter = '|',
    size_t avg_row_bytes = 128
) {
    load_delimited_pair_columns_custom(
        path,
        first_col_idx, second_col_idx,
        first_col_name, second_col_name,
        out,
        parse_i32_field, parse_i32_field,
        delimiter,
        avg_row_bytes);
}

template <std::size_t FieldCount>
inline std::array<std::pair<const char*, const char*>, FieldCount>
split_tpch_fields(const std::string& line, const std::string& path, size_t row, const char* table_name) {
    std::array<std::pair<const char*, const char*>, FieldCount> fields{};
    const char* base = line.c_str();
    const char* begin = base;
    std::size_t column = 0;
    for (size_t i = 0; i <= line.size() && column < FieldCount; ++i) {
        if (i != line.size() && base[i] != '|') continue;
        fields[column++] = std::make_pair(begin, base + i);
        begin = base + i + 1;
    }
    if (column < FieldCount) {
        throw std::runtime_error(
            std::string("Missing ") + table_name + " column in " + path +
            " row " + std::to_string(row));
    }
    return fields;
}

inline int tpch_column_index(const std::string& table_name, const std::string& column_name) {
    if (table_name == "orders") {
        static const char* columns[] = {
            "O_ORDERKEY", "O_CUSTKEY", "O_ORDERSTATUS", "O_TOTALPRICE",
            "O_ORDERDATE", "O_ORDERPRIORITY", "O_CLERK", "O_SHIPPRIORITY",
            "O_COMMENT"
        };
        for (int i = 0; i < static_cast<int>(sizeof(columns) / sizeof(columns[0])); ++i) {
            if (column_name == columns[i]) return i;
        }
    } else if (table_name == "lineitem") {
        static const char* columns[] = {
            "L_ORDERKEY", "L_PARTKEY", "L_SUPPKEY", "L_LINENUMBER",
            "L_QUANTITY", "L_EXTENDEDPRICE", "L_DISCOUNT", "L_TAX",
            "L_RETURNFLAG", "L_LINESTATUS", "L_SHIPDATE", "L_COMMITDATE",
            "L_RECEIPTDATE", "L_SHIPINSTRUCT", "L_SHIPMODE", "L_COMMENT"
        };
        for (int i = 0; i < static_cast<int>(sizeof(columns) / sizeof(columns[0])); ++i) {
            if (column_name == columns[i]) return i;
        }
    } else if (table_name == "part") {
        static const char* columns[] = {
            "P_PARTKEY", "P_NAME", "P_MFGR", "P_BRAND", "P_TYPE",
            "P_SIZE", "P_CONTAINER", "P_RETAILPRICE", "P_COMMENT"
        };
        for (int i = 0; i < static_cast<int>(sizeof(columns) / sizeof(columns[0])); ++i) {
            if (column_name == columns[i]) return i;
        }
    } else if (table_name == "supplier") {
        static const char* columns[] = {
            "S_SUPPKEY", "S_NAME", "S_ADDRESS", "S_NATIONKEY",
            "S_PHONE", "S_ACCTBAL", "S_COMMENT"
        };
        for (int i = 0; i < static_cast<int>(sizeof(columns) / sizeof(columns[0])); ++i) {
            if (column_name == columns[i]) return i;
        }
    } else if (table_name == "customer") {
        static const char* columns[] = {
            "C_CUSTKEY", "C_NAME", "C_ADDRESS", "C_NATIONKEY",
            "C_PHONE", "C_ACCTBAL", "C_MKTSEGMENT", "C_COMMENT"
        };
        for (int i = 0; i < static_cast<int>(sizeof(columns) / sizeof(columns[0])); ++i) {
            if (column_name == columns[i]) return i;
        }
    } else if (table_name == "partsupp") {
        static const char* columns[] = {
            "PS_PARTKEY", "PS_SUPPKEY", "PS_AVAILQTY", "PS_SUPPLYCOST",
            "PS_COMMENT"
        };
        for (int i = 0; i < static_cast<int>(sizeof(columns) / sizeof(columns[0])); ++i) {
            if (column_name == columns[i]) return i;
        }
    } else if (table_name == "nation") {
        static const char* columns[] = {
            "N_NATIONKEY", "N_NAME", "N_REGIONKEY", "N_COMMENT"
        };
        for (int i = 0; i < static_cast<int>(sizeof(columns) / sizeof(columns[0])); ++i) {
            if (column_name == columns[i]) return i;
        }
    }

    throw std::runtime_error("Unsupported TPC-H column " + table_name + "." + column_name);
}

inline std::string tpch_table_path(const std::string& dataset_path, const std::string& table_name) {
    const std::string standard_path = join_path(dataset_path, table_name + ".tbl");
    if (table_name == "orders" && ::access(standard_path.c_str(), R_OK) != 0) {
        const std::string singular_path = join_path(dataset_path, "order.tbl");
        if (::access(singular_path.c_str(), R_OK) == 0) return singular_path;
    }
    return standard_path;
}

inline void load_tpch_i32_pair_columns(
    const std::string& dataset_path,
    const std::string& table_name,
    const std::string& first_col_name, const std::string& second_col_name,
    std::vector<std::pair<int, int>>& out
) {
    const std::string table_path = tpch_table_path(dataset_path, table_name);
    const int first_col_idx = tpch_column_index(table_name, first_col_name);
    const int second_col_idx = tpch_column_index(table_name, second_col_name);

    load_delimited_i32_pair_columns(
        table_path,
        first_col_idx, second_col_idx,
        table_name + "." + first_col_name, table_name + "." + second_col_name,
        out);
}

inline void load_tpch_year_i32_pair_columns(
    const std::string& dataset_path,
    const std::string& table_name,
    const std::string& year_col_name, const std::string& second_col_name,
    std::vector<std::pair<int, int>>& out
) {
    const std::string table_path = tpch_table_path(dataset_path, table_name);
    const int year_col_idx = tpch_column_index(table_name, year_col_name);
    const int second_col_idx = tpch_column_index(table_name, second_col_name);

    load_delimited_pair_columns_custom(
        table_path,
        year_col_idx, second_col_idx,
        table_name + "." + year_col_name, table_name + "." + second_col_name,
        out,
        parse_year_field, parse_i32_field);
}

inline void load_tpch_fixed2_i32_pair_columns(
    const std::string& dataset_path,
    const std::string& table_name,
    const std::string& fixed2_col_name, const std::string& second_col_name,
    std::vector<std::pair<int, int>>& out
) {
    const std::string table_path = tpch_table_path(dataset_path, table_name);
    const int fixed2_col_idx = tpch_column_index(table_name, fixed2_col_name);
    const int second_col_idx = tpch_column_index(table_name, second_col_name);

    load_delimited_pair_columns_custom(
        table_path,
        fixed2_col_idx, second_col_idx,
        table_name + "." + fixed2_col_name, table_name + "." + second_col_name,
        out,
        parse_tpch_fixed_2_field, parse_i32_field);
}

inline void load_tpch_category_i32_pair_columns(
    const std::string& dataset_path,
    const std::string& table_name,
    const std::string& category_col_name, const std::string& second_col_name,
    std::vector<std::pair<int, int>>& out,
    std::unordered_map<std::string, int>& category_ids
) {
    const std::string table_path = tpch_table_path(dataset_path, table_name);
    const int category_col_idx = tpch_column_index(table_name, category_col_name);
    const int second_col_idx = tpch_column_index(table_name, second_col_name);

    auto parse_category = [&category_ids](
        const char* begin, const char* end,
        const std::string& field_name,
        const std::string& path,
        size_t row) {
        return parse_category_field(begin, end, field_name, path, row, category_ids);
    };

    load_delimited_pair_columns_custom(
        table_path,
        category_col_idx, second_col_idx,
        table_name + "." + category_col_name, table_name + "." + second_col_name,
        out,
        parse_category, parse_i32_field);
}

inline std::uint64_t pack_tpch_i32_pair(int first, int second) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(first)) << 32) | static_cast<std::uint32_t>(second);
}

inline void load_tpch_partsupp_supplycost_composite_key_columns(
    const std::string& dataset_path,
    std::unordered_map<std::uint64_t, int>& pair_ids,
    std::vector<std::pair<int, int>>& out
) {
    const std::string table_path = tpch_table_path(dataset_path, "partsupp");
    const int part_col_idx = tpch_column_index("partsupp", "PS_PARTKEY");
    const int supplier_col_idx = tpch_column_index("partsupp", "PS_SUPPKEY");
    const int supplycost_col_idx = tpch_column_index("partsupp", "PS_SUPPLYCOST");
    const int max_col_idx = std::max(part_col_idx, std::max(supplier_col_idx, supplycost_col_idx));

    std::ifstream input(table_path);
    if (!input) {
        throw std::runtime_error("Cannot open delimited table: " + table_path);
    }

    out.clear();
    reserve_pair_capacity_from_file(table_path, out, 160);
    pair_ids.clear();
    pair_ids.max_load_factor(0.8f);
    pair_ids.reserve(out.capacity());

    std::string line;
    size_t row = 0;
    while (std::getline(input, line)) {
        ++row;
        if (line.empty()) continue;

        const char* base = line.c_str();
        const char* field_begin = base;
        bool has_part = false;
        bool has_supplier = false;
        bool has_supplycost = false;
        int part_key = 0;
        int supplier_key = 0;
        int supply_cost = 0;
        int col_idx = 0;

        for (size_t i = 0; i <= line.size(); ++i) {
            if (i != line.size() && base[i] != '|') continue;

            const char* field_end = base + i;
            if (col_idx == part_col_idx) {
                part_key = parse_i32_field(field_begin, field_end, "partsupp.PS_PARTKEY", table_path, row);
                has_part = true;
            }
            if (col_idx == supplier_col_idx) {
                supplier_key = parse_i32_field(field_begin, field_end, "partsupp.PS_SUPPKEY", table_path, row);
                has_supplier = true;
            }
            if (col_idx == supplycost_col_idx) {
                supply_cost = parse_tpch_fixed_2_field(
                    field_begin, field_end,
                    "partsupp.PS_SUPPLYCOST", table_path, row);
                has_supplycost = true;
            }

            if (col_idx >= max_col_idx && has_part && has_supplier && has_supplycost) {
                break;
            }
            ++col_idx;
            field_begin = base + i + 1;
        }

        if (!has_part || !has_supplier || !has_supplycost) {
            throw std::runtime_error("Missing requested column in " + table_path + " row " + std::to_string(row));
        }
        if (pair_ids.size() >= static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("PARTSUPP composite-key domain exceeds int32");
        }

        const int pair_id = static_cast<int>(pair_ids.size());
        const auto inserted = pair_ids.emplace(pack_tpch_i32_pair(part_key, supplier_key), pair_id);
        if (!inserted.second) {
            throw std::runtime_error("Duplicate PARTSUPP primary key at " + table_path + " row " + std::to_string(row));
        }
        out.emplace_back(supply_cost, pair_id);
    }
}

inline void load_tpch_lineitem_quantity_composite_key_columns(
    const std::string& dataset_path,
    const std::unordered_map<std::uint64_t, int>& pair_ids,
    std::vector<std::pair<int, int>>& out
) {
    const std::string table_path = tpch_table_path(dataset_path, "lineitem");
    const int part_col_idx = tpch_column_index("lineitem", "L_PARTKEY");
    const int supplier_col_idx = tpch_column_index("lineitem", "L_SUPPKEY");
    const int quantity_col_idx = tpch_column_index("lineitem", "L_QUANTITY");
    const int max_col_idx = std::max(part_col_idx, std::max(supplier_col_idx, quantity_col_idx));

    std::ifstream input(table_path);
    if (!input) {
        throw std::runtime_error("Cannot open delimited table: " + table_path);
    }

    out.clear();
    reserve_pair_capacity_from_file(table_path, out, 192);

    std::string line;
    size_t row = 0;
    while (std::getline(input, line)) {
        ++row;
        if (line.empty()) continue;

        const char* base = line.c_str();
        const char* field_begin = base;
        bool has_part = false;
        bool has_supplier = false;
        bool has_quantity = false;
        int part_key = 0;
        int supplier_key = 0;
        int quantity = 0;
        int col_idx = 0;

        for (size_t i = 0; i <= line.size(); ++i) {
            if (i != line.size() && base[i] != '|') continue;

            const char* field_end = base + i;
            if (col_idx == part_col_idx) {
                part_key = parse_i32_field(field_begin, field_end, "lineitem.L_PARTKEY", table_path, row);
                has_part = true;
            }
            if (col_idx == supplier_col_idx) {
                supplier_key = parse_i32_field(field_begin, field_end, "lineitem.L_SUPPKEY", table_path, row);
                has_supplier = true;
            }
            if (col_idx == quantity_col_idx) {
                quantity = parse_tpch_fixed_2_field(field_begin, field_end, "lineitem.L_QUANTITY", table_path, row);
                has_quantity = true;
            }

            if (col_idx >= max_col_idx && has_part && has_supplier && has_quantity) {
                break;
            }
            ++col_idx;
            field_begin = base + i + 1;
        }

        if (!has_part || !has_supplier || !has_quantity) {
            throw std::runtime_error("Missing requested column in " + table_path + " row " + std::to_string(row));
        }

        const auto found = pair_ids.find(pack_tpch_i32_pair(part_key, supplier_key));
        if (found == pair_ids.end()) {
            throw std::runtime_error(
                "LINEITEM references missing PARTSUPP key at " +
                table_path + " row " + std::to_string(row));
        }
        out.emplace_back(quantity, found->second);
    }
}

inline void load_tpch_lineitem_shipyear_composite_key_columns(
    const std::string& dataset_path,
    const std::unordered_map<std::uint64_t, int>& pair_ids,
    std::vector<std::pair<int, int>>& out
) {
    const std::string table_path = tpch_table_path(dataset_path, "lineitem");
    const int part_col_idx = tpch_column_index("lineitem", "L_PARTKEY");
    const int supplier_col_idx = tpch_column_index("lineitem", "L_SUPPKEY");
    const int shipdate_col_idx = tpch_column_index("lineitem", "L_SHIPDATE");
    const int max_col_idx = std::max(part_col_idx, std::max(supplier_col_idx, shipdate_col_idx));

    std::ifstream input(table_path);
    if (!input) {
        throw std::runtime_error("Cannot open delimited table: " + table_path);
    }

    out.clear();
    reserve_pair_capacity_from_file(table_path, out, 192);

    std::string line;
    size_t row = 0;
    while (std::getline(input, line)) {
        ++row;
        if (line.empty()) continue;

        const char* base = line.c_str();
        const char* field_begin = base;
        bool has_part = false;
        bool has_supplier = false;
        bool has_shipyear = false;
        int part_key = 0;
        int supplier_key = 0;
        int ship_year = 0;
        int col_idx = 0;

        for (size_t i = 0; i <= line.size(); ++i) {
            if (i != line.size() && base[i] != '|') continue;

            const char* field_end = base + i;
            if (col_idx == part_col_idx) {
                part_key = parse_i32_field(field_begin, field_end, "lineitem.L_PARTKEY", table_path, row);
                has_part = true;
            }
            if (col_idx == supplier_col_idx) {
                supplier_key = parse_i32_field(field_begin, field_end, "lineitem.L_SUPPKEY", table_path, row);
                has_supplier = true;
            }
            if (col_idx == shipdate_col_idx) {
                ship_year = parse_year_field(field_begin, field_end, "lineitem.L_SHIPDATE", table_path, row);
                has_shipyear = true;
            }

            if (col_idx >= max_col_idx && has_part && has_supplier && has_shipyear) {
                break;
            }
            ++col_idx;
            field_begin = base + i + 1;
        }

        if (!has_part || !has_supplier || !has_shipyear) {
            throw std::runtime_error("Missing requested column in " + table_path + " row " + std::to_string(row));
        }

        const auto found = pair_ids.find(pack_tpch_i32_pair(part_key, supplier_key));
        if (found == pair_ids.end()) {
            throw std::runtime_error(
                "LINEITEM references missing PARTSUPP key at " +
                table_path + " row " + std::to_string(row));
        }
        out.emplace_back(ship_year, found->second);
    }
}

inline int generate_tpch_q3_q18_segment_year_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // C1: remove SUM(order total price) from the Join-Aggregate workload and project its (market segment, order year) grouping attributes.
    // R(x,y) = Customer(C_MKTSEGMENT_ID, C_CUSTKEY)
    // S(z,y) = Orders(O_ORDERDATE.year, O_CUSTKEY)
    std::unordered_map<std::string, int> segment_ids;
    load_tpch_category_i32_pair_columns(dataset_path, "customer", "C_MKTSEGMENT", "C_CUSTKEY", R, segment_ids);
    load_tpch_year_i32_pair_columns(dataset_path, "orders", "O_ORDERDATE", "O_CUSTKEY", S);
    return 0;
}

inline int generate_tpch_q18_customer_order_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // C2: preserve the Customer-Orders ownership edge used by Q18 and project both entity keys.
    // R(x,y) = Customer(C_CUSTKEY, C_CUSTKEY)
    // S(z,y) = Orders(O_ORDERKEY, O_CUSTKEY)
    load_tpch_i32_pair_columns(dataset_path, "customer", "C_CUSTKEY", "C_CUSTKEY", R);
    load_tpch_i32_pair_columns(dataset_path, "orders", "O_ORDERKEY", "O_CUSTKEY", S);
    return 0;
}

inline int generate_tpch_q7_q8_customer_supplier_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // O2: remove SUM(discounted revenue) and project the original customer and supplier grouping attributes across the Orders-Lineitem ORDERKEY edge.
    // R(x,y) = Orders(O_CUSTKEY, O_ORDERKEY)
    // S(z,y) = Lineitem(L_SUPPKEY, L_ORDERKEY)
    load_tpch_i32_pair_columns(dataset_path, "orders", "O_CUSTKEY", "O_ORDERKEY", R);
    load_tpch_i32_pair_columns(dataset_path, "lineitem", "L_SUPPKEY", "L_ORDERKEY", S);
    return 0;
}

inline int generate_tpch_q14_type_discount_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // Q14-derived low-cardinality workload over the full Part-Lineitem edge.
    // Project the attributes used by Q14's promotional discounted-revenue expression without applying Q14's ship-date predicate.
    // R(x,y) = Part(P_TYPE_ID, P_PARTKEY)
    // S(z,y) = Lineitem(L_DISCOUNT_fixed2, L_PARTKEY)
    std::unordered_map<std::string, int> type_ids;
    load_tpch_category_i32_pair_columns(dataset_path, "part", "P_TYPE", "P_PARTKEY", R, type_ids);
    load_tpch_fixed2_i32_pair_columns(dataset_path, "lineitem", "L_DISCOUNT", "L_PARTKEY", S);
    return 0;
}

inline int generate_tpch_q7_supplier_nation_year_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // S2: remove SUM(discounted revenue) and project supplier nation and lineitem ship year over the full Supplier-Lineitem edge.
    // R(x,y) = Supplier(S_NATIONKEY, S_SUPPKEY)
    // S(z,y) = Lineitem(L_SHIPDATE.year, L_SUPPKEY)
    load_tpch_i32_pair_columns(dataset_path, "supplier", "S_NATIONKEY", "S_SUPPKEY", R);
    load_tpch_year_i32_pair_columns(dataset_path, "lineitem", "L_SHIPDATE", "L_SUPPKEY", S);
    return 0;
}

inline int generate_tpch_q9_supplier_year_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // PS1: remove SUM(PS_SUPPLYCOST * L_QUANTITY), retain the composite PARTSUPP join key, and project supplier key and lineitem ship year.
    // R(x,y) = Partsupp(PS_SUPPKEY, encode(PS_PARTKEY, PS_SUPPKEY))
    // S(z,y) = Lineitem(L_SHIPDATE.year, encode(L_PARTKEY, L_SUPPKEY))
    load_tpch_i32_pair_columns(dataset_path, "partsupp", "PS_PARTKEY", "PS_SUPPKEY", R);
    if (R.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("PARTSUPP composite-key domain exceeds int32");
    }

    std::unordered_map<std::uint64_t, int> pair_ids;
    pair_ids.max_load_factor(0.8f);
    pair_ids.reserve(R.size());
    for (size_t i = 0; i < R.size(); ++i) {
        const int part_key = R[i].first;
        const int supplier_key = R[i].second;
        const int pair_id = static_cast<int>(i);
        const auto inserted = pair_ids.emplace(pack_tpch_i32_pair(part_key, supplier_key), pair_id);
        if (!inserted.second) {
            throw std::runtime_error("Duplicate PARTSUPP primary key");
        }
        R[i] = std::make_pair(supplier_key, pair_id);
    }

    load_tpch_lineitem_shipyear_composite_key_columns(dataset_path, pair_ids, S);
    return 0;
}

inline int generate_tpch_q9_supplycost_quantity_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // Q9-derived high-cardinality workload.
    // Join Partsupp and Lineitem on their composite PK-FK edge and directly project the two operands of Q9's PS_SUPPLYCOST * L_QUANTITY term.
    // R(x,y) = Partsupp(PS_SUPPLYCOST_fixed2,
    //                   encode(PS_PARTKEY, PS_SUPPKEY))
    // S(z,y) = Lineitem(L_QUANTITY_fixed2,
    //                   encode(L_PARTKEY, L_SUPPKEY))
    std::unordered_map<std::uint64_t, int> pair_ids;
    load_tpch_partsupp_supplycost_composite_key_columns(dataset_path, pair_ids, R);
    load_tpch_lineitem_quantity_composite_key_columns(dataset_path, pair_ids, S);
    return 0;
}

inline int generate_tpch_orders_lineitem_priority_shipmode_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // Q12-style Orders-Lineitem ORDERKEY edge, projecting order priorities to lineitem shipping modes.
    // R(x,y) = Orders(O_ORDERPRIORITY_ID, O_ORDERKEY)
    // S(z,y) = Lineitem(L_SHIPMODE_ID, L_ORDERKEY)
    std::unordered_map<std::string, int> priority_ids;
    std::unordered_map<std::string, int> shipmode_ids;
    load_tpch_category_i32_pair_columns(dataset_path, "orders", "O_ORDERPRIORITY", "O_ORDERKEY", R, priority_ids);
    load_tpch_category_i32_pair_columns(dataset_path, "lineitem", "L_SHIPMODE", "L_ORDERKEY", S, shipmode_ids);
    return 0;
}

inline int generate_tpch_lineitem_part_supp_brand_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // Q17/Q19-style Lineitem-Part PK-FK edge, projecting suppliers to part brands.
    // P_BRAND is dictionary-encoded locally for the projection value.
    // R(x,y) = Lineitem(L_SUPPKEY, L_PARTKEY)
    // S(z,y) = Part(P_BRAND_ID, P_PARTKEY)
    std::unordered_map<std::string, int> brand_ids;
    load_tpch_i32_pair_columns(dataset_path, "lineitem", "L_SUPPKEY", "L_PARTKEY", R);
    load_tpch_category_i32_pair_columns(dataset_path, "part", "P_BRAND", "P_PARTKEY", S, brand_ids);
    return 0;
}

inline int generate_tpch_lineitem_supplier_part_nation_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // Q5/Q9-style Lineitem-Supplier PK-FK edge, projecting sold parts to supplier nations.
    // R(x,y) = Lineitem(L_PARTKEY, L_SUPPKEY)
    // S(z,y) = Supplier(S_NATIONKEY, S_SUPPKEY)
    load_tpch_i32_pair_columns(dataset_path, "lineitem", "L_PARTKEY", "L_SUPPKEY", R);
    load_tpch_i32_pair_columns(dataset_path, "supplier", "S_NATIONKEY", "S_SUPPKEY", S);
    return 0;
}

static constexpr int TPCDS_DEFAULT_MONTH_SEQ_BEGIN = 1200;
static constexpr int TPCDS_DEFAULT_MONTH_SEQ_END = 1211;
static constexpr int TPCDS_NULL_PROJECTION_ID = 0;
static constexpr int TPCDS_MISSING_DATE_ATTRIBUTE = std::numeric_limits<int>::min();
static constexpr int TPCDS_Q72_YEAR = 2002;

inline int tpcds_column_index(const std::string& table_name, const std::string& column_name) {
    if (table_name == "store_sales") {
        if (column_name == "SS_SOLD_DATE_SK") return 0;
        if (column_name == "SS_CUSTOMER_SK") return 3;
        if (column_name == "SS_STORE_SK") return 7;
        if (column_name == "SS_TICKET_NUMBER") return 9;
    } else if (table_name == "catalog_sales") {
        if (column_name == "CS_SOLD_DATE_SK") return 0;
        if (column_name == "CS_BILL_CUSTOMER_SK") return 3;
        if (column_name == "CS_SHIP_MODE_SK") return 13;
        if (column_name == "CS_ITEM_SK") return 15;
        if (column_name == "CS_ORDER_NUMBER") return 17;
    } else if (table_name == "inventory") {
        if (column_name == "INV_DATE_SK") return 0;
        if (column_name == "INV_ITEM_SK") return 1;
        if (column_name == "INV_WAREHOUSE_SK") return 2;
        if (column_name == "INV_QUANTITY_ON_HAND") return 3;
    } else if (table_name == "date_dim") {
        if (column_name == "D_DATE_SK") return 0;
        if (column_name == "D_MONTH_SEQ") return 3;
        if (column_name == "D_WEEK_SEQ") return 4;
        if (column_name == "D_YEAR") return 6;
    }

    throw std::runtime_error("Unsupported TPC-DS column " + table_name + "." + column_name);
}

inline int encode_tpcds_projection_value(
    int value,
    const std::string& table_name, const std::string& column_name,
    const std::string& table_path,
    size_t row
) {
    if (table_name == "inventory" && column_name == "INV_QUANTITY_ON_HAND") {
        if (value < 0 || value == std::numeric_limits<int>::max()) {
            throw std::runtime_error(
                "Invalid inventory quantity projection at " + table_path +
                " row " + std::to_string(row));
        }
        return value + 1;
    }

    if (value == TPCDS_NULL_PROJECTION_ID) {
        throw std::runtime_error(
            "TPC-DS projection value conflicts with reserved NULL ID at " +
            table_path + " row " + std::to_string(row));
    }
    return value;
}

inline std::vector<uint8_t> load_tpcds_date_window_mask(
    const std::string& dataset_path,
    int month_seq_begin, int month_seq_end
) {
    if (month_seq_begin > month_seq_end) {
        throw std::runtime_error("Invalid TPC-DS month sequence window");
    }

    const std::string table_path = join_path(dataset_path, "date_dim.dat");
    std::vector<std::pair<int, int>> date_month_pairs;
    load_delimited_i32_pair_columns(
        table_path,
        tpcds_column_index("date_dim", "D_DATE_SK"), tpcds_column_index("date_dim", "D_MONTH_SEQ"),
        "date_dim.D_DATE_SK", "date_dim.D_MONTH_SEQ",
        date_month_pairs,
        '|',
        128);

    if (date_month_pairs.empty()) {
        throw std::runtime_error("TPC-DS date dimension is empty: " + table_path);
    }

    int max_date_sk = -1;
    for (const auto& pair : date_month_pairs) {
        if (pair.first < 0) {
            throw std::runtime_error("Negative date surrogate key in " + table_path);
        }
        max_date_sk = std::max(max_date_sk, pair.first);
    }

    std::vector<uint8_t> selected_dates(static_cast<size_t>(max_date_sk) + 1, static_cast<uint8_t>(0));
    size_t selected_count = 0;
    for (const auto& pair : date_month_pairs) {
        if (pair.second >= month_seq_begin && pair.second <= month_seq_end) {
            selected_dates[static_cast<size_t>(pair.first)] = 1;
            ++selected_count;
        }
    }

    if (selected_count == 0) {
        throw std::runtime_error("TPC-DS date window has no matching dates in " + table_path);
    }
    return selected_dates;
}

inline std::vector<int> load_tpcds_date_attribute_map(
    const std::string& dataset_path,
    const std::string& attribute_name
) {
    const std::string table_path = join_path(dataset_path, "date_dim.dat");
    std::vector<std::pair<int, int>> date_attribute_pairs;
    load_delimited_i32_pair_columns(
        table_path,
        tpcds_column_index("date_dim", "D_DATE_SK"), tpcds_column_index("date_dim", attribute_name),
        "date_dim.D_DATE_SK", "date_dim." + attribute_name,
        date_attribute_pairs,
        '|',
        128);

    if (date_attribute_pairs.empty()) {
        throw std::runtime_error("TPC-DS date dimension is empty: " + table_path);
    }

    int max_date_sk = -1;
    for (const auto& pair : date_attribute_pairs) {
        if (pair.first < 0) {
            throw std::runtime_error("Negative date surrogate key in " + table_path);
        }
        max_date_sk = std::max(max_date_sk, pair.first);
    }

    std::vector<int> attribute_by_date(static_cast<size_t>(max_date_sk) + 1, TPCDS_MISSING_DATE_ATTRIBUTE);
    for (const auto& pair : date_attribute_pairs) {
        attribute_by_date[static_cast<size_t>(pair.first)] = pair.second;
    }
    return attribute_by_date;
}

inline std::vector<uint8_t> load_tpcds_date_attribute_range_mask(
    const std::string& dataset_path,
    const std::string& attribute_name,
    int attribute_begin, int attribute_end
) {
    if (attribute_begin > attribute_end) {
        throw std::runtime_error("Invalid TPC-DS date attribute range");
    }

    const auto attribute_by_date = load_tpcds_date_attribute_map(dataset_path, attribute_name);
    std::vector<uint8_t> selected_dates(attribute_by_date.size(), static_cast<uint8_t>(0));
    size_t selected_count = 0;
    for (size_t date_sk = 0; date_sk < attribute_by_date.size(); ++date_sk) {
        const int value = attribute_by_date[date_sk];
        if (value != TPCDS_MISSING_DATE_ATTRIBUTE && value >= attribute_begin && value <= attribute_end) {
            selected_dates[date_sk] = 1;
            ++selected_count;
        }
    }

    if (selected_count == 0) {
        throw std::runtime_error("TPC-DS date attribute range has no matching dates");
    }
    return selected_dates;
}

struct TpcdsCompositeProjectionRow {
    int projection;
    int join_first;
    int join_second;
};

inline bool tpcds_composite_key_less(const TpcdsCompositeProjectionRow& lhs, const TpcdsCompositeProjectionRow& rhs) {
    if (lhs.join_first != rhs.join_first) {
        return lhs.join_first < rhs.join_first;
    }
    return lhs.join_second < rhs.join_second;
}

inline bool tpcds_composite_key_equal(const TpcdsCompositeProjectionRow& row, int join_first, int join_second) {
    return row.join_first == join_first && row.join_second == join_second;
}

inline void load_tpcds_composite_projection_rows(
    const std::string& dataset_path,
    const std::string& table_name,
    const std::string& projection_col_name,
    const std::string& first_join_col_name, const std::string& second_join_col_name,
    std::vector<TpcdsCompositeProjectionRow>& out,
    const std::vector<int>* second_join_value_map = nullptr,
    const std::vector<uint8_t>* selected_second_join_values = nullptr
) {
    const std::string table_path = join_path(dataset_path, table_name + ".dat");
    const int projection_col_idx = tpcds_column_index(table_name, projection_col_name);
    const int first_join_col_idx = tpcds_column_index(table_name, first_join_col_name);
    const int second_join_col_idx = tpcds_column_index(table_name, second_join_col_name);
    const int max_col_idx = std::max(projection_col_idx, std::max(first_join_col_idx, second_join_col_idx));

    std::ifstream input(table_path);
    if (!input) {
        throw std::runtime_error("Cannot open delimited table: " + table_path);
    }

    out.clear();
    struct stat st;
    if (::stat(table_path.c_str(), &st) == 0 && st.st_size > 0) {
        out.reserve(static_cast<size_t>(st.st_size) / 256 + 1);
    }

    std::string line;
    size_t row = 0;
    while (std::getline(input, line)) {
        ++row;
        if (line.empty()) continue;

        const char* base = line.c_str();
        const char* field_begin = base;
        bool saw_projection = false;
        bool saw_first_join = false;
        bool saw_second_join = false;
        bool valid_first_join = false;
        bool valid_second_join = false;
        int projection_value = TPCDS_NULL_PROJECTION_ID;
        int first_join_value = 0;
        int second_join_value = 0;
        int col_idx = 0;

        for (size_t i = 0; i <= line.size(); ++i) {
            if (i != line.size() && base[i] != '|') continue;

            const char* field_end = base + i;
            if (col_idx == projection_col_idx) {
                saw_projection = true;
                if (field_begin != field_end) {
                    const int raw_projection_value = parse_i32_field(
                        field_begin, field_end,
                        table_name + "." + projection_col_name,
                        table_path,
                        row);
                    projection_value = encode_tpcds_projection_value(
                        raw_projection_value,
                        table_name, projection_col_name,
                        table_path,
                        row);
                }
            }
            if (col_idx == first_join_col_idx) {
                saw_first_join = true;
                if (field_begin != field_end) {
                    first_join_value = parse_i32_field(
                        field_begin, field_end,
                        table_name + "." + first_join_col_name,
                        table_path,
                        row);
                    valid_first_join = true;
                }
            }
            if (col_idx == second_join_col_idx) {
                saw_second_join = true;
                if (field_begin != field_end) {
                    second_join_value = parse_i32_field(
                        field_begin, field_end,
                        table_name + "." + second_join_col_name,
                        table_path,
                        row);
                    valid_second_join = true;
                }
            }

            if (col_idx >= max_col_idx && saw_projection && saw_first_join && saw_second_join) {
                break;
            }
            ++col_idx;
            field_begin = base + i + 1;
        }

        if (!saw_projection || !saw_first_join || !saw_second_join) {
            throw std::runtime_error(
                "Missing requested TPC-DS column in " + table_path +
                " row " + std::to_string(row));
        }

        // SQL composite equality does not match if either key component is NULL.
        if (!valid_first_join || !valid_second_join) continue;
        if (selected_second_join_values != nullptr) {
            if (second_join_value < 0 ||
                static_cast<size_t>(second_join_value) >=
                    selected_second_join_values->size() ||
                (*selected_second_join_values)[
                    static_cast<size_t>(second_join_value)] == 0) {
                continue;
            }
        }
        if (second_join_value_map != nullptr) {
            if (second_join_value < 0 || static_cast<size_t>(second_join_value) >= second_join_value_map->size()) {
                continue;
            }
            second_join_value = (*second_join_value_map)[static_cast<size_t>(second_join_value)];
            if (second_join_value == TPCDS_MISSING_DATE_ATTRIBUTE) continue;
        }
        out.push_back({projection_value, first_join_value, second_join_value});
    }
}

inline void encode_tpcds_composite_join_domain(
    std::vector<TpcdsCompositeProjectionRow>& raw_R, std::vector<TpcdsCompositeProjectionRow>& raw_S,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    std::sort(raw_R.begin(), raw_R.end(), tpcds_composite_key_less);
    std::sort(raw_S.begin(), raw_S.end(), tpcds_composite_key_less);

    R.clear();
    S.clear();
    R.reserve(raw_R.size());
    S.reserve(raw_S.size());

    size_t r_idx = 0;
    size_t s_idx = 0;
    size_t next_dense_id = 0;
    while (r_idx < raw_R.size() || s_idx < raw_S.size()) {
        int join_first = 0;
        int join_second = 0;
        if (s_idx >= raw_S.size() || (r_idx < raw_R.size() && !tpcds_composite_key_less(raw_S[s_idx], raw_R[r_idx]))) {
            join_first = raw_R[r_idx].join_first;
            join_second = raw_R[r_idx].join_second;
        } else {
            join_first = raw_S[s_idx].join_first;
            join_second = raw_S[s_idx].join_second;
        }

        if (next_dense_id > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("TPC-DS composite join domain exceeds int32");
        }
        const int dense_id = static_cast<int>(next_dense_id++);

        while (r_idx < raw_R.size() && tpcds_composite_key_equal(raw_R[r_idx], join_first, join_second)) {
            R.emplace_back(raw_R[r_idx].projection, dense_id);
            ++r_idx;
        }
        while (s_idx < raw_S.size() && tpcds_composite_key_equal(raw_S[s_idx], join_first, join_second)) {
            S.emplace_back(raw_S[s_idx].projection, dense_id);
            ++s_idx;
        }
    }
}

inline std::string tpcds_sold_date_column(const std::string& table_name) {
    if (table_name == "store_sales") return "SS_SOLD_DATE_SK";
    if (table_name == "catalog_sales") return "CS_SOLD_DATE_SK";
    throw std::runtime_error("Unsupported TPC-DS sales table " + table_name);
}

inline void load_tpcds_sales_projection_join_columns(
    const std::string& dataset_path,
    const std::string& table_name,
    const std::string& projection_col_name, const std::string& join_col_name,
    const std::vector<uint8_t>& selected_dates,
    std::vector<std::pair<int, int>>& out
) {
    const std::string table_path = join_path(dataset_path, table_name + ".dat");
    const std::string sold_date_col_name = tpcds_sold_date_column(table_name);
    const int projection_col_idx = tpcds_column_index(table_name, projection_col_name);
    const int join_col_idx = tpcds_column_index(table_name, join_col_name);
    const int sold_date_col_idx = tpcds_column_index(table_name, sold_date_col_name);
    const int max_col_idx = std::max(projection_col_idx, std::max(join_col_idx, sold_date_col_idx));

    std::ifstream input(table_path);
    if (!input) {
        throw std::runtime_error("Cannot open delimited table: " + table_path);
    }

    out.clear();
    reserve_pair_capacity_from_file(table_path, out, 256);

    std::string line;
    size_t row = 0;
    while (std::getline(input, line)) {
        ++row;
        if (line.empty()) continue;

        const char* base = line.c_str();
        const char* field_begin = base;
        bool saw_projection = false;
        bool saw_join = false;
        bool saw_sold_date = false;
        bool valid_join = false;
        bool valid_sold_date = false;
        int projection_value = TPCDS_NULL_PROJECTION_ID;
        int join_value = 0;
        int sold_date_value = 0;
        int col_idx = 0;

        for (size_t i = 0; i <= line.size(); ++i) {
            if (i != line.size() && base[i] != '|') continue;

            const char* field_end = base + i;
            if (col_idx == projection_col_idx) {
                saw_projection = true;
                if (field_begin != field_end) {
                    projection_value = parse_i32_field(
                        field_begin, field_end,
                        table_name + "." + projection_col_name,
                        table_path,
                        row);
                    if (projection_value == TPCDS_NULL_PROJECTION_ID) {
                        throw std::runtime_error(
                            "TPC-DS projection value conflicts with reserved NULL ID at " +
                            table_path + " row " + std::to_string(row));
                    }
                }
            }
            if (col_idx == join_col_idx) {
                saw_join = true;
                if (field_begin != field_end) {
                    join_value = parse_i32_field(
                        field_begin, field_end,
                        table_name + "." + join_col_name,
                        table_path,
                        row);
                    valid_join = true;
                }
            }
            if (col_idx == sold_date_col_idx) {
                saw_sold_date = true;
                if (field_begin != field_end) {
                    sold_date_value = parse_i32_field(
                        field_begin, field_end,
                        table_name + "." + sold_date_col_name,
                        table_path,
                        row);
                    valid_sold_date = true;
                }
            }

            if (col_idx >= max_col_idx && saw_projection && saw_join && saw_sold_date) {
                break;
            }
            ++col_idx;
            field_begin = base + i + 1;
        }

        if (!saw_projection || !saw_join || !saw_sold_date) {
            throw std::runtime_error(
                "Missing requested TPC-DS column in " + table_path +
                " row " + std::to_string(row));
        }

        // SQL NULL join keys and sold dates do not match the customer/date joins.
        if (!valid_join || !valid_sold_date) continue;
        if (sold_date_value < 0 ||
            static_cast<size_t>(sold_date_value) >= selected_dates.size() ||
            selected_dates[static_cast<size_t>(sold_date_value)] == 0) {
            continue;
        }

        // Preserve source multiplicity. Projected NULLs use the reserved ID 0.
        out.emplace_back(projection_value, join_value);
    }
}

inline int generate_tpcds_store_sales_catalog_sales_customer_dataset(
    const std::string& dataset_path,
    const std::string& store_sales_projection, const std::string& catalog_sales_projection,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    const auto selected_dates = load_tpcds_date_window_mask(
        dataset_path, TPCDS_DEFAULT_MONTH_SEQ_BEGIN, TPCDS_DEFAULT_MONTH_SEQ_END);
    load_tpcds_sales_projection_join_columns(
        dataset_path,
        "store_sales",
        store_sales_projection, "SS_CUSTOMER_SK",
        selected_dates,
        R);
    load_tpcds_sales_projection_join_columns(
        dataset_path,
        "catalog_sales",
        catalog_sales_projection, "CS_BILL_CUSTOMER_SK",
        selected_dates,
        S);
    return 0;
}

inline int generate_tpcds_store_sales_catalog_sales_store_shipmode_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // Low domain customer FK-FK join.
    // R(x,y) = StoreSales(SS_STORE_SK, SS_CUSTOMER_SK)
    // S(z,y) = CatalogSales(CS_SHIP_MODE_SK, CS_BILL_CUSTOMER_SK)
    return generate_tpcds_store_sales_catalog_sales_customer_dataset(
        dataset_path, "SS_STORE_SK", "CS_SHIP_MODE_SK", R, S);
}

inline int generate_tpcds_store_sales_catalog_sales_ticket_order_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // Large domain customer FK-FK join.
    // R(x,y) = StoreSales(SS_TICKET_NUMBER, SS_CUSTOMER_SK)
    // S(z,y) = CatalogSales(CS_ORDER_NUMBER, CS_BILL_CUSTOMER_SK)
    return generate_tpcds_store_sales_catalog_sales_customer_dataset(
        dataset_path, "SS_TICKET_NUMBER", "CS_ORDER_NUMBER", R, S);
}

inline int generate_tpcds_catalog_sales_inventory_week_dataset(
    const std::string& dataset_path,
    const std::string& catalog_sales_projection, const std::string& inventory_projection,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    const auto selected_catalog_dates = load_tpcds_date_attribute_range_mask(
        dataset_path, "D_YEAR", TPCDS_Q72_YEAR, TPCDS_Q72_YEAR);
    const auto week_by_date = load_tpcds_date_attribute_map(dataset_path, "D_WEEK_SEQ");

    int max_week_seq = -1;
    for (size_t date_sk = 0; date_sk < week_by_date.size(); ++date_sk) {
        if (date_sk < selected_catalog_dates.size() &&
            selected_catalog_dates[date_sk] != 0 &&
            week_by_date[date_sk] != TPCDS_MISSING_DATE_ATTRIBUTE) {
            max_week_seq = std::max(max_week_seq, week_by_date[date_sk]);
        }
    }
    if (max_week_seq < 0) {
        throw std::runtime_error("TPC-DS Q72 year has no matching week sequence");
    }

    std::vector<uint8_t> selected_weeks(static_cast<size_t>(max_week_seq) + 1, static_cast<uint8_t>(0));
    for (size_t date_sk = 0; date_sk < week_by_date.size(); ++date_sk) {
        if (date_sk < selected_catalog_dates.size() && selected_catalog_dates[date_sk] != 0) {
            const int week_seq = week_by_date[date_sk];
            if (week_seq >= 0 && static_cast<size_t>(week_seq) < selected_weeks.size()) {
                selected_weeks[static_cast<size_t>(week_seq)] = 1;
            }
        }
    }

    std::vector<uint8_t> selected_inventory_dates(week_by_date.size(), static_cast<uint8_t>(0));
    for (size_t date_sk = 0; date_sk < week_by_date.size(); ++date_sk) {
        const int week_seq = week_by_date[date_sk];
        if (week_seq >= 0 &&
            static_cast<size_t>(week_seq) < selected_weeks.size() &&
            selected_weeks[static_cast<size_t>(week_seq)] != 0) {
            selected_inventory_dates[date_sk] = 1;
        }
    }

    std::vector<TpcdsCompositeProjectionRow> raw_R;
    std::vector<TpcdsCompositeProjectionRow> raw_S;
    load_tpcds_composite_projection_rows(
        dataset_path,
        "catalog_sales",
        catalog_sales_projection,
        "CS_ITEM_SK", "CS_SOLD_DATE_SK",
        raw_R,
        &week_by_date,
        &selected_catalog_dates);
    load_tpcds_composite_projection_rows(
        dataset_path,
        "inventory",
        inventory_projection,
        "INV_ITEM_SK", "INV_DATE_SK",
        raw_S,
        &week_by_date,
        &selected_inventory_dates);
    encode_tpcds_composite_join_domain(raw_R, raw_S, R, S);
    return 0;
}

inline int generate_tpcds_catalog_sales_inventory_shipmode_warehouse_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // Q72-derived Low: Y = encode(item_sk, week_seq).
    // R(x,y) = CatalogSales(CS_SHIP_MODE_SK, Y)
    // S(z,y) = Inventory(INV_WAREHOUSE_SK, Y)
    return generate_tpcds_catalog_sales_inventory_week_dataset(
        dataset_path, "CS_SHIP_MODE_SK", "INV_WAREHOUSE_SK", R, S);
}

inline int generate_tpcds_catalog_sales_inventory_order_quantity_dataset(
    const std::string& dataset_path,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    // Q72-derived Large: Y = encode(item_sk, week_seq).
    // R(x,y) = CatalogSales(CS_ORDER_NUMBER, Y)
    // S(z,y) = Inventory(encoded INV_QUANTITY_ON_HAND, Y)
    return generate_tpcds_catalog_sales_inventory_week_dataset(
        dataset_path, "CS_ORDER_NUMBER", "INV_QUANTITY_ON_HAND", R, S);
}

inline void load_column_pair_relations(
    const std::string& table_dir,
    const std::string& first_col, const std::string& second_col,
    bool two_hop,
    std::vector<std::pair<int, int>>& R, std::vector<std::pair<int, int>>& S
) {
    Table table(table_dir);
    auto first = table.load_i32_mmap(first_col);
    auto second = table.load_i32_mmap(second_col);
    for (int i = 0; i < table.num_rows; i++) {
        R.push_back(std::make_pair(first.data[i], second.data[i]));
        if (two_hop) {
            S.push_back(std::make_pair(second.data[i], first.data[i]));
        } else {
            S.push_back(std::make_pair(first.data[i], second.data[i]));
        }
    }
}

inline int generate_dataset(std::string dataset_name, std::string dataset_path, 
                        std::vector<std::pair<int, int>> &R, std::vector<std::pair<int, int>> &S){

    if (dataset_name == "movielens2"){
        // Movie pairs rated by a common user: (movieId, userId)
        load_column_pair_relations(dataset_path + "/ratings", "movieId", "userId", false, R, S);
    }
    else if (dataset_name == "hetrec"){
        Table users(dataset_path + "/user_taggedbookmarks");
        Table bookmarks(dataset_path + "/bookmark_tags");

        auto R_userID = users.load_i32_mmap("userID");
        auto R_tagID = users.load_i32_mmap("tagID");
        auto S_tagID = bookmarks.load_i32_mmap("tagID");
        auto S_bookmarkID = bookmarks.load_i32_mmap("bookmarkID");

        // R(x,y) = (userID, tagID)
        // S(z,y) = (bookmarkID, tagID)
        for (int i = 0; i < users.num_rows; i++) {
            R.push_back(std::make_pair(R_userID.data[i], R_tagID.data[i]));
        }
        for (int i = 0; i < bookmarks.num_rows; i++) {
            S.push_back(std::make_pair(S_bookmarkID.data[i], S_tagID.data[i]));
        }        
    }
    else if (dataset_name == "slashdot"){
        // Two-hop friendship paths: (src, dst)
        load_column_pair_relations(dataset_path + "/edges", "src", "dst", true, R, S);
    }
    else if (dataset_name == "amazon_edges"){
        // Two-hop co-purchase paths ("customers who bought X also bought Y")
        load_column_pair_relations(dataset_path + "/edges", "src", "dst", true, R, S);
    }
    else if (dataset_name == "roadNet"){
        // Two-hop road paths
        load_column_pair_relations(dataset_path + "/edges", "src_id", "dst_id", true, R, S);
    }
    else if (dataset_name == "dblp"){
        // Co-authors: (author_id, paper_id)
        load_column_pair_relations(dataset_path + "/edges", "author_id", "paper_id", false, R, S);
    }
    else if (dataset_name == "enron"){
        // Two-hop email paths
        load_column_pair_relations(dataset_path + "/edges", "src_id", "dst_id", true, R, S);
    }
    else if (dataset_name == "jokes"){
        // Users who rated a common joke: (user_id, joke_id)
        load_column_pair_relations(dataset_path + "/edges", "user_id", "joke_id", false, R, S);
    }
    else if (dataset_name == "words_nips"){
        // Documents sharing a word: (doc_id, word_id)
        load_column_pair_relations(dataset_path + "/edges", "doc_id", "word_id", false, R, S);
    }
    else if (dataset_name == "protein"){
        // Two-hop protein interactions
        load_column_pair_relations(dataset_path + "/edges", "protein1_id", "protein2_id", true, R, S);
    }
    else if (dataset_name == "twitter"){
        // Follow recommendation: x follows y, y follows z.
        // SELECT DISTINCT e1.src AS x, e2.dst AS z
        // FROM edges e1 JOIN edges e2 ON e1.dst = e2.src
        load_column_pair_relations(dataset_path + "/edges", "src_id", "dst_id", true, R, S);
    }
    else if (dataset_name == "imdb"){
        // Co-actors: people who appeared in a common movie.
        // SELECT DISTINCT PM1.pid AS x, PM2.pid AS z
        // FROM person_movie AS PM1 JOIN person_movie AS PM2 ON PM1.mid = PM2.mid
        load_column_pair_relations(dataset_path + "/person_movie", "pid", "mid", false, R, S);
    }
    else if (dataset_name == "tpch_q3_q18_segment_year"){
        return generate_tpch_q3_q18_segment_year_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpch_q18_customer_order"){
        return generate_tpch_q18_customer_order_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpch_q7_q8_customer_supplier"){
        return generate_tpch_q7_q8_customer_supplier_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpch_q14_type_discount"){
        return generate_tpch_q14_type_discount_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpch_q7_supplier_nation_year"){
        return generate_tpch_q7_supplier_nation_year_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpch_q9_supplier_year"){
        return generate_tpch_q9_supplier_year_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpch_q9_supplycost_quantity"){
        return generate_tpch_q9_supplycost_quantity_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpch_orders_lineitem_priority_shipmode"){
        return generate_tpch_orders_lineitem_priority_shipmode_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpch_lineitem_part_supp_brand"){
        return generate_tpch_lineitem_part_supp_brand_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpch_lineitem_supplier_part_nation"){
        return generate_tpch_lineitem_supplier_part_nation_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpcds_store_sales_catalog_sales_store_shipmode"){
        return generate_tpcds_store_sales_catalog_sales_store_shipmode_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpcds_store_sales_catalog_sales_ticket_order"){
        return generate_tpcds_store_sales_catalog_sales_ticket_order_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpcds_catalog_sales_inventory_shipmode_warehouse"){
        return generate_tpcds_catalog_sales_inventory_shipmode_warehouse_dataset(dataset_path, R, S);
    }
    else if (dataset_name == "tpcds_catalog_sales_inventory_order_quantity"){
        return generate_tpcds_catalog_sales_inventory_order_quantity_dataset(dataset_path, R, S);
    }
    else {
        std::cout << "Unsupported dataset!" << std::endl;
        return -1;
    }

    return 0;
}

}  // namespace bench::data
