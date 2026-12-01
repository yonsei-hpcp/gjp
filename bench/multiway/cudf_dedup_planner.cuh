#pragma once

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gjp/cost_model/params.hpp>

#include <bench/data/multiway_datasets.hpp>

namespace bench::multiway {

struct CuDFMJPNodeStats {
    long double outJ = 0.0L;
    long double outP = 0.0L;
    std::size_t left_domain = 0;
    std::size_t right_domain = 0;
};

struct CuDFMJPPrefixStats {
    long double relation_rows = 0.0L;
    long double outJ = 0.0L;
    long double outP = 0.0L;
};

struct CuDFMJPDedupPlan {
    std::string method;
    std::string join_order;
    std::string cost_model;
    double estimated_total_ms = std::numeric_limits<double>::infinity();
    double planner_ms = 0.0;
    std::vector<bool> dedup_after_plan_node;
    std::vector<int> parent;
    std::vector<double> dp;
    std::vector<int> stage_plan_nodes;
    std::vector<CuDFMJPPrefixStats> prefix_stats;
    std::vector<CuDFMJPNodeStats> node_stats;
};

// libcudf does not currently have a calibrated model in this project.
// Keep the placement decision conservative and reproducible by counting only the column traffic explicitly required by this baseline's implementation:
//
//   inner_join: two input keys and two output index columns
//   gather:     two index reads, two payload reads, two payload writes
//   distinct:   two endpoint-column reads and two endpoint-column writes
//   conversion: two endpoint columns copied into the next DeviceRelation
//
// Internal hash-table traffic and launch overhead are deliberately not invented here.
// The existing RTX 3090 effective-bandwidth parameter only converts the byte-work proxy to milliseconds; its scale does not alter the selected placement.
class CuDFDPMJPCostModel {
public:
    bool join_feasible(long double left_rows, long double right_rows, long double output_rows) const {
        const long double row_limit = static_cast<long double>(INT_MAX);
        return finite_nonnegative(left_rows) &&
               finite_nonnegative(right_rows) &&
               finite_nonnegative(output_rows) &&
               left_rows <= row_limit &&
               right_rows <= row_limit &&
               output_rows <= row_limit &&
               effective_bw_bytes_s_ > 0.0;
    }

    bool dedup_feasible(long double input_rows, long double output_rows) const {
        const long double row_limit = static_cast<long double>(INT_MAX);
        return finite_nonnegative(input_rows) &&
               finite_nonnegative(output_rows) &&
               output_rows <= input_rows &&
               input_rows <= row_limit &&
               output_rows <= row_limit &&
               effective_bw_bytes_s_ > 0.0;
    }

    double estimate_join_ms(long double left_rows, long double right_rows, long double output_rows) const {
        if (!join_feasible(left_rows, right_rows, output_rows)) {
            return std::numeric_limits<double>::infinity();
        }
        constexpr long double int_bytes = sizeof(std::int32_t);
        const long double input_key_bytes = (left_rows + right_rows) * int_bytes;
        const long double join_index_bytes = output_rows * 2.0L * int_bytes;
        const long double gather_bytes = output_rows * 6.0L * int_bytes;
        return bytes_to_ms(input_key_bytes + join_index_bytes + gather_bytes);
    }

    double estimate_dedup_ms(long double input_rows, long double output_rows) const {
        if (!dedup_feasible(input_rows, output_rows)) {
            return std::numeric_limits<double>::infinity();
        }
        constexpr long double pair_bytes = sizeof(std::int32_t) * 2.0L;
        return bytes_to_ms((input_rows + output_rows) * pair_bytes);
    }

    double estimate_relation_copy_ms(long double output_rows) const
    {
        const long double row_limit = static_cast<long double>(INT_MAX);
        if (!finite_nonnegative(output_rows) || output_rows > row_limit || effective_bw_bytes_s_ <= 0.0) {
            return std::numeric_limits<double>::infinity();
        }
        // Two int columns are read from libcudf storage and written to the DeviceRelation allocation.
        constexpr long double pair_copy_bytes = sizeof(std::int32_t) * 4.0L;
        return bytes_to_ms(output_rows * pair_copy_bytes);
    }

private:
    static bool finite_nonnegative(long double value)
    {
        return std::isfinite(value) && value >= 0.0L;
    }

    double bytes_to_ms(long double bytes) const
    {
        return static_cast<double>(bytes / static_cast<long double>(effective_bw_bytes_s_) * 1.0e3L);
    }

    double effective_bw_bytes_s_ = gjp::cost_model::RTX3090.phjtr_effective_bw_bytes_s;
};

static inline long double estimate_cudf_distinct_pairs(
    long double outJ,
    std::size_t left_domain, std::size_t right_domain)
{
    if (outJ <= 0.0L || left_domain == 0 || right_domain == 0) return 0.0L;
    const long double pair_space = static_cast<long double>(left_domain) * static_cast<long double>(right_domain);
    const long double lambda = outJ / pair_space;
    const long double occupied = pair_space * (-std::expm1(-lambda));
    return std::min(outJ, std::min(pair_space, occupied));
}

static inline std::vector<CuDFMJPNodeStats> estimate_cudf_mjp_node_stats(const MultiwayDataset& dataset)
{
    std::vector<CuDFMJPNodeStats> stats(dataset.plan.size());
    for (std::size_t node_index = 0; node_index < dataset.plan.size(); ++node_index) {
        const PlanNode& node = dataset.plan[node_index];
        CuDFMJPNodeStats& output = stats[node_index];
        if (node.is_leaf) {
            const HostRelation& relation = dataset.relations.at(node.relation_index);
            output.outJ = static_cast<long double>(relation.tuples.size());
            output.outP = output.outJ;
            output.left_domain = relation.left_domain;
            output.right_domain = relation.right_domain;
            continue;
        }

        const CuDFMJPNodeStats& left = stats.at(node.left);
        const CuDFMJPNodeStats& right = stats.at(node.right);
        const std::size_t join_domain = std::max(
            std::max(left.right_domain, right.left_domain),
            static_cast<std::size_t>(1));
        output.outJ = left.outJ * right.outJ / static_cast<long double>(join_domain);
        output.left_domain = left.left_domain;
        output.right_domain = right.right_domain;
        output.outP = estimate_cudf_distinct_pairs(output.outJ, output.left_domain, output.right_domain);
    }
    return stats;
}

static inline bool decompose_cudf_linear_plan(
    const MultiwayDataset& dataset,
    int node_index,
    std::vector<int>& relation_order, std::vector<int>& stage_nodes)
{
    const PlanNode& node = dataset.plan.at(node_index);
    if (node.is_leaf) return false;
    const PlanNode& left = dataset.plan.at(node.left);
    const PlanNode& right = dataset.plan.at(node.right);

    if (left.is_leaf && right.is_leaf) {
        relation_order.push_back(left.relation_index);
        relation_order.push_back(right.relation_index);
        stage_nodes.push_back(node_index);
        return true;
    }
    if (!left.is_leaf && !right.is_leaf) return false;

    const int inner_node = left.is_leaf ? node.right : node.left;
    const int leaf_node = left.is_leaf ? node.left : node.right;
    if (!decompose_cudf_linear_plan(dataset, inner_node, relation_order, stage_nodes)) {
        return false;
    }
    relation_order.push_back(dataset.plan.at(leaf_node).relation_index);
    stage_nodes.push_back(node_index);
    return true;
}

static inline std::string format_cudf_relation_order(
    const MultiwayDataset& dataset,
    const std::vector<int>& relation_order)
{
    std::ostringstream output;
    for (std::size_t i = 0; i < relation_order.size(); ++i) {
        if (i != 0) output << " -> ";
        output << dataset.relations.at(relation_order[i]).name;
    }
    return output.str();
}

static inline CuDFMJPDedupPlan plan_cudf_linear_mjp_dedup(
    const MultiwayDataset& dataset,
    const std::vector<CuDFMJPNodeStats>& node_stats,
    const std::vector<int>& relation_order, const std::vector<int>& stage_nodes,
    const CuDFDPMJPCostModel& cost_model)
{
    const int relation_count = static_cast<int>(relation_order.size());
    if (relation_count < 2 || static_cast<int>(stage_nodes.size()) != relation_count - 1) {
        throw std::runtime_error("Invalid linear cuDF MJP decomposition");
    }

    CuDFMJPDedupPlan plan;
    plan.method = "paper-linear-chain-dp";
    plan.join_order = format_cudf_relation_order(dataset, relation_order);
    plan.cost_model = "explicit-cuDF-column-traffic-proxy";
    plan.node_stats = node_stats;
    plan.stage_plan_nodes.assign(relation_count + 1, -1);
    plan.prefix_stats.resize(relation_count + 1);
    plan.dedup_after_plan_node.assign(dataset.plan.size(), false);
    plan.parent.assign(relation_count + 1, -1);
    plan.dp.assign(relation_count + 1, std::numeric_limits<double>::infinity());

    const HostRelation& first = dataset.relations.at(relation_order[0]);
    plan.prefix_stats[1].relation_rows = first.tuples.size();
    plan.prefix_stats[1].outJ = first.tuples.size();
    plan.prefix_stats[1].outP = first.tuples.size();
    for (int stage = 2; stage <= relation_count; ++stage) {
        const int node_index = stage_nodes.at(stage - 2);
        const HostRelation& relation = dataset.relations.at(relation_order[stage - 1]);
        plan.stage_plan_nodes[stage] = node_index;
        plan.prefix_stats[stage].relation_rows = relation.tuples.size();
        plan.prefix_stats[stage].outJ = node_stats.at(node_index).outJ;
        plan.prefix_stats[stage].outP = node_stats.at(node_index).outP;
    }

    plan.dp[1] = 0.0;
    plan.parent[1] = 0;
    for (int target = 2; target <= relation_count; ++target) {
        for (int previous = 1; previous < target; ++previous) {
            if (!std::isfinite(plan.dp[previous])) continue;
            const long double previous_outJ = plan.prefix_stats[previous].outJ;
            const long double alpha =
                (previous == 1 || previous_outJ <= 0.0L)
                    ? 1.0L
                    : plan.prefix_stats[previous].outP / previous_outJ;

            double candidate = plan.dp[previous];
            bool feasible = true;
            for (int stage = previous + 1; stage <= target; ++stage) {
                const long double join_rows = alpha * plan.prefix_stats[stage].outJ;
                const double join_ms = cost_model.estimate_join_ms(
                    alpha * plan.prefix_stats[stage - 1].outJ, plan.prefix_stats[stage].relation_rows,
                    join_rows);
                if (!std::isfinite(join_ms)) {
                    feasible = false;
                    break;
                }
                candidate += join_ms;
                if (stage < target) {
                    const double copy_ms = cost_model.estimate_relation_copy_ms(join_rows);
                    if (!std::isfinite(copy_ms)) {
                        feasible = false;
                        break;
                    }
                    candidate += copy_ms;
                }
            }
            if (!feasible) continue;

            const double dedup_ms = cost_model.estimate_dedup_ms(
                alpha * plan.prefix_stats[target].outJ,
                plan.prefix_stats[target].outP);
            if (!std::isfinite(dedup_ms)) continue;
            candidate += dedup_ms;
            const double copy_ms = cost_model.estimate_relation_copy_ms(plan.prefix_stats[target].outP);
            if (!std::isfinite(copy_ms)) continue;
            candidate += copy_ms;

            if (candidate < plan.dp[target]) {
                plan.dp[target] = candidate;
                plan.parent[target] = previous;
            }
        }
    }

    if (!std::isfinite(plan.dp[relation_count]) || plan.parent[relation_count] < 1) {
        throw std::runtime_error("No feasible cuDF MJP deduplication placement");
    }
    plan.estimated_total_ms = plan.dp[relation_count];
    for (int stage = relation_count;
         stage > 1;
         stage = plan.parent[stage]) {
        plan.dedup_after_plan_node.at(plan.stage_plan_nodes.at(stage)) = true;
    }
    return plan;
}

struct CuDFMJPTreeEvaluation {
    double cost_ms = 0.0;
    long double output_rows = 0.0L;
    bool feasible = true;
};

static inline CuDFMJPDedupPlan plan_cudf_balanced_mjp_dedup(
    const MultiwayDataset& dataset,
    const std::vector<CuDFMJPNodeStats>& node_stats,
    const CuDFDPMJPCostModel& cost_model)
{
    std::vector<int> optional_nodes;
    for (std::size_t i = 0; i < dataset.plan.size(); ++i) {
        if (!dataset.plan[i].is_leaf && static_cast<int>(i) != dataset.root) {
            optional_nodes.push_back(static_cast<int>(i));
        }
    }
    if (optional_nodes.size() >= sizeof(std::size_t) * 8) {
        throw std::runtime_error("Balanced cuDF MJP plan has too many optional dedup stages");
    }

    CuDFMJPDedupPlan best;
    best.method = "fixed-tree-dp-extension";
    best.join_order = dataset.order_label;
    best.cost_model = "explicit-cuDF-column-traffic-proxy";
    best.node_stats = node_stats;
    best.dedup_after_plan_node.assign(dataset.plan.size(), false);
    const std::size_t combinations =
        std::size_t{1} << optional_nodes.size();

    for (std::size_t mask = 0; mask < combinations; ++mask) {
        std::vector<bool> dedup(dataset.plan.size(), false);
        dedup.at(dataset.root) = true;
        for (std::size_t bit = 0; bit < optional_nodes.size(); ++bit) {
            if ((mask & (std::size_t{1} << bit)) != 0) {
                dedup.at(optional_nodes[bit]) = true;
            }
        }

        std::function<CuDFMJPTreeEvaluation(int)> evaluate = [&](int node_index) -> CuDFMJPTreeEvaluation {
            const PlanNode& node = dataset.plan.at(node_index);
            if (node.is_leaf) {
                return CuDFMJPTreeEvaluation{
                    0.0, node_stats.at(node_index).outJ, true};
            }
            const CuDFMJPTreeEvaluation left = evaluate(node.left);
            const CuDFMJPTreeEvaluation right = evaluate(node.right);
            if (!left.feasible || !right.feasible) {
                return CuDFMJPTreeEvaluation{0.0, 0.0L, false};
            }

            const long double left_base = node_stats.at(node.left).outJ;
            const long double right_base = node_stats.at(node.right).outJ;
            const long double left_scale = left_base > 0.0L ? left.output_rows / left_base : 1.0L;
            const long double right_scale = right_base > 0.0L ? right.output_rows / right_base : 1.0L;
            const long double join_rows = node_stats.at(node_index).outJ * left_scale * right_scale;
            const double join_ms = cost_model.estimate_join_ms(left.output_rows, right.output_rows, join_rows);
            if (!std::isfinite(join_ms)) {
                return CuDFMJPTreeEvaluation{0.0, 0.0L, false};
            }

            double cost_ms = left.cost_ms + right.cost_ms + join_ms;
            long double output_rows = join_rows;
            if (dedup.at(node_index)) {
                const double dedup_ms = cost_model.estimate_dedup_ms(join_rows, node_stats.at(node_index).outP);
                if (!std::isfinite(dedup_ms)) {
                    return CuDFMJPTreeEvaluation{0.0, 0.0L, false};
                }
                cost_ms += dedup_ms;
                output_rows = node_stats.at(node_index).outP;
            }
            const double copy_ms = cost_model.estimate_relation_copy_ms(output_rows);
            if (!std::isfinite(copy_ms)) {
                return CuDFMJPTreeEvaluation{0.0, 0.0L, false};
            }
            cost_ms += copy_ms;
            return CuDFMJPTreeEvaluation{cost_ms, output_rows, true};
        };

        const CuDFMJPTreeEvaluation result = evaluate(dataset.root);
        if (result.feasible && result.cost_ms < best.estimated_total_ms) {
            best.estimated_total_ms = result.cost_ms;
            best.dedup_after_plan_node = dedup;
        }
    }

    if (!std::isfinite(best.estimated_total_ms)) {
        throw std::runtime_error("No feasible balanced cuDF MJP deduplication placement");
    }
    return best;
}

static inline CuDFMJPDedupPlan plan_cudf_mjp_deduplication(const MultiwayDataset& dataset)
{
    const auto begin = std::chrono::high_resolution_clock::now();
    const std::vector<CuDFMJPNodeStats> node_stats = estimate_cudf_mjp_node_stats(dataset);
    const CuDFDPMJPCostModel cost_model;
    std::vector<int> relation_order;
    std::vector<int> stage_nodes;

    CuDFMJPDedupPlan plan;
    if (decompose_cudf_linear_plan(dataset, dataset.root, relation_order, stage_nodes)) {
        plan = plan_cudf_linear_mjp_dedup(dataset, node_stats, relation_order, stage_nodes, cost_model);
    } else {
        plan = plan_cudf_balanced_mjp_dedup(dataset, node_stats, cost_model);
    }
    const auto end = std::chrono::high_resolution_clock::now();
    plan.planner_ms = std::chrono::duration<double, std::milli>(end - begin).count();
    return plan;
}

static inline void print_cudf_planner_summary(const MultiwayDataset& dataset, const CuDFMJPDedupPlan& plan)
{
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\n[MJP Dedup Planner]\n";
    std::cout << "benchmark              = " << dataset.benchmark_name << '\n';
    std::cout << "method                 = cuDF-" << plan.method << '\n';
    std::cout << "cost_model             = " << plan.cost_model << '\n';
    std::cout << "join_order             = " << plan.join_order << '\n';
    std::cout << "selected_dedup_stages  = ";
    bool first = true;
    for (std::size_t i = 0; i < dataset.plan.size(); ++i) {
        if (dataset.plan[i].is_leaf || !plan.dedup_after_plan_node[i]) continue;
        if (!first) std::cout << " | ";
        std::cout << dataset.plan[i].stage_label;
        first = false;
    }
    if (first) std::cout << "none";
    std::cout << '\n';
    std::cout << "estimated_total_ms     = " << plan.estimated_total_ms << '\n';
    std::cout << "dedup_planner_ms       = " << plan.planner_ms << '\n';
    for (std::size_t i = 0; i < dataset.plan.size(); ++i) {
        if (dataset.plan[i].is_leaf) continue;
        std::cout << "planner_stage          = "
                  << dataset.plan[i].stage_label << '\n';
        std::cout << "planner_outJ_est       = "
                  << static_cast<double>(plan.node_stats[i].outJ) << '\n';
        std::cout << "planner_outP_est       = "
                  << static_cast<double>(plan.node_stats[i].outP) << '\n';
        std::cout << "planner_dedup          = "
                  << (plan.dedup_after_plan_node[i] ? "yes" : "no") << '\n';
    }
    std::cout << std::defaultfloat;
}

}  // namespace bench::multiway
