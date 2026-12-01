#pragma once

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gjp/cost_model/params.hpp>

#include <bench/multiway/phj_tr_executor.cuh>

namespace bench::multiway {

struct MJPPrefixStats {
    long double relation_rows = 0.0L;
    long double outJ = 0.0L;
    long double outP = 0.0L;
};

struct MJPTransitionTrace {
    int previous_dedup_stage = 0;
    int target_dedup_stage = 0;
    long double reduction_ratio = 1.0L;
    long double join_output_before_dedup = 0.0L;
    long double output_after_dedup = 0.0L;
    double intervening_join_ms = 0.0;
    double target_join_ms = 0.0;
    double target_dedup_ms = 0.0;
    double total_candidate_ms = 0.0;
    bool feasible = true;
    std::string infeasible_reason;
};

struct MJPNodeStats {
    long double outJ = 0.0L;
    long double outP = 0.0L;
    std::size_t left_domain = 0;
    std::size_t right_domain = 0;
};

struct MJPDedupPlan {
    std::string method;
    std::string join_order;
    double estimated_total_ms = std::numeric_limits<double>::infinity();
    double planner_ms = 0.0;
    std::vector<bool> dedup_after_plan_node;
    std::vector<int> dedup_stages;
    std::vector<int> parent;
    std::vector<double> dp;
    std::vector<int> stage_plan_nodes;
    std::vector<MJPPrefixStats> prefix_stats;
    std::vector<MJPNodeStats> node_stats;
    std::vector<MJPTransitionTrace> traces;
};

struct PHJTRDPJoinCostInput {
    long double left_rows = 0.0L;
    long double right_rows = 0.0L;
    long double join_output_rows = 0.0L;
};

struct PHJTRDPDedupCostInput {
    long double input_rows = 0.0L;
    long double output_rows = 0.0L;
};

class PHJTRDPMJPCostModel {
public:
    bool join_feasible(const PHJTRDPJoinCostInput& input) const
    {
        const long double int_limit = static_cast<long double>(INT_MAX);
        return finite_nonnegative(input.left_rows) &&
               finite_nonnegative(input.right_rows) &&
               finite_nonnegative(input.join_output_rows) &&
               input.left_rows <= int_limit &&
               input.right_rows <= int_limit &&
               input.join_output_rows <= int_limit;
    }

    bool dedup_feasible(const PHJTRDPDedupCostInput& input) const
    {
        return finite_nonnegative(input.input_rows) &&
               finite_nonnegative(input.output_rows) &&
               input.output_rows <= input.input_rows;
    }

    double estimate_join_ms(const PHJTRDPJoinCostInput& input) const
    {
        if (!join_feasible(input) || !valid_join_coefficients()) {
            return std::numeric_limits<double>::infinity();
        }
        const double input_rows = static_cast<double>(input.left_rows + input.right_rows);
        const double output_rows = static_cast<double>(input.join_output_rows);
        const double estimate_ms = input_rows / params_.classical_est_joinsize_scan_tuples_s * 1.0e3;
        const double partition_ms = input_rows / params_.classical_partition_var_tuples_s * 1.0e3;
        const double hash_join_ms = input_rows / params_.classical_hash_join_pure_tuples_s * 1.0e3;
        const double gather_ms = output_rows * 2.0 / params_.classical_gather_tuples_s * 1.0e3;
        return params_.classical_base_ms +
               estimate_ms +
               partition_ms +
               hash_join_ms +
               gather_ms;
    }

    double estimate_dedup_ms(const PHJTRDPDedupCostInput& input) const
    {
        if (!dedup_feasible(input) || params_.classical_thrust_sort_unique_pairs_s <= 0.0) {
            return std::numeric_limits<double>::infinity();
        }
        return static_cast<double>(input.input_rows) / params_.classical_thrust_sort_unique_pairs_s * 1.0e3;
    }

private:
    static bool finite_nonnegative(long double value)
    {
        return std::isfinite(value) && value >= 0.0L;
    }

    bool valid_join_coefficients() const
    {
        return params_.classical_est_joinsize_scan_tuples_s > 0.0 &&
               params_.classical_partition_var_tuples_s > 0.0 &&
               params_.classical_hash_join_pure_tuples_s > 0.0 &&
               params_.classical_gather_tuples_s > 0.0;
    }

    const gjp::cost_model::CostParams& params_ = gjp::cost_model::RTX3090;
};

static inline long double estimate_distinct_pairs(long double outJ, std::size_t left_domain, std::size_t right_domain)
{
    if (outJ <= 0.0L || left_domain == 0 || right_domain == 0) return 0.0L;
    const long double pair_space = static_cast<long double>(left_domain) * static_cast<long double>(right_domain);
    const long double lambda = outJ / pair_space;
    const long double occupied = pair_space * (-std::expm1(-lambda));
    return std::min(outJ, std::min(pair_space, occupied));
}

static inline std::vector<MJPNodeStats> estimate_mjp_node_stats(const MultiwayDataset& dataset)
{
    // Section 4.2 assumes optimizer-provided OUT_J/OUT_P statistics.
    // These TPC-H-derived chains are PK-FK paths, so estimate raw joins from the join-key domains and estimate distinct endpoint pairs with the same occupancy formula the GJP selector uses when DenseWIT is infeasible.
    // No mapping or relation scan is performed by this planner.
    std::vector<MJPNodeStats> stats(dataset.plan.size());
    for (std::size_t node_index = 0; node_index < dataset.plan.size(); ++node_index) {
        const PlanNode& node = dataset.plan[node_index];
        MJPNodeStats& out = stats[node_index];
        if (node.is_leaf) {
            const HostRelation& relation = dataset.relations.at(node.relation_index);
            out.outJ = static_cast<long double>(relation.tuples.size());
            out.outP = out.outJ;
            out.left_domain = relation.left_domain;
            out.right_domain = relation.right_domain;
            continue;
        }

        const MJPNodeStats& left = stats.at(node.left);
        const MJPNodeStats& right = stats.at(node.right);
        const std::size_t join_domain = std::max(
            std::max(left.right_domain, right.left_domain),
            static_cast<std::size_t>(1));
        out.outJ = left.outJ * right.outJ / static_cast<long double>(join_domain);
        out.left_domain = left.left_domain;
        out.right_domain = right.right_domain;
        out.outP = estimate_distinct_pairs(out.outJ, out.left_domain, out.right_domain);
    }
    return stats;
}

static inline bool decompose_linear_mjp_plan(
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
    if (!decompose_linear_mjp_plan(dataset, inner_node, relation_order, stage_nodes)) {
        return false;
    }
    relation_order.push_back(dataset.plan.at(leaf_node).relation_index);
    stage_nodes.push_back(node_index);
    return true;
}

static inline std::string format_relation_order(const MultiwayDataset& dataset, const std::vector<int>& relation_order)
{
    std::ostringstream out;
    for (std::size_t i = 0; i < relation_order.size(); ++i) {
        if (i != 0) out << " -> ";
        out << dataset.relations.at(relation_order[i]).name;
    }
    return out.str();
}

static inline MJPDedupPlan plan_linear_mjp_dedup(
    const MultiwayDataset& dataset,
    const std::vector<MJPNodeStats>& node_stats,
    const std::vector<int>& relation_order, const std::vector<int>& stage_nodes,
    const PHJTRDPMJPCostModel& cost_model)
{
    const int k = static_cast<int>(relation_order.size());
    if (k < 2 || static_cast<int>(stage_nodes.size()) != k - 1) {
        throw std::runtime_error("Invalid linear MJP decomposition");
    }

    MJPDedupPlan plan;
    plan.method = "paper-linear-chain-dp";
    plan.join_order = format_relation_order(dataset, relation_order);
    plan.node_stats = node_stats;
    plan.stage_plan_nodes.assign(k + 1, -1);
    plan.prefix_stats.resize(k + 1);
    plan.dedup_after_plan_node.assign(dataset.plan.size(), false);
    plan.parent.assign(k + 1, -1);
    plan.dp.assign(k + 1, std::numeric_limits<double>::infinity());

    const HostRelation& first = dataset.relations.at(relation_order[0]);
    plan.prefix_stats[1].relation_rows = first.tuples.size();
    plan.prefix_stats[1].outJ = first.tuples.size();
    plan.prefix_stats[1].outP = first.tuples.size();
    for (int stage = 2; stage <= k; ++stage) {
        const int node_index = stage_nodes.at(stage - 2);
        const HostRelation& relation = dataset.relations.at(relation_order[stage - 1]);
        plan.stage_plan_nodes[stage] = node_index;
        plan.prefix_stats[stage].relation_rows = relation.tuples.size();
        plan.prefix_stats[stage].outJ = node_stats.at(node_index).outJ;
        plan.prefix_stats[stage].outP = node_stats.at(node_index).outP;
    }

    plan.dp[1] = 0.0;
    plan.parent[1] = 0;
    for (int i = 2; i <= k; ++i) {
        for (int j = 1; j < i; ++j) {
            MJPTransitionTrace trace;
            trace.previous_dedup_stage = j;
            trace.target_dedup_stage = i;
            const long double base_outJ = plan.prefix_stats[j].outJ;
            const long double alpha = (j == 1 || base_outJ <= 0.0L) ? 1.0L : plan.prefix_stats[j].outP / base_outJ;
            trace.reduction_ratio = alpha;

            double candidate = plan.dp[j];
            if (!std::isfinite(candidate)) {
                trace.feasible = false;
                trace.infeasible_reason = "previous DP state is infeasible";
            }

            for (int h = j + 1; trace.feasible && h <= i; ++h) {
                PHJTRDPJoinCostInput input;
                input.left_rows = alpha * plan.prefix_stats[h - 1].outJ;
                input.right_rows = plan.prefix_stats[h].relation_rows;
                input.join_output_rows = alpha * plan.prefix_stats[h].outJ;
                const double join_ms = cost_model.estimate_join_ms(input);
                if (!std::isfinite(join_ms)) {
                    trace.feasible = false;
                    trace.infeasible_reason = "PHJ-TR join cardinality is infeasible";
                    break;
                }
                candidate += join_ms;
                if (h == i) {
                    trace.target_join_ms = join_ms;
                    trace.join_output_before_dedup = input.join_output_rows;
                } else {
                    trace.intervening_join_ms += join_ms;
                }
            }

            if (trace.feasible) {
                PHJTRDPDedupCostInput input;
                input.input_rows = alpha * plan.prefix_stats[i].outJ;
                input.output_rows = plan.prefix_stats[i].outP;
                const double dedup_ms = cost_model.estimate_dedup_ms(input);
                if (!std::isfinite(dedup_ms)) {
                    trace.feasible = false;
                    trace.infeasible_reason = "dedup cardinality is infeasible";
                } else {
                    trace.target_dedup_ms = dedup_ms;
                    trace.output_after_dedup = input.output_rows;
                    candidate += dedup_ms;
                }
            }
            trace.total_candidate_ms = candidate;
            plan.traces.push_back(trace);
            if (trace.feasible && candidate < plan.dp[i]) {
                plan.dp[i] = candidate;
                plan.parent[i] = j;
            }
        }
    }

    if (!std::isfinite(plan.dp[k]) || plan.parent[k] < 1) {
        throw std::runtime_error("No feasible MJP deduplication placement");
    }
    plan.estimated_total_ms = plan.dp[k];
    for (int stage = k; stage > 1; stage = plan.parent[stage]) {
        const int node_index = plan.stage_plan_nodes.at(stage);
        plan.dedup_after_plan_node.at(node_index) = true;
        plan.dedup_stages.push_back(stage);
    }
    std::reverse(plan.dedup_stages.begin(), plan.dedup_stages.end());
    return plan;
}

struct MJPTreeEval {
    double cost_ms = 0.0;
    long double output_rows = 0.0L;
    bool feasible = true;
};

static inline MJPDedupPlan plan_balanced_mjp_dedup(
    const MultiwayDataset& dataset,
    const std::vector<MJPNodeStats>& node_stats,
    const PHJTRDPMJPCostModel& cost_model)
{
    std::vector<int> optional_nodes;
    for (std::size_t i = 0; i < dataset.plan.size(); ++i) {
        if (!dataset.plan[i].is_leaf && static_cast<int>(i) != dataset.root) {
            optional_nodes.push_back(static_cast<int>(i));
        }
    }
    if (optional_nodes.size() >= sizeof(std::size_t) * 8) {
        throw std::runtime_error("Balanced MJP plan has too many optional dedup stages");
    }

    MJPDedupPlan best;
    best.method = "fixed-tree-dp-extension";
    best.join_order = dataset.order_label;
    best.node_stats = node_stats;
    best.dedup_after_plan_node.assign(dataset.plan.size(), false);
    const std::size_t combinations = std::size_t{1} << optional_nodes.size();

    for (std::size_t mask = 0; mask < combinations; ++mask) {
        std::vector<bool> dedup(dataset.plan.size(), false);
        dedup.at(dataset.root) = true;
        for (std::size_t bit = 0; bit < optional_nodes.size(); ++bit) {
            if ((mask & (std::size_t{1} << bit)) != 0) {
                dedup.at(optional_nodes[bit]) = true;
            }
        }

        std::function<MJPTreeEval(int)> evaluate = [&](int node_index) {
            const PlanNode& node = dataset.plan.at(node_index);
            if (node.is_leaf) {
                return MJPTreeEval{
                    0.0, node_stats.at(node_index).outJ, true};
            }
            MJPTreeEval left = evaluate(node.left);
            MJPTreeEval right = evaluate(node.right);
            if (!left.feasible || !right.feasible) return MJPTreeEval{0.0, 0.0L, false};

            const long double left_base = node_stats.at(node.left).outJ;
            const long double right_base = node_stats.at(node.right).outJ;
            const long double left_scale = left_base > 0.0L ? left.output_rows / left_base : 1.0L;
            const long double right_scale = right_base > 0.0L ? right.output_rows / right_base : 1.0L;
            const long double join_rows = node_stats.at(node_index).outJ * left_scale * right_scale;

            PHJTRDPJoinCostInput join_input;
            join_input.left_rows = left.output_rows;
            join_input.right_rows = right.output_rows;
            join_input.join_output_rows = join_rows;
            const double join_ms = cost_model.estimate_join_ms(join_input);
            if (!std::isfinite(join_ms)) return MJPTreeEval{0.0, 0.0L, false};

            double cost_ms = left.cost_ms + right.cost_ms + join_ms;
            long double output_rows = join_rows;
            if (dedup.at(node_index)) {
                PHJTRDPDedupCostInput dedup_input;
                dedup_input.input_rows = join_rows;
                dedup_input.output_rows = node_stats.at(node_index).outP;
                const double dedup_ms = cost_model.estimate_dedup_ms(dedup_input);
                if (!std::isfinite(dedup_ms)) return MJPTreeEval{0.0, 0.0L, false};
                cost_ms += dedup_ms;
                output_rows = dedup_input.output_rows;
            }
            return MJPTreeEval{cost_ms, output_rows, true};
        };

        const MJPTreeEval result = evaluate(dataset.root);
        if (result.feasible && result.cost_ms < best.estimated_total_ms) {
            best.estimated_total_ms = result.cost_ms;
            best.dedup_after_plan_node = dedup;
        }
    }

    if (!std::isfinite(best.estimated_total_ms)) {
        throw std::runtime_error("No feasible balanced MJP deduplication placement");
    }
    int stage = 2;
    for (std::size_t i = 0; i < dataset.plan.size(); ++i) {
        if (!dataset.plan[i].is_leaf && best.dedup_after_plan_node[i]) {
            best.dedup_stages.push_back(stage);
        }
        if (!dataset.plan[i].is_leaf) ++stage;
    }
    return best;
}

static inline MJPDedupPlan plan_mjp_deduplication(const MultiwayDataset& dataset)
{
    const auto begin = std::chrono::high_resolution_clock::now();
    const std::vector<MJPNodeStats> node_stats = estimate_mjp_node_stats(dataset);
    const PHJTRDPMJPCostModel cost_model;
    std::vector<int> relation_order;
    std::vector<int> stage_nodes;

    MJPDedupPlan plan;
    if (decompose_linear_mjp_plan(dataset, dataset.root, relation_order, stage_nodes)) {
        plan = plan_linear_mjp_dedup(dataset, node_stats, relation_order, stage_nodes, cost_model);
    } else {
        plan = plan_balanced_mjp_dedup(dataset, node_stats, cost_model);
    }
    const auto end = std::chrono::high_resolution_clock::now();
    plan.planner_ms = std::chrono::duration<double, std::milli>(end - begin).count();
    return plan;
}

class PHJOptDedupExecutor {
public:
    explicit PHJOptDedupExecutor(cudaStream_t stream) : stream_(stream) {}

    void prepare(const MultiwayDataset& dataset)
    {
        plan_ = plan_mjp_deduplication(dataset);
        dedup_by_stage_.clear();
        outp_by_stage_.clear();
        for (std::size_t i = 0; i < dataset.plan.size(); ++i) {
            const PlanNode& node = dataset.plan[i];
            if (node.is_leaf) continue;
            dedup_by_stage_[node.stage_label] = plan_.dedup_after_plan_node.at(i);
            outp_by_stage_[node.stage_label] = static_cast<double>(plan_.node_stats.at(i).outP);
        }
    }

    DeviceRelation execute(
        const DeviceRelation& left, const DeviceRelation& right,
        StageMetrics& metrics,
        bool is_final)
    {
        const auto dedup_it = dedup_by_stage_.find(metrics.stage_label);
        if (dedup_it == dedup_by_stage_.end()) {
            throw std::runtime_error("Missing optimized dedup decision for stage " + metrics.stage_label);
        }
        const bool deduplicate = is_final || dedup_it->second;
        metrics.nx = left.left_domain;
        metrics.ny = left.right_domain;
        metrics.nz = right.right_domain;
        metrics.nnz_left = left.size;
        metrics.nnz_right = right.size;
        metrics.outP_est = outp_by_stage_.at(metrics.stage_label);

        PHJStageTiming timing;
        DeviceRelation output = run_phj_stage(left, right, deduplicate, timing, stream_);
        metrics.mapping_ms = timing.estimate_ms;
        metrics.execution_ms = timing.join_ms;
        metrics.materialization_ms = timing.dedup_ms;
        metrics.output_count_d2h_ms = timing.output_count_d2h_ms;
        metrics.excluded_wall_ms = timing.excluded_wall_ms;
        metrics.phj_retry_occurred = timing.retry_occurred;
        metrics.phj_initial_capacity = timing.initial_capacity;
        metrics.phj_retry_capacity = timing.retry_capacity;
        metrics.phj_discarded_first_attempt_ms = timing.discarded_first_attempt_ms;
        metrics.phj_discarded_first_execution_ms = timing.discarded_first_execution_ms;
        metrics.phj_discarded_first_count_d2h_ms = timing.discarded_first_count_d2h_ms;
        metrics.phj_retry_execution_ms = timing.retry_execution_ms;
        metrics.outJ_exact = timing.raw_count;
        metrics.has_outJ_exact = true;
        metrics.selected_strategy = deduplicate
            ? "PHJ-TR+opt-dedup"
            : "PHJ-TR+opt-no-dedup";
        return output;
    }

    double dedup_planner_ms() const { return plan_.planner_ms; }

    void print_planner_summary(const MultiwayDataset& dataset) const
    {
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "\n[MJP Dedup Planner]\n";
        std::cout << "benchmark              = " << dataset.benchmark_name << '\n';
        std::cout << "method                 = " << plan_.method << '\n';
        std::cout << "join_order             = " << plan_.join_order << '\n';
        std::cout << "selected_dedup_stages  = ";
        bool first = true;
        for (std::size_t i = 0; i < dataset.plan.size(); ++i) {
            if (dataset.plan[i].is_leaf || !plan_.dedup_after_plan_node[i]) continue;
            if (!first) std::cout << " | ";
            std::cout << dataset.plan[i].stage_label;
            first = false;
        }
        if (first) std::cout << "none";
        std::cout << '\n';
        std::cout << "estimated_total_ms     = " << plan_.estimated_total_ms << '\n';
        std::cout << "dedup_planner_ms       = " << plan_.planner_ms << '\n';
        for (int stage : plan_.dedup_stages) {
            if (stage <= 1 || stage >= static_cast<int>(plan_.parent.size())) continue;
            const int previous = plan_.parent[stage];
            const auto trace_it = std::find_if(
                plan_.traces.begin(), plan_.traces.end(),
                [stage, previous](const MJPTransitionTrace& trace) {
                    return trace.target_dedup_stage == stage && trace.previous_dedup_stage == previous;
                });
            if (trace_it == plan_.traces.end()) continue;
            std::cout << "planner_transition     = " << previous
                      << " -> " << stage << '\n';
            std::cout << "planner_reduction_ratio = "
                      << static_cast<double>(trace_it->reduction_ratio) << '\n';
            std::cout << "planner_join_before_dedup = "
                      << static_cast<double>(trace_it->join_output_before_dedup) << '\n';
            std::cout << "planner_output_after_dedup = "
                      << static_cast<double>(trace_it->output_after_dedup) << '\n';
        }
        for (std::size_t i = 0; i < dataset.plan.size(); ++i) {
            if (dataset.plan[i].is_leaf) continue;
            std::cout << "planner_stage          = " << dataset.plan[i].stage_label << '\n';
            std::cout << "planner_outJ_est       = "
                      << static_cast<double>(plan_.node_stats[i].outJ) << '\n';
            std::cout << "planner_outP_est       = "
                      << static_cast<double>(plan_.node_stats[i].outP) << '\n';
            std::cout << "planner_dedup          = "
                      << (plan_.dedup_after_plan_node[i] ? "yes" : "no") << '\n';
        }
        std::cout << std::defaultfloat;
    }

    void finish() {}

private:
    cudaStream_t stream_;
    MJPDedupPlan plan_;
    std::unordered_map<std::string, bool> dedup_by_stage_;
    std::unordered_map<std::string, double> outp_by_stage_;
};

}  // namespace bench::multiway
