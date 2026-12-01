#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/join/join.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <bench/multiway/cudf_dedup_planner.cuh>
#include <bench/multiway/chain.cuh>

namespace bench::multiway {

enum class CuDFDedupPolicy {
    Immediate,
    FinalOnly,
    Optimized,
};

static inline cudf::size_type to_cudf_size(std::size_t size, const std::string& relation_name)
{
    if (size > static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max())) {
        throw std::overflow_error("Relation '" + relation_name + "' exceeds cudf::size_type");
    }
    return static_cast<cudf::size_type>(size);
}

static inline cudf::column_view make_cudf_int_column_view(const int* data, cudf::size_type size)
{
    return cudf::column_view(
        cudf::data_type{cudf::type_to_id<int>()},
        size,
        data,
        nullptr,
        0);
}

static inline DeviceRelation copy_cudf_pair_table(
    const cudf::table& table,
    const DeviceRelation& left, const DeviceRelation& right,
    cudaStream_t stream)
{
    if (table.num_columns() != 2) {
        throw std::runtime_error("cuDF join-project output must have two columns");
    }

    DeviceRelation output;
    output.size = static_cast<std::size_t>(table.num_rows());
    output.left_domain = left.left_domain;
    output.right_domain = right.right_domain;
    output.name = left.name + " x " + right.name;
    if (output.size == 0) return output;

    checked_tuple_count(output.size, output.name);
    const cudf::table_view view = table.view();
    CHECK_CUDA(cudaMallocAsync(&output.d_left, sizeof(int) * output.size, stream));
    CHECK_CUDA(cudaMallocAsync(&output.d_right, sizeof(int) * output.size, stream));
    CHECK_CUDA(cudaMemcpyAsync(
        output.d_left, view.column(0).data<int>(),
        sizeof(int) * output.size,
        cudaMemcpyDeviceToDevice,
        stream));
    CHECK_CUDA(cudaMemcpyAsync(
        output.d_right, view.column(1).data<int>(),
        sizeof(int) * output.size,
        cudaMemcpyDeviceToDevice,
        stream));
    return output;
}

template <CuDFDedupPolicy DedupPolicy>
class CuDFMultiwayExecutor {
public:
    explicit CuDFMultiwayExecutor(cudaStream_t stream)
        : stream_(stream)
    {
    }

    void prepare(const MultiwayDataset& dataset)
    {
        if constexpr (DedupPolicy == CuDFDedupPolicy::Optimized) {
            plan_ = plan_cudf_mjp_deduplication(dataset);
            dedup_by_stage_.clear();
            outp_by_stage_.clear();
            for (std::size_t i = 0; i < dataset.plan.size(); ++i) {
                const PlanNode& node = dataset.plan[i];
                if (node.is_leaf) continue;
                dedup_by_stage_[node.stage_label] = plan_.dedup_after_plan_node.at(i);
                outp_by_stage_[node.stage_label] = static_cast<double>(plan_.node_stats.at(i).outP);
            }
        }
    }

    DeviceRelation execute(
        const DeviceRelation& left, const DeviceRelation& right,
        StageMetrics& metrics,
        bool is_final)
    {
        metrics.nx = left.left_domain;
        metrics.ny = left.right_domain;
        metrics.nz = right.right_domain;
        metrics.nnz_left = left.size;
        metrics.nnz_right = right.size;

        const bool deduplicate = should_deduplicate(metrics, is_final);
        metrics.selected_strategy = strategy_name(deduplicate, is_final);
        if constexpr (DedupPolicy == CuDFDedupPolicy::Optimized) {
            metrics.outP_est = outp_by_stage_.at(metrics.stage_label);
        }

        const cudf::size_type left_rows = to_cudf_size(left.size, left.name);
        const cudf::size_type right_rows = to_cudf_size(right.size, right.name);

        const cudf::column_view left_key = make_cudf_int_column_view(left.d_right, left_rows);
        const cudf::column_view right_key = make_cudf_int_column_view(right.d_left, right_rows);
        const cudf::column_view left_payload = make_cudf_int_column_view(left.d_left, left_rows);
        const cudf::column_view right_payload = make_cudf_int_column_view(right.d_right, right_rows);

        const cudf::table_view left_key_table{{left_key}};
        const cudf::table_view right_key_table{{right_key}};
        const cudf::table_view left_payload_table{{left_payload}};
        const cudf::table_view right_payload_table{{right_payload}};

        gjp::HostTimer join_timer;
        join_timer.start();
        auto [left_indices, right_indices] = cudf::inner_join(
            left_key_table, right_key_table,
            cudf::null_equality::EQUAL);
        CHECK_CUDA(cudaDeviceSynchronize());
        metrics.execution_ms = join_timer.ms_elapsed();
        metrics.outJ_exact = static_cast<std::uint64_t>(left_indices->size());
        metrics.has_outJ_exact = true;

        gjp::HostTimer materialization_timer;
        materialization_timer.start();
        auto gathered_left = cudf::gather(
            left_payload_table,
            cudf::device_span<cudf::size_type const>{*left_indices});
        auto gathered_right = cudf::gather(
            right_payload_table,
            cudf::device_span<cudf::size_type const>{*right_indices});

        auto output_columns = gathered_left->release();
        auto right_columns = gathered_right->release();
        output_columns.push_back(std::move(right_columns.at(0)));
        auto joined_endpoints = std::make_unique<cudf::table>(std::move(output_columns));
        CHECK_CUDA(cudaDeviceSynchronize());
        const double gather_ms = materialization_timer.ms_elapsed();

        left_indices.reset();
        right_indices.reset();
        gathered_left.reset();
        gathered_right.reset();

        std::unique_ptr<cudf::table> stage_output;
        double dedup_ms = 0.0;
        if (deduplicate) {
            const std::vector<cudf::size_type> dedup_keys{0, 1};
            gjp::HostTimer dedup_timer;
            dedup_timer.start();
            stage_output = cudf::distinct(
                joined_endpoints->view(),
                dedup_keys,
                cudf::duplicate_keep_option::KEEP_ANY,
                cudf::null_equality::EQUAL,
                cudf::nan_equality::ALL_EQUAL);
            CHECK_CUDA(cudaDeviceSynchronize());
            dedup_ms = dedup_timer.ms_elapsed();
            joined_endpoints.reset();
        } else {
            stage_output = std::move(joined_endpoints);
        }
        metrics.materialization_ms = gather_ms + dedup_ms;

        SyncTimer conversion_timer(stream_);
        DeviceRelation output = copy_cudf_pair_table(
            *stage_output, left, right, stream_);
        metrics.next_stage_conversion_ms = conversion_timer.stop();
        return output;
    }

    double dedup_planner_ms() const
    {
        if constexpr (DedupPolicy == CuDFDedupPolicy::Optimized) {
            return plan_.planner_ms;
        }
        return 0.0;
    }

    void print_planner_summary(const MultiwayDataset& dataset) const
    {
        if constexpr (DedupPolicy == CuDFDedupPolicy::Optimized) {
            print_cudf_planner_summary(dataset, plan_);
        }
    }

    void finish()
    {
        CHECK_CUDA(cudaDeviceSynchronize());
    }

private:
    bool should_deduplicate(const StageMetrics& metrics, bool is_final) const {
        if constexpr (DedupPolicy == CuDFDedupPolicy::Immediate) {
            return true;
        }
        if constexpr (DedupPolicy == CuDFDedupPolicy::FinalOnly) {
            return is_final;
        }
        const auto decision = dedup_by_stage_.find(metrics.stage_label);
        if (decision == dedup_by_stage_.end()) {
            throw std::runtime_error("Missing optimized cuDF dedup decision for stage " + metrics.stage_label);
        }
        return is_final || decision->second;
    }

    static std::string strategy_name(bool deduplicate, bool is_final)
    {
        if constexpr (DedupPolicy == CuDFDedupPolicy::Immediate) {
            return "cuDF-inner_join+gather+immediate-distinct";
        }
        if constexpr (DedupPolicy == CuDFDedupPolicy::FinalOnly) {
            return deduplicate && is_final
                ? "cuDF-inner_join+gather+final-distinct"
                : "cuDF-inner_join+gather+deferred-distinct";
        }
        return deduplicate
            ? "cuDF-inner_join+gather+opt-distinct"
            : "cuDF-inner_join+gather+opt-no-distinct";
    }

    cudaStream_t stream_ = nullptr;
    CuDFMJPDedupPlan plan_;
    std::unordered_map<std::string, bool> dedup_by_stage_;
    std::unordered_map<std::string, double> outp_by_stage_;
};

}  // namespace bench::multiway
