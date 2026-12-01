#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/join/join.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <gjp/common/cuda_utils.cuh>

namespace baselines::libcudf {

inline cudf::size_type to_cudf_size(std::size_t size, char const* name) {
    if (size > static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max())) {
        throw std::overflow_error(std::string(name) + " exceeds cudf::size_type");
    }
    return static_cast<cudf::size_type>(size);
}

inline cudf::column_view int_column_view(int const* data, cudf::size_type size) {
    return cudf::column_view(cudf::data_type{cudf::type_to_id<int>()}, size, data, nullptr, 0);
}

struct JoinProjectInput {
    cudf::table_view R_key, S_key, R_payload, S_payload;
};

inline JoinProjectInput make_input(const int* d_Rx, const int* d_Ry, std::size_t nR,
                                   const int* d_Sz, const int* d_Sy, std::size_t nS) {
    const cudf::size_type r_rows = to_cudf_size(nR, "R");
    const cudf::size_type s_rows = to_cudf_size(nS, "S");
    JoinProjectInput in;
    in.R_key = cudf::table_view{{int_column_view(d_Ry, r_rows)}};
    in.S_key = cudf::table_view{{int_column_view(d_Sy, s_rows)}};
    in.R_payload = cudf::table_view{{int_column_view(d_Rx, r_rows)}};
    in.S_payload = cudf::table_view{{int_column_view(d_Sz, s_rows)}};
    return in;
}

struct JoinProjectRun {
    double join_ms = 0.0;
    double materialize_ms = 0.0;
    double dedup_ms = 0.0;
    std::size_t join_count = 0;
    std::size_t output_count = 0;
};

inline JoinProjectRun join_project(const JoinProjectInput& in) {
    JoinProjectRun run;
    if (in.R_key.num_rows() == 0 || in.S_key.num_rows() == 0) return run;

    gjp::HostTimer join_timer;
    join_timer.start();
    auto [left_indices, right_indices] = cudf::inner_join(in.R_key, in.S_key, cudf::null_equality::EQUAL);
    CHECK_CUDA(cudaDeviceSynchronize());
    run.join_ms = join_timer.ms_elapsed();
    run.join_count = static_cast<std::size_t>(left_indices->size());

    gjp::HostTimer materialize_timer;
    materialize_timer.start();
    auto gathered_x = cudf::gather(in.R_payload, cudf::device_span<cudf::size_type const>{*left_indices});
    auto gathered_z = cudf::gather(in.S_payload, cudf::device_span<cudf::size_type const>{*right_indices});
    auto xz_columns = gathered_x->release();
    auto z_columns = gathered_z->release();
    xz_columns.push_back(std::move(z_columns[0]));
    auto joined_xz = std::make_unique<cudf::table>(std::move(xz_columns));
    CHECK_CUDA(cudaDeviceSynchronize());
    run.materialize_ms = materialize_timer.ms_elapsed();

    gjp::HostTimer dedup_timer;
    dedup_timer.start();
    std::vector<cudf::size_type> const dedup_keys{0, 1};
    auto unique_xz = cudf::distinct(joined_xz->view(), dedup_keys,
                                    cudf::duplicate_keep_option::KEEP_ANY,
                                    cudf::null_equality::EQUAL,
                                    cudf::nan_equality::ALL_EQUAL);
    CHECK_CUDA(cudaDeviceSynchronize());
    run.dedup_ms = dedup_timer.ms_elapsed();
    run.output_count = static_cast<std::size_t>(unique_xz->num_rows());
    return run;
}

}  // namespace baselines::libcudf
