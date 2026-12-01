"""Parser for the join-aggregate outputs (Fig. 17).

Each repeat prints an [OtherOperator Summary] block of key = value lines.
parse_join_aggregate_results returns parsed[benchmark]["median" | "avg" | ...][field].
"""
import os
import re
from collections import defaultdict

import numpy as np

from plot_common import result_file


SUMMARY_HEADER = "[OtherOperator Summary]"


NUMERIC_FIELDS = (
    "repeat",
    "aggregate_value_scale",
    "mapping_swapped",
    "logical_nx",
    "logical_nz",
    "physical_nx",
    "physical_ny",
    "physical_nz",
    "bag_rowstats_block_parallel",
    "exclude_equal_pairs",
    "input_r_count",
    "input_s_count",
    "input_r_raw_count",
    "input_s_raw_count",
    "r_unique_nnz",
    "s_unique_nnz",
    "max_mult_r",
    "max_mult_s",
    "all_multiplicities_one",
    "tcudb_density_threshold",
    "tcudb_numeric_exact",
    "outJ",
    "support_outJ",
    "bag_outJ",
    "outP_est",
    "sparse_work_estimate",
    "dense_work_estimate",
    "dt_count_tiny_rows",
    "dt_count_small_rows",
    "dt_count_medium_rows",
    "dt_count_large_rows",
    "dt_count_medium_overflow_rows",
    "dt_count_cooperative_rows",
    "dt_count_large_hash_overflow_rows",
    "dt_count_large_hash_slots",
    "dt_count_fallback_tile_tasks",
    "dt_value_tiny_rows",
    "dt_value_small_rows",
    "dt_value_medium_rows",
    "dt_value_large_rows",
    "dt_value_cooperative_rows",
    "dt_value_cooperative_blocks_per_row",
    "dt_value_hash_overflow_rows",
    "dt_value_large_hash_slots",
    "dt_value_fallback_tile_tasks",
    "dt_value_overflow_bitmap_words",
    "dt_value_overflow_compact_groups",
    "dt_value_overflow_blocks_per_row",
    "mapping_ms",
    "mapping_kernel_ms",
    "csr_construction_ms",
    "cost_model_ms",
    "representation_ms",
    "output_allocation_ms",
    "operator_execution_ms",
    "dt_count_worklist_ms",
    "dt_count_tiny_ms",
    "dt_count_small_ms",
    "dt_count_medium_ms",
    "dt_count_large_ms",
    "dt_count_cooperative_ms",
    "dt_count_medium_retry_ms",
    "dt_count_overflow_ms",
    "dt_value_worklist_ms",
    "dt_value_tiny_ms",
    "dt_value_small_ms",
    "dt_value_medium_ms",
    "dt_value_large_ms",
    "dt_value_cooperative_ms",
    "dt_value_overflow_ms",
    "join_size_estimation_ms",
    "phj_ms",
    "hgb_setup_ms",
    "hgb_group_id_ms",
    "hgb_aggregation_ms",
    "threshold_filter_ms",
    "cudf_join_ms",
    "cudf_gather_ms",
    "cudf_groupby_ms",
    "cudf_filter_ms",
    "tcudb_numerator_mm_ms",
    "tcudb_count_mm_ms",
    "tcudb_materialization_ms",
    "tcudb_raw_group_count_sum",
    "tcudb_raw_numerator_sum",
    "scalar_d2h_excluded_ms",
    "allocation_retry",
    "phj_retry",
    "hgb_shared_aggregation",
    "end_to_end_ms",
    "final_output_count",
    "sum_group_counts",
    "sum_group_counts_available",
    "sum_aggregate_numerators",
    "final_output_checksum",
)


KEY_VALUE_PATTERN = re.compile(r"^\s*([A-Za-z0-9_]+)\s*=\s*(.*?)\s*$")


def _parse_summary_blocks(file_path):
    summaries = []
    current = None
    with open(file_path, "r", encoding="utf-8", errors="replace") as result_file:
        for line_number, line in enumerate(result_file, start=1):
            if line.strip() == SUMMARY_HEADER:
                if current is not None and "end_to_end_ms" in current:
                    summaries.append(current)
                current = {}
                continue
            if current is None:
                continue

            match = KEY_VALUE_PATTERN.match(line)
            if match is None:
                continue
            key, raw_value = match.groups()
            if key in NUMERIC_FIELDS:
                try:
                    current[key] = float(raw_value)
                except ValueError as error:
                    raise ValueError(
                        "Invalid numeric value for {} at {}:{}: {!r}".format(
                            key, file_path, line_number, raw_value
                        )
                    ) from error
            else:
                current[key] = raw_value

            if key == "final_output_checksum":
                if "end_to_end_ms" in current:
                    summaries.append(current)
                current = None

    if current is not None and "end_to_end_ms" in current:
        summaries.append(current)
    return summaries


def _aggregate_summaries(summaries):
    result = {
        "runs": summaries,
        "raw": {},
        "median": {},
        "avg": {},
        "std": {},
        "min": {},
        "max": {},
        "count": {},
    }
    values_by_field = defaultdict(list)
    for summary in summaries:
        for field in NUMERIC_FIELDS:
            if field in summary:
                values_by_field[field].append(summary[field])

    for field, field_values in values_by_field.items():
        values = np.asarray(field_values, dtype=float)
        if values.size == 0:
            continue
        result["raw"][field] = values
        result["median"][field] = float(np.median(values))
        result["avg"][field] = float(np.mean(values))
        result["std"][field] = float(np.std(values))
        result["min"][field] = float(np.min(values))
        result["max"][field] = float(np.max(values))
        result["count"][field] = int(values.size)
    return result


def parse_join_aggregate_results(benchmark_list, result_folder, file_name):
    """Parse join-aggregate results stored as root/benchmark/file."""
    parsed = defaultdict(dict)
    for benchmark in benchmark_list:
        file_path = result_file(result_folder, benchmark, file_name)
        if not os.path.exists(file_path):
            continue
        summaries = _parse_summary_blocks(file_path)
        if not summaries:
            continue
        for summary in summaries:
            if summary.get("benchmark", benchmark) != benchmark:
                raise ValueError("Benchmark mismatch in {}".format(file_path))
        parsed[benchmark] = _aggregate_summaries(summaries)
    return parsed
