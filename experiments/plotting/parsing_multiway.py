"""Parser for the multi-way join-project outputs (Fig. 16).

Each repeat prints a [MultiChain Summary] block of key = value lines (and one
[MultiChain Stage] block per chain step). parse_multiway_results returns
parsed[benchmark]["median" | "avg" | ...][field].
"""
import os
import re
from collections import defaultdict

import numpy as np

from plot_common import result_file


SUMMARY_HEADER = "[MultiChain Summary]"


NUMERIC_SUMMARY_FIELDS = (
    "repeat",
    "base_preprocessing_ms",
    "dedup_planner_ms",
    "chain_execution_only_ms",
    "chain_execution_ms",
    "end_to_end_ms",
    "output_count_d2h_excluded_ms",
    "retry_discarded_excluded_ms",
    "peak_gpu_memory_bytes",
    "final_output_count",
    "final_output_checksum",
)


NUMERIC_STAGE_FIELDS = (
    "nx",
    "ny",
    "nz",
    "nnz_left",
    "nnz_right",
    "outJ_exact",
    "outP_est",
    "outP_actual",
    "output_density",
    "collapse_ratio",
    "est_classical_ms",
    "est_dt_sparsebmm_ms",
    "est_densewit_ms",
    "est_hgemm_ms",
    "mapping_ms",
    "mapping_dictionary_ms",
    "csr_build_ms",
    "cost_model_ms",
    "csr_expansion_ms",
    "execution_ms",
    "materialization_ms",
    "next_stage_conversion_ms",
    "output_count_d2h_excluded_ms",
    "stage_total_ms",
)


STAGE_BREAKDOWN_FIELDS = (
    "mapping_ms",
    "csr_expansion_ms",
    "execution_ms",
    "materialization_ms",
    "next_stage_conversion_ms",
)


KEY_VALUE_PATTERN = re.compile(r"^\s*([A-Za-z0-9_]+)\s*=\s*(.*?)\s*$")


def _finish_summary(summary, summaries):
    if summary is not None and "end_to_end_ms" in summary:
        summaries.append(summary)


def _finish_stage(stage, stages):
    if stage is not None and "stage" in stage:
        stages.append(stage)


def _parse_summary_blocks(file_path):
    summaries = []
    current_summary = None
    current_stage = None
    current_stages = []

    with open(file_path, "r", encoding="utf-8", errors="replace") as result_file:
        for line_number, line in enumerate(result_file, start=1):
            if line.strip() == "[MultiChain Stage]":
                _finish_stage(current_stage, current_stages)
                current_stage = {}
                continue

            if line.strip() == SUMMARY_HEADER:
                _finish_stage(current_stage, current_stages)
                current_stage = None
                _finish_summary(current_summary, summaries)
                current_summary = {"stages": current_stages}
                current_stages = []
                continue

            if current_summary is None and current_stage is None:
                continue

            match = KEY_VALUE_PATTERN.match(line)
            if match is None:
                continue

            key, raw_value = match.groups()
            target = current_summary if current_summary is not None else current_stage
            numeric_fields = (
                NUMERIC_SUMMARY_FIELDS
                if current_summary is not None
                else NUMERIC_STAGE_FIELDS
            )
            if key in numeric_fields:
                if raw_value.lower() in ("n/a", "nan"):
                    target[key] = np.nan
                else:
                    try:
                        target[key] = float(raw_value)
                    except ValueError as error:
                        raise ValueError(
                            "Invalid numeric value for {} at {}:{}: {!r}".format(
                                key, file_path, line_number, raw_value
                            )
                        ) from error
            else:
                target[key] = raw_value

            # This is the final field emitted by the current summary format.
            if current_summary is not None and key == "final_output_checksum":
                _finish_summary(current_summary, summaries)
                current_summary = None

    _finish_stage(current_stage, current_stages)
    _finish_summary(current_summary, summaries)
    return summaries


def parse_multiway_results(benchmark_list, result_output_folder, file_name):
    """Parse repeated MultiChain summaries and aggregate every numeric field.

    The return shape follows parsing_join_project.py:

        parsed[benchmark]["median"]["end_to_end_ms"]
        parsed[benchmark]["avg"]["end_to_end_ms"]

    Raw per-repeat dictionaries are available under ``["runs"]`` and numeric
    arrays under ``["raw"]`` for later stage or variance analysis.
    """

    parsed_data = defaultdict(dict)

    for benchmark in benchmark_list:
        file_path = result_file(result_output_folder, benchmark, file_name)
        if not os.path.exists(file_path):
            continue

        summaries = _parse_summary_blocks(file_path)
        if not summaries:
            continue

        for summary in summaries:
            reported_benchmark = summary.get("benchmark")
            if reported_benchmark is not None and reported_benchmark != benchmark:
                raise ValueError(
                    "Benchmark mismatch in {}: folder={!r}, summary={!r}".format(
                        file_path, benchmark, reported_benchmark
                    )
                )

        parsed_data[benchmark]["runs"] = summaries
        parsed_data[benchmark]["raw"] = {}
        parsed_data[benchmark]["median"] = {}
        parsed_data[benchmark]["avg"] = {}
        parsed_data[benchmark]["std"] = {}
        parsed_data[benchmark]["min"] = {}
        parsed_data[benchmark]["max"] = {}
        parsed_data[benchmark]["count"] = {}

        aggregate_values = defaultdict(list)
        for summary in summaries:
            for field in NUMERIC_SUMMARY_FIELDS:
                if field in summary:
                    aggregate_values[field].append(summary[field])

            stages = summary.get("stages", [])
            for field in STAGE_BREAKDOWN_FIELDS:
                aggregate_values[field].append(
                    sum(stage.get(field, 0.0) for stage in stages)
                )

        for field, field_values in aggregate_values.items():
            values = np.asarray(
                field_values,
                dtype=float,
            )
            if values.size == 0:
                continue

            parsed_data[benchmark]["raw"][field] = values
            parsed_data[benchmark]["median"][field] = float(np.median(values))
            parsed_data[benchmark]["avg"][field] = float(np.mean(values))
            parsed_data[benchmark]["std"][field] = float(np.std(values))
            parsed_data[benchmark]["min"][field] = float(np.min(values))
            parsed_data[benchmark]["max"][field] = float(np.max(values))
            parsed_data[benchmark]["count"][field] = int(values.size)

    return parsed_data
