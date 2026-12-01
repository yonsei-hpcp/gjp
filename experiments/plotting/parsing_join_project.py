"""Parsers for the single-join join-project outputs (Fig. 8 and Fig. 12) and
the latency definitions the plots use.

Each parser reads <result_output_folder>/<benchmark>/<file_name> and returns
parsed[benchmark]["median" | "avg"][field]; missing fields are NaN.
"""
import os
from collections import defaultdict

import numpy as np

from plot_common import result_file, value

# Result file of each method (written by the run scripts as <method>.out).
RESULT_FILES = {
    "phj_tr": "phj_tr.out",
    "cudf": "cudf.out",
    "tcudb": "tcudb.out",
    "gjp": "gjp.out",
}


def parse_gpu_Classical(benchmark_list, result_output_folder, file_name):

    parsed_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.nan)))

    for benchmark in benchmark_list:
        file_path = result_file(result_output_folder, benchmark, file_name)
        if not os.path.exists(file_path):
            continue

        with open(file_path, 'r') as file:
            lines = file.readlines()

            cur_key = benchmark

            for line in lines:

                if 'gpu_Classical_total_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['Classical_time'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['Classical_time'] = np.mean(measured_times)

                if 'join_count_estimation_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['cnt_estimation'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['cnt_estimation'] = np.mean(measured_times)
        
                if 'Join_materialization_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['join_materialization'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['join_materialization'] = np.mean(measured_times)

                if 'GPU_deduplication_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['deduplication'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['deduplication'] = np.mean(measured_times)

    return parsed_data


def parse_gpu_GJP(benchmark_list, result_output_folder, file_name):

    parsed_data = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: np.nan))
    )

    for benchmark in benchmark_list:
        file_path = result_file(result_output_folder, benchmark, file_name)
        if not os.path.exists(file_path):
            continue
        with open(file_path, 'r') as file:
            lines = file.readlines()

            cur_key = benchmark
            fallback_cost_model_times = list()
            in_cost_model_time_breakdown = False
            parsed_data[cur_key]['densewit_cost_model_skipped_by_shape'] = False

            for line in lines:

                stripped_line = line.strip()
                if stripped_line.startswith(
                    'DenseWIT cost model: skipped by dense-work bound'
                ):
                    parsed_data[cur_key][
                        'densewit_cost_model_skipped_by_shape'
                    ] = True

                if stripped_line.startswith('Time breakdown'):
                    in_cost_model_time_breakdown = True
                elif (
                    in_cost_model_time_breakdown
                    and stripped_line.startswith('total=')
                ):
                    fallback_cost_model_times.append(
                        float(stripped_line.split('=', 1)[1].replace('ms', '').strip())
                    )
                    in_cost_model_time_breakdown = False

                if 'mapping_csr_cost_model_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['mapping_csr_cost_model'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['mapping_csr_cost_model'] = np.mean(measured_times)
                if 'mapping_opt_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['mapping_opt_only'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['mapping_opt_only'] = np.mean(measured_times)
                if 'csr_conversion_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['csr_conversion_only'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['csr_conversion_only'] = np.mean(measured_times)
                if 'cost_model_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['cost_model_only'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['cost_model_only'] = np.mean(measured_times)      

                if 'Join-Project times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['join_project_time'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['join_project_time'] = np.mean(measured_times)

                if 'Chosen algorithm:' in line:
                    chosen_algorithm = line.split(":")[-1].strip()
                    parsed_data[cur_key]['chosen_algorithm'] = chosen_algorithm

            # `Time breakdown: ... total=` is the selector's reported
            # cost-model work total.  Keep it separate from both the complete
            # mapping/CSR/selector wall time and `cost_model_times`, because the
            # plots use this exact value when GJP delegates to Classical.
            if fallback_cost_model_times:
                parsed_data[cur_key]['median']['cost_model_breakdown_total'] = (
                    np.median(fallback_cost_model_times)
                )
                parsed_data[cur_key]['avg']['cost_model_breakdown_total'] = (
                    np.mean(fallback_cost_model_times)
                )

    return parsed_data


def parse_gpu_TCUDB(benchmark_list, result_output_folder, file_name):

    parsed_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.nan)))
    execution_type_dict = defaultdict()
    
    for benchmark in benchmark_list:
        file_path = result_file(result_output_folder, benchmark, file_name)
        if not os.path.exists(file_path):
            continue        
        with open(file_path, 'r') as file:
            lines = file.readlines()

            cur_key = benchmark
            execution_type = None

            for line in lines:   

                if 'TCUDB - HGEMM Join-Project' in line:
                    execution_type = 'TCUDB_HGEMM'
                elif 'TCUDB - cuSPARSE' in line:
                    execution_type = 'TCUDB_cuSPARSE'

                if 'mapping_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['mapping'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['mapping'] = np.mean(measured_times)
                if 'mapping_opt_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['mapping_opt_only'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['mapping_opt_only'] = np.mean(measured_times)
                if 'csr_conversion_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['csr_conversion_only'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['csr_conversion_only'] = np.mean(measured_times)
                if 'cost_model_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['cost_model_only'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['cost_model_only'] = np.mean(measured_times)      

                if 'TCUDB_compute_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['TCUDB_time'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['TCUDB_time'] = np.mean(measured_times)

                if execution_type == 'TCUDB_HGEMM':
                    execution_type_dict[cur_key] = 'TCUDB_HGEMM'

                    if 'initialization_times' in line:
                        measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                        parsed_data[cur_key]['median']['malloc'] = np.median(measured_times)
                        parsed_data[cur_key]['avg']['malloc'] = np.mean(measured_times)

                    if 'Matrix_conversion_times' in line:
                        measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                        parsed_data[cur_key]['median']['tuple2matrix'] = np.median(measured_times)
                        parsed_data[cur_key]['avg']['tuple2matrix'] = np.mean(measured_times)

                    if 'HGEMM_compute_times' in line:
                        measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                        parsed_data[cur_key]['median']['HGEMM_kernel'] = np.median(measured_times)
                        parsed_data[cur_key]['avg']['HGEMM_kernel'] = np.mean(measured_times)                

                    if 'HGEMM_materialization_times' in line:
                        measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                        parsed_data[cur_key]['median']['materialization'] = np.median(measured_times)
                        parsed_data[cur_key]['avg']['materialization'] = np.mean(measured_times)    


                elif execution_type == 'TCUDB_cuSPARSE':
                    execution_type_dict[cur_key] = 'TCUDB_cuSPARSE'

                    if 'dedup_tuple2csr_times' in line:
                        measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                        parsed_data[cur_key]['median']['dedup_tuple2csr'] = np.median(measured_times)
                        parsed_data[cur_key]['avg']['dedup_tuple2csr'] = np.mean(measured_times)

                    if 'cusp_init_times' in line:
                        measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                        parsed_data[cur_key]['median']['cusp_init'] = np.median(measured_times)
                        parsed_data[cur_key]['avg']['cusp_init'] = np.mean(measured_times)

                    if 'cusparseSpGEMM_times' in line:
                        measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                        parsed_data[cur_key]['median']['cusparseSpGEMM'] = np.median(measured_times)
                        parsed_data[cur_key]['avg']['cusparseSpGEMM'] = np.mean(measured_times)

                    if 'materialization_times' in line:
                        measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                        parsed_data[cur_key]['median']['materialization'] = np.median(measured_times)
                        parsed_data[cur_key]['avg']['materialization'] = np.mean(measured_times)


    return parsed_data, execution_type_dict


def parse_gpu_cuDF(benchmark_list, result_output_folder, file_name):

    parsed_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.nan)))

    for benchmark in benchmark_list:
        file_path = result_file(result_output_folder, benchmark, file_name)
        if not os.path.exists(file_path):
            continue

        with open(file_path, 'r') as file:
            lines = file.readlines()

            cur_key = benchmark

            for line in lines:

                if 'cudf_init_time' in line:
                    measured_times = np.array(line.split(":")[-1].strip().replace('ms', ''), dtype=float)
                    parsed_data[cur_key]['median']['cudf_init'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['cudf_init'] = np.mean(measured_times)

                if 'gpu_cuDF_dataset_total_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['cuDF_time'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['cuDF_time'] = np.mean(measured_times)

                if 'libcudf_join_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['libcudf_join'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['libcudf_join'] = np.mean(measured_times)
        
                if 'Join_materialization_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['result_materialization'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['result_materialization'] = np.mean(measured_times)

                if 'GPU_deduplication_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['deduplication'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['deduplication'] = np.mean(measured_times)

    return parsed_data


# ---------------------------------------------------------------------------
# Latency definitions (median over repeats)
# ---------------------------------------------------------------------------
def phj_tr_latency(parsed, benchmark, include_count_estimation):
    """PHJ-TR w/ dedup. Fig. 8 uses the driver's total, which also counts the
    exact join-size computation; Fig. 12 uses materialization + dedup."""
    if include_count_estimation:
        return value(parsed, benchmark, "Classical_time")
    return (value(parsed, benchmark, "join_materialization")
            + value(parsed, benchmark, "deduplication"))


def tcudb_latency(parsed, benchmark):
    return value(parsed, benchmark, "mapping") + value(parsed, benchmark, "TCUDB_time")


def cudf_latency(parsed, benchmark, include_init):
    """cuDF join + gather + distinct. Fig. 12 also adds the column-view setup
    (cudf_init_time, a few microseconds); Fig. 8 does not."""
    if include_init:
        return value(parsed, benchmark, "cudf_init") + value(parsed, benchmark, "cuDF_time")
    return value(parsed, benchmark, "cuDF_time")


def gjp_latency(parsed_gjp, benchmark):
    """Mapping + CSR + cost model, then the selected engine. When the selector
    picks Classical, the bar is the selector's cost-model time plus the PHJ-TR
    materialization + dedup that the GJP binary runs for it."""
    if parsed_gjp.get(benchmark, {}).get("chosen_algorithm") == "Classical":
        return (value(parsed_gjp, benchmark, "cost_model_breakdown_total")
                + value(parsed_gjp, benchmark, "join_project_time"))
    return (value(parsed_gjp, benchmark, "mapping_csr_cost_model")
            + value(parsed_gjp, benchmark, "join_project_time"))