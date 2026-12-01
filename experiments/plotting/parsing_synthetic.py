"""Parsers for the synthetic join-project outputs (Fig. 9).

The run scripts write one file per method and sweep. Before each data point
they print KEY=value lines (R_SIZE=, X_SIZE=, zipf_y=, ...); the parsers key
each point by the swept parameter:

    parsed[sweep_value]["median" | "avg"][field]
"""
import os
import re
from collections import defaultdict

import numpy as np


class Params:
    def __init__(self):
        self.R_size = None
        self.S_size = None
        self.X_size = None
        self.Y_size = None
        self.Z_size = None
        self.zipf_x = None
        self.zipf_y = None
        self.zipf_z = None
        self.xz_filter_selectivity = None


def _is_command_line(line):
    # The run scripts echo each command line, and shell messages such as
    # "Killed .../gjp_join_project --method=... --R_size=..." repeat it; its
    # "--key=value" arguments must not be parsed as data-point parameters.
    return re.search(r'--\w+=', line) is not None


def parse_parameters(line, current_params):
    """Update current_params from a "KEY=value" line written by the run
    scripts. Returns True when the line starts a new data point (R_SIZE=)."""
    new_point = False
    if 'R_SIZE=' in line and not _is_command_line(line):
        current_params.R_size = int(line.split('=')[1].strip())
        new_point = True
    if 'S_SIZE=' in line and not _is_command_line(line):
        current_params.S_size = int(line.split('=')[1].strip())

    if 'X_SIZE=' in line and not _is_command_line(line):
        current_params.X_size = int(line.split('=')[1].strip())
    if 'Y_SIZE=' in line and not _is_command_line(line):
        current_params.Y_size = int(line.split('=')[1].strip())
    if 'Z_SIZE=' in line and not _is_command_line(line):
        current_params.Z_size = int(line.split('=')[1].strip())

    if 'zipf_x=' in line and not _is_command_line(line):
        current_params.zipf_x = float(line.split('=')[1].strip())
    if 'zipf_y=' in line and not _is_command_line(line):
        current_params.zipf_y = float(line.split('=')[1].strip())
    if 'zipf_z=' in line and not _is_command_line(line):
        current_params.zipf_z = float(line.split('=')[1].strip())

    if 'xz_filter_selectivity=' in line and not _is_command_line(line):
        current_params.xz_filter_selectivity = float(line.split('=')[1].strip())

    return new_point


def update_keymap(current_params):
    key_map = {
        'zipf_y': current_params.zipf_y,
        'zipf_xz': current_params.zipf_x,
        'xyz': current_params.X_size,
        'xz_filter_selectivity': current_params.xz_filter_selectivity,
    }
    return key_map


def parse_gpu_Classical(file_path, parsing_type):
    parsed_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.nan)))

    if not os.path.isfile(file_path):
        print(f"Warning: File not found at {file_path}")
        return None

    with open(file_path, 'r') as file:
        lines = file.readlines()

        current_params = Params()

        for line in lines:
            
            parse_parameters(line, current_params)
            key_map = update_keymap(current_params)

            if 'Classical Join-Project' in line:
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['out_J_size'] = np.nan
                parsed_data[cur_key]['out_P_size'] = np.nan

            if 'Intermediate join PHJ-TR(GFTR) matches =' in line:
                out_J_size = int(line.split('=')[1].strip())
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['out_J_size'] = out_J_size
            
            if 'Total join_project counts:' in line:
                out_P_size = int(line.split(':')[1].strip())
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['out_P_size'] = out_P_size

            if 'mapping_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['mapping'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['mapping'] = np.mean(measured_times)

            if 'gpu_Classical_total_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['classical_time'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['classical_time'] = np.mean(measured_times)

            if 'gpu_Classical_total_without_count_estimation_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['classical_time_without_count_estimation'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['classical_time_without_count_estimation'] = np.mean(measured_times)

            if 'join_count_estimation_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['count_estimation'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['count_estimation'] = np.mean(measured_times)
            if 'join_output_allocation_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['output_allocation'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['output_allocation'] = np.mean(measured_times)

            if 'initialization_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['init'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['init'] = np.mean(measured_times)

            if 'Join_materialization_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['join_materialization'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['join_materialization'] = np.mean(measured_times)

            if 'GPU_deduplication_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['deduplication'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['deduplication'] = np.mean(measured_times)

    return parsed_data


def parse_gpu_HGEMM(file_path, parsing_type):
    
    parsed_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.nan)))
    
    if not os.path.isfile(file_path):
        print(f"Warning: File not found at {file_path}")
        return None

    with open(file_path, 'r') as file:
        lines = file.readlines()

        current_params = Params()

        for line in lines:
            
            parse_parameters(line, current_params)
            key_map = update_keymap(current_params)      

            if 'mapping_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['mapping'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['mapping'] = np.mean(measured_times)

            if 'HGEMM_total_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['HGEMM_join_proj'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['HGEMM_join_proj'] = np.mean(measured_times)

            if 'malloc_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['malloc'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['malloc'] = np.mean(measured_times)

            if 'Matrix_conversion_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['tuple2matrix'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['tuple2matrix'] = np.mean(measured_times)

            if 'HGEMM_compute_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['HGEMM'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['HGEMM'] = np.mean(measured_times)                

            if 'HGEMM_materialization_times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['materialization'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['materialization'] = np.mean(measured_times)

            if 'Error' in line:
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['mapping'] = np.nan
                parsed_data[cur_key]['median']['HGEMM_join_proj'] = np.nan
                parsed_data[cur_key]['median']['malloc'] = np.nan
                parsed_data[cur_key]['median']['tuple2matrix'] = np.nan
                parsed_data[cur_key]['median']['HGEMM'] = np.nan
                parsed_data[cur_key]['median']['materialization'] = np.nan
                parsed_data[cur_key]['avg']['mapping'] = np.nan
                parsed_data[cur_key]['avg']['HGEMM_join_proj'] = np.nan
                parsed_data[cur_key]['avg']['malloc'] = np.nan
                parsed_data[cur_key]['avg']['tuple2matrix'] = np.nan
                parsed_data[cur_key]['avg']['HGEMM'] = np.nan
                parsed_data[cur_key]['avg']['materialization'] = np.nan

    return parsed_data


def parse_gpu_TCUDB(file_path, parsing_type):

    parsed_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.nan)))
    execution_type_dict = defaultdict(Params)
    
    if not os.path.isfile(file_path):
        print(f"Warning: File not found at {file_path}")
        return None, None

    with open(file_path, 'r') as file:
        lines = file.readlines()

        current_params = Params()
        execution_type = None
        error_occured = False

        for line in lines:
            
            if 'TCUDB - HGEMM Join-Project' in line:
                execution_type = 'TCUDB_HGEMM'
            elif 'TCUDB - cuSPARSE' in line:
                execution_type = 'TCUDB_cuSPARSE'

            # An error only invalidates the data point it occurred in.
            if parse_parameters(line, current_params):
                error_occured = False
            key_map = update_keymap(current_params)

            cur_key = key_map[parsing_type]

            if 'TCUDB - HGEMM Join-Project' in line:
                execution_type = 'TCUDB_HGEMM'
            elif 'TCUDB - cuSPARSE' in line:
                execution_type = 'TCUDB_cuSPARSE'

            if 'CUDA error' in line:
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['malloc'] = 0
                parsed_data[cur_key]['median']['tuple2matrix'] = 0
                parsed_data[cur_key]['median']['HGEMM_kernel'] = 0
                parsed_data[cur_key]['median']['materialization'] = 0
                parsed_data[cur_key]['avg']['malloc'] = 0
                parsed_data[cur_key]['avg']['tuple2matrix'] = 0
                parsed_data[cur_key]['avg']['HGEMM_kernel'] = 0
                parsed_data[cur_key]['avg']['materialization'] = 0
                error_occured = True
            
            if 'CUSPARSE API failed' in line or 'Error occurred' in line:
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['median']['dedup_tuple2csr'] = 0
                parsed_data[cur_key]['median']['cusp_init'] = 0
                parsed_data[cur_key]['median']['cusparseSpGEMM'] = 0
                parsed_data[cur_key]['median']['materialization'] = 0
                parsed_data[cur_key]['avg']['dedup_tuple2csr'] = 0
                parsed_data[cur_key]['avg']['cusp_init'] = 0
                parsed_data[cur_key]['avg']['cusparseSpGEMM'] = 0
                parsed_data[cur_key]['avg']['materialization'] = 0
                error_occured = True

            if not error_occured:
                if 'mapping_times' in line:
                    measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                    parsed_data[cur_key]['median']['mapping'] = np.median(measured_times)
                    parsed_data[cur_key]['avg']['mapping'] = np.mean(measured_times)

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


def parse_gpu_GJP(file_path, parsing_type):
    
    parsed_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.nan)))
    if not os.path.isfile(file_path):
        print(f"Warning: File not found at {file_path}")
        return None

    with open(file_path, 'r') as file:
        lines = file.readlines()

        current_params = Params()
        fallback_cost_model_times = list()

        for line in lines:
            
            parse_parameters(line, current_params)
            key_map = update_keymap(current_params)

            cur_key = key_map[parsing_type]

            if 'Total join_project counts:' in line:
                out_P_size = int(line.split(':')[1].strip())
                cur_key = key_map[parsing_type]
                parsed_data[cur_key]['out_P_size'] = out_P_size

            if 'Chosen algorithm:' in line:
                parsed_data[cur_key]['chosen_algorithm'] = line.split(":")[-1].strip()

            if 'total=' in line:
                fallback_cost_model_times.append(float(line.split("=")[-1].strip().replace('ms', '').strip()))
            if 'mapping_csr_cost_model_times' in line:
                # `Time breakdown: ... total=` is the selector's total on the DenseWIT-infeasible path, used
                # for the GJP bar when the selector delegates to Classical.
                if fallback_cost_model_times:
                    parsed_data[cur_key]['median']['cost_model_breakdown_total'] = np.median(fallback_cost_model_times)
                    parsed_data[cur_key]['avg']['cost_model_breakdown_total'] = np.mean(fallback_cost_model_times)
                fallback_cost_model_times.clear()
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                parsed_data[cur_key]['median']['mapping_csr_cost_model'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['mapping_csr_cost_model'] = np.mean(measured_times)

            if 'Join-Project times' in line:
                measured_times = np.array(line.split(":")[-1].strip().split(' '), dtype=float)
                parsed_data[cur_key]['median']['join_project_time'] = np.median(measured_times)
                parsed_data[cur_key]['avg']['join_project_time'] = np.mean(measured_times)

    return parsed_data
