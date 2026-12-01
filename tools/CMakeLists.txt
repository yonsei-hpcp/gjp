add_executable(ubench_gpu_parameters ubench_gpu_parameters.cu)
target_link_libraries(ubench_gpu_parameters PRIVATE gjp_bench phj_tr)   # phj_tr: bench/join_project/phj_tr.cuh
