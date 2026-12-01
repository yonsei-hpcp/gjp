#pragma once

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>
#include <stdio.h>
#include <algorithm>
#include <iostream>
#include <vector>
#include <cub/cub.cuh>

#include <gjp/common/types.hpp>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/engines/engine.hpp>
#include <gjp/engines/dt_sparsebmm/primitives.cuh>
#include <gjp/engines/dt_sparsebmm/rowbin.cuh>
#include <gjp/engines/dt_sparsebmm/kernels/linear_set.cuh>
#include <gjp/engines/dt_sparsebmm/kernels/hash_set.cuh>
#include <gjp/engines/dt_sparsebmm/kernels/bitmap.cuh>

namespace gjp::dt_sparsebmm {

inline void launch(
    int nx, int nz, int multiprocessor_count,
    const int* d_R_rowptr, const int* d_R_col,
    const int* d_S_rowptr, const int* d_S_col,
    const int* d_ID2V_x, const int* d_ID2V_z,
    PairXZ* d_out, int* d_cnt,
    cudaStream_t stream,
    const RowbinMetadata* rowbin_meta = nullptr,
    int nnzR_hint = 0,
    uint64_t sparse_products_large = 0,
    uint64_t sparse_rowdeg_large = 0)
{
    if (nx <= 0 || nz <= 0) return;

    constexpr int TINY_THREADS = 256;
    constexpr int SMALL_THREADS = 256;
    constexpr int MEDIUM_HASH_SLOTS_PER_WARP = 256;
    constexpr int MEDIUM_WARPS_PER_BLOCK = 8;
    constexpr int MEDIUM_THREADS = MEDIUM_WARPS_PER_BLOCK * 32;

    int* d_row_products = nullptr;
    int* d_row_deg_R = nullptr;
    uint8_t* d_tiny_flags = nullptr;
    uint8_t* d_small_flags = nullptr;
    uint8_t* d_medium_flags = nullptr;
    uint8_t* d_large_flags = nullptr;
    int* d_task_counter = nullptr;
    int* d_medium_overflow_count = nullptr;
    int* d_medium_overflow_x = nullptr;
    int* d_overflow_count = nullptr;
    int* d_overflow_x = nullptr;
    bool use_precomputed_rowbin = false;

    if (rowbin_meta != nullptr &&
        rowbin_meta->available &&
        rowbin_meta->d_tiny_flags != nullptr &&
        rowbin_meta->d_small_flags != nullptr &&
        rowbin_meta->d_medium_flags != nullptr &&
        rowbin_meta->d_large_flags != nullptr) {
        d_tiny_flags = rowbin_meta->d_tiny_flags;
        d_small_flags = rowbin_meta->d_small_flags;
        d_medium_flags = rowbin_meta->d_medium_flags;
        d_large_flags = rowbin_meta->d_large_flags;
        use_precomputed_rowbin = true;
    }

    CHECK_CUDA(cudaMallocAsync(&d_task_counter, sizeof(int), stream));
    CHECK_CUDA(cudaMallocAsync(&d_overflow_count, sizeof(int), stream));
    CHECK_CUDA(cudaMallocAsync(&d_overflow_x, sizeof(int) * (size_t)nx, stream));
    CHECK_CUDA(cudaMemsetAsync(d_overflow_count, 0, sizeof(int), stream));

    RowWorklist tiny_work;
    RowWorklist small_work;
    RowWorklist medium_work;
    RowWorklist large_work;
    if (!use_precomputed_rowbin) {
        CHECK_CUDA(cudaMallocAsync(&d_row_products, sizeof(int) * (size_t)nx, stream));
        CHECK_CUDA(cudaMallocAsync(&d_row_deg_R, sizeof(int) * (size_t)nx, stream));
        CHECK_CUDA(cudaMallocAsync(&d_tiny_flags, sizeof(uint8_t) * (size_t)nx, stream));
        CHECK_CUDA(cudaMallocAsync(&d_small_flags, sizeof(uint8_t) * (size_t)nx, stream));
        CHECK_CUDA(cudaMallocAsync(&d_medium_flags, sizeof(uint8_t) * (size_t)nx, stream));
        CHECK_CUDA(cudaMallocAsync(&d_large_flags, sizeof(uint8_t) * (size_t)nx, stream));

        const int stats_block = 256;
        const int stats_grid = (nx + stats_block - 1) / stats_block;

        const bool use_block_row_products = use_block_parallel_rowbin(nx, nnzR_hint);
        if (use_block_row_products) {
            row_products_block_kernel
                <<<nx, ROW_PRODUCTS_BLOCK_THREADS, 0, stream>>>(
                    nx,
                    d_R_rowptr, d_R_col,
                    d_S_rowptr,
                    d_row_products, d_row_deg_R);
        } else {
            row_products_kernel<<<stats_grid, stats_block, 0, stream>>>(
                nx,
                d_R_rowptr, d_R_col,
                d_S_rowptr,
                d_row_products, d_row_deg_R);
        }
        CHECK_CUDA(cudaGetLastError());
        mark_row_bins_kernel<<<stats_grid, stats_block, 0, stream>>>(
            nx,
            d_row_products, d_row_deg_R,
            TINY_PRODUCTS_THRESHOLD, SMALL_PRODUCTS_THRESHOLD, MEDIUM_PRODUCTS_THRESHOLD,
            d_tiny_flags, d_small_flags, d_medium_flags, d_large_flags);
        CHECK_CUDA(cudaGetLastError());
    }
    build_row_worklist_async(d_tiny_flags, nx, stream, tiny_work);
    build_row_worklist_async(d_small_flags, nx, stream, small_work);
    build_row_worklist_async(d_medium_flags, nx, stream, medium_work);
    build_row_worklist_async(d_large_flags, nx, stream, large_work);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    if (medium_work.num > 0) {
        CHECK_CUDA(cudaMallocAsync(&d_medium_overflow_count, sizeof(int), stream));
        CHECK_CUDA(cudaMallocAsync(&d_medium_overflow_x, sizeof(int) * static_cast<size_t>(medium_work.num), stream));
        CHECK_CUDA(cudaMemsetAsync(d_medium_overflow_count, 0, sizeof(int), stream));
    }

    // Cooperative path for small number of large rows.
    const CooperativeBitmapPlan cooperative_bitmap_plan =
        make_cooperative_bitmap_plan(
            large_work.num,
            sparse_products_large, sparse_rowdeg_large,
            nz,
            multiprocessor_count);

    const int tiny_blocks = std::max(1, multiprocessor_count * TARGET_BLOCKS_PER_SM);
    const int small_blocks = std::max(1, multiprocessor_count * TARGET_BLOCKS_PER_SM);
    const int medium_blocks = std::max(1, multiprocessor_count * TARGET_BLOCKS_PER_SM);

    if (tiny_work.num > 0) {
        CHECK_CUDA(cudaMemsetAsync(d_task_counter, 0, sizeof(int), stream));
        subwarp_linear_kernel<4, TINY_PRODUCTS_THRESHOLD>
            <<<tiny_blocks, TINY_THREADS, 0, stream>>>(
                tiny_work.num, tiny_work.d_x,
                d_R_rowptr, d_R_col,
                d_S_rowptr, d_S_col,
                d_ID2V_x, d_ID2V_z,
                d_out, d_cnt,
                d_task_counter);
        CHECK_CUDA(cudaGetLastError());
    }

    if (small_work.num > 0) {
        CHECK_CUDA(cudaMemsetAsync(d_task_counter, 0, sizeof(int), stream));
        subwarp_linear_kernel<8, SMALL_PRODUCTS_THRESHOLD>
            <<<small_blocks, SMALL_THREADS, 0, stream>>>(
                small_work.num, small_work.d_x,
                d_R_rowptr, d_R_col,
                d_S_rowptr, d_S_col,
                d_ID2V_x, d_ID2V_z,
                d_out, d_cnt,
                d_task_counter);
        CHECK_CUDA(cudaGetLastError());
    }

    if (medium_work.num > 0) {
        CHECK_CUDA(cudaMemsetAsync(d_task_counter, 0, sizeof(int), stream));
        warp_hash_kernel<
            MEDIUM_HASH_SLOTS_PER_WARP, MEDIUM_WARPS_PER_BLOCK, 64>
            <<<medium_blocks, MEDIUM_THREADS, 0, stream>>>(
                medium_work.num, medium_work.d_x,
                d_R_rowptr, d_R_col,
                d_S_rowptr, d_S_col,
                d_ID2V_x, d_ID2V_z,
                d_out, d_cnt,
                d_task_counter,
                d_medium_overflow_count, d_medium_overflow_x);
        CHECK_CUDA(cudaGetLastError());
    }

    int h_medium_overflow_rows = 0;
    if (medium_work.num > 0) {
        CHECK_CUDA(cudaMemcpyAsync(
            &h_medium_overflow_rows, d_medium_overflow_count,
            sizeof(int),
            cudaMemcpyDeviceToHost,
            stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    if (large_work.num > 0) {
        if (cooperative_bitmap_plan.use_cooperative_bitmap) {
            if (cooperative_bitmap_plan.bitmap_words <= 1) {
                launch_cooperative_bitmap<1>(
                    large_work.num, large_work.d_x,
                    nz,
                    cooperative_bitmap_plan.blocks_per_row,
                    d_R_rowptr, d_R_col,
                    d_S_rowptr, d_S_col,
                    d_ID2V_x, d_ID2V_z,
                    d_out, d_cnt,
                    stream);
            } else if (cooperative_bitmap_plan.bitmap_words <= 2) {
                launch_cooperative_bitmap<2>(
                    large_work.num, large_work.d_x,
                    nz,
                    cooperative_bitmap_plan.blocks_per_row,
                    d_R_rowptr, d_R_col,
                    d_S_rowptr, d_S_col,
                    d_ID2V_x, d_ID2V_z,
                    d_out, d_cnt,
                    stream);
            } else {
                launch_cooperative_bitmap<4>(
                    large_work.num, large_work.d_x,
                    nz,
                    cooperative_bitmap_plan.blocks_per_row,
                    d_R_rowptr, d_R_col,
                    d_S_rowptr, d_S_col,
                    d_ID2V_x, d_ID2V_z,
                    d_out, d_cnt,
                    stream);
            }
        } else {
            if (bitmap_bytes(nz) <= DIRECT_BITMAP_MAX_BYTES) {
                launch_ztiled_bitmap(
                    large_work.num, large_work.d_x,
                    nz,
                    d_R_rowptr, d_R_col,
                    d_S_rowptr, d_S_col,
                    d_ID2V_x, d_ID2V_z,
                    d_out, d_cnt,
                    stream);
            } else {
                const bool launched_hierarchical_bitmap =
                    launch_hierarchical_bitmap(
                        large_work.num, large_work.d_x,
                        nz, multiprocessor_count,
                        d_R_rowptr, d_R_col,
                        d_S_rowptr, d_S_col,
                        d_ID2V_x, d_ID2V_z,
                        d_out, d_cnt,
                        d_task_counter,
                        stream);
                if (!launched_hierarchical_bitmap) {
                    launch_ztiled_bitmap(
                        large_work.num, large_work.d_x,
                        nz,
                        d_R_rowptr, d_R_col,
                        d_S_rowptr, d_S_col,
                        d_ID2V_x, d_ID2V_z,
                        d_out, d_cnt,
                        stream);
                }
            }
        }
    }

    // A medium-row warp hash can overflow because of its small table or probe limit 
    // even though the row has fewer than MEDIUM_PRODUCTS_THRESHOLD products.
    // Therefore, retry with a one-tile persistent bitmap when it fits in 64KB and otherwise with a right-sized 1K block hash.
    if (h_medium_overflow_rows > 0) {
        if (bitmap_bytes(nz) <= DIRECT_BITMAP_MAX_BYTES) {
            launch_ztiled_bitmap(
                h_medium_overflow_rows, d_medium_overflow_x,
                nz,
                d_R_rowptr, d_R_col,
                d_S_rowptr, d_S_col,
                d_ID2V_x, d_ID2V_z,
                d_out, d_cnt,
                stream);
        } else {
            launch_medium_retry_block_hash(
                h_medium_overflow_rows, d_medium_overflow_x,
                d_R_rowptr, d_R_col,
                d_S_rowptr, d_S_col,
                d_ID2V_x, d_ID2V_z,
                d_out, d_cnt,
                d_overflow_count, d_overflow_x,
                stream);
        }
    }

    int h_overflow_rows = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_overflow_rows, d_overflow_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    if (h_overflow_rows > 0) {
        launch_ztiled_bitmap(
            h_overflow_rows, d_overflow_x,
            nz,
            d_R_rowptr, d_R_col,
            d_S_rowptr, d_S_col,
            d_ID2V_x, d_ID2V_z,
            d_out, d_cnt,
            stream);
    }

    destroy_row_worklist(tiny_work, stream);
    destroy_row_worklist(small_work, stream);
    destroy_row_worklist(medium_work, stream);
    destroy_row_worklist(large_work, stream);

    if (!use_precomputed_rowbin) {
        CHECK_CUDA(cudaFreeAsync(d_row_products, stream));
        CHECK_CUDA(cudaFreeAsync(d_row_deg_R, stream));
        CHECK_CUDA(cudaFreeAsync(d_tiny_flags, stream));
        CHECK_CUDA(cudaFreeAsync(d_small_flags, stream));
        CHECK_CUDA(cudaFreeAsync(d_medium_flags, stream));
        CHECK_CUDA(cudaFreeAsync(d_large_flags, stream));
    }
    CHECK_CUDA(cudaFreeAsync(d_task_counter, stream));
    if (d_medium_overflow_count) {
        CHECK_CUDA(cudaFreeAsync(d_medium_overflow_count, stream));
    }
    if (d_medium_overflow_x) {
        CHECK_CUDA(cudaFreeAsync(d_medium_overflow_x, stream));
    }
    CHECK_CUDA(cudaFreeAsync(d_overflow_count, stream));
    CHECK_CUDA(cudaFreeAsync(d_overflow_x, stream));

}

inline void run(
    int nx, int ny, int nz,
    const int* d_R_rowptr, const int* d_R_col,
    const int* d_S_rowptr, const int* d_S_col,
    const int* d_ID2V_x, const int* d_ID2V_z,
    std::vector<PairXZ>& h_result,
    float& DT_SparseBMM_time,
    size_t& result_cnt,
    double output_cnt_hint = 0,
    cudaStream_t stream = 0,
    const RowbinMetadata* rowbin_meta = nullptr,
    int nnzR_hint = 0,
    uint64_t sparse_products_large = 0,
    uint64_t sparse_rowdeg_large = 0)
{
    (void)ny;
    if (nx <= 0 || nz <= 0) {
        h_result.clear();
        DT_SparseBMM_time = 0.0f;
        result_cnt = 0;
        return;
    }

    StreamTimer timer_alloc;
    timer_alloc.start_timing(stream);
    const size_t output_max_size =
        (output_cnt_hint > 0)
            ? std::min((size_t)output_cnt_hint, (size_t)nx * (size_t)nz)
            : (size_t)nx * (size_t)nz;

    PairXZ* d_out = nullptr;
    int* d_cnt = nullptr;
    CHECK_CUDA(cudaMallocAsync((void**)&d_out, sizeof(PairXZ) * output_max_size, stream));
    CHECK_CUDA(cudaMallocAsync((void**)&d_cnt, sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(d_cnt, 0, sizeof(int), stream));
    const float out_alloc_time = timer_alloc.stop_timing(stream);

    const int sm_count = multiprocessor_count();

    StreamTimer sparse_timer;
    sparse_timer.start_timing(stream);

    launch(
        nx, nz, sm_count,
        d_R_rowptr, d_R_col,
        d_S_rowptr, d_S_col,
        d_ID2V_x, d_ID2V_z,
        d_out, d_cnt,
        stream,
        rowbin_meta,
        nnzR_hint,
        sparse_products_large,
        sparse_rowdeg_large);

    CHECK_CUDA(cudaStreamSynchronize(stream));
    const float kernel_time = sparse_timer.stop_timing(stream);

    int h_cnt = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    h_result.resize(h_cnt);
    if (h_cnt > 0) {
        CHECK_CUDA(cudaMemcpyAsync(
            h_result.data(), d_out,
            sizeof(PairXZ) * (size_t)h_cnt,
            cudaMemcpyDeviceToHost,
            stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    CHECK_CUDA(cudaFreeAsync(d_out, stream));
    CHECK_CUDA(cudaFreeAsync(d_cnt, stream));

    result_cnt = (size_t)h_cnt;
    DT_SparseBMM_time = out_alloc_time + kernel_time;
}

}  // namespace gjp::dt_sparsebmm

namespace gjp {

class DTSparseBMMEngine final : public JoinProjectEngine {
public:
    explicit DTSparseBMMEngine(cudaStream_t stream) : stream_(stream) {}

    size_t run(const EngineInput& in, std::vector<PairXZ>& out, double& total_ms) override {
        CHECK_CUDA(cudaDeviceSynchronize());
        size_t count = 0;
        float time_ms = 0.0f;
        dt_sparsebmm::run(
            in.R->nrow, in.R->ncol, in.S->ncol,
            in.R->d_row_ptr, in.R->d_col_idx,
            in.S->d_row_ptr, in.S->d_col_idx,
            in.id2v_x, in.id2v_z,
            out, time_ms,
            count,
            in.output_estimate, stream_,
            in.rowbin,
            (int)in.R->nnz,
            in.products_large,
            in.rowdeg_large);
        total_ms = time_ms;
        return count;
    }

private:
    cudaStream_t stream_;
};

}  // namespace gjp
