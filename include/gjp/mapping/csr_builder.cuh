#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <utility>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/execution_policy.h>
#include <thrust/binary_search.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/device_ptr.h>
#include <thrust/unique.h>

#include <gjp/common/types.hpp>
#include <gjp/common/cuda_utils.cuh>
#include <gjp/mapping/primitives.cuh>

namespace gjp::mapping {

__global__ void mark_unique_pair_flags(const int* xid, const int* yid, int n, int* flags) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == 0) { flags[i] = 1; return; }
    flags[i] = (xid[i] != xid[i-1] || yid[i] != yid[i-1]) ? 1 : 0;
}

__global__ void compact_unique_yids_direct(
    const int* __restrict__ d_yid,
    const int* __restrict__ d_flags, const int* __restrict__ d_pos,
    int n,
    int* __restrict__ d_col_idx)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || d_flags[i] == 0) return;

    d_col_idx[d_pos[i]] = d_yid[i];
}

__global__ void write_sum_pos_flag_at_row_boundaries(const int* rowid_sorted,
                                                      const int* flags, const int* pos,
                                                      int n, int* row_ptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int row = rowid_sorted[i];
    if (i == n - 1 || row != rowid_sorted[i + 1]) {
        int end = pos[i] + flags[i];
        row_ptr[row + 1] = end;
    }
}

struct CSRFromRawXResult {
    int* d_row_ptr = nullptr;
    int* d_col_idx = nullptr;
    uint32_t  nnz       = 0;

    int* d_ID2V_x  = nullptr;
    int num_uniq_x = 0;
};

/*
 * Builds the deduplicated R CSR (rows = xid, columns = yid) and ID2V_x from R sorted by y.
 * A stable sort by raw x makes the tuples (x, y)-lexicographic, so duplicate pairs are adjacent and dropped during construction.
 */ 
inline CSRFromRawXResult build_unique_csr_from_y_sorted_rawx(const int* d_Rx_sorted_by_y,
                                                             const int* d_yid_sorted_by_y,
                                                             int nR,
                                                             cudaStream_t stream) {
    CSRFromRawXResult out;
    if (nR <= 0) return out;

    const int block = 512;
    const int gridR = div_up(nR, block);

    int *d_x_sorted = nullptr, *d_yid_xsorted = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_x_sorted,      sizeof(int) * nR, stream));
    CHECK_CUDA(cudaMallocAsync(&d_yid_xsorted,   sizeof(int) * nR, stream));

    size_t sort_bytes = 0;
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes,
                                               d_Rx_sorted_by_y, d_x_sorted,
                                               d_yid_sorted_by_y, d_yid_xsorted,
                                               nR, 0, 32, stream));
    void* d_sort_tmp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_sort_tmp, sort_bytes, stream));
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(d_sort_tmp, sort_bytes,
                                               d_Rx_sorted_by_y, d_x_sorted,
                                               d_yid_sorted_by_y, d_yid_xsorted,
                                               nR, 0, 32, stream));
    CHECK_CUDA(cudaFreeAsync(d_sort_tmp, stream));

    int *d_x_head = nullptr, *d_xid = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_x_head, sizeof(int) * nR, stream));
    CHECK_CUDA(cudaMallocAsync(&d_xid,    sizeof(int) * nR, stream));

    unique_head_flags<<<gridR, block, 0, stream>>>(d_x_sorted, nR, d_x_head);
    CHECK_CUDA(cudaGetLastError());

    size_t xscan_bytes = 0;
    void* d_xscan_tmp = nullptr;
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(nullptr, xscan_bytes, d_x_head, d_xid, nR, stream));
    CHECK_CUDA(cudaMallocAsync(&d_xscan_tmp, xscan_bytes, stream));
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(d_xscan_tmp, xscan_bytes, d_x_head, d_xid, nR, stream));
    CHECK_CUDA(cudaFreeAsync(d_xscan_tmp, stream));

    int h_last_xid = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_last_xid, d_xid + (nR - 1), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    out.num_uniq_x = h_last_xid;

    subtract_one<<<gridR, block, 0, stream>>>(d_xid, nR);

    CHECK_CUDA(cudaMallocAsync(&out.d_ID2V_x, sizeof(int) * out.num_uniq_x, stream));
    {
        int* d_num_x = nullptr;
        CHECK_CUDA(cudaMallocAsync(&d_num_x, sizeof(int), stream));

        size_t xsel_bytes = 0;
        CHECK_CUDA(cub::DeviceSelect::Flagged(nullptr, xsel_bytes,
                                              d_x_sorted, d_x_head,
                                              out.d_ID2V_x, d_num_x,
                                              nR, stream));
        void* d_xsel_tmp = nullptr;
        CHECK_CUDA(cudaMallocAsync(&d_xsel_tmp, xsel_bytes, stream));
        CHECK_CUDA(cub::DeviceSelect::Flagged(d_xsel_tmp, xsel_bytes,
                                              d_x_sorted, d_x_head,
                                              out.d_ID2V_x, d_num_x,
                                              nR, stream));
        CHECK_CUDA(cudaFreeAsync(d_xsel_tmp, stream));
        CHECK_CUDA(cudaFreeAsync(d_num_x, stream));
    }

    int *d_flags_pair = nullptr, *d_pos = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_flags_pair, sizeof(int) * nR, stream));
    CHECK_CUDA(cudaMallocAsync(&d_pos,        sizeof(int) * nR, stream));

    mark_unique_pair_flags<<<gridR, block, 0, stream>>>(d_xid, d_yid_xsorted, nR, d_flags_pair);
    CHECK_CUDA(cudaGetLastError());

    size_t pscan_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::ExclusiveSum(nullptr, pscan_bytes, d_flags_pair, d_pos, nR, stream));
    void* d_pscan_tmp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_pscan_tmp, pscan_bytes, stream));
    CHECK_CUDA(cub::DeviceScan::ExclusiveSum(d_pscan_tmp, pscan_bytes, d_flags_pair, d_pos, nR, stream));
    CHECK_CUDA(cudaFreeAsync(d_pscan_tmp, stream));

    int h_last_pos = 0, h_last_flag = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_last_pos,  d_pos        + (nR - 1), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&h_last_flag, d_flags_pair + (nR - 1), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    out.nnz = h_last_pos + h_last_flag;

    CHECK_CUDA(cudaMallocAsync(&out.d_row_ptr, sizeof(int) * (out.num_uniq_x + 1), stream));
    CHECK_CUDA(cudaMemsetAsync(out.d_row_ptr, 0, sizeof(int) * (out.num_uniq_x + 1), stream));

    write_sum_pos_flag_at_row_boundaries<<<gridR, block, 0, stream>>>(d_xid, d_flags_pair, d_pos, nR, out.d_row_ptr);
    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaMallocAsync(&out.d_col_idx, sizeof(int) * out.nnz, stream));

    if (out.nnz > 0) {
        compact_unique_yids_direct<<<gridR, block, 0, stream>>>(d_yid_xsorted, d_flags_pair, d_pos, nR, out.d_col_idx);
        CHECK_CUDA(cudaGetLastError());
    }
    else {
        out.d_col_idx = nullptr;
    }

    CHECK_CUDA(cudaFreeAsync(d_x_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_yid_xsorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_x_head, stream));
    CHECK_CUDA(cudaFreeAsync(d_xid, stream));
    CHECK_CUDA(cudaFreeAsync(d_flags_pair, stream));
    CHECK_CUDA(cudaFreeAsync(d_pos, stream));

    return out;
}

struct CSR_YxZ_Result {
    int*   d_row_ptr = nullptr;
    int*   d_col_idx = nullptr;
    uint32_t    nnz       = 0;

    int* d_ID2V_z = nullptr;
    int  nz       = 0;
};

__global__ void set_last_rowptr(int* row_ptr, int num_uniq_y, int nnz){
  if (threadIdx.x == 0 && blockIdx.x == 0) row_ptr[num_uniq_y] = nnz;
}

inline CSR_YxZ_Result build_unique_csr_YxZ_from_semijoined_S(const int* d_Syid,
                                                             const int* d_Szraw,
                                                             int nS, int num_uniq_y,
                                                             cudaStream_t stream) {

    CSR_YxZ_Result out;
    if (nS <= 0 || num_uniq_y <= 0) {
        CHECK_CUDA(cudaMallocAsync(&out.d_row_ptr, sizeof(int) * (num_uniq_y + 1), stream));
        CHECK_CUDA(cudaMemsetAsync(out.d_row_ptr, 0, sizeof(int) * (num_uniq_y + 1), stream));
        return out;
    }

    const int block = 256;
    const int gridS = div_up(nS, block);

    int *d_z_sorted = nullptr, *d_y_by_z = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_z_sorted, sizeof(int) * nS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_y_by_z,  sizeof(int) * nS, stream));

    size_t sort1_bytes = 0;
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(nullptr, sort1_bytes,
                                               d_Szraw, d_z_sorted,
                                               d_Syid,  d_y_by_z,
                                               nS, 0, 32, stream));
    void* d_sort1_tmp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_sort1_tmp, sort1_bytes, stream));
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(d_sort1_tmp, sort1_bytes,
                                               d_Szraw, d_z_sorted,
                                               d_Syid,  d_y_by_z,
                                               nS, 0, 32, stream));
    CHECK_CUDA(cudaFreeAsync(d_sort1_tmp, stream));

    int *d_z_head = nullptr, *d_zid_zsorted = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_z_head,       sizeof(int) * nS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_zid_zsorted,  sizeof(int) * nS, stream));

    unique_head_flags<<<gridS, block, 0, stream>>>(d_z_sorted, nS, d_z_head);
    CHECK_CUDA(cudaGetLastError());

    size_t zscan_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(nullptr, zscan_bytes, d_z_head, d_zid_zsorted, nS, stream));
    void* d_zscan_tmp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_zscan_tmp, zscan_bytes, stream));
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(d_zscan_tmp, zscan_bytes, d_z_head, d_zid_zsorted, nS, stream));
    CHECK_CUDA(cudaFreeAsync(d_zscan_tmp, stream));
    
    int h_last_zid = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_last_zid,  d_zid_zsorted + (nS - 1), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    out.nz = h_last_zid;

    subtract_one<<<div_up(nS,512), 512, 0, stream>>>(d_zid_zsorted, nS);

    CHECK_CUDA(cudaMallocAsync(&out.d_ID2V_z, sizeof(int) * out.nz, stream));
    {
        int* d_num = nullptr;
        CHECK_CUDA(cudaMallocAsync(&d_num, sizeof(int), stream));

        size_t zsel_bytes = 0;
        CHECK_CUDA(cub::DeviceSelect::Flagged(nullptr, zsel_bytes,
                                              d_z_sorted, d_z_head,
                                              out.d_ID2V_z, d_num,
                                              nS, stream));
        void* d_zsel_tmp = nullptr;
        CHECK_CUDA(cudaMallocAsync(&d_zsel_tmp, zsel_bytes, stream));
        CHECK_CUDA(cub::DeviceSelect::Flagged(d_zsel_tmp, zsel_bytes,
                                              d_z_sorted, d_z_head,
                                              out.d_ID2V_z, d_num,
                                              nS, stream));
        CHECK_CUDA(cudaFreeAsync(d_zsel_tmp, stream));
        CHECK_CUDA(cudaFreeAsync(d_num, stream));
    }

    int *d_y_sorted = nullptr, *d_zid_by_y = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_y_sorted,  sizeof(int) * nS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_zid_by_y, sizeof(int) * nS, stream));

    size_t sort2_bytes = 0;
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(nullptr, sort2_bytes,
                                               d_y_by_z,     d_y_sorted,
                                               d_zid_zsorted, d_zid_by_y,
                                               nS, 0, 32, stream));
    void* d_sort2_tmp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_sort2_tmp, sort2_bytes, stream));
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(d_sort2_tmp, sort2_bytes,
                                               d_y_by_z,     d_y_sorted,
                                               d_zid_zsorted, d_zid_by_y,
                                               nS, 0, 32, stream));
    CHECK_CUDA(cudaFreeAsync(d_sort2_tmp, stream));

    CHECK_CUDA(cudaFreeAsync(d_z_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_y_by_z,  stream));
    CHECK_CUDA(cudaFreeAsync(d_z_head,  stream));
    CHECK_CUDA(cudaFreeAsync(d_zid_zsorted, stream));

    int *d_flags = nullptr, *d_pos = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_flags, sizeof(int) * nS, stream));
    CHECK_CUDA(cudaMallocAsync(&d_pos,   sizeof(int) * nS, stream));

    mark_unique_pair_flags<<<gridS, block, 0, stream>>>(d_y_sorted, d_zid_by_y, nS, d_flags);
    CHECK_CUDA(cudaGetLastError());

    size_t pscan_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::ExclusiveSum(nullptr, pscan_bytes, d_flags, d_pos, nS, stream));
    void* d_pscan_tmp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_pscan_tmp, pscan_bytes, stream));
    CHECK_CUDA(cub::DeviceScan::ExclusiveSum(d_pscan_tmp, pscan_bytes, d_flags, d_pos, nS, stream));
    CHECK_CUDA(cudaFreeAsync(d_pscan_tmp, stream));

    int h_last_pos = 0, h_last_flag = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_last_pos,  d_pos   + (nS - 1), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&h_last_flag, d_flags + (nS - 1), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    out.nnz = h_last_pos + h_last_flag;

    CHECK_CUDA(cudaMallocAsync(&out.d_row_ptr, sizeof(int) * (num_uniq_y + 1), stream));
    CHECK_CUDA(cudaMemsetAsync(out.d_row_ptr, 0, sizeof(int) * (num_uniq_y + 1), stream));

    write_sum_pos_flag_at_row_boundaries<<<gridS, block, 0, stream>>>(d_y_sorted, d_flags, d_pos, nS, out.d_row_ptr);
    CHECK_CUDA(cudaGetLastError());

    set_last_rowptr<<<1, 1, 0, stream>>>(out.d_row_ptr, num_uniq_y, out.nnz);
    
    CHECK_CUDA(cudaGetLastError());

    size_t maxscan_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::InclusiveScan(nullptr, maxscan_bytes,
                                              out.d_row_ptr, out.d_row_ptr,
                                              cub::Max(), num_uniq_y + 1, stream));
    void* d_maxscan_tmp = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_maxscan_tmp, maxscan_bytes, stream));
    CHECK_CUDA(cub::DeviceScan::InclusiveScan(d_maxscan_tmp, maxscan_bytes,
                                              out.d_row_ptr, out.d_row_ptr,
                                              cub::Max(), num_uniq_y + 1, stream));
    CHECK_CUDA(cudaFreeAsync(d_maxscan_tmp, stream));

    if (out.nnz > 0) {
        CHECK_CUDA(cudaMallocAsync(&out.d_col_idx, sizeof(int) * out.nnz, stream));
        int* d_num = nullptr;
        CHECK_CUDA(cudaMallocAsync(&d_num, sizeof(int), stream));

        size_t sel_bytes = 0;
        CHECK_CUDA(cub::DeviceSelect::Flagged(nullptr, sel_bytes,
                                              d_zid_by_y, d_flags,
                                              out.d_col_idx, d_num,
                                              nS, stream));
        void* d_sel_tmp = nullptr;
        CHECK_CUDA(cudaMallocAsync(&d_sel_tmp, sel_bytes, stream));
        CHECK_CUDA(cub::DeviceSelect::Flagged(d_sel_tmp, sel_bytes,
                                              d_zid_by_y, d_flags,
                                              out.d_col_idx, d_num,
                                              nS, stream));
        CHECK_CUDA(cudaFreeAsync(d_sel_tmp, stream));
        CHECK_CUDA(cudaFreeAsync(d_num, stream));
    } else {
        out.d_col_idx = nullptr;
    }

    CHECK_CUDA(cudaFreeAsync(d_y_sorted, stream));
    CHECK_CUDA(cudaFreeAsync(d_zid_by_y, stream));
    CHECK_CUDA(cudaFreeAsync(d_flags, stream));
    CHECK_CUDA(cudaFreeAsync(d_pos, stream));

    return out;
}

}  // namespace gjp::mapping
