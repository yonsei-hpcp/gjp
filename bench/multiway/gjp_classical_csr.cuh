#pragma once

#include <cstddef>
#include <string>

#include <bench/multiway/chain.cuh>

namespace bench::multiway {

__global__ void expand_classical_csr_kernel(
    int num_rows,
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
    int* __restrict__ rows, int* __restrict__ cols)
{
    const int row = blockIdx.x;
    if (row >= num_rows) return;
    for (int offset = row_ptr[row] + threadIdx.x;
         offset < row_ptr[row + 1];
         offset += blockDim.x) {
        rows[offset] = row;
        cols[offset] = col_idx[offset];
    }
}

static inline DeviceRelation expand_classical_csr(const gjp::CSRMat& csr, const std::string& name, cudaStream_t stream)
{
    DeviceRelation relation;
    relation.size = csr.nnz;
    relation.left_domain = csr.nrow;
    relation.right_domain = csr.ncol;
    relation.name = name;
    if (relation.size == 0) return relation;

    CHECK_CUDA(cudaMallocAsync(&relation.d_left, sizeof(int) * relation.size, stream));
    CHECK_CUDA(cudaMallocAsync(&relation.d_right, sizeof(int) * relation.size, stream));
    expand_classical_csr_kernel<<<csr.nrow, 256, 0, stream>>>(
        csr.nrow,
        csr.d_row_ptr, csr.d_col_idx,
        relation.d_left, relation.d_right);
    CHECK_CUDA(cudaGetLastError());
    return relation;
}

__global__ void decode_classical_csr_output_kernel(
    const int* __restrict__ encoded_left, const int* __restrict__ encoded_right,
    std::size_t count,
    const int* __restrict__ left_id2v, const int* __restrict__ right_id2v,
    int* __restrict__ raw_left, int* __restrict__ raw_right)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    raw_left[index] = left_id2v[encoded_left[index]];
    raw_right[index] = right_id2v[encoded_right[index]];
}

static inline DeviceRelation decode_classical_csr_output(
    const DeviceRelation& encoded,
    const int* d_left_id2v, const int* d_right_id2v,
    cudaStream_t stream)
{
    DeviceRelation decoded;
    decoded.size = encoded.size;
    decoded.left_domain = encoded.left_domain;
    decoded.right_domain = encoded.right_domain;
    decoded.name = encoded.name;
    if (decoded.size == 0) return decoded;

    CHECK_CUDA(cudaMallocAsync(&decoded.d_left, sizeof(int) * decoded.size, stream));
    CHECK_CUDA(cudaMallocAsync(&decoded.d_right, sizeof(int) * decoded.size, stream));
    constexpr int block = 256;
    const int grid = static_cast<int>((decoded.size + block - 1) / block);
    decode_classical_csr_output_kernel<<<grid, block, 0, stream>>>(
        encoded.d_left, encoded.d_right,
        encoded.size,
        d_left_id2v, d_right_id2v,
        decoded.d_left, decoded.d_right);
    CHECK_CUDA(cudaGetLastError());
    return decoded;
}

}  // namespace bench::multiway
