#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace gjp {

struct PairXZ {
    int x = 0;
    int z = 0;
};

struct CSRMat {
    int* d_row_ptr = nullptr;
    int* d_col_idx = nullptr;
    uint32_t nnz = 0;
    int nrow = 0;
    int ncol = 0;

#if defined(__CUDACC__)
    void free_async(cudaStream_t stream) {
        if (d_row_ptr != nullptr) {
            cudaFreeAsync(d_row_ptr, stream);
            d_row_ptr = nullptr;
        }
        if (d_col_idx != nullptr) {
            cudaFreeAsync(d_col_idx, stream);
            d_col_idx = nullptr;
        }
        nnz = 0;
        nrow = 0;
        ncol = 0;
    }
#endif
};

}  // namespace gjp
