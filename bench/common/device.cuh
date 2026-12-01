#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include <gjp/common/cuda_utils.cuh>
#include <bench/common/driver.hpp>

namespace bench {

class DeviceContext {
public:
    DeviceContext() {
        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaStreamCreate(&stream_));
        cudaMemPool_t pool;
        CHECK_CUDA(cudaDeviceGetDefaultMemPool(&pool, 0));
        uint64_t threshold = UINT64_MAX;
        CHECK_CUDA(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    }
    ~DeviceContext() {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
    }
    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;

    cudaStream_t stream() const { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

struct DeviceRelations {
    gjp::DeviceBuffer<int> Rx, Ry, Sz, Sy;
    int nR = 0;
    int nS = 0;
};

inline DeviceRelations make_device_relations(const Relation& R, const Relation& S, cudaStream_t stream) {
    std::vector<int> h_Rx(R.size()), h_Ry(R.size()), h_Sz(S.size()), h_Sy(S.size());
    for (size_t i = 0; i < R.size(); ++i) {
        h_Rx[i] = R[i].first;
        h_Ry[i] = R[i].second;
    }
    for (size_t i = 0; i < S.size(); ++i) {
        h_Sz[i] = S[i].first;
        h_Sy[i] = S[i].second;
    }

    DeviceRelations d;
    d.nR = (int)R.size();
    d.nS = (int)S.size();
    d.Rx.allocate_and_copy_to_device(h_Rx.data(), h_Rx.size(), stream);
    d.Ry.allocate_and_copy_to_device(h_Ry.data(), h_Ry.size(), stream);
    d.Sz.allocate_and_copy_to_device(h_Sz.data(), h_Sz.size(), stream);
    d.Sy.allocate_and_copy_to_device(h_Sy.data(), h_Sy.size(), stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return d;
}

static __global__ void l2_flush_kernel(int* dummy, size_t n) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        int val = *(volatile int*)&dummy[tid];
        (void)val;
    }
}

inline void flush_l2_cache(cudaStream_t stream) {
    int l2_cache_size = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
    const size_t dummy_size = (size_t)l2_cache_size * 2;
    const size_t num_elements = (dummy_size + sizeof(int) - 1) / sizeof(int);

    int* d_dummy = nullptr;
    CHECK_CUDA(cudaMallocAsync(&d_dummy, dummy_size, stream));
    CHECK_CUDA(cudaMemsetAsync(d_dummy, 0, dummy_size, stream));
    const int threads = 256;
    const int blocks = (int)((num_elements + threads - 1) / threads);
    l2_flush_kernel<<<blocks, threads, 0, stream>>>(d_dummy, num_elements);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFreeAsync(d_dummy, stream));
}

}  // namespace bench
